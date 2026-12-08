"""``TeleopBridge``: mirror a leader arm onto a follower arm, or run DAgger-style intervention.

On Linux, give each arm's ``/dev/serial/by-id/`` port, never ``/dev/ttyACM<n>``, whose order follows plugging.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass

from monorobot.hal.base import (
    ArmRobot,
    LeaderArm,
    TorqueMode,
    UnsupportedTorqueModeError,
)

logger = logging.getLogger(__name__)

# A follower further than this from the leader, on any joint, glides onto it instead of jumping.
GLIDE_GAP_DEG = 3.0
# A glide moves at most this fast on its largest gap, so it lasts gap / speed, and at least GLIDE_MIN_S.
GLIDE_DEG_PER_S = 30.0
GLIDE_MIN_S = 1.0
# No joint target is ever further than this from the one sent before it.
MAX_STEP_DEG = 3.0
# The gripper opening (0 closed, 1 open) follows the same rules with these limits.
MAX_GRIP_STEP = 0.1
GRIP_GLIDE_PER_S = 1.0
# A step this long after the one before, and at least three ticks, starts over from where the follower is.
RESYNC_AFTER_S = 0.5


def _toward(last: float, aim: float, most: float) -> float:
    return aim if abs(aim - last) <= most else last + math.copysign(most, aim - last)


def _within_step(last: list[float], aim: list[float]) -> list[float]:
    limit = math.radians(MAX_STEP_DEG)
    return [_toward(p, q, limit) for p, q in zip(last, aim, strict=True)]


def _finite(values: list[float]) -> bool:
    return all(math.isfinite(v) for v in values)


def _two_grips(arm: object) -> bool:
    return callable(getattr(arm, "gripper_get_widths", None))


def _clamped(grips: list[float]) -> list[float]:
    return [min(1.0, max(0.0, g)) for g in grips]


@dataclass
class _Glide:
    start: list[float]
    grip_start: list[float] | None
    ticks: int
    done: int = 0


class TeleopBridge:
    """Bridge a connected leader arm to a connected follower arm.

    Args:
        leader: A connected ``LeaderArm``.
        follower: A connected ``ArmRobot`` that mirrors the leader, or a pair of arms when the leader is one too
            (both with ``gripper_get_widths()``); a pair gets ``send_teleop_action(targets, (left, right))``.
        require_matching_dof: Check at construction that both arms report the same number of joints.
            Pass ``False`` only when the follower accepts the leader's joint list as is.
    """

    def __init__(
        self,
        leader: LeaderArm,
        follower: ArmRobot,
        *,
        require_matching_dof: bool = True,
    ) -> None:
        if not leader.is_connected():
            raise RuntimeError("Leader arm is not connected. Call leader.connect() first.")
        if not follower.is_connected():
            raise RuntimeError("Follower arm is not connected. Call follower.connect() first.")

        if require_matching_dof:
            leader_dof = len(leader.get_joint_positions())
            follower_dof = len(follower.get_joint_positions())
            if leader_dof != follower_dof:
                raise ValueError(
                    f"Leader has {leader_dof} DoF but follower has {follower_dof}. "
                    "Pass require_matching_dof=False only if the follower accepts "
                    "the leader's joint list as is."
                )

        self.leader = leader
        self.follower = follower
        self._last: list[float] | None = None
        self._grip: list[float] | None = None
        # Both arms of a pair, each with its own gripper: two grips per step, left then right.
        self._two_grippers = _two_grips(leader) and _two_grips(follower) and hasattr(follower, "send_teleop_action")
        self._last_step_at: float | None = None
        self._glide: _Glide | None = None
        self._holding = False
        self._clock: Callable[[], float] = time.monotonic

    @property
    def gliding(self) -> bool:
        """True while the follower glides onto the leader, before it starts copying it."""
        return self._glide is not None

    def reset(self) -> None:
        """Forget what was sent: the next ``step()`` starts from where the follower is, as the first does.

        Call it when something else moved the follower since the last step.
        """
        self._last = None
        self._grip = None
        self._last_step_at = None
        self._glide = None

    def step(self, *, rate_hz: float = 60.0) -> list[float]:
        """One tick of ``mirror()``: read the leader once, command the follower once; return the targets sent.

        Call it from an app's ``loop()`` with the loop's rate. The first step, and one after ``reset()``
        or a pause, starts from where the follower is and glides onto the leader when they are apart.
        A reading that is not a number sends nothing: the follower holds its last target.
        """
        return self._step(rate_hz)[1]

    def _step(self, rate_hz: float) -> tuple[list[float], list[float]]:
        if not rate_hz > 0:
            raise ValueError(f"rate_hz must be above 0, got {rate_hz!r}")
        leader_joints = [float(q) for q in self.leader.get_joint_positions()]
        leader_grips = self._leader_grips()
        if not _finite([*leader_joints, *leader_grips]):
            return leader_joints, self._hold("the leader arm")
        leader_grips = _clamped(leader_grips)
        fast_path = hasattr(self.follower, "send_teleop_action")

        now = self._clock()
        last = self._last
        if last is None or self._last_step_at is None or now - self._last_step_at > max(RESYNC_AFTER_S, 3 / rate_hz):
            last = self._resync(leader_joints, leader_grips, rate_hz, grip=fast_path)
            if last is None:
                return leader_joints, self._hold("the follower arm")
        self._last_step_at = now
        if self._holding:
            self._holding = False
            logger.info("TeleopBridge: the arms read numbers again; copying the leader")

        grip_aim = leader_grips
        if self._glide is not None:
            glide = self._glide
            glide.done += 1
            share = min(1.0, glide.done / glide.ticks)
            aim = [s + (q - s) * share for s, q in zip(glide.start, leader_joints, strict=True)]
            if glide.grip_start is not None:
                grip_aim = [s + (g - s) * share for s, g in zip(glide.grip_start, leader_grips, strict=True)]
            if glide.done >= glide.ticks:
                self._glide = None
                logger.debug("TeleopBridge: on the leader; copying it")
        else:
            aim = leader_joints
        targets = _within_step(last, aim)

        if fast_path:
            if self._grip is None:
                grips = grip_aim
            else:
                grips = [_toward(was, to, MAX_GRIP_STEP) for was, to in zip(self._grip, grip_aim, strict=True)]
            self.follower.send_teleop_action(targets, (grips[0], grips[1]) if self._two_grippers else grips[0])
            self._grip = grips
        else:
            # Open or closed, nothing between: a follower without send_teleop_action has no ramp to give.
            self.follower.move_joints(targets)
            if leader_grips[0] >= 0.5:
                self.follower.gripper_open()
            else:
                self.follower.gripper_close()
        self._last = targets
        return leader_joints, targets

    def _hold(self, which: str) -> list[float]:
        if not self._holding:
            self._holding = True
            logger.warning("TeleopBridge: %s read a value that is not a number; the follower holds still", which)
        return list(self._last) if self._last is not None else []

    def _leader_grips(self) -> list[float]:
        if not self._two_grippers:
            return [float(self.leader.gripper_get_width())]
        widths = [float(g) for g in self.leader.gripper_get_widths()]
        if len(widths) != 2:
            raise ValueError(f"the leader's gripper_get_widths() gave {len(widths)} numbers, not two (left, right)")
        return widths

    def _resync(self, leader_joints: list[float], leader_grips: list[float], rate_hz: float, *,
                grip: bool) -> list[float] | None:
        """Start over from where the follower is, gliding when it is far from the leader; None on a non-number."""
        here = [float(q) for q in self.follower.get_joint_positions()]
        # A follower with more joints than the leader takes the leader's list as is (require_matching_dof).
        start = [here[i] if i < len(here) else q for i, q in enumerate(leader_joints)]
        self._glide = None
        self._grip = None
        if not _finite(start):
            return None
        grip_start = self._follower_grip() if grip else None
        self._grip = grip_start
        gap_deg = max((math.degrees(abs(q - s)) for s, q in zip(start, leader_joints, strict=True)), default=0.0)
        grip_gap = max(abs(g - s) for g, s in zip(leader_grips, grip_start, strict=True)) if grip_start else 0.0
        if gap_deg <= GLIDE_GAP_DEG and grip_gap <= MAX_GRIP_STEP:
            return start
        duration_s = max(GLIDE_MIN_S, gap_deg / GLIDE_DEG_PER_S, grip_gap / GRIP_GLIDE_PER_S)
        self._glide = _Glide(start=start, grip_start=grip_start, ticks=max(1, math.ceil(duration_s * rate_hz)))
        logger.info(
            "TeleopBridge: the follower is %.0f degrees from the leader (gripper %.0f%% of its range); "
            "gliding onto it over %.1f s", gap_deg, grip_gap * 100, duration_s,
        )
        return start

    def _follower_grip(self) -> list[float] | None:
        try:
            if self._two_grippers:
                values = [float(g) for g in self.follower.gripper_get_widths()]
            else:
                values = [float(self.follower.gripper_get_width())]
        except Exception:  # noqa: BLE001 - a follower that can't say
            return None
        if len(values) != (2 if self._two_grippers else 1) or not _finite(values):
            return None
        return _clamped(values)

    def mirror(
        self,
        *,
        rate_hz: int = 60,
        duration_s: float | None = None,
        on_step: Callable[[list[float], list[float]], None] | None = None,
    ) -> None:
        """Read the leader and command the follower every tick (``step()``). Works with any leader.

        A follower without ``send_teleop_action(joints, grip)`` gets ``move_joints()`` and an open or
        close of the gripper; those two commands race, so implement it on any follower you teleoperate.

        Args:
            rate_hz: Loop rate. 60 Hz matches lerobot's teleoperate default and suits Feetech STS3215 servos.
            duration_s: How long to run; ``None`` runs until Ctrl+C or an exception.
            on_step: Called each step with ``(leader_joints_rad, follower_joints_rad)``.
        """
        period = 1.0 / rate_hz
        deadline = None if duration_s is None else time.time() + duration_s
        step = 0

        has_fast_path = hasattr(self.follower, "send_teleop_action")
        path = "atomic" if has_fast_path else "split (compatibility)"

        logger.info(
            "TeleopBridge.mirror: leader=%s → follower=%s at %d Hz (%s send path)%s",
            type(self.leader).__name__,
            type(self.follower).__name__,
            rate_hz,
            path,
            f" for {duration_s:.1f}s" if duration_s is not None else " (until interrupted)",
        )

        self.reset()
        try:
            while deadline is None or time.time() < deadline:
                t0 = time.time()

                leader_joints, _sent = self._step(rate_hz)

                if on_step is not None:
                    follower_joints = self.follower.get_joint_positions()
                    on_step(leader_joints, follower_joints)

                elapsed = time.time() - t0
                if elapsed < period:
                    time.sleep(period - elapsed)
                step += 1
        except KeyboardInterrupt:
            logger.info("TeleopBridge.mirror interrupted by user at step %d", step)
        finally:
            logger.info(
                "TeleopBridge.mirror: completed %d steps (%s path)", step, path
            )

    def dagger_intervention(
        self,
        *,
        policy: Callable[[list[float]], list[float]],
        rate_hz: int = 30,
        duration_s: float | None = None,
        intervention_threshold_rad: float = 0.1,
        on_intervention: Callable[[list[float], list[float], list[float]], None] | None = None,
    ) -> None:
        """DAgger-style loop: the policy drives the follower while the leader tracks the same action.

        The leader runs in ``TorqueMode.TRACK``; a human holding it moves it off the target, and a deviation
        above the threshold counts as an intervention. The leader's previous torque mode is restored on exit.

        Args:
            policy: Maps ``follower.get_joint_positions()`` to the next joint targets (radians).
            rate_hz: Loop rate.
            duration_s: How long to run; ``None`` runs until Ctrl+C or an exception.
            intervention_threshold_rad: Largest per-joint deviation not counted as an intervention.
            on_intervention: Called with ``(follower_obs, policy_action, leader_actual_position)`` on each
                intervention: the observation and the human-corrected action to train on.

        Raises:
            UnsupportedTorqueModeError: The leader doesn't support ``TorqueMode.TRACK`` (a passive leader).
        """
        if TorqueMode.TRACK not in self.leader.SUPPORTED_TORQUE_MODES:
            raise UnsupportedTorqueModeError(
                f"DAgger intervention requires the leader to support "
                f"TorqueMode.TRACK. {type(self.leader).__name__} supports: "
                f"{sorted(m.value for m in self.leader.SUPPORTED_TORQUE_MODES)}. "
                f"Use an active leader such as the YAM Pro, or mirror() with this one."
            )

        prior_mode = self.leader.torque_mode
        self.leader.set_torque_mode(TorqueMode.TRACK)

        period = 1.0 / rate_hz
        deadline = None if duration_s is None else time.time() + duration_s
        interventions = 0
        step = 0

        logger.info(
            "TeleopBridge.dagger_intervention: policy → follower + leader (TRACK), "
            "intervention_threshold=%.3frad, rate=%dHz",
            intervention_threshold_rad,
            rate_hz,
        )

        try:
            while deadline is None or time.time() < deadline:
                t0 = time.time()

                follower_obs = self.follower.get_joint_positions()
                policy_action = list(policy(follower_obs))

                self.follower.move_joints(policy_action)
                self.leader.move_joints(policy_action)

                leader_actual = self.leader.get_joint_positions()

                deviation = max(abs(a - c) for a, c in zip(leader_actual, policy_action))
                if deviation > intervention_threshold_rad:
                    interventions += 1
                    if on_intervention is not None:
                        on_intervention(follower_obs, policy_action, leader_actual)

                elapsed = time.time() - t0
                if elapsed < period:
                    time.sleep(period - elapsed)
                step += 1
        except KeyboardInterrupt:
            logger.info("dagger_intervention interrupted at step %d", step)
        finally:
            # Best effort: a failure here must not mask an exception from the loop.
            try:
                self.leader.set_torque_mode(prior_mode)
            except Exception:  # noqa: BLE001
                pass
            logger.info(
                "TeleopBridge.dagger_intervention: %d steps, %d interventions",
                step,
                interventions,
            )

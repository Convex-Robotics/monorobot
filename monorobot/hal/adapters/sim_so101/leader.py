"""Simulated SO-101 leader: the real leader's methods on an arm that exists only in a file.

It stands in for ``hf_so101_leader``. With ``motion: "script"`` (the default) a hand seems to move it along a slow
path, so a teleop app shows a follower moving; ``motion: "still"`` leaves it where it is.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from pathlib import Path
from typing import ClassVar, Literal

import numpy as np

from monorobot.hal import pacing
from monorobot.hal.adapters.hf_so101.follower import (
    _MOVE_DEFAULT_SPEED_MPS,
    _MOVE_STREAM_RATE_HZ,
    ARM_DOFS,
    HOME_JOINT_POSITIONS_RAD,
    REST_SPEED_DEG_S,
    OnExit,
    SO101FollowerAdapter,
    _GoalCuts,
    _joint_path,
    _lead_caps,
    _on_exit,
    _plan_move,
    at_rest,
    require_finite,
)
from monorobot.hal.adapters.sim_so101._arm import SimArm, SimStateError, clamp_joints
from monorobot.hal.adapters.sim_so101.follower import (
    EXTRA_INTERVAL_S,
    ConnectMode,
    connect_mode_value,
    default_pose,
    rest_pose_value,
    rest_target,
    sim_kinematics,
    stream_plan,
    telemetry_frame,
)
from monorobot.hal.base import LeaderArm, TorqueMode, UnsupportedTorqueModeError
from monorobot.hal.protocol import TelemetryFrame
from monorobot.hal.sim.arm import JointsDegAndOpeningAt

logger = logging.getLogger(__name__)

Motion = Literal["script", "still"]
MOTIONS: tuple[str, ...] = ("script", "still")

LEADER_EXTRA: dict[str, float] = {"supply_v": 5.0, "max_temp_c": 28.0}

# Each joint swings around this pose with its own phase, so the tip stays 10 cm or more above the table.
SCRIPT_MID_POSE_DEG = np.array([0.0, -40.0, 20.0, 20.0, 0.0])
SCRIPT_AMPLITUDE_DEG = 20.0
SCRIPT_PERIOD_S = 8.0
SCRIPT_BLEND_S = 2.0


def scripted_hand(start_deg: np.ndarray, start_time: float) -> JointsDegAndOpeningAt:
    phases = np.arange(ARM_DOFS) * (math.pi / 3)
    start = np.array(start_deg, dtype=float)

    def at(sim_time: float) -> tuple[np.ndarray, float]:
        t = sim_time - start_time
        angle = 2 * math.pi * t / SCRIPT_PERIOD_S
        path = SCRIPT_MID_POSE_DEG + SCRIPT_AMPLITUDE_DEG * np.sin(angle + phases)
        blend = min(1.0, t / SCRIPT_BLEND_S)
        blend = blend * blend * (3 - 2 * blend)   # smoothstep: no jump at either end
        opening = 0.5 + 0.3 * math.sin(angle + math.pi)
        return start + blend * (path - start), opening

    return at


class SimSO101LeaderAdapter(LeaderArm):
    """Simulated SO-ARM101 leader arm.

    It takes the real leader's settings: ``on_exit``, ``connect_mode`` and ``rest_pose_deg`` mean the same, and
    ``port``, the calibration settings and ``initial_torque_mode`` are accepted and ignored (torque is off after
    every connect). ``motion`` is ``"script"`` (a hand moves the arm along a slow path) or ``"still"``.
    ``robot_id``, ``state_dir`` and ``time_scale`` are as on the simulated follower (``robot_id`` defaults to
    ``sim_so101_leader``).
    """

    SIMULATED = True
    STANDS_IN_FOR = "hf_so101_leader"
    # Where a newly added arm starts, folded at rest; serve writes it into the state file.
    START_POSE_DEG: ClassVar[tuple[float, ...]] = tuple(float(v) for v in default_pose(None))

    DISCONNECT_TIMEOUT_S: float = SO101FollowerAdapter.DISCONNECT_TIMEOUT_S
    RPC_TIMEOUT_S: float = SO101FollowerAdapter.RPC_TIMEOUT_S

    SUPPORTED_TORQUE_MODES = {
        TorqueMode.OFF,
        TorqueMode.HOLD,
        TorqueMode.TRACK,
    }

    def __init__(
        self,
        robot_id: str | None = None,
        *,
        state_dir: str | Path | None = None,
        motion: Motion = "script",
        on_exit: OnExit = "rest",
        connect_mode: ConnectMode = "configure",
        rest_pose_deg: list[float] | None = None,
        time_scale: float = 1.0,
        port: str | None = None,
        calibrate_on_connect: bool = True,
        require_calibration: bool = True,
        calibration_path: str | Path | None = None,
        use_default_calibration: bool = False,
        initial_torque_mode: TorqueMode | str = TorqueMode.OFF,
    ) -> None:
        if motion not in MOTIONS:
            raise ValueError(f"motion must be 'script' or 'still', got {motion!r}")
        self._supported_torque_mode(initial_torque_mode)
        super().__init__()
        self._motion = motion
        self._on_exit = _on_exit(on_exit)
        self._connect_mode = connect_mode_value(connect_mode)
        self._rest_pose_deg = rest_pose_value(rest_pose_deg)
        if robot_id is None:  # As a real arm's id defaults to its type.
            robot_id = "sim_so101_leader"
        self._arm = SimArm(
            slug="sim_so101_leader", label="Simulated SO-101 leader", robot_id=robot_id,
            state_dir=state_dir, time_scale=time_scale, start_pose_deg=default_pose(self._rest_pose_deg),
        )
        self._torque_mode: TorqueMode = TorqueMode.OFF
        self._stop_count = 0
        self._last_extra_at: float | None = None
        self._kin_lock = threading.Lock()
        self._arm_caps, _ = _lead_caps(None)
        self._last_cut_deg = 0.0
        self._cuts = _GoalCuts("sim leader")
        self._last_asked_goal: np.ndarray | None = None
        self.exit_effect: str | None = None
        self._folded = False

    def _do_connect(self) -> bool:
        arm = self._arm
        try:
            state = arm.load()
        except SimStateError as exc:
            logger.error("%s", exc)
            return False
        if state is not None and state.get("connected") is False:
            logger.error("%s %s is unplugged (simulated); plug it in first.", arm.label, arm.robot_id)
            return False
        with arm.lock:
            arm.torque_on = False
            arm.held = False
            self._last_asked_goal, self._last_cut_deg = None, 0.0
        self._torque_mode = TorqueMode.OFF
        self._let_the_hand_move()
        try:
            arm.write()
        except OSError as exc:
            logger.error("%s: could not write %s: %s", arm.label, arm.path, exc)
            return False
        arm.start()
        try:
            sim_kinematics()
        except Exception as exc:  # noqa: BLE001
            logger.warning("%s: no FK/IK (%s); poses read as the identity and move_to_pose fails.", arm.label, exc)
        logger.info("%s connected (id=%s, motion=%s)", arm.label, arm.robot_id, self._motion)
        return True

    def _do_disconnect(self) -> None:
        arm = self._arm
        if not arm.session:
            return
        unplugged = arm.unplugged
        keep_torque = arm.torque_on if unplugged else self._finish_for_exit()
        with arm.lock:
            if not unplugged:
                # Under the lock a stop's torque-off takes: a stop since the fold has let go of the arm.
                keep_torque = keep_torque and self._torque_mode != TorqueMode.OFF
            arm.script = None
            arm.torque_on = keep_torque
            arm.held = keep_torque
            arm.goal = arm.q.copy()
        if not keep_torque:
            self._torque_mode = TorqueMode.OFF
        if not unplugged:
            self.exit_effect = "hold" if keep_torque else ("rest" if self._folded else "release")
        arm.stop()

    def _finish_for_exit(self) -> bool:
        """Do what ``on_exit`` asks in HOLD or TRACK; True to keep torque on."""
        if self._torque_mode == TorqueMode.OFF or self._on_exit == "release":
            return False
        if self._on_exit == "hold":
            logger.info("%s holds its pose with torque on (on_exit='hold').", self._arm.label)
            return True
        label = self._arm.label
        stop_count = self._stop_count
        try:
            folded = self._move_to_rest(stop_count)
        except Exception:  # noqa: BLE001 - unplugged mid-fold, or a bug: hold rather than drop
            logger.exception("%s: the move to rest failed; holding with torque on.", label)
            return self._torque_mode != TorqueMode.OFF
        if self._stop_count != stop_count:
            return False        # the stop turned torque off already
        if folded:
            self._folded = True
            logger.info("%s at rest; turning torque off.", label)
            return False
        logger.warning(
            "%s: the arm is not at rest (blocked, or too slow), so it holds where it is, with torque on, "
            "instead of letting go short of rest.", label,
        )
        return True

    def _move_to_rest(self, stop_count: int) -> bool:
        """Fold slowly to the rest pose, as the real leader does; True only with every joint at rest."""
        arm = self._arm
        with arm.lock:
            if self._stop_count != stop_count:
                return False
            start = arm.q.copy()
        target = rest_target(start, self._rest_pose_deg)
        plan = [np.radians(q) for q in _joint_path(start, target, REST_SPEED_DEG_S / _MOVE_STREAM_RATE_HZ)]
        stopped = lambda: self._stop_count != stop_count  # noqa: E731
        try:
            if not stream_plan(arm, plan, 1.0 / _MOVE_STREAM_RATE_HZ, stopped,
                               lambda q: self._send(q, None, stop_count), "SO101 sim leader", move="move to rest",
                               cut=lambda: self._last_cut_deg):
                return False
            with arm.lock:      # a stop's freeze puts the goal where the arm is: "reached" may be its doing
                if stopped():
                    return False
                arm.advance()
                measured = arm.q.copy()
            return at_rest(target, measured, "SO101 sim leader")
        finally:
            arm.freeze()        # short of rest, it holds where it is, no longer pushing on

    def is_connected(self) -> bool:
        return self._arm.session and not self._arm.unplugged

    def emergency_stop(self) -> None:
        """Cut torque and switch to OFF: control goes back to the hand, as on the real leader."""
        self._stop_count += 1
        arm = self._arm
        with arm.lock:
            if not arm.session:
                return
            if arm.unplugged:
                logger.warning("%s emergency stop: the arm is unplugged.", arm.label)
                return
            arm.torque_on = False
            arm.held = False
            self._torque_mode = TorqueMode.OFF
            self._last_asked_goal, self._last_cut_deg = None, 0.0
            self._let_the_hand_move()
        arm.write_soon()
        logger.warning("%s emergency stop: torque disabled", arm.label)

    def _let_the_hand_move(self) -> None:
        arm = self._arm
        with arm.lock:
            arm.freeze()
            arm.script = scripted_hand(arm.q, arm.sim_time) if self._motion == "script" else None

    @property
    def torque_mode(self) -> TorqueMode:
        return self._torque_mode

    @classmethod
    def _supported_torque_mode(cls, mode: TorqueMode | str) -> TorqueMode:
        supported = sorted(m.value for m in cls.SUPPORTED_TORQUE_MODES)
        try:
            mode = TorqueMode(mode)
        except ValueError as exc:
            raise UnsupportedTorqueModeError(f"Unknown torque mode {mode!r}. Supported: {supported}.") from exc
        if mode not in cls.SUPPORTED_TORQUE_MODES:
            raise UnsupportedTorqueModeError(f"SO-101 leader does not support {mode.value}. Supported: {supported}.")
        return mode

    def set_torque_mode(self, mode: TorqueMode | str) -> bool:
        mode = self._supported_torque_mode(mode)
        self._arm.check()
        arm = self._arm
        with arm.lock:
            if mode == TorqueMode.OFF:
                arm.torque_on = False
                self._torque_mode = mode
                self._last_asked_goal, self._last_cut_deg = None, 0.0
                self._let_the_hand_move()
            else:
                arm.script = None
                arm.freeze()
                arm.torque_on = True
                self._torque_mode = mode
        logger.info("%s torque_mode -> %s", arm.label, mode.value)
        return True

    def get_joint_positions(self) -> list[float]:
        """Return the 5 arm joint positions in radians (gripper excluded)."""
        self._arm.check()
        return self._arm.joints_rad()

    def get_telemetry(self) -> TelemetryFrame:
        self._arm.check()
        now = time.monotonic()
        extra = None
        if self._last_extra_at is None or now - self._last_extra_at >= EXTRA_INTERVAL_S:
            extra = dict(LEADER_EXTRA)
            self._last_extra_at = now
        return telemetry_frame(self._arm, "sim_so101_leader", extra)

    def gripper_get_width(self) -> float:
        """Return normalised gripper opening (0.0 = closed, 1.0 = fully open)."""
        self._arm.check()
        with self._arm.lock:
            return float(self._arm.gripper)

    def move_joints(self, joints: list[float], speed: float = 0.5) -> bool:
        """Move the 5 arm joints (radians) to ``joints``. Only in HOLD or TRACK.

        Paced as on the real leader: a target more than 3 degrees away blocks until the arm is there (True), or
        returns False on a stop or an arm that can't follow. A nearer target is one goal, set once.
        """
        stop_count = self._stop_count
        arm = self._arm
        arm.check()
        self._require_position_control_mode()
        if len(joints) != ARM_DOFS:
            raise ValueError(f"move_joints expects {ARM_DOFS} arm joint values, got {len(joints)}")
        # Without this check, infinity is clamped to a joint limit and sent.
        require_finite(joints, "move_joints: joints")
        with arm.lock:
            start = arm.q.copy() if self._last_asked_goal is None else self._last_asked_goal.copy()
        plan = pacing.waypoints(start, clamp_joints(np.degrees(np.asarray(joints, dtype=float))), speed)
        if len(plan) == 1:
            return self._send(np.radians(plan[0]), None)
        if stream_plan(
            arm, [np.radians(q) for q in plan], 1.0 / pacing.RATE_HZ, lambda: self._stop_count != stop_count,
            lambda q: self._send(q, None, stop_count), "SO101 sim leader", move="move_joints",
            cut=lambda: self._last_cut_deg,
        ):
            return True
        with arm.lock:
            self._last_asked_goal = None
        return False

    def move_to_home(self) -> bool:
        return self.move_joints(HOME_JOINT_POSITIONS_RAD)

    def move_to_pose(
        self,
        position: tuple[float, float, float],
        orientation: tuple[float, float, float, float] | None = None,
        speed: float = _MOVE_DEFAULT_SPEED_MPS,
    ) -> bool:
        """Drive the leader to a Cartesian target, planned as on the simulated follower. Only in HOLD or TRACK.

        Returns False when the target is out of reach, on a stop, or when the arm can't follow.
        """
        self._arm.check()
        self._require_position_control_mode()
        stop_count = self._stop_count
        planned = _plan_move(
            sim_kinematics(), self._kin_lock, np.array(self._arm.joints_rad()), position, orientation, speed,
            "SO101 sim leader",
        )
        if planned is None:
            return False
        plan, waypoint_period_s = planned
        return stream_plan(self._arm, plan, waypoint_period_s, lambda: self._stop_count != stop_count,
                           lambda q: self._send(q, None, stop_count), "SO101 sim leader",
                           cut=lambda: self._last_cut_deg)

    def get_end_effector_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Forward kinematics on the current joints: ``(xyz_m, quat_xyzw)``. A read: works in every mode."""
        from monorobot.hal.kinematics import xyz_quat_from_pose

        self._arm.check()
        kin = sim_kinematics()
        with self._kin_lock:
            return xyz_quat_from_pose(kin.fk(self._arm.joints_rad()))

    def gripper_open(self, width: float | None = None) -> bool:
        return self._set_gripper(1.0)

    def gripper_close(self, force: float = 10.0) -> bool:
        return self._set_gripper(0.0)

    @property
    def cut_goals(self) -> int:
        return self._cuts.count

    def _set_gripper(self, opening: float) -> bool:
        self._arm.check()
        self._require_position_control_mode()
        with self._arm.lock:
            here = [math.radians(v) for v in self._arm.q]
        return self._send(np.array(here), opening)

    def _send(self, joints_rad: np.ndarray, gripper: float | None, stop_count: int | None = None) -> bool:
        """Set a new goal, each joint cut to ``pacing.MAX_LEAD_DEG`` from where the arm is.

        With ``stop_count``, nothing is set and the result is False if a stop came since. Raises
        ``UnsupportedTorqueModeError`` if torque is off by then.
        """
        require_finite(joints_rad, "sim leader goal")
        if gripper is not None:
            require_finite(gripper, "sim leader gripper goal")
        arm = self._arm
        note = None
        with arm.lock:
            if stop_count is not None and self._stop_count != stop_count:
                return False
            arm.check()
            # Again under the lock: an emergency_stop() on another thread may have cut torque.
            self._require_position_control_mode()
            arm.advance()
            asked = clamp_joints(np.degrees(joints_rad))
            goal, self._last_cut_deg = pacing.cap_lead(asked, arm.q, self._arm_caps)
            if self._last_cut_deg > 0.0:
                note = self._cuts.note(float(np.max(np.abs(asked - arm.q))), pacing.MAX_LEAD_DEG)
            arm.set_goal(goal, gripper)
            self._last_asked_goal = asked
        if note is not None:
            logger.warning("%s", note)
        return True

"""Simulated SO-101 follower: stands in for ``hf_so101_follower`` with no lerobot, no serial port and ikpy for IK.

It also counts in ``big_goals`` each single goal more than ``BIG_GOAL_DEG`` from the present pose.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from monorobot.hal import pacing
from monorobot.hal.adapters.hf_so101.follower import (
    _MOVE_DEFAULT_SPEED_MPS,
    _MOVE_STREAM_RATE_HZ,
    _URDF_PATH,
    _URDF_TARGET_FRAME,
    ARM_DOFS,
    ARM_MOTOR_NAMES,
    CONNECT_MODES,
    EXTRA_INTERVAL_S,
    GRIPPER_OPEN_LEROBOT,
    HOME_JOINT_POSITIONS_RAD,
    REST_SPEED_DEG_S,
    ConnectMode,
    OnExit,
    SO101FollowerAdapter,
    _cut_joint,
    _GoalCuts,
    _HoldLines,
    _joint_path,
    _lead_caps,
    _max_relative_target,
    _new_holds,
    _on_exit,
    _plan_move,
    at_rest,
    connect_mode_value,
    require_finite,
    rest_pose_value,
    rest_target,
)
from monorobot.hal.adapters.sim_so101._arm import SimArm, SimStateError, clamp_joints, unanswered
from monorobot.hal.base import ArmRobot
from monorobot.hal.hold import HoldsAtStop
from monorobot.hal.protocol import TelemetryFrame

logger = logging.getLogger(__name__)

# A single goal further than this from the present pose, on any joint, is a jump on a real arm.
BIG_GOAL_DEG = 20.0

FOLLOWER_EXTRA: dict[str, float] = {"supply_v": 12.0, "max_temp_c": 30.0}

__all__ = [
    "BIG_GOAL_DEG",
    "CONNECT_MODES",
    "EXTRA_INTERVAL_S",
    "FOLLOWER_EXTRA",
    "ConnectMode",
    "SimSO101FollowerAdapter",
    "catch_up",
    "connect_mode_value",
    "default_pose",
    "rest_pose_value",
    "rest_target",
    "sim_kinematics",
    "stream_plan",
    "telemetry_frame",
]

_kinematics: Any | None = None
_kinematics_lock = threading.Lock()


def sim_kinematics() -> Any:
    global _kinematics
    with _kinematics_lock:
        if _kinematics is None:
            from monorobot.hal.kinematics import URDFChainKinematics

            _kinematics = URDFChainKinematics(_URDF_PATH, ARM_MOTOR_NAMES, target_frame=_URDF_TARGET_FRAME)
        return _kinematics


def default_pose(rest_pose_deg: np.ndarray | None) -> np.ndarray:
    return rest_target(np.zeros(ARM_DOFS), rest_pose_deg)


def telemetry_frame(arm: SimArm, robot: str, extra: dict[str, float] | None) -> TelemetryFrame:
    from monorobot.hal.kinematics import xyz_quat_from_pose

    with arm.lock:
        joints = [math.radians(v) for v in arm.q]
        opening = arm.gripper
        moving = arm.moving
    try:
        pos, quat = xyz_quat_from_pose(sim_kinematics().fk(joints))
        pose = [*pos.tolist(), *quat.tolist()]
    except Exception as exc:  # noqa: BLE001 - a frame without a pose beats no frame
        logger.debug("%s telemetry FK unavailable, using identity: %s", robot, exc)
        pose = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    return TelemetryFrame(
        ts=time.time(), robot=robot, joints=joints, pose=pose,
        # TelemetryFrame counts the gripper 0.0 open, 1.0 closed.
        gripper=1.0 - opening,
        is_moving=moving, extra=extra,
    )


class SimSO101FollowerAdapter(ArmRobot, HoldsAtStop):
    """Simulated SO-ARM101 follower arm, taking the real follower's settings.

    ``port`` and the calibration settings are accepted and ignored. ``robot_id`` names the state file
    ``<state_dir>/<robot_id>.json`` (``robot_id`` defaults to ``sim_so101_follower``, as a real arm's id defaults to
    its type; ``state_dir`` to ``~/.monorobot/sim``). ``time_scale`` is for tests:
    how much faster than real time the arm moves.
    """

    SIMULATED = True
    STANDS_IN_FOR = "hf_so101_follower"
    START_POSE_DEG: ClassVar[tuple[float, ...]] = tuple(float(v) for v in default_pose(None))

    CAPABILITIES = SO101FollowerAdapter.CAPABILITIES

    DISCONNECT_TIMEOUT_S: float = 12.0
    RPC_TIMEOUT_S: float = SO101FollowerAdapter.RPC_TIMEOUT_S
    # Declared on this class itself: build_proxy_class reads only the class's own __dict__.
    HOLDS_WHEN_LATCHED: ClassVar[bool] = True

    def __init__(
        self,
        robot_id: str | None = None,
        *,
        state_dir: str | Path | None = None,
        on_exit: OnExit = "rest",
        connect_mode: ConnectMode = "configure",
        rest_pose_deg: list[float] | None = None,
        time_scale: float = 1.0,
        port: str | None = None,
        calibrate_on_connect: bool = True,
        require_calibration: bool = True,
        calibration_path: str | Path | None = None,
        use_default_calibration: bool = False,
        max_relative_target: float | dict[str, float] | None = None,
    ) -> None:
        super().__init__()
        self._on_exit = _on_exit(on_exit)
        self._connect_mode = connect_mode_value(connect_mode)
        self._rest_pose_deg = rest_pose_value(rest_pose_deg)
        if robot_id is None:  # As a real arm's id defaults to its type.
            robot_id = "sim_so101_follower"
        self._arm = SimArm(
            slug="sim_so101_follower", label="Simulated SO-101 follower", robot_id=robot_id,
            state_dir=state_dir, time_scale=time_scale, start_pose_deg=default_pose(self._rest_pose_deg),
        )
        self._stop_count = 0
        self._stops_at_last_send = 0
        self._latched = False
        self._last_extra_at: float | None = None
        self._kin_lock = threading.Lock()
        relative = _max_relative_target(max_relative_target)
        arm_caps, gripper_cap = _lead_caps(relative)
        self._arm_caps = arm_caps
        self._teleop_arm_caps, _ = _lead_caps(relative, most=pacing.TELEOP_MAX_LEAD_DEG)
        self._gripper_cap = None if gripper_cap is None else gripper_cap / GRIPPER_OPEN_LEROBOT
        self._last_cut_deg = 0.0
        self._cuts = _GoalCuts("sim")
        self._teleop_cuts = _GoalCuts("sim")
        self._teleop: pacing.TeleopStream | None = None
        self._holds_said: np.ndarray | None = None
        self._holds = _HoldLines("sim")
        self.big_goals = 0
        self.exit_effect: str | None = None
        self._freeze_failure: str | None = None
        self.motors_unreachable = False

    def _do_connect(self) -> bool:
        arm = self._arm
        with arm.lock:
            self._teleop = None
        try:
            state = arm.load()
        except SimStateError as exc:
            logger.error("%s", exc)
            return False
        if state is not None and state.get("connected") is False:
            logger.error("%s %s is unplugged (simulated); plug it in first.", arm.label, arm.robot_id)
            return False
        self._freeze_failure = None
        self.motors_unreachable = state is not None and state.get("powered") is False
        if self.motors_unreachable:
            # lerobot's motor check on a real arm whose supply is off: the port opens, no motor answers.
            logger.error("%s %s: connect failed: Missing motor IDs 1, 2, 3, 4, 5, 6 (simulated: its motors' power "
                         "is off). Switch its power on.", arm.label, arm.robot_id)
            return False
        if self._connect_mode == "configure" and arm.held:
            logger.info("%s: found the arm holding; taking over without letting go", arm.label)
        with arm.lock:
            arm.torque_on = True
            arm.held = False
            arm.goal = arm.q.copy()
            arm.gripper_goal = arm.gripper
        self._stops_at_last_send = self._stop_count
        try:
            arm.write()
        except OSError as exc:
            logger.error("%s: could not write %s: %s", arm.label, arm.path, exc)
            return False
        arm.start()
        try:
            # Loaded now so the first telemetry frame is not held up.
            sim_kinematics()
        except Exception as exc:  # noqa: BLE001
            logger.warning("%s: no FK/IK (%s); poses read as the identity and move_to_pose fails.", arm.label, exc)
        logger.info("%s connected (id=%s, connect_mode=%s)", arm.label, arm.robot_id, self._connect_mode)
        return True

    def _do_disconnect(self) -> None:
        arm = self._arm
        if not arm.session:
            return
        unplugged = arm.unplugged
        keep_torque = arm.torque_on if unplugged else self._finish_for_exit()
        unpowered = arm.unpowered
        with arm.lock:
            if not unplugged:
                # Checked again under the lock a stop's freeze takes, so a stop after the fold's last check still holds.
                keep_torque = keep_torque or self._stopped_since_last_command()
                if unpowered:
                    self.exit_effect = "unreachable" if keep_torque else None
                else:
                    self.exit_effect = "hold" if keep_torque else ("release" if self._on_exit == "release" else "rest")
            # A motor with no power holds nothing.
            arm.torque_on = keep_torque and not unpowered
            arm.held = keep_torque and not unpowered
            arm.goal = arm.q.copy()
            self._teleop = None
        if unpowered and not unplugged and keep_torque:
            logger.warning(
                "%s: its motors don't answer (%s), so whether the arm still holds can't be told. Support the arm, "
                "then check its power supply and its cable.", arm.label, self._freeze_failure or "Operation timed out",
            )
        arm.stop()

    def _stopped_since_last_command(self) -> bool:
        return self._latched or (self._on_exit == "rest" and self._stop_count != self._stops_at_last_send)

    def _finish_for_exit(self) -> bool:
        """Do what ``on_exit`` asks; True to keep torque on."""
        if self._latched:
            logger.warning("%s: stopped by the user, so the arm holds where it stopped, with torque on.",
                           self._arm.label)
            return True
        if self._on_exit == "release":
            return False
        if self._on_exit == "hold":
            logger.info("%s holds its pose with torque on (on_exit='hold').", self._arm.label)
            return True
        # One read for both the check and the fold's snapshot: two reads would leave a gap a stop could fall into.
        stops = self._stop_count
        if stops != self._stops_at_last_send:
            logger.warning(
                "%s: the last command was an emergency stop, so the arm holds where it stopped, "
                "with torque on, instead of moving to rest.", self._arm.label,
            )
            return True
        label = self._arm.label
        try:
            if self._move_to_rest(stops):
                logger.info("%s at rest; turning torque off.", label)
                return False
        except Exception:  # noqa: BLE001 - unplugged mid-fold, or a bug: hold rather than drop
            logger.exception("%s: the move to rest failed; holding with torque on.", label)
            return True
        if self._latched or self._stop_count != stops:
            logger.warning("%s: emergency stop during the move to rest; holding there with torque on.", label)
        else:
            logger.warning(
                "%s: the arm could not follow the move to rest (blocked, or too slow), so it holds where it is, "
                "with torque on, instead of letting go short of rest.", label,
            )
        return True

    def _move_to_rest(self, stop_count: int) -> bool:
        """Fold slowly to the rest pose; True only with every joint at rest."""
        arm = self._arm
        with arm.lock:
            if self._latched or self._stop_count != stop_count:
                return False
            start = arm.q.copy()
        target = rest_target(start, self._rest_pose_deg)
        plan = [np.radians(q) for q in _joint_path(start, target, REST_SPEED_DEG_S / _MOVE_STREAM_RATE_HZ)]
        stopped = lambda: self._latched or self._stop_count != stop_count  # noqa: E731
        try:
            if not stream_plan(arm, plan, 1.0 / _MOVE_STREAM_RATE_HZ, stopped,
                               lambda q: self._send(q, None, stop_count), "SO101 sim", move="move to rest",
                               cut=lambda: self._last_cut_deg):
                return False
            # A stop's freeze puts the goal where the arm is, so a late stop reads as a fold done: check again.
            with arm.lock:
                if stopped():
                    return False
                arm.advance()
                measured = arm.q.copy()
            return at_rest(target, measured, "SO101 sim")
        finally:
            arm.freeze()

    def is_connected(self) -> bool:
        return self._arm.session and not self._arm.unplugged

    def _stop_and_latch(self) -> None:
        """Latch, then stop: no goal is sent after, even by a command on its way, and ``disconnect()`` holds.

        There is no unlatch.
        """
        self._latched = True
        self.emergency_stop()

    def emergency_stop(self) -> None:
        """Freeze the arm where it is, with torque left on."""
        # Counted first, so a running move sees it at once.
        self._stop_count += 1
        arm = self._arm
        # The freeze comes last, after any command that passed its stop check.
        with arm.lock:
            self._teleop = None
            if not arm.session:
                return
            if arm.unplugged:
                logger.warning("%s emergency stop: the arm is unplugged; its servos keep their last goal.", arm.label)
                return
            if arm.unpowered:
                self._freeze_failure = unanswered(arm.label)
                logger.error("%s emergency_stop failed: %s", arm.label, self._freeze_failure)
                return
            self._freeze_failure = None
            arm.freeze()
            arm.held = True
        arm.write_soon()
        logger.warning("%s emergency stop: frozen at current pose", arm.label)

    def get_joint_positions(self) -> list[float]:
        """Return the 5 arm joint positions in radians (gripper excluded)."""
        self._arm.check()
        return self._arm.joints_rad()

    def get_telemetry(self) -> TelemetryFrame:
        """Return a TelemetryFrame, with ``extra`` (supply volts, hottest motor) about once a second."""
        self._arm.check()
        now = time.monotonic()
        extra = None
        if self._last_extra_at is None or now - self._last_extra_at >= EXTRA_INTERVAL_S:
            extra = dict(FOLLOWER_EXTRA)
            self._last_extra_at = now
        return telemetry_frame(self._arm, "sim_so101_follower", extra)

    def move_to_pose(
        self,
        position: tuple[float, float, float],
        orientation: tuple[float, float, float, float] | None = None,
        speed: float = _MOVE_DEFAULT_SPEED_MPS,
    ) -> bool:
        """Move the end effector to a Cartesian target along a straight line.

        Returns False, with the arm unmoved, when a waypoint is out of reach, and False when a stop cuts in.
        """
        self._arm.check()
        stop_count = self._stop_count
        planned = _plan_move(
            sim_kinematics(), self._kin_lock, np.array(self._arm.joints_rad()), position, orientation, speed,
            "SO101 sim",
        )
        if planned is None:
            return False
        plan, waypoint_period_s = planned
        return stream_plan(self._arm, plan, waypoint_period_s, lambda: self._stop_count != stop_count,
                           lambda q: self._send(q, None, stop_count), "SO101 sim", cut=lambda: self._last_cut_deg)

    def move_joints(self, joints: list[float], speed: float = 0.5) -> bool:
        """Move the 5 arm joints (radians, ``ARM_MOTOR_NAMES`` order) to ``joints``; the gripper stays put.

        Paced by ``hal.pacing`` in simulated time: a target more than 3 degrees away blocks until the arm is there
        (True) or a stop cuts in (False).
        """
        stop_count = self._stop_count
        arm = self._arm
        arm.check()
        if len(joints) != ARM_DOFS:
            raise ValueError(f"move_joints expects {ARM_DOFS} values (arm joints only), got {len(joints)}")
        # Without this check, infinity is clamped to a joint limit and sent.
        require_finite(joints, "move_joints: joints")
        with arm.lock:
            if self._teleop is not None:
                arm.advance()
                start = arm.q.copy()
            else:
                start = arm.goal.copy()
        plan = pacing.waypoints(start, clamp_joints(np.degrees(np.asarray(joints, dtype=float))), speed)
        stopped = lambda: self._stop_count != stop_count  # noqa: E731
        send = lambda q: self._send(q, None, stop_count)  # noqa: E731
        if len(plan) == 1:
            goal = np.radians(plan[0])
            period = 1.0 / pacing.RATE_HZ / arm.time_scale
            return send(goal) and catch_up(arm, goal, period, stopped, send, lambda: self._last_cut_deg,
                                           "SO101 sim", "move_joints")
        return stream_plan(
            arm, [np.radians(q) for q in plan], 1.0 / pacing.RATE_HZ, stopped, send, "SO101 sim",
            move="move_joints", cut=lambda: self._last_cut_deg,
        )

    def move_to_home(self) -> bool:
        return self.move_joints(HOME_JOINT_POSITIONS_RAD)

    def get_end_effector_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Forward kinematics on the current joints: ``(xyz_m, quat_xyzw)`` in the base frame."""
        from monorobot.hal.kinematics import xyz_quat_from_pose

        self._arm.check()
        kin = sim_kinematics()
        with self._kin_lock:
            return xyz_quat_from_pose(kin.fk(self._arm.joints_rad()))

    def gripper_open(self, width: float | None = None) -> bool:
        """Open the gripper fully; ``width`` is ignored, as on the real follower."""
        return self._set_gripper(1.0)

    def gripper_close(self, force: float = 10.0) -> bool:
        """Close the gripper; ``force`` is ignored, as on the real follower."""
        return self._set_gripper(0.0)

    def gripper_get_width(self) -> float:
        self._arm.check()
        with self._arm.lock:
            return float(self._arm.gripper)

    def send_teleop_action(self, arm_joints_rad: list[float], gripper_width: float) -> bool:
        """Command the 5 arm joints (radians) and the gripper (0.0 closed to 1.0 open) in one step.

        Goals are cut by ``pacing.teleop_caps``.
        """
        stop_count = self._stop_count
        self._arm.check()
        if len(arm_joints_rad) != ARM_DOFS:
            raise ValueError(
                f"send_teleop_action expects {ARM_DOFS} arm joint values, got {len(arm_joints_rad)}"
            )
        require_finite(arm_joints_rad, "send_teleop_action: arm_joints_rad")
        # False for NaN too.
        if not 0.0 <= gripper_width <= 1.0:
            raise ValueError(f"gripper_width must be in [0.0, 1.0], got {gripper_width}")
        return self._send(np.array(arm_joints_rad, dtype=float), gripper_width, stop_count, teleop=True)

    def _set_gripper(self, opening: float) -> bool:
        stop_count = self._stop_count
        self._arm.check()
        with self._arm.lock:
            here = [math.radians(v) for v in self._arm.q]
        return self._send(np.array(here), opening, stop_count)

    @property
    def cut_goals(self) -> int:
        return self._cuts.count + self._teleop_cuts.count

    def _send(self, joints_rad: np.ndarray, gripper: float | None, stop_count: int, *, teleop: bool = False) -> bool:
        """Set a goal cut to its lead cap from where the arm is; False, with nothing set, after a stop."""
        require_finite(joints_rad, "sim goal")
        if gripper is not None:
            require_finite(gripper, "sim gripper goal")
        arm = self._arm
        note = None
        with arm.lock:
            if self._latched or self._stop_count != stop_count:
                return False
            arm.check()
            arm.advance()
            # A real servo given a goal past its range stalls at the end stop; the sim clamps before the stream rules.
            asked = clamp_joints(np.degrees(joints_rad))
            caps, decided = self._arm_caps, None
            if teleop:
                decided = pacing.teleop_caps(self._teleop, asked, arm.q, self._arm_caps, self._teleop_arm_caps)
                caps = decided.caps
            goal, self._last_cut_deg = pacing.cap_lead(asked, arm.q, caps)
            if self._last_cut_deg > 0.0:
                away, most = _cut_joint(asked, arm.q, caps)
                note = (self._teleop_cuts if most > pacing.MAX_LEAD_DEG else self._cuts).note(away, most)
            if decided is not None:
                said = self._holds_said if self._teleop is not None else None
                new, self._holds_said = _new_holds(decided, asked, arm.q, said)
                holds = self._holds.note(new) if new else []
                if holds:
                    note = "\n".join([*holds, *([note] if note else [])])
            self._teleop = pacing.next_stream(asked, goal, arm.q, decided) if decided is not None else None
            if gripper is not None and self._gripper_cap is not None:
                gripper = float(pacing.cap_lead([gripper], [arm.gripper], self._gripper_cap)[0][0])
            jump = float(np.max(np.abs(goal - arm.q)))
            arm.set_goal(goal, gripper)
            self._stops_at_last_send = stop_count
            arm.held = False
            if jump > BIG_GOAL_DEG:
                self.big_goals += 1
        for line in note.split("\n") if note else ():
            logger.warning("%s", line)
        if jump > BIG_GOAL_DEG:
            logger.warning("sim: single goal %d degrees from present; a real SO-101 jumps there at full speed",
                           round(jump))
        return True


def stream_plan(
    arm: SimArm,
    plan: list[np.ndarray],
    waypoint_period_s: float,
    stopped: Callable[[], bool],
    send: Callable[[np.ndarray], bool],
    label: str,
    move: str = "move_to_pose",
    cut: Callable[[], float] | None = None,
) -> bool:
    """Send a planned move (radians) one waypoint per period of simulated time, then wait until the arm is there."""
    period = waypoint_period_s / arm.time_scale
    for i, q in enumerate(plan):
        t0 = time.monotonic()
        if not send(q):
            logger.warning(
                "%s %s: emergency stop after %d/%d waypoints; move abandoned.", label, move, i, len(plan),
            )
            return False
        elapsed = time.monotonic() - t0
        if elapsed < period:
            time.sleep(period - elapsed)
    if cut is not None and not catch_up(arm, plan[-1], period, stopped, send, cut, label, move):
        return False
    if not arm.wait_until_reached(stopped, timeout_s=2.0 + arm.travel_time_s(np.degrees(plan[-1]), 180.0)):
        logger.warning("%s %s: stopped before the target; move abandoned.", label, move)
        return False
    return True


def catch_up(arm: SimArm, goal: np.ndarray, period_s: float, stopped: Callable[[], bool],
             send: Callable[[np.ndarray], bool], cut: Callable[[], float], label: str, move: str) -> bool:
    """Resend ``goal`` (radians) once a period while the last goal sent was cut short.

    False on a stop, or when it is still cut after ``pacing.CATCH_UP_S`` of simulated time.
    """
    deadline = time.monotonic() + pacing.CATCH_UP_S / arm.time_scale
    while (short := cut()) > 0.0:
        if time.monotonic() >= deadline:
            logger.warning(
                "%s %s: after %g s the arm still trails its target by %.0f degrees more than a goal may "
                "lead it; is it blocked? Move abandoned.", label, move, pacing.CATCH_UP_S, short,
            )
            return False
        time.sleep(period_s)
        if stopped() or not send(goal):
            logger.warning("%s %s: emergency stop while the arm caught up; move abandoned.", label, move)
            return False
    return True

"""The Rainbow Robotics RB-Y1 A (two wheels) and M (mecanum wheels), over the network through the maker's rby1-sdk.

Preview: not yet run on a real robot. The RB-Y1 weighs about 131 kg: keep its hardware E-stop within reach.
Connect only reads. The driver never powers the robot, switches servos, resets faults, touches brakes, or moves the
torso.
Not confirmed on a real robot: that an arm command with no torso part leaves the torso still, and what the robot does
after a stop (holds with its servos, or brakes).
"""

from __future__ import annotations

import logging
import math
import re
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from monorobot.hal.base import ManipulatorMixin, WheeledHumanoidRobot
from monorobot.hal.limits import tighter, urdf_joint_limits, urdf_velocity_limits
from monorobot.hal.protocol import TelemetryFrame

logger = logging.getLogger(__name__)

SDK_VERSION = "0.10.1"
SDK_COMMIT = "300a585c297d1bdf8554312c3a1659610a9823f5"
DESCRIPTION = Path(__file__).resolve().parent / "description"
PORT = 50051
SIDES = ("left", "right")
ARM_JOINTS: dict[str, tuple[str, ...]] = {side: tuple(f"{side}_arm_{i}" for i in range(7)) for side in SIDES}
# Yaw (about z), then pitch (about y).
HEAD_JOINTS = ("head_0", "head_1")
TORSO_JOINTS = tuple(f"torso_{i}" for i in range(6))
READY_WORDS = "ready the robot with the owner's checklist (scripts/check_rby1.py); an app never powers it on"
NOT_INSTALLED = ("rby1-sdk is not installed. Install monorobot's rainbow_rby1 extra: rby1-sdk 0.10.1 has wheels for "
                 "macOS 14 or later on Apple silicon and Linux x86_64 and aarch64 (Ubuntu 22.04 or later), on "
                 "Python 3.12 or 3.13 only")

# The maker's URDFs of each model, oldest first; the joint limits are the tightest across them all.
VERSION_FILES: dict[str, tuple[str, ...]] = {
    "A": ("rby1a_v1.0_joints.urdf", "rby1a_v1.1_joints.urdf", "rby1a_v1.2_joints.urdf"),
    "M": ("rby1m_v1.0_joints.urdf", "rby1m_v1.1_joints.urdf", "rby1m_v1.2_joints.urdf", "rby1m_v1.3_joints.urdf"),
}
POSE_FILES: dict[str, str] = {"A": "rby1a_v1.2_upper.urdf", "M": "rby1m_v1.2_upper.urdf"}
TORSO_FILES: dict[str, str] = {"A": "rby1a_v1.2_joints.urdf", "M": "rby1m_v1.2_joints.urdf"}
POSE_VERSION = (1, 2)

ARM_SPEED_SHARE = 0.5
TIP_SPEED_CAP_M_S = 0.25
BASE_SPEED_M_S = 0.3
BASE_YAW_RAD_S = 0.5
# The SDK ramps a base command over its minimum time, then holds the speed for its control hold time: the base
# stops by itself BASE_HOLD_S after the last command.
BASE_RAMP_S = 0.3
BASE_KEEP_S = 0.7
BASE_HOLD_S = BASE_RAMP_S + BASE_KEEP_S
BASE_MARGIN_S = 0.5
STOP_BASE_RAMP_S = 0.5
NAVIGATE_SPEED_M_S = 0.2
NAVIGATE_YAW_RAD_S = 0.4
NAVIGATE_MAX_M = 3.0
NAVIGATE_TICK_S = 0.5
FLOOR_CLEARANCE_M = 0.15
POSE_TOLERANCE_M = 0.005
POSE_TOLERANCE_RAD = 0.05
TIP_SAMPLES = 32
# Assumed, not confirmed: the robot's speed profile peaks at no more than twice its mean speed.
PROFILE_PEAK = 2.0
MIN_MOVE_S = 0.2
MAX_MOVE_S = 60.0
LONGEST_WAIT_S = 1.5 * MAX_MOVE_S + 5.0
POLL_S = 0.02
CONNECT_TRIES = 3
CONNECT_TRY_MS = 1000
STOP_JOIN_S = 2.0
# The maker's stop example sends priority 1; every command here, the stop's too, uses it.
PRIORITY = 1


def _limits(model: str, joints: Sequence[str]) -> tuple[tuple[float, float], ...]:
    found: tuple[tuple[float, float], ...] | None = None
    for name in VERSION_FILES[model]:
        these = urdf_joint_limits(DESCRIPTION / name, list(joints))
        found = these if found is None else tighter(found, these)
    assert found is not None
    return found


def _speed_caps(model: str, joints: Sequence[str]) -> tuple[float, ...]:
    speeds = [urdf_velocity_limits(DESCRIPTION / name, list(joints)) for name in VERSION_FILES[model]]
    return tuple(ARM_SPEED_SHARE * min(column) for column in zip(*speeds, strict=True))


def _capabilities(model: str, vy: tuple[float, float]) -> dict[str, Any]:
    arms = {side: _limits(model, ARM_JOINTS[side]) for side in SIDES}
    head = _limits(model, HEAD_JOINTS)
    return {
        "kind": "humanoid",
        "dof": 14,
        "has_gripper": False,
        "position_feedback": True,
        # In the frame of link_torso_5, where an arm reaches 0.93 m. The driver checks the floor itself, not min_z_m.
        "max_reach_m": 1.0,
        "min_z_m": -1.0,
        "joint_limits_lo": [lo for side in SIDES for lo, _ in arms[side]],
        "joint_limits_hi": [hi for side in SIDES for _, hi in arms[side]],
        "arms": {side: {"joint_limits_lo": [lo for lo, _ in arms[side]],
                        "joint_limits_hi": [hi for _, hi in arms[side]]} for side in SIDES},
        "main_arm": "left",
        "max_base_speed_m_s": BASE_SPEED_M_S,
        "max_vyaw_rad_s": BASE_YAW_RAD_S,
        "extras": {
            "robot_model": f"RB-Y1 {model}",
            "base": {"vx": [-BASE_SPEED_M_S, BASE_SPEED_M_S], "vy": list(vy),
                     "vyaw": [-BASE_YAW_RAD_S, BASE_YAW_RAD_S], "navigate_m": [0.0, NAVIGATE_MAX_M]},
            "head": {"yaw": list(head[0]), "pitch": list(head[1])},
            "head_speed_rad_s": list(_speed_caps(model, HEAD_JOINTS)),
            "arm_speed_rad_s": {side: list(_speed_caps(model, ARM_JOINTS[side])) for side in SIDES},
            "tip_speed_cap_m_s": TIP_SPEED_CAP_M_S,
            "pose_frame": "link_torso_5",
            "torso": "never moved",
            "grippers": "not in this version",
        },
    }


def _finite(values: Any, count: int, what: str) -> list[float]:
    try:
        out = [float(v) for v in values]
    except (TypeError, ValueError):
        raise ValueError(f"{what} must be {count} numbers") from None
    if len(out) != count:
        raise ValueError(f"{what} must be {count} numbers, not {len(out)}")
    if not all(math.isfinite(v) for v in out):
        raise ValueError(f"{what} holds a number that is not finite: {out}")
    return out


def _fraction(value: Any, what: str = "speed") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) \
            or not 0.0 < value <= 1.0:
        raise ValueError(f"{what} must be a number above 0 and at most 1, not {value!r}")
    return float(value)


def _number(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{what} must be a finite number, not {value!r}")
    return float(value)


def model_letter(name: Any) -> str | None:
    """The model letter in a model name the robot reports (``"A"``, ``"RBY1_A"``, ``"RB-Y1 M"``), or None."""
    text = re.sub(r"[^A-Z0-9]", "", str(name or "").upper())
    if text.startswith("RBY1"):
        text = text[4:]
    return text if text in ("A", "M", "UB") else None


def model_version(text: Any) -> tuple[int, int] | None:
    """The (major, minor) of a model version the robot reports (``"1.2"``, ``"v1.2"``, ``"1.2.0"``), or None."""
    found = re.match(r"^\s*[vV]?(\d+)\.(\d+)", str(text or ""))
    return (int(found.group(1)), int(found.group(2))) if found else None


def joint_seconds(start: Sequence[float], goal: Sequence[float], caps: Sequence[float]) -> float:
    return max(abs(b - a) / cap for a, b, cap in zip(start, goal, caps, strict=True))


def tip_seconds(tip: Callable[[np.ndarray], np.ndarray], start: Sequence[float], goal: Sequence[float],
                speed: float) -> float:
    """The shortest time for a joint move whose tip, sampled along the straight line in joint space, stays under
    ``speed`` m/s."""
    q0, q1 = np.asarray(start, dtype=float), np.asarray(goal, dtype=float)
    points = [tip(q0 + s * (q1 - q0)) for s in np.linspace(0.0, 1.0, TIP_SAMPLES + 1)]
    steepest = max(float(np.linalg.norm(b - a)) for a, b in zip(points, points[1:])) * TIP_SAMPLES
    return PROFILE_PEAK * steepest / speed


class _Kinematics:
    def __init__(self, model: str, arm_limits: dict[str, tuple[tuple[float, float], ...]]) -> None:
        from monorobot.hal.kinematics import URDFChainKinematics

        self.arms = {side: URDFChainKinematics(DESCRIPTION / POSE_FILES[model], ARM_JOINTS[side],
                                               target_frame=f"ee_{side}", joint_limits_rad=arm_limits[side])
                     for side in SIDES}
        self.torso = URDFChainKinematics(DESCRIPTION / TORSO_FILES[model], TORSO_JOINTS, target_frame="link_torso_5")


_kinematics: dict[str, _Kinematics] = {}
_kinematics_lock = threading.Lock()


class _RBY1Base(WheeledHumanoidRobot):
    SLUG: ClassVar[str] = ""
    MODEL: ClassVar[str] = ""
    SDK_MODEL: ClassVar[str] = ""
    CAPABILITIES: ClassVar[dict[str, Any]] = {}
    READY_TIMEOUT_S = 30.0
    DISCONNECT_TIMEOUT_S = 5.0
    RPC_TIMEOUT_S = LONGEST_WAIT_S + 30.0
    TELEMETRY_HZ = 20.0

    def __init__(self, host: str) -> None:
        """``host``: the robot's address, with no port (the maker's examples use 192.168.30.1)."""
        super().__init__()
        if not isinstance(host, str) or not host.strip() or ":" in host.strip():
            raise ValueError(f"{self.MODEL} needs the robot's address as host, with no port (the SDK's port, "
                             f"{PORT}, is fixed), not {host!r}")
        self.host = host.strip()
        self._rby: Any = None
        self._robot: Any = None
        self._index: dict[str, list[int]] = {}
        self._brakes: list[str] = []
        self._version: tuple[int, int] | None = None
        self._version_text = ""
        self._stops = 0
        self._count_lock = threading.Lock()
        self._latched = False
        # Every command that moves the robot, and every stop, goes out under this lock.
        self._send_lock = threading.Lock()
        self._move_lock = threading.Lock()
        self._drive_lock = threading.Lock()
        self._last_drive_at = -math.inf
        self._lost: str | None = None
        self._halt_cv = threading.Condition()
        self._halt_wanted = False
        self._halt_quit = False
        self._halt_thread: threading.Thread | None = None
        self._views = {side: RBY1ArmView(self, side) for side in SIDES}

    @classmethod
    def arm_limits(cls, side: str) -> tuple[tuple[float, float], ...]:
        arm = cls.CAPABILITIES["arms"][side]
        return tuple(zip(arm["joint_limits_lo"], arm["joint_limits_hi"], strict=True))

    @classmethod
    def arm_speed_caps(cls, side: str) -> tuple[float, ...]:
        return tuple(cls.CAPABILITIES["extras"]["arm_speed_rad_s"][side])

    @classmethod
    def head_limits(cls) -> tuple[tuple[float, float], tuple[float, float]]:
        head = cls.CAPABILITIES["extras"]["head"]
        return (head["yaw"][0], head["yaw"][1]), (head["pitch"][0], head["pitch"][1])

    def _kinematics(self) -> _Kinematics:
        with _kinematics_lock:
            if self.SDK_MODEL not in _kinematics:
                _kinematics[self.SDK_MODEL] = _Kinematics(self.SDK_MODEL, {s: self.arm_limits(s) for s in SIDES})
            return _kinematics[self.SDK_MODEL]

    def _arm_target(self, side: str, joints: Any, what: str = "joints") -> list[float]:
        target = _finite(joints, 7, what)
        for i, (value, (lo, hi)) in enumerate(zip(target, self.arm_limits(side), strict=True)):
            if not lo <= value <= hi:
                raise ValueError(f"{what}: {side} arm joint {i} at {value:.4f} rad is outside {lo:.4f}..{hi:.4f}")
        return target

    def _import_sdk(self) -> Any:
        import rby1_sdk

        return rby1_sdk

    def _do_connect(self) -> bool:
        if self.is_connected():
            return True
        if self._latched:
            logger.error("%s was stopped by the user: this driver does not start it again (start a new one)",
                         self.MODEL)
            return False
        try:
            rby = self._import_sdk()
        except ImportError:
            from monorobot.install_hints import missing

            logger.error("%s: %s.", self.MODEL, missing(
                "rainbow_rby1", why="rby1-sdk is not installed", checkout=NOT_INSTALLED))
            return False
        robot = None
        try:
            robot = rby.create_robot(f"{self.host}:{PORT}", self.SDK_MODEL.lower())
            if not robot.connect(max_retries=CONNECT_TRIES, timeout_ms=CONNECT_TRY_MS):
                logger.error("%s at %s: no answer on port %d. Is the robot on, and this computer on its network?",
                             self.MODEL, self.host, PORT)
                return False
            problem = self._check(rby, robot)
        except Exception as exc:  # noqa: BLE001 - the SDK raises its own classes; each is a failed connect
            problem = f"{type(exc).__name__}: {exc}"
        if problem is not None:
            logger.error("%s at %s: %s", self.MODEL, self.host, problem)
            self._hang_up(robot)
            return False
        self._rby, self._robot, self._lost = rby, robot, None
        self._start_halt_thread()
        logger.info("%s at %s connected: model version %s; joints with a brake: %s", self.MODEL, self.host,
                    self._version_text or "not read", ", ".join(self._brakes) or "none reported")
        return True

    def _check(self, rby: Any, robot: Any) -> str | None:
        """Why this robot must not be driven, or None. Only reads from the robot."""
        info = robot.get_robot_info()
        letter = model_letter(getattr(info, "robot_model_name", None))
        if letter is None:
            return f"the robot reports its model as {getattr(info, 'robot_model_name', None)!r}, which is not read"
        if letter != self.SDK_MODEL:
            return f"this is an RB-Y1 {letter}, not an RB-Y1 {self.SDK_MODEL}: add it as the {letter}'s type"
        self._version_text = str(getattr(info, "robot_model_version", "") or "")
        self._version = model_version(self._version_text)
        self._brakes = [str(joint.name) for joint in getattr(info, "joint_infos", ()) if bool(joint.has_brake)]
        if not robot.is_power_on(".*"):
            return f"the robot's power is off: {READY_WORDS}"
        if not robot.is_servo_on(".*"):
            return f"the robot's servos are off: {READY_WORDS}"
        manager = robot.get_control_manager_state()
        if manager.state != rby.ControlManagerState.State.Enabled:
            return f"the robot's control manager is {getattr(manager.state, 'name', manager.state)}, not " \
                   f"enabled: {READY_WORDS}"
        if bool(manager.unlimited_mode_enabled):
            return "the robot's control manager runs with its limits off (unlimited mode): restart it with its " \
                   "limits on, as the owner's checklist does"
        model = robot.model()
        names = list(model.robot_joint_names)
        index = {
            "left": list(model.left_arm_idx), "right": list(model.right_arm_idx), "head": list(model.head_idx),
            "torso": list(model.torso_idx),
        }
        wanted = {"left": ARM_JOINTS["left"], "right": ARM_JOINTS["right"], "head": HEAD_JOINTS,
                  "torso": TORSO_JOINTS}
        for part, slots in index.items():
            if tuple(names[i] for i in slots) != wanted[part]:
                return f"the SDK's {part} joints are {[names[i] for i in slots]}, not {list(wanted[part])}"
        self._index = index
        robot.get_state()
        return None

    def _hang_up(self, robot: Any) -> None:
        if robot is None:
            return
        try:
            robot.disconnect()
        except Exception:  # noqa: BLE001 - closing what may never have opened
            logger.debug("%s: disconnect after a failed connect raised", self.MODEL, exc_info=True)

    def _do_disconnect(self) -> None:
        robot = self._robot
        if robot is None:
            return
        if self._move_lock.locked() or self._drive_lock.locked() or self._base_may_move():
            self.emergency_stop()
        self._end_halt_thread()
        self._robot = None
        self._hang_up(robot)
        logger.info("%s at %s: session closed", self.MODEL, self.host)

    def is_connected(self) -> bool:
        return self._robot is not None and self._lost is None

    def emergency_stop(self) -> None:
        """Stop all motion and return at once: the stop thread sends the maker's whole-body stop, then cancels the
        running control. A move under way returns False. Safe from any thread. The servos stay on."""
        # Count before anything else and never under the send lock: a move checks the count under that lock before
        # it sends, so the stop is the last command the robot gets.
        with self._count_lock:
            self._stops += 1
        with self._halt_cv:
            if self._halt_thread is None:
                logger.warning("%s: stop; not connected, so nothing was sent", self.MODEL)
                return
            self._halt_wanted = True
            self._halt_cv.notify_all()

    def _stop_and_latch(self) -> None:
        """Once latched, no motion is sent and connect is refused. Nothing unlatches."""
        self._latched = True
        self.emergency_stop()

    def _start_halt_thread(self) -> None:
        with self._halt_cv:
            self._halt_quit = False
            self._halt_wanted = False
            self._halt_thread = threading.Thread(target=self._halt_loop, daemon=True, name=f"{self.SLUG}-stop")
            self._halt_thread.start()

    def _end_halt_thread(self) -> None:
        with self._halt_cv:
            thread = self._halt_thread
            self._halt_quit = True
            self._halt_cv.notify_all()
        if thread is not None and thread is not threading.current_thread():
            thread.join(STOP_JOIN_S)
        with self._halt_cv:
            self._halt_thread = None

    def _halt_loop(self) -> None:
        while True:
            with self._halt_cv:
                self._halt_cv.wait_for(lambda: self._halt_wanted or self._halt_quit)
                if not self._halt_wanted:
                    return
                self._halt_wanted = False
            self._send_stop()

    def _send_stop(self) -> None:
        robot, rby = self._robot, self._rby
        if robot is None or rby is None:
            return
        problems = []
        with self._send_lock:
            try:
                robot.send_command(rby.RobotCommandBuilder().set_command(
                    rby.WholeBodyCommandBuilder().set_command(rby.StopCommandBuilder())), PRIORITY)
            except Exception as exc:  # noqa: BLE001 - said below; the cancel still goes
                problems.append(f"the stop command failed: {type(exc).__name__}: {exc}")
            try:
                robot.cancel_control()
            except Exception as exc:  # noqa: BLE001 - said below
                problems.append(f"cancelling the control failed: {type(exc).__name__}: {exc}")
        if problems:
            logger.error("%s: %s. Press the robot's E-stop.", self.MODEL, "; ".join(problems))
        else:
            logger.warning("%s: stopped", self.MODEL)

    def _ready(self) -> Any:
        if not self.is_connected():
            why = f" ({self._lost})" if self._lost else ""
            raise RuntimeError(f"{self.MODEL} is not connected{why}; call connect() first")
        return self._robot

    def _state(self) -> Any:
        robot = self._ready()
        try:
            return robot.get_state()
        except Exception as exc:  # noqa: BLE001 - the SDK's own classes, raised again as one
            raise RuntimeError(f"{self.MODEL}: reading the robot's state failed: {exc}") from exc

    def _positions(self, part: str, state: Any = None) -> list[float]:
        state = self._state() if state is None else state
        position = state.position
        return [float(position[i]) for i in self._index[part]]

    def get_joint_positions(self) -> list[float]:
        """The left arm's seven joints, then the right's, in radians, as the robot measures them."""
        state = self._state()
        return self._positions("left", state) + self._positions("right", state)

    def get_head_angles(self) -> list[float]:
        """The head's yaw and pitch, in radians."""
        return self._positions("head")

    def get_torso_angles(self) -> list[float]:
        """The six torso joints, in radians. Nothing moves the torso."""
        return self._positions("torso")

    def _tip(self, side: str, joints: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
        from monorobot.hal.kinematics import xyz_quat_from_pose

        return xyz_quat_from_pose(self._kinematics().arms[side].fk(joints))

    def _arm_pose(self, side: str) -> tuple[np.ndarray, np.ndarray]:
        return self._tip(side, self._positions(side))

    def get_end_effector_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """The left tool point (``ee_left``) and its quaternion (qx, qy, qz, qw), in the frame of ``link_torso_5``."""
        return self._arm_pose("left")

    def get_battery(self) -> float:
        """The battery's charge, 0.0 to 1.0, as the robot reports it."""
        state = self._state()
        try:
            return float(state.battery_state.level_percent) / 100.0
        except (AttributeError, TypeError, ValueError) as exc:
            raise RuntimeError(f"{self.MODEL}: the robot's state has no battery level: {exc}") from exc

    def get_robot_state(self) -> dict[str, Any]:
        """The model version the robot reports, the joints that report a brake, and whether the robot is ready."""
        robot = self._ready()
        try:
            manager = robot.get_control_manager_state()
            ready = bool(robot.is_power_on(".*")) and bool(robot.is_servo_on(".*")) \
                and manager.state == self._rby.ControlManagerState.State.Enabled
            words = str(getattr(manager.state, "name", manager.state))
        except Exception as exc:  # noqa: BLE001 - the SDK's own classes, raised again as one
            raise RuntimeError(f"{self.MODEL}: reading the robot's state failed: {exc}") from exc
        return {"model_version": self._version_text, "joints_with_brakes": list(self._brakes), "ready": ready,
                "control_manager": words}

    def get_telemetry(self) -> TelemetryFrame:
        """``joints``: both arms, left then right. ``pose``: the left tool point in the frame of ``link_torso_5``.
        ``extra``: the head's yaw and pitch. ``gripper`` is always 0.0."""
        state = self._state()
        left, right = self._positions("left", state), self._positions("right", state)
        position, quaternion = self._tip("left", left)
        yaw, pitch = self._positions("head", state)
        try:
            battery: float | None = float(state.battery_state.level_percent)
        except (AttributeError, TypeError, ValueError):
            battery = None
        moving = self._move_lock.locked() or self._drive_lock.locked() or self._base_may_move()
        return TelemetryFrame(
            ts=time.time(), robot=self.SLUG, joints=left + right,
            pose=[*map(float, position), *map(float, quaternion)], gripper=0.0, is_moving=moving,
            battery_pct=battery, extra={"head_yaw": yaw, "head_pitch": pitch},
        )

    def _refused_by_latch(self, what: str) -> bool:
        if self._latched:
            logger.warning("%s: %s not sent: the robot was stopped by the user", self.MODEL, what)
            return True
        return False

    def _one(self, lock: threading.Lock, what: str) -> threading.Lock:
        if not lock.acquire(blocking=False):
            raise RuntimeError(f"{self.MODEL} is already moving its {what}: one move at a time")
        return lock

    def _send(self, command: Any, stops: int, what: str) -> Any:
        """Send ``command`` unless a stop came since ``stops``; returns the SDK's handler, or None."""
        with self._send_lock:
            robot = self._robot
            if self._latched or self._stops != stops or robot is None:
                return None
            try:
                return robot.send_command(command, PRIORITY)
            except Exception as exc:  # noqa: BLE001 - the SDK's own classes; the call fails in words
                logger.error("%s: %s was not sent: %s: %s", self.MODEL, what, type(exc).__name__, exc)
                return None

    def _wait(self, handler: Any, stops: int, seconds: float, what: str) -> bool:
        deadline = time.monotonic() + min(1.5 * seconds + 5.0, LONGEST_WAIT_S)
        while True:
            try:
                done = bool(handler.wait_for(int(POLL_S * 1000)))
            except Exception as exc:  # noqa: BLE001 - said below
                logger.error("%s: %s ended with %s: %s", self.MODEL, what, type(exc).__name__, exc)
                return False
            if self._latched or self._stops != stops:
                return False
            if done:
                break
            if time.monotonic() > deadline:
                logger.error("%s: %s took too long; stopping", self.MODEL, what)
                self.emergency_stop()
                return False
        try:
            feedback = handler.get()
        except Exception as exc:  # noqa: BLE001 - said below
            logger.error("%s: %s: the robot's answer could not be read: %s", self.MODEL, what, exc)
            return False
        code = feedback.finish_code
        if code != self._rby.RobotCommandFeedback.FinishCode.Ok:
            logger.error("%s: %s ended with %s", self.MODEL, what, getattr(code, "name", code))
            return False
        return not self._latched and self._stops == stops

    def _joint_command(self, goal: Sequence[float], seconds: float, caps: Sequence[float]) -> Any:
        rby = self._rby
        return (rby.JointPositionCommandBuilder()
                .set_position(np.asarray(goal, dtype=float))
                .set_velocity_limit(np.asarray(caps, dtype=float))
                .set_minimum_time(float(seconds)))

    def _move_arms(self, goals: dict[str, list[float]], seconds_for: Callable[[dict[str, list[float]]], float],
                   caps: dict[str, Sequence[float]], what: str, stops: int) -> bool:
        """Send one body command with no torso part, so the torso is never commanded, and wait for it."""
        lock = self._one(self._move_lock, "arms or head")
        try:
            starts = {side: self._positions(side) for side in goals}
            seconds = max(MIN_MOVE_S, seconds_for(starts))
            if seconds > MAX_MOVE_S:
                raise ValueError(f"this move would take {seconds:.0f} s, more than {MAX_MOVE_S:.0f} s: raise speed "
                                 f"or move a shorter way")
            rby = self._rby
            body = rby.BodyComponentBasedCommandBuilder()
            for side, goal in goals.items():
                arm = rby.ArmCommandBuilder().set_command(self._joint_command(goal, seconds, caps[side]))
                (body.set_left_arm_command if side == "left" else body.set_right_arm_command)(arm)
            command = rby.RobotCommandBuilder().set_command(
                rby.ComponentBasedCommandBuilder().set_body_command(rby.BodyCommandBuilder().set_command(body)))
            handler = self._send(command, stops, what)
            if handler is None:
                return False
            return self._wait(handler, stops, seconds, what)
        finally:
            lock.release()

    def _joints_move(self, goals: dict[str, list[float]], speed: float, what: str) -> bool:
        share = _fraction(speed)
        if self._refused_by_latch(what):
            return False
        stops = self._stops
        self._ready()
        caps = {side: [share * cap for cap in self.arm_speed_caps(side)] for side in goals}
        return self._move_arms(
            goals, lambda starts: max(joint_seconds(starts[s], goals[s], caps[s]) for s in goals), caps, what, stops)

    def move_joints(self, joints: list[float], speed: float = 0.5) -> bool:
        """Move the left arm's seven joints to ``joints`` (radians). ``speed``: 0 to 1, a share of each joint's cap.
        Blocks: True when the robot says done, False on a stop or a refusal."""
        return self._joints_move({"left": self._arm_target("left", joints)}, speed, "move_joints")

    def move_arms(self, left: list[float], right: list[float], speed: float = 0.5) -> bool:
        """Move both arms in one command: ``left`` and ``right``, seven joints each, as ``move_joints``."""
        goals = {"left": self._arm_target("left", left, "left"), "right": self._arm_target("right", right, "right")}
        return self._joints_move(goals, speed, "move_arms")

    def move_to_home(self) -> bool:
        """Both arms to the maker's zero pose (every arm joint at 0), at half speed."""
        return self._joints_move({side: [0.0] * 7 for side in SIDES}, 0.5, "move_to_home")

    # The robot's own Cartesian command is not used: its joint path could not be checked before it is sent.
    def _pose_goal(self, side: str, position: Any, orientation: Any, speed: Any) -> tuple[list[float], float]:
        xyz = _finite(position, 3, "position")
        quat = None if orientation is None else _finite(orientation, 4, "orientation")
        if quat is not None and math.sqrt(sum(v * v for v in quat)) < 1e-9:
            raise ValueError("orientation is not a rotation: its quaternion is all zeros")
        tip = _number(speed, "speed")
        if tip <= 0:
            raise ValueError(f"speed is the tip's speed in m/s, above 0, not {speed!r}")
        tip = min(tip, TIP_SPEED_CAP_M_S)
        if self._version != POSE_VERSION:
            raise RuntimeError(f"{self.MODEL}: move_to_pose is solved on the RB-Y1's model version 1.2, and this "
                               f"robot reports {self._version_text or 'no version'!r}; use move_joints")
        from monorobot.hal.kinematics import pose_from_xyz_quat

        kin = self._kinematics()
        state = self._state()
        start = self._positions(side, state)
        torso = kin.torso.fk(self._positions("torso", state))
        limits = self.arm_limits(side)
        inside = [min(max(v, lo + 1e-6), hi - 1e-6) for v, (lo, hi) in zip(start, limits, strict=True)]
        target = pose_from_xyz_quat(xyz, quat)
        middle = [(lo + hi) / 2 for lo, hi in limits]
        weight = 0.01 if quat is not None else 0.0
        best: tuple[list[float], float] | None = None
        for seed in (inside, middle):
            joints, _, error = kin.arms[side].ik_converge(target, seed, orientation_weight=weight)
            if best is None or error < best[1]:
                best = ([float(v) for v in joints], error)
            if error <= POSE_TOLERANCE_M:
                break
        assert best is not None
        goal, error = best
        if error > POSE_TOLERANCE_M:
            raise ValueError(f"the {side} arm cannot reach {xyz} within its joint limits (off by {error:.3f} m)")
        if any(not lo <= v <= hi for v, (lo, hi) in zip(goal, limits, strict=True)):
            raise ValueError(f"the {side} arm's solution for {xyz} lies outside its joint limits")
        if quat is not None:
            from scipy.spatial.transform import Rotation

            reached = kin.arms[side].fk(goal)[:3, :3]
            turn = (Rotation.from_matrix(target[:3, :3]).inv() * Rotation.from_matrix(reached)).magnitude()
            if turn > POSE_TOLERANCE_RAD:
                raise ValueError(f"the {side} arm cannot reach that orientation within its joint limits (off by "
                                 f"{turn:.3f} rad)")
        q0, q1 = np.asarray(start, dtype=float), np.asarray(goal, dtype=float)
        for s in np.linspace(0.0, 1.0, TIP_SAMPLES + 1):
            point = kin.arms[side].fk(q0 + s * (q1 - q0))[:, 3]
            height = float((torso @ point)[2])
            if height < FLOOR_CLEARANCE_M:
                raise ValueError(f"the {side} arm's tip would pass {height:.2f} m above the floor, less than "
                                 f"{FLOOR_CLEARANCE_M} m")
        return goal, tip

    def _pose_move(self, side: str, position: Any, orientation: Any, speed: Any) -> bool:
        if self._refused_by_latch("move_to_pose"):
            return False
        stops = self._stops
        self._ready()
        goal, tip = self._pose_goal(side, position, orientation, speed)
        caps = {side: list(self.arm_speed_caps(side))}
        arm = self._kinematics().arms[side]

        def seconds_for(starts: dict[str, list[float]]) -> float:
            return max(joint_seconds(starts[side], goal, caps[side]),
                       tip_seconds(lambda q: arm.fk(q)[:3, 3], starts[side], goal, tip))

        return self._move_arms({side: goal}, seconds_for, caps, "move_to_pose", stops)

    def move_to_pose(
        self,
        position: tuple[float, float, float],
        orientation: tuple[float, float, float, float] | None = None,
        speed: float = 0.1,
    ) -> bool:
        """Move the left tool point to ``position`` (metres) and ``orientation`` (qx, qy, qz, qw, or None), in the
        frame of ``link_torso_5``. ``speed``: the tip's top speed in m/s, at most 0.25. Refused unless the solution
        lies inside the joint limits and the tip stays 0.15 m above the floor. The tip's path is not a straight line."""
        return self._pose_move("left", position, orientation, speed)

    def get_left_arm(self) -> RBY1ArmView:
        return self._views["left"]

    def get_right_arm(self) -> RBY1ArmView:
        return self._views["right"]

    def gripper_open(self, width: float | None = None) -> bool:
        """No gripper in this version: does nothing and returns False."""
        logger.warning("%s: no gripper calls in this version", self.MODEL)
        return False

    def gripper_close(self, force: float = 10.0) -> bool:
        """No gripper in this version: does nothing and returns False."""
        logger.warning("%s: no gripper calls in this version", self.MODEL)
        return False

    def gripper_get_width(self) -> float:
        """No gripper in this version: 0.0."""
        return 0.0

    def move_head(self, yaw_rad: float, pitch_rad: float, *, speed: float = 0.5) -> bool:
        """Turn the head to ``yaw_rad`` and ``pitch_rad``, inside ``CAPABILITIES["extras"]["head"]``.
        ``speed``: 0 to 1. Blocks: True when the robot says done, False on a stop."""
        (y_lo, y_hi), (p_lo, p_hi) = self.head_limits()
        yaw, pitch = _number(yaw_rad, "yaw_rad"), _number(pitch_rad, "pitch_rad")
        if not y_lo <= yaw <= y_hi or not p_lo <= pitch <= p_hi:
            raise ValueError(f"the head turns {y_lo:.3f}..{y_hi:.3f} rad in yaw and {p_lo:.3f}..{p_hi:.3f} rad in "
                             f"pitch, not to ({yaw:.3f}, {pitch:.3f})")
        share = _fraction(speed)
        if self._refused_by_latch("move_head"):
            return False
        stops = self._stops
        self._ready()
        caps = [share * cap for cap in self.CAPABILITIES["extras"]["head_speed_rad_s"]]
        lock = self._one(self._move_lock, "arms or head")
        try:
            seconds = max(MIN_MOVE_S, joint_seconds(self._positions("head"), [yaw, pitch], caps))
            rby = self._rby
            command = rby.RobotCommandBuilder().set_command(rby.ComponentBasedCommandBuilder().set_head_command(
                rby.HeadCommandBuilder().set_command(self._joint_command([yaw, pitch], seconds, caps))))
            handler = self._send(command, stops, "move_head")
            return handler is not None and self._wait(handler, stops, seconds, "move_head")
        finally:
            lock.release()

    def _base_command(self, vx: float, vy: float, vyaw: float, ramp_s: float, hold_s: float) -> Any:
        rby = self._rby
        se2 = (rby.SE2VelocityCommandBuilder()
               .set_command_header(rby.CommandHeaderBuilder().set_control_hold_time(hold_s))
               .set_minimum_time(ramp_s)
               .set_velocity(np.array([vx, vy], dtype=float), float(vyaw)))
        return rby.RobotCommandBuilder().set_command(
            rby.ComponentBasedCommandBuilder().set_mobility_command(rby.MobilityCommandBuilder().set_command(se2)))

    def _base_may_move(self) -> bool:
        return time.monotonic() - self._last_drive_at < BASE_HOLD_S + BASE_MARGIN_S

    def _base_velocity(self, vx: Any, vy: Any, vyaw: Any) -> tuple[float, float, float]:
        vx, vy, vyaw = _number(vx, "vx"), _number(vy, "vy"), _number(vyaw, "vyaw")
        base = self.CAPABILITIES["extras"]["base"]
        for name, value in (("vx", vx), ("vy", vy), ("vyaw", vyaw)):
            lo, hi = base[name]
            if not lo <= value <= hi:
                if name == "vy" and lo == hi == 0.0:
                    raise ValueError(f"the {self.MODEL} has no sideways motion: vy must be 0, not {value}")
                raise ValueError(f"{name} {value} is outside {lo}..{hi}")
        planar = math.hypot(vx, vy)
        if planar > BASE_SPEED_M_S:
            raise ValueError(f"the base's speed, vx and vy together, is {planar:.3f} m/s, above {BASE_SPEED_M_S} m/s")
        return vx, vy, vyaw

    def _drive(self, vx: float, vy: float, vyaw: float, stops: int, what: str) -> bool:
        handler = self._send(self._base_command(vx, vy, vyaw, BASE_RAMP_S, BASE_KEEP_S), stops, what)
        if handler is None:
            return False
        if vx or vy or vyaw:
            self._last_drive_at = time.monotonic()
        return True

    def move_base(self, vx: float, vy: float, vyaw: float) -> None:
        """Drive the base at ``vx``, ``vy`` (m/s) and ``vyaw`` (rad/s) and return at once; the base stops by itself
        1 s after the last call. Capped at 0.3 m/s (``vx`` and ``vy`` together) and 0.5 rad/s; on the A, ``vy`` is 0."""
        vx, vy, vyaw = self._base_velocity(vx, vy, vyaw)
        if self._refused_by_latch("move_base"):
            return
        stops = self._stops
        self._ready()
        if self._drive_lock.locked():
            raise RuntimeError(f"{self.MODEL} is driving to a point: stop it first")
        self._drive(vx, vy, vyaw, stops, "move_base")

    def stop_base(self) -> None:
        """Bring the base to a stop over 0.5 s. The arms and head are left as they move."""
        robot = self._ready()
        with self._send_lock:
            try:
                robot.send_command(self._base_command(0.0, 0.0, 0.0, STOP_BASE_RAMP_S, 0.0), PRIORITY)
            except Exception as exc:  # noqa: BLE001 - said below
                logger.error("%s: stopping the base failed: %s; press the robot's E-stop", self.MODEL, exc)
                return
        self._last_drive_at = -math.inf

    def _drive_rby1_for(self, seconds: float, vx: float, vyaw: float, stops: int) -> bool:
        end = time.monotonic() + seconds
        while True:
            if self._latched or self._stops != stops:
                return False
            left = end - time.monotonic()
            if left <= 0:
                return True
            if not self._drive(vx, 0.0, vyaw, stops, "navigate_to"):
                return False
            pause = min(NAVIGATE_TICK_S, left)
            deadline = time.monotonic() + pause
            while time.monotonic() < deadline:
                if self._latched or self._stops != stops:
                    return False
                time.sleep(POLL_S)

    def navigate_to(self, x: float, y: float, theta: float = 0.0) -> bool:
        """Open loop and timed: turn toward (x, y) metres in the robot's frame, then drive straight there and stop.
        At most 3 m, not a precise distance. ``theta`` is ignored. False when a stop cuts it short."""
        x, y = _number(x, "x"), _number(y, "y")
        _number(theta, "theta")
        distance = math.hypot(x, y)
        if distance > NAVIGATE_MAX_M:
            raise ValueError(f"({x}, {y}) is {distance:.2f} m away, more than {NAVIGATE_MAX_M} m")
        if self._refused_by_latch("navigate_to"):
            return False
        stops = self._stops
        self._ready()
        if distance < 0.02:
            return True
        lock = self._one(self._drive_lock, "base")
        try:
            heading = math.atan2(y, x)
            if abs(heading) > 0.02 and not self._drive_rby1_for(abs(heading) / NAVIGATE_YAW_RAD_S, 0.0,
                                                          math.copysign(NAVIGATE_YAW_RAD_S, heading), stops):
                return False
            if not self._drive_rby1_for(distance / NAVIGATE_SPEED_M_S, NAVIGATE_SPEED_M_S, 0.0, stops):
                return False
        finally:
            lock.release()
        if self._latched or self._stops != stops:
            return False
        self.stop_base()
        return True


class RBY1ArmView(ManipulatorMixin):
    """One arm of the RB-Y1, checked against its own limits.

    With ``isolate: true`` it reaches the app as ``{"side": side, "joint_positions": [...]}``, read when asked."""

    def __init__(self, robot: _RBY1Base, side: str) -> None:
        self._robot = robot
        self.side = side

    def get_joint_positions(self) -> list[float]:
        return self._robot._positions(self.side)

    def move_joints(self, joints: list[float], speed: float = 0.5) -> bool:
        target = self._robot._arm_target(self.side, joints)
        return self._robot._joints_move({self.side: target}, speed, f"{self.side} arm move_joints")

    def move_to_home(self) -> bool:
        return self._robot._joints_move({self.side: [0.0] * 7}, 0.5, f"{self.side} arm move_to_home")

    def move_to_pose(self, position: tuple[float, float, float],
                     orientation: tuple[float, float, float, float] | None = None, speed: float = 0.1) -> bool:
        return self._robot._pose_move(self.side, position, orientation, speed)

    def get_end_effector_pose(self) -> tuple[np.ndarray, np.ndarray]:
        return self._robot._arm_pose(self.side)

    def gripper_open(self, width: float | None = None) -> bool:
        return self._robot.gripper_open(width)

    def gripper_close(self, force: float = 10.0) -> bool:
        return self._robot.gripper_close(force)

    def gripper_get_width(self) -> float:
        return 0.0

    def model_dump(self) -> dict[str, Any]:
        return {"side": self.side, "joint_positions": self.get_joint_positions()}

    def __repr__(self) -> str:
        return f"RBY1ArmView({self.side!r})"


class RBY1AAdapter(_RBY1Base):
    """The RB-Y1 A, on two wheels: no sideways motion. Preview: not yet run on a real robot."""

    SLUG = "rainbow_rby1_a"
    MODEL = "RB-Y1 A"
    SDK_MODEL = "A"
    CAPABILITIES = _capabilities("A", (0.0, 0.0))


class RBY1MAdapter(_RBY1Base):
    """The RB-Y1 M, on four mecanum wheels. Preview: not yet run on a real robot."""

    SLUG = "rainbow_rby1_m"
    MODEL = "RB-Y1 M"
    SDK_MODEL = "M"
    CAPABILITIES = _capabilities("M", (-BASE_SPEED_M_S, BASE_SPEED_M_S))


__all__ = [
    "ARM_JOINTS", "BASE_HOLD_S", "BASE_KEEP_S", "BASE_RAMP_S", "BASE_SPEED_M_S", "BASE_YAW_RAD_S",
    "FLOOR_CLEARANCE_M", "HEAD_JOINTS", "RBY1AAdapter", "RBY1ArmView", "RBY1MAdapter", "SDK_COMMIT",
    "TIP_SPEED_CAP_M_S", "VERSION_FILES", "joint_seconds", "model_letter", "model_version", "tip_seconds",
]

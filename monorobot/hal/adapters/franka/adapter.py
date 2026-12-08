"""The Franka FR3 arm over Ethernet to its Control unit, through franky-control 2.0.0 (the Franka Control Interface).

Preview: not yet run on a real robot. franky-control bundles the maker's libfranka and runs the arm's 1 kHz loop in
C++; it has wheels for Linux x86_64 only, and the maker asks for a real-time kernel and a direct cable.
"""

from __future__ import annotations

import logging
import math
import platform
import threading
import time
from collections.abc import Callable
from typing import Any, ClassVar, Literal

import numpy as np

from monorobot.hal.base import ArmRobot
from monorobot.hal.limits import capability_limits, tighter
from monorobot.hal.protocol import TelemetryFrame

logger = logging.getLogger(__name__)

SLUG = "franka_fr3"
MODEL = "FR3"
LINUX_ONLY = "a Franka arm runs from Linux only"
X86_64_ONLY = "a Franka arm runs from Linux on x86_64 only"

JOINT_NAMES: tuple[str, ...] = tuple(f"joint_{i}" for i in range(1, 8))

# The maker's FR3 joint limits in rad and rad/s, joints 1 to 7, from
# https://frankarobotics.github.io/docs/robot_specifications.html and ``description/`` (robots/fr3/joint_limits.yaml).
FR3_TABLE_RAD: tuple[tuple[float, float], ...] = (
    (-2.9007, 2.9007), (-1.8361, 1.8361), (-2.9007, 2.9007), (-3.0770, -0.1169), (-2.8763, 2.8763),
    (0.4398, 4.6216), (-3.0508, 3.0508),
)
FR3_TABLE_SPEEDS_RAD_S: tuple[float, ...] = (2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26)
# The same page's suggested rectangular set: near a joint's end the FR3's top speed depends on the position, and
# inside this set the fixed speeds hold. ``move_joints`` stays inside it; ``move_to_pose`` does not check it.
RECTANGLE_RAD: tuple[tuple[float, float], ...] = (
    (-2.3476, 2.3476), (-1.5454, 1.5454), (-2.4937, 2.4937), (-2.7714, -0.4226), (-2.5100, 2.5100),
    (0.7773, 4.2841), (-2.7045, 2.7045),
)
RECTANGLE_SPEEDS_RAD_S: tuple[float, ...] = (2.0, 1.0, 1.5, 1.25, 3.0, 1.5, 3.0)
JOINT_LIMITS_RAD: tuple[tuple[float, float], ...] = tighter(FR3_TABLE_RAD, RECTANGLE_RAD)
JOINT_SPEEDS_RAD_S: tuple[float, ...] = tuple(
    min(a, b) for a, b in zip(FR3_TABLE_SPEEDS_RAD_S, RECTANGLE_SPEEDS_RAD_S, strict=True))
# The maker's FR3 acceleration and Cartesian limits, which are franky's defaults; they set how long a move takes.
JOINT_ACCELERATION_RAD_S2 = 10.0
TRANSLATION_SPEED_M_S = 3.0
TRANSLATION_ACCELERATION_M_S2 = 9.0
ROTATION_SPEED_RAD_S = 2.5
ROTATION_ACCELERATION_RAD_S2 = 17.0

# An upright arm with the elbow bent and the hand pointing down, inside the rectangular set.
HOME_RAD: tuple[float, ...] = (0.0, -math.pi / 4, 0.0, -3 * math.pi / 4, 0.0, math.pi / 2, math.pi / 4)
# The link offsets of the maker's kinematics.yaml from the base to the TCP sum to 1.4227 m.
MAX_REACH_M = 1.43

DYNAMICS_CAP = 0.3
# Two fingers of 0 to 0.04 m each (franka_hand.xacro).
GRIPPER_WIDTH_M = 0.08
GRIPPER_SPEED_M_S = 0.05
GRIPPER_WAIT_S = 10.0
# The longest move a call may ask for; a slower one is refused before anything is sent.
MAX_MOVE_S = 120.0
LONGEST_WAIT_S = 1.5 * MAX_MOVE_S + 5.0
SETTLE_S = 2.0
JOINT_TOLERANCE_RAD = 0.01
TOOL_TOLERANCE_M = 0.002
TOOL_TOLERANCE_RAD = 0.01
POLL_S = 0.02
GRIPPER_READ_EVERY_S = 0.5


def _system() -> str:
    return platform.system()


def _machine() -> str:
    return platform.machine()


def _positive(name: str, value: Any, top: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) \
            or not 0.0 < value <= top:
        raise ValueError(f"{name} must be a number above 0 and at most {top}, not {value!r}")
    return float(value)


def _finite(values: Any, count: int, what: str) -> tuple[float, ...]:
    try:
        out = tuple(float(v) for v in values)
    except (TypeError, ValueError):
        raise ValueError(f"{what} must be {count} numbers") from None
    if len(out) != count:
        raise ValueError(f"{what} must be {count} numbers, not {len(out)}")
    if not all(math.isfinite(v) for v in out):
        raise ValueError(f"{what} holds a number that is not finite: {list(out)}")
    return out


def _quaternion_angle(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    na, nb = math.sqrt(sum(v * v for v in a)), math.sqrt(sum(v * v for v in b))
    dot = abs(sum(x * y for x, y in zip(a, b, strict=True))) / (na * nb)
    return 2.0 * math.acos(min(1.0, dot))


def joint_move_seconds(travel: tuple[float, ...], factor: float) -> float:
    """Estimated seconds for a joint move of ``travel`` rad per joint at ``factor`` of the limits."""
    return max(abs(d) / (v * factor) + v / JOINT_ACCELERATION_RAD_S2
               for d, v in zip(travel, JOINT_SPEEDS_RAD_S, strict=True))


def tool_move_seconds(distance: float, angle: float, factor: float) -> float:
    """Estimated seconds for a Cartesian move at ``factor`` of the Cartesian limits."""
    return max(distance / (TRANSLATION_SPEED_M_S * factor) + TRANSLATION_SPEED_M_S / TRANSLATION_ACCELERATION_M_S2,
               angle / (ROTATION_SPEED_RAD_S * factor) + ROTATION_SPEED_RAD_S / ROTATION_ACCELERATION_RAD_S2)


class FrankaFR3Adapter(ArmRobot):
    """One Franka FR3 with its Franka Hand. Preview: not yet run on a real robot."""

    CAPABILITIES: ClassVar[dict[str, Any]] = {
        "kind": "arm", "dof": len(JOINT_NAMES), "has_gripper": True, "position_feedback": True,
        "max_reach_m": MAX_REACH_M,
        # The tool stays above the plane the base stands on.
        "min_z_m": 0.0,
        **capability_limits(JOINT_LIMITS_RAD),
        "extras": {
            "joint_speed_rad_s": list(JOINT_SPEEDS_RAD_S),
            "gripper_width_m": GRIPPER_WIDTH_M,
            "interface": "Franka Control Interface, through franky-control 2.0.0",
        },
    }
    # Covers the longest move's wait, its settle, a stop and the answer.
    RPC_TIMEOUT_S = LONGEST_WAIT_S + SETTLE_S + 30.0
    DISCONNECT_TIMEOUT_S = 5.0
    TELEMETRY_HZ = 30.0

    def __init__(self, host: str, realtime: Literal["enforce", "ignore"] = "enforce", dynamics: float = 0.1) -> None:
        """``host``: the Control unit's address (the one Desk is on). ``realtime``: ``"enforce"`` refuses to connect
        without a real-time kernel, as the maker asks; ``"ignore"`` connects anyway (the arm may then stop with a
        communication error). ``dynamics``: franky's relative dynamics factor for every motion, above 0 and at most
        ``DYNAMICS_CAP``."""
        super().__init__()
        if not isinstance(host, str) or not host.strip():
            raise ValueError(f"{type(self).__name__} needs the Control unit's address (host); none is ever guessed")
        if realtime not in ("enforce", "ignore"):
            raise ValueError(f"realtime must be 'enforce' or 'ignore', not {realtime!r}")
        self.host = host.strip()
        self.realtime = realtime
        self.dynamics = _positive("dynamics", dynamics, DYNAMICS_CAP)

        self._franky: Any = None
        self._robot: Any = None
        self._gripper: Any = None
        self._lost: str | None = None
        # Counted by every stop under _send_lock; a move that sees the count change ends with False.
        self._stops = 0
        # Set by a stop from the user and never cleared; no motion is sent once it is set.
        self._latched = False
        # Every command that moves the arm or the hand, and every stop, is sent under this lock.
        self._send_lock = threading.Lock()
        self._move_lock = threading.Lock()
        self._grip_lock = threading.Lock()
        self._moving = False
        self._gripping = False
        self._gripper_warned = False
        self._width_warned = False
        self._width_m = 0.0
        self._width_read_at = 0.0

    def _joint_target(self, joints: Any, what: str = "joints") -> tuple[float, ...]:
        target = _finite(joints, len(JOINT_NAMES), what)
        for i, (value, (lo, hi)) in enumerate(zip(target, JOINT_LIMITS_RAD, strict=True)):
            if not lo <= value <= hi:
                raise ValueError(f"{what}: joint {i} ({JOINT_NAMES[i]}) at {value:.4f} rad is outside "
                                 f"{lo:.4f}..{hi:.4f}")
        return target

    def _import_franky(self) -> Any:
        import franky

        return franky

    def _this_system(self) -> str:
        return _system()

    def _this_machine(self) -> str:
        return _machine()

    def _do_connect(self) -> bool:
        if self.is_connected():
            return True
        if self._latched:
            logger.error("%s was stopped by the user: this driver does not start it again (start a new one)", MODEL)
            return False
        system = self._this_system()
        if system != "Linux":
            logger.error("%s at %s: %s, and this computer runs %s. The maker's library and franky-control have "
                         "builds for Linux on x86_64 only.", MODEL, self.host, LINUX_ONLY, system or "an unknown OS")
            return False
        machine = self._this_machine()
        if machine.lower() not in ("x86_64", "amd64"):
            logger.error("%s at %s: %s, and this computer is %s. franky-control has no build for it.", MODEL,
                         self.host, X86_64_ONLY, machine or "an unknown machine")
            return False
        try:
            franky = self._import_franky()
        except ImportError:
            from monorobot.install_hints import missing

            logger.error("%s: %s", MODEL, missing(
                "franka", why="franky-control is not installed", end=".",
                checkout="franky-control is not installed. Install monorobot's franka extra, on Linux x86_64 (it has "
                         "no build for any other machine)."))
            return False
        self._close()
        realtime = franky.RealtimeConfig.Enforce if self.realtime == "enforce" else franky.RealtimeConfig.Ignore
        try:
            robot = franky.Robot(self.host, relative_dynamics_factor=self.dynamics, realtime_config=realtime)
            robot.joint_velocity_limit.set(list(JOINT_SPEEDS_RAD_S))
            mode = self._mode_name(robot.state.robot_mode)
            errors = bool(robot.has_errors)
        except Exception as exc:  # noqa: BLE001 - franky raises its own classes; each is a failed connect
            if type(exc).__name__ == "IncompatibleVersionException":
                logger.error("%s at %s: This FR3 driver needs robot system 5.9.0 or later (libfranka 0.18 or newer). "
                             "Update the arm in the maker's web interface. (%s)", MODEL, self.host, exc)
                return False
            hint = (" Without a real-time kernel, connect with realtime='ignore' only for a test."
                    if type(exc).__name__ == "RealtimeException" else "")
            logger.error("%s at %s: %s: %s. Is the arm on this network, with its brakes released and FCI active in "
                         "the maker's web interface (Desk)?%s", MODEL, self.host, type(exc).__name__, exc, hint)
            return False
        gripper = None
        try:
            gripper = franky.Gripper(self.host)
            self._width_m = float(gripper.width)
            self._width_read_at = time.monotonic()
        except Exception as exc:  # noqa: BLE001 - no hand, or it did not answer: the arm still runs
            logger.warning("%s at %s: no Franka Hand answered (%s); the gripper calls return False", MODEL,
                           self.host, exc)
            gripper = None
        self._franky, self._robot, self._gripper = franky, robot, gripper
        self._lost = None
        logger.info("%s at %s connected: robot mode %s, dynamics %.2f, hand %s", MODEL, self.host, mode,
                    self.dynamics, "yes" if gripper is not None else "no")
        if errors:
            logger.warning("%s reports an error: it cannot move until it is cleared. With the arm clear, call "
                           "recover_from_errors(), or clear it in Desk.", MODEL)
        return True

    def _close(self) -> None:
        # franky closes the connection when the last reference to its Robot and Gripper goes.
        self._robot = self._gripper = self._franky = None

    def _do_disconnect(self) -> None:
        if self._robot is not None:
            self.emergency_stop()
        self._close()

    def is_connected(self) -> bool:
        return self._robot is not None and self._lost is None

    def emergency_stop(self) -> None:
        """Stop at once with franky's ``robot.stop()``, and the hand's ``stop()`` when a hand command runs. Safe from
        any thread; a move in progress returns False and the arm holds where it stops."""
        problems = []
        with self._send_lock:
            self._stops += 1
            robot, gripper, gripping = self._robot, self._gripper, self._gripping
            if robot is None:
                return
            try:
                robot.stop()
            except Exception as exc:  # noqa: BLE001 - said below; the stop must not raise
                problems.append(f"the arm's stop failed: {type(exc).__name__}: {exc}")
            if gripping and gripper is not None:
                try:
                    gripper.stop()
                except Exception as exc:  # noqa: BLE001 - said below
                    problems.append(f"the hand's stop failed: {type(exc).__name__}: {exc}")
        if problems:
            logger.error("%s: %s. Use the arm's emergency stop.", MODEL, "; ".join(problems))
        else:
            logger.warning("%s: stopped", MODEL)

    def _stop_and_latch(self) -> None:
        """Once latched, no motion is sent and connect is refused; nothing unlatches."""
        self._latched = True
        self.emergency_stop()

    def _ready(self) -> Any:
        if not self.is_connected():
            why = f" ({self._lost})" if self._lost else ""
            raise RuntimeError(f"{MODEL} is not connected{why}; call connect() first")
        return self._robot

    def _failed(self, what: str, exc: BaseException) -> None:
        name = type(exc).__name__
        if name == "NetworkException":
            self._lost = f"{name}: {exc}"
        logger.error("%s: %s: %s: %s", MODEL, what, name, exc)

    def _read(self, what: str, read: Callable[[Any], Any]) -> Any:
        robot = self._ready()
        try:
            return read(robot)
        except Exception as exc:  # noqa: BLE001 - franky's own classes, raised again as one
            self._failed(f"reading {what} failed", exc)
            raise RuntimeError(f"{MODEL}: reading {what} failed: {exc}") from exc

    @staticmethod
    def _mode_name(mode: Any) -> str:
        return str(getattr(mode, "name", mode))

    def get_joint_positions(self) -> list[float]:
        return [float(v) for v in self._read("the joints", lambda r: r.current_joint_positions)]

    def get_end_effector_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Position (m) and quaternion (qx, qy, qz, qw) in the base frame of the end effector set in Desk (with the
        Franka Hand, the point between its fingertips)."""
        pose = self._read("the pose", lambda r: r.current_pose.end_effector_pose)
        return np.array(pose.translation, dtype=float).reshape(3), np.array(pose.quaternion, dtype=float).reshape(4)

    def get_robot_mode(self) -> str:
        """The arm's mode, as libfranka words it: ``Idle``, ``Move``, ``Guiding``, ``Reflex``, ``UserStopped``,
        ``AutomaticErrorRecovery`` or ``Other``."""
        return self._mode_name(self._read("the robot mode", lambda r: r.state.robot_mode))

    def is_in_error(self) -> bool:
        """True while the arm reports an error; it moves again once ``recover_from_errors()`` clears it."""
        return bool(self._read("the errors", lambda r: r.has_errors))

    def has_hand(self) -> bool:
        """True when a Franka Hand answered at connect."""
        self._ready()
        return self._gripper is not None

    def _width(self, fresh: bool = False) -> float:
        gripper = self._gripper
        if gripper is None:
            return 0.0
        now = time.monotonic()
        if fresh or now - self._width_read_at >= GRIPPER_READ_EVERY_S:
            try:
                self._width_m = float(gripper.width)
                self._width_read_at = now
            except Exception as exc:  # noqa: BLE001 - keep the last width; warned once, then at debug level
                if not self._width_warned:
                    self._width_warned = True
                    logger.warning("%s: reading the hand's width failed (%s); the last width read is kept", MODEL,
                                   exc)
                else:
                    logger.debug("%s: reading the hand's width failed: %s", MODEL, exc)
        return min(1.0, max(0.0, self._width_m / GRIPPER_WIDTH_M))

    def get_telemetry(self) -> TelemetryFrame:
        joints = self.get_joint_positions()
        position, quaternion = self.get_end_effector_pose()
        return TelemetryFrame(
            ts=time.time(), robot=SLUG, joints=joints, pose=[*map(float, position), *map(float, quaternion)],
            # TelemetryFrame's gripper is 0.0 open, 1.0 closed.
            gripper=1.0 - self._width(),
            is_moving=self._moving or self._gripping,
        )

    def _refused_by_latch(self, what: str) -> bool:
        if self._latched:
            logger.warning("%s: %s not sent: the arm was stopped by the user", MODEL, what)
            return True
        return False

    def _one(self, lock: threading.Lock, what: str) -> threading.Lock:
        if not lock.acquire(blocking=False):
            raise RuntimeError(f"{MODEL} is already moving its {what}: one move at a time")
        return lock

    def _settle(self, robot: Any) -> None:
        """Wait a little for a stopped motion to end, so the next move does not join it."""
        try:
            robot.join_motion(SETTLE_S)
        except Exception:  # noqa: BLE001 - a stopped motion ends with franky's error; that is the point
            pass

    def _run(self, motion: Any, stops: int, deadline: float) -> bool:
        """True when ``motion`` ran to its end with no stop since ``stops``; past ``deadline`` it is stopped."""
        problem = None
        with self._send_lock:
            robot = self._robot
            if self._latched or self._stops != stops or robot is None:
                return False
            try:
                robot.move(motion, asynchronous=True)
                self._moving = True
            except Exception as exc:  # noqa: BLE001 - said below
                problem = exc
        if problem is not None:
            self._failed("the move was not sent", problem)
            return False
        try:
            while True:
                try:
                    done = robot.join_motion(POLL_S)
                except Exception as exc:  # noqa: BLE001 - a stop ends the motion with franky's error
                    if self._latched or self._stops != stops:
                        return False
                    self._failed("the move ended early", exc)
                    return False
                if done:
                    return not self._latched and self._stops == stops
                if self._latched or self._stops != stops:
                    self._settle(robot)
                    return False
                if time.monotonic() > deadline:
                    logger.error("%s: the move took too long; stopping it", MODEL)
                    self.emergency_stop()
                    self._settle(robot)
                    return False
        finally:
            self._moving = False

    def move_joints(self, joints: list[float], speed: float = 0.5) -> bool:
        """Move every joint to ``joints`` (radians). ``speed`` (0..1) is the motion's relative dynamics factor: the
        arm runs at ``speed * dynamics`` of its joint limits. Blocks until there (True) or stopped (False)."""
        target = self._joint_target(joints)
        factor = _positive("speed", speed, 1.0)
        if self._refused_by_latch("move_joints"):
            return False
        # Counted before anything is read, so a stop during the read ends this move too.
        stops = self._stops
        lock = self._one(self._move_lock, "arm")
        try:
            start = tuple(self.get_joint_positions())
            estimate = joint_move_seconds(tuple(a - b for a, b in zip(target, start, strict=True)),
                                          factor * self.dynamics)
            if estimate > MAX_MOVE_S:
                raise ValueError(f"this move would take about {estimate:.0f} s, more than {MAX_MOVE_S:.0f} s: "
                                 f"raise speed or move a shorter way")
            franky = self._franky
            motion = franky.JointMotion(list(target), franky.ReferenceType.Absolute, relative_dynamics_factor=factor)
            if not self._run(motion, stops, time.monotonic() + min(1.5 * estimate + 5.0, LONGEST_WAIT_S)):
                return False
            there = self.get_joint_positions()
            if max(abs(a - b) for a, b in zip(target, there, strict=True)) > JOINT_TOLERANCE_RAD:
                logger.error("%s: the move ended away from the target", MODEL)
                return False
            return True
        finally:
            lock.release()

    def move_to_home(self) -> bool:
        return self.move_joints(list(HOME_RAD), speed=0.5)

    def move_to_pose(
        self,
        position: tuple[float, float, float],
        orientation: tuple[float, float, float, float] | None = None,
        speed: float = 0.1,
    ) -> bool:
        """Move the end effector to ``position`` (m, base frame) and ``orientation`` (qx, qy, qz, qw; None keeps the
        present one). ``speed`` is the tip's top speed in m/s, at most ``3.0 * dynamics``. False when stopped or the
        pose is out of reach. Only the target's reach and height are checked: the joints on the way are bounded by
        the arm's own limits and reflexes, not by the rectangular set."""
        xyz = _finite(position, 3, "position")
        quat = None if orientation is None else _finite(orientation, 4, "orientation")
        if quat is not None and math.sqrt(sum(v * v for v in quat)) < 1e-9:
            raise ValueError("orientation is not a rotation: its quaternion is all zeros")
        v = _positive("speed", speed, math.inf)
        distance = math.sqrt(sum(c * c for c in xyz))
        if distance > MAX_REACH_M:
            raise ValueError(f"{xyz} is {distance:.3f} m from the base, past the {MODEL}'s reach")
        if xyz[2] < self.CAPABILITIES["min_z_m"]:
            raise ValueError(f"z = {xyz[2]:.3f} m is below the plane the base stands on")
        if self._refused_by_latch("move_to_pose"):
            return False
        # Counted before anything is read, so a stop during the read ends this move too.
        stops = self._stops
        lock = self._one(self._move_lock, "arm")
        try:
            here, here_quat = self.get_end_effector_pose()
            goal_quat = tuple(float(c) for c in (here_quat if quat is None else quat))
            norm = math.sqrt(sum(c * c for c in goal_quat))
            goal_quat = tuple(c / norm for c in goal_quat)
            # franky scales its 3.0 m/s translation limit by this factor and by ``dynamics``.
            factor = min(1.0, v / (TRANSLATION_SPEED_M_S * self.dynamics))
            angle = _quaternion_angle(goal_quat, tuple(float(c) for c in here_quat))
            estimate = tool_move_seconds(math.dist(xyz, here), angle, factor * self.dynamics)
            if estimate > MAX_MOVE_S:
                raise ValueError(f"this move would take about {estimate:.0f} s, more than {MAX_MOVE_S:.0f} s: "
                                 f"raise speed")
            franky = self._franky
            target = franky.Affine(list(xyz), list(goal_quat))
            motion = franky.CartesianMotion(target, franky.ReferenceType.Absolute, relative_dynamics_factor=factor)
            if not self._run(motion, stops, time.monotonic() + min(1.5 * estimate + 5.0, LONGEST_WAIT_S)):
                return False
            reached, reached_quat = self.get_end_effector_pose()
            if math.dist(xyz, reached) > TOOL_TOLERANCE_M or \
                    _quaternion_angle(goal_quat, tuple(float(c) for c in reached_quat)) > TOOL_TOLERANCE_RAD:
                logger.error("%s: the move ended away from the pose", MODEL)
                return False
            return True
        finally:
            lock.release()

    def recover_from_errors(self) -> bool:
        """Clear an error (after a collision, say) with franky's ``recover_from_errors()``. Call it only with the arm
        clear; True when the error is gone. The driver never calls it itself."""
        if self._refused_by_latch("recover_from_errors"):
            return False
        robot = self._ready()
        stops = self._stops
        problem = None
        with self._send_lock:
            if self._latched or self._stops != stops:
                return False
            try:
                return bool(robot.recover_from_errors())
            except Exception as exc:  # noqa: BLE001 - said below
                problem = exc
        self._failed("the error recovery failed", problem)
        return False

    def _no_gripper(self) -> bool:
        if not self._gripper_warned:
            self._gripper_warned = True
            logger.warning("%s: no Franka Hand answered at connect: gripper calls do nothing and return False", MODEL)
        return False

    def _grip(self, what: str, start: Callable[[Any], Any]) -> bool:
        if self._refused_by_latch(what):
            return False
        stops = self._stops
        self._ready()
        if self._gripper is None:
            return self._no_gripper()
        lock = self._one(self._grip_lock, "hand")
        problem = None
        try:
            with self._send_lock:
                gripper = self._gripper
                if self._latched or self._stops != stops or gripper is None:
                    return False
                try:
                    future = start(gripper)
                    self._gripping = True
                except Exception as exc:  # noqa: BLE001 - said below
                    problem = exc
            if problem is not None:
                self._failed(f"{what} was not sent", problem)
                return False
            deadline = time.monotonic() + GRIPPER_WAIT_S
            try:
                while not future.wait(POLL_S):
                    if self._latched or self._stops != stops:
                        return False
                    if time.monotonic() > deadline:
                        logger.error("%s: %s took more than %.0f s; stopping it", MODEL, what, GRIPPER_WAIT_S)
                        self.emergency_stop()
                        return False
                done = bool(future.get())
            except Exception as exc:  # noqa: BLE001 - a stopped command ends with franky's error
                if self._latched or self._stops != stops:
                    return False
                self._failed(f"{what} failed", exc)
                return False
            return done and not self._latched and self._stops == stops
        finally:
            self._gripping = False
            self._width(fresh=True)
            lock.release()

    def gripper_open(self, width: float | None = None) -> bool:
        target = GRIPPER_WIDTH_M if width is None else float(width)
        if not math.isfinite(target) or not 0.0 <= target <= GRIPPER_WIDTH_M:
            raise ValueError(f"width must be 0 to {GRIPPER_WIDTH_M} m, not {width!r}")
        return self._grip("gripper_open", lambda g: g.move_async(target, GRIPPER_SPEED_M_S))

    def gripper_close(self, force: float = 10.0) -> bool:
        """Grasp with ``force`` newtons until the fingers stop on something or meet; False on a stop."""
        force = _positive("force", force, math.inf)
        return self._grip("gripper_close", lambda g: g.grasp_async(
            0.0, GRIPPER_SPEED_M_S, force, epsilon_inner=0.005, epsilon_outer=GRIPPER_WIDTH_M))

    def gripper_get_width(self) -> float:
        """The opening, 0.0 closed to 1.0 at 0.08 m; 0.0 with no hand."""
        self._ready()
        return self._width(fresh=True)


__all__ = [
    "FR3_TABLE_RAD", "FR3_TABLE_SPEEDS_RAD_S", "FrankaFR3Adapter", "HOME_RAD", "JOINT_LIMITS_RAD", "JOINT_NAMES",
    "JOINT_SPEEDS_RAD_S", "LINUX_ONLY", "LONGEST_WAIT_S", "RECTANGLE_RAD", "RECTANGLE_SPEEDS_RAD_S", "X86_64_ONLY",
]

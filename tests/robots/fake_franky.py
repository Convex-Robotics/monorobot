"""A stand-in for franky-control 2.0.0, the parts the FR3 driver uses. No franky, no arm, no network.

``FakeFranka`` is one FR3 and its Franka Hand: seven joint angles, an end effector pose and the hand's opening.
``module(arm)`` builds a ``franky`` module whose ``Robot`` and ``Gripper`` drive it, with ``JointMotion``,
``CartesianMotion``, ``Affine``, ``RobotPose``, ``ReferenceType``, ``RealtimeConfig``, ``RelativeDynamicsFactor``
and franky's exception classes, named and shaped as in franky's own ``_franky.pyi``.

A motion started with ``asynchronous=True`` runs on a thread of its own: every joint (or the pose) moves toward the
target so that all arrive together, as franky's planner does, at the speed the motion's and the robot's relative
dynamics factors give of the joint speed limits (the Cartesian ones for a ``CartesianMotion``), times ``speedup``.
``stop()`` ends it where it is, and the next ``join_motion`` raises ``ControlException``, as libfranka does for a
preempted motion. A link lost mid-motion (``lost`` set True) ends it with ``NetworkException``, as libfranka's
communication timeout does. ``before_read``, when set, runs at the start of each joint or pose read, so a test can
hold a read while another thread stops the arm. The pose is kept on its own: a joint motion leaves it, a Cartesian
motion moves it and leaves the joints (this stand-in does no kinematics). The hand's ``move_async`` and
``grasp_async`` run the same way and a hand ``stop()`` ends them with False.

Every call that sends something is recorded on the arm's recorder (channel ``franky``); a motion started, a hand
move or grasp and an error recovery are the motions. ``modules(arm)`` returns the module to put in place; a driver
process puts it in ``sys.modules`` itself.
"""

from __future__ import annotations

import math
import threading
import time
import types
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

CHANNEL = "franky"
MOTION = frozenset({"move", "gripper move_async", "gripper grasp_async", "gripper move", "gripper grasp",
                    "gripper open", "gripper homing", "recover_from_errors"})
# The maker's FR3 table, franky's default joint speed limits.
TABLE_SPEEDS = (2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26)
TRANSLATION_SPEED = 3.0
ROTATION_SPEED = 2.5
STEP_S = 0.005
START_Q = (0.0, -math.pi / 4, 0.0, -3 * math.pi / 4, 0.0, math.pi / 2, math.pi / 4)
# The hand pointing down, below and in front of the base.
START_XYZ = (0.307, 0.0, 0.487)
START_QUAT = (1.0, 0.0, 0.0, 0.0)


def moves(channel: str, what: str, args: tuple, kwargs: dict) -> bool:
    return what in MOTION


class Records(Protocol):
    def add(self, channel: str, what: str, args: tuple = (), kwargs: dict | None = None) -> Any: ...


# franky's exception classes: each a plain Exception, as in _franky.pyi.
class FrankyException(Exception):
    pass


class ControlException(Exception):
    pass


class CommandException(Exception):
    pass


class NetworkException(Exception):
    pass


class RealtimeException(Exception):
    pass


class InvalidOperationException(Exception):
    pass


class IncompatibleVersionException(Exception):
    pass


class GripperException(Exception):
    pass


class _Enum:
    def __init__(self, name: str, value: int) -> None:
        self.name, self.value = name, value

    def __repr__(self) -> str:
        return f"<{self.name}: {self.value}>"


class RealtimeConfig:
    Enforce = _Enum("Enforce", 0)
    Ignore = _Enum("Ignore", 1)


class ReferenceType:
    Absolute = _Enum("Absolute", 0)
    Relative = _Enum("Relative", 1)


class RobotMode:
    Other, Idle, Move, Guiding, Reflex, UserStopped, AutomaticErrorRecovery = (
        _Enum(name, i) for i, name in enumerate(
            ("Other", "Idle", "Move", "Guiding", "Reflex", "UserStopped", "AutomaticErrorRecovery")))


class RelativeDynamicsFactor:
    def __init__(self, velocity: float = 1.0, acceleration: float | None = None, jerk: float | None = None) -> None:
        for value in (velocity, acceleration, jerk):
            if value is not None and not 0.0 < float(value) <= 1.0:
                raise ValueError("relative dynamics factors must be in (0, 1]")
        self.velocity = float(velocity)
        self.acceleration = float(velocity if acceleration is None else acceleration)
        self.jerk = float(velocity if jerk is None else jerk)


def _factor(value: Any) -> float:
    if isinstance(value, RelativeDynamicsFactor):
        return value.velocity
    value = float(value)
    if not 0.0 < value <= 1.0:
        raise ValueError(f"relative dynamics factor {value} is not in (0, 1]")
    return value


class Affine:
    def __init__(self, translation: Sequence[float] = (0.0, 0.0, 0.0),
                 quaternion: Sequence[float] = (0.0, 0.0, 0.0, 1.0)) -> None:
        self.translation = np.array(translation, dtype=float).reshape(3)
        q = np.array(quaternion, dtype=float).reshape(4)
        self.quaternion = q / np.linalg.norm(q)

    def __repr__(self) -> str:
        return f"Affine({list(self.translation)}, {list(self.quaternion)})"


class RobotPose:
    def __init__(self, end_effector_pose: Affine, elbow_state: Any = None) -> None:
        self.end_effector_pose = end_effector_pose
        self.elbow_state = elbow_state


class JointMotion:
    def __init__(self, target: Sequence[float], reference_type: Any = ReferenceType.Absolute,
                 relative_dynamics_factor: Any = 1.0, return_when_finished: bool = True) -> None:
        self.target = [float(v) for v in target]
        if len(self.target) != 7:
            raise ValueError("a JointMotion needs 7 joint positions")
        self.reference_type = reference_type
        self.relative_dynamics_factor = _factor(relative_dynamics_factor)
        self.return_when_finished = return_when_finished


class CartesianMotion:
    def __init__(self, target: Any, reference_type: Any = ReferenceType.Absolute,
                 relative_dynamics_factor: Any = 1.0, return_when_finished: bool = True, ee_frame: Any = None) -> None:
        self.target = target.end_effector_pose if isinstance(target, RobotPose) else target
        self.reference_type = reference_type
        self.relative_dynamics_factor = _factor(relative_dynamics_factor)
        self.return_when_finished = return_when_finished


class BoolFuture:
    def __init__(self) -> None:
        self._done = threading.Event()
        self._result = False

    def finish(self, result: bool) -> None:
        self._result = result
        self._done.set()

    def wait(self, timeout: float | None = None) -> bool:
        return self._done.wait(timeout)

    def get(self) -> bool:
        self._done.wait()
        return self._result


def _quaternion_angle(a: np.ndarray, b: np.ndarray) -> float:
    return 2.0 * math.acos(min(1.0, abs(float(np.dot(a, b)))))


@dataclass
class FakeFranka:
    """One FR3 and its hand. ``refuse`` makes the next ``Robot`` fail as an arm that is off or unreachable does;
    ``realtime_kernel`` False makes ``RealtimeConfig.Enforce`` fail; ``no_hand`` makes ``Gripper`` fail."""

    recorder: Records
    speedup: float = 1.0
    q: list[float] = field(default_factory=lambda: list(START_Q))
    xyz: np.ndarray = field(default_factory=lambda: np.array(START_XYZ))
    quat: np.ndarray = field(default_factory=lambda: np.array(START_QUAT))
    width: float = 0.08
    # The width at which a grasp's fingers stop on something; 0.0 is an empty hand.
    object_width: float = 0.0
    refuse: bool = False
    realtime_kernel: bool = True
    no_hand: bool = False
    errors: bool = False
    lost: bool = False
    before_read: Callable[[], None] | None = None
    # A Cartesian target further than this from the base ends the motion with an error, as one out of reach does.
    reach_m: float = 1.2
    joint_speeds: list[float] = field(default_factory=lambda: list(TABLE_SPEEDS))
    lock: threading.Lock = field(default_factory=threading.Lock)
    robots: list[Any] = field(default_factory=list)
    _motion: threading.Thread | None = None
    _halt: threading.Event = field(default_factory=threading.Event)
    _done: threading.Event = field(default_factory=threading.Event)
    _error: BaseException | None = None
    _grip_halt: threading.Event = field(default_factory=threading.Event)

    def __post_init__(self) -> None:
        self._done.set()

    def record(self, what: str, *args: Any, **kwargs: Any) -> None:
        self.recorder.add(CHANNEL, what, args, kwargs)

    def _read(self) -> None:
        if self.before_read is not None:
            self.before_read()
        self._check_link()

    def _check_link(self) -> None:
        if self.lost:
            raise NetworkException("libfranka: Network exception: Connection timeout")

    @property
    def moving(self) -> bool:
        return not self._done.is_set()

    # ---------------------------------------------------------------- the arm

    def start(self, motion: Any, robot_factor: float) -> None:
        self._check_link()
        with self.lock:
            if not self._done.is_set():
                raise InvalidOperationException("this stand-in runs one motion at a time")
            if self.errors:
                raise ControlException("libfranka: Move command rejected: the robot is in an error state")
            factor = motion.relative_dynamics_factor * robot_factor
            if isinstance(motion, JointMotion):
                kind, target = "joint", np.array(motion.target)
                self.record("move", "JointMotion", list(motion.target),
                            relative_dynamics_factor=motion.relative_dynamics_factor)
                start = np.array(self.q)
                travel = np.abs(target - start)
                seconds = max(float(d) / (v * factor) for d, v in zip(travel, self.joint_speeds, strict=True))
                goal: tuple[np.ndarray, ...] = (target,)
                begin: tuple[np.ndarray, ...] = (start,)
            else:
                kind = "cartesian"
                pose = motion.target
                self.record("move", "CartesianMotion", list(map(float, pose.translation)),
                            list(map(float, pose.quaternion)), relative_dynamics_factor=motion.relative_dynamics_factor)
                begin = (self.xyz.copy(), self.quat.copy())
                goal_quat = pose.quaternion if np.dot(pose.quaternion, begin[1]) >= 0 else -pose.quaternion
                goal = (pose.translation.copy(), goal_quat)
                seconds = max(float(np.linalg.norm(goal[0] - begin[0])) / (TRANSLATION_SPEED * factor),
                              _quaternion_angle(goal[1], begin[1]) / (ROTATION_SPEED * factor))
                if float(np.linalg.norm(goal[0])) > self.reach_m:
                    seconds = 0.0
            self._halt.clear()
            self._done.clear()
            self._error = None
            seconds = seconds / self.speedup
            thread = threading.Thread(target=self._run, args=(kind, begin, goal, seconds), daemon=True,
                                      name="fake-franka-motion")
            self._motion = thread
            thread.start()

    def _run(self, kind: str, begin: tuple[np.ndarray, ...], goal: tuple[np.ndarray, ...], seconds: float) -> None:
        if kind == "cartesian" and float(np.linalg.norm(goal[0])) > self.reach_m:
            with self.lock:
                self._error = ControlException("libfranka: Motion aborted by reflex! [\"cartesian_reflex\"]")
                self.errors = True
                self._done.set()
            return
        started = time.monotonic()
        while True:
            fraction = 1.0 if seconds <= 0 else min(1.0, (time.monotonic() - started) / seconds)
            with self.lock:
                if self._halt.is_set():
                    self._error = ControlException("libfranka: Motion aborted: the motion was stopped")
                    self._done.set()
                    return
                if self.lost:
                    self._error = NetworkException("libfranka: Network exception: Connection timeout")
                    self._done.set()
                    return
                if kind == "joint":
                    self.q = [float(v) for v in begin[0] + fraction * (goal[0] - begin[0])]
                else:
                    self.xyz = begin[0] + fraction * (goal[0] - begin[0])
                    q = begin[1] + fraction * (goal[1] - begin[1])
                    self.quat = q / np.linalg.norm(q)
                if fraction >= 1.0:
                    self._done.set()
                    return
            time.sleep(STEP_S)

    def join(self, timeout: float | None) -> bool:
        if not self._done.wait(timeout):
            return False
        with self.lock:
            error, self._error = self._error, None
        if error is not None:
            raise error
        return True

    def stop(self) -> None:
        self._check_link()
        self.record("stop")
        self._halt.set()
        self._grip_halt.set()
        self._done.wait(1.0)

    # ---------------------------------------------------------------- the hand

    def grip(self, what: str, target: float, speed: float, *args: Any, **kwargs: Any) -> BoolFuture:
        self._check_link()
        self.record(f"gripper {what}", target, speed, *args, **kwargs)
        future = BoolFuture()
        self._grip_halt.clear()
        stop_at = max(target, self.object_width) if what == "grasp_async" else target

        def run() -> None:
            start, began = self.width, time.monotonic()
            seconds = abs(stop_at - start) / speed / self.speedup
            while True:
                fraction = 1.0 if seconds <= 0 else min(1.0, (time.monotonic() - began) / seconds)
                if self._grip_halt.is_set():
                    future.finish(False)
                    return
                self.width = start + fraction * (stop_at - start)
                if fraction >= 1.0:
                    future.finish(True)
                    return
                time.sleep(STEP_S)

        threading.Thread(target=run, daemon=True, name="fake-franka-hand").start()
        return future


class _VectorLimit:
    def __init__(self, arm: FakeFranka, name: str) -> None:
        self._arm, self._name = arm, name

    def set(self, value: Sequence[float]) -> None:
        self._arm.record(f"{self._name}.set", [float(v) for v in value])
        if self._name == "joint_velocity_limit":
            self._arm.joint_speeds = [float(v) for v in value]

    def get(self) -> list[float]:
        return list(self._arm.joint_speeds)


def module(arm: FakeFranka) -> types.ModuleType:
    """A ``franky`` module whose Robot and Gripper drive ``arm``."""

    class Robot:
        degrees_of_freedom = 7

        def __init__(self, fci_hostname: str, relative_dynamics_factor: Any = 1.0,
                     realtime_config: Any = RealtimeConfig.Enforce, **kwargs: Any) -> None:
            arm.record("Robot", fci_hostname, relative_dynamics_factor=_factor(relative_dynamics_factor),
                       realtime_config=realtime_config.name)
            if arm.refuse:
                raise NetworkException(f"libfranka: Connection to {fci_hostname} timed out")
            if realtime_config is RealtimeConfig.Enforce and not arm.realtime_kernel:
                raise RealtimeException("libfranka: unable to set realtime scheduling: Operation not permitted")
            self.fci_hostname = fci_hostname
            self._factor = _factor(relative_dynamics_factor)
            self.joint_velocity_limit = _VectorLimit(arm, "joint_velocity_limit")
            arm.robots.append(self)

        @property
        def relative_dynamics_factor(self) -> RelativeDynamicsFactor:
            return RelativeDynamicsFactor(self._factor)

        def move(self, motion: Any, asynchronous: bool = False, **kwargs: Any) -> None:
            arm.start(motion, self._factor)
            if not asynchronous:
                arm.join(None)

        def join_motion(self, timeout: float | None = None) -> bool:
            return arm.join(timeout)

        def poll_motion(self) -> bool:
            return arm.moving

        def stop(self) -> None:
            arm.stop()

        def recover_from_errors(self) -> bool:
            arm._check_link()
            arm.record("recover_from_errors")
            arm.errors = False
            return True

        @property
        def is_in_control(self) -> bool:
            return arm.moving

        @property
        def has_errors(self) -> bool:
            arm._check_link()
            return arm.errors

        @property
        def current_joint_positions(self) -> np.ndarray:
            arm._read()
            with arm.lock:
                return np.array(arm.q)

        @property
        def current_pose(self) -> RobotPose:
            arm._read()
            with arm.lock:
                return RobotPose(Affine(arm.xyz.copy(), arm.quat.copy()))

        @property
        def state(self) -> types.SimpleNamespace:
            arm._check_link()
            mode = RobotMode.Reflex if arm.errors else RobotMode.Move if arm.moving else RobotMode.Idle
            with arm.lock:
                return types.SimpleNamespace(robot_mode=mode, q=np.array(arm.q))

    class Gripper:
        def __init__(self, fci_hostname: str) -> None:
            arm.record("Gripper", fci_hostname)
            if arm.refuse or arm.no_hand:
                raise NetworkException(f"libfranka gripper: Connection to {fci_hostname} timed out")

        @property
        def width(self) -> float:
            arm._check_link()
            return float(arm.width)

        @property
        def max_width(self) -> float:
            return 0.08

        def move_async(self, width: float, speed: float) -> BoolFuture:
            return arm.grip("move_async", float(width), float(speed))

        def grasp_async(self, width: float, speed: float, force: float, epsilon_inner: float = 0.005,
                        epsilon_outer: float = 0.005) -> BoolFuture:
            return arm.grip("grasp_async", float(width), float(speed), float(force), epsilon_inner=epsilon_inner,
                            epsilon_outer=epsilon_outer)

        def stop(self) -> bool:
            arm.record("gripper stop")
            arm._grip_halt.set()
            return True

    found = types.ModuleType("franky", "A stand-in for franky-control 2.0.0 (tests/robots/fake_franky.py).")
    for name, value in {
        "Robot": Robot, "Gripper": Gripper, "JointMotion": JointMotion, "CartesianMotion": CartesianMotion,
        "Affine": Affine, "RobotPose": RobotPose, "ReferenceType": ReferenceType, "RealtimeConfig": RealtimeConfig,
        "RelativeDynamicsFactor": RelativeDynamicsFactor, "RobotMode": RobotMode, "BoolFuture": BoolFuture,
        "Exception": FrankyException, "ControlException": ControlException, "CommandException": CommandException,
        "NetworkException": NetworkException, "RealtimeException": RealtimeException,
        "InvalidOperationException": InvalidOperationException,
        "IncompatibleVersionException": IncompatibleVersionException, "GripperException": GripperException,
    }.items():
        setattr(found, name, value)
    return found


def modules(arm: FakeFranka) -> dict[str, types.ModuleType]:
    """The modules to put in ``sys.modules``: ``franky`` only."""
    return {"franky": module(arm)}


__all__ = ["CHANNEL", "MOTION", "FakeFranka", "START_Q", "modules", "moves"]

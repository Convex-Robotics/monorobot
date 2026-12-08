"""A stand-in for panda-python 1.1.1 (module ``panda_py``), the parts the Panda driver uses, named and shaped as in
its own ``_core.pyi`` and ``libfranka.pyi``. ``modules(arm)`` builds the modules around one ``FakePanda``.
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

CHANNEL = "panda_py"
MOTION = frozenset({"move_to_joint_position", "move_to_pose", "automatic_error_recovery", "gripper move",
                    "gripper grasp", "gripper homing", "Desk"})
# The FER's joint speeds, panda-python's kQMaxVelocity.
JOINT_SPEEDS = (2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61)
AXIS_SPEED = 1.7
ROTATION_SPEED = 2.5
STEP_S = 0.005
START_Q = (0.0, -math.pi / 4, 0.0, -3 * math.pi / 4, 0.0, math.pi / 2, math.pi / 4)
# The hand pointing down, below and in front of the base: a rotation of pi about x.
START_XYZ = (0.307, 0.0, 0.487)
START_QUAT = (1.0, 0.0, 0.0, 0.0)
PANDA_SERVER_VERSION = 5
MODES = ("Other", "Idle", "Move", "Guiding", "Reflex", "UserStopped", "AutomaticErrorRecovery")


def moves(channel: str, what: str, args: tuple, kwargs: dict) -> bool:
    return what in MOTION


class Records(Protocol):
    def add(self, channel: str, what: str, args: tuple = (), kwargs: dict | None = None) -> Any: ...


class _Enum:
    def __init__(self, name: str, value: int) -> None:
        self.name, self.value = name, value

    def __repr__(self) -> str:
        return f"<{self.name}: {self.value}>"


class RealtimeConfig:
    kEnforce = _Enum("kEnforce", 0)
    kIgnore = _Enum("kIgnore", 1)


class RobotMode:
    kOther, kIdle, kMove, kGuiding, kReflex, kUserStopped, kAutomaticErrorRecovery = (
        _Enum(f"k{name}", i) for i, name in enumerate(MODES))


def mode(name: str) -> _Enum:
    return getattr(RobotMode, f"k{name}")


class Errors:
    """libfranka's errors: true when any is set; its repr names them."""

    def __init__(self, names: Sequence[str] = ()) -> None:
        self._names = list(names)

    def __bool__(self) -> bool:
        return bool(self._names)

    def __repr__(self) -> str:
        return "[" + ", ".join(f'"{n}"' for n in self._names) + "]"


class IncompatibleVersionError(RuntimeError):
    def __init__(self, server_version: int, library_version: int) -> None:
        self.server_version, self.library_version = server_version, library_version
        super().__init__(f"The robot speaks protocol version {server_version}, but this panda-py was built with a "
                         f"libfranka that speaks version {library_version}.")


def _matrix(xyz: np.ndarray, quat: np.ndarray) -> list[float]:
    """O_T_EE: a 4x4 transform, column-major, from a position and a quaternion (qx, qy, qz, qw)."""
    x, y, z, w = (float(c) for c in quat / np.linalg.norm(quat))
    rotation = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    out = np.eye(4)
    out[:3, :3] = rotation
    out[:3, 3] = xyz
    return [float(v) for v in out.flatten(order="F")]


@dataclass
class RobotState:
    q: list[float]
    O_T_EE: list[float]
    robot_mode: _Enum
    current_errors: Errors


def _quaternion_angle(a: np.ndarray, b: np.ndarray) -> float:
    return 2.0 * math.acos(min(1.0, abs(float(np.dot(a, b)))))


@dataclass
class FakePanda:
    """One Panda and its hand. ``refuse`` makes the next ``Panda`` fail as an arm that is off or unreachable does;
    ``realtime_kernel`` False makes ``kEnforce`` fail; ``server_version`` other than 5 fails as libfranka 0.9.2's
    version check does; ``no_hand`` makes ``Gripper`` fail. ``mode`` and ``errors`` are what the arm reports."""

    recorder: Records
    speedup: float = 1.0
    q: list[float] = field(default_factory=lambda: list(START_Q))
    xyz: np.ndarray = field(default_factory=lambda: np.array(START_XYZ))
    quat: np.ndarray = field(default_factory=lambda: np.array(START_QUAT))
    width: float = 0.08
    # The width at which a grasp's fingers stop on something; 0.0 is an empty hand.
    object_width: float = 0.0
    mode: str = "Idle"
    errors: list[str] = field(default_factory=list)
    refuse: bool = False
    realtime_kernel: bool = True
    server_version: int = PANDA_SERVER_VERSION
    no_hand: bool = False
    lost: bool = False
    land_off_rad: float = 0.0
    land_off_m: float = 0.0
    # Called at each state read, so a test can hold a read while another thread stops the arm.
    before_read: Callable[[], None] | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)
    # The control loop is running: libfranka refuses ``read_once()``.
    _moving: bool = False
    # panda-python's controller counts as running after a move returns, until ``stop_controller()`` or the next move
    # (``JointPosition::isRunning``): ``is_moving()`` stays True and ``get_state()`` gives ``_cached``.
    _controller: bool = False
    _cached: RobotState | None = None
    _halt: threading.Event = field(default_factory=threading.Event)
    _grip_halt: threading.Event = field(default_factory=threading.Event)

    def record(self, what: str, *args: Any, **kwargs: Any) -> None:
        self.recorder.add(CHANNEL, what, args, kwargs)

    def _check_link(self) -> None:
        if self.lost:
            raise RuntimeError("libfranka: Connection timeout. Please check your network connection or settings.")

    @property
    def moving(self) -> bool:
        return self._moving

    @property
    def controller_running(self) -> bool:
        return self._controller

    def _now(self) -> RobotState:
        return RobotState(list(self.q), _matrix(self.xyz, self.quat), mode(self.mode), Errors(self.errors))

    def state(self) -> RobotState:
        """The arm's state as libfranka's ``read_once()`` gives it."""
        if self.before_read is not None:
            self.before_read()
        self._check_link()
        with self.lock:
            return self._now()

    def panda_state(self) -> RobotState:
        """panda-python's ``get_state()``: the control loop's last state while a controller counts as running, else
        the arm read afresh (``Panda::refreshState``)."""
        if self.before_read is not None:
            self.before_read()
        with self.lock:
            if self._controller and self._cached is not None:
                return self._cached
        self._check_link()
        with self.lock:
            self._cached = self._now()
            return self._cached

    def stop_controller(self) -> None:
        """panda-python's ``stop_controller()``: the controller no longer counts as running."""
        with self.lock:
            self._controller = False


    def _recover(self) -> None:
        """panda-python's ``Panda::recover`` (``src/panda.cpp:377-385``): run on its own before each move."""
        if self.errors or self.mode in ("Reflex", "Other"):
            self.record("automatic_error_recovery")
            self.errors = []
            self.mode = "Idle"

    def _run(self, seconds: float, step: Callable[[float], None], finish: Callable[[], None]) -> bool:
        """Move by ``step(fraction)`` over ``seconds``; False when a stop ends it first. Already at the target, it
        returns True with no controller started, as panda-python does."""
        if seconds <= 0:
            finish()
            return True
        self._halt.clear()
        with self.lock:
            self._moving = True
            self._controller = True
            self.mode = "Move"
            self._cached = self._now()
        try:
            started = time.monotonic()
            while True:
                fraction = 1.0 if seconds <= 0 else min(1.0, (time.monotonic() - started) / seconds)
                with self.lock:
                    if self._halt.is_set():
                        return False
                    if self.lost:
                        return False
                    step(fraction)
                    self._cached = self._now()      # the control loop writes panda-python's state at each step
                    if fraction >= 1.0:
                        finish()
                        return True
                time.sleep(STEP_S)
        finally:
            with self.lock:
                self._moving = False
                self.mode = "Idle"

    def move_joints(self, target: Sequence[float], speed_factor: float, **kwargs: Any) -> bool:
        self._check_link()
        goal = np.array([float(v) for v in target])
        self.record("move_to_joint_position", [float(v) for v in goal], speed_factor=float(speed_factor), **kwargs)
        if not 1e-3 <= speed_factor:
            raise ValueError(f"speed_factor must be at least 0.001, got {speed_factor}.")
        self.stop_controller()
        self._recover()
        begin = np.array(self.q)
        seconds = max(abs(float(d)) / (v * speed_factor) for d, v in zip(goal - begin, JOINT_SPEEDS, strict=True))
        seconds /= self.speedup

        def step(fraction: float) -> None:
            self.q = [float(v) for v in begin + fraction * (goal - begin)]

        def finish() -> None:
            self.q = [float(v) + self.land_off_rad for v in goal]

        return self._run(seconds, step, finish)

    def move_pose(self, position: Sequence[float], orientation: Sequence[float], speed_factor: float,
                  **kwargs: Any) -> bool:
        self._check_link()
        goal = np.array([float(v) for v in position])
        quat = np.array([float(v) for v in orientation])
        quat = quat / np.linalg.norm(quat)
        self.record("move_to_pose", [float(v) for v in goal], [float(v) for v in quat],
                    speed_factor=float(speed_factor), **kwargs)
        if not 1e-3 <= speed_factor:
            raise ValueError(f"speed_factor must be at least 0.001, got {speed_factor}.")
        self.stop_controller()
        self._recover()
        begin, begin_quat = self.xyz.copy(), self.quat.copy()
        if float(np.dot(quat, begin_quat)) < 0:
            quat = -quat
        # Each of x, y and z on its own at 1.7 m/s times the factor, as panda-python plans.
        seconds = max(max(abs(float(d)) for d in goal - begin) / (AXIS_SPEED * speed_factor),
                      _quaternion_angle(quat, begin_quat) / (ROTATION_SPEED * speed_factor)) / self.speedup

        def step(fraction: float) -> None:
            self.xyz = begin + fraction * (goal - begin)
            q = begin_quat + fraction * (quat - begin_quat)
            self.quat = q / np.linalg.norm(q)

        def finish() -> None:
            self.xyz = goal + np.array([self.land_off_m, 0.0, 0.0])
            self.quat = quat

        return self._run(seconds, step, finish)

    def stop(self) -> None:
        self._check_link()
        self.record("stop")
        self._halt.set()


    def grip(self, what: str, target: float, speed: float, *args: Any, **kwargs: Any) -> bool:
        self._check_link()
        self.record(f"gripper {what}", target, speed, *args, **kwargs)
        self._grip_halt.clear()
        stop_at = max(target, self.object_width) if what == "grasp" else target
        start, began = self.width, time.monotonic()
        seconds = abs(stop_at - start) / speed / self.speedup
        while True:
            fraction = 1.0 if seconds <= 0 else min(1.0, (time.monotonic() - began) / seconds)
            if self._grip_halt.is_set():
                return False
            self.width = start + fraction * (stop_at - start)
            if fraction >= 1.0:
                return True
            time.sleep(STEP_S)


def modules(arm: FakePanda) -> dict[str, types.ModuleType]:
    class Robot:
        def stop(self) -> None:
            arm.stop()

        def server_version(self) -> int:
            arm._check_link()
            return arm.server_version

        def automatic_error_recovery(self) -> None:
            arm._check_link()
            arm.record("automatic_error_recovery")
            arm.errors = []
            arm.mode = "Idle"

        def read_once(self) -> RobotState:
            if arm.moving:
                raise RuntimeError("libfranka robot: Cannot perform this operation while another control or read "
                                   "operation is running.")
            return arm.state()

    robot = Robot()

    class GripperState:
        def __init__(self, width: float) -> None:
            self.width, self.max_width, self.is_grasped, self.temperature = width, 0.08, False, 30

    class Gripper:
        def __init__(self, franka_address: str) -> None:
            arm.record("Gripper", franka_address)
            if arm.refuse or arm.no_hand:
                raise RuntimeError("libfranka gripper: Connection timeout. Please check your network connection.")

        def server_version(self) -> int:
            return 3

        def read_once(self) -> GripperState:
            arm._check_link()
            return GripperState(float(arm.width))

        def move(self, width: float, speed: float) -> bool:
            return arm.grip("move", float(width), float(speed))

        def grasp(self, width: float, speed: float, force: float, epsilon_inner: float = 0.005,
                  epsilon_outer: float = 0.005) -> bool:
            return arm.grip("grasp", float(width), float(speed), float(force), epsilon_inner=epsilon_inner,
                            epsilon_outer=epsilon_outer)

        def homing(self) -> bool:
            return arm.grip("homing", 0.08, 0.05)

        def stop(self) -> bool:
            arm.record("gripper stop")
            arm._grip_halt.set()
            return True

    class Panda:
        def __init__(self, hostname: str, name: str = "panda", realtime_config: Any = RealtimeConfig.kIgnore) -> None:
            arm.record("Panda", hostname, realtime_config=realtime_config.name)
            if arm.refuse:
                raise RuntimeError("libfranka: Connection timeout. Please check your network connection or settings.")
            if arm.server_version != PANDA_SERVER_VERSION:
                raise IncompatibleVersionError(arm.server_version, PANDA_SERVER_VERSION)
            if realtime_config is RealtimeConfig.kEnforce and not arm.realtime_kernel:
                raise RuntimeError("libfranka: Running kernel does not have realtime capabilities.")
            self.hostname = hostname

        def get_robot(self) -> Robot:
            return robot

        def get_state(self) -> RobotState:
            return arm.panda_state()

        def is_moving(self) -> bool:
            return arm.controller_running

        def stop_controller(self) -> None:
            arm.stop_controller()

        def move_to_joint_position(self, positions: Any, speed_factor: float = 0.2, **kwargs: Any) -> bool:
            return arm.move_joints(list(np.asarray(positions, dtype=float).reshape(7)), float(speed_factor), **kwargs)

        def move_to_pose(self, position: Any, orientation: Any, speed_factor: float = 0.2, **kwargs: Any) -> bool:
            return arm.move_pose(list(np.asarray(position, dtype=float).reshape(3)),
                                 list(np.asarray(orientation, dtype=float).reshape(4)), float(speed_factor), **kwargs)

        def recover(self) -> None:
            arm._recover()

    class Desk:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            arm.record("Desk", *args, **kwargs)
            raise AssertionError("the Panda driver never uses panda-python's Desk")

    libfranka = types.ModuleType("panda_py.libfranka", "A stand-in for panda-python 1.1.1's libfranka bindings.")
    for name, value in {"Robot": Robot, "Gripper": Gripper, "GripperState": GripperState,
                        "RealtimeConfig": RealtimeConfig, "RobotMode": RobotMode, "RobotState": RobotState,
                        "Errors": Errors}.items():
        setattr(libfranka, name, value)
    exceptions = types.ModuleType("panda_py.exceptions")
    exceptions.IncompatibleVersionError = IncompatibleVersionError  # type: ignore[attr-defined]
    package = types.ModuleType("panda_py", "A stand-in for panda-python 1.1.1 (tests/robots/fake_panda.py).")
    for name, value in {"Panda": Panda, "Desk": Desk, "IncompatibleVersionError": IncompatibleVersionError,
                        "libfranka": libfranka, "exceptions": exceptions, "__version__": "1.1.1"}.items():
        setattr(package, name, value)
    package.__path__ = []  # type: ignore[attr-defined]
    return {"panda_py": package, "panda_py.libfranka": libfranka, "panda_py.exceptions": exceptions}


__all__ = ["CHANNEL", "MOTION", "FakePanda", "START_Q", "mode", "modules", "moves"]

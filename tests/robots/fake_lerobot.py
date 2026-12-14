"""A stand-in for LeRobot 0.7.1's SO arm classes, its serial motor bus and its kinematics, for the SO-101, SO-100,
LeKiwi and XLeRobot drivers, with no lerobot installed. ``modules()`` returns the modules; ``install()`` puts them
in place.
"""

from __future__ import annotations

import enum
import importlib.machinery
import math
import sys
import threading
import types
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pytest

from tests.robots.record import Recorder
from tests.robots.urdf_chain import UrdfChain

MOTORS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
CHANNEL = "lerobot"
MOTION = frozenset({"send_action", "send_feedback", "write Goal_Position"})
STEPS = 4095


def moves(channel: str, what: str, args: tuple, kwargs: dict) -> bool:
    if what == "sync_write Goal_Velocity":
        return any(args[0].values())        # a zero speed stops the wheels
    return what in MOTION or what == "sync_write Goal_Position"


class Records(Protocol):
    def add(self, channel: str, what: str, args: tuple = (), kwargs: dict | None = None) -> Any: ...


@dataclass
class Calibration:
    """LeRobot's MotorCalibration, as far as the drivers read it."""

    id: int
    drive_mode: int = 0
    homing_offset: int = 0
    range_min: int = 1047
    range_max: int = 3047


@dataclass
class FakeArm:
    """One SO arm's six motors. Positions are LeRobot's units; ``connect_fails`` makes the next bus open fail, and a
    motor in ``torque_off_refused`` keeps its torque when told to let go (the others still let go, as in 0.7.1)."""

    recorder: Records
    present: dict[str, float] = field(default_factory=lambda: {**dict.fromkeys(MOTORS[:-1], 0.0), "gripper": 50.0})
    torque: dict[str, bool] = field(default_factory=lambda: dict.fromkeys(MOTORS, False))
    volts: float = 12.1
    connect_fails: bool = False
    torque_off_refused: set[str] = field(default_factory=set)
    limp_goals: list[dict[str, float]] = field(default_factory=list)
    open: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)

    def record(self, what: str, *args: Any, **kwargs: Any) -> None:
        self.recorder.add(CHANNEL, what, args, kwargs)

    def goal(self, values: Mapping[str, float]) -> None:
        with self.lock:
            limp = {}
            for motor, value in values.items():
                if self.torque[motor]:
                    self.present[motor] = float(value)
                else:
                    limp[motor] = float(value)
            if limp:
                self.limp_goals.append(limp)


# LeRobot 0.7.1's connect() when the port opens and no motor answers (motors_bus.py, _assert_motors_exist).
_SILENT = ("SerialMotorsBus motor check failed on port '{port}':\n\nMissing motor IDs:\n  - 1 (expected model: 777)")
# What the stand-in's torque-off raises when some motors kept their torque (0.7.1 names them).
_TORQUE_OFF_REFUSED = "Failed to disable the torque of motors {motors}"


def _raw(degrees: float) -> int:
    return int(round(degrees * STEPS / 360 + STEPS / 2))


class FakeBus:
    def __init__(self, arm: FakeArm) -> None:
        self.arm = arm
        self.calibration = {motor: Calibration(id=i + 1) for i, motor in enumerate(MOTORS)}

    @property
    def is_connected(self) -> bool:
        return self.arm.open

    def connect(self) -> None:
        if self.arm.connect_fails:
            raise RuntimeError(_SILENT.format(port="/dev/fake"))
        self.arm.open = True
        self.arm.record("connect")

    def disconnect(self, disable_torque: bool = True) -> None:
        """As LeRobot 0.7.1's: nothing on a closed bus, and the port closes even when the torque-off fails."""
        if not self.arm.open:
            return
        try:
            if disable_torque:
                self.disable_torque(num_retry=5)
        finally:
            self.arm.open = False
            self.arm.record("disconnect", disable_torque=disable_torque)

    def _need_open(self) -> None:
        if not self.arm.open:
            raise ConnectionError("the bus is not open")

    def sync_read(self, name: str, motors: Sequence[str] | None = None, *, normalize: bool = True,
                  num_retry: int = 0) -> dict[str, Any]:
        self._need_open()
        names = list(MOTORS) if motors is None else list(motors)
        with self.arm.lock:
            if name == "Present_Position":
                if normalize:
                    return {m: self.arm.present[m] for m in names}
                return {m: _raw(self.arm.present[m]) for m in names}
            if name == "Torque_Enable":
                return {m: int(self.arm.torque[m]) for m in names}
            if name == "Present_Voltage":
                return dict.fromkeys(names, int(round(self.arm.volts * 10)))
            if name == "Present_Temperature":
                return dict.fromkeys(names, 31)
        raise KeyError(name)

    def write(self, name: str, motor: str, value: float, *, normalize: bool = True, num_retry: int = 0) -> None:
        self._need_open()
        self.arm.record(f"write {name}", motor, value)
        if name == "Goal_Position":
            self.arm.goal({motor: value if normalize else (value - STEPS / 2) * 360 / STEPS})

    def enable_torque(self, motors: Sequence[str] | None = None) -> None:
        self._need_open()
        for motor in MOTORS if motors is None else motors:
            self.arm.torque[motor] = True
        self.arm.record("enable_torque", tuple(MOTORS if motors is None else motors))

    def disable_torque(self, motors: Sequence[str] | None = None, num_retry: int = 0) -> None:
        """As LeRobot 0.7.1's: every motor is tried, then the ones that refused are named."""
        self._need_open()
        refused = []
        for motor in MOTORS if motors is None else motors:
            if motor in self.arm.torque_off_refused:
                refused.append(motor)
            else:
                self.arm.torque[motor] = False
        self.arm.record("disable_torque", tuple(MOTORS if motors is None else motors))
        if refused:
            raise ConnectionError(_TORQUE_OFF_REFUSED.format(motors=refused))

    def write_calibration(self, calibration: Any) -> None:
        self.arm.record("write_calibration")


class _Config:
    def __init__(self, port: str, id: str | None = None, calibration_dir: Path | None = None,  # noqa: A002
                 use_degrees: bool = True, **rest: Any) -> None:
        self.port, self.id, self.calibration_dir, self.use_degrees = port, id, calibration_dir, use_degrees
        self.disable_torque_on_disconnect = True
        for key, value in rest.items():
            setattr(self, key, value)


class _Device:
    def __init__(self, config: _Config, arm: FakeArm) -> None:
        self.config = config
        self.id = config.id
        self.bus = FakeBus(arm)
        self.arm = arm
        self.cameras: dict[str, Any] = {}
        self.calibration = self.bus.calibration
        self.calibration_fpath = Path(config.calibration_dir or ".") / f"{config.id}.json"

    @property
    def is_connected(self) -> bool:
        return self.bus.is_connected

    @property
    def is_calibrated(self) -> bool:
        return True

    def calibrate(self) -> None:
        raise AssertionError("LeRobot's calibrate() asks on stdin; a driver never calls it")

    def configure(self) -> None:
        self.bus.disable_torque()      # LeRobot's configure() writes with torque off
        self.arm.record("configure")

    def _positions(self) -> dict[str, float]:
        return {f"{m}.pos": v for m, v in self.bus.sync_read("Present_Position").items()}


def _pick(arm: FakeArm, by_port: Mapping[str, FakeArm] | None, port: str) -> FakeArm:
    return arm if by_port is None else by_port.get(port, arm)


def _follower_classes(arm: FakeArm, by_port: Mapping[str, FakeArm] | None = None) -> tuple[type, type]:
    class SOFollowerRobotConfig(_Config):
        pass

    class SOFollower(_Device):
        def __init__(self, config: SOFollowerRobotConfig) -> None:
            super().__init__(config, _pick(arm, by_port, config.port))

        def configure(self) -> None:
            # LeRobot 0.7.1's SOFollower.configure() writes inside bus.torque_disabled(), which turns torque back
            # on for all six motors on the way out.
            super().configure()
            self.bus.enable_torque()

        def get_observation(self) -> dict[str, float]:
            return self._positions()

        def send_action(self, action: Mapping[str, float]) -> dict[str, float]:
            self.bus._need_open()
            goal = {key.removesuffix(".pos"): float(value) for key, value in action.items()}
            # LeRobot commands an omitted motor to 0: the driver must send all six.
            assert set(goal) == set(MOTORS), f"send_action without {sorted(set(MOTORS) - set(goal))}"
            self.arm.record("send_action", dict(goal))
            self.arm.goal(goal)
            return dict(action)

        def disconnect(self) -> None:
            if not self.is_connected:
                raise ConnectionError("SOFollower is not connected")
            self.bus.disconnect(self.config.disable_torque_on_disconnect)

    return SOFollowerRobotConfig, SOFollower


def _leader_classes(arm: FakeArm, by_port: Mapping[str, FakeArm] | None = None) -> tuple[type, type]:
    class SOLeaderTeleopConfig(_Config):
        pass

    class SOLeader(_Device):
        def __init__(self, config: SOLeaderTeleopConfig) -> None:
            super().__init__(config, _pick(arm, by_port, config.port))

        def get_action(self) -> dict[str, float]:
            return self._positions()

        def send_feedback(self, feedback: Mapping[str, float]) -> None:
            self.bus._need_open()
            goal = {key.removesuffix(".pos"): float(value) for key, value in feedback.items()}
            self.arm.record("send_feedback", dict(goal))
            self.arm.goal(goal)

        def disable_torque(self) -> None:
            self.bus.disable_torque()

        def disconnect(self) -> None:
            if not self.is_connected:
                raise ConnectionError("SOLeader is not connected")
            self.bus.disconnect(True)

    return SOLeaderTeleopConfig, SOLeader


class _Frames:
    def __init__(self, chain: UrdfChain) -> None:
        self.chain = chain
        self.angles: dict[str, float] = {}

    def get_T_world_frame(self, name: str) -> np.ndarray:  # noqa: N802 - placo's name
        return self.chain.transform(name, self.angles)


class RobotKinematics:
    """LeRobot's placo-based solver, in degrees, on ``tests/robots/urdf_chain``: FK, and ``max_iters`` IK steps per
    call. ``calls`` keeps each call's ``max_iters``."""

    def __init__(self, urdf_path: str, target_frame_name: str = "gripper_frame_link",
                 joint_names: list[str] | None = None) -> None:
        self.chain = UrdfChain(Path(urdf_path))
        if target_frame_name not in {j.child for j in self.chain.joints.values()}:
            raise ValueError(f"no frame {target_frame_name!r} in {urdf_path}")
        self.target = target_frame_name
        self.joint_names = list(joint_names or [])
        self.robot = _Frames(self.chain)
        self.calls: list[int] = []

    def _angles(self, q_deg: Sequence[float]) -> dict[str, float]:
        return {name: math.radians(float(v)) for name, v in zip(self.joint_names, q_deg, strict=True)}

    def forward_kinematics(self, q_deg: Sequence[float]) -> np.ndarray:
        self.robot.angles = self._angles(q_deg)
        return self.chain.transform(self.target, self.robot.angles)

    def inverse_kinematics(self, q_deg: Sequence[float], target: np.ndarray, *, position_weight: float = 1.0,
                           orientation_weight: float = 0.01, max_iters: int = 8) -> np.ndarray:
        """``max_iters`` damped least-squares steps toward ``target``'s position (LeRobot 0.7.1 runs 8 placo steps
        a call by default), joints kept inside the URDF's limits."""
        self.calls.append(max_iters)
        q_deg = np.asarray(q_deg, dtype=float)
        for _ in range(max_iters):
            q_deg = self._one_step(q_deg, target)
        return q_deg

    def _one_step(self, q_deg: np.ndarray, target: np.ndarray) -> np.ndarray:
        q = np.radians(np.asarray(q_deg, dtype=float))
        here = self.chain.position(self.target, dict(zip(self.joint_names, q, strict=True)))
        jacobian = np.zeros((3, len(q)))
        for i in range(len(q)):
            nudged = q.copy()
            nudged[i] += 1e-6
            jacobian[:, i] = (self.chain.position(self.target, dict(zip(self.joint_names, nudged, strict=True)))
                              - here) / 1e-6
        error = np.asarray(target, dtype=float)[:3, 3] - here
        step = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + 1e-4 * np.eye(3), error)
        q = q + step
        for i, name in enumerate(self.joint_names):
            limits = self.chain.joints[name].limits
            if limits is not None:
                q[i] = min(max(q[i], limits[0]), limits[1])
        return np.degrees(q)


KIWI_ARM = tuple(f"arm_{m}" for m in MOTORS)
KIWI_WHEELS = ("base_left_wheel", "base_back_wheel", "base_right_wheel")
KIWI_MOTORS = KIWI_ARM + KIWI_WHEELS
KIWI_IDS = {name: i + 1 for i, name in enumerate(KIWI_MOTORS)}
POSITION, VELOCITY = 0, 1


@dataclass
class FakeKiwi:
    """LeKiwi's nine motors on one bus. The arm's positions are LeRobot's units (degrees, the gripper 0..100); a wheel
    with torque on in velocity mode turns at its goal speed (steps a second). A setting written to a motor with
    torque on fails, as the servo's locked EEPROM refuses it. ``connect_fails`` makes the next bus open fail."""

    recorder: Records
    present: dict[str, float] = field(default_factory=lambda: {**dict.fromkeys(KIWI_ARM[:-1], 0.0),
                                                               "arm_gripper": 50.0})
    torque: dict[str, bool] = field(default_factory=lambda: dict.fromkeys(KIWI_MOTORS, False))
    modes: dict[str, int] = field(default_factory=lambda: {**dict.fromkeys(KIWI_ARM, POSITION),
                                                           **dict.fromkeys(KIWI_WHEELS, VELOCITY)})
    speed: dict[str, int] = field(default_factory=lambda: dict.fromkeys(KIWI_WHEELS, 0))
    registers: dict[tuple[str, str], Any] = field(default_factory=dict)
    calibrated: bool = True
    volts: float = 12.1
    connect_fails: bool = False
    torque_off_refused: set[str] = field(default_factory=set)
    open: bool = False
    port: str | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)

    def record(self, what: str, *args: Any, **kwargs: Any) -> None:
        self.recorder.add(CHANNEL, what, args, kwargs)


class Motor:
    def __init__(self, id: int, model: str, norm_mode: Any) -> None:  # noqa: A002 - LeRobot's name
        self.id, self.model, self.norm_mode = id, model, norm_mode


@dataclass
class MotorCalibration:
    id: int
    drive_mode: int
    homing_offset: int
    range_min: int
    range_max: int


class MotorNormMode(str, enum.Enum):
    RANGE_0_100 = "range_0_100"
    RANGE_M100_100 = "range_m100_100"
    DEGREES = "degrees"


class OperatingMode(enum.Enum):
    POSITION = 0
    VELOCITY = 1
    PWM = 2
    STEP = 3


def _feetech_bus_class(kiwi: FakeKiwi) -> type:
    class SerialMotorsBus:
        def __init__(self, port: str, motors: dict[str, Motor], calibration: dict[str, Any] | None = None) -> None:
            assert {name: m.id for name, m in motors.items()} == KIWI_IDS, "not LeKiwi's nine motors"
            assert all(m.model == "sts3215" for m in motors.values())
            assert motors["arm_gripper"].norm_mode == MotorNormMode.RANGE_0_100
            assert all(motors[w].norm_mode == MotorNormMode.RANGE_M100_100 for w in KIWI_WHEELS)
            assert all(motors[a].norm_mode == MotorNormMode.DEGREES for a in KIWI_ARM[:-1])
            self.port = port
            self.motors = motors
            self.calibration = calibration or {}

        @property
        def is_connected(self) -> bool:
            return kiwi.open

        @property
        def is_calibrated(self) -> bool:
            return kiwi.calibrated

        def connect(self, handshake: bool = True) -> None:
            if kiwi.connect_fails:
                raise RuntimeError(_SILENT.format(port="/dev/fake"))
            kiwi.open, kiwi.port = True, self.port
            kiwi.record("connect")

        def disconnect(self, disable_torque: bool = True) -> None:
            """As LeRobot 0.7.1's: nothing on a closed bus, and the port closes even when the torque-off fails."""
            if not kiwi.open:
                return
            try:
                if disable_torque:
                    self.disable_torque(num_retry=5)
            finally:
                kiwi.open = False
                kiwi.record("disconnect", disable_torque=disable_torque)

        def _need_open(self) -> None:
            if not kiwi.open:
                raise ConnectionError("the bus is not open")

        def _names(self, motors: Any) -> list[str]:
            if motors is None:
                return list(KIWI_MOTORS)
            return [motors] if isinstance(motors, str) else list(motors)

        def sync_read(self, name: str, motors: Any = None, *, normalize: bool = True,
                      num_retry: int = 0) -> dict[str, Any]:
            self._need_open()
            names = self._names(motors)
            with kiwi.lock:
                if name == "Present_Position":
                    return {m: kiwi.present[m] if normalize else _raw(kiwi.present[m]) for m in names}
                if name == "Present_Velocity":
                    return {m: kiwi.speed[m] if kiwi.torque[m] else 0 for m in names}
                if name == "Torque_Enable":
                    return {m: int(kiwi.torque[m]) for m in names}
                if name == "Operating_Mode":
                    return {m: kiwi.modes[m] for m in names}
                if name == "Present_Voltage":
                    return dict.fromkeys(names, int(round(kiwi.volts * 10)))
                if name == "Present_Temperature":
                    return dict.fromkeys(names, 31)
            raise KeyError(name)

        def read(self, name: str, motor: str, *, normalize: bool = True, num_retry: int = 0) -> Any:
            if name == "Phase":
                self._need_open()
                return kiwi.registers.get((motor, name), 0x10)      # the STS3215's factory angle mode
            return self.sync_read(name, [motor], normalize=normalize)[motor]

        def _goal(self, motor: str, value: float, normalize: bool) -> None:
            if kiwi.torque[motor]:
                kiwi.present[motor] = float(value if normalize else (value - STEPS / 2) * 360 / STEPS)

        def write(self, name: str, motor: str, value: Any, *, normalize: bool = True, num_retry: int = 0) -> None:
            self._need_open()
            kiwi.record(f"write {name}", motor, value)
            with kiwi.lock:
                if name == "Goal_Position":
                    self._goal(motor, value, normalize)
                    return
                if name == "Goal_Velocity":
                    kiwi.speed[motor] = int(value)
                    return
                if kiwi.torque[motor]:
                    raise ConnectionError(f"{motor}: {name} written with torque on (the servo's EEPROM is locked)")
                if name == "Operating_Mode":
                    kiwi.modes[motor] = int(value)
                else:
                    kiwi.registers[(motor, name)] = value

        def sync_write(self, name: str, values: dict[str, Any], *, normalize: bool = True, num_retry: int = 0) -> None:
            self._need_open()
            kiwi.record(f"sync_write {name}", dict(values), num_retry=num_retry)
            with kiwi.lock:
                for motor, value in values.items():
                    if name == "Goal_Position":
                        self._goal(motor, value, normalize)
                    elif name == "Goal_Velocity":
                        assert kiwi.modes[motor] == VELOCITY, f"{motor} is not in velocity mode"
                        kiwi.speed[motor] = int(value)
                    else:
                        raise KeyError(name)

        def enable_torque(self, motors: Any = None, num_retry: int = 0) -> None:
            self._need_open()
            names = self._names(motors)
            for motor in names:
                kiwi.torque[motor] = True
            kiwi.record("enable_torque", tuple(names))

        def disable_torque(self, motors: Any = None, num_retry: int = 0) -> None:
            self._need_open()
            names = self._names(motors)
            refused = [motor for motor in names if motor in kiwi.torque_off_refused]
            for motor in names:
                if motor not in refused:
                    kiwi.torque[motor] = False
            kiwi.record("disable_torque", tuple(names))
            if refused:
                raise ConnectionError(_TORQUE_OFF_REFUSED.format(motors=refused))

        def configure_motors(self) -> None:
            self._need_open()
            assert not any(kiwi.torque.values()), "configure_motors() writes settings: torque must be off"
            kiwi.record("configure_motors")

        def write_calibration(self, calibration: Any, cache: bool = True) -> None:
            kiwi.record("write_calibration")
            kiwi.calibrated = True

    return SerialMotorsBus


def new_kiwi(recorder: Recorder | None = None) -> FakeKiwi:
    return FakeKiwi(recorder if recorder is not None else Recorder(moves))


def kiwi_calibration() -> dict[str, dict[str, int]]:
    """A LeKiwi calibration file's content, as ``lerobot-calibrate --robot.type=lekiwi`` writes it."""
    out = {}
    for name, motor_id in KIWI_IDS.items():
        full_turn = name in KIWI_WHEELS or name == "arm_wrist_roll"
        out[name] = {"id": motor_id, "drive_mode": 0, "homing_offset": 0 if name in KIWI_WHEELS else 12,
                     "range_min": 0 if full_turn else 1047, "range_max": 4095 if full_turn else 3047}
    return out


# XLeRobot's two buses: the left board's eight servos (the left arm and the head), the right board's nine (the right
# arm and LeKiwi's three wheels).
XLEROBOT_LEFT_ARM = tuple(f"left_arm_{m}" for m in MOTORS)
XLEROBOT_HEAD = ("head_motor_1", "head_motor_2")
XLEROBOT_RIGHT_ARM = tuple(f"right_arm_{m}" for m in MOTORS)
XLEROBOT_IDS = {
    "left": {name: i + 1 for i, name in enumerate(XLEROBOT_LEFT_ARM + XLEROBOT_HEAD)},
    "right": {name: i + 1 for i, name in enumerate(XLEROBOT_RIGHT_ARM + KIWI_WHEELS)},
}


@dataclass
class FakeServoBus:
    """One Feetech bus of named servos, as ``FakeKiwi`` is LeKiwi's, for a robot with more than one bus. A setting
    written to a servo with torque on fails, as the servo's locked EEPROM refuses it. ``cable_out`` makes every read
    and write fail while the port still reads as open. Calls are recorded on the channel ``lerobot:<name>``."""

    recorder: Records
    name: str
    ids: dict[str, int]
    wheels: tuple[str, ...] = ()
    present: dict[str, float] = field(default_factory=dict)
    torque: dict[str, bool] = field(default_factory=dict)
    modes: dict[str, int] = field(default_factory=dict)
    speed: dict[str, int] = field(default_factory=dict)
    registers: dict[tuple[str, str], Any] = field(default_factory=dict)
    calibrated: bool = True
    volts: float = 12.1
    connect_fails: bool = False
    torque_off_refused: set[str] = field(default_factory=set)
    cable_out: bool = False
    open: bool = False
    port: str | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self) -> None:
        for motor in self.ids:
            self.torque.setdefault(motor, False)
            self.modes.setdefault(motor, VELOCITY if motor in self.wheels else POSITION)
            if motor in self.wheels:
                self.speed.setdefault(motor, 0)
            else:
                self.present.setdefault(motor, 50.0 if motor.endswith("gripper") else 0.0)

    @property
    def channel(self) -> str:
        return f"{CHANNEL}:{self.name}"

    def record(self, what: str, *args: Any, **kwargs: Any) -> None:
        self.recorder.add(self.channel, what, args, kwargs)


def _norm_mode(bus: FakeServoBus, name: str) -> MotorNormMode:
    if name.endswith("gripper"):
        return MotorNormMode.RANGE_0_100
    return MotorNormMode.RANGE_M100_100 if name in bus.wheels else MotorNormMode.DEGREES


class _ServoBusDriver:
    """LeRobot 0.7.1's ``SerialMotorsBus``, as far as the drivers use it, on one ``FakeServoBus``."""

    def __init__(self, fake: FakeServoBus, port: str, motors: dict[str, Motor],
                 calibration: dict[str, Any] | None = None) -> None:
        assert {name: m.id for name, m in motors.items()} == fake.ids, f"not the servos of the {fake.name} bus"
        assert all(m.model == "sts3215" for m in motors.values())
        assert all(m.norm_mode == _norm_mode(fake, name) for name, m in motors.items()), "a servo's norm mode"
        self.fake = fake
        self.port = port
        self.motors = motors
        self.calibration = calibration or {}

    @property
    def is_connected(self) -> bool:
        return self.fake.open

    @property
    def is_calibrated(self) -> bool:
        return self.fake.calibrated

    def connect(self, handshake: bool = True) -> None:
        if self.fake.connect_fails:
            raise RuntimeError(_SILENT.format(port=self.port))
        self.fake.open, self.fake.port = True, self.port
        self.fake.record("connect")

    def disconnect(self, disable_torque: bool = True) -> None:
        """As LeRobot 0.7.1's: nothing on a closed bus, and the port closes even when the torque-off fails."""
        if not self.fake.open:
            return
        try:
            if disable_torque:
                self.disable_torque(num_retry=5)
        finally:
            self.fake.open = False
            self.fake.record("disconnect", disable_torque=disable_torque)

    def _need_open(self) -> None:
        if self.fake.cable_out:
            raise ConnectionError(f"the {self.fake.name} board's cable is out: no servo answers")
        if not self.fake.open:
            raise ConnectionError("the bus is not open")

    def _names(self, motors: Any) -> list[str]:
        if motors is None:
            return list(self.fake.ids)
        names = [motors] if isinstance(motors, str) else list(motors)
        unknown = [name for name in names if name not in self.fake.ids]
        assert not unknown, f"no servo {unknown} on the {self.fake.name} bus"
        return names

    def sync_read(self, name: str, motors: Any = None, *, normalize: bool = True,
                  num_retry: int = 0) -> dict[str, Any]:
        self._need_open()
        names = self._names(motors)
        fake = self.fake
        with fake.lock:
            if name == "Present_Position":
                return {m: fake.present[m] if normalize else _raw(fake.present[m]) for m in names}
            if name == "Present_Velocity":
                return {m: fake.speed[m] if fake.torque[m] else 0 for m in names}
            if name == "Torque_Enable":
                return {m: int(fake.torque[m]) for m in names}
            if name == "Operating_Mode":
                return {m: fake.modes[m] for m in names}
            if name == "Present_Voltage":
                return dict.fromkeys(names, int(round(fake.volts * 10)))
            if name == "Present_Temperature":
                return dict.fromkeys(names, 31)
        raise KeyError(name)

    def read(self, name: str, motor: str, *, normalize: bool = True, num_retry: int = 0) -> Any:
        if name == "Phase":
            self._need_open()
            return self.fake.registers.get((motor, name), 0x10)     # the STS3215's factory angle mode
        return self.sync_read(name, [motor], normalize=normalize)[motor]

    def _goal(self, motor: str, value: float, normalize: bool) -> None:
        if self.fake.torque[motor]:
            self.fake.present[motor] = float(value if normalize else (value - STEPS / 2) * 360 / STEPS)

    def write(self, name: str, motor: str, value: Any, *, normalize: bool = True, num_retry: int = 0) -> None:
        self._need_open()
        self._names([motor])
        fake = self.fake
        fake.record(f"write {name}", motor, value)
        with fake.lock:
            if name == "Goal_Position":
                self._goal(motor, value, normalize)
                return
            if name == "Goal_Velocity":
                fake.speed[motor] = int(value)
                return
            if fake.torque[motor]:
                raise ConnectionError(f"{motor}: {name} written with torque on (the servo's EEPROM is locked)")
            if name == "Operating_Mode":
                fake.modes[motor] = int(value)
            else:
                fake.registers[(motor, name)] = value

    def sync_write(self, name: str, values: dict[str, Any], *, normalize: bool = True, num_retry: int = 0) -> None:
        self._need_open()
        self._names(values)
        fake = self.fake
        fake.record(f"sync_write {name}", dict(values), num_retry=num_retry)
        with fake.lock:
            for motor, value in values.items():
                if name == "Goal_Position":
                    self._goal(motor, value, normalize)
                elif name == "Goal_Velocity":
                    assert fake.modes[motor] == VELOCITY, f"{motor} is not in velocity mode"
                    fake.speed[motor] = int(value)
                else:
                    raise KeyError(name)

    def enable_torque(self, motors: Any = None, num_retry: int = 0) -> None:
        self._need_open()
        names = self._names(motors)
        for motor in names:
            self.fake.torque[motor] = True
        self.fake.record("enable_torque", tuple(names))

    def disable_torque(self, motors: Any = None, num_retry: int = 0) -> None:
        self._need_open()
        names = self._names(motors)
        refused = [motor for motor in names if motor in self.fake.torque_off_refused]
        for motor in names:
            if motor not in refused:
                self.fake.torque[motor] = False
        self.fake.record("disable_torque", tuple(names))
        if refused:
            raise ConnectionError(_TORQUE_OFF_REFUSED.format(motors=refused))

    def write_calibration(self, calibration: Any, cache: bool = True) -> None:
        """As LeRobot 0.7.1's: with ``cache``, the bus then keeps only the entries written."""
        self._need_open()
        names = self._names(calibration)
        assert not [m for m in names if self.fake.torque[m]], "a calibration is written to servos with torque off"
        self.fake.record("write_calibration", tuple(names))
        self.fake.calibrated = True
        if cache:
            self.calibration = dict(calibration)


def _servo_buses_class(buses: Mapping[str, FakeServoBus]) -> type:
    """A ``SerialMotorsBus`` that drives the fake bus of the port it is opened on."""

    class SerialMotorsBus(_ServoBusDriver):
        def __init__(self, port: str, motors: dict[str, Motor], calibration: dict[str, Any] | None = None) -> None:
            assert port in buses, f"no stand-in bus on {port}"
            super().__init__(buses[port], port, motors, calibration)

    return SerialMotorsBus


def new_xlerobot(recorder: Recorder | None = None) -> dict[str, FakeServoBus]:
    """XLeRobot's ``left`` and ``right`` buses as a fresh power-up leaves them: every servo limp, in its mode."""
    recorder = recorder if recorder is not None else Recorder(moves)
    return {"left": FakeServoBus(recorder, "left", dict(XLEROBOT_IDS["left"])),
            "right": FakeServoBus(recorder, "right", dict(XLEROBOT_IDS["right"]), wheels=KIWI_WHEELS)}


def xlerobot_calibration() -> dict[str, dict[str, int]]:
    """An XLeRobot calibration file's content: every arm and head servo with a recorded range, the wheels a full
    turn."""
    out = {}
    for ids in XLEROBOT_IDS.values():
        for name, motor_id in ids.items():
            wheel = name in KIWI_WHEELS
            out[name] = {"id": motor_id, "drive_mode": 0, "homing_offset": 0 if wheel else 12,
                         "range_min": 0 if wheel else 1047, "range_max": 4095 if wheel else 3047}
    return out


def _module(name: str, **attrs: Any) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package=True)
    module.__path__ = []  # type: ignore[attr-defined]
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


def modules(arm: FakeArm, *, kinematics: bool = True, by_port: Mapping[str, FakeArm] | None = None,
            kiwi: FakeKiwi | None = None,
            buses: Mapping[str, FakeServoBus] | None = None) -> dict[str, types.ModuleType]:
    """``lerobot.robots.so_follower``, ``lerobot.teleoperators.so_leader`` and their parents on ``arm`` (on the arm
    of each port of ``by_port``); with ``kinematics``, also ``lerobot.model.kinematics`` and a ``placo`` the driver
    can find; with ``kiwi``, also ``lerobot.motors`` and ``lerobot.motors.feetech`` (its deprecated alias) on it;
    with ``buses`` (port to ``FakeServoBus``) instead, those two on each port's bus."""
    if kiwi is not None and buses is not None:
        raise ValueError("give kiwi or buses, not both: one SerialMotorsBus is put in place")
    follower_config, follower = _follower_classes(arm, by_port)
    leader_config, leader = _leader_classes(arm, by_port)
    found = {
        "lerobot": _module("lerobot"),
        "lerobot.robots": _module("lerobot.robots"),
        "lerobot.robots.so_follower": _module("lerobot.robots.so_follower", SOFollower=follower,
                                              SOFollowerRobotConfig=follower_config),
        "lerobot.teleoperators": _module("lerobot.teleoperators"),
        "lerobot.teleoperators.so_leader": _module("lerobot.teleoperators.so_leader", SOLeader=leader,
                                                   SOLeaderTeleopConfig=leader_config),
    }
    bus_class = _feetech_bus_class(kiwi) if kiwi is not None else _servo_buses_class(buses) if buses else None
    if bus_class is not None:
        found["lerobot.motors"] = _module("lerobot.motors", Motor=Motor, MotorCalibration=MotorCalibration,
                                          MotorNormMode=MotorNormMode, SerialMotorsBus=bus_class)
        # LeRobot 0.7.1 keeps FeetechMotorsBus as a deprecated alias; the drivers use SerialMotorsBus.
        found["lerobot.motors.feetech"] = _module("lerobot.motors.feetech", FeetechMotorsBus=bus_class,
                                                  OperatingMode=OperatingMode)
    if kinematics:
        found["lerobot.model"] = _module("lerobot.model")
        found["lerobot.model.kinematics"] = _module("lerobot.model.kinematics", RobotKinematics=RobotKinematics)
        found["placo"] = _module("placo")
    return found


def install(monkeypatch: pytest.MonkeyPatch, arm: FakeArm, *, kinematics: bool = True,
            by_port: Mapping[str, FakeArm] | None = None, kiwi: FakeKiwi | None = None,
            buses: Mapping[str, FakeServoBus] | None = None) -> None:
    for name, module in modules(arm, kinematics=kinematics, by_port=by_port, kiwi=kiwi, buses=buses).items():
        monkeypatch.setitem(sys.modules, name, module)


def new_arm(recorder: Recorder | None = None) -> FakeArm:
    return FakeArm(recorder if recorder is not None else Recorder(moves))


__all__ = ["CHANNEL", "KIWI_ARM", "KIWI_IDS", "KIWI_MOTORS", "KIWI_WHEELS", "MOTORS", "XLEROBOT_HEAD", "XLEROBOT_IDS",
           "XLEROBOT_LEFT_ARM", "XLEROBOT_RIGHT_ARM", "Calibration", "FakeArm", "FakeBus", "FakeKiwi", "FakeServoBus",
           "RobotKinematics", "install", "kiwi_calibration", "modules", "moves", "new_arm", "new_kiwi", "new_xlerobot",
           "xlerobot_calibration"]

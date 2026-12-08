"""Two toy arms with a Lower of their own, their rows and their rigs. Test-only: nothing here reaches a robot."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest

from monorobot.hal.base import ArmRobot, RobotBase
from monorobot.hal.hold import HoldsAtStop
from monorobot.hal.protocol import TelemetryFrame
from monorobot.hal.rest_path import RestPathBlocked, plan_rest_path
from monorobot.robot_types import RobotType, load
from tests.robots.record import Recorder
from tests.robots.rigs import Rig

FOLDER = Path(__file__).parent
RELEASE, HOLD = "toy_lower_release", "toy_lower_hold"
DOF = 3
LIMITS = [(-2.0, 2.0)] * DOF
REST = [0.0, -1.0, 1.0]
REST_TOLERANCE_RAD = 0.01
TARGET = [0.5, 0.5, -0.5]
# The start farthest from rest inside the limits: 2.95 rad to go on two joints.
SLOWEST_START = [-1.95, 1.95, -1.95]
STEP_RAD = 0.05
TICK_S = 0.02


@dataclass
class ToyBench:
    joints: list[float] = field(default_factory=lambda: list(TARGET))
    motors: list[bool] = field(default_factory=lambda: [True] * DOF)
    recorder: Recorder = field(default_factory=lambda: Recorder(lambda _c, what, _a, _k: what == "goal"))
    tick_s: float = TICK_S
    # "connect": no motor answers at connect; "lower": they stop answering on the way.
    silent: str | None = None
    # A motor that stays on when told to turn off.
    stuck: int | None = None
    # lower_to_rest() raises this, after planning and before it moves.
    raises: str | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)
    # The seconds the driver's moves waited for, in ticks: the waits it planned, not the wall clock.
    waited_s: float = 0.0

    def hold_at(self, joints_rad: list[float]) -> None:
        self.joints = [float(v) for v in joints_rad]
        self.motors = [True] * DOF

    def motors_on(self) -> list[bool]:
        return list(self.motors)

    def goal(self, joints: list[float]) -> None:
        self.recorder.add("toy", "goal", (tuple(joints),))
        self.joints = [float(v) for v in joints]

    def off(self, index: int) -> None:
        self.recorder.add("toy", "torque_off", (index,))
        if index != self.stuck:
            self.motors[index] = False


BENCHES: dict[str, ToyBench] = {}


def toy_bench(name: str = "default") -> ToyBench:
    return BENCHES.setdefault(name, ToyBench())


class _ToyKin:
    def frame_heights(self, joints_rad: Any, frames: Any) -> np.ndarray:
        q = np.asarray(joints_rad, dtype=float)
        heights = {"tip": 0.15 + 0.1 * math.cos(float(q[1]))}
        return np.array([heights[name] for name in frames])


class _ToyLowerArm(ArmRobot, HoldsAtStop):
    CAPABILITIES: ClassVar[dict[str, Any]] = {
        "dof": DOF,
        "joint_limits_lo": [lo for lo, _hi in LIMITS],
        "joint_limits_hi": [hi for _lo, hi in LIMITS],
    }
    # The worst case, SLOWEST_START, is 60 ticks or 1.2 s; the rest is room for a slow test machine.
    LOWER_MOST_S: ClassVar[float] = 5.0

    def __init__(self, bench: str = "default") -> None:
        super().__init__()
        self.bench_name = bench
        self._bench = toy_bench(bench)
        self._open = False
        # Latched by emergency_stop() until the next connect: a Stop before the move began stops it too.
        self._stopped = False
        self.lower_words: str | None = None
        self.motors_unreachable = False
        self.partly_released = False

    def _do_connect(self) -> bool:
        if self._bench.silent == "connect":
            self.motors_unreachable = True
            return False
        self._stopped = False
        self._open = True
        return True

    def _do_disconnect(self) -> None:
        self._open = False

    def emergency_stop(self) -> None:
        with self._bench.lock:
            self._stopped = True
        self._bench.recorder.add("toy", "hold_here")

    def lower_to_rest(self) -> bool:
        self.lower_words = None
        self.motors_unreachable = self.partly_released = False
        toy = self._bench
        try:
            if self._stopped:
                self.lower_words = "it was stopped"
                return False
            try:
                goals = plan_rest_path(_ToyKin(), toy.joints, REST, frames=("tip",), limits=LIMITS,
                                       clearance_m=self.LOWER_CLEARANCE_M)
            except RestPathBlocked as blocked:
                self.lower_words = blocked.words
                return False
            if toy.raises is not None:
                raise RuntimeError(toy.raises)
            for goal in goals:
                if not self._move_to([float(v) for v in goal]):
                    return False
            if any(abs(a - b) > REST_TOLERANCE_RAD for a, b in zip(toy.joints, REST, strict=True)):
                self.lower_words = "it did not reach its rest pose"
                return False
            return self._end_at_rest()
        finally:
            self._open = False

    def _end_at_rest(self) -> bool:
        return True

    def _move_to(self, goal: list[float]) -> bool:
        toy = self._bench
        while True:
            if self._stopped:
                self.lower_words = "it was stopped"
                return False
            if toy.silent == "lower":
                self.motors_unreachable = True
                self.lower_words = "its motors stopped answering"
                return False
            here = toy.joints
            if all(abs(g - h) <= 1e-12 for g, h in zip(goal, here, strict=True)):
                return True
            toy.goal([h + max(-STEP_RAD, min(STEP_RAD, g - h)) for g, h in zip(goal, here, strict=True)])
            toy.waited_s += toy.tick_s
            time.sleep(toy.tick_s)

    def is_connected(self) -> bool:
        return self._open

    def get_joint_positions(self) -> list[float]:
        return list(self._bench.joints)

    def get_telemetry(self) -> TelemetryFrame:
        return TelemetryFrame(ts=time.time(), robot=type(self).__name__, joints=list(self._bench.joints),
                              pose=[0.0] * 7, gripper=None, is_moving=False)

    def move_joints(self, joints: list[float], speed: float = 0.5) -> bool:
        return self._move_to([float(v) for v in joints])

    def move_to_pose(self, position: tuple[float, float, float],
                     orientation: tuple[float, float, float, float] | None = None, speed: float = 0.1) -> bool:
        return False

    def move_to_home(self) -> bool:
        return False

    def get_end_effector_pose(self) -> tuple[np.ndarray, np.ndarray]:
        return np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])

    def gripper_open(self, width: float | None = None) -> bool:
        return False

    def gripper_close(self, force: float = 10.0) -> bool:
        return False

    def gripper_get_width(self) -> float:
        return 0.0


class ToyReleaseArm(_ToyLowerArm):
    LOWER: ClassVar[str | None] = "release"

    def __init__(self, port: str, bench: str = "default") -> None:
        super().__init__(bench)
        self.port = port

    def _end_at_rest(self) -> bool:
        toy = self._bench
        with toy.lock:
            if self._stopped:
                self.lower_words = "it was stopped"
                return False
            for index in reversed(range(DOF)):
                toy.off(index)
        if any(toy.motors):
            self.partly_released = True
            self.lower_words = "some of its motors stayed on"
            return False
        return True


class ToyHoldArm(_ToyLowerArm):
    LOWER: ClassVar[str | None] = "hold"

    def __init__(self, host: str, bench: str = "default") -> None:
        super().__init__(bench)
        self.host = host


CLASSES: dict[str, type[_ToyLowerArm]] = {RELEASE: ToyReleaseArm, HOLD: ToyHoldArm}
SETTINGS: dict[str, dict[str, Any]] = {RELEASE: {"port": "/dev/cu.toyarm"}, HOLD: {"host": "192.168.1.2"}}


def rows() -> dict[str, RobotType]:
    (family,) = load(FOLDER)
    return {rt.slug: rt for rt in family.robots}


def _ports() -> dict[str, tuple[int, int]]:
    (family,) = load(FOLDER)
    return {slug: adapter.hal_ports for slug, adapter in family.adapters.items()}


def install(monkeypatch: pytest.MonkeyPatch) -> dict[str, RobotType]:
    from monorobot.detect.types import ROBOT_TYPES
    from monorobot.hal import registry

    BENCHES.clear()
    found = rows()
    ports = _ports()
    for slug, rt in found.items():
        monkeypatch.setitem(ROBOT_TYPES, slug, rt)
        monkeypatch.setitem(registry._ADAPTER_MAP, slug, (__name__, CLASSES[slug].__name__))
        monkeypatch.setitem(registry._RESOLVED_CLASSES, slug, CLASSES[slug])
        monkeypatch.setitem(registry.PORT_REGISTRY, slug, ports[slug])
    return found


@dataclass
class LowerRig(Rig):
    hold_at: Callable[[list[float]], None] | None = None
    motors_on: Callable[[], list[bool]] | None = None
    rest_pose: list[float] | None = None
    slowest_start: list[float] | None = None
    planned_wait_s: Callable[[], float] | None = None


def toy_rig(slug: str) -> Callable[[pytest.MonkeyPatch, Path], LowerRig]:
    def factory(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> LowerRig:
        install(monkeypatch)
        toy = toy_bench(f"rig-{slug}")
        settings = {**SETTINGS[slug], "bench": f"rig-{slug}"}

        def build() -> RobotBase:
            return CLASSES[slug](**settings)

        return LowerRig(slug=slug, settings=settings, recorder=toy.recorder, build=build, close=lambda: None,
                        target=list(TARGET), slow_move=None, break_connect=None, hold_at=toy.hold_at,
                        motors_on=toy.motors_on, rest_pose=list(REST), slowest_start=list(SLOWEST_START),
                        planned_wait_s=lambda: toy.waited_s)

    return factory


RIGS = {slug: toy_rig(slug) for slug in CLASSES}

__all__ = [
    "BENCHES", "CLASSES", "HOLD", "LIMITS", "RELEASE", "REST", "RIGS", "SETTINGS", "SLOWEST_START", "TARGET",
    "LowerRig",
    "ToyBench", "ToyHoldArm", "ToyReleaseArm", "install", "rows", "toy_bench", "toy_rig",
]

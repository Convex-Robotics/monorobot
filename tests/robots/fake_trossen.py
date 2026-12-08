"""A stand-in for trossen-arm 1.11.0's ``trossen_arm`` module, written from the maker's headers
(``trossen_arm.hpp``, ``trossen_arm_type.hpp``), its Python demos and its documents.
"""

from __future__ import annotations

import enum
import json
import os
import re
import threading
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests.robots.fake_sdk import fake_module, install_modules
from tests.robots.record import Recorder

CHANNEL = "sdk:trossen_arm"
LIBRARY_VERSION = "1.11.0"
JOINTS = 7
MOTION = frozenset({
    "set_all_positions", "set_arm_positions", "set_gripper_position", "set_joint_position", "set_cartesian_positions",
    "set_all_velocities", "set_arm_velocities", "set_gripper_velocity", "set_joint_velocity",
    "set_cartesian_velocities", "set_all_external_efforts", "set_arm_external_efforts",
    "set_gripper_external_effort", "set_joint_external_effort", "set_cartesian_external_efforts", "set_all_efforts",
    "set_arm_efforts", "set_gripper_effort", "set_joint_effort", "set_all_modes", "set_arm_modes",
    "set_gripper_mode", "set_joint_modes",
})
FORBIDDEN = frozenset({"reboot_controller", "clear_error", "set_factory_reset_flag", "set_ip_method", "set_manual_ip",
                       "set_motor_parameters", "load_configs_from_file", "set_joint_characteristics"})
MISMATCH = "The major and minor versions of the driver and controller firmware must match."

# The maker's descriptions of the controller's error states (ERROR_INFORMATION, trossen_arm_type.hpp).
ERROR_INFORMATION = {
    "none": "No error",
    "ethernet_init_failed": "Controller's Ethernet manager failed to initialize",
    "can_init_failed": "Controller's CAN interface failed to initialize",
    "joint_command_failed": "Controller's CAN interface failed to send a message",
    "joint_feedback_failed": "Controller's CAN interface failed to receive a message",
    "joint_clear_error_failed": "Joint clear error command failed",
    "joint_enable_failed": "Joint enable command failed",
    "joint_disable_failed": "Joint disable command failed",
    "joint_set_home_failed": "Joint home calibration command failed",
    "joint_disabled_unexpectedly": "Joint disabled unexpectedly",
    "joint_overheated": "Joint overheated",
    "invalid_mode": "Invalid mode command received",
    "invalid_robot_command": "Invalid robot command indicator received",
    "invalid_configuration_address": "Invalid configuration address",
    "robot_input_mode_mismatch": "Robot input with modes different than configured modes received",
    "joint_limit_exceeded": "Joint limit exceeded",
    "robot_input_infinite": "Robot input with infinite values received",
}

# The maker's default joint limits (default_configurations_wxai_v0.yaml): position min, max, velocity max, effort
# max, effort tolerance.
DEFAULT_LIMITS = (
    (-3.1415927410125732, 3.1415927410125732, 6.2831854820251465, 27.0, 5.400000095367432),
    (0.0, 3.1415927410125732, 6.2831854820251465, 27.0, 5.400000095367432),
    (0.0, 2.356194496154785, 6.2831854820251465, 27.0, 5.400000095367432),
    (-1.5707963705062866, 1.5707963705062866, 9.42477798461914, 7.0, 1.399999976158142),
    (-1.5707963705062866, 1.5707963705062866, 9.42477798461914, 7.0, 1.399999976158142),
    (-3.1415927410125732, 3.1415927410125732, 9.42477798461914, 7.0, 1.399999976158142),
    (0.0, 0.03999999910593033, 0.25, 100.0, 300.0),
)
# Where the stand-in's arm starts: off the sleep pose, inside every margin, the gripper half open.
START = [0.1, 0.6, 0.5, 0.1, 0.1, 0.1, 0.02]


class Mode(enum.Enum):
    idle = 0
    position = 1
    velocity = 2
    external_effort = 3
    effort = 4


class Model(enum.Enum):
    wxai_v0 = 0
    vxai_v0_right = 1
    vxai_v0_left = 2


class StandardEndEffector:
    wxai_v0_base = SimpleNamespace(name="wxai_v0_base")
    wxai_v0_leader = SimpleNamespace(name="wxai_v0_leader")
    wxai_v0_follower = SimpleNamespace(name="wxai_v0_follower")
    no_gripper = SimpleNamespace(name="no_gripper")


class JointLimit:
    def __init__(self, position_min: float = 0.0, position_max: float = 0.0, position_tolerance: float = 0.0,
                 velocity_max: float = 0.0, velocity_tolerance: float = 0.0, effort_max: float = 0.0,
                 effort_tolerance: float = 0.0) -> None:
        self.position_min, self.position_max, self.position_tolerance = position_min, position_max, position_tolerance
        self.velocity_max, self.velocity_tolerance = velocity_max, velocity_tolerance
        self.effort_max, self.effort_tolerance = effort_max, effort_tolerance

    def copy(self) -> JointLimit:
        return JointLimit(**vars(self))


def moves(channel: str, what: str, args: tuple, kwargs: dict) -> bool:
    return channel == CHANNEL and what in MOTION


class _Motion:
    def __init__(self, start: float, goal: float, seconds: float, at: float) -> None:
        self.start, self.goal, self.seconds, self.at = start, goal, max(seconds, 1e-6), at

    def where(self, now: float) -> float:
        share = min(1.0, max(0.0, (now - self.at) / self.seconds))
        return self.start + (self.goal - self.start) * share


class FakeController:
    def __init__(self, recorder: Any, *, version: str = "1.11.1", positions: list[float] | None = None) -> None:
        self.recorder = recorder
        self.version = version
        self.library = LIBRARY_VERSION
        self.lock = threading.RLock()
        self.refuse = False                 # configure fails: nothing answers at the address
        self.error = "none"
        self.configure_checks_version = True     # the library refuses a firmware of another minor version itself
        self.object_at: float | None = None      # a closing gripper stops here, on what it holds
        self.modes = [Mode.idle] * JOINTS
        self.limits = [JointLimit(lo, hi, 0.2, v, 0.0, e, t) for lo, hi, v, e, t in DEFAULT_LIMITS]
        self.configured = False
        self.owner: object | None = None
        self.forbidden: list[str] = []
        self.cleanups: list[bool] = []
        self.external_efforts: list[float] | None = None
        # The maker does not document whether switching to position mode can move the arm, so a test may make it jump.
        self.switch_jump: list[float] | None = None
        # Runs on the caller's thread after a call is recorded and before it is answered, to make that call slow.
        self.during_call: Callable[[str, tuple], None] | None = None
        self._q = list(positions or START)
        self._motions: list[_Motion | None] = [None] * JOINTS


    def positions(self) -> list[float]:
        with self.lock:
            now = time.monotonic()
            for i, motion in enumerate(self._motions):
                if motion is None:
                    continue
                q = motion.where(now)
                if i == 6 and self.object_at is not None and q < self.object_at <= motion.start:
                    q = self.object_at
                self._q[i] = q
            return list(self._q)

    def goals(self) -> list[float]:
        """A gripper closing on something is still headed for its closing goal."""
        with self.lock:
            here = self.positions()
            return [here[i] if motion is None else motion.goal for i, motion in enumerate(self._motions)]

    def rest_at(self, positions: list[float]) -> None:
        with self.lock:
            self._motions = [None] * JOINTS
            self._q = list(positions)

    def stand_still(self, joints: range = range(JOINTS)) -> None:
        with self.lock:
            self.positions()
            for i in joints:
                self._motions[i] = None

    def set_error(self, name: str) -> None:
        """Every joint goes idle on an error, as the maker's documents say."""
        with self.lock:
            self.stand_still()
            self.error = name
            self.modes = [Mode.idle] * JOINTS

    def another_driver(self) -> None:
        """Another driver holds the controller: the maker's troubleshooting page lists this among the causes of
        "TCP connection closed unexpectedly"."""
        with self.lock:
            self.owner = object()

    def holds(self) -> list[bool]:
        """Idle is the controller's braked hold; an effort mode does not hold the arm."""
        with self.lock:
            return [mode in (Mode.idle, Mode.position) for mode in self.modes]

    def stop(self) -> None:
        pass


    def _check_modes(self, joints: range, mode: Mode, what: str) -> None:
        if self.error != "none":
            raise RuntimeError(f"{what}: the controller is in error state {self.error}")
        if any(self.modes[i] is not mode for i in joints):
            self.set_error("robot_input_mode_mismatch")
            raise RuntimeError("Robot input with modes different than configured modes received")

    def goal(self, joints: range, values: list[float], seconds: float, what: str) -> None:
        with self.lock:
            self._check_modes(joints, Mode.position, what)
            if len(values) != len(joints) or not all(isinstance(v, float) for v in values):
                raise TypeError(f"{what} takes {len(joints)} floats, not {values!r}")
            here = self.positions()
            now = time.monotonic()
            for i, value in zip(joints, values, strict=True):
                limit = self.limits[i]
                clipped = min(max(value, limit.position_min), limit.position_max)     # the controller clips
                self._motions[i] = _Motion(here[i], clipped, seconds, now)


class TrossenArmDriver:
    controller: FakeController

    def __init__(self) -> None:
        self._c = type(self).controller
        self._configured = False
        self._record("TrossenArmDriver", (), {})

    def _record(self, what: str, args: tuple, kwargs: dict) -> None:
        self._c.recorder.add(CHANNEL, what, args, kwargs)
        slow = self._c.during_call
        if slow is not None:
            slow(what, args)

    def _live(self, what: str) -> FakeController:
        if not self._configured:
            raise RuntimeError(f"{what}: the driver is not configured")
        return self._c

    def __getattr__(self, name: str) -> Callable[..., Any]:
        if name.startswith("_"):
            raise AttributeError(name)

        def call(*args: Any, **kwargs: Any) -> Any:
            self._record(name, args, kwargs)
            self._c.forbidden.append(name)
            raise AttributeError(f"the stand-in has no {name}")

        return call


    def configure(self, model: Any, end_effector: Any, serv_ip: str, clear_error: bool, timeout: float = 20.0) -> None:
        self._record("configure", (model, getattr(end_effector, "name", end_effector), serv_ip, clear_error, timeout),
                     {})
        c = self._c
        with c.lock:
            if c.refuse:
                raise RuntimeError(f"Failed to connect to {serv_ip}:50001 within {timeout} s")
            if model is not Model.wxai_v0:
                raise RuntimeError(f"Model mismatch: expected {model}, got wxai_v0")
            if c.owner is not None:
                raise RuntimeError("TCP connection closed unexpectedly")
            if c.configure_checks_version and _minor(c.version) != _minor(c.library):
                raise RuntimeError(MISMATCH)
            if clear_error:
                c.forbidden.append("configure(clear_error=True)")
                c.error = "none"
            if c.error != "none":
                # No maker file gives the library's wording of this refusal.
                raise RuntimeError(f"Stand-in refusal, the controller reports: {ERROR_INFORMATION[c.error]}")
            c.owner = self
            c.configured = True
            self._configured = True

    def cleanup(self, reboot_controller: bool = False) -> None:
        self._record("cleanup", (reboot_controller,), {})
        c = self._c
        with c.lock:
            c.cleanups.append(bool(reboot_controller))
            if reboot_controller:
                c.forbidden.append("cleanup(True)")
            if c.owner is self:
                c.owner = None
                c.configured = False
                # The connection is gone: the controller returns to idle (changelog 1.8.0).
                c.stand_still()
                c.modes = [Mode.idle] * JOINTS
            self._configured = False


    def get_controller_version(self) -> str:
        self._record("get_controller_version", (), {})
        return self._live("get_controller_version").version

    def get_driver_version(self) -> str:
        self._record("get_driver_version", (), {})
        return self._c.library

    def get_is_configured(self) -> bool:
        self._record("get_is_configured", (), {})
        return self._configured

    def get_num_joints(self) -> int:
        self._record("get_num_joints", (), {})
        return JOINTS

    def get_error_information(self) -> str:
        self._record("get_error_information", (), {})
        error = self._live("get_error_information").error
        return ERROR_INFORMATION[error]

    def get_modes(self) -> list[Mode]:
        self._record("get_modes", (), {})
        return list(self._live("get_modes").modes)

    def get_joint_limits(self) -> list[JointLimit]:
        self._record("get_joint_limits", (), {})
        return [limit.copy() for limit in self._live("get_joint_limits").limits]

    def set_joint_limits(self, joint_limits: list[JointLimit]) -> None:
        self._record("set_joint_limits", (tuple(vars(limit) for limit in joint_limits),), {})
        c = self._live("set_joint_limits")
        with c.lock:
            if len(joint_limits) != JOINTS:
                raise RuntimeError("joint limits of every joint are needed")
            c.limits = [limit.copy() for limit in joint_limits]

    def get_all_positions(self) -> list[float]:
        self._record("get_all_positions", (), {})
        return self._live("get_all_positions").positions()

    def get_arm_positions(self) -> list[float]:
        self._record("get_arm_positions", (), {})
        return self._live("get_arm_positions").positions()[:6]

    def get_gripper_position(self) -> float:
        self._record("get_gripper_position", (), {})
        return self._live("get_gripper_position").positions()[6]


    def set_all_modes(self, mode: Mode = Mode.idle) -> None:
        self._record("set_all_modes", (mode,), {})
        c = self._live("set_all_modes")
        with c.lock:
            c.stand_still()
            c.modes = [mode] * JOINTS

    def set_arm_modes(self, mode: Mode = Mode.idle) -> None:
        self._record("set_arm_modes", (mode,), {})
        c = self._live("set_arm_modes")
        with c.lock:
            if mode is Mode.position and c.switch_jump is not None and any(m is not mode for m in c.modes[:6]):
                c.stand_still(range(6))
                q = c.positions()
                c._q = [a + b for a, b in zip(q[:6], c.switch_jump, strict=True)] + q[6:]
            c.modes[:6] = [mode] * 6

    def set_gripper_mode(self, mode: Mode = Mode.idle) -> None:
        self._record("set_gripper_mode", (mode,), {})
        c = self._live("set_gripper_mode")
        with c.lock:
            c.modes[6] = mode

    def set_all_positions(self, goal_positions: list[float], goal_time: float = 2.0, blocking: bool = True,
                          *_: Any) -> None:
        self._record("set_all_positions", (list(goal_positions), goal_time, blocking), {})
        self._move(range(JOINTS), list(goal_positions), goal_time, blocking, "set_all_positions")

    def set_arm_positions(self, goal_positions: list[float], goal_time: float = 2.0, blocking: bool = True,
                          *_: Any) -> None:
        self._record("set_arm_positions", (list(goal_positions), goal_time, blocking), {})
        self._move(range(6), list(goal_positions), goal_time, blocking, "set_arm_positions")

    def set_gripper_position(self, goal_position: float, goal_time: float = 2.0, blocking: bool = True,
                             *_: Any) -> None:
        self._record("set_gripper_position", (goal_position, goal_time, blocking), {})
        self._move(range(6, 7), [goal_position], goal_time, blocking, "set_gripper_position")

    def _move(self, joints: range, values: list[float], seconds: float, blocking: bool, what: str) -> None:
        c = self._live(what)
        c.goal(joints, values, seconds, what)
        if blocking:
            time.sleep(seconds)

    def set_all_external_efforts(self, goal_external_efforts: list[float], goal_time: float = 2.0,
                                 blocking: bool = True, *_: Any) -> None:
        self._record("set_all_external_efforts", (list(goal_external_efforts), goal_time, blocking), {})
        c = self._live("set_all_external_efforts")
        with c.lock:
            c._check_modes(range(JOINTS), Mode.external_effort, "set_all_external_efforts")
            c.external_efforts = list(goal_external_efforts)


def _minor(version: str) -> tuple[int, int]:
    found = re.match(r"(\d+)\.(\d+)", version)
    assert found, version
    return int(found.group(1)), int(found.group(2))


def assert_nothing_forbidden(controller: FakeController) -> None:
    if controller.forbidden:
        pytest.fail(f"the driver made calls it must never make: {controller.forbidden}")


def new_controller(recorder: Any = None, **kwargs: Any) -> FakeController:
    return FakeController(recorder if recorder is not None else Recorder(moves), **kwargs)


def modules(controller: FakeController) -> dict[str, Any]:
    driver = type("TrossenArmDriver", (TrossenArmDriver,), {"controller": controller})
    return {"trossen_arm": fake_module("trossen_arm", TrossenArmDriver=driver, Mode=Mode, Model=Model,
                                       StandardEndEffector=StandardEndEffector, JointLimit=JointLimit)}


def install(monkeypatch: pytest.MonkeyPatch, controller: FakeController) -> None:
    install_modules(monkeypatch, modules(controller))


class FileRecorder:
    def __init__(self, path: str) -> None:
        self._path = path
        self._lock = threading.Lock()

    def add(self, channel: str, what: str, args: tuple = (), kwargs: dict | None = None) -> None:
        line = json.dumps([what, list(args), dict(kwargs or {}), what in MOTION], default=str)
        with self._lock, open(self._path, "a", encoding="utf-8") as out:
            out.write(line + "\n")


def child_module() -> dict[str, Any]:
    """``FAKE_TROSSEN`` is JSON with "log" and optionally "version" and "error" (a key of ``ERROR_INFORMATION``)."""
    config = json.loads(os.environ["FAKE_TROSSEN"])
    controller = FakeController(FileRecorder(config["log"]), version=config.get("version", "1.11.1"))
    controller.error = config.get("error", "none")
    return {name: value for name, value in vars(modules(controller)["trossen_arm"]).items()
            if not name.startswith("__")}


def package_files(repo: Path) -> dict[str, str]:
    text = (
        '"""The trossen-arm stand-in of tests/robots/fake_trossen.py, for a driver process."""\n'
        "import sys\n"
        f"sys.path.insert(0, {str(repo)!r})\n"
        "from tests.robots.fake_trossen import child_module\n"
        "globals().update(child_module())\n"
    )
    return {"trossen_arm/__init__.py": text}


def read_log(path: Path) -> list[tuple[str, list, dict, bool]]:
    if not path.exists():
        return []
    return [tuple(json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines()]  # type: ignore[misc]


__all__ = [
    "CHANNEL", "DEFAULT_LIMITS", "FORBIDDEN", "MISMATCH", "MOTION", "START", "FakeController", "FileRecorder",
    "JointLimit", "Mode", "Model", "StandardEndEffector", "TrossenArmDriver", "assert_nothing_forbidden",
    "child_module", "install", "modules", "moves", "new_controller", "package_files", "read_log",
]

"""A stand-in for xarm-python-sdk 1.18.12's ``xarm.wrapper.XArmAPI``, written from the SDK's source.

``FakeXArm`` is the arm behind it: joints and a tool pose that move in time toward the last target at the speed
asked, the state (1 moving, 2 still, 3 paused, 4 stopped), the mode, the motors, the error and warning codes, and
the grippers. Like the real controller it keeps motions it was given: a paused motion (``pause_program``) runs again
on ``set_state(0)``, a move taken but not started (``ignore_moves``) waits in the queue until ``start_pending``, and
``set_state(4)`` drops both. ``set_state(4)`` stops the arm only, not a gripper: whether it stops the tool's devices
is not known, so the stand-in takes the worse case.

The SDK's ``axis`` and ``device_type`` are what it read from the arm's version reply at connect; when that reply does
not parse (``version_reply``), they stay the SDK's built-in defaults, 7 and 7, as in 1.18.12.
``XArmStandIn`` is the API object: a ``Recorded`` from the fake kit, so every call is recorded on ``CHANNEL`` before
it is answered, and ``MOTION`` says which calls move the arm (or let it move: ``motion_enable``). The SDK's
properties (``connected``, ``axis``, ``device_type``, ``sn``, ``state``, ``error_code``, ...) are read from the arm.

Return codes are the SDK's: 0 when done, ``(code, value)`` for reads, -1 once the link is down, 1 for a move while an
error is set, 9 for a move while the arm is stopped. ``clean_error`` and ``clean_warn`` clear the codes only: they
enable nothing and leave the state and the mode as they were (``sticky_error``/``sticky_warn`` keep a code set, as a
cause that is still there does). ``FakeXArm.script(name, code, ...)`` makes the next calls of
``name`` return those codes instead and do nothing, so a test can have the arm refuse a move with -7 (a joint limit).
A call the stand-in does not know is recorded, then fails the test.

``install(monkeypatch, arm)`` puts ``xarm`` and ``xarm.wrapper`` in ``sys.modules`` for a test. ``package_files()``
writes the same stand-in as a package for a driver process: its ``XArmAPI`` builds a ``FakeXArm`` from the
``FAKE_XARM`` environment variable and writes each call to a file.
"""

from __future__ import annotations

import collections
import json
import math
import os
import re
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from tests.robots.fake_sdk import Recorded, fake_module, install_modules
from tests.robots.record import Recorder

CHANNEL = "sdk:xarm"
# The calls that move the arm or its gripper, or let it move.
MOTION = frozenset({
    "set_servo_angle", "set_servo_angle_j", "set_position", "set_servo_cartesian", "set_tool_position",
    "motion_enable", "move_gohome", "reset", "move_circle", "vc_set_joint_velocity", "vc_set_cartesian_velocity",
    "set_gripper_position", "set_gripper_g2_position", "open_lite6_gripper", "close_lite6_gripper",
})

# Each model as the SDK sees it: joint count and device type.
MODELS = {
    "ufactory_xarm5": (5, 5), "ufactory_xarm6": (6, 6), "ufactory_xarm7": (7, 7), "ufactory_lite6": (6, 9),
    "ufactory_850": (6, 12),
}
STILL, MOVING, PAUSED, STOPPED = 2, 1, 3, 4
SDK_DEFAULTS = (7, 7)          # XCONF.Robot.Axis.XARM7 and XCONF.Robot.Type.XARM7_X4, before the version is read
# The SDK's pattern for the version reply (xarm/x3/base.py _check_version).
_VERSION = re.compile(r".*(\d+),(\d+),(.*),(.*),.*[vV]*(\d+)\.(\d+)\.(\d+).*")
START_POSE = (300.0, 0.0, 300.0, math.pi, 0.0, 0.0)      # mm and radians, the tool pointing down


def moves(channel: str, what: str, args: tuple, kwargs: dict) -> bool:
    return channel == CHANNEL and what in MOTION


class _Motion:
    """A straight move from ``start`` to ``goal`` in ``duration`` seconds, from ``at``."""

    def __init__(self, start: list[float], goal: list[float], duration: float, delay: float) -> None:
        self.start, self.goal, self.duration = start, goal, max(duration, 1e-6)
        self.at = time.monotonic() + delay

    def where(self, now: float) -> list[float]:
        share = min(1.0, max(0.0, (now - self.at) / self.duration))
        return [a + (b - a) * share for a, b in zip(self.start, self.goal, strict=True)]

    def done(self, now: float) -> bool:
        return now >= self.at + self.duration


class FakeXArm:
    """The arm behind the stand-in. Thread-safe."""

    def __init__(self, recorder: Any, *, axis: int = 6, device_type: int = 6, sn: str = "XI130500000001",
                 version: str = "2.4.0", joints: list[float] | None = None) -> None:
        self.recorder = recorder
        self.axis, self.device_type, self.sn, self.version = axis, device_type, sn, version
        self.lock = threading.RLock()
        self.connected = False
        self.refuse_connect = False
        self.state, self.mode, self.error, self.warn = STOPPED, 0, 0, 0
        self.enabled = False
        self.sticky_error = False          # clean_error leaves the error set
        self.sticky_warn = False           # clean_warn leaves the warning set
        self.start_delay = 0.0             # seconds before a move begins
        self.ignore_moves = False          # take a move (code 0) and keep it queued until start_pending()
        self.version_reply: str | None = None   # the version reply instead of the model's own
        self.button_pressed = False        # the emergency stop button: set_state(0) leaves the arm stopped
        self.before: dict[str, Callable[[], None]] = {}    # run before the call of that name is answered
        self.after: dict[str, Callable[[], None]] = {}     # run after it, before the answer is returned
        self.joint_speed_limit = [0.0001, 4.0]
        self._q = list(joints or [0.0] * axis) + [0.0] * (7 - axis)
        self._pose = list(START_POSE)
        self._joints_motion: _Motion | None = None
        self._pose_motion: _Motion | None = None
        self.gripper_pos, self._gripper_motion = 850.0, None
        self.g2_pos, self._g2_motion = 84.0, None
        self.gripper_block: float | None = None     # a closing xArm Gripper stops here, on what it holds
        self.codes: dict[str, collections.deque[int]] = {}
        self.calls: dict[str, int] = collections.Counter()
        self.sdk_view = SDK_DEFAULTS                     # the SDK's axis and device type
        self._paused: tuple[list[float], float] | None = None    # a paused motion: its goal and duration
        self._pending: Callable[[], None] | None = None           # a queued move that has not started
        self.lite6_driven: str | None = None          # "open" or "close" while the Lite 6 gripper is driven

    # ------------------------------------------------------------------------------------------ for tests

    def script(self, name: str, *codes: int) -> None:
        """The next calls of ``name`` return these codes, one each, and do nothing else."""
        with self.lock:
            self.codes.setdefault(name, collections.deque()).extend(codes)

    def break_link(self) -> None:
        with self.lock:
            self.connected = False

    def pause_program(self, goal: list[float], duration: float = 1.0) -> None:
        """Another program's joint motion to ``goal``, paused on the arm: set_state(0) runs it."""
        with self.lock:
            self._settle()
            self._joints_motion = None
            self._paused = (list(goal) + [0.0] * (7 - len(goal)), duration)
            self.enabled, self.state = True, PAUSED

    def start_pending(self) -> bool:
        """Start the queued move, if the controller still has one. True when one started."""
        with self.lock:
            pending, self._pending = self._pending, None
            if pending is None:
                return False
            pending()
            return True

    def version_text(self) -> str:
        if self.version_reply is not None:
            return self.version_reply
        return f"{self.axis},{self.device_type},{self.sn},AC000000000000,v{self.version}"

    def set_joints(self, joints: list[float]) -> None:
        with self.lock:
            self._joints_motion = None
            self._q = list(joints) + [0.0] * (7 - len(joints))

    def joints(self) -> list[float]:
        with self.lock:
            return self._settle()[0][: self.axis]

    def pose(self) -> list[float]:
        with self.lock:
            return self._settle()[1]

    @property
    def moving(self) -> bool:
        return self.current_state() == MOVING

    def current_state(self) -> int:
        with self.lock:
            self._settle()
            return self.state

    # ------------------------------------------------------------------------------------------ time

    def _settle(self) -> tuple[list[float], list[float]]:
        now = time.monotonic()
        if self._joints_motion is not None:
            self._q = self._joints_motion.where(now)
            if self._joints_motion.done(now):
                self._joints_motion = None
        if self._pose_motion is not None:
            self._pose = self._pose_motion.where(now)
            if self._pose_motion.done(now):
                self._pose_motion = None
        if self.state == MOVING and self._joints_motion is None and self._pose_motion is None:
            self.state = STILL
        for name in ("_gripper_motion", "_g2_motion"):
            motion = getattr(self, name)
            if motion is not None:
                value = motion.where(now)[0]
                setattr(self, "gripper_pos" if name == "_gripper_motion" else "g2_pos", value)
                if motion.done(now):
                    setattr(self, name, None)
        return list(self._q), list(self._pose)

    def _freeze(self) -> None:
        """set_state(4): the arm stops and its queue is dropped. A gripper keeps going (see the module's words)."""
        self._settle()
        self._joints_motion = self._pose_motion = None
        self._paused = self._pending = None

    # ------------------------------------------------------------------------------------------ the SDK's calls

    def answers(self) -> dict[str, Callable[..., Any]]:
        """The stand-in's answer to each SDK method it knows, with the link and scripted codes applied."""
        reads = {"get_state", "get_err_warn_code", "get_servo_angle", "get_position", "get_version",
                 "get_robot_sn", "get_gripper_position", "get_gripper_g2_position"}
        out: dict[str, Callable[..., Any]] = {}
        for name in ("connect", "disconnect", "get_version", "get_robot_sn", "get_err_warn_code", "clean_error",
                     "clean_warn", "motion_enable", "set_mode", "set_state", "get_state", "get_servo_angle",
                     "get_position", "set_servo_angle", "set_position", "set_gripper_mode", "set_gripper_enable",
                     "set_gripper_speed", "set_gripper_position", "get_gripper_position", "set_gripper_g2_position",
                     "get_gripper_g2_position", "open_lite6_gripper", "close_lite6_gripper", "stop_lite6_gripper"):
            out[name] = self._wrap(name, getattr(self, f"_{name}"), name in reads)
        return out

    def _wrap(self, name: str, call: Callable[..., Any], read: bool) -> Callable[..., Any]:
        def answer(*args: Any, **kwargs: Any) -> Any:
            hook = self.before.get(name)
            if hook is not None:
                hook()
            with self.lock:
                self.calls[name] += 1
                if name not in ("connect", "disconnect"):
                    queued = self.codes.get(name)
                    if queued:
                        code = queued.popleft()
                        return (code, None) if read else code
                    if not self.connected:
                        return (-1, None) if read else -1
                out = call(*args, **kwargs)
            hook = self.after.get(name)
            if hook is not None:
                hook()
            return out
        return answer

    def _connect(self, *args: Any, **kwargs: Any) -> None:
        if self.refuse_connect:
            raise Exception("connect socket failed")  # what the SDK raises
        self.connected = True
        found = _VERSION.match(self.version_text())
        self.sdk_view = (int(found.group(1)), int(found.group(2))) if found else SDK_DEFAULTS

    def _disconnect(self) -> None:
        self.connected = False

    def _get_version(self) -> tuple[int, str]:
        return 0, self.version_text()

    def _get_robot_sn(self) -> tuple[int, str]:
        return 0, self.sn

    def _get_err_warn_code(self, show: bool = False, lang: str = "en") -> tuple[int, list[int]]:
        return 0, [self.error, self.warn]

    def _clean_error(self) -> int:
        if not self.sticky_error:
            self.error = 0
        return 0

    def _clean_warn(self) -> int:
        if not self.sticky_warn:
            self.warn = 0
        return 0

    def _motion_enable(self, enable: bool = True, servo_id: int | None = None) -> int:
        self.enabled = bool(enable)
        return 0

    def _set_mode(self, mode: int = 0, detection_param: int = 0) -> int:
        self.mode = mode
        return 0

    def _set_state(self, state: int = 0) -> int:
        # The SDK answers 0 here even while an error is set (base.py _check_code).
        if state == STOPPED:
            self._freeze()
            self.state = STOPPED
        elif state == 0 and self.enabled and self.error == 0 and not self.button_pressed:
            self._settle()
            if self.state == PAUSED and self._paused is not None:
                goal, duration = self._paused
                self._paused = None
                self._joints_motion = _Motion(list(self._q), goal, duration, 0.0)
                self.state = MOVING
            elif self.state != MOVING:
                self.state = STILL
        return 0

    def _get_state(self) -> tuple[int, int]:
        self._settle()
        return 0, self.state

    def _get_servo_angle(self, servo_id: int | None = None, is_radian: bool | None = None,
                         is_real: bool = False) -> tuple[int, list[float]]:
        q = self._settle()[0]
        return 0, q if is_radian else [math.degrees(v) for v in q]

    def _get_position(self, is_radian: bool | None = None) -> tuple[int, list[float]]:
        pose = self._settle()[1]
        return 0, pose if is_radian else [*pose[:3], *(math.degrees(v) for v in pose[3:])]

    def _move_refusal(self) -> int | None:
        self._settle()
        if self.error:
            return 1
        if self.state in (STOPPED, 5) or not self.enabled or self.mode != 0:
            return 9
        return None

    def _set_servo_angle(self, servo_id: int | None = None, angle: Any = None, speed: float | None = None,
                         mvacc: float | None = None, mvtime: float | None = None, relative: bool = False,
                         is_radian: bool | None = None, wait: bool = False, timeout: float | None = None,
                         radius: float | None = None, **kwargs: Any) -> int:
        refused = self._move_refusal()
        if refused is not None:
            return refused
        goal = [float(v) if is_radian else math.radians(float(v)) for v in angle]
        goal = goal[: self.axis] + list(self._q[len(goal[: self.axis]):])
        v = float(speed) if is_radian else math.radians(float(speed))

        def start() -> None:
            travel = max(abs(a - b) for a, b in zip(goal, self._q, strict=True))
            self._joints_motion = _Motion(list(self._q), goal, travel / v, self.start_delay)
            self.state = MOVING

        if self.ignore_moves:
            self._pending = start
        else:
            start()
        return 0

    def _set_position(self, x: float | None = None, y: float | None = None, z: float | None = None,
                      roll: float | None = None, pitch: float | None = None, yaw: float | None = None,
                      radius: float | None = None, speed: float | None = None, mvacc: float | None = None,
                      mvtime: float | None = None, relative: bool = False, is_radian: bool | None = None,
                      wait: bool = False, timeout: float | None = None, **kwargs: Any) -> int:
        refused = self._move_refusal()
        if refused is not None:
            return refused
        angles = [a if is_radian else math.radians(a) for a in (roll, pitch, yaw)]
        goal = [float(x), float(y), float(z), *angles]

        def start() -> None:
            travel = math.dist(goal[:3], self._pose[:3])
            # A turn alone takes as long as 100 mm at the speed asked.
            turn = max(abs(a - b) for a, b in zip(goal[3:], self._pose[3:], strict=True))
            self._pose_motion = _Motion(list(self._pose), goal, max(travel, 100.0 * turn) / float(speed),
                                        self.start_delay)
            self.state = MOVING

        if self.ignore_moves:
            self._pending = start
        else:
            start()
        return 0

    def _set_gripper_mode(self, mode: int, **kwargs: Any) -> int:
        return 0

    def _set_gripper_enable(self, enable: bool, **kwargs: Any) -> int:
        return 0

    def _set_gripper_speed(self, speed: float, **kwargs: Any) -> int:
        return 0

    def _set_gripper_position(self, pos: float, wait: bool = False, speed: float | None = None,
                              auto_enable: bool = False, timeout: float | None = None, **kwargs: Any) -> int:
        self._settle()
        goal = float(pos)
        if self.gripper_block is not None and goal < self.gripper_block < self.gripper_pos:
            goal = self.gripper_block
        self._gripper_motion = _Motion([self.gripper_pos], [goal], abs(goal - self.gripper_pos) / 2000.0, 0.0)
        return 0

    def _get_gripper_position(self, **kwargs: Any) -> tuple[int, float]:
        self._settle()
        return 0, self.gripper_pos

    def _set_gripper_g2_position(self, pos: float, speed: float = 100, force: float = 50, wait: bool = False,
                                 timeout: float | None = None, **kwargs: Any) -> int:
        # As 1.18.12: the G2 goal goes at once (wait_motion is False by default; 1.18.4 first waited for the arm).
        self._settle()
        goal = min(max(0.0, float(pos)), 84.0)
        self._g2_motion = _Motion([self.g2_pos], [goal], abs(goal - self.g2_pos) / float(speed), 0.0)
        return 0

    def _get_gripper_g2_position(self, **kwargs: Any) -> tuple[int, float]:
        self._settle()
        return 0, self.g2_pos

    def _open_lite6_gripper(self, sync: bool = True) -> int:
        self.lite6_driven = "open"
        return 0

    def _close_lite6_gripper(self, sync: bool = True) -> int:
        self.lite6_driven = "close"
        return 0

    def _stop_lite6_gripper(self, sync: bool = True) -> int:
        self.lite6_driven = None
        return 0


def _unknown(name: str, args: tuple, kwargs: dict) -> Any:
    raise AssertionError(f"the xarm-python-sdk stand-in has no {name}(); the driver should not call it")


class XArmStandIn(Recorded):
    """``XArmAPI(port, is_radian=False, do_not_open=False, **kwargs)`` on ``arm``."""

    def __init__(self, arm: FakeXArm, port: Any = None, is_radian: bool = False, do_not_open: bool = False,
                 **kwargs: Any) -> None:
        super().__init__(CHANNEL, arm.recorder, answers=arm.answers(), default=_unknown)
        self._arm = arm
        arm.recorder.add(CHANNEL, "XArmAPI", (port,), {"is_radian": is_radian, "do_not_open": do_not_open,
                                                        **kwargs})
        if not do_not_open:
            self.connect()

    @property
    def connected(self) -> bool:
        return self._arm.connected

    @property
    def axis(self) -> int:
        return self._arm.sdk_view[0]

    @property
    def device_type(self) -> int:
        return self._arm.sdk_view[1]

    @property
    def sn(self) -> str:
        return self._arm.sn

    @property
    def version(self) -> str:
        return f"v{self._arm.version}"

    @property
    def state(self) -> int:
        return self._arm.current_state()

    @property
    def mode(self) -> int:
        return self._arm.mode

    @property
    def motor_enable_states(self) -> list[int]:
        """The rich report's motor bits, one per joint then reserved ones, as the SDK keeps them."""
        return [int(self._arm.enabled)] * self._arm.axis + [0] * (8 - self._arm.axis)

    @property
    def error_code(self) -> int:
        return self._arm.error

    @property
    def warn_code(self) -> int:
        return self._arm.warn

    @property
    def has_error(self) -> bool:
        return self._arm.error != 0

    @property
    def angles(self) -> list[float]:
        return self._arm.joints()

    @property
    def position(self) -> list[float]:
        return self._arm.pose()

    @property
    def joint_speed_limit(self) -> list[float]:
        return list(self._arm.joint_speed_limit)


def new_arm(slug: str, recorder: Any = None, **kwargs: Any) -> FakeXArm:
    """A ``FakeXArm`` that says it is the model of ``slug``."""
    axis, device_type = MODELS[slug]
    return FakeXArm(recorder if recorder is not None else Recorder(moves), axis=axis, device_type=device_type,
                    **kwargs)


def modules(arm: FakeXArm) -> dict[str, Any]:
    """``xarm`` and ``xarm.wrapper`` whose ``XArmAPI`` is a stand-in on ``arm``."""
    def api(*args: Any, **kwargs: Any) -> XArmStandIn:
        return XArmStandIn(arm, *args, **kwargs)

    wrapper = fake_module("xarm.wrapper", XArmAPI=api)
    package = fake_module("xarm", wrapper=wrapper, __version__="1.18.12")
    package.__path__ = []  # type: ignore[attr-defined]
    return {"xarm": package, "xarm.wrapper": wrapper}


def install(monkeypatch: pytest.MonkeyPatch, arm: FakeXArm) -> None:
    install_modules(monkeypatch, modules(arm))


# ---------------------------------------------------------------------------------------------- a driver process


class FileRecorder:
    """Writes each call to the stand-in as one JSON line: [what, args, kwargs, moves]."""

    def __init__(self, path: str) -> None:
        self._path = path
        self._lock = threading.Lock()

    def add(self, channel: str, what: str, args: tuple = (), kwargs: dict | None = None) -> None:
        line = json.dumps([what, list(args), dict(kwargs or {}), what in MOTION], default=str)
        with self._lock, open(self._path, "a", encoding="utf-8") as out:
            out.write(line + "\n")


def child_api() -> Callable[..., XArmStandIn]:
    """The ``XArmAPI`` of a driver process: one arm per process, from ``FAKE_XARM`` ({"slug", "log"} as JSON)."""
    config = json.loads(os.environ["FAKE_XARM"])
    arm = new_arm(config["slug"], FileRecorder(config["log"]))

    def api(*args: Any, **kwargs: Any) -> XArmStandIn:
        return XArmStandIn(arm, *args, **kwargs)

    return api


def package_files(repo: Path) -> dict[str, str]:
    """The stand-in as an ``xarm`` package for ``fake_sdk.fake_package_dir``: it imports this module from ``repo``."""
    wrapper = (
        '"""The xarm-python-sdk stand-in of tests/robots/fake_xarm.py, for a driver process."""\n'
        "import sys\n"
        f"sys.path.insert(0, {str(repo)!r})\n"
        "from tests.robots.fake_xarm import child_api\n"
        "XArmAPI = child_api()\n"
    )
    return {"xarm/__init__.py": '__version__ = "1.18.12"\n', "xarm/wrapper/__init__.py": wrapper}


def read_log(path: Path) -> list[tuple[str, list, dict, bool]]:
    if not path.exists():
        return []
    return [tuple(json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines()]  # type: ignore[misc]


__all__ = [
    "CHANNEL", "MODELS", "MOTION", "FakeXArm", "FileRecorder", "XArmStandIn", "child_api", "install", "modules",
    "moves", "new_arm", "package_files", "read_log",
]

"""A stand-in for LibQi's ``qi`` module with a NAO 6 behind it. Each NAOqi call is recorded as
``("sdk:<service>", method, args, kwargs)``; a method the fake does not know raises ``AttributeError``.
"""

from __future__ import annotations

import threading
import time
import types
from collections.abc import Callable
from typing import Any

import pytest

from tests.robots.fake_sdk import install_modules
from tests.robots.record import Recorder

# Calls that would end a motion task brutally or change stiffness: from a NAO standing, each may make it fall.
FORBIDDEN = frozenset({"killAll", "killMove", "killTasksUsingResources", "killTask", "setStiffnesses",
                       "stiffnessInterpolation", "setFallManagerEnabled", "cancel", "stopAll", "stop"})
# Calls that move NAO or stiffen it. ``rest`` is left out: it is the maker's controlled crouch, sent at the end of an
# app, and tests look for it by name.
MOVES = frozenset({"wakeUp", "moveTo", "move", "moveToward", "goToPosture", "applyPosture", "setAngles",
                   "changeAngles", "angleInterpolation", "angleInterpolationWithSpeed", "run", "runTag",
                   "setPositions", "openHand", "closeHand"})


def moves(channel: str, what: str, args: tuple, kwargs: dict) -> bool:
    """Autonomous Life turned on counts: it moves NAO by itself."""
    if channel == "sdk:ALAutonomousLife" and what == "setState":
        return bool(args) and args[0] != "disabled"
    if what in ("setStiffnesses", "stiffnessInterpolation"):
        return True
    return what in MOVES


def limp(channel: str, what: str, args: tuple, kwargs: dict) -> bool:
    """A stiffness change or a kill of the walk. ``rest()`` is the maker's controlled crouch, so it does not count."""
    return what in ("setStiffnesses", "stiffnessInterpolation", "killMove", "killAll", "killTasksUsingResources")


class FakeFuture:
    """A ``qi.Future``: finished once ``done`` is set; ``wait`` waits for it, up to its timeout in milliseconds."""

    def __init__(self, result: Any = None, *, done: bool = True, error: str | None = None,
                 on_cancel: Callable[[], None] | None = None) -> None:
        self._result = result
        self._error = error
        self._done = threading.Event()
        self._on_cancel = on_cancel
        if done:
            self._done.set()

    def finish(self, error: str | None = None) -> None:
        if error is not None:
            self._error = error
        self._done.set()

    def isFinished(self) -> bool:  # noqa: N802 - LibQi's name
        return self._done.is_set()

    def isRunning(self) -> bool:  # noqa: N802 - LibQi's name
        return not self._done.is_set()

    def hasError(self) -> bool:  # noqa: N802 - LibQi's name
        return self._done.is_set() and self._error is not None

    def error(self) -> str:
        return self._error or ""

    def wait(self, timeout_ms: int | None = None) -> None:
        self._done.wait(None if timeout_ms is None else timeout_ms / 1000)

    def value(self, timeout_ms: int | None = None) -> Any:
        self.wait(timeout_ms)
        if self._error is not None:
            raise RuntimeError(self._error)
        return self._result

    def cancel(self) -> None:
        if self._on_cancel is not None:
            self._on_cancel()


class FakeNao:
    def __init__(self, recorder: Recorder | None = None) -> None:
        self.recorder = recorder if recorder is not None else Recorder(moves)
        self.lock = threading.Lock()
        self.robot_type = "Nao"
        self.version = "2.8.7.4"
        self.family = "Crouching"
        self.fall_manager = True
        self.life = "solitary"
        self.stiffness = 0.0
        self.temperature: list[Any] = [0, []]
        self.battery: Any = 80
        self.angles = {name: 0.01 * i for i, name in enumerate(
            ("LShoulderPitch", "LShoulderRoll", "LElbowYaw", "LElbowRoll", "LWristYaw",
             "RShoulderPitch", "RShoulderRoll", "RElbowYaw", "RElbowRoll", "RWristYaw"), start=1)}
        self.unreachable = False
        self.stop_s = 0.0
        self.stop_answer: Any = None       # what stopMove returns; an Exception is raised
        self.gesture_s = 0.0
        self.gesture_error: str | None = None
        self.stand_ok = True
        self.fail: dict[str, Exception] = {}   # method -> raised when called
        self.walks: list[FakeFuture] = []
        self.animations: list[FakeFuture] = []
        self.forbidden: list[str] = []
        self.sessions: list[FakeSession] = []


    def module(self) -> types.ModuleType:
        module = types.ModuleType("qi")
        module.Session = lambda: FakeSession(self)  # type: ignore[attr-defined]
        return module

    def install(self, monkeypatch: pytest.MonkeyPatch) -> FakeNao:
        install_modules(monkeypatch, {"qi": self.module()})
        return self

    def release(self) -> None:
        """End every future still running, so no thread waits on the fake after the test."""
        for future in self.walks + self.animations:
            future.finish()


    def methods(self, service: str | None = None) -> list[str]:
        return [s.what for s in self.recorder.sent if service is None or s.channel == f"sdk:{service}"]

    def calls(self, method: str) -> list[tuple]:
        return [s.args for s in self.recorder.sent if s.what == method]


    def answer(self, service: str, method: str, args: tuple, kwargs: dict) -> Any:
        if method in FORBIDDEN:
            self.forbidden.append(f"{service}.{method}")
            return FakeFuture() if kwargs.get("_async") else None
        if method in self.fail:
            raise self.fail[method]
        handler = getattr(self, f"_{service}_{method}", None)
        if handler is None:
            raise AttributeError(f"the fake NAO has no {service}.{method}")
        result = handler(*args)
        if kwargs.get("_async") and not isinstance(result, FakeFuture):
            return FakeFuture(result)
        return result

    def _ALRobotModel_getRobotType(self) -> str:  # noqa: N802 - NAOqi's names
        return self.robot_type

    def _ALSystem_systemVersion(self) -> str:  # noqa: N802
        return self.version

    def _ALRobotPosture_getPostureFamily(self) -> str:  # noqa: N802
        return self.family

    def _ALRobotPosture_goToPosture(self, name: str, speed: float) -> bool:  # noqa: N802
        if self.stand_ok and name == "StandInit":
            self.family = "Standing"
        return self.stand_ok

    def _ALAutonomousLife_getState(self) -> str:  # noqa: N802
        return self.life

    def _ALAutonomousLife_setState(self, state: str) -> None:  # noqa: N802
        self.life = state

    def _ALMotion_getFallManagerEnabled(self) -> bool:  # noqa: N802
        return self.fall_manager

    def _ALMotion_setMoveArmsEnabled(self, left: bool, right: bool) -> None:  # noqa: N802
        return None

    def _ALMotion_wakeUp(self) -> None:  # noqa: N802
        self.stiffness = 1.0

    def _ALMotion_rest(self) -> None:  # noqa: N802
        self.family = "Crouching"
        self.stiffness = 0.0

    def _ALMotion_getStiffnesses(self, names: list[str]) -> list[float]:  # noqa: N802
        return [self.stiffness] * len(names)

    def _ALMotion_getAngles(self, names: list[str], use_sensors: bool) -> list[float]:  # noqa: N802
        return [self.angles[name] for name in names]

    def _ALMotion_moveTo(self, x: float, y: float, theta: float) -> FakeFuture:  # noqa: N802
        future = FakeFuture(True, done=False)
        with self.lock:
            for walk in self.walks:            # a new moveTo replaces the one under way
                walk.finish()
            self.walks.append(future)
        return future

    def _ALMotion_stopMove(self) -> Any:  # noqa: N802
        if self.stop_s:
            time.sleep(self.stop_s)
        with self.lock:
            for walk in self.walks:
                walk.finish()
        if isinstance(self.stop_answer, Exception):
            raise self.stop_answer
        return self.stop_answer

    def _ALAnimationPlayer_run(self, name: str) -> FakeFuture:  # noqa: N802
        future = FakeFuture(None, done=False, on_cancel=lambda: self.forbidden.append("Future.cancel"))
        self.animations.append(future)
        if self.gesture_s <= 0:
            future.finish(self.gesture_error)
        else:
            timer = threading.Timer(self.gesture_s, future.finish, args=(self.gesture_error,))
            timer.daemon = True
            timer.start()
        return future

    def _ALBattery_getBatteryCharge(self) -> Any:  # noqa: N802
        if isinstance(self.battery, Exception):
            raise self.battery
        return self.battery

    def _ALBodyTemperature_getTemperatureDiagnosis(self) -> list[Any]:  # noqa: N802
        return self.temperature


class FakeService:
    def __init__(self, nao: FakeNao, name: str) -> None:
        self._nao, self._name = nao, name

    def __getattr__(self, method: str) -> Callable[..., Any]:
        if method.startswith("__"):
            raise AttributeError(method)
        nao, service = self._nao, self._name
        if method not in FORBIDDEN and not hasattr(nao, f"_{service}_{method}"):
            raise AttributeError(f"the fake NAO has no {service}.{method}")

        def call(*args: Any, **kwargs: Any) -> Any:
            nao.recorder.add(f"sdk:{service}", method, args, kwargs)
            return nao.answer(service, method, args, kwargs)

        return call


class FakeSession:
    def __init__(self, nao: FakeNao) -> None:
        self._nao = nao
        self.closed = False
        nao.sessions.append(self)

    def connect(self, url: str) -> None:
        self._nao.recorder.add("session", "connect", (url,))
        if self._nao.unreachable:
            raise RuntimeError(f"Failed to connect to {url}")

    def service(self, name: str) -> FakeService:
        return FakeService(self._nao, name)

    def close(self) -> None:
        self.closed = True


def quick(monkeypatch: pytest.MonkeyPatch) -> None:
    """Short waits at disconnect, for a driver on the fake."""
    from monorobot.hal.adapters.aldebaran_nao import adapter

    monkeypatch.setattr(adapter, "ANIMATION_END_S", 1.0)
    monkeypatch.setattr(adapter, "STATE_FRESH_S", 0.0)


__all__ = ["FORBIDDEN", "FakeFuture", "FakeNao", "limp", "moves", "quick"]

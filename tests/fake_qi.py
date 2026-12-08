"""A stand-in for LibQi's ``qi`` module: records every NAOqi call ``PepperAdapter`` makes, in order.

Each call is recorded as ``(service, method, args, kwargs)``, then answered as a still Pepper would.
A call made with ``_async=True`` answers with a ``FakeFuture``, as LibQi does.
"""

from __future__ import annotations

import threading
import types
from collections.abc import Callable, Mapping
from typing import Any

Call = tuple[str, str, tuple, dict]

# NAOqi calls that stiffen Pepper or move a joint, a hand, the base or the whole body.
_MOVES = frozenset({
    "rest", "wakeUp", "setAngles", "changeAngles", "angleInterpolation", "angleInterpolationWithSpeed",
    "angleInterpolationBezier", "setPositions", "positionInterpolations", "goToPosture", "applyPosture",
    "move", "moveTo", "moveToward", "openHand", "closeHand", "stiffnessInterpolation",
})


def moves_or_stiffens(call: Call) -> bool:
    """Whether ``call`` stiffens Pepper or moves anything: a motion, a posture, or a stiffness above 0."""
    service, method, args, _kwargs = call
    if method == "setStiffnesses":
        values = args[1] if len(args) > 1 else 0.0
        return any(float(v) > 0 for v in (values if isinstance(values, (list, tuple)) else [values]))
    if service == "ALAutonomousLife" and method == "setState":
        return args[0] != "disabled"        # Autonomous Life moves Pepper on its own
    return method in _MOVES


class FakeFuture:
    """A ``qi.Future``: ``value()`` returns at once, or once ``done`` is set (a call that takes a while).

    ``isRunning()`` is True until ``done`` is set; ``cancel()`` sets it.
    """

    def __init__(self, result: Any = None, done: threading.Event | None = None) -> None:
        self._result = result
        self._done = done
        self.cancelled = False

    def value(self, timeout_ms: int | None = None) -> Any:
        if self._done is not None:
            self._done.wait(10.0)
        return self._result

    def wait(self, timeout_ms: int | None = None) -> None:
        self.value(timeout_ms)

    def isRunning(self) -> bool:  # noqa: N802 - LibQi's name
        return self._done is not None and not self._done.is_set()

    def cancel(self) -> None:
        self.cancelled = True
        if self._done is not None:
            self._done.set()


def _answer(service: str, method: str, args: tuple) -> Any:
    if method == "getState":
        return "disabled"
    if method == "getAngles":
        names = args[0] if args else []
        return [0.0] * (len(names) if isinstance(names, (list, tuple)) else 1)
    if method == "getPosition":
        return [0.0] * 6
    if method == "getRobotVelocity":
        return [0.0, 0.0, 0.0]
    if method == "getData":
        return 0.9
    return None


class FakeService:
    """One NAOqi service (``ALMotion``...): every method is recorded, then answered.

    ``before[method]`` runs before the call is recorded (something that reached Pepper first), and
    ``answers[method](*args, **kwargs)``, when there is one, after it: its result is the call's.
    """

    def __init__(
        self, name: str, record: Callable[[Call], None],
        before: Mapping[str, Callable[[], None]], answers: Mapping[str, Callable[..., Any]],
    ) -> None:
        self._name, self._record, self._before, self._answers = name, record, before, answers

    def __getattr__(self, method: str) -> Callable[..., Any]:
        if method.startswith("__"):
            raise AttributeError(method)

        def call(*args: Any, **kwargs: Any) -> Any:
            if method in self._before:
                self._before[method]()
            self._record((self._name, method, args, kwargs))
            if method in self._answers:
                return self._answers[method](*args, **kwargs)
            result = _answer(self._name, method, args)
            return FakeFuture(result) if kwargs.get("_async") else result

        return call


class FakeSession:
    def __init__(self, record: Callable[[Call], None], before: Mapping, answers: Mapping) -> None:
        self._record, self._before, self._answers = record, before, answers

    def connect(self, url: str) -> None:
        self._record(("session", "connect", (url,), {}))

    def service(self, name: str) -> FakeService:
        return FakeService(name, self._record, self._before, self._answers)

    def close(self) -> None:
        self._record(("session", "close", (), {}))


def fake_qi_module(
    record: Callable[[Call], None],
    *,
    before: Mapping[str, Callable[[], None]] | None = None,
    answers: Mapping[str, Callable[..., Any]] | None = None,
) -> types.ModuleType:
    """A ``qi`` module whose sessions record every call through ``record`` (see ``FakeService``)."""
    module = types.ModuleType("qi")
    before = before if before is not None else {}
    answers = answers if answers is not None else {}
    module.Session = lambda: FakeSession(record, before, answers)  # type: ignore[attr-defined]
    return module

"""``monorobot robot park``: lower a holding arm slowly to its rest pose, for any arm whose type has a Lower.

A driver that takes ``connect_mode`` (the SO-101 family) folds the arm at ``disconnect()``; a driver whose class sets
``LOWER`` lowers it with its own ``lower_to_rest()``. With ``--json`` it prints one ``{"event": ...}`` per line, one
of ``EVENTS``; an error carries ``code`` (one of ``ERROR_CODES``) and ``message``, and ``lower_words`` only when the
driver gave its own sentence. Closing stdin, Ctrl+C or SIGTERM stops the arm where it is, holding.
"""

from __future__ import annotations

import contextlib
import inspect
import logging
import os
import signal
import threading
from collections.abc import Callable, Iterator, Mapping
from typing import IO, Any

from monorobot import switches

logger = logging.getLogger(__name__)

#: Exit code once a stop has left the arm holding where it stopped, or came before the arm was taken over.
EXIT_STOPPED = 70
EVENTS: tuple[str, ...] = ("connected", "lowering", "released", "lowered", "stopped", "error")
ERROR_CODES: tuple[str, ...] = (
    "sim_only", "bad_request", "port_busy", "port_denied", "port_gone", "connect_failed", "motors_unreachable",
    "holding", "failed", "partly_released",
)
FIXED_SETTINGS: tuple[str, ...] = ("connect_mode", "on_exit", "robot_id", "port", "rest_pose_deg")
# After a stop, how long the fold and the disconnect get to end before the process exits anyway.
STOP_GRACE_S = 5.0

Emit = Callable[[dict[str, Any]], None]


class ParkError(Exception):
    """Parking can't go on: ``code`` is one of ``ERROR_CODES``."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


HOLDING_WORDS = "the arm could not fold to rest, so it holds where it is with torque on; the log says why"

# The single arm each arm of a two-arm set is parked as; serve lowers a set the same way (serve.robots.SET_ARM_TYPES).
ONE_ARM_AT_A_TIME: dict[str, str] = {"hf_so101_bimanual": "hf_so101_follower"}
SET_WORDS = ("{robot_type} is a two-arm set, lowered one arm at a time: park each arm as {arm_type} with its own port "
             "and calibration id, or lower the set from the app")


def _adapter_class(robot_type: str) -> tuple[type, bool]:
    """The driver class, and whether it lowers the arm itself (``LOWER`` set) instead of folding at disconnect."""
    from monorobot.hal.registry import get_adapter_class

    arm_type = ONE_ARM_AT_A_TIME.get(robot_type)
    if arm_type is not None:
        raise ParkError("bad_request", SET_WORDS.format(robot_type=robot_type, arm_type=arm_type))
    try:
        cls = get_adapter_class(robot_type)
    except ValueError:
        raise ParkError("bad_request", f"unknown robot type {robot_type}") from None
    except ImportError as exc:
        raise ParkError("failed", f"the driver for {robot_type} can't be loaded here ({exc})") from None
    if "connect_mode" in inspect.signature(cls).parameters:
        return cls, False
    if _lowers_itself(cls):
        return cls, True
    raise ParkError(
        "bad_request", f"{robot_type} can't be parked: its driver can't take over a holding arm",
    )


def _lowers_itself(cls: type) -> bool:
    from monorobot.robot_types._schema import LOWER_KINDS

    return (getattr(cls, "LOWER", None) in LOWER_KINDS and getattr(cls, "HOLD_NEEDS_THE_PROCESS", False) is False
            and callable(getattr(cls, "lower_to_rest", None)))


def _settings(
    cls: type, robot_type: str, port: str | None, robot_id: str,
    rest_pose_deg: list[float] | None, extra: Mapping[str, Any], *, lowers_itself: bool = False,
) -> dict[str, Any]:
    fixed = sorted(set(extra) & set(FIXED_SETTINGS))
    if fixed:
        raise ParkError("bad_request", f"park sets {', '.join(fixed)} itself; give the robot id, port and rest pose "
                                       "with their own options")
    if lowers_itself and rest_pose_deg is not None:
        raise ParkError("bad_request", f"{robot_type} can't take --rest-pose: this arm's rest pose is its driver's")
    parameters = inspect.signature(cls).parameters
    settings: dict[str, Any] = {} if lowers_itself else {
        "robot_id": robot_id, "connect_mode": "attach", "on_exit": "rest",
    }
    if port is not None:
        settings["port"] = port
    elif "port" in parameters and parameters["port"].default is inspect.Parameter.empty:
        raise ParkError("bad_request", f"{robot_type} needs its serial port: pass --port")
    if rest_pose_deg is not None:
        settings["rest_pose_deg"] = list(rest_pose_deg)
    settings.update(extra)
    return settings


def _check_port(port: str, robot_type: str | None = None) -> None:
    """Open ``port`` with DTR and RTS low and close it, to name a busy port. An SO-101 is probed read-only instead."""
    from monorobot.detect import so101
    from monorobot.detect.access import access_fix, fix_words
    from monorobot.detect.serial_open import PortBusy, PortDenied, PortError, PortGone, open_quiet

    found = None
    try:
        if robot_type is not None and so101.has_probe(robot_type):
            found = so101.probe(port)
        else:
            open_quiet(port).close()
    except PortGone as exc:
        raise ParkError("port_gone", str(exc)) from None
    except PortDenied as exc:
        raise ParkError("port_denied", f"{exc} {fix_words(access_fix(port))}") from None
    except PortBusy as exc:
        raise ParkError("port_busy", f"{exc} Quit it, then try again.") from None
    except PortError as exc:
        raise ParkError("port_busy", f"{port} can't be opened: {exc}") from None
    if found is not None and found.ok is False and found.reason in ("no_answer", "incomplete"):
        silent = ", ".join(str(m) for m in found.missing) or "1 to 6"
        raise ParkError("motors_unreachable", f"motors {silent} on {port} don't answer: check the arm's power supply "
                                              "and its cable")


def _check_port_held(port: str) -> None:
    """Name a port another program holds, without opening it: opening some boards' ports resets them."""
    from monorobot.detect import serial_open

    busy = serial_open.held_by_another(port)
    if busy is not None:
        raise ParkError("port_busy", f"{busy} Quit it, then try again.")


class _Stopper:
    """Stops the arm once: ``emergency_stop()``, then the process ends in ``grace_s`` at the latest.

    ``stop`` is for a thread that is not inside the driver; ``interrupt`` is for a signal handler.
    """

    def __init__(self, exit_now: Callable[[int], None] | None, grace_s: float) -> None:
        self.adapter: Any | None = None
        self.stopped = threading.Event()
        self._exit_now = exit_now
        self._grace_s = grace_s
        self._lock = threading.Lock()
        # True once a Ctrl+C has started its stop's thread, which may not have begun the stop yet.
        self._coming = False
        self._sent = threading.Event()

    def stop(self, reason: str) -> None:
        with self._lock:
            if self.stopped.is_set():
                return
            self.stopped.set()
        try:
            if self._exit_now is not None:
                # Armed first: a fold that won't end must not keep the process, holding, past its grace.
                timer = threading.Timer(self._grace_s, self._exit_now, (EXIT_STOPPED,))
                timer.daemon = True
                timer.start()
            logger.warning("park: %s, so the arm stops where it is and holds", reason)
            self.stop_adapter()
        finally:
            self._sent.set()

    def interrupt(self, reason: str = "interrupted") -> None:
        """Start the stop on a thread of its own and return at once.

        The handler runs on the main thread, which may be inside the driver holding a lock its stop needs, or in the
        middle of a bus packet the stop's packets would collide with, so it calls nothing of the driver's.
        """
        threading.Thread(target=self.stop, args=(reason,), daemon=True, name="park-interrupt").start()
        self._coming = True

    def settle(self) -> bool:
        """Whether a stop has come; once one has, returns only after its ``emergency_stop()`` has (``grace_s`` at
        the latest). Call it between two calls of the driver, never from inside one."""
        if not (self._coming or self.stopped.is_set()):
            return False
        if not self._sent.wait(self._grace_s):
            logger.error("park: the stop's emergency_stop() has not returned after %g s", self._grace_s)
        return True

    def stop_adapter(self) -> None:
        """``emergency_stop()`` the adapter if a stop has come; called again once it has connected."""
        if self.adapter is not None and self.stopped.is_set():
            try:
                self.adapter.emergency_stop()
            except Exception:  # noqa: BLE001 - the timer still ends the process
                logger.exception("park: emergency_stop() raised")


def _watch_stdin(stream: IO[Any], on_closed: Callable[[str], None]) -> None:
    def watch() -> None:
        try:
            fd = stream.fileno()
            while os.read(fd, 4096):
                pass
            reason = "stdin closed"
        except (AttributeError, OSError, ValueError):
            try:
                while stream.read(4096):
                    pass
                reason = "stdin closed"
            except (OSError, ValueError) as exc:
                reason = f"stdin can't be read ({exc})"
        on_closed(reason)

    threading.Thread(target=watch, daemon=True, name="park-stdin").start()


def park(
    robot_type: str,
    *,
    robot_id: str,
    port: str | None = None,
    rest_pose_deg: list[float] | None = None,
    kwargs: Mapping[str, Any] | None = None,
    emit: Emit,
    stdin: IO[Any] | None = None,
    exit_now: Callable[[int], None] | None = os._exit,
) -> int:
    """Park one arm: lower it to rest, then release it or leave its controller holding it. Returns the exit code.

    ``stdin`` (default ``sys.stdin``) closing stops the arm; so do SIGINT and SIGTERM on the main thread. Only the
    first stop is sent. ``exit_now(EXIT_STOPPED)`` ends the process if a stopped fold has not ended ``STOP_GRACE_S``
    later.
    """
    import sys

    stopper = _Stopper(exit_now, STOP_GRACE_S)
    try:
        cls, lowers_itself = _adapter_class(robot_type)
        if switches.sim_only() and not getattr(cls, "SIMULATED", False):
            raise ParkError("sim_only", f"{switches.SIM_ONLY_ENV}=1 is set, so only simulated arms are parked")
        settings = _settings(cls, robot_type, port, robot_id, rest_pose_deg, kwargs or {},
                             lowers_itself=lowers_itself)
        if port is not None and not getattr(cls, "SIMULATED", False):
            if lowers_itself:
                _check_port_held(port)
            else:
                _check_port(port, robot_type)
        from monorobot.hal.registry import load_adapter

        try:
            adapter = load_adapter(robot_type, isolate=False, **settings)
        except (TypeError, ValueError) as exc:
            raise ParkError("bad_request", str(exc)) from None
    except ParkError as exc:
        emit({"event": "error", "code": exc.code, "message": exc.message})
        return 1

    stopper.adapter = adapter
    _watch_stdin(stdin if stdin is not None else sys.stdin, stopper.stop)
    previous = _on_signals(stopper.interrupt, STOP_SIGNALS)
    try:
        if lowers_itself:
            return _connect_and_lower(adapter, cls, robot_type, robot_id, stopper, emit)
        return _take_over_and_fold(adapter, robot_type, robot_id, stopper, emit)
    finally:
        _put_back(previous)


def _driver_words(adapter: Any) -> str | None:
    words = getattr(adapter, "lower_words", None)
    return words.strip() if isinstance(words, str) and words.strip() else None


def _not_lowered(code: str, adapter: Any, fallback: str) -> dict[str, Any]:
    """The error event of an arm left as it was: the driver's ``lower_words`` as the message, else ``fallback``."""
    words = _driver_words(adapter)
    if words is None:
        return {"event": "error", "code": code, "message": fallback}
    return {"event": "error", "code": code, "message": words, "lower_words": words}


def _connect(adapter: Any, robot_type: str, robot_id: str, stopper: _Stopper, emit: Emit) -> int | None:
    """``connect()``: None once connected, else the exit code, with why emitted.

    A failed connect after a stop is reported as that stop, unless the driver found motors silent: such an arm may
    not hold, and ``stopped`` would not say so.
    """
    try:
        connected = adapter.connect()
    except Exception as exc:  # noqa: BLE001 - whatever happened, serve hears why
        logger.exception("park: connect() raised")
        if stopper.settle():
            return _stopped_before_the_take_over(emit)
        emit({"event": "error", "code": "connect_failed", "message": f"{type(exc).__name__}: {exc}"})
        return 1
    if connected:
        return None
    stopped = stopper.settle()
    if getattr(adapter, "motors_unreachable", False) is True:
        emit(_not_lowered("motors_unreachable", adapter, f"the motors of {robot_type} {robot_id} don't answer: check "
                                                         "the arm's power supply and its cable"))
        return 1
    if stopped:
        return _stopped_before_the_take_over(emit)
    emit(_not_lowered("connect_failed", adapter, f"could not take over {robot_type} {robot_id}; the log says why"))
    return 1


def _stopped_before_the_take_over(emit: Emit) -> int:
    logger.warning("park: stopped while the driver was connecting, so the arm was not taken over")
    emit({"event": "stopped"})
    return EXIT_STOPPED


def _take_over_and_fold(adapter: Any, robot_type: str, robot_id: str, stopper: _Stopper, emit: Emit) -> int:
    failed = _connect(adapter, robot_type, robot_id, stopper, emit)
    if failed is not None:
        return failed
    _stop_again_once_connected(stopper)
    emit({"event": "connected"})
    if not stopper.settle():
        emit({"event": "lowering"})
    _fold_and_release(adapter)
    if stopper.settle():
        emit({"event": "stopped"})
        return EXIT_STOPPED
    if getattr(adapter, "exit_effect", None) == "rest":
        emit({"event": "released"})
        return 0
    emit({"event": "error", "code": "holding", "message": HOLDING_WORDS})
    return 1


def _connect_and_lower(adapter: Any, cls: type, robot_type: str, robot_id: str, stopper: _Stopper,
                       emit: Emit) -> int:
    """The driver lowers the arm itself: ``lower_to_rest()``, then ``disconnect()``, which moves nothing."""
    failed = _connect(adapter, robot_type, robot_id, stopper, emit)
    if failed is not None:
        return failed
    _stop_again_once_connected(stopper)
    emit({"event": "connected"})
    done = False
    failure: Exception | None = None
    if not stopper.settle():
        emit({"event": "lowering", "most_s": float(cls.LOWER_MOST_S)})
    # Asked again: the emit may block on serve's pipe, and serve may answer it with a Stop.
    if not stopper.settle():
        try:
            done = adapter.lower_to_rest() is True
        except Exception as exc:  # noqa: BLE001 - the arm is stopped where it is, and serve hears why
            logger.exception("park: lower_to_rest() raised")
            failure = exc
            try:
                adapter.emergency_stop()
            except Exception:  # noqa: BLE001 - the disconnect below still runs
                logger.exception("park: emergency_stop() raised")
    # A stop that came during the lower runs on its own thread: disconnect() waits for it to end.
    stopper.settle()
    try:
        adapter.disconnect()
    except Exception:  # noqa: BLE001 - lower_to_rest() closed the connection already
        logger.exception("park: disconnect() raised")
    stopped = stopper.settle()
    if done:
        if stopped:
            logger.warning("park: the stop came once the arm was at its rest pose, so it stays as its lower left it")
        emit({"event": "released" if cls.LOWER == "release" else "lowered"})
        return 0
    if stopped:
        event: dict[str, Any] = {"event": "stopped"}
        if getattr(adapter, "lower_engaged", None) is False:
            event["engaged"] = False        # stopped before its motors came on: it lies as it was found
        emit(event)
        return EXIT_STOPPED
    if failure is not None:
        emit({"event": "error", "code": "failed", "message": f"{type(failure).__name__}: {failure}"})
        return 1
    words = _driver_words(adapter)
    if getattr(adapter, "partly_released", False) is True:
        emit({"event": "error", "code": "partly_released",
              "message": words or "some of its motors may still be on after the release"})
    elif getattr(adapter, "motors_unreachable", False) is True:
        emit({"event": "error", "code": "motors_unreachable",
              "message": words or f"the motors of {robot_type} {robot_id} don't answer: check the arm's power "
                                  "supply and its cable"})
    else:
        event = _not_lowered("holding", adapter, HOLDING_WORDS)
        if getattr(adapter, "lower_engaged", None) is False:
            event["engaged"] = False
        emit(event)
    return 1


def _fold_and_release(adapter: Any) -> None:
    """With ``on_exit="rest"``, ``disconnect()`` folds the arm and turns its torque off; after a stop it holds."""
    adapter.disconnect()


def _stop_again_once_connected(stopper: _Stopper) -> None:
    """Resend a stop that came while the driver was still connecting, now that it is connected."""
    if stopper.settle():
        stopper.stop_adapter()


STOP_SIGNALS: dict[int, str] = {signal.SIGINT: "interrupted", signal.SIGTERM: "terminated"}


def _on_signals(handler: Callable[[str], None], signals: Mapping[int, str]) -> dict[int, Any]:
    """Make each of ``signals`` call ``handler`` with its reason; returns the handlers they had.

    Python sets no handler off the main thread. ``handler`` interrupts the main thread anywhere, so it must call
    nothing of the driver's."""
    if threading.current_thread() is not threading.main_thread():
        return {}
    previous = {}
    for number, reason in signals.items():
        previous[number] = signal.signal(number, lambda _signum, _frame, reason=reason: handler(reason))
    return previous


def _put_back(previous: Mapping[int, Any]) -> None:
    for number, handler in previous.items():
        if handler is not None:
            signal.signal(number, handler)


@contextlib.contextmanager
def ctrl_c_stops(adapter: Any) -> Iterator[Callable[[], bool]]:
    """While inside, on the main thread: Ctrl+C stops ``adapter`` where it is from a thread of its own, as in
    ``park``, instead of raising KeyboardInterrupt in the middle of the driver's call.

    Yields ``stopped()``: whether a Ctrl+C came, returning only after that stop's ``emergency_stop()`` has. Off the
    main thread Ctrl+C is left as it is."""
    stopper = _Stopper(None, STOP_GRACE_S)
    stopper.adapter = adapter
    previous = _on_signals(stopper.interrupt, {signal.SIGINT: "interrupted"})
    try:
        yield stopper.settle
    finally:
        _put_back(previous)


__all__ = ["ERROR_CODES", "EVENTS", "EXIT_STOPPED", "FIXED_SETTINGS", "ONE_ARM_AT_A_TIME", "STOP_SIGNALS",
           "ParkError", "ctrl_c_stops", "park"]

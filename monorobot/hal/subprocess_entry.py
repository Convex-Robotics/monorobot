"""Adapter subprocess entry point, spawned by ``AdapterSupervisor`` for ``load_adapter(..., isolate=True)``.

Connects the adapter, serves RPC on a ROUTER socket and telemetry on a PUB socket, then prints
``HALSERVER_READY <cmd_endpoint> <tel_endpoint>``. It stops the robot and exits when the app that started it is gone.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import logging
import os
import queue
import signal
import socket
import sys
import threading
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

import zmq

from monorobot.hal.base import RobotBase
from monorobot.hal.hold import (
    HOLD_WORDS,
    HoldRecord,
    hold_log_path,
    mark_hold_ended,
    remove_hold_record,
    write_hold_record,
)
from monorobot.hal.rpc_protocol import (
    AFTER_LATCH_METHODS,
    HOLD_LOWER_METHOD,
    HOLD_METHODS,
    IMMEDIATE_METHODS,
    KEEPALIVE_METHOD,
    LATCHED_ERROR,
    STOP_AND_LATCH_METHOD,
    Request,
    Response,
    decode_request,
    decode_response,
    encode_response,
    encode_telemetry,
)
from monorobot.hal.safety import SafetyMonitor, SafetyViolation
from monorobot.hal.supervisor import (
    choose_transport,
    deserialize_adapter_kwargs,
)
from monorobot.proc import unblock_signals

logger = logging.getLogger(__name__)

#: Exit code once the watchdog has seen the app go away (driver and device processes alike).
EXIT_APP_GONE = 6

# Once the app is gone: how long a running call gets to return after emergency_stop(), on top of the disconnect's.
_CALL_RETURN_GRACE_S = 5.0

HOLDING_REFUSAL = "holding after a Stop: lower it or release it first"
# A release during a lower is refused: it must not wait its turn and run later.
LOWERING_REFUSAL = "it is lowering the arm: stop the lower first"
# The identity of a request the driver queues for itself; a ROUTER never gives a peer an empty one.
_INTERNAL = b""

# RpcServer._phase, changed only under RpcServer._hold_lock. Only a robot whose hold needs the process ever hands
# over (the app is gone and the disconnect that says whether it holds runs) or holds.
SERVING = "serving"
HANDING_OVER = "handing_over"
HOLDING = "holding"
ENDING = "ending"
# Why serving ends (RpcServer._end_serving). The app being gone never ends a hand-over or a hold.
_APP_GONE = "app_gone"
_NO_HOLD = "no_hold"
_HOLD_ENDED = "hold_ended"
_SOCKETS_GONE = "sockets_gone"


class _Queued(NamedTuple):
    identity: bytes
    request: Request
    # A request whose count differs from _stops_received when it runs is refused unless _runs_after_stop() allows it.
    stops_seen_on_arrival: int | None


def exit_deadline_s(cls: type) -> float:
    """How long the driver of ``cls`` may run once its app is gone: its disconnect's bound plus the grace above.

    The bound is ``STOPPED_DISCONNECT_TIMEOUT_S`` (a disconnect after ``emergency_stop()``) when the adapter has one,
    else ``DISCONNECT_TIMEOUT_S``.
    """
    bound = getattr(cls, "STOPPED_DISCONNECT_TIMEOUT_S", None)
    if bound is None:
        bound = getattr(cls, "DISCONNECT_TIMEOUT_S", 2.0)
    return float(bound) + _CALL_RETURN_GRACE_S

_FORBIDDEN_METHODS: frozenset[str] = frozenset({
    "__init__", "__del__", "__enter__", "__exit__",
    # Devices of an isolated adapter run in their own subprocesses, attached by AdapterProxy.
    "attach_device", "attach_devices", "detach_device",
    # Only a holding driver runs these, through hold_lower and hold_release: an app can never release an arm.
    "lower_to_rest", "release",
})

def _runs_after_stop(method: str) -> bool:
    """True for calls that still run after waiting their turn behind an ``emergency_stop``: none moves the robot."""
    return method in ("_ping", "disconnect") or method.startswith(("get_", "is_"))

def _runs_after_latch(method: str) -> bool:
    """True for calls a latched process still runs: those of ``_runs_after_stop``, the stops themselves, and
    ``AFTER_LATCH_METHODS``, which stop or show something and never move a joint."""
    return _runs_after_stop(method) or method in IMMEDIATE_METHODS or method in AFTER_LATCH_METHODS

def _bind(sock: zmq.Socket, name: str, slot: str, port: int | None) -> str:
    """Bind ``sock`` and return the actual endpoint, which differs for an ephemeral TCP bind."""
    endpoint = choose_transport(name, slot, port)
    sock.bind(endpoint)
    actual = sock.getsockopt(zmq.LAST_ENDPOINT)
    if isinstance(actual, bytes):
        actual = actual.decode()
    return actual or endpoint

class RpcServer:
    """ROUTER + PUB pair for one isolated adapter.

    The main thread alone uses the ROUTER socket (ZMQ sockets are not thread-safe). One worker runs requests in
    arrival order; another runs ``IMMEDIATE_METHODS`` at once, so a stop reaches the robot during a long call, and a
    call still waiting its turn then is refused. ``heartbeat_timeout_s`` (0: never) ends serving when nothing
    arrives from the app for that long; ``exit_deadline_s`` ends the process that long after the app is gone.
    """

    def __init__(
        self,
        *,
        adapter: RobotBase,
        robot_name: str,
        cmd_port: int | None,
        tel_port: int | None,
        tel_hz: float,
        heartbeat_timeout_s: float = 0.0,
        exit_deadline_s: float | None = None,
        signal_fd: int | None = None,
    ) -> None:
        self.adapter = adapter
        self._signal_fd = signal_fd
        self.robot_name = robot_name
        self.tel_hz = float(tel_hz)
        self._start_ts = time.monotonic()
        self._safety = SafetyMonitor.for_adapter(adapter)

        self.heartbeat_timeout_s = float(heartbeat_timeout_s)
        self._exit_deadline_s = exit_deadline_s
        self._last_heard = time.monotonic()
        self.app_gone: str | None = None
        self._app_gone_lock = threading.Lock()

        self.ctx: zmq.Context = zmq.Context.instance()

        self.cmd_socket = self.ctx.socket(zmq.ROUTER)
        self.cmd_socket.setsockopt(zmq.LINGER, 0)
        self.cmd_endpoint = _bind(self.cmd_socket, robot_name, "cmd", cmd_port)

        self.tel_socket = self.ctx.socket(zmq.PUB)
        self.tel_socket.setsockopt(zmq.LINGER, 0)
        # Small send queue (about 0.5 s at 60 Hz): a slow subscriber loses frames instead of backing up the publisher.
        self.tel_socket.setsockopt(zmq.SNDHWM, 30)
        self.tel_endpoint = _bind(self.tel_socket, robot_name, "tel", tel_port)

        # Workers post (identity, reply) here and wake the main thread, which alone sends on the ROUTER socket.
        self._replies: queue.SimpleQueue[tuple[bytes, bytes]] = queue.SimpleQueue()
        wake_endpoint = f"inproc://rpcserver-wake-{id(self)}"
        self._wake_recv = self.ctx.socket(zmq.PAIR)
        self._wake_recv.setsockopt(zmq.LINGER, 0)
        self._wake_recv.bind(wake_endpoint)
        self._wake_send = self.ctx.socket(zmq.PAIR)
        self._wake_send.setsockopt(zmq.LINGER, 0)
        self._wake_send.connect(wake_endpoint)
        self._wake_lock = threading.Lock()  # both workers send on _wake_send

        self._ordered_requests: queue.SimpleQueue[_Queued | None] = queue.SimpleQueue()
        self._immediate_requests: queue.SimpleQueue[_Queued | None] = queue.SimpleQueue()
        self._stops_received = 0
        self._stops_lock = threading.Lock()
        # Set once a stop_and_latch arrives, never cleared: later calls are refused (_runs_after_latch).
        self.latched = False

        self._running = False
        self._shutdown_asked = False
        self._tel_thread: threading.Thread | None = None
        self._workers: list[threading.Thread] = []
        self._worker_exit: BaseException | None = None

        self._needs_the_process = getattr(type(adapter), "HOLD_NEEDS_THE_PROCESS", False) is True
        # Orders a hold against the end of serving: a hand-over or a hold ends only by Lower, Release or a signal.
        self._hold_lock = threading.Lock()
        self._phase = SERVING
        # True once the disconnect said "hold": the motors are on, whatever ends this process next must release.
        self.holding = False
        self.hold_over = False
        self._end_after_reply = False
        self._lowering = False
        self._hold_record: HoldRecord | None = None
        self._exit_timer: threading.Timer | None = None
        self._internal_replies: queue.SimpleQueue[bytes] = queue.SimpleQueue()

    def run(self) -> None:
        """Print the ready line and serve until :meth:`shutdown`. An earlier shutdown holds: nothing is served."""
        with self._hold_lock:
            self._running = not self._shutdown_asked and self._phase != ENDING
            if self.app_gone is not None and self._phase == SERVING:
                self._phase = ENDING
                self._running = False
        self._last_heard = time.monotonic()

        # Raw stdout, not logging: the supervisor matches this exact line.
        if not _write_line(sys.stdout, f"HALSERVER_READY {self.cmd_endpoint} {self.tel_endpoint}"):
            self.stop_because_app_is_gone("the app stopped reading this driver's output")

        self._tel_thread = threading.Thread(
            target=self._tel_loop,
            daemon=True,
            name=f"rpcserver-tel-{self.robot_name}",
        )
        self._tel_thread.start()

        self._workers = [
            threading.Thread(
                target=self._worker_loop, args=(requests,), daemon=True,
                name=f"rpcserver-{kind}-{self.robot_name}",
            )
            for kind, requests in (
                ("calls", self._ordered_requests), ("stop", self._immediate_requests),
            )
        ]
        for worker in self._workers:
            worker.start()

        try:
            self._cmd_loop()
        finally:
            if self.holding and not self.hold_over:
                # Ends a lower in progress, so the workers can be joined; the arm holds where it stopped.
                self._stop_robot()
            self._stop_workers()
            if self.app_gone is not None and not self.holding:
                # A call running when the app went away may have sent its command after the first stop: stop
                # again, so a stop is the last command before disconnect().
                self._stop_robot()
            self._teardown_sockets()
        if self._worker_exit is not None:
            # Raised on the main thread, so a sys.exit(n) in an adapter method still exits with n.
            raise self._worker_exit

    def shutdown(self) -> None:
        """End both loops at their next iteration, or never start them (before :meth:`run`)."""
        self._shutdown_asked = True
        self._running = False

    def stop_because_app_is_gone(self, reason: str) -> None:
        """Stop the robot at once and end serving: the app that drives it is gone.

        Safe from any thread; only the first call acts. ``emergency_stop()`` runs here, beside any call in progress.
        A robot whose hold needs this process hands over instead (``_hand_over_or_end``).
        """
        with self._hold_lock:
            if self._phase != SERVING or self.holding:
                return
            with self._app_gone_lock:
                if self.app_gone is not None:
                    return
                self.app_gone = reason
            if self._needs_the_process:
                # Claimed with app_gone, in one step: from here only the hand-over's answer ends serving.
                self._phase = HANDING_OVER
        with self._stops_lock:
            self._stops_received += 1
        if self._needs_the_process:
            self._hand_over_or_end(reason)
            return
        self._end_serving(_APP_GONE)
        if self._exit_deadline_s is not None:
            # Armed first: anything below may block, a write to a frozen app's full pipe included.
            _exit_after(self._exit_deadline_s, f"monorobot driver for {self.robot_name}")
        self._stop_robot()
        _report(
            f"monorobot driver for {self.robot_name}: {reason}, so the robot was stopped "
            "and this driver is exiting."
        )

    def _hand_over_or_end(self, reason: str) -> None:
        """The app is gone: stop the robot, then disconnect it on the request worker, after any call in progress.

        A disconnect that says ``"hold"`` cancels the exit and keeps serving, holding; anything else ends serving.
        """
        if self._exit_deadline_s is not None:
            self._exit_timer = _exit_after(self._exit_deadline_s, f"monorobot driver for {self.robot_name}")
        self._stop_robot()
        effect = self._disconnect_on_worker()
        if effect == "hold":
            if self._exit_timer is not None:
                self._exit_timer.cancel()
            self._enter_hold("the app that started this driver ended")
            return
        if not self._end_serving(_NO_HOLD):
            return
        _report(
            f"monorobot driver for {self.robot_name}: {reason}, so the robot was stopped "
            "and this driver is exiting."
        )

    def _disconnect_on_worker(self) -> str | None:
        """Run ``disconnect`` on the request worker and return its answer; None when it is not done in time.

        The wait outlasts the exit timer, so a hand-over that never answers ends with the process and its motors.
        """
        if not self._workers or not self._running:
            return None
        request = Request(id=-1, method="disconnect", args=[], kwargs={})
        self._ordered_requests.put(_Queued(_INTERNAL, request, None))
        deadline = self._exit_deadline_s if self._exit_deadline_s is not None else exit_deadline_s(type(self.adapter))
        try:
            reply = self._internal_replies.get(timeout=deadline + 1.0)
        except queue.Empty:
            return None
        response = decode_response(reply)
        return response.result if response.ok and isinstance(response.result, str) else None

    def _enter_hold(self, reason: str) -> None:
        """Hold, detached from the app: from now on only reads, stops and the two hold calls are answered.

        When serving already ends, ``holding`` still says the motors are on, so ``main()`` releases them.
        """
        with self._hold_lock:
            if self.holding:
                return
            self.holding = True
            ending = self._phase == ENDING or self._shutdown_asked
            if not ending:
                self._phase = HOLDING
        self.heartbeat_timeout_s = 0.0
        if ending:
            logger.warning("%s: held as this driver was asked to end, so it does not stay", self.robot_name)
            return
        pid = os.getpid()
        try:
            _move_output(hold_log_path(pid))
        except OSError as exc:
            logger.warning("could not move this driver's output to its hold log: %s", exc)
        record = HoldRecord(
            pid=pid, robot=self.robot_name, cmd=self.cmd_endpoint, tel=self.tel_endpoint,
            run_id=_run_id_from_env(), since_ms=int(time.time() * 1000),
        )
        self._hold_record = record
        try:
            write_hold_record(record)
        except OSError as exc:
            logger.error("could not write the hold record of %s: %s", self.robot_name, exc)
        logger.info("%s: %s", self.robot_name, reason)
        logger.warning(HOLD_WORDS["driver"].format(slug=self.robot_name))

    def _hold_call(self, method: str) -> Any:
        if not self.holding:
            raise PermissionError(f"{method} runs only in a driver that holds an arm after its app ended")
        if method == HOLD_LOWER_METHOD:
            try:
                done = self.adapter.lower_to_rest() is True  # type: ignore[attr-defined]
            except Exception:  # noqa: BLE001
                logger.exception("%s: lower_to_rest() raised; the arm holds where it is", self.robot_name)
                done = False
            if done:
                logger.info("%s: at rest, motors off", self.robot_name)
                self._end_hold("lowered")
            else:
                logger.warning("%s: not lowered, so it holds where it is", self.robot_name)
            return done
        try:
            self.adapter.release()  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            logger.exception("%s: release() raised", self.robot_name)
        logger.warning("%s: released, motors off", self.robot_name)
        self._end_hold("released")
        return None

    def _end_hold(self, how: str) -> None:
        """The hold ended on purpose: the record stays, marked ``how``, so serve does not read a dropped arm."""
        if self._hold_record is not None:
            mark_hold_ended(self._hold_record, how)
        else:
            remove_hold_record(os.getpid())
        self.hold_over = True

    def release_if_still_holding(self) -> bool:
        """Turn the motors off when this process ends while it still holds (a signal); True when it did."""
        if not self.holding or self.hold_over:
            return False
        self.hold_over = True
        try:
            self.adapter.release()  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            logger.exception("%s: release() raised", self.robot_name)
        logger.warning(HOLD_WORDS["signal_release"].format(slug=self.robot_name))
        remove_hold_record(os.getpid())
        return True

    def _end_serving(self, why: str) -> bool:
        """End serving at the loop's next turn, unless ``why`` may not end the current phase; True when it ends.

        A signal ends anything through ``shutdown``, which takes no lock: it runs in a signal handler.
        """
        allowed = {_APP_GONE: (SERVING,), _NO_HOLD: (HANDING_OVER,), _HOLD_ENDED: (HOLDING,)}.get(why)
        with self._hold_lock:
            if allowed is not None and self._phase not in allowed:
                return False
            self._phase = ENDING
            self._running = False
        return True

    def _stop_robot(self) -> None:
        try:
            self.adapter.emergency_stop()
        except Exception:  # noqa: BLE001
            logger.exception("subprocess_entry: emergency_stop() raised")

    def _stop_workers(self) -> None:
        """Stop the workers once their current call returns; requests not started yet are dropped.

        The adapter is disconnected only after this, so a call in progress never runs alongside ``disconnect()``.
        """
        self._running = False
        self._ordered_requests.put(None)
        self._immediate_requests.put(None)
        for worker in self._workers:
            worker.join()

    def _teardown_sockets(self) -> None:
        for sock in (self.cmd_socket, self.tel_socket, self._wake_recv):
            try:
                sock.close(linger=0)
            except Exception:  # noqa: BLE001
                pass
        with self._wake_lock:
            try:
                self._wake_send.close(linger=0)
            except Exception:  # noqa: BLE001
                pass
        try:
            self.ctx.term()
        except Exception:  # noqa: BLE001
            pass

    def _cmd_loop(self) -> None:
        """A DEALER sends ``[payload]`` with no empty delimiter frame; ROUTER receives ``[identity, payload]``."""
        poller = zmq.Poller()
        poller.register(self.cmd_socket, zmq.POLLIN)
        poller.register(self._wake_recv, zmq.POLLIN)
        if self._signal_fd is not None:
            poller.register(self._signal_fd, zmq.POLLIN)
        while self._running:
            try:
                ready = dict(poller.poll(200))
            except zmq.error.ContextTerminated:
                self._end_serving(_SOCKETS_GONE)
                break

            if self._signal_fd is not None and self._signal_fd in ready:
                _drain(self._signal_fd)
            if self._wake_recv in ready:
                self._drain_wakeups()
            if not self._send_replies():
                self._end_serving(_SOCKETS_GONE)
                break
            if self._end_after_reply:
                self._end_serving(_HOLD_ENDED)
                continue
            if self.cmd_socket not in ready:
                if self._app_silent_too_long():
                    # A hand-over already begun by the stdin watcher is left to finish.
                    self.stop_because_app_is_gone(
                        f"no message from the app for {self.heartbeat_timeout_s:g} s"
                    )
                continue

            try:
                frames = self.cmd_socket.recv_multipart(zmq.NOBLOCK)
            except zmq.error.Again:
                continue
            except zmq.error.ContextTerminated:
                self._end_serving(_SOCKETS_GONE)
                break
            self._last_heard = time.monotonic()

            if len(frames) < 2:
                logger.warning(
                    "RpcServer: malformed multipart (frames=%d), dropping",
                    len(frames),
                )
                continue

            identity = frames[0]
            payload = frames[-1]

            try:
                req = decode_request(payload)
            except Exception as exc:  # noqa: BLE001
                logger.exception("RpcServer: request decode failed")
                self._replies.put((identity, encode_response(
                    Response(
                        id=-1, ok=False,
                        result=None,
                        error=f"request decode failed: {exc}",
                        error_type=type(exc).__name__,
                    )
                )))
                if not self._send_replies():
                    self._end_serving(_SOCKETS_GONE)
                    break
                continue

            if req.method == KEEPALIVE_METHOD:
                continue
            if self.holding:
                answer = self._answer_while_holding(req)
                if answer is not None:
                    self._replies.put((identity, answer))
                    if not self._send_replies():
                        self._end_serving(_SOCKETS_GONE)
                        break
                    continue
                if req.method == HOLD_LOWER_METHOD:
                    self._lowering = True
            if req.method in IMMEDIATE_METHODS:
                if req.method == STOP_AND_LATCH_METHOD:
                    # Latched before any later request is read, so none of them runs.
                    self.latched = True
                with self._stops_lock:
                    self._stops_received += 1
                self._immediate_requests.put(_Queued(identity, req, None))
            else:
                self._ordered_requests.put(_Queued(identity, req, self._stops_received))

    def _answer_while_holding(self, req: Request) -> bytes | None:
        """The answer a holding driver gives at once, on this loop, or None to queue the request as usual.

        A ping queued behind a lower of up to ``HOLD_LOWER_MOST_S`` would make the driver look dead, so it is answered
        here. A second lower, or a release during a lower, is refused.
        """
        if req.method == "_ping":
            return self._handle_request(req)
        if self._lowering and req.method in HOLD_METHODS:
            error = "already lowering" if req.method == HOLD_LOWER_METHOD else LOWERING_REFUSAL
            return encode_response(Response(id=req.id, ok=False, result=None, error=error,
                                            error_type="PermissionError"))
        return None

    def _app_silent_too_long(self) -> bool:
        return (
            self.heartbeat_timeout_s > 0
            and time.monotonic() - self._last_heard > self.heartbeat_timeout_s
        )

    def _drain_wakeups(self) -> None:
        while True:
            try:
                self._wake_recv.recv(zmq.NOBLOCK)
            except zmq.error.Again:
                return

    def _send_replies(self) -> bool:
        while True:
            try:
                identity, response_bytes = self._replies.get_nowait()
            except queue.Empty:
                return True
            try:
                self.cmd_socket.send_multipart([identity, response_bytes])
            except zmq.error.ContextTerminated:
                return False
            except Exception as send_exc:  # noqa: BLE001
                logger.exception("RpcServer: send failed: %s", send_exc)

    def _worker_loop(self, requests: queue.SimpleQueue) -> None:
        while True:
            item = requests.get()
            if item is None or not self._running:
                return
            identity, req, stops = item
            if self.latched and not self.holding and not _runs_after_latch(req.method):
                reply = encode_response(Response(
                    id=req.id, ok=False, result=None, error=LATCHED_ERROR, error_type="RuntimeError",
                ))
            elif stops is not None and stops != self._stops_received and not _runs_after_stop(req.method):
                reply = encode_response(Response(
                    id=req.id, ok=False, result=None,
                    error="not run: emergency_stop() was called while this call waited its turn",
                    error_type="RuntimeError",
                ))
            else:
                try:
                    reply = self._handle_request(req)
                except BaseException as exc:
                    # Only something like sys.exit() in an adapter method gets here: stop serving, run() raises it.
                    if self._worker_exit is None:
                        self._worker_exit = exc
                    self.shutdown()
                    return
            if req.method == HOLD_LOWER_METHOD:
                self._lowering = False
            if identity == _INTERNAL:
                self._internal_replies.put(reply)
                continue
            self._replies.put((identity, reply))
            if self.hold_over:
                # Set after the answer is queued, so the main thread sends it before it stops serving.
                self._end_after_reply = True
            with self._wake_lock:
                try:
                    self._wake_send.send(b"", zmq.NOBLOCK)
                except zmq.ZMQError:
                    pass
            if self.hold_over:
                return

    def _handle_request(self, req: Request) -> bytes:
        req_id = req.id
        try:
            result = self._dispatch(req.method, req.args, req.kwargs)
            return encode_response(
                Response(id=req_id, ok=True, result=result)
            )
        except SafetyViolation as exc:
            return encode_response(
                Response(
                    id=req_id, ok=False, result=None,
                    error=str(exc), error_type=SafetyViolation.__name__,
                )
            )
        except Exception as exc:  # noqa: BLE001
            tb = traceback.format_exc(limit=8)
            logger.debug("RpcServer: dispatch error for %s: %s", req.method, exc)
            return encode_response(
                Response(
                    id=req_id, ok=False, result=None,
                    error=f"{exc}\n{tb}",
                    error_type=type(exc).__name__,
                )
            )

    def _dispatch(self, method: str, args: list, kwargs: dict) -> Any:
        """Call ``adapter.<method>`` once its safety check passes; ``disconnect`` answers its ``exit_effect``."""
        if method == "_ping":
            answer: dict[str, Any] = {
                "uptime_s": time.monotonic() - self._start_ts,
                "robot": self.robot_name,
            }
            if self.holding:
                answer.update(holding=True, pid=os.getpid())
            return answer
        if method in HOLD_METHODS:
            return self._hold_call(method)
        if method == STOP_AND_LATCH_METHOD:
            self.latched = True
            # The adapter's own latch when it has one (the SO-101 followers, Pepper), so a call already past the
            # latch check still sends nothing. Else a plain emergency_stop().
            latch = getattr(self.adapter, "_stop_and_latch", None)
            if callable(latch):
                latch()
            else:
                self.adapter.emergency_stop()
            logger.warning(
                "%s: stopped by the user. Motion calls are refused until this driver starts again.",
                self.robot_name,
            )
            return None
        if method == "disconnect":
            if self.holding:
                return "hold"
            self.adapter.disconnect(*args, **kwargs)
            effect = getattr(self.adapter, "exit_effect", None)
            if self._needs_the_process and effect == "hold":
                # Before the answer goes out, so the app's stdin closing after it is already ignored.
                self._enter_hold("the app ended after a Stop")
            return effect if isinstance(effect, str) else None
        if self.holding and method != "emergency_stop" and not method.startswith(("get_", "is_")):
            raise PermissionError(HOLDING_REFUSAL)
        if method in _FORBIDDEN_METHODS:
            raise PermissionError(
                f"Method {method!r} is not callable over RPC in isolated mode"
            )
        if method.startswith("_"):
            raise PermissionError(
                f"Private method {method!r} is not callable over RPC"
            )
        if not hasattr(self.adapter, method):
            raise AttributeError(
                f"Adapter {type(self.adapter).__name__} has no method {method!r}"
            )
        fn = getattr(self.adapter, method)
        self._safety.validate_call(method, args, kwargs, fn)
        return fn(*args, **kwargs)

    def _tel_loop(self) -> None:
        interval = 1.0 / self.tel_hz
        next_tick = time.monotonic()
        while self._running:
            next_tick += interval
            try:
                frame = self.adapter.get_telemetry()
                if hasattr(frame, "model_dump"):
                    payload = encode_telemetry(frame.model_dump())
                elif isinstance(frame, dict):
                    payload = encode_telemetry(frame)
                else:
                    payload = encode_telemetry({"raw": frame})
                self.tel_socket.send(payload, flags=zmq.NOBLOCK)
            except zmq.error.Again:
                pass
            except Exception as exc:  # noqa: BLE001
                logger.debug("RpcServer: telemetry frame skipped: %s", exc)

            now = time.monotonic()
            sleep_for = next_tick - now
            if sleep_for > 0:
                time.sleep(sleep_for)
            else:
                next_tick = now

def _drain(fd: int) -> None:
    while True:
        try:
            if not os.read(fd, 512):
                return
        except (BlockingIOError, InterruptedError):
            return
        except OSError:
            return


def _signal_wakeup() -> tuple[socket.socket, socket.socket]:
    """A non-blocking socket pair: ``signal.set_wakeup_fd`` writes a byte to the second for each signal."""
    pair = socket.socketpair()
    for end in pair:
        end.setblocking(False)
    return pair


def _put_back_wakeup(previous: int | None, *pair: socket.socket) -> None:
    """Put back the wake-up fd this process had (None: never changed), then close ``pair``. Never raises.

    A closed fd left as the wake-up fd would get a later signal's byte written to whatever file reuses its number.
    """
    if previous is not None:
        try:
            signal.set_wakeup_fd(previous)
        except (OSError, ValueError) as exc:
            logger.warning("subprocess_entry: could not put back the wake-up fd %s (%s); none from now on",
                           previous, exc)
            try:
                signal.set_wakeup_fd(-1)
            except (OSError, ValueError):
                pass
    for end in pair:
        try:
            end.close()
        except OSError:
            pass


def _write_line(stream: Any, line: str) -> bool:
    try:
        stream.write(line + "\n")
        stream.flush()
    except (OSError, ValueError):
        return False
    return True

def _report(message: str) -> None:
    """Print ``message`` on stderr. Its reader may be the app that just died, so failing is fine."""
    _write_line(sys.stderr, message)

def _watch_for_app_exit(on_gone: Callable[[str], None]) -> threading.Thread:
    """Call ``on_gone(reason)`` on a daemon thread once stdin reaches its end.

    A stdin that can't be read counts as gone too: a driver that can't tell must not keep the robot moving.
    """

    def watch() -> None:
        try:
            fd = sys.stdin.fileno()
            while os.read(fd, 4096):
                pass
            reason = "the app that started this process has ended"
        except (AttributeError, OSError, ValueError) as exc:
            reason = f"its link to the app could not be read ({exc})"
        on_gone(reason)

    thread = threading.Thread(target=watch, daemon=True, name="app-watchdog")
    thread.start()
    return thread

def _exit_after(seconds: float, label: str) -> threading.Timer:
    """End this process ``seconds`` from now, without cleanup, unless it has exited by then.

    For a process whose app is gone: if a call or a disconnect hangs, nothing else would end it.
    """

    def exit_now() -> None:
        # Without blocking: with the app frozen rather than dead, nobody empties the pipe.
        try:
            os.set_blocking(2, False)
            os.write(2, f"{label}: still not done {seconds:g} s after its app ended, so exiting now.\n".encode())
        except OSError:
            pass
        os._exit(EXIT_APP_GONE)

    timer = threading.Timer(seconds, exit_now)
    timer.daemon = True
    timer.start()
    return timer


def _move_output(path: Path) -> None:
    """Point fds 1 and 2 at ``path`` (appended, this user only), so nothing writes to a dead app's pipes."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except (OSError, ValueError, AttributeError):
            pass
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        os.dup2(fd, 1)
        os.dup2(fd, 2)
    finally:
        os.close(fd)


def _run_id_from_env() -> str | None:
    """The run serve started this driver's app for: the run report's name without ``.report.json``."""
    target = os.environ.get("MONOROBOT_SERVE_REPORT", "").strip()
    if not target:
        return None
    name = Path(target).name.removesuffix(".json").removesuffix(".report")
    return name or None

def _quiet_closed_output() -> None:
    """Point stdout and stderr at the null device if their reader is gone.

    Python flushes them at exit, and a failed flush there would replace the exit code.
    """
    for fd, stream in ((1, sys.stdout), (2, sys.stderr)):
        try:
            stream.flush()
        except (OSError, ValueError, AttributeError):
            try:
                devnull = os.open(os.devnull, os.O_WRONLY)
                os.dup2(devnull, fd)
                os.close(devnull)
            except OSError:
                pass

def _configure_logging() -> None:
    level_name = os.environ.get("MONOROBOT_LOG_LEVEL", "INFO").upper()
    logging.basicConfig(
        level=getattr(logging, level_name, logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

def main(argv: list[str] | None = None) -> int:
    """CLI entry for ``python -m monorobot.hal.subprocess_entry``; returns the exit code."""
    parser = argparse.ArgumentParser(
        prog="monorobot.hal.subprocess_entry",
        description="Run an isolated adapter in its own subprocess.",
    )
    parser.add_argument("--robot", required=True, help="Robot slug (for logs / naming)")
    parser.add_argument(
        "--adapter-module", required=True,
        help="Dotted module path where the adapter class lives",
    )
    parser.add_argument(
        "--adapter-class", required=True,
        help="Class name of the adapter (subclass of RobotBase)",
    )
    parser.add_argument("--cmd-port", type=int, default=None)
    parser.add_argument("--tel-port", type=int, default=None)
    parser.add_argument("--tel-hz", type=float, default=60.0)
    parser.add_argument(
        "--kwargs-json",
        default="{}",
        help="JSON-encoded dict of adapter constructor kwargs",
    )
    parser.add_argument(
        "--watch-stdin", action="store_true",
        help="Stop the robot and exit once stdin closes (the app that holds it has ended)",
    )
    parser.add_argument(
        "--heartbeat-timeout-s", type=float, default=0.0,
        help="Stop the robot and exit after hearing nothing from the app for this long (0 = never)",
    )
    args = parser.parse_args(argv)

    _configure_logging()
    # Handlers first, then the unblock, before any thread starts (each inherits this mask): a SIGTERM or SIGINT that
    # arrives while the adapter loads and connects is noted, so serving never begins and the adapter still disconnects.
    asked: list[int] = []
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda signum, _frame: asked.append(signum))
    unblocked = unblock_signals((signal.SIGTERM, signal.SIGINT))
    if unblocked:
        logger.debug("subprocess_entry: signals %s were blocked by the process that started this one; unblocked",
                     unblocked)

    try:
        kwargs = deserialize_adapter_kwargs(args.kwargs_json)
    except Exception as exc:  # noqa: BLE001
        print(
            f"subprocess_entry: failed to decode --kwargs-json: {exc}",
            file=sys.stderr,
        )
        return 2

    # Not via the registry: user registrations exist only in the parent.
    try:
        if args.adapter_module.startswith("@file:"):
            module = _load_module_from_file(args.adapter_module[len("@file:"):])
        else:
            module = importlib.import_module(args.adapter_module)
        cls = getattr(module, args.adapter_class)
    except Exception as exc:  # noqa: BLE001
        print(
            f"subprocess_entry: could not import "
            f"{args.adapter_module}.{args.adapter_class}: {exc}",
            file=sys.stderr,
        )
        traceback.print_exc(file=sys.stderr)
        return 3
    if not isinstance(cls, type) or not issubclass(cls, RobotBase):
        print(
            f"subprocess_entry: {args.adapter_module}.{args.adapter_class} "
            "is not a RobotBase subclass",
            file=sys.stderr,
        )
        return 3
    try:
        adapter = cls(**kwargs)
    except Exception as exc:  # noqa: BLE001
        print(
            f"subprocess_entry: {args.adapter_class}(**kwargs) failed: {exc}",
            file=sys.stderr,
        )
        traceback.print_exc(file=sys.stderr)
        return 3

    # Disconnect in `finally` from here on: connect() can acquire hardware before failing.
    server: RpcServer | None = None
    wake_read, wake_write = _signal_wakeup()
    previous_wakeup: int | None = None
    try:
        # Connect before binding, so no request arrives before the adapter is ready.
        logger.info("subprocess_entry: connecting adapter %s...", args.robot)
        try:
            connected = adapter.connect()
        except Exception as exc:  # noqa: BLE001
            print(
                f"subprocess_entry: adapter.connect() raised: {exc}",
                file=sys.stderr,
            )
            traceback.print_exc(file=sys.stderr)
            return 4
        if not connected:
            print(
                f"subprocess_entry: adapter.connect() returned False for {args.robot!r}",
                file=sys.stderr,
            )
            return 5

        server = RpcServer(
            adapter=adapter,
            robot_name=args.robot,
            cmd_port=args.cmd_port,
            tel_port=args.tel_port,
            tel_hz=args.tel_hz,
            heartbeat_timeout_s=args.heartbeat_timeout_s,
            exit_deadline_s=exit_deadline_s(cls),
            signal_fd=wake_read.fileno(),
        )

        def _signal_handler(signum: int, _frame: Any) -> None:
            logger.info("subprocess_entry: signal %d received, shutting down", signum)
            server.shutdown()

        signal.signal(signal.SIGTERM, _signal_handler)
        signal.signal(signal.SIGINT, _signal_handler)
        if asked:
            logger.info("subprocess_entry: signal %d received before serving began, shutting down", asked[0])
            server.shutdown()
        previous_wakeup = signal.set_wakeup_fd(wake_write.fileno(), warn_on_full_buffer=False)

        if args.watch_stdin:
            # An app that died during connect() has left stdin at its end, so the robot stops as serving begins.
            _watch_for_app_exit(server.stop_because_app_is_gone)

        server.run()
    finally:
        try:
            if server is not None and getattr(server, "holding", False) is True:
                server.release_if_still_holding()
            else:
                logger.info("subprocess_entry: disconnecting adapter %s", args.robot)
                try:
                    adapter.disconnect()
                except Exception as exc:  # noqa: BLE001
                    logger.exception("subprocess_entry: adapter.disconnect() raised: %s", exc)
            if server is not None:
                _cleanup_ipc_files(server.cmd_endpoint, server.tel_endpoint)
        finally:
            _put_back_wakeup(previous_wakeup, wake_read, wake_write)

    if getattr(server, "holding", False) is True:
        return 0
    if getattr(server, "app_gone", None) is not None:
        _quiet_closed_output()
        return EXIT_APP_GONE
    return 0

def _load_module_from_file(
    file_path: str, *, kind: str = "Adapter", module_prefix: str = "_monorobot_userscript_",
) -> Any:
    """Import a script by path, for classes registered from a directly-run script (``@file:``).

    Re-runs the script's top-level code in this process, under a distinct module name, not ``__main__``.
    """
    path = Path(file_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{kind} file not found: {path}")

    module_name = f"{module_prefix}{path.stem}"
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not build spec for {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module

def _cleanup_ipc_files(*endpoints: str) -> None:
    for ep in endpoints:
        if ep and ep.startswith("ipc://"):
            path = ep[len("ipc://"):]
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass
            except OSError as exc:
                logger.debug("Could not unlink %s: %s", path, exc)

if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

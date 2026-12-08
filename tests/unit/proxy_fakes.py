"""Stand-ins shared by the proxy tests: an in-process adapter process, a supervisor, and notes on socket use."""

from __future__ import annotations

import collections
import errno
import logging
import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import pytest
import zmq

from monorobot.hal.rpc_protocol import (
    IMMEDIATE_METHODS,
    KEEPALIVE_METHOD,
    Response,
    decode_request,
    decode_response,
    encode_response,
)
from monorobot.hal.supervisor import AdapterProcessDied, SubprocessEndpoints

if TYPE_CHECKING:
    from monorobot.hal.proxy import AdapterProxy


class _ProbeAdapter:
    def slow(self, seconds: float) -> None:
        """Block the process for ``seconds``, like navigate_to."""

    def emergency_stop(self) -> None:
        """Answered at once, ahead of a call in progress."""


class _OneCallAtATime:
    """Stands in for the adapter process: answers requests in order, one at a time."""

    def __init__(self, disconnect_s: float = 0.0) -> None:
        self.disconnect_s = disconnect_s
        self.refuse: set[str] = set()
        self.hung = threading.Event()
        self.events: list[str] = []
        self.received: list[tuple[str, float]] = []
        self._ctx = zmq.Context()
        self._router = self._ctx.socket(zmq.ROUTER)
        self._router.setsockopt(zmq.LINGER, 0)
        self._router.setsockopt(zmq.RCVTIMEO, 50)
        cmd_port = self._router.bind_to_random_port("tcp://127.0.0.1")
        self._pub = self._ctx.socket(zmq.PUB)
        self._pub.setsockopt(zmq.LINGER, 0)
        tel_port = self._pub.bind_to_random_port("tcp://127.0.0.1")
        self.endpoints = SubprocessEndpoints(
            cmd=f"tcp://127.0.0.1:{cmd_port}", tel=f"tcp://127.0.0.1:{tel_port}",
        )
        self._running = True
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        while self._running:
            try:
                identity, payload = self._router.recv_multipart()
            except zmq.error.Again:
                continue
            if self.hung.is_set():
                continue
            req = decode_request(payload)
            self.received.append((req.method, time.monotonic()))
            if req.method == KEEPALIVE_METHOD:
                continue  # never answered, as in the adapter process
            if req.method == "slow":
                time.sleep(req.args[0])
            elif req.method == "disconnect":
                time.sleep(self.disconnect_s)
                self.events.append("disconnected")
            if req.method in self.refuse:
                reply = encode_response(Response(id=req.id, ok=False, result=None, error="refused",
                                                 error_type="RuntimeError"))
            else:
                reply = encode_response(Response(id=req.id, ok=True, result=None))
            self._router.send_multipart([identity, reply])

    def close(self) -> None:
        self._running = False
        self._thread.join(timeout=5.0)
        self._router.close()
        self._pub.close()
        self._ctx.term()

class _StopCutsIn:
    """Stands in for the adapter process: answers in order, but a stop at once, ahead of the calls waiting."""

    def __init__(self, answer_stops: bool = True) -> None:
        self.answer_stops = answer_stops
        self._ctx = zmq.Context()
        self._router = self._ctx.socket(zmq.ROUTER)
        self._router.setsockopt(zmq.LINGER, 0)
        self._router.setsockopt(zmq.RCVTIMEO, 10)
        cmd_port = self._router.bind_to_random_port("tcp://127.0.0.1")
        self._pub = self._ctx.socket(zmq.PUB)
        self._pub.setsockopt(zmq.LINGER, 0)
        tel_port = self._pub.bind_to_random_port("tcp://127.0.0.1")
        self.endpoints = SubprocessEndpoints(
            cmd=f"tcp://127.0.0.1:{cmd_port}", tel=f"tcp://127.0.0.1:{tel_port}",
        )
        self._running = True
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        queued: list[tuple[bytes, int, float]] = []  # (identity, request id, seconds), in order
        busy_until: float | None = None
        while self._running:
            try:
                identity, payload = self._router.recv_multipart()
            except zmq.error.Again:
                pass
            else:
                req = decode_request(payload)
                if req.method == KEEPALIVE_METHOD:
                    pass  # never answered, as in the adapter process
                elif req.method in IMMEDIATE_METHODS:
                    if self.answer_stops:
                        self._reply(identity, req.id)
                else:
                    queued.append((identity, req.id, req.args[0] if req.method == "slow" else 0.0))
            now = time.monotonic()
            if queued and busy_until is None:
                busy_until = now + queued[0][2]
            if busy_until is not None and now >= busy_until:
                identity, req_id, _seconds = queued.pop(0)
                self._reply(identity, req_id)
                busy_until = None

    def _reply(self, identity: bytes, req_id: int) -> None:
        reply = encode_response(Response(id=req_id, ok=True, result=None))
        self._router.send_multipart([identity, reply])

    def close(self) -> None:
        self._running = False
        self._thread.join(timeout=5.0)
        self._router.close()
        self._pub.close()
        self._ctx.term()

class _FakeSupervisor:
    def __init__(self, events: list[str]) -> None:
        self.proc = None
        self.started_at = 0.0
        self.exit_code: int | None = None
        self._events = events

    def is_alive(self) -> bool:
        return self.exit_code is None

    def check_alive_or_raise(self) -> None:
        if self.exit_code is not None:
            raise AdapterProcessDied(robot_name="probe", exit_code=self.exit_code, stderr_tail=[])

    def stop(self) -> int | None:
        self._events.append("stopped")
        if self.exit_code is None:
            self.exit_code = -15
        return self.exit_code

    def stderr_tail(self, n: int = 30) -> list[str]:
        return []

    def die(self) -> None:
        self.exit_code = -9

def _wait_for(condition: Callable[[], bool], timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.02)
    return condition()


class _Notes:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.uses: list[tuple[str, int, str, str | None]] = []  # (what, socket's id, thread name, method sent)
        self.refusing = threading.Event()
        self.refused: set[str] = set()
        # After watch(proxy), each entry of order is ("handed" | "sent" | "read", request id, perf_counter).
        self.watched: int | None = None
        self.order: list[tuple[str, int, float]] = []
        self.stops: list[int] = []

    def add(self, sock: zmq.Socket, what: str, method: str | None = None) -> None:
        with self.lock:
            self.uses.append((what, id(sock), threading.current_thread().name, method))

    def mark(self, what: str, request_id: int, *, stop: bool = False) -> None:
        with self.lock:
            self.order.append((what, request_id, time.perf_counter()))
            if stop:
                self.stops.append(request_id)

    def watch(self, proxy: AdapterProxy) -> None:
        command = proxy._command
        with command._lock:
            command._outbox = _NotedOutbox(command._outbox)
            self.watched = id(proxy._dealer)

    def users(self, dealer: zmq.Socket) -> set[str]:
        with self.lock:
            return {name for what, sock, name, _ in self.uses if sock == id(dealer) and what != "close"}

    def sent(self, dealer: zmq.Socket) -> list[str]:
        with self.lock:
            return [
                m for what, sock, _, m in self.uses if sock == id(dealer) and what == "send" and m != KEEPALIVE_METHOD
            ]


_notes = _Notes()


class _NotedOutbox(collections.deque):
    def append(self, item: tuple[int, bytes, bool]) -> None:
        request_id, _payload, stop = item
        _notes.mark("handed", request_id, stop=stop)
        super().append(item)

    def appendleft(self, item: tuple[int, bytes, bool]) -> None:
        request_id, _payload, stop = item
        _notes.mark("handed", request_id, stop=stop)
        super().appendleft(item)


class _NotedDealer(zmq.Socket):
    def send(self, data: Any, flags: int = 0, **kwargs: Any) -> Any:
        request = decode_request(bytes(data))
        if _notes.refusing.is_set():
            _notes.refused.add(request.method)
            raise zmq.error.Again(errno.EAGAIN)
        _notes.add(self, "send", request.method)
        sent = super().send(data, flags, **kwargs)
        if id(self) == _notes.watched:
            _notes.mark("sent", request.id)
        return sent

    def recv(self, flags: int = 0, **kwargs: Any) -> Any:
        _notes.add(self, "recv")
        payload = super().recv(flags, **kwargs)
        if id(self) == _notes.watched:
            _notes.mark("read", decode_response(bytes(payload)).id)
        return payload

    def close(self, linger: int | None = None) -> None:
        _notes.add(self, "close")
        super().close(linger)


_RealContext = zmq.Context
_RealPoller = zmq.Poller


class _NotingContext(_RealContext):
    def socket(self, socket_type: int, **kwargs: Any) -> Any:
        if socket_type == zmq.DEALER:
            kwargs["socket_class"] = _NotedDealer
        return super().socket(socket_type, **kwargs)


class _NotingPoller(_RealPoller):
    def poll(self, timeout: int | None = None) -> Any:
        for sock, _flags in self.sockets:
            if isinstance(sock, _NotedDealer):
                _notes.add(sock, "poll")
        return super().poll(timeout)


def note_sockets(monkeypatch: pytest.MonkeyPatch) -> _Notes:
    """Fresh notes, with every DEALER socket and poller made from now on noting its use."""
    global _notes
    _notes = _Notes()
    monkeypatch.setattr(zmq, "Context", _NotingContext)
    monkeypatch.setattr(zmq, "Poller", _NotingPoller)
    return _notes


class _Noted(logging.Handler):
    def __init__(self, notes: _Notes, dealer: zmq.Socket, state: Callable[[], Any] = lambda: None) -> None:
        super().__init__(logging.ERROR)
        self.notes, self.dealer, self.state = notes, dealer, state
        self.seen: list[Any] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.seen.append(self.state())
        self.notes.add(self.dealer, "log")

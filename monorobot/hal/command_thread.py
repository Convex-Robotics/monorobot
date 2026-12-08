"""CommandThread: the one thread that uses a proxy's command socket (a ZMQ DEALER).

libzmq sockets are not thread-safe even with sends serialized: a send reads the socket's command mailbox, which a
thread receiving on the same socket may be reading. Callers hand their encoded requests to this thread instead.
"""

from __future__ import annotations

import collections
import logging
import socket
import threading
from collections.abc import Callable
from typing import Any, NamedTuple

import zmq

logger = logging.getLogger(__name__)

STOP_FLAG_POLL_MS = 200

REPLIES_PER_TURN = 32


class _Handed(NamedTuple):
    request_id: int
    payload: bytes
    is_stop: bool


def _drain(wake: socket.socket) -> None:
    while True:
        try:
            if len(wake.recv(4096)) < 4096:
                return
        except OSError:
            return

class CommandThread:
    """The only user of ``dealer`` from :meth:`start` on: sends what callers hand over and routes the replies.

    Requests go out in the order they were handed over, a stop included: the driver skips only the calls queued
    before a stop, so a stop must not jump the queue. A stop never waits on a slow call: the thread waits only in
    its poll. ``wanted(request_id)`` says whether a caller still waits; a request whose caller gave up before it
    could be sent is dropped, but a stop is always sent. After an error, ``farewell()`` is sent first.
    """

    def __init__(
        self,
        dealer: zmq.Socket,
        *,
        name: str,
        route: Callable[[bytes], bool],
        wanted: Callable[[int], bool],
        finished: Callable[[], bool],
        on_end: Callable[[bool], None],
        farewell: Callable[[], bytes] | None = None,
    ) -> None:
        self.dealer = dealer
        self._route = route
        self._wanted = wanted
        self._finished = finished
        self._on_end = on_end
        self._farewell = farewell
        self._lock = threading.Lock()
        self._outbox: collections.deque[_Handed] = collections.deque()
        self._open = True
        self._waiting = False
        self._ended = False
        self._release_at_end = False
        self._then: Callable[[], None] | None = None
        # A plain socket pair: any thread may write to it, unlike a ZMQ socket.
        self._wake = socket.socketpair()
        for end in self._wake:
            end.setblocking(False)
        self.thread = threading.Thread(target=self._run, daemon=True, name=name)

    def start(self) -> None:
        self.thread.start()

    def hand_over(self, request_id: int, payload: bytes, *, stop: bool) -> bool:
        """Queue an encoded request, in order, and wake the thread if it waits; False once it has ended."""
        with self._lock:
            if not self._open:
                return False
            self._outbox.append(_Handed(request_id, payload, stop))
            if self._waiting:
                self._waiting = False
                self._write_wake()
        return True

    def wake(self) -> None:
        """End the thread's wait now, so it sees its proxy's stop flag. Any thread may call it."""
        with self._lock:
            self._write_wake()

    def _write_wake(self) -> None:
        try:
            self._wake[1].send(b"\0")
        except OSError:
            pass

    def close(self, *, then: Callable[[], None] | None = None) -> None:
        """Release the wake pair and the DEALER, then call ``then``. Join the thread first.

        If the thread still runs, or this is the thread itself, it releases its sockets and calls ``then`` as it
        ends: a ZMQ socket must not be closed under a thread that may be inside a libzmq call.
        """
        with self._lock:
            if not self._ended and self.thread.is_alive():
                self._release_at_end = True
                self._then = then
                return
        self._release(then)

    def _release(self, then: Callable[[], None] | None) -> None:
        with self._lock:
            self._open = False
            for end in self._wake:
                end.close()
        try:
            self.dealer.close(linger=0)
        except Exception:  # noqa: BLE001
            pass
        if then is not None:
            try:
                then()
            except Exception:  # noqa: BLE001
                pass

    def _run(self) -> None:
        dealer = self.dealer
        wake = self._wake[0]
        poller = zmq.Poller()
        poller.register(dealer, zmq.POLLIN)
        poller.register(wake, zmq.POLLIN)
        unsent: collections.deque[_Handed] = collections.deque()
        ready: dict[Any, int] = {}
        failure: Exception | None = None
        try:
            while True:
                self._send_handed_over(unsent)
                if wake in ready:
                    _drain(wake)
                if ready.get(dealer, 0) & zmq.POLLIN and self._route_replies(unsent):
                    return
                if self._finished():
                    return
                with self._lock:
                    if self._outbox:
                        ready = {}
                        continue
                    self._waiting = True
                poller.modify(dealer, (zmq.POLLIN | zmq.POLLOUT) if unsent else zmq.POLLIN)
                ready = dict(poller.poll(STOP_FLAG_POLL_MS))
                with self._lock:
                    self._waiting = False
        except zmq.error.ContextTerminated:
            pass
        except Exception as exc:  # noqa: BLE001 - logged in _end, once the driver is latched
            failure = exc
        finally:
            self._end(unsent, failure)

    def _send_handed_over(self, unsent: collections.deque[_Handed]) -> None:
        with self._lock:
            unsent.extend(self._outbox)
            self._outbox.clear()
        while unsent:
            request_id, payload, stop = unsent[0]
            if stop or self._wanted(request_id):
                try:
                    self.dealer.send(payload, zmq.NOBLOCK)
                except zmq.error.Again:
                    return
            unsent.popleft()

    def _route_replies(self, unsent: collections.deque[_Handed]) -> bool:
        """Route the waiting replies; True after the last one the proxy reads."""
        for _ in range(REPLIES_PER_TURN):
            try:
                payload = self.dealer.recv(zmq.NOBLOCK)
            except zmq.error.Again:
                return False
            if self._route(payload):
                return True
            if self._outbox:  # a hint, read without the lock; the turn's end looks again under it
                self._send_handed_over(unsent)
            # A send, receive or poll gives up the GIL, which can take a switch interval (5 ms) to get back.
            # Reading ZMQ_EVENTS keeps it.
            if not self.dealer.get(zmq.EVENTS) & zmq.POLLIN:
                return False
        return False

    def _end(self, unsent: collections.deque[_Handed], failure: Exception | None) -> None:
        """End in this order: farewell (after an error), stops already handed over, ``on_end``, then the log.

        The log comes last because a log write can block on a full stderr pipe.
        """
        with self._lock:
            self._open = False
            unsent.extend(self._outbox)
            self._outbox.clear()
        if failure is not None and self._farewell is not None:
            try:
                self._send_quietly(self._farewell())
            except Exception:  # noqa: BLE001 - nothing else can reach the driver; its watchdog is next
                pass
        for _request_id, payload, stop in unsent:
            if stop:
                self._send_quietly(payload)
        try:
            self._on_end(failure is not None)
        except Exception:  # noqa: BLE001
            logger.exception("%s: ending raised", self.thread.name)
        if failure is not None:
            logger.error(
                "%s failed; nothing more reaches its driver from this process%s", self.thread.name,
                " (its farewell request went first)" if self._farewell is not None else "", exc_info=failure,
            )
        with self._lock:
            self._ended = True
            release, then = self._release_at_end, self._then
        if release:
            self._release(then)

    def _send_quietly(self, payload: bytes) -> None:
        try:
            self.dealer.send(payload, zmq.NOBLOCK)
        except zmq.ZMQError:
            pass

"""AdapterProxy's command socket has one user, its command thread.

libzmq sockets aren't thread-safe, even with the sends serialized: a send and a receive in two threads both read the
socket's command mailbox, and a mailbox read by two threads at once corrupts the socket (libzmq aborts on
``Assertion failed: false (src/object.cpp:142)``).
"""

from __future__ import annotations

import gc
import logging
import random
import statistics
import sys
import threading
import time
from collections.abc import Callable
from typing import Any

import pytest

from monorobot.hal.command_thread import STOP_FLAG_POLL_MS
from monorobot.hal.proxy import AdapterProxy, ProxyClosed, build_proxy
from monorobot.hal.rpc_protocol import KEEPALIVE_METHOD, STOP_AND_LATCH_METHOD
from monorobot.hal.supervisor import AdapterProcessDied

from .proxy_fakes import (
    _FakeSupervisor,
    _Noted,
    _Notes,
    _OneCallAtATime,
    _ProbeAdapter,
    _StopCutsIn,
    _wait_for,
    note_sockets,
)

pytestmark = pytest.mark.timeout(60)


@pytest.fixture
def notes(monkeypatch: pytest.MonkeyPatch) -> _Notes:
    return note_sockets(monkeypatch)


def _open(server: _OneCallAtATime | _StopCutsIn, **kwargs: Any) -> tuple[AdapterProxy, list[threading.Thread]]:
    before = set(threading.enumerate())
    proxy = build_proxy(_ProbeAdapter, supervisor=_FakeSupervisor([]), endpoints=server.endpoints, **kwargs)
    return proxy, [t for t in set(threading.enumerate()) - before if t.name.startswith("proxy-")]


def _ignore_errors(call: Callable[[], object]) -> None:
    try:
        call()
    except Exception:  # noqa: BLE001
        pass


def test_one_thread_alone_sends_and_receives_on_the_command_socket(notes: _Notes) -> None:
    server = _OneCallAtATime()
    proxy, threads = _open(server, heartbeat_interval_s=0.02)
    dealer = proxy._dealer

    def call_often() -> None:
        for _ in range(40):
            proxy.slow(0.0)
            time.sleep(0.004)

    callers = [threading.Thread(target=call_often, name=f"caller-{k}") for k in range(4)]
    try:
        for caller in callers:
            caller.start()
        proxy.emergency_stop()
        for caller in callers:
            caller.join(timeout=10.0)
        proxy.stop_and_latch(timeout_s=2.0)
        time.sleep(0.1)
        proxy.close()
    finally:
        server.close()

    users = notes.users(dealer)
    assert len(users) == 1, f"the command socket was used from {sorted(users)}"
    (owner,) = users
    assert owner in {t.name for t in threads} and owner.startswith("proxy-cmd-")
    keepalive_users = notes.users(proxy._keepalive_socket)
    assert len(keepalive_users) == 1 and next(iter(keepalive_users)).startswith("proxy-alive-")
    assert {m for what, sock, _, m in notes.uses if sock == id(proxy._keepalive_socket) and what == "send"} == {
        KEEPALIVE_METHOD
    }
    assert not [m for what, sock, _, m in notes.uses if sock == id(dealer) and m == KEEPALIVE_METHOD]
    uses = [what for what, sock, _, _ in notes.uses if sock == id(dealer)]
    assert {"send", "recv", "poll"} <= set(uses)
    assert uses[-1] == "close" and uses.count("close") == 1, "closed once, and only after its last use"
    sent = notes.sent(dealer)
    assert sent.count("slow") == 160 and "emergency_stop" in sent and "stop_and_latch" in sent and "_ping" in sent
    assert sent[-1] == "disconnect"
    assert not [t.name for t in threads if t.is_alive()]


def test_many_threads_calling_through_a_fast_heartbeat_each_get_their_reply_at_once(notes: _Notes) -> None:
    """The callers pause 0 to 8 ms, so many sends come further apart than libzmq's throttle on reading the socket's
    command mailbox (3 ms on arm64 macOS, about 1 ms on x86). The stand-ins answer at once, so no call may take 150 ms.
    """
    servers = [_OneCallAtATime(), _OneCallAtATime()]
    opened = [_open(server, heartbeat_interval_s=0.02) for server in servers]
    proxies = [proxy for proxy, _ in opened]
    took: list[list[float]] = [[] for _ in proxies]
    errors: list[str] = []
    end = time.monotonic() + 4.0

    def call(i: int, seed: int) -> None:
        rng = random.Random(seed)
        mine = []
        while time.monotonic() < end:
            started = time.perf_counter()
            try:
                proxies[i].slow(0.0, _rpc_timeout_s=5.0)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{type(exc).__name__}: {exc}")
            mine.append(time.perf_counter() - started)
            time.sleep(rng.uniform(0.0, 0.008))
        took[i].extend(mine)

    callers = [threading.Thread(target=call, args=(i, 10 * i + k)) for i in range(2) for k in range(6)]
    gc.disable()  # a collection's pause is not what this looks for
    try:
        for caller in callers:
            caller.start()
        for caller in callers:
            caller.join(timeout=20.0)
    finally:
        gc.enable()
        for proxy in proxies:
            proxy.close()
        for server in servers:
            server.close()

    assert errors == []
    every = [t for mine in took for t in mine]
    slow = sorted(t for t in every if t >= 0.15)
    assert not slow, (
        f"{len(slow)} of {len(every)} calls took 150 ms or more (the longest {slow[-1] * 1000:.0f} ms), with a "
        f"median of {statistics.median(every) * 1000:.2f} ms: their replies waited out a receive timeout"
    )
    for proxy, threads in opened:
        users = notes.users(proxy._dealer)
        assert len(users) == 1, f"the command socket was used from {sorted(users)}"
        assert users <= {t.name for t in threads}
        assert not [t.name for t in threads if t.is_alive()]
    assert min(len(mine) for mine in took) > 200


def test_a_stop_goes_out_at_once_while_other_threads_keep_the_command_socket_busy(notes: _Notes) -> None:
    """A stop waits behind at most one request per calling thread and the one reply being read.

    Its round trip is the GIL changing hands, and each thread can take up to a switch interval (5 ms) to get it back,
    so the median is held under five switch intervals and every stop under ``STOP_FLAG_POLL_MS``, what a lost
    wake-up costs.
    """
    server = _StopCutsIn()
    proxy, threads = _open(server, heartbeat_interval_s=0.02)
    done = threading.Event()

    def keep_calling(seconds: float) -> None:
        while not done.is_set():
            _ignore_errors(lambda: proxy.slow(seconds, _rpc_timeout_s=5.0))

    load = [threading.Thread(target=keep_calling, args=(0.0,)) for _ in range(6)]
    load.append(threading.Thread(target=keep_calling, args=(0.05,)))
    took = []
    try:
        for thread in load:
            thread.start()
        time.sleep(0.3)
        notes.watch(proxy)
        for _ in range(50):
            started = time.perf_counter()
            proxy.emergency_stop(_rpc_timeout_s=2.0)
            took.append(time.perf_counter() - started)
            time.sleep(0.01)
        started = time.perf_counter()
        proxy.stop_and_latch(timeout_s=2.0)
        latch = time.perf_counter() - started
    finally:
        done.set()
        for thread in load:
            thread.join(timeout=10.0)
        proxy.close()
        server.close()

    with notes.lock:
        order, stops = list(notes.order), list(notes.stops)
    assert len(stops) == 51  # the 50 emergency_stops and the stop_and_latch
    handed = [rid for what, rid, _ in order if what == "handed"]
    watched = set(handed)
    sent = [rid for what, rid, _ in order if what == "sent" and rid in watched]
    assert sent == [rid for rid in handed if rid in set(sent)], "the command thread sent out of hand-over order"
    callers = len(load) + 1  # and the heartbeat's pings
    where = {(what, rid): (i, at) for i, (what, rid, at) in enumerate(order)}
    went_out = []
    for stop in stops:
        (handed_i, handed_at), (sent_i, sent_at) = where[("handed", stop)], where[("sent", stop)]
        between = order[handed_i + 1:sent_i]
        ahead = [rid for what, rid, _ in between if what == "sent"]
        read = [rid for what, rid, _ in between if what == "read"]
        assert len(ahead) <= callers, f"stop {stop} went out behind {len(ahead)} requests, more than {callers} callers"
        assert len(read) <= 1, f"stop {stop} waited while the command thread read {len(read)} replies"
        went_out.append(sent_at - handed_at)

    def ms(times: list[float]) -> list[float]:
        return sorted(round(t * 1000, 1) for t in times)

    times = f"emergency_stop took (ms): {ms(took)}; each went out after (ms): {ms(went_out)}"
    assert statistics.median(took) < 5 * sys.getswitchinterval(), times
    poll_s = STOP_FLAG_POLL_MS / 1000
    assert max(took) < poll_s and latch < poll_s, f"the latch took {latch * 1000:.1f} ms; {times}"
    assert len(notes.users(proxy._dealer)) == 1
    assert not [t.name for t in threads if t.is_alive()]


def test_a_stop_wakes_an_idle_command_thread_at_once() -> None:
    """Pings go 5 s apart, so nothing else wakes the thread: a lost wake-up would hold each stop about 190 ms."""
    server = _StopCutsIn()
    proxy, threads = _open(server, heartbeat_interval_s=5.0)
    took = []
    try:
        time.sleep(0.1)
        for _ in range(20):
            started = time.perf_counter()
            proxy.emergency_stop(_rpc_timeout_s=2.0)
            took.append(time.perf_counter() - started)
            time.sleep(0.01)
    finally:
        proxy.close()
        server.close()

    times = sorted(round(t * 1000, 1) for t in took)
    assert statistics.median(took) < STOP_FLAG_POLL_MS / 4000, f"emergency_stop took (ms): {times}"
    assert not [t.name for t in threads if t.is_alive()]


def test_requests_wait_in_order_while_the_command_socket_is_full_and_a_call_given_up_on_is_never_sent(
    notes: _Notes,
) -> None:
    """The driver skips a call that waited its turn when a stop arrived after it, so a call handed over before a stop
    must reach it first: a stop never jumps the queue."""
    server = _StopCutsIn()
    proxy, threads = _open(server, heartbeat_interval_s=5.0)
    dealer = proxy._dealer
    try:
        time.sleep(0.1)  # the first keepalive has gone
        notes.refusing.set()
        with pytest.raises(TimeoutError):
            proxy.slow(0.0, _rpc_timeout_s=0.1)
        waiting = threading.Thread(target=lambda: proxy.slow(0.0, _rpc_timeout_s=5.0))
        waiting.start()
        assert _wait_for(lambda: proxy._ordered_call_in_flight())
        stopper = threading.Thread(target=lambda: proxy.emergency_stop(_rpc_timeout_s=5.0))
        stopper.start()
        time.sleep(0.1)
        assert notes.sent(dealer) == [] and notes.refused == {"slow"}
        notes.refusing.clear()
        stopper.join(timeout=5.0)
        waiting.join(timeout=5.0)
        assert not stopper.is_alive() and not waiting.is_alive()
        assert notes.sent(dealer) == ["slow", "emergency_stop"]
    finally:
        notes.refusing.clear()
        proxy.close()
        server.close()
    assert not [t.name for t in threads if t.is_alive()]


def test_keepalives_keep_their_pace_while_the_command_thread_is_held_up() -> None:
    """The subprocess stops the robot after three heartbeat intervals without a message from the app, so a command
    thread that is held up must never delay the keepalives."""
    server = _OneCallAtATime()
    proxy, threads = _open(server, heartbeat_interval_s=0.05)
    route = proxy._route_reply
    hold = threading.Event()
    held: list[tuple[float, float]] = []

    def held_route(payload: bytes) -> bool:
        if hold.is_set():
            hold.clear()
            began = time.monotonic()
            time.sleep(0.5)
            held.append((began, time.monotonic()))
        return route(payload)

    proxy._route_reply = held_route  # type: ignore[method-assign]
    try:
        time.sleep(0.1)
        hold.set()
        proxy.slow(0.0)
        assert _wait_for(lambda: bool(held))
    finally:
        proxy.close()
        server.close()
    began, ended = held[0]
    keepalives = [t for name, t in server.received if name == KEEPALIVE_METHOD and began < t < ended]
    gaps = [b - a for a, b in zip([began, *keepalives], [*keepalives, ended])]
    assert len(keepalives) >= 6 and max(gaps) < 0.15, f"keepalives in the 0.5 s: {len(keepalives)}, gaps (s): {gaps}"
    assert not [t.name for t in threads if t.is_alive()]


@pytest.mark.parametrize("how", ["the driver is gone", "the disconnect is never answered"])
def test_close_ends_the_command_thread_at_once_whatever_became_of_the_disconnect(how: str) -> None:
    took = []
    for _ in range(3):
        server = _OneCallAtATime()
        supervisor = _FakeSupervisor(server.events)
        before = set(threading.enumerate())
        proxy = build_proxy(_ProbeAdapter, supervisor=supervisor, endpoints=server.endpoints, disconnect_timeout_s=0.3)
        threads = [t for t in set(threading.enumerate()) - before if t.name.startswith("proxy-")]
        try:
            time.sleep(0.25 if how == "the driver is gone" else 0.15)
            if how == "the driver is gone":
                supervisor.die()
            else:
                server.hung.set()
            started = time.monotonic()
            proxy.close()
            took.append(time.monotonic() - started)
            assert not [t.name for t in threads if t.is_alive()]
        finally:
            server.hung.clear()
            server.close()
    limit = 0.06 if how == "the driver is gone" else 0.3 + 0.06
    assert max(took) < limit, f"each close() took (s): {took}"


def test_a_command_thread_that_fails_latches_the_driver_stops_the_keepalives_and_reports_the_proxy_dead(
    notes: _Notes,
) -> None:
    """Order on the way out: latch the driver, stop the keepalives, fire on_died, and only then log, as a log write
    can block on a full stderr pipe."""
    server = _OneCallAtATime()
    proxy, threads = _open(server, heartbeat_interval_s=0.05)
    dealer = proxy._dealer
    route = proxy._route_reply
    fail = threading.Event()

    def failing_route(payload: bytes) -> bool:
        if fail.is_set():
            fail.clear()
            raise RuntimeError("a route that fails, standing in for a bug")
        return route(payload)

    proxy._route_reply = failing_route  # type: ignore[method-assign]
    died: list[tuple[Exception, bool]] = []

    def on_died(exc: Exception) -> None:
        died.append((exc, proxy._stop_keepalives.is_set()))
        notes.add(dealer, "died")

    proxy.on_died(on_died)
    log = _Noted(notes, dealer)
    logging.getLogger("monorobot.hal.command_thread").addHandler(log)
    try:
        time.sleep(0.15)
        fail.set()
        with pytest.raises(ProxyClosed):
            proxy.slow(0.0, _rpc_timeout_s=2.0)
        assert _wait_for(lambda: bool(died) and bool(log.seen)), "on_died did not fire, or nothing was logged"
        ended_at = time.monotonic()
        time.sleep(0.3)  # six keepalive intervals
        started = time.monotonic()
        with pytest.raises(ProxyClosed):
            proxy.emergency_stop()
        assert time.monotonic() - started < 0.1
    finally:
        logging.getLogger("monorobot.hal.command_thread").removeHandler(log)
        proxy.close()
        server.close()

    assert len(died) == 1
    exc, keepalives_stopped = died[0]
    assert isinstance(exc, AdapterProcessDied) and "command thread" in str(exc)
    assert keepalives_stopped, "on_died fired before the keepalives were stopped"
    assert STOP_AND_LATCH_METHOD in [name for name, _ in server.received], "the driver was never latched"
    # Keepalives going on would be one each 50 ms of the 0.3 s; one sent before the stop may still be read after
    # ended_at on a loaded machine (the stand-in reads on its own thread), so one is allowed.
    late = [t for name, t in server.received if name == KEEPALIVE_METHOD and t > ended_at]
    assert len(late) <= 1, f"keepalives went on: {late}"
    timeline = [m or what for what, sock, _, m in notes.uses
                if sock == id(dealer) and (what in ("died", "log") or m == STOP_AND_LATCH_METHOD)]
    assert timeline[:3] == [STOP_AND_LATCH_METHOD, "died", "log"], timeline
    assert not [t.name for t in threads if t.is_alive()]


class _StopAsTheWaitEnds(threading.Event):
    def __init__(self) -> None:
        super().__init__()
        self.raced = False

    def wait(self, timeout: float | None = None) -> bool:
        if not self.raced:
            self.raced = True
            self.set()
            return False
        return super().wait(timeout)


def test_no_keepalive_goes_out_after_the_stop_even_set_as_the_wait_times_out() -> None:
    stop = _StopAsTheWaitEnds()
    sent: list[bool] = []

    class _Socket:
        def send(self, data: bytes, flags: int = 0) -> None:
            sent.append(stop.is_set())

    loop = type("_Loop", (), {"_keepalive_socket": _Socket(), "_keepalive": b"keepalive", "_stop_keepalives": stop,
                              "_heartbeat_interval_s": 0.01})()
    AdapterProxy._keepalive_loop(loop)          # type: ignore[arg-type]
    assert stop.raced and sent == [False], sent


def test_a_close_whose_join_times_out_leaves_the_command_threads_sockets_to_it(notes: _Notes) -> None:
    """A ZMQ socket must not be closed under a thread that may be inside a libzmq call, so a command thread that
    outlives close()'s 1 s join closes its own sockets as it ends."""
    server = _OneCallAtATime()
    proxy, threads = _open(server, heartbeat_interval_s=5.0, disconnect_timeout_s=0.2)
    dealer = proxy._dealer
    route = proxy._route_reply
    hold = threading.Event()

    def held_route(payload: bytes) -> bool:
        if hold.is_set():
            hold.clear()
            time.sleep(1.6)
        return route(payload)

    proxy._route_reply = held_route  # type: ignore[method-assign]
    try:
        time.sleep(0.1)
        hold.set()
        started = time.monotonic()
        proxy.close()  # the disconnect's reply is held: its call times out (0.2 s), then the join (1 s)
        took = time.monotonic() - started
        command = proxy._cmd_thread
        assert command.is_alive(), "the command thread was meant to outlive the join"
        early = [name for what, sock, name, _ in notes.uses if sock == id(dealer) and what == "close"]
        assert early == [], f"its DEALER was closed under it, by {early}"
        command.join(timeout=3.0)
        assert not command.is_alive()
        closes = [name for what, sock, name, _ in notes.uses if sock == id(dealer) and what == "close"]
        assert closes == [command.name], f"closed by {closes}"
        assert _wait_for(lambda: proxy._ctx.closed)
    finally:
        hold.clear()
        server.close()
    assert took < 1.5, f"close() took {took:.2f} s"
    assert not [t.name for t in threads if t.is_alive()]

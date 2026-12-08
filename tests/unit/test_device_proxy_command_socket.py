"""DeviceProxy's command socket has one user, its command thread, as AdapterProxy's has."""

from __future__ import annotations

import gc
import logging
import random
import statistics
import threading
import time
from typing import Any

import pytest

from monorobot.hal.device_proxy import DeviceProxy
from monorobot.hal.device_supervisor import DeviceEndpoints
from monorobot.hal.proxy import ProxyClosed

from .proxy_fakes import _FakeSupervisor, _Noted, _Notes, _OneCallAtATime, _wait_for, note_sockets

pytestmark = pytest.mark.timeout(60)


@pytest.fixture
def notes(monkeypatch: pytest.MonkeyPatch) -> _Notes:
    return note_sockets(monkeypatch)


def _device(server: _OneCallAtATime, supervisor: Any = None) -> tuple[DeviceProxy, list[threading.Thread]]:
    before = set(threading.enumerate())
    proxy = DeviceProxy(
        supervisor=supervisor if supervisor is not None else _FakeSupervisor(server.events),
        endpoints=DeviceEndpoints(cmd=server.endpoints.cmd, notify="none", shm_spec=None),
        device_class_name="ProbeCamera",
        device_role_name="cam",
        device_kind="camera",
    )
    return proxy, [t for t in set(threading.enumerate()) - before if t.name.startswith("devproxy-")]

def test_one_thread_alone_sends_and_receives_on_the_device_command_socket(notes: _Notes) -> None:
    server = _OneCallAtATime()
    proxy, threads = _device(server)
    dealer = proxy._dealer

    def call_often() -> None:
        for _ in range(40):
            proxy._rpc("get_reading")
            time.sleep(0.004)

    callers = [threading.Thread(target=call_often, name=f"caller-{k}") for k in range(4)]
    try:
        for caller in callers:
            caller.start()
        for caller in callers:
            caller.join(timeout=10.0)
        proxy.close()
    finally:
        server.close()

    users = notes.users(dealer)
    assert len(users) == 1, f"the command socket was used from {sorted(users)}"
    (owner,) = users
    assert owner in {t.name for t in threads} and owner.startswith("devproxy-cmd-")
    uses = [what for what, sock, _, _ in notes.uses if sock == id(dealer)]
    assert {"send", "recv", "poll"} <= set(uses)
    assert uses[-1] == "close" and uses.count("close") == 1, "closed once, and only after its last use"
    sent = notes.sent(dealer)
    assert sent.count("get_reading") == 160 and sent[-1] == "disconnect"
    assert not [t.name for t in threads if t.is_alive()]

def test_many_threads_calling_a_device_each_get_their_reply_at_once(notes: _Notes) -> None:
    """The stand-ins answer each call at once, so no call may take 150 ms."""
    servers = [_OneCallAtATime(), _OneCallAtATime()]
    opened = [_device(server) for server in servers]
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
                proxies[i]._rpc("get_reading", _rpc_timeout_s=5.0)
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

@pytest.mark.parametrize(
    "how", ["the disconnect is answered", "the device is gone", "the disconnect is never answered"],
)
def test_a_device_close_ends_its_command_thread_at_once(how: str) -> None:
    server = _OneCallAtATime()
    supervisor = _FakeSupervisor(server.events)
    proxy, threads = _device(server, supervisor)
    try:
        time.sleep(0.25)
        if how == "the device is gone":
            supervisor.die()
        elif how == "the disconnect is never answered":
            server.hung.set()
        started = time.monotonic()
        proxy.close()
        took = time.monotonic() - started
        assert not [t.name for t in threads if t.is_alive()]
    finally:
        server.hung.clear()
        server.close()
    limit = 2.0 + 0.06 if how == "the disconnect is never answered" else 0.06
    assert took < limit, f"close() took {took:.3f} s"
    if how == "the disconnect is answered":
        assert server.events == ["disconnected", "stopped"]

def test_a_device_command_thread_that_fails_fails_its_calls_at_once_and_reads_as_not_connected(
    notes: _Notes,
) -> None:
    server = _OneCallAtATime()
    proxy, threads = _device(server)
    route = proxy._route_reply
    fail = threading.Event()

    def failing_route(payload: bytes) -> bool:
        if fail.is_set():
            fail.clear()
            raise RuntimeError("a route that fails, standing in for a bug")
        return route(payload)

    proxy._route_reply = failing_route  # type: ignore[method-assign]
    log = _Noted(notes, proxy._dealer, state=lambda: proxy._stop_replies)
    logging.getLogger("monorobot.hal.command_thread").addHandler(log)
    try:
        fail.set()
        with pytest.raises(ProxyClosed):
            proxy._rpc("get_reading", _rpc_timeout_s=2.0)
        started = time.monotonic()
        with pytest.raises(ProxyClosed):
            proxy._rpc("get_reading")
        assert time.monotonic() - started < 0.1
        assert _wait_for(lambda: bool(log.seen))
        assert not proxy.is_connected_proxy()
        assert proxy.get_metadata()["connected"] is False
    finally:
        logging.getLogger("monorobot.hal.command_thread").removeHandler(log)
        proxy.close()
        server.close()
    assert log.seen[0] is True, "it logged before it failed what waited"
    assert not [t.name for t in threads if t.is_alive()]

def test_a_device_close_whose_join_times_out_leaves_the_command_threads_sockets_to_it(
    notes: _Notes,
) -> None:
    server = _OneCallAtATime()
    proxy, threads = _device(server)
    dealer = proxy._dealer
    route = proxy._route_reply
    hold = threading.Event()

    def held_route(payload: bytes) -> bool:
        if hold.is_set():
            hold.clear()
            time.sleep(3.4)
        return route(payload)

    proxy._route_reply = held_route  # type: ignore[method-assign]
    try:
        time.sleep(0.1)
        hold.set()
        started = time.monotonic()
        proxy.close()
        took = time.monotonic() - started
        command = proxy._cmd_thread
        assert command.is_alive(), "the command thread was meant to outlive the join"
        early = [name for what, sock, name, _ in notes.uses if sock == id(dealer) and what == "close"]
        assert early == [], f"its DEALER was closed under it, by {early}"
        command.join(timeout=4.0)
        assert not command.is_alive()
        closes = [name for what, sock, name, _ in notes.uses if sock == id(dealer) and what == "close"]
        assert closes == [command.name], f"closed by {closes}"
        assert _wait_for(lambda: proxy._ctx.closed)
    finally:
        hold.clear()
        server.close()
    assert took < 3.3, f"close() took {took:.2f} s"
    assert not [t.name for t in threads if t.is_alive()]

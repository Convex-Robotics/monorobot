"""Unit tests for AdapterProxy's heartbeat and close(), against an in-process stand-in server.

The stand-in answers requests in order, one at a time, as the adapter process does, so a long call keeps pings
waiting.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

import pytest

from monorobot.hal.proxy import ProxyClosed, RpcTimeoutError, build_proxy
from monorobot.hal.rpc_protocol import (
    KEEPALIVE_METHOD,
    STOP_AND_LATCH_METHOD,
)
from monorobot.hal.supervisor import AdapterProcessDied

from .proxy_fakes import _FakeSupervisor, _OneCallAtATime, _ProbeAdapter, _StopCutsIn, _wait_for

pytestmark = pytest.mark.timeout(30)

class _SlowStopAdapter(_ProbeAdapter):
    DISCONNECT_TIMEOUT_S = 25.0

@pytest.fixture
def rig():
    """Server, supervisor and a proxy pinging every 50 ms (each ping times out after 100 ms)."""
    server = _OneCallAtATime()
    supervisor = _FakeSupervisor(server.events)
    proxy = build_proxy(
        _ProbeAdapter, supervisor=supervisor, endpoints=server.endpoints,
        heartbeat_interval_s=0.05,
    )
    try:
        yield server, supervisor, proxy
    finally:
        supervisor.die()  # close() then skips the disconnect call
        proxy.close()
        server.close()

def test_heartbeat_outlives_a_long_call_and_reports_a_later_crash(rig):
    _server, supervisor, proxy = rig
    died = threading.Event()
    proxy.on_died(lambda _exc: died.set())

    # About 7 ping timeouts at this interval.
    proxy.slow(1.0)
    assert proxy._heartbeat_thread.is_alive()
    # Pings stuck behind a running call mean busy, not hung.
    assert proxy.get_health().robot.missed_heartbeats == 0

    supervisor.die()
    assert died.wait(timeout=2.0), "on_died did not fire for a crash after a long call"

def test_unanswered_pings_with_no_call_running_count_as_missed(rig):
    server, supervisor, proxy = rig
    died = threading.Event()
    proxy.on_died(lambda _exc: died.set())

    server.hung.set()
    assert _wait_for(lambda: proxy.get_health().robot.missed_heartbeats >= 4)
    assert proxy._heartbeat_thread.is_alive()
    assert not died.is_set(), "a hung but running process is not a death"

    supervisor.die()
    assert died.wait(timeout=2.0)

def test_pings_behind_a_call_past_its_timeout_count_as_missed(rig):
    """An app retrying calls against a hung process must not hide the hang as busy."""
    server, _supervisor, proxy = rig
    stop = threading.Event()

    def keep_calling() -> None:
        while not stop.is_set():
            try:
                proxy.slow(0.0, _rpc_timeout_s=0.2)
            except RpcTimeoutError:
                pass

    server.hung.set()
    caller = threading.Thread(target=keep_calling, daemon=True)
    caller.start()
    try:
        assert _wait_for(lambda: proxy.get_health().robot.missed_heartbeats >= 3)
        server.hung.clear()
        assert _wait_for(lambda: proxy.get_health().robot.missed_heartbeats == 0)
    finally:
        stop.set()
        caller.join(timeout=2.0)

def test_missed_heartbeats_reset_once_the_process_answers_again(rig):
    server, _supervisor, proxy = rig
    server.hung.set()
    assert _wait_for(lambda: proxy.get_health().robot.missed_heartbeats >= 3)
    server.hung.clear()
    assert _wait_for(lambda: proxy.get_health().robot.missed_heartbeats == 0)

def test_an_emergency_stop_reply_ahead_of_a_stuck_call_leaves_it_stuck():
    """The process answers a stop out of order, so its reply says nothing about the stuck call."""
    server = _StopCutsIn()
    supervisor = _FakeSupervisor([])
    proxy = build_proxy(
        _ProbeAdapter, supervisor=supervisor, endpoints=server.endpoints,
        heartbeat_interval_s=0.05,
    )
    try:
        with pytest.raises(RpcTimeoutError):
            proxy.slow(1.0, _rpc_timeout_s=0.2)
        assert proxy._stalled

        started = time.monotonic()
        proxy.emergency_stop()
        assert time.monotonic() - started < 0.5
        assert proxy._stalled, "the out-of-order emergency_stop reply cleared _stalled"

        assert _wait_for(lambda: not proxy._stalled)
    finally:
        supervisor.die()
        proxy.close()
        server.close()

def test_an_emergency_stop_that_times_out_leaves_pings_behind_a_long_call_busy():
    """The stop runs apart from the calls in order, so its timeout says nothing about them."""
    server = _StopCutsIn(answer_stops=False)
    supervisor = _FakeSupervisor([])
    proxy = build_proxy(
        _ProbeAdapter, supervisor=supervisor, endpoints=server.endpoints,
        heartbeat_interval_s=0.05,
    )
    caller = threading.Thread(target=proxy.slow, args=(1.5,), daemon=True)
    try:
        caller.start()
        time.sleep(0.1)
        with pytest.raises(RpcTimeoutError):
            proxy.emergency_stop(_rpc_timeout_s=0.1)
        assert not proxy._stalled, "a stop's timeout marked the process stuck"

        time.sleep(0.5)  # pings time out behind slow(1.5), which is within its own timeout
        assert caller.is_alive()
        assert proxy.get_health().robot.missed_heartbeats == 0
    finally:
        caller.join(timeout=3.0)
        supervisor.die()
        proxy.close()
        server.close()

def test_on_died_does_not_fire_for_a_clean_close(rig):
    _server, _supervisor, proxy = rig
    fired: list[AdapterProcessDied] = []
    proxy.on_died(fired.append)
    proxy.close()
    time.sleep(0.3)  # several heartbeat intervals
    assert fired == []

def test_close_disconnects_the_adapter_before_stopping_its_process():
    server = _OneCallAtATime(disconnect_s=0.3)
    supervisor = _FakeSupervisor(server.events)
    proxy = build_proxy(_ProbeAdapter, supervisor=supervisor, endpoints=server.endpoints)
    try:
        proxy.close()
        assert server.events == ["disconnected", "stopped"]
    finally:
        server.close()

def test_close_does_not_wait_out_the_heartbeats_pause():
    server = _OneCallAtATime()
    supervisor = _FakeSupervisor(server.events)
    proxy = build_proxy(
        _ProbeAdapter, supervisor=supervisor, endpoints=server.endpoints, heartbeat_interval_s=5.0,
    )
    try:
        time.sleep(0.3)
        started = time.monotonic()
        proxy.close()
        took = time.monotonic() - started
        assert server.events == ["disconnected", "stopped"]
        assert not proxy._heartbeat_thread.is_alive()
        assert took < 0.6, f"close() took {took:.2f} s"
    finally:
        server.close()

def test_close_ends_the_receivers_waits_at_once():
    took = []
    for _ in range(3):
        server = _OneCallAtATime()
        supervisor = _FakeSupervisor(server.events)
        proxy = build_proxy(_ProbeAdapter, supervisor=supervisor, endpoints=server.endpoints)
        try:
            time.sleep(0.25)
            started = time.monotonic()
            proxy.close()
            took.append(time.monotonic() - started)
            assert not proxy._cmd_thread.is_alive() and not proxy._tel_thread.is_alive()
        finally:
            server.close()
    assert max(took) < 0.06, f"each close() took (s): {took}"

@pytest.mark.parametrize("how", ["answered", "refused", "never answered", "the driver is gone"])
def test_latched_says_only_that_the_driver_answered_the_latch(rig, how: str):
    """``latched`` lets a robot that holds close beside its peers, so a latch that raised must leave it False."""
    server, supervisor, proxy = rig
    assert proxy.latched is False
    if how == "answered":
        proxy.stop_and_latch(timeout_s=1.0)
        assert proxy.latched is True
        return
    if how == "refused":
        server.refuse.add(STOP_AND_LATCH_METHOD)
        expected: type[Exception] = RuntimeError
    elif how == "never answered":
        server.hung.set()
        expected = RpcTimeoutError
    else:
        supervisor.die()
        expected = AdapterProcessDied
    with pytest.raises(expected):
        proxy.stop_and_latch(timeout_s=0.3)
    assert proxy.latched is False

def test_close_stops_the_process_once_the_disconnect_timeout_passes():
    server = _OneCallAtATime(disconnect_s=1.5)
    supervisor = _FakeSupervisor(server.events)
    proxy = build_proxy(
        _ProbeAdapter, supervisor=supervisor, endpoints=server.endpoints,
        disconnect_timeout_s=0.2, heartbeat_interval_s=0.05,
    )
    try:
        proxy.close()
        assert server.events == ["stopped"]
    finally:
        server.close()

def test_disconnect_timeout_comes_from_the_adapter_class_unless_given():
    server = _OneCallAtATime()
    supervisor = _FakeSupervisor(server.events)
    proxies = [
        build_proxy(_ProbeAdapter, supervisor=supervisor, endpoints=server.endpoints),
        build_proxy(_SlowStopAdapter, supervisor=supervisor, endpoints=server.endpoints),
        build_proxy(
            _SlowStopAdapter, supervisor=supervisor, endpoints=server.endpoints,
            disconnect_timeout_s=3.0,
        ),
    ]
    try:
        assert [p._disconnect_timeout_s for p in proxies] == [2.0, 25.0, 3.0]
    finally:
        supervisor.die()
        for p in proxies:
            p.close()
        server.close()

def _arrivals(server: _OneCallAtATime, method: str) -> list[float]:
    return [t for name, t in server.received if name == method]

def test_keepalives_go_on_through_a_slow_close_and_end_with_the_disconnect_reply():
    """The adapter process stops the robot after a spell without a keepalive; a slow close is not one."""
    server = _OneCallAtATime(disconnect_s=0.5)
    supervisor = _FakeSupervisor(server.events)
    proxy = build_proxy(
        _ProbeAdapter, supervisor=supervisor, endpoints=server.endpoints, heartbeat_interval_s=0.05,
    )

    class _SlowDevice:
        def close(self) -> None:
            time.sleep(0.5)
            server.events.append("device closed")

    proxy._device_proxies["camera"] = _SlowDevice()
    try:
        started = time.monotonic()
        proxy.close()
        keepalives_at_close = len(_arrivals(server, KEEPALIVE_METHOD))
        time.sleep(0.3)

        assert server.events == ["device closed", "disconnected", "stopped"]
        disconnect_at = _arrivals(server, "disconnect")[0]
        assert len([t for t in _arrivals(server, "_ping") if started < t < disconnect_at]) >= 5
        assert not [t for t in _arrivals(server, "_ping") if t > disconnect_at]
        keepalives = _arrivals(server, KEEPALIVE_METHOD)
        assert len([t for t in keepalives if started < t < disconnect_at]) >= 5
        # The stand-in reads what came during the disconnect once it is done: the keepalives went on.
        assert len([t for t in keepalives if t > disconnect_at]) >= 5
        assert len(keepalives) == keepalives_at_close
    finally:
        server.close()

def test_keepalives_keep_their_pace_behind_a_long_call(rig):
    """Pings wait behind a long call; keepalives are never answered, so nothing holds them up."""
    server, _supervisor, proxy = rig
    proxy.slow(1.0)
    time.sleep(0.3)
    # About 26 keepalives at one per 50 ms; a ping goes out only once the last one is answered
    # or has timed out (100 ms), so about a third as many. The bound leaves room for a busy machine.
    keepalives = len(_arrivals(server, KEEPALIVE_METHOD))
    assert keepalives >= 15
    assert len(_arrivals(server, "_ping")) < keepalives * 2 / 3

def test_an_emergency_stop_still_goes_through_while_close_waits_for_the_disconnect():
    """Once close() has begun every call is refused, except a stop while it waits for disconnect()."""
    server = _StopCutsIn()
    supervisor = _FakeSupervisor([])
    proxy = build_proxy(
        _SlowStopAdapter, supervisor=supervisor, endpoints=server.endpoints, heartbeat_interval_s=0.05,
    )
    try:
        threading.Thread(target=lambda: _ignore_errors(lambda: proxy.slow(1.0)), daemon=True).start()
        time.sleep(0.1)
        closer = threading.Thread(target=proxy.close)
        closer.start()
        assert _wait_for(lambda: proxy._stop_heartbeats)  # close() now waits for the disconnect

        assert proxy.emergency_stop() is None
        assert closer.is_alive()
        with pytest.raises(ProxyClosed):
            proxy.slow(0.0)

        closer.join(timeout=5.0)
        with pytest.raises(ProxyClosed):
            proxy.emergency_stop()
    finally:
        supervisor.die()
        proxy.close()
        server.close()

def test_a_stop_sent_as_close_stops_reading_replies_is_refused_at_once(rig):
    """A stop can pass the closed check just before close() stops reading replies; it must not
    then wait its whole timeout for a reply nobody reads."""
    _server, _supervisor, proxy = rig
    proxy._closed = True
    proxy._stop_replies = True  # where close() is once the disconnect has returned

    started = time.monotonic()
    with pytest.raises(ProxyClosed):
        proxy._call("emergency_stop", (), {}, 2.0)  # what _rpc does once past its check
    assert time.monotonic() - started < 0.5
    assert proxy._pending == {}

def _ignore_errors(call: Callable[[], object]) -> None:
    try:
        call()
    except Exception:  # noqa: BLE001
        pass

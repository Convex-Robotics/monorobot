"""The app's ``Robot`` client on a HALServer that serves a Reachy Mini on ``FakeReachyDaemon``: a head move longer
than the client's ``timeout_ms`` still returns when it ends, and a call that times out leaves the client able to
send the next one."""

from __future__ import annotations

import signal
import socket
import threading
import time
from collections.abc import Iterator

import pytest
import zmq

from monorobot.hal.adapters.pollen_reachy_mini.adapter import ReachyMiniAdapter
from monorobot.hal.server import HALServer
from monorobot.sdk import robot as sdk_robot
from monorobot.sdk.robot import HEAD_CALL_WAIT_MS, Robot
from tests.robots.fake_reachy import FakeReachyDaemon

pytestmark = pytest.mark.timeout(60)

TIMEOUT_MS = 500


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def served(monkeypatch) -> Iterator[tuple[FakeReachyDaemon, Robot]]:
    fake = FakeReachyDaemon().start()
    cmd_port, tel_port = _free_port(), _free_port()
    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    server = HALServer("pollen_reachy_mini", cmd_port, tel_port, adapter=ReachyMiniAdapter(**fake.settings))
    for sig, handler in handlers.items():
        signal.signal(sig, handler)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    monkeypatch.setattr(sdk_robot, "get_ports", lambda name: (cmd_port, tel_port))
    client = Robot("pollen_reachy_mini", timeout_ms=TIMEOUT_MS)
    try:
        yield fake, client
    finally:
        client.close()
        server._running = False
        thread.join(5.0)
        fake.close()


def test_the_head_wait_is_past_the_reachy_mini_s_own_bound_on_a_call() -> None:
    assert HEAD_CALL_WAIT_MS / 1000 > ReachyMiniAdapter.RPC_TIMEOUT_S


def test_a_sleep_longer_than_the_client_timeout_returns_when_it_ends(served) -> None:
    fake, client = served
    assert client.wake_up() is True
    fake.sleep_s = 3 * TIMEOUT_MS / 1000
    began = time.monotonic()
    assert client.sleep() is True
    assert time.monotonic() - began >= fake.sleep_s
    assert fake.motors == "disabled"
    assert client.wake_up() is True
    assert client.move_head(0.0, 0.1, 0.0, duration=3 * TIMEOUT_MS / 1000) is True
    client.emergency_stop()
    assert fake.media_requests() == []


def test_a_call_that_times_out_leaves_the_client_able_to_send(served) -> None:
    fake, client = served
    assert client.wake_up() is True
    fake.sleep_s = 2 * TIMEOUT_MS / 1000
    with pytest.raises(zmq.error.Again):
        client._call("sleep")  # with no longer wait: the client's own timeout ends it
    time.sleep(fake.sleep_s)
    client.emergency_stop()
    assert set(client.get_head_pose()) >= {"roll", "pitch", "yaw"}
    assert fake.media_requests() == []

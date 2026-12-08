"""A Go2 EDU in its own driver process, against a fake robot on loopback DDS that logs each request it answers.

The fake uses domain 77, never 0, which is the robots' own domain.
"""


from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path

import pytest

pytest.importorskip("cyclonedds")

from monorobot.hal.registry import load_adapter  # noqa: E402
from monorobot.hal.rpc_protocol import LATCHED_ERROR  # noqa: E402
from tests.robots.fake_unitree import TEST_DOMAIN, child, read_calls, wait_ready  # noqa: E402

pytestmark = [pytest.mark.integration, pytest.mark.timeout(120)]

MOTION = {"Move", "StandUp", "StandDown", "RecoveryStand", "BalanceStand", "Euler", "Hello", "Stretch"}


@pytest.fixture
def go2(tmp_path: Path, switch_env) -> Iterator[tuple[object, Path]]:
    switch_env(MONOROBOT_SIM_ONLY=None)
    log = tmp_path / "robot.jsonl"
    robot = child(f"serve_fake_robot({TEST_DOMAIN}, '127.0.0.1', None, 90.0, {str(log)!r})", wait=False)
    proxy = None
    try:
        wait_ready(log)
        proxy = load_adapter("unitree_go2", isolate=True, host="127.0.0.1", dds_domain=TEST_DOMAIN,
                             connect_retries=1)
        yield proxy, log
    finally:
        if proxy is not None:
            proxy.close()
        robot.kill()
        robot.communicate()


def _calls(log: Path) -> list[str]:
    return [call for call in read_calls(log) if call != "ready"]


def _wait_for(log: Path, name: str, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if name in _calls(log):
            return
        time.sleep(0.05)
    raise AssertionError(f"the robot was never sent {name}: {_calls(log)}")


def test_connect_reads_the_state_and_a_stop_is_the_last_motion(go2) -> None:
    proxy, log = go2
    assert proxy.is_connected() is True
    frame = proxy.get_telemetry()
    assert frame["robot"] == "unitree_go2" and len(frame["joints"]) == 12
    assert frame["joints"][:3] == pytest.approx([-0.1, 0.0, 0.1])
    assert frame["battery_pct"] == 76.0
    assert proxy.stand() is True
    proxy.move_base(0.2, 0.0, 0.0)
    _wait_for(log, "Move")
    proxy.emergency_stop()
    _wait_for(log, "StopMove")
    time.sleep(1.0)                      # the stop checks the speed 0.5 s later: the fake reports zero
    proxy.close()

    calls = _calls(log)
    assert calls[:2] == ["RecoveryStand", "Move"]
    first_stop = calls.index("StopMove")
    assert [call for call in calls[first_stop:] if call in MOTION] == []
    assert calls[-1] == "Damp"
    assert calls.count("Damp") == 1       # the stop itself did not damp: the dog had stopped


def test_the_watchdog_stops_a_walk_that_is_no_longer_fed(go2) -> None:
    proxy, log = go2
    proxy.move_base(0.2, 0.0, 0.0)
    _wait_for(log, "Move")
    _wait_for(log, "StopMove", timeout=3.0)
    assert _calls(log) == ["Move", "StopMove"]


def test_a_stop_from_the_window_latches_the_driver(go2) -> None:
    proxy, log = go2
    proxy.stop_and_latch()
    with pytest.raises(RuntimeError, match=LATCHED_ERROR):
        proxy.move_base(0.2, 0.0, 0.0)
    proxy.close()
    calls = _calls(log)
    assert "Move" not in calls and calls[0] == "StopMove"

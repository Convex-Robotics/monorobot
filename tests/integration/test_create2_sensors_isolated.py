"""The Create 2's safety sensors read by an app through the robot's own process (``isolate: true``).

The real adapter runs on a pseudo-terminal of the test's own, answered by ``FakeCreate2Firmware``.
The sim-only interlock is off for these tests alone: the only port opened is that tty.
"""

from __future__ import annotations

import time
from collections.abc import Iterator

import pytest

from monorobot.hal.adapters.irobot_create2.adapter import (
    OI_MODE_PASSIVE,
    OI_MODE_SAFE,
    OP_DRIVE_DIRECT,
    OP_QUERY_LIST,
)
from monorobot.hal.proxy import StoppedByUser
from monorobot.hal.registry import load_adapter
from tests.unit.create2_fakes import FakeCreate2Firmware, fake_create2_tty

pytestmark = pytest.mark.timeout(60)


def _wait(condition, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "condition not met in time"
        time.sleep(0.01)


@pytest.fixture
def robot(switch_env) -> Iterator[tuple[object, FakeCreate2Firmware]]:
    with fake_create2_tty() as (tty, firmware):
        switch_env(MONOROBOT_SIM_ONLY=None)          # this test's tty only: see the module docstring
        proxy = load_adapter("irobot_create2", isolate=True, port=tty, ready_timeout_s=20.0)
        try:
            _wait(lambda: proxy.get_latest_telemetry() is not None)
            yield proxy, firmware
        finally:
            proxy.close()


def test_get_sensors_crosses_the_process_boundary(robot) -> None:
    proxy, firmware = robot
    readings = proxy.get_sensors()
    assert readings["any_bump"] is False and readings["oi_mode"] == OI_MODE_SAFE
    assert readings["age_s"] is not None and readings["age_s"] < 1.0

    firmware.press_bumper(left=True)
    _wait(lambda: proxy.get_sensors()["bump_left"] is True)
    readings = proxy.get_sensors()
    assert readings["any_bump"] is True and readings["bump_right"] is False

    firmware.release_bumper()
    firmware.set_cliff("front_right")
    _wait(lambda: proxy.get_sensors()["cliff_front_right"] is True)
    readings = proxy.get_sensors()
    assert readings["any_cliff"] is True and readings["oi_mode"] == OI_MODE_PASSIVE


def test_telemetry_extra_carries_the_bumpers(robot) -> None:
    proxy, firmware = robot
    firmware.press_bumper(left=False, right=True)
    _wait(lambda: (proxy.get_latest_telemetry() or {}).get("extra", {}).get("bump_right") == 1.0)
    extra = proxy.get_latest_telemetry()["extra"]
    assert extra["bump_left"] == 0.0 and extra["oi_mode"] == float(OI_MODE_SAFE)
    assert 0.0 <= extra["sensors_age_s"] < 0.5


def test_reading_the_sensors_sends_the_robot_only_queries(robot) -> None:
    proxy, firmware = robot
    since = time.monotonic()
    for _ in range(20):
        proxy.get_sensors()
    assert set(firmware.ops(since)) <= {OP_QUERY_LIST}


def test_after_a_stop_the_sensors_still_answer_and_nothing_moves(robot) -> None:
    proxy, firmware = robot
    proxy.move_base(0.1, 0.0, 0.0)
    _wait(lambda: firmware.wheels() == (100, 100))

    proxy.stop_and_latch()
    _wait(lambda: firmware.wheels() == (0, 0))
    since = time.monotonic()

    with pytest.raises(StoppedByUser):
        proxy.move_base(0.1, 0.0, 0.0)
    firmware.press_bumper(left=True)
    _wait(lambda: proxy.get_sensors()["bump_left"] is True)
    assert proxy.get_odometry() is not None

    assert firmware.wheels() == (0, 0)
    assert OP_DRIVE_DIRECT not in firmware.ops(since)

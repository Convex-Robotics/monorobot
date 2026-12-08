"""The mobile arm class in its own driver process (``isolate: true``), on the tiny driver that drives nothing: the
base tick runs in the driver's process, and a stop from the app ends a drive to a point."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator

import pytest

from monorobot.hal.registry import load_adapter, register_adapter, unregister_adapter

pytestmark = [pytest.mark.integration, pytest.mark.timeout(60)]

SLUG = "tiny_mobile_arm_isolated"


@pytest.fixture
def robot() -> Iterator[object]:
    register_adapter(SLUG, "tests.robots.fake_mobile_arm.TinyMobileArm", cmd_port=6821, tel_port=6822)
    try:
        proxy = load_adapter(SLUG, isolate=True)
        try:
            yield proxy
        finally:
            proxy.close()
    finally:
        unregister_adapter(SLUG)


def _until_stopped(robot: object, timeout: float) -> float:
    began = time.monotonic()
    while robot.get_base_speed() != [0.0, 0.0, 0.0]:
        assert time.monotonic() - began < timeout, f"the wheels still turn {timeout} s on"
        time.sleep(0.02)
    return time.monotonic() - began


def test_the_tick_stops_the_wheels_in_the_driver_process(robot: object) -> None:
    robot.move_base(0.1, 0.0, 0.0)
    assert robot.get_base_speed() == [0.1, 0.0, 0.0]
    assert 0.3 <= _until_stopped(robot, 2.0) <= 1.0


def test_a_stop_from_the_app_ends_a_drive_to_a_point(robot: object) -> None:
    out: dict[str, object] = {}
    thread = threading.Thread(target=lambda: out.setdefault("result", robot.navigate_to(2.0, 0.0)), daemon=True)
    thread.start()
    time.sleep(0.5)                            # a read would wait behind the drive: the driver runs one call at a time
    assert thread.is_alive(), "a drive of 2 m ended on its own"
    robot.emergency_stop()                     # runs at once, beside the drive
    thread.join(5.0)
    assert not thread.is_alive() and out == {"result": False}
    assert robot.get_base_speed() == [0.0, 0.0, 0.0]


def test_a_base_speed_past_the_cap_never_reaches_the_driver(robot: object) -> None:
    from monorobot.hal.safety import SafetyViolation

    with pytest.raises(SafetyViolation):
        robot.move_base(0.5, 0.0, 0.0)
    assert robot.get_base_speed() == [0.0, 0.0, 0.0]

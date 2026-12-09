"""A myCobot 280 in its own driver process, through real pyserial, on a pseudo-terminal answered by ``FakeMyCobot``.

The sim-only interlock is off for these tests alone: the only port opened is that pseudo-terminal.
"""


from __future__ import annotations

import math
import time
from collections.abc import Iterator

import pytest

from monorobot.hal.registry import load_adapter
from monorobot.hal.rpc_protocol import LATCHED_ERROR
from tests.robots.fake_mycobot import FakeMyCobot, MyCobotPty

pytestmark = pytest.mark.timeout(60)

GET_ANGLES, SEND_ANGLES, STOP = 0x20, 0x22, 0x29


@pytest.fixture
def arm(switch_env) -> Iterator[tuple[str, FakeMyCobot]]:
    fake = FakeMyCobot(top_deg_s=160.0)
    with MyCobotPty(fake) as device:
        switch_env(MONOROBOT_SIM_ONLY=None)          # this test's pseudo-terminal only: see the module docstring
        yield device.path, fake


def _after_first_stop(fake: FakeMyCobot) -> list[int]:
    codes = fake.codes()
    return codes[codes.index(STOP):]


def test_a_move_then_a_stop_then_the_close(arm: tuple[str, FakeMyCobot]) -> None:
    path, fake = arm
    proxy = load_adapter("elephant_mycobot_280", isolate=True, port=path)
    target = [0.1, 0.2, -0.2, 0.1, -0.1, 0.2]
    try:
        assert proxy.is_connected() is True
        assert proxy.get_firmware_versions() == {"system": 3.5, "basic": 1.0}
        assert proxy.move_joints(target, 1.0) is True
        assert proxy.get_joint_positions() == pytest.approx(target, abs=math.radians(1.0))
        proxy.emergency_stop()
        # The stand-in reads the pseudo-terminal on its own thread: the driver's last stop can still be on its way
        # when the call returns, and would then count as sent by the close.
        deadline = time.monotonic() + 5.0
        while STOP not in fake.codes() or _after_first_stop(fake).count(STOP) < 3:
            assert time.monotonic() < deadline, "the stand-in never saw the driver's three stops"
            time.sleep(0.01)
        sent_before_close = len(fake.received)
    finally:
        proxy.close()
    assert fake.fresh_mode == 1
    assert fake.sent_angles[0] == (pytest.approx([math.degrees(v) for v in target], abs=0.01), 50)
    assert _after_first_stop(fake).count(STOP) == 3
    assert SEND_ANGLES not in _after_first_stop(fake)
    assert set(fake.codes()[sent_before_close:]) <= {GET_ANGLES}, "the close sent more than telemetry's readings"
    assert proxy.exit_effect == "hold"
    assert fake.forbidden == []


def test_a_stop_from_the_window_latches_the_driver(arm: tuple[str, FakeMyCobot]) -> None:
    path, fake = arm
    proxy = load_adapter("elephant_mycobot_280", isolate=True, port=path)
    try:
        proxy.stop_and_latch()
        with pytest.raises(RuntimeError, match=LATCHED_ERROR):
            proxy.move_joints([0.0] * 6, 0.5)
    finally:
        proxy.close()
    assert STOP in fake.codes()
    assert fake.sent_angles == [] and fake.forbidden == []


def test_the_end_of_an_app_with_no_stop_sends_nothing(arm: tuple[str, FakeMyCobot]) -> None:
    path, fake = arm
    proxy = load_adapter("elephant_mycobot_280", isolate=True, port=path)
    try:
        assert proxy.move_joints([0.05] * 6, 1.0) is True
        sent_before_close = len(fake.received)
    finally:
        proxy.close()
    assert set(fake.codes()[sent_before_close:]) <= {GET_ANGLES}, "the close sent more than telemetry's readings"
    assert STOP not in fake.codes() and fake.forbidden == []
    assert proxy.exit_effect == "hold"

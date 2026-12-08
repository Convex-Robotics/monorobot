"""A UR5e in its own driver process, on ``FakeUrController`` in this one: connect, a move, a stop, the close. The stop
is the last program the controller gets that could move the arm, and nothing moves after it."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from monorobot.hal.registry import load_adapter
from monorobot.hal.rpc_protocol import LATCHED_ERROR
from tests.robots.fake_ur import SECONDARY, FakeUrController

pytestmark = pytest.mark.timeout(60)

TARGET = [0.2, -1.4, 0.3, -1.4, 0.2, 0.1]


@pytest.fixture
def fake(switch_env) -> Iterator[FakeUrController]:
    # A real robot type loads only with the sim-only switch off; its controller here is the stand-in.
    switch_env(MONOROBOT_SIM_ONLY=None)
    controller = FakeUrController().start()
    yield controller
    controller.close()


def _is_stop(sent) -> bool:
    return sent.channel == SECONDARY and sent.what.startswith("def monorobot_stop():")


def test_a_move_then_a_stop_then_the_close(fake: FakeUrController) -> None:
    proxy = load_adapter("universal_robots_ur5e", isolate=True, **fake.settings)
    try:
        assert proxy.is_connected() is True
        assert proxy.move_joints(TARGET, 1.0) is True
        assert proxy.get_joint_positions() == pytest.approx(TARGET)
        proxy.emergency_stop()
        fake.recorder.wait_for(_is_stop)
    finally:
        proxy.close()
    sent = fake.recorder.sent
    first_stop = next(i for i, s in enumerate(sent) if _is_stop(s))
    assert any(s.moves for s in sent[:first_stop]), "the move never reached the controller"
    assert [s for s in sent[first_stop:] if s.moves] == []
    assert not fake.moving


def test_a_stop_from_the_window_latches_the_driver(fake: FakeUrController) -> None:
    proxy = load_adapter("universal_robots_ur5e", isolate=True, **fake.settings)
    try:
        proxy.stop_and_latch()
        with pytest.raises(RuntimeError, match=LATCHED_ERROR):
            proxy.move_joints(TARGET, 0.5)
    finally:
        proxy.close()
    fake.recorder.wait_for(_is_stop)
    assert [s for s in fake.recorder.sent if s.moves] == []

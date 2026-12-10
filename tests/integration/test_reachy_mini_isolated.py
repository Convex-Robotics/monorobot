"""A Reachy Mini in its own driver process, on ``FakeReachyDaemon`` in this one: connect, a move, a stop during a
slow move, the latch and the close. After the stop nothing moves."""

from __future__ import annotations

import threading
from collections.abc import Iterator

import pytest

from monorobot.hal.registry import load_adapter
from monorobot.hal.rpc_protocol import LATCHED_ERROR
from tests.robots.fake_reachy import FakeReachyDaemon
from tests.waiting import until

pytestmark = pytest.mark.timeout(60)


@pytest.fixture
def fake(switch_env) -> Iterator[FakeReachyDaemon]:
    # A real robot type loads only with the sim-only switch off; its daemon here is the stand-in.
    switch_env(MONOROBOT_SIM_ONLY=None)
    daemon = FakeReachyDaemon().start()
    yield daemon
    daemon.close()


def _is_cancel(sent) -> bool:
    return sent.what == "POST /api/move/stop"


def test_a_move_then_a_stop_during_a_slow_move_then_the_close(fake: FakeReachyDaemon) -> None:
    proxy = load_adapter("pollen_reachy_mini", isolate=True, **fake.settings)
    try:
        assert proxy.is_connected() is True
        assert proxy.move_head(0.1, 0.0, 0.2, duration=0.2) is True
        pose = proxy.get_head_pose()
        assert pose["roll"] == pytest.approx(0.1) and pose["yaw"] == pytest.approx(0.2)
        out: dict = {}
        thread = threading.Thread(target=lambda: out.setdefault("result", proxy.move_head(0.0, 0.5, 0.0,
                                                                                          duration=5.0)),
                                  daemon=True)
        thread.start()
        until(lambda: fake.moving, "the head to move")
        proxy.emergency_stop()
        fake.recorder.wait_for(_is_cancel)
        thread.join(5.0)
        assert out.get("result") is False
    finally:
        proxy.close()
    sent = fake.recorder.sent
    first_cancel = next(i for i, s in enumerate(sent) if _is_cancel(s))
    assert any(s.moves for s in sent[:first_cancel]), "the move never reached the daemon"
    assert [s for s in sent[first_cancel:] if s.moves] == []
    assert not fake.moving and fake.motors == "enabled"
    assert fake.media_requests() == []


def test_a_stop_from_the_window_latches_the_driver(fake: FakeReachyDaemon) -> None:
    proxy = load_adapter("pollen_reachy_mini", isolate=True, **fake.settings)
    try:
        proxy.stop_and_latch()
        with pytest.raises(RuntimeError, match=LATCHED_ERROR):
            proxy.move_head(0.0, 0.1, 0.0)
    finally:
        proxy.close()
    assert [s for s in fake.recorder.sent if s.moves] == []

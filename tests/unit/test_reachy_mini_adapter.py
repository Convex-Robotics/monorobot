"""The Reachy Mini driver against ``FakeReachyDaemon``: what connect reads, what each move sends and when it is True,
the stop and the latch, and that nothing asks for the camera or the microphones."""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Iterator

import pytest

from monorobot.hal.adapters.pollen_reachy_mini import ReachyMiniAdapter
from monorobot.hal.adapters.pollen_reachy_mini import adapter as reachy_adapter
from monorobot.hal.adapters.pollen_reachy_mini import client as reachy_client
from monorobot.hal.adapters.pollen_reachy_mini.adapter import call_budget_s, parse_version
from monorobot.hal.base import HEAD_POSE_KEYS
from monorobot.hal.safety import SafetyViolation
from tests.robots.fake_reachy import AWAKE_ANTENNAS, FakeReachyDaemon
from tests.waiting import until

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

GOTO = "POST /api/move/goto"
STOP = "POST /api/move/stop"


@pytest.fixture
def fake() -> Iterator[FakeReachyDaemon]:
    daemon = FakeReachyDaemon().start()
    yield daemon
    daemon.close()


@pytest.fixture
def head(fake: FakeReachyDaemon) -> Iterator[ReachyMiniAdapter]:
    adapter = ReachyMiniAdapter(**fake.settings)
    assert adapter.connect() is True
    yield adapter
    adapter.disconnect()


def _sent(fake: FakeReachyDaemon, what: str) -> list:
    return [s for s in fake.recorder.sent if s.what == what]


def _slow(head: ReachyMiniAdapter, call) -> tuple[threading.Thread, dict]:
    out: dict = {}
    thread = threading.Thread(target=lambda: out.setdefault("result", call()), daemon=True)
    thread.start()
    return thread, out


# ---------------------------------------------------------------------------------------------- connect


def test_connect_reads_and_moves_nothing(fake: FakeReachyDaemon) -> None:
    adapter = ReachyMiniAdapter(**fake.settings)
    assert fake.recorder.sent == [], "building the driver sent something"
    assert adapter.connect() is True
    assert [s.what for s in fake.recorder.sent] == [
        "GET /api/daemon/status", "GET /api/motors/status", "GET /api/state/full"]
    fake.recorder.assert_still_since(0)
    assert adapter.get_daemon_info() == {"version": "1.14.0", "robot_name": "reachy_mini", "wireless": False,
                                         "simulated": False}
    adapter.disconnect()
    assert adapter.is_connected() is False


@pytest.mark.parametrize(("version", "ok"), [
    ("1.14.0", True), ("1.14.3", True), ("1.15.0", True), ("1.13.9", False), ("2.0.0", False), ("0.9.1", False),
    (None, False), ("dev", False),
])
def test_connect_checks_the_daemon_version(fake: FakeReachyDaemon, version: str | None, ok: bool,
                                           caplog: pytest.LogCaptureFixture) -> None:
    fake.version = version
    adapter = ReachyMiniAdapter(**fake.settings)
    with caplog.at_level(logging.WARNING):
        assert adapter.connect() is ok
    if not ok:
        assert "version" in caplog.text
    if version == "1.15.0":
        assert "newer than 1.14" in caplog.text
    fake.recorder.assert_still_since(0)


@pytest.mark.parametrize("state", ["stopped", "starting", "error", "not_initialized"])
def test_a_daemon_that_is_not_running_is_refused_and_never_started(fake: FakeReachyDaemon, state: str,
                                                                    caplog: pytest.LogCaptureFixture) -> None:
    fake.daemon_state = state
    adapter = ReachyMiniAdapter(**fake.settings)
    assert adapter.connect() is False
    assert "never starts it" in caplog.text
    assert [s.what for s in fake.recorder.sent] == ["GET /api/daemon/status"]


def test_no_daemon_is_a_false_connect(fake: FakeReachyDaemon) -> None:
    fake.refuse_connections()
    adapter = ReachyMiniAdapter(**fake.settings, request_timeout_s=0.5)
    assert adapter.connect() is False
    assert adapter.is_connected() is False
    with pytest.raises(RuntimeError, match="not connected"):
        adapter.get_head_pose()


def test_a_proxy_in_the_environment_is_never_used(fake: FakeReachyDaemon, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("HTTP_PROXY", "http_proxy", "ALL_PROXY"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    adapter = ReachyMiniAdapter(**fake.settings)
    assert adapter.connect() is True


def test_motors_off_are_said_at_connect(fake: FakeReachyDaemon, caplog: pytest.LogCaptureFixture) -> None:
    fake.motors = "disabled"
    adapter = ReachyMiniAdapter(**fake.settings)
    with caplog.at_level(logging.WARNING):
        assert adapter.connect() is True
    assert "wake_up()" in caplog.text


@pytest.mark.parametrize("settings", [
    {"host": ""}, {"host": "reachy mini"}, {"host": "http://x"}, {"host": None}, {"net_port": 0},
    {"net_port": "8000"}, {"request_timeout_s": -1.0}, {"request_timeout_s": True}, {"request_timeout_s": 5.5},
    {"request_timeout_s": 30.0},
])
def test_bad_settings_are_refused_at_build(settings: dict) -> None:
    with pytest.raises(ValueError):
        ReachyMiniAdapter(**{"host": "localhost", **settings})


def test_versions_are_read() -> None:
    assert parse_version("1.14.0") == (1, 14, 0)
    assert parse_version("1.14.0rc1") == (1, 14, 0)
    assert parse_version("v1.14") is None and parse_version(None) is None


# ---------------------------------------------------------------------------------------------- moves


def test_move_head_is_one_timed_move_relative_to_the_body(fake: FakeReachyDaemon) -> None:
    fake.present.body_yaw = fake.target.body_yaw = 0.5
    head = ReachyMiniAdapter(**fake.settings)
    assert head.connect() is True
    began = time.monotonic()
    assert head.move_head(0.1, -0.2, 0.3, duration=0.4) is True
    assert time.monotonic() - began >= 0.4, "the move did not block for its duration"
    (sent,) = _sent(fake, GOTO)
    body = sent.args[1]
    assert body["duration"] == 0.4 and body["interpolation"] == "minjerk"
    assert body["head_pose"] == {"x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.1, "pitch": -0.2,
                                 "yaw": pytest.approx(0.8)}
    assert "body_yaw" not in body and "antennas" not in body
    pose = head.get_head_pose()
    assert pose["roll"] == pytest.approx(0.1) and pose["pitch"] == pytest.approx(-0.2)
    assert pose["yaw"] == pytest.approx(0.3) and pose["body_yaw"] == pytest.approx(0.5)
    head.disconnect()


def test_the_head_turns_with_the_body(head: ReachyMiniAdapter, fake: FakeReachyDaemon) -> None:
    assert head.move_head(0.0, 0.1, 0.2, duration=0.1) is True
    assert head.turn_body(1.0, duration=0.2) is True
    body = _sent(fake, GOTO)[-1].args[1]
    assert body["body_yaw"] == 1.0 and body["head_pose"]["yaw"] == pytest.approx(1.2)
    assert body["head_pose"]["pitch"] == pytest.approx(0.1)
    pose = head.get_head_pose()
    assert pose["body_yaw"] == pytest.approx(1.0) and pose["yaw"] == pytest.approx(0.2)


def test_antennas_go_right_then_left(head: ReachyMiniAdapter, fake: FakeReachyDaemon) -> None:
    assert head.set_antennas(0.5, -1.0, duration=0.1) is True
    body = _sent(fake, GOTO)[-1].args[1]
    assert body["antennas"] == [0.5, -1.0] and "head_pose" not in body and "body_yaw" not in body
    pose = head.get_head_pose()
    assert (pose["right_antenna"], pose["left_antenna"]) == (pytest.approx(0.5), pytest.approx(-1.0))


def test_look_at_turns_the_head_by_the_shortest_turn(head: ReachyMiniAdapter, fake: FakeReachyDaemon) -> None:
    assert head.look_at(1.0, 0.0, 0.0, duration=0.1) is True
    assert _sent(fake, GOTO)[-1].args[1]["head_pose"] == {"x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0,
                                                          "yaw": 0.0}
    assert head.look_at(1.0, 0.5, 0.0, duration=0.1) is True
    pose = _sent(fake, GOTO)[-1].args[1]["head_pose"]
    assert pose["yaw"] == pytest.approx(math.atan2(0.5, 1.0)) and pose["pitch"] == pytest.approx(0.0, abs=1e-12)
    assert head.look_at(1.0, 0.0, -0.5, duration=0.1) is True              # below ahead: the head tips down
    assert _sent(fake, GOTO)[-1].args[1]["head_pose"]["pitch"] == pytest.approx(math.atan2(0.5, 1.0))


@pytest.mark.parametrize("point", [(-1.0, 0.0, 0.0), (0.2, 1.0, 0.0), (0.5, 0.0, -1.0), (1.0, 0.0, 1.0)])
def test_look_at_refuses_a_point_past_the_heads_limits(head: ReachyMiniAdapter, fake: FakeReachyDaemon,
                                                       point: tuple[float, float, float]) -> None:
    mark = fake.recorder.mark()
    with pytest.raises(SafetyViolation, match="nothing was sent"):
        head.look_at(*point, duration=0.1)
    fake.recorder.assert_still_since(mark)


def test_look_at_counts_the_head_yaw_from_the_body(fake: FakeReachyDaemon) -> None:
    fake.present.body_yaw = fake.target.body_yaw = 1.5                     # the body faces left
    head = ReachyMiniAdapter(**fake.settings)
    assert head.connect() is True
    with pytest.raises(SafetyViolation, match="from the body"):
        head.look_at(1.0, -0.2, 0.0, duration=0.1)                         # ahead and a little right
    assert head.look_at(0.2, 1.0, 0.0, duration=0.1) is True               # to the left, where the body faces
    head.disconnect()


def test_limits_are_checked_before_anything_is_sent(head: ReachyMiniAdapter, fake: FakeReachyDaemon) -> None:
    mark = fake.recorder.mark()
    with pytest.raises(SafetyViolation):
        head.move_head(math.radians(41.0), 0.0, 0.0)
    with pytest.raises(SafetyViolation):
        head.move_head(0.0, 0.0, math.radians(66.0))
    with pytest.raises(SafetyViolation):
        head.turn_body(math.radians(161.0))
    with pytest.raises(SafetyViolation):
        head.set_antennas(3.2, 0.0)
    with pytest.raises(SafetyViolation):
        head.move_head(0.0, 0.0, 0.0, duration=0.05)
    with pytest.raises(SafetyViolation):
        head.move_head(0.0, 0.0, 0.0, duration=11.0)
    assert fake.recorder.since(mark) == []


def test_a_move_another_program_replaced_is_false(head: ReachyMiniAdapter, fake: FakeReachyDaemon,
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    # The daemon gives the move an id but runs another program's move instead (its busy refusal).
    real = fake._begin
    monkeypatch.setattr(fake, "_begin", lambda target, duration, then=None: "refused-id")
    assert head.move_head(0.0, 0.2, 0.0, duration=0.1) is False
    monkeypatch.setattr(fake, "_begin", real)
    assert head.move_head(0.0, 0.2, 0.0, duration=0.1) is True


def test_a_move_is_refused_while_another_programs_move_runs(head: ReachyMiniAdapter,
                                                            fake: FakeReachyDaemon) -> None:
    fake.foreign_move(1.0)
    mark = fake.recorder.mark()
    with pytest.raises(RuntimeError, match="a move another program started through its HTTP API"):
        head.move_head(0.0, 0.0, 0.1, duration=0.1)
    fake.recorder.assert_still_since(mark)
    assert _sent(fake, STOP) == [], "the driver cancelled another program's move without a stop"


def test_motors_off_refuse_moves_until_wake_up(head: ReachyMiniAdapter, fake: FakeReachyDaemon) -> None:
    fake.motors = "disabled"
    mark = fake.recorder.mark()
    for call in (lambda: head.move_head(0.0, 0.0, 0.0, duration=0.1), lambda: head.set_antennas(0.0, 0.0),
                 lambda: head.turn_body(0.0), lambda: head.look_at(1.0, 0.0, 0.0)):
        with pytest.raises(RuntimeError, match="wake_up"):
            call()
    fake.recorder.assert_still_since(mark)
    assert head.wake_up() is True
    whats = [s.what for s in fake.recorder.since(mark) if s.moves]
    assert whats == ["POST /api/motors/set_mode/enabled", "POST /api/move/play/wake_up"]
    assert head.get_motor_mode() == "enabled"
    assert head.get_head_pose()["right_antenna"] == pytest.approx(AWAKE_ANTENNAS[0])
    assert head.move_head(0.0, 0.1, 0.0, duration=0.1) is True


def test_sleep_is_not_refused_with_the_motors_off(head: ReachyMiniAdapter, fake: FakeReachyDaemon) -> None:
    fake.motors = "disabled"
    mark = fake.recorder.mark()
    assert head.sleep() is True
    assert [s.what for s in fake.recorder.since(mark) if s.moves] == ["POST /api/move/play/goto_sleep"]
    assert head.get_motor_mode() == "disabled"


def test_wake_up_with_the_motors_on_does_not_turn_them_on_again(head: ReachyMiniAdapter,
                                                                fake: FakeReachyDaemon) -> None:
    mark = fake.recorder.mark()
    assert head.wake_up() is True
    assert [s.what for s in fake.recorder.since(mark) if s.moves] == ["POST /api/move/play/wake_up"]


def test_a_daemon_that_has_commanded_nothing_yet_wakes_up(fake: FakeReachyDaemon) -> None:
    fake.motors, fake.commanded = "disabled", False                    # just started, motors off, no target
    head = ReachyMiniAdapter(**fake.settings)
    assert head.connect() is True
    assert head.wake_up() is True
    assert head.move_head(0.0, 0.1, 0.0, duration=0.1) is True
    head.disconnect()


def test_a_body_turn_with_no_target_yet_keeps_the_head_where_it_is(fake: FakeReachyDaemon) -> None:
    fake.commanded = False                                             # motors on, but nothing commanded
    fake.present.head["pitch"] = 0.2
    head = ReachyMiniAdapter(**fake.settings)
    assert head.connect() is True
    assert head.turn_body(0.4, duration=0.1) is True
    body = _sent(fake, GOTO)[-1].args[1]
    assert body["head_pose"]["pitch"] == pytest.approx(0.2) and body["head_pose"]["yaw"] == pytest.approx(0.4)
    head.disconnect()


def test_sleep_ends_with_the_motors_off(head: ReachyMiniAdapter, fake: FakeReachyDaemon) -> None:
    assert head.sleep() is True
    assert head.get_motor_mode() == "disabled"
    with pytest.raises(RuntimeError, match="wake_up"):
        head.move_head(0.0, 0.0, 0.0)


def test_a_move_that_runs_late_is_cancelled(head: ReachyMiniAdapter, fake: FakeReachyDaemon,
                                            monkeypatch: pytest.MonkeyPatch) -> None:
    from monorobot.hal.adapters.pollen_reachy_mini import adapter as module

    monkeypatch.setattr(module, "MOVE_MARGIN_S", 0.2)
    real = fake._begin
    monkeypatch.setattr(fake, "_begin", lambda target, duration, then=None: real(target, duration + 5.0, then))
    assert head.move_head(0.0, 0.1, 0.0, duration=0.1) is False
    assert len(_sent(fake, STOP)) == 1 and not fake.moving


def test_wake_up_and_sleep_turn_the_body_to_face_front(head: ReachyMiniAdapter, fake: FakeReachyDaemon) -> None:
    assert head.turn_body(1.0, duration=0.1) is True
    assert head.sleep() is True
    assert head.get_head_pose()["body_yaw"] == pytest.approx(0.0)
    fake.present.body_yaw = fake.target.body_yaw = 0.8                 # turned by hand while limp
    assert head.wake_up() is True
    assert head.get_head_pose()["body_yaw"] == pytest.approx(0.0)


def _turned_far_left(fake: FakeReachyDaemon, body: float, head_yaw: float) -> ReachyMiniAdapter:
    """The body turned far round, the head's base-frame yaw ``head_yaw`` as the daemon reads it (in -pi..pi)."""
    fake.present.body_yaw = fake.target.body_yaw = body
    fake.present.head["yaw"] = fake.target.head["yaw"] = head_yaw
    head = ReachyMiniAdapter(**fake.settings)
    assert head.connect() is True
    return head


@pytest.mark.parametrize("call", [
    lambda h: h.move_head(0.0, 0.0, 1.1, duration=0.2),               # 2.4 + 1.1 rad, past straight behind
    lambda h: h.turn_body(2.7, duration=0.2),                         # the head, 0.6 from the body, follows past it
    lambda h: h.look_at(math.cos(-3.0), math.sin(-3.0), 0.0, duration=0.2),   # 0.88 rad from the body
], ids=["move_head", "turn_body", "look_at"])
def test_a_move_through_straight_behind_is_refused(fake: FakeReachyDaemon, call) -> None:
    # The daemon turns the base-frame yaw as a plain number in -pi..pi, so it would make this turn through the front.
    head = _turned_far_left(fake, 2.4, 3.0)
    mark = fake.recorder.mark()
    with pytest.raises(SafetyViolation, match="straight behind"):
        call(head)
    assert [s for s in fake.recorder.since(mark) if s.moves] == []
    assert fake.widest_from_body == 0.0
    head.disconnect()


def test_moves_near_straight_behind_keep_the_head_within_its_limit_from_the_body(fake: FakeReachyDaemon) -> None:
    head = _turned_far_left(fake, 2.4, 3.0)
    limit = math.radians(65.0) + reachy_adapter.TARGET_TOLERANCE_RAD
    assert head.move_head(0.0, 0.0, 0.7, duration=0.2) is True        # base-frame yaw 3.1, short of pi
    assert head.turn_body(2.0, duration=0.2) is True
    assert head.look_at(-1.0, 0.5, 0.0, duration=0.2) is True
    assert head.wake_up() is True
    assert 0.5 < fake.widest_from_body <= limit
    head.disconnect()


def test_a_head_already_past_straight_behind_is_not_swung_back_the_long_way(fake: FakeReachyDaemon) -> None:
    head = _turned_far_left(fake, 2.5, -3.0)                           # 0.78 rad from the body, past pi
    mark = fake.recorder.mark()
    for call in (lambda: head.move_head(0.0, 0.0, 0.0, duration=0.2), head.wake_up, head.sleep):
        with pytest.raises(SafetyViolation, match="long way round"):
            call()
    assert [s for s in fake.recorder.since(mark) if s.moves] == []
    head.disconnect()


def test_a_failed_poll_cancels_the_move(head: ReachyMiniAdapter, fake: FakeReachyDaemon) -> None:
    # A daemon that is still up but answers the running list with an error status while the move runs.
    real = fake._running
    fake.server._routes[("GET", "/api/move/running")] = \
        lambda q, b: (500, {"detail": "Internal Server Error"}) if fake.moving else real(q, b)
    began = time.monotonic()
    assert head.move_head(0.0, 0.5, 0.0, duration=5.0) is False
    assert time.monotonic() - began < 2.0
    (sent,) = _sent(fake, GOTO)
    assert [s.args[1]["uuid"] for s in _sent(fake, STOP)] and sent.at < _sent(fake, STOP)[0].at
    assert not fake.moving
    assert head.is_connected() is True                                  # an error status is not a lost link


def test_a_failed_check_after_the_move_cancels_it_too(head: ReachyMiniAdapter, fake: FakeReachyDaemon) -> None:
    real = fake._state
    fake.server._routes[("GET", "/api/state/full")] = \
        lambda q, b: (500, {"detail": "Internal Server Error"}) if _sent(fake, GOTO) else real(q, b)
    assert head.move_head(0.0, 0.2, 0.0, duration=0.1) is False
    assert len(_sent(fake, STOP)) == 1 and not fake.moving


def test_a_stop_after_the_motors_go_on_sends_no_wake_up_move(head: ReachyMiniAdapter, fake: FakeReachyDaemon,
                                                              monkeypatch: pytest.MonkeyPatch) -> None:
    fake.motors = "disabled"
    real = head._daemon.enable_motors

    def enable_then_stop() -> None:
        real()
        head.emergency_stop()

    monkeypatch.setattr(head._daemon, "enable_motors", enable_then_stop)
    mark = fake.recorder.mark()
    assert head.wake_up() is False
    assert [s.what for s in fake.recorder.since(mark) if s.moves] == ["POST /api/motors/set_mode/enabled"]
    assert not fake.moving


def test_a_call_fits_its_rpc_timeout_however_slow_each_request_is() -> None:
    longest = reachy_adapter.MAX_REQUEST_TIMEOUT_S
    assert ReachyMiniAdapter.RPC_TIMEOUT_S >= call_budget_s(longest)
    assert ReachyMiniAdapter("localhost", request_timeout_s=longest).request_timeout_s == longest


@pytest.mark.parametrize(("name", "call", "motors"), [
    ("move_head", lambda h: h.move_head(0.0, 0.1, 0.1, duration=0.1), "enabled"),
    ("look_at", lambda h: h.look_at(1.0, 0.2, 0.0, duration=0.1), "enabled"),
    ("set_antennas", lambda h: h.set_antennas(0.1, -0.1, duration=0.1), "enabled"),
    ("turn_body", lambda h: h.turn_body(0.3, duration=0.1), "enabled"),
    ("wake_up", lambda h: h.wake_up(), "disabled"),
    ("sleep", lambda h: h.sleep(), "enabled"),
])
def test_no_move_makes_more_requests_than_its_budget_counts(fake: FakeReachyDaemon, name: str, call,
                                                            motors: str) -> None:
    fake.motors, fake.commanded = motors, False                         # the targets need a second request
    head = ReachyMiniAdapter(**fake.settings)
    assert head.connect() is True
    mark = fake.recorder.mark()
    assert call(head) is True
    sent = [s.what for s in fake.recorder.since(mark)]
    starts = {"POST /api/move/goto", "POST /api/move/play/wake_up", "POST /api/move/play/goto_sleep"}
    started = max(i for i, what in enumerate(sent) if what in starts)
    last_poll = max(i for i, what in enumerate(sent) if what == "GET /api/move/running")
    assert started + 1 <= reachy_adapter.REQUESTS_BEFORE, (name, sent)
    assert len(sent) - last_poll - 1 <= reachy_adapter.REQUESTS_AFTER, (name, sent)
    head.disconnect()


# ---------------------------------------------------------------------------------------------- stop and latch


def test_a_stop_during_a_move_cancels_it_and_leaves_the_motors_on(head: ReachyMiniAdapter,
                                                                  fake: FakeReachyDaemon) -> None:
    thread, out = _slow(head, lambda: head.move_head(0.0, 0.5, 0.0, duration=5.0))
    until(lambda: fake.moving, "the head to move")
    move = _sent(fake, GOTO)[-1]
    began = time.monotonic()
    head.emergency_stop()
    thread.join(2.0)
    assert not thread.is_alive() and out["result"] is False
    assert time.monotonic() - began < 1.5
    assert not fake.moving and fake.motors == "enabled"
    cancelled = [s.args[1]["uuid"] for s in _sent(fake, STOP)]
    assert cancelled and set(cancelled) == {fake.cancels[0]}
    assert move.at < _sent(fake, STOP)[0].at
    pitch = head.get_head_pose()["pitch"]
    assert 0.0 < pitch < 0.5, "the head did not stop part way"
    mark = fake.recorder.mark()
    time.sleep(0.2)
    fake.recorder.assert_still_since(mark)
    assert head.get_head_pose()["pitch"] == pytest.approx(pitch)


def test_a_stop_cancels_another_programs_move_too(head: ReachyMiniAdapter, fake: FakeReachyDaemon) -> None:
    other = fake.foreign_move(5.0)
    head.emergency_stop()
    assert other in fake.cancels and not fake.moving


def test_a_stop_before_connect_sends_nothing_and_after_disconnect_still_reaches_the_daemon(
        fake: FakeReachyDaemon) -> None:
    adapter = ReachyMiniAdapter(**fake.settings)
    adapter.emergency_stop()
    assert fake.recorder.sent == []
    assert adapter.connect() is True
    adapter.disconnect()
    other = fake.foreign_move(5.0)
    adapter.emergency_stop()
    assert other in fake.cancels


def test_a_stop_with_no_daemon_does_not_raise(fake: FakeReachyDaemon, caplog: pytest.LogCaptureFixture) -> None:
    adapter = ReachyMiniAdapter(**fake.settings, request_timeout_s=0.5)
    assert adapter.connect() is True
    fake.refuse_connections()
    adapter.emergency_stop()
    assert "may not have reached the daemon" in caplog.text


def test_a_latched_head_refuses_every_move_and_connect(head: ReachyMiniAdapter, fake: FakeReachyDaemon) -> None:
    head._stop_and_latch()
    mark = fake.recorder.mark()
    assert head.move_head(0.0, 0.1, 0.0, duration=0.1) is False
    assert head.look_at(1.0, 0.0, 0.0, duration=0.1) is False
    assert head.set_antennas(0.0, 0.0, duration=0.1) is False
    assert head.turn_body(0.2, duration=0.1) is False
    assert head.wake_up() is False and head.sleep() is False
    head.disconnect()
    assert head.connect() is False
    fake.recorder.assert_still_since(mark)


def test_a_latch_during_a_move_ends_it(head: ReachyMiniAdapter, fake: FakeReachyDaemon) -> None:
    thread, out = _slow(head, lambda: head.turn_body(1.0, duration=5.0))
    time.sleep(0.3)
    head._stop_and_latch()
    thread.join(2.0)
    assert out["result"] is False and not fake.moving


def test_a_lost_daemon_during_a_move_is_false_and_disconnected(head: ReachyMiniAdapter,
                                                               fake: FakeReachyDaemon) -> None:
    thread, out = _slow(head, lambda: head.move_head(0.0, 0.3, 0.0, duration=3.0))
    time.sleep(0.3)
    fake.refuse_connections()
    thread.join(5.0)
    assert out["result"] is False and head.is_connected() is False


# ---------------------------------------------------------------------------------------------- reads


def test_reads_and_telemetry(head: ReachyMiniAdapter, fake: FakeReachyDaemon) -> None:
    assert head.move_head(0.1, 0.0, 0.0, duration=0.1) is True
    mark = fake.recorder.mark()
    pose = head.get_head_pose()
    assert tuple(pose) == HEAD_POSE_KEYS
    assert head.get_joint_positions() == [pose[key] for key in HEAD_POSE_KEYS]
    frame = head.get_telemetry()
    assert frame.robot == "pollen_reachy_mini" and frame.joints == pytest.approx(head.get_joint_positions())
    qx, qy, qz, qw = frame.pose[3:]
    assert math.hypot(qx, qy, qz, qw) == pytest.approx(1.0) and qx == pytest.approx(math.sin(0.05))
    fake.recorder.assert_still_since(mark)


def test_nothing_asks_for_the_camera_the_microphones_or_the_imu(head: ReachyMiniAdapter,
                                                                fake: FakeReachyDaemon) -> None:
    head.get_head_pose()
    head.get_telemetry()
    assert head.move_head(0.0, 0.1, 0.0, duration=0.1) is True
    assert head.look_at(1.0, 0.1, 0.0, duration=0.1) is True
    assert head.set_antennas(0.1, 0.1, duration=0.1) is True
    assert head.turn_body(0.1, duration=0.1) is True
    assert head.wake_up() is True and head.sleep() is True
    head.emergency_stop()
    assert fake.media_requests() == []
    paths = {s.what.split(" ", 1)[1] for s in fake.recorder.sent}
    assert paths <= {"/api/daemon/status", "/api/motors/status", "/api/motors/set_mode/enabled",
                     "/api/state/full", "/api/move/running", "/api/move/goto", "/api/move/stop",
                     "/api/move/play/wake_up", "/api/move/play/goto_sleep"}


# ---------------------------------------------------------------------------------------------- angles


def test_look_at_angles_and_quaternions() -> None:
    assert reachy_client.look_at_angles(2.0, 0.0, 0.0) == (0.0, 0.0, 0.0)
    roll, pitch, yaw = reachy_client.look_at_angles(0.0, 1.0, 0.0)
    assert (roll, pitch, yaw) == (pytest.approx(0.0), pytest.approx(0.0), pytest.approx(math.pi / 2))
    assert reachy_client.look_at_angles(-1.0, 0.0, 0.0)[2] == pytest.approx(math.pi)
    assert reachy_client.quaternion(0.0, 0.0, 0.0) == (0.0, 0.0, 0.0, 1.0)
    qx, qy, qz, qw = reachy_client.quaternion(0.0, 0.0, math.pi / 2)
    assert (qz, qw) == (pytest.approx(math.sin(math.pi / 4)), pytest.approx(math.cos(math.pi / 4)))
    assert reachy_client.wrap(3 * math.pi / 2) == pytest.approx(-math.pi / 2)

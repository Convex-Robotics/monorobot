"""The Kinova Gen3 driver on the local stand-in for the Kortex API server."""

from __future__ import annotations

import logging
import math
import socket
import threading
import time
from collections.abc import Callable, Iterator

import numpy as np
import pytest

pytest.importorskip("google.protobuf")

from monorobot.hal.adapters.kinova_gen3 import adapter as kinova  # noqa: E402
from monorobot.hal.adapters.kinova_gen3 import link  # noqa: E402
from tests.robots import fake_kortex  # noqa: E402
from tests.robots.record import Recorder  # noqa: E402

pytestmark = pytest.mark.unit

START_7 = [0.0, math.radians(15), 0.0, math.radians(130), 0.0, math.radians(35), 0.0]


class Bench:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.monkeypatch = monkeypatch
        self.arms: list[fake_kortex.FakeKortex] = []
        self.adapters: list[kinova._KinovaGen3] = []

    def arm(self, **kwargs) -> fake_kortex.FakeKortex:
        kwargs.setdefault("speedup", 50.0)
        arm = fake_kortex.FakeKortex(Recorder(fake_kortex.moves), **kwargs)
        self.monkeypatch.setattr(link, "API_PORT", arm.port)
        self.arms.append(arm)
        return arm

    def adapter(self, cls: type = kinova.KinovaGen3Adapter, **kwargs) -> kinova._KinovaGen3:
        made = cls(host="127.0.0.1", **kwargs)
        self.adapters.append(made)
        return made

    def connected(self, cls: type = kinova.KinovaGen3Adapter, **arm_kwargs):
        arm = self.arm(dof=cls.MODEL.dof, **arm_kwargs)
        made = self.adapter(cls)
        assert made.connect() is True
        return arm, made

    def close(self) -> None:
        for made in self.adapters:
            made.disconnect()
        for arm in self.arms:
            arm.stop()
        for arm in self.arms:
            arm.assert_clean()


@pytest.fixture
def bench(monkeypatch: pytest.MonkeyPatch) -> Iterator[Bench]:
    found = Bench(monkeypatch)
    try:
        yield found
    finally:
        found.close()


def _names(arm: fake_kortex.FakeKortex) -> list[str]:
    return [s.what for s in arm.recorder.sent]


def _actions(arm: fake_kortex.FakeKortex) -> list:
    return [arm.decoded(s) for s in arm.recorder.sent if s.what == "ExecuteAction"]


def _wait_until(test: Callable[[], bool], what: str, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not test():
        assert time.monotonic() < deadline, f"{what} did not happen within {timeout} s"
        time.sleep(0.005)


def _since(arm: fake_kortex.FakeKortex, mark: int) -> list[str]:
    """What the arm was sent after ``mark``, without the keep-alive the maker's session manager sends after 150 ms
    of silence."""
    return [s.what for s in arm.recorder.since(mark) if s.what != "KeepAlive"]


def _closed_since(arm: fake_kortex.FakeKortex, mark: int) -> list[str]:
    """``_since``, once the close of the session has reached the arm (the driver waits 1 s for its answer)."""
    _wait_until(lambda: "CloseSession" in _since(arm, mark), "the close of the session")
    return _since(arm, mark)


def test_connect_reads_in_order_and_moves_nothing(bench: Bench) -> None:
    arm, made = bench.connected()
    assert _names(arm)[:7] == ["CreateSession", "GetProductConfiguration", "GetFirmwareBundleVersions",
                               "GetServoingMode", "GetArmState", "OnNotificationActionTopic",
                               "GetMeasuredJointAngles"]
    arm.recorder.assert_still_since(0)
    info = arm.sessions[0]
    assert (info.username, info.password) == ("admin", "admin")
    assert info.connection_inactivity_timeout == 2000 and info.session_inactivity_timeout == 10000
    assert made.get_firmware() == "2.8.0" and made.has_gripper() is True
    assert "BRAKE_TYPE_NOT_INSTALLED" in made.get_brake_type()


@pytest.mark.parametrize(("arm_kwargs", "words", "window"), [
    ({"model": "MODEL_ID_L31"}, "the Gen3 lite is not supported yet", kinova.WORDS_LITE),
    ({"model": "MODEL_ID_UNSPECIFIED"}, "not a Gen3", kinova.WORDS_NOT_GEN3),
    ({"dof": 6}, "add it as kinova_gen3_6dof", "This Gen3 does not have 7 joints: add it as kinova_gen3_6dof."),
    ({"dof": 9}, "this Gen3 has 9 joints, not 7", "This Gen3 does not have 7 joints."),
    ({"firmware": "2.7.3"}, "the arm runs firmware 2.7.3: update the arm to firmware 2.8", kinova.WORDS_FIRMWARE_OLD),
    ({"firmware": "2.5.2-r.2"}, "update the arm to firmware 2.8", kinova.WORDS_FIRMWARE_OLD),
    ({"firmware": "unknown"}, "'unknown' could not be read", kinova.WORDS_FIRMWARE_UNREAD),
    ({"servoing": "LOW_LEVEL_SERVOING"}, "the arm is in LOW_LEVEL_SERVOING", kinova.WORDS_SERVOING),
    ({"servoing": "BYPASS_SERVOING"}, "needs single-level servoing", kinova.WORDS_SERVOING),
    ({"arm_state": "ARMSTATE_IN_FAULT"}, "the arm reports a fault", kinova.WORDS_FAULT),
    ({"arm_state": "ARMSTATE_MAINTENANCE"}, "not ready to move (ARMSTATE_MAINTENANCE)", kinova.WORDS_NOT_READY),
    ({"password": "changed"}, "check the username and password settings", kinova.WORDS_LOGIN),
])
def test_each_refusal_says_why_and_sends_nothing_that_moves(bench: Bench, caplog: pytest.LogCaptureFixture,
                                                            arm_kwargs: dict, words: str, window: str) -> None:
    arm = bench.arm(**arm_kwargs)
    made = bench.adapter()
    with caplog.at_level(logging.ERROR):
        assert made.connect() is False
    assert words in caplog.text
    assert made.lower_words == window
    assert made.is_connected() is False
    arm.recorder.assert_still_since(0)
    names = _names(arm)
    assert "ClearFaults" not in names and "SetServoingMode" not in names
    deadline = time.monotonic() + 2.0
    while arm.open_clients() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert arm.open_clients() == 0


def test_a_later_firmware_and_the_six_joint_arm_connect(bench: Bench) -> None:
    arm, made = bench.connected(kinova.KinovaGen3SixAdapter, firmware="2.9.1")
    assert len(made.get_joint_positions()) == 6
    assert made.get_firmware() == "2.9.1"


def test_a_changed_login_is_sent(bench: Bench) -> None:
    arm = bench.arm(username="owner", password="s3cret")
    made = bench.adapter(username="owner", password="s3cret")
    assert made.connect() is True
    assert (arm.sessions[0].username, arm.sessions[0].password) == ("owner", "s3cret")


def test_no_arm_at_the_address_is_a_clean_failure(bench: Bench, caplog: pytest.LogCaptureFixture) -> None:
    arm = bench.arm()
    arm.close_listener()
    made = bench.adapter()
    with caplog.at_level(logging.ERROR):
        assert made.connect() is False
    assert "no answer from 127.0.0.1" in caplog.text
    assert made.lower_words == kinova.WORDS_NO_ANSWER


def test_something_that_takes_the_connection_but_never_answers_is_no_answer_not_a_wrong_login(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    import socket

    silent = socket.create_server(("127.0.0.1", 0))
    taken: list[socket.socket] = []
    threading.Thread(target=lambda: taken.append(silent.accept()[0]), daemon=True).start()
    monkeypatch.setattr(link, "API_PORT", silent.getsockname()[1])
    made = kinova.KinovaGen3Adapter(host="127.0.0.1")
    try:
        with caplog.at_level(logging.ERROR):
            assert made.connect() is False
    finally:
        for client in taken:
            client.close()
        silent.close()
    assert f"no answer from 127.0.0.1:{link.API_PORT} to the session request" in caplog.text
    assert "username and password" not in caplog.text
    assert made.lower_words == kinova.WORDS_NO_ANSWER


# What the system or the copy could say when a step of the connect fails: a path and its own message.
LIBRARY_SAYS = "KServerException: read failed at /Users/someone/.cache/kortex/session.bin (errno 5)"


def _open_fails(cause: BaseException, words: str, sub_code: str | None = None) -> Callable[[link.KortexLink], None]:
    def open_(self: link.KortexLink) -> None:
        raise link.KortexError(words, sub_code=sub_code) from cause

    return open_


@pytest.mark.parametrize(("cause", "words", "sub_code", "window"), [
    (OSError(5, LIBRARY_SAYS), f"no answer from 192.168.1.10:10000 ({LIBRARY_SAYS}). Is the arm on?", None,
     kinova.WORDS_NO_ANSWER),
    (TimeoutError(LIBRARY_SAYS), f"no answer from 192.168.1.10:10000 to the session request ({LIBRARY_SAYS})", None,
     kinova.WORDS_NO_ANSWER),
    (RuntimeError(LIBRARY_SAYS), f"the arm refused the session ({LIBRARY_SAYS})", None,
     kinova.WORDS_SESSION_REFUSED),
    (RuntimeError(LIBRARY_SAYS), f"the arm refused the session ({LIBRARY_SAYS})", "SESSION_NOT_IN_CONTROL",
     kinova.WORDS_SESSION_REFUSED),
    (RuntimeError(LIBRARY_SAYS), f"the arm refused the session ({LIBRARY_SAYS})", "INVALID_PASSWORD",
     kinova.WORDS_LOGIN),
    (ImportError(LIBRARY_SAYS), "protobuf is not installed: install monorobot's kinova_gen3 extra", None,
     kinova.WORDS_NO_PROTOBUF),
], ids=["no connection", "no answer to the session", "session refused", "another sub code", "login", "no protobuf"])
def test_what_the_link_says_at_connect_never_reaches_lower_words(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, cause: BaseException, words: str,
    sub_code: str | None, window: str,
) -> None:
    monkeypatch.setattr(link.KortexLink, "open", _open_fails(cause, words, sub_code))
    made = kinova.KinovaGen3Adapter(host="192.168.1.10")
    with caplog.at_level(logging.ERROR):
        assert made.connect() is False
    assert made.lower_words == window
    assert words in caplog.text


@pytest.mark.parametrize("how", ["the arm answers a read with an error", "a read raises in the copy"])
def test_a_read_that_fails_at_connect_never_puts_what_the_copy_said_in_lower_words(
    bench: Bench, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, how: str,
) -> None:
    if how == "the arm answers a read with an error":
        arm = bench.arm(failing={"GetProductConfiguration"})
        said = "METHOD_FAILED (KServerException)"
    else:
        arm = bench.arm()
        said = f"RuntimeError: {LIBRARY_SAYS}"

        def breaks(self: kinova._KinovaGen3, session: link.KortexLink) -> bool:
            raise RuntimeError(LIBRARY_SAYS)

        monkeypatch.setattr(kinova._KinovaGen3, "_check", breaks)
    made = bench.adapter()
    with caplog.at_level(logging.ERROR):
        assert made.connect() is False
    assert made.lower_words == kinova.WORDS_UNREAD_AT_CONNECT == "Reading the arm failed, so it was not taken over."
    assert f"reading the arm failed: {said}" in caplog.text
    arm.recorder.assert_still_since(0)


@pytest.mark.parametrize("bad", [{"host": ""}, {"host": 5}, {"username": ""}, {"password": 3}])
def test_bad_settings_are_refused_when_built(bad: dict) -> None:
    with pytest.raises(ValueError):
        kinova.KinovaGen3Adapter(**{"host": "192.168.1.10", **bad})


def test_the_end_of_an_app_with_no_stop_moves_nothing_and_closes_the_session(bench: Bench) -> None:
    arm, made = bench.connected()
    mark = arm.recorder.mark()
    made.disconnect()
    assert _closed_since(arm, mark) == ["Unsubscribe", "CloseSession"]
    arm.recorder.assert_still_since(mark)
    assert arm.closed_sessions == 1


def test_move_joints_sends_one_goal_in_degrees_with_a_capped_duration(bench: Bench) -> None:
    arm, made = bench.connected()
    target = [0.1, 0.3, -0.2, 2.0, 0.0, 0.7, 0.4]
    assert made.move_joints(target, 0.5) is True
    (action,) = _actions(arm)
    reach = action.reach_joint_angles
    sent = [a.value for a in reach.joint_angles.joint_angles]
    assert [a.joint_identifier for a in reach.joint_angles.joint_angles] == list(range(7))
    assert sent == pytest.approx([math.degrees(v) % 360.0 for v in target], abs=1e-3)
    assert all(0.0 <= v < 360.0 for v in sent)
    from monorobot.hal.adapters.kinova_sdk.kortex_api.autogen.messages import Base_pb2

    assert reach.constraint.type == Base_pb2.JOINT_CONSTRAINT_DURATION
    # Joints 1, 3 and 7 turn without end and move 0.1, -0.2 and 0.4: each is sent the short way round, but the move
    # is never quicker than the longest of their long ways (joint 1's) at the maker's top speed, in case the arm
    # takes it.
    longest = max(abs(a - b) for a, b in zip(target, START_7, strict=True))
    expected = max(1.875 * longest / (0.5 * 0.8727 * 0.5), 1.875 * (2 * math.pi - 0.1) / 0.8727)
    assert reach.constraint.value == pytest.approx(expected, rel=1e-3)
    assert made.get_joint_positions() == pytest.approx(target, abs=1e-4)


def test_no_joint_exceeds_the_cap_at_full_speed_on_a_move_that_crosses_no_turn(bench: Bench) -> None:
    arm, made = bench.connected()
    target = [0.5, 0.6, 0.4, 1.8, 0.3, 0.2, 0.9]
    assert made.move_joints(target, 1.0) is True
    seconds = _actions(arm)[0].reach_joint_angles.constraint.value
    for a, b in zip(target, START_7, strict=True):
        # A quintic's top speed is 1.875 times its average.
        assert 1.875 * abs(a - b) / seconds <= kinova.JOINT_SPEED_CAP_RAD_S + 1e-6
    assert kinova.JOINT_SPEED_CAP_RAD_S == pytest.approx(0.8727 * 0.5)


@pytest.mark.parametrize("speed", [0.0, -0.1, 1.01, True, float("nan")])
def test_a_speed_outside_zero_to_one_is_refused(bench: Bench, speed: float) -> None:
    arm, made = bench.connected()
    mark = arm.recorder.mark()
    with pytest.raises(ValueError):
        made.move_joints(list(START_7), speed)
    arm.recorder.assert_still_since(mark)


def test_a_target_past_a_limit_is_refused_before_anything_is_sent(bench: Bench) -> None:
    arm, made = bench.connected()
    mark = arm.recorder.mark()
    for i, (lo, hi) in enumerate(kinova.GEN3_7DOF.limits):
        if i in kinova.GEN3_7DOF.continuous:
            continue
        for past in (lo - 0.001, hi + 0.001):
            target = list(START_7)
            target[i] = past
            with pytest.raises(ValueError, match=f"joint {i}"):
                made.move_joints(target)
    arm.recorder.assert_still_since(mark)


def test_a_move_too_slow_for_the_longest_move_is_refused(bench: Bench) -> None:
    arm, made = bench.connected()
    mark = arm.recorder.mark()
    with pytest.raises(ValueError, match="more than 120 s"):
        made.move_joints([2.5, *START_7[1:]], 0.01)
    arm.recorder.assert_still_since(mark)


def test_an_abort_by_the_arm_is_false_with_its_reason(bench: Bench, caplog: pytest.LogCaptureFixture) -> None:
    arm, made = bench.connected(abort_with="CONTROL_JOINT_POSITION_LIMIT")
    mark = arm.recorder.mark()
    with caplog.at_level(logging.ERROR):
        assert made.move_joints([0.1, *START_7[1:]]) is False
    assert "CONTROL_JOINT_POSITION_LIMIT" in caplog.text
    # A notice can't be tied to its move, so the arm is sent its Stop as well; it was standing, and it still is.
    assert _commands(arm, mark)[-2:] == ["ExecuteAction", "Stop"] and not arm.moving()


def _stop_a_long_move(arm: fake_kortex.FakeKortex, made: kinova._KinovaGen3) -> None:
    out: dict = {}
    first = threading.Thread(target=lambda: out.setdefault("first", made.move_joints([1.5, *START_7[1:]], 0.2)),
                             daemon=True)
    first.start()
    arm.recorder.wait_for(lambda s: s.what == "ExecuteAction", timeout=10.0)
    _wait_until(arm.moving, "the arm's start on the first move")
    made.emergency_stop()
    first.join(5.0)
    assert not first.is_alive() and out["first"] is False


@pytest.mark.parametrize("late_s", [0.2, 0.5])
def test_the_moves_after_a_stop_whose_abort_notice_comes_late_get_through(bench: Bench, late_s: float) -> None:
    """Each next move takes about 1 s, so the late abort notice of the stopped move lands inside the first."""
    arm, made = bench.connected(speedup=1.0, late_abort_s=late_s)
    _stop_a_long_move(arm, made)
    mark = arm.recorder.mark()
    here = made.get_joint_positions()
    for step in range(1, 4):
        goal = [here[0] + 0.25 * step, *START_7[1:]]
        assert made.move_joints(goal, 1.0) is True, f"move {step} after the stop did not get there"
        assert made.get_joint_positions() == pytest.approx(goal, abs=1e-3)
    assert "Stop" not in _since(arm, mark)


@pytest.mark.parametrize("late_s", [1.5])
def test_a_late_abort_notice_for_a_stopped_move_never_leaves_the_next_move_running(bench: Bench,
                                                                                    late_s: float) -> None:
    """A notice later than the driver waits is taken for the next move's: the arm must not go on with that move
    unseen."""
    assert late_s > kinova.NOTICE_WAIT_S
    arm, made = bench.connected(speedup=1.0, late_abort_s=late_s)
    _stop_a_long_move(arm, made)
    mark = arm.recorder.mark()
    began = time.monotonic()
    assert made.move_joints([-1.0, *START_7[1:]], 0.2) is False
    assert time.monotonic() - began < 5.0, "the next move ran on: the late notice was not taken for it"
    assert _commands(arm, mark)[-2:] == ["ExecuteAction", "Stop"]
    assert not arm.moving(), "the next move returned False while the arm went on with it"
    where = list(arm.joints_deg)
    made.disconnect()
    assert arm.joints_deg == pytest.approx(where, abs=1e-6)


def test_an_abort_by_the_arm_leaves_a_gripper_command_running_alone(bench: Bench) -> None:
    """The Stop sent for an abort is the arm's only, not the user's."""
    arm, made = bench.connected(abort_with="CONTROL_JOINT_POSITION_LIMIT", finger_stroke_s=2.0)
    out: dict = {}
    grip = threading.Thread(target=lambda: out.setdefault("grip", made.gripper_close()), daemon=True)
    mark = arm.recorder.mark()
    grip.start()
    _wait_until(lambda: arm._finger_now() > 0.05, "the fingers' start")
    assert made.move_joints([0.1, *START_7[1:]]) is False
    assert "Stop" in _since(arm, mark)
    grip.join(10.0)
    assert not grip.is_alive() and out["grip"] is True, "the gripper command was ended by the abort's Stop"
    # The command is done inside its tolerance; nothing holds the fingers, so they finish their stroke.
    _wait_until(lambda: arm._finger_now() >= 1.0 - 1e-6, "the fingers' end of stroke", timeout=2.0)
    assert _since(arm, mark).count("SendGripperCommand") == 1, "the fingers were sent a speed of 0"
    assert made.lower_to_rest() is False
    assert made.lower_words != kinova.WORDS_STOPPED


@pytest.mark.parametrize("stop_refused", [False, True])
def test_an_abort_whose_stop_the_arm_answers_with_an_error_keeps_the_aborts_words(
        bench: Bench, stop_refused: bool, caplog: pytest.LogCaptureFixture) -> None:
    arm, made = bench.connected(abort_with="SESSION_NOT_IN_CONTROL", failing={"Stop"} if stop_refused else set())
    with caplog.at_level(logging.ERROR):
        assert made.lower_to_rest() is False
    assert made.lower_words == kinova.WORDS_ANOTHER_SESSION
    assert "METHOD_FAILED" in caplog.text or not stop_refused, "the Stop's refusal is not in the log"


def test_a_move_that_ends_off_its_goal_says_so_when_the_arm_answered_its_stop(
        bench: Bench, monkeypatch: pytest.MonkeyPatch) -> None:
    arm, made = bench.connected()
    monkeypatch.setattr(made, "get_joint_positions", lambda: list(START_7))
    assert made.lower_to_rest() is False
    assert made.lower_words == kinova.WORDS_OFF


STOP_REFUSED_WORDS = "The arm did not take its Stop, so it may still be moving. Use the arm's own emergency stop."


def _assert_said_it_did_not_take_its_stop(made: kinova._KinovaGen3, caplog: pytest.LogCaptureFixture) -> None:
    assert made.lower_words == kinova.WORDS_STOP_REFUSED == STOP_REFUSED_WORDS
    assert "holds" not in made.lower_words and made.lower_words != kinova.WORDS_LOST
    assert "METHOD_FAILED" in caplog.text


def test_a_move_that_ends_off_its_goal_whose_stop_the_arm_refuses_does_not_say_it_holds(
        bench: Bench, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    arm, made = bench.connected(failing={"Stop"})
    monkeypatch.setattr(made, "get_joint_positions", lambda: list(START_7))
    with caplog.at_level(logging.ERROR):
        assert made.lower_to_rest() is False
    _assert_said_it_did_not_take_its_stop(made, caplog)


def test_an_abort_notice_whose_stop_the_arm_refuses_does_not_say_it_holds(
        bench: Bench, caplog: pytest.LogCaptureFixture) -> None:
    """An abort notice may be a late one for another move while the arm goes on with this one."""
    arm, made = bench.connected(speedup=1.0, failing={"Stop"})
    notice = threading.Timer(0.5, arm._notify_action, ("ACTION_ABORT", "SUB_ERROR_NONE"))
    notice.start()
    try:
        with caplog.at_level(logging.ERROR):
            assert made.lower_to_rest() is False
    finally:
        notice.cancel()
    assert arm.moving(), "the stand-in took the Stop after all"
    _assert_said_it_did_not_take_its_stop(made, caplog)


def test_a_stop_ends_a_move_and_sends_only_the_arm_s_stop(bench: Bench) -> None:
    arm, made = bench.connected(speedup=1.0)
    out: dict = {}
    thread = threading.Thread(target=lambda: out.setdefault("r", made.move_joints([1.5, *START_7[1:]], 0.2)))
    thread.start()
    arm.recorder.wait_for(lambda s: s.what == "ExecuteAction", timeout=3.0)
    time.sleep(0.1)
    mark = arm.recorder.mark()
    made.emergency_stop()
    thread.join(2.0)
    assert not thread.is_alive() and out["r"] is False
    # The driver reads the joints all through a move (its long-way watch), so a read may come before the Stop.
    assert _commands(arm, mark)[0] == "Stop"
    arm.recorder.assert_still_since(mark)
    for never in fake_kortex.NEVER:
        assert never not in _names(arm)


def test_after_the_latch_nothing_moves_and_connect_is_refused(bench: Bench) -> None:
    arm, made = bench.connected()
    made._stop_and_latch()
    mark = arm.recorder.mark()
    assert made.move_joints(list(START_7)) is False
    assert made.move_to_home() is False
    assert made.move_to_pose((0.4, 0.0, 0.3)) is False
    assert made.gripper_open() is False and made.gripper_close() is False
    made.disconnect()
    assert made.connect() is False
    arm.recorder.assert_still_since(mark)


def test_the_disconnect_of_a_running_move_stops_it_and_nothing_else(bench: Bench) -> None:
    arm, made = bench.connected(speedup=1.0)
    thread = threading.Thread(target=lambda: made.move_joints([1.5, *START_7[1:]], 0.2))
    thread.start()
    arm.recorder.wait_for(lambda s: s.what == "ExecuteAction", timeout=3.0)
    mark = arm.recorder.mark()
    made.disconnect()
    thread.join(2.0)
    assert not thread.is_alive()
    # The driver reads the joints all through a move (its long-way watch), so a read may come before the Stop.
    assert _commands(arm, mark)[0] == "Stop"
    arm.recorder.assert_still_since(mark)


def _tip_speed(model: kinova.Model, start: list[float], goal: list[float], seconds: float,
               samples: int = 2000) -> float:
    """The top tip speed along each joint-space line, moved at an even rate over ``seconds``, sampled finely."""
    chain = kinova.kinematics(model)
    top = 0.0
    for line in kinova.joint_lines(model, start, goal):
        points = [chain.fk(np.asarray(start) + s * line)[:3, 3] for s in np.linspace(0, 1, samples + 1)]
        top = max(top, max(float(np.linalg.norm(b - a)) for a, b in zip(points, points[1:], strict=False))
                  * samples / seconds)
    return top


@pytest.mark.parametrize("speed", [0.1, 0.25, 2.0])
def test_move_to_pose_sends_a_joint_goal_with_a_duration_that_keeps_the_tip_under_the_cap(bench: Bench,
                                                                                         speed: float) -> None:
    arm, made = bench.connected()
    start = made.get_joint_positions()
    assert made.move_to_pose((0.45, 0.1, 0.35), None, speed) is True
    (action,) = _actions(arm)
    assert action.WhichOneof("action_parameters") == "reach_joint_angles"
    seconds = action.reach_joint_angles.constraint.value
    goal = [kinova.to_turn(a.value) for a in action.reach_joint_angles.joint_angles.joint_angles]
    for value, (lo, hi) in zip(goal, kinova.GEN3_7DOF.limits, strict=True):
        assert lo <= value <= hi
    cap = min(speed, kinova.TIP_SPEED_CAP_M_S)
    # Even at a quintic's top rate, 1.875 times the even one, the tip stays under the cap.
    assert 1.875 * _tip_speed(kinova.GEN3_7DOF, start, goal, seconds) <= cap * 1.02
    assert seconds >= kinova.joint_seconds(kinova.GEN3_7DOF, start, goal, 1.0) - 1e-6
    tip = kinova.kinematics(kinova.GEN3_7DOF).fk(made.get_joint_positions())[:3, 3]
    assert tip == pytest.approx([0.45, 0.1, 0.35], abs=0.003)


def test_move_to_pose_with_an_orientation_reaches_it(bench: Bench) -> None:
    arm, made = bench.connected()
    # The flange pointing straight down.
    assert made.move_to_pose((0.4, 0.0, 0.3), (1.0, 0.0, 0.0, 0.0), 0.25) is True
    position, quaternion = made.get_end_effector_pose()
    assert position == pytest.approx([0.4, 0.0, 0.3], abs=0.003)
    assert abs(float(np.dot(quaternion, [1.0, 0.0, 0.0, 0.0]))) == pytest.approx(1.0, abs=1e-3)


@pytest.mark.parametrize(("position", "words"), [
    ((1.5, 0.0, 0.3), "past the Gen3 7 DoF's reach"),
    ((0.4, 0.0, -0.01), "below the plane"),
    ((0.0, 0.0, 1.185), "cannot reach"),
])
def test_a_pose_with_no_solution_inside_the_limits_is_refused_and_nothing_is_sent(bench: Bench, position: tuple,
                                                                                 words: str) -> None:
    arm, made = bench.connected()
    mark = arm.recorder.mark()
    with pytest.raises(ValueError, match=words):
        made.move_to_pose(position, (0.7071, 0.0, 0.0, 0.7071) if position[2] > 1 else None, 0.1)
    arm.recorder.assert_still_since(mark)


def test_a_solution_past_a_limit_is_refused(bench: Bench, monkeypatch: pytest.MonkeyPatch) -> None:
    arm, made = bench.connected()
    chain = kinova.kinematics(kinova.GEN3_7DOF)
    # Joint 2 past its 2.22 rad limit.
    past = [0.0, 2.3, 0.0, 0.0, 0.0, 0.0, 0.0]
    monkeypatch.setattr(chain, "ik_converge", lambda *a, **k: (np.array(past), 1, 0.0))
    with pytest.raises(ValueError, match="joint 1 at 2.3000 rad"):
        made.solve((0.4, 0.0, 0.3), None, START_7)


def test_never_a_pose_action_nor_any_command_the_driver_must_not_send(bench: Bench) -> None:
    arm, made = bench.connected()
    assert made.move_to_pose((0.45, -0.1, 0.4), None, 0.25) is True
    assert made.move_to_home() is True
    kinds = {a.WhichOneof("action_parameters") for a in _actions(arm)}
    assert kinds == {"reach_joint_angles"}
    arm.assert_clean()


def test_readings_from_0_to_360_map_into_minus_pi_to_pi(bench: Bench) -> None:
    arm, made = bench.connected(start_deg=[350.0, 15.0, 180.0, 230.0, 359.99, 300.0, 0.0])
    joints = made.get_joint_positions()
    assert joints == pytest.approx([math.radians(v) for v in (-10, 15, 180, -130, -0.01, -60, 0)], abs=1e-4)
    assert all(-math.pi < v <= math.pi for v in joints)


def test_a_joint_that_turns_without_end_is_timed_the_short_way_round() -> None:
    model = kinova.GEN3_7DOF
    start = [0.1, 0, 0, 0, 0, 0, 0]
    goal = [-0.1, 0, 0, 0, 0, 0, 0]
    (line,) = kinova.joint_lines(model, start, goal)
    assert line[0] == pytest.approx(-0.2)
    # Across 180 degrees too: 179 to -179 is 2 degrees, not 358.
    (line,) = kinova.joint_lines(model, [math.radians(179), 0, 0, 0, 0, 0, 0], [math.radians(-179), 0, 0, 0, 0, 0, 0])
    assert math.degrees(line[0]) == pytest.approx(2.0)
    # Joint 2 has ends: it goes the plain way.
    (line,) = kinova.joint_lines(model, [0, 3.0, 0, 0, 0, 0, 0], [0, -3.0, 0, 0, 0, 0, 0])
    assert line[1] == pytest.approx(-6.0)
    # Timed for the long way at the maker's top speed, the slower of the two here.
    assert kinova.joint_seconds(model, start, goal, 1.0) == pytest.approx(
        1.875 * (2 * math.pi - 0.2) / kinova.JOINT_SPEED_LIMIT_RAD_S)
    # A joint that turns no more than the snap adds nothing; a limited joint has no long way.
    assert kinova.joint_seconds(model, [0.0] * 7, [math.radians(0.05), 0, 0, 0, 0, 0, 0], 1.0) == pytest.approx(
        1.875 * math.radians(0.05) / kinova.JOINT_SPEED_CAP_RAD_S)
    assert kinova.joint_seconds(model, [0, 0.1, 0, 0, 0, 0, 0], [0, -0.1, 0, 0, 0, 0, 0], 1.0) == pytest.approx(
        1.875 * 0.2 / kinova.JOINT_SPEED_CAP_RAD_S)


@pytest.mark.parametrize(("degrees", "radians"), [
    (0.0, 0.0), (360.0, 0.0), (180.0, math.pi), (190.0, -math.radians(170)), (-10.0, -math.radians(10)),
    (720.5, math.radians(0.5)),
])
def test_to_turn_and_back(degrees: float, radians: float) -> None:
    assert kinova.to_turn(degrees) == pytest.approx(radians)
    assert kinova.to_degrees(kinova.to_turn(degrees)) == pytest.approx(degrees % 360.0, abs=1e-9)


def test_firmware_versions_are_read_from_their_first_two_numbers() -> None:
    assert kinova.firmware_version("2.8.0") == (2, 8)
    assert kinova.firmware_version("v2.10.1-r.3") == (2, 10)
    assert kinova.firmware_version("") is None


# The stand-in's fingers close in 1 s over its speedup. At this one they take 5 s, the longest the driver waits for
# a gripper command.
GRIPPER_STROKE_SPEEDUP = 0.2
# How late the stand-in may answer a Stop: many times the gripper command's polling, and well inside the second the
# driver waits for that answer.
LATE_STOP_ANSWER_S = 0.3


def test_the_gripper_opens_and_closes_in_position_mode(bench: Bench) -> None:
    arm, made = bench.connected()
    assert made.gripper_close() is True
    assert made.gripper_get_width() == pytest.approx(0.0, abs=0.011)
    assert made.gripper_open() is True
    assert made.gripper_get_width() == pytest.approx(1.0, abs=0.011)
    commands = [arm.decoded(s) for s in arm.recorder.sent if s.what == "SendGripperCommand"]
    from monorobot.hal.adapters.kinova_sdk.kortex_api.autogen.messages import Base_pb2

    assert [c.mode for c in commands] == [Base_pb2.GRIPPER_POSITION] * 2
    assert [c.gripper.finger[0].value for c in commands] == [1.0, 0.0]


def test_a_gripper_that_stops_on_something_counts_as_closed(bench: Bench) -> None:
    arm, made = bench.connected(object_at=0.6)
    assert made.gripper_close() is True
    assert made.gripper_get_width() == pytest.approx(0.4, abs=0.02)


def test_with_no_gripper_fitted_the_gripper_calls_return_false(bench: Bench) -> None:
    arm, made = bench.connected(gripper=False)
    assert made.has_gripper() is False
    assert made.gripper_open() is False and made.gripper_close() is False
    with pytest.raises(RuntimeError, match="no gripper fitted"):
        made.gripper_get_width()
    assert "SendGripperCommand" not in _names(arm)
    assert made.get_telemetry().gripper == 0.0


def _stop_while_the_gripper_closes(bench: Bench, *, late_answer: bool = False) -> tuple:
    """A Stop once the fingers are a tenth of the way closed; returns the arm, the driver and the mark before it.
    The fingers take 5 s here, so the Stop lands mid-stroke on a busy machine too. With ``late_answer`` the arm
    answers the Stop only once the gripper command has ended, or after ``LATE_STOP_ANSWER_S``."""
    arm, made = bench.connected(speedup=GRIPPER_STROKE_SPEEDUP)
    out: dict = {}
    thread = threading.Thread(target=lambda: out.setdefault("r", made.gripper_close()), daemon=True)
    if late_answer:
        arm.before_stop_answer = lambda: thread.join(LATE_STOP_ANSWER_S)
    thread.start()
    arm.recorder.wait_for(lambda s: s.what == "SendGripperCommand", timeout=10.0)
    _wait_until(lambda: arm.finger_now() >= 0.1, "the fingers' first tenth of the way")
    mark = arm.recorder.mark()
    made.emergency_stop()
    thread.join(10.0)
    assert not thread.is_alive() and out["r"] is False
    return arm, made, mark


def _assert_the_stop_held_the_fingers(arm: fake_kortex.FakeKortex, made: kinova._KinovaGen3, mark: int) -> None:
    # The gripper thread's last reading, or the session's keep-alive, may land between the mark and the Stop; only
    # commands count here.
    sent = [s for s in arm.recorder.since(mark) if not s.what.startswith("Get") and s.what != "KeepAlive"]
    assert [s.what for s in sent][:2] == ["Stop", "SendGripperCommand"]
    from monorobot.hal.adapters.kinova_sdk.kortex_api.autogen.messages import Base_pb2

    held = arm.decoded(sent[1])
    assert held.mode == Base_pb2.GRIPPER_SPEED and [f.value for f in held.gripper.finger] == [0.0]
    arm.recorder.assert_still_since(mark)
    width = made.gripper_get_width()
    assert 0.05 < width < 0.95
    # Fingers still closing would be a tenth of the stroke further by now, twenty times the tolerance.
    time.sleep(0.1 / GRIPPER_STROKE_SPEEDUP)
    assert made.gripper_get_width() == pytest.approx(width, abs=0.005)


def test_a_stop_during_a_gripper_command_holds_the_fingers(bench: Bench) -> None:
    # The stand-in's Stop ends the arm's move only, as the maker's words allow: the driver must stop the gripper.
    arm, made, mark = _stop_while_the_gripper_closes(bench)
    _assert_the_stop_held_the_fingers(arm, made, mark)


def test_a_stop_holds_the_fingers_when_the_gripper_command_ends_before_the_arm_answers_the_stop(bench: Bench) -> None:
    arm, made, mark = _stop_while_the_gripper_closes(bench, late_answer=True)
    _assert_the_stop_held_the_fingers(arm, made, mark)


def test_a_stop_with_no_gripper_command_running_sends_only_the_arm_s_stop(bench: Bench) -> None:
    arm, made = bench.connected()
    assert made.gripper_close() is True
    mark = arm.recorder.mark()
    made.emergency_stop()
    assert [s.what for s in arm.recorder.since(mark)] == ["Stop"]


def test_a_gripper_never_read_is_not_reported_as_open(bench: Bench) -> None:
    arm, made = bench.connected()
    arm.failing.add("GetMeasuredGripperMovement")
    with pytest.raises(RuntimeError, match="reading the gripper failed"):
        made.get_telemetry()
    arm.failing.clear()
    assert made.gripper_close() is True
    arm.failing.add("GetMeasuredGripperMovement")
    # Due for a read.
    made._finger_read_at = 0.0
    # Once read, a failed read keeps the last value read.
    assert made.get_telemetry().gripper == pytest.approx(1.0, abs=0.011)


def test_a_width_is_refused_since_the_stroke_is_not_read(bench: Bench) -> None:
    arm, made = bench.connected()
    with pytest.raises(ValueError, match="fully only"):
        made.gripper_open(0.04)


def test_telemetry_has_the_row_s_joints_and_the_flange_pose(bench: Bench) -> None:
    arm, made = bench.connected()
    frame = made.get_telemetry()
    assert frame.robot == "kinova_gen3_7dof" and len(frame.joints) == 7 and len(frame.pose) == 7
    assert frame.pose[:3] == pytest.approx(list(kinova.kinematics(kinova.GEN3_7DOF).fk(START_7)[:3, 3]), abs=1e-6)
    assert 0.0 <= frame.gripper <= 1.0


def test_a_failed_read_raises_and_reports_no_zeros(bench: Bench) -> None:
    arm, made = bench.connected()
    arm.failing.add("GetMeasuredJointAngles")
    with pytest.raises(RuntimeError, match="reading the joints failed"):
        made.get_joint_positions()
    with pytest.raises(RuntimeError):
        made.get_telemetry()


# Joint 3 at -3.0 rad going to Retract's 3.14: the short way round (across the wrap) keeps every frame clear of the
# base's plane; the long way, nearly a full turn with the shoulder leaning back, takes the wrist below it.
ONE_WAY_DIPS = [0.0, -1.9, -3.0, -1.5, 0.0, 1.0, 1.57]


def _lowest(model: kinova.Model, start: list[float], way: list[float]) -> float:
    chain = kinova.kinematics(model)
    q0 = np.asarray(start)
    return min(float(chain.frame_heights(q0 + np.asarray(way) * t, model.lower_frames).min())
               for t in np.linspace(0.0, 1.0, 200))


@pytest.mark.parametrize("cls", [kinova.KinovaGen3Adapter, kinova.KinovaGen3SixAdapter])
def test_every_gen3_row_has_a_lower_that_holds(cls: type) -> None:
    from monorobot.detect.types import ROBOT_TYPES

    assert ROBOT_TYPES[cls.MODEL.slug].lower == "hold" and cls.LOWER == "hold"
    assert cls.HOLD_NEEDS_THE_PROCESS is False and cls.LOWER_CLEARANCE_M == 0.02


def test_the_retract_tables_are_the_maker_s_inside_our_limits() -> None:
    assert kinova.RETRACT_7DOF_RAD == (0.0, -0.35, 3.14, -2.54, 0.0, -0.87, 1.57)
    assert kinova.RETRACT_6DOF_RAD == (0.0, -0.35, -2.54, 0.0, -0.87, 1.5708)
    for model in (kinova.GEN3_7DOF, kinova.GEN3_6DOF):
        assert len(model.retract) == model.dof
        assert all(lo <= v <= hi for v, (lo, hi) in zip(model.retract, model.limits, strict=True)), model.slug
    # Joint 3 turns without end: its one turn has no margin, so the maker's 3.14 is inside it.
    assert kinova.GEN3_7DOF.limits[2] == (-math.pi, math.pi)


@pytest.mark.parametrize("model", [kinova.GEN3_7DOF, kinova.GEN3_6DOF])
def test_the_checked_frames_are_every_link_past_the_second_joint(model: kinova.Model) -> None:
    chain = kinova.kinematics(model)
    links = list(chain._link_index)
    assert list(model.lower_frames) == links[3:]
    assert (chain.frame_heights(list(model.retract), model.lower_frames) > 0.02).all()


def test_a_lower_sends_one_slow_goal_to_retract_and_closes_the_session(bench: Bench) -> None:
    arm, made = bench.connected()
    arm.recorder.assert_still_since(0)
    assert made.lower_to_rest() is True and made.lower_words is None
    actions = _actions(arm)
    assert len(actions) == 1
    sent = [a.value for a in actions[0].reach_joint_angles.joint_angles.joint_angles]
    assert sent == pytest.approx([kinova.to_degrees(v) for v in kinova.RETRACT_7DOF_RAD])
    seconds = kinova.joint_seconds(kinova.GEN3_7DOF, START_7, kinova.RETRACT_7DOF_RAD, kinova.LOWER_SHARE)
    assert actions[0].reach_joint_angles.constraint.value == pytest.approx(seconds, rel=1e-6)
    assert kinova.LOWER_SHARE * kinova.JOINT_SPEED_CAP_RAD_S == pytest.approx(0.8727 / 4)
    assert arm.closed_sessions == 1 and made.is_connected() is False
    mark = arm.recorder.mark()
    made.disconnect()
    arm.recorder.assert_still_since(mark)
    assert "Stop" not in _names(arm)


def test_the_six_joint_arm_lowers_to_its_own_retract(bench: Bench) -> None:
    arm, made = bench.connected(kinova.KinovaGen3SixAdapter)
    assert made.lower_to_rest() is True
    sent = [a.value for a in _actions(arm)[0].reach_joint_angles.joint_angles.joint_angles]
    assert sent == pytest.approx([kinova.to_degrees(v) for v in kinova.RETRACT_6DOF_RAD])


def test_an_endless_joint_whose_long_way_dips_is_blocked_and_nothing_moves(bench: Bench) -> None:
    model = kinova.GEN3_7DOF
    goal = np.asarray(model.retract)
    long_way = list(goal - np.asarray(ONE_WAY_DIPS))
    short_way = list(long_way)
    short_way[2] -= 2 * math.pi
    assert _lowest(model, ONE_WAY_DIPS, short_way) > 0.02
    assert _lowest(model, ONE_WAY_DIPS, long_way) < 0.0
    arm, made = bench.connected(start_deg=[math.degrees(v) for v in ONE_WAY_DIPS])
    assert made.lower_to_rest() is False
    assert made.lower_words == "Its way to the rest pose would come too close to the surface it stands on."
    assert _actions(arm) == []
    arm.recorder.assert_still_since(0)
    assert arm.closed_sessions == 1


def test_a_stop_mid_lower_holds_where_it_is(bench: Bench) -> None:
    arm, made = bench.connected(speedup=1.0)
    out: dict = {}
    thread = threading.Thread(target=lambda: out.setdefault("r", made.lower_to_rest()))
    thread.start()
    arm.recorder.wait_for(lambda s: s.what == "ExecuteAction", timeout=3.0)
    time.sleep(0.1)
    mark = arm.recorder.mark()
    made.emergency_stop()
    thread.join(3.0)
    assert not thread.is_alive() and out["r"] is False
    assert made.lower_words == kinova.WORDS_STOPPED
    # The driver reads the joints all through a move (its long-way watch), so a read may come before the Stop.
    assert _commands(arm, mark)[0] == "Stop"
    arm.recorder.assert_still_since(mark)
    assert arm.joints_deg != pytest.approx([kinova.to_degrees(v) for v in kinova.RETRACT_7DOF_RAD], abs=1.0)
    for never in fake_kortex.NEVER:
        assert never not in _names(arm)
    mark = arm.recorder.mark()
    made.disconnect()
    arm.recorder.assert_still_since(mark)


LOWER_CLASSES = (kinova.KinovaGen3Adapter, kinova.KinovaGen3SixAdapter)


def _server_error(code: int, sub_code: int) -> BaseException:
    """The copy's KServerException for an error frame the arm sent back with these codes."""
    from monorobot.hal.adapters.kinova_sdk.kortex_api.autogen.messages import Frame_pb2
    from monorobot.hal.adapters.kinova_sdk.kortex_api.Exceptions.KServerException import KServerException

    frame = Frame_pb2.Frame()
    frame.payload = Frame_pb2.Error(error_code=code, error_sub_code=sub_code,
                                    error_sub_string="details").SerializeToString()
    return KServerException(frame)


@pytest.mark.parametrize(("code", "sub_code"), [(3, 60000), (60000, 60000)])
def test_the_error_words_of_a_code_the_copy_has_no_name_for_never_raise(code: int, sub_code: int) -> None:
    """A firmware newer than the copy may send a code the copy has no name for, and printing the error then raises
    ValueError."""
    error = _server_error(code, sub_code)
    with pytest.raises(ValueError):
        str(error)
    for pb in (None, link.modules()):
        words = link.error_words(error, pb)
        assert words == f"KServerException (error_code {code}, error_sub_code {sub_code})"
        assert link.sub_code_name(error, pb) is None


def test_the_error_words_of_a_named_code_name_it() -> None:
    error = _server_error(3, 2)
    assert link.error_words(error, link.modules()).endswith("(KServerException)")


# Each write from this computer to the stand-in goes out in pieces this long, with a pause between: a slow link, on
# which two frames written at once would mix if nothing kept them apart.
PIECE_BYTES = 7
PIECE_PAUSE_S = 0.0005


def _slow_link(monkeypatch: pytest.MonkeyPatch, arm: fake_kortex.FakeKortex) -> None:
    whole = socket.socket.sendall

    def in_pieces(self: socket.socket, data: bytes, *args: object) -> None:
        try:
            to_the_arm = self.getpeername()[1] == arm.port
        except OSError:
            to_the_arm = False
        if not to_the_arm:
            whole(self, data, *args)
            return
        view = memoryview(data)
        for start in range(0, len(view), PIECE_BYTES):
            whole(self, view[start:start + PIECE_BYTES])
            time.sleep(PIECE_PAUSE_S)

    monkeypatch.setattr(socket.socket, "sendall", in_pieces)


def test_frames_sent_from_many_threads_at_once_each_reach_the_arm_whole(bench: Bench,
                                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    arm, made = bench.connected()
    _slow_link(monkeypatch, arm)
    mark = arm.recorder.mark()
    failures: list[BaseException] = []

    def reads() -> None:
        for _ in range(20):
            try:
                made.get_joint_positions()
            except Exception as exc:  # noqa: BLE001 - counted below
                failures.append(exc)

    threads = [threading.Thread(target=reads, daemon=True) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60.0)
    assert not any(thread.is_alive() for thread in threads)
    assert arm.garbled == 0, f"{arm.garbled} frame(s) reached the arm garbled"
    assert not failures, f"{len(failures)} read(s) failed: {failures[0]!r}"
    assert sum(1 for s in arm.recorder.since(mark) if s.what == "GetMeasuredJointAngles") == 160


def _commands(arm: fake_kortex.FakeKortex, mark: int) -> list[str]:
    """What the arm was sent after ``mark``, its readings and the session's keep-alive left out."""
    return [what for what in _since(arm, mark) if not what.startswith("Get")]


@pytest.fixture
def held_back(bench: Bench) -> Iterator[Callable[..., tuple]]:
    """An arm that takes a command at once and does not answer it until the test ends. ``which`` names the
    stand-in's hooks to hold."""
    let_go = threading.Event()

    def connected(cls: type = kinova.KinovaGen3Adapter, which: tuple[str, ...] = ("before_action_answer",),
                  **arm_kwargs: object) -> tuple:
        arm, made = bench.connected(cls, **{"speedup": 1.0, **arm_kwargs})
        for name in which:
            setattr(arm, name, lambda: let_go.wait(30.0))
        return arm, made

    try:
        yield connected
    finally:
        let_go.set()


def _stop_promptly(made: kinova._KinovaGen3) -> None:
    """A Stop from another thread that must return well inside the 3 s the driver waits for an answer."""
    stopper = threading.Thread(target=made.emergency_stop, daemon=True)
    stopper.start()
    stopper.join(2.0)
    assert not stopper.is_alive(), "the stop was kept waiting for the arm's answer to the command before it"


@pytest.mark.parametrize("cls", LOWER_CLASSES)
def test_a_stop_is_not_kept_waiting_for_the_arm_s_answer_to_the_lower_s_move(held_back, cls: type) -> None:
    arm, made = held_back(cls)
    out: dict = {}
    thread = threading.Thread(target=lambda: out.setdefault("r", made.lower_to_rest()), daemon=True)
    thread.start()
    arm.recorder.wait_for(lambda s: s.what == "ExecuteAction", timeout=10.0)
    _wait_until(arm.moving, "the arm's start on the move")
    mark = arm.recorder.mark()
    _stop_promptly(made)
    assert _commands(arm, mark)[0] == "Stop" and not arm.moving()
    thread.join(5.0)
    assert not thread.is_alive() and out["r"] is False
    assert made.lower_words == kinova.WORDS_STOPPED
    assert _commands(arm, mark) == ["Stop", "Unsubscribe", "CloseSession"]
    assert arm.joints_deg != pytest.approx([kinova.to_degrees(v) for v in cls.MODEL.retract], abs=1.0)


def test_a_stop_is_not_kept_waiting_for_the_arm_s_answer_to_an_app_s_move(held_back) -> None:
    arm, made = held_back()
    out: dict = {}
    thread = threading.Thread(target=lambda: out.setdefault("r", made.move_joints([1.5, *START_7[1:]], 0.2)),
                              daemon=True)
    thread.start()
    arm.recorder.wait_for(lambda s: s.what == "ExecuteAction", timeout=10.0)
    _wait_until(arm.moving, "the arm's start on the move")
    mark = arm.recorder.mark()
    _stop_promptly(made)
    thread.join(5.0)
    assert not thread.is_alive() and out["r"] is False
    assert _commands(arm, mark) == ["Stop"] and not arm.moving()


def test_a_stop_is_not_kept_waiting_for_the_arm_s_answer_to_a_gripper_command(held_back) -> None:
    arm, made = held_back(which=("before_gripper_answer",), speedup=GRIPPER_STROKE_SPEEDUP)
    out: dict = {}
    thread = threading.Thread(target=lambda: out.setdefault("r", made.gripper_close()), daemon=True)
    thread.start()
    arm.recorder.wait_for(lambda s: s.what == "SendGripperCommand", timeout=10.0)
    _wait_until(lambda: arm.finger_now() >= 0.1, "the fingers' first tenth of the way")
    mark = arm.recorder.mark()
    _stop_promptly(made)
    thread.join(5.0)
    assert not thread.is_alive() and out["r"] is False
    assert _commands(arm, mark) == ["Stop", "SendGripperCommand"]
    _assert_the_stop_held_the_fingers(arm, made, mark)


def test_a_move_the_arm_ends_before_it_answers_it_is_a_move_that_got_there(held_back) -> None:
    """The arm's own notification that the move ended stands in for the held-back answer."""
    arm, made = held_back(speedup=50.0)
    target = [0.1, 0.3, -0.2, 2.0, 0.0, 0.7, 0.4]
    assert made.move_joints(target, 1.0) is True
    assert made.get_joint_positions() == pytest.approx(target, abs=1e-4)
    assert "Stop" not in _names(arm)


@pytest.mark.parametrize("cls", LOWER_CLASSES)
def test_a_lower_s_move_the_arm_never_answers_is_stopped_and_said_to_be_unanswered(
        held_back, cls: type, monkeypatch: pytest.MonkeyPatch) -> None:
    """No answer is no refusal: the arm may be moving, so it is sent its Stop before the Lower returns."""
    # The driver waits 3 s for an answer on a real arm.
    monkeypatch.setattr(link, "ANSWER_S", 0.3)
    arm, made = held_back(cls)
    mark = arm.recorder.mark()
    assert made.lower_to_rest() is False
    assert _commands(arm, mark)[:2] == ["ExecuteAction", "Stop"], "the arm went on with a move nobody answered"
    assert not arm.moving()
    assert made.lower_words == kinova.WORDS_UNANSWERED == (
        "The arm did not answer the move, so it was stopped and holds where it is.")
    assert _closed_since(arm, mark)[-2:] == ["Unsubscribe", "CloseSession"]
    arm.recorder.assert_still_since(arm.recorder.mark())
    assert arm.joints_deg != pytest.approx([kinova.to_degrees(v) for v in cls.MODEL.retract], abs=1.0)


def test_an_unanswered_move_whose_stop_is_not_answered_either_does_not_say_the_arm_holds(
        held_back, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(link, "ANSWER_S", 0.3)
    # 1 s on a real arm.
    monkeypatch.setattr(kinova, "STOP_ANSWER_S", 0.3)
    arm, made = held_back(which=("before_action_answer", "before_stop_answer"))
    mark = arm.recorder.mark()
    assert made.lower_to_rest() is False
    assert _commands(arm, mark)[:2] == ["ExecuteAction", "Stop"]
    assert made.lower_words == kinova.WORDS_LOST == "The arm stopped answering during the move."
    assert "holds" not in made.lower_words


def test_an_app_s_move_the_arm_never_answers_is_stopped_too(held_back, monkeypatch: pytest.MonkeyPatch,
                                                           caplog: pytest.LogCaptureFixture) -> None:
    monkeypatch.setattr(link, "ANSWER_S", 0.3)
    arm, made = held_back()
    mark = arm.recorder.mark()
    with caplog.at_level(logging.ERROR):
        assert made.move_joints([1.5, *START_7[1:]], 0.2) is False
    assert "the arm did not answer the move; stopping it" in caplog.text
    assert _commands(arm, mark) == ["ExecuteAction", "Stop"] and not arm.moving()


def test_a_gripper_command_the_arm_never_answers_sends_the_fingers_their_speed_of_0(
        held_back, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    """No answer is no refusal: the fingers may be closing, so they are sent their speed of 0 before the call
    returns."""
    # The driver waits 3 s for an answer on a real arm.
    monkeypatch.setattr(link, "ANSWER_S", 0.3)
    arm, made = held_back(which=("before_gripper_answer",), speedup=GRIPPER_STROKE_SPEEDUP)
    mark = arm.recorder.mark()
    with caplog.at_level(logging.ERROR):
        assert made.gripper_close() is False
    assert _commands(arm, mark) == ["SendGripperCommand", "SendGripperCommand"]
    from monorobot.hal.adapters.kinova_sdk.kortex_api.autogen.messages import Base_pb2

    held = arm.decoded([s for s in arm.recorder.since(mark) if s.what == "SendGripperCommand"][1])
    assert held.mode == Base_pb2.GRIPPER_SPEED and [f.value for f in held.gripper.finger] == [0.0]
    assert "the gripper was sent a speed of 0 and holds where it is" in caplog.text
    where = arm.finger_now()
    assert 0.0 < where < 1.0
    # Still closing, they would be a tenth further by now.
    time.sleep(0.1 / GRIPPER_STROKE_SPEEDUP)
    assert arm.finger_now() == pytest.approx(where, abs=0.005)


def test_an_unanswered_gripper_command_whose_speed_of_0_is_not_answered_does_not_say_it_holds(
        held_back, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    monkeypatch.setattr(link, "ANSWER_S", 0.3)
    # 1 s on a real arm.
    monkeypatch.setattr(kinova, "STOP_ANSWER_S", 0.3)
    arm, made = held_back(which=("before_gripper_answer", "before_gripper_hold_answer"),
                          speedup=GRIPPER_STROKE_SPEEDUP)
    mark = arm.recorder.mark()
    with caplog.at_level(logging.ERROR):
        assert made.gripper_close() is False
    assert _commands(arm, mark) == ["SendGripperCommand", "SendGripperCommand"]
    assert "the fingers may still move" in caplog.text
    assert "holds" not in caplog.text


@pytest.mark.parametrize(("stop_answered", "words"), [
    (True, "It did not reach its rest pose in time, so it holds where it is."),
    (False, "The arm stopped answering during the move."),
])
def test_a_lower_that_takes_too_long_says_it_holds_only_when_the_arm_answered_its_stop(
        bench: Bench, monkeypatch: pytest.MonkeyPatch, stop_answered: bool, words: str) -> None:
    # How long any move is waited for, at most.
    monkeypatch.setattr(kinova, "LONGEST_WAIT_S", 0.3)
    # 1 s on a real arm.
    monkeypatch.setattr(kinova, "STOP_ANSWER_S", 0.3)
    arm, made = bench.connected(speedup=1.0, endless=True)
    let_go = threading.Event()
    if not stop_answered:
        arm.before_stop_answer = lambda: let_go.wait(30.0)
    try:
        mark = arm.recorder.mark()
        assert made.lower_to_rest() is False
        assert made.lower_words == words
        assert _commands(arm, mark)[:2] == ["ExecuteAction", "Stop"] and not arm.moving()
    finally:
        let_go.set()


def test_a_lower_that_takes_too_long_whose_stop_the_arm_refuses_does_not_say_it_holds(
        bench: Bench, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    monkeypatch.setattr(kinova, "LONGEST_WAIT_S", 0.3)
    arm, made = bench.connected(speedup=1.0, endless=True, failing={"Stop"})
    with caplog.at_level(logging.ERROR):
        assert made.lower_to_rest() is False
    assert arm.moving()
    _assert_said_it_did_not_take_its_stop(made, caplog)


def test_an_unanswered_move_whose_stop_the_arm_refuses_does_not_say_it_holds(
        held_back, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    monkeypatch.setattr(link, "ANSWER_S", 0.3)
    arm, made = held_back(failing={"Stop"})
    with caplog.at_level(logging.ERROR):
        assert made.lower_to_rest() is False
    assert arm.moving()
    _assert_said_it_did_not_take_its_stop(made, caplog)


# Where a Stop lands inside lower_to_rest(), before the Lower has sent anything.
AS_IT_BEGINS, IN_ITS_FIRST_STEP = "as it begins", "while it reads the stop count"
AT_ITS_FIRST_READ = "at its first read"


def _stop_on_another_thread(made: kinova._KinovaGen3) -> None:
    """A Stop as the park helper sends it: from another thread, run to its end."""
    stopper = threading.Thread(target=made.emergency_stop, daemon=True)
    stopper.start()
    stopper.join(5.0)
    assert not stopper.is_alive(), "the stop did not return"


class _StopWhileHeld:
    """Stands in for the lock a stop counts itself under. The first time it is taken, a Stop starts on another thread
    and waits for it, then runs to its end before the taker goes on."""

    def __init__(self, arm: object, name: str) -> None:
        self._lock = getattr(arm, name)
        self._stopper = threading.Thread(target=arm.emergency_stop, daemon=True)  # type: ignore[attr-defined]
        self._at_the_lock = threading.Event()
        self._held_by_the_lower = False
        self.landed = False
        setattr(arm, name, self)

    def __enter__(self) -> None:
        if threading.current_thread() is self._stopper:
            self._at_the_lock.set()
            self._lock.acquire()
            return
        self._lock.acquire()
        if self._stopper.ident is None:
            self._held_by_the_lower = True
            self._stopper.start()
            assert self._at_the_lock.wait(5.0), "the stop never came for the lock"

    def __exit__(self, *exc: object) -> None:
        # Read while the lock is still held.
        first, self._held_by_the_lower = self._held_by_the_lower, False
        self._lock.release()
        if first:
            self._stopper.join(5.0)
            assert not self._stopper.is_alive(), "the stop did not return"
            self.landed = True


def _reads_the_flag_through(cls: type) -> type:
    """``cls`` with its "a Stop has come" flag behind a property, so a test can act at the very read of it. The
    value given is the one from before the test acted."""

    class Watched(cls):  # type: ignore[misc, valid-type]
        at_the_read: Callable[[], None] | None = None

        @property
        def _stopped(self) -> bool:
            value = self.__dict__.get("_stopped_value", False)
            if self.at_the_read is not None:
                self.at_the_read()
            return value

        @_stopped.setter
        def _stopped(self, value: bool) -> None:
            self.__dict__["_stopped_value"] = value

    Watched.__name__ = cls.__name__
    return Watched


class _StopAtTheFlag:
    """Starts a Stop on another thread as the Lower reads whether a Stop has come, and stands in for the lock a stop
    counts itself under. ``kept_waiting`` is True when the flag was read under that lock; read outside it, the Stop
    would run between the flag and the count, and the Lower would move the arm."""

    def __init__(self, arm: object, name: str) -> None:
        self._lock = getattr(arm, name)
        self._stopper = threading.Thread(target=arm.emergency_stop, daemon=True)  # type: ignore[attr-defined]
        self._at_the_lock = threading.Event()
        self._holder: int | None = None
        self.armed = False
        self.kept_waiting: bool | None = None
        setattr(arm, name, self)

    def __enter__(self) -> None:
        if threading.current_thread() is self._stopper:
            self._at_the_lock.set()
        self._lock.acquire()
        self._holder = threading.get_ident()

    def __exit__(self, *exc: object) -> None:
        mine = threading.current_thread() is self._stopper
        self._holder = None
        self._lock.release()
        if self.kept_waiting and not mine:
            self._stopper.join(5.0)
            assert not self._stopper.is_alive(), "the stop did not return"

    def at_the_read(self) -> None:
        if not self.armed or self._stopper.ident is not None:
            return
        self._stopper.start()
        if self._holder == threading.get_ident():
            assert self._at_the_lock.wait(5.0), "the stop never came for the lock"
            self.kept_waiting = True
        else:
            self._stopper.join(5.0)
            assert not self._stopper.is_alive(), "the stop did not return"
            self.kept_waiting = False


def _stop_lands(made: kinova._KinovaGen3, where: str, monkeypatch: pytest.MonkeyPatch) -> _StopWhileHeld | None:
    """Make a Stop land inside the arm's next lower_to_rest(), at ``where``. No sleep: the Lower itself calls it in."""
    if where == IN_ITS_FIRST_STEP:
        return _StopWhileHeld(made, "_send_lock")
    name = "_lower" if where == AS_IT_BEGINS else "_read_degrees"
    real = getattr(made, name)
    calls: list[int] = []

    def stopped_first() -> object:
        calls.append(1)
        if len(calls) == 1:
            _stop_on_another_thread(made)
        return real()

    monkeypatch.setattr(made, name, stopped_first)
    return None


@pytest.mark.parametrize("cls", LOWER_CLASSES)
def test_a_stop_between_connect_and_the_lower_stops_it_before_it_begins(bench: Bench, cls: type) -> None:
    arm, made = bench.connected(cls)
    held = list(arm.joints_deg)
    made.emergency_stop()
    mark = arm.recorder.mark()
    assert made.lower_to_rest() is False
    assert made.lower_words == kinova.WORDS_STOPPED == "It was stopped, so it holds where it is."
    assert _closed_since(arm, mark) == ["Unsubscribe", "CloseSession"]
    assert arm.joints_deg == held and all(arm.holds())
    assert made.is_connected() is False
    made.disconnect()
    assert _since(arm, mark) == ["Unsubscribe", "CloseSession"]
    assert _actions(arm) == []


@pytest.mark.parametrize("where", [AS_IT_BEGINS, IN_ITS_FIRST_STEP, AT_ITS_FIRST_READ])
@pytest.mark.parametrize("cls", LOWER_CLASSES)
def test_a_stop_that_lands_inside_the_lower_before_its_first_send_stops_it(bench: Bench, cls: type, where: str,
                                                                           monkeypatch: pytest.MonkeyPatch) -> None:
    """The park helper's gap: its Stop comes after its last look, when lower_to_rest() is already called."""
    arm, made = bench.connected(cls)
    held = list(arm.joints_deg)
    spy = _stop_lands(made, where, monkeypatch)
    mark = arm.recorder.mark()
    assert made.lower_to_rest() is False
    assert spy is None or spy.landed, "the Lower never took the lock a stop counts itself under"
    assert made.lower_words == kinova.WORDS_STOPPED
    assert _actions(arm) == [] and "SendGripperCommand" not in _names(arm)
    arm.recorder.assert_still_since(mark)
    sent = _closed_since(arm, mark)
    assert "Stop" in sent and sent[-2:] == ["Unsubscribe", "CloseSession"]
    assert arm.joints_deg == held and all(arm.holds())
    made.disconnect()
    arm.recorder.assert_still_since(mark)


@pytest.mark.parametrize("cls", LOWER_CLASSES)
def test_a_stop_that_starts_as_the_lower_reads_whether_one_came_is_kept_waiting_and_stops_it(bench: Bench,
                                                                                             cls: type) -> None:
    """The flag and the stop count are read in one step under the Lower's lock, so a Stop can't get in between."""
    arm = bench.arm(dof=cls.MODEL.dof)
    made = bench.adapter(_reads_the_flag_through(cls))
    assert made.connect() is True
    held = list(arm.joints_deg)
    spy = _StopAtTheFlag(made, "_send_lock")
    made.at_the_read = spy.at_the_read
    mark = arm.recorder.mark()
    spy.armed = True
    assert made.lower_to_rest() is False
    assert spy.kept_waiting is True, "the Lower read whether a Stop came outside the lock a stop counts itself under"
    assert made.lower_words == kinova.WORDS_STOPPED
    assert _actions(arm) == [] and "SendGripperCommand" not in _names(arm)
    arm.recorder.assert_still_since(mark)
    sent = _closed_since(arm, mark)
    assert "Stop" in sent and sent[-2:] == ["Unsubscribe", "CloseSession"]
    assert arm.joints_deg == held and all(arm.holds())


@pytest.mark.parametrize("cls", LOWER_CLASSES)
def test_a_new_connect_clears_the_stop_and_a_lower_then_works(bench: Bench, cls: type) -> None:
    arm, made = bench.connected(cls)
    made.emergency_stop()
    # It closed the session.
    assert made.lower_to_rest() is False
    arm.recorder.assert_still_since(0)
    assert made.connect() is True
    assert made.lower_to_rest() is True and made.lower_words is None
    assert arm.joints_deg == pytest.approx([kinova.to_degrees(v) for v in cls.MODEL.retract], abs=1e-3)


@pytest.mark.parametrize("cls", LOWER_CLASSES)
def test_a_stop_while_a_new_connect_closes_the_old_session_is_kept(bench: Bench, cls: type,
                                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    """Closing the old session can take a while on an arm that no longer answers, and a Stop meanwhile came after
    this connect began."""
    arm, made = bench.connected(cls)
    # The arm stopped answering: connected no more.
    made._on_lost()
    assert made.is_connected() is False
    close = made._close
    stopped: list[int] = []

    def close_with_a_stop() -> None:
        if not stopped:
            stopped.append(1)
            _stop_on_another_thread(made)
        close()

    monkeypatch.setattr(made, "_close", close_with_a_stop)
    assert made.connect() is True and stopped == [1]
    held = list(arm.joints_deg)
    mark = arm.recorder.mark()
    assert made.lower_to_rest() is False
    assert made.lower_words == kinova.WORDS_STOPPED
    assert _closed_since(arm, mark) == ["Unsubscribe", "CloseSession"]
    assert _actions(arm) == [] and arm.joints_deg == held
    # A later connect forgets it.
    assert made.connect() is True
    assert made.lower_to_rest() is True


@pytest.mark.parametrize("cls", LOWER_CLASSES)
def test_a_stop_refuses_only_the_lower_and_an_app_s_next_move_is_still_sent(bench: Bench, cls: type) -> None:
    arm, made = bench.connected(cls)
    made.emergency_stop()
    target = [v + 0.1 for v in made.get_joint_positions()]
    assert made.move_joints(target, 1.0) is True
    assert len(_actions(arm)) == 1


def test_another_session_in_control_gives_its_words_and_nothing_moves(bench: Bench) -> None:
    arm, made = bench.connected(refuse_actions_with="SESSION_NOT_IN_CONTROL")
    assert made.lower_to_rest() is False
    assert made.lower_words == ("Another program controls the arm (its web app or a gamepad). Release it there, then "
                                "try again.")
    assert arm.joints_deg == pytest.approx([fake_kortex.wrap_deg(math.degrees(v)) for v in START_7])


def test_another_refusal_gives_a_sentence_of_the_driver_s_and_logs_the_copy_s_words(
        bench: Bench, caplog: pytest.LogCaptureFixture) -> None:
    arm, made = bench.connected(refuse_actions_with="INVALID_PARAM")
    with caplog.at_level(logging.ERROR):
        assert made.lower_to_rest() is False
    assert made.lower_words == kinova.WORDS_REFUSED == "The arm refused the move, so it holds where it is."
    assert "the arm refused the move: INVALID_PARAM (KServerException)" in caplog.text
    assert "Stop" not in _names(arm), "an answer that refuses is no move to stop"


def _writes_fail_from_the_lower_s_move(arm: fake_kortex.FakeKortex, monkeypatch: pytest.MonkeyPatch) -> dict:
    """From the Lower's move on, every write to the arm fails as one on a connection that broke does: the copy's
    router raises what its transport raised, with the system's words. ``since`` is the recorder's mark then."""
    from monorobot.hal.adapters.kinova_sdk.kortex_api import RouterClient
    from monorobot.hal.adapters.kinova_sdk.kortex_api.autogen.client_stubs.BaseClientRpc import BaseFunctionUid

    send = RouterClient.RouterClient.send
    broken: dict = {"since": None}

    def breaks(self, payload, service_version, function_uid, device_id, options=None):
        if broken["since"] is None and function_uid == BaseFunctionUid.uidExecuteAction:
            broken["since"] = arm.recorder.mark()
        if broken["since"] is not None:
            raise BrokenPipeError(32, "Broken pipe")
        return send(self, payload, service_version, function_uid, device_id, options)

    monkeypatch.setattr(RouterClient.RouterClient, "send", breaks)
    return broken


def test_a_move_that_could_not_be_written_is_not_taken_for_a_refusal(bench: Bench, monkeypatch) -> None:
    arm, made = bench.connected()
    held = list(arm.joints_deg)
    broken = _writes_fail_from_the_lower_s_move(arm, monkeypatch)
    assert made.lower_to_rest() is False
    assert broken["since"] is not None, "the Lower got as far as its move"
    assert made.lower_words == kinova.WORDS_NOT_SENT == "The move could not be sent, so it holds where it is."
    assert _actions(arm) == [] and arm.joints_deg == held and all(arm.holds())
    assert not made.is_connected()


def test_a_move_that_could_not_be_written_reaches_the_window_in_the_drivers_words(bench: Bench, switch_env,
                                                                                  monkeypatch) -> None:
    """Through the park helper and serve's reading of its event, which becomes ``info.lower_words``."""
    import os

    from monorobot.hal import park
    from monorobot.serve.park import _lower_words

    # A real robot type is parked only with the sim-only switch off.
    switch_env(MONOROBOT_SIM_ONLY=None)
    arm = bench.arm()
    _writes_fail_from_the_lower_s_move(arm, monkeypatch)
    events: list[dict] = []
    # A stdin that stays open: closing it is a Stop.
    read_end, write_end = os.pipe()
    try:
        with os.fdopen(read_end, "rb", buffering=0) as stdin:
            code = park.park("kinova_gen3_7dof", robot_id="k-1", kwargs={"host": "127.0.0.1"}, emit=events.append,
                             stdin=stdin, exit_now=None)
    finally:
        os.close(write_end)
    words = kinova.WORDS_NOT_SENT
    assert code == 1
    assert events[-1] == {"event": "error", "code": "holding", "message": words, "lower_words": words}
    assert _lower_words(events[-1]) == words
    assert _actions(arm) == []


def test_an_abort_by_the_arm_mid_lower_gives_its_reason_in_the_log_only(bench: Bench,
                                                                        caplog: pytest.LogCaptureFixture) -> None:
    arm, made = bench.connected(abort_with="CONTROL_JOINT_POSITION_LIMIT")
    with caplog.at_level(logging.ERROR):
        assert made.lower_to_rest() is False
    assert made.lower_words == kinova.WORDS_ABORT == "The arm stopped the move by itself, so it holds where it is."
    assert "the arm aborted the move (CONTROL_JOINT_POSITION_LIMIT)" in caplog.text


@pytest.mark.parametrize("arm_kwargs", [{"password": "changed"}, {"username": "owner"}])
def test_a_login_the_owner_changed_gives_plain_words_and_logs_how_to_give_it_in_a_terminal(
        bench: Bench, arm_kwargs: dict, caplog: pytest.LogCaptureFixture) -> None:
    arm = bench.arm(**arm_kwargs)
    made = bench.adapter()
    with caplog.at_level(logging.ERROR):
        assert made.connect() is False
    assert made.lower_words == ("Its login is not the factory one, so it can be lowered only from a terminal, where "
                                "its login can be given.")
    assert "`" not in made.lower_words and "monorobot" not in made.lower_words
    assert "`monorobot robot park` and `--kwarg=username=...` and `--kwarg=password=...`" in caplog.text
    arm.recorder.assert_still_since(0)


def test_a_login_set_by_hand_and_refused_says_to_check_it(bench: Bench) -> None:
    bench.arm(password="changed")
    made = bench.adapter(password="wrong")
    assert made.connect() is False
    assert made.lower_words == "The arm refused its login. Check the username and password settings."


def test_another_refused_connect_keeps_its_own_words(bench: Bench) -> None:
    bench.arm(arm_state="ARMSTATE_IN_FAULT")
    made = bench.adapter()
    assert made.connect() is False
    assert made.lower_words.startswith("The arm reports a fault.")


def test_the_lower_bound_covers_its_worst_case() -> None:
    # The longest move a Lower can send: a joint that turns without end taken a full turn, the longer way round.
    worst = kinova.PEAK_OVER_AVERAGE * 2 * math.pi / (kinova.LOWER_SHARE * kinova.JOINT_SPEED_CAP_RAD_S)
    assert worst == pytest.approx(54.0, abs=0.2)
    assert worst <= kinova.MAX_MOVE_S
    for cls in (kinova.KinovaGen3Adapter, kinova.KinovaGen3SixAdapter):
        assert 1.5 * worst + 5.0 + kinova.LOWER_SETUP_S <= cls.LOWER_MOST_S


# The maker's Home and Retract poses as the arm stores them, in degrees (0 to 360): joint 3 at 180 on both.
HOME_DEG = [0.0, 15.0, 180.0, 230.0, 0.0, 55.0, 90.0]
RETRACT_DEG = [0.0, 340.0, 180.0, 214.0, 0.0, 310.0, 90.0]


def _sent_deg(action) -> list[float]:
    return [a.value for a in action.reach_joint_angles.joint_angles.joint_angles]


@pytest.mark.parametrize(("reading", "asked"), [(359.9994, 0.0006), (0.0006, -0.0006), (359.95, 0.04)])
def test_a_reading_that_jitters_across_0_is_sent_as_the_reading_and_nothing_turns(bench: Bench, reading: float,
                                                                                   asked: float) -> None:
    # The app read the joint on one side of 0, the driver on the other. The stand-in goes the plain way from 0..360
    # readings, the worst case: sent as almost 0 against a reading of almost 360, it would turn a whole turn.
    arm, made = bench.connected(speedup=1.0, continuous_way="plain",
                                start_deg=[reading, 15.0, 0.0, 130.0, 0.0, 35.0, 0.0])
    target = [math.radians(asked), *START_7[1:]]
    began = time.monotonic()
    assert made.move_joints(target, 0.5) is True
    assert time.monotonic() - began < 2.0
    (action,) = _actions(arm)
    assert _sent_deg(action)[0] == pytest.approx(reading, abs=1e-4)
    assert action.reach_joint_angles.constraint.value == pytest.approx(kinova.SHORTEST_MOVE_S)
    assert arm.joints_deg[0] == pytest.approx(reading, abs=1e-4)
    assert not made.stopped_the_long_way


def test_a_goal_a_little_more_than_the_snap_away_is_sent_as_itself(bench: Bench) -> None:
    arm, made = bench.connected(start_deg=[359.8, 15.0, 0.0, 130.0, 0.0, 35.0, 0.0])
    assert made.move_joints([math.radians(0.2), *START_7[1:]], 0.5) is True
    assert _sent_deg(_actions(arm)[0])[0] == pytest.approx(0.2, abs=1e-6)


@pytest.mark.parametrize(("start", "goal"), [(-10.0, 10.0), (10.0, -10.0), (170.0, -170.0), (-170.0, 170.0)])
def test_a_continuous_joint_is_timed_and_sent_the_short_way_and_gets_there(bench: Bench, start: float,
                                                                           goal: float) -> None:
    arm, made = bench.connected(start_deg=[start, 15.0, 0.0, 130.0, 0.0, 35.0, 0.0])
    here = made.get_joint_positions()
    target = [math.radians(goal), *START_7[1:]]
    assert made.move_joints(target, 0.5) is True
    (action,) = _actions(arm)
    assert _sent_deg(action)[0] == pytest.approx(goal % 360.0, abs=1e-6)
    assert action.reach_joint_angles.constraint.value == pytest.approx(
        kinova.joint_seconds(kinova.GEN3_7DOF, here, target, 0.5), rel=1e-6)
    # The long way, 340 degrees at the maker's top speed, is slower than the 20 degrees at half the cap.
    assert action.reach_joint_angles.constraint.value == pytest.approx(
        1.875 * math.radians(340.0) / kinova.JOINT_SPEED_LIMIT_RAD_S, rel=1e-6)
    assert made.get_joint_positions()[0] == pytest.approx(math.radians(goal), abs=1e-4)


@pytest.mark.parametrize(("way", "start", "goal"), [("plain", -10.0, 10.0), ("plain", 10.0, -10.0),
                                                    ("half", 170.0, -170.0), ("half", -170.0, 170.0)])
def test_an_arm_that_starts_the_long_way_round_is_stopped_within_a_few_degrees(bench: Bench, way: str, start: float,
                                                                               goal: float) -> None:
    arm, made = bench.connected(speedup=1.0, continuous_way=way, start_deg=[start, 15.0, 0.0, 130.0, 0.0, 35.0, 0.0])
    mark = arm.recorder.mark()
    assert made.move_joints([math.radians(goal), *START_7[1:]], 0.5) is False
    assert made.stopped_the_long_way
    assert _commands(arm, mark) == ["ExecuteAction", "Stop"]
    assert not arm.moving()
    # The wrong way from the start, never more than a watch's worth past the 5 degree threshold.
    wrong = abs(kinova.short_way_deg(start, arm.joints_deg[0]))
    assert 5.0 <= wrong < 25.0
    # It went the other way from the short one.
    short = kinova.short_way_deg(start, goal)
    assert math.copysign(1.0, kinova.short_way_deg(start, arm.joints_deg[0])) != math.copysign(1.0, short)
    assert made._lower_end_words(first=False) == kinova.WORDS_WRONG_WAY


@pytest.mark.parametrize("pose", [HOME_DEG, RETRACT_DEG], ids=["Home", "Retract"])
def test_an_app_starts_from_the_maker_s_home_and_retract(bench: Bench, pose: list[float]) -> None:
    arm, made = bench.connected(start_deg=list(pose))
    here = made.get_joint_positions()
    assert here[2] == pytest.approx(math.pi)
    # Going back where it read, the usual first and last move of an app, is taken and moves nothing.
    assert made.move_joints(here, 0.5) is True
    assert _sent_deg(_actions(arm)[-1]) == pytest.approx(pose, abs=1e-6)
    # Joint 3 a little either side of 180 degrees, and past pi as a number: any angle, normalised.
    for asked, sent in ((math.pi - 0.05, 180.0 - math.degrees(0.05)), (-math.pi + 0.05, 180.0 + math.degrees(0.05)),
                        (math.pi + 0.05, 180.0 + math.degrees(0.05)), (3 * math.pi, 180.0)):
        goal = list(here)
        goal[2] = asked
        assert made.move_joints(goal, 1.0) is True, asked
        # The message carries a 32-bit float.
        assert _sent_deg(_actions(arm)[-1])[2] == pytest.approx(sent, abs=1e-4)
        # Timed for the long way round at the maker's top speed (under 14 s), in case the arm takes it.
        assert _actions(arm)[-1].reach_joint_angles.constraint.value < 14.0
        assert made.move_joints(here, 1.0) is True
    # A limited joint keeps its limit.
    goal = list(here)
    goal[1] = 2.3
    with pytest.raises(ValueError, match="joint 1"):
        made.move_joints(goal)


@pytest.mark.parametrize("pose", [HOME_DEG, RETRACT_DEG], ids=["Home", "Retract"])
def test_a_pose_move_and_a_lower_start_from_home_and_retract(bench: Bench, pose: list[float]) -> None:
    arm, made = bench.connected(start_deg=list(pose))
    position, _ = made.get_end_effector_pose()
    target = (float(position[0]), float(position[1]), float(position[2]) + 0.02)
    assert made.move_to_pose(target, None, 0.1) is True
    assert made.lower_to_rest() is True, made.lower_words
    # Joint 7's 1.57 is within the snap of the 90 degrees it read, so it was sent 90 and did not move.
    assert arm.joints_deg == pytest.approx([kinova.to_degrees(v) for v in kinova.RETRACT_7DOF_RAD],
                                           abs=kinova.SAME_ANGLE_DEG)


def test_the_safety_monitor_takes_any_angle_on_a_continuous_joint_and_keeps_the_limited_ones() -> None:
    from monorobot.hal.safety import SafetyMonitor, SafetyViolation

    monitor = SafetyMonitor.for_adapter(kinova.KinovaGen3Adapter)
    for value in (math.pi, -math.pi, math.pi + 0.5, 10.0, -10.0):
        monitor.validate("move_joints", {"joints": [value, 0.0, value, 0.0, value, 0.0, value]})
    with pytest.raises(SafetyViolation, match="Joint 1"):
        monitor.validate("move_joints", {"joints": [0.0, 2.3, 0.0, 0.0, 0.0, 0.0, 0.0]})


@pytest.mark.parametrize(("start", "goal", "speed"), [(-1.0, 1.0, 0.5), (-1.0, 1.0, 1.0), (1.0, -1.0, 1.0)])
def test_a_small_move_across_0_that_goes_the_long_way_is_stopped_within_ten_degrees(bench: Bench, start: float,
                                                                                    goal: float, speed: float) -> None:
    # Timed for the long way at the maker's top speed, so the wrong way is slow enough to be caught at once.
    arm, made = bench.connected(speedup=1.0, continuous_way="plain",
                                start_deg=[start % 360.0, 15.0, 0.0, 130.0, 0.0, 35.0, 0.0])
    assert made.move_joints([math.radians(goal), *START_7[1:]], speed) is False
    seconds = _actions(arm)[-1].reach_joint_angles.constraint.value
    assert math.radians(358.0) / seconds <= kinova.JOINT_SPEED_LIMIT_RAD_S
    assert abs(kinova.short_way_deg(start, arm.joints_deg[0])) <= 10.0
    assert made.stopped_the_long_way


def test_after_a_long_way_stop_nothing_moves_until_it_is_connected_again(bench: Bench) -> None:
    # An app that tries the move again in its loop must not creep the joint round, a few degrees each time.
    arm, made = bench.connected(speedup=1.0, continuous_way="plain",
                                start_deg=[350.0, 15.0, 0.0, 130.0, 0.0, 35.0, 0.0])
    goal = [math.radians(10.0), *START_7[1:]]
    assert made.move_joints(goal, 0.5) is False
    held = list(arm.joints_deg)
    sent = len(_actions(arm))
    for _ in range(20):
        assert made.move_joints(goal, 0.5) is False
    assert made.move_to_pose((0.45, 0.1, 0.35), None, 0.1) is False
    assert made.lower_to_rest() is False and made.lower_words == kinova.WORDS_WRONG_WAY
    assert len(_actions(arm)) == sent and arm.joints_deg == pytest.approx(held)
    assert kinova.WORDS_WRONG_WAY == ("The arm began to turn a joint the long way round. It holds where it is; "
                                      "reconnect it to move it again.")
    # A new connect moves again (lower_to_rest closed the session).
    arm.continuous_way = "short"
    assert made.connect() is True and not made.stopped_the_long_way
    assert made.move_joints(goal, 1.0) is True


@pytest.mark.parametrize(("start", "goal"), [(-5.0, 168.0), (5.0, -168.0)])
def test_a_move_of_nearly_half_a_turn_is_watched_too(bench: Bench, start: float, goal: float) -> None:
    # 173 degrees the short way, across 0; the plain stand-in turns 187 degrees the other way, and is caught.
    arm, made = bench.connected(speedup=1.0, continuous_way="plain",
                                start_deg=[start % 360.0, 15.0, 0.0, 130.0, 0.0, 35.0, 0.0])
    assert abs(kinova.short_way_deg(start, goal)) == pytest.approx(173.0)
    assert made.move_joints([math.radians(goal), *START_7[1:]], 1.0) is False
    assert made.stopped_the_long_way
    assert abs(kinova.short_way_deg(start, arm.joints_deg[0])) <= 10.0


SIX_START = [0.0, 15.0, 130.0, 0.0, 35.0, 0.0]


def test_the_six_joint_arm_sends_a_jittering_reading_on_each_endless_joint(bench: Bench) -> None:
    reading = [359.9994, 15.0, 130.0, 0.0006, 35.0, 359.99]
    arm, made = bench.connected(kinova.KinovaGen3SixAdapter, continuous_way="plain", start_deg=list(reading))
    assert kinova.GEN3_6DOF.continuous == (0, 3, 5)
    target = [math.radians(0.0003), math.radians(15.0), math.radians(130.0), math.radians(-0.0004), math.radians(35.0),
              math.radians(0.05)]
    assert made._command_degrees(target, reading) == pytest.approx(reading, abs=1e-9)
    assert made.move_joints(target, 0.5) is True
    assert _sent_deg(_actions(arm)[-1]) == pytest.approx(reading, abs=1e-4)
    assert _actions(arm)[-1].reach_joint_angles.constraint.value == pytest.approx(kinova.SHORTEST_MOVE_S)


@pytest.mark.parametrize("joint", [0, 3, 5])
def test_the_six_joint_arm_stops_each_endless_joint_that_goes_the_long_way(bench: Bench, joint: int) -> None:
    start = [math.radians(v) for v in SIX_START]
    reading = list(SIX_START)
    reading[joint] = 358.0
    arm, made = bench.connected(kinova.KinovaGen3SixAdapter, speedup=1.0, continuous_way="plain",
                                start_deg=list(reading))
    goal = list(start)
    goal[joint] = math.radians(2.0)
    assert made._command_degrees(goal, reading)[joint] == pytest.approx(2.0)
    assert made.move_joints(goal, 1.0) is False and made.stopped_the_long_way
    assert abs(kinova.short_way_deg(358.0, arm.joints_deg[joint])) <= 10.0

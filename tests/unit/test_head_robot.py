"""The head class: units, limits checked before anything is sent, blocking moves, the stop count and the latch."""

from __future__ import annotations

import math
import threading
import time
from typing import Any

import pytest

from monorobot.hal.base import HEAD_POSE_KEYS, HEAD_RANGES, HeadRobot
from monorobot.hal.limits import LimitsError
from monorobot.hal.proxy import build_proxy_class
from monorobot.hal.safety import SafetyViolation, check_calls
from tests.robots.fake_head import ASLEEP, AWAKE, TINY_HEAD_LIMITS, TinyHead
from tests.robots.record import Recorder

pytestmark = pytest.mark.unit

STEP = 1e-3


@pytest.fixture
def head() -> TinyHead:
    robot = TinyHead()
    assert robot.connect() is True
    yield robot
    robot.disconnect()


def _middle(key: str) -> float:
    lower, upper = TINY_HEAD_LIMITS[key]
    return (lower + upper) / 2


def _run(call: Any) -> tuple[threading.Thread, dict[str, Any]]:
    out: dict[str, Any] = {}

    def run() -> None:
        try:
            out["result"] = call()
        except BaseException as exc:  # noqa: BLE001 - handed back to the test
            out["error"] = exc

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, out


def test_every_range_has_a_unit_and_the_pose_names_every_part() -> None:
    assert set(HEAD_RANGES) == set(TINY_HEAD_LIMITS)
    assert set(HEAD_RANGES.values()) == {"rad", "m", "s"}
    assert set(HEAD_POSE_KEYS) == set(AWAKE)


def test_moves_inside_the_limits_land_and_return_true(head: TinyHead) -> None:
    assert head.wake_up() is True
    assert head.get_head_pose() == AWAKE
    assert head.move_head(0.1, -0.2, 0.3, duration=0.05) is True
    assert head.set_antennas(0.5, -0.5, duration=0.05) is True
    assert head.turn_body(1.0, duration=0.05) is True
    pose = head.get_head_pose()
    assert (pose["roll"], pose["pitch"], pose["yaw"]) == (0.1, -0.2, 0.3)
    assert (pose["right_antenna"], pose["left_antenna"], pose["body_yaw"]) == (0.5, -0.5, 1.0)
    assert head.look_at(1.0, 1.0, 0.0, duration=0.05) is True
    assert head.get_head_pose()["yaw"] == pytest.approx(math.pi / 4)
    assert head.sleep() is True
    assert head.get_head_pose() == ASLEEP


def test_a_move_blocks_for_its_duration(head: TinyHead) -> None:
    began = time.monotonic()
    assert head.move_head(0.0, 0.0, 0.2, duration=0.3) is True
    assert time.monotonic() - began >= 0.29


# (method, the arguments by range key, the range each one is checked against)
CALLS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "move_head": (("roll", "pitch", "yaw", "duration"), ("roll", "pitch", "yaw", "duration_s")),
    "set_antennas": (("right", "left", "duration"), ("antenna", "antenna", "duration_s")),
    "turn_body": (("yaw", "duration"), ("body_yaw", "duration_s")),
}


def _inside_args(method: str) -> list[float]:
    """The middle of each range, but the shortest duration, so the moves are quick."""
    return [TINY_HEAD_LIMITS[key][0] if key == "duration_s" else _middle(key) for key in CALLS[method][1]]


@pytest.mark.parametrize("method", sorted(CALLS))
def test_one_step_past_each_bound_is_refused_and_sends_nothing(head: TinyHead, method: str) -> None:
    names, keys = CALLS[method]
    mark = head.recorder.mark()
    for i, key in enumerate(keys):
        lower, upper = TINY_HEAD_LIMITS[key]
        for past in (lower - STEP, upper + STEP):
            args = _inside_args(method)
            args[i] = past
            with pytest.raises(SafetyViolation, match=f"{method}: .*outside .*refused, nothing was sent"):
                getattr(head, method)(*args)
    head.recorder.assert_still_since(mark)
    assert head.recorder.since(mark) == []
    for i, key in enumerate(keys):                      # each bound itself is inside (no 10 s move, though)
        for bound in TINY_HEAD_LIMITS[key][: 1 if key == "duration_s" else 2]:
            args = _inside_args(method)
            args[i] = bound
            assert getattr(head, method)(*args) is True, f"{names[i]} at {bound}"


def test_look_at_checks_the_point_s_distance_and_the_driver_refuses_what_the_head_cannot_reach(head: TinyHead) -> None:
    mark = head.recorder.mark()
    with pytest.raises(SafetyViolation, match=r"look_at: look_at_m 0\.010 m is outside 0\.050\.\.5\.000 m"):
        head.look_at(0.01, 0.0, 0.0)
    with pytest.raises(SafetyViolation, match="look_at_m 6.000 m"):
        head.look_at(6.0, 0.0, 0.0)
    with pytest.raises(SafetyViolation, match="duration"):
        head.look_at(1.0, 0.0, 0.0, duration=20.0)
    with pytest.raises(SafetyViolation, match="cannot turn to look at"):
        head.look_at(-1.0, 0.0, 0.0)
    assert head.recorder.since(mark) == []


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_a_number_that_is_not_finite_is_refused(head: TinyHead, bad: float) -> None:
    mark = head.recorder.mark()
    for call in (lambda: head.move_head(bad, 0.0, 0.0), lambda: head.move_head(0.0, 0.0, 0.0, duration=bad),
                 lambda: head.look_at(1.0, bad, 0.0), lambda: head.set_antennas(0.0, bad),
                 lambda: head.turn_body(bad)):
        with pytest.raises(SafetyViolation, match="not a finite number"):
            call()
    assert head.recorder.since(mark) == []


def test_a_value_that_is_not_a_number_is_refused(head: TinyHead) -> None:
    for bad in ("0.1", None, True, [0.1]):
        with pytest.raises(ValueError, match="must be a number"):
            head.move_head(bad, 0.0, 0.0)  # type: ignore[arg-type]
    assert head.recorder.sent == []


def test_a_head_that_declares_no_limits_sends_nothing() -> None:
    class Undeclared(TinyHead):
        CAPABILITIES = {"kind": "head"}

    class HalfDeclared(TinyHead):
        CAPABILITIES = {"kind": "head", "head": {**TINY_HEAD_LIMITS, "yaw": [1.0, -1.0]}}

    for cls, message in ((Undeclared, r"declares no CAPABILITIES\['head'\]"), (HalfDeclared, "not below upper")):
        robot = cls()
        assert robot.connect() is True
        with pytest.raises(LimitsError, match=message):
            robot.move_head(0.0, 0.0, 0.0)
        assert robot.recorder.sent == []


def test_a_stop_ends_a_move_at_once_and_it_lands_nowhere(head: TinyHead) -> None:
    before = head.get_head_pose()
    thread, out = _run(lambda: head.move_head(0.0, 0.0, 1.0, duration=5.0))
    head.recorder.wait_for(lambda sent: sent.what == "move_head")
    began = time.monotonic()
    head.emergency_stop()
    thread.join(1.0)
    assert not thread.is_alive() and time.monotonic() - began < 1.0
    assert out == {"result": False}
    assert head.get_head_pose() == before
    assert [sent.what for sent in head.recorder.sent][-1] == "stop"


def test_a_stop_counts_only_for_the_moves_under_way(head: TinyHead) -> None:
    head.emergency_stop()
    head.emergency_stop()
    assert head.move_head(0.0, 0.0, 0.1, duration=0.05) is True


def test_one_move_at_a_time(head: TinyHead) -> None:
    thread, out = _run(lambda: head.turn_body(1.0, duration=5.0))
    head.recorder.wait_for(lambda sent: sent.what == "turn_body")
    with pytest.raises(RuntimeError, match="already moving: one move at a time"):
        head.move_head(0.0, 0.0, 0.0)
    head.emergency_stop()
    thread.join(1.0)
    assert out == {"result": False}


def test_the_latch_refuses_every_move_and_connect_for_good(head: TinyHead) -> None:
    head._stop_and_latch()
    mark = head.recorder.mark()
    for call in (lambda: head.move_head(0.0, 0.0, 0.0), lambda: head.look_at(1.0, 0.0, 0.0),
                 lambda: head.set_antennas(0.0, 0.0), lambda: head.turn_body(0.0), head.wake_up, head.sleep):
        assert call() is False
    head.recorder.assert_still_since(mark)
    head.disconnect()
    assert head.connect() is False
    assert head.get_head_pose() == ASLEEP


def test_a_latch_during_a_move_ends_it(head: TinyHead) -> None:
    thread, out = _run(lambda: head.move_head(0.0, 0.0, 1.0, duration=5.0))
    head.recorder.wait_for(lambda sent: sent.what == "move_head")
    head._stop_and_latch()
    thread.join(1.0)
    assert out == {"result": False}


def test_stops_are_safe_before_connect_and_after_disconnect() -> None:
    robot = TinyHead()
    robot.emergency_stop()
    assert robot.connect() is True
    robot.disconnect()
    robot.emergency_stop()


def test_a_head_behind_check_calls_still_refuses_non_finite_moves() -> None:
    robot = check_calls(TinyHead())
    assert robot.connect() is True
    with pytest.raises(SafetyViolation, match="move_head: yaw is nan"):
        robot.move_head(0.0, 0.0, math.nan)
    with pytest.raises(SafetyViolation, match="turn_body: duration is inf"):
        robot.turn_body(0.0, duration=math.inf)
    assert robot.move_head(0.0, 0.0, 0.1, duration=0.05) is True


def test_an_app_reaches_every_head_call_through_the_proxy() -> None:
    proxy = build_proxy_class(TinyHead)
    for name in ("move_head", "look_at", "set_antennas", "turn_body", "get_head_pose", "wake_up", "sleep",
                 "emergency_stop"):
        assert callable(getattr(proxy, name, None)), name
        assert getattr(proxy, name).__doc__ == getattr(TinyHead, name).__doc__


def test_the_move_hooks_must_be_written() -> None:
    with pytest.raises(TypeError, match="abstract"):
        HeadRobot()  # type: ignore[abstract]


def test_a_stop_from_another_thread_wakes_a_wait_at_once() -> None:
    robot = TinyHead(Recorder.still())
    stops = robot._stops
    thread, out = _run(lambda: robot._wait(5.0, stops))
    time.sleep(0.05)
    robot.emergency_stop()
    thread.join(0.5)
    assert out == {"result": False}
    assert robot._wait(0.0, robot._stops) is True

"""The walking humanoid class, LeggedHumanoidRobot, on a tiny stand-in walker."""

from __future__ import annotations

import logging
import math
import re
import threading
import time
from typing import Any

import pytest

from monorobot.hal.base import (
    HUMANOID_CALLS,
    HUMANOID_STATE_KEYS,
    WALK_RANGES,
    HumanoidArmReader,
    LeggedHumanoidRobot,
)
from monorobot.hal.limits import LimitsError
from monorobot.hal.proxy import build_proxy_class
from monorobot.hal.rpc_protocol import Response, decode_response, encode_response
from monorobot.hal.safety import MOTION_METHODS, SafetyViolation, check_calls
from tests.robots.fake_humanoid import TINY_ARM, TINY_GESTURES, TINY_WALK, TinyWalker, limp

pytestmark = pytest.mark.unit

STEP = 1e-3


class QuickWalker(TinyWalker):
    WALK_TICK_S = 0.1


@pytest.fixture
def walker() -> TinyWalker:
    robot = QuickWalker()
    assert robot.connect() is True
    yield robot
    robot.disconnect()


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


def _walks(robot: TinyWalker, mark: int = 0) -> list[tuple]:
    return [s.args for s in robot.recorder.since(mark) if s.what == "walk"]


def _middle(key: str) -> float:
    lower, upper = TINY_WALK[key]
    return (lower + upper) / 2


def test_every_walk_range_has_a_unit_and_every_call_is_on_the_class() -> None:
    assert set(WALK_RANGES) == set(TINY_WALK)
    assert set(WALK_RANGES.values()) == {"m/s", "rad/s", "m"}
    for name in HUMANOID_CALLS:
        assert callable(getattr(LeggedHumanoidRobot, name, None)), name


def test_a_gesture_is_not_a_motion_call_of_the_safety_monitor_so_the_class_checks_it() -> None:
    assert "gesture" not in MOTION_METHODS
    assert {"move_base", "navigate_to"} <= MOTION_METHODS


def test_the_hooks_must_be_written() -> None:
    class Half(LeggedHumanoidRobot):
        def _do_connect(self) -> bool:
            return True

        def _do_disconnect(self) -> None: ...

    with pytest.raises(TypeError, match="_do_walk"):
        Half()


def test_an_app_reaches_every_humanoid_call_through_the_proxy() -> None:
    proxy = build_proxy_class(TinyWalker)
    for name in HUMANOID_CALLS:
        assert callable(getattr(proxy, name, None)), name
        assert getattr(proxy, name).__doc__ == getattr(TinyWalker, name).__doc__


def test_move_base_sends_one_tick_and_returns_at_once(walker: TinyWalker) -> None:
    started = time.monotonic()
    assert walker.move_base(0.2, -0.1, 0.3) is None
    assert time.monotonic() - started < 0.05
    assert _walks(walker) == [(0.2, -0.1, 0.3, QuickWalker.WALK_TICK_S)]
    assert LeggedHumanoidRobot.WALK_TICK_S == 1.0


def test_move_base_takes_each_bound_itself(walker: TinyWalker) -> None:
    for key, index in (("vx", 0), ("vy", 1), ("vyaw", 2)):
        for bound in TINY_WALK[key]:
            args = [0.0, 0.0, 0.0]
            args[index] = bound
            walker.move_base(*args)
    assert len(_walks(walker)) == 6


@pytest.mark.parametrize("key, index", [("vx", 0), ("vy", 1), ("vyaw", 2)])
def test_one_step_past_each_walk_bound_is_refused_and_sends_nothing(walker: TinyWalker, key: str, index: int) -> None:
    lower, upper = TINY_WALK[key]
    for past in (lower - STEP, upper + STEP):
        args = [0.0, 0.0, 0.0]
        args[index] = past
        with pytest.raises(SafetyViolation, match=f"move_base: {key} .* is outside .*refused, nothing was sent"):
            walker.move_base(*args)
    assert walker.recorder.sent == []


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_a_number_that_is_not_finite_is_refused(walker: TinyWalker, bad: float) -> None:
    with pytest.raises(SafetyViolation, match="not a finite number"):
        walker.move_base(0.0, bad, 0.0)
    with pytest.raises(SafetyViolation, match="not a finite number"):
        walker.navigate_to(bad, 0.0)
    with pytest.raises(SafetyViolation, match="not a finite number"):
        walker.navigate_to(0.5, 0.0, bad)
    assert walker.recorder.sent == []


def test_a_value_that_is_not_a_number_is_refused(walker: TinyWalker) -> None:
    for bad in ("0.1", None, True, [0.1]):
        with pytest.raises(ValueError, match="must be a number"):
            walker.move_base(bad, 0.0, 0.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must be a number"):
        walker.navigate_to("1", 0.0)  # type: ignore[arg-type]
    assert walker.recorder.sent == []


@pytest.mark.parametrize("walk, message", [
    (None, "declares no CAPABILITIES\\['walk'\\]"),
    ({k: v for k, v in TINY_WALK.items() if k != "vy"}, "\\['vy'\\] must be \\[lower, upper\\]"),
    ({**TINY_WALK, "vx": [0.5, -0.3]}, "not below upper"),
    ({**TINY_WALK, "vyaw": [-0.6, math.inf]}, "finite numbers"),
])
def test_a_humanoid_with_missing_or_unsound_walk_pairs_sends_nothing(walk: Any, message: str) -> None:
    caps = {k: v for k, v in TinyWalker.CAPABILITIES.items() if k != "walk"}
    if walk is not None:
        caps["walk"] = walk
    robot = type("Unsound", (TinyWalker,), {"CAPABILITIES": caps})()
    assert robot.connect() is True
    with pytest.raises(LimitsError, match=message):
        robot.move_base(0.1, 0.0, 0.0)
    with pytest.raises(LimitsError, match=message):
        robot.navigate_to(0.5, 0.0)
    assert robot.recorder.sent == []


def test_walking_is_refused_while_the_robot_is_in_a_state_the_driver_does_not_know(walker: TinyWalker) -> None:
    walker.allowed = False
    with pytest.raises(RuntimeError, match="move_base refused, nothing was sent"):
        walker.move_base(0.1, 0.0, 0.0)
    with pytest.raises(RuntimeError, match="navigate_to refused, nothing was sent"):
        walker.navigate_to(0.5, 0.0)
    with pytest.raises(RuntimeError, match="gesture refused, nothing was sent"):
        walker.gesture("wave")
    assert walker.recorder.sent == []


def test_walking_is_refused_before_connect() -> None:
    robot = TinyWalker()
    with pytest.raises(RuntimeError, match="refused, nothing was sent"):
        robot.move_base(0.1, 0.0, 0.0)
    assert robot.recorder.sent == []


def test_the_safety_monitor_checks_the_walking_speed_too() -> None:
    robot = check_calls(TinyWalker())
    assert robot.connect() is True
    with pytest.raises(SafetyViolation, match="Base speed"):
        # Each inside its pair, together past max_base_speed_m_s.
        robot.move_base(0.5, 0.3, 0.0)
    with pytest.raises(SafetyViolation, match="not a finite number"):
        robot.move_base(math.nan, 0.0, 0.0)
    assert robot.recorder.sent == []
    robot.move_base(0.1, 0.0, 0.0)
    assert len(robot.recorder.sent) == 1


def test_navigate_to_walks_straight_toward_the_point_for_the_time_it_takes(walker: TinyWalker) -> None:
    speed = TinyWalker.NAVIGATE_SPEED_SHARE * TINY_WALK["vx"][1]
    started = time.monotonic()
    assert walker.navigate_to(0.15, 0.0, theta=2.0) is True
    took = time.monotonic() - started
    assert 0.15 / speed - 0.02 <= took < 0.15 / speed + 0.3
    sent = walker.recorder.sent
    walks = [s.args for s in sent[:-1]]
    assert walks and all(args == (pytest.approx(speed), 0.0, 0.0, QuickWalker.WALK_TICK_S) for args in walks)
    # A tick every half WALK_TICK_S: about ten in 0.5 s.
    assert 8 <= len(walks) <= 12
    assert sent[-1].args == (0.0, 0.0, 0.0, QuickWalker.WALK_TICK_S) and sent[-1].moves is False


def test_navigate_to_goes_diagonally_at_the_same_speed_without_turning(walker: TinyWalker) -> None:
    speed = TinyWalker.NAVIGATE_SPEED_SHARE * TINY_WALK["vx"][1]
    assert walker.navigate_to(0.05, -0.05) is True
    vx, vy, vyaw, _ = _walks(walker)[0]
    assert math.hypot(vx, vy) == pytest.approx(speed)
    assert vx == pytest.approx(-vy) and vx > 0 and vyaw == 0.0


def test_navigate_to_checks_the_distance(walker: TinyWalker) -> None:
    lower, upper = TINY_WALK["navigate_m"]
    with pytest.raises(SafetyViolation, match="navigate_to: navigate_m .* is outside"):
        walker.navigate_to(lower - STEP, 0.0)
    with pytest.raises(SafetyViolation, match="navigate_to: navigate_m .* is outside"):
        walker.navigate_to(upper * 0.8, upper * 0.8)
    assert walker.recorder.sent == []


def test_navigate_to_refuses_a_point_whose_side_speed_is_past_the_vy_pair() -> None:
    caps = {**TinyWalker.CAPABILITIES, "walk": {**TINY_WALK, "vy": [-0.1, 0.1]}}
    robot = type("Narrow", (QuickWalker,), {"CAPABILITIES": caps})()
    assert robot.connect() is True
    with pytest.raises(SafetyViolation, match="navigate_to: vy "):
        robot.navigate_to(0.0, 1.0)
    assert robot.recorder.sent == []


def test_a_stop_ends_a_walk_to_a_point_at_once(walker: TinyWalker) -> None:
    thread, out = _run(lambda: walker.navigate_to(2.5, 0.0))
    time.sleep(0.25)
    assert thread.is_alive()
    walker.emergency_stop()
    thread.join(0.2)
    assert not thread.is_alive() and out == {"result": False}
    mark = walker.recorder.mark()
    time.sleep(0.2)
    walker.recorder.assert_still_since(mark)
    assert walker.recorder.sent[-1].args[:3] == (0.0, 0.0, 0.0)


def test_one_move_at_a_time(walker: TinyWalker) -> None:
    thread, _ = _run(lambda: walker.navigate_to(2.5, 0.0))
    time.sleep(0.1)
    with pytest.raises(RuntimeError, match="one move at a time"):
        walker.navigate_to(0.5, 0.0)
    with pytest.raises(RuntimeError, match="one move at a time"):
        walker.gesture("wave")
    with pytest.raises(RuntimeError, match="one move at a time"):
        walker.move_base(0.1, 0.0, 0.0)
    walker.emergency_stop()
    thread.join(1.0)


def test_stop_base_stops_walking_and_is_not_a_latch(walker: TinyWalker) -> None:
    walker.move_base(0.2, 0.0, 0.0)
    walker.stop_base()
    assert walker.recorder.sent[-1].args[:3] == (0.0, 0.0, 0.0)
    walker.move_base(0.2, 0.0, 0.0)
    assert len(_walks(walker)) == 3
    walker._stop_and_latch()
    mark = walker.recorder.mark()
    walker.stop_base()
    assert [s.args[:3] for s in walker.recorder.since(mark)] == [(0.0, 0.0, 0.0)]


class RacedWalker(QuickWalker):
    """Fires ``stop`` inside ``move_base``: while the state is read (``"checks"``) or just before the walk is sent
    (``"send"``)."""

    def __init__(self, stop: str, where: str) -> None:
        super().__init__()
        self.stop, self.where, self.armed = stop, where, False

    def _fire(self) -> None:
        if self.armed:
            self.armed = False
            getattr(self, self.stop)()

    def _walking_allowed(self) -> bool:
        if self.where == "checks":
            self._fire()
        return super()._walking_allowed()

    def _do_walk(self, vx: float, vy: float, vyaw: float, duration: float) -> None:
        if self.where == "send":
            self._fire()
        super()._do_walk(vx, vy, vyaw, duration)


@pytest.mark.parametrize("stop", ["emergency_stop", "_stop_and_latch"])
@pytest.mark.parametrize("where", ["checks", "send"])
def test_a_stop_that_lands_during_move_base_has_the_last_word(stop: str, where: str) -> None:
    robot = RacedWalker(stop, where)
    assert robot.connect() is True
    mark = robot.recorder.mark()
    robot.armed = True
    robot.move_base(0.4, 0.0, 0.0)
    walks = _walks(robot, mark)
    assert walks and walks[-1][:3] == (0.0, 0.0, 0.0), walks
    if where == "checks":
        assert all(w[:3] == (0.0, 0.0, 0.0) for w in walks), walks
    robot.armed = False
    mark = robot.recorder.mark()
    robot.move_base(0.4, 0.0, 0.0)
    if stop == "_stop_and_latch":
        robot.recorder.assert_still_since(mark)
    else:
        assert _walks(robot, mark) == [(0.4, 0.0, 0.0, QuickWalker.WALK_TICK_S)]
    robot.disconnect()


def test_a_known_gesture_plays_and_blocks_until_done(walker: TinyWalker) -> None:
    walker.gesture_s = 0.2
    started = time.monotonic()
    assert walker.gesture("clap") is True
    assert time.monotonic() - started >= 0.2
    assert [(s.what, s.args) for s in walker.recorder.sent] == [("gesture", ("clap",))]


@pytest.mark.parametrize("name", ["dance", "", "WAVE", None, 3])
def test_an_unknown_gesture_raises_and_sends_nothing(walker: TinyWalker, name: Any) -> None:
    with pytest.raises(ValueError, match=re.escape(f"Supported by this robot: {TINY_GESTURES}")):
        walker.gesture(name)
    assert walker.recorder.sent == []


def test_a_robot_that_declares_no_gestures_plays_none() -> None:
    caps = {**TinyWalker.CAPABILITIES, "extras": {}}
    robot = type("Quiet", (TinyWalker,), {"CAPABILITIES": caps})()
    assert robot.connect() is True
    with pytest.raises(ValueError, match="Supported by this robot: \\[\\]"):
        robot.gesture("wave")


def test_a_stop_ends_a_gesture_with_false(walker: TinyWalker) -> None:
    walker.gesture_s = 5.0
    thread, out = _run(lambda: walker.gesture("wave"))
    time.sleep(0.1)
    walker.emergency_stop()
    thread.join(0.2)
    assert not thread.is_alive() and out == {"result": False}


def test_a_stop_never_waits_on_the_robot() -> None:
    class Hanging(TinyWalker):
        def _do_stop(self) -> None:
            threading.Thread(target=threading.Event().wait, daemon=True).start()

    robot = Hanging(gesture_s=5.0)
    assert robot.connect() is True
    thread, out = _run(lambda: robot.gesture("wave"))
    time.sleep(0.05)
    started = time.monotonic()
    robot.emergency_stop()
    assert time.monotonic() - started < 0.05
    thread.join(0.2)
    assert out == {"result": False}


def test_a_stop_sends_only_a_stop_and_nothing_limp(walker: TinyWalker) -> None:
    walker.move_base(0.2, 0.0, 0.0)
    mark = walker.recorder.mark()
    walker.emergency_stop()
    walker._stop_and_latch()
    walker.disconnect()
    after = walker.recorder.since(mark)
    assert after and all(s.args[:3] == (0.0, 0.0, 0.0) and not s.moves for s in after)
    assert not [s for s in walker.recorder.sent if limp(s.channel, s.what, s.args, s.kwargs)]


def test_stops_are_safe_before_connect_and_after_disconnect() -> None:
    robot = TinyWalker()
    robot.emergency_stop()
    assert robot.connect() is True
    robot.emergency_stop()
    robot.emergency_stop()
    robot.disconnect()
    robot.emergency_stop()


def test_the_latch_refuses_all_motion_and_connect(walker: TinyWalker, caplog: pytest.LogCaptureFixture) -> None:
    walker._stop_and_latch()
    mark = walker.recorder.mark()
    with caplog.at_level(logging.WARNING):
        assert walker.move_base(0.1, 0.0, 0.0) is None
    assert "stopped by the user" in caplog.text
    assert walker.navigate_to(0.5, 0.0) is False
    assert walker.gesture("wave") is False
    walker.recorder.assert_still_since(mark)
    walker.disconnect()
    assert walker.connect() is False


def test_a_latch_during_a_walk_to_a_point_ends_it(walker: TinyWalker) -> None:
    thread, out = _run(lambda: walker.navigate_to(2.5, 0.0))
    time.sleep(0.1)
    walker._stop_and_latch()
    thread.join(0.3)
    assert out == {"result": False}


def test_each_arm_view_reads_its_joints_and_has_no_move(walker: TinyWalker) -> None:
    for side, joints in (("left", [0.1, 0.2]), ("right", [-0.1, 0.3])):
        view = getattr(walker, f"get_{side}_arm")()
        assert isinstance(view, HumanoidArmReader) and view.side == side
        assert view.get_joint_positions() == joints and len(joints) == len(TINY_ARM["joint_limits_lo"])
        for move in ("move_joints", "move_to_pose", "move_to_home", "gripper_open", "gripper_close"):
            assert not hasattr(view, move), move
    assert walker.recorder.sent == []
    assert walker.get_joint_positions() == [0.1, 0.2, -0.1, 0.3]


def test_an_arm_view_behind_check_calls_still_reads(walker: TinyWalker) -> None:
    check_calls(walker)
    assert walker.get_left_arm().get_joint_positions() == [0.1, 0.2]


def test_an_arm_view_crosses_the_process_line_as_its_joints(walker: TinyWalker) -> None:
    payload = encode_response(Response(id=1, ok=True, result=walker.get_right_arm()))
    assert decode_response(payload).result == {"side": "right", "joint_positions": [-0.1, 0.3]}


def test_an_isolated_app_gets_each_arm_as_the_dict_its_docstring_names(walker: TinyWalker) -> None:
    proxy = object.__new__(build_proxy_class(TinyWalker))

    def rpc(method: str, *args: Any, **kwargs: Any) -> Any:
        result = getattr(walker, method)(*args, **kwargs)
        return decode_response(encode_response(Response(id=1, ok=True, result=result))).result

    proxy._rpc = rpc
    for side, joints in (("left", [0.1, 0.2]), ("right", [-0.1, 0.3])):
        call = getattr(proxy, f"get_{side}_arm")
        arm = call()
        assert arm == {"side": side, "joint_positions": joints}
        assert not hasattr(arm, "get_joint_positions")
        doc = " ".join(call.__doc__.split())
        assert f'{{"side": "{side}", "joint_positions": [...]}}' in doc and "isolate: true" in doc


def test_the_state_names_its_keys(walker: TinyWalker) -> None:
    state = walker.get_state()
    assert tuple(state) == HUMANOID_STATE_KEYS and state["walking_allowed"] is True
    walker.allowed = False
    assert walker.get_state()["walking_allowed"] is False

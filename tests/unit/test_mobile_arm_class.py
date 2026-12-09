"""The mobile arm class, one arm on a base that drives, on a tiny driver that drives nothing."""

from __future__ import annotations

import math
import threading
import time
from typing import Any

import pytest

from monorobot.hal.base import (
    MOBILE_BASE_CALLS,
    LocomotionMixin,
    ManipulatorMixin,
    MobileArmRobot,
    RobotBase,
)
from monorobot.hal.limits import LimitsError
from monorobot.hal.safety import SafetyViolation
from tests.robots.fake_mobile_arm import TINY_SPEED_M_S, TinyMobileArm, turns_off
from tests.robots.record import Recorder
from tests.waiting import until

pytestmark = pytest.mark.unit


def _connected(cls: type[TinyMobileArm] = TinyMobileArm, **kwargs: Any) -> TinyMobileArm:
    robot = cls(**kwargs)
    assert robot.connect() is True
    return robot


def _base(robot: TinyMobileArm) -> list[tuple]:
    return [s.args for s in robot.recorder.sent if s.channel == "base"]


def _in_thread(call: Any) -> tuple[threading.Thread, dict[str, Any]]:
    out: dict[str, Any] = {}
    thread = threading.Thread(target=lambda: out.setdefault("result", call()), daemon=True)
    thread.start()
    return thread, out


class QuickTurner(TinyMobileArm):
    """Turns fast, so a walk to a point off to the side takes well under a second."""

    CAPABILITIES = {**TinyMobileArm.CAPABILITIES, "max_vyaw_rad_s": 3.0}


def test_the_class_is_a_robot_a_base_and_an_arm() -> None:
    assert issubclass(MobileArmRobot, RobotBase)
    assert issubclass(MobileArmRobot, LocomotionMixin)
    assert issubclass(MobileArmRobot, ManipulatorMixin)
    assert MobileArmRobot.BASE_TICK_S == 0.5
    for name in MOBILE_BASE_CALLS:
        assert callable(getattr(MobileArmRobot, name, None)), name


def test_a_driver_must_give_the_three_hooks() -> None:
    class Half(MobileArmRobot):
        pass

    with pytest.raises(TypeError, match="_do_freeze_arm"):
        Half()  # type: ignore[abstract]


def test_move_base_returns_at_once_and_the_tick_stops_the_wheels() -> None:
    robot = _connected()
    began = time.monotonic()
    assert robot.move_base(0.1, 0.0, 0.0) is None
    assert time.monotonic() - began < 0.1
    assert robot.speed == (0.1, 0.0, 0.0)
    time.sleep(0.3)
    assert robot.speed == (0.1, 0.0, 0.0)
    stopped = robot.recorder.wait_for(lambda s: s.channel == "base" and s.args == (0.0, 0.0, 0.0), timeout=1.0)
    assert 0.45 <= stopped.at - began <= 0.8
    assert robot.speed == (0.0, 0.0, 0.0)
    robot.disconnect()


def test_each_call_renews_the_tick() -> None:
    robot = _connected()
    for _ in range(5):
        robot.move_base(0.1, 0.0, 0.2)
        time.sleep(0.2)
    assert _base(robot) == [(0.1, 0.0, 0.2)] * 5
    until(lambda: _base(robot)[-1] == (0.0, 0.0, 0.0), "the base to stop once the tick runs out")
    robot.disconnect()


def test_the_tick_ends_with_the_driver() -> None:
    robot = _connected()
    robot.move_base(0.1, 0.0, 0.0)
    ticker = robot._ticker
    assert ticker is not None and ticker.is_alive()
    robot.disconnect()
    assert not ticker.is_alive()


@pytest.mark.parametrize(("args", "words"), [
    ((TINY_SPEED_M_S + 0.01, 0.0, 0.0), "speed 0.210 m/s is above 0.200"),
    # Each alone is inside, together they are not.
    ((0.15, 0.15, 0.0), "speed 0.212 m/s is above 0.200"),
    ((0.0, 0.0, -1.01), "vyaw -1.010 rad/s is outside"),
    ((math.nan, 0.0, 0.0), "not a finite number"),
    ((0.0, math.inf, 0.0), "not a finite number"),
])
def test_move_base_past_its_caps_is_refused_and_sends_nothing(args: tuple, words: str) -> None:
    robot = _connected()
    with pytest.raises(SafetyViolation, match=words):
        robot.move_base(*args)
    assert _base(robot) == []
    assert robot._ticker is None


def test_a_robot_with_no_caps_drives_nothing() -> None:
    class NoCaps(TinyMobileArm):
        CAPABILITIES = {k: v for k, v in TinyMobileArm.CAPABILITIES.items() if k != "max_vyaw_rad_s"}

    robot = _connected(NoCaps)
    with pytest.raises(LimitsError, match="max_vyaw_rad_s"):
        robot.move_base(0.1, 0.0, 0.0)
    with pytest.raises(LimitsError, match="max_vyaw_rad_s"):
        robot.navigate_to(0.1, 0.0)
    assert _base(robot) == []


def test_a_stop_stops_the_wheels_first_then_freezes_the_arm() -> None:
    robot = _connected(move_s=5.0)
    robot.move_base(0.1, 0.0, 0.0)
    thread, out = _in_thread(lambda: robot.move_joints([0.5, 0.5]))
    robot.recorder.wait_for(lambda s: s.what == "move_joints")
    mark = robot.recorder.mark()
    robot.emergency_stop()
    thread.join(1.0)
    assert not thread.is_alive() and out == {"result": False}
    after = [(s.channel, s.what, s.args) for s in robot.recorder.since(mark)]
    assert after[:2] == [("base", "speed", (0.0, 0.0, 0.0)), ("arm", "freeze", (0.0, 0.0))]
    assert not [s for s in robot.recorder.sent if turns_off(s.channel, s.what, s.args, s.kwargs)]
    robot.disconnect()


def test_the_arm_freezes_even_when_the_wheel_stop_raises() -> None:
    class StuckWheels(TinyMobileArm):
        def _do_stop_base(self) -> None:
            raise RuntimeError("the bus did not answer")

    robot = _connected(StuckWheels)
    with pytest.raises(RuntimeError, match="did not answer"):
        robot.emergency_stop()
    assert [s.what for s in robot.recorder.sent] == ["freeze"]


def test_stops_are_safe_before_connect_and_after_disconnect() -> None:
    robot = TinyMobileArm()
    robot.emergency_stop()
    assert robot.connect() is True
    robot.emergency_stop()
    robot.emergency_stop()
    robot.disconnect()
    robot.emergency_stop()


def test_navigate_to_turns_then_drives_then_stops() -> None:
    robot = _connected(QuickTurner)
    assert robot.navigate_to(0.05, 0.05) is True
    speeds = _base(robot)
    turning = [s for s in speeds if s[2]]
    driving = [s for s in speeds if s[0]]
    assert turning and all(s == (0.0, 0.0, pytest.approx(1.8)) for s in turning)
    assert driving and all(s == (pytest.approx(0.12), 0.0, 0.0) for s in driving)
    assert speeds.index(driving[0]) > speeds.index(turning[-1])
    assert speeds[-1] == (0.0, 0.0, 0.0)


def test_a_point_to_the_right_turns_right() -> None:
    robot = _connected(QuickTurner)
    assert robot.navigate_to(0.0, -0.01) is True
    assert [s for s in _base(robot) if s[2]][0][2] < 0


def test_navigate_to_too_far_is_refused() -> None:
    robot = _connected()
    with pytest.raises(SafetyViolation, match="farther than 3.000 m"):
        robot.navigate_to(3.0, 0.5)
    with pytest.raises(SafetyViolation, match="not a finite number"):
        robot.navigate_to(0.1, 0.0, math.nan)
    assert _base(robot) == []


def test_a_stop_cuts_navigate_to_short() -> None:
    robot = _connected()
    thread, out = _in_thread(lambda: robot.navigate_to(2.0, 0.0))
    robot.recorder.wait_for(lambda s: s.channel == "base" and s.args[0] > 0)
    robot.emergency_stop()
    thread.join(1.0)
    assert not thread.is_alive() and out == {"result": False}
    mark = robot.recorder.mark()
    time.sleep(0.3)
    robot.recorder.assert_still_since(mark)
    assert robot.speed == (0.0, 0.0, 0.0)
    robot.disconnect()


def test_move_base_is_refused_while_navigate_to_runs() -> None:
    robot = _connected()
    thread, _ = _in_thread(lambda: robot.navigate_to(2.0, 0.0))
    robot.recorder.wait_for(lambda s: s.channel == "base" and s.args[0] > 0)
    with pytest.raises(RuntimeError, match="driving to a point"):
        robot.move_base(0.1, 0.0, 0.0)
    with pytest.raises(RuntimeError, match="already driving"):
        robot.navigate_to(0.1, 0.0)
    robot.emergency_stop()
    thread.join(1.0)
    robot.disconnect()


def test_stop_base_is_not_a_latch() -> None:
    robot = _connected()
    robot.move_base(0.1, 0.0, 0.0)
    robot.stop_base()
    assert robot.speed == (0.0, 0.0, 0.0)
    robot.move_base(0.05, 0.0, 0.0)
    assert robot.speed == (0.05, 0.0, 0.0)
    robot.disconnect()


def test_a_stop_is_not_a_latch_either() -> None:
    robot = _connected()
    robot.emergency_stop()
    robot.move_base(0.05, 0.0, 0.0)
    assert robot.speed == (0.05, 0.0, 0.0)
    assert robot.move_joints([0.1, 0.1]) is True
    robot.disconnect()


def test_the_latch_sends_no_more_motion_and_refuses_connect() -> None:
    robot = _connected(recorder=Recorder(lambda *_: False))
    robot._stop_and_latch()
    mark = robot.recorder.mark()
    assert robot.move_base(0.1, 0.0, 0.0) is None
    assert robot.navigate_to(0.5, 0.0) is False
    assert robot.move_joints([0.1, 0.1]) is False
    assert robot.gripper_open() is False
    robot.recorder.assert_still_since(mark)
    robot.disconnect()
    assert robot.connect() is False


def test_a_stop_that_races_move_base_gets_the_last_word() -> None:
    class Racing(TinyMobileArm):
        def _do_move_base(self, vx: float, vy: float, vyaw: float) -> None:
            super()._do_move_base(vx, vy, vyaw)
            # A stop lands while the speed is on its way.
            with self._stop_cond:
                self._stops += 1

    robot = _connected(Racing)
    robot.move_base(0.1, 0.0, 0.0)
    assert _base(robot) == [(0.1, 0.0, 0.0), (0.0, 0.0, 0.0)]
    assert robot._base_deadline is None


def test_a_speed_whose_send_raised_is_still_stopped_by_the_tick() -> None:
    class Flaky(TinyMobileArm):
        def _do_move_base(self, vx: float, vy: float, vyaw: float) -> None:
            super()._do_move_base(vx, vy, vyaw)
            raise RuntimeError("no answer from the wheels")

    robot = _connected(Flaky)
    with pytest.raises(RuntimeError, match="no answer"):
        robot.move_base(0.1, 0.0, 0.0)
    robot.recorder.wait_for(lambda s: s.channel == "base" and s.args == (0.0, 0.0, 0.0), timeout=1.0)
    robot.disconnect()


def test_one_arm_move_at_a_time() -> None:
    robot = _connected(move_s=5.0)
    thread, _ = _in_thread(lambda: robot.move_joints([0.5, 0.5]))
    robot.recorder.wait_for(lambda s: s.what == "move_joints")
    with pytest.raises(RuntimeError, match="arm is already moving"):
        robot.move_joints([0.1, 0.1])
    robot.move_base(0.05, 0.0, 0.0)
    robot.emergency_stop()
    thread.join(1.0)
    robot.disconnect()


def test_a_wheel_stop_that_failed_is_tried_again_by_the_tick() -> None:
    class LostStop(TinyMobileArm):
        failed = 0

        def _do_stop_base(self) -> None:
            if self.speed != (0.0, 0.0, 0.0) and not self.failed:
                self.failed += 1
                raise RuntimeError("the bus did not answer")
            super()._do_stop_base()

    robot = _connected(LostStop)
    robot.move_base(0.1, 0.0, 0.0)
    until(lambda: robot.speed == (0.0, 0.0, 0.0), "the tick's retried stop to go through")
    assert robot.failed == 1
    assert robot.speed == (0.0, 0.0, 0.0)
    assert robot._base_deadline is None
    robot.disconnect()


def test_disconnect_stops_the_wheels_whatever_the_driver_does() -> None:
    class Forgetful(TinyMobileArm):
        def _do_disconnect(self) -> None:
            self._up = False

    robot = _connected(Forgetful)
    robot.move_base(0.1, 0.0, 0.0)
    robot.disconnect()
    assert robot.speed == (0.0, 0.0, 0.0)
    assert _base(robot)[-1] == (0.0, 0.0, 0.0)


def test_disconnect_goes_on_when_the_wheel_stop_raises() -> None:
    class StuckWheels(TinyMobileArm):
        def _do_stop_base(self) -> None:
            raise RuntimeError("the bus did not answer")

        def _do_disconnect(self) -> None:
            self._up = False

    robot = _connected(StuckWheels)
    robot.disconnect()
    assert robot.is_connected() is False


def test_the_longest_navigate_to_fits_inside_one_call() -> None:
    robot = _connected()
    speed, turn = TINY_SPEED_M_S, TinyMobileArm.CAPABILITIES["max_vyaw_rad_s"]
    share = robot.NAVIGATE_SPEED_SHARE
    # A point right behind it: a half turn, then the longest drive.
    longest = math.pi / (share * turn) + robot.NAVIGATE_MAX_M / (share * speed)
    assert longest <= robot.NAVIGATE_MAX_S < robot.RPC_TIMEOUT_S
    robot.disconnect()


def test_navigate_to_that_takes_too_long_is_refused() -> None:
    class Slow(TinyMobileArm):
        CAPABILITIES = {**TinyMobileArm.CAPABILITIES, "max_base_speed_m_s": 0.05}

    def drive() -> Any:
        try:
            # 2.5 m at 0.03 m/s takes 83 s.
            return robot.navigate_to(2.5, 0.0)
        except SafetyViolation as refused:
            return refused

    robot = _connected(Slow)
    thread, out = _in_thread(drive)
    thread.join(1.0)
    if thread.is_alive():
        robot.emergency_stop()
        thread.join(2.0)
    assert isinstance(out.get("result"), SafetyViolation), f"a drive of 83 s was started: {out!r}"
    assert "longer than 40.0 s" in str(out["result"])
    assert _base(robot) == []
    robot.disconnect()

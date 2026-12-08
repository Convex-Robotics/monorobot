"""The mobile bimanual class, a base with two arms, on a tiny driver that drives nothing."""

from __future__ import annotations

import math
import threading
import time
from typing import Any

import pytest

from monorobot.hal.base import (
    MOBILE_BASE_CALLS,
    MOBILE_PAIR_SIDES,
    BimanualArmRobot,
    LocomotionMixin,
    ManipulatorMixin,
    MobileArmRobot,
    MobileBimanualRobot,
    RobotBase,
)
from monorobot.hal.limits import LimitsError
from monorobot.hal.safety import SafetyViolation, check_calls
from tests.robots.fake_mobile_pair import POSE_WORDS, TINY_SPEED_M_S, TinyMobilePair, turns_off
from tests.robots.record import Recorder

pytestmark = pytest.mark.unit

BORROWED = ("move_base", "navigate_to", "stop_base", "_stop_and_latch", "_stopped_since", "_wait", "_drive",
            "_drive_for", "_set_deadline", "_start_ticker", "_end_ticker", "_tick", "_caps_of_base", "_within_caps")


def _connected(cls: type[TinyMobilePair] = TinyMobilePair, **kwargs: Any) -> TinyMobilePair:
    robot = cls(**kwargs)
    assert robot.connect() is True
    return robot


def _base(robot: TinyMobilePair) -> list[tuple]:
    return [s.args for s in robot.recorder.sent if s.channel == "base"]


def _in_thread(call: Any) -> tuple[threading.Thread, dict[str, Any]]:
    out: dict[str, Any] = {}

    def run() -> None:
        try:
            out["result"] = call()
        except BaseException as exc:  # noqa: BLE001 - handed back to the test
            out["error"] = exc

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, out


def test_the_class_is_a_robot_a_base_and_arms_but_neither_other_class() -> None:
    assert issubclass(MobileBimanualRobot, RobotBase)
    assert issubclass(MobileBimanualRobot, LocomotionMixin)
    assert issubclass(MobileBimanualRobot, ManipulatorMixin)
    assert not issubclass(MobileBimanualRobot, MobileArmRobot)
    assert not issubclass(MobileBimanualRobot, BimanualArmRobot)
    assert MobileBimanualRobot.BASE_TICK_S == MobileArmRobot.BASE_TICK_S == 0.5
    assert MOBILE_PAIR_SIDES == ("left", "right")
    for name in (*MOBILE_BASE_CALLS, "get_left_arm", "get_right_arm"):
        assert callable(getattr(MobileBimanualRobot, name, None)), name


def test_the_base_calls_and_the_tick_are_the_mobile_arm_classes_own() -> None:
    for name in BORROWED:
        assert vars(MobileBimanualRobot)[name] is vars(MobileArmRobot)[name], name
        # A borrowed function that called super() would fail on this class: none may.
        assert "__class__" not in vars(MobileArmRobot)[name].__code__.co_freevars, name
    for name in ("BASE_TICK_S", "NAVIGATE_SPEED_SHARE", "NAVIGATE_MAX_M", "NAVIGATE_MAX_S", "RPC_TIMEOUT_S",
                 "BASE_TICK_RETRY_S"):
        assert getattr(MobileBimanualRobot, name) == getattr(MobileArmRobot, name), name


class _BareArm(MobileArmRobot):
    def _do_connect(self) -> bool: return True
    def _do_disconnect(self) -> None: pass
    def is_connected(self) -> bool: return False
    def get_joint_positions(self) -> list[float]: return []
    def get_telemetry(self) -> Any: return None
    def move_to_pose(self, position: Any, orientation: Any = None, speed: float = 0.1) -> bool: return False
    def move_joints(self, joints: list[float], speed: float = 0.5) -> bool: return False
    def move_to_home(self) -> bool: return False
    def get_end_effector_pose(self) -> Any: return None
    def gripper_open(self, width: float | None = None) -> bool: return False
    def gripper_close(self, force: float = 10.0) -> bool: return False
    def gripper_get_width(self) -> float: return 0.0
    def _do_move_base(self, vx: float, vy: float, vyaw: float) -> None: pass
    def _do_stop_base(self) -> None: pass
    def _do_freeze_arm(self) -> None: pass


def test_the_class_keeps_every_attribute_the_borrowed_calls_read() -> None:
    # _arm_lock is one arm's move lock; the pair keeps one per arm instead.
    arm_state = set(vars(_BareArm())) - {"_arm_lock"}
    pair_state = set(vars(TinyMobilePair()))
    assert arm_state <= pair_state, f"missing: {sorted(arm_state - pair_state)}"


def test_a_driver_must_give_the_hooks_and_the_two_views() -> None:
    class Half(MobileBimanualRobot):
        pass

    with pytest.raises(TypeError) as refused:
        Half()  # type: ignore[abstract]
    for name in ("_do_freeze_arms", "_do_stop_base", "_do_move_base", "get_left_arm", "get_right_arm"):
        assert name in str(refused.value), name


def test_move_base_returns_at_once_and_the_tick_stops_the_wheels() -> None:
    robot = _connected()
    began = time.monotonic()
    assert robot.move_base(0.1, 0.0, 0.0) is None
    assert time.monotonic() - began < 0.1
    assert robot.speed == (0.1, 0.0, 0.0)
    stopped = robot.recorder.wait_for(lambda s: s.channel == "base" and s.args == (0.0, 0.0, 0.0), timeout=1.0)
    assert 0.45 <= stopped.at - began <= 0.8
    robot.disconnect()


def test_the_tick_ends_with_the_driver() -> None:
    robot = _connected()
    robot.move_base(0.1, 0.0, 0.0)
    ticker = robot._ticker
    assert ticker is not None and ticker.is_alive()
    robot.disconnect()
    assert not ticker.is_alive()
    assert robot.speed == (0.0, 0.0, 0.0)


@pytest.mark.parametrize(("args", "words"), [
    ((TINY_SPEED_M_S + 0.01, 0.0, 0.0), "speed 0.210 m/s is above 0.200"),
    ((0.15, 0.15, 0.0), "speed 0.212 m/s is above 0.200"),
    ((0.0, 0.0, -1.01), "vyaw -1.010 rad/s is outside"),
    ((math.nan, 0.0, 0.0), "not a finite number"),
])
def test_move_base_past_its_caps_is_refused_and_sends_nothing(args: tuple, words: str) -> None:
    robot = _connected()
    with pytest.raises(SafetyViolation, match=words):
        robot.move_base(*args)
    assert _base(robot) == []
    robot.disconnect()


def test_a_robot_with_no_caps_drives_nothing() -> None:
    class NoCaps(TinyMobilePair):
        CAPABILITIES = {k: v for k, v in TinyMobilePair.CAPABILITIES.items() if k != "max_base_speed_m_s"}

    robot = _connected(NoCaps)
    with pytest.raises(LimitsError, match="max_base_speed_m_s"):
        robot.move_base(0.1, 0.0, 0.0)
    with pytest.raises(LimitsError, match="max_base_speed_m_s"):
        robot.navigate_to(0.1, 0.0)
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
    robot.disconnect()


def test_a_stop_stops_the_wheels_then_freezes_both_arms_and_ends_their_move() -> None:
    robot = _connected(move_s=5.0)
    robot.move_base(0.1, 0.0, 0.0)
    thread, out = _in_thread(lambda: robot.move_joints([0.5, 0.5, -0.5, 1.5]))
    robot.recorder.wait_for(lambda s: s.channel == "right" and s.what == "move_joints")
    mark = robot.recorder.mark()
    robot.emergency_stop()
    thread.join(1.0)
    assert not thread.is_alive() and out == {"result": False}
    after = [(s.channel, s.what) for s in robot.recorder.since(mark)]
    assert after[:3] == [("base", "speed"), ("left", "freeze"), ("right", "freeze")]
    assert robot.recorder.since(mark)[0].args == (0.0, 0.0, 0.0)
    assert robot.get_joint_positions() == [0.0] * 4
    assert not [s for s in robot.recorder.sent if turns_off(s.channel, s.what, s.args, s.kwargs)]
    robot.disconnect()


def test_a_stop_ends_a_move_of_one_arm_through_its_view() -> None:
    robot = _connected(move_s=5.0)
    thread, out = _in_thread(lambda: robot.get_left_arm().move_joints([0.5, 0.5]))
    robot.recorder.wait_for(lambda s: s.channel == "left" and s.what == "move_joints")
    robot.emergency_stop()
    thread.join(1.0)
    assert out == {"result": False}
    robot.disconnect()


def test_the_arms_freeze_even_when_the_wheel_stop_raises() -> None:
    class StuckWheels(TinyMobilePair):
        def _do_stop_base(self) -> None:
            raise RuntimeError("the bus did not answer")

    robot = _connected(StuckWheels)
    with pytest.raises(RuntimeError, match="did not answer"):
        robot.emergency_stop()
    assert [(s.channel, s.what) for s in robot.recorder.sent] == [("left", "freeze"), ("right", "freeze")]


def test_stops_are_safe_before_connect_and_after_disconnect() -> None:
    robot = TinyMobilePair()
    robot.emergency_stop()
    assert robot.connect() is True
    robot.emergency_stop()
    robot.emergency_stop()
    robot.disconnect()
    robot.emergency_stop()


def test_a_stop_is_not_a_latch() -> None:
    robot = _connected()
    robot.emergency_stop()
    robot.move_base(0.05, 0.0, 0.0)
    assert robot.speed == (0.05, 0.0, 0.0)
    assert robot.move_joints([0.1, 0.1, 0.1, 0.1]) is True
    robot.disconnect()


def test_the_latch_sends_no_more_motion_and_refuses_connect() -> None:
    robot = _connected(recorder=Recorder(lambda *_: False))
    robot._stop_and_latch()
    mark = robot.recorder.mark()
    assert robot.move_base(0.1, 0.0, 0.0) is None
    assert robot.navigate_to(0.5, 0.0) is False
    assert robot.move_joints([0.1, 0.1, 0.1, 0.1]) is False
    assert robot.get_left_arm().move_joints([0.1, 0.1]) is False
    assert robot.get_right_arm().gripper_close() is False
    assert robot.gripper_open() is False
    robot.recorder.assert_still_since(mark)
    assert robot.recorder.since(mark) == []
    robot.disconnect()
    assert robot.connect() is False


def test_one_move_at_a_time_on_each_arm_and_both_arms_may_move_apart() -> None:
    robot = _connected(move_s=5.0)
    left, out = _in_thread(lambda: robot.get_left_arm().move_joints([0.5, 0.5]))
    robot.recorder.wait_for(lambda s: s.channel == "left" and s.what == "move_joints")
    with pytest.raises(RuntimeError, match="left arm is already moving: one move at a time on each arm"):
        robot.get_left_arm().move_joints([0.1, 0.1])
    with pytest.raises(RuntimeError, match="left arm is already moving"):
        robot.move_joints([0.1, 0.1, 0.1, 0.1])
    right, _ = _in_thread(lambda: robot.get_right_arm().move_joints([0.2, 0.2]))
    robot.recorder.wait_for(lambda s: s.channel == "right" and s.what == "move_joints")
    robot.move_base(0.05, 0.0, 0.0)
    robot.emergency_stop()
    left.join(1.0)
    right.join(1.0)
    assert out == {"result": False}
    robot.disconnect()


def test_a_refused_move_of_both_arms_leaves_neither_arm_locked() -> None:
    robot = _connected(move_s=5.0)
    right, _ = _in_thread(lambda: robot.get_right_arm().move_joints([0.2, 0.2]))
    robot.recorder.wait_for(lambda s: s.channel == "right" and s.what == "move_joints")
    with pytest.raises(RuntimeError, match="right arm is already moving"):
        robot.move_joints([0.1, 0.1, 0.1, 0.1])
    assert not robot._arm_locks["left"].locked()
    robot.emergency_stop()
    right.join(1.0)
    robot.disconnect()


def test_an_arm_move_names_only_the_robots_arms() -> None:
    robot = _connected()
    for sides in ((), ("middle",), ("left", "middle")):
        with pytest.raises(ValueError, match="names no arm"):
            robot._arm_move("move_joints", lambda stops: True, sides)
    robot.disconnect()


def test_each_view_is_checked_against_its_own_arm() -> None:
    robot = check_calls(_connected())
    with pytest.raises(SafetyViolation, match="Joint 1 "):
        robot.get_left_arm().move_joints([0.0, 2.5])
    with pytest.raises(SafetyViolation, match="Joint 3 "):
        robot.move_joints([0.0, 0.0, 0.0, -0.6])
    assert robot.get_right_arm().move_joints([0.5, 1.5]) is True
    assert robot.get_joint_positions() == [0.0, 0.0, 0.5, 1.5]
    robot.disconnect()


def test_a_pose_is_one_arms() -> None:
    robot = _connected()
    with pytest.raises(ValueError, match="move_to_pose moves one arm"):
        robot.move_to_pose((0.1, 0.0, 0.1))
    assert POSE_WORDS.startswith("move_to_pose moves one arm")
    assert robot.get_left_arm().move_to_pose((0.1, 0.0, 0.1)) is True
    robot.disconnect()


def test_disconnect_stops_the_wheels_whatever_the_driver_does() -> None:
    class Forgetful(TinyMobilePair):
        def _do_disconnect(self) -> None:
            self._up = False

    robot = _connected(Forgetful)
    robot.move_base(0.1, 0.0, 0.0)
    robot.disconnect()
    assert robot.speed == (0.0, 0.0, 0.0)
    assert _base(robot)[-1] == (0.0, 0.0, 0.0)

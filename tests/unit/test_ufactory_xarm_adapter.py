"""The UFACTORY driver on the xarm-python-sdk stand-in."""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Callable, Iterator
from types import SimpleNamespace
from typing import Any

import pytest

from monorobot.hal.adapters.ufactory_xarm import adapter as xa
from monorobot.hal.adapters.ufactory_xarm.adapter import ADAPTERS, XArm5Adapter, XArm6Adapter
from tests.robots import fake_xarm
from tests.robots.fake_xarm import FakeXArm
from tests.waiting import until

pytestmark = pytest.mark.unit

SLUGS = sorted(ADAPTERS)


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, Any]]:
    built: list[xa.UFactoryXArmAdapter] = []

    def make(slug: str = "ufactory_xarm6", arm_slug: str | None = None, **settings: Any):
        arm = fake_xarm.new_arm(arm_slug or slug)
        fake_xarm.install(monkeypatch, arm)
        adapter = ADAPTERS[slug](host="127.0.0.1", **settings)
        built.append(adapter)
        return adapter, arm

    yield {"make": make}
    for adapter in built:
        adapter.disconnect()


def _calls(arm: FakeXArm, mark: int = 0) -> list[tuple[str, tuple, dict]]:
    return [(s.what, s.args, s.kwargs) for s in arm.recorder.since(mark)]


def _names(arm: FakeXArm, mark: int = 0) -> list[str]:
    return [s.what for s in arm.recorder.since(mark)]


def _connected(world: dict[str, Any], slug: str = "ufactory_xarm6", **settings: Any):
    adapter, arm = world["make"](slug, **settings)
    assert adapter.connect() is True
    return adapter, arm


def test_connect_opens_in_radians_and_readies_the_arm_without_moving_it(world) -> None:
    adapter, arm = _connected(world)
    calls = _calls(arm)
    assert calls[0] == ("XArmAPI", ("127.0.0.1",), {"is_radian": True, "do_not_open": True, "check_robot_sn": True})
    names = [name for name, _, _ in calls]
    order = ["connect", "motion_enable", "set_mode", "set_state"]
    assert [n for n in names if n in order] == order
    # Connect never clears what the arm reports.
    assert not {"clean_error", "clean_warn"} & set(names)
    assert ("set_mode", (0,), {}) in calls and ("set_state", (), {"state": 0}) in calls
    assert ("motion_enable", (), {"enable": True}) in calls
    assert [s.what for s in arm.recorder.sent if s.moves] == ["motion_enable"]
    assert arm.joints() == [0.0] * 6 and not arm.moving
    assert adapter.is_connected() is True


@pytest.mark.parametrize("slug", SLUGS)
def test_each_model_connects_to_its_own_arm(world, slug: str) -> None:
    adapter, arm = _connected(world, slug)
    assert len(adapter.get_joint_positions()) == ADAPTERS[slug].MODEL.axis


@pytest.mark.parametrize(("slug", "arm_slug", "words"), [
    ("ufactory_xarm6", "ufactory_lite6", "says it is a Lite 6, not an xArm 6"),
    ("ufactory_xarm6", "ufactory_850", "says it is an 850, not an xArm 6"),
    ("ufactory_xarm6", "ufactory_xarm7", "says it is an xArm 7, not an xArm 6"),
    ("ufactory_lite6", "ufactory_xarm6", "says it is an xArm 6, not a Lite 6"),
    ("ufactory_850", "ufactory_lite6", "says it is a Lite 6, not an 850"),
    ("ufactory_xarm5", "ufactory_xarm6", "says it is an xArm 6, not an xArm 5"),
])
def test_the_wrong_model_is_refused_at_connect_before_anything_is_enabled(
    world, caplog: pytest.LogCaptureFixture, slug: str, arm_slug: str, words: str,
) -> None:
    adapter, arm = world["make"](slug, arm_slug=arm_slug)
    with caplog.at_level(logging.ERROR):
        assert adapter.connect() is False
    assert words in caplog.text and "Pick the type of the arm you have" in caplog.text
    assert not {"clean_error", "motion_enable", "set_state", "set_mode"} & set(_names(arm))
    assert adapter.is_connected() is False and arm.connected is False


def test_an_arm_the_driver_does_not_know_is_refused(world, caplog: pytest.LogCaptureFixture) -> None:
    adapter, arm = world["make"]()
    arm.device_type = 8
    with caplog.at_level(logging.ERROR):
        assert adapter.connect() is False
    assert "does not know (6 joints, device type 8)" in caplog.text


def test_an_arm_with_no_serial_number_is_refused(world, caplog: pytest.LogCaptureFixture) -> None:
    adapter, arm = world["make"]()
    arm.sn = ""
    with caplog.at_level(logging.ERROR):
        assert adapter.connect() is False
    assert "serial number" in caplog.text


@pytest.mark.parametrize("call", ["get_version", "get_err_warn_code", "motion_enable",
                                  "set_mode", "set_state", "get_state", "get_servo_angle"])
def test_every_connect_step_s_code_is_checked(world, caplog: pytest.LogCaptureFixture, call: str) -> None:
    adapter, arm = world["make"]()
    arm.script(call, 3)
    with caplog.at_level(logging.ERROR):
        assert adapter.connect() is False
    assert f"{call} returned 3 (no reply in time)" in caplog.text
    assert arm.connected is False


NOTHING_THAT_ENABLES = {"clean_error", "clean_warn", "motion_enable", "set_mode", "set_state"}


@pytest.mark.parametrize(("error", "warn"), [(22, 0), (0, 11), (31, 11)])
def test_an_arm_that_reports_an_error_or_warning_is_refused_and_nothing_is_cleared(
    world, caplog: pytest.LogCaptureFixture, error: int, warn: int,
) -> None:
    adapter, arm = world["make"]()
    arm.error, arm.warn = error, warn
    with caplog.at_level(logging.ERROR):
        assert adapter.connect() is False
    assert f"reports error {error} and warning {warn}" in caplog.text and "clear_errors()" in caplog.text
    assert not NOTHING_THAT_ENABLES & set(_names(arm)) and not arm.recorder.motion_since(0)
    assert (arm.error, arm.warn) == (error, warn) and arm.enabled is False
    assert adapter.is_connected() is False and arm.connected is False


def test_clear_errors_clears_only_when_called_and_connect_then_enables(world) -> None:
    adapter, arm = world["make"]()
    arm.error, arm.warn = 22, 11
    assert adapter.connect() is False
    mark = arm.recorder.mark()
    assert adapter.clear_errors() is True
    names = _names(arm, mark)
    assert "clean_error" in names and "clean_warn" in names
    assert not {"motion_enable", "set_mode", "set_state"} & set(names) and not arm.recorder.motion_since(mark)
    assert (arm.error, arm.warn) == (0, 0) and arm.enabled is False
    assert adapter.is_connected() is False and arm.connected is False
    assert adapter.connect() is True
    assert adapter.move_joints([0.1] * 6, 1.0) is True


@pytest.mark.parametrize(("error", "warn", "words"), [(22, 0, "still reports error 22 and warning 0"),
                                                      (0, 11, "still reports error 0 and warning 11")])
def test_clear_errors_says_so_when_a_code_stays(world, caplog: pytest.LogCaptureFixture, error: int, warn: int,
                                               words: str) -> None:
    adapter, arm = world["make"]()
    arm.error, arm.warn, arm.sticky_error, arm.sticky_warn = error, warn, True, True
    with caplog.at_level(logging.ERROR):
        assert adapter.clear_errors() is False
    assert words in caplog.text
    assert adapter.connect() is False and arm.enabled is False


def test_clear_errors_checks_the_model_and_leaves_a_busy_arm_alone(world, caplog: pytest.LogCaptureFixture) -> None:
    adapter, arm = world["make"]("ufactory_xarm6", arm_slug="ufactory_lite6")
    arm.error = 22
    with caplog.at_level(logging.ERROR):
        assert adapter.clear_errors() is False
    assert "not an xArm 6" in caplog.text and "clean_error" not in _names(arm)
    adapter, arm = world["make"]()
    arm.error = 22
    arm.pause_program([1.0, 0, 0, 0, 0, 0])
    with caplog.at_level(logging.ERROR):
        assert adapter.clear_errors() is False
    assert "is paused" in caplog.text and "clean_error" not in _names(arm) and arm.error == 22


def test_an_error_after_connect_needs_clear_errors_and_a_new_connect(world) -> None:
    adapter, arm = _connected(world)
    arm.error = 31                       # a collision, say
    mark = arm.recorder.mark()
    with pytest.raises(RuntimeError, match=r"has error 31 set.*clear_errors\(\) and connect again"):
        adapter.move_joints([0.1] * 6)
    assert "clean_error" not in _names(arm, mark) and not arm.recorder.motion_since(mark)
    assert adapter.clear_errors() is True
    assert adapter.is_connected() is False
    with pytest.raises(RuntimeError, match="not connected"):
        adapter.move_joints([0.1] * 6)
    assert adapter.connect() is True
    assert adapter.move_joints([0.1] * 6, 1.0) is True


def test_clear_errors_is_refused_once_latched(world) -> None:
    adapter, arm = _connected(world)
    adapter._stop_and_latch()
    arm.error = 22
    mark = arm.recorder.mark()
    assert adapter.clear_errors() is False
    assert "clean_error" not in _names(arm, mark)
    assert adapter.move_joints([0.1] * 6) is False and arm.error == 22


def test_clear_errors_during_a_move_is_refused_like_a_move(world) -> None:
    adapter, arm = _connected(world)
    arm.ignore_moves = True
    thread, _ = _in_thread(lambda: adapter.move_joints([0.5, 0, 0, 0, 0, 0], 1.0))
    time.sleep(0.2)
    arm.error = 22
    mark = arm.recorder.mark()
    with pytest.raises(RuntimeError, match="one move at a time"):
        adapter.clear_errors()
    assert not {"clean_error", "clean_warn"} & set(_names(arm, mark)) and arm.error == 22
    adapter.emergency_stop()
    thread.join(2.0)


@pytest.mark.parametrize("linked", [True, False])
def test_a_stop_during_clear_errors_sends_no_clean_error(world, linked: bool) -> None:
    adapter, arm = _connected(world) if linked else world["make"]()
    arm.error, arm.warn = 22, 11
    arm.before["get_err_warn_code"] = _Once(adapter.emergency_stop)
    assert adapter.clear_errors() is False
    assert not {"clean_error", "clean_warn"} & set(_names(arm))
    assert (arm.error, arm.warn) == (22, 11) and adapter.is_connected() is False


def test_a_pressed_stop_button_refuses_connect(world, caplog: pytest.LogCaptureFixture) -> None:
    adapter, arm = world["make"]()
    arm.button_pressed = True
    with caplog.at_level(logging.ERROR):
        assert adapter.connect() is False
    assert "emergency stop button pressed" in caplog.text


def test_an_arm_that_does_not_answer_fails_to_connect(world) -> None:
    adapter, arm = world["make"]()
    arm.refuse_connect = True
    assert adapter.connect() is False
    assert adapter.is_connected() is False


def test_servo_mode_is_never_set(world) -> None:
    adapter, arm = _connected(world)
    assert adapter.move_joints([0.1] * 6, 1.0) is True
    assert adapter.move_to_pose((0.3, 0.0, 0.25), (1.0, 0.0, 0.0, 0.0), 0.2) is True
    assert [c for c in _calls(arm) if c[0] == "set_mode"] == [("set_mode", (0,), {})]
    assert "set_servo_angle_j" not in _names(arm) and "set_servo_cartesian" not in _names(arm)


def test_the_settings_are_checked_when_built() -> None:
    XArm6Adapter(host="192.168.1.208")
    for bad in ({"host": " "}, {"net_port": 503}, {"net_port": 0}, {"gripper": "vacuum"}, {"max_speed": 2.0},
                {"max_tool_speed_m_s": 1.5}, {"home_joints": [0.0] * 7}):
        with pytest.raises(ValueError):
            XArm6Adapter(**{"host": "192.168.1.208", **bad})
    with pytest.raises(ValueError, match="TCP 502"):
        XArm6Adapter(host="192.168.1.208", net_port=8080)
    with pytest.raises(ValueError, match="Lite 6 only"):
        XArm6Adapter(host="192.168.1.208", gripper="lite6")
    xa.Lite6Adapter(host="192.168.1.208", gripper="lite6")


def test_the_sdk_gets_an_ipv4_address_and_a_name_is_looked_up(monkeypatch: pytest.MonkeyPatch) -> None:
    assert xa.sdk_address("192.168.1.208") == "192.168.1.208"
    assert xa.sdk_address("localhost") == "localhost"
    asked = []

    def lookup(host: str, port: int, family: int, kind: int) -> list:
        asked.append((host, port, family))
        return [(family, kind, 6, "", ("10.0.0.7", port))]

    monkeypatch.setattr(xa.socket, "getaddrinfo", lookup)
    assert xa.sdk_address("xarm.local") == "10.0.0.7"
    assert asked == [("xarm.local", 502, xa.socket.AF_INET)]


def test_quaternions_and_the_sdk_s_roll_pitch_yaw_agree() -> None:
    assert xa.rpy_to_quat(math.pi, 0.0, 0.0) == pytest.approx((1.0, 0.0, 0.0, 0.0), abs=1e-12)
    assert xa.rpy_to_quat(0.0, 0.0, math.pi / 2) == pytest.approx((0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)))
    assert xa.quat_to_rpy((0.0, 0.0, 0.0, 1.0)) == pytest.approx((0.0, 0.0, 0.0))
    for rpy in ((0.3, -0.2, 1.1), (-2.0, 0.5, -0.4), (math.pi - 0.1, 0.0, 0.7)):
        assert xa.quat_to_rpy(xa.rpy_to_quat(*rpy)) == pytest.approx(rpy)
    assert xa.quat_to_rpy((0.0, 0.0, 0.0, 2.0)) == pytest.approx((0.0, 0.0, 0.0))     # any length but zero
    with pytest.raises(ValueError, match="length zero"):
        xa.quat_to_rpy((0.0, 0.0, 0.0, 0.0))
    assert xa.rotation_between((0.0, 0.0, 0.0), (0.0, 0.0, 0.1)) == pytest.approx(0.1)


def test_poses_are_millimetres_to_the_sdk_and_metres_back() -> None:
    assert xa.pose_to_sdk((0.3, -0.1, 0.25), (math.pi, 0.0, 0.5)) == {
        "x": 300.0, "y": -100.0, "z": 250.0, "roll": math.pi, "pitch": 0.0, "yaw": 0.5}
    position, quat = xa.pose_from_sdk([300.0, 0.0, 300.0, math.pi, 0.0, 0.0])
    assert position.tolist() == pytest.approx([0.3, 0.0, 0.3])
    assert quat.tolist() == pytest.approx([1.0, 0.0, 0.0, 0.0], abs=1e-12)


def test_joint_reads_are_the_sdk_s_radians_for_the_model_s_joints(world) -> None:
    adapter, arm = _connected(world, "ufactory_xarm5")
    arm.set_joints([0.1, -0.2, -0.3, 0.4, 0.5])
    assert adapter.get_joint_positions() == pytest.approx([0.1, -0.2, -0.3, 0.4, 0.5])
    assert ("get_servo_angle", (), {"is_radian": True}) in _calls(arm)
    position, quat = adapter.get_end_effector_pose()
    assert position.tolist() == pytest.approx([0.3, 0.0, 0.3])
    frame = adapter.get_telemetry()
    assert frame.joints == pytest.approx([0.1, -0.2, -0.3, 0.4, 0.5]) and frame.robot == "ufactory_xarm5"
    assert frame.pose[:3] == pytest.approx([0.3, 0.0, 0.3]) and frame.gripper == 0.0 and frame.is_moving is False


def test_move_joints_sends_radians_at_the_capped_speed_and_waits_for_the_arm(world) -> None:
    adapter, arm = _connected(world)
    mark = arm.recorder.mark()
    target = [0.2, -0.1, -0.2, 0.3, 0.2, -0.3]
    assert adapter.move_joints(target, 1.0) is True
    sent = [c for c in _calls(arm, mark) if c[0] == "set_servo_angle"]
    assert sent == [("set_servo_angle", (), {"angle": target, "speed": 0.25 * 4.0, "mvacc": 3.0, "is_radian": True,
                                              "wait": False})]
    assert arm.joints() == pytest.approx(target, abs=1e-9)
    assert adapter.joint_speed(0.1) == pytest.approx(0.4)


def test_the_control_box_s_lower_top_speed_wins(world) -> None:
    adapter, arm = world["make"]()
    arm.joint_speed_limit = [0.0001, 2.0]
    assert adapter.connect() is True
    assert adapter.joint_speed(1.0) == pytest.approx(0.25 * 2.0)


def test_a_slow_move_waits_until_the_arm_is_there(world) -> None:
    adapter, arm = _connected(world)
    started = time.monotonic()
    assert adapter.move_joints([0.5, 0, 0, 0, 0, 0], 0.25) is True      # 0.5 rad at 1 rad/s
    assert time.monotonic() - started >= 0.45
    assert arm.joints()[0] == pytest.approx(0.5)


@pytest.mark.parametrize(("code", "words"), [(-7, "a joint limit"), (-8, "out of range"), (1, "an error is set"),
                                             (9, "the arm is not ready to move")])
def test_a_refused_move_is_false_and_moves_nothing(world, caplog: pytest.LogCaptureFixture, code: int,
                                                   words: str) -> None:
    adapter, arm = _connected(world)
    arm.script("set_servo_angle", code)
    with caplog.at_level(logging.ERROR):
        assert adapter.move_joints([0.3, 0.3, -0.3, 0.3, 0.3, 0.3], 1.0) is False
    assert f"code {code} ({words}" in caplog.text
    assert arm.joints() == [0.0] * 6 and not arm.moving


def test_a_refused_pose_is_false_and_moves_nothing(world) -> None:
    adapter, arm = _connected(world)
    arm.script("set_position", -6)
    assert adapter.move_to_pose((0.3, 0.1, 0.3), None, 0.1) is False
    assert arm.pose()[:3] == pytest.approx([300.0, 0.0, 300.0])


def test_move_to_pose_sends_millimetres_and_angles_and_waits(world) -> None:
    adapter, arm = _connected(world)
    mark = arm.recorder.mark()
    yaw = (0.0, 0.0, math.sin(0.25), math.cos(0.25))       # 0.5 rad about z
    assert adapter.move_to_pose((0.25, 0.05, 0.2), yaw, 0.5) is True
    (_, _, kwargs), = [c for c in _calls(arm, mark) if c[0] == "set_position"]
    assert kwargs["x"] == pytest.approx(250.0) and kwargs["y"] == pytest.approx(50.0)
    assert kwargs["z"] == pytest.approx(200.0)
    assert (kwargs["roll"], kwargs["pitch"], kwargs["yaw"]) == pytest.approx((0.0, 0.0, 0.5))
    assert kwargs["speed"] == pytest.approx(250.0)                     # 0.5 m/s capped to 0.25 m/s
    assert (kwargs["is_radian"], kwargs["wait"], kwargs["mvacc"]) == (True, False, 1000.0)
    position, quat = adapter.get_end_effector_pose()
    assert position.tolist() == pytest.approx([0.25, 0.05, 0.2])
    assert quat.tolist() == pytest.approx(list(yaw))


def test_move_to_pose_keeps_the_orientation_when_given_none(world) -> None:
    adapter, arm = _connected(world)
    mark = arm.recorder.mark()
    assert adapter.move_to_pose((0.3, 0.0, 0.2), None, 0.1) is True
    (_, _, kwargs), = [c for c in _calls(arm, mark) if c[0] == "set_position"]
    assert (kwargs["roll"], kwargs["pitch"], kwargs["yaw"]) == pytest.approx((math.pi, 0.0, 0.0))


def test_move_to_pose_refuses_past_the_reach_and_below_the_base(world) -> None:
    adapter, arm = _connected(world, "ufactory_lite6")
    mark = arm.recorder.mark()
    with pytest.raises(ValueError, match="reach of 0.5 m"):
        adapter.move_to_pose((0.5, 0.2, 0.1))
    with pytest.raises(ValueError, match="below the plane"):
        adapter.move_to_pose((0.2, 0.0, -0.01))
    assert not arm.recorder.motion_since(mark)


def test_an_xarm5_keeps_its_tool_pointing_down(world) -> None:
    adapter, arm = _connected(world, "ufactory_xarm5")
    with pytest.raises(ValueError, match="pointing down"):
        adapter.move_to_pose((0.3, 0.0, 0.2), (0.0, 0.0, 0.0, 1.0))
    down_and_turned = xa.rpy_to_quat(math.pi, 0.0, 0.4)
    assert adapter.move_to_pose((0.3, 0.0, 0.2), down_and_turned, 0.2) is True
    assert XArm5Adapter.CAPABILITIES["dof"] == 5


def _in_thread(call) -> tuple[threading.Thread, dict[str, Any]]:
    out: dict[str, Any] = {}
    thread = threading.Thread(target=lambda: out.setdefault("result", call()), daemon=True)
    thread.start()
    return thread, out


def test_a_stop_is_set_state_4_and_ends_a_move_with_false(world) -> None:
    adapter, arm = _connected(world)
    thread, out = _in_thread(lambda: adapter.move_joints([2.0, 0, 0, 0, 0, 0], 0.25))
    until(lambda: arm.moving, "the arm to move")
    mark = arm.recorder.mark()
    adapter.emergency_stop()
    thread.join(2.0)
    assert out["result"] is False
    assert ("set_state", (), {"state": 4}) in _calls(arm, mark)
    assert not arm.recorder.motion_since(mark)
    stopped_at = arm.joints()[0]
    assert 0.0 < stopped_at < 2.0
    time.sleep(0.1)
    assert arm.joints()[0] == stopped_at and not arm.moving


def test_after_a_plain_stop_the_next_move_sets_the_arm_ready_again(world) -> None:
    adapter, arm = _connected(world)
    adapter.emergency_stop()
    assert arm.current_state() == fake_xarm.STOPPED
    mark = arm.recorder.mark()
    assert adapter.move_joints([0.1] * 6, 1.0) is True
    names = _names(arm, mark)
    assert names.index("set_state") < names.index("set_servo_angle")
    assert ("set_state", (), {"state": 0}) in _calls(arm, mark)


def test_a_stop_while_the_move_is_being_sent_is_sent_again_after_it(world) -> None:
    adapter, arm = _connected(world)
    arm.after["set_servo_angle"] = adapter.emergency_stop
    mark = arm.recorder.mark()
    assert adapter.move_joints([2.0, 0, 0, 0, 0, 0], 0.25) is False
    calls = _calls(arm, mark)
    move = next(i for i, c in enumerate(calls) if c[0] == "set_servo_angle")
    assert [c for c in calls[move + 1:] if c[0] == "set_state"] == [("set_state", (), {"state": 4})] * 2
    assert not arm.moving


def test_the_stop_button_pressed_after_a_stop_refuses_the_next_move(world) -> None:
    adapter, arm = _connected(world)
    adapter.emergency_stop()
    arm.button_pressed = True
    mark = arm.recorder.mark()
    with pytest.raises(RuntimeError, match="emergency stop button pressed"):
        adapter.move_joints([0.1] * 6)
    assert [s.what for s in arm.recorder.motion_since(mark)] == []


def test_stops_are_safe_before_connect_twice_and_after_disconnect(world) -> None:
    adapter, arm = world["make"]()
    adapter.emergency_stop()
    assert adapter.connect() is True
    adapter.emergency_stop()
    adapter.emergency_stop()
    adapter.disconnect()
    adapter.emergency_stop()
    assert _names(arm).count("set_state") >= 3


def test_the_latch_sends_no_motion_and_refuses_connect(world) -> None:
    adapter, arm = _connected(world, "ufactory_xarm6", gripper="xarm_gripper")
    adapter._stop_and_latch()
    mark = arm.recorder.mark()
    assert adapter.move_joints([0.1] * 6) is False
    assert adapter.move_to_pose((0.3, 0.0, 0.2)) is False
    assert adapter.gripper_open() is False and adapter.gripper_close() is False
    adapter.disconnect()
    assert adapter.connect() is False
    assert not arm.recorder.motion_since(mark)


def test_disconnect_stops_the_arm_and_leaves_its_motors_on(world) -> None:
    adapter, arm = _connected(world)
    mark = arm.recorder.mark()
    adapter.disconnect()
    assert _names(arm, mark) == ["set_state", "disconnect"]
    assert arm.enabled is True and arm.current_state() == fake_xarm.STOPPED


def test_a_lost_link_ends_a_move_with_false(world, caplog: pytest.LogCaptureFixture) -> None:
    adapter, arm = _connected(world)
    thread, out = _in_thread(lambda: adapter.move_joints([2.0, 0, 0, 0, 0, 0], 0.25))
    time.sleep(0.2)
    arm.break_link()
    thread.join(2.0)
    assert out["result"] is False
    assert adapter.is_connected() is False
    with pytest.raises(RuntimeError, match="not connected"):
        adapter.get_joint_positions()


def test_an_error_on_the_arm_ends_a_move_with_false(world, caplog: pytest.LogCaptureFixture) -> None:
    adapter, arm = _connected(world)
    thread, out = _in_thread(lambda: adapter.move_joints([2.0, 0, 0, 0, 0, 0], 0.25))
    time.sleep(0.2)
    arm.error = 31                       # a collision, say: the arm stops itself
    with caplog.at_level(logging.ERROR):
        thread.join(2.0)
    assert out["result"] is False
    assert "error 31" in caplog.text
    with pytest.raises(RuntimeError, match="has error 31 set"):
        adapter.move_joints([0.1] * 6)


def test_a_move_the_arm_never_starts_is_false_and_dropped_from_its_queue(world,
                                                                         caplog: pytest.LogCaptureFixture) -> None:
    adapter, arm = _connected(world)
    arm.ignore_moves = True
    mark = arm.recorder.mark()
    with caplog.at_level(logging.ERROR):
        assert adapter.move_joints([0.5, 0.5, -0.5, 0.5, 0.5, 0.5], 1.0) is False
    assert "did not start the move" in caplog.text
    calls = _calls(arm, mark)
    move = next(i for i, c in enumerate(calls) if c[0] == "set_servo_angle")
    assert ("set_state", (), {"state": 4}) in calls[move + 1:]
    # The controller kept the move; the stop dropped it, so it can never start late with nobody watching.
    assert arm.start_pending() is False
    assert arm.joints() == [0.0] * 6 and not arm.moving


def test_a_move_stopped_on_the_arm_itself_is_false(world, caplog: pytest.LogCaptureFixture) -> None:
    adapter, arm = _connected(world)
    thread, out = _in_thread(lambda: adapter.move_joints([2.0, 0, 0, 0, 0, 0], 0.25))
    time.sleep(0.2)
    arm._set_state(4)                    # the button, or the maker's own software
    thread.join(2.0)
    assert out["result"] is False
    assert "stopped before the target" in caplog.text


def test_a_read_that_fails_raises_and_names_the_code(world) -> None:
    adapter, arm = _connected(world)
    arm.script("get_servo_angle", 3)
    with pytest.raises(RuntimeError, match="get_servo_angle returned 3"):
        adapter.get_joint_positions()
    arm.script("get_err_warn_code", -1)
    with pytest.raises(RuntimeError, match="returned -1"):
        adapter.get_error_codes()
    assert adapter.is_connected() is False


def test_the_reads_say_what_the_arm_says(world) -> None:
    adapter, arm = _connected(world)
    assert adapter.get_serial_number() == arm.sn
    assert adapter.get_controller_version() == "v2.4.0"
    assert adapter.get_arm_state() == "sleeping"
    assert adapter.get_error_codes() == [0, 0]


def test_one_move_at_a_time(world) -> None:
    adapter, arm = _connected(world)
    thread, _ = _in_thread(lambda: adapter.move_joints([1.0, 0, 0, 0, 0, 0], 0.25))
    time.sleep(0.2)
    with pytest.raises(RuntimeError, match="one move at a time"):
        adapter.move_joints([0.1] * 6)
    adapter.emergency_stop()
    thread.join(2.0)


def test_no_gripper_makes_gripper_calls_false(world) -> None:
    adapter, arm = _connected(world)
    mark = arm.recorder.mark()
    assert adapter.gripper_open() is False and adapter.gripper_close() is False
    assert adapter.gripper_get_width() == 0.0
    assert _calls(arm, mark) == []


def test_the_xarm_gripper_opens_and_closes_in_pulses(world) -> None:
    adapter, arm = _connected(world, gripper="xarm_gripper")
    calls = _calls(arm)
    assert ("set_gripper_mode", (0,), {}) in calls and ("set_gripper_enable", (True,), {}) in calls
    assert ("set_gripper_speed", (3000,), {}) in calls
    mark = arm.recorder.mark()
    assert adapter.gripper_close() is True
    assert adapter.gripper_get_width() == pytest.approx(0.0, abs=0.02)
    assert adapter.get_telemetry().gripper == pytest.approx(1.0, abs=0.02)
    assert adapter.gripper_open(0.0425) is True                     # half the stroke
    assert adapter.gripper_get_width() == pytest.approx(0.5, abs=0.02)
    sent = [c for c in _calls(arm, mark) if c[0] == "set_gripper_position"]
    assert sent == [("set_gripper_position", (0,), {"wait": False, "speed": 3000}),
                    ("set_gripper_position", (425,), {"wait": False, "speed": 3000})]


def test_a_closing_xarm_gripper_that_holds_something_is_done(world) -> None:
    adapter, arm = _connected(world, gripper="xarm_gripper")
    arm.gripper_block = 400.0
    assert adapter.gripper_close() is True
    assert arm.gripper_pos == pytest.approx(400.0)


def test_the_g2_gripper_takes_millimetres(world) -> None:
    adapter, arm = _connected(world, "ufactory_850", gripper="g2")
    mark = arm.recorder.mark()
    assert adapter.gripper_open(0.042) is True
    assert adapter.gripper_get_width() == pytest.approx(0.5, abs=0.02)
    (_, args, kwargs), = [c for c in _calls(arm, mark) if c[0] == "set_gripper_g2_position"]
    assert args == (pytest.approx(42.0),) and kwargs == {"speed": 100, "force": 50, "wait": False}
    with pytest.raises(ValueError, match="width must be 0 to 0.084"):
        adapter.gripper_open(0.1)


def test_the_lite6_gripper_opens_and_closes(world) -> None:
    adapter, arm = _connected(world, "ufactory_lite6", gripper="lite6")
    assert adapter.gripper_close() is True
    assert adapter.gripper_get_width() == 0.0
    assert adapter.gripper_open() is True
    assert adapter.gripper_get_width() == 1.0
    assert [s.what for s in arm.recorder.sent if s.what.endswith("lite6_gripper")] == [
        "close_lite6_gripper", "open_lite6_gripper"]


def test_a_refused_gripper_move_is_false(world) -> None:
    adapter, arm = _connected(world, gripper="xarm_gripper")
    arm.script("set_gripper_position", 20)
    assert adapter.gripper_close() is False


def test_the_capabilities_are_the_model_s(world) -> None:
    for slug, cls in ADAPTERS.items():
        caps = cls.CAPABILITIES
        assert caps["dof"] == cls.MODEL.axis == len(cls.MODEL.joint_names)
        assert caps["has_gripper"] is False and caps["kind"] == "arm"
        assert caps["max_reach_m"] == {"ufactory_lite6": 0.5, "ufactory_850": 1.0}.get(slug, 0.75)


def _moving_by_others(arm: FakeXArm) -> None:
    arm.enabled, arm.state = True, fake_xarm.STILL
    arm._set_servo_angle(angle=[2.0, 0, 0, 0, 0, 0], speed=0.5, is_radian=True)


def test_connect_never_resumes_a_paused_motion(world, caplog: pytest.LogCaptureFixture) -> None:
    adapter, arm = world["make"]()
    arm.pause_program([1.0, 0, 0, 0, 0, 0])
    with caplog.at_level(logging.ERROR):
        assert adapter.connect() is False
    assert "is paused" in caplog.text and "would resume that motion" in caplog.text
    assert not {"set_state", "motion_enable", "set_mode", "clean_error"} & set(_names(arm))
    time.sleep(0.1)
    assert arm.current_state() == fake_xarm.PAUSED and arm.joints() == [0.0] * 6


def test_connect_leaves_an_arm_moving_under_other_software_alone(world, caplog: pytest.LogCaptureFixture) -> None:
    adapter, arm = world["make"]()
    _moving_by_others(arm)
    with caplog.at_level(logging.ERROR):
        assert adapter.connect() is False
    assert "is moving under other software" in caplog.text
    assert not {"set_state", "motion_enable", "set_mode"} & set(_names(arm))


def test_a_move_never_resumes_a_motion_paused_after_connect(world) -> None:
    adapter, arm = _connected(world)
    arm.pause_program([1.0, 0, 0, 0, 0, 0])
    mark = arm.recorder.mark()
    with pytest.raises(RuntimeError, match="is paused"):
        adapter.move_joints([0.1] * 6)
    assert "set_state" not in _names(arm, mark) and not arm.recorder.motion_since(mark)
    time.sleep(0.1)
    assert arm.current_state() == fake_xarm.PAUSED and arm.joints() == [0.0] * 6


def test_a_move_waits_for_an_arm_slowing_to_a_stop(world) -> None:
    adapter, arm = _connected(world)
    arm.state = xa.SLOWING
    threading.Timer(0.2, lambda: setattr(arm, "state", fake_xarm.STILL)).start()
    assert adapter.move_joints([0.1] * 6, 1.0) is True


@pytest.mark.parametrize(("change", "words"), [(lambda arm: setattr(arm, "mode", 2), "mode 2"),
                                               (lambda arm: setattr(arm, "mode", 1), "mode 1"),
                                               (lambda arm: setattr(arm, "enabled", False), "motors")])
def test_a_move_is_refused_when_other_software_changed_the_mode_or_the_motors(world, change, words: str) -> None:
    adapter, arm = _connected(world)
    change(arm)
    mark = arm.recorder.mark()
    with pytest.raises(RuntimeError, match=words):
        adapter.move_joints([0.1] * 6)
    with pytest.raises(RuntimeError, match=words):
        adapter.move_to_pose((0.3, 0.0, 0.2))
    assert _names(arm, mark).count("set_servo_angle") == 0 and not arm.recorder.motion_since(mark)


def test_connect_waits_for_the_arm_to_say_mode_0(world, monkeypatch: pytest.MonkeyPatch,
                                                 caplog: pytest.LogCaptureFixture) -> None:
    monkeypatch.setattr(xa, "MODE_WAIT_S", 0.1)
    adapter, arm = world["make"]()
    arm.after["set_mode"] = lambda: setattr(arm, "mode", 2)      # the report still says another mode
    with caplog.at_level(logging.ERROR):
        assert adapter.connect() is False
    assert "still says mode 2" in caplog.text


def test_a_version_reply_that_does_not_say_the_model_is_refused(world, caplog: pytest.LogCaptureFixture) -> None:
    # When the version reply does not parse, the SDK keeps its defaults (7 joints, type 7), which look like an xArm 7.
    adapter, arm = world["make"]("ufactory_xarm7", arm_slug="ufactory_xarm6")
    arm.version_reply = "v2.4.0"
    with caplog.at_level(logging.ERROR):
        assert adapter.connect() is False
    assert "does not say its model" in caplog.text
    assert not {"clean_error", "motion_enable", "set_state", "set_mode"} & set(_names(arm))


def test_the_sdk_must_have_read_the_version_too(world, caplog: pytest.LogCaptureFixture) -> None:
    adapter, arm = world["make"]()
    arm.before["get_version"] = lambda: setattr(arm, "sdk_view", fake_xarm.SDK_DEFAULTS)
    with caplog.at_level(logging.ERROR):
        assert adapter.connect() is False
    assert "the SDK did not read the arm's version" in caplog.text
    assert "motion_enable" not in _names(arm)


class _Once:
    def __init__(self, call) -> None:
        self.call, self.done = call, False

    def __call__(self) -> None:
        if not self.done:
            self.done = True
            self.call()


@pytest.mark.parametrize("during", ["get_version", "get_state", "get_err_warn_code", "set_mode"])
def test_a_stop_while_connecting_is_sent_and_ends_the_connect(world, during: str) -> None:
    adapter, arm = world["make"]()
    arm.before[during] = _Once(adapter.emergency_stop)
    assert adapter.connect() is False
    calls = _calls(arm)
    assert ("set_state", (), {"state": 4}) in calls
    assert ("set_state", (), {"state": 0}) not in calls
    assert adapter.is_connected() is False and arm.connected is False
    assert not arm.moving


def test_a_latch_while_connecting_sends_no_more_motion(world) -> None:
    adapter, arm = world["make"]()
    arm.before["get_err_warn_code"] = _Once(adapter._stop_and_latch)
    assert adapter.connect() is False
    assert "motion_enable" not in _names(arm) and ("set_state", (), {"state": 0}) not in _calls(arm)
    assert adapter.connect() is False


def test_a_stop_while_set_state_0_is_sent_is_sent_again_after_it(world) -> None:
    adapter, arm = world["make"]()
    arm.after["set_state"] = _Once(adapter.emergency_stop)
    assert adapter.connect() is False
    calls = [c for c in _calls(arm) if c[0] == "set_state"]
    assert calls[0] == ("set_state", (), {"state": 0})
    assert calls[1:] and all(c == ("set_state", (), {"state": 4}) for c in calls[1:])
    assert arm.connected is False


@pytest.mark.parametrize(("slug", "gripper"), [("ufactory_xarm6", "xarm_gripper"), ("ufactory_850", "g2")])
def test_a_stop_during_a_gripper_move_holds_the_gripper_where_it_is(world, slug: str, gripper: str) -> None:
    adapter, arm = _connected(world, slug, gripper=gripper)
    where = (lambda: arm.gripper_pos) if gripper == "xarm_gripper" else (lambda: arm.g2_pos)
    hold = "set_gripper_position" if gripper == "xarm_gripper" else "set_gripper_g2_position"
    thread, out = _in_thread(adapter.gripper_close)
    time.sleep(0.15)
    mark = arm.recorder.mark()
    adapter.emergency_stop()
    thread.join(2.0)
    assert out["result"] is False
    stopped_at = where()
    time.sleep(0.4)
    # set_state(4) leaves the stand-in's gripper going; the hold is what stops it.
    assert where() == pytest.approx(stopped_at, abs=1.0) and where() > 1.0
    names = _names(arm, mark)
    assert names[0] == "set_state" and hold in names[1:]


def test_a_stop_during_a_lite6_gripper_move_stops_the_gripper(world) -> None:
    adapter, arm = _connected(world, "ufactory_lite6", gripper="lite6")
    thread, out = _in_thread(adapter.gripper_close)
    until(lambda: arm.lite6_driven == "close", "the gripper to close")
    mark = arm.recorder.mark()
    adapter.emergency_stop()
    thread.join(2.0)
    assert out["result"] is False
    assert _names(arm, mark)[:2] == ["set_state", "stop_lite6_gripper"]
    assert arm.lite6_driven is None


def test_a_stop_with_no_gripper_move_running_leaves_the_gripper_alone(world) -> None:
    adapter, arm = _connected(world, gripper="xarm_gripper")
    assert adapter.gripper_close() is True
    mark = arm.recorder.mark()
    adapter.emergency_stop()
    assert _names(arm, mark) == ["set_state"]


# An arm on the network may answer a Stop's set_state(4) after the gripper command it ends has returned. The gripper
# must still be stopped.


def _wait_until(test: Callable[[], bool], what: str, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not test():
        assert time.monotonic() < deadline, f"{what} did not happen within {timeout} s"
        time.sleep(0.005)


def _late_stop_in_a_gripper_move(adapter: xa.UFactoryXArmAdapter, arm: FakeXArm, command: Callable[[], bool],
                                 read: str | None, ready: Callable[[], bool] | None = None) -> SimpleNamespace:
    """Land a Stop in the gripper ``command``: at its first poll of ``read`` for which ``ready()`` is true, or, with no
    ``read`` (the Lite 6 gripper reports nothing), during its wait. The arm answers the Stop only once it returned."""
    found = SimpleNamespace(result=None, mark=None, returned_first=None)
    returned = threading.Event()

    def run() -> None:
        try:
            found.result = command()
        finally:
            returned.set()

    gripper = threading.Thread(target=run, daemon=True)
    stopper = threading.Thread(target=adapter.emergency_stop, daemon=True)

    def start_the_stop() -> None:
        stops = adapter._stops
        found.mark = arm.recorder.mark()
        stopper.start()
        _wait_until(lambda: adapter._stops != stops, "the stop's count")

    def on_read() -> None:
        if threading.current_thread() is gripper and stopper.ident is None and (ready is None or ready()):
            start_the_stop()

    def on_set_state() -> None:
        if threading.current_thread() is stopper:
            found.returned_first = returned.wait(10.0)

    arm.before["set_state"] = on_set_state
    if read is not None:
        arm.before[read] = on_read
    try:
        gripper.start()
        if read is None:
            _wait_until(lambda: arm.lite6_driven is not None and not adapter._send_lock.locked(),
                        "the gripper command's send")
            time.sleep(0.05)                    # past its send, into its wait
            start_the_stop()
        gripper.join(20.0)
        assert not gripper.is_alive(), "the gripper command did not return"
        assert stopper.ident is not None, "the gripper command ended before the Stop began"
        stopper.join(20.0)
        assert not stopper.is_alive(), "the stop did not return"
    finally:
        arm.before.pop("set_state", None)
        if read is not None:
            arm.before.pop(read, None)
    assert found.returned_first is True, "the arm answered the Stop before the gripper command had returned"
    return found


def _fingers(arm: FakeXArm, gripper: str) -> float:
    arm.current_state()                                     # brings the stand-in up to now
    return arm.gripper_pos if gripper == "xarm_gripper" else arm.g2_pos


@pytest.mark.parametrize(("slug", "gripper", "read", "hold", "goals"), [
    ("ufactory_xarm6", "xarm_gripper", "get_gripper_position", "set_gripper_position", {"close": 0, "open": 850}),
    ("ufactory_850", "g2", "get_gripper_g2_position", "set_gripper_g2_position", {"close": 0.0, "open": 84.0}),
])
@pytest.mark.parametrize("command", ["close", "open"])
def test_a_stop_answered_late_during_a_gripper_move_still_holds_the_gripper(
        world, slug: str, gripper: str, read: str, hold: str, goals: dict[str, float], command: str) -> None:
    adapter, arm = _connected(world, slug, gripper=gripper)
    if command == "open":
        assert adapter.gripper_close() is True
    found = _late_stop_in_a_gripper_move(adapter, arm, getattr(adapter, f"gripper_{command}"), read)
    assert found.result is False
    sent = _calls(arm, found.mark)
    assert [name for name, _, _ in sent] == ["set_state", read, hold]
    assert sent[0] == ("set_state", (), {"state": 4})
    held = sent[2][1][0]
    assert abs(held - goals[command]) > 1.0
    time.sleep(0.1)
    assert _fingers(arm, gripper) == pytest.approx(held, abs=1.0)


def test_a_stop_answered_late_during_a_lite6_gripper_move_still_stops_the_gripper(world, monkeypatch) -> None:
    monkeypatch.setattr(xa, "LITE6_GRIPPER_S", 30.0)        # its command waits until the Stop ends it
    adapter, arm = _connected(world, "ufactory_lite6", gripper="lite6")
    found = _late_stop_in_a_gripper_move(adapter, arm, adapter.gripper_close, None)
    assert found.result is False
    assert _names(arm, found.mark) == ["set_state", "stop_lite6_gripper"]
    assert arm.lite6_driven is None


def test_a_stop_answered_late_after_a_close_on_something_leaves_the_squeeze_as_it_was(world) -> None:
    adapter, arm = _connected(world, gripper="xarm_gripper")
    arm.gripper_block = 400.0
    assert adapter.gripper_close() is True
    arm.before["set_state"] = lambda: time.sleep(0.05)
    mark = arm.recorder.mark()
    adapter.emergency_stop()
    assert _names(arm, mark) == ["set_state"]
    assert _fingers(arm, "xarm_gripper") == pytest.approx(400.0)


# Each gripper with its model, its read, its position command and the point where something stops a close. The
# stand-in's G2 has no block, so ``_OnSomething`` ends its fingers' motion there.
SQUEEZE = {
    "xarm_gripper": ("ufactory_xarm6", "get_gripper_position", "set_gripper_position", 400.0),
    "g2": ("ufactory_850", "get_gripper_g2_position", "set_gripper_g2_position", 40.0),
}
# How long the fingers stand on something before the Stop: past the driver's GRIPPER_TOUCH_S.
ON_IT_S = 0.2


class _OnSomething:
    """Puts something in the way of a close at ``at``. Called just before each of the close's polls is answered: True
    once its earlier polls found the fingers standing on it for ``for_s`` or more."""

    def __init__(self, arm: FakeXArm, gripper: str, at: float, for_s: float) -> None:
        self.arm, self.gripper, self.at, self.for_s = arm, gripper, at, for_s
        self.seen: list[float] = []                   # when the polls found the fingers on it
        if gripper == "xarm_gripper":
            arm.gripper_block = at

    def __call__(self) -> bool:
        arm = self.arm
        if self.gripper == "g2":
            with arm.lock:
                arm.current_state()
                if arm._g2_motion is not None and arm.g2_pos <= self.at:
                    arm._g2_motion = None
        if _fingers(arm, self.gripper) <= self.at:
            self.seen.append(time.monotonic())
        # The poll before this one has been read by the close already.
        return len(self.seen) >= 2 and self.seen[-2] - self.seen[0] >= self.for_s


@pytest.mark.parametrize("gripper", sorted(SQUEEZE))
def test_a_stop_answered_late_while_a_close_squeezes_something_leaves_its_closing_goal(
        world, monkeypatch: pytest.MonkeyPatch, gripper: str) -> None:
    """Holding where the fingers are would loosen the squeeze, so the gripper keeps its closing goal."""
    still_s = xa.GRIPPER_STILL_S
    monkeypatch.setattr(xa, "GRIPPER_STILL_S", 30.0)         # the close goes on polling the fingers on it
    slug, read, hold, at = SQUEEZE[gripper]
    adapter, arm = _connected(world, slug, gripper=gripper)
    on_it = _OnSomething(arm, gripper, at, ON_IT_S)
    found = _late_stop_in_a_gripper_move(adapter, arm, adapter.gripper_close, read, ready=on_it)
    assert found.result is False
    assert _names(arm, found.mark) == ["set_state"]
    goals = [args[0] for name, args, _ in _calls(arm) if name == hold]
    assert goals == [0]
    stood_at = _fingers(arm, gripper)
    assert stood_at == pytest.approx(at, abs=3.0)
    time.sleep(0.1)
    assert _fingers(arm, gripper) == pytest.approx(stood_at)
    # With the driver's own times, this Stop lands after the squeeze is marked and before the close returns.
    assert xa.GRIPPER_TOUCH_S < ON_IT_S < still_s


@pytest.mark.parametrize("gripper", sorted(SQUEEZE))
def test_a_stop_answered_late_while_a_close_has_not_moved_the_fingers_holds_them(
        world, monkeypatch: pytest.MonkeyPatch, gripper: str) -> None:
    """Fingers that have not moved may not have started yet, so however long they stood still, a Stop holds them."""
    monkeypatch.setattr(xa, "GRIPPER_STILL_S", 30.0)
    slug, read, hold, _ = SQUEEZE[gripper]
    adapter, arm = _connected(world, slug, gripper=gripper)
    arm.script(hold, 0)                                       # the close is taken; the fingers stay open
    polls: list[float] = []

    def still_a_while() -> bool:
        polls.append(time.monotonic())
        return len(polls) >= 2 and polls[-2] - polls[0] >= ON_IT_S

    found = _late_stop_in_a_gripper_move(adapter, arm, adapter.gripper_close, read, ready=still_a_while)
    assert found.result is False
    sent = _calls(arm, found.mark)
    assert [name for name, _, _ in sent] == ["set_state", read, hold]
    assert sent[2][1][0] == pytest.approx(xa.XARM_GRIPPER_OPEN if gripper == "xarm_gripper" else xa.G2_OPEN_MM)


@pytest.mark.parametrize("gripper", sorted(SQUEEZE))
@pytest.mark.parametrize("command", ["close", "open"])
def test_a_gripper_command_whose_read_gets_no_reply_holds_the_fingers_where_they_are(
        world, caplog: pytest.LogCaptureFixture, gripper: str, command: str) -> None:
    slug, read, hold, _ = SQUEEZE[gripper]
    adapter, arm = _connected(world, slug, gripper=gripper)
    if command == "open":
        assert adapter.gripper_close() is True
    goal = {"close": 0.0, "open": xa.XARM_GRIPPER_OPEN if gripper == "xarm_gripper" else xa.G2_OPEN_MM}[command]
    polls: list[None] = []

    def third_poll_gets_no_reply() -> None:
        polls.append(None)
        if len(polls) == 3:
            arm.script(read, 3)

    arm.before[read] = third_poll_gets_no_reply
    mark = arm.recorder.mark()
    assert getattr(adapter, f"gripper_{command}")() is False
    arm.before.pop(read)
    sent = _calls(arm, mark)
    assert [name for name, _, _ in sent] == [hold, read, read, read, read, hold]
    held = sent[-1][1][0]
    assert abs(held - goal) > (10.0 if gripper == "xarm_gripper" else 1.0)
    time.sleep(0.2)
    assert _fingers(arm, gripper) == pytest.approx(held, abs=1.0)
    assert "returned 3 (no reply in time); the gripper was held where it is" in caplog.text


@pytest.mark.parametrize("gripper", sorted(SQUEEZE))
def test_a_read_that_gets_no_reply_while_a_close_squeezes_something_leaves_its_closing_goal(
        world, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, gripper: str) -> None:
    monkeypatch.setattr(xa, "GRIPPER_STILL_S", 30.0)
    slug, read, hold, at = SQUEEZE[gripper]
    adapter, arm = _connected(world, slug, gripper=gripper)
    on_it = _OnSomething(arm, gripper, at, ON_IT_S)
    failed: list[None] = []

    def poll() -> None:
        if not failed and on_it():
            failed.append(None)
            arm.script(read, 3)

    arm.before[read] = poll
    assert adapter.gripper_close() is False
    arm.before.pop(read)
    assert [args[0] for name, args, _ in _calls(arm) if name == hold] == [0]
    assert _fingers(arm, gripper) == pytest.approx(at, abs=3.0)
    assert "the gripper keeps its closing goal on what it holds" in caplog.text


@pytest.mark.parametrize("slug", SLUGS)
def test_every_move_ends_before_the_call_timeout(world, monkeypatch: pytest.MonkeyPatch, slug: str) -> None:
    adapter, arm = _connected(world, slug)
    waits: list[float] = []

    def wait(stops: int, sent_at: float, deadline: float, there) -> bool:
        waits.append(deadline - sent_at)
        return True

    monkeypatch.setattr(adapter, "_wait", wait)
    axis = ADAPTERS[slug].MODEL.axis
    # The slowest moves a call may ask for, just under MAX_MOVE_S: 2 rad, and 100 mm.
    assert adapter.move_joints([2.0] + [0.0] * (axis - 1), 2.0 / 89.0 / 4.0) is True
    arm.set_joints([0.0] * axis)                  # the stand-in's move was not waited for: end it
    assert adapter.move_to_pose((0.3, 0.0, 0.2), None, 0.1 / 89.0) is True
    assert len(waits) == 2 and min(waits) > 80.0
    assert max(waits) <= xa.LONGEST_WAIT_S
    assert ADAPTERS[slug].RPC_TIMEOUT_S >= xa.LONGEST_WAIT_S + 20.0

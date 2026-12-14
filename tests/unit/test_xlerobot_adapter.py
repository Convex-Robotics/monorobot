"""XLeRobot with its omni base on the stand-in for LeRobot 0.7.1's Feetech bus: two arms, the head and three wheels.

The wheel speeds are checked against LeRobot 0.7.1's own kinematics, written out below.
"""

from __future__ import annotations

import json
import logging
import math
import threading
import time
import types
import typing
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from monorobot.detect import so101
from monorobot.detect.types import ROBOT_TYPES
from monorobot.hal.adapters.hf_so101 import XLeRobotAdapter
from monorobot.hal.adapters.hf_so101.follower import JOINT_LIMITS_RAD
from monorobot.hal.adapters.hf_so101.lekiwi import MAX_BASE_SPEED_M_S as LEKIWI_SPEED
from monorobot.hal.adapters.hf_so101.lekiwi import MAX_VYAW_RAD_S as LEKIWI_TURN
from monorobot.hal.adapters.hf_so101.xlerobot import (
    GAINS,
    HEAD,
    HEAD_WORDS,
    MAX_BASE_SPEED_M_S,
    MAX_VYAW_RAD_S,
    MOTOR_IDS,
    POWER_WORDS,
    end_line,
    stop_line,
    xlerobot_capabilities,
)
from monorobot.hal.base import MobileArmRobot, MobileBimanualRobot
from monorobot.hal.rpc_protocol import Response, decode_response, encode_response
from monorobot.hal.safety import SafetyViolation, check_calls
from monorobot.sdk.app_config import RobotConfig
from tests.robots import fake_lerobot
from tests.robots.record import Recorder

from .feetech_fakes import FakeFeetechPort, FakeServo, follower

pytestmark = pytest.mark.unit

LEFT_PORT, RIGHT_PORT = "/dev/fake-xlerobot-left", "/dev/fake-xlerobot-right"
LEFT, RIGHT = f"{fake_lerobot.CHANNEL}:left", f"{fake_lerobot.CHANNEL}:right"
NEAR = [0.02, -0.02, 0.03, 0.01, -0.01]
WHEELS = fake_lerobot.KIWI_WHEELS
LEFT_ARM, RIGHT_ARM = fake_lerobot.XLEROBOT_LEFT_ARM, fake_lerobot.XLEROBOT_RIGHT_ARM
COMMAND = ("lerobot-calibrate --robot.type=xlerobot --robot.port1=/dev/fake-xlerobot-left "
           "--robot.port2=/dev/fake-xlerobot-right --robot.id=my_xlerobot")


@pytest.fixture
def kit(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> types.SimpleNamespace:
    recorder = Recorder(fake_lerobot.moves)
    buses = fake_lerobot.new_xlerobot(recorder)
    fake_lerobot.install(monkeypatch, fake_lerobot.new_arm(recorder),
                         buses={LEFT_PORT: buses["left"], RIGHT_PORT: buses["right"]})
    for name in ("HF_LEROBOT_HOME", "HF_HOME", "XDG_CACHE_HOME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HF_LEROBOT_CALIBRATION", str(tmp_path / "calibration"))
    folder = tmp_path / "calibration" / "robots" / "xlerobot"
    folder.mkdir(parents=True)
    (folder / "my_xlerobot.json").write_text(json.dumps(fake_lerobot.xlerobot_calibration()), encoding="utf-8")
    built: list[XLeRobotAdapter] = []

    def robot(**settings: Any) -> XLeRobotAdapter:
        made = XLeRobotAdapter(**{"left_port": LEFT_PORT, "right_port": RIGHT_PORT, "robot_id": "my_xlerobot",
                                  "on_exit": "hold", **settings})
        built.append(made)
        return made

    yield types.SimpleNamespace(recorder=recorder, left=buses["left"], right=buses["right"], robot=robot,
                                folder=folder)
    for made in built:
        made.disconnect()


def _connected(robot: XLeRobotAdapter) -> XLeRobotAdapter:
    assert robot.connect() is True
    return robot


def _turned_off(sent: list[Any]) -> list[Any]:
    return [s for s in sent if s.what == "disable_torque" or (s.what == "disconnect" and s.kwargs["disable_torque"])]


def _names(sent: Any) -> set[str]:
    if sent.what.startswith("sync_write"):
        return set(sent.args[0])
    if sent.what.startswith("write ") and sent.what != "write_calibration":
        return {sent.args[0]}
    if sent.what in ("enable_torque", "disable_torque", "write_calibration"):
        return set(sent.args[0])
    return set()


def _touching(sent: list[Any], servos: tuple[str, ...]) -> list[Any]:
    return [s for s in sent if _names(s) & set(servos)]


def _holding(kit: types.SimpleNamespace, *, head: bool = False) -> None:
    kit.left.torque.update(dict.fromkeys(LEFT_ARM, True))
    kit.right.torque.update(dict.fromkeys(RIGHT_ARM + WHEELS, True))
    if head:
        kit.left.torque.update(dict.fromkeys(HEAD, True))


def test_the_row_is_bound_from_a_terminal_only() -> None:
    row = ROBOT_TYPES["xlerobot_omni"]
    assert row.add_by_hand == () and (row.macos, row.linux) == ("by_hand", "by_hand")
    assert row.device_kwargs == ("left_port", "right_port")
    assert (row.kind, row.stop_effect, row.lower, row.preview) == ("base", "holds", None, True)
    assert row.capabilities == ("base", "gripper") and row.maker == "XLeRobot"
    assert row.joints == tuple(f"{side}_{joint}" for side in ("left", "right") for joint in
                               ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"))
    assert row.usb_ids == ROBOT_TYPES["lerobot_lekiwi"].usb_ids          # the family's, none of its own


def test_the_class_is_a_base_with_two_arms_and_never_a_one_arm_base() -> None:
    assert issubclass(XLeRobotAdapter, MobileBimanualRobot)
    assert not issubclass(XLeRobotAdapter, MobileArmRobot)
    assert XLeRobotAdapter.HOLD_NEEDS_THE_PROCESS is False and XLeRobotAdapter.LOWER is None


def test_each_arms_limits_are_the_so101_followers_and_the_base_caps_half_lekiwis() -> None:
    caps = xlerobot_capabilities()
    lo, hi = [lo for lo, _ in JOINT_LIMITS_RAD], [hi for _, hi in JOINT_LIMITS_RAD]
    assert caps["arms"] == {"left": {"joint_limits_lo": lo, "joint_limits_hi": hi},
                            "right": {"joint_limits_lo": lo, "joint_limits_hi": hi}}
    assert caps["joint_limits_lo"] == lo * 2 and caps["joint_limits_hi"] == hi * 2 and caps["dof"] == 10
    assert (MAX_BASE_SPEED_M_S, MAX_VYAW_RAD_S) == (0.1, 0.5) == (LEKIWI_SPEED / 2, LEKIWI_TURN / 2)
    assert (caps["max_base_speed_m_s"], caps["max_vyaw_rad_s"]) == (0.1, 0.5)
    assert XLeRobotAdapter.CAPABILITIES == caps


def test_the_notice_and_the_row_name_the_xlerobot_file_read() -> None:
    notice = (Path(__file__).resolve().parents[2] / "NOTICE").read_text(encoding="utf-8")
    pin = "b017b5e6354bd9f61f4247a920c72622ca0aade0"
    assert "https://github.com/Vector-Wangel/XLeRobot" in notice and pin in notice
    assert "077a83faf06babbcb87ef4828226f37f9112c01c48090a9febce515a9ce93ef1" in notice   # xlerobot.py, read as text
    assert "no code of it is copied" in notice.split("Vector-Wangel/XLeRobot", 1)[1]
    assert pin in ROBOT_TYPES["xlerobot_omni"].limits_source


def test_the_bus_layout_is_xlerobots() -> None:
    assert MOTOR_IDS["left"] == {**{f"left_arm_{m}": i + 1 for i, m in enumerate(fake_lerobot.MOTORS)},
                                 "head_motor_1": 7, "head_motor_2": 8}
    assert MOTOR_IDS["right"] == {**{f"right_arm_{m}": i + 1 for i, m in enumerate(fake_lerobot.MOTORS)},
                                  "base_left_wheel": 7, "base_back_wheel": 8, "base_right_wheel": 9}


def test_the_ports_are_both_needed_and_never_one_board() -> None:
    for bad in ({"left_port": ""}, {"right_port": None}, {"right_port": LEFT_PORT}):
        with pytest.raises(ValueError):
            XLeRobotAdapter(**{"left_port": LEFT_PORT, "right_port": RIGHT_PORT, **bad})


def test_the_end_never_lets_an_arm_go_where_it_is() -> None:
    """An arm turns its torque off only at rest, once measured there, so the single arm's "release" is refused."""
    for bad in ("release", "drop", None):
        with pytest.raises(ValueError, match="on_exit must be 'rest' or 'hold'"):
            XLeRobotAdapter(LEFT_PORT, RIGHT_PORT, on_exit=bad)
    for end in ("rest", "hold"):
        XLeRobotAdapter(LEFT_PORT, RIGHT_PORT, on_exit=end)
    on_exit = typing.get_type_hints(XLeRobotAdapter.__init__)["on_exit"]
    assert typing.get_args(on_exit) == ("rest", "hold")


def test_a_fresh_xlerobot_is_set_up_as_xlerobot_does_and_holds_where_it_is(kit: types.SimpleNamespace) -> None:
    kit.left.modes.update(dict.fromkeys(fake_lerobot.XLEROBOT_IDS["left"], 0))
    kit.right.modes.update(dict.fromkeys(fake_lerobot.XLEROBOT_IDS["right"], 0))      # factory modes
    kit.left.present.update({"left_arm_elbow_flex": 40.0, "head_motor_2": -12.0})
    kit.right.present["right_arm_shoulder_lift"] = -25.0
    _connected(kit.robot())
    assert all(kit.left.torque.values()) and all(kit.right.torque.values())
    assert [kit.right.modes[w] for w in WHEELS] == [1, 1, 1]
    assert all(kit.left.modes[m] == 0 for m in kit.left.modes) and all(kit.right.modes[m] == 0 for m in RIGHT_ARM)
    for bus, servos in ((kit.left, LEFT_ARM + HEAD), (kit.right, RIGHT_ARM)):
        assert all(bus.registers[(m, register)] == value for m in servos for register, value in GAINS.items())
    assert GAINS == {"P_Coefficient": 16, "I_Coefficient": 0, "D_Coefficient": 43}
    assert kit.left.present["left_arm_elbow_flex"] == pytest.approx(40.0, abs=0.1), "the left arm moved at connect"
    assert kit.left.present["head_motor_2"] == pytest.approx(-12.0, abs=0.1), "the head moved at connect"
    assert kit.right.present["right_arm_shoulder_lift"] == pytest.approx(-25.0, abs=0.1)
    assert kit.right.speed == dict.fromkeys(WHEELS, 0)
    assert not _turned_off(kit.recorder.sent)


def test_a_fresh_xlerobot_caps_both_grippers_and_nothing_else(kit: types.SimpleNamespace) -> None:
    _connected(kit.robot())
    caps = {"Max_Torque_Limit": 500, "Protection_Current": 250, "Overload_Torque": 25}
    assert {r: kit.left.registers[("left_arm_gripper", r)] for r in caps} == caps
    assert {r: kit.right.registers[("right_arm_gripper", r)] for r in caps} == caps
    capped = [key for bus in (kit.left, kit.right) for key in bus.registers if key[1] in caps]
    assert {servo for servo, _ in capped} == {"left_arm_gripper", "right_arm_gripper"}


def test_connect_never_turns_torque_off_on_holding_arms_and_writes_no_setting(kit: types.SimpleNamespace) -> None:
    _holding(kit)
    kit.left.torque["left_arm_gripper"] = False
    kit.left.present["left_arm_shoulder_lift"] = -30.0
    robot = _connected(kit.robot())
    sent = kit.recorder.sent
    assert not _turned_off(sent)
    assert not [s for s in sent if s.what in ("write Operating_Mode", "write P_Coefficient", "write D_Coefficient",
                                              "write Lock", "write_calibration")], "a setting was written"
    assert all(kit.left.torque.values()) and all(kit.right.torque.values())
    assert kit.left.present["left_arm_shoulder_lift"] == pytest.approx(-30.0, abs=0.1)
    assert robot.get_joint_positions()[1] == pytest.approx(math.radians(-30.0), abs=1e-3)


def test_a_holding_arm_with_a_head_servo_in_another_mode_is_refused_by_name(
        kit: types.SimpleNamespace, caplog: pytest.LogCaptureFixture) -> None:
    _holding(kit, head=True)
    kit.left.modes["head_motor_2"] = 1
    with caplog.at_level(logging.ERROR):
        assert kit.robot().connect() is False
    assert "head_motor_2's Operating_Mode reads 1, not 0 (position). The left arm holds" in caplog.text
    assert "support both arms, switch the robot off and on" in caplog.text
    assert not _turned_off(kit.recorder.sent)
    assert not [s for s in kit.recorder.sent if s.channel == LEFT and (s.what.startswith("write") or s.moves)]
    assert all(kit.left.torque.values()) and kit.left.open is False


def test_a_refused_holding_right_board_still_stops_its_turning_wheels(
        kit: types.SimpleNamespace, caplog: pytest.LogCaptureFixture) -> None:
    _holding(kit)
    kit.right.speed.update({"base_left_wheel": 300, "base_right_wheel": -300})
    kit.right.modes["base_back_wheel"] = 0
    with caplog.at_level(logging.ERROR):
        assert kit.robot().connect() is False
    assert "base_back_wheel's Operating_Mode reads 0, not 1 (velocity)" in caplog.text
    assert "(the wheels in velocity mode were sent zero speed)" in caplog.text
    stops = [s for s in kit.recorder.sent if s.what == "sync_write Goal_Velocity"]
    assert stops and set(stops[0].args[0]) == {"base_left_wheel", "base_right_wheel"}
    assert kit.right.speed["base_left_wheel"] == kit.right.speed["base_right_wheel"] == 0
    assert not _turned_off(kit.recorder.sent)
    assert not [s for s in kit.recorder.sent if s.what.startswith("write ")], "a setting was written"
    assert kit.left.open is False and not [s for s in kit.recorder.sent if s.channel == LEFT]


def test_a_fresh_left_board_lets_go_only_of_a_head_servo_holding_in_another_mode(kit: types.SimpleNamespace) -> None:
    kit.left.torque["head_motor_1"] = True
    kit.left.modes["head_motor_1"] = 1
    _connected(kit.robot())
    offs = [s for s in kit.recorder.sent if s.what == "disable_torque"]
    assert [(s.channel, tuple(s.args[0])) for s in offs] == [(LEFT, ("head_motor_1",))]
    assert kit.left.modes["head_motor_1"] == 0 and all(kit.left.torque.values())


def test_a_head_found_holding_in_position_mode_is_left_as_it_is(kit: types.SimpleNamespace) -> None:
    kit.left.torque.update(dict.fromkeys(HEAD, True))
    kit.left.present["head_motor_1"] = 15.0
    _connected(kit.robot())
    assert _touching(kit.recorder.sent, HEAD) == []
    assert kit.left.present["head_motor_1"] == 15.0 and all(kit.left.torque[h] for h in HEAD)


def test_a_calibration_written_to_the_limp_servos_keeps_every_servos_entry(kit: types.SimpleNamespace) -> None:
    kit.left.calibrated = kit.right.calibrated = False          # the servos' stored calibration differs from the file
    kit.left.torque.update(dict.fromkeys(HEAD, True))           # the head holds; the arm is limp
    robot = _connected(kit.robot())
    writes = {s.channel: set(s.args[0]) for s in kit.recorder.sent if s.what == "write_calibration"}
    assert writes == {LEFT: set(LEFT_ARM), RIGHT: set(fake_lerobot.XLEROBOT_IDS["right"])}, \
        "only limp servos are written"
    for side in ("left", "right"):
        assert set(robot._arms[side].device.xl_bus.calibration) == set(MOTOR_IDS[side]), \
            f"the {side} bus lost the entries of servos left holding, so they could no longer be read in degrees"


def test_the_head_holds_where_it_is_once_connected(kit: types.SimpleNamespace) -> None:
    kit.left.present.update({"head_motor_1": 21.0, "head_motor_2": -7.0})
    _connected(kit.robot())
    assert all(kit.left.torque[h] for h in HEAD)
    assert kit.left.present["head_motor_1"] == pytest.approx(21.0, abs=0.1)
    assert kit.left.present["head_motor_2"] == pytest.approx(-7.0, abs=0.1)


def test_connect_refuses_without_xlerobots_own_calibration(
        kit: types.SimpleNamespace, caplog: pytest.LogCaptureFixture) -> None:
    (kit.folder / "my_xlerobot.json").unlink()
    with caplog.at_level(logging.ERROR):
        assert kit.robot().connect() is False
    assert COMMAND in caplog.text and "XLeRobot's own tools" in caplog.text
    assert "turns torque off on every servo first, so support both arms" in caplog.text
    assert kit.recorder.sent == []
    assert kit.left.open is False and kit.right.open is False


@pytest.mark.parametrize(("change", "words"), [
    (lambda entries: entries.pop("base_back_wheel"), "no entry for base_back_wheel"),
    (lambda entries: entries.pop("head_motor_1"), "no entry for head_motor_1"),
    (lambda entries: entries["head_motor_1"].update(id=3), "its entry for head_motor_1 names servo 3, not 7"),
    (lambda entries: entries["right_arm_gripper"].update(range_max=3047.5), "is not five whole numbers"),
])
def test_a_calibration_that_is_not_this_xlerobots_is_refused(
        kit: types.SimpleNamespace, caplog: pytest.LogCaptureFixture, change: Any, words: str) -> None:
    entries = fake_lerobot.xlerobot_calibration()
    change(entries)
    (kit.folder / "my_xlerobot.json").write_text(json.dumps(entries), encoding="utf-8")
    with caplog.at_level(logging.ERROR):
        assert kit.robot().connect() is False
    assert words in caplog.text and "is not an XLeRobot calibration" in caplog.text
    assert kit.recorder.sent == []


def test_a_lekiwi_calibration_is_not_an_xlerobot_calibration(
        kit: types.SimpleNamespace, caplog: pytest.LogCaptureFixture) -> None:
    (kit.folder / "my_xlerobot.json").write_text(json.dumps(fake_lerobot.kiwi_calibration()), encoding="utf-8")
    with caplog.at_level(logging.ERROR):
        assert kit.robot().connect() is False
    assert "no entry for left_arm_shoulder_pan" in caplog.text


def test_the_right_board_connects_first_and_a_failure_there_opens_nothing_else(
        kit: types.SimpleNamespace) -> None:
    kit.right.connect_fails = True
    robot = kit.robot()
    assert robot.connect() is False and robot.is_connected() is False
    assert not [s for s in kit.recorder.sent if s.channel == LEFT] and kit.left.open is False


def test_a_left_board_that_fails_leaves_the_right_arm_holding_and_its_wheels_stopped(
        kit: types.SimpleNamespace, caplog: pytest.LogCaptureFixture) -> None:
    kit.left.connect_fails = True
    robot = kit.robot(on_exit="rest")
    with caplog.at_level(logging.ERROR):
        assert robot.connect() is False
    assert "the left board did not connect, so the right arm is let go holding where it is" in caplog.text
    assert not _turned_off(kit.recorder.sent)
    assert all(kit.right.torque.values()) and kit.right.speed == dict.fromkeys(WHEELS, 0)
    assert kit.right.open is False and robot.is_connected() is False
    assert [s.kwargs for s in kit.recorder.sent if s.what == "disconnect"] == [{"disable_torque": False}]


def test_xlerobots_own_setup_never_reaches_a_robot_found_holding(kit: types.SimpleNamespace) -> None:
    """XLeRobot's own configure() turns torque off on both buses, then writes its settings."""
    _holding(kit, head=True)
    kit.right.speed.update({"base_left_wheel": 300, "base_right_wheel": -300})     # as a driver that died left them
    _connected(kit.robot())
    sent = kit.recorder.sent
    allowed = {"connect", "write Goal_Position", "sync_write Goal_Position", "sync_write Goal_Velocity",
               "enable_torque"}
    assert [(s.channel, s.what) for s in sent if s.what not in allowed] == []
    assert not [s for s in sent if s.what == "sync_write Goal_Velocity" and any(s.args[0].values())]
    assert all(kit.left.torque.values()) and all(kit.right.torque.values())
    assert kit.right.speed == dict.fromkeys(WHEELS, 0)


def _lerobot_body_to_wheel_raw(x: float, y: float, theta: float, wheel_radius: float = 0.05,
                               base_radius: float = 0.125, max_raw: int = 3000) -> dict[str, int]:
    """LeRobot 0.7.1's ``LeKiwi._body_to_wheel_raw`` (XLeRobot's has the same numbers), ``theta`` in degrees a
    second, as there."""
    velocity_vector = np.array([x, y, theta * (np.pi / 180.0)])
    angles = np.radians(np.array([240, 0, 120]) - 90)
    m = np.array([[np.cos(a), np.sin(a), base_radius] for a in angles])
    wheel_degps = (m.dot(velocity_vector) / wheel_radius) * (180.0 / np.pi)
    steps_per_deg = 4096.0 / 360.0
    max_raw_computed = max(abs(degps) * steps_per_deg for degps in wheel_degps)
    if max_raw_computed > max_raw:
        wheel_degps = wheel_degps * (max_raw / max_raw_computed)
    raw = [max(-0x8000, min(0x7FFF, int(round(d * steps_per_deg)))) for d in wheel_degps]
    return {"base_left_wheel": raw[0], "base_back_wheel": raw[1], "base_right_wheel": raw[2]}


@pytest.mark.parametrize(("vx", "vy", "vyaw"), [(0.05, 0.0, 0.0), (0.0, -0.07, 0.0), (0.0, 0.0, 0.4),
                                                (-0.06, 0.06, -0.2)])
def test_a_base_speed_gives_lerobots_wheel_speeds_on_the_right_board_only(
        kit: types.SimpleNamespace, vx: float, vy: float, vyaw: float) -> None:
    robot = check_calls(_connected(kit.robot()))
    mark = kit.recorder.mark()
    robot.move_base(vx, vy, vyaw)
    assert kit.right.speed == _lerobot_body_to_wheel_raw(vx, vy, math.degrees(vyaw))
    assert {s.channel for s in kit.recorder.since(mark)} == {RIGHT}
    robot.stop_base()
    assert kit.right.speed == dict.fromkeys(WHEELS, 0)


def test_the_base_caps_refuse_before_the_bus(kit: types.SimpleNamespace) -> None:
    robot = check_calls(_connected(kit.robot()))
    mark = kit.recorder.mark()
    for args in ((0.11, 0.0, 0.0), (0.08, 0.08, 0.0), (0.0, 0.0, 0.51), (0.0, 0.0, -0.51), (0.2, 0.0, 1.0)):
        with pytest.raises(SafetyViolation):
            robot.move_base(*args)
    assert kit.recorder.since(mark) == []


def test_the_tick_stops_the_wheels_half_a_second_after_the_last_call(kit: types.SimpleNamespace) -> None:
    robot = _connected(kit.robot())
    robot.move_base(0.05, 0.0, 0.0)
    started = time.monotonic()
    while any(kit.right.speed.values()):
        assert time.monotonic() - started < 2.0, "the wheels still turn"
        time.sleep(0.02)
    assert 0.4 <= time.monotonic() - started <= 1.0


def test_both_arms_move_together_each_on_its_own_board(kit: types.SimpleNamespace) -> None:
    robot = _connected(kit.robot())
    assert robot.move_joints(NEAR + [-v for v in NEAR]) is True
    assert [kit.left.present[m] for m in LEFT_ARM[:-1]] == pytest.approx([math.degrees(v) for v in NEAR])
    assert [kit.right.present[m] for m in RIGHT_ARM[:-1]] == pytest.approx([-math.degrees(v) for v in NEAR])
    assert robot.gripper_close() is True and robot.gripper_get_widths() == (0.0, 0.0)
    with pytest.raises(ValueError, match="expects 10 values"):
        robot.move_joints(NEAR)


def test_each_arm_alone_through_its_view(kit: types.SimpleNamespace) -> None:
    robot = _connected(kit.robot())
    mark = kit.recorder.mark()
    assert robot.get_left_arm().move_joints(NEAR) is True
    assert {s.channel for s in kit.recorder.motion_since(mark)} == {LEFT}
    assert robot.get_right_arm().gripper_close() is True
    assert robot.gripper_get_widths() == (pytest.approx(0.5), 0.0)
    assert robot.get_left_arm().model_dump()["side"] == "left"


POSE_WORDS = ("move_to_pose moves one arm: use get_left_arm() or get_right_arm(), in the driver's own process only "
              "(with isolate: true, the default, those two give an app each arm's side and joint positions, so it has "
              "no call for one arm alone)")


def test_the_robots_own_move_to_pose_names_one_arm_and_says_where_its_calls_work(kit: types.SimpleNamespace) -> None:
    robot = _connected(kit.robot())
    with pytest.raises(ValueError) as refused:
        robot.move_to_pose((0.1, 0.0, 0.1))
    assert str(refused.value) == POSE_WORDS


def test_what_the_pose_words_say_of_an_isolated_app_holds(kit: types.SimpleNamespace) -> None:
    assert RobotConfig(type="xlerobot_omni").isolate is True
    robot = _connected(kit.robot())
    for side, view in (("left", robot.get_left_arm()), ("right", robot.get_right_arm())):
        answer = decode_response(encode_response(Response(id=1, ok=True, result=view))).result
        assert answer == {"side": side, "joint_positions": pytest.approx(view.get_joint_positions())}
        assert not hasattr(answer, "move_to_pose")


def test_teleop_gives_each_arm_its_half_and_its_grip(kit: types.SimpleNamespace) -> None:
    robot = _connected(kit.robot())
    assert robot.send_teleop_action(NEAR * 2, (0.2, 0.8)) is True
    assert kit.left.present["left_arm_gripper"] == pytest.approx(20.0)
    assert kit.right.present["right_arm_gripper"] == pytest.approx(80.0)


def test_the_telemetry_has_ten_joints_and_reads_the_head(kit: types.SimpleNamespace) -> None:
    kit.left.present.update({"head_motor_1": 20.0, "head_motor_2": -10.0})
    robot = _connected(kit.robot())
    frame = robot.get_telemetry()
    assert len(frame.joints) == 10 and frame.robot == "xlerobot_omni"
    assert frame.extra is not None
    assert frame.extra["head_motor_1_rad"] == pytest.approx(math.radians(20.0), abs=1e-3)
    assert frame.extra["head_motor_2_rad"] == pytest.approx(math.radians(-10.0), abs=1e-3)
    assert frame.extra["supply_v"] == 12.1 and frame.extra["max_temp_c"] == 31.0
    assert robot.get_telemetry().extra is None                       # about once a second


def test_a_head_read_that_fails_gives_no_reading_never_zeros(kit: types.SimpleNamespace) -> None:
    robot = _connected(kit.robot())
    del kit.left.present["head_motor_1"]                              # the servo stops answering
    frame = robot.get_telemetry()
    assert frame.extra is not None and "head_motor_1_rad" not in frame.extra
    assert "head_motor_2_rad" not in frame.extra


def test_a_stop_zeroes_the_wheels_before_it_freezes_both_arms(kit: types.SimpleNamespace) -> None:
    robot = _connected(kit.robot())
    robot.move_base(0.05, 0.0, 0.0)
    mark = kit.recorder.mark()
    robot.emergency_stop()
    sent = [(s.channel, s.what) for s in kit.recorder.since(mark)]
    assert sent[0] == (RIGHT, "sync_write Goal_Velocity")
    assert set(sent[1:]) == {(LEFT, "sync_write Goal_Position"), (RIGHT, "sync_write Goal_Position")}
    assert kit.right.speed == dict.fromkeys(WHEELS, 0)


def test_a_stop_ends_a_move_of_both_arms_and_turns_nothing_off(kit: types.SimpleNamespace) -> None:
    robot = _connected(kit.robot())
    out: dict[str, Any] = {}
    thread = threading.Thread(target=lambda: out.setdefault("moved", robot.move_joints([0.3, 0, 0, 0, 0] * 2, 0.05)))
    thread.start()
    time.sleep(0.3)
    robot.emergency_stop()
    thread.join(3.0)
    assert out == {"moved": False}
    mark = kit.recorder.mark()
    time.sleep(0.1)
    kit.recorder.assert_still_since(mark)
    assert not _turned_off(kit.recorder.sent)
    assert all(kit.left.torque.values()) and all(kit.right.torque.values())


def test_the_stop_line_says_the_arms_hold_only_while_the_power_station_has_charge(
        kit: types.SimpleNamespace, caplog: pytest.LogCaptureFixture) -> None:
    robot = _connected(kit.robot())
    with caplog.at_level(logging.WARNING):
        robot.emergency_stop()
    line = stop_line(True, {"left": None, "right": None})
    assert line in caplog.text
    assert line == ("XLeRobot stopped: the wheels were sent zero speed; the left arm holds where it is; the right "
                    f"arm holds where it is. The head holds where it is. {POWER_WORDS}")
    assert POWER_WORDS == "Its arms hold only while the power station has charge."


def test_the_stop_line_never_says_more_than_was_sent() -> None:
    assert "may keep turning, so cut the robot's power" in stop_line(False, {"left": None})
    assert "no wheel stop went out" in stop_line(None, {"left": None})
    assert "the right arm's freeze failed (no answer), so whether it holds can't be told" in \
        stop_line(True, {"right": "no answer"})


def test_after_a_stop_the_end_of_the_app_holds_both_arms_the_head_and_the_wheels(
        kit: types.SimpleNamespace, caplog: pytest.LogCaptureFixture) -> None:
    robot = _connected(kit.robot(on_exit="rest"))
    robot.emergency_stop()
    mark = kit.recorder.mark()
    with caplog.at_level(logging.WARNING):
        robot.disconnect()
    assert not _turned_off(kit.recorder.since(mark))
    assert not kit.recorder.motion_since(mark)
    assert all(kit.left.torque.values()) and all(kit.right.torque.values())
    assert robot.exit_effect == "hold"
    assert end_line(True, {"left": "hold", "right": "hold"}) in caplog.text
    assert HEAD_WORDS in caplog.text and POWER_WORDS in caplog.text


def test_the_latch_holds_the_arms_and_the_base(kit: types.SimpleNamespace) -> None:
    robot = _connected(kit.robot(on_exit="rest"))
    robot._stop_and_latch()
    mark = kit.recorder.mark()
    assert robot.move_joints(NEAR * 2) is False
    assert robot.get_left_arm().move_joints(NEAR) is False
    robot.move_base(0.05, 0.0, 0.0)
    assert robot.navigate_to(0.3, 0.0) is False
    robot.disconnect()
    assert not kit.recorder.motion_since(mark)
    assert not _turned_off(kit.recorder.since(mark))
    assert robot.connect() is False


def test_a_stop_between_the_robots_read_and_an_arms_ends_the_move(kit: types.SimpleNamespace) -> None:
    robot = _connected(kit.robot())
    count = robot._stops
    robot.emergency_stop()
    mark = kit.recorder.mark()
    arm = robot._arms["left"]
    assert arm.since(count, arm.move_joints, [0.3, 0, 0, 0, 0], 0.05) is False
    assert not kit.recorder.motion_since(mark)


def test_the_head_is_never_moved_or_let_go_after_connect(kit: types.SimpleNamespace) -> None:
    robot = _connected(kit.robot(on_exit="rest"))
    mark = kit.recorder.mark()
    robot.move_joints(NEAR * 2)
    robot.get_left_arm().move_joints([-v for v in NEAR])
    robot.send_teleop_action(NEAR * 2, 0.5)
    robot.gripper_open()
    robot.move_base(0.05, 0.0, 0.0)
    robot.get_telemetry()
    robot.emergency_stop()
    robot.move_joints([0.0] * 10)
    robot.disconnect()
    assert _touching(kit.recorder.since(mark), HEAD) == []
    assert all(kit.left.torque[h] for h in HEAD)


def test_at_the_end_the_wheels_stop_then_each_arm_folds_and_only_the_arms_let_go(
        kit: types.SimpleNamespace, caplog: pytest.LogCaptureFixture) -> None:
    robot = _connected(kit.robot(on_exit="rest"))
    robot.move_base(0.05, 0.0, 0.0)
    mark = kit.recorder.mark()
    with caplog.at_level(logging.WARNING):
        robot.disconnect()
    sent = kit.recorder.since(mark)
    assert (sent[0].channel, sent[0].what) == (RIGHT, "sync_write Goal_Velocity") and not any(sent[0].args[0].values())
    offs = [s for s in sent if s.what == "disable_torque"]
    assert sorted((s.channel, tuple(sorted(s.args[0]))) for s in offs) == [
        (LEFT, tuple(sorted(LEFT_ARM))), (RIGHT, tuple(sorted(RIGHT_ARM)))], "a head or wheel servo let go"
    for channel in (LEFT, RIGHT):
        whats = [s.what for s in sent if s.channel == channel]
        assert whats.index("sync_write Goal_Position") < whats.index("disable_torque")
    assert sorted(s.kwargs["disable_torque"] for s in sent if s.what == "disconnect") == [False, False]
    assert all(kit.right.torque[w] for w in WHEELS) and all(kit.left.torque[h] for h in HEAD)
    assert not any(kit.left.torque[m] for m in LEFT_ARM) and not any(kit.right.torque[m] for m in RIGHT_ARM)
    assert kit.left.present["left_arm_elbow_flex"] == pytest.approx(94.0, abs=0.5)
    assert kit.right.present["right_arm_elbow_flex"] == pytest.approx(94.0, abs=0.5)
    assert robot.exit_effect == "rest"
    assert end_line(True, {"left": "rest", "right": "rest"}) in caplog.text and HEAD_WORDS in caplog.text


def test_the_end_line_says_how_long_an_arm_holds_only_while_one_may() -> None:
    assert POWER_WORDS not in end_line(True, {"left": "rest", "right": "rest"})
    for effects in ({"left": "rest", "right": "hold"}, {"left": "unreachable", "right": "rest"},
                    {"left": None, "right": "rest"}):
        assert POWER_WORDS in end_line(True, effects) and HEAD_WORDS in end_line(True, effects)
    assert "the left arm doesn't answer, so whether it holds can't be told" in end_line(True, {"left": "unreachable"})


def test_the_end_line_never_says_more_than_was_sent() -> None:
    effects = {"left": "rest", "right": "rest"}
    assert end_line(True, effects).startswith("XLeRobot: the wheels are stopped, their torque on; the left arm")
    assert "the wheels' stop did not go out: they may keep turning, so cut the robot's power" in \
        end_line(False, effects)
    assert "no wheel stop went out: if the wheels turn, cut the robot's power" in end_line(None, effects)
    assert "the wheels are stopped" not in end_line(False, effects) + end_line(None, effects)


@pytest.mark.parametrize("pulled", ["before the end", "between the end's two wheel stops"])
def test_an_end_whose_wheel_stop_did_not_go_out_never_says_the_wheels_are_stopped(
        kit: types.SimpleNamespace, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch,
        pulled: str) -> None:
    robot = _connected(kit.robot(on_exit="rest"))
    robot.move_base(0.05, 0.0, 0.0)
    turning = dict(kit.right.speed)
    if pulled == "before the end":
        kit.right.cable_out = True      # every read and write on the right board fails; its port still reads open
    else:
        stop = robot._do_stop_base      # the class's stop at the end goes out, then the board's own stop fails

        def stop_then_pull() -> None:
            stop()
            kit.right.cable_out = True
        monkeypatch.setattr(robot, "_do_stop_base", stop_then_pull)
    with caplog.at_level(logging.WARNING):
        robot.disconnect()
    if pulled == "before the end":
        assert kit.right.speed == turning and any(turning.values()), "the stand-in's wheels keep their last speed"
    assert "the wheels are stopped" not in caplog.text
    assert end_line(False, {"left": "rest", "right": "unreachable"}) in caplog.text


def _probe(servos: dict[int, FakeServo]) -> so101.ProbeResult:
    port = FakeFeetechPort(servos)
    result = so101.probe("/dev/cu.usbmodem-xlerobot", open_serial=lambda *_: port)
    assert all(r.instruction in (1, 2) for r in port.requests), "the probe wrote to a servo"
    return result


def test_neither_xlerobot_board_is_offered_as_an_so101_arm() -> None:
    left = _probe({**follower(), 7: FakeServo(), 8: FakeServo()})             # the left arm and the head
    right = _probe({**follower(), **{i: FakeServo() for i in (7, 8, 9)}})     # the right arm and the wheels
    assert (left.ok, left.reason, left.wheels) == (False, "not_so101", (7, 8))
    assert (right.ok, right.reason, right.wheels) == (False, "not_so101", (7, 8, 9))


def test_a_board_another_program_holds_is_refused_before_its_bus_opens(
        kit: types.SimpleNamespace, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    """lerobot 0.7's bus sets TIOCEXCL at its open, which would lock the other program out: it is never opened."""
    from monorobot.detect.holders import Holder
    from monorobot.hal.adapters.hf_so101 import follower as follower_module

    monkeypatch.setattr(follower_module, "port_holders",
                        lambda port: [Holder(4242, "screen")] if port == LEFT_PORT else [])
    with caplog.at_level(logging.ERROR):
        assert kit.robot().connect() is False
    assert f"Another program is using {LEFT_PORT}: screen (pid 4242)" in caplog.text
    assert not [s for s in kit.recorder.sent if s.channel == LEFT and s.what == "connect"]
    assert kit.left.open is False and kit.right.open is False

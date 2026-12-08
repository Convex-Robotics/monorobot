"""The two-arm SO-101 sets, two followers or two leaders on their own ports, on the LeRobot 0.6.1 stand-in."""

from __future__ import annotations

import math
import threading
import time
import types
from pathlib import Path
from typing import Any

import pytest

from monorobot.hal.adapters.hf_so101 import SO101BimanualAdapter, SO101BimanualLeaderAdapter
from monorobot.hal.adapters.hf_so101.bimanual import pair_exit_effect
from monorobot.hal.adapters.hf_so101.follower import ARM_MOTOR_NAMES, JOINT_LIMITS_RAD, SO101FollowerAdapter
from monorobot.hal.base import TorqueMode
from monorobot.hal.rpc_protocol import Response, decode_response, encode_response
from monorobot.hal.safety import SafetyViolation, check_calls
from monorobot.sdk.app_config import RobotConfig
from monorobot.sdk.teleop import TeleopBridge
from tests.robots import fake_lerobot
from tests.robots.record import Recorder

pytestmark = pytest.mark.unit

LEFT, RIGHT = "/dev/fake-so-left", "/dev/fake-so-right"
LEADER_LEFT, LEADER_RIGHT = "/dev/fake-leader-left", "/dev/fake-leader-right"
# Inside the limits; at speed 0.05 a move there takes seconds.
FAR = [1.5, 1.5, -1.5, 1.5, 2.5]
NEAR = [0.02, -0.02, 0.03, 0.01, -0.01]


@pytest.fixture
def kit(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> types.SimpleNamespace:
    recorder = Recorder(fake_lerobot.moves)
    arms = {port: fake_lerobot.new_arm(recorder) for port in (LEFT, RIGHT, LEADER_LEFT, LEADER_RIGHT)}
    fake_lerobot.install(monkeypatch, arms[LEFT], by_port=arms)
    for name in ("HF_LEROBOT_HOME", "HF_HOME", "XDG_CACHE_HOME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HF_LEROBOT_CALIBRATION", str(tmp_path / "calibration"))
    calibration = tmp_path / "arm.json"
    calibration.write_text("{}", encoding="utf-8")
    built: list[Any] = []

    def pair(**settings: Any) -> SO101BimanualAdapter:
        robot = SO101BimanualAdapter(**{"left_port": LEFT, "right_port": RIGHT, "on_exit": "hold",
                                        "left_calibration_path": str(calibration),
                                        "right_calibration_path": str(calibration), **settings})
        built.append(robot)
        return robot

    def leaders(**settings: Any) -> SO101BimanualLeaderAdapter:
        robot = SO101BimanualLeaderAdapter(**{"left_port": LEADER_LEFT, "right_port": LEADER_RIGHT, "on_exit": "hold",
                                              "left_calibration_path": str(calibration),
                                              "right_calibration_path": str(calibration), **settings})
        built.append(robot)
        return robot

    yield types.SimpleNamespace(recorder=recorder, arms=arms, pair=pair, leaders=leaders, tmp_path=tmp_path)
    for robot in built:
        robot.disconnect()


def _connected(robot: Any) -> Any:
    assert robot.connect() is True
    return robot


def _torque_off_calls(recorder: Recorder, since: int = 0) -> list[Any]:
    return [s for s in recorder.since(since)
            if s.what == "disable_torque" or (s.what == "disconnect" and s.kwargs.get("disable_torque"))]


def test_both_ports_are_needed_and_must_differ(kit: types.SimpleNamespace, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no left_port set"):
        kit.pair(left_port="")
    with pytest.raises(ValueError, match="no right_port set"):
        kit.pair(right_port=None)
    with pytest.raises(ValueError, match="each arm needs its own board"):
        kit.pair(right_port=LEFT)
    device = tmp_path / "ttyACM0"
    device.write_text("", encoding="utf-8")
    link = tmp_path / "so101-left"
    link.symlink_to(device)
    with pytest.raises(ValueError, match="each arm needs its own board"):
        kit.pair(left_port=str(link), right_port=str(device))
    with pytest.raises(ValueError, match="each arm needs its own board"):
        kit.leaders(left_port=str(link), right_port=str(device))


def test_each_arm_has_its_own_calibration_id(kit: types.SimpleNamespace) -> None:
    robot = kit.pair()
    assert [robot._arms[side]._robot_id for side in ("left", "right")] == [
        "hf_so101_bimanual_left", "hf_so101_bimanual_right"]
    assert all(arm._cache_calibration_path().parent.name == "so_follower" for arm in robot._arms.values())
    assert kit.leaders()._arms["right"]._robot_id == "hf_so101_bimanual_leader_right"


def test_a_right_arm_that_does_not_connect_leaves_the_left_disconnected_holding(kit: types.SimpleNamespace) -> None:
    kit.arms[RIGHT].connect_fails = True
    robot = kit.pair(on_exit="rest")
    assert robot.connect() is False
    assert robot.is_connected() is False
    assert kit.arms[LEFT].open is False and kit.arms[RIGHT].open is False
    sent = kit.recorder.sent
    configured = max(i for i, s in enumerate(sent) if s.what == "configure")
    after = sent[configured + 1:]
    assert not [s for s in after if s.what == "disable_torque"], "the left arm was let go of"
    assert [s.kwargs for s in after if s.what == "disconnect"] == [{"disable_torque": False}]
    assert not [s for s in after if s.moves], "a failed connect moved an arm"
    assert all(kit.arms[LEFT].torque.values())
    assert robot._arms["left"]._on_exit == "rest"


def test_a_left_arm_that_does_not_connect_opens_nothing_on_the_right(kit: types.SimpleNamespace) -> None:
    kit.arms[LEFT].connect_fails = True
    robot = kit.pair()
    assert robot.connect() is False
    assert kit.arms[RIGHT].open is False


def test_each_arm_is_declared_with_the_single_arms_limits() -> None:
    caps = SO101BimanualAdapter.CAPABILITIES
    lo, hi = [lo for lo, _ in JOINT_LIMITS_RAD], [hi for _, hi in JOINT_LIMITS_RAD]
    assert caps["dof"] == 10
    for side in ("left", "right"):
        assert caps["arms"][side] == {"joint_limits_lo": lo, "joint_limits_hi": hi}
    assert caps["joint_limits_lo"] == lo * 2 and caps["joint_limits_hi"] == hi * 2
    assert SO101FollowerAdapter.CAPABILITIES["joint_limits_lo"] == lo


def test_each_arm_is_checked_against_its_own_limits(kit: types.SimpleNamespace) -> None:
    robot = check_calls(_connected(kit.pair()))
    past = JOINT_LIMITS_RAD[2][1] + math.radians(1.0)
    mark = kit.recorder.mark()
    with pytest.raises(SafetyViolation, match="Joint 2 "):
        robot.get_right_arm().move_joints([0.0, 0.0, past, 0.0, 0.0])
    with pytest.raises(SafetyViolation, match="Joint 7 "):
        robot.move_joints([0.0] * 7 + [past, 0.0, 0.0])
    assert kit.recorder.motion_since(mark) == []


def test_a_move_takes_ten_values_and_moves_each_arm_its_half(kit: types.SimpleNamespace) -> None:
    robot = _connected(kit.pair())
    with pytest.raises(ValueError, match="expects 10 values"):
        robot.move_joints(NEAR)
    right = [-v for v in NEAR]
    assert robot.move_joints(NEAR + right) is True
    for port, half in ((LEFT, NEAR), (RIGHT, right)):
        assert [kit.arms[port].present[m] for m in ARM_MOTOR_NAMES] == pytest.approx([math.degrees(v) for v in half])
    assert robot.get_joint_positions() == pytest.approx(NEAR + right)
    assert len(robot.get_telemetry().joints) == 10


def test_both_arms_move_together(kit: types.SimpleNamespace) -> None:
    robot = _connected(kit.pair())
    started = time.monotonic()
    assert robot.move_joints([0.3, 0.0, 0.0, 0.0, 0.0] * 2, speed=0.2) is True
    took = time.monotonic() - started
    one = time.monotonic()
    assert robot.get_left_arm().move_joints([0.0] * 5, speed=0.2) is True
    alone = time.monotonic() - one
    assert took < 1.6 * alone, f"two arms took {took:.2f} s, one alone {alone:.2f} s: not together"


POSE_WORDS = ("move_to_pose moves one arm: use get_left_arm() or get_right_arm(), in the driver's own process only "
              "(with isolate: true, the default, those two give an app each arm's side and joint positions, so it has "
              "no call for one arm alone)")


def test_the_pairs_own_move_to_pose_names_one_arm_and_says_where_its_calls_work(kit: types.SimpleNamespace) -> None:
    robot = _connected(kit.pair())
    with pytest.raises(ValueError) as refused:
        robot.move_to_pose((0.2, 0.0, 0.1))
    assert str(refused.value) == POSE_WORDS


def test_what_the_pose_words_say_of_an_isolated_app_holds(kit: types.SimpleNamespace) -> None:
    assert RobotConfig(type="hf_so101_bimanual").isolate is True
    robot = _connected(kit.pair())
    for side, view in (("left", robot.get_left_arm()), ("right", robot.get_right_arm())):
        answer = decode_response(encode_response(Response(id=1, ok=True, result=view))).result
        assert answer == {"side": side, "joint_positions": pytest.approx(view.get_joint_positions())}
        assert not hasattr(answer, "move_to_pose")


def test_a_view_moves_only_its_arm(kit: types.SimpleNamespace) -> None:
    robot = _connected(kit.pair())
    before = dict(kit.arms[RIGHT].present)
    assert robot.get_left_arm().move_joints(NEAR) is True
    assert kit.arms[RIGHT].present == before
    assert robot.get_left_arm().model_dump()["side"] == "left"


def test_a_stop_freezes_both_arms_and_never_turns_torque_off(kit: types.SimpleNamespace) -> None:
    robot = _connected(kit.pair())
    connected = kit.recorder.mark()
    out: dict[str, Any] = {}
    thread = threading.Thread(target=lambda: out.setdefault("moved", robot.move_joints(FAR * 2, speed=0.05)))
    thread.start()
    time.sleep(0.4)
    robot.emergency_stop()
    thread.join(3.0)
    assert not thread.is_alive() and out == {"moved": False}
    mark = kit.recorder.mark()
    time.sleep(0.2)
    assert kit.recorder.motion_since(mark) == [], "a goal went out after the stop"
    assert not _torque_off_calls(kit.recorder, connected)
    assert all(kit.arms[LEFT].torque.values()) and all(kit.arms[RIGHT].torque.values())
    robot.disconnect()
    assert not _torque_off_calls(kit.recorder, connected), "the end of the app let an arm go after a stop"
    assert robot.exit_effect == "hold"


def test_a_stop_between_the_pairs_read_and_the_arms_ends_both_moves(kit: types.SimpleNamespace) -> None:
    robot = _connected(kit.pair())
    count = robot._stops.count
    robot.emergency_stop()
    mark = kit.recorder.mark()
    moved = robot._both(count, dict.fromkeys(("left", "right"), lambda arm: arm.move_joints(FAR, speed=0.05)))
    assert moved is False
    assert kit.recorder.motion_since(mark) == []


def test_the_latch_holds_both_arms_and_their_views(kit: types.SimpleNamespace) -> None:
    robot = _connected(kit.pair(on_exit="rest"))
    robot._stop_and_latch()
    mark = kit.recorder.mark()
    assert robot.move_joints(NEAR * 2) is False
    assert robot.get_right_arm().move_joints(NEAR) is False
    assert robot.gripper_close() is False
    robot.disconnect()
    assert kit.recorder.motion_since(mark) == []
    assert not _torque_off_calls(kit.recorder, mark)


def test_a_stop_is_safe_before_connect_and_after_disconnect(kit: types.SimpleNamespace) -> None:
    robot = kit.pair()
    robot.emergency_stop()
    _connected(robot).disconnect()
    robot.emergency_stop()


def test_at_the_end_each_arm_turns_torque_off_only_at_rest(kit: types.SimpleNamespace) -> None:
    robot = _connected(kit.pair(on_exit="rest"))
    robot._arms["right"]._move_to_rest = lambda stop_count: False
    mark = kit.recorder.mark()
    robot.disconnect()
    closes = {s.kwargs["disable_torque"] for s in kit.recorder.since(mark) if s.what == "disconnect"}
    assert closes == {True, False}
    assert not any(kit.arms[LEFT].torque.values()), "the left arm, at rest, kept its torque on"
    assert all(kit.arms[RIGHT].torque.values()), "the right arm, short of rest, was let go of"
    assert robot.exit_effect == "hold"


def test_at_the_end_both_arms_fold_to_rest(kit: types.SimpleNamespace) -> None:
    robot = _connected(kit.pair(on_exit="rest"))
    robot.disconnect()
    for port in (LEFT, RIGHT):
        assert kit.arms[port].present["elbow_flex"] == pytest.approx(94.0, abs=0.5)
        assert not any(kit.arms[port].torque.values())
    assert robot.exit_effect == "rest"


def test_the_pairs_exit_effect_is_its_worst_arms() -> None:
    assert pair_exit_effect(["rest", "rest"]) == "rest"
    assert pair_exit_effect(["rest", "hold"]) == "hold"
    assert pair_exit_effect(["hold", None]) is None
    assert pair_exit_effect(["unreachable", None]) == "unreachable"


def test_the_grippers_act_on_both_and_read_each(kit: types.SimpleNamespace) -> None:
    robot = _connected(kit.pair())
    assert robot.gripper_close() is True
    assert robot.gripper_get_widths() == (0.0, 0.0)
    assert robot.gripper_open() is True
    assert robot.gripper_get_widths() == (1.0, 1.0)


def test_teleop_sends_each_arm_its_half_and_its_grip(kit: types.SimpleNamespace) -> None:
    robot = _connected(kit.pair())
    right = [-v for v in NEAR]
    assert robot.send_teleop_action(NEAR + right, (0.2, 0.8)) is True
    assert kit.arms[LEFT].present["gripper"] == pytest.approx(20.0)
    assert kit.arms[RIGHT].present["gripper"] == pytest.approx(80.0)
    assert kit.arms[RIGHT].present["shoulder_pan"] == pytest.approx(math.degrees(right[0]))
    assert robot.send_teleop_action(NEAR + right, 0.5) is True
    assert robot.gripper_get_widths() == (0.5, 0.5)
    with pytest.raises(ValueError, match="one number, or two"):
        robot.send_teleop_action(NEAR + right, (0.1, 0.2, 0.3))


def test_the_bridge_mirrors_two_leaders_onto_two_followers(kit: types.SimpleNamespace) -> None:
    followers = _connected(kit.pair())
    leaders = _connected(kit.leaders())
    kit.arms[LEADER_LEFT].present["gripper"] = 10.0
    kit.arms[LEADER_RIGHT].present["gripper"] = 90.0
    kit.arms[LEADER_RIGHT].present["elbow_flex"] = 2.0
    bridge = TeleopBridge(leaders, followers)
    for _ in range(200):
        bridge.step(rate_hz=60.0)
    assert followers.gripper_get_widths() == pytest.approx((0.1, 0.9), abs=0.02)
    assert kit.arms[RIGHT].present["elbow_flex"] == pytest.approx(2.0, abs=0.1)


def test_the_leader_sets_stop_turns_torque_off_on_both(kit: types.SimpleNamespace) -> None:
    leaders = _connected(kit.leaders(initial_torque_mode="hold"))
    assert leaders.torque_mode is TorqueMode.HOLD
    assert all(kit.arms[LEADER_LEFT].torque.values()) and all(kit.arms[LEADER_RIGHT].torque.values())
    leaders.emergency_stop()
    assert not any(kit.arms[LEADER_LEFT].torque.values())
    assert not any(kit.arms[LEADER_RIGHT].torque.values())
    assert leaders.torque_mode is TorqueMode.OFF


def test_the_leader_set_reads_ten_joints_and_two_grippers(kit: types.SimpleNamespace) -> None:
    leaders = _connected(kit.leaders())
    kit.arms[LEADER_LEFT].present["gripper"] = 30.0
    assert len(leaders.get_joint_positions()) == 10
    assert leaders.gripper_get_widths() == (pytest.approx(0.3), pytest.approx(0.5))
    assert leaders.torque_mode is TorqueMode.OFF
    from monorobot.hal.base import UnsupportedTorqueModeError

    with pytest.raises(UnsupportedTorqueModeError):
        leaders.move_joints(NEAR * 2)


def test_a_leader_set_whose_arms_disagree_reads_off(kit: types.SimpleNamespace) -> None:
    leaders = _connected(kit.leaders())
    leaders._arms["left"].set_torque_mode("hold")
    assert leaders.torque_mode is TorqueMode.OFF
    assert leaders.set_torque_mode("hold") is True
    assert leaders.torque_mode is TorqueMode.HOLD

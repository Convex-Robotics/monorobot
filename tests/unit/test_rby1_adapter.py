"""The RB-Y1 A and M driver on the stand-in for rby1-sdk 0.10.1."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from monorobot.detect.types import ROBOT_TYPES
from monorobot.hal.adapters.rainbow_rby1 import RBY1AAdapter, RBY1MAdapter
from monorobot.hal.adapters.rainbow_rby1 import adapter as rby1
from monorobot.hal.safety import SafetyMonitor, SafetyViolation, check_calls
from tests.robots import fake_rby1
from tests.robots.fake_sdk import install_modules
from tests.robots.limits import ONE_DEGREE, read_urdf_limits
from tests.robots.record import Recorder
from tests.robots.urdf_chain import UrdfChain

pytestmark = pytest.mark.unit

DESCRIPTION = Path(rby1.__file__).parent / "description"
COMMIT = "300a585c297d1bdf8554312c3a1659610a9823f5"
CLASSES = {"A": RBY1AAdapter, "M": RBY1MAdapter}
LEFT = [f"left_arm_{i}" for i in range(7)]
RIGHT = [f"right_arm_{i}" for i in range(7)]
TARGET = [0.25, 0.25, 0.05, -0.9, 0.05, 0.6, 0.05]
RIGHT_TARGET = [0.25, -0.25, 0.05, -0.9, 0.05, 0.6, 0.05]
# Every model file of the maker's SDK at the commit, per model (upstream name, vendored name).
FILES = {
    "A": [("models/rby1a/urdf/model_v1.0.urdf", "rby1a_v1.0_joints.urdf"),
          ("models/rby1a/urdf/model_v1.1.urdf", "rby1a_v1.1_joints.urdf"),
          ("models/rby1a/urdf/model_v1.2.urdf", "rby1a_v1.2_joints.urdf")],
    "M": [("models/rby1m/urdf/model_v1.0.urdf", "rby1m_v1.0_joints.urdf"),
          ("models/rby1m/urdf/model_v1.1.urdf", "rby1m_v1.1_joints.urdf"),
          ("models/rby1m/urdf/model_v1.2.urdf", "rby1m_v1.2_joints.urdf"),
          ("models/rby1m/urdf/model_v1.3.urdf", "rby1m_v1.3_joints.urdf")],
}


class Robot:
    def __init__(self, fake: fake_rby1.FakeRBY1, adapter: Any, recorder: Recorder) -> None:
        self.fake, self.adapter, self.recorder = fake, adapter, recorder


@pytest.fixture(params=["A", "M"])
def model(request: pytest.FixtureRequest) -> str:
    return request.param


def _make(monkeypatch: pytest.MonkeyPatch, model: str, **fake_kwargs: Any) -> Robot:
    recorder = Recorder(fake_rby1.moves)
    fake = fake_rby1.FakeRBY1(recorder, model=model, **fake_kwargs)
    install_modules(monkeypatch, fake_rby1.modules(fake))
    return Robot(fake, CLASSES[model](host="192.168.30.1"), recorder)


@pytest.fixture
def robot(monkeypatch: pytest.MonkeyPatch, model: str) -> Iterator[Robot]:
    made = _make(monkeypatch, model)
    assert made.adapter.connect() is True
    try:
        yield made
    finally:
        made.adapter.disconnect()
        made.fake.release()
        made.fake.assert_clean()


def _wait_for(test: Any, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while not test():
        assert time.monotonic() < deadline, "it did not happen in time"
        time.sleep(0.01)


@pytest.mark.parametrize(("change", "words"), [
    ({"powered": False}, "power is off"),
    ({"servo": False}, "servos are off"),
    ({"manager": fake_rby1.ManagerState.Idle}, "control manager is Idle"),
    ({"manager": fake_rby1.ManagerState.MajorFault}, "control manager is MajorFault"),
    ({"unlimited": True}, "limits off"),
])
def test_connect_refuses_an_unready_robot_and_sends_nothing(monkeypatch: pytest.MonkeyPatch, model: str,
                                                            caplog: pytest.LogCaptureFixture,
                                                            change: dict[str, Any], words: str) -> None:
    made = _make(monkeypatch, model)
    for key, value in change.items():
        setattr(made.fake, key, value)
    assert made.adapter.connect() is False
    assert made.adapter.is_connected() is False
    assert words in caplog.text
    if "unlimited" not in change:
        assert "owner's checklist" in caplog.text
    assert made.fake.sent == []
    made.fake.assert_clean()
    assert made.fake.connected is False      # the session it opened is closed again


def test_connect_refuses_the_other_model(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    recorder = Recorder(fake_rby1.moves)
    fake = fake_rby1.FakeRBY1(recorder, model="M")
    install_modules(monkeypatch, fake_rby1.modules(fake))
    adapter = RBY1AAdapter(host="192.168.30.1")
    assert adapter.connect() is False
    assert "this is an RB-Y1 M, not an RB-Y1 A" in caplog.text
    assert fake.sent == []


def test_connect_asks_for_its_own_model_on_the_fixed_port(robot: Robot) -> None:
    created = [s for s in robot.recorder.sent if s.what == "create_robot"]
    assert created[0].args == ("192.168.30.1:50051", robot.fake.model.lower())


def test_connect_changes_nothing_on_the_robot(monkeypatch: pytest.MonkeyPatch, model: str) -> None:
    made = _make(monkeypatch, model)
    assert made.adapter.connect() is True
    assert [s.what for s in made.recorder.sent] == ["create_robot", "connect"]
    assert made.fake.sent == []
    made.adapter.disconnect()
    made.fake.assert_clean()


def test_a_robot_that_does_not_answer_fails_in_words(monkeypatch: pytest.MonkeyPatch, model: str,
                                                     caplog: pytest.LogCaptureFixture) -> None:
    made = _make(monkeypatch, model)
    made.fake.refuse = True
    assert made.adapter.connect() is False
    assert "no answer on port 50051" in caplog.text


def test_without_the_sdk_connect_says_where_it_has_wheels(monkeypatch: pytest.MonkeyPatch,
                                                          caplog: pytest.LogCaptureFixture) -> None:
    adapter = RBY1AAdapter(host="192.168.30.1")

    def missing() -> Any:
        raise ImportError("No module named 'rby1_sdk'")

    monkeypatch.setattr(adapter, "_import_sdk", missing)
    assert adapter.connect() is False
    assert "macOS 14 or later on Apple silicon" in caplog.text and "Python 3.12 or 3.13" in caplog.text


def test_connect_logs_the_joints_with_a_brake(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
                                              model: str) -> None:
    caplog.set_level("INFO")
    made = _make(monkeypatch, model)
    assert made.adapter.connect() is True
    assert "joints with a brake: torso_0, torso_1" in caplog.text
    assert made.adapter.get_robot_state()["joints_with_brakes"] == [f"torso_{i}" for i in range(6)]
    made.adapter.disconnect()


@pytest.mark.parametrize("host", ["", "  ", None, 7, "192.168.30.1:50051"])
def test_a_host_is_given_with_no_port(host: Any) -> None:
    with pytest.raises(ValueError, match="address as host"):
        RBY1AAdapter(host=host)


@pytest.mark.parametrize(("name", "letter"), [("A", "A"), ("m", "M"), ("RBY1_A", "A"), ("RB-Y1 M", "M"),
                                              ("rby1-ub", "UB"), ("", None), (None, None), ("B", None)])
def test_the_model_name_is_read_in_its_forms(name: Any, letter: str | None) -> None:
    assert rby1.model_letter(name) == letter


@pytest.mark.parametrize(("text", "version"), [("1.2", (1, 2)), ("v1.2", (1, 2)), ("1.2.0", (1, 2)),
                                               ("1.3", (1, 3)), ("", None), (None, None), ("two", None)])
def test_the_model_version_is_read_in_its_forms(text: Any, version: tuple[int, int] | None) -> None:
    assert rby1.model_version(text) == version


def test_no_command_has_a_torso_part(robot: Robot) -> None:
    adapter = robot.adapter
    assert adapter.move_joints(TARGET, 1.0) is True
    assert adapter.get_right_arm().move_joints(RIGHT_TARGET, 1.0) is True
    assert adapter.move_arms(TARGET, RIGHT_TARGET, 1.0) is True
    assert adapter.move_head(0.1, 0.1) is True
    adapter.move_base(0.1, 0.0, 0.0)
    assert adapter.move_to_home() is True
    for sent in robot.fake.sent:
        assert "torso" not in sent["parts"]
    robot.fake.assert_clean()


def test_a_move_reaches_its_target_and_moves_only_that_arm(robot: Robot) -> None:
    right_before = robot.fake.joints("right")
    assert robot.adapter.move_joints(TARGET, 1.0) is True
    assert robot.adapter.get_left_arm().get_joint_positions() == pytest.approx(TARGET)
    assert robot.fake.joints("right") == right_before
    (only,) = fake_rby1.arm_moves(robot.fake)
    assert set(only["parts"]) == {"left"}


def test_both_arms_move_in_one_command(robot: Robot) -> None:
    assert robot.adapter.move_arms(TARGET, RIGHT_TARGET, 0.5) is True
    (only,) = fake_rby1.arm_moves(robot.fake)
    assert set(only["parts"]) == {"left", "right"}
    assert robot.adapter.get_joint_positions() == pytest.approx(TARGET + RIGHT_TARGET)


def test_each_joint_speed_is_half_the_urdf_s_times_speed(robot: Robot, model: str) -> None:
    urdf = DESCRIPTION / FILES[model][-1][1]
    velocity = [float(_limit(urdf, name, "velocity")) for name in LEFT]
    start = robot.fake.joints("left")
    assert robot.adapter.move_joints(TARGET, 0.4) is True
    (sent,) = fake_rby1.arm_moves(robot.fake)
    left = sent["parts"]["left"]
    assert left["velocity_limit"] == pytest.approx([0.4 * 0.5 * v for v in velocity])
    slowest = max(abs(b - a) / (0.4 * 0.5 * v) for a, b, v in zip(start, TARGET, velocity, strict=True))
    assert left["minimum_time"] == pytest.approx(max(slowest, rby1.MIN_MOVE_S))


@pytest.mark.parametrize("speed", [0.0, -0.1, 1.5, float("nan"), True, "0.5"])
def test_a_speed_outside_0_to_1_is_refused(robot: Robot, speed: Any) -> None:
    with pytest.raises(ValueError, match="speed"):
        robot.adapter.move_joints(TARGET, speed)
    assert robot.fake.sent == []


def test_a_target_past_a_limit_is_refused_by_the_driver_too(robot: Robot) -> None:
    beyond = list(TARGET)
    beyond[3] = RBY1AAdapter.arm_limits("left")[3][1] + ONE_DEGREE
    with pytest.raises(ValueError, match="left arm joint 3"):
        robot.adapter.move_joints(beyond)
    right = list(RIGHT_TARGET)
    right[3] = beyond[3]
    with pytest.raises(ValueError, match="right arm joint 3"):
        robot.adapter.move_arms(TARGET, right)
    assert robot.fake.sent == []


def test_a_move_the_robot_does_not_finish_is_false(robot: Robot, caplog: pytest.LogCaptureFixture) -> None:
    robot.fake.manager = fake_rby1.ManagerState.Idle
    assert robot.adapter.move_joints(TARGET) is False
    assert "ControlManagerIdle" in caplog.text


def test_one_move_at_a_time(robot: Robot) -> None:
    robot.fake.time_scale = 1.0
    thread = threading.Thread(target=robot.adapter.move_joints, args=([0.0] * 7, 0.05), daemon=True)
    thread.start()
    _wait_for(lambda: fake_rby1.arm_moves(robot.fake))
    with pytest.raises(RuntimeError, match="one move at a time"):
        robot.adapter.get_right_arm().move_joints(RIGHT_TARGET)
    with pytest.raises(RuntimeError, match="one move at a time"):
        robot.adapter.move_head(0.0, 0.0)
    robot.adapter.emergency_stop()
    thread.join(2.0)
    assert not thread.is_alive()


def test_the_arm_views_cross_the_process_line_as_their_joints(robot: Robot) -> None:
    dumped = robot.adapter.get_right_arm().model_dump()
    assert dumped == {"side": "right", "joint_positions": robot.fake.joints("right")}


def test_the_gripper_calls_do_nothing(robot: Robot) -> None:
    assert robot.adapter.gripper_open() is False
    assert robot.adapter.gripper_close() is False
    assert robot.adapter.get_left_arm().gripper_open() is False
    assert robot.fake.sent == []


def _tip(model: str, side: str, joints: list[float]) -> np.ndarray:
    """The tool point in the frame of the top of the torso, from the vendored v1.2 file, read here on its own."""
    chain = UrdfChain(DESCRIPTION / f"rby1{model.lower()}_v1.2_upper.urdf")
    names = LEFT if side == "left" else RIGHT
    return chain.position(f"ee_{side}", dict(zip(names, joints, strict=True)))


def test_a_pose_is_one_joint_command_inside_the_limits(robot: Robot, model: str) -> None:
    here = _tip(model, "left", robot.fake.joints("left"))
    goal = here + np.array([0.04, 0.0, 0.03])
    assert robot.adapter.move_to_pose(tuple(goal), None, 0.1) is True
    (sent,) = fake_rby1.arm_moves(robot.fake)
    assert set(sent["parts"]) == {"left"}
    joints = sent["parts"]["left"]["position"]
    for value, (lo, hi) in zip(joints, RBY1AAdapter.arm_limits("left") if model == "A" else
                               RBY1MAdapter.arm_limits("left"), strict=True):
        assert lo <= value <= hi
    assert np.linalg.norm(_tip(model, "left", joints) - goal) < rby1.POSE_TOLERANCE_M
    position, _ = robot.adapter.get_end_effector_pose()
    assert np.linalg.norm(position - goal) < rby1.POSE_TOLERANCE_M


def test_the_pose_s_minimum_time_keeps_the_sampled_tip_under_speed(robot: Robot, model: str) -> None:
    start = robot.fake.joints("right")
    goal = _tip(model, "right", start) + np.array([0.08, -0.05, 0.08])
    assert robot.adapter.get_right_arm().move_to_pose(tuple(goal), None, 0.05) is True
    (sent,) = fake_rby1.arm_moves(robot.fake)
    joints, seconds = sent["parts"]["right"]["position"], sent["parts"]["right"]["minimum_time"]
    q0, q1 = np.array(start), np.array(joints)
    points = [_tip(model, "right", list(q0 + s * (q1 - q0))) for s in np.linspace(0, 1, 201)]
    steepest = max(float(np.linalg.norm(b - a)) for a, b in zip(points, points[1:])) * 200
    # The robot's profile is taken to peak at twice its mean: then the tip never goes past speed.
    assert 2.0 * steepest / seconds <= 0.05 * 1.02
    assert seconds >= max(abs(b - a) / c for a, b, c in zip(start, joints, RBY1AAdapter.arm_speed_caps("right"),
                                                             strict=True))


def test_a_pose_speed_is_capped_at_a_quarter_metre_a_second(robot: Robot, model: str) -> None:
    start = robot.fake.joints("left")
    goal = _tip(model, "left", start) + np.array([0.1, 0.0, 0.1])
    assert robot.adapter.move_to_pose(tuple(goal), None, 5.0) is True
    (sent,) = fake_rby1.arm_moves(robot.fake)
    capped = rby1.tip_seconds(lambda q: _tip(model, "left", list(q)), start, sent["parts"]["left"]["position"],
                              0.25)
    assert sent["parts"]["left"]["minimum_time"] >= capped * 0.99


def test_a_pose_out_of_reach_is_refused_and_sends_nothing(robot: Robot) -> None:
    with pytest.raises(ValueError, match="cannot reach"):
        robot.adapter.move_to_pose((0.6, 0.6, 0.3))
    assert robot.fake.sent == []


def _heights(model: str, torso: list[float], points: list[np.ndarray]) -> list[float]:
    """Each point's height above the floor (the base frame), through the torso's angles, read here on its own."""
    full = UrdfChain(DESCRIPTION / f"rby1{model.lower()}_v1.2_joints.urdf")
    top = full.transform("link_torso_5", dict(zip(rby1.TORSO_JOINTS, torso, strict=True)))
    return [float((top @ np.array([*point, 1.0]))[2]) for point in points]


@pytest.mark.parametrize("torso", [[0.0] * 6, [0.0, math.pi / 4, -math.pi / 2, math.pi / 4, 0.0, 0.0]],
                         ids=["upright", "bent"])
def test_a_pose_near_the_floor_is_refused(robot: Robot, model: str, monkeypatch: pytest.MonkeyPatch,
                                          torso: list[float]) -> None:
    # Bent is the maker's ready pose (45, -90, 45 degrees): the top of the torso is then lower.
    for slot, value in zip(robot.fake.index("torso"), torso, strict=True):
        robot.fake.position[slot] = value
    start = _tip(model, "left", robot.fake.joints("left"))
    goal = start + np.array([0.04, 0.0, 0.03])
    low, high = min(_heights(model, torso, [start, goal])), max(_heights(model, torso, [start, goal]))
    assert 0.5 < low < high < 1.3
    monkeypatch.setattr(rby1, "FLOOR_CLEARANCE_M", high + 0.01)
    with pytest.raises(ValueError, match="above the floor"):
        robot.adapter.move_to_pose(tuple(goal))
    assert robot.fake.sent == []
    monkeypatch.setattr(rby1, "FLOOR_CLEARANCE_M", low - 0.05)
    assert robot.adapter.move_to_pose(tuple(goal)) is True
    assert robot.fake.joints("torso") == pytest.approx(torso)


def test_a_pose_is_refused_on_another_model_version(monkeypatch: pytest.MonkeyPatch) -> None:
    made = _make(monkeypatch, "M", version="1.3")
    assert made.adapter.connect() is True
    with pytest.raises(RuntimeError, match="model version 1.2.*'1.3'"):
        made.adapter.move_to_pose((0.2, 0.25, -0.4))
    assert made.adapter.move_joints(TARGET, 1.0) is True       # joint moves still go, inside the tighter limits
    made.adapter.disconnect()
    made.fake.release()


def test_a_pose_with_an_orientation_is_a_joint_command_too(robot: Robot) -> None:
    position, quaternion = robot.adapter.get_end_effector_pose()
    assert robot.adapter.move_to_pose(tuple(position + [0.02, 0.0, 0.0]), tuple(quaternion), 0.1) is True
    robot.fake.assert_clean()          # no Cartesian command was built
    (sent,) = fake_rby1.arm_moves(robot.fake)
    assert set(sent["parts"]) == {"left"} and len(sent["parts"]["left"]["position"]) == 7


@pytest.mark.parametrize("speed", [0.0, -1.0, float("nan")])
def test_a_pose_speed_must_be_above_zero(robot: Robot, speed: float) -> None:
    with pytest.raises(ValueError, match="speed"):
        robot.adapter.move_to_pose((0.2, 0.25, -0.4), None, speed)


def test_the_head_moves_inside_its_limits(robot: Robot) -> None:
    assert robot.adapter.move_head(0.2, -0.1, speed=1.0) is True
    (sent,) = [s for s in robot.fake.sent if "head" in s["parts"]]
    assert set(sent["parts"]) == {"head"}
    assert sent["parts"]["head"]["position"] == [0.2, -0.1]
    assert robot.adapter.get_head_angles() == pytest.approx([0.2, -0.1])


@pytest.mark.parametrize(("yaw", "pitch"), [(0.6, 0.0), (-0.6, 0.0), (0.0, -0.4), (0.0, 1.6)])
def test_the_head_is_refused_past_its_limits(robot: Robot, yaw: float, pitch: float) -> None:
    with pytest.raises(ValueError, match="the head turns"):
        robot.adapter.move_head(yaw, pitch)
    assert robot.fake.sent == []


def test_each_base_command_lasts_one_second(robot: Robot, model: str) -> None:
    # The SDK's minimum time is the ramp to the speed and its hold time follows it: the two add to the 1 s.
    robot.adapter.move_base(0.2, 0.0, -0.3)
    (sent,) = robot.fake.base_commands
    assert sent == {"velocity": [0.2, 0.0, -0.3], "minimum_time": 0.3, "hold_time": 0.7}
    assert sent["minimum_time"] + sent["hold_time"] == pytest.approx(1.0)


def test_the_base_stops_by_itself_one_second_after_the_last_command(robot: Robot) -> None:
    robot.fake.time_scale = 1.0
    began = time.monotonic()
    robot.adapter.move_base(0.1, 0.0, 0.0)
    _wait_for(lambda: robot.fake.velocity != (0.0, 0.0, 0.0))
    while robot.fake.velocity != (0.0, 0.0, 0.0):
        assert robot.adapter.get_telemetry().is_moving is True, "the base drives and telemetry says it is still"
        assert time.monotonic() - began < 1.3, "the base still drives more than 1 s after the last command"
        time.sleep(0.02)
    assert time.monotonic() - began >= 0.9


def test_the_app_s_end_while_the_base_still_rolls_stops_it(monkeypatch: pytest.MonkeyPatch, model: str) -> None:
    made = _make(monkeypatch, model, time_scale=1.0)
    assert made.adapter.connect() is True
    made.adapter.move_base(0.1, 0.0, 0.0)
    time.sleep(1.2)              # past 1 s after the send, inside the driver's margin for the trip to the robot
    mark = made.recorder.mark()
    made.adapter.disconnect()
    whats = [s.what for s in made.recorder.since(mark)]
    assert whats[:2] == ["send_command", "cancel_control"] and whats[-1] == "disconnect"
    assert made.recorder.since(mark)[0].args[0].get("stop") is True
    made.fake.release()


@pytest.mark.parametrize(("vx", "vy", "vyaw"), [(0.31, 0.0, 0.0), (-0.31, 0.0, 0.0), (0.0, 0.0, 0.51),
                                                (0.0, 0.0, -0.51)])
def test_the_base_caps_are_refused(robot: Robot, vx: float, vy: float, vyaw: float) -> None:
    with pytest.raises(ValueError, match="outside"):
        robot.adapter.move_base(vx, vy, vyaw)
    with pytest.raises(SafetyViolation):
        SafetyMonitor.for_adapter(type(robot.adapter)).validate("move_base", {"vx": vx, "vy": vy, "vyaw": vyaw})
    assert robot.fake.base_commands == []


def test_the_a_refuses_any_sideways_speed(monkeypatch: pytest.MonkeyPatch) -> None:
    made = _make(monkeypatch, "A")
    assert made.adapter.connect() is True
    for vy in (0.01, -0.01):
        with pytest.raises(ValueError, match="no sideways motion"):
            made.adapter.move_base(0.0, vy, 0.0)
    assert made.fake.base_commands == []
    made.adapter.disconnect()


@pytest.mark.parametrize(("vx", "vy"), [(0.3, 0.3), (0.25, -0.2), (-0.22, 0.22)])
def test_the_m_s_speed_is_capped_with_vx_and_vy_together(monkeypatch: pytest.MonkeyPatch, vx: float,
                                                         vy: float) -> None:
    made = _make(monkeypatch, "M")
    assert made.adapter.connect() is True
    with pytest.raises(ValueError, match="vx and vy together"):
        made.adapter.move_base(vx, vy, 0.0)
    with pytest.raises(SafetyViolation, match="exceeds limit"):
        SafetyMonitor.for_adapter(RBY1MAdapter).validate("move_base", {"vx": vx, "vy": vy, "vyaw": 0.0})
    assert made.fake.base_commands == []
    made.adapter.move_base(0.2, 0.2, 0.0)             # 0.28 m/s together: under the cap
    assert made.fake.base_commands[0]["velocity"] == [0.2, 0.2, 0.0]
    made.adapter.disconnect()


def test_the_m_moves_sideways(monkeypatch: pytest.MonkeyPatch) -> None:
    made = _make(monkeypatch, "M")
    assert made.adapter.connect() is True
    made.adapter.move_base(0.0, 0.2, 0.0)
    assert made.fake.base_commands[0]["velocity"] == [0.0, 0.2, 0.0]
    with pytest.raises(ValueError, match="outside"):
        made.adapter.move_base(0.0, 0.31, 0.0)
    made.adapter.disconnect()


def test_the_base_caps_are_declared(model: str) -> None:
    cls = CLASSES[model]
    caps = cls.CAPABILITIES
    assert caps["max_base_speed_m_s"] == 0.3 and caps["max_vyaw_rad_s"] == 0.5
    assert caps["extras"]["base"]["vy"] == ([0.0, 0.0] if model == "A" else [-0.3, 0.3])


def test_stop_base_ramps_the_base_down(robot: Robot) -> None:
    robot.adapter.move_base(0.2, 0.0, 0.0)
    robot.adapter.stop_base()
    assert robot.fake.base_commands[-1] == {"velocity": [0.0, 0.0, 0.0], "minimum_time": 0.5, "hold_time": 0.0}


def test_navigate_turns_then_drives_then_stops(robot: Robot, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rby1, "NAVIGATE_SPEED_M_S", 10.0)
    monkeypatch.setattr(rby1, "NAVIGATE_YAW_RAD_S", 10.0)
    assert robot.adapter.navigate_to(1.0, 1.0) is True
    velocities = [c["velocity"] for c in robot.fake.base_commands]
    assert velocities[0][2] > 0 and velocities[0][0] == 0.0          # a left turn first
    assert any(v[0] > 0 and v[2] == 0.0 for v in velocities)          # then straight ahead
    assert velocities[-1] == [0.0, 0.0, 0.0]


def test_navigate_is_refused_past_three_metres(robot: Robot) -> None:
    with pytest.raises(ValueError, match="more than 3.0 m"):
        robot.adapter.navigate_to(3.0, 1.0)


def test_a_stop_sends_the_whole_body_stop_then_cancels(robot: Robot) -> None:
    robot.fake.time_scale = 1.0
    out: dict[str, Any] = {}
    thread = threading.Thread(target=lambda: out.setdefault("r", robot.adapter.move_joints([0.0] * 7, 0.05)),
                              daemon=True)
    thread.start()
    _wait_for(lambda: fake_rby1.arm_moves(robot.fake))
    robot.adapter.emergency_stop()
    thread.join(2.0)
    assert out["r"] is False
    _wait_for(lambda: any(s.what == "cancel_control" for s in robot.recorder.sent))
    whats = [s.what for s in robot.recorder.sent]
    stop_at = next(i for i, s in enumerate(robot.recorder.sent) if s.what == "send_command" and s.args[0].get("stop"))
    assert whats.index("cancel_control") > stop_at
    assert not [s for s in robot.recorder.sent[stop_at:] if s.moves]
    robot.fake.assert_clean()          # no servo, power or brake call


def test_a_stop_returns_at_once_even_when_the_robot_is_slow(robot: Robot) -> None:
    gate = threading.Event()
    real = robot.fake.cancel_control

    def slow() -> bool:
        gate.wait(3.0)
        return real()

    robot.fake.cancel_control = slow           # type: ignore[method-assign]
    started = time.monotonic()
    robot.adapter.emergency_stop()
    robot.adapter.emergency_stop()
    assert time.monotonic() - started < 0.1
    gate.set()


def test_a_stop_cuts_a_drive_short(robot: Robot) -> None:
    out: dict[str, Any] = {}
    thread = threading.Thread(target=lambda: out.setdefault("r", robot.adapter.navigate_to(2.0, 0.0)), daemon=True)
    thread.start()
    _wait_for(lambda: robot.fake.base_commands)
    robot.adapter.emergency_stop()
    thread.join(2.0)
    assert out["r"] is False


def test_after_the_latch_nothing_moves(robot: Robot) -> None:
    robot.adapter._stop_and_latch()
    mark = robot.recorder.mark()
    assert robot.adapter.move_joints(TARGET) is False
    assert robot.adapter.move_head(0.0, 0.0) is False
    assert robot.adapter.navigate_to(1.0, 0.0) is False
    robot.adapter.move_base(0.1, 0.0, 0.0)
    assert robot.adapter.get_right_arm().move_to_pose((0.2, -0.25, -0.4)) is False
    robot.recorder.assert_still_since(mark)
    robot.adapter.disconnect()
    assert robot.adapter.connect() is False


def test_the_app_s_end_with_no_stop_moves_nothing(monkeypatch: pytest.MonkeyPatch, model: str) -> None:
    made = _make(monkeypatch, model)
    assert made.adapter.connect() is True
    assert made.adapter.move_joints(TARGET, 1.0) is True
    mark = made.recorder.mark()
    made.adapter.disconnect()
    assert [s.what for s in made.recorder.since(mark)] == ["disconnect"]


def test_the_app_s_end_during_a_drive_stops_it(monkeypatch: pytest.MonkeyPatch, model: str) -> None:
    made = _make(monkeypatch, model)
    assert made.adapter.connect() is True
    made.adapter.move_base(0.1, 0.0, 0.0)
    mark = made.recorder.mark()
    made.adapter.disconnect()
    whats = [s.what for s in made.recorder.since(mark)]
    assert whats[:2] == ["send_command", "cancel_control"] and whats[-1] == "disconnect"
    assert made.recorder.since(mark)[0].args[0].get("stop") is True


def test_stops_are_safe_before_connect_and_after_disconnect(monkeypatch: pytest.MonkeyPatch) -> None:
    made = _make(monkeypatch, "A")
    made.adapter.emergency_stop()
    assert made.adapter.connect() is True
    made.adapter.disconnect()
    made.adapter.emergency_stop()
    assert made.fake.sent == []


def test_telemetry_is_both_arms_the_head_and_the_battery(robot: Robot) -> None:
    frame = robot.adapter.get_telemetry()
    assert frame.joints == pytest.approx(robot.fake.joints("left") + robot.fake.joints("right"))
    assert frame.battery_pct == 87.0 and robot.adapter.get_battery() == pytest.approx(0.87)
    assert frame.extra == {"head_yaw": 0.0, "head_pitch": 0.0}
    assert frame.robot == robot.adapter.SLUG


def test_a_failed_read_raises_and_never_reads_zero(robot: Robot) -> None:
    robot.fake.connected = False
    with pytest.raises(RuntimeError, match="reading the robot's state failed"):
        robot.adapter.get_joint_positions()
    with pytest.raises(RuntimeError, match="reading the robot's state failed"):
        robot.adapter.get_telemetry()
    robot.fake.connected = True


def test_the_torso_is_read_and_never_moved(robot: Robot) -> None:
    assert robot.adapter.get_torso_angles() == [0.0] * 6
    assert not hasattr(robot.adapter, "move_torso")


def test_checked_calls_keep_each_arm_to_its_limits(robot: Robot, model: str) -> None:
    adapter = check_calls(robot.adapter)
    lo, hi = CLASSES[model].CAPABILITIES["arms"]["right"]["joint_limits_lo"], \
        CLASSES[model].CAPABILITIES["arms"]["right"]["joint_limits_hi"]
    beyond = [(a + b) / 2 for a, b in zip(lo, hi, strict=True)]
    beyond[5] = hi[5] + ONE_DEGREE
    with pytest.raises(SafetyViolation, match="Right arm: Joint 5"):
        adapter.get_right_arm().move_joints(beyond)
    with pytest.raises(SafetyViolation, match="14 joint values for an arm of 7"):
        adapter.move_joints(TARGET + RIGHT_TARGET)
    assert robot.fake.sent == []


def _limit(urdf: Path, joint: str, key: str) -> str:
    import xml.etree.ElementTree as ElementTree

    for element in ElementTree.parse(urdf).getroot().findall("joint"):
        if element.get("name") == joint:
            return str(element.find("limit").get(key))   # type: ignore[union-attr]
    raise AssertionError(f"{urdf.name} has no {joint}")


def _tighter_of_every_version(model: str, joints: list[str]) -> list[tuple[float, float]]:
    tables = [read_urdf_limits(DESCRIPTION / vendored) for _, vendored in FILES[model]]
    return [(max(t[name][0] for t in tables), min(t[name][1] for t in tables)) for name in joints]


@pytest.mark.parametrize("side", ["left", "right"])
def test_each_arm_s_limits_are_the_tighter_of_every_model_file(model: str, side: str) -> None:
    expected = _tighter_of_every_version(model, LEFT if side == "left" else RIGHT)
    arm = CLASSES[model].CAPABILITIES["arms"][side]
    assert list(zip(arm["joint_limits_lo"], arm["joint_limits_hi"], strict=True)) == expected


def test_the_robot_limits_are_the_left_arm_then_the_right(model: str) -> None:
    caps = CLASSES[model].CAPABILITIES
    for key in ("joint_limits_lo", "joint_limits_hi"):
        assert caps[key] == caps["arms"]["left"][key] + caps["arms"]["right"][key]


def test_the_head_limits_are_the_tighter_of_every_model_file(model: str) -> None:
    (yaw, pitch) = _tighter_of_every_version(model, ["head_0", "head_1"])
    head = CLASSES[model].CAPABILITIES["extras"]["head"]
    assert (tuple(head["yaw"]), tuple(head["pitch"])) == (yaw, pitch)
    # As the maker wrote them: v1.0 and v1.1 give the head less range than v1.2.
    assert yaw == (-0.523, 0.523) and pitch == (-0.35, 1.57)


def test_the_maker_s_numbers_where_the_versions_differ() -> None:
    a = RBY1AAdapter.CAPABILITIES["arms"]["left"]
    m = RBY1MAdapter.CAPABILITIES["arms"]["left"]
    # The A's arms are the same in every version; the M's v1.3 narrows its last two joints.
    assert (a["joint_limits_lo"][5], a["joint_limits_hi"][5]) == (-1.570796327, 1.919862177)
    assert (a["joint_limits_lo"][6], a["joint_limits_hi"][6]) == (-2.70526034, 2.70526034)
    assert (m["joint_limits_lo"][5], m["joint_limits_hi"][5]) == (-0.872664626, 0.872664626)
    assert (m["joint_limits_lo"][6], m["joint_limits_hi"][6]) == (-1.5707963268, 1.5707963268)
    assert a["joint_limits_lo"][1] == -0.017453293 and a["joint_limits_hi"][3] == 0.017453293


@pytest.mark.parametrize("side", ["left", "right"])
def test_the_arm_speed_caps_are_half_the_urdf_s(model: str, side: str) -> None:
    names = LEFT if side == "left" else RIGHT
    for _, vendored in FILES[model]:
        urdf = DESCRIPTION / vendored
        assert list(CLASSES[model].arm_speed_caps(side)) == [0.5 * float(_limit(urdf, n, "velocity")) for n in names]


@pytest.mark.parametrize("side", ["left", "right"])
def test_one_degree_past_each_arm_bound_is_refused_by_that_arm_s_monitor(model: str, side: str) -> None:
    monitor = SafetyMonitor.for_adapter(CLASSES[model]).for_arm(side)
    arm = CLASSES[model].CAPABILITIES["arms"][side]
    lo, hi = arm["joint_limits_lo"], arm["joint_limits_hi"]
    middle = [(a + b) / 2 for a, b in zip(lo, hi, strict=True)]
    monitor.validate("move_joints", {"joints": middle})
    for i in range(len(middle)):
        for past in (lo[i] - ONE_DEGREE, hi[i] + ONE_DEGREE):
            target = list(middle)
            target[i] = past
            with pytest.raises(SafetyViolation, match=f"Joint {i}"):
                monitor.validate("move_joints", {"joints": target})


def test_the_reach_bound_covers_the_arm(model: str) -> None:
    chain = UrdfChain(DESCRIPTION / f"rby1{model.lower()}_v1.2_upper.urdf")
    for side in ("left", "right"):
        joints = chain.path_to(f"ee_{side}")
        span = float(np.linalg.norm(joints[0].xyz)) + sum(float(np.linalg.norm(j.xyz)) for j in joints[1:])
        assert span <= CLASSES[model].CAPABILITIES["max_reach_m"]


def test_the_vendored_files_are_the_maker_s_joints_with_no_meshes() -> None:
    source = (DESCRIPTION / "SOURCE.txt").read_text(encoding="utf-8")
    assert COMMIT in source
    assert (DESCRIPTION / "LICENSE").read_text(encoding="utf-8").lstrip().startswith("Apache License")
    assert "Rainbow Robotics" in (DESCRIPTION / "NOTICE").read_text(encoding="utf-8")
    for model, files in FILES.items():
        for upstream, vendored in files:
            text = (DESCRIPTION / vendored).read_text(encoding="utf-8")
            assert vendored in source and upstream in source and COMMIT in text
            assert "<mesh" not in text and "<inertial" not in text and "<visual" not in text
        assert f"rby1{model.lower()}_v1.2_upper.urdf" in source
    for name in sorted(p.name for p in DESCRIPTION.glob("*.urdf")):
        assert name in source


def test_the_upstream_hashes_are_listed() -> None:
    source = (DESCRIPTION / "SOURCE.txt").read_text(encoding="utf-8")
    digests = [line.split()[1] for line in source.splitlines() if line.strip().startswith("sha256:")]
    assert len(digests) == 7 and all(len(d) == 64 for d in digests)
    assert len(set(digests)) == 7


def test_the_upper_file_is_the_v1_2_file_from_the_top_of_the_torso(model: str) -> None:
    full = UrdfChain(DESCRIPTION / f"rby1{model.lower()}_v1.2_joints.urdf")
    upper = UrdfChain(DESCRIPTION / f"rby1{model.lower()}_v1.2_upper.urdf")
    for name, joint in upper.joints.items():
        twin = full.joints[name]
        assert (joint.kind, joint.parent, joint.child, joint.rpy, joint.limits) == \
            (twin.kind, twin.parent, twin.child, twin.rpy, twin.limits)
        assert np.array_equal(joint.xyz, twin.xyz) and np.array_equal(joint.axis, twin.axis)
    assert not [name for name in upper.joints if name.startswith("torso") or "wheel" in name]


@pytest.mark.parametrize(("slug", "cls", "upstream"), [
    ("rainbow_rby1_a", RBY1AAdapter, "model_v1.2.urdf"),
    ("rainbow_rby1_m", RBY1MAdapter, "model_v1.3.urdf"),
])
def test_each_row_is_a_preview_that_names_its_source(slug: str, cls: type, upstream: str) -> None:
    row = ROBOT_TYPES[slug]
    assert row.preview is True and row.tested_against == "a stand-in for rby1-sdk 0.10.1"
    assert row.limits_source is not None and COMMIT in row.limits_source and upstream in row.limits_source
    assert "our number" in row.limits_source
    assert row.kind == "humanoid" and row.stop_effect == "stops" and row.extra == "rainbow_rby1"
    assert row.connect == "network" and row.address_kwargs == ("host",)
    assert row.python_below == (3, 14)
    assert dict(row.machines_by_os) == {"Darwin": ("arm64",), "Linux": ("x86_64", "arm64")}
    assert list(row.joints) == LEFT + RIGHT
    assert cls.SLUG == slug


def test_the_rows_say_what_the_scope_is() -> None:
    text = (Path(rby1.__file__).parents[3] / "robot_types" / "rainbow_rby1.toml").read_text(encoding="utf-8")
    words = " ".join(line.lstrip("# ").strip() for line in text.splitlines() if line.startswith("#"))
    assert ("The RB-Y1 weighs about 131 kg. Apps move its arms, head and base; never its torso. The base is capped "
            "at 0.3 m/s and 0.5 rad/s and stops by itself 1 s after the app stops sending. A Stop stops all motion. "
            "Ready the robot with the owner's checklist; an app never powers it on. Keep its hardware E-stop within "
            "reach during every run.") in words


def test_every_limit_is_finite() -> None:
    for cls in CLASSES.values():
        for value in cls.CAPABILITIES["joint_limits_lo"] + cls.CAPABILITIES["joint_limits_hi"]:
            assert math.isfinite(value) and abs(value) <= math.pi + 1e-6


def test_the_repo_notice_names_the_vendored_files_and_the_sdk() -> None:
    notice = (Path(rby1.__file__).parents[4] / "NOTICE").read_text(encoding="utf-8")
    block = notice[notice.index("Rainbow Robotics RB-Y1 robot descriptions"):]
    assert COMMIT in block and "monorobot/hal/adapters/rainbow_rby1/description/" in block
    assert "rby1-sdk 0.10.1 (Apache License 2.0)" in block and "`rainbow_rby1` extra" in block


def _load_checklist() -> Any:
    import importlib.util
    import sys

    script = Path(__file__).resolve().parents[2] / "scripts" / "check_rby1.py"
    spec = importlib.util.spec_from_file_location("check_rby1", script)
    module = importlib.util.module_from_spec(spec)   # type: ignore[arg-type]
    sys.modules["check_rby1"] = module
    spec.loader.exec_module(module)                    # type: ignore[union-attr]
    return module


check_rby1 = _load_checklist()


def _answers(*words: str) -> tuple[Any, list[str]]:
    queue = list(words)
    asked: list[str] = []

    def ask(question: str) -> str:
        asked.append(question)
        return queue.pop(0) if queue else "no"

    return ask, asked


def _checklist(monkeypatch: pytest.MonkeyPatch, model: str, *answers: str, **fake_kwargs: Any) -> tuple[Any, Any]:
    recorder = Recorder(fake_rby1.moves)
    fake = fake_rby1.FakeRBY1(recorder, model=model, **fake_kwargs)
    fake.allow_readying = True
    install_modules(monkeypatch, fake_rby1.modules(fake))
    ask, asked = _answers(*answers)
    run = check_rby1.Checklist(model.lower(), "192.168.30.1", ask=ask, say=lambda _: None,
                               sleep=lambda s: time.sleep(min(s, 0.05)))
    run.asked = asked
    return run, fake


def test_the_checklist_moves_nothing_before_a_yes(monkeypatch: pytest.MonkeyPatch, model: str) -> None:
    run, fake = _checklist(monkeypatch, model, "yes")       # ready; every move after that, and the end: no
    assert run.run() == 1                                   # the robot did not stay, says the last answer
    assert fake.sent == [] and fake.violations == []
    steps = {s.number: s.result for s in run.steps}
    assert steps == {0: "PASS", 1: "PASS", 2: "SKIP", 3: "PASS", 4: "SKIP", 5: "SKIP", 6: "SKIP", 7: "FAIL"}


def test_the_checklist_stops_when_not_ready(monkeypatch: pytest.MonkeyPatch) -> None:
    run, fake = _checklist(monkeypatch, "A", "no")
    assert run.run() == 1
    assert [s.what for s in fake.recorder.sent] == []


def test_only_the_checklist_readies_the_robot_and_only_after_a_yes(monkeypatch: pytest.MonkeyPatch) -> None:
    run, fake = _checklist(monkeypatch, "A", "yes", "no")
    fake.powered, fake.servo, fake.manager = False, False, fake_rby1.ManagerState.MajorFault
    assert run.run() == 0
    assert fake.powered is False and "power_on" not in [s.what for s in fake.recorder.sent]
    assert [s.result for s in run.steps] == ["PASS", "PASS", "SKIP"]

    run, fake = _checklist(monkeypatch, "A", "yes", "yes")
    fake.powered, fake.servo, fake.manager = False, False, fake_rby1.ManagerState.MajorFault
    run.run()
    whats = [s.what for s in fake.recorder.sent]
    assert [w for w in whats if w in fake_rby1.READYING] == ["power_on", "servo_on", "reset_fault_control_manager",
                                                             "enable_control_manager"]
    enable = next(s for s in fake.recorder.sent if s.what == "enable_control_manager")
    assert enable.kwargs == {"unlimited_mode_enabled": False}
    assert fake.manager == fake_rby1.ManagerState.Enabled and fake.unlimited is False
    assert run.steps[2].result == "PASS" and run.steps[3].result == "PASS"


def test_the_checklist_prints_the_brakes_and_the_version(monkeypatch: pytest.MonkeyPatch) -> None:
    run, _fake = _checklist(monkeypatch, "M", "yes", version="1.3")
    run.run()
    report = run.report()
    assert report["robot says"]["model version"] == "1.3"
    assert report["robot says"]["joints with a brake"] == [f"torso_{i}" for i in range(6)]
    assert report["robot"] == "rainbow_rby1_m"


def test_the_checklist_s_moves_watch_the_torso_and_the_stop(monkeypatch: pytest.MonkeyPatch, model: str) -> None:
    run, fake = _checklist(monkeypatch, model, "yes", "yes", "yes", "yes", "yes", "yes")
    fake.time_scale = 0.1          # the slow wrist turn takes 0.5 s: the stop comes 0.05 s into it
    assert run.run() == 0, [(s.name, s.result, s.saw) for s in run.steps]
    steps = {s.name: s for s in run.steps}
    assert steps["wrist and torso"].result == "PASS" and "the torso moved at most 0.000" in steps["wrist and torso"].saw
    assert steps["stop"].result == "PASS" and "they hold after a stop" in steps["stop"].saw
    assert steps["base"].result == "PASS"
    base = fake.base_commands
    assert base[0]["velocity"] == [0.1, 0.0, 0.0] and base[-1]["velocity"] == [0.0, 0.0, 0.0]
    assert fake.violations == []
    for sent in fake.sent:
        assert "torso" not in sent["parts"]

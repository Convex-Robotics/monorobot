"""A goal that is not a finite number (NaN, infinity) never reaches a robot.

lerobot clips a NaN goal to an end of the joint's calibrated range, so the arm would move there.
"""

from __future__ import annotations

import json
import logging
import math

import numpy as np
import pytest

from monorobot.hal.adapters.sim_so101 import SimSO101FollowerAdapter, SimSO101LeaderAdapter
from monorobot.hal.safety import CHECKED_METHODS, RobotCapabilities, SafetyMonitor, SafetyViolation, check_calls

from .test_so101_follower_adapter import (  # noqa: F401 - fixtures
    _connected,
    _sent,
    fake_lerobot,
    instant_moves,
    no_hf_cache_variables,
)

pytestmark = pytest.mark.timeout(60)

BAD = [float("nan"), float("inf"), -float("inf")]
BAD_IDS = ["nan", "inf", "-inf"]


def _motion_calls(bad: float) -> dict[str, tuple[str, tuple, dict]]:
    return {
        "send_teleop_action joint": ("send_teleop_action", ([0.1, bad, 0.0, 0.0, 0.0], 0.5), {}),
        "send_teleop_action gripper": ("send_teleop_action", ([0.0] * 5,), {"gripper_width": bad}),
        "move_joints numpy": ("move_joints", (np.array([0.0, 0.0, bad, 0.0, 0.0]),), {}),
        "move_joints keyword": ("move_joints", (), {"joints": [bad, 0.0, 0.0, 0.0, 0.0]}),
        "move_joints speed": ("move_joints", ([0.0] * 5, bad), {}),
        "move_to_pose position": ("move_to_pose", ((0.2, bad, 0.1),), {}),
        "move_to_pose orientation": ("move_to_pose", ((0.2, 0.0, 0.1), (0.0, 0.0, bad, 1.0)), {}),
        "move_to_pose speed": ("move_to_pose", ((0.2, 0.0, 0.1),), {"speed": bad}),
        "gripper_open": ("gripper_open", (bad,), {}),
        "gripper_close": ("gripper_close", (), {"force": bad}),
        "gripper_close 0-d array": ("gripper_close", (np.array(bad),), {}),
        "send_teleop_action 0-d arrays": ("send_teleop_action", ([np.array(bad)] + [np.array(0.0)] * 4, 0.5), {}),
        "move_base": ("move_base", (0.1, bad, 0.0), {}),
        "navigate_to": ("navigate_to", (1.0, 2.0), {"theta": bad}),
        "body_pose": ("body_pose", (0.0, np.float32(bad), 0.0), {}),
    }


CALLS = list(_motion_calls(0.0))


def _monitor() -> SafetyMonitor:
    return SafetyMonitor(RobotCapabilities(
        joint_limits_lo=[-3.0] * 5, joint_limits_hi=[3.0] * 5, max_base_speed_m_s=1.0, max_vyaw_rad_s=1.0,
    ))


@pytest.mark.parametrize("bad", BAD, ids=BAD_IDS)
@pytest.mark.parametrize("call", CALLS)
def test_a_non_finite_number_in_any_motion_call_is_refused(call, bad):
    method, args, kwargs = _motion_calls(bad)[call]
    with pytest.raises(SafetyViolation, match="not a finite number"):
        _monitor().validate_call(method, args, kwargs)


@pytest.mark.parametrize("call", CALLS)
def test_the_same_calls_with_finite_numbers_pass(call):
    method, args, kwargs = _motion_calls(0.0)[call]
    _monitor().validate_call(method, args, kwargs)


def test_the_refusal_names_the_value():
    with pytest.raises(SafetyViolation, match=r"send_teleop_action: arm_joints_rad\[1\] is nan, not a finite number"):
        _monitor().validate_call("send_teleop_action", ([0.0, float("nan"), 0.0, 0.0, 0.0], 0.5), {})


@pytest.mark.parametrize("bad", BAD, ids=BAD_IDS)
def test_halserver_keyword_calls_are_refused_too(bad):
    monitor = _monitor()
    with pytest.raises(SafetyViolation, match="not a finite number"):
        monitor.validate("send_teleop_action", {"arm_joints_rad": [bad, 0.0, 0.0, 0.0, 0.0], "gripper_width": 0.5})
    with pytest.raises(SafetyViolation, match="not a finite number"):
        monitor.validate("move_to_pose", {"position": [0.2, 0.0, bad]})


def test_check_calls_refuses_it_before_the_adapter_runs():
    assert {"send_teleop_action", "gripper_open", "move_joints", "move_to_pose"} <= CHECKED_METHODS

    class _Arm:
        sent: list = []

        def send_teleop_action(self, arm_joints_rad, gripper_width):
            self.sent.append(arm_joints_rad)
            return True

        def gripper_open(self, width=None):
            self.sent.append(width)
            return True

    arm = check_calls(_Arm())
    with pytest.raises(SafetyViolation):
        arm.send_teleop_action([float("nan")] * 5, 0.5)
    with pytest.raises(SafetyViolation):
        arm.gripper_open(float("inf"))
    assert _Arm.sent == []
    assert arm.send_teleop_action([0.0] * 5, 0.5) is True


def test_the_proxy_refuses_it_before_the_call_leaves_the_app():
    from monorobot.hal.proxy import build_proxy

    from .proxy_fakes import _FakeSupervisor, _OneCallAtATime

    class _ProbeArm:
        def send_teleop_action(self, arm_joints_rad, gripper_width):
            """Mirrored by the proxy."""

    server = _OneCallAtATime()
    supervisor = _FakeSupervisor(server.events)
    proxy = build_proxy(_ProbeArm, supervisor=supervisor, endpoints=server.endpoints, heartbeat_interval_s=0.05)
    try:
        with pytest.raises(SafetyViolation, match="not a finite number"):
            proxy.send_teleop_action([0.0, 0.0, float("nan"), 0.0, 0.0], 0.5)
        proxy.send_teleop_action([0.0] * 5, 0.5)
        sent = [method for method, _ in server.received if method == "send_teleop_action"]
        assert sent == ["send_teleop_action"]
    finally:
        supervisor.die()
        proxy.close()
        server.close()


@pytest.mark.parametrize("use_degrees", [True, False], ids=["degrees", "range"])
@pytest.mark.parametrize("bad", BAD, ids=BAD_IDS)
def test_the_real_follower_writes_no_non_finite_goal(request, bad, use_degrees):
    _, follower_instance = request.getfixturevalue("fake_lerobot")
    request.getfixturevalue("instant_moves")
    arm = _connected(follower_instance, [0.0] * 5, gripper=50.0, use_degrees=use_degrees)
    before = len(_sent(follower_instance))

    with pytest.raises(ValueError, match="not a finite number"):
        arm.send_teleop_action([bad, 0.0, 0.0, 0.0, 0.0], 0.5)
    with pytest.raises(ValueError, match="not a finite number"):
        arm.move_joints([0.0, 0.0, 0.0, bad, 0.0])
    with pytest.raises(ValueError, match="not a finite number"):
        arm.move_to_pose((0.2, bad, 0.1))
    with pytest.raises(ValueError, match="not a finite number"):
        arm.move_to_pose((0.2, 0.0, 0.1), speed=bad)

    assert len(_sent(follower_instance)) == before


def test_the_real_followers_last_check_is_at_the_bus_write(request):
    _, follower_instance = request.getfixturevalue("fake_lerobot")
    arm = _connected(follower_instance, [0.0] * 5, gripper=50.0)
    before = len(_sent(follower_instance))
    goal = {"shoulder_pan.pos": 0.0, "shoulder_lift.pos": math.nan, "elbow_flex.pos": 0.0, "wrist_flex.pos": 0.0,
            "wrist_roll.pos": 0.0, "gripper.pos": 50.0}
    with pytest.raises(ValueError, match="not a finite number"):
        arm._send(goal, arm._stop_count)
    with pytest.raises(ValueError, match="not a finite number"):
        arm._send({**goal, "shoulder_lift.pos": 0.0, "gripper.pos": math.inf}, arm._stop_count)
    assert len(_sent(follower_instance)) == before


@pytest.fixture
def sim(tmp_path):
    made = []

    def build(robot_id: str = "sim-nan", cls=SimSO101FollowerAdapter, **kwargs):
        kwargs.setdefault("time_scale", 20.0)
        kwargs.setdefault("on_exit", "hold")
        arm = cls(robot_id, state_dir=tmp_path, **kwargs)
        made.append(arm)
        return arm

    yield build
    for arm in made:
        arm.disconnect()


def _state_text(tmp_path, robot_id: str = "sim-nan") -> str:
    return (tmp_path / f"{robot_id}.json").read_text()


@pytest.mark.parametrize("bad", BAD, ids=BAD_IDS)
def test_the_simulated_follower_refuses_a_non_finite_goal(sim, tmp_path, bad):
    arm = sim()
    assert arm.connect()
    start = list(arm._arm.q)

    with pytest.raises(ValueError, match="not a finite number"):
        arm.send_teleop_action([bad, 0.0, 0.0, 0.0, 0.0], 0.5)
    with pytest.raises(ValueError, match="not a finite number"):
        arm.move_joints([0.0, bad, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="not a finite number"):
        arm.move_to_pose((0.2, 0.0, bad))
    with pytest.raises(ValueError, match="not a finite number"):
        arm._arm.set_goal([0.0, 0.0, bad, 0.0, 0.0])

    assert list(arm._arm.q) == start and all(math.isfinite(v) for v in arm._arm.goal)
    arm.disconnect()
    text = _state_text(tmp_path)
    assert "NaN" not in text and "Infinity" not in text
    assert arm.cut_goals == 0


def test_in_process_load_adapter_refuses_it_before_the_adapter(tmp_path):
    from monorobot.hal.registry import load_adapter

    arm = load_adapter("sim_so101_follower", isolate=False, robot_id="sim-nan", state_dir=str(tmp_path),
                       time_scale=20.0, on_exit="hold")
    assert arm.connect()
    try:
        with pytest.raises(SafetyViolation, match="not a finite number"):
            arm.send_teleop_action([float("nan"), 0.0, 0.0, 0.0, 0.0], 0.5)
    finally:
        arm.disconnect()
    assert "NaN" not in _state_text(tmp_path)


@pytest.mark.parametrize("cls", [SimSO101FollowerAdapter, SimSO101LeaderAdapter])
@pytest.mark.parametrize("field", ["joints_deg", "gripper"])
def test_a_state_file_holding_nan_is_refused_not_run(sim, tmp_path, caplog, cls, field):
    path = tmp_path / "sim-nan.json"
    state = {"type": "x", "joints_deg": [0.0, -98.0, 94.0, -94.0, 0.0], "gripper": 1.0, "torque": "on",
             "held": True}
    state[field] = [0.0, float("nan"), 94.0, -94.0, 0.0] if field == "joints_deg" else float("nan")
    path.write_text(json.dumps(state))
    arm = sim(cls=cls)

    with caplog.at_level(logging.ERROR):
        assert arm.connect() is False

    assert not arm.is_connected()
    assert "not a finite number" in caplog.text and str(path) in caplog.text
    assert "NaN" in path.read_text()

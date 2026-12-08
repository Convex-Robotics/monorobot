"""SO-101 joint limits and the rest pose margin.

``CAPABILITIES`` carry the vendored URDF's limits in radians, so ``SafetyMonitor`` refuses a target past a limit
before it reaches the driver. Every fold to rest keeps 2 degrees inside them.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ElementTree

import numpy as np
import pytest

from monorobot.hal.adapters.hf_so101.follower import (
    _URDF_PATH,
    ARM_MOTOR_NAMES,
    JOINT_LIMITS_DEG,
    JOINT_LIMITS_RAD,
    REST_POSE_DEG,
    REST_POSE_MARGIN_DEG,
    SO101FollowerAdapter,
    rest_pose_value,
    rest_target,
)
from monorobot.hal.adapters.sim_so101 import SimSO101FollowerAdapter
from monorobot.hal.safety import SafetyMonitor, SafetyViolation

ONE_DEG = math.radians(1.0)
MIDDLE = [0.0] * 5
REST = [0.0] + [math.radians(REST_POSE_DEG[name]) for name in ARM_MOTOR_NAMES[1:4]] + [0.0]


def _urdf_limits() -> dict[str, tuple[float, float]]:
    limits = {}
    for joint in ElementTree.parse(_URDF_PATH).getroot().iter("joint"):
        limit = joint.find("limit")
        if joint.get("type") == "revolute" and limit is not None:
            limits[joint.get("name")] = (float(limit.get("lower")), float(limit.get("upper")))
    return limits


def test_the_limits_are_the_urdfs_in_radians() -> None:
    urdf = _urdf_limits()
    assert JOINT_LIMITS_RAD == tuple(urdf[name] for name in ARM_MOTOR_NAMES)
    caps = SO101FollowerAdapter.CAPABILITIES
    assert caps["dof"] == 5
    assert caps["joint_limits_lo"] == [urdf[name][0] for name in ARM_MOTOR_NAMES]
    assert caps["joint_limits_hi"] == [urdf[name][1] for name in ARM_MOTOR_NAMES]
    assert JOINT_LIMITS_DEG[1] == pytest.approx((-100.0, 100.0), abs=1e-3)   # shoulder_lift, +-100 degrees


@pytest.mark.parametrize("cls", [SO101FollowerAdapter, SimSO101FollowerAdapter])
@pytest.mark.parametrize("joint", range(5))
@pytest.mark.parametrize("side", [0, 1])
def test_a_target_one_degree_past_a_limit_is_refused(cls, joint, side) -> None:
    target = list(MIDDLE)
    lo, hi = JOINT_LIMITS_RAD[joint]
    target[joint] = hi + ONE_DEG if side else lo - ONE_DEG
    with pytest.raises(SafetyViolation, match=f"Joint {joint}"):
        SafetyMonitor.for_adapter(cls).validate_call("move_joints", [target], {})
    with pytest.raises(SafetyViolation):
        SafetyMonitor.for_adapter(cls).validate_call("move_joints", [], {"joints": target, "speed": 0.5})


@pytest.mark.parametrize("cls", [SO101FollowerAdapter, SimSO101FollowerAdapter])
def test_a_wild_target_is_refused_and_the_rest_and_middle_poses_pass(cls) -> None:
    monitor = SafetyMonitor.for_adapter(cls)
    with pytest.raises(SafetyViolation):
        monitor.validate_call("move_joints", [[100.0, 0.0, 0.0, 0.0, 0.0]], {})
    monitor.validate_call("move_joints", [REST], {})
    monitor.validate_call("move_joints", [MIDDLE], {})
    at_the_limits = [hi for _, hi in JOINT_LIMITS_RAD]
    monitor.validate_call("move_joints", [at_the_limits], {})            # on a limit is still inside


def test_teleop_actions_stay_unchecked() -> None:
    monitor = SafetyMonitor.for_adapter(SO101FollowerAdapter)
    monitor.validate_call("send_teleop_action", [[100.0] * 5, 0.5], {})


def test_the_simulated_follower_refuses_it_in_process_too(tmp_path) -> None:
    from monorobot.hal.registry import load_adapter

    arm = load_adapter("sim_so101_follower", robot_id="sim-follower-1", state_dir=str(tmp_path), time_scale=20.0)
    assert arm.connect()
    try:
        before = arm.get_joint_positions()
        past = list(MIDDLE)
        past[1] = JOINT_LIMITS_RAD[1][0] - ONE_DEG
        with pytest.raises(SafetyViolation):
            arm.move_joints(past)
        assert arm.get_joint_positions() == before
    finally:
        arm.disconnect()


def test_without_degrees_the_limits_are_not_checked() -> None:
    """With ``use_degrees=False`` move_joints takes lerobot's -100..100 range, which radian limits don't describe."""
    arm = SO101FollowerAdapter(port="/dev/null", use_degrees=False)
    SafetyMonitor.for_adapter(arm).validate_call("move_joints", [[50.0, -90.0, 90.0, 0.0, 0.0]], {})
    assert SO101FollowerAdapter.CAPABILITIES["joint_limits_lo"]       # the class keeps them


def test_a_rest_pose_past_a_limit_folds_to_two_degrees_inside_it() -> None:
    lo = np.array([lo for lo, _ in JOINT_LIMITS_DEG])
    hi = np.array([hi for _, hi in JOINT_LIMITS_DEG])
    calibrated = [0.0, lo[1] - 1.0, hi[2] + 1.0, lo[3] - 1.0, 0.0]      # folded onto the stops
    target = rest_target(np.zeros(5), rest_pose_value(calibrated))
    np.testing.assert_allclose(target, [0.0, lo[1] + 2.0, hi[2] - 2.0, lo[3] + 2.0, 0.0])
    assert REST_POSE_MARGIN_DEG == 2.0


def test_a_rest_pose_well_inside_is_kept_as_it_is() -> None:
    calibrated = [3.0, -90.0, 85.0, -80.0, -2.0]
    np.testing.assert_array_equal(rest_target(np.zeros(5), rest_pose_value(calibrated)), calibrated)


def test_the_default_rest_pose_is_inside_the_limits_and_left_as_it_is() -> None:
    """``REST_POSE_DEG`` is the hardware-checked fold: 2 degrees or more inside, but wrist_flex only 1 (-94 of -95)."""
    target = rest_target(np.zeros(5), None)
    margins = [min(target[i] - lo, hi - target[i]) for i, (lo, hi) in enumerate(JOINT_LIMITS_DEG)]
    assert margins[1] >= REST_POSE_MARGIN_DEG and margins[2] >= REST_POSE_MARGIN_DEG
    assert margins[3] == pytest.approx(1.0, abs=1e-3)
    assert target[3] == REST_POSE_DEG["wrist_flex"] == -94.0


@pytest.mark.parametrize("bad", [[0.0, -150.0, 90.0, -90.0, 0.0], [0.0, -90.0, 90.0, -90.0, 200.0]])
def test_a_rest_pose_far_past_a_limit_is_refused(bad) -> None:
    with pytest.raises(ValueError, match="outside the arm's joint ranges"):
        rest_pose_value(bad)


def test_the_simulated_follower_folds_to_the_margin(tmp_path) -> None:
    import json

    lo = JOINT_LIMITS_DEG[1][0]
    arm = SimSO101FollowerAdapter(
        "sim-follower-1", state_dir=tmp_path, time_scale=50.0, rest_pose_deg=[0.0, lo - 1.0, 90.0, -90.0, 0.0],
    )
    assert arm.connect()
    arm.disconnect()                                       # on_exit "rest"
    state = json.loads((tmp_path / "sim-follower-1.json").read_text())
    assert state["joints_deg"][1] == pytest.approx(lo + 2.0, abs=0.01)
    assert state["torque"] == "off"

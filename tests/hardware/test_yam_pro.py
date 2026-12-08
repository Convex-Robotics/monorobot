"""Opt-in hardware diagnostics for one YAM Pro arm, leader or follower.

Select one role per run. Starting the SDK enables motors; connecting the linear follower gripper also
moves it through startup calibration. Support the arms before disconnect, which releases powered control.

Leader reads and measured-position hold:
    YAM_PRO_HARDWARE=1 YAM_PRO_LEADER_CHANNEL='<its CAN interface>' \
        uv run pytest tests/hardware/test_yam_pro.py -v -s --robot i2rt_yam_pro_leader

Follower, after clearing the gripper's travel:
    YAM_PRO_HARDWARE=1 YAM_PRO_ALLOW_GRIPPER_CALIBRATION=1 YAM_PRO_FOLLOWER_CHANNEL='<its CAN interface>' \
        uv run pytest tests/hardware/test_yam_pro.py -v -s --robot i2rt_yam_pro_follower

No CAN interface is guessed: can0 may be the other arm of a pair. These tests do not home the arm,
stream trajectories, cycle the gripper, or start teleoperation.
"""

from __future__ import annotations

import os
from collections.abc import Mapping

import numpy as np
import pytest

pytestmark = pytest.mark.hardware

ROLES = {"i2rt_yam_pro_leader", "i2rt_yam_pro_follower"}

def _hardware_config(robot_name: str, environ: Mapping[str, str]) -> dict:
    """Evaluate every opt-in before importing an adapter or its vendor SDK."""
    if robot_name not in ROLES:
        pytest.skip("Select --robot i2rt_yam_pro_leader or i2rt_yam_pro_follower")
    if environ.get("YAM_PRO_HARDWARE") != "1":
        pytest.skip("Set YAM_PRO_HARDWARE=1 to permit powered SDK startup")
    if robot_name == "i2rt_yam_pro_follower":
        if environ.get("YAM_PRO_ALLOW_GRIPPER_CALIBRATION") != "1":
            pytest.skip(
                "Clear gripper travel and set YAM_PRO_ALLOW_GRIPPER_CALIBRATION=1 "
                "to permit follower startup calibration"
            )
        return {
            "channel": _channel(environ, "YAM_PRO_FOLLOWER_CHANNEL"),
            "gripper_type": "linear_3507",
            "allow_gripper_calibration": True,
        }
    return {
        "channel": _channel(environ, "YAM_PRO_LEADER_CHANNEL"),
        "gripper_type": "yam_teaching_handle",
    }

def _channel(environ: Mapping[str, str], name: str) -> str:
    channel = environ.get(name, "").strip()
    if not channel:
        pytest.skip(f"Set {name} to this arm's CAN interface: none is guessed")
    return channel

@pytest.fixture(scope="module")
def yam_arm(robot_name):
    config = _hardware_config(robot_name, os.environ)

    from monorobot.hal.registry import load_adapter

    arm = load_adapter(robot_name, **config)
    try:
        if not arm.connect():
            pytest.fail(
                f"Could not connect {robot_name} on {config['channel']}; "
                "check adapter logs, CAN setup, and the pinned I2RT installation"
            )
        yield arm
    finally:
        arm.disconnect()

def test_connected_role_and_joint_feedback(yam_arm, robot_name):
    assert yam_arm.is_connected()
    joints = np.asarray(yam_arm.get_joint_positions())
    assert joints.shape == (6,)
    assert np.all(np.isfinite(joints))
    frame = yam_arm.get_telemetry()
    assert frame.robot == robot_name
    assert len(frame.joints) == 6
    assert np.all(np.isfinite(frame.joints))
    assert frame.ts > 0

def test_normalized_gripper_feedback(yam_arm):
    width = yam_arm.gripper_get_width()
    assert np.isfinite(width)
    assert 0.0 <= width <= 1.0
    gripper = yam_arm.get_telemetry().gripper
    assert np.isfinite(gripper)
    assert 0.0 <= gripper <= 1.0

def test_end_effector_pose_from_encoder_feedback(yam_arm):
    # This validates model/readback integration, not measured Cartesian accuracy.
    position, quaternion = yam_arm.get_end_effector_pose()
    assert position.shape == (3,)
    assert quaternion.shape == (4,)
    assert np.all(np.isfinite(position))
    assert np.all(np.isfinite(quaternion))
    assert np.linalg.norm(quaternion) == pytest.approx(1.0, abs=1e-6)

def test_powered_hold_latches_motion_commands(yam_arm):
    yam_arm.emergency_stop()
    assert yam_arm.is_stopped()
    assert yam_arm.is_connected()
    # Even if this guard regresses, the requested target is the measured pose.
    current = yam_arm.get_joint_positions()
    with pytest.raises(RuntimeError, match="stopped"):
        yam_arm.move_joints(current)

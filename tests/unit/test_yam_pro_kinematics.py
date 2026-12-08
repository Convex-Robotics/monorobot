"""Real pinned YAM models and optional IK against in-memory SDK state, with no connect() or CAN interface.

They need the YAM SDK and a compatible Mink.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from monorobot.hal.adapters.i2rt_yam_pro import YAMProFollowerAdapter, YAMProLeaderAdapter
from monorobot.hal.adapters.i2rt_yam_pro.common import YAM_PRO_JOINT_LIMITS

pytestmark = [pytest.mark.unit, pytest.mark.timeout(15)]
SEED = np.array([0.2, 1.0, 0.8, 0.3, -0.2, 0.1])

@pytest.fixture(params=["leader", "follower"])
def offline_model(request):
    """Use the SDK's real model selector, but supply only local encoder memory."""
    pytest.importorskip("mujoco")
    pytest.importorskip("scipy")
    utils = pytest.importorskip("i2rt.robots.utils")
    is_leader = request.param == "leader"
    gripper = "yam_teaching_handle" if is_leader else "linear_3507"
    site = "tcp_site" if is_leader else "grasp_site"
    xml = utils.GripperType.from_string_name(gripper).get_xml_path()

    class OfflineState:
        def __init__(self):
            self.xml_path = xml
            self.motor_chain = SimpleNamespace(running=True)
            # The pinned SDK permits its nominal arm range plus a 0.15 rad
            # buffer. Supply that exact inert boundary for command guards.
            self._joint_limits = YAM_PRO_JOINT_LIMITS + np.array([-0.15, 0.15])
            self.position = SEED.copy() if is_leader else np.append(SEED, 0.6)
            self.commands = []

        def get_joint_pos(self):
            return self.position.copy()

        def command_joint_pos(self, position):
            assert self.motor_chain.running
            assert position.shape == self.position.shape
            self.position = position.copy()
            self.commands.append(position.copy())

        def close(self):
            self.motor_chain.running = False

    adapter = (
        YAMProLeaderAdapter(channel="can1", initial_torque_mode="hold")
        if is_leader else YAMProFollowerAdapter(channel="can0")
    )
    # Bypass powered connection completely; exercise only the real model and
    # adapter math against this isolated, in-memory state/command sink.
    state = OfflineState()
    adapter._robot = state
    adapter._connected = True
    adapter._last_target = state.position.copy()
    try:
        yield adapter, state, xml, site
    finally:
        adapter.disconnect()

def test_fk_matches_sdk_selected_site_without_commands(offline_model):
    pytest.importorskip("mink")
    sdk = pytest.importorskip("i2rt.robots.kinematics")
    rotation = pytest.importorskip("scipy.spatial.transform").Rotation
    adapter, state, xml, site = offline_model
    expected = sdk.Kinematics(xml, site).fk(SEED.copy())

    xyz, quat = adapter.get_end_effector_pose()

    assert adapter._model.nq == 6
    assert adapter._site_name == site
    assert xyz.shape == (3,) and quat.shape == (4,)
    assert np.all(np.isfinite(xyz)) and np.all(np.isfinite(quat))
    assert np.linalg.norm(quat) == pytest.approx(1.0)
    np.testing.assert_allclose(xyz, expected[:3, 3], atol=1e-10)
    np.testing.assert_allclose(rotation.from_quat(quat).as_matrix(), expected[:3, :3], atol=1e-10)
    assert state.commands == []
    np.testing.assert_array_equal(state.position[:6], SEED)

def test_cartesian_ik_reaches_one_millimetre_target_in_real_model(offline_model):
    pytest.importorskip("mink")
    pytest.importorskip("quadprog")
    rotation = pytest.importorskip("scipy.spatial.transform").Rotation
    adapter, state, _, _ = offline_model
    xyz, quat = adapter.get_end_effector_pose()
    target = xyz + np.array([0.001, 0.0, 0.0])

    assert adapter.move_to_pose(tuple(target), tuple(quat), speed=0.1) is True

    actual_xyz, actual_quat = adapter.get_end_effector_pose()
    assert np.linalg.norm(actual_xyz - target) < 1e-4
    angular_error = (
        rotation.from_quat(actual_quat) * rotation.from_quat(quat).inv()
    ).magnitude()
    assert angular_error < 1e-4
    assert state.commands, "successful IK must deliver an arm target to the inert sink"
    assert np.linalg.norm(state.position[:6] - SEED) > 1e-5
    for command in state.commands:
        assert np.all(np.isfinite(command))
        assert np.all(command[:6] >= YAM_PRO_JOINT_LIMITS[:, 0])
        assert np.all(command[:6] <= YAM_PRO_JOINT_LIMITS[:, 1])
        if command.shape == (7,):
            assert command[6] == pytest.approx(0.6), (
                "Cartesian motion must preserve gripper opening"
            )

@pytest.mark.parametrize("preserve_orientation", [True, False])
def test_cartesian_waypoints_follow_line_and_slerp_in_real_model(
    offline_model, preserve_orientation, monkeypatch,
):
    pytest.importorskip("mink")
    pytest.importorskip("quadprog")
    sdk = pytest.importorskip("i2rt.robots.kinematics")
    transform = pytest.importorskip("scipy.spatial.transform")
    adapter, state, xml, site = offline_model
    start_xyz, start_quat = adapter.get_end_effector_pose()
    start_rotation = transform.Rotation.from_quat(start_quat)
    displacement = np.array([0.008, -0.004, 0.006])
    target_xyz = start_xyz + displacement
    target_rotation = (
        start_rotation if preserve_orientation else
        transform.Rotation.from_rotvec([0.035, -0.025, 0.04]) * start_rotation
    )
    orientation = None if preserve_orientation else tuple(target_rotation.as_quat())
    planner = adapter._get_kinematics()
    real_ik = planner.ik
    ik_targets = []

    def record_ik(target_pose, *args, **kwargs):
        ik_targets.append(np.asarray(target_pose).copy())
        return real_ik(target_pose, *args, **kwargs)

    monkeypatch.setattr(planner, "ik", record_ik)

    assert adapter.move_to_pose(tuple(target_xyz), orientation, speed=0.02) is True

    assert len(ik_targets) >= 3, "IK must solve a Cartesian path, not only its endpoint"
    waypoint_xyz = np.array([target[:3, 3] for target in ik_targets])
    waypoint_steps = np.diff(np.vstack([start_xyz, waypoint_xyz]), axis=0)
    assert np.max(np.linalg.norm(waypoint_steps, axis=1)) <= 0.005 + 1e-12
    assert len(state.commands) >= 3, "Cartesian motion must stream intermediate targets"
    command_joints = np.array([command[:6] for command in state.commands])
    assert np.all(np.isfinite(command_joints))
    assert np.all(command_joints >= YAM_PRO_JOINT_LIMITS[:, 0])
    assert np.all(command_joints <= YAM_PRO_JOINT_LIMITS[:, 1])
    increments = np.diff(np.vstack([SEED, command_joints]), axis=0)
    assert np.max(np.abs(increments)) <= 0.1
    if state.position.shape == (7,):
        np.testing.assert_allclose([command[6] for command in state.commands], 0.6)

    # Evaluate the actual joint commands against an independent SDK model;
    # checking only the final pose would miss a curved joint-space trajectory.
    kinematics = sdk.Kinematics(xml, site)
    rotations = transform.Rotation.from_quat(
        np.array([start_quat, target_rotation.as_quat()])
    )
    slerp = transform.Slerp([0.0, 1.0], rotations)
    fractions = []
    actual_poses = []
    for joints in command_joints:
        actual_pose = kinematics.fk(joints.copy())
        actual_poses.append(actual_pose.copy())
        fraction = np.dot(actual_pose[:3, 3] - start_xyz, displacement) / np.dot(
            displacement, displacement,
        )
        fractions.append(fraction)
        assert -0.01 <= fraction <= 1.01
        expected_xyz = start_xyz + displacement * fraction
        assert np.linalg.norm(actual_pose[:3, 3] - expected_xyz) < 1e-4
        actual_rotation = transform.Rotation.from_matrix(actual_pose[:3, :3])
        angular_error = (
            actual_rotation * slerp(np.clip(fraction, 0.0, 1.0)).inv()
        ).magnitude()
        # The real solver permits 1e-4 m position error, which also makes the
        # projected path fraction approximate during intermediate samples.
        assert angular_error < 1e-3
    assert np.all(np.diff(fractions) >= -1e-6), "the path must progress toward its target"
    assert np.linalg.norm(actual_poses[-1][:3, 3] - target_xyz) < 1e-4
    final_rotation = transform.Rotation.from_matrix(actual_poses[-1][:3, :3])
    assert (final_rotation * target_rotation.inv()).magnitude() < 1e-4

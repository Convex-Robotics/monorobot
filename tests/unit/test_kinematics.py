"""Unit tests for the FK/IK wrapper, against the vendored SO-101 URDF.

Pose helpers always run; tests that need placo skip without ``lerobot[kinematics]``.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from monorobot.hal.kinematics import (
    KinematicsExtraNotInstalled,
    pose_from_xyz_quat,
    xyz_quat_from_pose,
)

_HAS_PLACO = importlib.util.find_spec("placo") is not None
skip_no_placo = pytest.mark.skipif(
    not _HAS_PLACO,
    reason="lerobot[kinematics] not installed; run `uv sync --extra hf_so101_ik`",
)

class TestPoseHelpers:
    def test_pose_from_xyz_none_orientation_is_identity(self):
        T = pose_from_xyz_quat([0.1, 0.2, 0.3], None)
        assert T.shape == (4, 4)
        np.testing.assert_allclose(T[:3, 3], [0.1, 0.2, 0.3])
        np.testing.assert_allclose(T[:3, :3], np.eye(3), atol=1e-12)
        np.testing.assert_allclose(T[3, :], [0, 0, 0, 1])

    def test_xyz_quat_roundtrip(self):
        pos_in = np.array([0.35, -0.05, 0.22])
        quat_in = np.array([0.0172, 0.7069, 0.0172, 0.7069])
        quat_in = quat_in / np.linalg.norm(quat_in)
        T = pose_from_xyz_quat(pos_in, quat_in)
        pos_out, quat_out = xyz_quat_from_pose(T)
        np.testing.assert_allclose(pos_out, pos_in, atol=1e-12)
        # Quaternion signs may flip (q and -q represent the same rotation).
        assert np.allclose(quat_out, quat_in, atol=1e-8) or np.allclose(
            quat_out, -quat_in, atol=1e-8
        )

    def test_pose_from_xyz_quat_shapes(self):
        T = pose_from_xyz_quat([0, 0, 0], [0, 0, 0, 1])
        assert T.shape == (4, 4)
        np.testing.assert_allclose(T, np.eye(4), atol=1e-12)

class TestKinematicsExtraNotInstalled:
    def test_error_class_is_import_error(self):
        assert issubclass(KinematicsExtraNotInstalled, ImportError)

ARM_JOINT_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
]
_URDF = (
    Path(__file__).parent.parent.parent
    / "monorobot/hal/adapters/hf_so101/urdf/so101_new_calib.urdf"
)

@pytest.fixture(scope="module")
def wrapper():
    from monorobot.hal.kinematics import RobotKinematicsWrapper

    if not _URDF.is_file():
        pytest.skip(f"Vendored URDF missing at {_URDF}")
    return RobotKinematicsWrapper(
        urdf_path=_URDF,
        joint_names=ARM_JOINT_NAMES,
        target_frame="gripper_frame_link",
    )

@skip_no_placo
class TestForwardKinematics:
    def test_fk_at_home_returns_4x4(self, wrapper):
        T = wrapper.fk(np.zeros(5))
        assert T.shape == (4, 4)
        np.testing.assert_allclose(T[3, :], [0, 0, 0, 1], atol=1e-10)

    def test_fk_home_position_matches_reference(self, wrapper):
        """SO-101 home puts the EE ~391 mm forward, 227 mm up; pins the vendored URDF's geometry."""
        T = wrapper.fk(np.zeros(5))
        pos = T[:3, 3]
        np.testing.assert_allclose(pos[0], 0.3914, atol=0.001)
        np.testing.assert_allclose(pos[1], 0.0, atol=0.001)
        np.testing.assert_allclose(pos[2], 0.2265, atol=0.001)

    def test_fk_shape_validation(self, wrapper):
        with pytest.raises(ValueError, match="expects 5 joints"):
            wrapper.fk(np.zeros(4))
        with pytest.raises(ValueError, match="expects 5 joints"):
            wrapper.fk(np.zeros(6))

    def test_fk_deterministic(self, wrapper):
        q = np.deg2rad([10.0, -20.0, 30.0, -15.0, 5.0])
        T1 = wrapper.fk(q)
        T2 = wrapper.fk(q)
        np.testing.assert_allclose(T1, T2, atol=1e-15)

@skip_no_placo
class TestInverseKinematics:
    @pytest.mark.parametrize(
        "start_deg,delta_m",
        [
            ([0, 0, 0, 0, 0], [-0.03, 0.02, 0.03]),
            ([0, 0, 0, 0, 0], [-0.05, 0.0, 0.05]),
            ([0, 0, 0, 0, 0], [-0.02, -0.02, 0.02]),
            ([5, -20, 30, -10, 0], [0.02, 0.02, -0.02]),
            ([-15, -30, 45, -5, 10], [0.02, -0.02, 0.03]),
        ],
    )
    def test_ik_converges_to_reachable_target(self, wrapper, start_deg, delta_m):
        q_start = np.deg2rad(start_deg)
        T_start = wrapper.fk(q_start)
        T_target = T_start.copy()
        T_target[:3, 3] += np.array(delta_m)

        q, iters, err_m = wrapper.ik_converge(
            T_target, q_start, orientation_weight=0.0, max_iters=200
        )
        assert iters < 200, f"IK failed to converge in 200 iters (err={err_m*1000:.2f}mm)"
        assert err_m < 1e-3, f"IK position error {err_m*1000:.3f}mm > 1mm"

    def test_ik_noop_on_current_pose(self, wrapper):
        """A zero-iteration no-op here is what makes move_to_pose(get_end_effector_pose()) safe to call."""
        q = np.deg2rad([5.0, -20.0, 30.0, -10.0, 0.0])
        T = wrapper.fk(q)
        _, iters, err = wrapper.ik_converge(T, q, orientation_weight=0.01)
        assert iters == 0, f"expected no-op, got {iters} iters"
        assert err < 1e-9

    def test_ik_reports_error_on_unreachable_target(self, wrapper):
        """A target 67 cm from the base is beyond the SO-101 workspace (about 54 cm)."""
        T = np.eye(4)
        T[:3, 3] = [0.6, 0.0, 0.3]
        _, iters, err = wrapper.ik_converge(
            T, np.zeros(5), orientation_weight=0.0, max_iters=100
        )
        assert iters == 100
        assert err > 0.01, "unreachable target should report >1cm error"

    def test_ik_escapes_home_singularity(self, wrapper):
        """The all-zeros home is singular for placo's Jacobian; ik_converge's perturbation must escape it."""
        T_home = wrapper.fk(np.zeros(5))
        T_target = T_home.copy()
        T_target[:3, 3] += np.array([0.05, 0.03, -0.03])
        q, iters, err = wrapper.ik_converge(
            T_target, np.zeros(5), orientation_weight=0.0, max_iters=200
        )
        assert err < 1e-3, (
            f"IK stuck at home singularity (err={err*1000:.2f}mm after {iters} iters)"
        )

@skip_no_placo
class TestCartesianPath:
    def test_path_endpoints_match(self, wrapper):
        T_start = wrapper.fk(np.zeros(5))
        T_end = T_start.copy()
        T_end[:3, 3] += np.array([0.05, 0.03, -0.02])
        path = wrapper.plan_cartesian_path(T_start, T_end, num_waypoints=20)
        assert len(path) == 20
        np.testing.assert_allclose(path[0], T_start, atol=1e-12)
        np.testing.assert_allclose(path[-1], T_end, atol=1e-12)

    def test_path_translation_is_linear(self, wrapper):
        T_start = wrapper.fk(np.deg2rad([0, -20, 30, -10, 0]))
        T_end = T_start.copy()
        T_end[:3, 3] += np.array([0.06, 0.0, 0.0])
        path = wrapper.plan_cartesian_path(T_start, T_end, num_waypoints=7)
        # 6 equal steps of 1 cm along x
        for i, T in enumerate(path):
            expected_x = T_start[0, 3] + i * 0.01
            np.testing.assert_allclose(T[0, 3], expected_x, atol=1e-12)

    def test_path_requires_at_least_two_waypoints(self, wrapper):
        T = np.eye(4)
        with pytest.raises(ValueError, match="num_waypoints must be >= 2"):
            wrapper.plan_cartesian_path(T, T, num_waypoints=1)

@skip_no_placo
class TestFullPipeline:
    def test_interpolated_move_reaches_reachable_target(self, wrapper):
        q_start = np.deg2rad([0, -15, 25, -10, 0])
        T_start = wrapper.fk(q_start)
        T_target = T_start.copy()
        T_target[:3, 3] += np.array([0.04, 0.03, -0.02])

        path = wrapper.plan_cartesian_path(T_start, T_target, num_waypoints=15)
        q = q_start.copy()
        for T_wp in path:
            q, _, _ = wrapper.ik_converge(
                T_wp, q, orientation_weight=0.0, max_iters=50, pos_tol_m=5e-4
            )
        final_err_m = float(np.linalg.norm(wrapper.fk(q)[:3, 3] - T_target[:3, 3]))
        assert final_err_m < 1e-3, f"path convergence err={final_err_m*1000:.3f}mm > 1mm"


def test_ik_step_asks_lerobot_for_one_placo_step() -> None:
    """lerobot 0.7's ``inverse_kinematics`` runs 8 placo steps a call unless told otherwise; ``ik_step`` and the
    stall check of ``ik_converge`` count one."""
    from monorobot.hal.kinematics import RobotKinematicsWrapper

    asked: list[dict] = []

    class _Kin:
        def inverse_kinematics(self, q_deg, target, **kwargs):
            asked.append(kwargs)
            return q_deg

    wrapper = object.__new__(RobotKinematicsWrapper)
    wrapper._kin = _Kin()
    wrapper.joint_names = list(ARM_JOINT_NAMES)
    wrapper.ik_step(np.eye(4), np.zeros(5))
    assert asked == [{"orientation_weight": 0.01, "max_iters": 1}]


@skip_no_placo
def test_ik_step_is_one_placo_step_of_lerobots_solver() -> None:
    """Step for step the joints of lerobot's own solver asked for one step a call (as lerobot 0.6 always ran),
    and not those of its default 8. placo keeps state between calls, so each side gets a fresh solver."""
    from lerobot.model.kinematics import RobotKinematics

    from monorobot.hal.kinematics import RobotKinematicsWrapper

    def fresh() -> RobotKinematicsWrapper:
        return RobotKinematicsWrapper(urdf_path=_URDF, joint_names=ARM_JOINT_NAMES, target_frame="gripper_frame_link")

    def lerobots() -> RobotKinematics:
        return RobotKinematics(str(_URDF.resolve()), target_frame_name="gripper_frame_link",
                               joint_names=list(ARM_JOINT_NAMES))

    target = fresh().fk(np.deg2rad([10.0, -10.0, 20.0, 30.0, 0.0]))
    ours, theirs, eight = fresh(), lerobots(), lerobots()
    q_ours = np.deg2rad([0.0, -30.0, 40.0, 20.0, 0.0])
    q_theirs = np.rad2deg(q_ours)
    for _ in range(4):
        q_ours = ours.ik_step(target, q_ours)
        q_theirs = theirs.inverse_kinematics(q_theirs, target, orientation_weight=0.01, max_iters=1)
        np.testing.assert_allclose(q_ours, np.deg2rad(q_theirs), atol=1e-9)
    first = np.deg2rad(eight.inverse_kinematics(np.array([0.0, -30.0, 40.0, 20.0, 0.0]), target,
                                                orientation_weight=0.01))
    assert not np.allclose(first, fresh().ik_step(target, np.deg2rad([0.0, -30.0, 40.0, 20.0, 0.0])), atol=1e-6)

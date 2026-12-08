"""``monorobot.sdk.kinematics.al5d``: the AL5D's FK and IK with a gripper pitch, and the adapter kept as it was."""

from __future__ import annotations

import math

import numpy as np
import pytest

from monorobot.hal.adapters.lynxmotion_al5d import kinematics as kin
from monorobot.hal.adapters.lynxmotion_al5d.adapter import AL5DAdapter
from monorobot.sdk.kinematics.al5d import (
    JOINT_LIMITS_DEG,
    AL5DPose,
    Unreachable,
    al5d_fk,
    al5d_ik,
    al5d_ik_any_pitch,
)

pytestmark = pytest.mark.unit

L1, L2, L3 = kin.L_SHOULDER_ELBOW, kin.L_ELBOW_WRIST, kin.L_WRIST_GRIPPER


# The adapter's FK and IK as they were before they moved to kinematics.py, kept here to prove the
# adapter's move_to_pose has not changed.
def _old_fk(joints: list[float]) -> list[float]:
    base, shoulder, elbow, wrist = joints[:4]
    a1 = shoulder
    a2 = shoulder + elbow
    a3 = shoulder + elbow + wrist
    r = L1 * math.cos(a1) + L2 * math.cos(a2) + L3 * math.cos(a3)
    z_from_shoulder = L1 * math.sin(a1) + L2 * math.sin(a2) + L3 * math.sin(a3)
    z = z_from_shoulder + kin.BASE_HEIGHT_M
    x = r * math.cos(base)
    y = r * math.sin(base)
    return [x, y, z, 0.0, 0.0, math.sin(base / 2), math.cos(base / 2)]


def _old_ik(position: tuple[float, float, float]) -> list[float] | None:
    x, y, z = position
    if z < 0:
        return None
    base = math.atan2(y, x)
    r = math.sqrt(x**2 + y**2)
    r_target = r - L3
    z_target = z - kin.BASE_HEIGHT_M
    d_sq = r_target**2 + z_target**2
    d = math.sqrt(d_sq)
    if d > L1 + L2 or d < abs(L1 - L2):
        return None
    cos_theta2 = float(np.clip((d_sq - L1**2 - L2**2) / (2 * L1 * L2), -1.0, 1.0))
    theta2 = -math.acos(cos_theta2)
    k1 = L1 + L2 * math.cos(theta2)
    k2 = L2 * math.sin(theta2)
    theta1 = math.atan2(z_target, r_target) - math.atan2(k2, k1)
    result = [base, theta1, theta2, -(theta1 + theta2)]
    for i in range(4):
        result[i] = float(np.clip(result[i], kin.JOINT_LIMITS[i, 0], kin.JOINT_LIMITS[i, 1]))
    if math.dist(_old_fk(result)[:3], (x, y, z)) > kin.IK_TOLERANCE_M:
        return None
    return result


@pytest.fixture
def adapter() -> AL5DAdapter:
    return AL5DAdapter(port="/dev/cu.usbserial-TEST")


def _reachable_targets(n: int, seed: int) -> list[tuple[float, float, float]]:
    """``n`` targets (metres) the old IK reached, drawn at random over the arm's reach."""
    rng = np.random.default_rng(seed)
    out: list[tuple[float, float, float]] = []
    while len(out) < n:
        target = (float(rng.uniform(-0.1, 0.45)), float(rng.uniform(-0.4, 0.4)), float(rng.uniform(0.0, 0.45)))
        if _old_ik(target) is not None:
            out.append(target)
    return out


# --------------------------------------------------------------------------- the adapter, unchanged


def test_the_adapter_ik_matches_the_old_code_on_200_reachable_targets(adapter):
    for target in _reachable_targets(200, seed=11):
        old = _old_ik(target)
        new = adapter._solve_ik(target)
        assert new is not None, target
        assert np.allclose(new, old, rtol=0, atol=1e-9), (target, new, old)


def test_al5d_ik_with_clip_matches_the_old_code_at_pitch_0(adapter):
    for target in _reachable_targets(200, seed=12):
        old = _old_ik(target)
        new = al5d_ik(*(v * 1000.0 for v in target), clip=True)
        assert np.allclose([math.radians(v) for v in new], old, rtol=0, atol=1e-9), (target, new, old)


def test_the_adapter_refuses_what_the_old_code_refused(adapter):
    rng = np.random.default_rng(13)
    refused = 0
    for _ in range(400):
        target = (float(rng.uniform(-0.6, 0.6)), float(rng.uniform(-0.6, 0.6)), float(rng.uniform(-0.1, 0.6)))
        old = _old_ik(target)
        new = adapter._solve_ik(target)
        assert (old is None) == (new is None), target
        refused += old is None
    assert refused > 50


def test_the_adapter_fk_matches_the_old_code(adapter):
    rng = np.random.default_rng(14)
    for _ in range(200):
        joints = [float(rng.uniform(lo, hi)) for lo, hi in kin.JOINT_LIMITS]
        assert adapter._forward_kinematics(joints) == pytest.approx(_old_fk(joints), abs=1e-12)


def test_a_near_limit_target_is_clipped_for_the_adapter_and_refused_for_apps():
    """The base needs half a degree past its limit: clipping it moves the tip about 2 mm."""
    joints_deg = (90.5, 90.0, -90.0, 0.0)                  # the base's limit is 90
    raw = kin.fk_rad([math.radians(v) for v in joints_deg])
    target_mm = tuple(v * 1000.0 for v in raw[:3])
    clipped = al5d_ik(*target_mm, clip=True)
    assert clipped[0] == pytest.approx(90.0)
    pose = al5d_fk(clipped)
    assert math.dist((pose.x_mm, pose.y_mm, pose.z_mm), target_mm) < 5.0
    with pytest.raises(Unreachable, match="a joint past its limit"):
        al5d_ik(*target_mm)


# --------------------------------------------------------------------------- FK and IK with a pitch


def test_the_limits_in_degrees_are_the_adapters():
    assert np.allclose(np.radians(JOINT_LIMITS_DEG), kin.JOINT_LIMITS, atol=1e-12)


def test_fk_reports_pitch_and_yaw():
    pose = al5d_fk((30.0, 90.0, -90.0, -45.0))
    assert isinstance(pose, AL5DPose)
    assert pose.pitch_deg == pytest.approx(-45.0)
    assert pose.yaw_deg == pytest.approx(30.0)
    assert math.atan2(pose.y_mm, pose.x_mm) == pytest.approx(math.radians(30.0))


def test_fk_at_home_has_the_forearm_level():
    """Shoulder up, elbow back to level, wrist straight: the tip is level with the elbow's end, one upper arm high."""
    pose = al5d_fk((0.0, 90.0, -90.0, 0.0))
    assert pose.x_mm == pytest.approx((L2 + L3) * 1000.0)
    assert pose.z_mm == pytest.approx((kin.BASE_HEIGHT_M + L1) * 1000.0)
    assert pose.pitch_deg == pytest.approx(0.0)


@pytest.mark.parametrize("pitch", [-90.0, -75.0, -60.0, -45.0, -30.0, -15.0, 0.0])
def test_fk_ik_round_trips_over_a_grid(pitch):
    solved = 0
    for x in np.linspace(80.0, 380.0, 7):
        for y in np.linspace(-200.0, 200.0, 5):
            for z in np.linspace(0.0, 300.0, 6):
                try:
                    joints = al5d_ik(float(x), float(y), float(z), pitch_deg=pitch)
                except Unreachable:
                    continue
                solved += 1
                pose = al5d_fk(joints)
                assert (pose.x_mm, pose.y_mm, pose.z_mm) == pytest.approx((x, y, z), abs=1e-6)
                assert pose.pitch_deg == pytest.approx(pitch, abs=1e-6)
                for value, (lo, hi) in zip(joints, JOINT_LIMITS_DEG, strict=True):
                    assert lo - 1e-6 <= value <= hi + 1e-6
    assert solved >= 20, f"only {solved} grid points reached at pitch {pitch}"


def test_the_wrist_is_the_pitch_less_shoulder_and_elbow():
    base, shoulder, elbow, wrist = al5d_ik(200.0, 50.0, 60.0, pitch_deg=-60.0)
    assert wrist == pytest.approx(-60.0 - shoulder - elbow)
    assert base == pytest.approx(math.degrees(math.atan2(50.0, 200.0)))


def test_tool_mm_lengthens_the_gripper():
    joints = (0.0, 90.0, -90.0, -90.0)                     # pointing straight down
    bare, pen = al5d_fk(joints), al5d_fk(joints, tool_mm=30.0)
    assert pen.z_mm == pytest.approx(bare.z_mm - 30.0)
    assert pen.x_mm == pytest.approx(bare.x_mm)
    solved = al5d_ik(200.0, 0.0, 20.0, pitch_deg=-90.0, tool_mm=30.0)
    tip = al5d_fk(solved, tool_mm=30.0)
    assert (tip.x_mm, tip.y_mm, tip.z_mm) == pytest.approx((200.0, 0.0, 20.0), abs=1e-6)
    assert not np.allclose(solved, al5d_ik(200.0, 0.0, 20.0, pitch_deg=-90.0))


# --------------------------------------------------------------------------- refusals


def test_a_target_below_the_table_is_refused():
    with pytest.raises(Unreachable, match="below the table"):
        al5d_ik(200.0, 0.0, -1.0)


def test_a_wrist_below_the_table_is_refused():
    """Shoulder low, forearm down, gripper tilted up: the tip is above the table, the wrist under it."""
    joints_deg = (0.0, 2.0, -40.0, 85.0)
    points = kin.fk_points_rad([math.radians(v) for v in joints_deg])
    assert points[1][2] < 0 < points[2][2]
    target_mm = tuple(v * 1000.0 for v in points[2])
    with pytest.raises(Unreachable, match="below the table .the wrist"):
        al5d_ik(*target_mm, pitch_deg=47.0)
    al5d_ik(*target_mm, pitch_deg=47.0, clip=True)          # the adapter's rule checks only the target's height


def test_a_target_out_of_reach_is_refused():
    with pytest.raises(Unreachable, match="out of reach"):
        al5d_ik(900.0, 0.0, 50.0)
    with pytest.raises(Unreachable, match="out of reach"):
        al5d_ik(86.0, 0.0, 90.0)                           # the wrist would sit on the shoulder


def test_a_joint_past_its_limit_is_refused():
    with pytest.raises(Unreachable, match="a joint past its limit"):
        al5d_ik(-200.0, 0.0, 100.0)                        # behind the arm: the base would turn 180 degrees


def test_unreachable_is_a_value_error():
    assert issubclass(Unreachable, ValueError)


# --------------------------------------------------------------------------- any pitch


def test_any_pitch_takes_the_preferred_pitch_when_it_works():
    joints, pitch = al5d_ik_any_pitch(220.0, 0.0, 40.0, prefer_deg=-45.0)
    assert pitch == -45.0
    assert joints == pytest.approx(al5d_ik(220.0, 0.0, 40.0, pitch_deg=-45.0))


def test_any_pitch_goes_outward_from_the_preferred_one():
    """Far out and low, straight down can't reach: the nearest pitch that can is used."""
    x, z = 380.0, 30.0
    with pytest.raises(Unreachable):
        al5d_ik(x, 0.0, z, pitch_deg=-90.0)
    joints, pitch = al5d_ik_any_pitch(x, 0.0, z, prefer_deg=-90.0, step_deg=5.0)
    assert -90.0 < pitch <= 0.0 and pitch % 5.0 == 0.0
    for nearer in np.arange(-90.0, pitch, 5.0):
        with pytest.raises(Unreachable):
            al5d_ik(x, 0.0, z, pitch_deg=float(nearer))
    pose = al5d_fk(joints)
    assert (pose.x_mm, pose.z_mm, pose.pitch_deg) == pytest.approx((x, z, pitch), abs=1e-6)


def test_any_pitch_stays_inside_its_range():
    with pytest.raises(Unreachable, match="no pitch from -90 to -60 works"):
        al5d_ik_any_pitch(380.0, 0.0, 30.0, prefer_deg=-90.0, lo_deg=-90.0, hi_deg=-60.0)


def test_any_pitch_refuses_a_preference_outside_its_range():
    with pytest.raises(ValueError, match="outside"):
        al5d_ik_any_pitch(200.0, 0.0, 50.0, prefer_deg=10.0)

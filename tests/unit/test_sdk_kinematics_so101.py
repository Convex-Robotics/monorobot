"""``monorobot.sdk.kinematics.so101``: the SO-101's kinematics and the pose planner's checks and refusals."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from monorobot.sdk.kinematics import so101
from monorobot.sdk.kinematics.so101 import (
    CHECK_FRAMES,
    ENVELOPE_DEG,
    JOINTS,
    PlanError,
    SO101Kinematics,
    SO101Planner,
    urdf_path,
)
from monorobot.sdk.motion import NEAR_DEG_S, Segment

pytestmark = pytest.mark.unit

REST_DEG = (0.0, -98.0, 94.0, -94.0, 0.0)      # the follower's folded rest pose
MID_DEG = (10.0, -20.0, 30.0, 10.0, 5.0)
LOOK_DEG = (0.0, -60.0, -35.0, 85.0, 0.0)      # upper arm back, forearm up, gripper level
UNDER_TABLE_DEG = (0.0, 60.0, 30.0, 60.0, 0.0)  # leaning far forward: the tip goes under the table


@pytest.fixture(scope="module")
def planner() -> SO101Planner:
    return SO101Planner()


def urdf_limits_deg() -> list[tuple[float, float]]:
    """The follower's joint limits from its URDF, in degrees, in ``JOINTS`` order."""
    from monorobot.hal.adapters.hf_so101.follower import _URDF_PATH

    limits: dict[str, tuple[float, float]] = {}
    for joint in ET.parse(_URDF_PATH).getroot().iter("joint"):
        limit = joint.find("limit")
        if joint.get("name") in JOINTS and limit is not None:
            limits[joint.get("name", "")] = (math.degrees(float(limit.get("lower", "0"))),
                                             math.degrees(float(limit.get("upper", "0"))))
    return [limits[name] for name in JOINTS]


def _target(planner: SO101Planner, pan_deg: float, distance_mm: float, z_mm: float) -> tuple[float, float, float]:
    """A point ``distance_mm`` from the pan axis, toward a pan of ``pan_deg`` (positive turns to the arm's right)."""
    ax, ay = (v * 1000.0 for v in planner.kin.pan_axis_xy)
    a = math.radians(-pan_deg)
    return ax + distance_mm * math.cos(a), ay + distance_mm * math.sin(a), z_mm


# --------------------------------------------------------------------------- kinematics


def test_the_kinematics_agree_with_the_engines():
    from monorobot.hal.adapters.hf_so101.follower import _URDF_PATH
    from monorobot.hal.kinematics import URDFChainKinematics

    ours = SO101Kinematics()
    engine = URDFChainKinematics(_URDF_PATH, list(JOINTS))
    rng = np.random.default_rng(7)
    for _ in range(200):
        q = [rng.uniform(lo, hi) for lo, hi in urdf_limits_deg()]
        assert np.allclose(ours.tip(q), engine.fk([math.radians(v) for v in q]), atol=1e-9)


def test_the_planner_finds_the_urdf_the_engine_ships():
    from monorobot.hal.adapters.hf_so101.follower import _URDF_PATH

    assert urdf_path().resolve() == _URDF_PATH.resolve()


def test_the_envelope_sits_inside_the_urdf_limits():
    for name, (u_lo, u_hi) in zip(JOINTS, urdf_limits_deg(), strict=True):
        lo, hi = ENVELOPE_DEG[name]
        assert u_lo < lo and hi < u_hi, name
        if name == "shoulder_pan":
            assert (lo, hi) == (-60.0, 60.0)
        else:
            # at least 10 degrees inside, and less than a degree more
            assert u_lo + 10.0 - 0.05 <= lo < u_lo + 11.0 and u_hi - 11.0 < hi <= u_hi - 10.0 + 0.05, name


def test_frames_are_metres_with_the_table_at_zero():
    kin = SO101Kinematics()
    frames = kin.frames(LOOK_DEG)
    assert set(CHECK_FRAMES) <= set(frames)
    assert all(f.shape == (4, 4) for f in frames.values())
    heights = kin.heights_mm(LOOK_DEG)
    assert heights.shape == (len(CHECK_FRAMES),)
    assert heights == pytest.approx([frames[f][2, 3] * 1000.0 for f in CHECK_FRAMES])
    assert 0.0 < heights.min() < 600.0
    assert np.array_equal(kin.tip(LOOK_DEG), frames["gripper_frame_link"])
    assert all(abs(v) < 0.1 for v in kin.pan_axis_xy)


def test_a_urdf_that_moves_other_joints_is_refused(tmp_path):
    bad = tmp_path / "bad.urdf"
    bad.write_text(urdf_path().read_text().replace('name="wrist_roll"', 'name="wrist_twist"'))
    with pytest.raises(PlanError, match="chain moves"):
        SO101Kinematics(bad)


# --------------------------------------------------------------------------- solve


@pytest.mark.parametrize(("kind", "z_mm"), [("hover", 80.0), ("dip", 60.0), ("grasp", 20.0), ("drop", 100.0)])
@pytest.mark.parametrize("pan", [45.0, 15.0, -15.0, -45.0])
def test_solve_puts_the_tip_on_target_inside_every_limit(planner, kind, z_mm, pan):
    target = _target(planner, pan, 220.0, z_mm)
    joints = planner.solve(target, kind=kind, pan_hint_deg=pan)
    assert len(joints) == 5 and all(math.isfinite(v) for v in joints)
    tip = planner.kin.tip(joints)[:3, 3] * 1000.0
    assert np.linalg.norm(tip - target) <= so101.FK_TOLERANCE_MM
    assert planner.tilt_deg(joints) <= so101.MAX_TILT_DEG[kind] + 1e-6
    for name, value in zip(JOINTS, joints, strict=True):
        lo, hi = ENVELOPE_DEG[name]
        assert lo - 1e-6 <= value <= hi + 1e-6, name
    assert planner.kin.heights_mm(joints).min() >= so101.FLOOR_MM - 1e-6


def test_solve_keeps_the_roll(planner):
    joints = planner.solve(_target(planner, 0.0, 220.0, 80.0), kind="hover", pan_hint_deg=0.0, roll_deg=30.0)
    assert joints[4] == 30.0


def test_a_target_out_of_reach_is_refused_with_a_reason(planner):
    with pytest.raises(PlanError, match=r"^hover: the arm can't reach it \(the tip ends"):
        planner.solve((900.0, 0.0, 80.0), kind="hover", pan_hint_deg=0.0)


def test_a_grasp_below_the_floor_is_refused(planner):
    with pytest.raises(PlanError):
        planner.solve(_target(planner, 0.0, 220.0, 2.0), kind="grasp", pan_hint_deg=0.0)


def test_an_unknown_kind_is_refused(planner):
    with pytest.raises(ValueError, match="not a kind of pose"):
        planner.solve(_target(planner, 0.0, 220.0, 80.0), kind="swoop", pan_hint_deg=0.0)


def test_reachable_is_solve_without_raising(planner):
    assert planner.reachable(_target(planner, 30.0, 220.0, 80.0))
    assert planner.reachable(_target(planner, -30.0, 200.0, 20.0), kind="grasp")
    assert not planner.reachable((900.0, 0.0, 80.0))
    assert not planner.reachable(_target(planner, 0.0, 220.0, 2.0), kind="grasp")


def test_plan_error_is_a_value_error():
    assert issubclass(PlanError, ValueError)


# --------------------------------------------------------------------------- check_pose


def test_the_pose_check_refuses_a_pose_outside_the_envelope(planner):
    with pytest.raises(PlanError, match="outside the envelope"):
        planner.check_pose((70.0, 0.0, 0.0, 0.0, 0.0))


def test_the_pose_check_refuses_a_pose_under_the_floor_and_names_the_point(planner):
    assert set(so101.POINT_NAMES) == set(CHECK_FRAMES)
    with pytest.raises(PlanError, match="above the table") as info:
        planner.check_pose(UNDER_TABLE_DEG)
    assert any(f"the {name} would be" in str(info.value) for name in so101.POINT_NAMES.values())


def test_the_pose_check_refuses_a_pose_off_its_target(planner):
    target = _target(planner, 15.0, 220.0, 80.0)
    hover = planner.solve(target, kind="hover", pan_hint_deg=15.0)
    planner.check_pose(hover, target, kind="hover")
    with pytest.raises(PlanError, match="mm away"):
        planner.check_pose(hover, (300.0, 0.0, 80.0), kind="hover")


def test_the_pose_check_refuses_a_lean_past_the_kinds_limit(planner):
    target = _target(planner, 0.0, 220.0, 80.0)
    hover = planner.solve(target, kind="hover", pan_hint_deg=0.0)
    tilted = list(hover)
    tilted[3] -= 30.0
    tip = planner.kin.tip(tilted)[:3, 3] * 1000.0
    assert planner.tilt_deg(tilted) > 20.0
    with pytest.raises(PlanError, match="would lean"):
        planner.check_pose(tilted, tip, kind="hover")
    planner.check_pose(tilted, tip, kind="pose")           # "pose" has no tilt check


def test_the_planner_takes_its_own_floor_tolerance_and_tilts():
    strict = SO101Planner(floor_mm=180.0)
    with pytest.raises(PlanError, match="at least 180"):
        strict.check_pose(MID_DEG)                             # its lowest point is about 152 mm up
    strict.check_pose(LOOK_DEG)                                # about 197 mm
    custom = SO101Planner(max_tilt_deg={"hover": 5.0, "peek": 40.0})
    assert custom.max_tilt_deg["hover"] == 5.0 and custom.max_tilt_deg["peek"] == 40.0
    assert custom.max_tilt_deg["grasp"] == so101.MAX_TILT_DEG["grasp"]
    loose = SO101Planner(fk_tolerance_mm=500.0)
    hover = loose.solve(_target(loose, 0.0, 220.0, 80.0), kind="hover", pan_hint_deg=0.0)
    loose.check_pose(hover, (400.0, 0.0, 80.0), kind="hover")


def test_the_engine_check_refuses_when_the_engine_disagrees(planner, monkeypatch):
    target = _target(planner, 0.0, 220.0, 80.0)
    hover = planner.solve(target, kind="hover", pan_hint_deg=0.0)
    shifted = SO101Planner(planner.kin)
    real = shifted._engine_fk

    def off_by_a_centimetre(joints_deg):
        t = real(joints_deg).copy()
        t[0, 3] += 0.01
        return t

    monkeypatch.setattr(shifted, "_engine_fk", off_by_a_centimetre)
    with pytest.raises(PlanError, match="engine's kinematics"):
        shifted.check_pose(hover, target, kind="hover")


# --------------------------------------------------------------------------- paths


def test_the_path_check_accepts_a_line_above_the_table(planner):
    hover = planner.solve(_target(planner, 15.0, 220.0, 80.0), kind="hover", pan_hint_deg=15.0)
    planner.check_path(LOOK_DEG, hover, "to the hover")


def test_the_path_check_refuses_a_line_into_the_table(planner):
    with pytest.raises(PlanError, match=r"^into the table: the .* would pass"):
        planner.check_path(LOOK_DEG, UNDER_TABLE_DEG, "into the table")


def test_lowest_on_path_samples_every_degree(planner):
    low = planner.lowest_on_path(LOOK_DEG, UNDER_TABLE_DEG)
    assert low.shape == (len(CHECK_FRAMES),)
    assert np.all(low <= planner.kin.heights_mm(LOOK_DEG) + 1e-9)
    assert np.all(low <= planner.kin.heights_mm(UNDER_TABLE_DEG) + 1e-9)


@pytest.mark.parametrize("start", [REST_DEG, MID_DEG, (0.0, 0.0, 0.0, 0.0, 0.0)])
def test_the_start_check_accepts_the_usual_start_poses(planner, start):
    planner.check_start(start, LOOK_DEG)


def test_the_start_check_refuses_a_way_into_the_table(planner):
    with pytest.raises(PlanError, match="into the table"):
        planner.check_start((0.0, 20.0, -5.0, 74.0, 0.0), UNDER_TABLE_DEG)


def test_the_motion_check_accepts_a_point_and_back(planner):
    target = _target(planner, -15.0, 220.0, 80.0)
    hover = planner.solve(target, kind="hover", pan_hint_deg=-15.0)
    dip = planner.solve((target[0], target[1], 60.0), kind="dip", pan_hint_deg=-15.0)
    planner.check_motion(LOOK_DEG, [
        Segment(hover, 0.1, NEAR_DEG_S, "to the spot"),
        Segment(dip, 0.1, NEAR_DEG_S, "pointing"),
        Segment(LOOK_DEG, 0.1, NEAR_DEG_S, "back to look"),
    ], "pointing")


def test_the_motion_check_refuses_a_goal_outside_the_envelope(planner):
    with pytest.raises(PlanError, match="too far: .* outside the envelope"):
        planner.check_motion(LOOK_DEG, [Segment((70.0, 0.0, 0.0, 0.0, 0.0), 0.0, NEAR_DEG_S, "too far")], "a test")


def test_the_motion_check_refuses_a_path_into_the_table(planner):
    """Both goals are fine on their own; the straight line between them is not."""
    a, b = (0.0, 52.0, 62.0, 66.0, 0.0), (0.0, -41.0, 43.0, 48.0, 0.0)
    for pose in (a, b):
        planner.check_pose(pose)
    with pytest.raises(PlanError):
        planner.check_path(a, b, "probe")
    with pytest.raises(PlanError, match=r"^a sweep, second: the .* would pass"):
        planner.check_motion(a, [Segment(a, 0.0, NEAR_DEG_S, "first"), Segment(b, 0.0, NEAR_DEG_S, "second")],
                             "a sweep")

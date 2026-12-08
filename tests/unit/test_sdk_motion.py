"""``monorobot.sdk.motion``: paced segments, the one speed rule, envelopes, and what each arm is sent."""

from __future__ import annotations

import math

import pytest

from monorobot.sdk import motion
from monorobot.sdk.kinematics import so101
from monorobot.sdk.kinematics.al5d import JOINT_LIMITS_DEG
from monorobot.sdk.motion import (
    AIR_DEG_S,
    CARRY_DEG_S,
    ENVELOPES_DEG,
    GRIPPER_FULL_S,
    MAX_STEP_DEG,
    MIN_GLIDE_S,
    NEAR_DEG_S,
    Glide,
    MotionRunner,
    Segment,
    Tick,
    clip_to_envelope,
    envelope_for,
    inside_envelope,
    send_tick,
    speed,
    step_toward,
    top_deg_s,
)

pytestmark = pytest.mark.unit

LOOK_DEG = (0.0, -60.0, -35.0, 85.0, 0.0)
REST_DEG = (0.0, -98.0, 94.0, -94.0, 0.0)
EPS = 1e-9


def run(start, gripper, segments, rate_hz):
    runner = MotionRunner(start, gripper, segments, rate_hz)
    ticks = []
    while (tick := runner.step()) is not None:
        ticks.append(tick)
        assert len(ticks) < 100_000
    return runner, ticks


def assert_paced(start, start_gripper, ticks, rate_hz):
    """Each sent target within ``top_deg_s / rate_hz`` (so at most 3 degrees) of the last, and the
    gripper's full travel taking at least a second."""
    limit = top_deg_s(rate_hz) / rate_hz
    assert limit <= MAX_STEP_DEG + EPS
    prev, prev_g = list(start), start_gripper
    for i, tick in enumerate(ticks):
        if not tick.send:
            assert tick.joints_deg == prev
            continue
        step = max(abs(a - b) for a, b in zip(prev, tick.joints_deg, strict=True))
        assert step <= limit + EPS, f"tick {i} ({tick.label}) moves {step:.3f} degrees"
        assert abs(tick.gripper - prev_g) <= 1.0 / (GRIPPER_FULL_S * rate_hz) + EPS, f"tick {i}: the gripper snaps"
        prev, prev_g = tick.joints_deg, tick.gripper


# --------------------------------------------------------------------------- the speed rule


def test_the_top_speed_is_capped_by_the_step_and_the_rate():
    assert top_deg_s(30) == 45.0
    assert top_deg_s(10) == 30.0
    assert top_deg_s(100) == AIR_DEG_S
    assert top_deg_s(5) == 15.0


def test_named_speeds_at_10_hz():
    assert speed(AIR_DEG_S, 10) == 30.0
    assert speed(CARRY_DEG_S, 10) == 30.0
    assert speed(NEAR_DEG_S, 10) == 15.0
    assert speed(AIR_DEG_S, 30) == 45.0


def test_a_rate_of_zero_is_refused():
    with pytest.raises(ValueError):
        top_deg_s(0)


def test_a_45_degree_segment_is_refused_at_10_hz_and_accepted_at_30():
    seg = Segment(LOOK_DEG, 0.0, AIR_DEG_S, "fast")
    with pytest.raises(ValueError, match="over the top speed at 10 Hz"):
        MotionRunner(REST_DEG, 0.0, [seg], 10)
    _, ticks = run(REST_DEG, 0.0, [seg], 30)
    assert_paced(REST_DEG, 0.0, ticks, 30)


@pytest.mark.parametrize("bad", [0.5, 0.0, -5.0, 45.5, 90.0])
def test_a_segment_refuses_a_speed_outside_1_to_45(bad):
    with pytest.raises(ValueError, match="speed"):
        Segment(LOOK_DEG, 0.0, bad, "bad")


@pytest.mark.parametrize("bad", [-0.1, 1.1])
def test_a_segment_refuses_a_gripper_outside_0_to_1(bad):
    with pytest.raises(ValueError, match="gripper"):
        Segment(LOOK_DEG, bad, NEAR_DEG_S, "bad")


def test_a_segment_refuses_a_goal_that_is_not_finite_and_a_negative_hold():
    with pytest.raises(ValueError, match="finite"):
        Segment((0.0, math.nan, 0.0, 0.0, 0.0), 0.0, NEAR_DEG_S, "bad")
    with pytest.raises(ValueError, match="hold_s"):
        Segment(LOOK_DEG, 0.0, NEAR_DEG_S, "bad", hold_s=-1.0)


def test_a_goal_of_the_wrong_length_is_refused():
    with pytest.raises(ValueError, match="joints"):
        MotionRunner(REST_DEG, 0.0, [Segment((0.0, 0.0, 0.0, 0.0), 0.0, NEAR_DEG_S, "short")], 30)


# --------------------------------------------------------------------------- the runner


@pytest.mark.parametrize("rate_hz", [10, 30])
@pytest.mark.parametrize("start", [REST_DEG, (10.0, -20.0, 30.0, 10.0, 5.0)])
def test_every_target_follows_the_step_rule(rate_hz, start):
    segs = [
        Segment(LOOK_DEG, 0.1, speed(AIR_DEG_S, rate_hz), "to look"),
        Segment((20.0, 10.0, 20.0, 60.0, 0.0), 0.7, speed(CARRY_DEG_S, rate_hz), "out"),
        Segment((20.0, 20.0, 30.0, 60.0, 0.0), 0.0, NEAR_DEG_S, "down", hold_s=0.3),
        Segment(LOOK_DEG, 1.0, speed(AIR_DEG_S, rate_hz), "back"),
    ]
    runner, ticks = run(start, 0.0, segs, rate_hz)
    assert_paced(start, 0.0, ticks, rate_hz)
    assert runner.done and runner.at == (pytest.approx(list(LOOK_DEG)), pytest.approx(1.0))
    assert ticks[-1].joints_deg == pytest.approx(list(LOOK_DEG))


def test_near_the_table_the_arm_moves_slowly():
    a, b = (20.0, 10.0, 20.0, 60.0, 0.0), (20.0, 30.0, 40.0, 50.0, 0.0)
    _, ticks = run(a, 0.0, [Segment(b, 0.0, NEAR_DEG_S, "down")], 30)
    prev = list(a)
    for tick in ticks:
        assert max(abs(x - y) for x, y in zip(prev, tick.joints_deg)) <= NEAR_DEG_S / 30 + EPS
        prev = tick.joints_deg


def test_a_glide_lasts_its_gap_over_its_speed():
    glide = Glide((0.0, 0.0), (30.0, 10.0), 15.0, 30, min_s=MIN_GLIDE_S)
    assert glide.duration_s == pytest.approx(2.0) and glide.ticks == 60
    out = [glide.next() for _ in range(glide.ticks)]
    assert glide.done and out[-1] == ([30.0, 10.0], None)


def test_the_gripper_takes_at_least_a_second_to_open_fully():
    _, ticks = run(LOOK_DEG, 0.0, [Segment(LOOK_DEG, 1.0, AIR_DEG_S, "open")], 30)
    assert len(ticks) >= 30 and ticks[-1].gripper == pytest.approx(1.0)
    assert_paced(LOOK_DEG, 0.0, ticks, 30)


def test_a_hold_sends_nothing():
    _, ticks = run(LOOK_DEG, 0.0, [Segment(LOOK_DEG, 0.0, NEAR_DEG_S, "wait", hold_s=0.5)], 30)
    assert len(ticks) == 15 and not any(t.send for t in ticks)
    assert all(t.label == "wait" for t in ticks)


def test_say_comes_with_the_first_tick_of_its_segment():
    segs = [
        Segment(LOOK_DEG, 0.0, NEAR_DEG_S, "first", hold_s=0.1, say="One."),
        Segment((5.0, -60.0, -35.0, 85.0, 0.0), 0.0, NEAR_DEG_S, "second", say="Two."),
    ]
    _, ticks = run(LOOK_DEG, 0.0, segs, 30)
    said = [(t.say, t.label) for t in ticks if t.say]
    assert said == [("One.", "first"), ("Two.", "second")]


def test_an_empty_motion_is_done_at_once():
    runner = MotionRunner(LOOK_DEG, 0.5, [], 30)
    assert runner.done and runner.step() is None and runner.at == (list(LOOK_DEG), 0.5)


# --------------------------------------------------------------------------- envelopes


def test_the_so101_envelope_is_the_planners():
    assert ENVELOPES_DEG["hf_so101_follower"] == so101.ENVELOPE_DEG
    assert envelope_for("hf_so101_follower") == so101.ENVELOPE_DEG


def test_the_al5d_envelope_is_its_limits_less_10_degrees():
    env = ENVELOPES_DEG["lynxmotion_al5d"]
    assert env == {"base": (-80.0, 80.0), "shoulder": (10.0, 170.0), "elbow": (-170.0, -10.0), "wrist": (-80.0, 80.0)}
    for (lo, hi), (l_lo, l_hi) in zip(env.values(), JOINT_LIMITS_DEG, strict=True):
        assert (lo, hi) == (l_lo + 10.0, l_hi - 10.0)


def test_a_simulated_follower_gets_the_so101_envelope():
    assert envelope_for("sim_so101_follower") == so101.ENVELOPE_DEG


@pytest.mark.parametrize("robot_type", ["irobot_create2", "softbank_pepper", "sim_so101_leader", "no_such_robot"])
def test_another_type_is_refused(robot_type):
    with pytest.raises(ValueError, match="don't know the robot type"):
        envelope_for(robot_type)


def test_clip_and_inside():
    env = ENVELOPES_DEG["lynxmotion_al5d"]
    assert clip_to_envelope([100.0, 0.0, -90.0, -85.0], env) == [80.0, 10.0, -90.0, -80.0]
    assert inside_envelope([80.0, 10.0, -90.0, -80.0], env)
    assert not inside_envelope([80.1, 10.0, -90.0, -80.0], env)
    assert inside_envelope([80.0 + 1e-7, 10.0, -90.0, -80.0], env)
    with pytest.raises(ValueError):
        inside_envelope([0.0, 90.0, -90.0], env)


def test_step_toward_keeps_to_the_line_and_the_step():
    assert step_toward([0.0, 0.0], [6.0, 3.0]) == [3.0, 1.5]
    assert step_toward([0.0, 0.0], [2.0, -1.0]) == [2.0, -1.0]
    assert step_toward([0.0, 0.0], [10.0, 0.0], max_step_deg=1.0) == [1.0, 0.0]
    here = [0.0, 0.0, 0.0]
    for _ in range(100):
        nxt = step_toward(here, [40.0, -20.0, 7.0])
        assert max(abs(a - b) for a, b in zip(here, nxt)) <= MAX_STEP_DEG + EPS
        here = nxt
    assert here == [40.0, -20.0, 7.0]


# --------------------------------------------------------------------------- send_tick


class FakeSO101:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def send_teleop_action(self, arm_joints_rad, gripper_width):
        self.calls.append(("send_teleop_action", list(arm_joints_rad), gripper_width))
        return True

    def move_joints(self, *args, **kwargs):
        raise AssertionError("move_joints must never be sent to an SO-101")


class FakeAL5D:
    def __init__(self, gripper_ok: bool = True) -> None:
        self.calls: list[tuple] = []
        self.gripper_ok = gripper_ok

    def move_joints(self, joints, speed=0.5, duration_ms=None):
        self.calls.append(("move_joints", list(joints), duration_ms))
        return True

    def gripper_open(self, width=None):
        self.calls.append(("gripper_open",))
        return self.gripper_ok

    def gripper_close(self, force=10.0):
        self.calls.append(("gripper_close",))
        return self.gripper_ok

    def send_teleop_action(self, *args, **kwargs):
        raise AssertionError("the AL5D has no teleop action")


@pytest.mark.parametrize("robot_type", ["hf_so101_follower", "sim_so101_follower"])
def test_an_so101_gets_teleop_actions_in_radians(robot_type):
    robot = FakeSO101()
    tick = Tick([10.0, -20.0, 30.0, 45.0, 0.0], 0.4, True, "t")
    assert send_tick(robot, robot_type, tick, rate_hz=30) is True
    assert robot.calls == [("send_teleop_action", pytest.approx([math.radians(v) for v in tick.joints_deg]), 0.4)]


def test_a_tick_that_holds_sends_nothing():
    so, al = FakeSO101(), FakeAL5D()
    assert send_tick(so, "hf_so101_follower", Tick(list(LOOK_DEG), 0.0, False, "hold"), rate_hz=30) is True
    assert send_tick(al, "lynxmotion_al5d", Tick([0.0, 90.0, -90.0, 0.0], 0.0, False, "hold"), rate_hz=10) is True
    assert so.calls == [] and al.calls == []


def test_an_al5d_gets_paced_moves_and_gripper_commands_only_on_crossings():
    robot = FakeAL5D()
    joints = [0.0, 90.0, -90.0, 0.0]
    for g in (0.0, 0.2, 0.49, 0.5, 0.9, 1.0, 0.7, 0.4, 0.1):
        assert send_tick(robot, "lynxmotion_al5d", Tick(joints, g, True, "t"), rate_hz=10)
    moves = [c for c in robot.calls if c[0] == "move_joints"]
    grips = [c[0] for c in robot.calls if c[0] != "move_joints"]
    assert len(moves) == 9
    assert all(m[1] == pytest.approx([math.radians(v) for v in joints]) and m[2] == 100 for m in moves)
    assert grips == ["gripper_close", "gripper_open", "gripper_close"]


def test_an_al5d_move_lasts_one_tick_and_at_least_20_ms():
    robot = FakeAL5D()
    send_tick(robot, "lynxmotion_al5d", Tick([0.0, 90.0, -90.0, 0.0], 1.0, True, "t"), rate_hz=30)
    send_tick(robot, "lynxmotion_al5d", Tick([0.0, 90.0, -90.0, 0.0], 1.0, True, "t"), rate_hz=200)
    assert [c[2] for c in robot.calls if c[0] == "move_joints"] == [33, 20]


def test_a_refused_gripper_command_is_tried_again_next_tick():
    robot = FakeAL5D(gripper_ok=False)
    tick = Tick([0.0, 90.0, -90.0, 0.0], 1.0, True, "t")
    assert send_tick(robot, "lynxmotion_al5d", tick, rate_hz=10) is False
    robot.gripper_ok = True
    assert send_tick(robot, "lynxmotion_al5d", tick, rate_hz=10) is True
    assert send_tick(robot, "lynxmotion_al5d", tick, rate_hz=10) is True
    assert [c[0] for c in robot.calls if c[0] != "move_joints"] == ["gripper_open", "gripper_open"]


def test_send_tick_refuses_another_type_and_the_wrong_joint_count():
    with pytest.raises(ValueError, match="don't know the robot type"):
        send_tick(FakeSO101(), "irobot_create2", Tick([0.0], 0.0, True, "t"), rate_hz=10)
    with pytest.raises(ValueError, match="expected 5 joints"):
        send_tick(FakeSO101(), "hf_so101_follower", Tick([0.0, 0.0, 0.0, 0.0], 0.0, True, "t"), rate_hz=30)


def test_a_whole_al5d_motion_at_10_hz_stays_in_its_envelope_and_steps():
    env = envelope_for("lynxmotion_al5d")
    start = [0.0, 90.0, -90.0, 0.0]
    segs = [
        Segment((30.0, 60.0, -100.0, -40.0), 1.0, speed(AIR_DEG_S, 10), "out"),
        Segment((30.0, 50.0, -110.0, -30.0), 0.0, NEAR_DEG_S, "down"),
        Segment(tuple(start), 1.0, speed(CARRY_DEG_S, 10), "back"),
    ]
    robot = FakeAL5D()
    runner = MotionRunner(start, 1.0, segs, 10)
    prev = list(start)
    while (tick := runner.step()) is not None:
        assert inside_envelope(tick.joints_deg, env)
        assert max(abs(a - b) for a, b in zip(prev, tick.joints_deg)) <= MAX_STEP_DEG + EPS
        send_tick(robot, "lynxmotion_al5d", tick, rate_hz=10)
        prev = tick.joints_deg
    assert [c[0] for c in robot.calls if c[0] != "move_joints"] == ["gripper_open", "gripper_close", "gripper_open"]


def test_the_module_names_only_the_two_arms():
    assert set(motion.ENVELOPES_DEG) == {"hf_so101_follower", "lynxmotion_al5d"}

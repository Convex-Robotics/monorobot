"""``hal.pacing.waypoints``: a big joint move as a ramp of small goals."""

from __future__ import annotations

import math

import numpy as np
import pytest

from monorobot.hal import pacing
from monorobot.hal.pacing import RATE_HZ, SMALL_GAP_DEG, duration_s, peak_speed_deg_s, waypoints

START = np.array([0.0, -40.0, 20.0, 20.0, 0.0])


def _steps(start, plan) -> np.ndarray:
    return np.diff(np.vstack([start, *plan]), axis=0)


def test_the_contract_numbers() -> None:
    assert (pacing.TOP_SPEED_DEG_S, pacing.MIN_SPEED, pacing.MAX_SPEED) == (180.0, 0.05, 1.0)
    assert (SMALL_GAP_DEG, RATE_HZ, pacing.RAMP_FRACTION) == (3.0, 50, 0.2)
    assert peak_speed_deg_s(0.5) == 90.0


@pytest.mark.parametrize(("speed", "peak"), [
    (0.0, 9.0), (0.01, 9.0), (0.05, 9.0), (0.3, 54.0), (1.0, 180.0), (7, 180.0),
])
def test_speed_is_clamped(speed, peak) -> None:
    assert peak_speed_deg_s(speed) == pytest.approx(peak)


@pytest.mark.parametrize("speed", [float("nan"), float("inf"), "fast", None, True])
def test_a_speed_that_is_not_a_number_is_refused(speed) -> None:
    with pytest.raises(ValueError, match="speed"):
        waypoints(START, START + 1.0, speed)
    with pytest.raises(ValueError, match="speed"):
        waypoints(START, START + 90.0, speed)


@pytest.mark.parametrize("gap", [0.0, 1.0, 2.9, 3.0])
def test_a_small_gap_is_one_goal(gap) -> None:
    goal = START.copy()
    goal[2] += gap
    plan = waypoints(START, goal, 0.5)
    assert len(plan) == 1
    np.testing.assert_array_equal(plan[0], goal)


def test_a_big_gap_is_a_ramp_no_faster_than_the_peak() -> None:
    goal = START + np.array([150.0, 30.0, -60.0, 0.0, 10.0])
    plan = waypoints(START, goal, 0.3)
    peak_step = 0.3 * 180.0 / RATE_HZ

    assert len(plan) == math.ceil(duration_s(150.0, 0.3) * RATE_HZ)
    np.testing.assert_array_equal(plan[-1], goal)
    steps = _steps(START, plan)
    assert np.abs(steps).max() <= peak_step + 1e-9
    assert np.abs(steps[:, 0]).max() == pytest.approx(peak_step, rel=0.02)
    fraction = (np.vstack(plan) - START) / (goal - START + (goal == START))
    for joint in (1, 2, 4):
        np.testing.assert_allclose(fraction[:, joint], fraction[:, 0], atol=1e-12)
    np.testing.assert_allclose(np.vstack(plan)[:, 3], START[3])
    assert np.all(np.diff(fraction[:, 0]) > 0)


def test_it_starts_and_ends_smoothly() -> None:
    plan = waypoints(START, START + np.array([0.0, 0.0, 0.0, 0.0, 120.0]), 0.5)
    steps = np.abs(_steps(START, plan)[:, 4])
    peak = steps.max()
    ramp = int(len(plan) * pacing.RAMP_FRACTION)
    assert steps[0] < 0.05 * peak and steps[-1] < 0.05 * peak
    assert np.all(np.diff(steps[:ramp]) > 0)
    assert np.all(np.diff(steps[-ramp:]) < 0)
    np.testing.assert_allclose(steps[ramp + 1:-ramp - 1], peak, rtol=1e-9)


def test_the_move_takes_the_gap_at_the_peak_plus_the_ramps() -> None:
    # Each ramp covers its share at half the peak, so the move takes 1 / 0.8 of gap / peak.
    assert duration_s(90.0, 0.5) == pytest.approx(1.25)
    assert duration_s(150.0, 0.3) == pytest.approx(150 / 54 / 0.8)
    plan = waypoints(START, START + np.array([90.0, 0, 0, 0, 0]), 0.5)
    assert len(plan) / RATE_HZ == pytest.approx(1.25, abs=1 / RATE_HZ)


def test_the_slowest_move_fits_the_follower_rpc_timeout() -> None:
    from monorobot.hal.adapters.hf_so101.follower import JOINT_LIMITS_DEG, SO101FollowerAdapter

    widest = max(hi - lo for lo, hi in JOINT_LIMITS_DEG)
    assert duration_s(widest, pacing.MIN_SPEED) + 1.0 < SO101FollowerAdapter.RPC_TIMEOUT_S


def test_shapes_must_match_and_be_finite() -> None:
    with pytest.raises(ValueError, match="joints"):
        waypoints([0.0] * 5, [0.0] * 4, 0.5)
    with pytest.raises(ValueError, match="finite"):
        waypoints([0.0] * 5, [float("nan")] + [0.0] * 4, 0.5)


def test_the_lead_numbers() -> None:
    from monorobot.hal.adapters.sim_so101.follower import BIG_GOAL_DEG

    assert (pacing.MAX_LEAD_DEG, pacing.TELEOP_MAX_LEAD_DEG, pacing.CATCH_UP_S) == (10.0, 90.0, 2.0)
    # A tick at the top speed (3.6) plus 4 degrees of sag still fits; a cut goal is never a jump.
    assert pacing.TOP_SPEED_DEG_S / RATE_HZ + 4.0 < pacing.MAX_LEAD_DEG < BIG_GOAL_DEG
    # Teleop's goals alone may lead the arm further than a jump: the sim still counts those (big_goals).
    assert BIG_GOAL_DEG < pacing.TELEOP_MAX_LEAD_DEG


def test_a_goal_near_the_arm_is_left_as_it_is() -> None:
    here = START + np.array([0.5, -2.0, 1.0, 9.0, -10.0])
    goal, cut = pacing.cap_lead(here, START)
    np.testing.assert_array_equal(goal, here)
    assert cut == 0.0


def test_each_joint_is_brought_to_within_the_cap_toward_its_goal() -> None:
    goal, cut = pacing.cap_lead(START + np.array([46.0, -25.0, 3.0, 0.0, -10.5]), START)
    np.testing.assert_allclose(goal, START + np.array([10.0, -10.0, 3.0, 0.0, -10.0]))
    assert cut == pytest.approx(36.0)                     # how far past the cap the farthest joint was


def test_a_cap_per_joint() -> None:
    goal, cut = pacing.cap_lead([20.0, 20.0, 20.0], [0.0, 0.0, 0.0], [5.0, 30.0, 20.0])
    np.testing.assert_allclose(goal, [5.0, 20.0, 20.0])
    assert cut == pytest.approx(15.0)


def test_a_joint_that_is_not_a_number_is_left_as_asked() -> None:
    goal, cut = pacing.cap_lead([40.0, float("nan"), 3.0], [0.0, 0.0, float("nan")])
    assert goal[0] == 10.0 and math.isnan(goal[1]) and goal[2] == 3.0
    assert cut == pytest.approx(30.0)


def test_a_goal_continues_a_stream_within_10_degrees_of_its_last_goal_on_every_joint() -> None:
    last = np.array([0.0, 10.0, -20.0])
    assert pacing.continues(last + [9.5, -9.5, 0.0], last)
    assert not pacing.continues(last + [10.5, 0.0, 0.0], last)
    assert not pacing.continues(last, None)
    assert not pacing.continues(last + [float("nan"), 0.0, 0.0], last)


def _stream(asked, seen, *, sent=None, stalled=False, held=False) -> pacing.TeleopStream:
    asked = np.asarray(asked, dtype=float)
    flags = np.zeros(asked.shape, dtype=bool)
    return pacing.TeleopStream(
        asked.copy(), asked, np.asarray(seen, dtype=float), asked.copy() if sent is None else np.asarray(sent, float),
        flags | stalled, flags | held,
    )


ENCODER_STEP_DEG = 360.0 / 4096


def test_the_stall_threshold_is_about_three_encoder_steps() -> None:
    """Over the read noise of a blocked joint (a step either way), under what a joint chasing a goal moves a tick."""
    assert pacing.STALL_PROGRESS_DEG == 0.25
    assert 2 * ENCODER_STEP_DEG < pacing.STALL_PROGRESS_DEG < 3 * ENCODER_STEP_DEG


def test_a_joint_is_stalled_when_it_made_no_progress_toward_a_goal_that_asked_it_to_move() -> None:
    """Joint by joint: blocked, pushed back, moving, left where it was, and a reading that isn't a number."""
    stream = _stream(asked=[50.0, 50.0, -50.0, 0.0, 50.0], seen=[0.0, 0.0, 0.0, 0.0, 0.0])
    here = np.array([0.1, -0.3, -0.5, 0.0, float("nan")])
    assert pacing.stalled(stream, here).tolist() == [True, True, False, False, True]


def test_teleop_caps_widen_a_steady_stream_and_narrow_a_start_or_a_jump() -> None:
    narrow, wide = np.full(3, 10.0), np.full(3, 90.0)
    stream = _stream(asked=[50.0, 50.0, 50.0], seen=[0.0, 0.0, 0.0])
    decided = pacing.teleop_caps(stream, [53.0, 53.0, 53.0], [1.0, 1.0, 1.0], narrow, wide)
    assert decided.steady and decided.caps.tolist() == [90.0, 90.0, 90.0]
    decided = pacing.teleop_caps(stream, [65.0, 53.0, 53.0], [1.0, 1.0, 1.0], narrow, wide)
    assert not decided.steady and decided.caps.tolist() == [10.0, 10.0, 10.0]
    decided = pacing.teleop_caps(None, [5.0, 5.0, 5.0], [0.0, 0.0, 0.0], narrow, wide)
    assert not decided.steady and decided.caps.tolist() == [10.0, 10.0, 10.0]


def test_a_joint_is_held_after_two_stalled_goals_in_a_row_not_one() -> None:
    narrow, wide = np.full(2, 10.0), np.full(2, 90.0)
    first = pacing.teleop_caps(_stream([50.0, 50.0], [0.0, 0.0]), [53.0, 53.0], [0.0, 1.0], narrow, wide)
    assert first.stalled.tolist() == [True, False] and first.caps.tolist() == [90.0, 90.0]
    again = _stream([50.0, 50.0], [0.0, 0.0], stalled=np.array([True, False]))
    second = pacing.teleop_caps(again, [53.0, 53.0], [0.0, 0.0], narrow, wide)
    assert second.held.tolist() == [True, False] and second.caps.tolist() == [10.0, 90.0]


def test_a_held_joint_stays_held_until_its_goal_is_near_the_goal_sent() -> None:
    narrow, wide = np.full(1, 10.0), np.full(1, 90.0)
    held = _stream([50.0], [0.0], sent=[10.0], stalled=True, held=True)
    jitter = pacing.teleop_caps(held, [53.0], [3 * ENCODER_STEP_DEG], narrow, wide)
    assert not jitter.stalled[0] and jitter.held[0] and jitter.caps[0] == 10.0
    moving = pacing.teleop_caps(held, [53.0], [5.0], narrow, wide)
    assert moving.held[0] and moving.caps[0] == 10.0
    back = _stream([15.0], [0.0], sent=[10.0], stalled=True, held=True)
    near = pacing.teleop_caps(back, [19.5], [5.0], narrow, wide)
    assert not near.held[0] and near.caps[0] == 90.0


def test_the_next_stream_keeps_the_goal_as_asked_when_steady_as_sent_when_it_started() -> None:
    asked, sent, here = [60.0, 0.0], [10.0, 0.0], [0.0, 0.0]
    steady = pacing.TeleopCaps(np.full(2, 90.0), True, np.array([True, False]), np.array([False, True]), np.zeros(2))
    start = pacing.TeleopCaps(np.full(2, 10.0), False, np.zeros(2, bool), np.zeros(2, bool), np.zeros(2))
    after = pacing.next_stream(asked, sent, here, steady)
    assert after.continue_from.tolist() == asked and after.sent_goal.tolist() == sent
    assert after.measured_pose.tolist() == here
    assert after.stalled.tolist() == [True, False] and after.held.tolist() == [False, True]
    assert pacing.next_stream(asked, sent, here, start).continue_from.tolist() == sent

"""``move_joints`` is paced on the SO-101 follower and the simulated one.

A position-controlled servo given one far goal goes there at full speed, so a big target is streamed as
``hal.pacing`` waypoints, one goal per bus transaction, stoppable between two of them.
"""

from __future__ import annotations

import logging
import threading
import time

import numpy as np
import pytest

from monorobot.hal.adapters.hf_so101.follower import SO101FollowerAdapter
from monorobot.hal.adapters.sim_so101 import SimSO101FollowerAdapter
from monorobot.hal.pacing import RATE_HZ, duration_s

from .test_so101_follower_adapter import (  # noqa: F401 — fixtures
    fake_lerobot,
    instant_moves,
    no_hf_cache_variables,
)
from .test_so101_move_to_pose import GRIPPER, START_RAD, _SaggingServos

START_DEG = np.degrees(START_RAD)


@pytest.fixture
def follower(request):
    """``make(droop_deg)``: a connected follower on fake servos that record every goal."""
    _, device = request.getfixturevalue("fake_lerobot")

    def make(droop_deg=(0.0,) * 5, **kwargs):
        servos = _SaggingServos([], droop_deg=droop_deg)
        device.get_observation.side_effect = servos.read
        device.registers["present"] = servos.present
        device.send_action.side_effect = servos.write
        arm = SO101FollowerAdapter(port="/dev/null", calibrate_on_connect=False, **kwargs)
        assert arm.connect() is True
        return arm, servos

    return make


def _goal(**offsets_deg: float) -> np.ndarray:
    """START_DEG with some joints moved: ``_goal(j0=150)``."""
    goal = START_DEG.copy()
    for name, value in offsets_deg.items():
        goal[int(name[1:])] += value
    return goal


def test_a_150_degree_move_is_a_ramp_of_small_goals(follower, instant_moves) -> None:  # noqa: F811
    arm, servos = follower()
    target = _goal(j4=150.0, j1=-60.0)                     # wrist_roll 150 degrees, shoulder_lift 60
    began = instant_moves.now

    assert arm.move_joints(list(np.radians(target)), speed=0.3) is True

    goals = np.array(servos.goals)
    np.testing.assert_allclose(goals[-1], target, atol=1e-9)
    # Peak 0.3 x 180 = 54 deg/s at 50 goals a second: about 1.1 degrees between goals, never over 3.
    steps = np.abs(np.diff(np.vstack([START_DEG, goals]), axis=0))
    assert steps.max() <= 54.0 / RATE_HZ + 1e-9 < 3.0
    assert len(goals) >= duration_s(150.0, 0.3) * RATE_HZ > 150
    took = instant_moves.now - began
    assert took >= 150.0 / 54.0                            # never faster than speed x 180 deg/s
    assert took == pytest.approx(duration_s(150.0, 0.3), rel=0.05)   # 3.5 s, the ramps included
    assert set(servos.grippers) == {GRIPPER}


def test_a_paced_move_reads_back_nothing(follower, instant_moves) -> None:  # noqa: F811
    arm, servos = follower()
    reads = servos.reads
    assert arm.move_joints(list(np.radians(_goal(j1=60.0))))
    assert servos.reads == reads                           # it starts from the last goal sent
    # Each goal reads where the arm is, in its own bus step, only to keep it near (pacing.MAX_LEAD_DEG).
    assert servos.present_reads == len(servos.goals)


def test_a_2_degree_move_is_one_goal_sent_at_once(follower, instant_moves) -> None:  # noqa: F811
    arm, servos = follower()
    began = instant_moves.now
    assert arm.move_joints(list(np.radians(_goal(j1=2.0, j3=-2.0)))) is True
    assert len(servos.goals) == 1
    np.testing.assert_allclose(servos.goals[0], _goal(j1=2.0, j3=-2.0))
    assert instant_moves.now == began


def test_the_gap_is_measured_from_the_last_goal_not_the_sagging_arm(follower, instant_moves) -> None:  # noqa: F811
    arm, servos = follower(droop_deg=(0.0, 4.0, 4.0, 0.0, 0.0))   # the arm sits 4 degrees short of its goals
    assert arm.move_joints(list(np.radians(_goal(j1=2.0)))) is True
    assert arm.move_joints(list(np.radians(_goal(j1=4.0)))) is True
    assert len(servos.goals) == 2                          # two small steps from the last goal, not paced


def test_move_to_home_is_paced(follower, instant_moves) -> None:  # noqa: F811
    arm, servos = follower()
    assert arm.move_to_home() is True                      # 11.5 degrees on wrist_flex at 90 deg/s
    assert len(servos.goals) == int(np.ceil(duration_s(np.abs(START_DEG).max(), 0.5) * RATE_HZ)) > 1
    np.testing.assert_allclose(servos.goals[-1], np.zeros(5), atol=1e-9)
    assert np.abs(np.diff(np.vstack([START_DEG, *servos.goals]), axis=0)).max() <= 90.0 / RATE_HZ + 1e-9


def test_a_stop_mid_move_ends_it_within_one_goal(follower, instant_moves) -> None:  # noqa: F811
    arm, servos = follower()
    servos.stop_after_goals(20, arm.emergency_stop)        # as from another thread, after 20 goals

    assert arm.move_joints(list(np.radians(_goal(j0=100.0))), speed=0.5) is False

    assert len(servos.goals) == servos.goals_at_stop == 21  # 20 paced goals and the freeze, no more
    # The next move starts from where the arm froze, not from the abandoned target.
    frozen = servos.goals[-1]
    assert arm.move_joints(list(np.radians(frozen + np.array([2.0, 0, 0, 0, 0])))) is True
    assert len(servos.goals) == 22


def test_an_emergency_stop_from_another_thread_ends_a_real_time_move(follower) -> None:
    arm, servos = follower()
    result: list[bool] = []
    mover = threading.Thread(target=lambda: result.append(arm.move_joints(list(np.radians(_goal(j0=100.0))))))
    mover.start()
    deadline = time.monotonic() + 5
    while len(servos.goals) < 10:                           # 0.2 s into a 1.4 s move
        assert time.monotonic() < deadline
        time.sleep(0.005)
    arm.emergency_stop()
    sent = len(servos.goals)
    mover.join(timeout=5)
    assert result == [False]
    assert len(servos.goals) <= sent + 1                   # at most the goal that was already under way


def test_a_bad_speed_is_refused_before_anything_moves(follower) -> None:
    arm, servos = follower()
    with pytest.raises(ValueError, match="speed"):
        arm.move_joints(list(np.radians(_goal(j0=50.0))), speed=float("nan"))
    assert servos.goals == []


def test_paced_goals_log_after_the_bus(follower, instant_moves, caplog) -> None:  # noqa: F811
    arm, servos = follower()
    servos.stop_after_goals(3, arm.emergency_stop)
    with caplog.at_level(logging.WARNING):
        assert arm.move_joints(list(np.radians(_goal(j0=60.0)))) is False
    assert "move_joints: emergency stop after 3/" in caplog.text


def test_the_simulated_follower_paces_the_same_move_with_no_big_goal(tmp_path, caplog) -> None:
    arm = SimSO101FollowerAdapter("sim-follower-1", state_dir=tmp_path, time_scale=10.0)
    assert arm.connect()
    try:
        here = np.degrees(arm.get_joint_positions())
        target = here.copy()
        target[0] += 100.0
        target[2] -= 40.0
        began = time.monotonic()
        with caplog.at_level(logging.WARNING):
            assert arm.move_joints(list(np.radians(target)), speed=0.3) is True
        took = time.monotonic() - began
        np.testing.assert_allclose(np.degrees(arm.get_joint_positions()), target, atol=1e-6)
        assert arm.big_goals == 0 and "single goal" not in caplog.text
        assert took >= duration_s(100.0, 0.3) / 10.0 * 0.9            # simulated time, as the real arm
    finally:
        arm.disconnect()


def test_a_stop_ends_a_simulated_paced_move(tmp_path) -> None:
    arm = SimSO101FollowerAdapter("sim-follower-1", state_dir=tmp_path, time_scale=1.0, on_exit="hold")
    assert arm.connect()
    try:
        here = np.degrees(arm.get_joint_positions())
        target = here.copy()
        target[0] += 100.0
        result: list[bool] = []
        mover = threading.Thread(target=lambda: result.append(arm.move_joints(list(np.radians(target)))))
        mover.start()
        time.sleep(0.4)
        arm.emergency_stop()
        mover.join(timeout=5)
        assert result == [False]
        frozen = np.degrees(arm.get_joint_positions())
        assert here[0] < frozen[0] < target[0]
        time.sleep(0.1)
        np.testing.assert_allclose(np.degrees(arm.get_joint_positions()), frozen)
    finally:
        arm.disconnect()


def test_a_small_simulated_move_returns_at_once(tmp_path) -> None:
    arm = SimSO101FollowerAdapter("sim-follower-1", state_dir=tmp_path, time_scale=1.0)
    assert arm.connect()
    try:
        here = np.degrees(arm.get_joint_positions())
        began = time.monotonic()
        assert arm.move_joints(list(np.radians(here + np.array([2.0, 0, 0, 0, 0]))))
        assert time.monotonic() - began < 0.05
    finally:
        arm.disconnect()

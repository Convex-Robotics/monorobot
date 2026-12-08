"""A simulated SO-101 follower that lags its goals is never sent one far from where it is (``hal.pacing``).

A real SO-101 jumps to a far goal at full speed. The follower cuts every goal to 10 degrees from the arm's measured
pose, and a steady teleop stream's goal to 90.
"""

from __future__ import annotations

import json
import math
import time

import numpy as np
import pytest

from monorobot.hal.adapters.sim_so101 import SimSO101FollowerAdapter
from monorobot.hal.adapters.sim_so101._arm import MAX_SPEED_DEG_S
from monorobot.hal.pacing import CATCH_UP_S, MAX_LEAD_DEG, TELEOP_MAX_LEAD_DEG
from monorobot.sdk.teleop import TeleopBridge

RATE_HZ = 60
TICK_S = 1.0 / RATE_HZ
SLOW_DEG_S = 30.0          # the lagging arm: a sixth of the simulated arm's 180 degrees a second
WRIST_FLEX = 3


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class Leader:
    SUPPORTED_TORQUE_MODES: frozenset = frozenset()

    def __init__(self, path: list[np.ndarray]) -> None:
        self.path = path
        self.tick = 0

    def is_connected(self) -> bool:
        return True

    def pose_deg(self) -> np.ndarray:
        return self.path[min(self.tick, len(self.path) - 1)]

    def get_joint_positions(self) -> list[float]:
        return [math.radians(v) for v in self.pose_deg()]

    def gripper_get_width(self) -> float:
        return 0.5


@pytest.fixture
def lagging(tmp_path):
    """``make(speed_deg_s)``: a connected simulated follower whose arm moves only when ``step()`` is called,
    at ``speed_deg_s``; every goal it is set is recorded with where the arm was then."""
    made = []

    def make(speed_deg_s: float = SLOW_DEG_S):
        follower = SimSO101FollowerAdapter("lag-1", state_dir=tmp_path, time_scale=1.0, on_exit="hold")
        assert follower.connect()
        arm = follower._arm
        arm._halt.set()                              # stop its motion thread: the test turns the clock
        arm._thread.join(2.0)
        arm.advance = lambda: None                   # measured where the last step left it
        follower.leads = []                          # each goal's distance from the arm, degrees
        set_goal = arm.set_goal

        def recording(joints_deg, gripper=None, **kwargs):
            set_goal(joints_deg, gripper, **kwargs)
            follower.leads.append(float(np.max(np.abs(arm.goal - arm.q))))
        arm.set_goal = recording
        follower.step = lambda: arm.step(TICK_S * speed_deg_s / MAX_SPEED_DEG_S)
        made.append(follower)
        return follower

    yield make
    for follower in made:
        follower.disconnect()


def _fast_hand(start_deg: np.ndarray, ticks: int = 40, per_tick_deg: float = 3.0) -> list[np.ndarray]:
    path = []
    for k in range(ticks + 1):
        pose = start_deg.copy()
        pose[WRIST_FLEX] += per_tick_deg * k
        path.append(pose)
    return path


def _deg(follower) -> np.ndarray:
    return np.degrees(follower.get_joint_positions())


@pytest.mark.parametrize("stall_at", [None, 60], ids=["steady", "a-stalled-tick"])
def test_teleop_follow_on_a_lagging_arm_never_sends_a_goal_over_90_degrees_from_it(lagging, stall_at) -> None:
    """The hand moves 3 degrees a tick, 150 in all, and the arm half a degree a tick. The stream is steady from the
    first goal, so no goal is held to 10, even after a tick 0.3 s late whose target is still 3 from the one before."""
    follower = lagging()
    start = _deg(follower)
    leader = Leader(_fast_hand(start, ticks=50))
    clock = Clock()
    bridge = TeleopBridge(leader=leader, follower=follower)
    bridge._clock = clock
    asked_leads = []
    for tick in range(400):
        leader.tick = tick
        if tick == stall_at:                                  # the app's tick comes 0.3 s late
            for _ in range(18):
                follower.step()
                clock.now += TICK_S
        targets = bridge.step(rate_hz=RATE_HZ)
        asked_leads.append(float(np.max(np.abs(np.degrees(targets) - follower._arm.q))))
        follower.step()
        clock.now += TICK_S
    # The lag is real: the bridge, pacing from its last target, asked for goals far ahead of the arm...
    assert max(asked_leads) > TELEOP_MAX_LEAD_DEG + 5.0
    # ...the follower sent them whole up to 90 degrees from where the arm was, and cut the rest to 90.
    assert max(follower.leads) == pytest.approx(TELEOP_MAX_LEAD_DEG)
    assert sum(lead > MAX_LEAD_DEG for lead in follower.leads) > 50       # not the 10 degrees of other goals
    assert follower._cuts.count == 0                                      # none held to the start cut
    assert follower.big_goals > 0 and follower.cut_goals > 0
    np.testing.assert_allclose(_deg(follower), leader.pose_deg(), atol=1e-6)


def test_a_raw_copy_of_a_far_leader_is_approached_10_degrees_a_goal(lagging) -> None:
    """A stream that starts 60 degrees from the arm is cut to 10 a goal until the arm is near, its first whole goal
    within 20. A leader then moved 8 degrees a tick is a steady stream: the arm trails it by more than 10, uncut."""
    follower = lagging(speed_deg_s=MAX_SPEED_DEG_S)
    far = _deg(follower) + np.array([0.0, 60.0, -60.0, 60.0, 0.0])
    for _ in range(40):
        assert follower.send_teleop_action([math.radians(v) for v in far], 0.5)
        follower.step()
    np.testing.assert_allclose(_deg(follower), far, atol=1e-6)
    assert follower.leads[0] == pytest.approx(MAX_LEAD_DEG)         # the first goal: 10 degrees, not 60
    assert max(follower.leads) <= 2 * MAX_LEAD_DEG + 1e-9
    assert follower.big_goals == 0 and follower._teleop_cuts.count == 0
    cut_at_start = follower.cut_goals
    assert cut_at_start > 5

    follower.leads.clear()
    pose = far.copy()
    for _ in range(15):                                             # wrist_flex -34 to 86
        pose[WRIST_FLEX] += 8.0
        assert follower.send_teleop_action([math.radians(v) for v in pose], 0.5)
        follower.step()
    assert max(follower.leads) > 60.0 and follower.cut_goals == cut_at_start


@pytest.mark.parametrize("between", ["nothing", "emergency_stop", "move_joints", "gripper_open"])
def test_only_a_teleop_goal_continues_a_teleop_stream(lagging, between) -> None:
    """An arm that lags (half a degree a tick), a stream walked to 30 degrees ahead of where it started; then, after a
    stop or another command's goal, a teleop goal 5 degrees on starts a stream again: cut to 10 from the arm. With
    nothing between, it continues the stream and goes out whole."""
    follower = lagging()
    start = _deg(follower)
    for k in range(5):                                              # shoulder_lift 0 to 30 ahead, 7.5 a goal
        goal = start + np.array([0.0, 7.5 * k, 0.0, 0.0, 0.0])
        assert follower.send_teleop_action([math.radians(v) for v in goal], 0.5)
        follower.step()
    assert follower.leads[-1] > 25.0                                # whole
    if between == "emergency_stop":
        follower.emergency_stop()
    elif between == "move_joints":
        assert follower.move_joints([math.radians(v) for v in _deg(follower)]) is True   # where the arm is: one goal
    elif between == "gripper_open":
        assert follower.gripper_open() is True
    goal = start + np.array([0.0, 35.0, 0.0, 0.0, 0.0])
    assert follower.send_teleop_action([math.radians(v) for v in goal], 0.5)
    if between == "nothing":
        assert follower.leads[-1] == pytest.approx(35.0 - (_deg(follower)[1] - start[1]))   # whole
    else:
        assert follower.leads[-1] == pytest.approx(MAX_LEAD_DEG)


def test_teleop_bridge_glides_onto_a_leader_100_degrees_away_with_nothing_cut(lagging) -> None:
    """The glide starts at the arm and moves 0.5 degrees a tick: a steady stream from the first goal, never cut."""
    follower = lagging(speed_deg_s=MAX_SPEED_DEG_S)
    leader = Leader([_deg(follower) + np.array([0.0, 100.0, 0.0, 0.0, 0.0])])   # shoulder_lift -98 to 2
    clock = Clock()
    bridge = TeleopBridge(leader=leader, follower=follower)
    bridge._clock = clock
    for _ in range(300):
        bridge.step(rate_hz=RATE_HZ)
        follower.step()
        clock.now += TICK_S
    np.testing.assert_allclose(_deg(follower), leader.pose_deg(), atol=1e-6)
    assert follower.cut_goals == 0 and follower.big_goals == 0
    assert max(follower.leads) < MAX_LEAD_DEG


def test_a_blocked_arm_is_pushed_at_most_10_degrees_ahead_by_a_steady_stream(lagging, caplog) -> None:
    """The table, an object or a hand: the stream walks on, but a joint that made no progress toward its last goal
    twice in a row (pacing.stalled) is held to 10 from where it is, so it pushes no harder than any other goal makes
    it. The hold is said once, naming the joint."""
    follower = lagging(speed_deg_s=0.0)
    start = _deg(follower)
    with caplog.at_level("WARNING"):
        for k in range(1, 50):
            target = start.copy()
            target[WRIST_FLEX] += 3.0 * k + 0.5               # 3.5, 6.5, ... 147.5 degrees from the arm
            assert follower.send_teleop_action([math.radians(v) for v in target], 0.5)
    assert max(follower.leads) == pytest.approx(MAX_LEAD_DEG)
    holds = [r.getMessage() for r in caplog.records if "is held to" in r.getMessage()]
    assert len(holds) == 1 and holds[0].startswith("sim: wrist_flex is held to 10 degrees from the arm in teleop")
    assert follower.cut_goals == 46 and follower._teleop_cuts.count == 0   # 12.5 to 147.5, each cut to 10


def test_a_stalled_joint_freed_comes_back_10_degrees_a_goal_never_by_its_whole_lead(lagging) -> None:
    """Held by a hand while the leader walks on to 63 degrees ahead; let go, the joint moves at the sim's top speed. It
    is approached as a stream start: 10 degrees ahead a goal until its goal is near the one sent, its first whole goal
    at most 20 ahead: never a big goal."""
    follower = lagging(speed_deg_s=0.0)
    start = _deg(follower)
    target = start.copy()
    for k in range(1, 22):                                    # wrist_flex to 63 ahead, 3 a tick
        target[WRIST_FLEX] = start[WRIST_FLEX] + 3.0 * k
        assert follower.send_teleop_action([math.radians(v) for v in target], 0.5)
    assert max(follower.leads) == pytest.approx(MAX_LEAD_DEG)
    held = len(follower.leads)
    follower.step = lambda: follower._arm.step(TICK_S)        # let go: 3 degrees a tick
    for _ in range(40):                                       # the leader stays there
        follower.step()
        assert follower.send_teleop_action([math.radians(v) for v in target], 0.5)
    after = follower.leads[held:]
    assert after[0] == pytest.approx(MAX_LEAD_DEG) and max(after) <= 2 * MAX_LEAD_DEG + 1e-9
    assert follower.big_goals == 0
    np.testing.assert_allclose(follower._arm.goal, target, atol=1e-6)    # there, whole, in the end


def test_one_bunched_call_does_not_dip_a_lagging_joint(lagging) -> None:
    """A late tick brings two calls together: the second reads as no progress, once, and nothing is cut for it."""
    follower = lagging(speed_deg_s=60.0)                      # a degree a tick
    start = _deg(follower)
    goal = start.copy()
    for k in range(1, 16):
        goal[WRIST_FLEX] = start[WRIST_FLEX] + 3.0 * k
        assert follower.send_teleop_action([math.radians(v) for v in goal], 0.5)
        follower.step()
    for _ in range(2):                                        # the late tick's goal and the next, no time between
        goal[WRIST_FLEX] += 3.0
        assert follower.send_teleop_action([math.radians(v) for v in goal], 0.5)
    follower.step()
    goal[WRIST_FLEX] += 3.0
    assert follower.send_teleop_action([math.radians(v) for v in goal], 0.5)
    assert min(follower.leads[-3:]) > 2 * MAX_LEAD_DEG and follower.cut_goals == 0


def test_disconnect_and_connect_end_the_teleop_stream(slowed) -> None:
    """A stream on an arm that lags it (30 degrees a second); the arm disconnected and connected again: a goal within
    10 of the stream's last one, far from the arm, starts a stream and is cut to 10."""
    follower = slowed(1 / 6)
    start = _deg(follower)
    _stream(follower, start, 0, [60.0 * k / 7 for k in range(8)])           # shoulder_pan to 60 ahead
    assert follower.leads[-1] > 50.0
    stream = follower._teleop
    follower.disconnect()                                     # on_exit="hold": it holds where it is
    assert follower._teleop is None
    follower._teleop = stream                                 # as if it had outlived the disconnect: connect ends it
    assert follower.connect()
    assert follower._teleop is None
    _stream(follower, start, 0, [65.0])
    assert follower.leads[-1] == pytest.approx(MAX_LEAD_DEG)


def test_one_stalled_joint_is_cut_to_10_while_the_others_follow(lagging) -> None:
    """Per joint: shoulder_lift held by a hand, wrist_flex free and lagging (half a degree a tick). The lift is pushed
    10 degrees ahead at most; the wrist's goals go out whole, more than 50 degrees ahead of it."""
    follower = lagging()
    arm = follower._arm
    step = follower.step

    def held_lift() -> None:
        lift = arm.q[1]
        step()
        arm.q[1] = lift
    follower.step = held_lift
    start = _deg(follower)
    lifts, wrists = [], []
    for k in range(1, 31):                                    # both 90 ahead, 3 degrees a tick
        target = start + np.array([0.0, 3.0 * k, 0.0, 3.0 * k, 0.0])
        assert follower.send_teleop_action([math.radians(v) for v in target], 0.5)
        lifts.append(float(arm.goal[1] - arm.q[1]))
        wrists.append(float(arm.goal[WRIST_FLEX] - arm.q[WRIST_FLEX]))
        follower.step()
    assert max(lifts) == pytest.approx(MAX_LEAD_DEG)          # held: no harder than 10
    assert max(wrists) > 50.0 and follower._teleop_cuts.count == 0   # free: whole


@pytest.fixture
def slowed(tmp_path):
    """``make(factor, on_exit="hold")``: a connected simulated follower (time_scale 10) whose arm moves ``factor`` x
    as fast."""
    made = []

    def make(factor: float, on_exit: str = "hold"):
        follower = SimSO101FollowerAdapter("slow-1", state_dir=tmp_path, time_scale=10.0, on_exit=on_exit)
        arm = follower._arm
        step = arm.step
        arm.step = lambda sim_dt: step(sim_dt * factor)
        assert follower.connect()
        follower.leads = []
        set_goal = arm.set_goal

        def recording(joints_deg, gripper=None, **kwargs):
            set_goal(joints_deg, gripper, **kwargs)
            follower.leads.append(float(np.max(np.abs(arm.goal - arm.q))))
        arm.set_goal = recording
        made.append(follower)
        return follower

    yield make
    for follower in made:
        follower.disconnect()


def test_a_paced_move_on_a_slowed_arm_catches_up_and_arrives(slowed) -> None:
    follower = slowed(1 / 6)                                  # 30 degrees a second against a 90 degree plan
    target = _deg(follower) + np.array([0.0, 60.0, -50.0, 70.0, 0.0])
    assert follower.move_joints([math.radians(v) for v in target]) is True
    np.testing.assert_allclose(_deg(follower), target, atol=1e-6)
    assert max(follower.leads) <= MAX_LEAD_DEG + 1e-9
    assert follower.cut_goals > 0 and follower.big_goals == 0


def test_a_paced_move_on_a_blocked_arm_gives_up_after_catch_up_s(slowed, caplog) -> None:
    follower = slowed(0.0)
    start = _deg(follower)
    with caplog.at_level("WARNING"):
        assert follower.move_joints([math.radians(v) for v in start + np.array([0.0, 40.0, 0.0, 0.0, 0.0])]) is False
    assert f"after {CATCH_UP_S:g} s the arm still trails its target" in caplog.text
    assert max(follower.leads) <= MAX_LEAD_DEG + 1e-9
    np.testing.assert_allclose(_deg(follower), start)


def _stream(follower, start: np.ndarray, joint: int, ahead: list[float]) -> None:
    """Teleop goals ``start`` plus each of ``ahead`` on ``joint``, degrees, in order, 60 a second of the arm's time."""
    for value in ahead:
        goal = start.copy()
        goal[joint] += value
        assert follower.send_teleop_action([math.radians(v) for v in goal], 0.5)
        time.sleep(TICK_S / follower._arm.time_scale)


def test_only_teleop_goals_lead_the_arm_by_more_than_10_degrees(slowed) -> None:
    """The same slowed arm (30 degrees a second): a steady teleop stream leads it by up to 90 degrees; move_joints
    straight after (from where the arm is), and the fold to rest when the app ends, by 10 at most (MAX_LEAD_DEG)."""
    follower = slowed(1 / 6, on_exit="rest")
    start = _deg(follower)
    _stream(follower, start, 1, [60.0 * k / 7 for k in range(8)])           # shoulder_lift to 60 ahead
    assert follower.leads[-1] > 50.0 and follower.cut_goals == 0            # whole: the arm moves on meanwhile
    _stream(follower, start, 1, [60.0 + 9.0 * k for k in range(1, 11)])     # on to 150 ahead
    assert follower.leads[-1] == pytest.approx(TELEOP_MAX_LEAD_DEG, abs=0.5)   # cut to 90 from where the arm is
    teleop_cuts = follower.cut_goals
    assert teleop_cuts > 0 and follower._cuts.count == 0

    follower.leads.clear()
    target = start + np.array([0.0, 60.0, -50.0, 70.0, 0.0])
    assert follower.move_joints([math.radians(v) for v in target]) is True
    assert max(follower.leads) <= MAX_LEAD_DEG + 1e-9
    assert follower._cuts.count > 0                           # it lagged the move, and its goals were cut to 10

    follower.leads.clear()
    follower.disconnect()                                     # the fold to rest
    assert len(follower.leads) > 100 and max(follower.leads) <= MAX_LEAD_DEG + 1e-9


def test_move_joints_right_after_teleop_paces_from_the_arm(slowed) -> None:
    """An arm over 50 degrees behind its last teleop goal, blocked then: a paced move back starts from where the arm
    is, so none of its goals pushes the arm on toward the abandoned teleop goal."""
    follower = slowed(1 / 6)
    start = _deg(follower)
    _stream(follower, start, 0, [60.0 * k / 7 for k in range(8)])           # shoulder_pan to 60 ahead
    assert follower.leads[-1] > 50.0
    arm = follower._arm
    arm.step = lambda sim_dt: None                            # blocked from here
    ahead: list[float] = []                                   # each goal of the move, shoulder_pan, from the arm
    set_goal = arm.set_goal

    def recording(joints_deg, gripper=None, **kwargs):
        set_goal(joints_deg, gripper, **kwargs)
        ahead.append(float(arm.goal[0] - arm.q[0]))
    arm.set_goal = recording
    target = start + np.array([-20.0, 0.0, 0.0, 0.0, 0.0])
    assert follower.move_joints([math.radians(v) for v in target]) is False   # blocked: abandoned
    assert ahead and max(ahead) <= 1e-9 and min(ahead) == pytest.approx(-MAX_LEAD_DEG)


def test_move_to_pose_keeps_every_goal_within_10_degrees_of_the_arm(slowed) -> None:
    """move_to_pose streams its waypoints as goals cut to MAX_LEAD_DEG, not the teleop cap: an arm at a work pose that
    lags them (10 degrees a second, moving, so a teleop stream would lead it by up to 90), a target 40 degrees of
    shoulder_pan away, each goal 10 degrees ahead of the arm at most."""
    from monorobot.hal.adapters.sim_so101.follower import sim_kinematics
    from monorobot.hal.kinematics import xyz_quat_from_pose

    follower = slowed(1.0)
    assert follower.move_joints([math.radians(v) for v in WORK_DEG], speed=1.0) is True
    arm = follower._arm
    step = arm.step
    arm.step = lambda sim_dt: step(sim_dt / 18)               # 10 degrees a second from here
    follower.leads.clear()
    xyz, _ = xyz_quat_from_pose(sim_kinematics().fk(np.radians(WORK_DEG + np.array([-40.0, 0.0, 0.0, 0.0, 0.0]))))
    follower.move_to_pose(tuple(float(v) for v in xyz))
    assert len(follower.leads) > 10 and max(follower.leads) == pytest.approx(MAX_LEAD_DEG)   # it lagged: cut to 10


WORK_DEG = np.array([60.0, 40.0, -30.0, 60.0, 30.0])     # 138, 124 and 154 degrees from rest on three joints


def _folding(slowed, factor: float):
    """A slowed follower (``factor``) at ``WORK_DEG``, ``on_exit="rest"``, its goals recorded from here on."""
    follower = slowed(1.0, on_exit="rest")
    assert follower.move_joints([math.radians(v) for v in WORK_DEG], speed=1.0) is True
    arm = follower._arm
    step = arm.step
    arm.step = lambda sim_dt: step(sim_dt * factor)
    follower.leads.clear()
    return follower


def test_the_fold_streams_goals_each_within_10_degrees_of_the_arm(slowed, tmp_path) -> None:
    """The real arm folds as a stream of goals, each cut to 10 degrees from it, and so does the simulated one."""
    from monorobot.hal.adapters.hf_so101.follower import rest_target

    follower = _folding(slowed, 1.0)
    follower.disconnect()

    assert len(follower.leads) > 100                          # a stream, not one goal
    assert max(follower.leads) <= MAX_LEAD_DEG + 1e-9
    assert follower.exit_effect == "rest" and follower.big_goals == 0
    state = json.loads((tmp_path / "slow-1.json").read_text())
    assert state["torque"] == "off"
    np.testing.assert_allclose(state["joints_deg"], rest_target(WORK_DEG, None), atol=0.01)


def test_a_fold_on_a_slowed_arm_that_keeps_up_rests(slowed) -> None:
    follower = _folding(slowed, 1 / 3)                         # 60 degrees a second, twice the fold's speed
    follower.disconnect()
    assert follower.exit_effect == "rest"
    assert max(follower.leads) <= MAX_LEAD_DEG + 1e-9


@pytest.mark.parametrize("factor", [0.0, 1 / 18], ids=["blocked", "10-deg-s"])
def test_a_fold_the_arm_cannot_follow_holds_with_torque_on(slowed, tmp_path, factor: float) -> None:
    """As on the real follower: its last goal still cut short after ``CATCH_UP_S``, the arm holds where it is."""
    follower = _folding(slowed, factor)
    follower.disconnect()

    assert follower.exit_effect == "hold"
    assert max(follower.leads) <= MAX_LEAD_DEG + 1e-9
    state = json.loads((tmp_path / "slow-1.json").read_text())
    assert (state["torque"], state["held"]) == ("on", True)
    assert state["joints_deg"][3] > -60.0                    # far from rest (-94): it never got there

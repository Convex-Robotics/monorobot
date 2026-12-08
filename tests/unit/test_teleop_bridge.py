"""Tests for TeleopBridge against fake leaders and followers."""

from __future__ import annotations

import math
from unittest.mock import MagicMock

import pytest

from monorobot.hal.base import (
    ArmRobot,
    LeaderArm,
    TorqueMode,
    UnsupportedTorqueModeError,
)
from monorobot.sdk.teleop import TeleopBridge


def _make_leader(supported_modes=None, dof=5, gripper_width=1.0):
    if supported_modes is None:
        supported_modes = {TorqueMode.OFF, TorqueMode.HOLD, TorqueMode.TRACK}
    leader = MagicMock(spec=LeaderArm)
    leader.is_connected.return_value = True
    leader.get_joint_positions.return_value = [0.0] * dof
    leader.gripper_get_width.return_value = gripper_width
    leader.SUPPORTED_TORQUE_MODES = supported_modes
    leader.torque_mode = TorqueMode.OFF
    return leader

def _make_follower(dof=5):
    follower = MagicMock(spec=ArmRobot)
    follower.is_connected.return_value = True
    follower.get_joint_positions.return_value = [0.0] * dof
    return follower

def test_construction_requires_leader_connected():
    leader = _make_leader()
    leader.is_connected.return_value = False
    follower = _make_follower()

    with pytest.raises(RuntimeError, match="Leader arm is not connected"):
        TeleopBridge(leader=leader, follower=follower)

def test_construction_requires_follower_connected():
    leader = _make_leader()
    follower = _make_follower()
    follower.is_connected.return_value = False

    with pytest.raises(RuntimeError, match="Follower arm is not connected"):
        TeleopBridge(leader=leader, follower=follower)

def test_construction_rejects_mismatched_dof_by_default():
    leader = _make_leader(dof=5)
    follower = _make_follower(dof=6)

    with pytest.raises(ValueError, match="5 DoF but follower has 6"):
        TeleopBridge(leader=leader, follower=follower)

def test_construction_allows_mismatched_dof_when_opted_out():
    leader = _make_leader(dof=5)
    follower = _make_follower(dof=6)

    b = TeleopBridge(leader=leader, follower=follower, require_matching_dof=False)
    assert b.leader is leader
    assert b.follower is follower

def test_mirror_forwards_leader_joints_to_follower():
    leader = _make_leader()
    # Under 3 degrees from the follower on every joint: copied at once, no glide.
    leader.get_joint_positions.return_value = [0.01, 0.02, 0.03, 0.04, 0.05]
    leader.gripper_get_width.return_value = 0.9  # 0.5 or more opens the follower's gripper
    follower = _make_follower()

    b = TeleopBridge(leader=leader, follower=follower)
    b.mirror(rate_hz=60, duration_s=0.05)

    assert follower.move_joints.called
    forwarded = follower.move_joints.call_args.args[0]
    assert forwarded == [0.01, 0.02, 0.03, 0.04, 0.05]
    assert follower.gripper_open.called

def test_mirror_uses_gripper_close_when_leader_grip_below_half():
    leader = _make_leader()
    leader.gripper_get_width.return_value = 0.2
    follower = _make_follower()

    b = TeleopBridge(leader=leader, follower=follower)
    b.mirror(rate_hz=60, duration_s=0.05)

    assert follower.gripper_close.called
    assert not follower.gripper_open.called

def test_mirror_invokes_on_step_callback():
    leader = _make_leader()
    leader.get_joint_positions.return_value = [1.0] * 5
    follower = _make_follower()
    follower.get_joint_positions.return_value = [0.9] * 5

    calls = []

    def _cb(leader_joints, follower_joints):
        calls.append((list(leader_joints), list(follower_joints)))

    b = TeleopBridge(leader=leader, follower=follower)
    b.mirror(rate_hz=60, duration_s=0.05, on_step=_cb)

    assert len(calls) > 0
    for lj, fj in calls:
        assert lj == [1.0] * 5
        assert fj == [0.9] * 5

def test_dagger_intervention_requires_track_mode_support():
    leader = _make_leader(supported_modes={TorqueMode.OFF, TorqueMode.HOLD})
    follower = _make_follower()

    b = TeleopBridge(leader=leader, follower=follower)
    with pytest.raises(UnsupportedTorqueModeError, match="TorqueMode.TRACK"):
        b.dagger_intervention(policy=lambda obs: obs, duration_s=0.05)

def test_dagger_intervention_switches_leader_to_track_and_restores():
    supported = {TorqueMode.OFF, TorqueMode.HOLD, TorqueMode.TRACK}
    leader = _make_leader(supported_modes=supported)
    leader.torque_mode = TorqueMode.OFF
    leader.get_joint_positions.return_value = [0.5] * 5
    follower = _make_follower()
    follower.get_joint_positions.return_value = [0.5] * 5

    b = TeleopBridge(leader=leader, follower=follower)
    b.dagger_intervention(
        policy=lambda obs: [0.5] * 5,
        rate_hz=60,
        duration_s=0.05,
    )

    calls = [c.args[0] for c in leader.set_torque_mode.call_args_list]
    assert TorqueMode.TRACK in calls
    assert calls[-1] == TorqueMode.OFF

def test_dagger_intervention_detects_deviation():
    supported = {TorqueMode.OFF, TorqueMode.HOLD, TorqueMode.TRACK}
    leader = _make_leader(supported_modes=supported)
    leader.get_joint_positions.return_value = [0.5, 0.0, 0.0, 0.0, 0.0]
    follower = _make_follower()
    follower.get_joint_positions.return_value = [0.0] * 5

    interventions = []

    def _on_intervention(obs, action, actual):
        interventions.append((list(obs), list(action), list(actual)))

    b = TeleopBridge(leader=leader, follower=follower)
    b.dagger_intervention(
        policy=lambda obs: [0.0] * 5,
        rate_hz=60,
        duration_s=0.05,
        intervention_threshold_rad=0.1,
        on_intervention=_on_intervention,
    )

    assert len(interventions) > 0
    obs, action, actual = interventions[0]
    assert obs == [0.0] * 5
    assert action == [0.0] * 5
    assert actual == [0.5, 0.0, 0.0, 0.0, 0.0]


class _Leader:
    """A leader a hand holds still at ``joints_deg``, or moves when the test changes it."""

    def __init__(self, joints_deg: list[float], grip: float = 0.5) -> None:
        self.joints_deg = list(joints_deg)
        self.grip = grip

    def is_connected(self) -> bool:
        return True

    def get_joint_positions(self) -> list[float]:
        return [math.radians(d) for d in self.joints_deg]

    def gripper_get_width(self) -> float:
        return self.grip


class _Follower:
    """Records every command; it is wherever it was last told to go. Its gripper starts where the leader's does."""

    def __init__(self, joints_deg: list[float], grip: float = 0.5) -> None:
        self.joints_deg = list(joints_deg)
        self.grip = grip
        self.sent: list[tuple[list[float], float]] = []   # (joints in degrees, gripper opening)

    def is_connected(self) -> bool:
        return True

    def get_joint_positions(self) -> list[float]:
        return [math.radians(d) for d in self.joints_deg]

    def gripper_get_width(self) -> float:
        return self.grip

    def send_teleop_action(self, joints: list[float], grip: float) -> bool:
        self.joints_deg = [math.degrees(q) for q in joints]
        self.grip = grip
        self.sent.append((list(self.joints_deg), grip))
        return True


REST = [0.0, -98.0, 94.0, -94.0, 0.0]


def _largest_steps(start_deg: list[float], sent: list[tuple[list[float], float]]) -> list[float]:
    poses = [start_deg, *(joints for joints, _ in sent)]
    return [max(abs(b - a) for a, b in zip(before, after, strict=True)) for before, after in zip(poses, poses[1:])]


def test_step_copies_a_leader_within_3_degrees() -> None:
    leader = _Leader([1.0, -96.0, 92.5, -91.5, 2.0], grip=0.7)
    follower = _Follower(REST, grip=0.65)                    # the gripper within a tenth of the leader's too
    bridge = TeleopBridge(leader=leader, follower=follower)

    sent = bridge.step(rate_hz=60)

    assert sent == leader.get_joint_positions() and not bridge.gliding
    assert follower.sent == [(pytest.approx(leader.joints_deg), 0.7)]
    leader.joints_deg[0] += 2.5
    assert bridge.step(rate_hz=60) == leader.get_joint_positions()


def test_the_first_glide_from_a_150_degree_gap_takes_5_s_and_never_jumps() -> None:
    leader = _Leader([0.0, 52.0, 94.0, -94.0, 0.0])      # shoulder_lift 150 degrees up from rest
    follower = _Follower(REST)
    bridge = TeleopBridge(leader=leader, follower=follower)

    ticks = 0
    while True:
        bridge.step(rate_hz=60)
        ticks += 1
        if not bridge.gliding:
            break
        assert ticks < 1000

    assert ticks / 60 >= 5.0 and ticks == 300
    steps = _largest_steps(REST, follower.sent)
    assert max(steps) <= 3.0
    assert max(steps) == pytest.approx(150.0 / 300)   # 30 degrees a second at 60 Hz, never faster
    assert follower.sent[-1][0] == pytest.approx(leader.joints_deg)
    leader.joints_deg[1] -= 1.0
    bridge.step(rate_hz=60)
    assert follower.sent[-1][0] == pytest.approx(leader.joints_deg)


def test_a_small_gap_glides_for_at_least_one_second() -> None:
    leader = _Leader([6.0, *REST[1:]])
    follower = _Follower(REST)
    bridge = TeleopBridge(leader=leader, follower=follower)
    for _ in range(30):
        bridge.step(rate_hz=30)
    assert not bridge.gliding and len(follower.sent) == 30
    assert _largest_steps(REST, follower.sent) == pytest.approx([6.0 / 30] * 30)


def test_the_glide_aims_at_a_moving_leader_and_ends_on_it() -> None:
    leader = _Leader([40.0, *REST[1:]])
    follower = _Follower(REST)
    bridge = TeleopBridge(leader=leader, follower=follower)
    while True:
        leader.joints_deg[0] += 0.2      # a hand moving the leader at 12 degrees a second
        bridge.step(rate_hz=60)
        if not bridge.gliding:
            break
    assert follower.sent[-1][0] == pytest.approx(leader.joints_deg)
    assert max(_largest_steps(REST, follower.sent)) <= 3.0


def test_the_gripper_comes_along_in_the_glide() -> None:
    leader = _Leader([0.0, 0.0, 0.0, 0.0, 0.0], grip=1.0)
    follower = _Follower(REST, grip=0.0)
    bridge = TeleopBridge(leader=leader, follower=follower)
    while True:
        bridge.step(rate_hz=60)
        if not bridge.gliding:
            break
    grips = [grip for _, grip in follower.sent]
    assert grips[0] < 0.05 and grips[-1] == 1.0
    assert all(b >= a for a, b in zip(grips, grips[1:]))


def _grip_steps(start: float, sent: list[tuple[list[float], float]]) -> list[float]:
    grips = [start, *(grip for _, grip in sent)]
    return [abs(b - a) for a, b in zip(grips, grips[1:])]


def test_a_gripper_gap_alone_glides_and_the_first_tick_never_snaps() -> None:
    leader = _Leader([1.0, *REST[1:]], grip=1.0)             # joints within 3 degrees, gripper open
    follower = _Follower(REST, grip=0.0)
    bridge = TeleopBridge(leader=leader, follower=follower)

    bridge.step(rate_hz=60)
    assert bridge.gliding
    assert follower.sent[0][1] == pytest.approx(1.0 / 60)
    ticks = 1
    while bridge.gliding:
        bridge.step(rate_hz=60)
        ticks += 1
        assert ticks < 1000
    assert ticks == 60                                       # a second, as any glide at least
    assert max(_grip_steps(0.0, follower.sent)) <= 1.0 / 60 + 1e-9
    assert follower.sent[-1][1] == 1.0
    assert max(_largest_steps(REST, follower.sent)) <= 3.0


def test_following_never_moves_the_gripper_more_than_a_tenth_a_tick() -> None:
    leader = _Leader(REST, grip=0.0)
    follower = _Follower(REST, grip=0.0)
    bridge = TeleopBridge(leader=leader, follower=follower)
    bridge.step(rate_hz=60)
    leader.grip = 1.0
    for _ in range(12):
        bridge.step(rate_hz=60)
    assert max(_grip_steps(0.0, follower.sent)) <= 0.1 + 1e-9
    assert follower.sent[-1][1] == 1.0
    assert [round(g, 6) for _, g in follower.sent[:4]] == [0.0, 0.1, 0.2, 0.3]


def test_a_gripper_reading_past_its_range_is_held_inside_it() -> None:
    leader = _Leader(REST, grip=1.02)
    follower = _Follower(REST, grip=1.0)
    bridge = TeleopBridge(leader=leader, follower=follower)
    bridge.step(rate_hz=60)
    assert follower.sent[-1][1] == 1.0


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_a_leader_reading_that_is_not_a_number_moves_nothing(bad: float) -> None:
    leader = _Leader(REST)
    follower = _Follower(REST)
    bridge = TeleopBridge(leader=leader, follower=follower)
    now = [100.0]
    bridge._clock = lambda: now[0]
    first = bridge.step(rate_hz=60)
    assert len(follower.sent) == 1

    leader.joints_deg[1] = bad
    for _ in range(120):                                     # 2 s at 60 Hz
        now[0] += 1 / 60
        assert bridge.step(rate_hz=60) == first
    leader.joints_deg[1] = REST[1]
    leader.grip = bad
    now[0] += 1 / 60
    bridge.step(rate_hz=60)
    assert len(follower.sent) == 1

    leader.grip = 0.5
    leader.joints_deg[0] = 30.0                              # numbers again, after a long pause: start over
    now[0] += 1 / 60
    bridge.step(rate_hz=60)
    assert bridge.gliding and len(follower.sent) == 2
    assert max(_largest_steps(REST, follower.sent)) <= 3.0


def test_a_follower_reading_that_is_not_a_number_moves_nothing() -> None:
    leader = _Leader([10.0, *REST[1:]])
    follower = _Follower([math.nan, *REST[1:]])
    bridge = TeleopBridge(leader=leader, follower=follower)
    for _ in range(5):
        assert bridge.step(rate_hz=60) == []
    assert follower.sent == [] and not bridge.gliding
    follower.joints_deg[0] = 0.0
    bridge.step(rate_hz=60)
    assert bridge.gliding and len(follower.sent) == 1
    assert max(_largest_steps(REST, follower.sent)) <= 3.0


def test_following_never_steps_more_than_3_degrees() -> None:
    leader = _Leader(REST)
    follower = _Follower(REST)
    bridge = TeleopBridge(leader=leader, follower=follower)
    bridge.step(rate_hz=60)
    leader.joints_deg[2] -= 20.0     # faster than 3 degrees a tick
    for _ in range(7):
        bridge.step(rate_hz=60)
    assert _largest_steps(REST, follower.sent) == pytest.approx([0.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 2.0])
    assert follower.sent[-1][0] == pytest.approx(leader.joints_deg)


def test_reset_and_a_pause_start_over_from_where_the_follower_is() -> None:
    leader = _Leader(REST)
    follower = _Follower(REST)
    bridge = TeleopBridge(leader=leader, follower=follower)
    now = [100.0]
    bridge._clock = lambda: now[0]
    bridge.step(rate_hz=60)

    follower.joints_deg[1] += 30.0
    bridge.reset()
    bridge.step(rate_hz=60)
    assert bridge.gliding
    assert _largest_steps([*REST[:1], REST[1] + 30.0, *REST[2:]], follower.sent[-1:]) == [pytest.approx(30.0 / 60)]

    for _ in range(60):
        now[0] += 1 / 60
        bridge.step(rate_hz=60)
    assert not bridge.gliding
    follower.joints_deg[1] -= 30.0
    now[0] += 1.0
    bridge.step(rate_hz=60)
    assert bridge.gliding


def test_step_without_send_teleop_action_moves_the_joints_then_the_gripper() -> None:
    leader = _make_leader(gripper_width=0.2)
    leader.get_joint_positions.return_value = [0.01] * 5
    follower = _make_follower()
    sent = TeleopBridge(leader=leader, follower=follower).step(rate_hz=60)
    assert sent == [0.01] * 5
    follower.move_joints.assert_called_once_with([0.01] * 5)
    assert follower.gripper_close.called and not follower.gripper_open.called


@pytest.mark.parametrize("rate", [0, -5.0])
def test_step_needs_a_rate(rate: float) -> None:
    bridge = TeleopBridge(leader=_Leader(REST), follower=_Follower(REST))
    with pytest.raises(ValueError, match="rate_hz"):
        bridge.step(rate_hz=rate)


def test_mirror_glides_onto_the_leader_first() -> None:
    leader = _Leader([0.0, 0.0, 0.0, 0.0, 0.0])
    follower = _Follower(REST)
    TeleopBridge(leader=leader, follower=follower).mirror(rate_hz=60, duration_s=0.1)
    assert follower.sent and max(_largest_steps(REST, follower.sent)) <= 30.0 / 60 + 1e-9
    assert follower.sent[-1][0] != pytest.approx(leader.joints_deg)


class _PairLeader(_Leader):
    """Two leaders as one: ten joints, and a gripper on each arm."""

    def __init__(self, joints_deg: list[float], grips: tuple[float, float] = (0.5, 0.5)) -> None:
        super().__init__(joints_deg, grip=grips[0])
        self.grips = list(grips)

    def gripper_get_widths(self) -> tuple[float, float]:
        return self.grips[0], self.grips[1]


class _PairFollower(_Follower):
    """Two followers as one; records both grips of each command."""

    def __init__(self, joints_deg: list[float], grips: tuple[float, float] = (0.5, 0.5)) -> None:
        super().__init__(joints_deg, grip=grips[0])
        self.grips = list(grips)
        self.pairs: list[tuple[float, float]] = []

    def gripper_get_widths(self) -> tuple[float, float]:
        return self.grips[0], self.grips[1]

    def send_teleop_action(self, joints: list[float], grip: tuple[float, float]) -> bool:
        assert isinstance(grip, tuple) and len(grip) == 2, grip
        self.grips = list(grip)
        self.pairs.append(grip)
        return super().send_teleop_action(joints, grip[0])


PAIR_REST = REST + REST


def test_a_pair_sends_both_grips_left_then_right() -> None:
    leader = _PairLeader(PAIR_REST, grips=(0.7, 0.2))
    follower = _PairFollower(PAIR_REST, grips=(0.65, 0.25))
    bridge = TeleopBridge(leader=leader, follower=follower)
    bridge.step(rate_hz=60)
    assert not bridge.gliding
    assert follower.pairs == [(0.7, 0.2)]


def test_each_grip_of_a_pair_moves_at_most_a_tenth_a_tick() -> None:
    leader = _PairLeader(PAIR_REST, grips=(0.0, 1.0))
    follower = _PairFollower(PAIR_REST, grips=(0.0, 1.0))
    bridge = TeleopBridge(leader=leader, follower=follower)
    bridge.step(rate_hz=60)
    leader.grips = [1.0, 0.0]
    for _ in range(12):
        bridge.step(rate_hz=60)
    lefts = [0.0, *(left for left, _ in follower.pairs)]
    rights = [1.0, *(right for _, right in follower.pairs)]
    assert max(abs(b - a) for a, b in zip(lefts, lefts[1:])) <= 0.1 + 1e-9
    assert max(abs(b - a) for a, b in zip(rights, rights[1:])) <= 0.1 + 1e-9
    assert follower.pairs[-1] == (1.0, 0.0)
    assert [round(g, 6) for g, _ in follower.pairs[:3]] == [0.0, 0.1, 0.2]
    assert [round(g, 6) for _, g in follower.pairs[:3]] == [1.0, 0.9, 0.8]


def test_a_grip_gap_on_one_arm_of_a_pair_glides_both() -> None:
    leader = _PairLeader(PAIR_REST, grips=(0.5, 1.0))
    follower = _PairFollower(PAIR_REST, grips=(0.5, 0.0))
    bridge = TeleopBridge(leader=leader, follower=follower)
    bridge.step(rate_hz=60)
    assert bridge.gliding
    ticks = 1
    while bridge.gliding:
        bridge.step(rate_hz=60)
        ticks += 1
        assert ticks < 1000
    assert ticks == 60
    assert follower.pairs[0] == (0.5, pytest.approx(1.0 / 60))
    assert all(left == 0.5 for left, _ in follower.pairs)
    assert follower.pairs[-1] == (0.5, 1.0)


def test_a_pair_grip_past_its_range_is_held_inside_it() -> None:
    leader = _PairLeader(PAIR_REST, grips=(-0.02, 1.03))
    follower = _PairFollower(PAIR_REST, grips=(0.0, 1.0))
    bridge = TeleopBridge(leader=leader, follower=follower)
    bridge.step(rate_hz=60)
    assert follower.pairs == [(0.0, 1.0)]


@pytest.mark.parametrize("side", [0, 1])
def test_a_pair_grip_that_is_not_a_number_moves_nothing(side: int) -> None:
    leader = _PairLeader(PAIR_REST)
    follower = _PairFollower(PAIR_REST)
    bridge = TeleopBridge(leader=leader, follower=follower)
    bridge.step(rate_hz=60)
    leader.grips[side] = math.nan
    bridge.step(rate_hz=60)
    assert len(follower.pairs) == 1


def test_a_follower_pair_that_cannot_read_its_grips_starts_them_from_the_leader() -> None:
    leader = _PairLeader(PAIR_REST, grips=(0.3, 0.8))
    follower = _PairFollower(PAIR_REST)
    follower.gripper_get_widths = lambda: (math.nan, 0.5)    # type: ignore[method-assign]
    TeleopBridge(leader=leader, follower=follower).step(rate_hz=60)
    assert follower.pairs == [(0.3, 0.8)]


def test_a_leader_pair_that_gives_three_grips_is_refused() -> None:
    leader = _PairLeader(PAIR_REST)
    leader.gripper_get_widths = lambda: (0.1, 0.2, 0.3)      # type: ignore[method-assign]
    follower = _PairFollower(PAIR_REST)
    with pytest.raises(ValueError, match="3 numbers, not two"):
        TeleopBridge(leader=leader, follower=follower).step(rate_hz=60)
    assert follower.pairs == []


def test_a_pair_leader_on_a_single_follower_sends_one_grip() -> None:
    leader = _PairLeader(REST, grips=(0.6, 0.1))
    follower = _Follower(REST, grip=0.6)
    TeleopBridge(leader=leader, follower=follower).step(rate_hz=60)
    assert follower.sent == [(pytest.approx(REST), 0.6)]


def test_a_single_leader_on_a_pair_follower_sends_one_grip() -> None:
    class Single(_PairFollower):
        def send_teleop_action(self, joints: list[float], grip: float) -> bool:   # type: ignore[override]
            assert isinstance(grip, float)
            return _Follower.send_teleop_action(self, joints, grip)

    leader = _Leader(REST, grip=0.6)
    follower = Single(REST, grips=(0.6, 0.6))
    TeleopBridge(leader=leader, follower=follower).step(rate_hz=60)
    assert follower.sent == [(pytest.approx(REST), 0.6)]


def test_the_safety_check_takes_one_grip_or_a_pair_and_nothing_else() -> None:
    import numpy as np

    from monorobot.hal.safety import SafetyViolation, refuse_non_finite

    joints = [0.0] * 10
    for good in (0.5, 1, np.float64(0.2), (0.1, 0.9), [0.0, 1.0], np.array([0.3, 0.4])):
        refuse_non_finite("send_teleop_action", (joints, good), {})
        refuse_non_finite("send_teleop_action", (joints,), {"gripper_width": good})
    for bad in ((0.1, 0.2, 0.3), (0.5,), [], None, "open", True, (0.5, "x"), {"left": 0.1, "right": 0.2},
                ((0.1, 0.2), (0.3, 0.4))):
        with pytest.raises(SafetyViolation, match="give one number, or two"):
            refuse_non_finite("send_teleop_action", (joints, bad), {})
    for bad in ((math.nan, 0.5), (0.5, math.inf)):
        with pytest.raises(SafetyViolation, match="not a finite number"):
            refuse_non_finite("send_teleop_action", (joints, bad), {})
    refuse_non_finite("send_teleop_action", (joints,), {"gripper": 0.5})   # another name: left to the driver

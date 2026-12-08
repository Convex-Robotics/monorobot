"""``plan_rest_path``: the path a Lower takes to the rest pose, checked against the limits and the surface below."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pytest

from monorobot.hal.kinematics import URDFChainKinematics
from monorobot.hal.rest_path import (
    WORDS_LIMITS,
    WORDS_START_OUTSIDE,
    WORDS_START_UNREAD,
    WORDS_SURFACE,
    WORDS_UNCHECKED,
    RestPathBlocked,
    plan_rest_path,
)

pytestmark = pytest.mark.unit

Heights = Callable[[np.ndarray], Sequence[float]]
LIMITS = [(-2.0, 2.0), (-2.0, 2.0)]


class FakeKin:
    """Each frame's height from the joints, by a rule the test gives. Every pose asked for is kept."""

    def __init__(self, rule: Heights, frames: Sequence[str] = ("tip",)) -> None:
        self.rule = rule
        self.frames = tuple(frames)
        self.asked: list[np.ndarray] = []

    def frame_heights(self, joints_rad: Sequence[float], frames: Sequence[str]) -> np.ndarray:
        q = np.asarray(joints_rad, dtype=float)
        self.asked.append(q.copy())
        for name in frames:
            if name not in self.frames:
                raise ValueError(f"{name!r} is not a link of the chain")
        heights = dict(zip(self.frames, self.rule(q), strict=True))
        return np.array([heights[name] for name in frames])


def _flat(height: float = 0.1) -> FakeKin:
    return FakeKin(lambda q: [height])


def _plan(kin: FakeKin, start: Sequence[float], rest: Sequence[float], **options) -> list[np.ndarray]:
    options.setdefault("frames", kin.frames)
    options.setdefault("limits", LIMITS)
    return plan_rest_path(kin, start, rest, **options)


def _blocked(words: str, kin: FakeKin, start: Sequence[float], rest: Sequence[float], **options) -> RestPathBlocked:
    with pytest.raises(RestPathBlocked) as caught:
        _plan(kin, start, rest, **options)
    assert caught.value.words == words, caught.value
    return caught.value


# A tip that dips under the surface while joint 1 is between 0.4 and 0.6 rad and joint 2 below 0.2 rad.
def _dip(q: np.ndarray) -> list[float]:
    return [-0.02 if 0.4 < q[0] < 0.6 and q[1] < 0.2 else 0.1]


def test_a_clear_straight_path_goes_direct() -> None:
    path = _plan(_flat(), [0.0, 0.0], [1.0, -1.0])
    assert len(path) == 1 and path[0].tolist() == [1.0, -1.0]


def test_a_blocked_straight_path_goes_by_the_staged_pose() -> None:
    kin = FakeKin(_dip)
    path = _plan(kin, [0.0, 0.0], [1.0, 0.0], staged=[0.0, 1.0])
    assert [q.tolist() for q in path] == [[0.0, 1.0], [1.0, 0.0]]


def test_a_staged_pose_that_dips_too_blocks_and_says_why() -> None:
    kin = FakeKin(_dip)
    blocked = _blocked(WORDS_SURFACE, kin, [0.0, 0.0], [1.0, 0.0], staged=[0.5, 0.0])
    assert "the direct path" in str(blocked) and "by the staged pose" in str(blocked)
    assert "tip" in (blocked.detail or "")


def test_with_no_staged_pose_a_blocked_path_blocks() -> None:
    _blocked(WORDS_SURFACE, FakeKin(_dip), [0.0, 0.0], [1.0, 0.0])


def test_no_two_samples_are_more_than_a_step_apart() -> None:
    kin = _flat()
    _plan(kin, [-1.3, 0.2], [1.7, -0.25], step_rad=0.05)
    asked = np.array(kin.asked)
    assert asked[0].tolist() == [-1.3, 0.2] and asked[-1].tolist() == [1.7, -0.25]
    gaps = np.abs(np.diff(asked[1:], axis=0))   # the first ask is the start's own floor
    assert gaps.max() <= 0.05 + 1e-12
    assert len(asked) >= 3.0 / 0.05


def test_a_rest_pose_exactly_on_a_limit_passes() -> None:
    assert _plan(_flat(), [-2.0, 0.0], [2.0, -2.0])[0].tolist() == [2.0, -2.0]


def test_a_rest_pose_past_a_limit_is_blocked() -> None:
    blocked = _blocked(WORDS_LIMITS, _flat(), [0.0, 0.0], [2.0 + 1e-9, 0.0])
    assert "joint 1" in (blocked.detail or "")


def test_a_start_outside_the_limits_is_refused_before_any_check() -> None:
    kin = _flat()
    _blocked(WORDS_START_OUTSIDE, kin, [0.0, -2.01], [0.0, 0.0])
    assert kin.asked == []


def test_a_start_that_was_not_read_is_refused() -> None:
    _blocked(WORDS_START_UNREAD, _flat(), [0.0, math.nan], [0.0, 0.0])


# Goal limits: a rest pose on the maker's own ends, past our margin of one step.

MARGINED = [(-1.0, 1.0), (-1.0, 1.0)]
MAKERS = [(-1.02, 1.02), (-1.02, 1.02)]


def test_a_goal_past_the_margin_needs_the_goal_limits() -> None:
    _blocked(WORDS_LIMITS, _flat(), [0.0, 0.0], [1.02, -1.02], limits=MARGINED)
    path = _plan(_flat(), [0.0, 0.0], [1.02, -1.02], limits=MARGINED, goal_limits=MAKERS)
    assert path[0].tolist() == [1.02, -1.02]


def test_only_the_samples_beside_the_goal_may_pass_the_margin() -> None:
    far = [(-1.2, 1.2), (-1.2, 1.2)]
    # The goal sits 0.1 past the margin: samples well before it would be past the margin too.
    blocked = _blocked(WORDS_LIMITS, _flat(), [0.0, 0.0], [1.1, 0.0], limits=MARGINED, goal_limits=far)
    assert "joint 1" in (blocked.detail or "")
    # A staged pose is not the goal: past the margin it is blocked.
    _blocked(WORDS_LIMITS, FakeKin(_dip), [0.0, 0.0], [1.0, 0.0], staged=[0.0, 1.01],
             limits=MARGINED, goal_limits=MAKERS)


def test_an_arm_already_at_its_rest_pose_past_the_margin_starts_there() -> None:
    _blocked(WORDS_START_OUTSIDE, _flat(), [1.02, -1.02], [1.02, -1.02], limits=MARGINED)
    assert _plan(_flat(), [1.02, -1.02], [1.02, -1.02], limits=MARGINED, goal_limits=MAKERS)[0].tolist() == [
        1.02, -1.02]
    assert _plan(_flat(), [1.02, 0.0], [0.0, 0.5], limits=MARGINED, goal_limits=MAKERS)[0].tolist() == [0.0, 0.5]


def test_a_start_past_the_makers_limits_is_refused() -> None:
    _blocked(WORDS_START_OUTSIDE, _flat(), [1.03, 0.0], [0.0, 0.0], limits=MARGINED, goal_limits=MAKERS)


# Endless joints: either way round may be the arm's.

TURN_LIMITS = [(-math.pi + 0.02, math.pi - 0.02), (-2.0, 2.0)]


def test_an_endless_joint_across_the_wrap_passes_when_both_ways_are_clear() -> None:
    path = _plan(_flat(), [-3.0, 0.0], [3.12, 0.0], limits=TURN_LIMITS, endless=[0])
    assert path[0].tolist() == [3.12, 0.0]


def test_an_endless_joint_whose_long_way_dips_is_blocked() -> None:
    # The long way from -3.0 to 3.12 goes through 0, where the frame dips; the short way crosses the wrap, clear.
    def long_way_dips(q: np.ndarray) -> list[float]:
        return [0.1 if abs(q[0]) > 1.0 else -0.05]

    _blocked(WORDS_SURFACE, FakeKin(long_way_dips), [-3.0, 0.0], [3.12, 0.0], limits=TURN_LIMITS, endless=[0])


def test_an_endless_joint_whose_short_way_dips_is_blocked_though_the_straight_path_is_clear() -> None:
    # From -2.0 to 3.12 the straight path is the long way, through 0, and clear; the short way, through -2.8, dips.
    def short_way_dips(q: np.ndarray) -> list[float]:
        return [-0.05 if -2.9 < q[0] < -2.6 else 0.1]

    assert _plan(FakeKin(short_way_dips), [-2.0, 0.0], [3.12, 0.0], limits=TURN_LIMITS)[0].tolist() == [3.12, 0.0]
    _blocked(WORDS_SURFACE, FakeKin(short_way_dips), [-2.0, 0.0], [3.12, 0.0], limits=TURN_LIMITS, endless=[0])


def test_an_endless_joint_is_sampled_inside_its_turn() -> None:
    kin = _flat()
    _plan(kin, [-3.0, 0.0], [3.12, 0.0], limits=TURN_LIMITS, endless=[0])
    lo = TURN_LIMITS[0][0]
    assert all(lo <= q[0] < lo + 2 * math.pi for q in kin.asked)
    # Both ways were sampled: some samples near 0 (the long way), some across the wrap (the short way).
    assert any(abs(q[0]) < 0.05 for q in kin.asked) and any(abs(q[0]) > 3.13 for q in kin.asked)


def test_an_endless_joint_that_does_not_move_is_sampled_once() -> None:
    kin = _flat()
    _plan(kin, [0.5, 0.0], [0.5, 1.0], limits=TURN_LIMITS, endless=[0], step_rad=0.1)
    assert len(kin.asked) == 1 + 11


def test_an_endless_joints_ends_must_be_inside_its_limits() -> None:
    _blocked(WORDS_START_OUTSIDE, _flat(), [3.13, 0.0], [0.0, 0.0], limits=TURN_LIMITS, endless=[0])
    _blocked(WORDS_LIMITS, _flat(), [0.0, 0.0], [3.13, 0.0], limits=TURN_LIMITS, endless=[0])


def test_a_frame_must_keep_its_clearance() -> None:
    def to(height: float) -> FakeKin:
        return FakeKin(lambda q: [0.1 + (height - 0.1) * q[0]])   # 0.1 at the start, `height` at the rest

    assert _plan(to(0.0101), [0.0, 0.0], [1.0, 0.0])
    _blocked(WORDS_SURFACE, to(0.0099), [0.0, 0.0], [1.0, 0.0])
    _blocked(WORDS_SURFACE, to(0.02), [0.0, 0.0], [1.0, 0.0], clearance_m=0.021)


def test_a_frame_that_starts_low_may_go_a_little_lower() -> None:
    def to(height: float) -> FakeKin:
        return FakeKin(lambda q: [0.005 + (height - 0.005) * q[0]])   # 0.5 cm at the start

    assert _plan(to(0.0021), [0.0, 0.0], [1.0, 0.0])
    _blocked(WORDS_SURFACE, to(0.0019), [0.0, 0.0], [1.0, 0.0])
    assert _plan(to(0.0), [0.0, 0.0], [1.0, 0.0], slack_m=0.006)


def test_every_frame_is_checked() -> None:
    kin = FakeKin(lambda q: [0.2, 0.05 - 0.1 * q[0]], frames=("elbow", "wrist"))
    blocked = _blocked(WORDS_SURFACE, kin, [0.0, 0.0], [1.0, 0.0])
    assert "wrist" in (blocked.detail or "")
    assert _plan(kin, [0.0, 0.0], [1.0, 0.0], frames=["elbow"])


def test_a_frame_off_the_chain_blocks() -> None:
    _blocked(WORDS_UNCHECKED, _flat(), [0.0, 0.0], [1.0, 0.0], frames=["tip", "camera"])


def test_a_kinematics_error_blocks() -> None:
    def broken(q: np.ndarray) -> list[float]:
        raise RuntimeError("the solver fell over")

    blocked = _blocked(WORDS_UNCHECKED, FakeKin(broken), [0.0, 0.0], [1.0, 0.0])
    assert "the solver fell over" in (blocked.detail or "")


@pytest.mark.parametrize("answer", [[math.nan], [math.inf], []])
def test_kinematics_that_answer_nonsense_block(answer: list[float]) -> None:
    class Odd:
        def frame_heights(self, joints_rad: Sequence[float], frames: Sequence[str]) -> list[float]:
            return answer

    with pytest.raises(RestPathBlocked) as caught:
        plan_rest_path(Odd(), [0.0, 0.0], [1.0, 0.0], frames=["tip"], limits=LIMITS)
    assert caught.value.words == WORDS_UNCHECKED


def test_a_kinematics_error_in_the_middle_blocks() -> None:
    def breaks_late(q: np.ndarray) -> list[float]:
        if q[0] > 0.5:
            raise ValueError("no such pose")
        return [0.1]

    _blocked(WORDS_UNCHECKED, FakeKin(breaks_late), [0.0, 0.0], [1.0, 0.0], staged=[0.0, 1.0])


@pytest.mark.parametrize(("change", "message"), [
    ({"rest": [0.0]}, "rest must have 2 joints"),
    ({"staged": [0.0, 0.0, 0.0]}, "staged must have 2 joints"),
    ({"limits": [(1.0, -1.0), (-1.0, 1.0)]}, "limits must be 2 finite"),
    ({"goal_limits": [(-1.0, 1.0)]}, "goal_limits must be 2 finite"),
    ({"endless": [2]}, "endless joints must be indexes 0 to 1"),
    ({"step_rad": 0.0}, "step_rad must be a positive number"),
    ({"frames": []}, "frames must name at least one link"),
    ({"frames": "tip"}, "frames must name at least one link"),
    ({"clearance_m": math.nan}, "clearance_m must be a number of metres"),
    ({"clearance_m": -1.0}, "clearance_m must be a number of metres"),
    ({"clearance_m": math.inf}, "clearance_m must be a number of metres"),
    ({"slack_m": math.nan}, "slack_m must be a number of metres"),
    ({"slack_m": -0.001}, "slack_m must be a number of metres"),
])
def test_arguments_that_dont_fit_are_a_mistake_in_the_driver(change: dict, message: str) -> None:
    options = {"rest": [1.0, 0.0], "frames": ["tip"], "limits": LIMITS} | change
    rest = options.pop("rest")
    with pytest.raises(ValueError, match=message):
        plan_rest_path(_flat(), [0.0, 0.0], rest, **options)


TOY_URDF = """<?xml version="1.0"?>
<robot name="toy">
  <link name="base_link"/><link name="upper_arm"/><link name="tip"/>
  <joint name="shoulder" type="revolute">
    <parent link="base_link"/><child link="upper_arm"/>
    <origin xyz="0 0 0.1" rpy="0 0 0"/><axis xyz="0 1 0"/>
    <limit lower="-3" upper="3" effort="1" velocity="1"/>
  </joint>
  <joint name="tip_joint" type="fixed">
    <parent link="upper_arm"/><child link="tip"/>
    <origin xyz="0.2 0 0" rpy="0 0 0"/>
  </joint>
</robot>
"""


def test_on_a_urdf_chain(tmp_path: Path) -> None:
    urdf = tmp_path / "toy.urdf"
    urdf.write_text(TOY_URDF, encoding="utf-8")
    kin = URDFChainKinematics(urdf, ["shoulder"], target_frame="tip")
    limits = [(-3.0, 3.0)]
    # The tip is 0.1 - 0.2 sin(shoulder) up: clear above 0.01 m while the shoulder stays below asin(0.45).
    assert plan_rest_path(kin, [-1.0], [0.4], frames=["tip"], limits=limits)[0].tolist() == [0.4]
    with pytest.raises(RestPathBlocked) as caught:
        plan_rest_path(kin, [-1.0], [0.5], frames=["tip"], limits=limits)
    assert caught.value.words == WORDS_SURFACE
    with pytest.raises(RestPathBlocked) as caught:
        plan_rest_path(kin, [-1.0], [0.4], frames=["tip", "camera"], limits=limits)
    assert caught.value.words == WORDS_UNCHECKED

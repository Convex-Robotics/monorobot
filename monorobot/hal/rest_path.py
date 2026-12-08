"""The path a Lower takes to an arm's rest pose, checked against its joint limits and the surface it stands on."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from typing import Any

import numpy as np

# The most any joint moves between two checked samples, in radians.
STEP_RAD = 0.02
# How far every checked frame stays above the plane the arm stands on, and how much lower a frame that starts below
# that may go, in metres.
CLEARANCE_M = 0.01
SLACK_M = 0.003

# The reasons, as the window shows them after "can't be lowered from here: ".
WORDS_START_OUTSIDE = "it rests outside its limits"
WORDS_START_UNREAD = "its joint positions could not be read"
WORDS_UNCHECKED = "its path to the rest pose can't be checked"
WORDS_LIMITS = "its way to the rest pose would leave its joint limits"
WORDS_SURFACE = "its way to the rest pose would come too close to the surface it stands on"

_TURN = 2.0 * math.pi


class RestPathBlocked(RuntimeError):
    """No path to the rest pose passes. ``words`` is the short reason for the window; ``detail`` is for the log."""

    def __init__(self, words: str, detail: str | None = None) -> None:
        super().__init__(words if detail is None else f"{words} ({detail})")
        self.words = words
        self.detail = detail


class _Fails(Exception):
    def __init__(self, words: str, detail: str) -> None:
        super().__init__(detail)
        self.words = words
        self.detail = detail


def _pairs(limits: Sequence[Sequence[float]], n: int, name: str) -> np.ndarray:
    table = np.asarray(limits, dtype=float)
    if table.shape != (n, 2) or not np.isfinite(table).all() or (table[:, 0] > table[:, 1]).any():
        raise ValueError(f"{name} must be {n} finite (lo, hi) pairs, lo not above hi")
    return table


def _pose(values: Sequence[float], n: int, name: str) -> np.ndarray:
    pose = np.asarray(values, dtype=float)
    if pose.shape != (n,):
        raise ValueError(f"{name} must have {n} joints, got shape {pose.shape}")
    return pose


def _inside(q: np.ndarray, table: np.ndarray) -> np.ndarray:
    return (q >= table[:, 0]) & (q <= table[:, 1])


def _short_way(delta: float) -> float:
    """``delta`` wrapped into (-pi, pi]: the shorter way round to the same angle."""
    wrapped = math.remainder(delta, _TURN)
    return math.pi if wrapped == -math.pi else wrapped


def _ways(a: np.ndarray, b: np.ndarray, endless: tuple[int, ...]) -> list[np.ndarray]:
    """Each joint move the arm may make from ``a`` to ``b``: the straight one, or, with endless joints that move,
    every mix of their short and long ways round."""
    delta = b - a
    moving = [j for j in endless if not math.isclose(_short_way(float(delta[j])), 0.0, abs_tol=1e-12)]
    if not moving:
        return [delta]
    choices = []
    for j in moving:
        short = _short_way(float(delta[j]))
        choices.append((short, short - math.copysign(_TURN, short)))
    found = []
    for mix in itertools.product(*choices):
        way = delta.copy()
        for j, value in zip(moving, mix, strict=True):
            way[j] = value
        found.append(way)
    return found


class _Check:
    def __init__(self, kin: Any, frames: tuple[str, ...], limits: np.ndarray, goal_limits: np.ndarray | None,
                 endless: tuple[int, ...], clearance_m: float, slack_m: float, step_rad: float,
                 start: np.ndarray, goal: np.ndarray) -> None:
        self.kin, self.frames, self.limits, self.goal_limits = kin, frames, limits, goal_limits
        self.endless, self.step_rad = endless, step_rad
        self.ends = (start, goal)
        # A frame starting at or above the clearance keeps it; one starting lower goes at most slack_m lower.
        start_heights = self.heights(start)
        self.floor = np.where(start_heights >= clearance_m, clearance_m, start_heights - slack_m)

    def heights(self, q: np.ndarray) -> np.ndarray:
        try:
            heights = np.asarray(self.kin.frame_heights(q, self.frames), dtype=float)
        except Exception as error:   # any failure of the kinematics: nothing moves
            raise _Fails(WORDS_UNCHECKED, f"the kinematics failed: {type(error).__name__}: {error}") from None
        if heights.shape != (len(self.frames),) or not np.isfinite(heights).all():
            raise _Fails(WORDS_UNCHECKED, f"the kinematics gave {heights!r} for {len(self.frames)} frames")
        return heights

    def table_for(self, q: np.ndarray, is_end: bool, on_the_way: frozenset[int]) -> tuple[np.ndarray, np.ndarray]:
        checked = np.ones(len(q), dtype=bool)
        # An endless joint on its way round is past no limit: it turns without end. Its ends are checked.
        checked[list(on_the_way)] = False
        if self.goal_limits is None:
            return self.limits, checked
        if is_end:
            return self.goal_limits, checked
        table = self.limits.copy()
        for end in self.ends:
            near = (~_inside(end, self.limits)) & (np.abs(q - end) <= self.step_rad + 1e-12)
            table[near] = self.goal_limits[near]
        return table, checked

    def sample(self, q: np.ndarray, is_end: bool, on_the_way: frozenset[int]) -> None:
        table, checked = self.table_for(q, is_end, on_the_way)
        outside = checked & ~_inside(q, table)
        if outside.any():
            j = int(np.argmax(outside))
            raise _Fails(WORDS_LIMITS, f"joint {j + 1} would be at {q[j]:.4f} rad, outside "
                                       f"{table[j, 0]:.4f} to {table[j, 1]:.4f}")
        heights = self.heights(q)
        below = heights < self.floor
        if below.any():
            k = int(np.argmin(heights - self.floor))
            raise _Fails(WORDS_SURFACE, f"{self.frames[k]} would be {heights[k] * 100:.1f} cm from the surface, "
                                        f"below {self.floor[k] * 100:.1f} cm")

    def segment(self, a: np.ndarray, b: np.ndarray, a_is_end: bool, b_is_end: bool) -> None:
        for way in _ways(a, b, self.endless):
            moving = frozenset(j for j in self.endless if way[j] != 0.0)
            steps = max(1, math.ceil(float(np.max(np.abs(way))) / self.step_rad - 1e-9))
            for i in range(steps + 1):
                if i == 0:
                    self.sample(a.copy(), a_is_end, frozenset())
                elif i == steps:
                    self.sample(b.copy(), b_is_end, frozenset())   # the goal itself, not its unwrapped twin
                else:
                    q = a + way * (i / steps)
                    for j in moving:
                        q[j] = _into_turn(float(q[j]), float(self.limits[j, 0]))
                    self.sample(q, False, moving)


def _into_turn(angle: float, lo: float) -> float:
    """``angle`` moved by whole turns into [lo, lo + 2 pi): the turn an endless joint's limits sit in."""
    return lo + math.fmod(math.fmod(angle - lo, _TURN) + _TURN, _TURN)


def plan_rest_path(
    kin: Any,
    start: Sequence[float],
    rest: Sequence[float],
    *,
    staged: Sequence[float] | None = None,
    frames: Sequence[str],
    limits: Sequence[Sequence[float]],
    goal_limits: Sequence[Sequence[float]] | None = None,
    endless: Sequence[int] = (),
    clearance_m: float = CLEARANCE_M,
    slack_m: float = SLACK_M,
    step_rad: float = STEP_RAD,
) -> list[np.ndarray]:
    """The joint goals to send to reach ``rest`` from the measured ``start``: ``[rest]`` or ``[staged, rest]``.

    Every sample, at most ``step_rad`` apart, must be inside ``limits``, and every frame of ``frames`` must stay
    ``clearance_m`` above the root plane (or at most ``slack_m`` below its start). ``goal_limits`` apply at and near
    the two ends instead: a rest pose on the maker's own ends. An ``endless`` joint is checked both ways round, since
    the driver can't say which way the arm takes it. Raises ``RestPathBlocked`` when no path passes, the start is
    outside its limits or unread, or the kinematics fail; nothing moves.
    """
    lims = np.asarray(limits, dtype=float)
    n = len(lims)
    lims = _pairs(limits, n, "limits")
    goals = _pairs(goal_limits, n, "goal_limits") if goal_limits is not None else None
    goal = _pose(rest, n, "rest")
    here = _pose(start, n, "start")
    middle = _pose(staged, n, "staged") if staged is not None else None
    endless_joints = tuple(sorted(set(int(j) for j in endless)))
    if any(not 0 <= j < n for j in endless_joints):
        raise ValueError(f"endless joints must be indexes 0 to {n - 1}, got {list(endless)}")
    if not step_rad > 0 or not math.isfinite(step_rad):
        raise ValueError(f"step_rad must be a positive number, got {step_rad!r}")
    # A check with no frame, or with a clearance or slack that isn't a number, would pass any path.
    if isinstance(frames, str) or len(frames) == 0:
        raise ValueError(f"frames must name at least one link, got {frames!r}")
    for name, value in (("clearance_m", clearance_m), ("slack_m", slack_m)):
        if not (math.isfinite(value) and value >= 0):
            raise ValueError(f"{name} must be a number of metres, zero or more, got {value!r}")
    if not np.isfinite(goal).all() or (middle is not None and not np.isfinite(middle).all()):
        raise ValueError("rest and staged must be finite")
    if not np.isfinite(here).all():
        raise RestPathBlocked(WORDS_START_UNREAD, f"the start read {here.tolist()}")
    if not _inside(here, goals if goals is not None else lims).all():
        raise RestPathBlocked(WORDS_START_OUTSIDE, f"the start is {here.tolist()}")

    try:
        check = _Check(kin, tuple(frames), lims, goals, endless_joints, clearance_m, slack_m, step_rad, here, goal)
    except _Fails as failed:
        raise RestPathBlocked(failed.words, failed.detail) from None
    try:
        check.segment(here, goal, True, True)
        return [goal.copy()]
    except _Fails as failed:
        direct = failed
    if middle is None:
        raise RestPathBlocked(direct.words, f"the direct path: {direct.detail}")
    try:
        check.segment(here, middle, True, False)
        check.segment(middle, goal, False, True)
    except _Fails as failed:
        raise RestPathBlocked(failed.words, f"the direct path: {direct.detail}; by the staged pose: "
                                            f"{failed.detail}") from None
    return [middle.copy(), goal.copy()]


__all__ = [
    "CLEARANCE_M",
    "SLACK_M",
    "STEP_RAD",
    "WORDS_LIMITS",
    "WORDS_START_OUTSIDE",
    "WORDS_START_UNREAD",
    "WORDS_SURFACE",
    "WORDS_UNCHECKED",
    "RestPathBlocked",
    "plan_rest_path",
]

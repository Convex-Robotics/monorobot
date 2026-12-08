"""Paced arm motion for apps: one small joint target per loop tick, at speeds the SDK names.

Joint angles are in degrees, speeds in degrees a second on the joint that moves most, the gripper
from 0.0 (closed) to 1.0 (open). An app plans a list of ``Segment`` (a goal, a gripper opening, a
speed), runs it with ``MotionRunner`` (one ``Tick`` per loop tick) and sends each tick with
``send_tick``, the one place that converts degrees to the adapters' radians.

One speed rule: a segment moves at most ``top_deg_s(rate_hz)`` = ``min(AIR_DEG_S, MAX_STEP_DEG x
rate_hz)``, so no joint target is ever sent more than ``MAX_STEP_DEG`` from the last one. At 30 Hz
that is 45 degrees a second; at 10 Hz (the AL5D) it is 30. Pass ``speed(name, rate_hz)``.
"""

from __future__ import annotations

import math
import weakref
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from monorobot.sdk.kinematics.so101 import ENVELOPE_DEG as _SO101_ENVELOPE_DEG

AIR_DEG_S = 45.0            # in the air: the top speed of any segment
CARRY_DEG_S = 30.0          # carrying an item
NEAR_DEG_S = 15.0           # close to the table
MAX_STEP_DEG = 3.0          # no joint target is sent further than this from the last one
MIN_GLIDE_S = 0.2           # the shortest glide
GRIPPER_FULL_S = 1.0        # the gripper never goes from closed to open in less than this

SO101 = "hf_so101_follower"
AL5D = "lynxmotion_al5d"

# The AL5D adapter's joint limits less 10 degrees at each end.
_AL5D_ENVELOPE_DEG: dict[str, tuple[float, float]] = {
    "base": (-80.0, 80.0),
    "shoulder": (10.0, 170.0),
    "elbow": (-170.0, -10.0),
    "wrist": (-80.0, 80.0),
}

ENVELOPES_DEG: dict[str, dict[str, tuple[float, float]]] = {
    SO101: _SO101_ENVELOPE_DEG,
    AL5D: _AL5D_ENVELOPE_DEG,
}

_EPS = 1e-9


def top_deg_s(rate_hz: float) -> float:
    """The fastest a segment may move at this loop rate: ``min(AIR_DEG_S, MAX_STEP_DEG * rate_hz)``."""
    if not rate_hz > 0:
        raise ValueError(f"rate_hz must be above 0, got {rate_hz}")
    return min(AIR_DEG_S, MAX_STEP_DEG * float(rate_hz))


def speed(name_deg_s: float, rate_hz: float) -> float:
    """A named speed (``AIR_DEG_S``, ``CARRY_DEG_S``, ``NEAR_DEG_S``) capped by ``top_deg_s(rate_hz)``."""
    return min(float(name_deg_s), top_deg_s(rate_hz))


def _resolve(robot_type: str) -> str:
    """``robot_type``, or the real type a simulated one stands in for, when it is one these helpers know."""
    if robot_type in ENVELOPES_DEG:
        return robot_type
    from monorobot.detect.types import stands_in_for

    real = stands_in_for(robot_type)
    if real in ENVELOPES_DEG:
        return real
    known = ", ".join(ENVELOPES_DEG)
    raise ValueError(f"the motion helpers don't know the robot type {robot_type!r} (they know {known})")


def envelope_for(robot_type: str) -> dict[str, tuple[float, float]]:
    """The joint envelope (degrees, in joint order) of ``robot_type`` or of the type it stands in for."""
    return dict(ENVELOPES_DEG[_resolve(robot_type)])


def _check_length(joints_deg: Sequence[float], envelope: Mapping[str, tuple[float, float]]) -> None:
    if len(joints_deg) != len(envelope):
        raise ValueError(f"expected {len(envelope)} joints ({', '.join(envelope)}), got {len(joints_deg)}")


def clip_to_envelope(joints_deg: Sequence[float], envelope: Mapping[str, tuple[float, float]]) -> list[float]:
    """The pose held inside ``envelope``, joint by joint."""
    _check_length(joints_deg, envelope)
    return [min(max(float(v), lo), hi) for v, (lo, hi) in zip(joints_deg, envelope.values(), strict=True)]


def inside_envelope(joints_deg: Sequence[float], envelope: Mapping[str, tuple[float, float]],
                    eps: float = 1e-6) -> bool:
    """Whether every joint is inside ``envelope`` (within ``eps`` degrees)."""
    _check_length(joints_deg, envelope)
    return all(lo - eps <= float(v) <= hi + eps for v, (lo, hi) in zip(joints_deg, envelope.values(), strict=True))


def step_toward(current_deg: Sequence[float], goal_deg: Sequence[float],
                max_step_deg: float = MAX_STEP_DEG) -> list[float]:
    """The next target from ``current_deg`` toward ``goal_deg`` on the straight joint-space line, no joint
    moving more than ``max_step_deg``; ``goal_deg`` itself once it is that close."""
    if len(current_deg) != len(goal_deg):
        raise ValueError(f"{len(current_deg)} joints now, {len(goal_deg)} in the goal")
    if not max_step_deg > 0:
        raise ValueError(f"max_step_deg must be above 0, got {max_step_deg}")
    here = [float(v) for v in current_deg]
    goal = [float(v) for v in goal_deg]
    gap = max((abs(g - h) for h, g in zip(here, goal)), default=0.0)
    if gap <= max_step_deg:
        return goal
    f = max_step_deg / gap
    return [h + (g - h) * f for h, g in zip(here, goal)]


@dataclass(frozen=True)
class Segment:
    """Glide to ``goal_deg`` with the gripper going to ``gripper``, then stay still ``hold_s`` seconds.

    ``deg_per_s`` is 1 to ``AIR_DEG_S``; ``MotionRunner`` also holds it to ``top_deg_s(rate_hz)``.
    ``say`` is handed back on the first tick of the segment.
    """

    goal_deg: tuple[float, ...]
    gripper: float
    deg_per_s: float
    label: str
    hold_s: float = 0.0
    say: str | None = None

    def __post_init__(self) -> None:
        goal = tuple(float(v) for v in self.goal_deg)
        if not goal or not all(math.isfinite(v) for v in goal):
            raise ValueError(f"{self.label}: the goal must be finite joint angles, got {self.goal_deg!r}")
        object.__setattr__(self, "goal_deg", goal)
        if not 0.0 <= float(self.gripper) <= 1.0:
            raise ValueError(f"{self.label}: the gripper must be 0 to 1, got {self.gripper}")
        if not 1.0 <= float(self.deg_per_s) <= AIR_DEG_S:
            raise ValueError(f"{self.label}: the speed must be 1 to {AIR_DEG_S:g} degrees a second, "
                             f"got {self.deg_per_s}")
        if not (math.isfinite(float(self.hold_s)) and self.hold_s >= 0.0):
            raise ValueError(f"{self.label}: hold_s must be 0 or more, got {self.hold_s}")


class Glide:
    """One target per tick from ``start_deg`` to ``goal_deg``, on a straight line in joint space.

    Lasts ``max(min_s, largest joint gap / max_deg_per_s)``, so no joint moves faster than
    ``max_deg_per_s``. The gripper, given as ``(from, to)``, ramps over the same ticks.
    """

    def __init__(self, start_deg: Sequence[float], goal_deg: Sequence[float], max_deg_per_s: float, rate_hz: float,
                 min_s: float = 1.0, *, gripper: tuple[float, float] | None = None) -> None:
        self.start = [float(v) for v in start_deg]
        self.goal = [float(v) for v in goal_deg]
        if len(self.start) != len(self.goal):
            raise ValueError(f"{len(self.start)} joints at the start, {len(self.goal)} in the goal")
        gap = max((abs(g - s) for s, g in zip(self.start, self.goal)), default=0.0)
        self.duration_s = max(min_s, gap / max_deg_per_s)
        self.ticks = max(1, math.ceil(self.duration_s * rate_hz - 1e-9))
        self.gripper = gripper
        self.i = 0

    @property
    def done(self) -> bool:
        return self.i >= self.ticks

    def next(self) -> tuple[list[float], float | None]:
        self.i = min(self.i + 1, self.ticks)
        f = self.i / self.ticks
        joints = [s + (g - s) * f for s, g in zip(self.start, self.goal)]
        if self.gripper is None:
            return joints, None
        a, b = self.gripper
        return joints, a + (b - a) * f


@dataclass(frozen=True)
class Tick:
    """What one loop tick sends: the joint targets (degrees) and the gripper (0 closed, 1 open)."""

    joints_deg: list[float]
    gripper: float
    send: bool              # False while holding still: nothing is sent
    label: str
    say: str | None = None


class MotionRunner:
    """Runs a list of ``Segment``: one ``Tick`` per loop tick from ``step()``, None once done.

    Refuses (``ValueError``) a segment faster than ``top_deg_s(rate_hz)`` or with a goal of another
    length than the start.
    """

    def __init__(self, start_deg: Sequence[float], start_gripper: float, segments: Iterable[Segment],
                 rate_hz: float) -> None:
        cap = top_deg_s(rate_hz)
        self.rate_hz = float(rate_hz)
        self.segments = list(segments)
        self._at = [float(v) for v in start_deg]
        for seg in self.segments:
            if seg.deg_per_s > cap + _EPS:
                raise ValueError(f"{seg.label}: {seg.deg_per_s:g} degrees a second is over the top speed at "
                                 f"{self.rate_hz:g} Hz ({cap:g}); use speed(...)")
            if len(seg.goal_deg) != len(self._at):
                raise ValueError(f"{seg.label}: the goal has {len(seg.goal_deg)} joints, the arm {len(self._at)}")
        self._i = -1
        self._grip = min(1.0, max(0.0, float(start_gripper)))
        self._glide: Glide | None = None
        self._hold = 0
        self._say: str | None = None
        self.label = self.segments[0].label if self.segments else ""
        self.done = not self.segments

    def step(self) -> Tick | None:
        while not self.done:
            if self._glide is not None and not self._glide.done:
                joints, grip = self._glide.next()
                self._at, self._grip = joints, float(grip if grip is not None else self._grip)
                return self._tick(True)
            if self._hold > 0:
                self._hold -= 1
                return self._tick(False)
            self._i += 1
            if self._i >= len(self.segments):
                self.done = True
                break
            seg = self.segments[self._i]
            self.label = seg.label
            if seg.say:
                self._say = seg.say if self._say is None else f"{self._say} {seg.say}"
            gap = max(abs(g - a) for a, g in zip(self._at, seg.goal_deg))
            grip_gap = abs(seg.gripper - self._grip)
            self._glide = None
            if gap > 1e-9 or grip_gap > 1e-9:
                self._glide = Glide(self._at, seg.goal_deg, seg.deg_per_s, self.rate_hz,
                                    min_s=max(MIN_GLIDE_S, grip_gap * GRIPPER_FULL_S),
                                    gripper=(self._grip, seg.gripper))
            self._hold = round(seg.hold_s * self.rate_hz)
        return None

    def _tick(self, send: bool) -> Tick:
        say, self._say = self._say, None
        return Tick(list(self._at), self._grip, send, self.label, say)

    @property
    def at(self) -> tuple[list[float], float]:
        """Where the motion is now: the last joint targets (degrees) and gripper opening."""
        return list(self._at), self._grip


# The AL5D's gripper side ("open" or "closed") last sent through send_tick, per robot.
_al5d_sides: weakref.WeakKeyDictionary[Any, str] = weakref.WeakKeyDictionary()
_al5d_sides_by_id: dict[int, tuple[Any, str]] = {}


def _last_side(robot: Any) -> str | None:
    try:
        return _al5d_sides.get(robot)
    except TypeError:
        held = _al5d_sides_by_id.get(id(robot))
        return held[1] if held is not None and held[0] is robot else None


def _remember_side(robot: Any, side: str) -> None:
    try:
        _al5d_sides[robot] = side
    except TypeError:
        _al5d_sides_by_id[id(robot)] = (robot, side)


def send_tick(robot: Any, robot_type: str, tick: Tick, *, rate_hz: float) -> bool:
    """Send one tick to the arm; returns False when the robot refused a command.

    SO-101 follower (or a simulated one): ``send_teleop_action(radians, gripper)``, never
    ``move_joints``. AL5D: ``move_joints(radians, duration_ms=max(20, round(1000 / rate_hz)))``, and
    ``gripper_open()`` or ``gripper_close()`` only when the gripper crosses 0.5 (open at 0.5 and above)
    since the last gripper command this sent to this robot, or on the first tick. A tick with ``send=False`` sends
    nothing and returns True. Another robot type raises ``ValueError``.
    """
    kind = _resolve(robot_type)
    _check_length(tick.joints_deg, ENVELOPES_DEG[kind])
    if not tick.send:
        return True
    radians = [math.radians(float(v)) for v in tick.joints_deg]
    gripper = min(1.0, max(0.0, float(tick.gripper)))
    if kind == SO101:
        return bool(robot.send_teleop_action(radians, gripper))
    ok = bool(robot.move_joints(radians, duration_ms=max(20, round(1000 / rate_hz))))
    side = "open" if gripper >= 0.5 else "closed"
    if _last_side(robot) != side:
        moved = bool(robot.gripper_open() if side == "open" else robot.gripper_close())
        if moved:
            _remember_side(robot, side)
        ok = ok and moved
    return ok

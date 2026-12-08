"""Paced joint moves: a big ``move_joints`` target becomes a ramp of small, evenly timed goals.

A position-controlled servo given one far goal goes there at its full speed. Pure functions on numbers: the drivers
send the goals under their bus lock and check for a stop between two of them.
"""

from __future__ import annotations

import math
import numbers
from typing import Any, NamedTuple

import numpy as np

#: A target this close to the start on every joint, in degrees, is sent as one goal.
SMALL_GAP_DEG = 3.0
#: The top joint speed of a paced move at ``speed`` 1.0, degrees a second.
TOP_SPEED_DEG_S = 180.0
MIN_SPEED = 0.05
MAX_SPEED = 1.0
#: Goals a second.
RATE_HZ = 50
#: The share of the move's time the speed takes to rise from 0, and again to fall back to 0.
RAMP_FRACTION = 0.2
#: Safety limit: no goal is sent further than this from the arm's measured pose, on any arm joint, degrees.
#: The one exception is a steady teleop goal (``TELEOP_MAX_LEAD_DEG``). A paced goal leads the arm by at most 3.6
#: degrees (one tick at the top speed) plus the arm's lag and sag (about 2 degrees on an SO-101), so it is not cut.
MAX_LEAD_DEG = 10.0
#: The farthest a steady teleop goal is sent from the arm's measured pose, on any arm joint, degrees.
#: lerobot's soft servo setting (``P_Coefficient`` 16) drives a 10 degree error slowly, so under ``MAX_LEAD_DEG``
#: the follower trails the leader.
TELEOP_MAX_LEAD_DEG = 90.0
#: A joint of a steady teleop stream is stalled when it moved less than this toward its last goal, degrees.
#: About three steps of the STS3215's encoder (360 / 4096 = 0.088 degrees a step), over its read noise of one step.
STALL_PROGRESS_DEG = 0.25
#: A move whose last goal was cut sends it again once a tick for at most this long, real seconds.
CATCH_UP_S = 2.0


def peak_speed_deg_s(speed: Any) -> float:
    """The top joint speed for ``speed``, degrees a second. Raises ``ValueError`` for a ``speed`` that is not finite."""
    if isinstance(speed, bool) or not isinstance(speed, numbers.Real) or not math.isfinite(speed):
        raise ValueError(f"speed must be a number from {MIN_SPEED} to {MAX_SPEED}, got {speed!r}")
    return min(MAX_SPEED, max(MIN_SPEED, float(speed))) * TOP_SPEED_DEG_S


def duration_s(gap_deg: float, speed: Any) -> float:
    """How long a paced move of ``gap_deg`` (the farthest joint) takes at ``speed``, ramps included.

    The ramps move at half the top speed on average.
    """
    return abs(gap_deg) / (peak_speed_deg_s(speed) * (1.0 - RAMP_FRACTION))


def _progress(t: float, total: float) -> float:
    """The share of the path covered at time ``t`` of a move of ``total`` seconds (0 to 1)."""
    ramp = RAMP_FRACTION * total
    cruise = total - 2 * ramp

    def covered(u: float) -> float:
        if u <= ramp:
            return u / 2 - ramp / (2 * math.pi) * math.sin(math.pi * u / ramp)
        return ramp / 2 + (u - ramp)

    length = ramp + cruise
    if t >= total:
        return 1.0
    if t <= ramp + cruise:
        return covered(t) / length
    return 1.0 - covered(total - t) / length


def waypoints(start_deg: Any, goal_deg: Any, speed: Any, rate_hz: float = RATE_HZ) -> list[np.ndarray]:
    """The goals that take the joints from ``start_deg`` to ``goal_deg`` at ``speed``, one per ``1 / rate_hz`` s.

    ``[goal]`` when no joint is more than ``SMALL_GAP_DEG`` from its start. Otherwise evenly timed goals on the
    straight line in joint space, ending exactly at ``goal_deg``, with a cosine ramp at each end.
    """
    start = np.asarray(start_deg, dtype=float)
    goal = np.asarray(goal_deg, dtype=float)
    if start.shape != goal.shape:
        raise ValueError(f"start has {start.size} joints, goal {goal.size}")
    if not (np.all(np.isfinite(start)) and np.all(np.isfinite(goal))):
        raise ValueError("joint positions must be finite numbers")
    gap = float(np.max(np.abs(goal - start))) if goal.size else 0.0
    if gap <= SMALL_GAP_DEG:
        peak_speed_deg_s(speed)    # a bad speed is refused whatever the gap
        return [goal.copy()]
    # Rounded up to whole ticks, so the move only gets slower.
    ticks = math.ceil(duration_s(gap, speed) * rate_hz - 1e-9)
    total = ticks / rate_hz
    plan = [start + (goal - start) * _progress(k / rate_hz, total) for k in range(1, ticks)]
    plan.append(goal.copy())
    return plan


class TeleopStream(NamedTuple):
    """A teleop stream's last goal, degrees, one value per arm joint. ``stalled`` and ``held``: per joint, at it."""

    continue_from: np.ndarray
    asked_goal: np.ndarray
    measured_pose: np.ndarray
    sent_goal: np.ndarray
    stalled: np.ndarray
    held: np.ndarray


class TeleopCaps(NamedTuple):
    """What ``teleop_caps`` decides for one teleop goal: each joint's cap in degrees, whether the goal continues
    the stream (``steady``), and per joint whether it is stalled, held to the narrow cap, and its ``progress``
    toward the stream's last goal in degrees."""

    caps: np.ndarray
    steady: bool
    stalled: np.ndarray
    held: np.ndarray
    progress: np.ndarray


def continues(goal: Any, last: Any, most: float = MAX_LEAD_DEG) -> bool:
    """Whether ``goal`` steps at most ``most`` from ``last`` on every joint: a steady teleop stream.

    False when ``last`` is None. Per call, not per second.
    """
    if last is None:
        return False
    step = np.abs(np.asarray(goal, dtype=float) - np.asarray(last, dtype=float))
    return bool(step.size) and bool(np.all(step <= most))


def stalled(stream: TeleopStream, here: Any, progress: float = STALL_PROGRESS_DEG) -> np.ndarray:
    """Per joint: whether the stream's last goal asked it to move more than ``progress`` and it has moved less than
    ``progress`` toward that goal since, to ``here`` (degrees). A reading that is not a number counts as stalled.
    """
    asked, seen = np.asarray(stream.asked_goal, dtype=float), np.asarray(stream.measured_pose, dtype=float)
    with np.errstate(invalid="ignore"):
        return ~(np.abs(asked - seen) <= progress) & ~(moved(stream, here) >= progress)


def moved(stream: TeleopStream, here: Any) -> np.ndarray:
    """Per joint: how far it moved toward the stream's last goal as asked, from where it was then to ``here``
    (degrees; negative when pushed back)."""
    asked, seen = np.asarray(stream.asked_goal, dtype=float), np.asarray(stream.measured_pose, dtype=float)
    with np.errstate(invalid="ignore"):
        return (np.asarray(here, dtype=float) - seen) * np.sign(asked - seen)


def teleop_caps(stream: TeleopStream | None, asked: Any, here: Any, narrow: Any, wide: Any) -> TeleopCaps:
    """The caps for a teleop goal ``asked`` with the arm at ``here`` (degrees), one per arm joint, and why.

    A goal that does not continue ``stream`` is a start: ``narrow`` on every joint. One that does gets ``wide``, but
    ``narrow`` on a held joint. A joint is held once it is stalled at two goals in a row, and stays held until its
    goal as asked is within ``MAX_LEAD_DEG`` of the goal last sent to it, so a freed joint never swings by its
    whole lead at once.
    """
    asked = np.asarray(asked, dtype=float)
    narrow_caps = np.broadcast_to(np.asarray(narrow, dtype=float), asked.shape)
    none = np.zeros(asked.shape, dtype=bool)
    if stream is None or not continues(asked, stream.continue_from):
        return TeleopCaps(narrow_caps.copy(), False, none, none, np.zeros(asked.shape))
    wide_caps = np.broadcast_to(np.asarray(wide, dtype=float), asked.shape)
    now = stalled(stream, here)
    with np.errstate(invalid="ignore"):
        still_far = ~(np.abs(asked - np.asarray(stream.sent_goal, dtype=float)) <= MAX_LEAD_DEG)
    held = (now & stream.stalled) | (stream.held & still_far)
    return TeleopCaps(np.where(held, narrow_caps, wide_caps), True, now, held, moved(stream, here))


def next_stream(asked: Any, sent: Any, here: Any, decided: TeleopCaps) -> TeleopStream:
    """The stream after a teleop goal ``asked``, sent as ``sent`` with the arm at ``here`` (degrees), with what
    ``teleop_caps`` ``decided`` for it."""
    asked, sent = np.array(asked, dtype=float), np.array(sent, dtype=float)
    return TeleopStream(
        asked.copy() if decided.steady else sent.copy(), asked, np.array(here, dtype=float), sent,
        np.array(decided.stalled, dtype=bool), np.array(decided.held, dtype=bool),
    )


def cap_lead(goal: Any, present: Any, most: Any = MAX_LEAD_DEG) -> tuple[np.ndarray, float]:
    """``goal`` with each joint brought to within ``most`` of ``present``, and how far past ``most`` it was.

    ``most`` is one number or one per joint; the excess is 0.0 when no joint was cut. A joint whose goal or present
    position is not finite is left as asked.
    """
    goal = np.asarray(goal, dtype=float)
    present = np.asarray(present, dtype=float)
    most = np.broadcast_to(np.asarray(most, dtype=float), goal.shape)
    with np.errstate(invalid="ignore"):
        lead = goal - present
        measured = np.isfinite(lead)
        capped = np.where(measured, present + np.clip(lead, -most, most), goal)
        excess = np.where(measured, np.abs(lead) - most, 0.0)
    return capped, (max(0.0, float(np.max(excess))) if goal.size else 0.0)


__all__ = [
    "CATCH_UP_S",
    "MAX_LEAD_DEG",
    "MAX_SPEED",
    "MIN_SPEED",
    "RAMP_FRACTION",
    "RATE_HZ",
    "SMALL_GAP_DEG",
    "STALL_PROGRESS_DEG",
    "TELEOP_MAX_LEAD_DEG",
    "TOP_SPEED_DEG_S",
    "TeleopCaps",
    "TeleopStream",
    "cap_lead",
    "continues",
    "duration_s",
    "moved",
    "next_stream",
    "peak_speed_deg_s",
    "stalled",
    "teleop_caps",
    "waypoints",
]

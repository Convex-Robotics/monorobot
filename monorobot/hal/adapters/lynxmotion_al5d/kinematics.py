"""Forward and inverse kinematics of the Lynxmotion AL5D, as plain functions (no serial port, no adapter).

Joints are ``[base, shoulder, elbow, wrist]`` in the reference URDF's conventions: the base turns the
arm about the vertical axis; shoulder 0 is horizontal forward and 90 degrees straight up; elbow and
wrist are relative to the link before them, 0 straight. The gripper's pitch, its angle from
horizontal, is ``shoulder + elbow + wrist``: 0 level, -90 pointing straight down. Positions have
``x`` forward, ``y`` to the arm's left and ``z = 0`` at the table.

The public functions take degrees and millimetres. The adapter works in radians and metres and calls
the ``*_rad`` functions below, which do the same arithmetic the adapter always did.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

# Radians. Each joint spans its servo's 180 degrees. The reference URDF gives the base 360 degrees, more
# than its servo turns.
JOINT_LIMITS = np.array(
    [
        [-math.pi / 2, math.pi / 2],
        [0.0, math.pi],
        [-math.pi, 0.0],
        [-math.pi / 2, math.pi / 2],
    ]
)
# The same limits in degrees: base, shoulder, elbow, wrist.
JOINT_LIMITS_DEG: tuple[tuple[float, float], ...] = ((-90.0, 90.0), (0.0, 180.0), (-180.0, 0.0), (-90.0, 90.0))
JOINT_NAMES: tuple[str, ...] = ("base", "shoulder", "elbow", "wrist")

# Link lengths in metres (PLTW assembly guide)
L_SHOULDER_ELBOW = 0.146   # 5.75"
L_ELBOW_WRIST = 0.187      # 7.375" (includes forearm tube)
L_WRIST_GRIPPER = 0.086    # 3.375"

# Shoulder joint height above the table, from the URDF. FK and IK use the table surface as z=0.
BASE_HEIGHT_M = 0.09

# A solved pose must put the gripper's tip this close to its target.
IK_TOLERANCE_M = 0.005

_LIMIT_EPS_RAD = 1e-9

OUT_OF_REACH = "out of reach"
BELOW_TABLE = "below the table"
PAST_LIMIT = "a joint past its limit"


class Unreachable(ValueError):
    """A target the arm can't reach. Its text says why: out of reach, below the table, or a joint past its limit."""


@dataclass(frozen=True)
class AL5DPose:
    """Where the gripper's tip is, and how it points."""

    x_mm: float
    y_mm: float
    z_mm: float                # z = 0 at the table
    pitch_deg: float           # the gripper's angle from horizontal: 0 level, -90 straight down
    yaw_deg: float             # the base's turn


# --------------------------------------------------------------------------- radians and metres


def fk_points_rad(joints: Sequence[float], tool_m: float = 0.0) -> tuple[tuple[float, float, float], ...]:
    """The elbow, the wrist and the gripper's tip, each ``(x, y, z)`` in metres, for joints in radians."""
    base, shoulder, elbow, wrist = (float(v) for v in joints[:4])
    a1 = shoulder
    a2 = shoulder + elbow
    a3 = shoulder + elbow + wrist
    r1 = L_SHOULDER_ELBOW * math.cos(a1)
    z1 = L_SHOULDER_ELBOW * math.sin(a1)
    r2 = r1 + L_ELBOW_WRIST * math.cos(a2)
    z2 = z1 + L_ELBOW_WRIST * math.sin(a2)
    r3 = r2 + (L_WRIST_GRIPPER + tool_m) * math.cos(a3)
    z3 = z2 + (L_WRIST_GRIPPER + tool_m) * math.sin(a3)
    c, s = math.cos(base), math.sin(base)
    return tuple((r * c, r * s, z + BASE_HEIGHT_M) for r, z in ((r1, z1), (r2, z2), (r3, z3)))


def fk_rad(joints: Sequence[float], tool_m: float = 0.0) -> list[float]:
    """``[x, y, z, qx, qy, qz, qw]``: the tip in metres (z = 0 at the table) and the base's yaw as a quaternion.

    The orientation carries the base yaw only, not the gripper pitch (the adapter's telemetry shape).
    """
    base, shoulder, elbow, wrist = joints[:4]

    a1 = shoulder
    a2 = shoulder + elbow
    a3 = shoulder + elbow + wrist

    r = (L_SHOULDER_ELBOW * math.cos(a1)
         + L_ELBOW_WRIST * math.cos(a2)
         + (L_WRIST_GRIPPER + tool_m) * math.cos(a3))
    z_from_shoulder = (L_SHOULDER_ELBOW * math.sin(a1)
                       + L_ELBOW_WRIST * math.sin(a2)
                       + (L_WRIST_GRIPPER + tool_m) * math.sin(a3))

    z = z_from_shoulder + BASE_HEIGHT_M

    x = r * math.cos(base)
    y = r * math.sin(base)

    qw = math.cos(base / 2)
    qz = math.sin(base / 2)
    return [x, y, z, 0.0, 0.0, qz, qw]


def ik_rad(position: Sequence[float], *, pitch_rad: float = 0.0, tool_m: float = 0.0,
           clip: bool = False) -> list[float]:
    """``[base, shoulder, elbow, wrist]`` in radians putting the tip at ``position`` (metres) at ``pitch_rad``.

    Raises ``Unreachable``. With ``clip=True`` (the adapter's ``move_to_pose``), each joint is clipped
    to its limit and the pose is accepted when the tip still lands within ``IK_TOLERANCE_M``; only the
    target's height is checked against the table. With ``clip=False`` a joint outside its limit is
    refused, as is an elbow, a wrist or a tip below the table.
    """
    x, y, z = (float(v) for v in position)

    if z < 0:
        raise Unreachable(f"{BELOW_TABLE} (the target is {z * 1000:.0f} mm under it)")

    base = math.atan2(y, x)
    r = math.sqrt(x**2 + y**2)
    z_from_shoulder = z - BASE_HEIGHT_M

    last = L_WRIST_GRIPPER + tool_m
    r_target = r - last * math.cos(pitch_rad)
    z_target = z_from_shoulder - last * math.sin(pitch_rad)

    L1 = L_SHOULDER_ELBOW  # noqa: N806 - the link names of the textbook solution
    L2 = L_ELBOW_WRIST  # noqa: N806
    d_sq = r_target**2 + z_target**2
    d = math.sqrt(d_sq)

    if d > L1 + L2:
        raise Unreachable(f"{OUT_OF_REACH} (the wrist would need {d * 1000:.0f} mm, at most {(L1 + L2) * 1000:.0f})")
    if d < abs(L1 - L2):
        raise Unreachable(f"{OUT_OF_REACH} (too close to the shoulder: {d * 1000:.0f} mm)")

    cos_theta2 = (d_sq - L1**2 - L2**2) / (2 * L1 * L2)
    cos_theta2 = float(np.clip(cos_theta2, -1.0, 1.0))
    theta2 = -math.acos(cos_theta2)

    k1 = L1 + L2 * math.cos(theta2)
    k2 = L2 * math.sin(theta2)
    theta1 = math.atan2(z_target, r_target) - math.atan2(k2, k1)

    shoulder = theta1
    elbow = theta2
    wrist = pitch_rad - (shoulder + elbow)

    result = [base, shoulder, elbow, wrist]
    if clip:
        for i in range(4):
            result[i] = float(np.clip(result[i], JOINT_LIMITS[i, 0], JOINT_LIMITS[i, 1]))
    else:
        for i, name in enumerate(JOINT_NAMES):
            lo, hi = JOINT_LIMITS[i]
            if not lo - _LIMIT_EPS_RAD <= result[i] <= hi + _LIMIT_EPS_RAD:
                raise Unreachable(
                    f"{PAST_LIMIT} (the {name} would be at {math.degrees(result[i]):.1f} degrees, "
                    f"limits {math.degrees(lo):.0f} to {math.degrees(hi):.0f})"
                )
        result = [float(min(max(v, lo), hi)) for v, (lo, hi) in zip(result, JOINT_LIMITS, strict=True)]
        for point, (_px, _py, pz) in zip(("elbow", "wrist", "tip"), fk_points_rad(result, tool_m), strict=True):
            if pz < 0:
                raise Unreachable(f"{BELOW_TABLE} (the {point} would be {-pz * 1000:.0f} mm under it)")

    # Clipping a joint to its limit moves the gripper elsewhere, possibly below the table.
    miss = math.dist(fk_rad(result, tool_m)[:3], (x, y, z))
    if miss > IK_TOLERANCE_M:
        raise Unreachable(f"{PAST_LIMIT} (the gripper would land {miss * 1000:.1f} mm away)")

    return result


# --------------------------------------------------------------------------- degrees and millimetres


def al5d_fk(joints_deg: Sequence[float], *, tool_mm: float = 0.0) -> AL5DPose:
    """Where the tip is for ``[base, shoulder, elbow, wrist]`` in degrees; ``tool_mm`` lengthens the gripper."""
    if len(joints_deg) < 4:
        raise ValueError(f"the AL5D has 4 joints, got {len(joints_deg)}")
    base, shoulder, elbow, wrist = (float(v) for v in joints_deg[:4])
    joints = [math.radians(v) for v in (base, shoulder, elbow, wrist)]
    x, y, z = fk_rad(joints, tool_mm / 1000.0)[:3]
    return AL5DPose(x_mm=x * 1000.0, y_mm=y * 1000.0, z_mm=z * 1000.0,
                    pitch_deg=shoulder + elbow + wrist, yaw_deg=base)


def al5d_ik(x_mm: float, y_mm: float, z_mm: float, *, pitch_deg: float = 0.0, tool_mm: float = 0.0,
            clip: bool = False) -> tuple[float, float, float, float]:
    """``(base, shoulder, elbow, wrist)`` in degrees putting the tip at the target with the gripper at ``pitch_deg``.

    ``tool_mm`` lengthens the last link along the gripper (a pen that sticks out past its tip).
    Raises ``Unreachable`` when a joint falls outside its limit, the elbow, the wrist or the tip falls
    below the table, or the tip lands more than 5 mm from the target. ``clip=True`` is only for the
    adapter's ``move_to_pose``: each joint is clipped to its limit instead, and only the target's
    height is checked against the table.
    """
    joints = ik_rad((x_mm / 1000.0, y_mm / 1000.0, z_mm / 1000.0), pitch_rad=math.radians(pitch_deg),
                    tool_m=tool_mm / 1000.0, clip=clip)
    base, shoulder, elbow, wrist = (math.degrees(v) for v in joints)
    return base, shoulder, elbow, wrist


def al5d_ik_any_pitch(x_mm: float, y_mm: float, z_mm: float, *, prefer_deg: float, lo_deg: float = -90.0,
                      hi_deg: float = 0.0, step_deg: float = 5.0,
                      tool_mm: float = 0.0) -> tuple[tuple[float, float, float, float], float]:
    """``(joints_deg, pitch_deg)``: the first pitch that reaches the target, from ``prefer_deg`` outward.

    Tries ``prefer_deg``, then ``prefer_deg + step_deg``, ``prefer_deg - step_deg``, ``prefer_deg + 2 *
    step_deg`` and so on, each inside ``[lo_deg, hi_deg]``. Never clips. Raises ``Unreachable`` with
    the reason at ``prefer_deg`` when no pitch works.
    """
    if not lo_deg <= prefer_deg <= hi_deg:
        raise ValueError(f"prefer_deg {prefer_deg} is outside {lo_deg} to {hi_deg}")
    if step_deg <= 0:
        raise ValueError(f"step_deg must be above 0, got {step_deg}")
    pitches = [float(prefer_deg)]
    k = 1
    while True:
        up, down = prefer_deg + k * step_deg, prefer_deg - k * step_deg
        if up > hi_deg + 1e-9 and down < lo_deg - 1e-9:
            break
        pitches += [p for p in (up, down) if lo_deg - 1e-9 <= p <= hi_deg + 1e-9]
        k += 1
    first: Unreachable | None = None
    for pitch in pitches:
        try:
            return al5d_ik(x_mm, y_mm, z_mm, pitch_deg=pitch, tool_mm=tool_mm), pitch
        except Unreachable as exc:
            first = first or exc
    assert first is not None
    raise Unreachable(f"{first} at {prefer_deg:g} degrees, and no pitch from {lo_deg:g} to {hi_deg:g} works")

"""Joint limits read from a robot's URDF, and small helpers to combine and hand them on.

A driver reads its limits once at import, from the URDF it vendors, and puts them in ``CAPABILITIES`` so the
``SafetyMonitor`` refuses a target past a limit before it reaches the robot. Standard library only.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ElementTree
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

__all__ = [
    "LimitsError",
    "capability_limits",
    "declared_range",
    "in_degrees",
    "outside",
    "tighter",
    "urdf_joint_limits",
    "urdf_velocity_limits",
]

_MOVING_TYPES = ("revolute", "prismatic")


class LimitsError(ValueError):
    """A limit is missing or makes no sense."""


def _joint_elements(urdf: Path, joints: Sequence[str]) -> list[ElementTree.Element]:
    """The <joint> element of each named joint, children of <robot> only, in the order given."""
    try:
        root = ElementTree.parse(urdf).getroot()
    except (OSError, ElementTree.ParseError) as exc:
        raise LimitsError(f"{urdf}: cannot read it: {exc}") from exc
    found: dict[str, ElementTree.Element] = {}
    for joint in root.findall("joint"):
        name = joint.get("name")
        if name is None:
            continue
        if name in found:
            raise LimitsError(f"{urdf}: joint {name!r} is there twice")
        found[name] = joint
    out = []
    for name in joints:
        joint = found.get(name)
        if joint is None:
            raise LimitsError(f"{urdf}: joint {name!r} is missing")
        kind = joint.get("type")
        if kind == "continuous":
            raise LimitsError(f"{urdf}: joint {name!r} is continuous, so it has no limits")
        if kind not in _MOVING_TYPES:
            raise LimitsError(f"{urdf}: joint {name!r} is {kind!r}, not revolute or prismatic")
        out.append(joint)
    return out


def _number(joint: ElementTree.Element, limit: ElementTree.Element, key: str, urdf: Path) -> float:
    name = joint.get("name")
    text = limit.get(key)
    if text is None:
        raise LimitsError(f"{urdf}: joint {name!r} has no {key} limit")
    try:
        value = float(text)
    except ValueError:
        raise LimitsError(f"{urdf}: joint {name!r} has {key}={text!r}, not a number") from None
    if not math.isfinite(value):
        raise LimitsError(f"{urdf}: joint {name!r} has {key}={text!r}, not a finite number")
    return value


def urdf_joint_limits(urdf: Path, joints: Sequence[str]) -> tuple[tuple[float, float], ...]:
    """Lower and upper of each named joint, in the order given: radians for a revolute joint, metres for a
    prismatic one. Reads the <joint> children of <robot> only (not those inside <transmission>).
    Raises LimitsError naming the joint when it is missing, continuous, has no <limit>, a bound is missing or not
    finite, or lower >= upper."""
    limits = []
    for joint in _joint_elements(urdf, joints):
        name = joint.get("name")
        limit = joint.find("limit")
        if limit is None:
            raise LimitsError(f"{urdf}: joint {name!r} has no <limit>")
        lower = _number(joint, limit, "lower", urdf)
        upper = _number(joint, limit, "upper", urdf)
        if lower >= upper:
            raise LimitsError(f"{urdf}: joint {name!r} has lower {lower} not below upper {upper}")
        limits.append((lower, upper))
    return tuple(limits)


def urdf_velocity_limits(urdf: Path, joints: Sequence[str]) -> tuple[float, ...]:
    """The <limit velocity=...> of each named joint; LimitsError when one is missing or not positive."""
    speeds = []
    for joint in _joint_elements(urdf, joints):
        name = joint.get("name")
        limit = joint.find("limit")
        if limit is None:
            raise LimitsError(f"{urdf}: joint {name!r} has no <limit>")
        velocity = _number(joint, limit, "velocity", urdf)
        if velocity <= 0:
            raise LimitsError(f"{urdf}: joint {name!r} has velocity {velocity}, not above zero")
        speeds.append(velocity)
    return tuple(speeds)


def tighter(a: Sequence[tuple[float, float]], b: Sequence[tuple[float, float]]) -> tuple[tuple[float, float], ...]:
    """Joint by joint, the larger lower bound and the smaller upper one. LimitsError on unequal lengths or an empty
    result."""
    if len(a) != len(b):
        raise LimitsError(f"cannot combine limits for {len(a)} joints with limits for {len(b)}")
    if not a:
        raise LimitsError("there are no joints to combine")
    out = []
    for i, ((a_lo, a_hi), (b_lo, b_hi)) in enumerate(zip(a, b, strict=True)):
        lo, hi = max(a_lo, b_lo), min(a_hi, b_hi)
        if lo >= hi:
            raise LimitsError(f"joint {i}: the two limits do not overlap ({a_lo}..{a_hi} and {b_lo}..{b_hi})")
        out.append((lo, hi))
    return tuple(out)


def capability_limits(limits: Sequence[tuple[float, float]]) -> dict[str, list[float]]:
    """{"joint_limits_lo": [...], "joint_limits_hi": [...]} for CAPABILITIES."""
    return {
        "joint_limits_lo": [lo for lo, _ in limits],
        "joint_limits_hi": [hi for _, hi in limits],
    }


def in_degrees(limits: Sequence[tuple[float, float]]) -> tuple[tuple[float, float], ...]:
    """The same limits, radians turned to degrees."""
    return tuple((math.degrees(lo), math.degrees(hi)) for lo, hi in limits)


def declared_range(table: Mapping[str, Any], key: str, where: str = "CAPABILITIES") -> tuple[float, float]:
    """The ``[lower, upper]`` pair a robot declares under ``table[key]``. LimitsError naming ``where`` and the key
    when it is missing, not two finite numbers, or lower is not below upper."""
    pair = table.get(key) if isinstance(table, Mapping) else None
    if not isinstance(pair, (list, tuple)) or len(pair) != 2:
        raise LimitsError(f"{where}[{key!r}] must be [lower, upper], not {pair!r}")
    try:
        lower, upper = float(pair[0]), float(pair[1])
    except (TypeError, ValueError):
        raise LimitsError(f"{where}[{key!r}] must hold two numbers, not {pair!r}") from None
    if not (math.isfinite(lower) and math.isfinite(upper)):
        raise LimitsError(f"{where}[{key!r}] must hold finite numbers, not {pair!r}")
    if lower >= upper:
        raise LimitsError(f"{where}[{key!r}] has lower {lower} not below upper {upper}")
    return lower, upper


def outside(value: float, bounds: tuple[float, float]) -> bool:
    """True when ``value`` is below the lower bound or above the upper one."""
    lower, upper = bounds
    return not lower <= value <= upper

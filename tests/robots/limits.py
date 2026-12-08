"""Checks that a driver's limits are its source's. Written apart from ``monorobot.hal.limits``, which they check."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ElementTree
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from monorobot.hal.capabilities import normalize_capabilities
from monorobot.hal.safety import SafetyMonitor, SafetyViolation

ONE_DEGREE = math.radians(1.0)


def read_urdf_limits(urdf: Path) -> dict[str, tuple[float, float]]:
    """{joint name: (lower, upper)} for every revolute or prismatic joint of the robot (none from a transmission)."""
    out: dict[str, tuple[float, float]] = {}
    for element in list(ElementTree.parse(urdf).getroot()):
        if element.tag != "joint" or element.get("type") not in ("revolute", "prismatic"):
            continue
        limit = element.find("limit")
        if limit is None:
            continue
        out[str(element.get("name"))] = (float(limit.attrib["lower"]), float(limit.attrib["upper"]))
    return out


def assert_limits_equal_urdf(capabilities: Mapping[str, Any], urdf: Path, joints: Sequence[str], *,
                             tighter: Mapping[str, tuple[float, float]] | None = None) -> None:
    """joint_limits_lo/hi equal the URDF's, or the given tighter pair where the driver cites a tighter source."""
    caps = normalize_capabilities(dict(capabilities))
    source = read_urdf_limits(urdf)
    missing = [name for name in joints if name not in source and name not in (tighter or {})]
    assert not missing, f"{urdf.name} has no limits for {missing}"
    expected = [(tighter or {}).get(name, source.get(name)) for name in joints]
    assert caps["joint_limits_lo"] == [lo for lo, _ in expected], f"lower limits differ from {urdf.name}"
    assert caps["joint_limits_hi"] == [hi for _, hi in expected], f"upper limits differ from {urdf.name}"


def assert_each_limit_is_refused(adapter_cls: type, middle: Sequence[float], endless: Sequence[int] = ()) -> None:
    """SafetyMonitor from CAPABILITIES: middle passes; one degree past each bound of each joint is refused, but for
    the ``endless`` joints, which turn without end and take any angle (a full turn and more past each bound)."""
    monitor = SafetyMonitor.for_adapter(adapter_cls)
    caps = normalize_capabilities(adapter_cls.CAPABILITIES)
    lo, hi = caps["joint_limits_lo"], caps["joint_limits_hi"]
    assert len(middle) == len(lo) == len(hi), "give one middle value per limited joint"
    monitor.validate("move_joints", {"joints": list(middle)})
    for i in range(len(middle)):
        if i in endless:
            for past in (lo[i] - 7.0, hi[i] + 7.0):
                target = list(middle)
                target[i] = past
                monitor.validate("move_joints", {"joints": target})
            continue
        for past in (lo[i] - ONE_DEGREE, hi[i] + ONE_DEGREE):
            target = list(middle)
            target[i] = past
            with pytest.raises(SafetyViolation, match=f"Joint {i}"):
                monitor.validate("move_joints", {"joints": target})


__all__ = ["ONE_DEGREE", "assert_each_limit_is_refused", "assert_limits_equal_urdf", "read_urdf_limits"]

"""What every simulated arm shares: its state file (``state``) and its motion model (``arm``).

``start_pose_deg`` is the pose serve writes for a simulated arm it adds: its adapter's ``START_POSE_DEG``.
"""

from __future__ import annotations

from typing import Any


def start_pose_deg(type_slug: str) -> list[float]:
    """The pose, in degrees, a newly added simulated ``type_slug`` starts in: its adapter's ``START_POSE_DEG``.

    Raises ``ValueError`` for a type that is not simulated or whose adapter has no start pose.
    """
    from monorobot.detect.types import robot_type
    from monorobot.hal.registry import get_adapter_class

    rt = robot_type(type_slug)
    if rt is None or not rt.simulated:
        raise ValueError(f"{type_slug!r} is not a simulated robot type")
    cls: Any = get_adapter_class(type_slug)
    pose = getattr(cls, "START_POSE_DEG", None)
    if pose is None:
        raise ValueError(f"{type_slug}'s adapter {cls.__name__} has no START_POSE_DEG")
    return [float(v) for v in pose]


__all__ = ["start_pose_deg"]

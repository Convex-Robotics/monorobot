"""The simulated SO-101's arm: the general simulated arm with the real SO-101's joint limits and read errors.

Serve fakes an unplug (``connected: false``) or a power cut (``powered: false``) by writing the state file.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from monorobot.hal.adapters.hf_so101.follower import JOINT_LIMITS_DEG
from monorobot.hal.sim import arm as _general
from monorobot.hal.sim.arm import MAX_SPEED_DEG_S, SimStateError, positive_scale

_LO, _HI = _general.limits_arrays(JOINT_LIMITS_DEG)


def unanswered(label: str) -> str:
    """What lerobot 0.7 says when no motor answers a read, for a simulated arm whose power is off."""
    return (f"{label}: Failed to sync read 'Present_Position' from motor IDs [1, 2, 3, 4, 5, 6] after 3 tries. "
            "motor 1: Operation timed out (simulated: its motors' power is off)")


def clamp_joints(joints_deg: Any) -> np.ndarray:
    return np.clip(np.asarray(joints_deg, dtype=float), _LO, _HI)


class SimArm(_general.SimArm):
    """One simulated SO-101 arm, with the real arm's joint limits."""

    def __init__(
        self,
        *,
        slug: str,
        label: str,
        robot_id: str,
        state_dir: Path | str | None,
        time_scale: float,
        start_pose_deg: np.ndarray,
    ) -> None:
        super().__init__(
            slug=slug, label=label, robot_id=robot_id, state_dir=state_dir, time_scale=time_scale,
            start_pose_deg=start_pose_deg, limits_deg=JOINT_LIMITS_DEG, unanswered=unanswered,
            start_words="folded at rest",
        )


__all__ = [
    "JOINT_LIMITS_DEG", "MAX_SPEED_DEG_S", "SimArm", "SimStateError", "clamp_joints", "positive_scale", "unanswered",
]

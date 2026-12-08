"""Powered YAM follower, including combined joint/gripper teleop targets."""

from __future__ import annotations

from typing import Any

import numpy as np

from monorobot.hal.adapters.i2rt_yam_pro.common import ARM_DOFS, YAMCommon
from monorobot.hal.base import ArmRobot
from monorobot.hal.hold import HoldsAtStop


class YAMProFollowerAdapter(YAMCommon, ArmRobot, HoldsAtStop):
    CAPABILITIES = {
        **YAMCommon.CAPABILITIES,
        "extras": {
            **YAMCommon.CAPABILITIES["extras"],
            # A fixed limiter set by the pinned SDK, not a calibrated gripping force.
            "default_gripper_force_n": 50.0,
        },
    }

    def __init__(
        self, channel: str, gripper_type: str = "linear_3507", **kwargs: Any,
    ) -> None:
        """``channel`` is the arm's CAN interface, with no default: ``can0`` may be the other arm of a pair."""
        if gripper_type == "yam_teaching_handle":
            raise ValueError("The follower requires a powered gripper")
        super().__init__(channel=channel, gripper_type=gripper_type, **kwargs)

    def send_teleop_action(
        self, arm_joints_rad: list[float], gripper_width: float,
    ) -> bool:
        """Send all seven targets in one command. Does not block."""
        arm = self._validate_joints(arm_joints_rad)
        opening = self._validate_width(gripper_width)
        with self._lock:
            self._require_motion_allowed()
            current = self._read_full_positions()[:ARM_DOFS]
            if np.any(np.abs(arm - current) > self._max_relative_target):
                raise ValueError(
                    "Teleop target exceeds max_relative_target; align the arms "
                    "before mirroring or reduce leader movement"
                )
            self._send_direct_target(np.append(arm, opening))
        return True

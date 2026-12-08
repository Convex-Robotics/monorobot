"""The Lynxmotion AL5D's forward and inverse kinematics, in degrees and millimetres, for apps.

Joints are ``[base, shoulder, elbow, wrist]``; the gripper's pitch is ``shoulder + elbow + wrist``
(0 level, -90 straight down); ``z = 0`` at the table. ``al5d_ik`` refuses a target (``Unreachable``)
rather than clip a joint; see ``monorobot.hal.adapters.lynxmotion_al5d.kinematics``.
"""

from monorobot.hal.adapters.lynxmotion_al5d.kinematics import (
    JOINT_LIMITS_DEG,
    JOINT_NAMES,
    AL5DPose,
    Unreachable,
    al5d_fk,
    al5d_ik,
    al5d_ik_any_pitch,
)

__all__ = [
    "JOINT_LIMITS_DEG",
    "JOINT_NAMES",
    "AL5DPose",
    "Unreachable",
    "al5d_fk",
    "al5d_ik",
    "al5d_ik_any_pitch",
]

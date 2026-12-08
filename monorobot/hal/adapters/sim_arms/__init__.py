"""Kinematic twins of six arms: no hardware, no extra, and the real arm's URDF and joint limits.

They stand in for ``agilex_piper``, ``ufactory_xarm6``, ``ufactory_xarm7``, ``ufactory_lite6``, ``franka_fr3`` and
``universal_robots_ur5e``, so apps made for those arms run on them. They do not run the robot's own software.
"""

from monorobot.hal.adapters.sim_arms.twin import ArmDescription, SimArmAdapter
from monorobot.hal.adapters.sim_arms.twins import (
    ADAPTERS_BY_SLUG,
    SimFR3Adapter,
    SimLite6Adapter,
    SimPiperAdapter,
    SimUR5eAdapter,
    SimXArm6Adapter,
    SimXArm7Adapter,
)

__all__ = [
    "ADAPTERS_BY_SLUG", "ArmDescription", "SimArmAdapter", "SimFR3Adapter", "SimLite6Adapter", "SimPiperAdapter",
    "SimUR5eAdapter", "SimXArm6Adapter", "SimXArm7Adapter",
]

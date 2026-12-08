"""Universal Robots e-Series and CB3 arms, over the controller's dashboard, secondary and RTDE interfaces."""

from monorobot.hal.adapters.universal_robots.adapter import (
    UniversalRobotsAdapter,
    UR3Adapter,
    UR3eAdapter,
    UR5Adapter,
    UR5eAdapter,
    UR10Adapter,
    UR10eAdapter,
    UR16eAdapter,
    UR20Adapter,
    UR30Adapter,
)

__all__ = [
    "UR3Adapter", "UR3eAdapter", "UR5Adapter", "UR5eAdapter", "UR10Adapter", "UR10eAdapter", "UR16eAdapter",
    "UR20Adapter", "UR30Adapter", "UniversalRobotsAdapter",
]

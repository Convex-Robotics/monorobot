"""SO-ARM100 and SO-ARM101 followers and leaders, the two-arm SO-101 sets, LeKiwi and XLeRobot, through lerobot.

All drive Feetech STS3215 servos. The URDFs are vendored, Apache-2.0 (see ``urdf/LICENSE``).
"""

from monorobot.hal.adapters.hf_so101.bimanual import SO101BimanualAdapter, SO101BimanualLeaderAdapter
from monorobot.hal.adapters.hf_so101.follower import SO101FollowerAdapter
from monorobot.hal.adapters.hf_so101.leader import SO101LeaderAdapter
from monorobot.hal.adapters.hf_so101.lekiwi import LeKiwiAdapter
from monorobot.hal.adapters.hf_so101.so100 import SO100FollowerAdapter, SO100LeaderAdapter
from monorobot.hal.adapters.hf_so101.xlerobot import XLeRobotAdapter

__all__ = [
    "LeKiwiAdapter", "SO100FollowerAdapter", "SO100LeaderAdapter", "SO101BimanualAdapter",
    "SO101BimanualLeaderAdapter", "SO101FollowerAdapter", "SO101LeaderAdapter", "XLeRobotAdapter",
]

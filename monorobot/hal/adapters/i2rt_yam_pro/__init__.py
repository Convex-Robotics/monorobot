"""I2RT YAM Pro adapters: a powered follower and a teaching-handle leader."""

from monorobot.hal.adapters.i2rt_yam_pro.follower import YAMProFollowerAdapter
from monorobot.hal.adapters.i2rt_yam_pro.leader import YAMProLeaderAdapter

__all__ = ["YAMProFollowerAdapter", "YAMProLeaderAdapter"]

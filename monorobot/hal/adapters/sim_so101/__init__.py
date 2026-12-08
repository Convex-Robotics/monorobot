"""Simulated SO-ARM101 pair: a follower and a leader that need no hardware, no lerobot and no serial port.

They stand in for ``hf_so101_follower`` and ``hf_so101_leader``, so apps made for the real pair run on them.
"""

from monorobot.hal.adapters.sim_so101.follower import SimSO101FollowerAdapter
from monorobot.hal.adapters.sim_so101.leader import SimSO101LeaderAdapter

__all__ = ["SimSO101FollowerAdapter", "SimSO101LeaderAdapter"]

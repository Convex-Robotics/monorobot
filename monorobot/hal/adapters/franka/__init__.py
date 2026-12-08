"""The Franka FR3 and Panda arms, over Ethernet to their Control units: the FR3 through franky-control, the Panda
through panda-python (Linux only)."""

from monorobot.hal.adapters.franka.adapter import FrankaFR3Adapter
from monorobot.hal.adapters.franka.panda import FrankaPandaAdapter

__all__ = ["FrankaFR3Adapter", "FrankaPandaAdapter"]

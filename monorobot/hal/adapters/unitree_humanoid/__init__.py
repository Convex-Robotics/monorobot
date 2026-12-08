"""Unitree G1 EDU (29 and 23 joints) and R1 EDU humanoids, through the engine's copy of the maker's Python SDK."""

from monorobot.hal.adapters.unitree_humanoid.adapter import G1Adapter, G1Adapter23, R1Adapter

__all__ = ["G1Adapter", "G1Adapter23", "R1Adapter"]

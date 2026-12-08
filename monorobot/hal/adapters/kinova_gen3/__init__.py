"""The Kinova Gen3 arm, with 7 or 6 joints, over Ethernet through the engine's copy of the maker's Kortex API."""

from monorobot.hal.adapters.kinova_gen3.adapter import KinovaGen3Adapter, KinovaGen3SixAdapter

__all__ = ["KinovaGen3Adapter", "KinovaGen3SixAdapter"]

"""The Trossen WidowX AI, follower and leader, over Ethernet to the maker's Arm Controller through trossen-arm."""

from monorobot.hal.adapters.trossen_arm.adapter import WidowXAIAdapter, WidowXAILeaderAdapter

__all__ = ["WidowXAIAdapter", "WidowXAILeaderAdapter"]

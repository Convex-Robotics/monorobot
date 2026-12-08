"""Monorobot: universal software platform for robots."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("monorobot")
except PackageNotFoundError:
    __version__ = "0.0.0+unknown"

"""Device base classes: ``Device`` and its read-only ``Sensor`` and write-only ``Actuator`` forms."""

from __future__ import annotations

import importlib.util
from abc import ABC, abstractmethod
from typing import Any


def _module_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None

class DeviceConnectionError(RuntimeError):
    """Raised when a device method is called before the device is connected."""

class Device(ABC):
    """A hardware device attached to the host running the robot.

    ``name`` is its role label (``"wrist_cam"``): the key in ``robot.devices`` and in logs.
    """

    KIND: str = "device"

    def __init__(self, *, name: str) -> None:
        if not name:
            raise ValueError("Peripheral name must be a non-empty string")
        self.name = name

    @abstractmethod
    def connect(self) -> bool:
        """Open the device. Return False and log on failure; do not raise."""

    @abstractmethod
    def disconnect(self) -> None:
        """Close the device. Must be safe to call repeatedly and when never connected."""

    @abstractmethod
    def is_connected(self) -> bool:
        """Return True if the device is currently open."""

    @classmethod
    def discover(cls) -> list[Device]:
        """Return an unconnected instance for every device of this kind on the host. Default: none."""
        return []

    def get_metadata(self) -> dict[str, Any]:
        """Describe this instance: ``kind``, ``name``, ``driver``, ``connected``, plus driver fields."""
        return {
            "kind": self.KIND,
            "name": self.name,
            "driver": type(self).__name__,
            "connected": self.is_connected(),
        }

    def _require_connected(self) -> None:
        if not self.is_connected():
            raise DeviceConnectionError(
                f"Peripheral {self.name!r} ({type(self).__name__}) is not connected. "
                "Call .connect() first."
            )

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(name={self.name!r}, "
            f"connected={self.is_connected()})"
        )

class Sensor(Device):
    """A device that produces data (cameras, microphones). ``get_reading()`` is the read every kind shares."""

    @abstractmethod
    def get_reading(self) -> Any:
        """Return the latest reading; may block briefly (camera settling, audio buffer fill)."""

class Actuator(Device):
    """A device that consumes commands (speakers)."""

    @abstractmethod
    def send_command(self, command: Any) -> None:
        """Execute ``command``. Returns once dispatched, possibly before the physical effect ends."""

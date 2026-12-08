"""``Camera`` base class. Every driver returns frames as RGB ``uint8`` arrays of shape ``(H, W, 3)``."""

from __future__ import annotations

from abc import abstractmethod
from typing import Any

import numpy as np

from monorobot.devices.base import Sensor


class Camera(Sensor):
    """Abstract camera device.

    ``resolution`` is ``(width, height)`` in pixels. It and ``fps`` are requests: the device may pick
    another mode, so read them again after ``connect()``.
    """

    KIND = "camera"

    def __init__(
        self,
        *,
        name: str,
        resolution: tuple[int, int] = (640, 480),
        fps: float = 30.0,
    ) -> None:
        super().__init__(name=name)
        self.resolution = resolution
        self.fps = fps

    @abstractmethod
    def get_frame(self) -> np.ndarray:
        """Return the latest frame as an RGB ``uint8`` ``(H, W, 3)`` array.

        Blocks briefly (typically under ``1 / fps`` s) for the next frame. Raises
        ``DeviceConnectionError`` if the camera is not connected.
        """

    def get_reading(self) -> np.ndarray:
        return self.get_frame()

    def get_metadata(self) -> dict[str, Any]:
        return {
            **super().get_metadata(),
            "resolution": list(self.resolution),
            "fps": self.fps,
        }

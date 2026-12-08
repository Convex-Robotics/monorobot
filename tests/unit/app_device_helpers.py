"""Fake cameras for the App's device tests. Device subprocesses import this module too."""

from __future__ import annotations

import numpy as np

from monorobot.devices.base import DeviceConnectionError
from monorobot.devices.camera.base import Camera


class FailingCamera(Camera):
    def __init__(
        self, *, name: str = "failing_cam", device_index: int = 7,
        resolution: tuple[int, int] = (64, 48), fps: float = 30.0,
    ) -> None:
        super().__init__(name=name, resolution=resolution, fps=fps)
        self.device_index = device_index

    def connect(self) -> bool:
        return False

    def disconnect(self) -> None:
        pass

    def is_connected(self) -> bool:
        return False

    def get_frame(self) -> np.ndarray:
        raise DeviceConnectionError(f"{self.name} is not connected")


class CountingCamera(Camera):
    built = 0
    opened = 0

    def __init__(
        self, *, name: str = "counting_cam", device_index: int = 0,
        resolution: tuple[int, int] = (64, 48), fps: float = 30.0,
    ) -> None:
        super().__init__(name=name, resolution=resolution, fps=fps)
        self.device_index = device_index
        self._connected = False
        type(self).built += 1

    def connect(self) -> bool:
        type(self).opened += 1
        self._connected = True
        return True

    def disconnect(self) -> None:
        self._connected = False

    def is_connected(self) -> bool:
        return self._connected

    def get_frame(self) -> np.ndarray:
        self._require_connected()
        w, h = self.resolution
        return np.zeros((h, w, 3), dtype=np.uint8)

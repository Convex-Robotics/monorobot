"""``CameraClient``: single-frame capture through the HAL's ``capture_image`` command (``robot.camera``)."""

from __future__ import annotations

import base64
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from monorobot.sdk.robot import Robot

class CameraClient:
    """Camera access for a ``Robot``, exposed as ``robot.camera``."""

    def __init__(self, robot: Robot) -> None:
        self._robot = robot

    def capture(self, camera_id: int = 0) -> np.ndarray:
        """Capture one frame as an RGB ``uint8`` array of shape ``(height, width, 3)``.

        ``camera_id`` is the camera index on multi-camera robots; 0 is the primary.

        Raises:
            RuntimeError: The HAL returned an error (for example, no camera on this robot).
            KeyError: The adapter's ``capture_image`` response is missing fields.
        """
        result = self._robot._call("capture_image", camera_id=camera_id)
        img_bytes = base64.b64decode(result["image_b64"])
        h, w = result["height"], result["width"]
        return np.frombuffer(img_bytes, dtype=np.uint8).reshape(h, w, 3)

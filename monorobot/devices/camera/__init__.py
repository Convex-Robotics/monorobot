"""Camera devices: the ``Camera`` base and the OpenCV-backed ``USBCamera``."""

from monorobot.devices.camera.base import Camera
from monorobot.devices.camera.usb import USBCamera

__all__ = ["Camera", "USBCamera"]

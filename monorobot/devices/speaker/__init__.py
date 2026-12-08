"""Speaker devices: the ``Speaker`` base and the sounddevice-backed ``USBSpeaker``."""

from monorobot.devices.speaker.base import Speaker
from monorobot.devices.speaker.usb import USBSpeaker

__all__ = ["Speaker", "USBSpeaker"]

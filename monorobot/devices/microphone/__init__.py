"""Microphone devices: the ``Microphone`` base and the sounddevice-backed ``USBMicrophone``."""

from monorobot.devices.microphone.base import Microphone
from monorobot.devices.microphone.usb import USBMicrophone

__all__ = ["Microphone", "USBMicrophone"]

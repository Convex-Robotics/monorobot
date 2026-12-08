"""The engine's words that name the computer and its serial ports, per OS."""

from __future__ import annotations

import sys


def on_a_mac(platform: str | None = None) -> bool:
    """Whether ``platform`` (this engine's ``sys.platform`` by default) is macOS."""
    return (sys.platform if platform is None else platform) == "darwin"


def this_computer(platform: str | None = None) -> str:
    return "this Mac" if on_a_mac(platform) else "this computer"


# An SO-101's by-id name on Linux. /dev/ttyACM0 is whichever arm was plugged in first, so an example never uses it.
# Quoted: pasted as it stands it is no shell redirection and names no device.
LINUX_PORT = "'/dev/serial/by-id/usb-1a86_USB_Single_Serial_<serial>-if00'"


def port_example(mac: str, platform: str | None = None) -> str:
    """A serial port for an example: ``mac`` (``/dev/tty.usbmodem123``) on macOS, ``LINUX_PORT`` elsewhere."""
    return mac if on_a_mac(platform) else LINUX_PORT


__all__ = ["LINUX_PORT", "on_a_mac", "port_example", "this_computer"]

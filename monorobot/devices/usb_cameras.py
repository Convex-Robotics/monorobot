"""The cameras on USB as the Mac's I/O Registry lists them, whether or not macOS offers their picture. Nothing opens.

macOS's camera service can stop offering every camera while they stay plugged in, and a running program can
keep that empty view after the service recovers. This list tells "unplugged" from "not offered".
"""

from __future__ import annotations

import logging
import plistlib
import subprocess
import sys
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from monorobot import proc
from monorobot.devices.camera import synthetic

log = logging.getLogger(__name__)

IOREG = "/usr/sbin/ioreg"
IOREG_ARGS = ("-a", "-r", "-c", "IOUSBHostDevice", "-l")
TIMEOUT_S = 3.0
VIDEO_CLASS = 14            # bInterfaceClass of a USB Video Class interface
_DEPTH_LIMIT = 64


@dataclass(frozen=True)
class UsbCamera:
    """One USB device with a video interface."""

    name: str
    vid: str | None
    pid: str | None
    location_id: int | None

    @property
    def unique_id(self) -> str | None:
        """AVFoundation's uniqueID for this camera: ``0x<location><vid><pid>``, all hex; None without all three."""
        if self.location_id is None or self.vid is None or self.pid is None:
            return None
        return f"0x{self.location_id:x}{self.vid}{self.pid}"


def _hex4(value: Any) -> str | None:
    return f"{value:04x}" if isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= 0xFFFF else None


def _walk(node: Any, depth: int = 0) -> Iterator[Mapping[str, Any]]:
    if not isinstance(node, Mapping) or depth > _DEPTH_LIMIT:
        return
    yield node
    children = node.get("IORegistryEntryChildren")
    for child in children if isinstance(children, list) else []:
        yield from _walk(child, depth + 1)


def _has_video(device: Mapping[str, Any]) -> bool:
    """Whether one of the device's interfaces (its children, not a hub's devices below it) is a video one."""
    children = device.get("IORegistryEntryChildren")
    return any(
        isinstance(child, Mapping) and child.get("bInterfaceClass") == VIDEO_CLASS
        for child in (children if isinstance(children, list) else [])
    )


def parse_ioreg(data: bytes) -> list[UsbCamera]:
    """The USB cameras in ``ioreg -a -r -c IOUSBHostDevice -l``'s answer, in its order."""
    try:
        roots = plistlib.loads(data)
    except Exception:  # noqa: BLE001 - plistlib raises several kinds on bad input
        log.warning("ioreg's answer is not a property list")
        return []
    found: list[UsbCamera] = []
    for root in roots if isinstance(roots, list) else [roots]:
        for node in _walk(root):
            if node.get("IOObjectClass") != "IOUSBHostDevice" or not _has_video(node):
                continue
            name = node.get("USB Product Name") or node.get("kUSBProductString") or ""
            location = node.get("locationID")
            found.append(UsbCamera(
                name=name.strip() if isinstance(name, str) else "",
                vid=_hex4(node.get("idVendor")), pid=_hex4(node.get("idProduct")),
                location_id=location if isinstance(location, int) and not isinstance(location, bool) else None,
            ))
    return found


def usb_cameras() -> list[UsbCamera] | None:
    """The cameras on USB now; None off macOS, under the test switches, or when ``ioreg`` cannot answer."""
    if sys.platform != "darwin" or synthetic.only_synthetic():
        return None
    try:
        out = proc.run([IOREG, *IOREG_ARGS], env=proc.child_env(), timeout=TIMEOUT_S)
    except (OSError, subprocess.SubprocessError) as exc:
        log.warning("could not ask ioreg for the USB devices: %s", exc)
        return None
    if out.returncode != 0:
        log.warning("ioreg could not list the USB devices (exit code %d)", out.returncode)
        return None
    return parse_ioreg(out.stdout.encode("utf-8"))


__all__ = ["IOREG", "IOREG_ARGS", "VIDEO_CLASS", "UsbCamera", "parse_ioreg", "usb_cameras"]

"""A Linux machine's cameras as sysfs describes them, made in a test's folder from ``fixtures/v4l/``.

All links are relative, as in the real ``/sys``. A device's ``uvc`` in a layout becomes its raw ``descriptors``
file, laid out as a UVC device's are, with format GUIDs whose first four bytes are the fourcc.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "v4l"
CONTROLLER = "devices/pci0000:00/0000:00:14.0"
GUID_TAIL = bytes.fromhex("000010008000 00aa00389b71".replace(" ", ""))   # every UVC format GUID ends so


def _interface(number: int, alternate: int, subclass: int, endpoints: int = 0, cls: int = 0x0E) -> bytes:
    return bytes([9, 0x04, number, alternate, endpoints, cls, subclass, 0, 0])


def _format(index: int, fourcc: str) -> bytes:
    if fourcc == "MJPG":
        return bytes([11, 0x24, 0x06, index, 1, 0, 1, 0, 0, 0, 0])
    guid = fourcc.encode("latin-1").ljust(4)[:4] + GUID_TAIL
    return bytes([27, 0x24, 0x04, index, 1]) + guid + bytes([16, 1, 0, 0, 0, 0])


def uvc_descriptors(vid: str, pid: str, functions: list[dict[str, Any]], extra_interfaces: int = 0) -> bytes:
    """A UVC device's raw descriptors: ``functions`` are ``{"control": <interface>, "streams": [{"interface": n,
    "formats": [fourcc, ...]}, ...]}``, each stream's output terminal in that order; ``extra_interfaces`` HID
    interfaces follow (the D435i's motion module)."""
    body = b""
    count = 0
    for function in functions:
        control = int(function["control"])
        streams = function["streams"]
        count += 1 + len(streams)
        body += bytes([8, 0x0B, control, 1 + len(streams), 0x0E, 0x03, 0, 0])            # the function's IAD
        body += _interface(control, 0, 0x01, endpoints=1)
        units = b""
        for k, stream in enumerate(streams):
            it, ot = 1 + 2 * k, 2 + 2 * k
            units += bytes([8, 0x24, 0x02, it, 0x01, 0x02, 0, 0])                         # a camera input terminal
            units += bytes([9, 0x24, 0x03, ot, 0x01, 0x01, 0, it, 0])                     # a streaming output terminal
        header_length = 12 + len(streams)
        total = header_length + len(units)
        body += bytes([header_length, 0x24, 0x01, 0x10, 0x01, total & 0xFF, total >> 8, 0, 0x6C, 0xDC, 0x02,
                       len(streams)]) + bytes(int(stream["interface"]) for stream in streams)
        body += units
        body += bytes([7, 0x05, 0x81 + control, 0x03, 16, 0, 8])                          # its interrupt endpoint
        for stream in sorted(streams, key=lambda one: int(one["interface"])):
            number = int(stream["interface"])
            ot = 2 + 2 * streams.index(stream)
            formats = b"".join(_format(i + 1, fourcc) for i, fourcc in enumerate(stream["formats"]))
            header = bytes([13 + len(stream["formats"]), 0x24, 0x01, len(stream["formats"]), 0, 0, 0x82, 0, ot,
                            0, 0, 0, 1]) + bytes(len(stream["formats"]))
            body += _interface(number, 0, 0x02) + header + formats
            body += _interface(number, 1, 0x02, endpoints=1) + bytes([7, 0x05, 0x82 + number, 0x05, 0, 4, 1])
    for extra in range(extra_interfaces):                                                 # HID, with its HID descriptor
        body += _interface(count + extra, 0, 0x00, endpoints=1, cls=0x03) + bytes([9, 0x21, 0x11, 1, 0, 1, 0x22, 32, 0])
    config = bytes([9, 0x02, (9 + len(body)) & 0xFF, (9 + len(body)) >> 8, count + extra_interfaces, 1, 0, 0x80, 0xFA])
    device = bytes([18, 0x01, 0x10, 0x03, 0xEF, 0x02, 0x01, 9]) + int(vid, 16).to_bytes(2, "little") \
        + int(pid, 16).to_bytes(2, "little") + bytes([0x10, 0x50, 1, 2, 3, 1])
    return device + config + body


def layout(name: str = "d435i-and-webcam") -> dict[str, Any]:
    return json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))


class Sysfs:
    """A stand-in ``/sys`` for the cameras of one layout, in ``root``."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.layout: dict[str, Any] = {"usb": {}, "video": {}, "formats": {}}

    def build(self, layout: dict[str, Any]) -> Sysfs:
        self.layout = json.loads(json.dumps(layout))
        shutil.rmtree(self.root, ignore_errors=True)
        classes = self.root / "class" / "video4linux"
        classes.mkdir(parents=True)
        for port, usb in self.layout["usb"].items():
            device = self._port(port)
            device.mkdir(parents=True)
            for key, value in usb.items():
                if key == "uvc":
                    (device / "descriptors").write_bytes(uvc_descriptors(
                        usb["idVendor"], usb["idProduct"], value["functions"], value.get("extra_interfaces", 0)))
                elif key != "interfaces":
                    (device / key).write_text(f"{value}\n")
            for interface, attrs in usb["interfaces"].items():
                (device / interface).mkdir()
                for key, value in attrs.items():
                    (device / interface / key).write_text(f"{value}\n")
        for node, attrs in self.layout["video"].items():
            interface = attrs["interface"]
            folder = self._port(interface.split(":", 1)[0]) / interface / "video4linux" / node
            folder.mkdir(parents=True)
            (folder / "name").write_text(f"{attrs['name']}\n")
            (folder / "index").write_text(f"{attrs['index']}\n")
            (folder / "device").symlink_to(os.path.join("..", ".."))
            (classes / node).symlink_to(os.path.relpath(folder, classes))
        return self

    def replug(self, port: str, new_port: str, renumber: dict[str, str]) -> Sysfs:
        """``port``'s device plugged into ``new_port``; its nodes, and the others, renamed by ``renumber``."""
        changed = json.loads(json.dumps(self.layout))
        usb = changed["usb"].pop(port)
        usb["interfaces"] = {iface.replace(port, new_port, 1): attrs for iface, attrs in usb["interfaces"].items()}
        changed["usb"][new_port] = usb
        video: dict[str, Any] = {}
        for node, attrs in changed["video"].items():
            if attrs["interface"].startswith(f"{port}:"):
                attrs["interface"] = attrs["interface"].replace(port, new_port, 1)
            video[renumber.get(node, node)] = attrs
        changed["video"] = video
        changed["formats"] = {renumber.get(node, node): fourcc for node, fourcc in changed["formats"].items()}
        return self.build(changed)

    def unplug(self, port: str) -> Sysfs:
        changed = json.loads(json.dumps(self.layout))
        changed["usb"].pop(port)
        changed["video"] = {n: a for n, a in changed["video"].items() if not a["interface"].startswith(f"{port}:")}
        return self.build(changed)

    def slot(self, interface: str, index: str = "0") -> int:
        """The ``/dev/videoN`` number of ``interface``'s node with that ``index``."""
        return next(int(node.removeprefix("video")) for node, attrs in self.layout["video"].items()
                    if attrs["interface"] == interface and attrs["index"] == index)

    def fourcc(self, slot: int) -> str | None:
        return self.layout["formats"].get(f"video{slot}")

    def _port(self, port: str) -> Path:
        return self.root / CONTROLLER / f"usb{port.split('-', 1)[0]}" / port

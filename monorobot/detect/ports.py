"""The serial ports on this computer, as ``GET /v0/ports`` lists them: one per USB board.

A port is opened only when a robot type finds its board on its own; listing opens nothing."""

from __future__ import annotations

import errno
import fcntl
import logging
import os
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from typing import Any

from monorobot import switches
from monorobot.detect.access import DENIED, OK, port_access
from monorobot.detect.holders import port_holders
from monorobot.detect.types import match_usb

log = logging.getLogger("monorobot.detect")

# The device kept when one board shows under two names (CH343 with WCH's driver).
PREFERRED_PREFIX = "cu.usbmodem"

_BUSY_ERRNOS = frozenset({errno.EBUSY, errno.EAGAIN, errno.EWOULDBLOCK})

Comports = Callable[[], Iterable[Any]]
BusyCheck = Callable[[str], bool]
AccessCheck = Callable[[str], str]


@dataclass(frozen=True)
class Port:
    """One ``GET /v0/ports`` entry. ``vid`` and ``pid`` are 4 hex digits, or None off USB.

    ``known`` is ``{"family", "auto"}`` when a robot type uses the USB ids, else None.
    """

    device: str
    vid: str | None = None
    pid: str | None = None
    serial_number: str | None = None
    location: str | None = None
    description: str = ""
    manufacturer: str = ""
    product: str = ""
    known: dict[str, Any] | None = None
    busy: bool = False
    access: str = OK
    robot_id: str | None = None

    @property
    def usb_id(self) -> str | None:
        return f"{self.vid}:{self.pid}" if self.vid and self.pid else None

    @property
    def auto(self) -> bool:
        return bool(self.known and self.known.get("auto"))

    @property
    def board(self) -> str:
        return board_key(self.serial_number, self.location, self.device)

    def usb(self) -> dict[str, Any]:
        return {"serial_number": self.serial_number, "vid": self.vid, "pid": self.pid, "location": self.location}

    def to_dict(self) -> dict[str, Any]:
        return {
            "device": self.device, "vid": self.vid, "pid": self.pid, "serial_number": self.serial_number,
            "location": self.location, "description": self.description, "manufacturer": self.manufacturer,
            "product": self.product, "known": dict(self.known) if self.known is not None else None,
            "busy": self.busy, "access": self.access, "robot_id": self.robot_id,
        }


def board_key(serial_number: str | None, location: str | None, device: str) -> str:
    if serial_number:
        return f"serial:{serial_number}"
    if location:
        return f"location:{location}"
    return f"device:{device}"


def _text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _hex4(value: Any) -> str | None:
    if value is None or value == "":
        return None
    if isinstance(value, int) and not isinstance(value, bool):
        return f"{value:04x}"
    text = str(value).strip().lower()
    text = text[2:] if text.startswith("0x") else text
    return text or None


def port_of(info: Any) -> Port:
    vid, pid = _hex4(getattr(info, "vid", None)), _hex4(getattr(info, "pid", None))
    found = match_usb(vid, pid)
    return Port(
        device=str(getattr(info, "device")),
        vid=vid,
        pid=pid,
        serial_number=_text(getattr(info, "serial_number", None)),
        location=_text(getattr(info, "location", None)),
        description=_text(getattr(info, "description", None)) or "",
        manufacturer=_text(getattr(info, "manufacturer", None)) or "",
        product=_text(getattr(info, "product", None)) or "",
        known={"family": found[0], "auto": found[1]} if found is not None else None,
    )


def _preferred(ports: list[Port]) -> Port:
    for port in ports:
        if os.path.basename(port.device).startswith(PREFERRED_PREFIX):
            return port
    return ports[0]


def read_ports(comports: Comports) -> list[Port]:
    """Every port ``comports()`` lists, one per board, sorted by device. Ignores the sim-only interlock."""
    # On Linux pyserial also lists the motherboard's own UARTs (/dev/ttyS0); no robot is on one.
    usb_only = sys.platform == "linux"
    groups: dict[tuple[str, str], list[Port]] = {}
    alone: list[Port] = []
    seen_devices: set[str] = set()
    for info in comports():
        try:
            port = port_of(info)
        except (AttributeError, TypeError, ValueError) as exc:
            log.debug("skipping a serial port pyserial couldn't describe: %s", exc)
            continue
        if port.device in seen_devices or (usb_only and port.usb_id is None):
            continue
        seen_devices.add(port.device)
        if port.serial_number or port.location:
            groups.setdefault((port.serial_number or "", port.location or ""), []).append(port)
        else:
            alone.append(port)
    ports = [_preferred(group) for group in groups.values()] + alone
    return sorted(ports, key=lambda p: p.device)


def port_busy(device: str) -> bool:
    """Whether another program holds ``device``: ``TIOCEXCL`` or a held ``flock``. A port that is gone is not busy."""
    if switches.sim_only():
        return False
    # Serial terminals and lerobot before 0.7 hold a port with no lock (lerobot 0.7 takes TIOCEXCL and a flock).
    if port_holders(device):
        return True
    try:
        fd = os.open(device, os.O_RDWR | os.O_NONBLOCK | os.O_NOCTTY)
    except OSError as exc:
        return exc.errno in _BUSY_ERRNOS
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        return exc.errno in _BUSY_ERRNOS
    finally:
        os.close(fd)
    return False


def list_ports(
    comports: Comports,
    busy_check: BusyCheck = port_busy,
    known_runs: Iterable[str] = (),
    *,
    robot_for: Callable[[Port], str | None] | None = None,
    access_check: AccessCheck = port_access,
    young: Callable[[Port], bool] | None = None,
) -> list[Port]:
    """Every port with ``busy``, ``access`` and ``robot_id``. Empty under the sim-only interlock.

    ``known_runs`` are the devices serve's own runs and jobs use: busy, with no I/O.
    """
    if switches.sim_only():
        return []
    in_runs = set(known_runs)
    out: list[Port] = []
    for port in read_ports(comports):
        robot_id = robot_for(port) if robot_for is not None else None
        refused = access_check(port.device) == DENIED
        if port.device in in_runs:
            busy = True
        # Opening a port raises DTR (on Linux inside open() itself), which can reset a controller on the board.
        elif port.auto and not refused:
            busy = busy_check(port.device)
        else:
            busy = False
        # Not ready yet, never denied: udev's rule and ACL may not have landed.
        access = DENIED if refused and not (young is not None and young(port)) else OK
        out.append(replace(port, busy=busy, access=access, robot_id=robot_id))
    return out


__all__ = [
    "PREFERRED_PREFIX",
    "AccessCheck",
    "BusyCheck",
    "Comports",
    "Port",
    "board_key",
    "list_ports",
    "port_busy",
    "port_of",
    "read_ports",
]

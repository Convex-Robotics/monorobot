"""Whether this account may open a serial port, and the one fix for this computer when it may not. Opens no device."""

from __future__ import annotations

import errno
import os
import shlex
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

OK = "ok"
DENIED = "denied"
ACCESS_VALUES = (OK, DENIED)

# pyserial lists a new ttyACM before udev applies its rule or ACL: a refusal this soon after plug-in is not a denial.
NOT_READY_MS = 1000

DENIED_ERRNOS = frozenset({errno.EACCES, errno.EPERM})

RULE_NAME = "70-robot-app-store.rules"
RULE_DIRS = ("/etc/udev/rules.d", "/usr/lib/udev/rules.d", "/lib/udev/rules.d")
RULE_USB_IDS = (
    ("1a86", "55d3"),     # CH343: the SO-101's board
    ("1a86", "7523"),     # CH340: a generic chip some SO-101 boards use
    ("0403", "6015"),     # FT231X: the AL5D's SSC-32U
    ("0403", "6001"),     # FT232R: the Create 2's cable
)
RULE_LINES = tuple(
    f'SUBSYSTEM=="tty", ATTRS{{idVendor}}=="{vid}", ATTRS{{idProduct}}=="{pid}", '
    'TAG+="uaccess", GROUP="dialout", MODE="0660", ENV{ID_MM_DEVICE_IGNORE}="1"'
    for vid, pid in RULE_USB_IDS
)
RULE_HEADER = "# Robot App Store (Convex Robotics): USB access to the robots' serial boards."

FIX_RULE = "rule"
FIX_DIALOUT = "dialout"
FIX_REPLUG = "replug"


def port_access(device: str) -> str:
    try:
        if os.access(device, os.R_OK | os.W_OK):
            return OK
        os.stat(device)
    except OSError:
        return OK                       # gone, not refused
    return DENIED


def denied_errno(exc: BaseException | None) -> bool:
    seen: set[int] = set()
    current = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, PermissionError) or getattr(current, "errno", None) in DENIED_ERRNOS:
            return True
        # lerobot 0.7's serial port (rustypot) raises an OSError with no errno, only EACCES's message.
        if isinstance(current, OSError) and current.errno is None and "permission denied" in str(current).lower():
            return True
        current = current.__cause__ or current.__context__
    return False


def is_young(first_seen_ms: int | None, now_ms: int) -> bool:
    return first_seen_ms is not None and now_ms - first_seen_ms < NOT_READY_MS


def rule_installed(rule_dirs: Iterable[str] = RULE_DIRS) -> bool:
    return any(os.path.isfile(os.path.join(folder, RULE_NAME)) for folder in rule_dirs)


# Serial devices belong to dialout on Debian, Ubuntu and Fedora, and to uucp on Arch.
# The copied command runs as root, so it names no other group.
SERIAL_GROUPS = ("dialout", "uucp")


def port_group(device: str | None) -> str:
    try:
        import grp

        owner = grp.getgrgid(os.stat(str(device)).st_gid).gr_name
    except (OSError, KeyError, TypeError, ImportError):
        return "dialout"
    return owner if owner in SERIAL_GROUPS else "dialout"


def dialout_command(device: str | None = None) -> str:
    return f"sudo usermod -aG {port_group(device)} $USER"


def rule_command(rules_dir: str = RULE_DIRS[0]) -> str:
    path = os.path.join(rules_dir, RULE_NAME)
    lines = " ".join(shlex.quote(line) for line in (RULE_HEADER, *RULE_LINES))
    return (
        f"printf '%s\\n' {lines} | sudo tee {shlex.quote(path)} >/dev/null"
        " && sudo udevadm control --reload-rules"
    )


@dataclass(frozen=True)
class AccessFix:
    fix: str
    command: str | None

    def info(self) -> dict[str, Any]:
        return {"fix": self.fix, "command": self.command}


def access_fix(
    device: str | None = None, *, platform: str | None = None, rule_dirs: Iterable[str] = RULE_DIRS,
) -> AccessFix:
    """Linux: the udev rule when it is missing, else the group, since ``uaccess`` only covers the seat's session
    (not SSH). macOS: replug."""
    platform = sys.platform if platform is None else platform
    if not platform.startswith("linux"):
        return AccessFix(FIX_REPLUG, None)
    if not rule_installed(rule_dirs):
        return AccessFix(FIX_RULE, rule_command())
    return AccessFix(FIX_DIALOUT, dialout_command(device))


def denied_message(robot_name: str | None = None) -> str:
    if robot_name:
        return f"Your account isn't allowed to use {robot_name}'s USB port."
    return "Your account isn't allowed to use this USB port."


def fix_words(fix: AccessFix) -> str:
    if fix.fix == FIX_RULE:
        return f"Set up USB access with this command, then plug the robot in again: {fix.command}"
    if fix.fix == FIX_DIALOUT:
        return f"Give your account USB access with this command, then log out and back in: {fix.command}"
    return "Unplug it and plug it in again."


def serial_access_fix(device: str | None, platform: str | None = None) -> str | None:
    platform = sys.platform if platform is None else platform
    if not platform.startswith("linux"):
        return None
    return f"{dialout_command(device)}  (then log out and back in)"


__all__ = [
    "ACCESS_VALUES",
    "DENIED",
    "DENIED_ERRNOS",
    "FIX_DIALOUT",
    "FIX_REPLUG",
    "FIX_RULE",
    "NOT_READY_MS",
    "OK",
    "RULE_DIRS",
    "RULE_HEADER",
    "RULE_LINES",
    "RULE_NAME",
    "RULE_USB_IDS",
    "SERIAL_GROUPS",
    "AccessFix",
    "access_fix",
    "denied_errno",
    "denied_message",
    "dialout_command",
    "fix_words",
    "is_young",
    "port_access",
    "port_group",
    "rule_command",
    "rule_installed",
    "serial_access_fix",
]

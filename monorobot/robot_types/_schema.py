"""The shape of one robot type row, and the words its fields may hold. Standard library only at import."""

from __future__ import annotations

import functools
import platform
from dataclasses import dataclass

# A stopped robot keeps torque on, goes limp, lies down with motors soft, or stops where it is.
STOP_EFFECTS = ("holds", "released", "settles", "stops")
# Lower moves an arm that holds to its rest pose, then turns its motors off or leaves its own controller holding it.
LOWER_KINDS = ("release", "hold")
# On an OS a type is found on its own, added by hand, or does not work.
OS_SUPPORT = ("auto", "by_hand", "no")
_SUPPORT_COLUMNS = {"Darwin": "macos", "Linux": "linux"}
_SYSTEM_NAMES = {"Darwin": "macOS", "Linux": "Linux"}
# ``head`` is a head on a body that turns, driven by a ``hal.base.HeadRobot``.
KINDS = ("arm", "base", "dog", "humanoid", "head")
CONNECTS = ("usb", "sim", "can", "network")
ADD_WAYS = ("usb", "sim", "address")
DEFAULT_DEVICE_KWARGS = {"usb": ("port",), "can": ("channel",)}
PREVIEW_LINE = "Preview: not yet run on a real robot"
SIMULATED_LINE = "Simulated: it does not run the robot's own software"

# ``platform.machine()``'s other names for the same machines: Windows says AMD64, Linux says aarch64.
_MACHINE_NAMES = {"amd64": "x86_64", "x64": "x86_64", "aarch64": "arm64"}


@functools.cache
def environment_python() -> tuple[int, int] | None:
    """(major, minor) of the Python app environments are made with, or None when unknown.

    The import is late so this module stays standard library only at import."""
    from monorobot.packaging.envs import env_python

    version = env_python().version
    if not version:
        return None
    parts = version.split(".")
    try:
        return int(parts[0]), int(parts[1])
    except (IndexError, ValueError):
        return None


def platform_key(system: str | None = None, machine: str | None = None) -> tuple[str, str]:
    """``(platform.system(), machine)``, with one name per machine (``x86_64``, ``arm64``)."""
    system = platform.system() if system is None else system
    machine = platform.machine() if machine is None else machine
    machine = machine.lower()
    return system, _MACHINE_NAMES.get(machine, machine)


@dataclass(frozen=True)
class RobotType:
    """One table row. ``auto_usb_ids`` and ``size_hints`` stay out of the wire row."""

    slug: str
    name: str
    model: str
    maker: str | None
    kind: str
    role: str | None
    family: str
    extra: str
    macos: str
    linux: str
    connect: str
    add_by_hand: tuple[str, ...]
    simulated: bool
    stands_in_for: str | None
    stop_effect: str
    capabilities: tuple[str, ...]
    # Telemetry joint names, in the adapter's order.
    joints: tuple[str, ...]
    usb_ids: tuple[str, ...]
    default_net_port: int | None
    auto_usb_ids: tuple[str, ...] = ()
    # (platform_key(), bytes)
    size_hints: tuple[tuple[tuple[str, str], int], ...] = ()
    # The adapter's host argument, or host and TCP port arguments, for a robot added by its address.
    # None: a robot of this type added by address cannot run apps.
    address_kwargs: tuple[str] | tuple[str, str] | None = None
    # Arguments that reach a robot another way than its address (the Unitree drivers' ``interface`` wins over the
    # host). A run by address sets each to None, so robot.yaml cannot send it to another robot.
    address_clears: tuple[str, ...] = ()
    preview: bool = False
    tested_against: str | None = None
    # Where the joint limits come from: a URL or file, its version or commit, and the date it was read.
    limits_source: str | None = None
    # As ``platform_key`` names them, on every OS whose column is not ``no``. Empty: every machine.
    machines: tuple[str, ...] = ()
    # Keyed by system name; on that OS it replaces ``machines``.
    machines_by_os: tuple[tuple[str, tuple[str, ...]], ...] = ()
    # It works only when the app environment's Python is below this (major, minor).
    python_below: tuple[int, int] | None = None
    # Adapter arguments that each name one device, checked by the CLI before a run.
    device_kwargs: tuple[str, ...] = ()
    lower: str | None = None

    def __post_init__(self) -> None:
        if not self.device_kwargs and self.connect in DEFAULT_DEVICE_KWARGS:
            object.__setattr__(self, "device_kwargs", DEFAULT_DEVICE_KWARGS[self.connect])

    def support(self, system: str | None = None, machine: str | None = None,
                python: tuple[int, int] | None = None) -> str:
        """Its OS column for ``system``, or ``no`` when the OS, machine or ``python`` is not allowed.

        With no ``system``, this computer's OS and machine; with only ``system``, any machine; with no ``python``,
        any Python."""
        if system is None:
            system, machine = platform_key(None, machine)
        column = _SUPPORT_COLUMNS.get(system)
        if column is None:
            return "no"
        allowed = dict(self.machines_by_os).get(system, self.machines)
        if machine is not None and allowed and platform_key(system, machine)[1] not in allowed:
            return "no"
        if python is not None and self.python_below is not None and tuple(python[:2]) >= self.python_below:
            return "no"
        return getattr(self, column)

    def works_on(self, system: str | None = None, machine: str | None = None,
                 python: tuple[int, int] | None = None) -> bool:
        """``support(...) != "no"``; with no ``python``, the app environment's Python, and any when unknown."""
        if python is None and self.python_below is not None:
            python = environment_python()
        return self.support(system, machine, python) != "no"

    def size_hint(self, system: str | None = None, machine: str | None = None) -> int | None:
        return dict(self.size_hints).get(platform_key(system, machine))

    def runs_on(self) -> tuple[str, ...]:
        """Where the app can run the type, as a front end shows it: ``macOS``, or ``Linux x86_64`` when only some
        machines work. Ignores ``python_below``."""
        by_os = dict(self.machines_by_os)
        found: list[str] = []
        for system, column in _SUPPORT_COLUMNS.items():
            if getattr(self, column) == "no":
                continue
            machines = by_os.get(system, self.machines)
            name = _SYSTEM_NAMES[system]
            found.extend([f"{name} {machine}" for machine in machines] if machines else [name])
        return tuple(found)

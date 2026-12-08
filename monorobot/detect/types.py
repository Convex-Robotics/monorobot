"""The robot types this engine knows, by slug. Nothing here imports a robot SDK or an adapter module."""

from __future__ import annotations

# Tests patch monorobot.detect.types.platform.system, so the name stays here.
import platform  # noqa: F401
from typing import Any

from monorobot.robot_types import robot_types
from monorobot.robot_types._schema import (
    OS_SUPPORT,
    STOP_EFFECTS,
    RobotType,
    platform_key,
)

ROBOT_TYPES: dict[str, RobotType] = robot_types()


def _usb_index() -> dict[str, tuple[str, bool]]:
    index: dict[str, tuple[str, bool]] = {}
    for rt in ROBOT_TYPES.values():
        for usb_id in rt.usb_ids:
            found = (rt.family, usb_id in rt.auto_usb_ids)
            if index.setdefault(usb_id, found) != found:
                raise RuntimeError(f"USB id {usb_id} points to two families or two probe rules")
    return index


_USB_INDEX = _usb_index()


def robot_type(slug: str) -> RobotType | None:
    return ROBOT_TYPES.get(slug)


def needs_port(slug: str) -> bool:
    """Whether ``slug`` drives a serial port its settings must name.

    No adapter guesses its port: the first USB serial port may be another device, and opening it raises its DTR line.
    """
    rt = ROBOT_TYPES.get(slug)
    return rt is not None and rt.connect == "usb"


def device_kwargs(slug: str) -> tuple[str, ...]:
    """The adapter arguments of ``slug`` that each name one device, such as ``port`` or ``channel``; else empty."""
    rt = ROBOT_TYPES.get(slug)
    return rt.device_kwargs if rt is not None else ()


def all_types() -> list[RobotType]:
    return list(ROBOT_TYPES.values())


def driver_size_hint(family: str, system: str | None = None, machine: str | None = None) -> int | None:
    for rt in ROBOT_TYPES.values():
        if rt.family == family and (hint := rt.size_hint(system, machine)) is not None:
            return hint
    return None


def family_extra(family: str) -> str:
    return next((rt.extra for rt in ROBOT_TYPES.values() if rt.family == family), "")


def driver_families() -> list[str]:
    return list(dict.fromkeys(rt.family for rt in ROBOT_TYPES.values() if rt.extra))


def family_model(family: str) -> str:
    return next((rt.model for rt in ROBOT_TYPES.values() if rt.family == family), family)


def stands_in_for(slug: str) -> str | None:
    rt = ROBOT_TYPES.get(slug)
    return rt.stands_in_for if rt is not None else None


def effective_type(slug: str) -> str:
    """The type apps are matched against: a simulated type's real type, else ``slug``."""
    return stands_in_for(slug) or slug


def _hex4(value: int | str) -> str:
    if isinstance(value, int):
        return f"{value:04x}"
    text = value.strip().lower()
    return text[2:] if text.startswith("0x") else text


def match_usb(vid: int | str | None, pid: int | str | None) -> tuple[str, bool] | None:
    """``(family, auto)`` for a USB port's ids, or None; ``auto`` means probe without asking."""
    if vid is None or pid is None:
        return None
    return _USB_INDEX.get(f"{_hex4(vid)}:{_hex4(pid)}")


def default_name(slug: str) -> str:
    rt = ROBOT_TYPES.get(slug)
    return rt.name if rt is not None else "Robot"


def to_dict(rt: RobotType, *, system: str | None = None) -> dict[str, Any]:
    return {
        "slug": rt.slug,
        "name": rt.name,
        "model": rt.model,
        "maker": rt.maker,
        "kind": rt.kind,
        "role": rt.role,
        "family": rt.family,
        "extra": rt.extra,
        "macos": rt.macos,
        "linux": rt.linux,
        "works_on_this_os": rt.works_on(system),
        "connect": rt.connect,
        "add_by_hand": list(rt.add_by_hand),
        "simulated": rt.simulated,
        "stands_in_for": rt.stands_in_for,
        "stop_effect": rt.stop_effect,
        "capabilities": list(rt.capabilities),
        "joints": list(rt.joints),
        "usb_ids": list(rt.usb_ids),
        "default_net_port": rt.default_net_port,
        "machines": list(rt.machines),
        "runs_on": list(rt.runs_on()),
        "preview": rt.preview,
        "device_kwargs": list(rt.device_kwargs),
        "lower": rt.lower,
    }


__all__ = [
    "OS_SUPPORT",
    "ROBOT_TYPES",
    "STOP_EFFECTS",
    "RobotType",
    "all_types",
    "default_name",
    "device_kwargs",
    "driver_families",
    "driver_size_hint",
    "effective_type",
    "family_extra",
    "family_model",
    "match_usb",
    "needs_port",
    "platform_key",
    "robot_type",
    "stands_in_for",
    "to_dict",
]

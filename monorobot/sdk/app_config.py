"""Typed schema and loader for an app's ``robot.yaml``.

A robot's ``port`` is its ``/dev/tty.usbmodem...`` name on macOS and its ``/dev/serial/by-id/`` name on Linux.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from monorobot.devices.registry import device_kind
from monorobot.packaging.manifest import (
    check_also_uses,
    check_device_description,
    check_peer_name,
    check_robot_type,
)


@dataclass
class RobotConfig:
    """The ``robot:`` section of a ``robot.yaml``."""

    type: str                                   # registered adapter slug (hf_so101_follower, ...)
    isolate: bool = True                        # run the adapter in its own subprocess
    kwargs: dict[str, Any] = field(default_factory=dict)

@dataclass
class PeerRobotConfig:
    """One entry in the ``also_uses:`` list: a second robot the app drives, such as a teleop leader."""

    name: str                                   # what the app calls it (leader, ...)
    type: str                                   # registered adapter slug
    required: bool = True                       # False: the app runs without it
    isolate: bool = True
    kwargs: dict[str, Any] = field(default_factory=dict)

def _bool(value: Any, ctx: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"robot.yaml {ctx} must be true or false (got {value!r})")
    return value

def _parse_also_uses(raw: Any, *, main_type: str) -> list[PeerRobotConfig]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError("robot.yaml 'also_uses' must be a list")
    peers: list[PeerRobotConfig] = []
    for i, entry in enumerate(raw):
        ctx = f"also_uses[{i}]"
        if not isinstance(entry, dict):
            raise ValueError(f"robot.yaml {ctx} must be a mapping")
        for k in ("name", "type"):
            if k not in entry:
                raise ValueError(f"robot.yaml {ctx} missing required field {k!r}")
        kwargs = entry.get("kwargs") or {}
        if not isinstance(kwargs, dict):
            raise ValueError(f"robot.yaml {ctx}.kwargs must be a mapping")
        # ManifestError is a ValueError, so callers see one kind of error.
        peers.append(PeerRobotConfig(
            name=check_peer_name(entry["name"], f"robot.yaml {ctx}.name"),
            type=check_robot_type(entry["type"], f"robot.yaml {ctx}.type"),
            required=_bool(entry.get("required", True), f"{ctx}.required"),
            isolate=_bool(entry.get("isolate", True), f"{ctx}.isolate"),
            kwargs=dict(kwargs),
        ))
    check_also_uses([(p.name, p.type) for p in peers], main_type=main_type, ctx="robot.yaml also_uses")
    return peers

@dataclass
class DeviceConfig:
    """One entry in the ``devices:`` list."""

    name: str                                   # role name (wrist_cam, room_mic, ...)
    type: str                                   # camera, microphone, speaker, a registry slug or a class path
    kwargs: dict[str, Any] = field(default_factory=dict)
    required: bool = True                       # False: the app runs without it
    description: str = ""                       # one short line: where a camera is, what it looks at

def device_description(value: Any, ctx: str) -> str:
    """A device's ``description``: one line of at most 120 characters, trimmed; ``""`` when absent.

    It is only shown, so it never fails a run: anything else (a number, a longer line, or YAML 1.1's
    bare ``on``, which loads as true) reads as none.
    """
    try:
        return check_device_description(value, f"robot.yaml {ctx}")
    except ValueError:
        return ""

def _device_type(value: Any, ctx: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"robot.yaml {ctx} must be a device type (got {value!r})")
    if device_kind(value) is None and "." not in value.strip("."):
        raise ValueError(
            f"robot.yaml {ctx} {value!r} is not a device type: use camera, microphone, speaker, "
            "a registry slug (usb_camera, ...) or a class path (my_pkg.devices.MyCamera)"
        )
    return value

@dataclass
class AppConfig:
    """An app's parsed ``robot.yaml``."""

    robot: RobotConfig
    devices: list[DeviceConfig] = field(default_factory=list)
    rate_hz: float | None = None                # overrides App.default_rate_hz
    also_uses: list[PeerRobotConfig] = field(default_factory=list)

    @classmethod
    def load(cls, path: str | Path) -> AppConfig:
        """Parse ``robot.yaml`` from disk."""
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(
                f"robot config not found: {path.resolve()}"
            )
        with path.open("r") as f:
            data = yaml.safe_load(f) or {}
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AppConfig:
        """Build from an already-parsed mapping; raises ``ValueError`` on schema errors."""
        if not isinstance(data, dict):
            raise ValueError("robot.yaml top-level must be a mapping")

        if "robot" not in data:
            raise ValueError("robot.yaml is missing required section 'robot:'")
        robot_dict = data["robot"]
        if not isinstance(robot_dict, dict) or "type" not in robot_dict:
            raise ValueError("robot.yaml 'robot' section needs a 'type' field")

        robot = RobotConfig(
            type=str(robot_dict["type"]),
            isolate=bool(robot_dict.get("isolate", True)),
            kwargs=dict(robot_dict.get("kwargs") or {}),
        )

        devices_raw = data.get("devices") or []
        if not isinstance(devices_raw, list):
            raise ValueError("robot.yaml 'devices' must be a list")

        devices: list[DeviceConfig] = []
        for i, dev in enumerate(devices_raw):
            if not isinstance(dev, dict):
                raise ValueError(f"robot.yaml devices[{i}] must be a mapping")
            for k in ("name", "type"):
                if k not in dev:
                    raise ValueError(
                        f"robot.yaml devices[{i}] missing required field {k!r}"
                    )
            devices.append(DeviceConfig(
                name=str(dev["name"]),
                type=_device_type(dev["type"], f"devices[{i}].type"),
                kwargs=dict(dev.get("kwargs") or {}),
                required=_bool(dev.get("required", True), f"devices[{i}].required"),
                description=device_description(dev.get("description"), f"devices[{i}].description"),
            ))

        rate = data.get("rate_hz")
        return cls(
            robot=robot,
            devices=devices,
            rate_hz=float(rate) if rate is not None else None,
            also_uses=_parse_also_uses(data.get("also_uses"), main_type=robot.type),
        )

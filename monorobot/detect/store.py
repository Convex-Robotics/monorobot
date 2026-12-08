"""``~/.monorobot/robots.json``: the robots this computer knows, in the order added.

A USB robot's id follows its board, since Feetech servos carry no serial number. The file never holds a token or
this computer's network address.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import re
import threading
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from monorobot.detect.types import default_name, device_kwargs, effective_type
from monorobot.fileio import write_private_atomic
from monorobot.paths import ensure_private_dir, monorobot_home

log = logging.getLogger("monorobot.detect")

SCHEMA = "monorobot-robots/1"
FILENAME = "robots.json"
BAD_SUFFIX = ".bad"

VIAS = ("usb", "address", "sim")
# How the type was settled: by the probe, by the user's answer, or by adding the robot by hand.
ROLE_SOURCES = ("probe", "user", "type")
STORED_STATES = ("rest", "holding", "hold_unknown")
HOLD_UNKNOWN = "hold_unknown"
HOLD_UNKNOWN_REASONS = ("motors_unreachable", "partly_released")
SIM_ROLES = ("follower", "leader")
ID_MAX = 64

_ID_RE = re.compile(rf"[A-Za-z0-9_-]{{1,{ID_MAX}}}")
_UNSAFE = re.compile(r"[^A-Za-z0-9_-]")


def robots_path() -> Path:
    return monorobot_home() / FILENAME


def is_robot_id(text: object) -> bool:
    return isinstance(text, str) and _ID_RE.fullmatch(text) is not None


def _id(prefix: str, text: str) -> str:
    return (prefix + _UNSAFE.sub("-", text))[:ID_MAX]


def usb_robot_id(serial_number: str | None, location: str | None = None) -> str:
    serial = (serial_number or "").strip()
    if serial:
        return _id("usb-", serial)
    place = (location or "").strip()
    if place:
        return _id("usb-loc-", place)
    raise ValueError("a USB robot needs its board's serial number or its place on the USB bus")


def set_robot_id(serial_number: str | None, location: str | None = None) -> str:
    """A two-arm set's id, from its left arm's board. It never changes, even when the sides are swapped."""
    serial = (serial_number or "").strip()
    if serial:
        return _id("usb-set-", serial)
    place = (location or "").strip()
    if place:
        return _id("usb-set-loc-", place)
    raise ValueError("a two-arm set needs its left board's serial number or its place on the USB bus")


def same_board(usb: Mapping[str, Any] | None, serial_number: str | None, location: str | None = None) -> bool:
    serial = (serial_number or "").strip()
    place = (location or "").strip()
    known = usb or {}
    if serial:
        return (known.get("serial_number") or "") == serial
    return bool(place) and not known.get("serial_number") and known.get("location") == place


def _board_key(usb: Mapping[str, Any]) -> tuple[str, str]:
    serial = (usb.get("serial_number") or "").strip() if isinstance(usb.get("serial_number"), str) else ""
    if serial:
        return ("serial", serial)
    location = usb.get("location")
    return ("location", location.strip() if isinstance(location, str) else "")


DEVICE_KEYS = ("setting", "port", "usb", "calibration_id")


def _devices(value: Any, slug: str) -> list[dict[str, Any]] | None:
    if value is None or value == []:
        return None
    if not isinstance(value, list) or not all(isinstance(d, dict) for d in value):
        raise ValueError("devices must be a list of objects")
    names = device_kwargs(slug)
    if len(names) < 2:
        raise ValueError(f"a {slug} has one device; devices is only for a robot with two boards")
    settings = [d.get("setting") for d in value]
    if settings != list(names):
        raise ValueError(f"devices must name {', '.join(names)} once each, in that order")
    out: list[dict[str, Any]] = []
    boards: set[tuple[str, str]] = set()
    for entry in value:
        setting = entry["setting"]
        usb = entry.get("usb")
        if not isinstance(usb, dict):
            raise ValueError(f"devices: {setting} needs its board")
        key = _board_key(usb)
        if not key[1]:
            raise ValueError(f"devices: {setting}'s board has no serial number and no place on the USB bus")
        if key in boards:
            raise ValueError("devices: two arms name one board")
        boards.add(key)
        if not is_robot_id(entry.get("calibration_id")):
            raise ValueError(f"devices: {setting}'s calibration_id must be a robot id")
        port = entry.get("port")
        if port == "":
            port = None
        if port is not None and not isinstance(port, str):
            raise ValueError(f"devices: {setting}'s port must be a string")
        clean = copy.deepcopy(entry)
        clean.update(setting=setting, port=port, usb=dict(usb), calibration_id=entry["calibration_id"])
        out.append({**{key: clean.pop(key) for key in DEVICE_KEYS}, **clean})
    return out


def net_robot_id(host: str) -> str:
    name = host.strip().lower()
    if not name:
        raise ValueError("a network robot needs an address")
    return _id("net-", name)


def sim_robot_id(role: str | None, taken: Iterable[str]) -> str:
    if role is not None and role not in SIM_ROLES:
        raise ValueError(f"a simulated arm is a follower or a leader, or has no role, not {role!r}")
    word = role or "arm"
    used = set(taken)
    n = 1
    while f"sim-{word}-{n}" in used:
        n += 1
    return f"sim-{word}-{n}"


def default_robot_name(slug: str) -> str:
    """A simulated arm takes the real arm's name: the window adds "Simulated" wherever it shows."""
    return default_name(effective_type(slug))


def _optional_str(data: Mapping[str, Any], key: str) -> str | None:
    value = data.get(key)
    if value is None or value == "":
        return None
    if not isinstance(value, str):
        raise ValueError(f"{key} must be a string")
    return value


def _ms(data: Mapping[str, Any], key: str) -> int:
    value = data.get(key, 0)
    if value is None:
        return 0
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{key} must be a time in milliseconds")
    return value


def _object(data: Mapping[str, Any], key: str) -> dict[str, Any] | None:
    value = data.get(key)
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError(f"{key} must be an object")
    return dict(value)


def _cameras(value: Any) -> list[dict[str, Any]]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(c, dict) for c in value):
        raise ValueError("cameras must be a list of objects")
    return [dict(c) for c in value]


def _pose(value: Any) -> list[float] | None:
    if value is None:
        return None
    if not isinstance(value, list) or not all(
        isinstance(v, (int, float)) and not isinstance(v, bool) for v in value
    ):
        raise ValueError("rest_pose_deg must be a list of numbers")
    return [float(v) for v in value]


@dataclass
class StoredRobot:
    """One ``robots.json`` entry. ``extra`` keeps fields a newer engine wrote and writes them back unchanged."""

    id: str
    type: str
    name: str
    via: str
    usb: dict[str, Any] | None = None       # {serial_number, vid, pid, location}; None unless via usb
    port: str | None = None
    host: str | None = None
    net_port: int | None = None
    calibration_id: str = ""
    rest_pose_deg: list[float] | None = None
    cameras: list[dict[str, Any]] = field(default_factory=list)
    role_source: str = "type"
    detection: dict[str, Any] | None = None
    state: str = "rest"
    state_since: int = 0
    kept: bool = False
    hold_unknown: dict[str, Any] | None = None
    # Only in state holding: a Lower left it powered at its rest pose. It still counts as holding for every warning.
    # Any change of state clears it.
    at_rest: bool = False
    # A two-arm set: one ``{setting, port, usb, calibration_id}`` per name of its type's ``device_kwargs``, in order.
    # Then ``port`` and ``usb`` are None.
    devices: list[dict[str, Any]] | None = None
    added_at: int = 0
    last_seen_at: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not is_robot_id(self.id):
            raise ValueError(f"robot id must be 1 to {ID_MAX} letters, digits, _ or -, got {self.id!r}")
        if not isinstance(self.type, str) or not self.type:
            raise ValueError("a robot needs a type")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("a robot needs a name")
        if self.via not in VIAS:
            raise ValueError(f"via must be one of {', '.join(VIAS)}, got {self.via!r}")
        if self.role_source not in ROLE_SOURCES:
            raise ValueError(f"role_source must be one of {', '.join(ROLE_SOURCES)}, got {self.role_source!r}")
        if self.net_port is not None and (
            isinstance(self.net_port, bool) or not isinstance(self.net_port, int) or not 0 < self.net_port < 65536
        ):
            raise ValueError("net_port must be a port number")
        if not is_robot_id(self.calibration_id):
            self.calibration_id = self.id
        if self.state not in STORED_STATES:
            # An unknown state reads as holding: the arm may be, and nothing says where.
            log.warning("robot %s: stored state %r is not rest or holding; reading it as holding", self.id, self.state)
            self.state = "holding"
            self.at_rest = False
        self.at_rest = self.at_rest is True and self.state == "holding"
        if self.state != HOLD_UNKNOWN:
            self.hold_unknown = None
        elif not isinstance(self.hold_unknown, dict) or self.hold_unknown.get("reason") not in HOLD_UNKNOWN_REASONS:
            self.hold_unknown = {"reason": "motors_unreachable", "run_id": None, "job_id": None}
        if self.via == "sim":
            self.usb = self.port = self.host = None
        self.kept = bool(self.kept)
        self.devices = _devices(self.devices, self.type)
        if self.devices is not None:
            if self.via != "usb":
                raise ValueError("only a robot added by USB has devices")
            if self.port is not None or self.usb is not None:
                raise ValueError("a robot with devices keeps each arm's port and board there, not in port and usb")

    @property
    def is_set(self) -> bool:
        return self.devices is not None

    def device(self, setting: str) -> dict[str, Any] | None:
        for entry in self.devices or ():
            if entry["setting"] == setting:
                return copy.deepcopy(entry)
        return None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id, "type": self.type, "name": self.name, "via": self.via,
            "usb": copy.deepcopy(self.usb), "port": self.port, "host": self.host, "net_port": self.net_port,
            "calibration_id": self.calibration_id,
            "rest_pose_deg": list(self.rest_pose_deg) if self.rest_pose_deg is not None else None,
            "cameras": copy.deepcopy(self.cameras),
            "role_source": self.role_source, "detection": copy.deepcopy(self.detection),
            "state": self.state, "state_since": self.state_since, "kept": self.kept,
            "hold_unknown": copy.deepcopy(self.hold_unknown), "at_rest": self.at_rest,
            "added_at": self.added_at, "last_seen_at": self.last_seen_at,
        }
        if self.devices is not None:
            # Only a set writes it, so every other entry stays as an older engine wrote it.
            out["devices"] = copy.deepcopy(self.devices)
        out.update((k, copy.deepcopy(v)) for k, v in self.extra.items() if k not in out)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StoredRobot:
        if not isinstance(data, Mapping):
            raise ValueError("an entry must be an object")
        for key in ("id", "type", "name", "via"):
            if not isinstance(data.get(key), str):
                raise ValueError(f"{key} must be a string")
        net_port = data.get("net_port")
        known = {f.name for f in fields(cls)}
        return cls(
            id=data["id"],
            type=data["type"],
            name=data["name"],
            via=data["via"],
            usb=_object(data, "usb"),
            port=_optional_str(data, "port"),
            host=_optional_str(data, "host"),
            net_port=net_port if net_port is not None else None,
            calibration_id=data.get("calibration_id") or "",
            rest_pose_deg=_pose(data.get("rest_pose_deg")),
            cameras=_cameras(data.get("cameras")),
            role_source=data.get("role_source") or "type",
            detection=_object(data, "detection"),
            state=data.get("state") or "holding",
            state_since=_ms(data, "state_since"),
            kept=bool(data.get("kept", False)),
            hold_unknown=dict(data["hold_unknown"]) if isinstance(data.get("hold_unknown"), dict) else None,
            at_rest=data.get("at_rest") is True,
            devices=copy.deepcopy(data.get("devices")),
            added_at=_ms(data, "added_at"),
            last_seen_at=_ms(data, "last_seen_at"),
            extra={k: copy.deepcopy(v) for k, v in data.items() if k not in known},
        )

    def copy(self) -> StoredRobot:
        return copy.deepcopy(self)


class RobotStore:
    """``robots.json`` in memory, saved after every change and thread-safe. Every robot handed out is a copy."""

    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path) if path is not None else robots_path()
        self._lock = threading.RLock()
        self._robots: dict[str, StoredRobot] = {}
        self._load()

    def _load(self) -> None:
        try:
            text = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return
        except (OSError, UnicodeDecodeError) as exc:
            self._set_aside(f"it can't be read ({exc})")
            return
        try:
            data = json.loads(text)
        except ValueError as exc:
            self._set_aside(f"it is not JSON ({exc})")
            return
        if not isinstance(data, dict):
            self._set_aside("it is not a JSON object")
            return
        if data.get("schema") != SCHEMA:
            self._set_aside(f"its schema is {data.get('schema')!r}, not {SCHEMA}")
            return
        entries = data.get("robots")
        if not isinstance(entries, list):
            self._set_aside("its robots are not a list")
            return
        for index, entry in enumerate(entries):
            try:
                robot = StoredRobot.from_dict(entry)
            except (ValueError, TypeError) as exc:
                log.warning("robots.json: skipping robot %d: %s", index + 1, exc)
                continue
            if robot.id in self._robots:
                log.warning("robots.json: skipping a second robot with the id %s", robot.id)
                continue
            self._robots[robot.id] = robot

    def _set_aside(self, why: str) -> None:
        bad = self.path.with_name(self.path.name + BAD_SUFFIX)
        try:
            os.replace(self.path, bad)
        except OSError as exc:
            log.warning("ignoring %s, because %s; it could not be renamed: %s", self.path, why, exc)
            return
        log.warning("ignoring %s, because %s; it is kept as %s and robots start over", self.path, why, bad.name)

    def list(self) -> list[StoredRobot]:
        with self._lock:
            return [r.copy() for r in self._robots.values()]

    def ids(self) -> list[str]:
        with self._lock:
            return list(self._robots)

    def get(self, robot_id: str) -> StoredRobot | None:
        with self._lock:
            robot = self._robots.get(robot_id)
            return robot.copy() if robot is not None else None

    def __contains__(self, robot_id: object) -> bool:
        with self._lock:
            return robot_id in self._robots

    def __len__(self) -> int:
        with self._lock:
            return len(self._robots)

    def find_usb(self, serial_number: str | None, location: str | None = None) -> StoredRobot | None:
        """The robot on that board. A set that claims it comes before a single arm still listed with it."""
        with self._lock:
            for robot in self._robots.values():
                if robot.via == "usb" and any(
                    same_board(d["usb"], serial_number, location) for d in robot.devices or ()
                ):
                    return robot.copy()
            for robot in self._robots.values():
                if robot.via == "usb" and robot.devices is None and same_board(robot.usb, serial_number, location):
                    return robot.copy()
        return None

    def board_of(self, robot_id: str, serial_number: str | None, location: str | None = None) -> str | None:
        """The setting of the arm of set ``robot_id`` on that board, or None."""
        with self._lock:
            robot = self._robots.get(robot_id)
            for entry in (robot.devices or ()) if robot is not None else ():
                if same_board(entry["usb"], serial_number, location):
                    return str(entry["setting"])
        return None

    def set_claiming(self, robot: StoredRobot) -> StoredRobot | None:
        if robot.via != "usb" or robot.devices is not None or not robot.usb:
            return None
        serial, place = robot.usb.get("serial_number"), robot.usb.get("location")
        if not (serial or place):
            return None
        with self._lock:
            for other in self._robots.values():
                if other.id != robot.id and any(same_board(d["usb"], serial, place) for d in other.devices or ()):
                    return other.copy()
        return None

    def next_sim_id(self, role: str | None) -> str:
        with self._lock:
            return sim_robot_id(role, self._robots)

    def put(self, robot: StoredRobot) -> StoredRobot:
        with self._lock:
            self._robots[robot.id] = robot.copy()
            self.save()
            return robot.copy()

    def update(self, robot_id: str, **changes: Any) -> StoredRobot:
        with self._lock:
            current = self._robots.get(robot_id)
            if current is None:
                raise KeyError(robot_id)
            if "id" in changes and changes["id"] != robot_id:
                raise ValueError("a robot's id never changes")
            data = current.to_dict()
            if "state" in changes and "at_rest" not in changes:
                data["at_rest"] = False
            data.update(changes)
            updated = StoredRobot.from_dict(data)
            self._robots[robot_id] = updated
            self.save()
            return updated.copy()

    def remove(self, robot_id: str) -> StoredRobot | None:
        with self._lock:
            robot = self._robots.pop(robot_id, None)
            if robot is not None:
                self.save()
            return robot

    def save(self) -> None:
        with self._lock:
            payload = {"schema": SCHEMA, "robots": [r.to_dict() for r in self._robots.values()]}
            ensure_private_dir(self.path.parent)
            write_private_atomic(self.path, json.dumps(payload, indent=1) + "\n")


__all__ = [
    "BAD_SUFFIX",
    "FILENAME",
    "HOLD_UNKNOWN",
    "HOLD_UNKNOWN_REASONS",
    "ID_MAX",
    "ROLE_SOURCES",
    "SCHEMA",
    "SIM_ROLES",
    "STORED_STATES",
    "VIAS",
    "DEVICE_KEYS",
    "RobotStore",
    "StoredRobot",
    "default_robot_name",
    "is_robot_id",
    "net_robot_id",
    "robots_path",
    "same_board",
    "set_robot_id",
    "sim_robot_id",
    "usb_robot_id",
]

"""Camera roles: which of a robot's cameras plays which camera role of an app.

``resolve`` gives each role the user's saved answer, else the camera named like the role, else the robot's only
camera when the app has one role. One robot camera plays at most one role.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from monorobot.devices.registry import device_kind
from monorobot.fileio import write_private_atomic
from monorobot.packaging.install import InstalledApp, installed_app
from monorobot.packaging.manifest import CameraRole
from monorobot.paths import ensure_private_dir, monorobot_home
from monorobot.sdk.app_config import AppConfig
from monorobot.serve.api import ApiError
from monorobot.serve.body import refuse
from monorobot.serve.cameras import stored_slot
from monorobot.serve.install import not_installed
from monorobot.serve.topics import ROBOTS

log = logging.getLogger("monorobot.serve")

FILE = "app_cameras.json"
UNREADABLE_SUFFIX = ".unreadable"
SCHEMA = "monorobot-app-cameras/1"
SAVED, SAME_NAME, ONLY_ONE = "saved", "same_name", "only_one"
SOURCES = (SAVED, SAME_NAME, ONLY_ONE)
NONE, UNPLUGGED, UNKNOWN, NOT_IN_RUN = "none", "unplugged", "unknown", "not_in_run"
MAX_ROLES = 32
MAX_NAME = 64


def store_path() -> Path:
    return monorobot_home() / FILE


def camera_roles(config: AppConfig) -> list[CameraRole]:
    return [
        CameraRole(name=device.name, required=device.required, description=device.description)
        for device in config.devices
        if device_kind(device.type) == "camera"
    ]


def app_broken(app: str, why: str) -> ApiError:
    return ApiError(409, "app_broken", f"{app} is incomplete. Uninstall it and install it again.", f"{app}: {why}")


def load_app_config(found: InstalledApp) -> AppConfig:
    if found.manifest is None:
        raise app_broken(found.name, "its manifest.json is missing or can't be read")
    missing = [name for name in ("main.py", "robot.yaml") if not (found.path / name).is_file()]
    if missing:
        raise app_broken(found.name, f"{' and '.join(missing)} {'is' if len(missing) == 1 else 'are'} missing")
    try:
        return AppConfig.load(found.path / "robot.yaml")
    except (OSError, ValueError, TypeError, RecursionError, yaml.YAMLError) as exc:
        # TypeError: a value of the wrong shape (``kwargs: 5``) that build and install never read.
        raise app_broken(found.name, f"its robot.yaml can't be read: {exc}") from exc


def roles_of_folder(folder: Path) -> list[dict[str, Any]] | None:
    try:
        return [role.to_dict() for role in camera_roles(AppConfig.load(folder / "robot.yaml"))]
    except Exception:  # noqa: BLE001 - a robot.yaml of any shape reads as "can't be read"
        log.debug("the camera roles of %s can't be read", folder, exc_info=True)
        return None


@dataclass(frozen=True)
class RoleCamera:
    role: CameraRole
    camera: str | None
    source: str | None


def resolve(roles: Sequence[CameraRole], cameras: Sequence[str], answers: Mapping[str, str | None]) -> list[RoleCamera]:
    names = list(dict.fromkeys(cameras))
    have = set(names)
    taken: set[str] = set()
    got: dict[str, RoleCamera] = {}
    for role in roles:
        if role.name not in answers:
            continue
        answer = answers[role.name]
        if answer is None:
            got[role.name] = RoleCamera(role, None, SAVED)
        elif answer in have and answer not in taken:
            got[role.name] = RoleCamera(role, answer, SAVED)
            taken.add(answer)
    for role in roles:
        if role.name not in got and role.name in have and role.name not in taken:
            got[role.name] = RoleCamera(role, role.name, SAME_NAME)
            taken.add(role.name)
    for role in roles:
        if role.name in got:
            continue
        if len(roles) == 1 and len(names) == 1 and names[0] not in taken:
            got[role.name] = RoleCamera(role, names[0], ONLY_ONE)
        else:
            got[role.name] = RoleCamera(role, None, None)
    return [got[role.name] for role in roles]


def check_answers(value: Any, roles: Sequence[CameraRole], app: str, *, key: str) -> dict[str, str | None]:
    if not isinstance(value, Mapping):
        raise refuse(key, "expected an object of camera roles")
    if len(value) > MAX_ROLES:
        raise refuse(key, f"at most {MAX_ROLES} camera roles")
    known = {role.name for role in roles}
    answers: dict[str, str | None] = {}
    by_camera: dict[str, str] = {}
    for role, camera in value.items():
        if not isinstance(role, str) or role not in known:
            raise refuse(f"{key}.{str(role)[:MAX_NAME]}", f"{app} has no camera role {str(role)[:MAX_NAME]}")
        if camera is not None and (not isinstance(camera, str) or not camera or len(camera) > MAX_NAME):
            raise refuse(f"{key}.{role}", "expected a camera's name or null")
        if camera is not None:
            other = by_camera.setdefault(camera, role)
            if other != role:
                raise refuse(key, f"{camera} is given to {other} and {role}; a camera plays one role")
        answers[role] = camera
    return answers


def no_camera(status: int, robot_name: str, role: str | None, camera: str | None, reason: str, detail: str) -> ApiError:
    return ApiError(status, "no_camera", "No camera on this robot.", f"{robot_name}: {detail}",
                    info={"role": role, "camera": camera, "reason": reason})


def unknown_cameras(answers: Mapping[str, str | None], cameras: Iterable[str]) -> tuple[str, str] | None:
    have = set(cameras)
    return next(((role, camera) for role, camera in answers.items() if camera is not None and camera not in have),
                None)


def camera_entries(cameras: Iterable[Any]) -> dict[str, Mapping[str, Any]]:
    out: dict[str, Mapping[str, Any]] = {}
    for entry in cameras:
        if isinstance(entry, Mapping) and isinstance(entry.get("name"), str) and entry["name"]:
            out.setdefault(entry["name"], entry)
    return out


class AppCameraStore:
    """``~/.monorobot/app_cameras.json``: the saved answers per robot and app."""

    def __init__(self, path: Path | None = None) -> None:
        self._path = path
        self._lock = threading.Lock()

    @property
    def path(self) -> Path:
        return self._path if self._path is not None else store_path()

    def answers(self, robot_id: str, app: str) -> dict[str, str | None]:
        with self._lock:
            return dict(self._read().get(robot_id, {}).get(app, {}))

    def put(self, robot_id: str, app: str, answers: Mapping[str, str | None]) -> None:
        with self._lock:
            maps = self._read(before_write=True)
            apps = maps.setdefault(robot_id, {})
            if answers:
                apps[app] = dict(answers)
            else:
                apps.pop(app, None)
            if not apps:
                maps.pop(robot_id, None)
            self._write(maps)

    def forget_robot(self, robot_id: str) -> None:
        with self._lock:
            maps = self._read(before_write=True)
            if maps.pop(robot_id, None) is not None:
                self._write(maps)

    def _read(self, *, before_write: bool = False) -> dict[str, dict[str, dict[str, str | None]]]:
        """An unreadable file reads as empty; before a write it is set aside, never overwritten."""
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as exc:
            return self._unreadable(f"can't be read: {exc}", before_write)
        if not isinstance(data, dict) or data.get("schema") != SCHEMA or not isinstance(data.get("maps"), dict):
            return self._unreadable("isn't a camera map file this engine reads", before_write)
        maps: dict[str, dict[str, dict[str, str | None]]] = {}
        for robot_id, apps in data["maps"].items():
            if not isinstance(robot_id, str) or not isinstance(apps, dict):
                continue
            for app, answers in apps.items():
                if not isinstance(app, str) or not isinstance(answers, dict):
                    continue
                kept = {role: camera for role, camera in answers.items()
                        if isinstance(role, str) and (camera is None or isinstance(camera, str))}
                if kept:
                    maps.setdefault(robot_id, {})[app] = kept
        return maps

    def _unreadable(self, why: str, before_write: bool) -> dict[str, dict[str, dict[str, str | None]]]:
        if not before_write:
            log.warning("%s %s, so no camera is chosen for any app", self.path, why)
            return {}
        aside = self.path.with_name(self.path.name + UNREADABLE_SUFFIX)
        try:
            os.replace(self.path, aside)
        except OSError as exc:
            log.warning("%s %s, and it can't be set aside (%s): a new one replaces it", self.path, why, exc)
        else:
            log.warning("%s %s: it is kept as %s, and a new one is started", self.path, why, aside.name)
        return {}

    def _write(self, maps: Mapping[str, Any]) -> None:
        ensure_private_dir(self.path.parent)
        text = json.dumps({"schema": SCHEMA, "maps": maps}, indent=1, sort_keys=True, ensure_ascii=True) + "\n"
        write_private_atomic(self.path, text)


class AppCamerasService:
    def __init__(
        self,
        bus: Any,
        robots: Any,
        *,
        camera_slot: Callable[[Mapping[str, Any]], int | None] = stored_slot,
        apps: Callable[[str], InstalledApp | None] = installed_app,
        store: AppCameraStore | None = None,
    ) -> None:
        self._bus = bus
        self._robots = robots
        self._camera_slot = camera_slot
        self._apps = apps
        self.store = store or AppCameraStore()
        self._lock = threading.Lock()

    def answers(self, robot_id: str, app: str) -> dict[str, str | None]:
        return self.store.answers(robot_id, app)

    def view(self, robot_id: str, app: str) -> dict[str, Any]:
        robot = self._robot(robot_id)
        roles = self._roles(app)
        return self._view(robot, app, roles, self.store.answers(robot_id, app))

    def save(self, robot_id: str, app: str, value: Any) -> dict[str, Any]:
        robot = self._robot(robot_id)
        roles = self._roles(app)
        answers = check_answers(value, roles, app, key="map")
        unknown = unknown_cameras(answers, camera_entries(robot.cameras))
        if unknown is not None:
            role, camera = unknown
            raise no_camera(404, robot.id, role, camera, UNKNOWN, f"no camera called {camera} for {app}'s {role}")
        with self._lock:
            # Forgotten meanwhile: nothing is saved for a gone robot.
            if self._robots.get(robot.id) is None:
                raise self._robots.unknown(robot.id)
            self.store.put(robot.id, app, answers)
            view = self._view(robot, app, roles, answers)
            self._bus.publish(ROBOTS, {"event": "app_cameras", "robot_id": robot.id, "app": app, "app_cameras": view})
        log.info("camera roles of %s on %s: %s", app, robot.id, answers or "no answers")
        return view

    def forget_robot(self, robot_id: str) -> None:
        try:
            with self._lock:
                self.store.forget_robot(robot_id)
        except OSError as exc:
            log.warning("the camera roles of the forgotten robot %s can't be dropped: %s", robot_id, exc)

    def _robot(self, robot_id: str) -> Any:
        robot = self._robots.get(robot_id)
        if robot is None:
            raise self._robots.unknown(robot_id)
        return robot

    def _roles(self, app: str) -> list[CameraRole]:
        found = self._apps(app)
        if found is None:
            raise not_installed(app)
        return camera_roles(load_app_config(found))

    def _view(
        self, robot: Any, app: str, roles: list[CameraRole], answers: Mapping[str, str | None],
    ) -> dict[str, Any]:
        entries = camera_entries(robot.cameras)
        present = {name: self._present(entry) for name, entry in entries.items()}
        resolved = resolve(roles, list(entries), answers)
        out_roles = [
            {**got.role.to_dict(), "camera": got.camera, "source": got.source,
             "present": got.camera is not None and present.get(got.camera, False)}
            for got in resolved
        ]
        cameras = [
            {"name": name, "index": entry.get("index"), "label": entry.get("label"), "present": present[name]}
            for name, entry in entries.items()
        ]
        missing = [role["name"] for role in out_roles if role["required"] and not role["present"]]
        names = {role.name for role in roles}
        return {
            "robot_id": robot.id, "app": app, "roles": out_roles, "cameras": cameras,
            "saved": {role: camera for role, camera in answers.items() if role in names},
            "complete": not missing, "missing": missing,
            "ask": [role["name"] for role in out_roles if role["source"] is None] if entries else [],
        }

    def _present(self, entry: Mapping[str, Any]) -> bool:
        try:
            return self._camera_slot(entry) is not None
        except Exception:  # noqa: BLE001 - a lookup that fails reads as not plugged in
            log.exception("the slot of camera %s can't be looked up", entry.get("name"))
            return False


__all__ = [
    "NONE",
    "NOT_IN_RUN",
    "ONLY_ONE",
    "SAME_NAME",
    "SAVED",
    "SCHEMA",
    "SOURCES",
    "UNKNOWN",
    "UNPLUGGED",
    "AppCameraStore",
    "AppCamerasService",
    "CameraRole",
    "RoleCamera",
    "app_broken",
    "camera_entries",
    "camera_roles",
    "check_answers",
    "load_app_config",
    "no_camera",
    "resolve",
    "roles_of_folder",
    "store_path",
    "unknown_cameras",
]

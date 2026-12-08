"""Simulated robots in serve: add one, fake an unplug or a power cut, forget one.

An arm's state file has two writers, a run's adapter and serve. Each takes the file's lock and changes only
its own fields.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

from monorobot.detect.store import StoredRobot, default_robot_name
from monorobot.serve.api import ApiError
from monorobot.serve.deps import ServeDeps

if TYPE_CHECKING:
    from monorobot.serve.robots import RobotsService

log = logging.getLogger("monorobot.serve")

EVENTS = ("unplug", "plug", "power_off", "power_on")
MAX_AGE_S = 1.0


def _files() -> ModuleType:
    """The state file of every simulated arm."""
    from monorobot.hal.sim import state

    return state


def new_arm_fields(type_slug: str) -> dict[str, Any]:
    """A new arm's state file: at its adapter's start pose, motors off. Imported when first needed: the
    adapters bring numpy."""
    from monorobot.hal.sim import start_pose_deg

    return {
        "type": type_slug,
        "joints_deg": [round(float(v), 3) for v in start_pose_deg(type_slug)],
        "gripper": 0.0,
        "torque": "off",
        "held": False,
        "connected": True,
        "calibrated_at": None,
    }


def is_plugged_in(state: Mapping[str, Any] | None) -> bool:
    return state is None or state.get("connected", True) is not False


def is_powered(state: Mapping[str, Any] | None) -> bool:
    return state is None or state.get("powered", True) is not False


def _stat_key(path: Path) -> tuple[int, int, int] | None:
    try:
        info = os.stat(path)
    except OSError:
        return None
    return info.st_mtime_ns, info.st_size, info.st_ino


@dataclass(frozen=True)
class _Read:
    key: tuple[int, int, int] | None
    at: float
    state: dict[str, Any] | None


class SimService:
    """Lock order: this service's ``_lock``, then the robots' lock, never the other way."""

    def __init__(
        self,
        robots: RobotsService,
        deps: ServeDeps | None = None,
        *,
        monotonic: Callable[[], float] = time.monotonic,
        max_age_s: float = MAX_AGE_S,
    ) -> None:
        self.robots = robots
        self._clock_ms = (deps or ServeDeps()).clock_ms
        self._monotonic = monotonic
        self._max_age_s = max_age_s
        self._lock = threading.Lock()
        self._reads: dict[str, _Read] = {}
        self._reads_lock = threading.Lock()


    def add(self, type_slug: str, *, name: str | None = None) -> dict[str, Any]:
        rt = self.robots.addable(type_slug, "sim")
        files = _files()
        with self._lock:
            robot_id = self.robots.store.next_sim_id(rt.role)
            path = files.state_path(robot_id)
            self._remove_state(files, path)
            files.update_state(path, new_arm_fields(rt.slug))
            self._drop_read(robot_id)
            now = self._clock_ms()
            robot = self.robots.store.put(StoredRobot(
                id=robot_id, type=rt.slug, name=name or default_robot_name(rt.slug), via="sim",
                role_source="type", state="rest", state_since=now, added_at=now, last_seen_at=now,
            ))
        log.info("added simulated robot %s (%s)", robot_id, rt.slug)
        return self.robots.publish("found", robot)

    def simulate(self, robot_id: str, event: str) -> dict[str, Any]:
        if event not in EVENTS:
            raise ValueError(f"a simulated event is one of {', '.join(EVENTS)}, not {event!r}")
        robot = self.robots.get(robot_id)
        if robot is None:
            raise self.robots.unknown(robot_id)
        from monorobot.serve.robots import is_simulated

        # Saved via sim but of a type that is not simulated (another engine's robots.json, or edited by hand):
        # it has no start pose to write, so it is refused rather than given another arm's.
        if not is_simulated(robot):
            raise ApiError(409, "not_simulated", "This robot isn't simulated.", f"{robot_id} is not a simulated robot")
        if event in ("power_off", "power_on"):
            return self._power(robot, event == "power_on")
        plug = event == "plug"
        files = _files()
        with self._lock:
            path = files.state_path(robot_id)
            before = files.read_state(path)
            if is_plugged_in(before) == plug:
                return self.robots.payload_of(robot)
            fields = {"connected": plug} if before is not None else {**new_arm_fields(robot.type), "connected": plug}
            with self.robots.lock:
                files.update_state(path, fields)
                self._drop_read(robot_id)
                try:
                    robot = self.robots.store.update(robot_id, last_seen_at=self._clock_ms())
                except KeyError as exc:
                    raise self.robots.unknown(robot_id) from exc
                payload = self.robots.publish("found" if plug else "lost", robot)
        log.info("simulated robot %s %s", robot_id, "plugged in" if plug else "unplugged")
        if not plug:
            self.robots.tell_lost(robot_id)
        return payload

    def _power(self, robot: StoredRobot, on: bool) -> dict[str, Any]:
        files = _files()
        with self._lock:
            path = files.state_path(robot.id)
            before = files.read_state(path)
            if is_powered(before) == on:
                return self.robots.payload_of(robot)
            fields = {"powered": on} if before is not None else {**new_arm_fields(robot.type), "powered": on}
            files.update_state(path, fields)
            self._drop_read(robot.id)
        log.info("simulated robot %s: its motors' power is %s", robot.id, "on" if on else "off")
        self.robots.refresh(robot.id)
        return self.robots.payload_of(robot)


    def state(self, robot_id: str) -> dict[str, Any] | None:
        files = _files()
        try:
            path = files.state_path(robot_id)
        except ValueError:
            return None
        key = _stat_key(path)
        now = self._monotonic()
        with self._reads_lock:
            known = self._reads.get(robot_id)
        if known is None or known.key != key or now - known.at >= self._max_age_s:
            state = files.read_state(path) if key is not None else None
            known = _Read(key=key, at=now, state=state)
            with self._reads_lock:
                self._reads[robot_id] = known
        return dict(known.state) if known.state is not None else None

    def forget(self, robot_id: str) -> None:
        files = _files()
        with self._lock:
            try:
                path = files.state_path(robot_id)
            except ValueError:
                return
            self._remove_state(files, path, with_lock=True)
            self._drop_read(robot_id)


    def _drop_read(self, robot_id: str) -> None:
        with self._reads_lock:
            self._reads.pop(robot_id, None)

    @staticmethod
    def _remove_state(files: ModuleType, path: Path, *, with_lock: bool = False) -> None:
        """Call with ``_lock`` held."""
        lock = files.lock_path(path)
        if not path.exists() and not (with_lock and lock.exists()):
            return
        try:
            with files.locked(path):
                path.unlink(missing_ok=True)
                if with_lock:
                    lock.unlink(missing_ok=True)
        except OSError as exc:
            log.warning("could not remove %s: %s", path, exc)


__all__ = ["EVENTS", "MAX_AGE_S", "SimService", "is_plugged_in", "is_powered", "new_arm_fields"]

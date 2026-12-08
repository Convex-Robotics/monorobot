"""Robots held by their driver's process after a Stop: serve adopts the driver's hold record (``monorobot.hal.hold``),
keeps the robot ``holding``, releases it on the person's word, and notices when the driver ends.

Serve closing never signals a holding driver: an arm is released only on the person's word.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from monorobot.detect.store import StoredRobot
from monorobot.hal.hold import (
    HOLD_WORDS,
    RELEASE_TIMEOUT_S,
    DriverNotAnswered,
    HeldDriver,
    HoldRecord,
    hold_dir,
    pid_alive,
    read_hold_records,
    take_hold_end,
)
from monorobot.serve.api import ApiError
from monorobot.serve.events import EventBus
from monorobot.serve.run_plan import runs_dir
from monorobot.serve.runs import KEEP_DAYS
from monorobot.serve.topics import ROBOTS

if TYPE_CHECKING:
    from monorobot.serve.robots import RobotsService
    from monorobot.serve.runs import Run, RunManager
    from monorobot.serve.stop import Stopped

log = logging.getLogger("monorobot.serve")

SCAN_S = 1.0
MISSED_PINGS = 3


@dataclass(eq=False)
class Held:
    robot_id: str
    record: HoldRecord
    client: HeldDriver
    adopted_ms: int
    lowering: bool = False
    ending: bool = False
    missed: int = 0


class HoldKeeper:
    """Lock order: never call the robots service or the run manager while holding this keeper's lock."""

    def __init__(
        self,
        robots: RobotsService,
        runs: RunManager | None,
        bus: EventBus,
        *,
        clock_ms: Callable[[], int],
        scan_s: float = SCAN_S,
    ) -> None:
        self._robots = robots
        self._runs = runs
        self._bus = bus
        self._clock_ms = clock_ms
        self._scan_s = scan_s
        self._lock = threading.RLock()
        self._scan_lock = threading.Lock()
        self._held: dict[str, Held] = {}
        self._unmapped: set[int] = set()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._closed = False

    def held(self, robot_id: str) -> Held | None:
        with self._lock:
            return self._held.get(robot_id)

    def held_ids(self) -> list[str]:
        with self._lock:
            return sorted(self._held)

    @staticmethod
    def held_by_run(run_id: str, slug: str) -> bool:
        """Reads the hold records now."""
        return any(record.run_id == run_id and record.robot == slug for record in read_hold_records())

    def start(self) -> None:
        if self._thread is not None:
            return
        self._remove_old_logs()
        self.scan()
        self._stop.clear()
        self._thread = threading.Thread(target=self._tick, daemon=True, name="serve-holds")
        self._thread.start()

    def close(self) -> list[str]:
        """The drivers are not signalled: each keeps holding. Returns the held robots' ids."""
        self._closed = True
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self._scan_s + 3.0)
            self._thread = None
        with self._lock:
            held = list(self._held.values())
            self._held.clear()
        for item in held:
            log.warning("%s", HOLD_WORDS["serve_end"].format(robot=self._name(item.robot_id)))
            item.client.close()
        return sorted(item.robot_id for item in held)

    def on_run_end(self, run: Run) -> None:
        if not self._closed:
            self.scan()

    def _tick(self) -> None:
        while not self._stop.wait(self._scan_s):
            try:
                self.scan()
            except Exception:  # noqa: BLE001 - the keeper must keep going
                log.exception("checking the holding drivers failed")

    def scan(self) -> None:
        with self._scan_lock:
            records = read_hold_records()
            live = {record.pid for record in records}
            with self._lock:
                held = list(self._held.values())
                known = {item.record.pid for item in held}
            for item in held:
                if item.lowering or item.ending:
                    continue
                if item.record.pid not in live or not pid_alive(item.record.pid):
                    item.missed = MISSED_PINGS
                elif item.client.ping() is None:
                    item.missed += 1
                else:
                    item.missed = 0
                if item.missed >= MISSED_PINGS:
                    how = take_hold_end(item.record.pid) if item.record.pid not in live else None
                    if how is not None:
                        self._ended_elsewhere(item, how)
                    else:
                        self._lost(item)
            self._unmapped &= live
            for record in records:
                if record.pid in known or record.pid in self._unmapped:
                    continue
                self._adopt(record)

    def _adopt(self, record: HoldRecord) -> None:
        client = HeldDriver(record)
        if client.ping() is None:
            client.close()
            return
        robot_id = self._robot_for(record)
        if robot_id is None:
            self._unmapped.add(record.pid)
            log.info("a %s driver (process %d) holds an arm for a run serve doesn't know; the terminal can lower "
                     "or release it", record.robot, record.pid)
            client.close()
            return
        with self._lock:
            if robot_id in self._held:
                client.close()
                return
            self._held[robot_id] = Held(robot_id=robot_id, record=record, client=client,
                                        adopted_ms=self._clock_ms())
        self._store(robot_id, "holding")
        log.info("%s is held by its driver (process %d) after its app ended", robot_id, record.pid)
        self._robots.refresh(robot_id)

    def _robot_for(self, record: HoldRecord) -> str | None:
        if record.run_id is None:
            return None
        ids: list[str] = []
        report: Any = None
        run = None
        if self._runs is not None:
            try:
                run = self._runs.run(record.run_id)
            except ApiError:
                run = None
        if run is not None:
            ids = list(run.robot_ids)
            report = run.report
        else:
            entry = self._history_entry(record.run_id)
            if entry is None:
                return None
            peers = entry.get("peers")
            ids = [entry.get("robot_id"), *(peers.values() if isinstance(peers, dict) else ())]
            ids = [value for value in ids if isinstance(value, str)]
        if report is None:
            report = _read_json(runs_dir() / f"{record.run_id}.report.json")
        by_endpoint = _robot_by_endpoint(report, record.cmd, ids, run, self._history_entry(record.run_id)
                                         if run is None else None)
        if by_endpoint is not None and self._is_type(by_endpoint, record.robot):
            return by_endpoint
        of_type = [robot_id for robot_id in ids if self._is_type(robot_id, record.robot)]
        return of_type[0] if len(of_type) == 1 else None

    def _history_entry(self, run_id: str) -> dict[str, Any] | None:
        history = getattr(self._runs, "history_file", None)
        if history is None:
            return None
        try:
            entries = history.entries()
        except OSError:
            return None
        return next((entry for entry in reversed(entries) if entry.get("id") == run_id), None)

    def _is_type(self, robot_id: str, slug: str) -> bool:
        robot = self._robots.get(robot_id)
        return robot is not None and robot.type == slug

    def ended(self, robot_id: str) -> None:
        with self._lock:
            item = self._held.pop(robot_id, None)
        if item is not None:
            item.client.close()

    def set_lowering(self, robot_id: str, lowering: bool) -> None:
        with self._lock:
            item = self._held.get(robot_id)
            if item is not None:
                item.lowering = lowering
                item.missed = 0

    def _ended_elsewhere(self, item: Held, how: str) -> None:
        if not self._drop(item):
            return
        log.info("%s was %s by its driver on the terminal's word: motors off", item.robot_id, how)
        self._robots.refresh(item.robot_id)

    def _lost(self, item: Held) -> None:
        if not self._drop(item):
            return
        log.warning("%s", HOLD_WORDS["lost"].format(robot=self._name(item.robot_id)))
        self._robots.refresh(item.robot_id)
        payload = self._robots.payload(item.robot_id)
        if payload is not None:
            self._bus.publish(ROBOTS, {"event": "hold_lost", "robot": payload})

    def release(self, robot_id: str, *, confirmed: bool) -> dict[str, Any]:
        from monorobot.serve.robots import robot_in_use

        robots = self._robots
        if confirmed is not True:
            raise ApiError(400, "confirm_release", "Say that the arm is supported first.",
                           "confirmed must be true once the person said the arm is supported",
                           info={"robot_id": robot_id})
        robot = robots.get(robot_id)
        if robot is None:
            raise robots.unknown(robot_id)
        with robots.claims:
            item = self.held(robot_id)
            if item is None:
                raise ApiError(409, "no_release", f"{robot.name} has nothing to release.",
                               f"no driver holds {robot_id}", info={"robot_id": robot_id})
            use = robots.serve_use(robot_id)
            if use is not None or item.lowering or item.ending:
                if use is not None:
                    raise robot_in_use(robot, use, "release")
                raise ApiError(409, "robot_in_use", f"{robot.name} is busy. Wait for it to finish, then try again.",
                               f"release: {robot_id} is being lowered or released", info={"robot_id": robot_id})
            item.ending = True
        try:
            item.client.release(timeout_s=RELEASE_TIMEOUT_S)
        except DriverNotAnswered as exc:
            with self._lock:
                item.ending = False
            raise ApiError(409, "release_failed", f"{robot.name}'s driver didn't answer. Support the arm.",
                           f"{robot_id}: {exc}", info={"robot_id": robot_id}) from None
        except RuntimeError as exc:
            # The driver refused and still holds: a lower from the terminal is under way.
            with self._lock:
                item.ending = False
            raise ApiError(409, "release_failed", f"{robot.name}'s driver refused: {exc}.",
                           f"{robot_id}: {exc}", info={"robot_id": robot_id}) from None
        # Stored first, so once serve no longer holds the robot the store already says it rests.
        self._store(robot_id, "rest")
        self.ended(robot_id)
        log.info("released %s: its driver turned the motors off", robot_id)
        robots.refresh(robot_id)
        return {"robot": robots.payload(robot_id)}

    def stop_hook(self, robot_ids: frozenset[str] | None, source: str) -> list[Stopped]:
        """A Stop reaches each held driver that is lowering. Never waits."""
        with self._lock:
            lowering = [item for item in self._held.values()
                        if item.lowering and (robot_ids is None or item.robot_id in robot_ids)]
        for item in lowering:
            log.info("stopping the lower of %s (%s): it holds where it stops", item.robot_id, source)
            threading.Thread(target=item.client.stop, daemon=True, name=f"serve-hold-stop-{item.robot_id}").start()
        return []

    def _drop(self, item: Held) -> bool:
        """Store ``rest`` before dropping the hold, so whoever sees it dropped reads the robot at rest.

        False when it is no longer this keeper's to drop.
        """
        with self._lock:
            if self._held.get(item.robot_id) is not item or item.ending:
                return False
            item.ending = True
        self._store(item.robot_id, "rest")
        with self._lock:
            if self._held.get(item.robot_id) is item:
                del self._held[item.robot_id]
        item.client.close()
        return True

    def _name(self, robot_id: str) -> str:
        robot = self._robots.get(robot_id)
        return robot.name if robot is not None else robot_id

    def _store(self, robot_id: str, state: str) -> None:
        stored: StoredRobot | None = self._robots.store.get(robot_id)
        if stored is None:
            return
        changes: dict[str, Any] = {}
        if stored.state != state:
            # The store drops ``at_rest`` with any change of state.
            changes.update(state=state, state_since=self._clock_ms())
        elif stored.at_rest:
            # An app has had the arm since a Lower folded it, so it is no longer known to be at rest.
            changes["at_rest"] = False
        if stored.kept:
            changes["kept"] = False
        if not changes:
            return
        try:
            self._robots.store.update(robot_id, **changes)
        except KeyError:
            log.warning("robot %s was forgotten while its driver held it", robot_id)
        except OSError as exc:
            log.warning("could not save robots.json for %s: %s", robot_id, exc)

    def _remove_old_logs(self) -> None:
        cutoff = time.time() - KEEP_DAYS * 86400
        live = {record.pid for record in read_hold_records()}
        try:
            entries = list(os.scandir(hold_dir()))
        except OSError:
            return
        for entry in entries:
            if not entry.name.endswith(".log"):
                continue
            stem = entry.name[:-len(".log")]
            if stem.isdigit() and int(stem) in live:
                continue
            try:
                if entry.is_file(follow_symlinks=False) and entry.stat(follow_symlinks=False).st_mtime < cutoff:
                    os.unlink(entry.path)
            except OSError as exc:
                log.warning("could not remove the old hold log %s: %s", entry.path, exc)


def _read_json(path: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _robot_by_endpoint(report: Any, cmd: str, ids: list[str], run: Any, entry: dict[str, Any] | None) -> str | None:
    if not isinstance(report, dict):
        return None
    main = report.get("robot")
    if isinstance(main, dict) and main.get("cmd") == cmd:
        if run is not None:
            return str(run.plan.robot.robot_id)
        return ids[0] if ids else None
    peers = report.get("peers")
    if not isinstance(peers, dict):
        return None
    for name, value in peers.items():
        if not isinstance(value, dict) or value.get("cmd") != cmd:
            continue
        if run is not None:
            peer = run.plan.peers.get(name)
            return str(peer.robot_id) if peer is not None else None
        named = (entry or {}).get("peers")
        found = named.get(name) if isinstance(named, dict) else None
        return found if isinstance(found, str) else None
    return None


__all__ = ["MISSED_PINGS", "SCAN_S", "Held", "HoldKeeper"]

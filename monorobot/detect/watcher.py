"""The USB watcher: finds SO-101 arms as they are plugged in, and notices when they go.

It opens only ``known.auto`` ports, and none under the sim-only interlock. A board that did not answer like an
SO-101 is not probed again until serve restarts or a scan.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from monorobot import switches
from monorobot.detect import so101
from monorobot.detect.access import DENIED, NOT_READY_MS, access_fix, fix_words, is_young, port_access
from monorobot.detect.ports import AccessCheck, BusyCheck, Comports, Port, board_key, port_busy, read_ports
from monorobot.detect.serial_open import PortBusy, PortDenied, PortError, PortGone
from monorobot.detect.so101 import ProbeResult
from monorobot.detect.store import StoredRobot, default_robot_name, usb_robot_id

if TYPE_CHECKING:
    from monorobot.serve.robots import RobotsService

log = logging.getLogger("monorobot.detect")

INTERVAL_S = 1.0
# Boards reset when plugged in.
SETTLE_S = 0.5
PROBE_TIMEOUT_S = 0.3
BUSY_INTERVAL_S = 5.0
BUSY_RETRY_S = 2.0
MIN_WAIT_S = 0.02
SETTLE_MARGIN_MS = 5
REMEMBERED = ("not_so101", "no_answer")
# A port this new that gives no_answer is asked once more before it is remembered.
NO_ANSWER_WINDOW_MS = 3000
NO_ANSWER_RETRY_MS = 3000

Probe = Callable[[str], ProbeResult]


@dataclass
class Diff:
    found: list[str] = field(default_factory=list)
    lost: list[str] = field(default_factory=list)
    changed: list[str] = field(default_factory=list)

    def add(self, other: Diff) -> None:
        for mine, theirs in ((self.found, other.found), (self.lost, other.lost), (self.changed, other.changed)):
            mine.extend(robot_id for robot_id in theirs if robot_id not in mine)

    def to_dict(self) -> dict[str, list[str]]:
        changed = [r for r in self.changed if r not in self.found and r not in self.lost]
        return {"found": list(self.found), "lost": list(self.lost), "changed": changed}


@dataclass
class _Seen:
    port: Port
    since: int
    probed: bool = False
    retry_at: int = 0
    refused: bool = False       # access(2) says this account may not open it
    denied: bool = False        # refused and no longer new
    asked_again: bool = False


def detection(port: Port, result: ProbeResult) -> dict[str, Any]:
    return {
        "usb_id": port.usb_id, "port": port.device,
        "motors_answered": [m.id for m in result.motors], "missing": list(result.missing),
        "volts": result.volts, "role": result.role, "rule": result.rule,
    }


class UsbWatcher:
    """``tick()`` looks once; ``start()`` looks every ``interval`` seconds. ``clock()`` is Unix time in ms."""

    def __init__(
        self,
        robots: RobotsService,
        comports: Comports,
        probe: Probe,
        clock: Callable[[], int],
        interval: float = INTERVAL_S,
        settle: float = SETTLE_S,
        *,
        busy_check: BusyCheck = port_busy,
        access_check: AccessCheck = port_access,
        probe_timeout: float = PROBE_TIMEOUT_S,
        busy_interval: float = BUSY_INTERVAL_S,
        sleep: Callable[[float], object] | None = None,
    ) -> None:
        self.robots = robots
        self._comports = comports
        self._probe = probe
        self._clock = clock
        self.interval = interval
        self._settle_ms = round(settle * 1000)
        self._busy_check = busy_check
        self._access_check = access_check
        self.probe_timeout = probe_timeout
        self._busy_interval_ms = round(busy_interval * 1000)
        self._lock = threading.RLock()
        self._looking = threading.Lock()
        self._seen: dict[tuple[str, str], _Seen] = {}
        self._remembered: dict[str, str] = {}
        self._workers: dict[str, threading.Thread] = {}
        self._busy_checked_at: int | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        # scan_now's settle wait ends early when the watcher stops.
        self._sleep: Callable[[float], object] = sleep if sleep is not None else self._stop.wait

    def start(self) -> None:
        if switches.sim_only():
            log.info("sim only: the USB watcher stays off")
            return
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name="serve-usb-watcher")
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)
            self._thread = None
        self.wait_idle(timeout)

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.tick()
            except Exception:  # noqa: BLE001 — the watcher must keep going
                log.exception("looking at the USB ports failed")
            if self._stop.wait(self.next_wait()):
                return

    def next_wait(self) -> float:
        now = self._clock()
        wake = now + round(self.interval * 1000)
        with self._lock:
            for seen in self._seen.values():
                if seen.probed or seen.denied or not seen.port.auto or seen.port.device in self._workers:
                    continue
                wake = min(wake, max(seen.since + self._settle_ms, seen.retry_at))
        return max(MIN_WAIT_S, (wake - now) / 1000)

    def wait_idle(self, timeout: float = 5.0) -> bool:
        """False when a probe still runs after ``timeout`` seconds."""
        deadline = time.monotonic() + timeout
        while True:
            with self._lock:
                workers = list(self._workers.values())
            if not workers:
                return True
            for worker in workers:
                worker.join(max(0.0, deadline - time.monotonic()))
            if time.monotonic() >= deadline:
                with self._lock:
                    return not self._workers

    def on_lost(self, listener: Callable[[str], None]) -> None:
        self.robots.on_lost(listener)

    def tick(self) -> Diff:
        if switches.sim_only():
            return Diff()
        with self._looking:
            diff = self._compare(read_ports(self._comports))
            self._check_access()
            for seen in self._due():
                self._start_probe(seen)
            self._check_busy()
        return diff

    def scan_now(self) -> dict[str, list[str]]:
        """Probe every port the watcher would, the remembered ones too, on the calling thread.

        Waits at most ``settle`` for a port still settling. Returns the robot ids found, lost and changed."""
        if switches.sim_only():
            self.robots.mark_scanned()
            return Diff().to_dict()
        with self._looking:
            self.wait_idle()
            diff = self._compare(read_ports(self._comports))
            with self._lock:
                self._remembered.clear()
                for seen in self._seen.values():
                    seen.probed = False
                    seen.retry_at = 0
            left_ms = self._settle_left()
            if left_ms > 0:
                self._sleep((left_ms + SETTLE_MARGIN_MS) / 1000)
                diff.add(self._compare(read_ports(self._comports)))
            self._check_access()
            for seen in self._due():
                diff.add(self._probe_one(seen))
        self.robots.mark_scanned()
        return diff.to_dict()

    def _settle_left(self) -> int:
        now = self._clock()
        left = 0
        with self._lock:
            for seen in self._seen.values():
                if seen.probed or self._never_now_locked(seen.port):
                    continue
                left = max(left, min(self._settle_ms, seen.since + self._settle_ms - now))
        return left

    def first_seen(self, device: str) -> int | None:
        with self._lock:
            times = [seen.since for seen in self._seen.values() if seen.port.device == device]
        return min(times) if times else None

    def forget_result(self, port: Port) -> None:
        """Probe this board's next plug again, though it was remembered as not an SO-101."""
        with self._lock:
            self._remembered.pop(port.board, None)

    def added_by_hand(self, port: Port) -> None:
        """Never probe ``port`` this plug, and notice when it goes."""
        with self._lock:
            self._remembered.pop(port.board, None)
            key = (port.device, port.serial_number or "")
            if key not in self._seen:
                self._seen[key] = _Seen(port=port, since=self._clock())
            for seen in self._seen.values():
                if seen.port.board == port.board:
                    seen.probed = True

    def _compare(self, ports: Iterable[Port]) -> Diff:
        diff = Diff()
        now = self._clock()
        current = {(p.device, p.serial_number or ""): p for p in ports}
        boards_now = {p.board for p in current.values()}
        with self._lock:
            gone = [self._seen.pop(key) for key in list(self._seen) if key not in current]
            new: list[Port] = []
            for key, port in current.items():
                if key in self._seen:
                    self._seen[key].port = port
                else:
                    self._seen[key] = _Seen(port=port, since=now)
                    new.append(port)
        for seen in gone:
            if seen.port.board not in boards_now:   # not merely another name for the same board
                self._vanished(seen.port, now, diff)
        for port in new:
            self._appeared(port, now, diff)
        return diff

    def _setting(self, robot: StoredRobot, port: Port) -> str | None:
        if robot.devices is None:
            return None
        return self.robots.store.board_of(robot.id, port.serial_number, port.location)

    def _vanished(self, port: Port, now: int, diff: Diff) -> None:
        robot = self.robots.store.find_usb(port.serial_number, port.location)
        if robot is None:
            return
        setting = self._setting(robot, port)
        was = self.robots.is_connected(robot.id)
        if robot.devices is not None:
            if setting is None or not self.robots.board_connected(robot.id, setting):
                return
        elif not was:
            return
        self.robots.set_connected(robot.id, False, setting)
        self.robots.set_busy(robot.id, False, setting)
        self.robots.set_denied(robot.id, False, setting)
        if not self._update(robot.id, last_seen_at=now):
            return
        where = f" ({setting})" if setting is not None else ""
        log.info("robot %s (%s) is gone from %s%s", robot.id, robot.type, port.device, where)
        if not was:
            self.robots.refresh(robot.id)
            return
        self.robots.lost(robot.id)
        diff.lost.append(robot.id)

    def _update(self, robot_id: str, **changes: Any) -> bool:
        """False when the robot is gone or a value is bad.

        A failed write of ``robots.json`` is only logged: it must never keep a ``lost`` or a run's stop from happening.
        """
        try:
            self.robots.store.update(robot_id, **changes)
        except (KeyError, ValueError):
            return False
        except OSError as exc:
            log.warning("could not save robots.json after a change to %s: %s", robot_id, exc)
        return True

    def _appeared(self, port: Port, now: int, diff: Diff) -> None:
        robot = self.robots.store.find_usb(port.serial_number, port.location)
        if robot is None:
            return
        setting = self._setting(robot, port)
        if robot.devices is not None and setting is None:
            return
        changes: dict[str, Any] = {"last_seen_at": now}
        if setting is not None:
            devices = [dict(entry) for entry in robot.devices or ()]
            for entry in devices:
                if entry["setting"] == setting and entry.get("port") != port.device:
                    entry["port"] = port.device
                    changes["devices"] = devices
                    log.info("robot %s's %s is now on %s", robot.id, setting, port.device)
        elif robot.port != port.device:
            changes["port"] = port.device
            log.info("robot %s is now on %s", robot.id, port.device)
        if not self._update(robot.id, **changes):
            return
        self.robots.set_connected(robot.id, True, setting)
        if self.robots.refresh(robot.id):
            diff.changed.append(robot.id)

    def _due(self) -> list[_Seen]:
        now = self._clock()
        due: list[_Seen] = []
        with self._lock:
            candidates = sorted(
                (s for s in self._seen.values() if not s.probed and s.port.device not in self._workers),
                key=lambda s: s.port.device,
            )
            for seen in candidates:
                if now - seen.since < self._settle_ms or now < seen.retry_at:
                    continue
                if seen.denied:
                    continue
                if seen.refused:
                    seen.retry_at = seen.since + NOT_READY_MS
                    continue
                if self._never_now_locked(seen.port):
                    seen.probed = True
                    continue
                robot = self.robots.store.find_usb(seen.port.serial_number, seen.port.location)
                if self._busy_check(seen.port.device):
                    seen.retry_at = now + round(BUSY_RETRY_S * 1000)
                    if robot is not None:
                        self.robots.set_busy(robot.id, True, self._setting(robot, seen.port))
                        self.robots.refresh(robot.id)
                    log.debug("%s is busy; not probing it now", seen.port.device)
                    continue
                due.append(seen)
        return due

    def _never_now_locked(self, port: Port) -> bool:
        """Called with the lock held."""
        if not port.auto:
            return True                     # a generic chip: only when the user asks
        if port.board in self._remembered:
            return True
        robot = self.robots.store.find_usb(port.serial_number, port.location)
        if robot is None:
            return False
        if robot.role_source != "probe":
            return True
        return self.robots.serve_use(robot.id) is not None   # serve drives it: it is what it was

    def _start_probe(self, seen: _Seen) -> None:
        device = seen.port.device
        with self._lock:
            if device in self._workers:
                return
            worker = threading.Thread(target=self._probe_one, args=(seen,), daemon=True, name="serve-usb-probe")
            self._workers[device] = worker
        worker.start()

    def _probe_one(self, seen: _Seen) -> Diff:
        port = seen.port
        diff = Diff()
        try:
            result = self._timed_probe(port)
            if result is not None:
                self._apply(seen, result, diff)
        except Exception:  # noqa: BLE001 — a worker must end, whatever happens
            log.exception("probing %s failed", port.device)
            seen.probed = True
        finally:
            with self._lock:
                if self._workers.get(port.device) is threading.current_thread():
                    del self._workers[port.device]
        return diff

    def _timed_probe(self, port: Port) -> ProbeResult | None:
        seen_key = (port.device, port.serial_number or "")
        started = time.monotonic()
        try:
            with self.robots.port_lock(port.device):
                result = self._probe(port.device)
        except PortBusy:
            self._mark(seen_key, retry_at=self._clock() + round(BUSY_RETRY_S * 1000))
            log.debug("%s was busy when probed; trying again later", port.device)
            return None
        except PortDenied as exc:
            now = self._clock()
            with self._lock:
                current = self._seen.get(seen_key)
            if current is not None and is_young(current.since, now):
                retry_at = current.since + NOT_READY_MS
            else:
                retry_at = now + round(BUSY_RETRY_S * 1000)
            self._mark(seen_key, retry_at=retry_at)
            log.debug("%s refused the probe's open (%s); looking again later", port.device, exc)
            return None
        except PortGone:
            self._mark(seen_key, probed=True)
            return None
        except PortError as exc:
            self._mark(seen_key, probed=True)
            log.warning("could not probe %s: %s", port.device, exc)
            return None
        elapsed = time.monotonic() - started
        if elapsed > self.probe_timeout:
            log.warning("probing %s took %.0f ms (budget %.0f ms)", port.device, elapsed * 1000,
                        self.probe_timeout * 1000)
        return result

    def _mark(self, key: tuple[str, str], *, probed: bool | None = None, retry_at: int | None = None) -> None:
        with self._lock:
            seen = self._seen.get(key)
            if seen is None:
                return
            if probed is not None:
                seen.probed = probed
            if retry_at is not None:
                seen.retry_at = retry_at

    def _apply(self, seen: _Seen, result: ProbeResult, diff: Diff) -> None:
        port = seen.port
        key = (port.device, port.serial_number or "")
        with self._lock:
            if self._seen.get(key) is not seen:
                return
            seen.probed = True
            if result.ok is not True:
                now = self._clock()
                if result.reason == "no_answer" and not seen.asked_again and now - seen.since < NO_ANSWER_WINDOW_MS:
                    # Another program, such as ModemManager on Linux, may have been probing it at the same moment.
                    seen.asked_again = True
                    seen.probed = False
                    seen.retry_at = now + NO_ANSWER_RETRY_MS
                    log.info("%s did not answer just after it was plugged in; asking once more in %d s",
                             port.device, NO_ANSWER_RETRY_MS // 1000)
                    return
                if result.reason in REMEMBERED:
                    self._remembered[port.board] = str(result.reason)
                log.info("%s is not an SO-101 that answers (%s)", port.device, result.reason)
                return
        now = self._clock()
        robot = self.robots.store.find_usb(port.serial_number, port.location)
        if robot is None:
            self._found(port, result, now, diff)
        elif robot.role_source == "probe" and robot.devices is None:
            self._probed_again(robot, port, result, now, diff)

    def _found(self, port: Port, result: ProbeResult, now: int, diff: Diff) -> None:
        try:
            robot_id = usb_robot_id(port.serial_number, port.location)
        except ValueError:
            log.warning("%s answered like an SO-101, but its board has no serial number or place", port.device)
            return
        if robot_id in self.robots.store:
            log.warning("%s answered like an SO-101, but the id %s is taken", port.device, robot_id)
            return
        robot_type = result.type or so101.FOLLOWER_TYPE     # unsure: a follower until the user says
        holding = any(m.torque for m in result.motors)
        robot = StoredRobot(
            id=robot_id, type=robot_type, name=default_robot_name(robot_type), via="usb",
            usb=port.usb(), port=port.device, role_source="probe", detection=detection(port, result),
            state="holding" if holding else "rest", state_since=now, added_at=now, last_seen_at=now,
        )
        try:
            self.robots.store.put(robot)
        except OSError as exc:
            log.warning("could not save robots.json after finding %s: %s", robot_id, exc)
        self.robots.set_connected(robot_id, True)
        self.robots.publish("found", robot)
        log.info("found %s on %s (%s by %s)", robot_id, port.device, result.role, result.rule)
        diff.found.append(robot_id)

    def _probed_again(self, robot: StoredRobot, port: Port, result: ProbeResult, now: int, diff: Diff) -> None:
        changes: dict[str, Any] = {
            "port": port.device, "usb": port.usb(), "detection": detection(port, result), "last_seen_at": now,
        }
        if result.type is not None and result.type != robot.type and result.rule == "torque":
            # Never retype on torque alone: a leader driven as a follower would move. The user is asked.
            changes["detection"] = {**changes["detection"], "role": "unsure", "rule": None}
            log.info("robot %s holds with torque on, which alone does not say its role; asking", robot.id)
        elif result.type is not None and result.type != robot.type:
            # Ids follow the board, so the board is on another arm now: the motors win over the old guess.
            changes["type"] = result.type
            if robot.name == default_robot_name(robot.type):
                changes["name"] = default_robot_name(result.type)
            log.info("robot %s now reads as %s (%s)", robot.id, result.type, result.rule)
        if robot.state == "rest" and any(m.torque for m in result.motors):
            # A probe only ever moves the stored state towards holding.
            changes["state"] = "holding"
            changes["state_since"] = now
            log.info("robot %s is holding with torque on", robot.id)
        if not self._update(robot.id, **changes):
            return
        self.robots.set_connected(robot.id, True)
        if self.robots.refresh(robot.id):
            diff.changed.append(robot.id)

    def _check_access(self) -> None:
        """Read every listed port's access without opening it.

        A port refused in its first second is not ready yet: udev's rule and ACL land a moment after pyserial
        lists a new ``ttyACM``.
        """
        now = self._clock()
        with self._lock:
            seens = list(self._seen.values())
        for seen in seens:
            refused = self._access_check(seen.port.device) == DENIED
            denied = refused and not is_young(seen.since, now)
            with self._lock:
                was = seen.denied
                seen.refused = refused
                seen.denied = denied
                if was and not denied:
                    seen.retry_at = 0
            if denied and not was:
                log.warning("%s: this account may not open it. %s", seen.port.device,
                            fix_words(access_fix(seen.port.device)))
            elif was and not denied:
                log.info("%s: this account may open it now", seen.port.device)
            robot = self.robots.store.find_usb(seen.port.serial_number, seen.port.location)
            if robot is None:
                continue
            setting = self._setting(robot, seen.port)
            if robot.devices is not None and setting is None:
                continue
            if self.robots.set_denied(robot.id, denied, setting):
                self.robots.refresh(robot.id)

    def _check_busy(self) -> None:
        """Every ``busy_interval``: does another program hold a saved robot's port?

        Only ``known.auto`` ports are opened: an open raises DTR, which can reset a controller on the board.
        """
        now = self._clock()
        if self._busy_checked_at is not None and now - self._busy_checked_at < self._busy_interval_ms:
            return
        self._busy_checked_at = now
        with self._lock:
            present = {s.port.board: s.port for s in self._seen.values()}
            refused = {s.port.board for s in self._seen.values() if s.refused}
            probing = set(self._workers)
        for robot in self.robots.store.list():
            if robot.via != "usb" or not self.robots.is_connected(robot.id):
                continue
            if robot.devices is None:
                boards = [(None, robot.usb or {}, robot.port)]
            else:
                boards = [(str(d["setting"]), d.get("usb") or {}, d.get("port")) for d in robot.devices]
            checked = False
            for setting, usb, device in boards:
                board = board_key(usb.get("serial_number"), usb.get("location"), device or "")
                port = present.get(board)
                if port is None or not port.auto or port.device in probing:
                    continue
                if board in refused:
                    self.robots.set_busy(robot.id, False, setting)
                    continue
                if self.robots.serve_use(robot.id) is not None:
                    busy = False            # serve's own run or job holds it: that is not "another program"
                else:
                    lock = self.robots.port_lock(port.device)
                    if not lock.acquire(blocking=False):
                        continue
                    try:
                        busy = self._busy_check(port.device)
                    finally:
                        lock.release()
                self.robots.set_busy(robot.id, busy, setting)
                checked = True
            if checked:
                self.robots.refresh(robot.id)


__all__ = [
    "BUSY_INTERVAL_S",
    "INTERVAL_S",
    "MIN_WAIT_S",
    "PROBE_TIMEOUT_S",
    "REMEMBERED",
    "SETTLE_S",
    "Diff",
    "UsbWatcher",
    "detection",
]

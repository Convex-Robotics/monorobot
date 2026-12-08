"""A run's log, telemetry and health on the events stream, as three volatile topics.

Telemetry is read with one ``zmq.SUB`` per robot, never on the driver's command socket: the driver's
watchdog must see nothing from serve.
"""

from __future__ import annotations

import collections
import errno
import logging
import math
import os
import queue
import re
import stat
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

from monorobot.detect.types import robot_type
from monorobot.hal.rpc_protocol import decode_telemetry
from monorobot.redact import redact
from monorobot.serve.api import ApiError
from monorobot.serve.events import EventBus, now_ms
from monorobot.serve.run_plan import MAIN, runs_dir
from monorobot.serve.runs import LOG_LINE_RE, MAX_LINE, OK, SERVE_LOGGER, STOP
from monorobot.serve.topics import run_health, run_log, run_telemetry

if TYPE_CHECKING:
    import zmq

    from monorobot.serve.runs import Run, RunManager

log = logging.getLogger("monorobot.serve")

TICK_S = 0.05
LOG_BATCH_MS = 100
LOG_RING = 2000
MAX_BATCH_LINES = 500
MAX_DRAIN = 10_000
TAIL_DEFAULT = 500
TAIL_MAX = 2000
KEEP_ENDED = 8
TELEMETRY_HZ = 15.0
HEALTH_EVERY_MS = 2000
RECV_TIMEOUT_MS = 200
READER_JOIN_S = 1.0
MAX_VALUES = 64
MAX_EXTRA = 16
MAX_EXTRA_KEY = 64
MAX_DEVICES = 16
MAX_DEVICE_NAME = 64
MAX_TS_S = 1e11
TAIL_BLOCK = 64 * 1024
MAX_TAIL_BYTES = TAIL_MAX * (MAX_LINE + 64)

_LINE_RE = LOG_LINE_RE
SERVE_LEVELS = (OK, STOP)
PLAIN_LEVEL = "INFO"
_ENDPOINT_RE = re.compile(r"tcp://127\.0\.0\.1:[0-9]{1,5}|ipc:///[^\s\x00]{1,200}")
_RUN_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")


class ParsedLine(NamedTuple):
    stamp: str | None
    level: str
    logger: str
    text: str


def parse_line(line: str) -> ParsedLine:
    """Only a line from logger ``serve`` may carry the levels OK and STOP: any other reads as plain text."""
    found = _LINE_RE.fullmatch(line)
    if found is not None:
        stamp, level, logger, text = found.groups()
        if _may_carry_level(level, logger):
            return ParsedLine(stamp, level, logger, text)
    return ParsedLine(None, PLAIN_LEVEL, "", line)


def _may_carry_level(level: str, logger: str) -> bool:
    return level not in SERVE_LEVELS or logger == SERVE_LOGGER


def stamp_ms(stamp: str) -> int | None:
    whole, _, fraction = stamp.replace(".", ",").partition(",")
    try:
        seconds = time.mktime(time.strptime(whole, "%Y-%m-%d %H:%M:%S"))
    except (ValueError, OverflowError):
        return None
    return int(seconds) * 1000 + (int((fraction + "000")[:3]) if fraction else 0)


def log_line(ts: int, line: str) -> dict[str, Any]:
    parsed = parse_line(line)
    return {"ts": ts, "level": parsed.level, "logger": parsed.logger, "text": parsed.text}


class RunLog:
    def __init__(self, keep: int = LOG_RING) -> None:
        self._lock = threading.Lock()
        self._ring: collections.deque[dict[str, Any]] = collections.deque(maxlen=keep)
        self._pending: list[dict[str, Any]] = []
        self._total = 0
        self._sent_at: int | None = None

    def add(self, line: dict[str, Any]) -> None:
        with self._lock:
            self._ring.append(line)
            self._pending.append(line)
            self._total += 1

    def take(self, now: int, *, force: bool = False) -> list[dict[str, Any]]:
        with self._lock:
            if not self._pending:
                return []
            if not force and self._sent_at is not None and now - self._sent_at < LOG_BATCH_MS:
                return []
            batch, self._pending = self._pending, []
            self._sent_at = now
            return batch

    def tail(self, count: int) -> tuple[list[dict[str, Any]], int]:
        with self._lock:
            lines = list(self._ring)
            return lines[max(0, len(lines) - count):], self._total


def read_log_file(path: Path, count: int) -> dict[str, Any]:
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError as exc:
        if exc.errno in (errno.ENOENT, errno.ELOOP, errno.ENOTDIR):
            raise ApiError(404, "not_found", "That run is gone.", f"no run {path.name.removesuffix('.log')}") from exc
        raise
    with os.fdopen(fd, "rb") as file:
        info = os.fstat(file.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ApiError(404, "not_found", "That run is gone.", f"no run {path.name.removesuffix('.log')}")
        total = _count_lines(file, info.st_size)
        raws = _last_lines(file, info.st_size, count)
    parsed = [parse_line(redact(raw.decode("utf-8", "replace").rstrip("\r"))[:MAX_LINE]) for raw in raws]
    stamps = [stamp_ms(p.stamp) if p.stamp is not None else None for p in parsed]
    ts = next((s for s in stamps if s is not None), int(info.st_mtime * 1000))
    lines: list[dict[str, Any]] = []
    for line, stamp in zip(parsed, stamps, strict=True):
        ts = stamp if stamp is not None else ts
        lines.append({"ts": ts, "level": line.level, "logger": line.logger, "text": line.text})
    return {"lines": lines, "total": total, "truncated": total > len(lines)}


def _count_lines(file: Any, size: int) -> int:
    count = 0
    last = b""
    file.seek(0)
    while chunk := file.read(1024 * 1024):
        count += chunk.count(b"\n")
        last = chunk[-1:]
    return count + (1 if size and last != b"\n" else 0)


def _last_lines(file: Any, size: int, count: int) -> list[bytes]:
    end, data = size, b""
    while end > 0 and data.count(b"\n") <= count and len(data) < MAX_TAIL_BYTES:
        start = max(0, end - TAIL_BLOCK)
        file.seek(start)
        data = file.read(end - start) + data
        end = start
    lines = data.split(b"\n")
    if lines and lines[-1] == b"":
        lines.pop()
    first_may_be_partial = end > 0
    if first_may_be_partial and lines:
        lines = lines[1:]
    return lines[max(0, len(lines) - count):]


@dataclass(frozen=True)
class RobotShape:
    """A leader counts as having a gripper: its trigger is what the follower's gripper copies."""

    names: tuple[str, ...] | None
    gripper: bool


def robot_shape(slug: str) -> RobotShape:
    found = robot_type(slug)
    if found is None:
        return RobotShape(names=None, gripper=True)
    return RobotShape(names=found.joints, gripper="gripper" in found.capabilities or found.role == "leader")


def _number(value: Any) -> float | None:
    """A finite number, or None: JSON has no NaN or infinity."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _vector(value: Any, digits: int, size: int | None = None) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or not value or len(value) > MAX_VALUES:
        return None
    if size is not None and len(value) != size:
        return None
    numbers = [_number(v) for v in value]
    if any(n is None for n in numbers):
        return None
    return [round(n, digits) for n in numbers if n is not None]


def clean_extra(value: Any) -> dict[str, float] | None:
    if not isinstance(value, Mapping):
        return None
    out: dict[str, float] = {}
    for key, raw in value.items():
        number = _number(raw)
        if isinstance(key, str) and 0 < len(key) <= MAX_EXTRA_KEY and number is not None:
            out[key] = round(number, 2)
            if len(out) >= MAX_EXTRA:
                break
    return out or None


def telemetry(
    frame: Mapping[str, Any],
    *,
    run_id: str,
    robot_id: str,
    role: str,
    shape: RobotShape,
    extra: dict[str, float] | None,
    now: int,
) -> dict[str, Any]:
    raw = frame.get("joints")
    values = list(raw[:MAX_VALUES]) if isinstance(raw, (list, tuple)) else []
    names = shape.names if shape.names is not None else tuple(f"joint_{n + 1}" for n in range(len(values)))
    joints: list[dict[str, Any]] = []
    for name, value in zip(names, values, strict=False):
        rad = _number(value)
        # math.degrees of a huge angle overflows to infinity.
        deg = _number(math.degrees(rad)) if rad is not None else None
        joints.append({"name": name, "deg": None if deg is None else round(deg, 2)})
    gripper = frame.get("gripper")
    if gripper is None and len(values) > len(names):
        gripper = values[len(names)]
    closed = _number(gripper)
    open_pct = None
    if shape.gripper and closed is not None:
        open_pct = round((1.0 - min(1.0, max(0.0, closed))) * 100.0, 1)
    seconds = _number(frame.get("ts"))
    battery = _number(frame.get("battery_pct"))
    return {
        "run_id": run_id, "robot_id": robot_id, "role": role,
        "ts": int(seconds * 1000) if seconds is not None and 0 < seconds < MAX_TS_S else now,
        "joints": joints,
        "gripper_open_pct": open_pct,
        "is_moving": frame.get("is_moving") is True,
        "pose": _vector(frame.get("pose"), 4, size=7),
        "base_velocity": _vector(frame.get("base_velocity"), 4),
        "imu": _vector(frame.get("imu"), 4),
        "battery_pct": None if battery is None else round(battery, 1),
        "extra": dict(extra) if extra else None,
    }


class Throttle:
    def __init__(self, hz: float = TELEMETRY_HZ) -> None:
        self.period = 1.0 / hz
        self._last: float | None = None

    def ready(self, now: float) -> bool:
        if self._last is not None and now - self._last < self.period:
            return False
        self._last = now
        return True


def local_endpoint(value: Any) -> str | None:
    return value if isinstance(value, str) and _ENDPOINT_RE.fullmatch(value) else None


class TelemetryReader:
    def __init__(
        self,
        *,
        bus: EventBus,
        run_id: str,
        robot_id: str,
        role: str,
        shape: RobotShape,
        endpoint: str,
        clock_ms: Callable[[], int],
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self.run_id = run_id
        self.robot_id = robot_id
        self.role = role
        self.shape = shape
        self.endpoint = endpoint
        self.received_at: int | None = None
        self.frames = 0
        self.bad = 0
        self._bus = bus
        self._clock_ms = clock_ms
        self._monotonic = monotonic
        self._extra: dict[str, float] | None = None
        self._throttle = Throttle()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, context: zmq.Context) -> None:
        self._thread = threading.Thread(
            target=self._read, args=(context,), daemon=True, name=f"serve-run-{self.run_id}-telemetry-{self.role}",
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def join(self, timeout: float) -> bool:
        if self._thread is not None:
            self._thread.join(timeout)
        return not self.alive

    def _read(self, context: zmq.Context) -> None:
        import zmq

        sock = context.socket(zmq.SUB)
        try:
            sock.setsockopt(zmq.LINGER, 0)
            sock.setsockopt(zmq.RCVTIMEO, RECV_TIMEOUT_MS)
            sock.setsockopt(zmq.CONFLATE, 1)
            sock.setsockopt(zmq.SUBSCRIBE, b"")
            sock.connect(self.endpoint)
            while not self._stop.is_set():
                try:
                    payload = sock.recv()
                except zmq.Again:
                    continue
                self.frame(payload)
        except zmq.ZMQError as exc:
            if not self._stop.is_set():
                log.warning("run %s: the %s telemetry reader stopped: %s", self.run_id, self.role, exc)
        finally:
            sock.close(linger=0)

    def frame(self, payload: bytes) -> dict[str, Any] | None:
        try:
            frame = decode_telemetry(payload)
        except Exception:  # noqa: BLE001 - a frame that can't be read is skipped, whatever is wrong with it
            frame = None
        if not isinstance(frame, dict):
            self.bad += 1
            if self.bad == 1:
                log.warning("run %s: a %s telemetry frame could not be read", self.run_id, self.role)
            return None
        now = self._clock_ms()
        self.frames += 1
        self.received_at = now
        extra = clean_extra(frame.get("extra"))
        if extra is not None:
            self._extra = extra
        if not self._throttle.ready(self._monotonic()):
            return None
        try:
            data = telemetry(frame, run_id=self.run_id, robot_id=self.robot_id, role=self.role, shape=self.shape,
                             extra=self._extra, now=now)
        except Exception:  # noqa: BLE001 - a frame no one foresaw is skipped; the reader goes on
            log.exception("run %s: a %s telemetry frame could not be converted", self.run_id, self.role)
            return None
        self._bus.publish(run_telemetry(self.run_id), data)
        return data


def process_alive(pid: int) -> bool:
    """Signal 0 sends nothing: it only checks that the process exists."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True                    # it exists, run by someone else
    except OSError:
        return False
    return True


def _pid(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


@dataclass
class _Robot:
    role: str
    pid: int | None
    reader: TelemetryReader | None


@dataclass
class _Follow:
    run: Run
    log: RunLog = field(default_factory=RunLog)
    robots: list[_Robot] = field(default_factory=list)
    devices: list[tuple[str, int | None]] = field(default_factory=list)
    health_key: tuple[Any, ...] | None = None
    health_at: int | None = None

    def readers(self) -> list[TelemetryReader]:
        return [robot.reader for robot in self.robots if robot.reader is not None]


class RunStreams:
    def __init__(
        self,
        bus: EventBus,
        runs: RunManager | None = None,
        *,
        clock_ms: Callable[[], int] = now_ms,
        tick_s: float = TICK_S,
        alive: Callable[[int], bool] = process_alive,
    ) -> None:
        self._bus = bus
        self._clock_ms = clock_ms
        self._tick_s = tick_s
        self._alive = alive
        self._lock = threading.Lock()
        self._live: dict[str, _Follow] = {}
        self._ended: collections.OrderedDict[str, tuple[RunLog, Run]] = collections.OrderedDict()
        self._readers: list[TelemetryReader] = []
        self._context: zmq.Context | None = None
        self._stopped = threading.Event()
        self._thread: threading.Thread | None = None
        if runs is not None:
            runs.on_start(self.track)
            runs.on_report(self.reported)
            runs.on_end(self.ended)


    def start(self) -> None:
        self._thread = threading.Thread(target=self._beat, daemon=True, name="serve-run-streams")
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        self._stopped.set()
        if self._thread is not None:
            self._thread.join(timeout)
        self.pump(force=True)
        with self._lock:
            readers, self._readers = list(self._readers), []
            context, self._context = self._context, None
        for reader in readers:
            reader.stop()
        stuck = [reader for reader in readers if not reader.join(READER_JOIN_S)]
        if context is not None:
            if stuck:
                log.warning("%d telemetry readers did not stop", len(stuck))
            else:
                context.term()

    def _beat(self) -> None:
        while not self._stopped.wait(self._tick_s):
            try:
                self.pump()
            except Exception:  # noqa: BLE001 - one bad beat must not end the logs of every run
                log.exception("publishing the runs' logs and health failed")


    def track(self, run: Run) -> None:
        self._follow(run)

    def reported(self, run: Run, report: Mapping[str, Any]) -> None:
        follow = self._follow(run)
        plan = run.plan
        entries: list[tuple[str, Any, Any]] = [(MAIN, report.get("robot"), plan.robot)]
        peers = report.get("peers")
        for name, robot in plan.peers.items():
            entries.append((name, peers.get(name) if isinstance(peers, Mapping) else None, robot))
        robots: list[_Robot] = []
        for role, entry, robot in entries:
            if not isinstance(entry, Mapping):
                continue
            reader = None
            endpoint = entry.get("tel")
            if local_endpoint(endpoint) is not None:
                reader = TelemetryReader(
                    bus=self._bus, run_id=run.id, robot_id=robot.robot_id, role=role,
                    shape=robot_shape(robot.type), endpoint=endpoint, clock_ms=self._clock_ms,
                )
            elif endpoint is not None:
                log.warning("run %s: no telemetry for %s: its endpoint is not on this computer", run.id, role)
            robots.append(_Robot(role=role, pid=_pid(entry.get("pid")), reader=reader))
        devices: list[tuple[str, int | None]] = []
        found = report.get("devices")
        for name, device in list(found.items())[:MAX_DEVICES] if isinstance(found, Mapping) else []:
            if isinstance(name, str) and 0 < len(name) <= MAX_DEVICE_NAME and name.isprintable():
                devices.append((name, _pid(device.get("pid")) if isinstance(device, Mapping) else None))
        starting = [robot.reader for robot in robots if robot.reader is not None]
        if starting:
            import zmq
        with self._lock:
            if self._stopped.is_set() or run.ended.is_set():
                return
            replaced = follow.readers()
            follow.robots, follow.devices = robots, devices
            if starting and self._context is None:
                self._context = zmq.Context()
            context = self._context
            self._readers.extend(starting)
        for reader in replaced:
            reader.stop()
        for reader in starting:
            reader.start(context)

    def ended(self, run: Run) -> None:
        with self._lock:
            follow = self._live.get(run.id)
        if follow is not None:
            for reader in follow.readers():
                reader.stop()

    def _follow(self, run: Run) -> _Follow:
        with self._lock:
            follow = self._live.get(run.id)
            if follow is None:
                follow = self._live[run.id] = _Follow(run=run)
            return follow


    def pump(self, now: int | None = None, *, force: bool = False) -> None:
        now = self._clock_ms() if now is None else now
        with self._lock:
            follows = list(self._live.values())
            late = [held for held in self._ended.values() if not held[1].lines.empty()]
        for run_log_, run in late:
            self._pump_log(run, run_log_, now, force=True)
        for follow in follows:
            # Read before the lines are drained: the run's last line came before its end.
            done = follow.run.ended.is_set()
            self._pump_log(follow.run, follow.log, now, force=force or done)
            if done:
                self._retire(follow)
            else:
                self._pump_health(follow, now)

    def _pump_log(self, run: Run, run_log_: RunLog, now: int, *, force: bool) -> None:
        for _ in range(MAX_DRAIN):
            try:
                ms, text = run.lines.get_nowait()
            except queue.Empty:
                break
            run_log_.add(log_line(ms, text))
        batch = run_log_.take(now, force=force)
        for first in range(0, len(batch), MAX_BATCH_LINES):
            self._bus.publish(run_log(run.id), {"lines": batch[first:first + MAX_BATCH_LINES]})

    def _pump_health(self, follow: _Follow, now: int) -> None:
        health = self.health(follow.run.id, now)
        if health is None:
            return
        key = tuple(
            (p["role"], p["pid"], p["alive"], p.get("telemetry_age_ms", 0) is None) for p in health["processes"]
        )
        if key == follow.health_key and follow.health_at is not None and now - follow.health_at < HEALTH_EVERY_MS:
            return
        follow.health_key, follow.health_at = key, now
        self._bus.publish(run_health(follow.run.id), health)

    def _retire(self, follow: _Follow) -> None:
        run = follow.run
        for reader in follow.readers():
            reader.stop()
        with self._lock:
            self._live.pop(run.id, None)
            self._readers = [reader for reader in self._readers if reader.alive]
            self._ended[run.id] = (follow.log, run)
            while len(self._ended) > KEEP_ENDED:
                self._ended.popitem(last=False)


    def health(self, run_id: str, now: int | None = None) -> dict[str, Any] | None:
        with self._lock:
            follow = self._live.get(run_id)
            robots = list(follow.robots) if follow is not None else []
            devices = list(follow.devices) if follow is not None else []
        if follow is None or follow.run.pid is None:
            return None
        run = follow.run
        now = self._clock_ms() if now is None else now
        app_pid = run.pid
        app_alive = not run.exited.is_set() and self._alive(app_pid)
        processes: list[dict[str, Any]] = [{"role": "app", "pid": app_pid, "alive": app_alive}]
        for robot in robots:
            seen = robot.reader.received_at if robot.reader is not None else None
            processes.append({
                "role": robot.role, "pid": robot.pid,
                "alive": self._alive(robot.pid) if robot.pid is not None else app_alive,
                "telemetry_age_ms": None if seen is None else max(0, now - seen),
            })
        for name, pid in devices:
            processes.append({
                "role": f"device:{name}", "pid": pid, "alive": self._alive(pid) if pid is not None else app_alive,
            })
        return {"run_id": run.id, "processes": processes}

    def log_tail(self, run_id: str, count: int = TAIL_DEFAULT) -> dict[str, Any]:
        if not _RUN_ID_RE.fullmatch(run_id):
            raise ApiError(404, "not_found", "That run is gone.", "no such run")
        count = max(1, min(count, TAIL_MAX))
        with self._lock:
            follow = self._live.get(run_id)
            held = (follow.log, follow.run) if follow is not None else self._ended.get(run_id)
        if held is None:
            return read_log_file(runs_dir() / f"{run_id}.log", count)
        run_log_, run = held
        lines, total = run_log_.tail(count)
        total += run.dropped
        return {"lines": lines, "total": total, "truncated": total > len(lines)}

    def readers(self) -> list[TelemetryReader]:
        with self._lock:
            return list(self._readers)


__all__ = [
    "LOG_BATCH_MS",
    "TAIL_DEFAULT",
    "TAIL_MAX",
    "TELEMETRY_HZ",
    "ParsedLine",
    "RobotShape",
    "RunLog",
    "RunStreams",
    "TelemetryReader",
    "Throttle",
    "clean_extra",
    "local_endpoint",
    "log_line",
    "parse_line",
    "process_alive",
    "read_log_file",
    "robot_shape",
    "stamp_ms",
    "telemetry",
]

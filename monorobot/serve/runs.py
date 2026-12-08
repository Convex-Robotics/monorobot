"""Runs: an app started on a robot, from ``POST /v0/runs`` to its end.

A robot's stored state is pessimistic: one that may hold is stored ``holding``, and only a confirmed rest writes
``rest``.
"""

from __future__ import annotations

import collections
import contextlib
import json
import logging
import os
import queue
import re
import signal
import subprocess
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, NamedTuple

from monorobot import proc
from monorobot.cancel import JobCancelled
from monorobot.fileio import write_private_atomic
from monorobot.hal.hold import HOLD_WORDS, pid_alive
from monorobot.packaging import envs
from monorobot.packaging.install import AppRunningError, app_running
from monorobot.paths import ensure_private_dir
from monorobot.redact import redact
from monorobot.serve.api import ApiError
from monorobot.serve.cameras import stored_slot
from monorobot.serve.deps import ServeDeps
from monorobot.serve.errors import api_error_for
from monorobot.serve.events import EventBus
from monorobot.serve.robots import RobotActivity
from monorobot.serve.role_check import PortChecks
from monorobot.serve.run_plan import (
    DRIVER_READY_TIMEOUT_S,
    MAIN,
    ActiveRun,
    RunPlan,
    check_jobs_again,
    key_env,
    key_line,
    plan_run,
    runs_dir,
    write_run_settings,
)
from monorobot.serve.topics import RUNS
from monorobot.words import on_a_mac

if TYPE_CHECKING:
    from monorobot.serve.jobs import JobManager
    from monorobot.serve.robots import RobotsService

log = logging.getLogger("monorobot.serve")

TOPIC = RUNS
STATES = ("starting", "running", "stopping", "stopped", "exited", "failed")
ACTIVE_STATES = frozenset({"starting", "running", "stopping"})
STARTING_STEPS = ("environment", "connecting")
STOPPED_BY = (
    "esc", "cmd_period", "space", "stop_button", "titlebar", "menu", "tray", "shortcut", "quit", "sleep",
    "session", "other_run", "unplug", "shutdown", "shell_fallback",
)
AFTER = ("holding", "resting", "released", "settled", "hold_unknown")
CAUSES = ("robot_failed", "robot_disconnected", "safety_violation", "app_error", "env_failed", "start_timeout")
RUN_FIELDS = (
    "id", "app", "key", "version", "robot_id", "robot_type", "peers", "cameras", "camera_rule", "cameras_left_out",
    "record_camera", "api_keys", "state", "starting_step",
    "connect_mode", "pid", "pgid", "driver_pids", "started_at", "running_at", "ended_at", "exit_code", "cause",
    "stopped_by", "stopped_at", "after",
)
SUMMARY_FIELDS = (
    "id", "app", "version", "robot_id", "started_at", "running_at", "ended_at", "exit_code", "cause_code",
    "stopped_by",
)

REPORT_SCHEMA = "monorobot-run-report/1"
REPORT_POLL_S = 0.05
REPORT_FOLLOW_S = 0.1
START_MARGIN_S = 10.0
TERM_AFTER_S = 1.0
KILL_AFTER_S = 5.0
READER_JOIN_S = 2.0
# Above the exit deadline of every driver whose app is gone (its disconnect bound plus 5 s).
HAND_OVER_WAIT_S = 30.0
HAND_OVER_POLL_S = 0.1
RING_LINES = 2000
CAUSE_TAIL = 200
LINE_QUEUE_MAX = 10_000
MAX_LINE = 4000
READ_MAX = 64 * 1024
KEEP_FINISHED = 200
HISTORY_DEFAULT = 50
HISTORY_MAX = 200
RECENT = 5
KEEP_DAYS = 7
FALLBACK_WINDOW_MS = 10_000
FALLBACK_WAIT_S = 2.0
INDEX_MAX_LINES = 5000
INDEX_FILE = "index.jsonl"
_OLD_SUFFIXES = (".log", ".report.json", ".end.json", ".binding.yaml", ".input.jsonl")
INPUT_MAX_MESSAGES = 1000

SERVE_LOGGER = "serve"
OK, STOP = "OK", "STOP"
LOG_LINE_RE = re.compile(
    r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}(?:[,.]\d{1,6})?) "
    r"(DEBUG|INFO|WARNING|ERROR|CRITICAL|OK|STOP) (\S+?): (.*)"
)
# Prefixed to an app output line that would read as one of serve's own.
APP_LINE_ESCAPE = " "
SAFETY_MARK = "SafetyViolation"
_HINT_RE = re.compile(r"Likely cause:\s*(.+?)\s*$")
_AFTER_WORDS = {
    "holding": "Holding its position, torque on.",
    "resting": "Resting, torque off.",
    "released": "Released, torque off.",
    "settled": "Settled, motors soft.",
    "hold_unknown": "Its motors don't answer, so whether it holds can't be told: support the arm.",
}
_HAND_OVER_WORDS = {
    "waiting": "Its driver hasn't said yet whether it holds the arm: support the arm until it does.",
    "exited": "Its driver ended without holding the arm.",
    "silent": "Its driver still hasn't said whether it holds the arm: support the arm.",
}
_ON_EXIT_AFTER = {"rest": "resting", "hold": "holding", "release": "released"}
# A driver reports ``unreachable`` when it was to hold but its motors stopped answering (power cut, cable out).
UNREACHABLE = "unreachable"
_END_AFTER = {**_ON_EXIT_AFTER, UNREACHABLE: "hold_unknown"}
END_SCHEMA = "monorobot-run-end/1"
_FOLDED = ("rest", "release")
_MAY_HOLD = ("starting", "up", "hold")
_STOP_EFFECT_AFTER = {"holds": "holding", "released": "released", "settles": "settled", "stops": "resting"}
_STOPPED_HOW = {
    "esc": "with Esc",
    "cmd_period": "with Cmd+period",
    "space": "with Space",
    "stop_button": "with the Stop button",
    "titlebar": "with Stop in the title bar",
    "menu": "with Stop in the menu",
    "tray": "from the menu bar",
    "shortcut": "with the Stop shortcut",
    "quit": "because Robot App Store is quitting",
    "sleep": "because the Mac is going to sleep",
    "session": "because you switched users",
    "other_run": "to run another app",
    "unplug": "because a robot was unplugged",
    "shutdown": "because Robot App Store is closing",
    "shell_fallback": "by Robot App Store when the engine didn't answer",
}
_STOPPED_HOW_ELSEWHERE = {
    "cmd_period": "with Ctrl+period",
    "tray": "from the top bar",
    "sleep": "because the computer is going to sleep",
}


def _stopped_how(source: str | None) -> str:
    if not on_a_mac():
        found = _STOPPED_HOW_ELSEWHERE.get(source or "")
        if found:
            return found
    return _STOPPED_HOW.get(source or "", "")

Listener = Callable[["Run"], None]
ReportListener = Callable[["Run", dict[str, Any]], None]
LatchSender = Callable[[list["Run"]], object]


def _ready_timeout(slug: str) -> float:
    from monorobot.hal.base import RobotBase
    from monorobot.hal.registry import get_adapter_class

    try:
        cls = get_adapter_class(slug)
    except Exception:  # noqa: BLE001 - an adapter this Python can't import still gets the default
        return float(RobotBase.READY_TIMEOUT_S)
    return float(getattr(cls, "READY_TIMEOUT_S", RobotBase.READY_TIMEOUT_S))


def start_timeout_s(plan: RunPlan) -> float:
    """At least every driver's own start wait: the run never gives up on a driver that may still come up."""
    from monorobot.hal.supervisor import DEFAULT_READY_TIMEOUT_S

    floor = float(DRIVER_READY_TIMEOUT_S)
    robots = sum(max(_ready_timeout(robot.type), floor) for robot in plan.robots)
    cameras = max(float(DEFAULT_READY_TIMEOUT_S), floor) * len(plan.cameras)
    return robots + cameras + START_MARGIN_S


def _error(code: str, message: str, detail: str = "", info: dict[str, Any] | None = None) -> dict[str, Any]:
    return ApiError(500, code, message, detail, info).to_dict()["error"]


def cause_of(exit_code: int | None, lines: Iterable[str]) -> dict[str, Any]:
    tail = list(lines)[-CAUSE_TAIL:]
    for line in tail:
        if SAFETY_MARK in line:
            return _error("safety_violation", "The app asked the robot to move past its safe limits, so it stopped.",
                          redact(line.strip())[:MAX_LINE])
    hints = [m.group(1) for line in tail for m in [_HINT_RE.search(line)] if m]
    if hints:
        hint = redact(hints[-1])[:200]
        return _error("robot_failed", "The robot didn't start.", hint, {"hint": hint})
    return _error("app_error", "The app stopped with an error.", f"exit code {exit_code}", {"exit_code": exit_code})


def after_for(robot_kwargs: Mapping[str, Any], stop_effect: str, *, exited: bool) -> str:
    on_exit = robot_kwargs.get("on_exit")
    if exited and isinstance(on_exit, str) and on_exit in _ON_EXIT_AFTER:
        return _ON_EXIT_AFTER[on_exit]
    return _STOP_EFFECT_AFTER.get(stop_effect, "resting")


def read_end(path: Path, roles: Iterable[str]) -> dict[str, str] | None:
    """``{role: what}`` from the run's end file, or None when there is none: then no robot began its start.

    An unreadable file counts every role as ``starting``, since each robot may have come up.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        log.warning("run end file %s can't be read (%s): its robots may have come up", path.name, exc)
        return dict.fromkeys(roles, "starting")
    try:
        data = json.loads(text)
    except ValueError:
        data = None
    robots = data.get("robots") if isinstance(data, dict) and data.get("schema") == END_SCHEMA else None
    if not isinstance(robots, dict):
        log.warning("run end file %s isn't in its shape: its robots may have come up", path.name)
        return dict.fromkeys(roles, "starting")
    return {role: what for role, what in robots.items() if isinstance(role, str) and isinstance(what, str)}


def stored_after(
    robots: Iterable[Any], state: str, *, spawned: bool, ran: bool, ends: Mapping[str, str] | None,
) -> dict[str, str]:
    """Only a confirmed rest writes ``rest``. A robot that holds and came up, or may have, is stored ``holding``."""
    out: dict[str, str] = {}
    if not spawned:
        return out
    for robot in robots:
        seen = (ends or {}).get(robot.role)
        if seen == "hold":
            out[robot.robot_id] = "holding"
        elif seen == UNREACHABLE:
            out[robot.robot_id] = "hold_unknown"
        elif seen in _FOLDED:
            out[robot.robot_id] = "rest"
        elif robot.stop_effect == "holds" and (state == "exited" or ran or seen in _MAY_HOLD):
            out[robot.robot_id] = "holding"
    return out


def after_end(robot: Any, state: str, *, spawned: bool, ran: bool, ends: Mapping[str, str] | None) -> str | None:
    """What the driver reported at the end wins, after a Stop too. None when the robot never came up."""
    if not spawned:
        return None
    seen = (ends or {}).get(robot.role)
    if seen in _END_AFTER:
        return _END_AFTER[seen]
    if state == "exited":
        return "holding" if robot.stop_effect == "holds" else after_for(robot.kwargs, robot.stop_effect, exited=True)
    if ran or seen in _MAY_HOLD:
        return after_for(robot.kwargs, robot.stop_effect, exited=False)
    return None


def stopped_words(source: str | None) -> str:
    how = _stopped_how(source)
    return f"stopped {how}." if how else "stopped."


def _failed_words(run: Run, code: str) -> str:
    app, robot = run.plan.app, run.plan.robot.name
    words = {
        "safety_violation": f"{app} asked {robot} to move past its safe limits, so it stopped.",
        "robot_failed": f"{app} stopped because a robot didn't start.",
        "start_timeout": f"{robot} didn't answer in time, so {app} stopped.",
        "env_failed": f"setting up {app}'s Python environment failed.",
        "robot_disconnected": f"A robot disconnected, so {app} stopped.",
    }
    return words.get(code, f"{app} stopped with an error.")


def claims_serve(line: str) -> bool:
    found = LOG_LINE_RE.fullmatch(line)
    return found is not None and found.group(3) == SERVE_LOGGER


def _left_out_line(left: Any) -> str:
    if left.reason == "unplugged":
        return f"camera {left.role} left out: its camera {left.camera} isn't plugged in"
    return f"camera {left.role} left out: no camera for it"


def _serve_line(level: str, text: str, now: float | None = None) -> str:
    stamp = time.time() if now is None else now
    whole = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(stamp))
    return f"{whole},{int((stamp % 1) * 1000):03d} {level} {SERVE_LOGGER}: {text}"


class ReportKey(NamedTuple):
    inode: int
    mtime_ns: int
    size: int


class StoredBefore(NamedTuple):
    state: str
    state_since: int
    hold_unknown: dict[str, Any] | None
    at_rest: bool = False


class _HeldWords(NamedTuple):
    words: str | None
    driver: int | None


class _StopMark(NamedTuple):
    stop_count: int
    source: str


@dataclass(eq=False)
class Run:
    """Fields change only under the manager's lock."""

    plan: RunPlan
    started_at: int
    state: str = "starting"
    starting_step: str | None = None
    pid: int | None = None
    pgid: int | None = None
    driver_pids: list[int] = field(default_factory=list)
    running_at: int | None = None
    ended_at: int | None = None
    exit_code: int | None = None
    cause: dict[str, Any] | None = None
    stopped_by: str | None = None
    stopped_at: int | None = None
    after: str | None = None
    report: dict[str, Any] | None = None
    report_key: ReportKey | None = None
    stored_before: dict[str, StoredBefore] = field(default_factory=dict)
    stop_requested: bool = False
    lost: str | None = None
    timed_out: bool = False
    ending: bool = False
    process: subprocess.Popen | None = field(default=None, repr=False)
    ring: collections.deque[str] = field(default_factory=lambda: collections.deque(maxlen=RING_LINES), repr=False)
    lines: queue.Queue[tuple[int, str]] = field(default_factory=lambda: queue.Queue(LINE_QUEUE_MAX), repr=False)
    dropped: int = 0
    cancelled: threading.Event = field(default_factory=threading.Event, repr=False)
    exited: threading.Event = field(default_factory=threading.Event, repr=False)
    ended: threading.Event = field(default_factory=threading.Event, repr=False)
    thread: threading.Thread | None = field(default=None, repr=False)
    reader: threading.Thread | None = field(default=None, repr=False)
    app_lock: contextlib.ExitStack | None = field(default=None, repr=False)
    _cancel_hooks: list[Callable[[], None]] = field(default_factory=list, repr=False)
    _out_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _log_fd: int | None = field(default=None, repr=False)
    # API key values, by variable: given to the app's process at its spawn only, then cleared.
    key_env: dict[str, str] = field(default_factory=dict, repr=False)
    input_seq: int = 0

    @property
    def id(self) -> str:
        return self.plan.run_id

    @property
    def active(self) -> bool:
        return self.state in ACTIVE_STATES

    @property
    def robot_ids(self) -> tuple[str, ...]:
        return tuple(robot.robot_id for robot in self.plan.robots)

    def role_of(self, robot_id: str) -> str | None:
        if self.plan.robot.robot_id == robot_id:
            return MAIN
        return next((name for name, peer in self.plan.peers.items() if peer.robot_id == robot_id), None)

    def name_of(self, robot_id: str) -> str:
        return next((robot.name for robot in self.plan.robots if robot.robot_id == robot_id), robot_id)

    def to_dict(self) -> dict[str, Any]:
        """Call with the manager's lock held."""
        plan = self.plan
        return {
            "id": self.id, "app": plan.app, "key": plan.key, "version": plan.version,
            "robot_id": plan.robot.robot_id, "robot_type": plan.robot.type,
            "peers": {name: {"robot_id": peer.robot_id, "type": peer.type} for name, peer in plan.peers.items()},
            "cameras": [{"name": use.camera, "index": use.index, "role": use.device} for use in plan.cameras],
            "camera_rule": plan.camera_rule,
            "cameras_left_out": [left.to_dict() for left in plan.cameras_left_out],
            "record_camera": plan.record.camera if plan.record is not None else None,
            "api_keys": [use.to_dict() for use in plan.api_keys],
            "state": self.state, "starting_step": self.starting_step, "connect_mode": plan.connect_mode,
            "pid": self.pid, "pgid": self.pgid, "driver_pids": list(self.driver_pids),
            "started_at": self.started_at, "running_at": self.running_at, "ended_at": self.ended_at,
            "exit_code": self.exit_code, "cause": json.loads(json.dumps(self.cause)) if self.cause else None,
            "stopped_by": self.stopped_by, "stopped_at": self.stopped_at, "after": self.after,
        }

    def history_entry(self) -> dict[str, Any]:
        plan = self.plan
        return {
            "id": self.id, "app": plan.app, "version": plan.version, "robot_id": plan.robot.robot_id,
            "peers": {name: peer.robot_id for name, peer in plan.peers.items()},
            "started_at": self.started_at, "running_at": self.running_at, "ended_at": self.ended_at,
            "exit_code": self.exit_code, "cause_code": self.cause["code"] if self.cause else None,
            "stopped_by": self.stopped_by,
        }

    def on_cancel(self, fn: Callable[[], None]) -> Callable[[], None]:
        with self._out_lock:
            if not self.cancelled.is_set():
                self._cancel_hooks.append(fn)

                def remove() -> None:
                    with self._out_lock:
                        if fn in self._cancel_hooks:
                            self._cancel_hooks.remove(fn)
                return remove
        _call_quietly(fn, "a cancel hook of an environment build")
        return lambda: None

    def cancel(self) -> None:
        with self._out_lock:
            self.cancelled.set()
            hooks, self._cancel_hooks = self._cancel_hooks, []
        for fn in hooks:
            _call_quietly(fn, "a cancel hook of an environment build")

    def keep(self, text: str, ms: int, *, own: bool = False) -> None:
        """Never blocks on a reader: a full queue drops the line from the queue only. It stays in the log file."""
        line = redact(text.rstrip("\r\n"))
        if len(line) > MAX_LINE:
            line = line[:MAX_LINE] + "..."
        if not own and claims_serve(line):
            line = APP_LINE_ESCAPE + line
        with self._out_lock:
            self.ring.append(line)
            fd = self._log_fd
            if fd is not None:
                try:
                    os.write(fd, (line + "\n").encode("utf-8", "replace"))
                except OSError as exc:
                    log.warning("run %s: could not write its log, so it stops here: %s", self.id, exc)
                    self._close_log_locked()
            elif self.ended.is_set():
                self._append_late(line)
            try:
                self.lines.put_nowait((ms, line))
            except queue.Full:
                self.dropped += 1

    def tail(self) -> list[str]:
        with self._out_lock:
            return list(self.ring)

    def open_log(self) -> None:
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(self.plan.log_path, flags, 0o600)
        with self._out_lock:
            self._log_fd = fd

    def close_log(self) -> None:
        with self._out_lock:
            self._close_log_locked()

    def _append_late(self, line: str) -> None:
        """Call with ``_out_lock`` held."""
        flags = os.O_WRONLY | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(self.plan.log_path, flags)
        except OSError:
            return
        try:
            os.write(fd, (line + "\n").encode("utf-8", "replace"))
        except OSError as exc:
            log.warning("run %s: could not write its log: %s", self.id, exc)
        finally:
            os.close(fd)

    def _close_log_locked(self) -> None:
        if self._log_fd is not None:
            try:
                os.close(self._log_fd)
            except OSError:
                pass
            self._log_fd = None


def _new_input_file(path: Path) -> None:
    ensure_private_dir(path.parent)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        os.fchmod(fd, 0o600)
    finally:
        os.close(fd)


def _append_whole(path: Path, data: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        view = memoryview(data)
        while view:
            view = view[os.write(fd, view):]
    finally:
        os.close(fd)


def _drop_input_file(run: Run) -> None:
    try:
        run.plan.input_path.unlink(missing_ok=True)
    except OSError as exc:
        log.warning("run %s: could not remove its input file: %s", run.id, exc)


def _call_quietly(fn: Callable[..., None], what: str, *args: Any) -> None:
    try:
        fn(*args)
    except Exception:  # noqa: BLE001 - one broken listener must not stop a run's life
        log.exception("%s failed", what)


def _roles(run: Run) -> list[str]:
    return [robot.role for robot in run.plan.robots]


def _taken_since(runs: Mapping[str, Run], run: Run, robot_id: str) -> bool:
    """Whether a run started after ``run`` is active on ``robot_id`` or spawned its app there.

    ``runs`` is the manager's runs in start order, oldest ended ones dropped. Call under the manager's lock."""
    # A run no longer kept is older than every run still kept.
    later = run.id not in runs
    for other in runs.values():
        if other is run:
            later = True
        elif later and robot_id in other.robot_ids and (other.active or other.process is not None):
            return True
    return False


def _env_ready(plan: RunPlan) -> bool:
    return plan.env_state == "ready" and plan.python is not None


def _drivers_to_add(plan: RunPlan) -> list[str]:
    """The run's robot types whose driver the app's environment gets first: a first run on that robot of an app
    whose robots need different drivers."""
    return envs.robots_to_add(plan.app, plan.app_dir, [robot.app_type for robot in plan.robots])


def _read_report(path: Path) -> dict[str, Any] | None:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return None
    try:
        report = json.loads(text)
    except ValueError:
        return None
    if not isinstance(report, dict) or report.get("schema") != REPORT_SCHEMA:
        return None
    return report if isinstance(report.get("robot"), dict) else None


def _report_key(path: Path) -> ReportKey | None:
    try:
        info = os.stat(path)
    except OSError:
        return None
    return ReportKey(info.st_ino, info.st_mtime_ns, info.st_size)


def _pid(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def driver_running(pid: int) -> bool:
    """Whether process ``pid`` runs. A zombie (it exited, its parent hasn't read its status) counts as exited."""
    if not pid_alive(pid):
        return False
    try:
        if os.path.isdir("/proc/self"):
            stat = Path(f"/proc/{pid}/stat").read_text(encoding="ascii", errors="replace")
            return stat.rpartition(")")[2].split()[:1] != ["Z"]
        found = proc.run(["ps", "-o", "stat=", "-p", str(pid)], env=proc.child_env(), timeout=2.0)
    except FileNotFoundError:
        return False                                  # /proc/<pid> went away: it exited
    except (OSError, subprocess.SubprocessError):
        return True                                   # can't tell: signal 0 said it exists
    if found.returncode != 0:
        return pid_alive(pid)                         # ps found nothing: it exited, unless ps itself failed
    return not found.stdout.strip().startswith("Z")


def driver_pids(report: Mapping[str, Any]) -> list[int]:
    found: list[int] = []
    robots = [report.get("robot"), *(dict(report.get("peers") or {})).values()]
    for robot in robots:
        pid = _pid(robot.get("pid")) if isinstance(robot, dict) else None
        if pid is not None and pid not in found:
            found.append(pid)
    return found


class History:
    def __init__(self, path: Path | None = None) -> None:
        self._path = path
        self._lock = threading.Lock()
        self._cache: tuple[tuple[int, int, int], list[dict[str, Any]]] | None = None

    @property
    def path(self) -> Path:
        return self._path if self._path is not None else runs_dir() / INDEX_FILE

    def append(self, entry: Mapping[str, Any]) -> None:
        line = json.dumps(dict(entry), separators=(",", ":"), ensure_ascii=True) + "\n"
        with self._lock:
            ensure_private_dir(self.path.parent)
            fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0), 0o600)
            try:
                os.write(fd, line.encode("ascii"))
            finally:
                os.close(fd)

    def entries(self) -> list[dict[str, Any]]:
        with self._lock:
            try:
                info = os.stat(self.path)
            except OSError:
                return []
            key = (info.st_mtime_ns, info.st_size, info.st_ino)
            if self._cache is None or self._cache[0] != key:
                self._cache = (key, self._parse())
            return [dict(entry) for entry in self._cache[1]]

    def _parse(self) -> list[dict[str, Any]]:
        try:
            text = self.path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return []
        out: list[dict[str, Any]] = []
        for line in text.splitlines():
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            if isinstance(entry, dict) and isinstance(entry.get("id"), str):
                out.append(entry)
        return out

    def replace(self, entry: Mapping[str, Any]) -> bool:
        with self._lock:
            try:
                lines = self.path.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                return False
            for index in range(len(lines) - 1, -1, -1):
                try:
                    old = json.loads(lines[index])
                except ValueError:
                    continue
                if isinstance(old, dict) and old.get("id") == entry.get("id"):
                    lines[index] = json.dumps(dict(entry), separators=(",", ":"), ensure_ascii=True)
                    write_private_atomic(self.path, "".join(line + "\n" for line in lines))
                    self._cache = None
                    return True
            return False

    def trim(self, keep: int = INDEX_MAX_LINES) -> None:
        with self._lock:
            try:
                lines = self.path.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                return
            if len(lines) <= keep:
                return
            write_private_atomic(self.path, "".join(line + "\n" for line in lines[-keep:]))
            self._cache = None


def summary(entry: Mapping[str, Any]) -> dict[str, Any]:
    return {key: entry.get(key) for key in SUMMARY_FIELDS}


def _uses(entry: Mapping[str, Any], robot_id: str) -> bool:
    peers = entry.get("peers")
    return entry.get("robot_id") == robot_id or (isinstance(peers, dict) and robot_id in peers.values())


def _ms_or_none(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def remove_old_files(folder: Path, *, now: float | None = None, days: float = KEEP_DAYS) -> list[str]:
    cutoff = (time.time() if now is None else now) - days * 86400
    removed: list[str] = []
    try:
        entries = list(os.scandir(folder))
    except OSError:
        return removed
    for entry in entries:
        if not entry.name.endswith(_OLD_SUFFIXES):
            continue
        try:
            if entry.is_file(follow_symlinks=False) and entry.stat(follow_symlinks=False).st_mtime < cutoff:
                os.unlink(entry.path)
                removed.append(entry.name)
        except OSError as exc:
            log.warning("could not remove the old run file %s: %s", entry.path, exc)
    return removed


class RunManager:
    """Lock order: the robots' claim, then this manager's lock. Nothing here calls the robots service while it
    holds the manager's lock: that service takes its own lock, then asks ``robot_activity``, which takes this one."""

    def __init__(
        self,
        bus: EventBus,
        *,
        robots: RobotsService,
        jobs: JobManager,
        deps: ServeDeps | None = None,
        env_slot: threading.Semaphore | None = None,
        environ: Mapping[str, str] | None = None,
        camera_slot: Callable[[Mapping[str, Any]], int | None] | None = None,
        camera_answers: Callable[[str, str], Mapping[str, str | None]] | None = None,
    ) -> None:
        self._bus = bus
        self._camera_slot = camera_slot or stored_slot
        self._camera_answers = camera_answers
        self.recorded_cameras: Callable[[], Mapping[int, str]] | None = None
        self._robots = robots
        self._jobs = jobs
        self._deps = deps or ServeDeps()
        self._clock_ms = self._deps.clock_ms
        self._env_slot = env_slot if env_slot is not None else jobs.env_slot
        self._environ = environ
        self._checks = PortChecks(robots, open_serial=self._deps.open_serial)
        self._lock = threading.RLock()
        self._runs: dict[str, Run] = {}
        self._finished: collections.deque[str] = collections.deque()
        self._stopping = False
        self._start_listeners: list[Listener] = []
        self._report_listeners: list[ReportListener] = []
        self._spawn_listeners: list[Listener] = []
        self._end_listeners: list[Listener] = []
        self._latch: LatchSender | None = None
        # Every Stop is counted, so a start asked for before a Stop and registered after it is stopped too.
        self._stop_count = 0
        self._last_stop_all: _StopMark | None = None
        self._last_stop_of: dict[str, _StopMark] = {}
        self.history_file = History()
        self.held_by_run: Callable[[str, str], bool] | None = None

    def on_start(self, fn: Listener) -> None:
        with self._lock:
            self._start_listeners.append(fn)

    def on_report(self, fn: ReportListener) -> None:
        with self._lock:
            self._report_listeners.append(fn)

    def before_spawn(self, fn: Listener) -> None:
        with self._lock:
            self._spawn_listeners.append(fn)

    def on_end(self, fn: Listener) -> None:
        with self._lock:
            self._end_listeners.append(fn)

    def latch_with(self, fn: LatchSender | None) -> None:
        """Every Stop calls ``fn`` before it closes any app's stdin, and again when a stopped run's report arrives."""
        with self._lock:
            self._latch = fn

    def start(self) -> None:
        folder = runs_dir()
        removed = remove_old_files(folder)
        if removed:
            log.info("removed %d run files older than %d days", len(removed), KEEP_DAYS)
        try:
            self.history_file.trim()
        except OSError as exc:
            log.warning("could not trim the run history %s: %s", self.history_file.path, exc)

    @property
    def stopping(self) -> bool:
        with self._lock:
            return self._stopping

    def begin_shutdown(self, source: str = "shutdown") -> list[str]:
        with self._lock:
            self._stopping = True
            ids = [run.id for run in self._runs.values() if run.active]
        if ids:
            self.stop_runs(ids, source)
        return ids

    def shutdown(self, *, source: str = "shutdown", timeout: float = KILL_AFTER_S + 2.0) -> list[str]:
        ids = self.begin_shutdown(source)
        with self._lock:
            active = [self._runs[run_id] for run_id in ids if run_id in self._runs]
        deadline = time.monotonic() + timeout
        for run in active:
            run.ended.wait(max(0.0, deadline - time.monotonic()))
        still = [run.id for run in active if not run.ended.is_set()]
        if still:
            log.warning("runs still ending as serve stops: %s", ", ".join(still))
        return ids

    def start_run(
        self, app: str, robot_id: str, also: Mapping[str, str | None] | None = None, *,
        cameras: Mapping[str, Any] | None = None, record_camera: str | None = None,
        keys: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """The app's run lock is held from before the checks to the run's end: its folder can't change meanwhile."""
        # Taken before the checks: a Stop of its robots from now on stops this run too.
        mark = self.stop_mark()
        app_lock = self._hold_app(app)
        try:
            return self._start_run(app, robot_id, also, app_lock, mark, cameras=cameras, record_camera=record_camera,
                                   keys=keys)
        except BaseException:
            app_lock.close()
            raise

    def _hold_app(self, app: str) -> contextlib.ExitStack:
        self._jobs.ensure_free(f"app:{app}")
        stack = contextlib.ExitStack()
        try:
            stack.enter_context(app_running(app))
        except AppRunningError as exc:
            stack.close()
            raise ApiError(409, "busy", "Still working on the last request. Try again in a moment.",
                           f"{app} is being installed or removed by another program: {exc}",
                           info={"job_id": None, "reason": "another_program"}) from exc
        return stack

    def _start_run(
        self, app: str, robot_id: str, also: Mapping[str, str | None] | None, app_lock: contextlib.ExitStack,
        mark: int, *, cameras: Mapping[str, Any] | None = None, record_camera: str | None = None,
        keys: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        plan = plan_run(
            app, robot_id, also, robots=self._robots, port_free=self._checks.port_free,
            probe_role=self._checks.probe_and_note_role, active_runs=self.active_runs(),
            active_jobs=self._jobs.list_jobs(active=True), stopping=self.stopping, environ=self._environ,
            camera_slot=self._camera_slot, cameras=cameras, record_camera=record_camera,
            camera_answers=self._camera_answers, keys=keys, tcp_connect=self._deps.tcp_connect,
        )
        # Under the robots' claim, which calibrate and park jobs also take, so a run and such a job never share a
        # robot. The job check runs before this manager's lock because it asks the robots service.
        with self._robots.claims:
            try:
                check_jobs_again(plan, self._robots, self._jobs.list_jobs(active=True))
                self._jobs.ensure_free(f"app:{plan.app}")
                held: ApiError | None = None
            except ApiError as exc:
                held = exc
            with self._lock:
                self._recheck(plan, held)
                run = Run(plan=plan, started_at=self._clock_ms(),
                          starting_step=None if _env_ready(plan) and not _drivers_to_add(plan) else "environment",
                          app_lock=app_lock,
                          key_env=key_env(plan, keys))
                self._runs[run.id] = run
                # A Stop that came while the checks ran stops this run too, before anything of it starts.
                stopped_by = self._stopped_since_locked(mark, run.robot_ids)
                if stopped_by is not None:
                    self._mark_stopped_locked(run, stopped_by, self._clock_ms())
                    run.cancelled.set()
                self._changed(run)
                answer = run.to_dict()
                run.thread = threading.Thread(target=self._life, args=(run,), daemon=True,
                                              name=f"serve-run-{run.id}")
                run.thread.start()
        for fn in self._listeners(self._start_listeners):
            _call_quietly(fn, f"a start listener of run {run.id}", run)
        names = " and ".join(robot.name for robot in plan.robots)
        log.info("run %s: starting %s %s on %s", run.id, plan.app, plan.version, names)
        if stopped_by is not None:
            self._serve_line(run, STOP, f"stop asked {_stopped_how(stopped_by)} while it was checked".strip())
            log.info("run %s: a Stop (%s) came while its checks ran; it never starts", run.id, stopped_by)
        self._refresh(run)
        return answer

    def _recheck(self, plan: RunPlan, held: ApiError | None = None) -> None:
        """Call with the manager's lock held."""
        for robot in plan.robots:
            for other in self._runs.values():
                if other.active and robot.robot_id in other.robot_ids:
                    raise ApiError(
                        409, "robot_busy", f"{robot.name} is running {other.plan.app}.",
                        f"{robot.robot_id} is in run {other.id} of {other.plan.app}",
                        info={"robot_id": robot.robot_id, "run_id": other.id, "app": other.plan.app},
                    )
        if held is not None:
            raise held
        if self._stopping:
            raise ApiError(503, "shutting_down", "Robot App Store is closing.", "serve is stopping")
        if plan.run_id in self._runs:
            raise ApiError(500, "internal", "Something went wrong in the engine.", f"run id {plan.run_id} is taken")

    def _life(self, run: Run) -> None:
        try:
            try:
                ensure_private_dir(runs_dir())
                run.open_log()
            except OSError as exc:
                log.warning("run %s: its log can't be written: %s", run.id, exc)
            self._serve_line(run, OK, f"starting {run.plan.app} {run.plan.version} on {run.plan.robot.name}")
            for use in run.plan.api_keys:
                self._serve_line(run, OK, key_line(use))
            for left in run.plan.cameras_left_out:
                self._serve_line(run, OK, _left_out_line(left))
            python = self._environment(run)
            if python is None:
                return
            if not self._spawn(run, python):
                return
            self._connect(run)
            assert run.process is not None
            code = self._follow_reports(run)
            run.exited.set()
            self._end(run, code)
        except Exception as exc:  # noqa: BLE001 - a bug here must still end the run, and never leave the app behind
            log.exception("run %s failed in serve", run.id)
            child = run.process
            if child is not None and child.poll() is None:
                self._close_stdin(run)
                self._signal_later(run, term_after=TERM_AFTER_S, kill_after=KILL_AFTER_S)
                try:
                    child.wait(timeout=KILL_AFTER_S + 2.0)
                except subprocess.TimeoutExpired:
                    pass
            run.exited.set()
            if not run.ended.is_set():
                self._end(run, child.returncode if child is not None else None,
                          error=_error("app_error", "The app stopped with an error.", f"serve: {exc}",
                                       {"exit_code": child.returncode if child is not None else None}))
        finally:
            run.close_log()
            if run.app_lock is not None:
                run.app_lock.close()

    def _environment(self, run: Run) -> Path | None:
        plan = run.plan
        adding = _drivers_to_add(plan)
        if adding:
            one = len(adding) == 1
            self._serve_line(run, "INFO", f"first run on {envs.robot_names(adding)}: getting "
                                          f"{'its driver' if one else 'their drivers'} ready for {plan.app}")
        elif _env_ready(plan):
            assert plan.python is not None
            return plan.python
        else:
            self._serve_line(run, "INFO", "its Python environment is out of date: setting it up again")
        try:
            self._wait_for_slot(run)
            try:
                env = envs.build_env(
                    plan.app, plan.app_dir, log=lambda line: self._serve_line(run, "INFO", f"uv: {line}"),
                    cancelled=run.cancelled, on_cancel=run.on_cancel, clock_ms=self._clock_ms, robots=adding,
                )
            finally:
                self._env_slot.release()
        except JobCancelled:
            self._end(run, None)
            return None
        except Exception as exc:  # noqa: BLE001 - every failure of the build ends the run, with its reason
            if run.cancelled.is_set():
                self._end(run, None)
                return None
            self._end(run, None, error=_env_failed(exc))
            return None
        if env.python is None or env.state != "ready":
            self._end(run, None, error=_error("env_failed", "Setting up the app's Python environment failed.",
                                              f"{plan.app}'s environment is {env.state}", {"reason": "other"}))
            return None
        return env.python

    def _wait_for_slot(self, run: Run) -> None:
        while not self._env_slot.acquire(timeout=0.1):
            if run.cancelled.is_set():
                raise JobCancelled(f"run {run.id} was stopped")
        if run.cancelled.is_set():
            self._env_slot.release()
            raise JobCancelled(f"run {run.id} was stopped")

    def _spawn(self, run: Run, python: Path) -> bool:
        plan = run.plan
        try:
            write_run_settings(plan)
            plan.data_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            _new_input_file(plan.input_path)
        except OSError as exc:
            log.error("run %s: could not prepare the run: %s", run.id, exc)
            self._end(run, None, error=_error("app_error", "The app could not start.", f"serve: {exc}",
                                              {"exit_code": None}))
            return False
        for fn in self._listeners(self._spawn_listeners):
            _call_quietly(fn, f"a before-spawn listener of run {run.id}", run)
        with self._lock:
            stop_first = run.stop_requested
        if stop_first:
            self._end(run, None)
            return False
        # Stored before the spawn: the app may connect its robots at once, and if serve dies first they may hold.
        self._store_before_spawn(run)
        try:
            # The keys join the environment here only: never the plan, the settings file or an env rebuild.
            child = self._deps.spawn(
                plan.argv(python), env={**plan.env, **run.key_env}, cwd=plan.app_dir,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            )
        except OSError as exc:
            run.key_env = {}
            log.error("run %s: could not start %s: %s", run.id, python, exc)
            self._end(run, None, error=_error("env_failed", "Setting up the app's Python environment failed.",
                                              f"{python}: {exc}", {"reason": "other"}))
            return False
        run.key_env = {}
        try:
            pgid = os.getpgid(child.pid)
        except OSError:
            pgid = child.pid
        with self._lock:
            run.process = child
            run.pid, run.pgid = child.pid, pgid
            run.starting_step = "connecting"
            stopped_meanwhile = run.stop_requested
            self._changed(run)
        assert child.stdout is not None
        run.reader = threading.Thread(
            target=self._read, args=(run, child.stdout), daemon=True, name=f"serve-run-{run.id}-out",
        )
        run.reader.start()
        if stopped_meanwhile:
            # A Stop came while the process started: it found no stdin to close, so close it now.
            self._close_stdin(run)
            self._signal_later(run, term_after=TERM_AFTER_S, kill_after=KILL_AFTER_S)
        self._refresh(run)
        return True

    def _read(self, run: Run, stream: IO[bytes]) -> None:
        try:
            for raw in iter(lambda: stream.readline(READ_MAX), b""):
                run.keep(raw.decode("utf-8", "replace"), self._clock_ms())
        except (OSError, ValueError) as exc:
            log.debug("run %s: its output ended: %s", run.id, exc)
        finally:
            try:
                stream.close()
            except OSError:
                pass

    def _connect(self, run: Run) -> None:
        child = run.process
        assert child is not None
        try:
            timeout = float(self._deps.run_start_timeout(run.plan))
        except Exception:  # noqa: BLE001 - a broken hook gets the rule's own answer
            log.exception("run %s: the start timeout hook failed", run.id)
            timeout = start_timeout_s(run.plan)
        deadline = time.monotonic() + timeout
        path = run.plan.report_path
        while child.poll() is None:
            key = _report_key(path)
            report = _read_report(path)
            if report is not None:
                run.report_key = key
                self._reported(run, report)
                return
            if time.monotonic() >= deadline:
                self._timed_out(run, timeout)
                return
            time.sleep(REPORT_POLL_S)
        # The app ended between two looks: it may have written its report first, and its robots may have moved.
        key = _report_key(path)
        report = _read_report(path)
        if report is not None:
            run.report_key = key
            self._reported(run, report)

    def _follow_reports(self, run: Run) -> int:
        """An app that brings a robot back writes its report again: serve's Stop socket must follow the new driver."""
        child = run.process
        assert child is not None
        while True:
            try:
                return child.wait(timeout=REPORT_FOLLOW_S)
            except subprocess.TimeoutExpired:
                pass
            if run.report is None:
                continue
            path = run.plan.report_path
            key = _report_key(path)
            if key is None or key == run.report_key:
                continue
            report = _read_report(path)
            run.report_key = key
            if report is None or report == run.report:
                continue
            log.info("run %s: its report changed; following its drivers %s", run.id, driver_pids(report))
            self._serve_line(run, "INFO", "a robot's driver changed; serve's Stop and telemetry follow the new one")
            self._reported(run, report)

    def _reported(self, run: Run, report: dict[str, Any]) -> None:
        pids = driver_pids(report)
        now = self._clock_ms()
        with self._lock:
            run.report = report
            run.driver_pids = pids
            run.starting_step = None
            reached = run.state == "starting"
            if reached:
                run.state = "running"
                run.running_at = now
            self._changed(run)
        if reached:
            self._serve_line(run, OK, f"running on {run.plan.robot.name}")
            self._store(run, "holding", clear_kept=True)
        self._refresh(run)
        for fn in self._listeners(self._report_listeners):
            _call_quietly(fn, f"a report listener of run {run.id}", run, report)
        with self._lock:
            stopped = run.stop_requested
        if stopped:
            # A Stop came while the robots came up: serve's own sockets exist only now, so latch them too.
            self._send_latch([run])

    def _timed_out(self, run: Run, timeout: float) -> None:
        """The app's stdin closes first, so it latches every robot already up. Then SIGTERM, then SIGKILL."""
        with self._lock:
            run.timed_out = True
        log.warning("run %s: no run report after %g s; stopping the app", run.id, timeout)
        self._serve_line(run, "ERROR", f"{run.plan.robot.name} didn't answer in {timeout:g} s; stopping the app")
        self._close_stdin(run)
        self._signal_later(run, term_after=TERM_AFTER_S, kill_after=KILL_AFTER_S)

    def _end(self, run: Run, exit_code: int | None, *, error: dict[str, Any] | None = None) -> None:
        run.key_env = {}
        if run.reader is not None:
            run.reader.join(READER_JOIN_S)
        tail = run.tail()
        with self._lock:
            if run.ended.is_set() or run.ending:
                return
            run.ending = True
            spawned = run.process is not None
            if run.lost is not None and error is None:
                state, cause = "failed", _error(
                    "robot_disconnected", f"{run.name_of(run.lost)} disconnected. The app stopped.",
                    f"{run.lost} went away during the run",
                )
            elif run.stop_requested and error is None:
                state, cause = "stopped", None
            elif error is not None:
                state, cause = "failed", error
            elif run.timed_out:
                state = "failed"
                cause = _error("start_timeout", "The robot didn't answer in time.",
                               "no run report before the start timeout", None)
            elif exit_code == 0:
                state, cause = "exited", None
            else:
                state, cause = "failed", cause_of(exit_code, tail)
        ends = read_end(run.plan.end_path, _roles(run)) if spawned else None
        stored = stored_after(run.plan.robots, state, spawned=spawned, ran=run.running_at is not None, ends=ends)
        after = after_end(run.plan.robot, state, spawned=spawned, ran=run.running_at is not None, ends=ends)
        if after is None:
            after = self._as_stored(run, run.plan.robot)
        then, driver = self._held_words(run, after)
        if then == _HAND_OVER_WORDS["exited"]:
            # Its driver is gone with no hold record, so the motors are off.
            after = "released"
            stored = {**stored, run.plan.robot.robot_id: "rest"}
        for robot_id, value in stored.items():
            self._store_one(robot_id, value, why=self._unreachable_why(run, value))
        self._put_back(run, keep=stored)
        if not spawned:
            self._at_rest_back(run)
        now = self._clock_ms()
        with self._lock:
            run.state = state
            # Under the lock that send_input holds while it writes, so no message lands after the file is gone.
            _drop_input_file(run)
            run.cause = cause
            run.after = after
            run.exit_code = exit_code
            run.ended_at = now
            run.starting_step = None
            self._changed(run)
            entry = run.history_entry()
            self._finished.append(run.id)
            while len(self._finished) > KEEP_FINISHED:
                self._runs.pop(self._finished.popleft(), None)
        level, words = self._end_words(run, state, cause, after, then=then)
        self._serve_line(run, level, words)
        if driver is not None:
            self._follow_hand_over(run, driver, level)
        try:
            self.history_file.append(entry)
        except OSError as exc:
            log.warning("run %s: could not add it to the run history: %s", run.id, exc)
        log.info("run %s of %s ended %s (exit code %s, after %s)", run.id, run.plan.app, state, exit_code, after)
        run.ended.set()
        self._refresh(run)
        for fn in self._listeners(self._end_listeners):
            _call_quietly(fn, f"an end listener of run {run.id}", run)

    def _as_stored(self, run: Run, robot: Any) -> str:
        before = run.stored_before.get(robot.robot_id)
        if before is not None:
            was = before.state
        else:
            stored = self._robots.store.get(robot.robot_id)
            was = stored.state if stored is not None else "rest"
        if was in ("holding", "hold_unknown"):
            return was
        return "resting" if robot.stop_effect == "holds" else _STOP_EFFECT_AFTER.get(robot.stop_effect, "resting")

    def _held_words(self, run: Run, after: str) -> _HeldWords:
        """End words for a robot held by its driver's process (else None), and the driver to wait for (else None).

        A killed app leaves its driver to hand over after serve sees the end, so a robot whose hold needs its
        driver may not have a hold record yet: ``_follow_hand_over`` then adds what the driver did.
        """
        held_by_run = self.held_by_run
        if after != "holding" or held_by_run is None:
            return _HeldWords(None, None)
        try:
            held = held_by_run(run.id, run.plan.robot.type)
        except Exception:  # noqa: BLE001 - the end line still goes out, with today's words
            log.exception("run %s: could not read the hold records", run.id)
            return _HeldWords(None, None)
        if held:
            return _HeldWords(HOLD_WORDS["run_end"], None)
        report = run.report if isinstance(run.report, Mapping) else {}
        main = report.get("robot")
        if not isinstance(main, Mapping) or main.get("hold_needs_the_process") is not True:
            return _HeldWords(None, None)
        driver = _pid(main.get("pid"))
        if driver is None or not driver_running(driver):
            return _HeldWords(_HAND_OVER_WORDS["exited"], None)
        return _HeldWords(_HAND_OVER_WORDS["waiting"], driver)

    def _follow_hand_over(self, run: Run, driver: int, level: str) -> None:
        threading.Thread(target=self._hand_over_line, args=(run, driver, level), daemon=True,
                         name=f"serve-hand-over-{run.id}").start()

    def _hand_over_line(self, run: Run, driver: int, level: str) -> None:
        held_by_run = self.held_by_run
        if held_by_run is None:
            return
        slug = run.plan.robot.type
        deadline = time.monotonic() + HAND_OVER_WAIT_S
        try:
            while True:
                time.sleep(HAND_OVER_POLL_S)
                if held_by_run(run.id, slug):
                    words = HOLD_WORDS["run_end"]
                    break
                if not driver_running(driver):
                    # Read once more: a driver may write its record and exit at once.
                    if held_by_run(run.id, slug):
                        words = HOLD_WORDS["run_end"]
                    else:
                        words = _HAND_OVER_WORDS["exited"]
                        self._not_held_after_all(run)
                    break
                if time.monotonic() >= deadline:
                    log.warning("run %s: its robot's driver %d still runs with no hold record after %g s",
                                run.id, driver, HAND_OVER_WAIT_S)
                    words = _HAND_OVER_WORDS["silent"]
                    break
        except Exception:  # noqa: BLE001 - the end line already went out
            log.exception("run %s: could not read the hold records", run.id)
            return
        self._serve_line(run, level, words)

    def _not_held_after_all(self, run: Run) -> None:
        """Its driver ended with no hold record, so its motors are off: ``after`` and the stored state say so.

        The stored state stays when a later run took the robot (a run does not move ``state_since`` of a robot
        already stored ``holding``) or something newer moved it."""
        robot_id = run.plan.robot.robot_id
        with self._lock:
            if run.after == "holding":
                run.after = "released"
                self._changed(run)
            ended_at = run.ended_at
        # Under the robots' claim, which a run starts under: no run takes the robot between the look and the write.
        with self._robots.claims:
            with self._lock:
                taken = _taken_since(self._runs, run, robot_id)
            stored = self._robots.store.get(robot_id)
            if (not taken and stored is not None and stored.state == "holding"
                    and (stored.state_since or 0) <= (ended_at or 0)):
                self._store_one(robot_id, "rest")
        self._refresh(run)

    @staticmethod
    def _end_words(run: Run, state: str, cause: Mapping[str, Any] | None, after: str,
                   then: str | None = None) -> tuple[str, str]:
        then = _AFTER_WORDS.get(after, "") if then is None else then
        if state == "stopped":
            return STOP, f"{stopped_words(run.stopped_by)} {then}".strip()
        if state == "exited":
            return OK, f"{run.plan.app} ended. {then}".strip()
        code = cause.get("code") if cause else "app_error"
        if code == "robot_disconnected" and run.lost is not None:
            return "ERROR", f"{run.name_of(run.lost)} disconnected, so {run.plan.app} stopped. {then}".strip()
        return "ERROR", f"{_failed_words(run, code)} {then}".strip()

    def request_stop(self, run_id: str, source: str) -> dict[str, Any]:
        with self._lock:
            self._get(run_id)
        answers = self.stop_runs([run_id], source)
        if not answers:
            raise ApiError(404, "not_found", "That run is gone.", f"no run {run_id}")
        return answers[0]

    def stop_runs(self, run_ids: Iterable[str], source: str, *, lost: str | None = None) -> list[dict[str, Any]]:
        """Each run is marked under the lock, so a run with no process never gets one. A run already stopping
        gets the latch again and nothing else."""
        if source not in STOPPED_BY:
            raise ValueError(f"a Stop's source is one of {', '.join(STOPPED_BY)}, not {source!r}")
        marked: list[Run] = []
        again: list[Run] = []
        ended: list[Run] = []
        with self._lock:
            runs = [self._runs[run_id] for run_id in run_ids if run_id in self._runs]
            now = self._clock_ms()
            for run in runs:
                if not run.active or run.ending:
                    ended.append(run)
                elif run.stop_requested:
                    again.append(run)
                elif run not in marked:
                    self._mark_stopped_locked(run, source, now, lost=lost)
                    self._changed(run)
                    marked.append(run)
            latchable = [run for run in marked + again if run.report is not None]
        # Serve's own latch goes first, straight to each driver, so a hung app can't hold it up. Then each
        # app's stdin closes, which makes the app latch its robots too.
        if latchable:
            self._send_latch(latchable)
        for run in marked:
            run.cancel()
            if run.process is not None:
                self._close_stdin(run)
                self._signal_later(run, term_after=TERM_AFTER_S, kill_after=KILL_AFTER_S)
        if source == "shell_fallback":
            for run in ended:
                self._mark_failed_run_stopped(run)
        with self._lock:
            answers = [run.to_dict() for run in runs]
        if marked:
            # After the answer: the log lines and the robots' new states never hold a Stop up.
            def tell() -> None:
                for run in marked:
                    if run.lost is not None:
                        self._serve_line(run, STOP, f"{run.name_of(run.lost)} disconnected; stopping the app")
                    self._serve_line(run, STOP, f"stop asked {_stopped_how(source)}".strip())
                    log.info("run %s: stop asked (%s)", run.id, source)
                    self._refresh(run)

            threading.Thread(target=tell, daemon=True, name="serve-run-stop").start()
        return answers

    @staticmethod
    def _mark_stopped_locked(run: Run, source: str, now: int, *, lost: str | None = None) -> None:
        run.stop_requested = True
        run.stopped_by = source
        run.stopped_at = now
        run.lost = lost
        if run.state in ("starting", "running"):
            run.state = "stopping"

    def stop_robots(self, robot_id: str | None, source: str) -> list[dict[str, Any]]:
        if source not in STOPPED_BY:
            raise ValueError(f"a Stop's source is one of {', '.join(STOPPED_BY)}, not {source!r}")
        with self._lock:
            self._stop_count += 1
            if robot_id is None:
                self._last_stop_all = _StopMark(self._stop_count, source)
            else:
                self._last_stop_of[robot_id] = _StopMark(self._stop_count, source)
            ids = [run.id for run in self._runs.values()
                   if run.active and (robot_id is None or robot_id in run.robot_ids)]
        return self.stop_runs(ids, source)

    def stop_mark(self) -> int:
        with self._lock:
            return self._stop_count

    def stopped_since(self, mark: int, robot_ids: Iterable[str]) -> str | None:
        with self._lock:
            return self._stopped_since_locked(mark, robot_ids)

    def _stopped_since_locked(self, mark: int, robot_ids: Iterable[str]) -> str | None:
        found = [self._last_stop_all] + [self._last_stop_of.get(robot_id) for robot_id in robot_ids]
        later = [stop for stop in found if stop is not None and stop.stop_count > mark]
        return max(later).source if later else None

    def robot_lost(self, robot_id: str) -> list[str]:
        with self._lock:
            ids = [run.id for run in self._runs.values() if run.active and robot_id in run.robot_ids]
        if ids:
            log.warning("robot %s went away during run %s; stopping it", robot_id, ", ".join(ids))
            self.stop_runs(ids, "unplug", lost=robot_id)
        return ids

    def runs_on(self, robot_id: str | None = None) -> list[str]:
        with self._lock:
            return [run.id for run in self._runs.values()
                    if run.active and (robot_id is None or robot_id in run.robot_ids)]

    def _send_latch(self, runs: list[Run]) -> None:
        with self._lock:
            latch = self._latch
        if latch is None:
            return
        try:
            latch(runs)
        except Exception:  # noqa: BLE001 - the stdin close below still stops the run
            log.exception("sending serve's stop_and_latch failed for %s", ", ".join(run.id for run in runs))

    def _mark_failed_run_stopped(self, run: Run) -> None:
        """The shell killed the app because serve didn't answer a Stop: the run reads ``stopped``, not ``failed``."""
        if not run.ended.is_set():
            run.ended.wait(FALLBACK_WAIT_S)
        now = self._clock_ms()
        with self._lock:
            if not (
                run.ended.is_set() and run.state == "failed" and run.exit_code == -signal.SIGKILL
                and run.stopped_by is None and run.lost is None and run.ended_at is not None
                and now - run.ended_at <= FALLBACK_WINDOW_MS
            ):
                return
            ran = run.running_at is not None
        ends = read_end(run.plan.end_path, _roles(run))
        after = after_end(run.plan.robot, "stopped", spawned=True, ran=ran, ends=ends)
        if after is None:
            after = self._as_stored(run, run.plan.robot)
        with self._lock:
            if run.state != "failed" or run.stopped_by is not None:
                return
            run.state = "stopped"
            run.cause = None
            run.stopped_by = "shell_fallback"
            run.stopped_at = now
            run.after = after
            self._changed(run)
            entry = run.history_entry()
        for robot_id, value in stored_after(run.plan.robots, "stopped", spawned=True, ran=ran, ends=ends).items():
            self._store_one(robot_id, value, why=self._unreachable_why(run, value))
        try:
            self.history_file.replace(entry)
        except OSError as exc:
            log.warning("run %s: could not update its line in the run history: %s", run.id, exc)
        self.note(run, STOP, f"{stopped_words('shell_fallback')} {_AFTER_WORDS.get(run.after or '', '')}".strip())
        log.info("run %s: the desktop app's fallback stopped it", run.id)
        self._refresh(run)

    def note(self, run: Run, level: str, text: str) -> None:
        self._serve_line(run, level, text)

    @staticmethod
    def _close_stdin(run: Run) -> None:
        """A closed stdin is the app's Stop. The system closes the pipe too when serve dies, so the app stops then."""
        child = run.process
        if child is None or child.stdin is None:
            return
        try:
            child.stdin.close()
        except OSError:
            pass

    def _signal_later(self, run: Run, *, term_after: float, kill_after: float) -> None:
        def work() -> None:
            if not run.exited.wait(term_after):
                self._signal(run, signal.SIGTERM)
                if not run.exited.wait(max(0.0, kill_after - term_after)):
                    self._signal(run, signal.SIGKILL)

        threading.Thread(target=work, daemon=True, name=f"serve-run-{run.id}-kill").start()

    @staticmethod
    def _signal(run: Run, sig: int) -> None:
        child = run.process
        if child is None or run.exited.is_set() or child.poll() is not None:
            return
        log.info("run %s: sending %s to the app's process group", run.id, signal.Signals(sig).name)
        if run.pgid is not None and proc.kill_group(run.pgid, sig):
            return
        try:
            os.kill(child.pid, sig)
        except ProcessLookupError:
            pass

    def _store_before_spawn(self, run: Run) -> None:
        for robot in run.plan.robots:
            if robot.stop_effect != "holds":
                continue
            stored = self._robots.store.get(robot.robot_id)
            if stored is None:
                continue
            with self._lock:
                run.stored_before[robot.robot_id] = StoredBefore(stored.state, stored.state_since, stored.hold_unknown,
                                                                 stored.at_rest)
            self._store_one(robot.robot_id, "holding")

    def _put_back(self, run: Run, *, keep: Mapping[str, str]) -> None:
        """A robot stored ``holding`` at the spawn that never came up gets back its earlier stored state.

        Its ``at_rest`` is not put back: once the app's process was made, only a Lower says an arm is at rest."""
        with self._lock:
            before = dict(run.stored_before)
        for robot_id, was in before.items():
            if robot_id in keep or was.state == "holding":
                continue
            stored = self._robots.store.get(robot_id)
            if stored is None or stored.state != "holding":
                continue
            try:
                self._robots.store.update(robot_id, state=was.state, state_since=was.state_since,
                                          hold_unknown=was.hold_unknown)
            except KeyError:
                pass
            except OSError as exc:
                log.warning("could not save robots.json for %s: %s", robot_id, exc)

    def _at_rest_back(self, run: Run) -> None:
        """The app's process was never made, so an arm still stored ``holding`` gets back the ``at_rest`` it had."""
        with self._lock:
            before = dict(run.stored_before)
        for robot_id, was in before.items():
            if not was.at_rest:
                continue
            stored = self._robots.store.get(robot_id)
            if stored is None or stored.state != "holding" or stored.at_rest:
                continue
            try:
                self._robots.store.update(robot_id, at_rest=True)
            except KeyError:
                pass
            except OSError as exc:
                log.warning("could not save robots.json for %s: %s", robot_id, exc)

    def _store(self, run: Run, state: str, *, clear_kept: bool = False) -> None:
        for robot in run.plan.robots:
            if robot.stop_effect == "holds":
                self._store_one(robot.robot_id, state, clear_kept=clear_kept)
            elif clear_kept:
                self._store_one(robot.robot_id, None, clear_kept=True)

    @staticmethod
    def _unreachable_why(run: Run, state: str) -> dict[str, Any] | None:
        if state != "hold_unknown":
            return None
        return {"reason": "motors_unreachable", "run_id": run.id, "job_id": None}

    def _store_one(
        self, robot_id: str, state: str | None, *, clear_kept: bool = False, why: dict[str, Any] | None = None,
    ) -> None:
        stored = self._robots.store.get(robot_id)
        if stored is None:
            return
        changes: dict[str, Any] = {}
        if state is not None and (stored.state != state or (why is not None and stored.hold_unknown != why)):
            changes.update(state=state, state_since=self._clock_ms(), hold_unknown=why)
        if (clear_kept or state == "rest") and stored.kept:
            changes["kept"] = False
        if stored.at_rest:
            # An app may have moved it since a Lower folded it. It holds as before, so ``state_since`` stays.
            changes["at_rest"] = False
        if not changes:
            return
        try:
            self._robots.store.update(robot_id, **changes)
        except KeyError:
            return
        except OSError as exc:
            log.warning("could not save robots.json for %s: %s", robot_id, exc)

    def _refresh(self, run: Run) -> None:
        """Never call it with the manager's lock held."""
        for robot_id in run.robot_ids:
            try:
                self._robots.refresh(robot_id)
            except Exception:  # noqa: BLE001 - the run goes on either way
                log.exception("refreshing robot %s failed", robot_id)

    def _changed(self, run: Run) -> None:
        """Call with the lock held, so a run's events go out in order."""
        self._bus.publish(TOPIC, {"event": "state", "run": run.to_dict()})

    def _serve_line(self, run: Run, level: str, text: str) -> None:
        run.keep(_serve_line(level, text), self._clock_ms(), own=True)

    def _listeners(self, listeners: list[Any]) -> list[Any]:
        with self._lock:
            return list(listeners)

    def send_input(self, run_id: str, text: str, kind: str = "text") -> dict[str, Any]:
        with self._lock:
            run = self._get(run_id)
            if run.state != "running" or run.ending:
                raise ApiError(409, "run_not_active", "The app isn't running anymore.", f"run {run_id} is {run.state}")
            if kind not in run.plan.inputs:
                raise ApiError(409, "input_not_read", "This app doesn't read typed text.",
                               f"{run.plan.app} does not list {kind!r} in its inputs")
            if run.input_seq >= INPUT_MAX_MESSAGES:
                raise ApiError(409, "input_full", "This run has had all the messages it can take. Start it again.",
                               f"run {run_id} has had {INPUT_MAX_MESSAGES} messages")
            seq, at = run.input_seq + 1, self._clock_ms()
            line = json.dumps({"seq": seq, "at": at, "kind": kind, "text": text}, ensure_ascii=False) + "\n"
            try:
                _append_whole(run.plan.input_path, line.encode("utf-8"))
            except OSError as exc:
                raise ApiError(500, "internal", "Something went wrong in the engine.",
                               f"run {run_id}: its input file can't be written ({type(exc).__name__})") from None
            run.input_seq = seq
        log.info("run %s: input %d (%d characters)", run_id, seq, len(text))
        return {"seq": seq, "at": at}

    def _get(self, run_id: str) -> Run:
        run = self._runs.get(run_id)
        if run is None:
            raise ApiError(404, "not_found", "That run is gone.", f"no run {run_id}")
        return run

    def run(self, run_id: str) -> Run:
        with self._lock:
            return self._get(run_id)

    def get(self, run_id: str) -> dict[str, Any]:
        with self._lock:
            return self._get(run_id).to_dict()

    def list(self, *, active: bool = False) -> list[dict[str, Any]]:
        with self._lock:
            return [run.to_dict() for run in reversed(self._runs.values()) if not active or run.active]

    def active_runs(self) -> list[ActiveRun]:
        with self._lock:
            return [ActiveRun(id=run.id, app=run.plan.app, robot_ids=run.robot_ids)
                    for run in self._runs.values() if run.active]

    def history(self, *, robot_id: str | None = None, app: str | None = None,
                limit: int = HISTORY_DEFAULT) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for entry in reversed(self.history_file.entries()):
            if robot_id and not _uses(entry, robot_id):
                continue
            if app and entry.get("app") != app:
                continue
            out.append(summary(entry))
            if len(out) >= limit:
                break
        return out

    def robot_activity(self, robot_id: str) -> RobotActivity | None:
        with self._lock:
            for run in reversed(self._runs.values()):
                if not run.active:
                    continue
                role = run.role_of(robot_id)
                if role is not None:
                    return RobotActivity(state=run.state, run_id=run.id, role=role)
        return None

    def cameras_in_use(self) -> dict[int, str]:
        with self._lock:
            out = {use.index: run.id for run in self._runs.values() if run.active for use in run.plan.cameras}
            recorded = self.recorded_cameras
        if recorded is not None:
            try:
                for index, run_id in recorded().items():
                    out.setdefault(index, run_id)
            except Exception:  # noqa: BLE001 - a broken hook must not hide the app's own cameras
                log.exception("the recordings could not say which cameras they have open")
        return out

    def app_fields(self, name: str) -> dict[str, Any]:
        with self._lock:
            live = [run for run in reversed(self._runs.values()) if run.plan.app == name]
        run_ids = [run.id for run in live if run.active]
        ran_on: list[str] = [run.plan.robot.robot_id for run in live if run.active]
        mine = [entry for entry in self.history_file.entries() if entry.get("app") == name]
        for entry in reversed(mine):
            robot_id = entry.get("robot_id")
            if isinstance(robot_id, str) and robot_id not in ran_on:
                ran_on.append(robot_id)
        last_run: dict[str, Any] | None = None
        if mine:
            last = mine[-1]
            started, ended = _ms_or_none(last.get("started_at")), _ms_or_none(last.get("ended_at"))
            last_run = {
                "at": started,
                "duration_ms": max(0, ended - started) if started is not None and ended is not None else None,
                "robot_id": last.get("robot_id"),
            }
        return {"run_ids": run_ids, "ran_on": ran_on, "last_run": last_run}

    def robot_history(self, robot_id: str) -> dict[str, Any]:
        mine = [entry for entry in self.history_file.entries() if _uses(entry, robot_id)]
        run_ms = 0
        for entry in mine:
            began, ended = _ms_or_none(entry.get("running_at")), _ms_or_none(entry.get("ended_at"))
            if began is not None and ended is not None and ended > began:
                run_ms += ended - began
        return {"runs": len(mine), "run_ms": run_ms, "recent": [summary(e) for e in reversed(mine)][:RECENT]}


def _env_failed(exc: BaseException) -> dict[str, Any]:
    mapped = api_error_for(exc)
    if mapped.code == "env_failed":
        return mapped.to_dict()["error"]
    return _error("env_failed", "Setting up the app's Python environment failed.", mapped.detail,
                  {"reason": "other"})


__all__ = [
    "ACTIVE_STATES",
    "AFTER",
    "CAUSES",
    "HISTORY_DEFAULT",
    "HISTORY_MAX",
    "RUN_FIELDS",
    "STARTING_STEPS",
    "STATES",
    "STOPPED_BY",
    "SUMMARY_FIELDS",
    "TOPIC",
    "History",
    "Run",
    "RunManager",
    "after_end",
    "after_for",
    "cause_of",
    "driver_pids",
    "read_end",
    "remove_old_files",
    "start_timeout_s",
    "stopped_words",
    "stored_after",
    "summary",
]

"""Spawns and monitors the subprocess behind ``load_adapter(..., isolate=True)``.

The child's stdin is a pipe that is never written: the OS closes it when this process ends, and the child stops.
"""

from __future__ import annotations

import collections
import json
import logging
import math
import os
import queue
import re
import subprocess
import sys
import threading
import time
import weakref
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

from monorobot.api_keys import strip_keys

logger = logging.getLogger(__name__)

_READY_PREFIX = "HALSERVER_READY "

_LOG_RING_LINES = 200

# macOS scans each native library as it first loads, so a first start can take more than 10 s.
DEFAULT_READY_TIMEOUT_S = 30.0
DEFAULT_TELEMETRY_HZ = 60.0

HEARTBEAT_INTERVAL_ENV = "MONOROBOT_HEARTBEAT_INTERVAL_S"
DRIVER_READY_ENV = "MONOROBOT_DRIVER_READY_TIMEOUT_S"
FORWARD_LOGS_ENV = "MONOROBOT_FORWARD_CHILD_LOGS"

FORWARD_QUEUE_LINES = 2000
DROP_REPORT_INTERVAL_S = 60.0

_warned_env: set[tuple[str, str]] = set()


def _env_seconds(name: str) -> float | None:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    if math.isfinite(value) and value > 0:
        return value
    if (name, raw) not in _warned_env:
        _warned_env.add((name, raw))
        logger.warning("%s=%r is not a number of seconds above 0; ignored", name, raw)
    return None


def heartbeat_interval_from_env() -> float | None:
    return _env_seconds(HEARTBEAT_INTERVAL_ENV)


def driver_ready_floor_s() -> float:
    return _env_seconds(DRIVER_READY_ENV) or 0.0


_LOGGED_LINE = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3} [A-Z]+ \S+?: ")


def format_child_line(ts: float, source: str, level: str, line: str) -> str:
    if _LOGGED_LINE.match(line):
        return line
    stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts))
    return f"{stamp},{int(ts * 1000) % 1000:03d} {level} {source}: {line}"


class ChildLogForwarder:
    """Copies child output lines to stderr. ``put()`` never blocks: a stalled reader would leave the driver blocked
    on a full pipe, perhaps holding the bus lock its stop needs."""

    def __init__(
        self,
        stream: TextIO | None = None,
        *,
        max_lines: int = FORWARD_QUEUE_LINES,
        report_every_s: float = DROP_REPORT_INTERVAL_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._stream = stream
        self._queue: queue.Queue[tuple[float, str, str, str]] = queue.Queue(maxsize=max_lines)
        self._report_every_s = report_every_s
        self._clock = clock
        self._lock = threading.Lock()
        self._writer: threading.Thread | None = None
        self._unreported = 0
        self._reported_at: float | None = None
        self.dropped = 0

    def put(self, source: str, line: str, *, level: str = "INFO") -> bool:
        if self._writer is None:
            self._start_writer()
        try:
            self._queue.put_nowait((time.time(), source, level, line))
        except queue.Full:
            with self._lock:
                self.dropped += 1
                self._unreported += 1
            return False
        return True

    def report_drops(self) -> int:
        with self._lock:
            count, now = self._unreported, self._clock()
            if not count or (self._reported_at is not None and now - self._reported_at < self._report_every_s):
                return 0
            self._unreported, self._reported_at = 0, now
        logger.warning("dropped %d driver log lines", count)
        return count

    def _start_writer(self) -> None:
        with self._lock:
            if self._writer is None:
                self._writer = threading.Thread(target=self._drain, daemon=True, name="child-log-forwarder")
                self._writer.start()

    def _drain(self) -> None:
        while True:
            try:
                item = self._queue.get(timeout=1.0)
            except queue.Empty:
                item = None
            if item is not None:
                self._write(format_child_line(*item))
            self.report_drops()

    def _write(self, text: str) -> None:
        stream = self._stream if self._stream is not None else sys.stderr
        try:
            stream.write(text + "\n")
            stream.flush()
        except (OSError, ValueError):
            pass


_FORWARDER: ChildLogForwarder | None = None
_FORWARDER_LOCK = threading.Lock()


def child_log_forwarder() -> ChildLogForwarder | None:
    global _FORWARDER
    if os.environ.get(FORWARD_LOGS_ENV, "").strip() != "1":
        return None
    with _FORWARDER_LOCK:
        if _FORWARDER is None:
            _FORWARDER = ChildLogForwarder()
        return _FORWARDER

class SupervisorError(RuntimeError):
    pass

class SubprocessStartFailure(SupervisorError):
    def __init__(self, message: str, *, exit_code: int | None = None) -> None:
        super().__init__(message)
        self.exit_code = exit_code


# subprocess_entry exits 2, 3 or 5 before the robot was connected; exit 4 (connect() raised) may come after.
NEVER_CONNECTED_EXIT_CODES = frozenset({2, 3, 5})

class SubprocessReadyTimeout(SupervisorError):
    pass

class AdapterProcessDied(SupervisorError):
    def __init__(
        self,
        *,
        robot_name: str,
        exit_code: int | None,
        stderr_tail: list[str],
    ) -> None:
        tail = "\n".join(stderr_tail[-30:]) if stderr_tail else "(no stderr captured)"
        super().__init__(
            f"Adapter subprocess for {robot_name!r} has died "
            f"(exit_code={exit_code}). Last stderr:\n{tail}"
        )
        self.robot_name = robot_name
        self.exit_code = exit_code
        self.stderr_tail = list(stderr_tail)

@dataclass
class SubprocessEndpoints:
    cmd: str
    tel: str

@dataclass
class AdapterSupervisor:
    """Lifecycle of one adapter subprocess.

    ``adapter_module`` is a dotted path or ``@file:<script>``. Ports are ignored on Linux, which uses ipc://.
    ``heartbeat_timeout_s``: the child stops the robot and exits after hearing nothing from the proxy for this
    long (0: only when this process ends).
    """

    robot_name: str
    adapter_module: str
    adapter_class: str
    adapter_kwargs: dict[str, Any] = field(default_factory=dict)
    cmd_port: int | None = None
    tel_port: int | None = None
    tel_hz: float = DEFAULT_TELEMETRY_HZ
    ready_timeout_s: float = DEFAULT_READY_TIMEOUT_S
    kill_timeout_s: float = 3.0
    python_exe: str | None = None
    heartbeat_timeout_s: float = 0.0

    proc: subprocess.Popen | None = field(default=None, init=False, repr=False)
    endpoints: SubprocessEndpoints | None = field(default=None, init=False, repr=False)
    started_at: float = field(default=0.0, init=False, repr=False)
    _stdout_ring: collections.deque = field(
        default_factory=lambda: collections.deque(maxlen=_LOG_RING_LINES),
        init=False,
        repr=False,
    )
    _stderr_ring: collections.deque = field(
        default_factory=lambda: collections.deque(maxlen=_LOG_RING_LINES),
        init=False,
        repr=False,
    )
    _stdout_thread: threading.Thread | None = field(default=None, init=False, repr=False)
    _stderr_thread: threading.Thread | None = field(default=None, init=False, repr=False)
    _ready_event: threading.Event = field(default_factory=threading.Event, init=False, repr=False)
    _forwarder: ChildLogForwarder | None = field(default=None, init=False, repr=False)
    left_holding: bool = field(default=False, init=False, repr=False)

    def start(self) -> SubprocessEndpoints:
        if self.proc is not None:
            raise SupervisorError(
                f"AdapterSupervisor({self.robot_name!r}) already started"
            )

        argv = self._build_argv()
        env = self._build_env()
        self._forwarder = child_log_forwarder()

        logger.info(
            "AdapterSupervisor: spawning %s subprocess (cmd_port=%s, tel_port=%s)",
            self.robot_name, self.cmd_port, self.tel_port,
        )

        # Own session, so Ctrl+C reaches only this process, which then stops the child with SIGTERM.
        popen_kwargs: dict[str, Any] = {
            "stdin": subprocess.PIPE,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
            "bufsize": 1,
        }
        if os.name == "posix":
            popen_kwargs["start_new_session"] = True

        self.proc = subprocess.Popen(argv, env=env, **popen_kwargs)
        _hold_watchdog_pipe(self.proc)
        self.started_at = time.time()

        self._stdout_thread = threading.Thread(
            target=self._pump_stream,
            args=(self.proc.stdout, self._stdout_ring, True),
            daemon=True,
            name=f"supervisor-stdout-{self.robot_name}",
        )
        self._stderr_thread = threading.Thread(
            target=self._pump_stream,
            args=(self.proc.stderr, self._stderr_ring, False),
            daemon=True,
            name=f"supervisor-stderr-{self.robot_name}",
        )
        self._stdout_thread.start()
        self._stderr_thread.start()

        deadline = time.monotonic() + self.ready_timeout_s
        while time.monotonic() < deadline:
            if self._ready_event.wait(timeout=0.1):
                assert self.endpoints is not None
                logger.info(
                    "AdapterSupervisor: %s ready on cmd=%s tel=%s",
                    self.robot_name, self.endpoints.cmd, self.endpoints.tel,
                )
                return self.endpoints
            if self.proc.poll() is not None:
                self._join_stream_threads(timeout=1.0)
                _close_stdin(self.proc)
                raise SubprocessStartFailure(
                    f"Adapter subprocess for {self.robot_name!r} exited "
                    f"(code={self.proc.returncode}) before signalling ready.\n"
                    f"stderr:\n" + "\n".join(list(self._stderr_ring)[-30:]),
                    exit_code=self.proc.returncode,
                )

        self._terminate_forcefully()
        _close_stdin(self.proc)
        raise SubprocessReadyTimeout(
            f"Adapter subprocess for {self.robot_name!r} did not signal ready "
            f"within {self.ready_timeout_s:.1f}s. If this robot is slow to start, "
            f"raise ready_timeout_s in load_adapter() or READY_TIMEOUT_S on the adapter class."
        )

    def stop(self) -> int | None:
        if self.proc is None:
            return None

        if self.proc.poll() is None:
            logger.info("AdapterSupervisor: sending SIGTERM to %s", self.robot_name)
            try:
                self.proc.terminate()
            except ProcessLookupError:
                pass
            if not wait_for_exit(self.proc, self.kill_timeout_s):
                logger.warning(
                    "AdapterSupervisor: %s ignored SIGTERM after %.1fs, "
                    "escalating to SIGKILL",
                    self.robot_name, self.kill_timeout_s,
                )
                self._terminate_forcefully()

        self._join_stream_threads(timeout=1.0)
        _close_stdin(self.proc)
        return self.proc.returncode

    def leave_holding(self) -> None:
        """Leave the driver running and holding the arm. A holding driver ignores the closed watchdog pipe."""
        proc = self.proc
        if proc is None:
            return
        if proc.stdin is not None:
            _WATCHDOG_PIPES.discard(proc.stdin)
            try:
                proc.stdin.close()
            except OSError:
                pass
        self._join_stream_threads(timeout=1.0)
        self.left_holding = True
        logger.info("AdapterSupervisor: left %s running, holding (pid %s)", self.robot_name, proc.pid)

    def poll(self) -> int | None:
        if self.proc is None:
            return None
        return self.proc.poll()

    def is_alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def check_alive_or_raise(self) -> None:
        if self.proc is None:
            raise SupervisorError(
                f"AdapterSupervisor({self.robot_name!r}) not started"
            )
        code = self.proc.poll()
        if code is not None:
            raise AdapterProcessDied(
                robot_name=self.robot_name,
                exit_code=code,
                stderr_tail=list(self._stderr_ring),
            )

    def stderr_tail(self, n: int = 30) -> list[str]:
        return list(self._stderr_ring)[-n:]

    def _build_argv(self) -> list[str]:
        exe = self.python_exe or sys.executable
        argv = [
            exe,
            "-m",
            "monorobot.hal.subprocess_entry",
            "--robot", self.robot_name,
            "--adapter-module", self.adapter_module,
            "--adapter-class", self.adapter_class,
            "--tel-hz", str(self.tel_hz),
        ]
        if self.cmd_port is not None:
            argv += ["--cmd-port", str(self.cmd_port)]
        if self.tel_port is not None:
            argv += ["--tel-port", str(self.tel_port)]
        argv.append("--watch-stdin")
        if self.heartbeat_timeout_s > 0:
            argv += ["--heartbeat-timeout-s", str(self.heartbeat_timeout_s)]
        if self.adapter_kwargs:
            argv += ["--kwargs-json", serialize_adapter_kwargs(self.adapter_kwargs)]
        return argv

    def _build_env(self) -> dict[str, str]:
        env = dict(os.environ)
        strip_keys(env)
        env.setdefault("PYTHONUNBUFFERED", "1")
        if "MONOROBOT_LOG_LEVEL" not in env:
            env["MONOROBOT_LOG_LEVEL"] = logging.getLevelName(
                logger.getEffectiveLevel()
            )
        return env

    def _pump_stream(
        self,
        stream: Any,
        ring: collections.deque,
        watch_for_ready: bool,
    ) -> None:
        forwarder = self._forwarder
        source = f"driver.{self.robot_name}"
        level = "INFO" if watch_for_ready else "WARNING"
        try:
            for line in iter(stream.readline, ""):
                line = line.rstrip("\n")
                ring.append(line)
                if forwarder is not None and not line.startswith(_READY_PREFIX):
                    forwarder.put(source, line, level=level)
                if watch_for_ready and not self._ready_event.is_set():
                    if line.startswith(_READY_PREFIX):
                        parts = line[len(_READY_PREFIX):].split(maxsplit=2)
                        if len(parts) >= 2:
                            self.endpoints = SubprocessEndpoints(
                                cmd=parts[0], tel=parts[1]
                            )
                            self._ready_event.set()
                        else:
                            ring.append(
                                f"[supervisor] malformed READY line: {line!r}"
                            )
        except (ValueError, OSError):
            pass
        finally:
            try:
                stream.close()
            except Exception:  # noqa: BLE001
                pass

    def _join_stream_threads(self, timeout: float) -> None:
        for t in (self._stdout_thread, self._stderr_thread):
            if t is not None and t.is_alive():
                t.join(timeout=timeout)

    def _terminate_forcefully(self) -> None:
        assert self.proc is not None
        try:
            self.proc.kill()
        except ProcessLookupError:
            return
        try:
            self.proc.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            logger.error(
                "AdapterSupervisor: %s survived SIGKILL for >1s — OS may have zombied it.",
                self.robot_name,
            )

    def __enter__(self) -> AdapterSupervisor:
        self.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.stop()

def wait_for_exit(proc: subprocess.Popen, timeout: float) -> bool:
    """True once ``proc`` exits within ``timeout`` s.

    ``Popen.wait(timeout=...)`` polls with sleeps up to 50 ms, so a plain ``wait()`` runs on a thread instead.
    """
    if proc.poll() is not None:
        return True
    done = threading.Event()

    def wait() -> None:
        try:
            proc.wait()
        finally:
            done.set()

    try:
        threading.Thread(target=wait, daemon=True, name=f"exit-wait-{proc.pid}").start()
    except RuntimeError:
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            return False
        return True
    return done.wait(timeout)

def _close_stdin(proc: subprocess.Popen) -> None:
    """Call only once the child has exited: closing its watchdog pipe earlier stops the robot."""
    if proc.stdin is not None:
        try:
            proc.stdin.close()
        except OSError:
            pass

# A child forked without exec inherits these pipe ends and, holding them open, hides this process's death.
_WATCHDOG_PIPES: weakref.WeakSet = weakref.WeakSet()

def _hold_watchdog_pipe(proc: subprocess.Popen) -> None:
    if proc.stdin is not None:
        _WATCHDOG_PIPES.add(proc.stdin)

def _release_watchdog_pipes_after_fork() -> None:
    """Point each inherited pipe end at the null device; the descriptor stays open so its later close is safe."""
    for stream in list(_WATCHDOG_PIPES):
        try:
            fd = stream.fileno()
            null = os.open(os.devnull, os.O_WRONLY)
            os.dup2(null, fd)
            os.close(null)
        except (OSError, ValueError):
            pass

if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_release_watchdog_pipes_after_fork)

_CONFIG_TAG = "__monorobot_config__"

def serialize_adapter_kwargs(kwargs: dict[str, Any]) -> str:
    def _default(obj: Any) -> Any:
        if isinstance(obj, Path):
            return {_CONFIG_TAG: True, "type": "path", "value": str(obj)}
        raise TypeError(
            f"Cannot serialize adapter kwargs: {type(obj).__name__} is not "
            "JSON-native. Convert to a string / dict before passing, or use "
            "isolate=False for in-process adapters."
        )

    return json.dumps(kwargs, default=_default)

def deserialize_adapter_kwargs(payload: str) -> dict[str, Any]:
    def _object_hook(d: dict[str, Any]) -> Any:
        if d.get(_CONFIG_TAG) is True:
            kind = d.get("type")
            if kind == "path":
                return Path(d["value"])
            raise ValueError(f"Unknown config-tagged type: {kind!r}")
        return d

    return json.loads(payload, object_hook=_object_hook)

def _verify_subprocess_entry_importable() -> None:
    import importlib.util
    if importlib.util.find_spec("monorobot.hal.subprocess_entry") is None:
        from monorobot.install_hints import core_hint

        raise SupervisorError(
            "monorobot.hal.subprocess_entry not importable in this env. "
            + core_hint("monorobot.hal.subprocess_entry", checkout="Reinstall monorobot or check PYTHONPATH") + "."
        )

_verify_subprocess_entry_importable()

def choose_transport(robot_name: str, slot: str, port: int | None) -> str:
    """The fastest bindable ZMQ endpoint for a local subprocess socket.

    ipc:// on Linux only: on macOS it is no faster and ``$TMPDIR`` paths overflow the 104-byte socket path limit;
    pyzmq has no ipc on Windows. With ``port=None``, read the bound port back from ``LAST_ENDPOINT``.
    """
    if sys.platform == "linux":
        base = os.environ.get("XDG_RUNTIME_DIR") or "/tmp"
        pid = os.getpid()
        path = f"{base}/convex-{robot_name}-{slot}-{pid}.sock"
        # Linux caps socket paths at 108 bytes; longer ones fall back to TCP.
        if len(path) < 100:
            return f"ipc://{path}"
    if port is None:
        return "tcp://127.0.0.1:*"
    return f"tcp://127.0.0.1:{port}"


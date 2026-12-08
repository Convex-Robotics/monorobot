"""Running ``monorobot serve`` as a process: ``serve.json``, the ready line, and when to exit.

Serve exits when the pipe on its stdin closes, so it never outlives the app that started it.
"""

from __future__ import annotations

import importlib
import json
import logging
import os
import select
import signal
import stat
import sys
import threading
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, TextIO

from monorobot import __version__, switches
from monorobot.fileio import write_private_atomic
from monorobot.paths import ensure_private_dir, monorobot_home
from monorobot.proc import unblock_signals
from monorobot.serve.api import API_VERSION
from monorobot.serve.server import DEFAULT_ORIGINS, MAX_CONNECTIONS, SHELL_KEY_RE, EngineServer

log = logging.getLogger("monorobot.serve")

SIGNAL_LOOK_S = 0.1

READY_PREFIX = "MONOROBOT_SERVE_READY"
STATE_FILENAME = "serve.json"
FD_LIMIT_TARGET = 4096
MIN_CONNECTIONS = 16
SHELL_KEY_TIMEOUT_S = 10.0
MAX_SHELL_KEY_LINE = 128
PRELOAD = (("numpy", "NumPy"), ("cv2", "OpenCV"))


class ShellKeyError(ValueError):
    """The message never holds what was read from stdin."""


def read_shell_key(fd: int, *, timeout: float = SHELL_KEY_TIMEOUT_S) -> str:
    """Reads one byte at a time: what follows the line must stay in the pipe for the stdin watcher."""
    line = bytearray()
    deadline = time.monotonic() + timeout
    while True:
        left = deadline - time.monotonic()
        if left <= 0:
            raise ShellKeyError(f"no shell key arrived on stdin within {timeout:g} s")
        try:
            readable, _, _ = select.select([fd], [], [], left)
        except (OSError, ValueError) as exc:
            raise ShellKeyError(f"stdin can't be read for the shell key: {exc}") from None
        if not readable:
            continue
        try:
            byte = os.read(fd, 1)
        except BlockingIOError:
            continue
        except OSError as exc:
            raise ShellKeyError(f"stdin can't be read for the shell key: {exc}") from None
        if not byte:
            raise ShellKeyError("stdin closed before the shell key line")
        if byte == b"\n":
            break
        line += byte
        if len(line) > MAX_SHELL_KEY_LINE:
            raise ShellKeyError("the shell key line is too long")
    key = line.decode("ascii", errors="replace").rstrip("\r")
    if not SHELL_KEY_RE.fullmatch(key):
        raise ShellKeyError("the shell key must be one line of 43 URL-safe characters")
    return key


def state_path() -> Path:
    return monorobot_home() / STATE_FILENAME


def write_state(server: EngineServer, path: Path | None = None) -> Path:
    path = path or state_path()
    ensure_private_dir(path.parent)
    payload: dict[str, Any] = {
        "url": server.url,
        "port": server.port,
        "token": server.token,
        "pid": os.getpid(),
        "api": API_VERSION,
        "version": __version__,
        "started_at": int(time.time()),
    }
    return write_private_atomic(path, json.dumps(payload, indent=2) + "\n")


def remove_state(path: Path, token: str) -> None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if isinstance(data, dict) and data.get("token") == token:
        try:
            path.unlink()
        except FileNotFoundError:
            pass


def ready_line(server: EngineServer) -> str:
    return f"{READY_PREFIX} {server.port} {server.token}"


def switch_notes() -> list[str]:
    notes: list[str] = []
    if switches.test_seams():
        notes.append(f"test seams on: GitHub calls go to {switches.github_endpoints().api}")
    if switches.sim_only():
        notes.append("sim only: no serial port is opened")
    if switches.fake_encoder():
        notes.append("fake encoder: every video is a gray H.264 stream, and no codec is downloaded")
    elif switches.openh264_library():
        notes.append(f"video codec from MONOROBOT_OPENH264: {switches.openh264_library()}, nothing downloaded")
    if switches.openh264_url():
        notes.append(f"test seams on: the video codec is downloaded from {switches.openh264_url()}")
    if switches.recording_test_times():
        notes.append(f"recording times for tests: a {switches.recording_cap_s()} s cap, kept "
                     f"{switches.recording_keep_s()} s after a run, the sweeper every 5 s")
    return notes


def _watch_stdin(fd: int, on_eof: Callable[[str], None]) -> None:
    """End of file on ``fd`` means the parent is gone.

    A non-blocking pipe fails an empty read with EAGAIN, which is not the end. Its flags are shared with the
    parent, so they stay as they are.
    """
    try:
        while True:
            select.select([fd], [], [])
            try:
                if not os.read(fd, 4096):
                    break
            except BlockingIOError:
                continue
    except (OSError, ValueError):
        pass
    on_eof("stdin closed")


def raise_fd_limit(target: int = FD_LIMIT_TARGET) -> int | None:
    """A Mac app opened from Finder starts with a soft limit of 256 open files, and serve inherits it."""
    try:
        import resource
    except ImportError:
        return None
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    except (OSError, ValueError):
        return None
    wanted = target if hard == resource.RLIM_INFINITY else min(target, hard)
    if soft != resource.RLIM_INFINITY and soft < wanted:
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (wanted, hard))
        except (OSError, ValueError) as exc:
            log.debug("could not raise the open-file limit from %d: %s", soft, exc)
        else:
            soft = wanted
    return soft


def preload(import_module: Callable[[str], Any] = importlib.import_module) -> list[str]:
    """The first import of a library can take many seconds while macOS checks it. Serve must not be answering
    yet then: a Stop could arrive at that moment."""
    loaded: list[str] = []
    for module, name in PRELOAD:
        try:
            import_module(module)
        except Exception as exc:  # noqa: BLE001 - a broken install raises anything; serve goes on
            log.warning("%s could not be loaded (%s: %s); serve goes on without it", name, type(exc).__name__, exc)
        else:
            loaded.append(module)
    return loaded


def connection_budget(fd_limit: int | None) -> int:
    if fd_limit is None:
        return MAX_CONNECTIONS
    return max(MIN_CONNECTIONS, min(MAX_CONNECTIONS, fd_limit // 4))


def run(
    *,
    port: int = 0,
    origins: Iterable[str] = DEFAULT_ORIGINS,
    stdout: TextIO | None = None,
    stdin_fd: int | None = 0,
    watch_stdin: bool | None = None,
    shell_key_stdin: bool = False,
    clips_dir: Path | None = None,
) -> int:
    stdout = stdout or sys.stdout
    shell_key: str | None = None
    if shell_key_stdin:
        if stdin_fd is None:
            raise ShellKeyError("no stdin to read the shell key from")
        shell_key = read_shell_key(stdin_fd)
    for note in switch_notes():
        log.warning("%s", note)
    fd_limit = raise_fd_limit()
    preload()
    server = EngineServer(
        port=port, origins=origins, max_connections=connection_budget(fd_limit), shell_key=shell_key,
        clips_dir=clips_dir,
    )
    stopping = threading.Event()
    reason: list[str] = []

    def stop(why: str) -> None:
        if not stopping.is_set():
            reason.append(why)
            stopping.set()

    if watch_stdin is None:
        watch_stdin = stdin_fd is not None and is_parent_pipe(stdin_fd)
    server.on_exit_request = stop

    previous: dict[int, Any] = {}
    unblocked: list[int] = []
    # The handler only notes the signal. Setting the Event from it could deadlock: the signal may land while this
    # thread holds the Event's own lock, inside its timed wait.
    signalled: list[str] = []
    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGTERM, signal.SIGINT, getattr(signal, "SIGHUP", None)):
            if sig is not None:
                previous[sig] = signal.signal(
                    sig, lambda signum, _frame: signalled.append(signal.Signals(signum).name),
                )
        # A signal mask is inherited: when the parent blocked these signals, the handlers above never run.
        unblocked = unblock_signals(previous)
        if unblocked:
            log.info("signals %s were blocked by the process that started serve; unblocked, so they stop it",
                     ", ".join(signal.Signals(sig).name for sig in unblocked))

    path = state_path()
    try:
        write_state(server, path)
        server.start()
        stdout.write(ready_line(server) + "\n")
        stdout.flush()
        log.info("serving on %s (allowed origins: %s)", server.url, ", ".join(sorted(server.origins)) or "none")
        if watch_stdin and stdin_fd is not None:
            threading.Thread(target=_watch_stdin, args=(stdin_fd, stop), daemon=True, name="serve-stdin").start()
        while not stopping.wait(SIGNAL_LOOK_S):
            if signalled:
                stop(signalled[0])
        log.info("stopping: %s", reason[0] if reason else "asked to")
    finally:
        server.stop()
        remove_state(path, server.token)
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        if unblocked:
            signal.pthread_sigmask(signal.SIG_BLOCK, unblocked)
    return 0


def is_parent_pipe(fd: int) -> bool:
    try:
        mode = os.fstat(fd).st_mode
    except OSError:
        return False
    return stat.S_ISFIFO(mode) or stat.S_ISSOCK(mode)


__all__ = [
    "PRELOAD",
    "READY_PREFIX",
    "SHELL_KEY_TIMEOUT_S",
    "STATE_FILENAME",
    "ShellKeyError",
    "connection_budget",
    "is_parent_pipe",
    "preload",
    "raise_fd_limit",
    "read_shell_key",
    "ready_line",
    "remove_state",
    "run",
    "state_path",
    "switch_notes",
    "write_state",
]

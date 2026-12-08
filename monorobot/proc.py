"""The one place the engine starts and stops child processes.

A child's environment is built from an allowlist (``child_env``), never copied from the parent's, so no
app, build or helper sees a credential. That is not isolation: a child still runs as the user.
"""

from __future__ import annotations

import fnmatch
import logging
import os
import signal
import subprocess
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import IO, Any

from monorobot import switches

log = logging.getLogger("monorobot.proc")

ALLOWED: tuple[str, ...] = (
    "PATH", "HOME", "USER", "LOGNAME", "SHELL", "TERM", "LANG", "TMPDIR", "TZ",
    "HF_HOME", "HF_LEROBOT_HOME", "HF_LEROBOT_CALIBRATION",
    "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY",
    "http_proxy", "https_proxy", "all_proxy", "no_proxy",
    "SSL_CERT_FILE", "SSL_CERT_DIR",
    "MONOROBOT_HOME",
)
ALLOWED_PATTERNS: tuple[str, ...] = ("LC_*", "MONOROBOT_*")
# Also copied on Linux: PulseAudio and PipeWire keep their sockets under XDG_RUNTIME_DIR, and lerobot
# keeps its calibration folder under XDG_CACHE_HOME.
ALLOWED_ON_LINUX: tuple[str, ...] = ("XDG_RUNTIME_DIR", "PULSE_SERVER", "PIPEWIRE_RUNTIME_DIR", "XDG_CACHE_HOME")
DISPLAY_AND_BUS: tuple[str, ...] = ("DISPLAY", "WAYLAND_DISPLAY", "XAUTHORITY", "DBUS_SESSION_BUS_ADDRESS")
# With XDG_RUNTIME_DIR set, GLib, libdbus and sd-bus fall back to $XDG_RUNTIME_DIR/bus, and libwayland to
# wayland-0 there. An address under /dev/null can never hold a socket. X11 has no fallback without DISPLAY.
BLOCKED_ON_LINUX: dict[str, str] = {
    "DBUS_SESSION_BUS_ADDRESS": "unix:path=/dev/null/no-session-bus",
    "WAYLAND_DISPLAY": "/dev/null/no-wayland-display",
}
# Never copied, whatever the patterns say: credentials, the test seams' addresses, the display and the bus.
# The other test switches, sim only among them, must reach children.
REFUSED: tuple[str, ...] = (
    "MONOROBOT_GITHUB_TOKEN", "MONOROBOT_SIGNING_KEY", switches.TEST_SEAMS_ENV, *switches.GITHUB_URL_VARS,
    switches.OPENH264_URL_ENV, switches.MODELS_URL_ENV, *DISPLAY_AND_BUS,
)
REFUSED_PATTERNS: tuple[str, ...] = ("MONOROBOT_GITHUB_*_URL",)


def _allowed(name: str) -> bool:
    if name in REFUSED or any(fnmatch.fnmatchcase(name, p) for p in REFUSED_PATTERNS):
        return False
    if sys.platform == "linux" and name in ALLOWED_ON_LINUX:
        return True
    return name in ALLOWED or any(fnmatch.fnmatchcase(name, p) for p in ALLOWED_PATTERNS)


def child_env(extra: Mapping[str, str] | None = None, *, environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """A child's environment: the allowlisted part of ``environ`` (this process's by default), then ``extra``."""
    source = os.environ if environ is None else environ
    env = {name: value for name, value in source.items() if _allowed(name)}
    if sys.platform == "linux":
        env.update(BLOCKED_ON_LINUX)
    if extra:
        env.update({str(k): str(v) for k, v in extra.items()})
    return env


def spawn_group(
    argv: Sequence[str],
    *,
    env: Mapping[str, str],
    cwd: str | Path | None = None,
    stdin: int | IO[Any] | None = subprocess.DEVNULL,
    stdout: int | IO[Any] | None = None,
    stderr: int | IO[Any] | None = None,
    text: bool = False,
) -> subprocess.Popen:
    """Start ``argv`` in its own process group (its pgid is its pid), with exactly ``env``.

    ``env`` is required, built with ``child_env``: a child never inherits the parent's environment
    by accident. Its own group keeps a terminal's Ctrl+C away from it and lets ``kill_group`` stop
    it with everything it started.
    """
    if not isinstance(env, Mapping):
        raise TypeError("spawn_group needs env= built with child_env()")
    return subprocess.Popen(
        list(argv),
        env=dict(env),
        cwd=None if cwd is None else str(cwd),
        stdin=stdin,
        stdout=stdout,
        stderr=stderr,
        text=text,
        start_new_session=True,
    )


def run(
    argv: Sequence[str], *, env: Mapping[str, str], timeout: float, cwd: str | Path | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a short command to its end with exactly ``env`` and stdin closed; its output as text.

    Not for work a cancel must stop (that is ``spawn_group``). Raises what ``subprocess.run``
    raises: ``OSError``, ``subprocess.TimeoutExpired``.
    """
    if not isinstance(env, Mapping):
        raise TypeError("run needs env= built with child_env()")
    return subprocess.run(
        list(argv), env=dict(env), stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace",
        timeout=timeout, check=False, cwd=None if cwd is None else str(cwd),
    )


def unblock_signals(signals: Iterable[int | None]) -> list[int]:
    """Unblock ``signals`` in this thread; return the ones that were blocked, sorted (None entries are skipped).

    A signal mask is inherited across ``fork`` and ``exec`` and Python never touches it, so a handler
    for a signal the parent left blocked never runs. Call it from the main thread, where the handlers
    are installed, before other threads start: they inherit its mask.
    """
    wanted = {int(sig) for sig in signals if sig is not None}
    if not wanted or not hasattr(signal, "pthread_sigmask"):
        return []
    try:
        before = signal.pthread_sigmask(signal.SIG_UNBLOCK, wanted)
    except (OSError, ValueError):
        return []
    return sorted(int(sig) for sig in before if int(sig) in wanted)


def kill_group(pgid: int, sig: int) -> bool:
    """Send ``sig`` to the process group ``pgid``. True when sent, or when the group is already gone.

    False when refused or not allowed: the caller then signals the pid alone. Groups 0 and 1 and
    the caller's own are refused, since they would signal this process or everything the user runs.
    """
    if pgid <= 1 or pgid == os.getpgrp():
        log.error("refusing to signal process group %d: %s", pgid,
                  "that is this process's own group" if pgid > 1 else "not a child's group")
        return False
    try:
        os.killpg(pgid, sig)
    except ProcessLookupError:
        return True
    except PermissionError as exc:
        log.warning("could not signal process group %d: %s", pgid, exc)
        return False
    return True


__all__ = [
    "ALLOWED", "ALLOWED_ON_LINUX", "ALLOWED_PATTERNS", "BLOCKED_ON_LINUX", "DISPLAY_AND_BUS", "REFUSED",
    "REFUSED_PATTERNS", "child_env", "kill_group", "run", "spawn_group", "unblock_signals",
]

from __future__ import annotations

import logging
import os
import re
import sys
import threading
from dataclasses import dataclass

logger = logging.getLogger(__name__)

LOOKUP_DEADLINE_S = 0.5

_INTERPRETER_RE = re.compile(r"python[0-9.]*", re.IGNORECASE)


@dataclass(frozen=True)
class Holder:
    pid: int
    program: str

    def __str__(self) -> str:
        return f"{self.program} (pid {self.pid})"


def _proc_root() -> str | None:
    return "/proc" if sys.platform.startswith("linux") else None


def port_holders(device: str, *, proc: str | None = None) -> list[Holder]:
    root = proc if proc is not None else _proc_root()
    if root is not None:
        return _from_proc(device, root)
    if sys.platform == "darwin":
        return _from_libproc(device)
    return []


def _from_proc(device: str, root: str) -> list[Holder]:
    try:
        target = os.path.realpath(device, strict=True)
    except OSError:
        return []
    try:
        entries = os.listdir(root)
    except OSError:
        return []
    me = os.getpid()
    found: list[Holder] = []
    for entry in entries:
        if not entry.isdigit() or int(entry) == me:
            continue
        process = os.path.join(root, entry)
        if _has_open(os.path.join(process, "fd"), target):
            found.append(Holder(int(entry), _program(process, int(entry))))
    return sorted(found, key=lambda holder: holder.pid)


def _has_open(fd_folder: str, target: str) -> bool:
    try:
        fds = os.listdir(fd_folder)
    except OSError:             # another account's process, or one that just ended
        return False
    for fd in fds:
        try:
            if os.readlink(os.path.join(fd_folder, fd)) == target:
                return True
        except OSError:         # closed meanwhile
            continue
    return False


def _one_device(target: str) -> set[str]:
    """The real paths that reach the device at ``target`` (a real path): itself, and on macOS its twin node.

    macOS's serial driver makes ``cu.<name>`` (call-out) and ``tty.<name>`` (dial-in) for each port,
    in the same folder; a twin that isn't there is left out.
    """
    folder, name = os.path.split(target)
    for mine, other in (("cu.", "tty."), ("tty.", "cu.")):
        if name.startswith(mine) and len(name) > len(mine):
            try:
                return {target, os.path.realpath(os.path.join(folder, other + name[len(mine):]), strict=True)}
            except OSError:
                break
    return {target}


_stuck: threading.Thread | None = None
_stuck_guard = threading.Lock()


def _stuck_lookup() -> bool:
    global _stuck
    with _stuck_guard:
        if _stuck is not None and not _stuck.is_alive():
            _stuck = None
        return _stuck is not None


def _from_libproc(device: str) -> list[Holder]:
    global _stuck
    try:
        targets = _one_device(os.path.realpath(device, strict=True))
    except OSError:
        return []
    if _stuck_lookup():
        return []
    found: list[Holder] = []
    reading: list[int] = []
    done = threading.Event()

    def look() -> None:
        try:
            found.extend(_scan_libproc(targets, reading))
        finally:
            done.set()

    worker = threading.Thread(target=look, daemon=True, name="port-holders")
    try:
        worker.start()
    except RuntimeError as exc:
        logger.warning("Could not look for programs that hold %s (%s); its lock check decides", device, exc)
        return []
    if done.wait(LOOKUP_DEADLINE_S):
        return sorted(found, key=lambda holder: holder.pid)
    with _stuck_guard:
        _stuck = worker
    logger.warning(
        "Looking for programs that hold %s took over %g s (stuck reading pid %s's open files; a file on a network "
        "share that doesn't answer does that), so its lock check decides until that lookup ends",
        device, LOOKUP_DEADLINE_S, reading[-1] if reading else "?",
    )
    return []


def _scan_libproc(targets: set[str], reading: list[int]) -> list[Holder]:
    from monorobot.detect import libproc

    try:
        everyone = libproc.pids()
    except libproc.Unavailable:
        return []
    me = os.getpid()
    found: list[Holder] = []
    for pid in everyone:
        if pid == me:
            continue
        reading.append(pid)
        opened = libproc.open_paths(pid)
        if opened and not targets.isdisjoint(opened):
            found.append(Holder(pid, _program_name(libproc.command_line(pid), libproc.name(pid), pid)))
    return found


def _program(process: str, pid: int) -> str:
    try:
        with open(os.path.join(process, "cmdline"), "rb") as f:
            argv = [arg.decode("utf-8", "replace") for arg in f.read().split(b"\0") if arg]
    except OSError:
        argv = []
    try:
        with open(os.path.join(process, "comm"), encoding="utf-8", errors="replace") as f:
            comm = f.read().strip()
    except OSError:
        comm = ""
    return _program_name(argv, comm, pid)


def _program_name(argv: list[str], comm: str, pid: int) -> str:
    argv = [arg for arg in argv if arg]
    if argv:
        name = os.path.basename(argv[0])
        rest = argv[1:]
        if _INTERPRETER_RE.fullmatch(name) and rest:
            if rest[0] == "-m" and len(rest) > 1:
                return rest[1]
            if not rest[0].startswith("-"):
                return os.path.basename(rest[0])
        if name:
            return name
    return comm or f"pid {pid}"


def holders_text(holders: list[Holder] | tuple[Holder, ...]) -> str:
    return ", ".join(str(holder) for holder in holders)


__all__ = ["Holder", "holders_text", "port_holders"]

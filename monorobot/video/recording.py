"""A run recording's folder, ``~/.monorobot/recordings/<run_id>/``: its files, and what both sides do with them.

``stills.bin`` and ``summary.bin`` are picture logs of pipe-framed JPEGs. The child only appends, and compacts by
renaming a new file over the old one; a reader reads every record from one descriptor, so it never mixes two
generations.
"""

from __future__ import annotations

import contextlib
import errno
import os
import re
import stat
import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from monorobot.video import mp4
from monorobot.video.pipe import HEADER, MAX_PICTURE_BYTES

RECORDING_FILE = "recording.json"
STILLS_FILE = "stills.bin"
SUMMARY_FILE = "summary.bin"
PARTS_DIR = "parts"
STILL_WIDTH = 160                 # px: the timeline's filmstrip
STILL_QUALITY = 70
SUMMARY_MOST = 600                # summary pictures kept before every other one goes
SUMMARY_STEP_MS = 100             # their first spacing: every picture of the hub's 10 a second
COMPACT_AT_BYTES = 1024 * 1024    # a log is rewritten once its dropped bytes reach this and its live ones
_CHUNK_RE = re.compile(r"chunk-[0-9]{6}\.m4s")


@dataclass(frozen=True)
class Entry:
    """One record of a picture log: ``offset`` is where its JPEG starts."""

    t_ms: int
    offset: int
    size: int


def _open_append(path: Path) -> BinaryIO:
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags, 0o600)
    with contextlib.suppress(OSError):
        if os.fstat(fd).st_mode & 0o077:
            os.fchmod(fd, 0o600)
    return os.fdopen(fd, "ab")


def scan(fd: int, size: int, start: int = 0, after_ms: int | None = None) -> tuple[list[Entry], int]:
    """``(entries, where the last whole one ends)`` from byte ``start``.

    A record cut short, a length over the pipe's cap or a time that goes back ends the list.
    """
    entries: list[Entry] = []
    pos = start
    last = after_ms
    while pos + HEADER.size <= size:
        head = os.pread(fd, HEADER.size, pos)
        if len(head) < HEADER.size:
            break
        t_ms, length = HEADER.unpack(head)
        if length == 0 or length > MAX_PICTURE_BYTES or pos + HEADER.size + length > size:
            break
        if last is not None and t_ms < last:
            break
        entries.append(Entry(t_ms, pos + HEADER.size, length))
        last = t_ms
        pos += HEADER.size + length
    return entries, pos


class PictureLog:
    """The child's side of a picture log. Dropped records stay in the file as dead bytes until ``compact``."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.entries: list[Entry] = []
        self.dead_bytes = 0
        self._out: BinaryIO | None = _open_append(self.path)
        self._end = self._out.tell()

    @property
    def live_bytes(self) -> int:
        return sum(HEADER.size + entry.size for entry in self.entries)

    def append(self, t_ms: int, data: bytes) -> None:
        if self._out is None:
            raise ValueError(f"{self.path.name} is closed")
        record = HEADER.pack(int(t_ms), len(data)) + data
        self._out.write(record)
        self._out.flush()
        self.entries.append(Entry(int(t_ms), self._end + HEADER.size, len(data)))
        self._end += len(record)

    def drop_before(self, t_ms: int) -> None:
        keep = [entry for entry in self.entries if entry.t_ms >= t_ms]
        if len(keep) == len(self.entries):
            return
        self.dead_bytes += sum(HEADER.size + entry.size for entry in self.entries if entry.t_ms < t_ms)
        self.entries = keep
        if self.dead_bytes >= max(COMPACT_AT_BYTES, self.live_bytes):
            self.compact()

    def compact(self, keep: Callable[[Entry], bool] | None = None) -> None:
        if self._out is None:
            return
        kept = [entry for entry in self.entries if keep is None or keep(entry)]
        tmp = self.path.with_name(f".{self.path.name}.tmp")
        self._out.flush()
        entries: list[Entry] = []
        with open(self.path, "rb") as source:
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0), 0o600)
            with os.fdopen(fd, "wb") as out:
                pos = 0
                for entry in kept:
                    source.seek(entry.offset)
                    data = source.read(entry.size)
                    if len(data) != entry.size:
                        break
                    out.write(HEADER.pack(entry.t_ms, entry.size) + data)
                    entries.append(Entry(entry.t_ms, pos + HEADER.size, entry.size))
                    pos += HEADER.size + entry.size
        os.replace(tmp, self.path)
        self._out.close()
        self._out = _open_append(self.path)
        self._end = self._out.tell()
        self.entries = entries
        self.dead_bytes = 0

    def close(self) -> None:
        if self._out is not None:
            with contextlib.suppress(OSError):
                self._out.close()
            self._out = None


class SummaryPictures:
    """One picture per ``step_ms`` of recording time; past ``most`` kept, every other one goes and the step doubles."""

    def __init__(self, log: PictureLog, *, most: int = SUMMARY_MOST, step_ms: int = SUMMARY_STEP_MS) -> None:
        self.log = log
        self.most = most
        self.step_ms = step_ms
        self._last_slot: int | None = None

    def offer(self, t_ms: int, jpeg: bytes) -> bool:
        slot = t_ms // self.step_ms
        if self._last_slot is not None and slot <= self._last_slot:
            return False
        if len(self.log.entries) >= self.most:
            self._thin()
            slot = t_ms // self.step_ms
            if self._last_slot is not None and slot <= self._last_slot:
                return False
        self.log.append(t_ms, jpeg)
        self._last_slot = slot
        return True

    def _thin(self) -> None:
        while len(self.log.entries) >= self.most:
            self.step_ms *= 2
            seen: set[int] = set()
            keep: set[int] = set()
            for entry in self.log.entries:
                slot = entry.t_ms // self.step_ms
                if slot not in seen:
                    seen.add(slot)
                    keep.add(entry.t_ms)
            self.log.compact(lambda entry: entry.t_ms in keep)
        self._last_slot = self.log.entries[-1].t_ms // self.step_ms if self.log.entries else None


class LogReader:
    """Serve's side of a picture log, read again only as far as the file grew."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self._key: tuple[int, int] | None = None     # (device, inode) of the generation read
        self._entries: list[Entry] = []
        self._end = 0

    def read(self, pick: Callable[[list[Entry]], Iterable[Entry]]) -> list[tuple[Entry, bytes]]:
        """``pick(entries)`` chooses records, whose JPEGs come from the same file. ``FileNotFoundError`` when none."""
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
        with self._lock:
            fd = os.open(self.path, flags)
            try:
                return self._read(fd, pick)
            finally:
                os.close(fd)

    def _read(self, fd: int, pick: Callable[[list[Entry]], Iterable[Entry]]) -> list[tuple[Entry, bytes]]:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise FileNotFoundError(errno.ENOENT, "not a picture log", str(self.path))
        key = (info.st_dev, info.st_ino)
        if key != self._key or info.st_size < self._end:
            self._key, self._entries, self._end = key, [], 0
        last = self._entries[-1].t_ms if self._entries else None
        more, self._end = scan(fd, info.st_size, self._end, last)
        self._entries.extend(more)
        out = []
        for entry in pick(list(self._entries)):
            data = os.pread(fd, entry.size, entry.offset)
            if len(data) == entry.size:
                out.append((entry, data))
        return out

    def entries(self) -> list[Entry]:
        found: list[Entry] = []
        self.read(lambda entries: found.extend(entries) or [])
        return found


def at_or_before(entries: list[Entry], t_ms: int, *, not_before: int = 0) -> Entry | None:
    found = None
    for entry in entries:
        if entry.t_ms > t_ms:
            break
        if entry.t_ms >= not_before:
            found = entry
    return found


def summary_frames(entries: list[Entry], from_ms: int, speed: float, frames: int) -> list[Entry]:
    """Frame ``i`` shows the kept picture nearest before ``from_ms + i * speed * 100`` ms, else the first kept one."""
    kept = [entry for entry in entries if entry.t_ms >= from_ms]
    if not kept:
        return []
    out = []
    j = 0
    for i in range(frames):
        target = from_ms + i * speed * 100
        while j + 1 < len(kept) and kept[j + 1].t_ms <= target:
            j += 1
        out.append(kept[j])
    return out


def lock(folder: Path, *, wait: bool = False) -> int | None:
    """The descriptor holding the folder's exclusive lock, or None when another process holds it; closing it lets go."""
    import fcntl

    fd = os.open(folder, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0))
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
    except BlockingIOError:
        os.close(fd)
        return None
    except BaseException:
        os.close(fd)
        raise
    return fd


def folder_size(folder: Path) -> int:
    total = 0
    for place in (Path(folder), Path(folder) / PARTS_DIR):
        try:
            with os.scandir(place) as items:
                for item in items:
                    with contextlib.suppress(OSError):
                        info = item.stat(follow_symlinks=False)
                        if stat.S_ISREG(info.st_mode):
                            total += info.st_size
        except OSError:
            continue
    return total


@dataclass(frozen=True)
class Span:
    """The listed, whole fragments' first start and last end, in recording ms."""

    from_ms: int
    to_ms: int
    fragments: int

    @property
    def length_ms(self) -> int:
        return self.to_ms - self.from_ms


def recover(folder: Path) -> Span | None:
    """Keep the listed fragments whose bytes are all there; cut or delete the rest, and torn picture log tails.

    None when no whole fragment is left. Only for a folder no child writes any more.
    """
    folder = Path(folder)
    fragments = mp4.read_fragments(folder)
    kept: list[mp4.Fragment] = []
    sizes: dict[str, int] = {}
    for fragment in fragments:
        path = folder / fragment.chunk
        if fragment.chunk not in sizes:
            try:
                info = os.lstat(path)
            except OSError:
                if not kept:
                    continue              # the cap deleted it, and the index that no longer listed it didn't last
                break
            if not stat.S_ISREG(info.st_mode):
                break
            sizes[fragment.chunk] = info.st_size
        if fragment.offset + fragment.size > sizes[fragment.chunk]:
            break
        kept.append(fragment)
    ends: dict[str, int] = {}
    for fragment in kept:
        ends[fragment.chunk] = max(ends.get(fragment.chunk, 0), fragment.offset + fragment.size)
    with contextlib.suppress(OSError):
        for item in os.scandir(folder):
            if not _CHUNK_RE.fullmatch(item.name):
                continue
            if item.name not in ends:
                _unlink(folder / item.name)
            elif sizes.get(item.name, 0) > ends[item.name]:
                with contextlib.suppress(OSError):
                    os.truncate(folder / item.name, ends[item.name])
    index = folder / mp4.INDEX_NAME
    text = "".join(fragment.line() + "\n" for fragment in kept)
    try:
        current = index.read_text(encoding="utf-8")
    except OSError:
        current = None
    if current is not None and current != text:
        tmp = folder / f".{mp4.INDEX_NAME}.tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0), 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            out.write(text)
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, index)
        mp4.fsync_dir(folder)
    for name in (STILLS_FILE, SUMMARY_FILE):
        _cut_torn_tail(folder / name)
    if not kept:
        return None
    return Span(kept[0].start_ms, kept[-1].end_ms, len(kept))


def span(folder: Path) -> Span | None:
    """Reads only: a child may still be writing."""
    fragments = mp4.read_fragments(Path(folder))
    present = [f for f in fragments if (Path(folder) / f.chunk).exists()]
    if not present:
        return None
    return Span(present[0].start_ms, present[-1].end_ms, len(present))


def _cut_torn_tail(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDWR | getattr(os, "O_NOFOLLOW", 0))
    except OSError:
        return
    try:
        size = os.fstat(fd).st_size
        _entries, end = scan(fd, size)
        if end < size:
            os.ftruncate(fd, end)
    except OSError:
        pass
    finally:
        os.close(fd)


def _unlink(path: Path) -> None:
    with contextlib.suppress(FileNotFoundError):
        path.unlink()


__all__ = [
    "PARTS_DIR",
    "RECORDING_FILE",
    "STILLS_FILE",
    "STILL_WIDTH",
    "SUMMARY_FILE",
    "SUMMARY_MOST",
    "SUMMARY_STEP_MS",
    "Entry",
    "LogReader",
    "PictureLog",
    "Span",
    "SummaryPictures",
    "at_or_before",
    "folder_size",
    "lock",
    "recover",
    "scan",
    "span",
    "summary_frames",
]

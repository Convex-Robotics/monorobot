"""One ``Range`` of bytes, for the clip routes.

A video element asks for one range at a time, so serve answers one. More than one range is ``416``.
"""

from __future__ import annotations

import json
import os
import re
import stat
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from monorobot.serve.api import ApiError
from monorobot.serve.request import BinaryReply

UNIT = "bytes"
MAX_HEADER = 200
_NUMBER = r"[0-9]{1,18}"
_RANGE_RE = re.compile(rf"(?P<first>{_NUMBER})?-(?P<last>{_NUMBER})?")


@dataclass(frozen=True)
class ByteRange:
    """Bytes ``start`` to ``end`` of a file, both included."""

    start: int
    end: int

    @property
    def length(self) -> int:
        return self.end - self.start + 1

    def content_range(self, size: int) -> str:
        return f"{UNIT} {self.start}-{self.end}/{size}"


class RangeNotSatisfiable(Exception):
    def __init__(self, size: int, why: str) -> None:
        super().__init__(why)
        self.size = size
        self.why = why


def parse_range(header: str | None, size: int) -> ByteRange | None:
    """None means the whole file: no header, or a unit other than ``bytes``, which HTTP says to ignore."""
    if header is None or not header.strip():
        return None
    unit, sep, spec = header.strip().partition("=")
    if not sep or unit.strip().lower() != UNIT:
        return None
    if len(header) > MAX_HEADER:
        raise RangeNotSatisfiable(size, f"a Range header of {len(header)} characters")
    spec = spec.strip()
    if "," in spec:
        raise RangeNotSatisfiable(size, "more than one range; ask for one at a time")
    found = _RANGE_RE.fullmatch(spec)
    if found is None or (found["first"] is None and found["last"] is None):
        raise RangeNotSatisfiable(size, f"{spec!r} is not a byte range")
    # ``bytes=-n`` asks for the last n bytes.
    if found["first"] is None:
        suffix = int(found["last"])
        if suffix == 0 or size == 0:
            raise RangeNotSatisfiable(size, f"the last {suffix} bytes of {size}")
        return ByteRange(max(0, size - suffix), size - 1)
    start = int(found["first"])
    if found["last"] is not None and int(found["last"]) < start:
        raise RangeNotSatisfiable(size, f"{spec!r} ends before it starts")
    if start >= size:
        raise RangeNotSatisfiable(size, f"byte {start} is past the end of {size} bytes")
    end = size - 1 if found["last"] is None else min(int(found["last"]), size - 1)
    return ByteRange(start, end)


def not_satisfiable(exc: RangeNotSatisfiable) -> BinaryReply:
    err = ApiError(416, "bad_request", "Bad request.", f"Range: {exc.why}")
    body = json.dumps(err.to_dict(), ensure_ascii=True, separators=(",", ":")).encode("ascii")
    return BinaryReply(
        416, "application/json; charset=utf-8", body, headers=(("Content-Range", f"{UNIT} */{exc.size}"),),
    )


def file_reply(
    path: Path, content_type: str, header: str | None, *, missing: Callable[[], ApiError],
    most: int | None = None,
) -> BinaryReply:
    """The file is opened without following a link and must be a regular file: anything else raises ``missing()``.

    ``most`` caps one answer: a longer range is answered with its first ``most`` bytes, and a file over
    ``most`` asked for whole is ``413 too_large``.
    """
    flags = os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise missing() from exc
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise missing()
        size = info.st_size
        try:
            wanted = parse_range(header, size)
        except RangeNotSatisfiable as exc:
            return not_satisfiable(exc)
        if most is not None and wanted is None and size > most:
            raise ApiError(413, "too_large", "Something went wrong. Try again.",
                           f"a file of {size} bytes is read in ranges of at most {most}")
        if most is not None and wanted is not None and wanted.length > most:
            wanted = ByteRange(wanted.start, wanted.start + most - 1)
        start, length = (0, size) if wanted is None else (wanted.start, wanted.length)
        data = _read_at(fd, start, length)
    except OSError as exc:
        raise missing() from exc
    finally:
        os.close(fd)
    if len(data) != length:
        raise missing()
    headers: tuple[tuple[str, str], ...] = (("Accept-Ranges", UNIT),)
    if wanted is None:
        return BinaryReply(200, content_type, data, headers=headers)
    return BinaryReply(206, content_type, data, headers=(*headers, ("Content-Range", wanted.content_range(size))))


def _read_at(fd: int, start: int, length: int) -> bytes:
    chunks: list[bytes] = []
    done = 0
    while done < length:
        chunk = os.pread(fd, min(length - done, 1024 * 1024), start + done)
        if not chunk:
            break
        chunks.append(chunk)
        done += len(chunk)
    return b"".join(chunks)


__all__ = ["UNIT", "ByteRange", "RangeNotSatisfiable", "file_reply", "not_satisfiable", "parse_range"]

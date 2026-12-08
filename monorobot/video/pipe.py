"""How serve hands pictures to a video child, and how the child answers.

On stdin: one JSON job line, then pictures as a ``HEADER`` (time in ms, JPEG length) and the JPEG, then a header
of length ``END``. Without that end record the child reads its stdin's end as serve gone and keeps nothing.
On stdout: one JSON line per event, ``ready``, ``frame``, then ``done`` or ``error``.
"""

from __future__ import annotations

import json
import struct
from collections.abc import Iterator
from typing import Any, BinaryIO

HEADER = struct.Struct(">qI")
END = 0xFFFFFFFF                 # the end record's length
REPEAT = 0                       # the same picture as the last one
MAX_PICTURE_BYTES = 16 * 1024**2
MAX_JOB_LINE = 64 * 1024


class PipeError(ValueError):
    """What came down the pipe isn't a job or a picture."""


def write_job(out: BinaryIO, job: dict[str, Any]) -> None:
    out.write(json.dumps(job, separators=(",", ":")).encode("utf-8") + b"\n")


def write_picture(out: BinaryIO, ts_ms: int, jpeg: bytes | None) -> None:
    data = jpeg or b""
    if len(data) > MAX_PICTURE_BYTES:
        raise PipeError(f"a picture of {len(data)} bytes is over {MAX_PICTURE_BYTES}")
    out.write(HEADER.pack(int(ts_ms), len(data)) + data)


def write_end(out: BinaryIO, ts_ms: int = 0) -> None:
    out.write(HEADER.pack(int(ts_ms), END))


def read_job(source: BinaryIO) -> dict[str, Any]:
    line = source.readline(MAX_JOB_LINE)
    if not line.endswith(b"\n"):
        raise PipeError("no job line")
    job = json.loads(line)
    if not isinstance(job, dict):
        raise PipeError("the job line isn't an object")
    return job


def _exactly(source: BinaryIO, size: int) -> bytes | None:
    data = bytearray()
    while len(data) < size:
        block = source.read(size - len(data))
        if not block:
            return None
        data += block
    return bytes(data)


def read_pictures(source: BinaryIO, *, eof_ends: bool = False) -> Iterator[tuple[int, bytes | None]]:
    """``(ts_ms, jpeg or None for a repeat)`` until the end record. A stream that stops first raises ``PipeError``,
    unless ``eof_ends``."""
    while True:
        head = _exactly(source, HEADER.size)
        if head is None:
            if eof_ends:
                return
            raise PipeError("the pictures stopped before their end")
        ts_ms, size = HEADER.unpack(head)
        if size == END:
            return
        if size > MAX_PICTURE_BYTES:
            raise PipeError(f"a picture of {size} bytes is over {MAX_PICTURE_BYTES}")
        if size == REPEAT:
            yield ts_ms, None
            continue
        data = _exactly(source, size)
        if data is None:
            if eof_ends:
                return
            raise PipeError("a picture was cut short")
        yield ts_ms, data


def event(out: Any, name: str, **fields: Any) -> None:
    out.write(json.dumps({"event": name, **fields}, separators=(",", ":")) + "\n")
    out.flush()


__all__ = [
    "END", "HEADER", "MAX_PICTURE_BYTES", "REPEAT", "PipeError", "event", "read_job", "read_pictures",
    "write_end", "write_job", "write_picture",
]

"""Helpers for the video tests: pictures to encode, MP4 boxes to read, videos to decode, a codec host to download from.

Nothing here reaches the network: ``CodecHost`` is a loopback HTTP server the tests point the codec's download at.
"""

from __future__ import annotations

import bz2
import hashlib
import http.server
import os
import struct
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from monorobot.video.codec import Pin


def jpeg(level: int = 128, shape: tuple[int, int] = (480, 640), *, quality: int = 90) -> bytes:
    """A JPEG of one gray ``level``, ``shape`` (height, width)."""
    cv2 = pytest.importorskip("cv2")
    ok, data = cv2.imencode(".jpg", np.full((*shape, 3), level, dtype=np.uint8),
                            [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    return data.tobytes()


def i420(level: int, width: int = 640, height: int = 480) -> np.ndarray:
    """An I420 picture of one gray ``level``: luma ``level``, chroma 128."""
    out = np.full(width * height * 3 // 2, 128, dtype=np.uint8)
    out[: width * height] = level
    return out


def boxes(data: bytes, start: int = 0, end: int | None = None) -> list[tuple[str, int, int]]:
    """The boxes at one level: ``[(type, start, end)]``."""
    end = len(data) if end is None else end
    out = []
    pos = start
    while pos + 8 <= end:
        size, kind = struct.unpack(">I4s", data[pos:pos + 8])
        if size == 1:
            size = struct.unpack(">Q", data[pos + 8:pos + 16])[0]
        assert size >= 8, f"a broken box at {pos}"
        out.append((kind.decode("ascii"), pos, pos + size))
        pos += size
    return out


def child(data: bytes, path: list[str]) -> bytes:
    """The payload of the box at ``path`` (outermost first), its 8-byte header left out."""
    start, end = 0, len(data)
    for i, kind in enumerate(path):
        found = next(((s, e) for k, s, e in boxes(data, start, end) if k == kind), None)
        assert found is not None, f"no {kind} in {path[:i]}"
        start, end = found[0] + 8, found[1]
    return data[start:end]


STBL = ["moov", "trak", "mdia", "minf", "stbl"]


def table(data: bytes, name: str) -> list[tuple[int, ...]]:
    """A sample table's entries: ``stts`` (count, delta), ``stss`` (n,), ``stsz`` (size,), ``stsc`` (first, n, id),
    ``stco``/``co64`` (offset,)."""
    payload = child(data, [*STBL, name])[4:]          # version and flags
    if name == "stsz":
        _default, count = struct.unpack(">II", payload[:8])
        return [struct.unpack(">I", payload[8 + 4 * i:12 + 4 * i]) for i in range(count)]
    (count,) = struct.unpack(">I", payload[:4])
    width = {"stts": 8, "stss": 4, "stsc": 12, "stco": 4, "co64": 8}[name]
    fmt = {"stts": ">II", "stss": ">I", "stsc": ">III", "stco": ">I", "co64": ">Q"}[name]
    return [struct.unpack(fmt, payload[4 + width * i:4 + width * (i + 1)]) for i in range(count)]


def durations(data: bytes) -> list[int]:
    return [delta for count, delta in table(data, "stts") for _ in range(count)]


def decode(path: Path) -> list[np.ndarray]:
    """Every frame of the video at ``path``, as OpenCV's reader gives them."""
    cv2 = pytest.importorskip("cv2")
    video = cv2.VideoCapture(str(path))
    frames = []
    try:
        while True:
            ok, frame = video.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        video.release()
    return frames


def luma(frame: np.ndarray) -> float:
    cv2 = pytest.importorskip("cv2")
    return float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean())


@dataclass
class StandIn:
    """A stand-in codec library (not loadable) and its ``.bz2``, with the pin that fits them."""

    library: bytes
    archive: bytes
    pin: Pin


def stand_in(size: int = 40_000, *, name: str = "libopenh264-2.7.0-test.so") -> StandIn:
    library = os.urandom(size // 2) + b"\x00" * (size - size // 2)
    archive = bz2.compress(library, 9)
    pin = Pin(
        archive=name + ".bz2", archive_size=len(archive), archive_sha256=hashlib.sha256(archive).hexdigest(),
        library=name, library_size=len(library), library_sha256=hashlib.sha256(library).hexdigest(),
    )
    return StandIn(library, archive, pin)


def pin_for(library: bytes, archive: bytes, name: str) -> Pin:
    return Pin(archive=name + ".bz2", archive_size=len(archive), archive_sha256=hashlib.sha256(archive).hexdigest(),
               library=name, library_size=len(library), library_sha256=hashlib.sha256(library).hexdigest())


@dataclass
class Answer:
    """What the host answers for one path: a status, a body, and how to send it."""

    body: bytes = b""
    status: int = 200
    length: int | None = None          # the Content-Length sent (None: the body's own; -1: none, close at the end)
    cut_at: int | None = None          # stop sending after this many bytes and close
    gate: threading.Event | None = None    # wait for it after the first block
    headers: dict[str, str] = field(default_factory=dict)
    trickle: float | None = None       # send 1 KB, wait this many seconds, and so on


@dataclass
class CodecHost:
    """A loopback HTTP server: ``answers[path]`` says what each path gets; ``calls`` lists the paths asked for."""

    answers: dict[str, Answer] = field(default_factory=dict)
    calls: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        host = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_args: Any) -> None:
                pass

            def do_GET(self) -> None:  # noqa: N802 - the stdlib's name
                host.calls.append(self.path)
                answer = host.answers.get(self.path, Answer(b"not here", 404))
                self.send_response(answer.status)
                for name, value in answer.headers.items():
                    self.send_header(name, value)
                if answer.length == -1:
                    self.send_header("Connection", "close")
                else:
                    self.send_header("Content-Length", str(answer.length if answer.length is not None
                                                           else len(answer.body)))
                self.end_headers()
                body = answer.body if answer.cut_at is None else answer.body[:answer.cut_at]
                if answer.trickle is not None:
                    try:
                        for start in range(0, len(body), 1024):
                            self.wfile.write(body[start:start + 1024])
                            self.wfile.flush()
                            time.sleep(answer.trickle)
                    except OSError:
                        pass                                     # the client gave up
                    self.close_connection = True
                    return
                first, rest = body[:4096], body[4096:]
                try:
                    self.wfile.write(first)
                    self.wfile.flush()
                    if answer.gate is not None:
                        answer.gate.wait(10)
                    self.wfile.write(rest)
                    self.wfile.flush()
                except OSError:                                  # the client gave up (a cancelled download)
                    self.close_connection = True
                    return
                if answer.length == -1 or answer.cut_at is not None:
                    self.close_connection = True

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        self.thread.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}/"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


__all__ = [
    "STBL", "Answer", "CodecHost", "StandIn", "boxes", "child", "decode", "durations", "i420", "jpeg", "luma",
    "pin_for", "stand_in", "table",
]

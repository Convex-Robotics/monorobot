"""What a person tells a running app: typed in Robot App Store's Run view, or saved in ``request.txt``.

Under Robot App Store, serve appends each message the person sends to a file whose path it passes in
``MONOROBOT_RUN_INPUT``, one JSON object a line::

    {"seq": 3, "at": 1762862400123, "kind": "text", "text": "put the red block in the bowl"}

From a terminal there is no such file, so the inbox watches ``request.txt`` in the app's data folder
(``MONOROBOT_APP_DATA``, else ``data/``): each save is one message. A ``request.txt`` already there when the
app starts is not read.

``App.inbox`` makes one ``Inbox`` per app. Apps call ``poll()`` from ``loop()`` (it never blocks) or
``wait()`` from a thread of their own.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

RUN_INPUT_ENV = "MONOROBOT_RUN_INPUT"
APP_DATA_ENV = "MONOROBOT_APP_DATA"
REQUEST_FILE_NAME = "request.txt"
KINDS = ("text", "speech")
# A saved request.txt is read once its size and modification time stay the same this long.
SETTLE_S = 0.1
# How often wait() looks at the file.
WAIT_SLICE_S = 0.05
# At most this much of request.txt is read.
MAX_REQUEST_BYTES = 64 * 1024


@dataclass(frozen=True)
class Message:
    """One thing the person said to the app."""

    seq: int      # from 1, in the order they were written
    text: str
    kind: str     # "text" or "speech"
    at: float     # seconds since the epoch


def _parse(line: bytes) -> Message | None:
    try:
        data = json.loads(line.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    seq, at, kind, text = data.get("seq"), data.get("at"), data.get("kind"), data.get("text")
    if not isinstance(seq, int) or isinstance(seq, bool) or seq < 1:
        return None
    if not isinstance(at, (int, float)) or isinstance(at, bool):
        return None
    if kind not in KINDS or not isinstance(text, str):
        return None
    return Message(seq=seq, text=text, kind=kind, at=float(at) / 1000.0)


def _signature(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return (st.st_size, st.st_mtime_ns)


class Inbox:
    """Messages for the app, in order.

    ``path`` is serve's input file (default: ``MONOROBOT_RUN_INPUT``). Without one, the inbox watches
    ``request_file`` (default: ``request.txt`` in the app's data folder). ``stopping`` is the app's stopping
    event: ``wait()`` returns as soon as it is set.
    """

    def __init__(
        self,
        path: Path | None = None,
        *,
        request_file: Path | None = None,
        stopping: threading.Event | None = None,
    ) -> None:
        if path is None:
            named = os.environ.get(RUN_INPUT_ENV, "").strip()
            path = Path(named) if named else None
        self._path = Path(path) if path is not None else None
        if request_file is None:
            request_file = Path(os.environ.get(APP_DATA_ENV) or "data") / REQUEST_FILE_NAME
        self._request_file = Path(request_file)
        self._stopping = stopping
        self._lock = threading.Lock()
        # The run file: where the next read starts, and the start of a line not yet ended.
        self._offset = 0
        self._partial = b""
        self._warned = False
        # request.txt: what was there at the start (never read), what is settling, and the last message.
        self._taken = _signature(self._request_file) if self._path is None else None
        self._settling: tuple[tuple[int, int] | None, float] | None = None
        self._last_text: str | None = None
        self._seq = 0

    @property
    def source(self) -> str:
        """``"run"`` under Robot App Store, ``"request_file"`` from a terminal."""
        return "run" if self._path is not None else "request_file"

    def __repr__(self) -> str:
        where = self._path if self._path is not None else self._request_file
        return f"Inbox(source={self.source!r}, path={str(where)!r})"

    def poll(self) -> list[Message]:
        """The messages that arrived since the last call, in order; an empty list when none. Never blocks."""
        with self._lock:
            if self._path is not None:
                return self._read_run()
            return self._read_request_file()

    def wait(self, timeout_s: float) -> list[Message]:
        """Wait up to ``timeout_s`` seconds for a message; return early, maybe empty, once ``stopping`` is set."""
        end = time.monotonic() + max(0.0, float(timeout_s))
        while True:
            found = self.poll()
            if found or (self._stopping is not None and self._stopping.is_set()):
                return found
            left = end - time.monotonic()
            if left <= 0:
                return []
            if self._stopping is not None:
                self._stopping.wait(min(left, WAIT_SLICE_S))
            else:
                time.sleep(min(left, WAIT_SLICE_S))

    def _read_run(self) -> list[Message]:
        assert self._path is not None
        try:
            with self._path.open("rb") as handle:
                size = os.fstat(handle.fileno()).st_size
                if size < self._offset:
                    # Not appended to: a new file. Start again from its beginning.
                    self._offset, self._partial = 0, b""
                if size == self._offset:
                    return []
                handle.seek(self._offset)
                chunk = handle.read(size - self._offset)
        except OSError:
            return []
        self._offset += len(chunk)
        data = self._partial + chunk
        *lines, self._partial = data.split(b"\n")
        found = []
        for line in lines:
            if not line.strip():
                continue
            message = _parse(line)
            if message is None:
                if not self._warned:
                    self._warned = True
                    logger.warning("Inbox: a line of the run's input could not be read; it was skipped")
                continue
            found.append(message)
        return found

    def _read_request_file(self) -> list[Message]:
        now = time.monotonic()
        seen = _signature(self._request_file)
        if seen == self._taken:
            self._settling = None
            return []
        if self._settling is None or self._settling[0] != seen:
            self._settling = (seen, now)
            return []
        if now - self._settling[1] < SETTLE_S:
            return []
        # The same size and modification time across two looks SETTLE_S apart: the save is done.
        self._settling = None
        self._taken = seen
        if seen is None:
            return []
        try:
            with self._request_file.open("rb") as handle:
                raw = handle.read(MAX_REQUEST_BYTES)
        except OSError:
            return []
        text = raw.decode("utf-8", errors="replace").strip()
        if not text or text == self._last_text:
            return []
        self._last_text = text
        self._seq += 1
        return [Message(seq=self._seq, text=text, kind="text", at=time.time())]

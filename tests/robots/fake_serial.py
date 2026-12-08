"""Fake serial devices: an in-memory stand-in for ``serial.Serial``, and a fake device behind a real pseudo-terminal.

Built from the fake port of ``tests/unit/test_al5d_adapter.py`` and ``tests/unit/usb_fakes.pseudo_terminal``.
"""

from __future__ import annotations

import os
import select
import threading
from collections.abc import Callable
from typing import Any

import pytest

from tests.robots.record import Recorder
from tests.unit.usb_fakes import PTY_SKIP, REQUIRE_PTY_ENV, pty_required


def _word(data: bytes) -> str:
    return data.decode("ascii", "backslashreplace").strip()


class FakeLink:
    """An in-memory stand-in for serial.Serial: write() hands the bytes to respond(), whose answer read() returns."""

    def __init__(self, port: str, baudrate: int, respond: Callable[[bytes], bytes | None], recorder: Recorder,
                 moves: Callable[[bytes], bool]) -> None:
        self.port = port
        self.baudrate = baudrate
        self.timeout: float | None = 1.0
        self.dtr = True
        self.rts = True
        self.is_open = True
        self._respond = respond
        self._recorder = recorder
        self._moves = moves
        self._pending = bytearray()
        self._lock = threading.Lock()

    def write(self, data: bytes) -> int:
        if not self.is_open:
            raise OSError("write to a closed port")
        data = bytes(data)
        self._recorder.add("serial", _word(data), (data,), moves=self._moves(data))
        answer = self._respond(data)
        if answer:
            with self._lock:
                self._pending += answer
        return len(data)

    def read(self, size: int = 1) -> bytes:
        with self._lock:
            out, self._pending = bytes(self._pending[:size]), self._pending[size:]
        return out

    def readline(self) -> bytes:
        with self._lock:
            end = self._pending.find(b"\n")
            cut = len(self._pending) if end < 0 else end + 1
            out, self._pending = bytes(self._pending[:cut]), self._pending[cut:]
        return out

    @property
    def in_waiting(self) -> int:
        with self._lock:
            return len(self._pending)

    def reset_input_buffer(self) -> None:
        with self._lock:
            self._pending.clear()

    def flush(self) -> None:
        pass

    def close(self) -> None:
        self.is_open = False


def patch_serial(monkeypatch: pytest.MonkeyPatch, make: Callable[[str, int], FakeLink]) -> list[FakeLink]:
    """Make ``serial.Serial(port, baudrate, ...)`` return ``make(port, baudrate)``. Returns every link made."""
    import serial

    links: list[FakeLink] = []

    def opened(port: str | None = None, baudrate: int = 9600, *args: Any, **kwargs: Any) -> FakeLink:
        link = make(str(port), int(baudrate))
        links.append(link)
        return link

    monkeypatch.setattr(serial, "Serial", opened)
    return links


class PtyDevice:
    """A fake device on a pseudo-terminal of the test's own: the real driver and real pyserial talk to it.
    Subclasses answer in on_bytes(). Skips where no pseudo-terminal can be made, as usb_fakes.pseudo_terminal."""

    path: str

    def __init__(self) -> None:
        self.master: int | None = None
        self._slave: int | None = None
        self._halt = threading.Event()
        self._thread: threading.Thread | None = None
        self.received = bytearray()

    def on_bytes(self, data: bytes) -> bytes | None:
        """The answer to bytes the driver wrote; None for none."""
        return None

    def start(self) -> PtyDevice:
        try:
            master, slave = os.openpty()
        except OSError as exc:
            if pty_required():
                pytest.fail(f"{PTY_SKIP}, and {REQUIRE_PTY_ENV}=1 is set: {exc}")
            pytest.skip(f"{PTY_SKIP}: {exc}")
        self.master, self._slave = master, slave
        self.path = os.ttyname(slave)
        self._thread = threading.Thread(target=self._serve, daemon=True, name="fake-pty-device")
        self._thread.start()
        return self

    def _serve(self) -> None:
        master = self.master
        assert master is not None
        while not self._halt.is_set():
            try:
                ready, _, _ = select.select([master], [], [], 0.02)
            except (OSError, ValueError):
                return
            if not ready:
                continue
            try:
                data = os.read(master, 4096)
            except OSError:
                return
            if not data:
                return
            self.received += data
            answer = self.on_bytes(data)
            if answer:
                os.write(master, answer)

    def close(self) -> None:
        self._halt.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        for fd in (self._slave, self.master):
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
        self._slave = self.master = None

    def __enter__(self) -> PtyDevice:
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.close()


__all__ = ["FakeLink", "PtyDevice", "patch_serial"]

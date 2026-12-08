"""A stand-in for an Elephant Robotics M5 arm on its serial cable, written from pymycobot 4.0.7 (``common.py``,
``generate.py``, ``mycobot280.py``), not from the driver. A frame is ``0xFE 0xFE``, length, command, data, ``0xFA``;
an angle is a signed 16-bit count of hundredths of a degree.
"""

from __future__ import annotations

import struct
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any

import pytest

from tests.robots.fake_serial import PtyDevice
from tests.robots.record import Recorder

HEADER, FOOTER = 0xFE, 0xFA
NAMES = {
    0x02: "SOFTWARE_VERSION", 0x07: "GET_ERROR_INFO", 0x16: "SET_FRESH_MODE", 0x20: "GET_ANGLES",
    0x22: "SEND_ANGLES", 0x29: "STOP", 0x2A: "IS_IN_POSITION", 0x2B: "IS_MOVING", 0xC1: "GET_BASIC_VERSION",
}
# What would let the arm fall or change it for good (pymycobot 4.0.7 common.py ProtocolCode).
FORBIDDEN = {
    0x04: "SET_ROBOT_ID", 0x11: "POWER_OFF", 0x13: "RELEASE_ALL_SERVOS", 0x1A: "SET_FREE_MODE",
    0x4C: "SET_JOINT_MIN", 0x4D: "SET_JOINT_MAX", 0x52: "SET_SERVO_DATA", 0x54: "SET_SERVO_CALIBRATION",
    0x55: "JOINT_BRAKE", 0x56: "RELEASE_SERVO",
}
SEND_ANGLES, STOP = 0x22, 0x29
NO_ANSWER = object()


def build(code: int, data: bytes = b"") -> bytes:
    return bytes([HEADER, HEADER, len(data) + 2, code]) + bytes(data) + bytes([FOOTER])


def frames_in(buffer: bytearray) -> list[tuple[int, bytes]]:
    """Take every whole frame off the front of ``buffer``; drop bytes that start none."""
    out: list[tuple[int, bytes]] = []
    while True:
        start = buffer.find(bytes([HEADER, HEADER]))
        if start < 0:
            del buffer[:max(0, len(buffer) - 1)]
            return out
        del buffer[:start]
        if len(buffer) < 4:
            return out
        end = 3 + buffer[2]
        if len(buffer) < end:
            return out
        if buffer[end - 1] != FOOTER:
            del buffer[:2]
            continue
        out.append((buffer[3], bytes(buffer[4:end - 1])))
        del buffer[:end]


def _hundredths(data: bytes) -> list[float]:
    return [struct.unpack(">h", data[i:i + 2])[0] / 100.0 for i in range(0, 12, 2)]


def moves(data: bytes) -> bool:
    """A frame that moves the arm: SEND_ANGLES, or anything forbidden (a release lets the arm fall)."""
    found = frames_in(bytearray(data))
    return any(code == SEND_ANGLES or code in FORBIDDEN for code, _ in found)


def name_of(data: bytes) -> str:
    found = frames_in(bytearray(data))
    return ",".join(NAMES.get(code, FORBIDDEN.get(code, f"0x{code:02X}")) for code, _ in found) or data.hex()


class FakeMyCobot:
    def __init__(self, angles: list[float] | None = None, top_deg_s: float = 160.0, system: int = 35,
                 basic: int = 10, echo: bool = False) -> None:
        self.angles = list(angles or [0.0] * 6)
        self.goal = list(self.angles)
        self.speed = 0
        self.top_deg_s = top_deg_s
        self.system = system
        self.basic = basic
        self.echo = echo
        self.fresh_mode: int | None = None
        self.error_code = 0
        self.silent = False
        self.stops = 0
        self.received: list[tuple[float, int, bytes]] = []
        self.forbidden: list[str] = []
        self.sent_angles: list[tuple[list[float], int]] = []
        self._scripts: dict[int, deque[Any]] = {}
        self._at = time.monotonic()
        self._lock = threading.Lock()


    def script(self, code: int, *answers: Any) -> None:
        """The next answers to ``code``: ``NO_ANSWER``, or the raw data bytes to answer with."""
        self._scripts.setdefault(code, deque()).extend(answers)

    def codes(self) -> list[int]:
        return [code for _, code, _ in self.received]


    def _advance(self) -> None:
        now = time.monotonic()
        step = (now - self._at) * self.speed / 100.0 * self.top_deg_s
        self._at = now
        for i, (where, goal) in enumerate(zip(self.angles, self.goal, strict=True)):
            if abs(goal - where) <= step:
                self.angles[i] = goal
            else:
                self.angles[i] = where + step * (1 if goal > where else -1)

    def in_position(self, target: list[float]) -> bool:
        with self._lock:
            self._advance()
            return max(abs(a - b) for a, b in zip(self.angles, target, strict=True)) < 0.5

    def handle(self, code: int, data: bytes) -> bytes | None:
        with self._lock:
            self._advance()
            self.received.append((time.monotonic(), code, data))
            if code in FORBIDDEN:
                self.forbidden.append(FORBIDDEN[code])
                return None
            echo = build(code, data) if self.echo else b""
            if self.silent:
                return echo or None
            scripted = self._scripts.get(code)
            if scripted:
                answer = scripted.popleft()
                return echo + (b"" if answer is NO_ANSWER else build(code, answer))
            return echo + self._answer(code, data)

    def _answer(self, code: int, data: bytes) -> bytes:
        if code == 0x02:
            return build(code, bytes([self.system]))
        if code == 0xC1:
            return build(code, bytes([self.basic]))
        if code == 0x20:
            return build(code, b"".join(struct.pack(">h", round(a * 100)) for a in self.angles))
        if code == 0x07:
            return build(code, bytes([self.error_code]))
        if code == 0x16:
            self.fresh_mode = data[0]
            return b""
        if code == SEND_ANGLES:
            assert len(data) == 13, f"SEND_ANGLES with {len(data)} bytes"
            self.goal, self.speed = _hundredths(data), data[12]
            assert 1 <= self.speed <= 100
            self.sent_angles.append((list(self.goal), self.speed))
            return b""
        if code == STOP:
            self.goal = list(self.angles)
            self.stops += 1
            return b""
        if code == 0x2A:
            assert len(data) == 13 and data[12] == 0, "IS_IN_POSITION takes six angles and the flag 0"
            target = _hundredths(data)
            there = max(abs(a - b) for a, b in zip(self.angles, target, strict=True)) < 0.5
            return build(code, bytes([1 if there else 0]))
        if code == 0x2B:
            return build(code, bytes([0 if self.angles == self.goal else 1]))
        return b""


class FakeMyCobotPort:
    """A stand-in for ``serial.Serial()``: set ``port``, ``baudrate``, ``timeout`` and ``rts``, then ``open()``."""

    def __init__(self, arm: FakeMyCobot, recorder: Recorder, refuse: Callable[[str], bool] = lambda _p: False) -> None:
        self.arm = arm
        self.recorder = recorder
        self._refuse = refuse
        self.port: str | None = None
        self.baudrate = 9600
        self.timeout: float | None = None
        self._rts = True
        self.rts_at_open: bool | None = None
        self.dtr_writes = 0
        self.is_open = False
        self.opened = 0
        self._pending = bytearray()
        self._incoming = bytearray()
        self._cond = threading.Condition()

    @property
    def rts(self) -> bool:
        return self._rts

    @rts.setter
    def rts(self, value: bool) -> None:
        self._rts = bool(value)

    @property
    def dtr(self) -> bool:
        return True

    @dtr.setter
    def dtr(self, value: bool) -> None:
        self.dtr_writes += 1

    def open(self) -> None:
        import serial

        if self._refuse(str(self.port)):
            raise serial.SerialException(f"could not open port {self.port}")
        self.rts_at_open = self._rts
        self.is_open = True
        self.opened += 1

    def write(self, data: bytes) -> int:
        if not self.is_open:
            raise OSError("write to a closed port")
        data = bytes(data)
        self.recorder.add("serial", name_of(data), (data,), moves=moves(data))
        self._incoming += data
        answers = b""
        for code, body in frames_in(self._incoming):
            answers += self.arm.handle(code, body) or b""
        if answers:
            with self._cond:
                self._pending += answers
                self._cond.notify_all()
        return len(data)

    def read(self, size: int = 1) -> bytes:
        if not self.is_open:
            raise OSError("read from a closed port")
        with self._cond:
            if not self._pending:
                self._cond.wait(self.timeout if self.timeout is not None else 1.0)
            out, self._pending = bytes(self._pending[:size]), self._pending[size:]
        return out

    @property
    def in_waiting(self) -> int:
        with self._cond:
            return len(self._pending)

    def reset_input_buffer(self) -> None:
        with self._cond:
            self._pending.clear()

    def close(self) -> None:
        self.is_open = False
        with self._cond:
            self._cond.notify_all()


def patch_mycobot_serial(monkeypatch: pytest.MonkeyPatch, arm: FakeMyCobot, recorder: Recorder,
                         refuse: Callable[[str], bool] = lambda _p: False) -> list[FakeMyCobotPort]:
    """Make ``serial.Serial()`` a ``FakeMyCobotPort`` on ``arm``. Returns every port made."""
    import serial

    ports: list[FakeMyCobotPort] = []

    def made(*args: Any, **kwargs: Any) -> FakeMyCobotPort:
        assert not args and not kwargs, "the driver opens the port as the maker does: Serial(), then open()"
        port = FakeMyCobotPort(arm, recorder, refuse)
        ports.append(port)
        return port

    monkeypatch.setattr(serial, "Serial", made)
    return ports


class MyCobotPty(PtyDevice):
    """A ``FakeMyCobot`` on a pseudo-terminal of the test's own: the real driver and real pyserial talk to it."""

    def __init__(self, arm: FakeMyCobot) -> None:
        super().__init__()
        self.arm = arm
        self._incoming = bytearray()

    def on_bytes(self, data: bytes) -> bytes | None:
        self._incoming += data
        answers = b""
        for code, body in frames_in(self._incoming):
            answers += self.arm.handle(code, body) or b""
        return answers or None


__all__ = [
    "FORBIDDEN", "NO_ANSWER", "FakeMyCobot", "FakeMyCobotPort", "MyCobotPty", "build", "frames_in", "moves",
    "name_of", "patch_mycobot_serial",
]

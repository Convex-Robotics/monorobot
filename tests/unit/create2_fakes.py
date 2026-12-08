"""A fake Create 2 firmware on the master end of a pseudo-terminal, for tests that run the real adapter.

As the firmware does in Safe mode, a cliff or a wheel drop stops both wheels and drops the robot to
Passive; a bump stops nothing.
"""

from __future__ import annotations

import os
import select
import struct
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

import pytest

from monorobot.hal.adapters.irobot_create2.adapter import (
    _SENSOR_SIZES,
    MM_PER_COUNT,
    OI_MODE_FULL,
    OI_MODE_OFF,
    OI_MODE_PASSIVE,
    OI_MODE_SAFE,
    OP_DIGIT_LEDS_ASCII,
    OP_DRIVE,
    OP_DRIVE_DIRECT,
    OP_FULL,
    OP_PLAY,
    OP_QUERY_LIST,
    OP_SAFE,
    OP_SONG,
    OP_START,
    OP_STOP,
    SENSOR_BATTERY_CAPACITY,
    SENSOR_BATTERY_CHARGE,
    SENSOR_BUMPS_DROPS,
    SENSOR_CLIFF_FRONT_LEFT,
    SENSOR_CLIFF_FRONT_RIGHT,
    SENSOR_CLIFF_LEFT,
    SENSOR_CLIFF_RIGHT,
    SENSOR_CURRENT,
    SENSOR_LEFT_ENCODER,
    SENSOR_LIGHT_BUMPER,
    SENSOR_OI_MODE,
    SENSOR_RIGHT_ENCODER,
    SENSOR_VOLTAGE,
)

from .usb_fakes import PTY_SKIP, REQUIRE_PTY_ENV, pty_required

# Argument bytes after each fixed-length opcode.
_FIXED_ARGS: dict[int, int] = {
    OP_START: 0, OP_SAFE: 0, OP_FULL: 0, OP_STOP: 0,
    OP_DRIVE: 4, OP_DRIVE_DIRECT: 4, OP_PLAY: 1, OP_DIGIT_LEDS_ASCII: 4,
}
_CLIFFS = ("left", "front_left", "front_right", "right")


@dataclass
class Command:
    op: int
    args: bytes = b""
    at: float = field(default_factory=time.monotonic)


class FakeCreate2Firmware:
    def __init__(self, master: int, *, battery_mah: tuple[int, int] = (2200, 2600)) -> None:
        self.master = master
        self.commands: list[Command] = []
        self.mode = OI_MODE_OFF
        self.right_mm_s = 0
        self.left_mm_s = 0
        self.charge_mah, self.capacity_mah = battery_mah
        self.bump_left = self.bump_right = False
        self.wheel_drop_left = self.wheel_drop_right = False
        self.cliffs = dict.fromkeys(_CLIFFS, False)
        self.light_bumper = 0
        self.display = "    "
        self._enc = [0.0, 0.0]          # left, right, in counts (unwrapped)
        self._moved_at = time.monotonic()
        self._lock = threading.Lock()
        self._buffer = b""
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True, name="fake-create2")


    def start(self) -> FakeCreate2Firmware:
        self._thread.start()
        return self

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)

    def press_bumper(self, left: bool = True, right: bool = False) -> None:
        with self._lock:
            self.bump_left, self.bump_right = left, right

    def release_bumper(self) -> None:
        self.press_bumper(False, False)

    def set_cliff(self, which: str = "front_left", on: bool = True) -> None:
        with self._lock:
            self.cliffs[which] = on
            if on:
                self._safety_stop()

    def ops(self, since: float = 0.0) -> list[int]:
        """The opcodes read at or after ``since``, a ``time.monotonic()`` value, in order."""
        with self._lock:
            return [c.op for c in self.commands if c.at >= since]

    def wheels(self) -> tuple[int, int]:
        """``(right_mm_s, left_mm_s)`` the wheels turn at now."""
        with self._lock:
            return self.right_mm_s, self.left_mm_s


    def _serve(self) -> None:
        while not self._stop.is_set():
            ready, _, _ = select.select([self.master], [], [], 0.02)
            if not ready:
                continue
            try:
                data = os.read(self.master, 4096)
            except OSError:
                return
            if not data:
                return
            self._buffer += data
            self._parse()

    def _parse(self) -> None:
        while self._buffer:
            op = self._buffer[0]
            if op in _FIXED_ARGS:
                size = 1 + _FIXED_ARGS[op]
            elif op == OP_QUERY_LIST:
                if len(self._buffer) < 2:
                    return
                size = 2 + self._buffer[1]
            elif op == OP_SONG:
                if len(self._buffer) < 3:
                    return
                size = 3 + 2 * self._buffer[2]
            else:
                self._buffer = self._buffer[1:]
                continue
            if len(self._buffer) < size:
                return
            command, self._buffer = self._buffer[:size], self._buffer[size:]
            self._run(Command(op=op, args=bytes(command[1:])))

    def _run(self, command: Command) -> None:
        reply = b""
        with self._lock:
            self._advance()
            self.commands.append(command)
            op, args = command.op, command.args
            if op == OP_START:
                self.mode = OI_MODE_PASSIVE
            elif op == OP_SAFE:
                self.mode = OI_MODE_SAFE
            elif op == OP_FULL:
                self.mode = OI_MODE_FULL
            elif op == OP_STOP:
                self.mode = OI_MODE_OFF
                self.right_mm_s = self.left_mm_s = 0
            elif op == OP_DRIVE_DIRECT:
                if self.mode in (OI_MODE_SAFE, OI_MODE_FULL):
                    self.right_mm_s, self.left_mm_s = struct.unpack(">hh", args)
            elif op == OP_DIGIT_LEDS_ASCII:
                self.display = args.decode("ascii", "replace")
            elif op == OP_QUERY_LIST:
                reply = b"".join(self._packet(pid) for pid in args[1:])
        if reply:
            os.write(self.master, reply)

    def _safety_stop(self) -> None:
        self._advance()
        if self.mode == OI_MODE_SAFE:
            self.mode = OI_MODE_PASSIVE
            self.right_mm_s = self.left_mm_s = 0

    def _advance(self) -> None:
        """Call with ``_lock`` held."""
        now = time.monotonic()
        dt = now - self._moved_at
        self._moved_at = now
        self._enc[0] += self.left_mm_s * dt / MM_PER_COUNT
        self._enc[1] += self.right_mm_s * dt / MM_PER_COUNT

    def _packet(self, pid: int) -> bytes:
        if pid == SENSOR_BUMPS_DROPS:
            return bytes([self.bump_right | self.bump_left << 1
                          | self.wheel_drop_right << 2 | self.wheel_drop_left << 3])
        cliff = {SENSOR_CLIFF_LEFT: "left", SENSOR_CLIFF_FRONT_LEFT: "front_left",
                 SENSOR_CLIFF_FRONT_RIGHT: "front_right", SENSOR_CLIFF_RIGHT: "right"}.get(pid)
        if cliff is not None:
            return bytes([int(self.cliffs[cliff])])
        if pid == SENSOR_VOLTAGE:
            return struct.pack(">H", 14400)
        if pid == SENSOR_CURRENT:
            return struct.pack(">h", -250)
        if pid == SENSOR_BATTERY_CHARGE:
            return struct.pack(">H", self.charge_mah)
        if pid == SENSOR_BATTERY_CAPACITY:
            return struct.pack(">H", self.capacity_mah)
        if pid == SENSOR_OI_MODE:
            return bytes([self.mode])
        if pid == SENSOR_LEFT_ENCODER:
            return struct.pack(">H", int(round(self._enc[0])) % 65536)
        if pid == SENSOR_RIGHT_ENCODER:
            return struct.pack(">H", int(round(self._enc[1])) % 65536)
        if pid == SENSOR_LIGHT_BUMPER:
            return bytes([self.light_bumper & 0x3F])
        return bytes(_SENSOR_SIZES.get(pid, 0))


@contextmanager
def fake_create2_tty() -> Iterator[tuple[str, FakeCreate2Firmware]]:
    """Yield ``(slave path, fake)``. The slave path is the adapter's ``port``."""
    try:
        master, slave = os.openpty()
    except OSError as exc:
        if pty_required():
            pytest.fail(f"{PTY_SKIP}, and {REQUIRE_PTY_ENV}=1 is set: {exc}")
        pytest.skip(f"{PTY_SKIP}: {exc}")
    firmware = FakeCreate2Firmware(master).start()
    try:
        yield os.ttyname(slave), firmware
    finally:
        firmware.close()
        os.close(slave)
        os.close(master)


__all__ = ["Command", "FakeCreate2Firmware", "fake_create2_tty"]

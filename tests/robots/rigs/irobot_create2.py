"""The Create 2 on a pseudo-terminal, answered by the firmware fake of ``tests/unit/create2_fakes.py``.

The real driver and real pyserial talk to it. A drive command with a wheel speed that is not zero is a motion.
"""

from __future__ import annotations

import struct
from pathlib import Path

import pytest
import serial

from monorobot.hal.adapters.irobot_create2 import adapter as create2
from monorobot.hal.adapters.irobot_create2.adapter import OP_DRIVE, OP_DRIVE_DIRECT, Create2Adapter
from monorobot.hal.base import RobotBase
from tests.robots.fake_serial import PtyDevice
from tests.robots.record import Recorder
from tests.robots.rigs import Rig, short_sleeps
from tests.unit.create2_fakes import Command, FakeCreate2Firmware


def moves(op: int, args: bytes) -> bool:
    if op == OP_DRIVE_DIRECT:
        return any(struct.unpack(">hh", args))
    if op == OP_DRIVE:
        return struct.unpack(">hh", args)[0] != 0
    return False


class _RecordedFirmware(FakeCreate2Firmware):
    def __init__(self, master: int, recorder: Recorder) -> None:
        super().__init__(master)
        self._recorder = recorder

    def _run(self, command: Command) -> None:
        self._recorder.add("serial", str(command.op), (command.args,), moves=moves(command.op, command.args))
        super()._run(command)


class Create2Device(PtyDevice):
    def __init__(self, recorder: Recorder) -> None:
        super().__init__()
        self._recorder = recorder
        self.firmware: _RecordedFirmware | None = None

    def start(self) -> Create2Device:
        super().start()
        assert self.master is not None
        self.firmware = _RecordedFirmware(self.master, self._recorder)
        return self

    def on_bytes(self, data: bytes) -> bytes | None:
        firmware = self.firmware
        if firmware is not None:
            firmware._buffer += data
            firmware._parse()        # it writes its own answers to the master end
        return None


def _rig(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Rig:
    recorder = Recorder.still()
    # The fake needs no wake-up wait; 0.05 s is the drive loop's own step, which stays as it is.
    short_sleeps(monkeypatch, create2, 0.05)
    device = Create2Device(recorder).start()
    settings = {"port": device.path}

    def build() -> RobotBase:
        return Create2Adapter(**settings)

    def break_connect() -> None:
        def refused(port: str | None = None, *args: object, **kwargs: object) -> None:
            raise serial.SerialException(f"could not open port {port}")

        monkeypatch.setattr(serial, "Serial", refused)

    return Rig(
        slug="irobot_create2", settings=settings, recorder=recorder, build=build, close=device.close,
        target=None, slow_move=lambda adapter: adapter.navigate_to(1.0, 0.0), break_connect=break_connect,
        bad_settings=[{"port": ""}, {"port": None}],
    )


RIGS = {"irobot_create2": _rig}

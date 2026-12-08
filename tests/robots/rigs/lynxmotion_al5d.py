"""The AL5D on a fake SSC-32U serial port that answers ``Q`` and ``QP`` as the board does.

The board runs a gripper move alone, so ``grip`` checks that a stop right after one sends the gripper's channel the
pulse it is at."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import serial

from monorobot.hal.adapters.lynxmotion_al5d import adapter as al5d
from monorobot.hal.adapters.lynxmotion_al5d.adapter import ALL_CHANNELS, CH_GRIPPER, PULSE_CENTER, AL5DAdapter
from monorobot.hal.base import RobotBase
from tests.robots.fake_serial import FakeLink, patch_serial
from tests.robots.record import Recorder
from tests.robots.rigs import Grip, Rig, gripper_command, short_sleeps, slow_next_send

_MOVE = re.compile(rb"#(\d+)P(\d+)")


class FakeSSC32:
    def __init__(self) -> None:
        self.outputs = dict.fromkeys(ALL_CHANNELS, PULSE_CENTER)

    def respond(self, data: bytes) -> bytes | None:
        for channel, pulse in _MOVE.findall(data):
            self.outputs[int(channel)] = int(pulse)
        queried = re.findall(rb"QP (\d+)", data)
        if queried:
            return bytes(self.outputs[int(ch)] // 10 for ch in queried)
        if data.strip() == b"Q":
            return b"."
        return None


def moves(data: bytes) -> bool:
    return _MOVE.search(data) is not None


def _rig(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Rig:
    recorder = Recorder.still()
    short_sleeps(monkeypatch, al5d, 0.02)          # the fake board needs no 0.5 s to start after the port opens
    board = FakeSSC32()
    broken = {"on": False}

    def make(port: str, baudrate: int) -> FakeLink:
        if broken["on"]:
            raise serial.SerialException(f"could not open port {port}")
        return FakeLink(port, baudrate, board.respond, recorder, moves)

    patch_serial(monkeypatch, make)
    settings = {"port": "/dev/fake-ssc32u"}

    def build() -> RobotBase:
        return AL5DAdapter(**settings)

    def held(mark: int) -> bool:
        here = board.outputs[CH_GRIPPER]
        return any((CH_GRIPPER, here) in [(int(c), int(p)) for c, p in _MOVE.findall(bytes(sent.args[0]))]
                   for sent in recorder.since(mark) if sent.args)

    return Rig(
        slug="lynxmotion_al5d", settings=settings, recorder=recorder, build=build, close=lambda: None,
        target=[0.1, 1.4, -1.4, 0.1], slow_move=None, break_connect=lambda: broken.update(on=True),
        bad_settings=[{"port": ""}, {"port": None}],
        grip=Grip(command=gripper_command, slow_stop=slow_next_send(recorder).arm, held=held, lasts=False),
    )


RIGS = {"lynxmotion_al5d": _rig}

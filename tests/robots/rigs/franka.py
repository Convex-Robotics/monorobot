"""The Franka FR3 on the stand-in for franky-control 2.0.0, and the Panda on the stand-in for panda-python 1.1.1,
each as if on Linux."""

from __future__ import annotations

from pathlib import Path

import pytest

from monorobot.hal.adapters.franka import adapter as franka
from monorobot.hal.adapters.franka import panda
from monorobot.hal.base import RobotBase
from tests.robots import fake_franky, fake_panda
from tests.robots.fake_sdk import install_modules
from tests.robots.record import Recorder
from tests.robots.rigs import Grip, Rig, gripper_command, slow_next_send

# Near the stand-in's start pose: a fraction of a second at full speed.
TARGET = [0.05, -0.75, 0.05, -2.30, 0.05, 1.60, 0.80]
# Far from it, at 5 % of the top speed: about a minute.
FAR = [2.0, -0.7854, 0.0, -2.3562, 0.0, 1.5708, 0.7854]

def _grip(recorder: Recorder) -> Grip:
    def held(mark: int) -> bool:
        return any(sent.what == "gripper stop" for sent in recorder.since(mark))

    return Grip(command=gripper_command, slow_stop=slow_next_send(recorder).arm, held=held)


BAD_SETTINGS = [
    {"host": ""}, {"host": "   "}, {"realtime": "sometimes"}, {"dynamics": 0.0}, {"dynamics": 0.31},
    {"dynamics": True}, {"dynamics": float("nan")}, {"dynamics": "0.1"},
]


def _rig(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Rig:
    recorder = Recorder(fake_franky.moves)
    arm = fake_franky.FakeFranka(recorder)
    install_modules(monkeypatch, fake_franky.modules(arm))
    # franky-control runs on Linux x86_64 only; the stand-in runs anywhere, so the driver is told it is there.
    monkeypatch.setattr(franka, "_system", lambda: "Linux")
    monkeypatch.setattr(franka, "_machine", lambda: "x86_64")
    settings = {"host": "172.16.0.2", "realtime": "ignore", "dynamics": 0.3}

    def build() -> RobotBase:
        return franka.FrankaFR3Adapter(**settings)

    return Rig(
        slug="franka_fr3", settings=settings, recorder=recorder, build=build, close=arm.stop, target=TARGET,
        slow_move=lambda adapter: adapter.move_joints(FAR, 0.05), break_connect=lambda: setattr(arm, "refuse", True),
        bad_settings=BAD_SETTINGS, grip=_grip(recorder),
    )


def _panda_rig(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Rig:
    recorder = Recorder(fake_panda.moves)
    arm = fake_panda.FakePanda(recorder)
    install_modules(monkeypatch, fake_panda.modules(arm))
    # panda-python runs on Linux x86_64 only; the stand-in runs anywhere, so the driver is told it is there.
    monkeypatch.setattr(panda, "_system", lambda: "Linux")
    monkeypatch.setattr(panda, "_machine", lambda: "x86_64")
    settings = {"host": "172.16.0.2", "realtime": "ignore", "dynamics": 0.3}

    def build() -> RobotBase:
        return panda.FrankaPandaAdapter(**settings)

    return Rig(
        slug="franka_panda", settings=settings, recorder=recorder, build=build, close=arm.stop, target=TARGET,
        slow_move=lambda adapter: adapter.move_joints(FAR, 0.05), break_connect=lambda: setattr(arm, "refuse", True),
        bad_settings=BAD_SETTINGS, grip=_grip(recorder),
    )


RIGS = {"franka_fr3": _rig, "franka_panda": _panda_rig}

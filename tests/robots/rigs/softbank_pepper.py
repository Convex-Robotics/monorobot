"""Pepper on the fake ``qi`` module of ``tests/fake_qi.py``.

ALMotion's ``killAll`` ends every motion task, the hand's too, so it is the hand's stop."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pytest

from monorobot.hal.adapters.softbank_pepper import PepperAdapter
from monorobot.hal.base import RobotBase
from tests.fake_qi import FakeFuture, fake_qi_module, moves_or_stiffens
from tests.robots.fake_sdk import install_modules
from tests.robots.record import Recorder
from tests.robots.rigs import Grip, Rig, gripper_command, slow_next_send


def _moves(channel: str, what: str, args: tuple, kwargs: dict) -> bool:
    return moves_or_stiffens((channel.removeprefix("sdk:"), what, args, kwargs))


# What ALMemory holds on the rig: one person in front of Pepper, and the battery. Other keys read 0.9, as in
# tests/fake_qi.py.
MEMORY: dict[str, Any] = {
    "Device/SubDeviceList/Battery/Charge/Sensor/Value": 0.9,
    "PeoplePerception/PeopleList": [7],
    "EngagementZones/PeopleInZone1": [7],
    "PeoplePerception/Person/7/Distance": 1.0,
    "PeoplePerception/Person/7/AnglesYawPitch": [0.1, 0.0],
    "PeoplePerception/Person/7/IsLookingAtRobot": True,
}


def _memory(key: str, *args: Any, **kwargs: Any) -> Any:
    return MEMORY.get(key, 0.9)


def _rig(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Rig:
    recorder = Recorder(_moves)
    walks: list[threading.Event] = []
    broken = {"on": False}

    def walk(*args: Any, **kwargs: Any) -> Any:
        done = threading.Event()
        walks.append(done)
        return FakeFuture(True, done=done) if kwargs.get("_async") else None

    def halt(*args: Any, **kwargs: Any) -> None:
        for done in walks:
            done.set()

    def hand(*args: Any, **kwargs: Any) -> None:
        # A hand moves until a stop ends it; 5 s at most, so a check that sends no stop still ends.
        done = threading.Event()
        walks.append(done)
        done.wait(5.0)

    qi = fake_qi_module(
        lambda call: recorder.add(f"sdk:{call[0]}", call[1], call[2], call[3]),
        answers={"moveTo": walk, "stopMove": halt, "killAll": halt, "getData": _memory, "openHand": hand,
                 "closeHand": hand},
    )
    session = qi.Session

    class _Unreachable:
        def connect(self, url: str) -> None:
            raise RuntimeError(f"Failed to connect to {url}")

    qi.Session = lambda: _Unreachable() if broken["on"] else session()
    install_modules(monkeypatch, {"qi": qi})
    settings = {"ip": "127.0.0.1"}

    def build() -> RobotBase:
        return PepperAdapter(**settings)

    return Rig(
        slug="softbank_pepper", settings=settings, recorder=recorder, build=build, close=lambda: halt(),
        target=[0.0, 0.3, 0.0, -0.3, 0.0], slow_move=lambda adapter: adapter.navigate_to(1.0, 0.0, 0.0),
        break_connect=lambda: broken.update(on=True),
        grip=Grip(command=gripper_command, slow_stop=slow_next_send(recorder).arm,
                  held=lambda mark: any(sent.what == "killAll" for sent in recorder.since(mark))),
    )


RIGS = {"softbank_pepper": _rig}

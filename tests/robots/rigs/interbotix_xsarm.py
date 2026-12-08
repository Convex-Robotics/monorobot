"""The Interbotix arms on ``FakeDynamixelBus``, through the stand-in for dynamixel-sdk, each arm as the maker's setup
leaves it: resting on its sleep pose with torque off.

The stand-in has no clock of its own, so these rigs give no ``slowest_start`` and no ``planned_wait_s``."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

from monorobot.hal.adapters.interbotix_xsarm import adapter as xs
from monorobot.hal.adapters.interbotix_xsarm.adapter import ADAPTERS
from tests.robots.fake_dynamixel import (
    FakeDynamixelBus,
    FakeServo,
    fake_sdk_for,
    set_up_as,
    ticks,
    vx300s_servos,
    wx250s_servos,
    xsarm_servos,
)
from tests.robots.fake_sdk import install_modules
from tests.robots.record import Recorder
from tests.robots.rigs import Grip, Rig, RigFactory, gripper_command, slow_next_send

PORT = "/dev/ttyDXL"
SETTINGS = {"port": PORT}
TARGET = [0.2, -0.3, 0.3, 0.1, 0.2, 0.1]
# The four- and five-joint arms: the same target without the forearm roll (and the wrist rotate).
TARGETS = {4: [0.2, -0.3, 0.3, 0.2], 5: [0.2, -0.3, 0.3, 0.2, 0.1]}
# The waist by 1.2 rad at a third of the top speed (pi/2 rad/s): about 2.3 s.
SLOW = [1.2, -1.8, 1.55, 0.0, 0.8, 0.0]
GOAL_POSITION = 116
BAD = [{"port": ""}, {"port": None}, {"baudrate": 0}, {"baudrate": "fast"}, {"baudrate": True}]


def hold_at(bus: FakeDynamixelBus, table: xs.ArmTable, joints: Sequence[float]) -> None:
    set_up_as(bus, [(s.id, s.mode, bus.servos[s.id].memory[10], s.limits) for s in table.servos])
    bus.hold_at({i: ticks(v) for i, v in zip(table.joint_ids, joints, strict=True)})


def grip(bus: FakeDynamixelBus, recorder: Recorder, table: xs.ArmTable) -> Grip | None:
    gripper = table.gripper_id
    if not gripper:
        return None

    def held(mark: int) -> bool:
        written = any(sent.what == "sync_write" and sent.args[0] == GOAL_POSITION and gripper in sent.args[1]
                      for sent in recorder.since(mark))
        return written and abs(bus.value(gripper, GOAL_POSITION) - bus.present(gripper)) <= 1.0

    return Grip(command=gripper_command, slow_stop=slow_next_send(recorder).arm, held=held)


def rest_pose(cls: type) -> list[float] | None:
    if getattr(cls, "LOWER", None) is None:
        return None
    return [float(v) for v in cls.TABLE.sleep]  # type: ignore[attr-defined]


def _factory(slug: str, servos: Callable[[], list[FakeServo]], slow: Callable[[Any], Any] | None) -> RigFactory:
    cls = ADAPTERS[slug]
    target = TARGETS.get(len(cls.TABLE.joints), TARGET)

    def rig(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Rig:
        monkeypatch.setattr(xs, "REST_SPEED", 1.0)
        monkeypatch.setattr(xs, "REST_PROFILE_VELOCITY", 0)       # no fence: the servos follow the stream at once
        bus = FakeDynamixelBus(servos())
        module, recorder = fake_sdk_for({PORT: bus})
        install_modules(monkeypatch, {"dynamixel_sdk": module})

        def break_connect() -> None:
            bus.silent = set(bus.servos)

        return Rig(slug=slug, settings=dict(SETTINGS), recorder=recorder, build=lambda: cls(**SETTINGS),
                   close=lambda: None, target=list(target), slow_move=slow, break_connect=break_connect,
                   bad_settings=list(BAD), hold_at=lambda joints: hold_at(bus, cls.TABLE, joints),
                   motors_on=lambda: [bool(v) for _, v in sorted(bus.torque().items())], rest_pose=rest_pose(cls),
                   grip=grip(bus, recorder, cls.TABLE) if slow is not None else None)

    return rig


RIGS = {
    "interbotix_wx250s": _factory("interbotix_wx250s", wx250s_servos, lambda a: a.move_joints(SLOW, 1 / 3)),
    "interbotix_vx300s": _factory("interbotix_vx300s", vx300s_servos,
                                  lambda a: a.move_joints([1.2, -1.83, 1.55, 0.0, 0.8, 0.0], 1 / 3)),
    # A leader takes no move at all: it has nothing a stop could end.
    "interbotix_wx250s_leader": _factory("interbotix_wx250s_leader", wx250s_servos, None),
    "interbotix_vx300s_leader": _factory("interbotix_vx300s_leader", vx300s_servos, None),
}


def _waist_away(slug: str) -> Callable[[Any], Any]:
    """The waist by 1.2 rad from the sleep pose at a third of the top speed (pi/2 rad/s): about 2.3 s."""
    def move(adapter: Any) -> Any:
        return adapter.move_joints([1.2, *adapter.TABLE.sleep[1:]], 1 / 3)

    return move


for _slug in ("interbotix_px100", "interbotix_px150", "interbotix_rx150", "interbotix_rx200", "interbotix_wx200",
              "interbotix_wx250", "interbotix_vx250", "interbotix_vx300"):
    RIGS[_slug] = _factory(_slug, lambda slug=_slug: xsarm_servos(slug), _waist_away(_slug))

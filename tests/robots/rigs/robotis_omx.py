"""The ROBOTIS OMX-F, OMX-L, OpenMANIPULATOR-X and Koch v1.1 on ``FakeDynamixelBus``, through the stand-in for
dynamixel-sdk, each as the maker's setup or ``lerobot-calibrate`` leaves it."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from monorobot.hal.adapters.interbotix_xsarm import adapter as xs
from monorobot.hal.adapters.robotis_omx import koch
from monorobot.hal.adapters.robotis_omx.adapter import ADAPTERS
from tests.robots.fake_dynamixel import (
    KOCH_FOLLOWER_CALIBRATION,
    KOCH_LEADER_CALIBRATION,
    FakeDynamixelBus,
    FakeServo,
    fake_sdk_for,
    koch_follower_servos,
    koch_leader_servos,
    omx_f_servos,
    omx_l_servos,
    open_manipulator_x_servos,
    write_lerobot_calibration,
)
from tests.robots.fake_sdk import install_modules
from tests.robots.rigs import Rig, RigFactory
from tests.robots.rigs.interbotix_xsarm import grip, hold_at, rest_pose

PORT = "/dev/ttyACM0"
SETTINGS = {"port": PORT}
TARGET = [0.2, -0.5, 0.5, 0.3, 0.2]
# Joint 1 by 1.2 rad at a third of the top speed (2.4 rad/s): about 1.5 s.
SLOW = [1.2, -1.57, 1.55, 1.57, 0.0]
BAD = [{"port": ""}, {"port": None}, {"baudrate": 0}, {"baudrate": "fast"}, {"baudrate": True}]


def _factory(slug: str, servos: Callable[[], list[FakeServo]], slow: Callable[[Any], Any] | None,
             target: list[float] = TARGET) -> RigFactory:
    cls = ADAPTERS[slug]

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
    "robotis_omx_f": _factory("robotis_omx_f", omx_f_servos, lambda a: a.move_joints(SLOW, 1 / 3)),
    # A leader takes no move at all: it has nothing a stop could end.
    "robotis_omx_l": _factory("robotis_omx_l", omx_l_servos, None),
    # Joint 1 by 1.2 rad at a third of the top speed (2.4 rad/s): about 1.5 s. It has no rest pose.
    "robotis_open_manipulator_x": _factory("robotis_open_manipulator_x", open_manipulator_x_servos,
                                           lambda a: a.move_joints([1.2, -1.0, 0.7, 0.3], 1 / 3),
                                           [0.2, -0.5, 0.5, 0.3]),
}

KOCH_PORT = "/dev/ttyKOCH"
KOCH_SETTINGS = {"port": KOCH_PORT}
KOCH_TARGET = [0.2, -0.3, 0.3, 0.2, 0.1]
KOCH_BAD = [*BAD, {"robot_id": ""}, {"robot_id": "../follower"}, {"robot_id": 7}]


def _koch_factory(slug: str, robot_id: str, servos: Callable[[], list[FakeServo]],
                  calibration: dict[str, tuple[int, int, int, int]], slow: Callable[[Any], Any] | None) -> RigFactory:
    cls = koch.ADAPTERS[slug]

    def rig(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Rig:
        root = tmp_path / "lerobot-calibration"
        monkeypatch.setenv("HF_LEROBOT_CALIBRATION", str(root))
        write_lerobot_calibration(root, cls.FOLDER, robot_id, calibration)
        bus = FakeDynamixelBus(servos(), position_mode_rules=True)
        module, recorder = fake_sdk_for({KOCH_PORT: bus})
        install_modules(monkeypatch, {"dynamixel_sdk": module})

        def break_connect() -> None:
            bus.silent = set(bus.servos)

        made = Rig(slug=slug, settings=dict(KOCH_SETTINGS), recorder=recorder, build=lambda: cls(**KOCH_SETTINGS),
                   close=lambda: None, target=list(KOCH_TARGET), slow_move=slow, break_connect=break_connect,
                   bad_settings=list(KOCH_BAD), grip=grip(bus, recorder, cls.TABLE) if slow is not None else None)
        made.motors_on = lambda: [bool(v) for _, v in sorted(bus.torque().items())]  # type: ignore[attr-defined]
        return made

    return rig


# The shoulder pan by 1.2 rad from the middle at a third of the top speed (2.4 rad/s): about 1.5 s. A leader takes no
# move at all.
RIGS["koch_v11_follower"] = _koch_factory("koch_v11_follower", koch.FOLLOWER_ID, koch_follower_servos,
                                          KOCH_FOLLOWER_CALIBRATION,
                                          lambda a: a.move_joints([1.2, 0.0, 0.0, 0.0, 0.0], 1 / 3))
RIGS["koch_v11_leader"] = _koch_factory("koch_v11_leader", koch.LEADER_ID, koch_leader_servos,
                                        KOCH_LEADER_CALIBRATION, None)

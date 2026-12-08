"""The UFACTORY arms on the xarm-python-sdk stand-in of ``tests/robots/fake_xarm.py``.

The gripper is a setting on these arms, so each rig's ``grip`` builds its arm with one."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from monorobot.hal.adapters.ufactory_xarm.adapter import ADAPTERS
from monorobot.hal.base import RobotBase
from tests.robots import fake_xarm
from tests.robots.rigs import Grip, Rig, RigFactory, SlowCall, gripper_command

BAD_SETTINGS = [
    {"host": ""}, {"host": 7}, {"net_port": 0}, {"net_port": 503}, {"net_port": True}, {"gripper": "robotiq"},
    {"max_speed": 0.0}, {"max_speed": 1.5}, {"max_tool_speed_m_s": -0.1}, {"max_tool_speed_m_s": 2.0},
    {"home_joints": [0.0]}, {"home_joints": [9.0] * 7},
]


def target(slug: str) -> list[float]:
    return [0.1 * (1 if i % 2 else -1) for i in range(ADAPTERS[slug].MODEL.axis)]


def far(slug: str) -> list[float]:
    """Far from the stand-in's start: 2 rad on joint 1 takes 2 s at 0.25 of 4 rad/s, and longer slower."""
    return [2.0] + [0.0] * (ADAPTERS[slug].MODEL.axis - 1)


# The gripper each model's grip check is built with: every kind the driver takes, on some model.
GRIPPERS = {"ufactory_xarm5": "xarm_gripper", "ufactory_xarm6": "g2", "ufactory_xarm7": "xarm_gripper",
            "ufactory_850": "g2", "ufactory_lite6": "lite6"}
GRIPPER_STOPS = {"xarm_gripper": "set_gripper_position", "g2": "set_gripper_g2_position",
                 "lite6": "stop_lite6_gripper"}


def _factory(slug: str) -> RigFactory:
    cls = ADAPTERS[slug]

    def rig(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Rig:
        arm = fake_xarm.new_arm(slug)
        fake_xarm.install(monkeypatch, arm)
        settings = {"host": "127.0.0.1"}

        def build() -> RobotBase:
            return cls(**settings)

        def broken() -> None:
            arm.refuse_connect = True

        slow: Callable[[RobotBase], object] = lambda adapter: adapter.move_joints(far(slug), 0.25)  # noqa: E731
        stop_slow = SlowCall()
        arm.before["set_state"] = stop_slow.wait
        kind = GRIPPERS[slug]

        def held(mark: int) -> bool:
            return any(sent.what == GRIPPER_STOPS[kind] for sent in arm.recorder.since(mark))

        grip = Grip(command=gripper_command, slow_stop=stop_slow.arm, held=held,
                    build=lambda: cls(**{**settings, "gripper": kind}))
        return Rig(
            slug=slug, settings=settings, recorder=arm.recorder, build=build, close=lambda: None,
            target=target(slug), slow_move=slow, break_connect=broken, bad_settings=BAD_SETTINGS, grip=grip,
        )

    return rig


RIGS = {slug: _factory(slug) for slug in ADAPTERS}

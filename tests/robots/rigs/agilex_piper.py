"""The AgileX arms on ``FakePiper``, through the stand-in for python-can.

The maker's damped emergency stop is the arm's one stop, so the gripper counts as held when that stop went out and
the stand-in's gripper is headed nowhere."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from monorobot.hal.adapters.agilex_piper import adapter as piper
from monorobot.hal.adapters.agilex_piper.adapter import ADAPTERS
from monorobot.hal.base import RobotBase
from tests.robots.fake_piper import FakePiper, fake_can_for
from tests.robots.fake_sdk import install_modules
from tests.robots.rigs import Grip, Rig, RigFactory, gripper_command, slow_next_send

SETTINGS = {"channel": "can0", "interface": "socketcan"}
BAD_SETTINGS = [
    {"channel": ""}, {"interface": "pcan"}, {"bitrate": 0}, {"bitrate": True}, {"max_speed": 0.0},
    {"max_speed": 1.5}, {"max_tool_speed_m_s": -0.1}, {"gripper_stroke_m": 0.05}, {"firmware": "banana"},
    {"home_joints": [0.0] * 5}, {"fresh_start": "yes"},
]


def arm_for(slug: str, **kwargs) -> FakePiper:
    model = ADAPTERS[slug].MODEL
    if model.line == "nero":
        kwargs.setdefault("firmware", "1.21")
        return FakePiper(joints=7, has_gripper=False, **kwargs)
    return FakePiper(joints=6, **kwargs)


def target_for(slug: str) -> list[float]:
    return [0.2] * 7 if ADAPTERS[slug].MODEL.line == "nero" else [0.2, 0.5, -0.5, 0.2, 0.2, 0.2]


def far_for(slug: str) -> list[float]:
    """Far from the start (all zeros) at 2 % of the top speed: several seconds."""
    return [0.6] * 7 if ADAPTERS[slug].MODEL.line == "nero" else [0.6, 0.6, -0.6, 0.6, 0.6, 0.6]


def _factory(slug: str) -> RigFactory:
    cls = ADAPTERS[slug]

    def rig(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Rig:
        arm = arm_for(slug)
        module, recorder = fake_can_for(arm)
        install_modules(monkeypatch, {"can": module})

        def build() -> RobotBase:
            return cls(**SETTINGS)

        def break_connect() -> None:
            # The fake answers within milliseconds when it speaks, so 0.3 s gives the same failure as 1.5 s.
            monkeypatch.setattr(piper, "FEEDBACK_WAIT_S", 0.3)
            arm.silent = True

        def held(mark: int) -> bool:
            stopped = any(sent.what == "0x150" and sent.args[0][:1] == b"\x01" for sent in recorder.since(mark))
            return stopped and arm.gripper_target is None

        grip = Grip(command=gripper_command, slow_stop=slow_next_send(recorder).arm, held=held) \
            if cls.MODEL.has_gripper else None
        far = far_for(slug)
        slow: Callable[[RobotBase], object] = lambda adapter: adapter.move_joints(far, 0.02)  # noqa: E731
        return Rig(
            slug=slug, settings=dict(SETTINGS), recorder=recorder, build=build, close=lambda: None,
            target=target_for(slug), slow_move=slow, break_connect=break_connect, bad_settings=BAD_SETTINGS,
            grip=grip,
        )

    return rig


RIGS = {slug: _factory(slug) for slug in ADAPTERS}

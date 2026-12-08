"""The Universal Robots arms on ``FakeUrController``: a program with movej or movel, or a dashboard power on or
brake release, is a motion."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from monorobot.hal.adapters.universal_robots.adapter import ADAPTERS
from monorobot.hal.base import RobotBase
from tests.robots.fake_ur import FakeUrController
from tests.robots.rigs import Rig, RigFactory

TARGET = [0.2, -1.4, 0.3, -1.4, 0.2, 0.1]
# Far from the fake's start, at 5 % of the top speed: several seconds on every model.
FAR = [2.0, -1.5708, 0.0, -1.5708, 0.0, 0.0]

BAD_SETTINGS = [
    {"host": ""}, {"net_port": 0}, {"rtde_port": 70000}, {"secondary_port": True}, {"max_speed": 0.0},
    {"max_speed": 1.5}, {"max_tool_speed_m_s": -0.1}, {"watchdog_register": 48},
    {"home_joints": [0.0] * 5}, {"home_joints": [0.0, 0.0, 4.0, 0.0, 0.0, 0.0]},
]


def fake_for(slug: str) -> FakeUrController:
    """A started fake controller that says it is the model of ``slug``."""
    model = ADAPTERS[slug].MODEL
    version = "5.15.0.12345" if model.software_major == 5 else "3.15.8.106339"
    return FakeUrController(version=version, model=model.dashboard_name).start()


def _factory(slug: str) -> RigFactory:
    cls = ADAPTERS[slug]

    def rig(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Rig:
        fake = fake_for(slug)
        settings = fake.settings

        def build() -> RobotBase:
            return cls(**settings)

        slow: Callable[[RobotBase], object] = lambda adapter: adapter.move_joints(FAR, 0.05)  # noqa: E731
        return Rig(
            slug=slug, settings=settings, recorder=fake.recorder, build=build, close=fake.close, target=TARGET,
            slow_move=slow, break_connect=fake.refuse_connections, bad_settings=BAD_SETTINGS,
        )

    return rig


RIGS = {slug: _factory(slug) for slug in ADAPTERS}

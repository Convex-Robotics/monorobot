"""The Reachy Mini on ``FakeReachyDaemon``: a timed move, a wake-up or sleep move, or turning the motors on or off is
a motion."""

from __future__ import annotations

from pathlib import Path

import pytest

from monorobot.hal.adapters.pollen_reachy_mini import ReachyMiniAdapter
from monorobot.hal.base import RobotBase
from tests.robots.fake_reachy import FakeReachyDaemon
from tests.robots.rigs import Rig, slow_head_move

BAD_SETTINGS = [
    {"host": ""}, {"host": "  "}, {"host": "http://reachy-mini.local"}, {"host": 7}, {"net_port": 0},
    {"net_port": 70000}, {"net_port": True}, {"request_timeout_s": 0.0}, {"request_timeout_s": float("nan")},
    {"request_timeout_s": 60.0},
]


def rig(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Rig:
    fake = FakeReachyDaemon().start()
    settings = fake.settings

    def build() -> RobotBase:
        return ReachyMiniAdapter(**settings)

    return Rig(
        slug="pollen_reachy_mini", settings=settings, recorder=fake.recorder, build=build, close=fake.close,
        target=None, slow_move=slow_head_move, break_connect=fake.refuse_connections, bad_settings=BAD_SETTINGS,
    )


RIGS = {"pollen_reachy_mini": rig}

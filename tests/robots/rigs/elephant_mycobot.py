"""The Elephant Robotics M5 arms on ``FakeMyCobot``, through a stand-in for ``serial.Serial()``."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from monorobot.hal.adapters.elephant_mycobot import adapter as elephant
from monorobot.hal.adapters.elephant_mycobot.adapter import ADAPTERS
from monorobot.hal.base import RobotBase
from tests.robots.fake_mycobot import FakeMyCobot, patch_mycobot_serial
from tests.robots.record import Recorder
from tests.robots.rigs import Rig, RigFactory, short_sleeps

SETTINGS = {"port": "/dev/fake-mycobot"}
BAD_SETTINGS = [{"port": ""}, {"port": None}, {"port": "   "}]
TARGET = [0.2, 0.3, -0.3, 0.2, 0.2, 0.2]
FAR = [0.5, 0.5, -0.5, 0.5, 0.5, 0.5]


def _factory(slug: str) -> RigFactory:
    cls = ADAPTERS[slug]

    def rig(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Rig:
        recorder = Recorder.still()
        # The fake needs no 1.5 s after the port opens, and no 0.1 s between readings.
        short_sleeps(monkeypatch, elephant, 0.02)
        arm = FakeMyCobot(top_deg_s=cls.MODEL.top_deg_s)
        ports = patch_mycobot_serial(monkeypatch, arm, recorder)

        def build() -> RobotBase:
            return cls(**SETTINGS)

        def break_connect() -> None:
            # The fake answers within milliseconds when it speaks, so 0.05 s gives the same failure.
            monkeypatch.setattr(elephant, "ANSWER_WAIT_S", 0.05)
            arm.silent = True

        # At speed 0.02 (speed number 1, about 1.6 deg/s on the 280) the far target is several seconds away.
        slow: Callable[[RobotBase], object] = lambda adapter: adapter.move_joints(FAR, 0.02)  # noqa: E731

        def close() -> None:
            assert arm.forbidden == [], f"the driver sent {arm.forbidden}"
            assert all(port.dtr_writes == 0 for port in ports), "the driver changed DTR"

        return Rig(
            slug=slug, settings=dict(SETTINGS), recorder=recorder, build=build, close=close, target=list(TARGET),
            slow_move=slow, break_connect=break_connect, bad_settings=BAD_SETTINGS,
        )

    return rig


RIGS = {slug: _factory(slug) for slug in ADAPTERS}

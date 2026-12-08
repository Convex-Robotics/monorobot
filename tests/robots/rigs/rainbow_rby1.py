"""The RB-Y1 A and M on the stand-in for rby1-sdk 0.10.1 (``tests/robots/fake_rby1.py``). Closing the rig fails the
test if the driver sent anything it must never send."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from monorobot.hal.adapters.rainbow_rby1 import RBY1AAdapter, RBY1MAdapter
from monorobot.hal.base import RobotBase
from tests.robots import fake_rby1
from tests.robots.fake_sdk import install_modules
from tests.robots.record import Recorder
from tests.robots.rigs import Rig

# The left arm near the stand-in's start pose.
TARGET = [0.25, 0.25, 0.05, -0.9, 0.05, 0.6, 0.05]
BAD_SETTINGS = [{"host": ""}, {"host": "   "}, {"host": None}, {"host": "192.168.30.1:50051"}]


def _rig_for(slug: str, cls: type[RobotBase], model: str) -> Callable[[pytest.MonkeyPatch, Path], Rig]:
    def make(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Rig:
        recorder = Recorder(fake_rby1.moves)
        fake = fake_rby1.FakeRBY1(recorder, model=model)
        install_modules(monkeypatch, fake_rby1.modules(fake))
        settings = {"host": "192.168.30.1"}

        def build() -> RobotBase:
            return cls(**settings)

        def close() -> None:
            fake.release()
            fake.assert_clean()

        return Rig(
            slug=slug, settings=settings, recorder=recorder, build=build, close=close, target=list(TARGET),
            slow_move=lambda adapter: adapter.navigate_to(2.0, 0.0),
            break_connect=lambda: setattr(fake, "refuse", True), bad_settings=BAD_SETTINGS,
        )
    return make


RIGS = {"rainbow_rby1_a": _rig_for("rainbow_rby1_a", RBY1AAdapter, "A"),
        "rainbow_rby1_m": _rig_for("rainbow_rby1_m", RBY1MAdapter, "M")}

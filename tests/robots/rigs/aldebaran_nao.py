"""NAO 6 on the fake ``qi`` of ``tests/robots/fake_nao.py``.

``limp`` does not count ``rest()``: it is the maker's controlled crouch, sent when the app ends so NAO is not left
standing alone.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from monorobot.hal.adapters.aldebaran_nao import NaoAdapter
from monorobot.hal.base import RobotBase
from tests.robots.fake_nao import FakeNao, limp, quick
from tests.robots.rigs import Rig


def _rig(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Rig:
    fake = FakeNao().install(monkeypatch)
    quick(monkeypatch)
    settings = {"ip": "127.0.0.1"}

    def build() -> RobotBase:
        return NaoAdapter(**settings)

    return Rig(
        slug="aldebaran_nao6", settings=settings, recorder=fake.recorder, build=build, close=fake.release,
        target=None, slow_move=lambda adapter: adapter.navigate_to(2.0, 0.0),
        break_connect=lambda: setattr(fake, "unreachable", True),
        bad_settings=[{"ip": None}, {"ip": ""}, {"port": 0}, {"port": "9559"}, {"port": True}],
        limp=limp,
    )


RIGS = {"aldebaran_nao6": _rig}

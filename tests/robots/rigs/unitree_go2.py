"""The Go2 EDU and the Go2-W on the fake Unitree SDK of ``tests/robots/fake_unitree.py``."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from monorobot.hal.adapters.unitree_go2 import Go2Adapter, Go2WAdapter
from monorobot.hal.adapters.unitree_go2 import adapter as go2
from monorobot.hal.base import RobotBase
from tests.robots.fake_unitree import FakeUnitree, quick_connect
from tests.robots.rigs import Rig


def _rig_for(slug: str, cls: type[Go2Adapter]) -> Callable[[pytest.MonkeyPatch, Path], Rig]:
    def make(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Rig:
        fake = FakeUnitree(wheels=4 if cls is Go2WAdapter else 0).install(monkeypatch)
        quick_connect(monkeypatch)
        # The fake dog stops at once, so the stop's speed check runs after 0.05 s, not 0.5 s.
        monkeypatch.setattr(go2, "STOP_CHECK_S", 0.05)
        settings = {"host": "127.0.0.1", "connect_retries": 1, "connect_retry_delay": 0.0}

        def build() -> RobotBase:
            return cls(**settings)

        return Rig(
            slug=slug, settings=settings, recorder=fake.recorder, build=build, close=fake.release,
            target=None, slow_move=lambda adapter: adapter.navigate_to(2.0, 0.0),
            break_connect=lambda: setattr(fake, "silent", True),
            bad_settings=[{"host": None}, {"host": ""}, {"interface": ""}, {"dds_domain": 300}],
        )
    return make


RIGS = {"unitree_go2": _rig_for("unitree_go2", Go2Adapter), "unitree_go2w": _rig_for("unitree_go2w", Go2WAdapter)}

"""The G1 EDU (29 and 23 joints) and the R1 EDU on the fake Unitree SDK of ``tests/robots/fake_unitree_humanoid.py``."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from monorobot.hal.adapters.unitree_humanoid import G1Adapter, G1Adapter23, R1Adapter
from monorobot.hal.base import RobotBase
from tests.robots.fake_unitree_humanoid import FakeUnitreeHumanoid, limp, quick
from tests.robots.rigs import Rig

# Each slug's class and what its fake plays: (class, robot, mode_machine, FSM id).
FAKES = {
    "unitree_g1_29dof": (G1Adapter, "g1", 5, 500),
    "unitree_g1_23dof": (G1Adapter23, "g1", 4, 500),
    "unitree_r1": (R1Adapter, "r1", 0, 811),
}


def _rig_for(slug: str) -> Callable[[pytest.MonkeyPatch, Path], Rig]:
    cls, robot, mode_machine, fsm_id = FAKES[slug]

    def make(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Rig:
        fake = FakeUnitreeHumanoid(robot=robot, mode_machine=mode_machine, fsm_id=fsm_id).install(monkeypatch)
        quick(monkeypatch)
        settings = {"host": "127.0.0.1"}

        def build() -> RobotBase:
            return cls(**settings)

        return Rig(
            slug=slug, settings=settings, recorder=fake.recorder, build=build, close=fake.release,
            target=None, slow_move=lambda adapter: adapter.navigate_to(2.0, 0.0),
            break_connect=lambda: setattr(fake, "silent", True),
            bad_settings=[{"host": None}, {"host": ""}, {"interface": ""}, {"dds_domain": 300}],
            limp=limp,
        )
    return make


RIGS = {slug: _rig_for(slug) for slug in FAKES}

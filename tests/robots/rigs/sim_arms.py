"""Rigs for the kinematic twins: no fake needed, each arm lives in a state file under the test's folder."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from monorobot.hal.adapters.sim_arms import ADAPTERS_BY_SLUG, SimArmAdapter
from monorobot.hal.base import RobotBase
from monorobot.hal.sim import arm as sim_arm
from tests.robots.record import Recorder
from tests.robots.rigs import Grip, Rig, SlowCall, gripper_command, sim_gripper_held

BAD = [{"time_scale": 0}, {"robot_id": "no spaces"}, {"max_speed": 0}, {"max_speed": 2.0},
       {"max_tool_speed_m_s": float("nan")}, {"home_joints": [0.0]}]
# The gripper's whole stroke in the gripper check: past the stop's slowed freeze, inside the twin's wait for it.
GRIP_STROKE_S = 2.5


def _moves(channel: str, what: str, args: tuple, kwargs: dict) -> bool:
    return what == "set_goal"


def target(cls: type[SimArmAdapter]) -> list[float]:
    out = []
    for home, (lo, hi) in zip(cls.DESCRIPTION.home_rad, cls.DESCRIPTION.limits_rad, strict=True):
        out.append(home + (0.1 if (lo + hi) / 2 >= home else -0.1))
    return out


def far(cls: type[SimArmAdapter]) -> list[float]:
    home = list(cls.DESCRIPTION.home_rad)
    return [home[0] + 1.5, *home[1:]]


def slow_speed(cls: type[SimArmAdapter]) -> float:
    """The ``speed`` fraction at which ``far`` takes about 15 s, well inside the longest move the twin takes."""
    return min(1.0, 1.5 / (15.0 * cls.DESCRIPTION.joint_speeds[0]))


def _rig(slug: str, cls: type[SimArmAdapter], monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Rig:
    recorder = Recorder(_moves)
    state_dir = tmp_path / "sim"
    settings: dict[str, Any] = {"robot_id": "conformance", "state_dir": str(state_dir), "time_scale": 1.0}

    slow = SlowCall()
    built: list[Any] = []

    def build() -> RobotBase:
        adapter = cls(**settings)
        arm = adapter._arm
        set_goal, freeze = arm.set_goal, arm.freeze

        def recorded(*args: Any, **kwargs: Any) -> None:
            recorder.add("sim", "set_goal", args, kwargs)
            set_goal(*args, **kwargs)

        def slowed() -> None:
            slow.wait()
            freeze()

        arm.set_goal, arm.freeze = recorded, slowed
        built.append(arm)
        return adapter

    def held(mark: int) -> bool:
        return sim_gripper_held(recorder, built[-1])

    def slow_gripper() -> RobotBase:
        monkeypatch.setattr(sim_arm, "GRIPPER_OPENING_PER_S", 1.0 / GRIP_STROKE_S)
        return build()

    def break_connect() -> None:
        # The simulated arm is unplugged: connect() refuses it, as serve's unplug does.
        state_dir.mkdir(parents=True, exist_ok=True)
        (state_dir / "conformance.json").write_text(json.dumps({"connected": False}), encoding="utf-8")

    return Rig(slug=slug, settings=settings, recorder=recorder, build=build, close=lambda: None,
               target=target(cls), slow_move=lambda adapter: adapter.move_joints(far(cls), speed=slow_speed(cls)),
               break_connect=break_connect, bad_settings=list(BAD),
               grip=Grip(command=gripper_command, slow_stop=slow.arm, held=held, build=slow_gripper)
               if cls.DESCRIPTION.gripper_stroke_m is not None else None)


def _factory(slug: str, cls: type[SimArmAdapter]) -> Any:
    def make(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Rig:
        return _rig(slug, cls, monkeypatch, tmp_path)

    return make


RIGS = {slug: _factory(slug, cls) for slug, cls in ADAPTERS_BY_SLUG.items()}

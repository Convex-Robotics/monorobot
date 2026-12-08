"""Rigs for the simulated SO-101 pair: no fake needed, the arm lives in a state file under the test's folder."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from monorobot.hal.adapters.sim_so101 import SimSO101FollowerAdapter, SimSO101LeaderAdapter
from monorobot.hal.base import RobotBase
from monorobot.hal.sim import arm as sim_arm
from tests.robots.record import Recorder
from tests.robots.rigs import Grip, Rig, SlowCall, gripper_command, sim_gripper_held

TARGET = [0.2, -0.3, 0.3, 0.2, 0.1]
FAR = [1.5, 1.5, -1.5, 1.5, 2.5]
BAD = [{"time_scale": 0}, {"on_exit": "drop"}, {"connect_mode": "grab"}, {"robot_id": "no spaces"}]
# The gripper's whole stroke in the gripper check: well past the stop's slowed freeze and the check's wait.
GRIP_STROKE_S = 2.5


def _moves(channel: str, what: str, args: tuple, kwargs: dict) -> bool:
    return what == "set_goal"


def _rig(slug: str, cls: type, extra: dict[str, Any], slow_move: Any, monkeypatch: pytest.MonkeyPatch,
         tmp_path: Path) -> Rig:
    recorder = Recorder(_moves)
    state_dir = tmp_path / "sim"
    settings = {"robot_id": "conformance", "state_dir": str(state_dir), "time_scale": 1.0, **extra}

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
               target=list(TARGET), slow_move=slow_move, break_connect=break_connect, bad_settings=list(BAD),
               grip=Grip(command=gripper_command, slow_stop=slow.arm, held=held, lasts=False, build=slow_gripper)
               if cls is SimSO101FollowerAdapter else None)


def _follower(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Rig:
    return _rig("sim_so101_follower", SimSO101FollowerAdapter, {},
                lambda adapter: adapter.move_joints(FAR, speed=0.05), monkeypatch, tmp_path)


def _leader_slow_move(adapter: Any) -> Any:
    adapter.set_torque_mode("hold")
    return adapter.move_joints(FAR, speed=0.05)


def _leader(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Rig:
    rig = _rig("sim_so101_leader", SimSO101LeaderAdapter, {"motion": "still"}, _leader_slow_move, monkeypatch, tmp_path)
    rig.bad_settings.append({"motion": "dance"})
    return rig


RIGS = {"sim_so101_follower": _follower, "sim_so101_leader": _leader}

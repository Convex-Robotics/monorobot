"""The WidowX AI follower and leader on the stand-in for trossen-arm 1.11.0 (``tests/robots/fake_trossen``).

The stand-in plays each goal on the wall clock, so a Lower from ``SLOWEST_START`` takes about 6.5 s here."""

from __future__ import annotations

from pathlib import Path

import pytest

from monorobot.hal.adapters.trossen_arm import adapter as widowx
from monorobot.hal.base import RobotBase
from tests.robots import fake_trossen
from tests.robots.record import Recorder
from tests.robots.rigs import Grip, Rig, SlowCall, gripper_command

# Near the stand-in's start: a fraction of a second at full speed.
TARGET = [0.15, 0.65, 0.55, 0.15, 0.15, 0.15]
# Far from it, at 5 % of the speed: about 15 s.
FAR = [2.5, 2.0, 2.0, 1.0, -1.0, 2.5]

# The waist at the end of its range has the farthest to go, and with the wrist turned down the straight way to the
# sleep pose dips below the clearance, so the Lower takes two moves.
SLOWEST_START = [widowx.SOURCE_RAD[0][1], 0.72, 0.5, -1.5, 0.0, 0.0]
# The calls that give joints a position goal: (goal, its time, blocking).
POSITION_GOALS = ("set_all_positions", "set_arm_positions", "set_gripper_position")

BAD_SETTINGS = [{"host": ""}, {"host": "   "}, {"host": None}]
FOLLOWER_BAD_SETTINGS = [*BAD_SETTINGS, {"gripper_force_n": 0.0}, {"gripper_force_n": 40.5},
                         {"gripper_force_n": True}, {"gripper_force_n": float("nan")}, {"gripper_force_n": "20"}]


def _leader_move(adapter: RobotBase) -> object:
    adapter.set_torque_mode("hold")  # type: ignore[attr-defined]
    return adapter.move_joints(FAR, speed=0.05)  # type: ignore[attr-defined]


def _grip(controller: fake_trossen.FakeController, recorder: Recorder) -> Grip:
    slow = SlowCall()
    controller.during_call = lambda what, args: slow.wait()

    def held(mark: int) -> bool:
        here, headed = controller.positions()[6], controller.goals()[6]
        sent = [s for s in recorder.since(mark) if s.what == "set_gripper_position"]
        return abs(headed - here) < 1e-6 and any(abs(float(s.args[0]) - here) < 1e-6 for s in sent)

    return Grip(command=gripper_command, slow_stop=slow.arm, held=held)


def _rig(slug: str, cls: type, settings: dict, bad: list[dict], slow, monkeypatch: pytest.MonkeyPatch) -> Rig:
    recorder = Recorder(fake_trossen.moves)
    controller = fake_trossen.new_controller(recorder)
    fake_trossen.install(monkeypatch, controller)
    grip = _grip(controller, recorder) if slug == "trossen_wxai" else None

    def build() -> RobotBase:
        return cls(**settings)

    def close() -> None:
        controller.stop()
        fake_trossen.assert_nothing_forbidden(controller)

    def planned_s() -> float:
        return sum(float(sent.args[1]) for sent in recorder.sent if sent.what in POSITION_GOALS)

    return Rig(slug=slug, settings=settings, recorder=recorder, build=build, close=close, target=list(TARGET),
               slow_move=slow, break_connect=lambda: setattr(controller, "refuse", True), bad_settings=bad,
               hold_at=lambda joints: controller.rest_at([*map(float, joints), controller.positions()[6]]),
               motors_on=controller.holds, rest_pose=list(widowx.SLEEP_RAD), slowest_start=list(SLOWEST_START),
               planned_wait_s=planned_s, grip=grip)


def _follower(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Rig:
    return _rig("trossen_wxai", widowx.WidowXAIAdapter, {"host": "192.168.1.2", "gripper_force_n": 20.0},
                FOLLOWER_BAD_SETTINGS, lambda adapter: adapter.move_joints(FAR, 0.05), monkeypatch)


def _leader(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Rig:
    return _rig("trossen_wxai_leader", widowx.WidowXAILeaderAdapter, {"host": "192.168.1.3"}, BAD_SETTINGS,
                _leader_move, monkeypatch)


RIGS = {"trossen_wxai": _follower, "trossen_wxai_leader": _leader}

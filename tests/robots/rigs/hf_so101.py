"""Rigs for the SO-101 and SO-100 pairs, the two-arm SO-101 sets, LeKiwi and XLeRobot, on the stand-in for LeRobot
0.6.1.

The arms are built with ``on_exit="hold"``, so a disconnect sends no fold to rest; the fold has tests of its own.
The stand-in reaches each goal at once, so ``grip`` checks that a stop right after a gripper command holds it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from monorobot.detect.types import ROBOT_TYPES
from monorobot.hal.adapters.hf_so101 import (
    LeKiwiAdapter,
    SO100FollowerAdapter,
    SO100LeaderAdapter,
    SO101BimanualAdapter,
    SO101BimanualLeaderAdapter,
    SO101FollowerAdapter,
    SO101LeaderAdapter,
    XLeRobotAdapter,
)
from monorobot.hal.base import RobotBase
from tests.robots import fake_lerobot
from tests.robots.record import Recorder
from tests.robots.rigs import Grip, Rig, gripper_command, slow_next_send

TARGET = [0.2, -0.3, 0.3, 0.2, 0.1]
FAR = [1.5, 1.5, -1.5, 1.5, 2.5]       # inside both arms' limits; at speed 0.05 the move takes seconds
BAD = [{"port": ""}, {"port": None}, {"on_exit": "drop"}, {"connect_mode": "grab"}, {"rest_pose_deg": [0.0, 0.0]}]


def _held_at(recorder: Recorder, mark: int, what: str, channel: str | None, key: str, here: float) -> bool:
    return any(sent.what == what and (channel is None or sent.channel == channel) and sent.args
               and abs(float(sent.args[0].get(key, float("nan"))) - here) < 1e-6 for sent in recorder.since(mark))


def _grip(recorder: Recorder, held: Any) -> Grip:
    return Grip(command=gripper_command, slow_stop=slow_next_send(recorder).arm, held=held, lasts=False)


def _arms_held(recorder: Recorder, arms: list[Any]) -> Any:
    def held(mark: int) -> bool:
        sent = [s for s in recorder.since(mark) if s.what == "send_action" and "gripper" in s.args[0]]
        return len(sent) >= len(arms) and all(
            any(abs(float(s.args[0]["gripper"]) - arm.present["gripper"]) < 1e-6 for s in sent) for arm in arms)

    return held


def _rig(slug: str, cls: type, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, slow_move: Any) -> Rig:
    recorder = Recorder(fake_lerobot.moves)
    arm = fake_lerobot.new_arm(recorder)
    fake_lerobot.install(monkeypatch, arm)
    for name in ("HF_LEROBOT_HOME", "HF_HOME", "XDG_CACHE_HOME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HF_LEROBOT_CALIBRATION", str(tmp_path / "calibration"))
    calibration = tmp_path / "arm-calibration.json"
    calibration.write_text("{}", encoding="utf-8")
    settings = {"port": "/dev/fake-so-arm", "robot_id": "conformance", "calibration_path": str(calibration),
                "on_exit": "hold"}

    def build() -> RobotBase:
        return cls(**settings)

    def break_connect() -> None:
        arm.connect_fails = True

    grip = _grip(recorder, _arms_held(recorder, [arm])) if "gripper" in ROBOT_TYPES[slug].capabilities else None
    return Rig(slug=slug, settings=settings, recorder=recorder, build=build, close=lambda: None,
               target=list(TARGET), slow_move=slow_move, break_connect=break_connect, bad_settings=list(BAD),
               grip=grip)


def _follower_move(adapter: Any) -> Any:
    return adapter.move_joints(FAR, speed=0.05)


def _leader_move(adapter: Any) -> Any:
    adapter.set_torque_mode("hold")
    return adapter.move_joints(FAR, speed=0.05)


def _follower(slug: str, cls: type) -> Any:
    def factory(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Rig:
        rig = _rig(slug, cls, monkeypatch, tmp_path, _follower_move)
        rig.bad_settings += [{"max_relative_target": 0}, {"max_relative_target": {"gripper": 5.0}}]
        return rig

    return factory


def _leader(slug: str, cls: type) -> Any:
    def factory(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Rig:
        return _rig(slug, cls, monkeypatch, tmp_path, _leader_move)

    return factory


LEFT_PORT, RIGHT_PORT = "/dev/fake-so-left", "/dev/fake-so-right"
# A 0.3 rad move of the shoulder pan, at the slowest speed: it takes about 2 s.
SLOW_PAN = [0.3, 0.0, 0.0, 0.0, 0.0]
PAIR_BAD = [{"left_port": ""}, {"right_port": None}, {"right_port": LEFT_PORT}, {"on_exit": "drop"}]


def _pair_rig(slug: str, cls: type, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, slow_move: Any) -> Rig:
    recorder = Recorder(fake_lerobot.moves)
    arms = {LEFT_PORT: fake_lerobot.new_arm(recorder), RIGHT_PORT: fake_lerobot.new_arm(recorder)}
    fake_lerobot.install(monkeypatch, arms[LEFT_PORT], by_port=arms)
    _calibration_folder(monkeypatch, tmp_path)
    settings: dict[str, Any] = {"left_port": LEFT_PORT, "right_port": RIGHT_PORT, "on_exit": "hold"}
    for side in ("left", "right"):
        path = tmp_path / f"{side}-calibration.json"
        path.write_text("{}", encoding="utf-8")
        settings[f"{side}_robot_id"] = f"conformance_{side}"
        settings[f"{side}_calibration_path"] = str(path)

    def break_connect() -> None:
        arms[RIGHT_PORT].connect_fails = True

    grip = _grip(recorder, _arms_held(recorder, list(arms.values()))) \
        if "gripper" in ROBOT_TYPES[slug].capabilities else None
    return Rig(slug=slug, settings=settings, recorder=recorder, build=lambda: cls(**settings), close=lambda: None,
               target=list(TARGET) * 2, slow_move=slow_move, break_connect=break_connect, bad_settings=list(PAIR_BAD),
               grip=grip)


def _calibration_folder(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    for name in ("HF_LEROBOT_HOME", "HF_HOME", "XDG_CACHE_HOME"):
        monkeypatch.delenv(name, raising=False)
    folder = tmp_path / "calibration"
    monkeypatch.setenv("HF_LEROBOT_CALIBRATION", str(folder))
    return folder


def _pair_follower(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Rig:
    rig = _pair_rig("hf_so101_bimanual", SO101BimanualAdapter, monkeypatch, tmp_path,
                    lambda adapter: adapter.move_joints(SLOW_PAN * 2, speed=0.05))
    rig.bad_settings += [{"max_relative_target": 0}]
    return rig


def _pair_leader(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Rig:
    def slow_move(adapter: Any) -> Any:
        adapter.set_torque_mode("hold")
        return adapter.move_joints(SLOW_PAN * 2, speed=0.05)

    return _pair_rig("hf_so101_bimanual_leader", SO101BimanualLeaderAdapter, monkeypatch, tmp_path, slow_move)


def lekiwi_turns_a_motor_off(channel: str, what: str, args: tuple, kwargs: dict) -> bool:
    return what == "disable_torque" or (what == "disconnect" and kwargs.get("disable_torque", True))


def _lekiwi(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Rig:
    recorder = Recorder(fake_lerobot.moves)
    kiwi = fake_lerobot.new_kiwi(recorder)
    fake_lerobot.install(monkeypatch, fake_lerobot.new_arm(recorder), kiwi=kiwi)
    folder = _calibration_folder(monkeypatch, tmp_path) / "robots" / "lekiwi"
    folder.mkdir(parents=True)
    (folder / "conformance.json").write_text(json.dumps(fake_lerobot.kiwi_calibration()), encoding="utf-8")
    settings = {"port": "/dev/fake-lekiwi", "robot_id": "conformance", "on_exit": "hold"}

    def break_connect() -> None:
        kiwi.connect_fails = True

    return Rig(slug="lerobot_lekiwi", settings=settings, recorder=recorder, build=lambda: LeKiwiAdapter(**settings),
               close=lambda: None, target=list(TARGET),
               slow_move=lambda adapter: adapter.move_joints(SLOW_PAN, speed=0.05), break_connect=break_connect,
               bad_settings=[{"port": ""}, {"port": None}, {"on_exit": "drop"}, {"max_relative_target": 0}],
               limp=lekiwi_turns_a_motor_off,
               grip=_grip(recorder, lambda mark: _held_at(recorder, mark, "sync_write Goal_Position", None,
                                                          "arm_gripper", kiwi.present["arm_gripper"])))


XLEROBOT_LEFT_PORT, XLEROBOT_RIGHT_PORT = "/dev/fake-xlerobot-left", "/dev/fake-xlerobot-right"


def _xlerobot(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Rig:
    recorder = Recorder(fake_lerobot.moves)
    buses = fake_lerobot.new_xlerobot(recorder)
    fake_lerobot.install(monkeypatch, fake_lerobot.new_arm(recorder),
                         buses={XLEROBOT_LEFT_PORT: buses["left"], XLEROBOT_RIGHT_PORT: buses["right"]})
    folder = _calibration_folder(monkeypatch, tmp_path) / "robots" / "xlerobot"
    folder.mkdir(parents=True)
    (folder / "conformance.json").write_text(json.dumps(fake_lerobot.xlerobot_calibration()), encoding="utf-8")
    settings = {"left_port": XLEROBOT_LEFT_PORT, "right_port": XLEROBOT_RIGHT_PORT, "robot_id": "conformance",
                "on_exit": "hold"}

    def break_connect() -> None:
        buses["left"].connect_fails = True    # the right board connects first, then is let go holding

    def xlerobot_held(mark: int) -> bool:
        return all(_held_at(recorder, mark, "sync_write Goal_Position", f"lerobot:{side}", f"{side}_arm_gripper",
                            buses[side].present[f"{side}_arm_gripper"]) for side in ("left", "right"))

    # An arm lets go only at rest, so on_exit "release" is refused.
    return Rig(slug="xlerobot_omni", settings=settings, recorder=recorder, build=lambda: XLeRobotAdapter(**settings),
               close=lambda: None, target=list(TARGET) * 2,
               slow_move=lambda adapter: adapter.move_joints(SLOW_PAN * 2, speed=0.05), break_connect=break_connect,
               bad_settings=[{"left_port": ""}, {"right_port": None}, {"right_port": XLEROBOT_LEFT_PORT},
                             {"on_exit": "drop"}, {"on_exit": "release"}, {"max_relative_target": 0}],
               limp=lekiwi_turns_a_motor_off, grip=_grip(recorder, xlerobot_held))


RIGS = {
    "hf_so101_follower": _follower("hf_so101_follower", SO101FollowerAdapter),
    "hf_so101_leader": _leader("hf_so101_leader", SO101LeaderAdapter),
    "hf_so100_follower": _follower("hf_so100_follower", SO100FollowerAdapter),
    "hf_so100_leader": _leader("hf_so100_leader", SO100LeaderAdapter),
    "hf_so101_bimanual": _pair_follower,
    "hf_so101_bimanual_leader": _pair_leader,
    "lerobot_lekiwi": _lekiwi,
    "xlerobot_omni": _xlerobot,
}

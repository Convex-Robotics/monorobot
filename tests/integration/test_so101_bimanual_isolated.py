"""The two-arm SO-101 set in its own driver process, on the stand-in for LeRobot 0.6.1. Each arm has its own fake
bus, and everything sent to either is written to a file the test reads."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import pytest

from monorobot.hal.adapters.hf_so101 import SO101BimanualAdapter
from monorobot.hal.adapters.hf_so101.follower import JOINT_LIMITS_RAD
from monorobot.hal.registry import RegistrationError, load_adapter, register_adapter
from monorobot.hal.safety import SafetyViolation
from tests.robots import fake_lerobot

pytestmark = pytest.mark.timeout(60)

STOP = "emergency_stop begins"
LEFT, RIGHT = "/dev/fake-so-left", "/dev/fake-so-right"


class _FileRecorder:
    def __init__(self, path: str, side: str) -> None:
        self._path = path
        self._side = side

    def add(self, channel: str, what: str, args: tuple = (), kwargs: dict | None = None) -> None:
        with open(self._path, "a", encoding="utf-8") as out:
            out.write(json.dumps([self._side, what, list(args), dict(kwargs or {})], default=str) + "\n")


class RecordedSO101Pair(SO101BimanualAdapter):
    def __init__(self, *, calls_path: str, calibration_dir: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._fake_arms = {LEFT: fake_lerobot.new_arm(_FileRecorder(calls_path, "left")),     # type: ignore[arg-type]
                           RIGHT: fake_lerobot.new_arm(_FileRecorder(calls_path, "right"))}   # type: ignore[arg-type]
        for side, arm in self._arms.items():
            path = Path(calibration_dir) / "robots" / "so_follower" / f"{arm._robot_id}.json"
            arm._cache_calibration_path = lambda path=path: path      # type: ignore[method-assign]

    def _do_connect(self) -> bool:
        sys.modules.update(fake_lerobot.modules(self._fake_arms[LEFT], kinematics=False, by_port=self._fake_arms))
        return super()._do_connect()

    def emergency_stop(self) -> None:
        self._fake_arms[LEFT].recorder.add(fake_lerobot.CHANNEL, STOP)
        super().emergency_stop()


try:
    register_adapter("recorded_so101_pair", RecordedSO101Pair, cmd_port=6851, tel_port=6852)
except RegistrationError:
    pass  # this module was imported twice in one interpreter


def _calls(path: Path) -> list[tuple[str, str, list, dict]]:
    return [tuple(json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines()]  # type: ignore[misc]


@pytest.fixture
def pair(tmp_path: Path, switch_env):
    # The SO-101 adapter classes load only with the interlock off; their stand-in for LeRobot opens nothing.
    switch_env(MONOROBOT_SIM_ONLY=None)
    calls = tmp_path / "lerobot.jsonl"
    calibration = tmp_path / "arm.json"
    calibration.write_text("{}", encoding="utf-8")
    proxy = load_adapter(
        "recorded_so101_pair", isolate=True, left_port=LEFT, right_port=RIGHT,
        left_calibration_path=str(calibration), right_calibration_path=str(calibration),
        calls_path=str(calls), calibration_dir=str(tmp_path / "calibration"),
    )
    try:
        yield proxy, calls
    finally:
        proxy.close()


def test_move_both_arms_stop_close_and_the_freezes_are_the_last_motion(pair) -> None:
    proxy, path = pair
    left, right = [0.02, -0.02, 0.03, 0.01, -0.01], [-0.03, 0.02, -0.01, 0.02, 0.01]
    assert proxy.move_joints(left + right) is True
    assert proxy.get_joint_positions() == pytest.approx(left + right, abs=1e-9)
    assert proxy.gripper_get_widths() == [0.5, 0.5]
    proxy.emergency_stop()
    proxy.close()                                    # on_exit="rest", but the last command was a stop: both hold

    calls = _calls(path)
    first = {side: next(args[0] for s, what, args, _ in calls if s == side and what == "send_action")
             for side in ("left", "right")}
    assert first["right"]["shoulder_pan"] == pytest.approx(math.degrees(right[0]))
    stop_at = max(i for i, (_side, what, _args, _kw) in enumerate(calls) if what == STOP)
    after = calls[stop_at + 1:]
    motion = [(side, what) for side, what, _args, _kw in after if what in fake_lerobot.MOTION]
    assert sorted(motion) == [("left", "send_action"), ("right", "send_action")]
    closes = [(side, kw) for side, what, _args, kw in after if what == "disconnect"]
    assert sorted(closes) == [("left", {"disable_torque": False}), ("right", {"disable_torque": False})]
    assert "disable_torque" not in [what for _side, what, _args, _kw in after]


def test_a_target_past_the_right_arms_limit_is_refused_before_it_reaches_the_driver(pair) -> None:
    proxy, path = pair
    beyond = [0.0] * 5 + [0.0, 0.0, JOINT_LIMITS_RAD[2][1] + math.radians(1.0), 0.0, 0.0]
    with pytest.raises(SafetyViolation, match="Joint 7"):
        proxy.move_joints(beyond)
    assert not [what for _side, what, _args, _kw in _calls(path) if what in fake_lerobot.MOTION]


def test_an_app_gets_each_arm_as_its_side_and_joints_and_the_sets_own_pose_says_so(pair) -> None:
    proxy, path = pair
    left, right = [0.02, -0.02, 0.03, 0.01, -0.01], [-0.03, 0.02, -0.01, 0.02, 0.01]
    assert proxy.move_joints(left + right) is True
    assert proxy.get_left_arm() == {"side": "left", "joint_positions": pytest.approx(left, abs=1e-9)}
    assert proxy.get_right_arm() == {"side": "right", "joint_positions": pytest.approx(right, abs=1e-9)}
    sent = len(_calls(path))
    with pytest.raises(ValueError, match=r"in the driver's own process only \(with isolate: true, the default"):
        proxy.move_to_pose((0.2, 0.0, 0.1))
    assert not [what for _side, what, _args, _kw in _calls(path)[sent:] if what in fake_lerobot.MOTION]

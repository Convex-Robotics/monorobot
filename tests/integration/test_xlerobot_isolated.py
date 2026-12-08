"""XLeRobot in its own driver process, on the stand-in for LeRobot 0.6.1's two Feetech buses, which logs
everything sent to either bus to a file."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from monorobot.hal.adapters.hf_so101 import XLeRobotAdapter
from monorobot.hal.adapters.hf_so101.xlerobot import HEAD
from monorobot.hal.registry import RegistrationError, load_adapter, register_adapter
from monorobot.hal.safety import SafetyViolation
from tests.robots import fake_lerobot

pytestmark = pytest.mark.timeout(60)

LEFT_PORT, RIGHT_PORT = "/dev/fake-xlerobot-left", "/dev/fake-xlerobot-right"


class _FileRecorder:
    def __init__(self, path: str) -> None:
        self._path = path

    def add(self, channel: str, what: str, args: tuple = (), kwargs: dict | None = None) -> None:
        with open(self._path, "a", encoding="utf-8") as out:
            out.write(json.dumps([channel, what, list(args), dict(kwargs or {})], default=str) + "\n")


class RecordedXLeRobot(XLeRobotAdapter):
    def __init__(self, *, calls_path: str, calibration_root: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._fakes = fake_lerobot.new_xlerobot(_FileRecorder(calls_path))   # type: ignore[arg-type]
        self._calibration_root = calibration_root

    def _do_connect(self) -> bool:
        # Runs in the driver process, so the test process keeps its environment.
        os.environ["HF_LEROBOT_CALIBRATION"] = self._calibration_root
        buses = {LEFT_PORT: self._fakes["left"], RIGHT_PORT: self._fakes["right"]}
        sys.modules.update(fake_lerobot.modules(fake_lerobot.new_arm(), kinematics=False, buses=buses))
        return super()._do_connect()

    def get_wheel_speeds(self) -> list[int]:
        return [self._fakes["right"].speed[wheel] for wheel in fake_lerobot.KIWI_WHEELS]


try:
    register_adapter("recorded_xlerobot", RecordedXLeRobot, cmd_port=6855, tel_port=6856)
except RegistrationError:
    pass  # this module was imported twice in one interpreter


def _calls(path: Path) -> list[tuple[str, str, list, dict]]:
    return [tuple(json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines()]  # type: ignore[misc]


@pytest.fixture
def xlerobot(tmp_path: Path, switch_env):
    switch_env(MONOROBOT_SIM_ONLY=None)
    calls = tmp_path / "buses.jsonl"
    root = tmp_path / "calibration"
    (root / "robots" / "xlerobot").mkdir(parents=True)
    (root / "robots" / "xlerobot" / "my_xlerobot.json").write_text(json.dumps(fake_lerobot.xlerobot_calibration()),
                                                          encoding="utf-8")
    proxy = load_adapter("recorded_xlerobot", isolate=True, left_port=LEFT_PORT, right_port=RIGHT_PORT,
                         robot_id="my_xlerobot", calls_path=str(calls), calibration_root=str(root))
    try:
        yield proxy, calls
    finally:
        proxy.close()


def _until_stopped(proxy: Any, timeout: float) -> float:
    began = time.monotonic()
    while proxy.get_wheel_speeds() != [0, 0, 0]:
        assert time.monotonic() - began < timeout, f"the wheels still turn {timeout} s on"
        time.sleep(0.02)
    return time.monotonic() - began


def _names(args: list, what: str) -> set[str]:
    if what.startswith("sync_write"):
        return set(args[0])
    if what.startswith("write ") or what in ("enable_torque", "disable_torque", "write_calibration"):
        return set(args[0]) if isinstance(args[0], list) else {args[0]}
    return set()


def test_the_tick_stops_the_wheels_in_the_driver_process(xlerobot) -> None:
    proxy, _ = xlerobot
    proxy.move_base(0.05, 0.0, 0.0)
    assert proxy.get_wheel_speeds() != [0, 0, 0]
    assert 0.3 <= _until_stopped(proxy, 2.0) <= 1.0


def test_a_stop_from_the_app_ends_a_drive_and_turns_no_servo_off(xlerobot) -> None:
    proxy, path = xlerobot
    out: dict[str, Any] = {}
    thread = threading.Thread(target=lambda: out.setdefault("result", proxy.navigate_to(1.0, 0.0)), daemon=True)
    thread.start()
    time.sleep(0.5)
    assert thread.is_alive(), "a drive of 1 m ended on its own"
    proxy.emergency_stop()
    thread.join(5.0)
    assert not thread.is_alive() and out == {"result": False}
    assert proxy.get_wheel_speeds() == [0, 0, 0]
    # on_exit="rest", but the last command was a stop, so both arms hold.
    proxy.close()
    calls = _calls(path)
    assert "disable_torque" not in [what for _channel, what, _args, _kw in calls]
    assert [kw for _channel, what, _args, kw in calls if what == "disconnect"] == [{"disable_torque": False}] * 2


def test_a_stop_ends_a_move_of_both_arms_and_the_head_is_never_written(xlerobot) -> None:
    proxy, path = xlerobot
    connected = len(_calls(path))
    out: dict[str, Any] = {}
    thread = threading.Thread(target=lambda: out.setdefault("result", proxy.move_joints([0.3, 0, 0, 0, 0] * 2, 0.05)),
                              daemon=True)
    thread.start()
    time.sleep(0.5)
    proxy.emergency_stop()
    thread.join(5.0)
    assert out == {"result": False}
    proxy.close()
    after = _calls(path)[connected:]
    assert not [call for call in after if _names(call[2], call[1]) & set(HEAD)]
    assert "disable_torque" not in [what for _channel, what, _args, _kw in after]


def test_a_base_speed_past_the_cap_never_reaches_the_driver(xlerobot) -> None:
    proxy, path = xlerobot
    before = len(_calls(path))
    for args in ((0.11, 0.0, 0.0), (0.0, 0.0, 0.6)):
        with pytest.raises(SafetyViolation):
            proxy.move_base(*args)
    assert _calls(path)[before:] == []
    assert proxy.get_wheel_speeds() == [0, 0, 0]


def test_an_app_gets_each_arm_as_its_side_and_joints_and_the_robots_own_pose_says_so(xlerobot) -> None:
    proxy, path = xlerobot
    for side, view in (("left", proxy.get_left_arm()), ("right", proxy.get_right_arm())):
        assert set(view) == {"side", "joint_positions"}
        assert view["side"] == side and len(view["joint_positions"]) == 5
    before = len(_calls(path))
    with pytest.raises(ValueError, match=r"in the driver's own process only \(with isolate: true, the default"):
        proxy.move_to_pose((0.1, 0.0, 0.1))
    assert not [call for call in _calls(path)[before:] if call[1] in fake_lerobot.MOTION]

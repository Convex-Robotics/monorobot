"""LeKiwi in its own driver process, on a stand-in for LeRobot 0.6.1's Feetech bus that logs everything sent to it."""


from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from monorobot.hal.adapters.hf_so101 import LeKiwiAdapter
from monorobot.hal.registry import RegistrationError, load_adapter, register_adapter
from monorobot.hal.safety import SafetyViolation
from tests.robots import fake_lerobot

pytestmark = pytest.mark.timeout(60)


class _FileRecorder:
    def __init__(self, path: str) -> None:
        self._path = path

    def add(self, channel: str, what: str, args: tuple = (), kwargs: dict | None = None) -> None:
        with open(self._path, "a", encoding="utf-8") as out:
            out.write(json.dumps([what, list(args), dict(kwargs or {})], default=str) + "\n")


class RecordedLeKiwi(LeKiwiAdapter):
    def __init__(self, *, calls_path: str, calibration_file: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._kiwi = fake_lerobot.new_kiwi(_FileRecorder(calls_path))   # type: ignore[arg-type]
        self._arm._cache_calibration_path = lambda: Path(calibration_file)   # type: ignore[method-assign]

    def _do_connect(self) -> bool:
        sys.modules.update(fake_lerobot.modules(fake_lerobot.new_arm(), kinematics=False, kiwi=self._kiwi))
        return super()._do_connect()

    def get_wheel_speeds(self) -> list[int]:
        return [self._kiwi.speed[wheel] for wheel in fake_lerobot.KIWI_WHEELS]


try:
    register_adapter("recorded_lekiwi", RecordedLeKiwi, cmd_port=6853, tel_port=6854)
except RegistrationError:
    pass  # this module was imported twice in one interpreter


def _calls(path: Path) -> list[tuple[str, list, dict]]:
    return [tuple(json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines()]  # type: ignore[misc]


@pytest.fixture
def lekiwi(tmp_path: Path, switch_env):
    switch_env(MONOROBOT_SIM_ONLY=None)
    calls = tmp_path / "bus.jsonl"
    calibration = tmp_path / "lekiwi.json"
    calibration.write_text(json.dumps(fake_lerobot.kiwi_calibration()), encoding="utf-8")
    proxy = load_adapter("recorded_lekiwi", isolate=True, port="/dev/fake-lekiwi", calls_path=str(calls),
                         calibration_file=str(calibration))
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


def test_the_tick_stops_the_wheels_in_the_driver_process(lekiwi) -> None:
    proxy, _ = lekiwi
    proxy.move_base(0.1, 0.0, 0.0)
    assert proxy.get_wheel_speeds() != [0, 0, 0]
    assert 0.3 <= _until_stopped(proxy, 2.0) <= 1.0


def test_a_stop_from_the_app_ends_a_drive_and_turns_no_motor_off(lekiwi) -> None:
    proxy, path = lekiwi
    out: dict[str, Any] = {}
    thread = threading.Thread(target=lambda: out.setdefault("result", proxy.navigate_to(2.0, 0.0)), daemon=True)
    thread.start()
    time.sleep(0.5)
    assert thread.is_alive(), "a drive of 2 m ended on its own"
    proxy.emergency_stop()
    thread.join(5.0)
    assert not thread.is_alive() and out == {"result": False}
    assert proxy.get_wheel_speeds() == [0, 0, 0]
    proxy.close()                                    # on_exit="rest", but the last command was a stop: it holds
    calls = _calls(path)
    assert "disable_torque" not in [what for what, _args, _kw in calls]
    assert [kw for what, _args, kw in calls if what == "disconnect"] == [{"disable_torque": False}]


def test_a_base_speed_past_the_cap_never_reaches_the_driver(lekiwi) -> None:
    proxy, path = lekiwi
    before = len(_calls(path))                       # the connect's set-up: each arm goal where the arm is
    with pytest.raises(SafetyViolation):
        proxy.move_base(0.3, 0.0, 0.0)
    assert _calls(path)[before:] == []
    assert proxy.get_wheel_speeds() == [0, 0, 0]

"""The SO-101 follower's end on lerobot 0.7.1's disconnect: every motor is told to let go, and the port closes even
when one keeps its torque, so the next run opens it at once. lerobot is the stand-in in ``tests/robots``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from monorobot.hal.adapters.hf_so101 import SO101FollowerAdapter
from tests.robots import fake_lerobot

pytestmark = pytest.mark.unit


@pytest.fixture
def make(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    arm = fake_lerobot.new_arm()
    arm.torque = dict.fromkeys(fake_lerobot.MOTORS, True)
    fake_lerobot.install(monkeypatch, arm)
    for name in ("HF_LEROBOT_HOME", "HF_HOME", "XDG_CACHE_HOME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HF_LEROBOT_CALIBRATION", str(tmp_path / "calibration"))
    calibration = tmp_path / "arm-calibration.json"
    calibration.write_text("{}", encoding="utf-8")

    def made(**settings: Any) -> tuple[SO101FollowerAdapter, fake_lerobot.FakeArm]:
        adapter = SO101FollowerAdapter(**{"port": "/dev/fake-so-arm", "robot_id": "arm-1",
                                          "calibration_path": str(calibration), "connect_mode": "attach",
                                          **settings})
        assert adapter.connect() is True
        return adapter, arm

    return made


def test_a_release_with_one_servo_that_keeps_its_torque_lets_the_others_go_and_closes_the_port(make) -> None:
    adapter, arm = make(on_exit="release")
    arm.torque_off_refused = {"wrist_roll"}
    adapter.disconnect()
    assert arm.open is False
    assert arm.torque["wrist_roll"] is True
    assert not any(arm.torque[m] for m in fake_lerobot.MOTORS if m != "wrist_roll")
    assert adapter.exit_effect != "release"          # not every motor let go: it is not said to be released
    arm.torque_off_refused = set()
    again, _ = make(on_exit="release")
    again.disconnect()
    assert arm.open is False and not any(arm.torque.values())
    assert again.exit_effect == "release"


def test_a_second_disconnect_on_a_closed_bus_does_nothing(make) -> None:
    adapter, arm = make(on_exit="hold")
    adapter.disconnect()
    adapter.disconnect()
    assert arm.open is False and all(arm.torque.values())

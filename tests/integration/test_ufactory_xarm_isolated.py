"""An xArm 6 in its own driver process, on the xarm-python-sdk stand-in put on its PYTHONPATH as a package named
``xarm``: connect, a move, a stop, the close. The stop is the last thing the arm is sent that could move it.

The stand-in in the driver process writes each call to a file, so the test reads what the arm would have been
sent. A target past the xArm 6's limits is refused before it leaves this process.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from pathlib import Path

import pytest

from monorobot.hal.adapters.ufactory_xarm.adapter import XArm6Adapter
from monorobot.hal.registry import load_adapter
from monorobot.hal.rpc_protocol import LATCHED_ERROR
from monorobot.hal.safety import SafetyViolation
from tests.robots import fake_xarm
from tests.robots.fake_sdk import fake_package_dir, put_on_child_path

pytestmark = pytest.mark.timeout(60)

REPO = Path(__file__).resolve().parents[2]
TARGET = [0.2, -0.1, -0.2, 0.3, 0.2, -0.3]


@pytest.fixture
def xarm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, switch_env) -> Iterator[tuple[object, Path]]:
    # A real robot type loads only with the sim-only switch off; its SDK here is the stand-in.
    switch_env(MONOROBOT_SIM_ONLY=None)
    put_on_child_path(monkeypatch, fake_package_dir(tmp_path, fake_xarm.package_files(REPO)))
    log = tmp_path / "xarm.jsonl"
    monkeypatch.setenv("FAKE_XARM", json.dumps({"slug": "ufactory_xarm6", "log": str(log)}))
    proxy = load_adapter("ufactory_xarm6", isolate=True, host="127.0.0.1")
    try:
        yield proxy, log
    finally:
        proxy.close()


def _is_stop(call: tuple) -> bool:
    return call[0] == "set_state" and call[2] == {"state": 4}


def test_a_move_then_a_stop_then_the_close_and_the_stop_is_the_last_motion(xarm) -> None:
    proxy, log = xarm
    assert proxy.is_connected() is True
    assert proxy.move_joints(TARGET, 1.0) is True
    assert proxy.get_joint_positions() == pytest.approx(TARGET, abs=1e-9)
    proxy.emergency_stop()
    proxy.close()

    calls = fake_xarm.read_log(log)
    assert calls[0][0] == "XArmAPI" and calls[0][2]["is_radian"] is True
    sent = [kwargs for what, _, kwargs, _ in calls if what == "set_servo_angle"]
    assert len(sent) == 1 and sent[0]["angle"] == pytest.approx(TARGET) and sent[0]["wait"] is False
    first_stop = next(i for i, call in enumerate(calls) if _is_stop(call))
    assert [call[0] for call in calls[first_stop:] if call[3]] == []
    assert [args for what, args, _, _ in calls if what == "set_mode"] == [[0]]      # never servo mode


def test_a_target_past_a_limit_is_refused_before_it_reaches_the_driver(xarm) -> None:
    proxy, log = xarm
    beyond = list(TARGET)
    beyond[2] = XArm6Adapter.CAPABILITIES["joint_limits_hi"][2] + math.radians(1.0)
    with pytest.raises(SafetyViolation, match="Joint 2"):
        proxy.move_joints(beyond)
    assert "set_servo_angle" not in [call[0] for call in fake_xarm.read_log(log)]


def test_a_stop_from_the_window_latches_the_driver(xarm) -> None:
    proxy, log = xarm
    proxy.stop_and_latch()
    with pytest.raises(RuntimeError, match=LATCHED_ERROR):
        proxy.move_joints(TARGET, 0.5)
    proxy.close()
    calls = fake_xarm.read_log(log)
    first_stop = next(i for i, call in enumerate(calls) if _is_stop(call))
    assert [call[0] for call in calls[first_stop:] if call[3]] == []
    assert "set_servo_angle" not in [call[0] for call in calls]

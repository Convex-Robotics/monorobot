"""No log line at INFO or above while an SO-101 adapter holds its bus lock.

A log write can block: an isolated driver's stderr is a pipe its app reads, and an app that stops reading fills it.
A driver blocked in a log write while it holds the bus lock would keep a stop off the bus.
"""

from __future__ import annotations

import logging
import threading

import pytest

from monorobot.hal.adapters.hf_so101 import follower as follower_module
from monorobot.hal.adapters.hf_so101.follower import ARM_MOTOR_NAMES, GRIPPER_MOTOR_NAME, SO101FollowerAdapter
from monorobot.hal.adapters.hf_so101.leader import SO101LeaderAdapter
from monorobot.hal.base import TorqueMode

from .test_so101_follower_adapter import (  # noqa: F401 — fixtures
    _fake_observation,
    fake_lerobot,
    instant_moves,
    no_hf_cache_variables,
)
from .test_so101_leader_adapter import _fake_action, _follow_goals, fake_leader  # noqa: F401 — fixture
from .test_so101_move_to_pose import _SaggingServos

MOTORS = (*ARM_MOTOR_NAMES, GRIPPER_MOTOR_NAME)


class LockWatch(logging.Handler):
    """Records ``(message, held)`` for each record at INFO or above: was the adapter's bus lock held then?"""

    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self.locks: list[threading.RLock] = []
        self.records: list[tuple[str, bool]] = []

    def emit(self, record: logging.LogRecord) -> None:
        held = any(lock._is_owned() for lock in self.locks)
        self.records.append((record.getMessage(), held))

    def under_lock(self) -> list[str]:
        return [message for message, held in self.records if held]


@pytest.fixture
def watch():
    handler = LockWatch()
    root = logging.getLogger()
    level = root.level
    root.addHandler(handler)
    root.setLevel(logging.DEBUG)
    yield handler
    root.removeHandler(handler)
    root.setLevel(level)


def test_the_follower_logs_nothing_while_it_holds_the_bus(fake_lerobot, instant_moves, watch) -> None:  # noqa: F811
    _, device = fake_lerobot
    servos = _SaggingServos([], droop_deg=(0.0,) * 5)
    device.get_observation.side_effect = servos.read
    device.registers["present"] = servos.present
    device.send_action.side_effect = servos.write
    # Connect writes the file's calibration (a warning) and can't lock the fake port (a warning).
    device.is_calibrated = False
    device.calibration = {"shoulder_pan": object()}

    arm = SO101FollowerAdapter(port="/dev/null")
    watch.locks.append(arm._bus_lock)
    assert arm.connect() is True
    arm.get_telemetry()
    arm.move_joints([0.0, -0.5, 0.4, 0.3, 0.0])
    arm.send_teleop_action([0.0, -0.5, 0.4, 0.3, 0.0], 0.5)
    arm.send_teleop_action([2.0, -0.5, 0.4, 0.3, 0.0], 0.5)   # a jump 115 degrees away: cut to 10, and a warning
    arm.gripper_close()
    arm.emergency_stop()                                  # a warning
    arm.move_joints([0.0, -0.4, 0.4, 0.3, 0.0])
    arm.disconnect()                                      # the fold to rest, then "at rest" (INFO)

    # A stop that fails, and a disconnect that raises.
    again = SO101FollowerAdapter(port="/dev/null", calibrate_on_connect=False, on_exit="hold")
    watch.locks.append(again._bus_lock)
    assert again.connect() is True
    device.send_action.side_effect = RuntimeError("no status packet")
    again.emergency_stop()
    device.disconnect.side_effect = RuntimeError("port gone")
    again.disconnect()

    messages = [message for message, _ in watch.records]
    for expected in ("could not lock", "writing the file's calibration", "cut to 10 degrees", "emergency stop: frozen",
                     "at rest", "emergency_stop failed", "disconnect raised"):
        assert any(expected in message for message in messages), expected
    assert watch.under_lock() == []


def test_a_follower_that_finds_the_arm_holding_logs_it_after_the_bus(fake_lerobot, watch) -> None:  # noqa: F811
    _, device = fake_lerobot
    device.registers["Torque_Enable"] = 1
    device.get_observation.return_value = _fake_observation([0.0] * 5, gripper=50.0)
    arm = SO101FollowerAdapter(port="/dev/null", calibrate_on_connect=False, on_exit="hold")
    watch.locks.append(arm._bus_lock)
    assert arm.connect() is True
    arm.disconnect()
    assert any("found the arm holding" in message for message, _ in watch.records)
    assert watch.under_lock() == []


@pytest.mark.parametrize("failure", ["busy", "configure"])
def test_a_failed_connect_logs_after_the_bus(fake_lerobot, monkeypatch, watch, failure) -> None:  # noqa: F811
    _, device = fake_lerobot
    if failure == "busy":
        def busy(bus, port, label, warn):
            raise follower_module.SO101PortBusy(follower_module._port_busy_message(port))
        monkeypatch.setattr(follower_module, "_lock_port", busy)
    else:
        device.configure.side_effect = RuntimeError("no status packet from motor 3")
    arm = SO101FollowerAdapter(port="/dev/null", calibrate_on_connect=False)
    watch.locks.append(arm._bus_lock)
    assert arm.connect() is False
    assert watch.records
    assert watch.under_lock() == []


def test_the_leader_logs_nothing_while_it_holds_the_bus(fake_leader, instant_moves, watch) -> None:  # noqa: F811
    _, device = fake_leader
    _follow_goals(device, _fake_action([0.0, -30.0, 20.0, 10.0, 0.0], gripper=60.0))
    device.is_calibrated = False
    device.calibration = {"shoulder_pan": object()}

    arm = SO101LeaderAdapter(port="/dev/null", initial_torque_mode=TorqueMode.HOLD)
    watch.locks.append(arm._bus_lock)
    assert arm.connect() is True
    arm.get_telemetry()
    arm.move_joints([0.0, -0.5, 0.4, 0.3, 0.0])
    arm.set_torque_mode(TorqueMode.TRACK)
    arm.emergency_stop()
    device.disable_torque.side_effect = RuntimeError("no status packet")
    arm.set_torque_mode(TorqueMode.HOLD)
    arm.emergency_stop()                                  # fails: an error
    device.disable_torque.side_effect = None
    device.disconnect.side_effect = RuntimeError("port gone")
    arm.disconnect()

    messages = [message for message, _ in watch.records]
    for expected in ("could not lock", "writing the file's calibration", "emergency stop: torque disabled",
                     "emergency_stop failed", "disconnect raised"):
        assert any(expected in message for message in messages), expected
    assert watch.under_lock() == []

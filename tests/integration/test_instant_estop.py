"""Integration tests: with ``isolate=True``, ``emergency_stop()`` cuts in ahead of a long call.

The driver process runs calls one at a time; ``SlowArm`` adds a long blocking call to the FakeArm example.
"""

from __future__ import annotations

import sys
import threading
import time
from collections.abc import Callable
from typing import Any

import pytest

from examples.custom_robot.fake_arm import FakeArm
from monorobot.hal.protocol import TelemetryFrame
from monorobot.hal.proxy import ProxyClosed
from monorobot.hal.registry import RegistrationError, load_adapter, register_adapter

pytestmark = pytest.mark.timeout(30)

class SlowArm(FakeArm):
    def __init__(self, *, name: str = "slow_arm_1") -> None:
        super().__init__(name=name)
        self._stop_count = 0
        self._holding = False
        self._speed = 0.0

    def emergency_stop(self) -> None:
        self._stop_count += 1
        self._speed = 0.0

    def drive(self, speed: float) -> bool:
        self._speed = speed
        return True

    def get_speed(self) -> float:
        return self._speed

    def exit_with(self, code: int) -> None:
        sys.exit(code)

    def hold_for(self, seconds: float) -> bool:
        stop_count = self._stop_count
        deadline = time.monotonic() + seconds
        self._holding = True
        try:
            while time.monotonic() < deadline:
                if self._stop_count != stop_count:
                    return False
                time.sleep(0.01)
            return True
        finally:
            self._holding = False

    def get_telemetry(self) -> TelemetryFrame:
        """``is_moving`` is True during ``hold_for()``, so a test sees the call has started."""
        return super().get_telemetry().model_copy(update={"is_moving": self._holding})

try:
    register_adapter("slow_fake_arm", SlowArm, cmd_port=6011, tel_port=6012)
except RegistrationError:
    pass  # this module was imported twice in one interpreter

@pytest.fixture
def slow_arm():
    arm = load_adapter("slow_fake_arm", isolate=True)
    try:
        yield arm
    finally:
        arm.close()

def _wait_for(condition: Callable[[], bool], timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return condition()

def _start_hold(arm: Any, seconds: float) -> tuple[threading.Thread, dict[str, Any]]:
    outcome: dict[str, Any] = {}

    def hold() -> None:
        started = time.monotonic()
        try:
            outcome["result"] = arm.hold_for(seconds)
        except Exception as exc:  # noqa: BLE001
            outcome["error"] = exc
        outcome["elapsed_s"] = time.monotonic() - started

    holder = threading.Thread(target=hold, daemon=True)
    holder.start()
    assert _wait_for(lambda: (arm.get_latest_telemetry() or {}).get("is_moving") is True), (
        "hold_for() never started in the driver"
    )
    return holder, outcome

def test_emergency_stop_cuts_in_during_a_long_call(slow_arm):
    holder, outcome = _start_hold(slow_arm, 3.0)

    started = time.monotonic()
    slow_arm.emergency_stop()
    stop_s = time.monotonic() - started

    holder.join(timeout=5.0)
    assert stop_s < 0.5, f"emergency_stop() took {stop_s:.2f}s, behind the 3 s call"
    assert outcome["result"] is False
    assert outcome["elapsed_s"] < 1.5

def test_other_calls_still_wait_for_the_call_in_progress(slow_arm):
    holder, outcome = _start_hold(slow_arm, 1.0)

    started = time.monotonic()
    slow_arm.get_joint_positions()
    waited_s = time.monotonic() - started

    holder.join(timeout=5.0)
    assert outcome["result"] is True
    assert waited_s > 0.5, "a normal call overtook the call in progress"

def test_calls_waiting_behind_the_call_in_progress_do_not_run_after_a_stop(slow_arm):
    """A move sent before the stop never drives the robot after it; a read still gets its answer."""
    holder, outcome = _start_hold(slow_arm, 3.0)
    queued: dict[str, Any] = {}

    def call(name: str, fn: Callable[[], Any]) -> None:
        try:
            queued[name] = fn()
        except Exception as exc:  # noqa: BLE001
            queued[name] = exc

    callers = [
        threading.Thread(target=call, args=("drive", lambda: slow_arm.drive(0.2)), daemon=True),
        threading.Thread(target=call, args=("read", slow_arm.get_joint_positions), daemon=True),
    ]
    for caller in callers:
        caller.start()
    time.sleep(0.3)  # both requests reach the driver and wait behind hold_for()
    slow_arm.emergency_stop()
    for caller in callers:
        caller.join(timeout=5.0)
    holder.join(timeout=5.0)

    assert outcome["result"] is False
    assert isinstance(queued["drive"], RuntimeError)
    assert "emergency_stop() was called while this call waited its turn" in str(queued["drive"])
    assert isinstance(queued["read"], list)
    assert slow_arm.get_speed() == 0.0
    assert slow_arm.drive(0.1) is True
    assert slow_arm.get_speed() == 0.1

def test_sys_exit_in_a_driver_call_keeps_its_exit_code(slow_arm):
    def call() -> None:
        try:
            slow_arm.exit_with(3)
        except Exception:  # noqa: BLE001
            pass  # the process exits without answering

    threading.Thread(target=call, daemon=True).start()
    assert _wait_for(lambda: slow_arm._supervisor.poll() is not None)
    assert slow_arm._supervisor.poll() == 3

def test_close_during_a_long_call_still_stops_the_driver(slow_arm):
    holder, outcome = _start_hold(slow_arm, 2.0)

    started = time.monotonic()
    slow_arm.close()
    close_s = time.monotonic() - started

    holder.join(timeout=5.0)
    assert isinstance(outcome.get("error"), ProxyClosed)
    assert not slow_arm.is_connected_proxy()
    assert slow_arm._supervisor.poll() is not None
    # The disconnect waits behind the call (2 s budget), then SIGTERM; the driver exits once the call returns.
    assert close_s < 6.0

"""The simulated SO-101 follower in its own driver process (``isolate=True``), as for a real arm.

An emergency stop overtakes a long move, and an app killed mid-move leaves the arm stopped and holding.
"""

from __future__ import annotations

import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from monorobot.hal.registry import load_adapter
from tests.sandbox import sandboxed_env

pytestmark = [
    pytest.mark.timeout(90),
    pytest.mark.skipif(sys.platform == "win32", reason="kills the app with POSIX signals"),
]

REPO_ROOT = Path(__file__).resolve().parents[2]


def _wait_for(condition: Callable[[], bool], timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return condition()


def _exited(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout
    return state.strip().startswith("Z") or not state.strip()


@pytest.fixture
def follower(tmp_path):
    arm = load_adapter(
        "sim_so101_follower", isolate=True, robot_id="sim-follower-1", state_dir=str(tmp_path), time_scale=1.0,
    )
    try:
        yield arm
    finally:
        arm.close()


def test_telemetry_carries_extra_within_two_seconds(follower) -> None:
    frames: list[dict] = []
    assert _wait_for(lambda: bool(frames.append(follower.get_latest_telemetry() or {}) or frames[-1].get("extra")),
                     timeout=2.0), "no telemetry frame with extra"
    frame = next(f for f in frames if f.get("extra"))
    assert frame["extra"] == {"supply_v": 12.0, "max_temp_c": 30.0}
    assert frame["robot"] == "sim_so101_follower" and len(frame["joints"]) == 5


def test_an_emergency_stop_answers_at_once_during_a_long_move(follower) -> None:
    work = [0.0, math.radians(-40.0), math.radians(20.0), math.radians(20.0), 0.0]
    follower.move_joints(work)
    assert _wait_for(lambda: all(abs(a - b) < 1e-6 for a, b in zip(follower.get_joint_positions(), work)), 5.0)
    result: dict[str, object] = {}

    def move() -> None:
        result["value"] = follower.move_to_pose((0.25, 0.08, 0.16), speed=0.02)   # several seconds

    def telemetry_joints() -> list[float]:
        return (follower.get_latest_telemetry() or {}).get("joints", [])

    start = telemetry_joints()
    mover = threading.Thread(target=move)
    mover.start()
    # Telemetry, not get_joint_positions: calls run one at a time, so a read waits for the move.
    assert _wait_for(lambda: any(abs(a - b) > 1e-3 for a, b in zip(telemetry_joints(), start)), timeout=10.0), (
        "the move never started"
    )
    sent = time.monotonic()
    follower.emergency_stop()
    took = time.monotonic() - sent
    assert took < 0.5, f"emergency_stop took {took:.3f} s during the move"
    mover.join(timeout=5.0)
    assert result.get("value") is False
    frozen = follower.get_joint_positions()
    time.sleep(0.2)
    assert follower.get_joint_positions() == frozen


def test_killing_the_app_mid_move_stops_and_holds_the_arm(tmp_path, child_home) -> None:
    app = subprocess.Popen(
        [sys.executable, "-c", "from tests.integration.watchdog_helpers import sim_main; sim_main()", str(tmp_path)],
        cwd=REPO_ROOT, stdout=subprocess.PIPE, text=True, process_group=0, env=sandboxed_env(child_home),
    )
    driver = None
    try:
        line = app.stdout.readline()
        assert line.startswith("READY "), f"the app did not start: {line!r}"
        driver = json.loads(line[len("READY "):])["driver"]
        time.sleep(0.5)                       # the arm is on its way: about 2 s for the whole move
        app.send_signal(signal.SIGKILL)
        assert _wait_for(lambda: _exited(driver), timeout=15.0), "the driver is still running"
        state = json.loads((tmp_path / "sim-follower-1.json").read_text())
        assert (state["torque"], state["held"]) == ("on", True)      # stopped and holding, not folded
        assert 0.0 < state["joints_deg"][0] < 100.0
        frozen = state["joints_deg"]
        time.sleep(0.3)
        assert json.loads((tmp_path / "sim-follower-1.json").read_text())["joints_deg"] == frozen
    finally:
        if app.poll() is None:
            app.kill()
        app.wait(timeout=10)
        if driver is not None and not _exited(driver):
            os.kill(driver, signal.SIGKILL)


@pytest.mark.parametrize(("on_exit", "stop_first", "effect"), [
    ("rest", False, "rest"),
    ("rest", True, "hold"),          # its last command was a stop: it holds where it stopped
    ("hold", False, "hold"),
    ("release", False, "release"),
])
def test_closing_says_what_the_arm_was_left_doing(tmp_path, on_exit: str, stop_first: bool, effect: str) -> None:
    """The driver's ``disconnect`` answers the adapter's ``exit_effect``; the proxy keeps it once closed."""
    arm = load_adapter(
        "sim_so101_follower", isolate=True, robot_id="sim-follower-1", state_dir=str(tmp_path), time_scale=20.0,
        on_exit=on_exit,
    )
    try:
        assert arm.exit_effect is None
        if stop_first:
            arm.emergency_stop()
    finally:
        arm.close()
    assert arm.exit_effect == effect
    state = json.loads((tmp_path / "sim-follower-1.json").read_text())
    assert state["torque"] == ("on" if effect == "hold" else "off")


@pytest.mark.parametrize("bad", [float("nan"), float("inf")], ids=["nan", "inf"])
def test_a_non_finite_goal_never_reaches_the_driver_or_the_arm(tmp_path, bad: float) -> None:
    """The proxy refuses it before the call leaves the app; the driver process refuses it too, were it sent."""
    from monorobot.hal.safety import SafetyViolation

    arm = load_adapter(
        "sim_so101_follower", isolate=True, robot_id="sim-follower-1", state_dir=str(tmp_path), time_scale=1.0,
        on_exit="hold",
    )
    try:
        start = arm.get_joint_positions()
        with pytest.raises(SafetyViolation, match="not a finite number"):
            arm.send_teleop_action([bad, 0.0, 0.0, 0.0, 0.0], 0.5)
        with pytest.raises(SafetyViolation, match="not a finite number"):
            arm.move_joints([0.0, bad, 0.0, 0.0, 0.0])
        # Past the proxy, straight to the driver process: its SafetyMonitor refuses it before the adapter.
        with pytest.raises(SafetyViolation, match=r"\[SimSO101FollowerAdapter.send_teleop_action\].*not a finite"):
            arm._call("send_teleop_action", ([0.0, 0.0, bad, 0.0, 0.0], 0.5), {}, 10.0)
        time.sleep(0.2)
        assert arm.get_joint_positions() == start
    finally:
        arm.close()
    text = (tmp_path / "sim-follower-1.json").read_text()
    assert "NaN" not in text and "Infinity" not in text

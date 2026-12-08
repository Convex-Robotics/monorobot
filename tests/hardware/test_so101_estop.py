"""SO-101 follower: ``emergency_stop()`` cuts into a running ``move_to_pose`` with ``isolate: true``.

Needs the follower on ``SO101_PORT``, its calibration file and ``uv sync --extra dev --extra hf_so101_ik``.

    SO101_PORT=/dev/tty.usbmodemXXXX uv run pytest tests/hardware/test_so101_estop.py -v -s

Safety: starts and ends at home, and moves at most 3 cm straight up, slowly.
"""

from __future__ import annotations

import importlib.util
import math
import os
import threading
import time

import numpy as np
import pytest

from monorobot.hal.adapters.hf_so101.follower import _lerobot_calibration_root


def _installed(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except ModuleNotFoundError:  # find_spec imports the parent package first
        return False

SO101_PORT = os.environ.get("SO101_PORT")
_CALIBRATION = _lerobot_calibration_root() / "robots/so_follower/hf_so101_follower.json"

pytestmark = [
    pytest.mark.hardware,
    pytest.mark.skipif(not SO101_PORT, reason="Set SO101_PORT=/dev/tty… to run the SO-101 stop test"),
    pytest.mark.skipif(
        not _installed("lerobot.robots.so_follower"),
        reason="lerobot not installed. Run `uv sync --extra dev --extra hf_so101`.",
    ),
    pytest.mark.skipif(
        not _installed("placo"),
        reason="lerobot[kinematics] not installed. Run `uv sync --extra hf_so101_ik`.",
    ),
    pytest.mark.skipif(not _CALIBRATION.exists(), reason="No SO-101 calibration. Run `lerobot-calibrate` first."),
]

def _print(msg: str) -> None:
    print(f"    ▶ {msg}", flush=True)

@pytest.fixture
def arm():
    from monorobot.hal.registry import load_adapter

    adapter = load_adapter("hf_so101_follower", isolate=True, port=SO101_PORT)
    try:
        adapter.move_to_home()
        time.sleep(1.5)
        yield adapter
    finally:
        try:
            adapter.move_to_home()  # a command after the stop runs normally
            time.sleep(1.5)
        finally:
            adapter.close()

def test_emergency_stop_cuts_into_a_running_move(arm):
    position, _ = arm.get_end_effector_pose()
    target = (position[0], position[1], position[2] + 0.03)
    result: dict[str, object] = {}
    mover = threading.Thread(target=lambda: result.update(ok=arm.move_to_pose(target, speed=0.01)))
    mover.start()
    time.sleep(0.5)

    started = time.perf_counter()
    arm.emergency_stop()
    stop_s = time.perf_counter() - started
    mover.join(timeout=10)

    before = np.array(arm.get_joint_positions())
    time.sleep(0.5)
    after = np.array(arm.get_joint_positions())
    drift_deg = math.degrees(float(np.max(np.abs(after - before))))
    _print(f"emergency_stop() returned in {stop_s * 1000:.0f} ms; move_to_pose returned {result.get('ok')}")
    _print(f"joint drift in the 0.5 s after the stop: {drift_deg:.2f}°")

    assert stop_s < 0.2, f"the stop took {stop_s:.2f}s: it waited for the move instead of cutting in"
    assert not mover.is_alive(), "move_to_pose kept running after the stop"
    assert result.get("ok") is False, "move_to_pose should report the stop by returning False"
    assert drift_deg < 1.0, f"the arm kept moving after the stop ({drift_deg:.2f}°)"

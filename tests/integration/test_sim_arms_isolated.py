"""A kinematic twin in its own driver process (``isolate=True``), as for a real arm: it moves, reads its tip, and a
stop overtakes a long move."""

from __future__ import annotations

import math
import threading
import time

import pytest

from monorobot.hal.registry import load_adapter

pytestmark = pytest.mark.timeout(90)


@pytest.fixture
def twin(tmp_path):
    arm = load_adapter("sim_ufactory_xarm6", isolate=True, robot_id="sim-arm-1", state_dir=str(tmp_path),
                       time_scale=1.0)
    try:
        yield arm
    finally:
        arm.close()


def test_a_twin_moves_and_reads_across_the_process_line(twin) -> None:
    work = [0.0, -0.3, -0.8, 0.0, 1.1, 0.0]
    assert twin.move_joints(work, speed=1.0) is True
    assert twin.get_joint_positions() == pytest.approx(work, abs=1e-6)
    position, quat = twin.get_end_effector_pose()
    assert len(position) == 3 and len(quat) == 4
    assert twin.move_to_pose((float(position[0]), float(position[1]), float(position[2]) + 0.02), speed=0.1) is True
    deadline = time.monotonic() + 2.0
    while not (frame := twin.get_latest_telemetry() or {}).get("joints") and time.monotonic() < deadline:
        time.sleep(0.02)
    assert frame["robot"] == "sim_ufactory_xarm6" and len(frame["joints"]) == 6


def test_a_stop_overtakes_a_long_move(twin) -> None:
    result: dict[str, object] = {}
    thread = threading.Thread(target=lambda: result.setdefault("moved", twin.move_joints(
        [1.5, 0.0, 0.0, 0.0, 0.0, 0.0], speed=0.05)), daemon=True)     # about 7 s
    thread.start()
    time.sleep(0.5)
    started = time.monotonic()
    twin.emergency_stop()
    thread.join(5.0)
    assert not thread.is_alive() and result["moved"] is False
    assert time.monotonic() - started < 2.0
    stopped = twin.get_joint_positions()
    assert 0.0 < stopped[0] < math.radians(80)

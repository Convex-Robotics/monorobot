"""SO-101 follower FK/IK hardware tests.

Needs the follower on ``SO101_PORT``, its calibration file, and ``uv sync --extra dev --extra hf_so101_ik``.

    SO101_PORT=/dev/tty.usbmodemXXXX uv run pytest tests/hardware/test_so101_ik.py -v -s

Safety: every test starts and ends at home, Cartesian deltas stay within 6 cm of home per axis,
and z never goes below home_z - 0.03 m.
"""

from __future__ import annotations

import importlib.util
import math
import os
import time

import numpy as np
import pytest

from monorobot.hal.adapters.hf_so101.follower import _lerobot_calibration_root

pytestmark = pytest.mark.hardware

def _lerobot_installed() -> bool:
    try:
        return importlib.util.find_spec("lerobot.robots.so_follower") is not None
    except ModuleNotFoundError:  # find_spec imports the parent package, lerobot itself
        return False

def _placo_installed() -> bool:
    return importlib.util.find_spec("placo") is not None

def _calibration_exists(robot_id: str = "hf_so101_follower") -> bool:
    # Same directory lerobot uses, so HF_HOME and the related variables are honoured.
    return (_lerobot_calibration_root() / "robots/so_follower" / f"{robot_id}.json").exists()

SO101_PORT = os.environ.get("SO101_PORT")

skip_no_hardware = pytest.mark.skipif(
    not SO101_PORT,
    reason="Set SO101_PORT=/dev/tty… to run SO-101 hardware IK tests",
)
skip_no_lerobot = pytest.mark.skipif(
    not _lerobot_installed(),
    reason="lerobot not installed. Run `uv sync --extra dev --extra hf_so101`.",
)
skip_no_placo = pytest.mark.skipif(
    not _placo_installed(),
    reason="lerobot[kinematics] not installed. Run `uv sync --extra hf_so101_ik`.",
)
skip_no_calibration = pytest.mark.skipif(
    not _calibration_exists(),
    reason="No SO-101 calibration. Run `lerobot-calibrate` first.",
)

@pytest.fixture(scope="session")
def arm():
    from monorobot.hal.adapters.hf_so101.follower import SO101FollowerAdapter

    adapter = SO101FollowerAdapter(
        port=SO101_PORT,
        calibrate_on_connect=False,
        require_calibration=True,
    )
    ok = adapter.connect()
    if not ok:
        pytest.skip("SO101FollowerAdapter.connect() failed — check port + calibration")

    yield adapter

    try:
        adapter.move_to_home()
        time.sleep(1.5)
    finally:
        adapter.disconnect()

def _print(msg: str) -> None:
    print(f"    ▶ {msg}", flush=True)

def _home(arm) -> None:
    arm.move_to_home()
    time.sleep(1.5)

@skip_no_hardware
@skip_no_lerobot
@skip_no_placo
@skip_no_calibration
class TestSO101HardwareIK:
    def test_get_end_effector_pose_at_home_matches_urdf(self, arm):
        _home(arm)
        pos, quat = arm.get_end_effector_pose()
        _print(f"Home EE pos (mm): {(pos*1000).round(1).tolist()}  quat_xyzw: {quat.round(3).tolist()}")

        # Home EE position predicted by the vendored URDF (also asserted in tests/unit/test_kinematics.py).
        expected = np.array([0.3914, 0.0, 0.2265])
        err_mm = np.linalg.norm(pos - expected) * 1000
        _print(f"Deviation from URDF-predicted home: {err_mm:.1f}mm")
        assert err_mm < 50, (
            f"Home EE pose is {err_mm:.1f}mm from URDF prediction. "
            "Likely a calibration mismatch or wrong URDF variant."
        )

    def test_move_to_current_pose_is_noop(self, arm):
        _home(arm)
        joints_before = np.array(arm.get_joint_positions())
        pos, quat = arm.get_end_effector_pose()

        ok = arm.move_to_pose(tuple(pos), tuple(quat), speed=0.05)
        assert ok is True
        time.sleep(1.0)

        joints_after = np.array(arm.get_joint_positions())
        max_change_deg = math.degrees(float(np.max(np.abs(joints_after - joints_before))))
        _print(f"Max joint change after no-op move: {max_change_deg:.2f}°")
        assert max_change_deg < 3.0, (
            f"No-op move drifted joints by {max_change_deg:.1f}° — expected <3°"
        )

    def test_move_to_reachable_target_reaches_within_tolerance(self, arm):
        _home(arm)
        pos_start, _ = arm.get_end_effector_pose()
        target = tuple(pos_start + np.array([-0.03, 0.03, 0.03]))
        _print(f"Target (mm): {[round(x*1000, 1) for x in target]}")

        ok = arm.move_to_pose(target, orientation=None, speed=0.05)
        assert ok is True, "move_to_pose returned False on a reachable target"
        time.sleep(1.5)

        pos_final, _ = arm.get_end_effector_pose()
        err_mm = np.linalg.norm(pos_final - np.array(target)) * 1000
        _print(f"Reached (mm): {(pos_final*1000).round(1).tolist()}  err={err_mm:.1f}mm")
        # Feetech STS3215 repeatability is 1 to 3 degrees per joint, about 10 mm at the tip.
        assert err_mm < 15.0, (
            f"Final EE is {err_mm:.1f}mm from target — tracking too loose "
            "(servo mechanical error, calibration drift, or IK failure)"
        )

    def test_move_to_pose_traces_smooth_cartesian_line(self, arm):
        _home(arm)
        pos_start, _ = arm.get_end_effector_pose()
        target = tuple(pos_start + np.array([-0.04, 0.02, 0.04]))

        samples: list[tuple[float, np.ndarray]] = []
        t_move_start = time.time()

        # move_to_pose blocks, so run it in a thread and sample the pose from here.
        import threading
        exc_box: list[BaseException] = []

        def _run():
            try:
                arm.move_to_pose(target, orientation=None, speed=0.03)
            except BaseException as e:  # noqa: BLE001
                exc_box.append(e)

        t = threading.Thread(target=_run, daemon=True)
        t.start()

        for _ in range(8):
            time.sleep(0.4)
            if not t.is_alive():
                break
            elapsed = time.time() - t_move_start
            pos, _ = arm.get_end_effector_pose()
            samples.append((elapsed, pos))
        t.join(timeout=10.0)

        assert not exc_box, f"move_to_pose raised: {exc_box[0]!r}"

        _print(f"Captured {len(samples)} mid-move samples")

        start = np.array(pos_start)
        end = np.array(target)
        line_len = float(np.linalg.norm(end - start))
        max_perp_dev_mm = 0.0
        for _, p in samples:
            v = end - start
            w = p - start
            t_proj = float(np.dot(w, v) / np.dot(v, v))
            t_proj = max(0.0, min(1.0, t_proj))
            closest = start + t_proj * v
            perp = float(np.linalg.norm(p - closest)) * 1000
            max_perp_dev_mm = max(max_perp_dev_mm, perp)
        _print(
            f"Line length: {line_len*1000:.1f}mm, "
            f"max perpendicular deviation: {max_perp_dev_mm:.1f}mm"
        )
        # A one-shot joint move strays 50 mm or more, as joints move at independent speeds; 25 mm allows
        # for Feetech servo lag.
        assert max_perp_dev_mm < 25.0, (
            f"Mid-path deviation {max_perp_dev_mm:.1f}mm > 25mm — motion may not "
            "actually be Cartesian-interpolated"
        )

        time.sleep(1.0)

    def test_move_to_unreachable_target_returns_false(self, arm):
        """60 cm forward is beyond the SO-101's reach of about 54 cm."""
        _home(arm)
        joints_before = np.array(arm.get_joint_positions())

        ok = arm.move_to_pose((0.60, 0.0, 0.30), orientation=None, speed=0.05)
        assert ok is False, "Unreachable target should return False, got True"

        time.sleep(1.0)
        joints_after = np.array(arm.get_joint_positions())
        max_move_deg = math.degrees(float(np.max(np.abs(joints_after - joints_before))))
        _print(f"Max joint travel toward unreachable target: {max_move_deg:.1f}°")
        # Nothing is sent, so only encoder noise and the arm settling after _home() remain.
        assert max_move_deg < 2.0, (
            f"Arm moved {max_move_deg:.1f}° toward an unreachable target; "
            "move_to_pose should refuse it before sending any waypoint"
        )

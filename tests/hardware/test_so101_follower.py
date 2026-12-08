"""SO-101 follower hardware tests: contract checks plus visible motion sequences.

    SO101_PORT=/dev/tty.usbmodem123 uv run pytest tests/hardware/test_so101_follower.py -v -s

Measured signs: shoulder_lift > 0 tilts the arm down toward the table, elbow_flex > 0 bends the elbow forward,
wrist_flex > 0 tips the wrist down. On a table-mounted arm, shoulder_lift past about +15 degrees with any elbow
or wrist extension can drive the end effector into the tabletop.
"""

from __future__ import annotations

import math
import os
import time

import pytest

from monorobot.hal.adapters.hf_so101.follower import _lerobot_calibration_root

pytestmark = pytest.mark.hardware


def _lerobot_installed() -> bool:
    import importlib.util

    try:
        return importlib.util.find_spec("lerobot.robots.so_follower") is not None
    except ModuleNotFoundError:  # find_spec imports the parent package, lerobot itself
        return False

def _calibration_exists(robot_id: str = "hf_so101_follower") -> bool:
    # Same directory lerobot uses, so HF_HOME and the related variables are honoured.
    return (_lerobot_calibration_root() / "robots/so_follower" / f"{robot_id}.json").exists()

SO101_PORT = os.environ.get("SO101_PORT")

skip_no_hardware = pytest.mark.skipif(
    not SO101_PORT,
    reason="Set SO101_PORT=/dev/tty… to run SO-101 hardware tests",
)
skip_no_lerobot = pytest.mark.skipif(
    not _lerobot_installed(),
    reason="lerobot not installed. Run `uv sync --extra dev --extra hf_so101`.",
)
skip_no_calibration = pytest.mark.skipif(
    not _calibration_exists(),
    reason="No SO-101 calibration file. Run `lerobot-calibrate` first.",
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

def _hold(seconds: float) -> None:
    time.sleep(seconds)

def _home(arm) -> None:
    arm.move_to_home()
    _hold(1.5)


@skip_no_hardware
@skip_no_lerobot
@skip_no_calibration
class TestSO101HardwareBasic:
    def test_is_connected(self, arm):
        assert arm.is_connected() is True

    def test_get_joint_positions_shape(self, arm):
        joints = arm.get_joint_positions()
        assert len(joints) == 5
        for j in joints:
            assert isinstance(j, float)

    def test_get_telemetry(self, arm):
        frame = arm.get_telemetry()
        assert len(frame.joints) == 5
        assert 0.0 <= frame.gripper <= 1.0
        assert frame.robot == "hf_so101_follower"

    def test_move_to_home_reaches_zero(self, arm):
        assert arm.move_to_home() is True
        _hold(2.0)
        joints = arm.get_joint_positions()
        # Servos should settle within ~6° of zero (Feetech tolerance).
        for i, j in enumerate(joints):
            assert abs(j) < math.radians(6), (
                f"joint {i} = {math.degrees(j):.1f}° off home"
            )

    def test_move_each_joint_by_10deg(self, arm):
        _home(arm)
        for i in range(5):
            target = [0.0] * 5
            target[i] = math.radians(10)
            arm.move_joints(target)
            _hold(1.5)
            actual = arm.get_joint_positions()
            assert abs(actual[i] - math.radians(10)) < math.radians(6), (
                f"joint {i} did not reach 10° target (actual {math.degrees(actual[i]):.1f}°)"
            )
        _home(arm)

    def test_gripper_open_close_cycle(self, arm):
        arm.gripper_close()
        _hold(1.5)
        closed_w = arm.gripper_get_width()

        arm.gripper_open()
        _hold(1.5)
        open_w = arm.gripper_get_width()

        assert open_w > closed_w
        assert open_w > 0.6, f"Open position too low: {open_w:.2f}"
        assert closed_w < 0.4, f"Closed position too high: {closed_w:.2f}"

    def test_emergency_stop_freezes(self, arm):
        _home(arm)
        pose_before = arm.get_joint_positions()

        arm.emergency_stop()
        _hold(0.3)
        pose_after = arm.get_joint_positions()

        for i, (a, b) in enumerate(zip(pose_before, pose_after)):
            assert abs(a - b) < math.radians(3), f"joint {i} moved during e-stop"


@skip_no_hardware
@skip_no_lerobot
@skip_no_calibration
class TestSO101HardwareExpressive:
    def test_wave_hello(self, arm):
        _print("Moving to raised waving pose")
        base = [math.radians(0), math.radians(-45), math.radians(45), 0.0, 0.0]
        arm.move_joints(base)
        _hold(2.0)

        _print("Waving 3 times")
        for i in range(3):
            wave = list(base)
            wave[3] = math.radians(30)  # wrist_flex right
            arm.move_joints(wave)
            _hold(0.7)
            wave[3] = math.radians(-30)  # wrist_flex left
            arm.move_joints(wave)
            _hold(0.7)
            _print(f"  wave {i + 1}/3 done")
        wave[3] = 0.0
        arm.move_joints(wave)
        _hold(1.0)

        _print("Returning to home")
        _home(arm)

    def test_wrist_roll_full_turn(self, arm):
        """wrist_roll is calibrated for full-turn motion."""
        _print("Raising arm so wrist is visible")
        base = [0.0, math.radians(-30), math.radians(45), 0.0, 0.0]
        arm.move_joints(base)
        _hold(2.0)

        _print("Spinning wrist_roll 360° in 12 steps")
        for i in range(12):
            target = list(base)
            target[4] = math.radians(30 * (i + 1))
            arm.move_joints(target)
            _hold(0.4)
        _print("Wrist_roll spin complete")

        _print("Returning to home")
        _home(arm)

    def test_reach_four_directions(self, arm):
        _home(arm)
        forward_reach = [math.radians(-30), math.radians(45), 0.0, 0.0]

        for angle_deg, label in [
            (0, "front"),
            (-45, "right"),
            (45, "left"),
            (0, "back to front"),
        ]:
            _print(f"Reaching {label} (shoulder_pan={angle_deg}°)")
            target = [math.radians(angle_deg), *forward_reach]
            arm.move_joints(target)
            _hold(1.5)

        _print("Returning to home")
        _home(arm)

    def test_pick_and_place_choreography(self, arm):
        _home(arm)

        _print("1. Open gripper")
        arm.gripper_open()
        _hold(1.0)

        _print("2. Approach pick location (right side, arm tipped slightly down)")
        pick_pose = [math.radians(30), math.radians(10), math.radians(40), math.radians(15), 0.0]
        arm.move_joints(pick_pose)
        _hold(1.8)

        _print("3. Close gripper on 'object'")
        arm.gripper_close()
        _hold(1.0)

        _print("4. Lift up (arm tilts up above pick surface)")
        lift_pose = list(pick_pose)
        lift_pose[1] = math.radians(-20)
        arm.move_joints(lift_pose)
        _hold(1.5)

        _print("5. Traverse to place location (left side, still lifted)")
        traverse_pose = [math.radians(-30), math.radians(-20), math.radians(40), math.radians(15), 0.0]
        arm.move_joints(traverse_pose)
        _hold(2.0)

        _print("6. Lower to place surface")
        place_pose = list(traverse_pose)
        place_pose[1] = math.radians(10)
        arm.move_joints(place_pose)
        _hold(1.5)

        _print("7. Open gripper — object released")
        arm.gripper_open()
        _hold(1.0)

        _print("8. Retract up above place surface")
        retract_pose = list(place_pose)
        retract_pose[1] = math.radians(-20)
        arm.move_joints(retract_pose)
        _hold(1.5)

        _print("Returning to home")
        _home(arm)

    def test_stir_pattern(self, arm):
        _print("Moving to raised stir starting pose")
        base = [0.0, math.radians(-40), math.radians(60), 0.0, 0.0]
        arm.move_joints(base)
        _hold(2.0)

        _print("Stirring — 2 full circles, 12 steps per circle")
        R = math.radians(15)  # radius of the circle in joint space
        for circle in range(2):
            for i in range(12):
                theta = 2 * math.pi * i / 12
                target = list(base)
                target[3] = R * math.cos(theta)  # wrist_flex
                target[4] = R * math.sin(theta)  # wrist_roll
                arm.move_joints(target)
                _hold(0.35)
            _print(f"  circle {circle + 1}/2 done")

        _print("Returning to home")
        _home(arm)

    def test_full_range_sweep(self, arm):
        _home(arm)

        joint_names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
        # shoulder_lift stays low: +30 degrees reaches the tabletop.
        limits = [45, 15, 45, 30, 60]  # degrees per joint

        for i, (name, limit_deg) in enumerate(zip(joint_names, limits)):
            _print(f"Sweeping {name}: 0° → +{limit_deg}° → -{limit_deg}° → 0°")
            for angle_deg in [+limit_deg, -limit_deg, 0]:
                target = [0.0] * 5
                target[i] = math.radians(angle_deg)
                arm.move_joints(target)
                _hold(1.5)

        _print("Returning to home")
        _home(arm)

    def test_gripper_rapid_actuation(self, arm):
        _home(arm)
        for i in range(5):
            arm.gripper_close()
            _hold(0.6)
            arm.gripper_open()
            _hold(0.6)
            _print(f"cycle {i + 1}/5 done")
        arm.gripper_open()
        _hold(0.5)

    def test_convex_signature_sequence(self, arm):
        _print("Convex signature — starting")
        _home(arm)

        _print("1. Stand tall — arm reaches up")
        stand = [0.0, math.radians(-60), math.radians(-10), 0.0, 0.0]
        arm.move_joints(stand)
        _hold(1.8)

        _print("2. Wave hello (3×)")
        for _ in range(3):
            wave = list(stand)
            wave[3] = math.radians(30)
            arm.move_joints(wave)
            _hold(0.5)
            wave[3] = math.radians(-30)
            arm.move_joints(wave)
            _hold(0.5)
        wave[3] = 0.0
        arm.move_joints(wave)
        _hold(0.8)

        _print("3. Gentle bow — dip forward from the raised pose")
        # Keep the shoulder raised: a deeper bow such as [0, +30°, +45°, +30°, 0]
        # drives the gripper into the table.
        bow = [0.0, math.radians(-15), math.radians(25), math.radians(10), 0.0]
        arm.move_joints(bow)
        _hold(2.0)

        _print("4. Present pose — gripper open toward camera")
        arm.gripper_open()
        present = [0.0, math.radians(-30), math.radians(60), math.radians(-30), 0.0]
        arm.move_joints(present)
        _hold(2.0)

        _print("5. Snap gripper closed")
        arm.gripper_close()
        _hold(0.5)
        arm.gripper_open()
        _hold(0.5)
        arm.gripper_close()
        _hold(1.0)

        _print("6. Return to home")
        _home(arm)
        _print("Convex signature — done")

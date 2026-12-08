"""Hardware tests for PepperAdapter on a real Pepper on the same Wi-Fi network.

    PEPPER_IP=<pepper-ip> uv run pytest tests/hardware/test_pepper.py -v -m hardware --robot softbank_pepper
"""

from __future__ import annotations

import os
import time

import numpy as np
import pytest

from monorobot.hal.adapters.softbank_pepper.adapter import (
    LEFT_ARM_JOINTS,
    RIGHT_ARM_JOINTS,
    PepperAdapter,
)
from monorobot.hal.protocol import TelemetryFrame


def _until_quiet(adapter: PepperAdapter, longest_s: float = 15.0) -> None:
    end = time.monotonic() + longest_s
    while adapter.is_speaking() and time.monotonic() < end:
        time.sleep(0.05)


def _skip_unless_pepper(robot_name: str) -> str:
    if robot_name != "softbank_pepper":
        pytest.skip("requires --robot softbank_pepper")
    ip = os.environ.get("PEPPER_IP", "")
    if not ip:
        pytest.skip("set PEPPER_IP env var (e.g. PEPPER_IP=192.168.1.20)")
    return ip

@pytest.mark.hardware
class TestPepperAdapterHardware:
    @pytest.fixture(autouse=True)
    def _adapter(self, robot_name):
        ip = _skip_unless_pepper(robot_name)
        self.adapter = PepperAdapter(ip=ip)
        connected = self.adapter.connect()
        if not connected:
            pytest.fail(f"Could not connect to Pepper at {ip}:9559")
        yield
        # Stiffness 0 leaves Pepper limp where it is, so a failure never leaks stiffness into the next test.
        try:
            self.adapter.emergency_stop()
        except Exception:
            pass
        self.adapter.disconnect()

    def test_connect_and_services(self):
        assert self.adapter.is_connected() is True
        assert self.adapter._motion is not None
        assert self.adapter._posture is not None
        assert self.adapter._tts is not None
        assert self.adapter._video is not None
        assert self.adapter._memory is not None

    def test_battery_reports_reasonable_value(self):
        batt = self.adapter.get_battery()
        assert 0.0 <= batt <= 1.0
        print(f"Battery: {batt*100:.1f}%")
        if batt < 0.20:
            pytest.skip("battery below 20% — charge Pepper before running hardware tests")

    def test_get_telemetry_shape(self):
        frame = self.adapter.get_telemetry()
        assert isinstance(frame, TelemetryFrame)
        assert frame.robot == "softbank_pepper"
        assert len(frame.joints) == 10
        assert len(frame.pose) == 7
        assert 0.0 <= frame.gripper <= 1.0
        assert frame.base_velocity is not None
        print(f"Joints (L+R arm): {[f'{j:.2f}' for j in frame.joints]}")

    def test_get_joint_positions_matches_naoqi(self):
        adapter_values = self.adapter.get_joint_positions()
        direct = self.adapter._motion.getAngles(
            LEFT_ARM_JOINTS + RIGHT_ARM_JOINTS, True
        )
        np.testing.assert_allclose(adapter_values, direct, atol=1e-4)

    def test_say(self):
        assert self.adapter.say("Hello, I am Pepper.") is True
        _until_quiet(self.adapter)

    def test_move_to_home(self):
        """Posture goes to StandInit without error."""
        assert self.adapter.move_to_home() is True
        time.sleep(2.0)

    def test_head_wave_small(self):
        self.adapter._motion.setAngles(["HeadYaw"], [0.3], 0.15)
        time.sleep(1.5)
        pos = float(self.adapter._motion.getAngles(["HeadYaw"], True)[0])
        assert abs(pos - 0.3) < 0.1, f"HeadYaw did not reach target: {pos:.3f}"
        self.adapter._motion.setAngles(["HeadYaw"], [0.0], 0.15)
        time.sleep(1.5)

    def test_left_arm_move_small_offset(self):
        starting = self.adapter.get_joint_positions()[:5]
        # 0.1 rad is about 6 degrees.
        target = [a + 0.1 for a in starting]
        from monorobot.hal.adapters.softbank_pepper.adapter import JOINT_LIMITS
        for i, j in enumerate(LEFT_ARM_JOINTS):
            lo, hi = JOINT_LIMITS[j]
            target[i] = max(lo, min(hi, target[i]))
        assert self.adapter.move_joints(target, speed=0.15) is True
        time.sleep(2.0)
        measured = self.adapter.get_joint_positions()[:5]
        for i, name in enumerate(LEFT_ARM_JOINTS):
            assert abs(measured[i] - target[i]) < 0.15, (
                f"{name}: expected {target[i]:.3f}, got {measured[i]:.3f}"
            )
        self.adapter.move_joints(starting, speed=0.15)
        time.sleep(2.0)

    def test_right_arm_view_independent(self):
        right = self.adapter.get_right_arm()
        starting_left = self.adapter.get_joint_positions()[:5]
        starting_right = self.adapter.get_joint_positions()[5:]
        from monorobot.hal.adapters.softbank_pepper.adapter import JOINT_LIMITS
        target_right = []
        for a, j in zip(starting_right, RIGHT_ARM_JOINTS):
            lo, hi = JOINT_LIMITS[j]
            target_right.append(max(lo, min(hi, a + 0.1)))
        assert right.move_joints(target_right, speed=0.15) is True
        time.sleep(2.0)
        after_left = self.adapter.get_joint_positions()[:5]
        np.testing.assert_allclose(after_left, starting_left, atol=0.05)
        right.move_joints(starting_right, speed=0.15)
        time.sleep(2.0)

    def test_gripper_cycle(self):
        self.adapter.gripper_close()
        time.sleep(1.5)
        closed_w = self.adapter.gripper_get_width()
        self.adapter.gripper_open()
        time.sleep(1.5)
        open_w = self.adapter.gripper_get_width()
        print(f"Hand width: closed={closed_w:.3f}, open={open_w:.3f}")
        assert open_w > closed_w

    def test_capture_top_camera(self):
        """Top camera returns a QVGA RGB frame."""
        img = self.adapter.capture_image()
        assert img is not None
        assert img.shape[2] == 3
        assert img.shape[0] > 0 and img.shape[1] > 0
        print(f"Captured image: {img.shape}, dtype={img.dtype}")

    def test_base_nudge_forward(self):
        self.adapter.move_base(0.1, 0.0, 0.0)
        time.sleep(1.0)
        self.adapter.stop_base()
        time.sleep(1.0)
        self.adapter.move_base(-0.1, 0.0, 0.0)
        time.sleep(1.0)
        self.adapter.stop_base()
        time.sleep(0.5)

    def test_emergency_stop_returns(self):
        self.adapter.move_base(0.05, 0.0, 0.0)
        time.sleep(0.3)
        self.adapter.emergency_stop()
        time.sleep(0.5)
        vx, vy, vyaw = self.adapter._motion.getRobotVelocity()
        assert abs(vx) < 0.05
        assert abs(vy) < 0.05


@pytest.mark.hardware
class TestPepperByHand:
    """A checklist of the speech, gesture, people, touch and eye methods, for a person standing by Pepper.

    Nobody within an arm's length during the gestures. Each step prints what to watch; a step that did not do it
    is marked by hand in the run's notes. Run with ``-s`` to see the prompts.
    """

    @pytest.fixture(autouse=True)
    def _adapter(self, robot_name):
        ip = _skip_unless_pepper(robot_name)
        self.adapter = PepperAdapter(ip=ip, joint_speed=0.1, posture_speed=0.1)
        if not self.adapter.connect():
            pytest.fail(f"Could not connect to Pepper at {ip}:9559")
        yield
        try:
            self.adapter.emergency_stop()
        except Exception:
            pass
        self.adapter.disconnect()

    def test_1_say_returns_at_once_and_is_speaking_follows(self):
        started = time.monotonic()
        assert self.adapter.say("This is a long sentence, so you can see that I keep talking for a while.")
        assert time.monotonic() - started < 0.5
        assert self.adapter.is_speaking()
        _until_quiet(self.adapter)
        print("CHECK: Pepper said the whole sentence, without moving its arms.")

    def test_2_animated_speech_and_each_gesture(self):
        from monorobot.hal.adapters.softbank_pepper.adapter import GESTURES

        assert self.adapter.say("Hello! Nice to meet you.", animated=True)
        _until_quiet(self.adapter)
        for name in GESTURES:
            print(f"CHECK: gesture {name}")
            assert self.adapter.run_animation(name)
            time.sleep(4.0)

    def test_3_touch_the_head_to_cut_a_sentence(self):
        assert self.adapter.say("Touch the front of my head while I speak, and I will stop at once. " * 3)
        end = time.monotonic() + 20
        while self.adapter.is_speaking() and time.monotonic() < end:
            if self.adapter.get_touch()["head_front"]:
                self.adapter.stop_speech()
                break
            time.sleep(0.05)
        print("CHECK: the sentence stopped within a moment of the touch.")

    def test_4_stop_silences_and_ends_tracking(self):
        assert self.adapter.track_face(True)
        assert self.adapter.say("I follow your face with my head. Now I will be stopped mid sentence.")
        time.sleep(1.5)
        self.adapter.emergency_stop()
        time.sleep(1.0)
        assert not self.adapter.is_speaking()
        print("CHECK: Pepper went quiet, limp, and its head no longer follows you.")

    def test_5_people_and_zone_one(self):
        assert self.adapter.watch_people(True)
        end = time.monotonic() + 15
        while time.monotonic() < end:
            print(self.adapter.get_people())
            time.sleep(1.0)
        self.adapter.stop_watching()
        print("CHECK: the nearest person came first; in_zone1 turned true inside 1.2 m; looking followed your gaze.")

    def test_6_head_breathing_and_eyes(self):
        assert self.adapter.move_head(0.3, 0.0, speed=0.1)
        time.sleep(2.0)
        assert self.adapter.move_head(0.0, 0.0, speed=0.1)
        assert self.adapter.set_breathing(True)
        time.sleep(3.0)
        assert self.adapter.set_breathing(False)
        for color in ("blue", "green", "yellow", "white", "off", "white"):
            assert self.adapter.set_eyes(color, duration_s=0.3)
            time.sleep(0.8)
        print("CHECK: the head turned and came back, Pepper breathed, and the eyes took each colour.")

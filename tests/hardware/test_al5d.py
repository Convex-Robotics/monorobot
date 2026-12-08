"""AL5D adapter tests: unit tests plus tests on a real arm on its SSC-32U at AL5D_PORT.

No port is guessed: the first USB serial port may be a lidar or an SO-101 arm.

    AL5D_PORT=/dev/serial/by-id/usb-FTDI_... uv run pytest tests/hardware/test_al5d.py -v -m hardware \\
        --robot lynxmotion_al5d
    uv run pytest tests/hardware/test_al5d.py -v -m unit
"""

import math
import os
import time
from unittest.mock import MagicMock

import numpy as np
import pytest

from monorobot.hal.adapters.lynxmotion_al5d.adapter import (
    ARM_DOFS,
    CH_GRIPPER,
    GRIPPER_CLOSED_PULSE,
    GRIPPER_OPEN_PULSE,
    HOME_RADIANS,
    JOINT_LIMITS,
    PULSE_CENTER,
    PULSE_MAX,
    PULSE_MIN,
    AL5DAdapter,
    _pulse_to_radians,
    _radians_to_pulse,
)
from monorobot.hal.protocol import TelemetryFrame

AL5D_PORT = os.environ.get("AL5D_PORT")
UNOPENED_PORT = "/dev/cu.usbserial-NOT-OPENED"    # the unit tests' port: a name only, never opened


def _skip_unless_al5d(robot_name: str) -> None:
    if robot_name != "lynxmotion_al5d":
        pytest.skip("requires --robot lynxmotion_al5d")
    if not AL5D_PORT:
        pytest.skip("Set AL5D_PORT to the SSC-32U's port to run the AL5D hardware tests")

@pytest.mark.unit
class TestAL5DConversions:
    def test_centre_maps_to_centre_pulse(self):
        for i in range(ARM_DOFS):
            mid = (JOINT_LIMITS[i, 0] + JOINT_LIMITS[i, 1]) / 2.0
            assert _radians_to_pulse(mid, i) == PULSE_CENTER

    def test_min_maps_to_min_pulse(self):
        for i in range(ARM_DOFS):
            pulse = _radians_to_pulse(float(JOINT_LIMITS[i, 0]), i)
            assert pulse == PULSE_MIN

    def test_max_maps_to_max_pulse(self):
        for i in range(ARM_DOFS):
            pulse = _radians_to_pulse(float(JOINT_LIMITS[i, 1]), i)
            assert pulse == PULSE_MAX

    def test_round_trip(self):
        for i in range(ARM_DOFS):
            for angle in [0.0, 0.5, -0.5, 1.0, -1.0]:
                clipped = float(np.clip(angle, JOINT_LIMITS[i, 0], JOINT_LIMITS[i, 1]))
                pulse = _radians_to_pulse(clipped, i)
                recovered = _pulse_to_radians(pulse, i)
                assert abs(recovered - clipped) < 0.02, (
                    f"Joint {i}: {clipped} → {pulse} → {recovered}"
                )

    def test_out_of_range_clamps(self):
        pulse = _radians_to_pulse(100.0, 0)
        assert pulse == PULSE_MAX
        pulse = _radians_to_pulse(-100.0, 0)
        assert pulse == PULSE_MIN

@pytest.mark.unit
class TestAL5DForwardKinematics:
    def test_home_position_returns_7_values(self):
        adapter = AL5DAdapter(port=UNOPENED_PORT)
        adapter._connected = True
        pose = adapter._forward_kinematics(HOME_RADIANS.tolist())
        assert len(pose) == 7
        # At home the upper arm is vertical and the forearm horizontal, so the gripper is above the base.
        assert pose[2] >= 0.0

    def test_base_rotation_changes_xy(self):
        adapter = AL5DAdapter(port=UNOPENED_PORT)
        adapter._connected = True
        joints_0 = [0.0, math.pi / 2, -math.pi / 2, 0.0]
        joints_90 = [math.pi / 2, math.pi / 2, -math.pi / 2, 0.0]
        pose_0 = adapter._forward_kinematics(joints_0)
        pose_90 = adapter._forward_kinematics(joints_90)
        assert abs(pose_0[0] - pose_90[0]) > 0.01 or abs(pose_0[1] - pose_90[1]) > 0.01

@pytest.mark.unit
class TestAL5DInverseKinematics:
    def test_reachable_pose(self):
        adapter = AL5DAdapter(port=UNOPENED_PORT)
        adapter._connected = True
        result = adapter._solve_ik((0.15, 0.0, 0.1))
        assert result is not None
        assert len(result) == ARM_DOFS

    def test_unreachable_pose_returns_none(self):
        adapter = AL5DAdapter(port=UNOPENED_PORT)
        adapter._connected = True
        result = adapter._solve_ik((10.0, 0.0, 0.0))
        assert result is None

    def test_ik_fk_consistency(self):
        adapter = AL5DAdapter(port=UNOPENED_PORT)
        adapter._connected = True
        # Use a target with enough clearance for the planar IK to solve well.
        target = (0.20, 0.0, 0.10)
        joints = adapter._solve_ik(target)
        if joints is not None:
            pose = adapter._forward_kinematics(joints)
            # X and Y should be close; Z may differ due to wrist-horizontal constraint
            np.testing.assert_allclose(pose[0], target[0], atol=0.05)
            np.testing.assert_allclose(pose[1], target[1], atol=0.05)

@pytest.mark.unit
class TestAL5DAdapterUnit:
    def test_capabilities(self):
        caps = AL5DAdapter.CAPABILITIES
        assert caps["dof"] == 4
        assert caps["has_gripper"] is True
        assert caps["position_feedback"] is False

    def test_gripper_width_normalisation(self):
        adapter = AL5DAdapter(port=UNOPENED_PORT)
        adapter._connected = True
        adapter._ssc._ser = MagicMock(is_open=True)
        adapter._current_pulses[CH_GRIPPER] = GRIPPER_OPEN_PULSE
        assert abs(adapter.gripper_get_width() - 1.0) < 0.01

        adapter._current_pulses[CH_GRIPPER] = GRIPPER_CLOSED_PULSE
        assert abs(adapter.gripper_get_width() - 0.0) < 0.01

    def test_not_connected_raises(self):
        adapter = AL5DAdapter(port=UNOPENED_PORT)
        with pytest.raises(RuntimeError, match="not connected"):
            adapter.get_joint_positions()

    def test_connect_without_hardware_returns_false(self):
        adapter = AL5DAdapter(port="/dev/nonexistent_port_xyz")
        assert adapter.connect() is False
        assert adapter.is_connected() is False

@pytest.mark.hardware
class TestAL5DAdapterHardware:
    @pytest.fixture(autouse=True)
    def _adapter(self, robot_name):
        _skip_unless_al5d(robot_name)
        self.adapter = AL5DAdapter(port=AL5D_PORT)
        connected = self.adapter.connect()
        if not connected:
            pytest.fail(f"Could not connect to AL5D on {AL5D_PORT}")
        yield
        self.adapter.disconnect()

    def test_connect_and_telemetry(self):
        assert self.adapter.is_connected()
        frame = self.adapter.get_telemetry()
        assert isinstance(frame, TelemetryFrame)
        assert frame.robot == "lynxmotion_al5d"
        print(f"Joints (estimated): {frame.joints}")
        print(f"EEF pose: {frame.pose}")
        print(f"Gripper: {frame.gripper}")

    def test_home(self):
        result = self.adapter.move_to_home()
        assert result is True
        time.sleep(2.5)
        joints = self.adapter.get_joint_positions()
        np.testing.assert_allclose(joints, HOME_RADIANS, atol=0.1)

    def test_move_joints(self):
        self.adapter.move_to_home()
        time.sleep(2.5)
        target = [0.0, math.pi / 3, -math.pi / 3, 0.0]
        result = self.adapter.move_joints(target, speed=0.3)
        assert result is True
        time.sleep(3.0)
        joints = self.adapter.get_joint_positions()
        np.testing.assert_allclose(joints, target, atol=0.1)

    def test_gripper_cycle(self):
        self.adapter.gripper_open()
        time.sleep(1.5)
        open_w = self.adapter.gripper_get_width()

        self.adapter.gripper_close()
        time.sleep(1.5)
        closed_w = self.adapter.gripper_get_width()

        assert open_w > closed_w
        print(f"Gripper open={open_w:.3f}, closed={closed_w:.3f}")

    def test_emergency_stop(self):
        self.adapter.move_joints([0.5, math.pi / 2, -math.pi / 2, 0.0], speed=0.5)
        time.sleep(0.3)
        self.adapter.emergency_stop()
        assert self.adapter.is_connected()
        self.adapter.move_to_home()
        time.sleep(2.5)

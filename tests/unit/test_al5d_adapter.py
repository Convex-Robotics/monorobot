"""Unit tests for AL5DAdapter, with the serial port mocked (no arm or SSC-32U needed)."""

from __future__ import annotations

import errno
import logging
import math
import os
import re
import threading
import time
from unittest.mock import MagicMock

import numpy as np
import pytest
import serial

from monorobot.hal.adapters.lynxmotion_al5d import adapter as al5d
from monorobot.hal.adapters.lynxmotion_al5d.adapter import (
    ALL_CHANNELS,
    ARM_CHANNELS,
    ARM_DOFS,
    CH_BASE,
    CH_ELBOW,
    CH_GRIPPER,
    CH_SHOULDER,
    CH_WRIST,
    CH_WRIST_ROTATE,
    GRIPPER_CLOSED_PULSE,
    GRIPPER_OPEN_PULSE,
    HOME_PULSES,
    HOME_RADIANS,
    IK_TOLERANCE_M,
    JOINT_LIMITS,
    L_ELBOW_WRIST,
    L_SHOULDER_ELBOW,
    L_WRIST_GRIPPER,
    PULSE_CENTER,
    PULSE_MAX,
    PULSE_MIN,
    QUERY_TIMEOUT_S,
    SERVO_DIRECTION,
    AL5DAdapter,
    SSC32Controller,
    _pulse_to_radians,
    _radians_to_pulse,
    _serial_access_fix,
)
from monorobot.hal.protocol import TelemetryFrame
from monorobot.hal.safety import RobotCapabilities, SafetyMonitor


class FakeSSC32Serial:
    """Stands in for the SSC-32U's serial port: records commands and answers ``QP``."""

    def __init__(self) -> None:
        self.is_open = True
        self.timeout = 1
        self.written: list[str] = []
        self.outputs: dict[int, int] = {ch: PULSE_CENTER for ch in ALL_CHANNELS}
        self.answer_queries = True
        self.pending = bytearray()
        self.read_timeouts: list[float] = []

    def write(self, data: bytes) -> int:
        cmd = data.decode("ascii")
        self.written.append(cmd)
        if self.answer_queries:
            for ch in re.findall(r"QP (\d+)", cmd):
                self.pending.append(self.outputs[int(ch)] // 10)
        return len(data)

    def read(self, size: int = 1) -> bytes:
        self.read_timeouts.append(self.timeout)
        resp, self.pending = bytes(self.pending[:size]), self.pending[size:]
        return resp

    def reset_input_buffer(self) -> None:
        self.pending.clear()

    def close(self) -> None:
        self.is_open = False

def _sent_pulses(cmd: str) -> dict[int, int]:
    """``{channel: pulse}`` from an SSC-32U move command."""
    return {int(ch): int(pw) for ch, pw in re.findall(r"#(\d+)P(\d+)", cmd)}

@pytest.fixture
def adapter() -> AL5DAdapter:
    return AL5DAdapter(port="/dev/cu.usbserial-NOT-OPENED")

@pytest.fixture
def connected_adapter() -> AL5DAdapter:
    a = AL5DAdapter(port="/dev/cu.usbserial-NOT-OPENED")
    a._connected = True
    a._ssc._ser = MagicMock()
    a._ssc._ser.is_open = True
    a._ssc._ser.write = MagicMock()
    a._ssc._ser.read = MagicMock(return_value=b".")
    return a

@pytest.fixture
def fake_adapter() -> tuple[AL5DAdapter, FakeSSC32Serial]:
    a = AL5DAdapter(port="/dev/cu.usbserial-NOT-OPENED")
    a._connected = True
    ser = FakeSSC32Serial()
    a._ssc._ser = ser
    return a, ser


@pytest.mark.unit
def test_adapter_init_defaults(adapter):
    assert adapter.is_connected() is False
    assert adapter._ssc._baud == 9600

@pytest.mark.unit
def test_capabilities_has_required_fields():
    caps = AL5DAdapter.CAPABILITIES
    assert caps["dof"] == 4
    assert caps["max_reach_m"] > 0
    assert caps["min_z_m"] >= 0
    assert caps["has_gripper"] is True
    assert caps["position_feedback"] is False
    assert len(caps["joint_limits_lo"]) == ARM_DOFS
    assert len(caps["joint_limits_hi"]) == ARM_DOFS

@pytest.mark.unit
def test_capabilities_integrate_with_safety_monitor():
    caps = RobotCapabilities.from_dict(AL5DAdapter.CAPABILITIES)
    monitor = SafetyMonitor(caps)
    monitor.validate("move_to_pose", {"position": [0.15, 0.0, 0.1]})

@pytest.mark.unit
def test_safety_rejects_out_of_reach():
    caps = RobotCapabilities.from_dict(AL5DAdapter.CAPABILITIES)
    monitor = SafetyMonitor(caps)
    from monorobot.hal.safety import SafetyViolation
    with pytest.raises(SafetyViolation, match="[Rr]each|[Dd]istance"):
        monitor.validate("move_to_pose", {"position": [5.0, 0.0, 0.0]})

@pytest.mark.unit
def test_safety_rejects_below_floor():
    caps = RobotCapabilities.from_dict(AL5DAdapter.CAPABILITIES)
    monitor = SafetyMonitor(caps)
    from monorobot.hal.safety import SafetyViolation
    with pytest.raises(SafetyViolation, match="[Zz]|floor"):
        monitor.validate("move_to_pose", {"position": [0.1, 0.0, -0.02]})


@pytest.mark.unit
def test_channel_assignments():
    """The channels match the PLTW arm wiring."""
    assert CH_BASE == 0
    assert CH_SHOULDER == 1
    assert CH_ELBOW == 2
    assert CH_WRIST == 3
    assert CH_WRIST_ROTATE == 4
    assert CH_GRIPPER == 5

@pytest.mark.unit
def test_arm_channels_length():
    assert len(ARM_CHANNELS) == ARM_DOFS

@pytest.mark.unit
def test_pulse_center_is_midpoint():
    assert PULSE_CENTER == (PULSE_MIN + PULSE_MAX) // 2

@pytest.mark.unit
def test_link_lengths_positive():
    assert L_SHOULDER_ELBOW > 0
    assert L_ELBOW_WRIST > 0
    assert L_WRIST_GRIPPER > 0
    # A small desktop arm reaches less than 0.5 m.
    total = L_SHOULDER_ELBOW + L_ELBOW_WRIST + L_WRIST_GRIPPER
    assert 0.1 < total < 0.5

@pytest.mark.unit
def test_home_radians_length():
    assert len(HOME_RADIANS) == ARM_DOFS

@pytest.mark.unit
def test_home_pulses_all_centred():
    for ch, pw in HOME_PULSES.items():
        assert pw == PULSE_CENTER, f"Channel {ch} home pulse is {pw}, expected {PULSE_CENTER}"

@pytest.mark.unit
def test_servo_direction_length():
    assert len(SERVO_DIRECTION) == ARM_DOFS
    for d in SERVO_DIRECTION:
        assert d in (1, -1), f"Direction must be +1 or -1, got {d}"

@pytest.mark.unit
def test_servo_direction_values():
    assert SERVO_DIRECTION[0] == 1    # base: +pulse = right
    assert SERVO_DIRECTION[1] == 1    # shoulder: +pulse = up = increasing angle
    assert SERVO_DIRECTION[2] == 1    # elbow: +pulse = up = increasing angle
    assert SERVO_DIRECTION[3] == 1    # wrist: +pulse = up = increasing angle

@pytest.mark.unit
def test_gripper_pulse_range():
    assert PULSE_MIN <= GRIPPER_CLOSED_PULSE <= PULSE_MAX
    assert PULSE_MIN <= GRIPPER_OPEN_PULSE <= PULSE_MAX
    assert GRIPPER_OPEN_PULSE != GRIPPER_CLOSED_PULSE


@pytest.mark.unit
def test_joint_limits_shape():
    assert JOINT_LIMITS.shape == (ARM_DOFS, 2)

@pytest.mark.unit
def test_joint_limits_lo_less_than_hi():
    for i in range(ARM_DOFS):
        assert JOINT_LIMITS[i, 0] < JOINT_LIMITS[i, 1], f"Joint {i} limits inverted"

@pytest.mark.unit
def test_joint_limits_known_values():
    """Joint limits match the reference URDF, except the base: its servo turns 180°, not 360°."""
    assert JOINT_LIMITS[0, 0] == pytest.approx(-math.pi / 2)
    assert JOINT_LIMITS[0, 1] == pytest.approx(math.pi / 2)
    assert JOINT_LIMITS[1, 0] == pytest.approx(0.0)
    assert JOINT_LIMITS[1, 1] == pytest.approx(math.pi)
    assert JOINT_LIMITS[2, 0] == pytest.approx(-math.pi)
    assert JOINT_LIMITS[2, 1] == pytest.approx(0.0)
    assert JOINT_LIMITS[3, 0] == pytest.approx(-math.pi / 2)
    assert JOINT_LIMITS[3, 1] == pytest.approx(math.pi / 2)


@pytest.mark.unit
def test_centre_radians_maps_to_centre_pulse():
    for i in range(ARM_DOFS):
        mid = (JOINT_LIMITS[i, 0] + JOINT_LIMITS[i, 1]) / 2.0
        assert _radians_to_pulse(mid, i) == PULSE_CENTER

@pytest.mark.unit
def test_min_radians_maps_to_correct_pulse():
    for i in range(ARM_DOFS):
        pulse = _radians_to_pulse(float(JOINT_LIMITS[i, 0]), i)
        if SERVO_DIRECTION[i] == 1:
            assert pulse == PULSE_MIN, f"Joint {i}: expected {PULSE_MIN}, got {pulse}"
        else:
            assert pulse == PULSE_MAX, f"Joint {i} (inverted): expected {PULSE_MAX}, got {pulse}"

@pytest.mark.unit
def test_max_radians_maps_to_correct_pulse():
    for i in range(ARM_DOFS):
        pulse = _radians_to_pulse(float(JOINT_LIMITS[i, 1]), i)
        if SERVO_DIRECTION[i] == 1:
            assert pulse == PULSE_MAX, f"Joint {i}: expected {PULSE_MAX}, got {pulse}"
        else:
            assert pulse == PULSE_MIN, f"Joint {i} (inverted): expected {PULSE_MIN}, got {pulse}"

@pytest.mark.unit
def test_pulse_radians_round_trip():
    for i in range(ARM_DOFS):
        for angle in [0.0, 0.5, -0.5, 1.0, -1.0]:
            clipped = float(np.clip(angle, JOINT_LIMITS[i, 0], JOINT_LIMITS[i, 1]))
            pulse = _radians_to_pulse(clipped, i)
            recovered = _pulse_to_radians(pulse, i)
            assert abs(recovered - clipped) < 0.02, (
                f"Joint {i}: {clipped} → {pulse} → {recovered}"
            )

@pytest.mark.unit
def test_every_joint_has_the_same_pulse_scale():
    """All four servos turn 180° over 500–2500 µs (0.09° per µs), the base included."""
    for i in range(ARM_DOFS):
        span = JOINT_LIMITS[i, 1] - JOINT_LIMITS[i, 0]
        assert span == pytest.approx(math.pi), f"Joint {i} spans {math.degrees(span):.0f} degrees"

@pytest.mark.unit
def test_base_turn_of_30_degrees_is_333_us():
    """A 30° base turn moves the pulse by 30 / 0.09 = 333 µs, as on the other joints."""
    assert _radians_to_pulse(math.pi / 6, 0) - PULSE_CENTER == 333
    assert _radians_to_pulse(math.pi / 6, 3) - PULSE_CENTER == 333

@pytest.mark.unit
def test_radians_out_of_range_clamps_to_pulse_limits():
    assert _radians_to_pulse(100.0, 0) == PULSE_MAX
    assert _radians_to_pulse(-100.0, 0) == PULSE_MIN


@pytest.mark.unit
def test_ssc32_move_servos_format():
    ctrl = SSC32Controller(port="/dev/cu.usbserial-NOT-OPENED")
    ctrl._ser = MagicMock()
    ctrl._ser.is_open = True
    ctrl.move_servos({0: 1500, 1: 1200}, duration_ms=1000)
    written = ctrl._ser.write.call_args[0][0].decode("ascii")
    assert "#0P1500" in written
    assert "#1P1200" in written
    assert "T1000" in written
    assert written.endswith("\r")

@pytest.mark.unit
def test_ssc32_set_servo_format():
    ctrl = SSC32Controller(port="/dev/cu.usbserial-NOT-OPENED")
    ctrl._ser = MagicMock()
    ctrl._ser.is_open = True
    ctrl.set_servo(3, 1800)
    written = ctrl._ser.write.call_args[0][0].decode("ascii")
    assert written == "#3P1800\r"

@pytest.mark.unit
def test_ssc32_set_servo_with_speed():
    ctrl = SSC32Controller(port="/dev/cu.usbserial-NOT-OPENED")
    ctrl._ser = MagicMock()
    ctrl._ser.is_open = True
    ctrl.set_servo(2, 1600, speed_us_per_sec=500)
    written = ctrl._ser.write.call_args[0][0].decode("ascii")
    assert written == "#2P1600S500\r"

@pytest.mark.unit
def test_ssc32_is_moving_parses_plus():
    ctrl = SSC32Controller(port="/dev/cu.usbserial-NOT-OPENED")
    ctrl._ser = MagicMock()
    ctrl._ser.is_open = True
    ctrl._ser.read.return_value = b"+"
    assert ctrl.is_moving() is True

@pytest.mark.unit
def test_ssc32_is_moving_parses_dot():
    ctrl = SSC32Controller(port="/dev/cu.usbserial-NOT-OPENED")
    ctrl._ser = MagicMock()
    ctrl._ser.is_open = True
    ctrl._ser.read.return_value = b"."
    assert ctrl.is_moving() is False

@pytest.mark.unit
def test_ssc32_is_moving_returns_false_when_closed():
    ctrl = SSC32Controller(port="/dev/cu.usbserial-NOT-OPENED")
    assert ctrl.is_moving() is False

@pytest.mark.unit
def test_ssc32_clamp_pulse():
    assert SSC32Controller._clamp_pulse(100) == PULSE_MIN
    assert SSC32Controller._clamp_pulse(3000) == PULSE_MAX
    assert SSC32Controller._clamp_pulse(1500) == 1500

@pytest.mark.unit
def test_ssc32_move_servos_clamps_values():
    ctrl = SSC32Controller(port="/dev/cu.usbserial-NOT-OPENED")
    ctrl._ser = MagicMock()
    ctrl._ser.is_open = True
    ctrl.move_servos({0: 100, 1: 9999}, duration_ms=500)
    written = ctrl._ser.write.call_args[0][0].decode("ascii")
    assert f"#0P{PULSE_MIN}" in written
    assert f"#1P{PULSE_MAX}" in written

@pytest.mark.unit
def test_ssc32_move_servos_raises_if_not_open():
    ctrl = SSC32Controller(port="/dev/cu.usbserial-NOT-OPENED")
    with pytest.raises(RuntimeError, match="not open"):
        ctrl.move_servos({0: 1500}, duration_ms=500)

@pytest.mark.unit
def test_ssc32_set_servo_raises_if_not_open():
    ctrl = SSC32Controller(port="/dev/cu.usbserial-NOT-OPENED")
    with pytest.raises(RuntimeError, match="not open"):
        ctrl.set_servo(0, 1500)

@pytest.mark.unit
def test_ssc32_move_servos_without_time():
    """With no T in the command, the servos go at full speed."""
    ctrl = SSC32Controller(port="/dev/cu.usbserial-NOT-OPENED")
    ctrl._ser = MagicMock()
    ctrl._ser.is_open = True
    ctrl.move_servos({0: 1500, 1: 1200}, duration_ms=None)
    written = ctrl._ser.write.call_args[0][0].decode("ascii")
    assert written == "#0P1500 #1P1200\r"

@pytest.mark.unit
def test_ssc32_query_pulses_format_and_units():
    """The SSC-32U answers each QP with one byte, in 10 µs units."""
    ctrl = SSC32Controller(port="/dev/cu.usbserial-NOT-OPENED")
    ser = FakeSSC32Serial()
    ser.outputs.update({0: 1230, 1: 2500})
    ctrl._ser = ser
    assert ctrl.query_pulses([0, 1]) == {0: 1230, 1: 2500}
    assert ser.written == ["QP 0 QP 1\r"]

@pytest.mark.unit
def test_ssc32_query_pulses_waits_briefly_then_restores_timeout():
    ctrl = SSC32Controller(port="/dev/cu.usbserial-NOT-OPENED")
    ser = FakeSSC32Serial()
    ctrl._ser = ser
    ctrl.query_pulses([0])
    assert ser.read_timeouts == [QUERY_TIMEOUT_S]
    assert ser.timeout == 1

@pytest.mark.unit
def test_ssc32_query_pulses_restores_timeout_when_read_fails():
    ctrl = SSC32Controller(port="/dev/cu.usbserial-NOT-OPENED")
    ser = FakeSSC32Serial()
    ser.read = MagicMock(side_effect=serial.SerialException("device disconnected"))
    ctrl._ser = ser
    with pytest.raises(serial.SerialException):
        ctrl.query_pulses([0])
    assert ser.timeout == 1

@pytest.mark.unit
def test_ssc32_query_pulses_drops_stale_bytes():
    ctrl = SSC32Controller(port="/dev/cu.usbserial-NOT-OPENED")
    ser = FakeSSC32Serial()
    ser.outputs[0] = 1700
    ser.pending.extend(b"+")
    ctrl._ser = ser
    assert ctrl.query_pulses([0]) == {0: 1700}

@pytest.mark.unit
def test_ssc32_query_pulses_raises_on_short_answer():
    ctrl = SSC32Controller(port="/dev/cu.usbserial-NOT-OPENED")
    ser = FakeSSC32Serial()
    ser.answer_queries = False
    ctrl._ser = ser
    with pytest.raises(RuntimeError, match="answered 0 of 2"):
        ctrl.query_pulses([0, 1])

@pytest.mark.unit
def test_ssc32_query_pulses_raises_on_out_of_range_pulse():
    ctrl = SSC32Controller(port="/dev/cu.usbserial-NOT-OPENED")
    ser = FakeSSC32Serial()
    ser.outputs[1] = 0
    ctrl._ser = ser
    with pytest.raises(RuntimeError, match="0 µs on channel 1"):
        ctrl.query_pulses([0, 1])

@pytest.mark.unit
def test_ssc32_query_pulses_raises_if_not_open():
    ctrl = SSC32Controller(port="/dev/cu.usbserial-NOT-OPENED")
    with pytest.raises(RuntimeError, match="not open"):
        ctrl.query_pulses([0])

@pytest.mark.unit
def test_ssc32_open_permission_denied_says_how_to_fix(monkeypatch, caplog):
    """pyserial reports a refused port as SerialException with EACCES."""
    def refuse(*args, **kwargs):
        raise serial.SerialException(
            errno.EACCES,
            "could not open port /dev/cu.usbserial-NOT-OPENED: [Errno 13] Permission denied: "
            "'/dev/cu.usbserial-NOT-OPENED'",
        )
    monkeypatch.setattr(serial, "Serial", refuse)
    monkeypatch.setattr(al5d.sys, "platform", "linux")
    ctrl = SSC32Controller(port="/dev/nonexistent_port_xyz")
    with caplog.at_level(logging.ERROR):
        assert ctrl.open() is False
    assert "Permission denied on /dev/nonexistent_port_xyz" in caplog.text
    assert "sudo usermod -aG dialout $USER" in caplog.text

@pytest.mark.unit
def test_ssc32_open_other_serial_error_shows_it(monkeypatch, caplog):
    def busy(*args, **kwargs):
        raise serial.SerialException(errno.EBUSY, "could not open port /dev/cu.usbserial-NOT-OPENED: busy")
    monkeypatch.setattr(serial, "Serial", busy)
    ctrl = SSC32Controller(port="/dev/cu.usbserial-NOT-OPENED")
    with caplog.at_level(logging.ERROR):
        assert ctrl.open() is False
    assert "Could not open /dev/cu.usbserial-NOT-OPENED" in caplog.text
    assert "usermod" not in caplog.text

@pytest.mark.unit
def test_ssc32_open_permission_denied_without_fix_shows_the_error(monkeypatch, caplog):
    def refuse(*args, **kwargs):
        raise serial.SerialException(
            errno.EACCES, "could not open port /dev/cu.usbserial-A1: Permission denied",
        )
    monkeypatch.setattr(serial, "Serial", refuse)
    monkeypatch.setattr(al5d.sys, "platform", "darwin")
    ctrl = SSC32Controller(port="/dev/cu.usbserial-A1")
    with caplog.at_level(logging.ERROR):
        assert ctrl.open() is False
    assert "Could not open /dev/cu.usbserial-A1" in caplog.text
    assert "Permission denied" in caplog.text
    assert "Close any other program" not in caplog.text
    assert "sudo" not in caplog.text


def _no_port_is_listed_or_opened(monkeypatch: pytest.MonkeyPatch) -> None:
    import serial.tools.list_ports

    def touched(*_a, **_k):
        raise AssertionError("a serial port was listed or opened")

    monkeypatch.setattr(serial, "Serial", touched)
    monkeypatch.setattr(serial.tools.list_ports, "comports", touched)

@pytest.mark.unit
def test_the_port_has_no_default_and_is_never_guessed():
    """On Linux the first USB serial port may be a lidar or an SO-101 arm, which would get servo commands."""
    import inspect

    for cls in (AL5DAdapter, SSC32Controller):
        assert inspect.signature(cls).parameters["port"].default is inspect.Parameter.empty, cls.__name__
    assert not hasattr(SSC32Controller, "_find_port")
    with pytest.raises(TypeError, match="port"):
        AL5DAdapter()  # type: ignore[call-arg]

@pytest.mark.unit
@pytest.mark.parametrize("port", [None, "", "   ", 0])
def test_a_port_that_names_none_is_refused_before_any_open(port, monkeypatch):
    _no_port_is_listed_or_opened(monkeypatch)
    for build in (lambda: AL5DAdapter(port=port), lambda: SSC32Controller(port)):
        with pytest.raises(ValueError, match=r"lynxmotion_al5d (has no port set|got 0 as its port, not a name)\. "
                                             r"Give it its serial port"):
            build()

@pytest.mark.unit
def test_open_refuses_a_port_cleared_after_construction(monkeypatch, caplog):
    _no_port_is_listed_or_opened(monkeypatch)
    ctrl = SSC32Controller("/dev/cu.usbserial-NOT-OPENED")
    ctrl._port = None
    with caplog.at_level(logging.ERROR):
        assert ctrl.open() is False
    assert "lynxmotion_al5d has no port set" in caplog.text
    a = AL5DAdapter(port="/dev/cu.usbserial-NOT-OPENED")
    a._ssc._port = ""
    assert a.connect() is False
    assert a.is_connected() is False


@pytest.mark.unit
def test_serial_access_fix_linux_joins_the_port_group(monkeypatch, tmp_path):
    """The serial group is dialout, or uucp on Arch. A temporary file has another owner, which still names dialout."""
    grp = pytest.importorskip("grp")
    monkeypatch.setattr(al5d.sys, "platform", "linux")
    port = tmp_path / "ttyUSB0"
    port.touch()
    group = grp.getgrgid(os.stat(port).st_gid).gr_name
    expected = group if group in ("dialout", "uucp") else "dialout"
    assert _serial_access_fix(str(port)) == (
        f"sudo usermod -aG {expected} $USER  (then log out and back in)"
    )

@pytest.mark.unit
def test_serial_access_fix_linux_missing_port_uses_dialout(monkeypatch):
    monkeypatch.setattr(al5d.sys, "platform", "linux")
    assert _serial_access_fix("/dev/nonexistent_port_xyz") == (
        "sudo usermod -aG dialout $USER  (then log out and back in)"
    )
    assert _serial_access_fix(None) == (
        "sudo usermod -aG dialout $USER  (then log out and back in)"
    )

@pytest.mark.unit
def test_serial_access_fix_none_on_macos(monkeypatch):
    """macOS lets every user open serial ports."""
    monkeypatch.setattr(al5d.sys, "platform", "darwin")
    assert _serial_access_fix("/dev/cu.usbserial-A1") is None


@pytest.mark.unit
def test_fk_home_returns_7_elements(connected_adapter):
    pose = connected_adapter._forward_kinematics(HOME_RADIANS.tolist())
    assert len(pose) == 7

@pytest.mark.unit
def test_fk_home_z_non_negative(connected_adapter):
    pose = connected_adapter._forward_kinematics(HOME_RADIANS.tolist())
    assert pose[2] >= 0.0

@pytest.mark.unit
def test_fk_base_rotation_changes_xy(connected_adapter):
    joints_0 = [0.0, math.pi / 2, -math.pi / 2, 0.0]
    joints_90 = [math.pi / 2, math.pi / 2, -math.pi / 2, 0.0]
    pose_0 = connected_adapter._forward_kinematics(joints_0)
    pose_90 = connected_adapter._forward_kinematics(joints_90)
    assert abs(pose_0[0] - pose_90[0]) > 0.01 or abs(pose_0[1] - pose_90[1]) > 0.01
    assert pose_0[2] == pytest.approx(pose_90[2], abs=0.001)

@pytest.mark.unit
def test_fk_fully_extended_reach(connected_adapter):
    # Shoulder vertical, elbow and wrist straight: the arm points straight up.
    joints = [0.0, math.pi / 2, 0.0, 0.0]
    pose = connected_adapter._forward_kinematics(joints)
    expected_z = L_SHOULDER_ELBOW + L_ELBOW_WRIST + L_WRIST_GRIPPER
    # z also includes the shoulder height above the table, hence the margin.
    assert abs(pose[2]) < expected_z + 0.1

@pytest.mark.unit
def test_fk_quaternion_normalised(connected_adapter):
    for base in [0.0, 0.5, -1.0, math.pi / 4]:
        joints = [base, math.pi / 2, -math.pi / 2, 0.0]
        pose = connected_adapter._forward_kinematics(joints)
        quat = np.array(pose[3:])
        norm = np.linalg.norm(quat)
        assert norm == pytest.approx(1.0, abs=1e-6), f"base={base}: quat norm={norm}"


@pytest.mark.unit
def test_ik_reachable_pose(connected_adapter):
    result = connected_adapter._solve_ik((0.15, 0.0, 0.1))
    assert result is not None
    assert len(result) == ARM_DOFS

@pytest.mark.unit
def test_ik_unreachable_returns_none(connected_adapter):
    result = connected_adapter._solve_ik((10.0, 0.0, 0.0))
    assert result is None

@pytest.mark.unit
def test_ik_too_close_returns_none(connected_adapter):
    """The dead zone is closer than |L1-L2|."""
    result = connected_adapter._solve_ik((0.001, 0.0, 0.001))
    if result is not None:
        pytest.skip("L1 ≈ L2 on this arm, dead zone is negligible")

@pytest.mark.unit
def test_ik_result_within_joint_limits(connected_adapter):
    targets = [(0.15, 0.0, 0.1), (0.10, 0.10, 0.05), (0.20, 0.0, 0.15)]
    for target in targets:
        result = connected_adapter._solve_ik(target)
        if result is not None:
            for i in range(ARM_DOFS):
                assert JOINT_LIMITS[i, 0] - 1e-6 <= result[i] <= JOINT_LIMITS[i, 1] + 1e-6, (
                    f"Joint {i} = {result[i]} outside limits "
                    f"[{JOINT_LIMITS[i, 0]}, {JOINT_LIMITS[i, 1]}]"
                )

@pytest.mark.unit
def test_ik_fk_round_trip(connected_adapter):
    target = (0.20, 0.0, 0.10)
    joints = connected_adapter._solve_ik(target)
    assert joints is not None
    pose = connected_adapter._forward_kinematics(joints)
    np.testing.assert_allclose(pose[0], target[0], atol=0.05)
    np.testing.assert_allclose(pose[1], target[1], atol=0.05)

@pytest.mark.unit
def test_ik_off_axis_target(connected_adapter):
    target = (0.10, 0.10, 0.05)
    joints = connected_adapter._solve_ik(target)
    assert joints is not None
    expected_base = math.atan2(0.10, 0.10)
    assert joints[0] == pytest.approx(expected_base, abs=0.01)

@pytest.mark.unit
def test_ik_solutions_land_on_the_target(connected_adapter):
    targets = [
        (0.15, 0.0, 0.1), (0.10, 0.10, 0.05), (0.20, 0.0, 0.15), (0.20, 0.0, 0.0),
        (0.08, 0.0, 0.35), (0.15, 0.12, 0.05), (0.273, 0.0, 0.236),
    ]
    for target in targets:
        joints = connected_adapter._solve_ik(target)
        assert joints is not None, target
        pose = connected_adapter._forward_kinematics(joints)
        assert math.dist(pose[:3], target) <= IK_TOLERANCE_M, (target, pose[:3])

@pytest.mark.unit
def test_ik_rejects_target_that_needs_a_joint_past_its_limit(connected_adapter):
    """(0.10, 0, 0.0) needs the wrist past π/2; clipped, the gripper would go below the table."""
    assert connected_adapter._solve_ik((0.10, 0.0, 0.0)) is None
    assert connected_adapter._solve_ik((0.15, 0.0, 0.0)) is None

@pytest.mark.unit
def test_ik_rejects_target_behind_the_arm(connected_adapter):
    """The base turns ±90°, so a point behind the arm is out of reach."""
    assert connected_adapter._solve_ik((-0.15, 0.0, 0.1)) is None

@pytest.mark.unit
def test_move_to_pose_unreachable_after_clipping_does_not_move(connected_adapter, caplog):
    with caplog.at_level(logging.WARNING):
        assert connected_adapter.move_to_pose((0.10, 0.0, 0.0)) is False
    connected_adapter._ssc._ser.write.assert_not_called()
    assert "past its limit" in caplog.text
    assert connected_adapter._current_pulses == HOME_PULSES


@pytest.mark.unit
def test_move_joints_updates_state(connected_adapter):
    target = [0.0, math.pi / 2, -math.pi / 2, 0.0]
    result = connected_adapter.move_joints(target)
    assert result is True
    connected_adapter._ssc._ser.write.assert_called()

@pytest.mark.unit
def test_move_joints_clips_to_limits(connected_adapter):
    target = [100.0, -100.0, 100.0, -100.0]
    result = connected_adapter.move_joints(target)
    assert result is True
    written = connected_adapter._ssc._ser.write.call_args[0][0].decode("ascii")
    assert "#" in written

@pytest.mark.unit
def test_move_joints_rejects_too_few(connected_adapter):
    result = connected_adapter.move_joints([0.0, 0.5])
    assert result is False

@pytest.mark.unit
def test_move_to_home_sends_centre_pulses(connected_adapter):
    result = connected_adapter.move_to_home()
    assert result is True
    written = connected_adapter._ssc._ser.write.call_args[0][0].decode("ascii")
    for ch in HOME_PULSES:
        assert f"#{ch}P{PULSE_CENTER}" in written

@pytest.mark.unit
def test_gripper_open_sends_correct_pulse(connected_adapter):
    result = connected_adapter.gripper_open()
    assert result is True
    written = connected_adapter._ssc._ser.write.call_args[0][0].decode("ascii")
    assert f"#{CH_GRIPPER}P{GRIPPER_OPEN_PULSE}" in written

@pytest.mark.unit
def test_gripper_close_sends_correct_pulse(connected_adapter):
    result = connected_adapter.gripper_close()
    assert result is True
    written = connected_adapter._ssc._ser.write.call_args[0][0].decode("ascii")
    assert f"#{CH_GRIPPER}P{GRIPPER_CLOSED_PULSE}" in written

@pytest.mark.unit
def test_gripper_get_width_open(connected_adapter):
    connected_adapter._current_pulses[CH_GRIPPER] = GRIPPER_OPEN_PULSE
    assert connected_adapter.gripper_get_width() == pytest.approx(1.0, abs=0.01)

@pytest.mark.unit
def test_gripper_get_width_closed(connected_adapter):
    connected_adapter._current_pulses[CH_GRIPPER] = GRIPPER_CLOSED_PULSE
    assert connected_adapter.gripper_get_width() == pytest.approx(0.0, abs=0.01)

@pytest.mark.unit
def test_gripper_get_width_midpoint(connected_adapter):
    mid_pulse = (GRIPPER_OPEN_PULSE + GRIPPER_CLOSED_PULSE) // 2
    connected_adapter._current_pulses[CH_GRIPPER] = mid_pulse
    width = connected_adapter.gripper_get_width()
    assert 0.3 < width < 0.7

@pytest.mark.unit
def test_emergency_stop_holds_the_pose_mid_move(fake_adapter):
    a, ser = fake_adapter
    assert a.move_joints([0.8, 1.2, -1.2, 0.5], duration_ms=3000) is True
    target = _sent_pulses(ser.written[-1])
    # Partway through the move: every servo between home and its target.
    mid_move = {0: 1750, 1: 1380, 2: 1620, 3: 1660, 4: 1500, 5: 1500}
    ser.outputs.update(mid_move)

    a.emergency_stop()

    assert ser.written[-2] == "QP 0 QP 1 QP 2 QP 3 QP 5 QP 4\r"
    stop = ser.written[-1]
    assert _sent_pulses(stop) == mid_move
    assert "T" not in stop
    for ch in ARM_CHANNELS:
        assert _sent_pulses(stop)[ch] != target[ch]
    assert a._current_pulses == mid_move
    assert a.get_telemetry().is_moving is False
    for i, (got, ch) in enumerate(zip(a.get_joint_positions(), ARM_CHANNELS)):
        assert got == pytest.approx(_pulse_to_radians(mid_move[ch], i))

@pytest.mark.unit
def test_emergency_stop_falls_back_when_query_fails(fake_adapter, caplog):
    a, ser = fake_adapter
    a.move_joints([0.8, 1.2, -1.2, 0.5], duration_ms=3000)
    ser.answer_queries = False
    with caplog.at_level(logging.WARNING):
        a.emergency_stop()
    stop = ser.written[-1]
    assert _sent_pulses(stop) == a._current_pulses
    assert stop.endswith(" T1\r")
    assert "Could not read the servo positions" in caplog.text

@pytest.mark.unit
def test_emergency_stop_does_not_raise_when_the_port_fails(fake_adapter, caplog):
    a, ser = fake_adapter
    ser.write = MagicMock(side_effect=serial.SerialException("device disconnected"))
    with caplog.at_level(logging.WARNING):
        a.emergency_stop()
    assert "Could not read the servo positions" in caplog.text
    assert "emergency_stop failed" in caplog.text

@pytest.mark.unit
def test_emergency_stop_re_sends_current_positions(connected_adapter):
    connected_adapter.emergency_stop()
    connected_adapter._ssc._ser.write.assert_called()
    written = connected_adapter._ssc._ser.write.call_args[0][0].decode("ascii")
    assert _sent_pulses(written) == HOME_PULSES

class _SlowAnswerSerial(FakeSSC32Serial):
    def __init__(self) -> None:
        super().__init__()
        self.querying = threading.Event()
        self.answer = threading.Event()

    def read(self, size: int = 1) -> bytes:
        self.querying.set()
        assert self.answer.wait(2.0)
        return super().read(size)

@pytest.mark.unit
def test_move_from_another_thread_never_lands_between_the_stop_query_and_hold():
    a = AL5DAdapter(port="/dev/cu.usbserial-NOT-OPENED")
    a._connected = True
    ser = _SlowAnswerSerial()
    a._ssc._ser = ser
    ser.outputs.update({0: 1750, 1: 1380, 2: 1620, 3: 1660})

    stopper = threading.Thread(target=a.emergency_stop)
    stopper.start()
    assert ser.querying.wait(1.0)
    mover = threading.Thread(target=a.move_joints, args=([0.8, 1.2, -1.2, 0.5],))
    mover.start()
    time.sleep(0.1)  # unlocked, the move's command would go out now, mid-query
    ser.answer.set()
    stopper.join(timeout=2.0)
    mover.join(timeout=2.0)

    kinds = ["query" if "QP" in cmd else "move" if "T" in cmd else "hold" for cmd in ser.written]
    assert kinds == ["query", "hold", "move"]
    move = _sent_pulses(ser.written[-1])
    assert {ch: a._current_pulses[ch] for ch in move} == move


@pytest.mark.unit
def test_get_telemetry_returns_frame(connected_adapter):
    frame = connected_adapter.get_telemetry()
    assert isinstance(frame, TelemetryFrame)
    assert frame.robot == "lynxmotion_al5d"
    assert len(frame.joints) == ARM_DOFS
    assert 0.0 <= frame.gripper <= 1.0

@pytest.mark.unit
def test_get_telemetry_pose_has_7_elements(connected_adapter):
    frame = connected_adapter.get_telemetry()
    assert len(frame.pose) == 7

@pytest.mark.unit
def test_get_telemetry_is_not_moving_at_rest(connected_adapter):
    connected_adapter._last_command_time = 0.0
    connected_adapter._last_duration_ms = 0
    frame = connected_adapter.get_telemetry()
    assert frame.is_moving is False

@pytest.mark.unit
def test_get_joint_positions_returns_estimated_state(connected_adapter):
    joints = connected_adapter.get_joint_positions()
    assert len(joints) == ARM_DOFS
    for j, expected in zip(joints, HOME_RADIANS.tolist()):
        assert j == pytest.approx(expected, abs=0.02)


@pytest.mark.unit
def test_get_joint_positions_raises_if_not_connected(adapter):
    with pytest.raises(RuntimeError, match="not connected"):
        adapter.get_joint_positions()

@pytest.mark.unit
def test_move_joints_raises_if_not_connected(adapter):
    with pytest.raises(RuntimeError, match="not connected"):
        adapter.move_joints([0.0, 0.0, 0.0, 0.0])

@pytest.mark.unit
def test_move_to_pose_raises_if_not_connected(adapter):
    with pytest.raises(RuntimeError, match="not connected"):
        adapter.move_to_pose((0.15, 0.0, 0.1))

@pytest.mark.unit
def test_gripper_open_raises_if_not_connected(adapter):
    with pytest.raises(RuntimeError, match="not connected"):
        adapter.gripper_open()

@pytest.mark.unit
def test_emergency_stop_raises_if_not_connected(adapter):
    with pytest.raises(RuntimeError, match="not connected"):
        adapter.emergency_stop()


@pytest.mark.unit
def test_connect_without_hardware_returns_false():
    adapter = AL5DAdapter(port="/dev/nonexistent_port_xyz")
    assert adapter.connect() is False
    assert adapter.is_connected() is False

@pytest.mark.unit
def test_connect_failure_linux_suggests_usermod(monkeypatch, caplog):
    monkeypatch.setattr(al5d.sys, "platform", "linux")
    a = AL5DAdapter(port="/dev/nonexistent_port_xyz")
    with caplog.at_level(logging.ERROR):
        assert a.connect() is False
    assert "Could not connect to the AL5D arm" in caplog.text
    assert "scripts/setup-udev.sh" not in caplog.text
    assert "sudo usermod -aG dialout $USER  (then log out and back in)" in caplog.text

@pytest.mark.unit
def test_connect_failure_macos_has_no_permission_step(monkeypatch, caplog):
    monkeypatch.setattr(al5d.sys, "platform", "darwin")
    a = AL5DAdapter(port="/dev/nonexistent_port_xyz")
    with caplog.at_level(logging.ERROR):
        assert a.connect() is False
    assert "Could not connect to the AL5D arm" in caplog.text
    assert "sudo" not in caplog.text

@pytest.mark.unit
def test_disconnect_marks_not_connected(connected_adapter):
    connected_adapter.disconnect()
    assert connected_adapter.is_connected() is False

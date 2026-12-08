"""Unit tests for Create2Adapter, with the serial port mocked (no robot needed)."""

from __future__ import annotations

import struct
import threading
import time
from unittest.mock import MagicMock

import pytest

from monorobot.hal.adapters.irobot_create2 import adapter as create2_module
from monorobot.hal.adapters.irobot_create2.adapter import (
    _DEFAULT_SENSOR_BYTES,
    _DEFAULT_SENSOR_IDS,
    COUNTS_PER_REV,
    DRIVE_STRAIGHT,
    MAX_WHEEL_SPEED_MM_S,
    MM_PER_COUNT,
    OI_MODE_FULL,
    OI_MODE_OFF,
    OI_MODE_PASSIVE,
    OI_MODE_SAFE,
    OP_DIGIT_LEDS_ASCII,
    OP_DRIVE,
    OP_DRIVE_DIRECT,
    OP_PLAY,
    OP_QUERY_LIST,
    OP_SAFE,
    OP_SONG,
    QUERY_TIMEOUT_S,
    SENSOR_BATTERY_CAPACITY,
    SENSOR_BATTERY_CHARGE,
    SENSOR_BUMPS_DROPS,
    SENSOR_CLIFF_FRONT_LEFT,
    SENSOR_CLIFF_FRONT_RIGHT,
    SENSOR_CLIFF_LEFT,
    SENSOR_CLIFF_RIGHT,
    SENSOR_CURRENT,
    SENSOR_LEFT_ENCODER,
    SENSOR_LIGHT_BUMPER,
    SENSOR_OI_MODE,
    SENSOR_RIGHT_ENCODER,
    SENSOR_VOLTAGE,
    SENSORS_FRESH_S,
    TELEMETRY_EXTRA_KEYS,
    WHEEL_DIAMETER_MM,
    WHEELBASE_MM,
    Create2Adapter,
    Create2Sensors,
    OIController,
    _clamp,
    encoder_delta,
    parse_sensors,
)
from monorobot.hal.protocol import TelemetryFrame
from monorobot.hal.safety import RobotCapabilities, SafetyMonitor

from .usb_fakes import pseudo_terminal

PORT = "/dev/cu.usbserial-NOT-OPENED"


@pytest.fixture
def adapter() -> Create2Adapter:
    return Create2Adapter(port=PORT, baud=115200)

@pytest.fixture
def connected_adapter() -> Create2Adapter:
    a = Create2Adapter(port=PORT, baud=115200)
    a._connected = True
    a._oi._serial = MagicMock()
    a._oi._serial.is_open = True
    a._sensors.oi_mode = OI_MODE_SAFE
    return a

def _sensor_reply(
    left_enc: int = 0, right_enc: int = 0, *, bumps_drops: int = 0, cliffs: bytes = bytes(4),
    mode: int = OI_MODE_SAFE, light_bumper: int = 0,
) -> bytes:
    reply = (
        bytes([bumps_drops]) + cliffs               # bumps/drops + 4 cliff sensors
        + struct.pack(">HhHH", 14500, -300, 1500, 2600)  # voltage, current, charge, capacity
        + bytes([mode])
        + struct.pack(">HH", left_enc, right_enc)
        + bytes([light_bumper])
    )
    assert len(reply) == _DEFAULT_SENSOR_BYTES
    return reply

class _ExclusivePort:
    is_open = True

    def __init__(self, reply: bytes) -> None:
        self.reply = reply
        self.awaiting_reply = False
        self.reading = threading.Event()
        self.interleaved = 0

    def reset_input_buffer(self) -> None:
        if self.awaiting_reply:
            self.interleaved += 1

    def write(self, data: bytes) -> None:
        if self.awaiting_reply:
            self.interleaved += 1
        self.awaiting_reply = data[0] == OP_QUERY_LIST

    def read(self, n: int) -> bytes:
        self.reading.set()
        time.sleep(0.05)
        self.awaiting_reply = False
        return self.reply[:n]


@pytest.mark.unit
def test_adapter_init_defaults(adapter):
    assert adapter._oi.port == PORT
    assert adapter._oi.baud == 115200
    assert adapter.is_connected() is False

@pytest.mark.unit
def test_the_port_has_no_default():
    """/dev/ttyUSB0 may be another device (a lidar's CP2102, say), so no port is opened on a guess."""
    import inspect

    for cls in (Create2Adapter, OIController):
        assert inspect.signature(cls).parameters["port"].default is inspect.Parameter.empty, cls.__name__
    with pytest.raises(TypeError, match="port"):
        Create2Adapter()  # type: ignore[call-arg]

@pytest.mark.unit
@pytest.mark.parametrize("port", [None, "", "   ", 0])
def test_a_port_that_names_none_is_refused_before_any_open(port, monkeypatch):
    import serial

    def opened(*_a, **_k):
        raise AssertionError("a serial port was opened")

    monkeypatch.setattr(serial, "Serial", opened)
    for build in (lambda: Create2Adapter(port=port), lambda: OIController(port)):
        with pytest.raises(ValueError, match=r"irobot_create2 (has no port set|got 0 as its port, not a name)\. "
                                             r"Give it its serial port"):
            build()

@pytest.mark.unit
def test_open_refuses_a_port_cleared_after_construction(monkeypatch):
    import serial

    def opened(*_a, **_k):
        raise AssertionError("a serial port was opened")

    monkeypatch.setattr(serial, "Serial", opened)
    oi = OIController(PORT)
    oi.port = ""
    with pytest.raises(ValueError, match="irobot_create2 has no port set"):
        oi.open()
    a = Create2Adapter(PORT)
    a._oi.port = None  # type: ignore[assignment]
    assert a.connect() is False
    assert a.is_connected() is False

@pytest.mark.unit
def test_capabilities_has_required_fields():
    caps = Create2Adapter.CAPABILITIES
    assert caps["dof"] == 0
    assert caps["max_base_speed_m_s"] == pytest.approx(0.5)
    assert caps["max_vyaw_rad_s"] == pytest.approx(4.25)
    assert caps["has_gripper"] is False
    assert caps["has_bumper"] is True
    assert caps["has_cliff_sensor"] is True
    assert caps["has_encoder"] is True

@pytest.mark.unit
def test_capabilities_integrate_with_safety_monitor():
    caps = RobotCapabilities.from_dict(Create2Adapter.CAPABILITIES)
    monitor = SafetyMonitor(caps)
    monitor.validate("move_base", {"vx": 0.3, "vy": 0.0, "vyaw": 1.0})

@pytest.mark.unit
def test_safety_rejects_excessive_speed():
    caps = RobotCapabilities.from_dict(Create2Adapter.CAPABILITIES)
    monitor = SafetyMonitor(caps)
    from monorobot.hal.safety import SafetyViolation
    with pytest.raises(SafetyViolation, match="Base speed"):
        monitor.validate("move_base", {"vx": 0.4, "vy": 0.4, "vyaw": 0.0})

@pytest.mark.unit
def test_capabilities_extras():
    extras = Create2Adapter.CAPABILITIES["extras"]
    assert "sensors" in extras
    assert "bumper" in extras["sensors"]
    assert "cliff" in extras["sensors"]
    assert "encoder" in extras["sensors"]
    assert "battery" in extras["sensors"]
    assert "light_bumper" in extras["sensors"]


@pytest.mark.unit
def test_physical_constants():
    assert MAX_WHEEL_SPEED_MM_S == 500
    assert WHEELBASE_MM == pytest.approx(235.0)
    assert WHEEL_DIAMETER_MM == pytest.approx(72.0)
    assert COUNTS_PER_REV == pytest.approx(508.8)
    assert MM_PER_COUNT == pytest.approx(0.4446, abs=0.001)
    assert DRIVE_STRAIGHT == 0x7FFF

@pytest.mark.unit
def test_oi_mode_constants():
    assert OI_MODE_OFF == 0
    assert OI_MODE_PASSIVE == 1
    assert OI_MODE_SAFE == 2
    assert OI_MODE_FULL == 3


@pytest.mark.unit
def test_oi_drive_direct_packs_correctly():
    oi = OIController(PORT)
    oi._serial = MagicMock()

    oi.drive_direct(200, -150)

    expected = bytes([OP_DRIVE_DIRECT]) + struct.pack(">hh", 200, -150)
    oi._serial.write.assert_called_once_with(expected)

@pytest.mark.unit
def test_oi_drive_direct_clamps():
    oi = OIController(PORT)
    oi._serial = MagicMock()

    oi.drive_direct(999, -999)

    expected = bytes([OP_DRIVE_DIRECT]) + struct.pack(">hh", 500, -500)
    oi._serial.write.assert_called_once_with(expected)

@pytest.mark.unit
def test_oi_drive_packs_correctly():
    oi = OIController(PORT)
    oi._serial = MagicMock()

    oi.drive(300, DRIVE_STRAIGHT)

    expected = bytes([OP_DRIVE]) + struct.pack(">hh", 300, DRIVE_STRAIGHT)
    oi._serial.write.assert_called_once_with(expected)

@pytest.mark.unit
def test_oi_stop_sends_zero_velocity():
    oi = OIController(PORT)
    oi._serial = MagicMock()

    oi.stop()

    expected = bytes([OP_DRIVE_DIRECT]) + struct.pack(">hh", 0, 0)
    oi._serial.write.assert_called_once_with(expected)

@pytest.mark.unit
def test_oi_query_sensors_sends_correct_command():
    oi = OIController(PORT)
    oi._serial = MagicMock()
    oi._serial.read.return_value = b"\x00" * 3

    ids = [SENSOR_BUMPS_DROPS, SENSOR_BATTERY_CHARGE]
    oi.query_sensors(ids)

    expected_cmd = bytes([OP_QUERY_LIST, 2, SENSOR_BUMPS_DROPS, SENSOR_BATTERY_CHARGE])
    oi._serial.write.assert_called_once_with(expected_cmd)
    oi._serial.read.assert_called_once_with(3)

@pytest.mark.unit
def test_oi_query_sensors_drops_stale_input_first():
    oi = OIController(PORT)
    oi._serial = MagicMock()
    oi._serial.read.return_value = b"\x00"

    oi.query_sensors([SENSOR_BUMPS_DROPS])

    assert [c[0] for c in oi._serial.method_calls] == ["reset_input_buffer", "write", "read"]

@pytest.mark.unit
def test_oi_is_open():
    oi = OIController(PORT)
    assert oi.is_open is False

    oi._serial = MagicMock()
    oi._serial.is_open = True
    assert oi.is_open is True

    oi._serial.is_open = False
    assert oi.is_open is False

@pytest.mark.unit
def test_oi_send_raises_if_not_open():
    oi = OIController(PORT)
    with pytest.raises(RuntimeError, match="Serial port not open"):
        oi._send(b"\x80")

@pytest.mark.unit
def test_oi_define_song():
    oi = OIController(PORT)
    oi._serial = MagicMock()

    oi.define_song(0, [(72, 16), (67, 32)])

    expected = bytes([OP_SONG, 0, 2, 72, 16, 67, 32])
    oi._serial.write.assert_called_once_with(expected)

@pytest.mark.unit
def test_oi_play_song():
    oi = OIController(PORT)
    oi._serial = MagicMock()

    oi.play_song(1)

    expected = bytes([OP_PLAY, 1])
    oi._serial.write.assert_called_once_with(expected)

@pytest.mark.unit
def test_oi_display_text():
    oi = OIController(PORT)
    oi._serial = MagicMock()

    oi.display_text("Hi")

    expected = bytes([OP_DIGIT_LEDS_ASCII]) + b"Hi  "
    oi._serial.write.assert_called_once_with(expected)


@pytest.mark.unit
def test_parse_bumps_drops():
    # bit0=bump_right, bit1=bump_left, bit2=wheeldrop_right, bit3=wheeldrop_left
    raw = bytes([0b00000111])
    sensors = parse_sensors(raw, [SENSOR_BUMPS_DROPS])

    assert sensors.bump_right is True
    assert sensors.bump_left is True
    assert sensors.wheel_drop_right is True
    assert sensors.wheel_drop_left is False

@pytest.mark.unit
def test_parse_cliff_sensors():
    raw = bytes([1, 0, 1, 0])
    ids = [SENSOR_CLIFF_LEFT, SENSOR_CLIFF_FRONT_LEFT,
           SENSOR_CLIFF_FRONT_RIGHT, SENSOR_CLIFF_RIGHT]
    sensors = parse_sensors(raw, ids)

    assert sensors.cliff_left is True
    assert sensors.cliff_front_left is False
    assert sensors.cliff_front_right is True
    assert sensors.cliff_right is False
    assert sensors.any_cliff is True

@pytest.mark.unit
def test_parse_battery():
    charge = struct.pack(">H", 1500)
    capacity = struct.pack(">H", 2600)
    raw = charge + capacity
    sensors = parse_sensors(raw, [SENSOR_BATTERY_CHARGE, SENSOR_BATTERY_CAPACITY])

    assert sensors.battery_charge_mah == 1500
    assert sensors.battery_capacity_mah == 2600
    assert sensors.battery_pct == pytest.approx(57.69, abs=0.1)

@pytest.mark.unit
def test_parse_voltage_current():
    voltage = struct.pack(">H", 14500)
    current = struct.pack(">h", -350)
    raw = voltage + current
    sensors = parse_sensors(raw, [SENSOR_VOLTAGE, SENSOR_CURRENT])

    assert sensors.voltage_mv == 14500
    assert sensors.voltage_v == pytest.approx(14.5)
    assert sensors.current_ma == -350

@pytest.mark.unit
def test_parse_encoders():
    left = struct.pack(">H", 12345)
    right = struct.pack(">H", 54321)
    raw = left + right
    sensors = parse_sensors(raw, [SENSOR_LEFT_ENCODER, SENSOR_RIGHT_ENCODER])

    assert sensors.left_encoder == 12345
    assert sensors.right_encoder == 54321

@pytest.mark.unit
def test_parse_oi_mode():
    raw = bytes([OI_MODE_SAFE])
    sensors = parse_sensors(raw, [SENSOR_OI_MODE])
    assert sensors.oi_mode == OI_MODE_SAFE

@pytest.mark.unit
def test_parse_light_bumper():
    raw = bytes([0xFF])
    sensors = parse_sensors(raw, [SENSOR_LIGHT_BUMPER])
    assert sensors.light_bumper == 0x3F

@pytest.mark.unit
def test_parse_empty_raw():
    sensors = parse_sensors(b"", [SENSOR_BUMPS_DROPS, SENSOR_BATTERY_CHARGE])
    assert sensors.bump_left is False
    assert sensors.battery_charge_mah == 0

@pytest.mark.unit
def test_battery_pct_zero_capacity():
    sensors = Create2Sensors()
    assert sensors.battery_pct == 0.0

@pytest.mark.unit
def test_any_bump_false_by_default():
    sensors = Create2Sensors()
    assert sensors.any_bump is False
    assert sensors.any_cliff is False


@pytest.mark.unit
def test_encoder_delta_normal():
    assert encoder_delta(1100, 1000) == 100

@pytest.mark.unit
def test_encoder_delta_backward():
    assert encoder_delta(900, 1000) == -100

@pytest.mark.unit
def test_encoder_delta_wrap_forward():
    assert encoder_delta(10, 65530) == 16

@pytest.mark.unit
def test_encoder_delta_wrap_backward():
    assert encoder_delta(65530, 10) == -16

@pytest.mark.unit
def test_encoder_delta_zero():
    assert encoder_delta(5000, 5000) == 0


@pytest.mark.unit
def test_clamp():
    assert _clamp(600, -500, 500) == 500
    assert _clamp(-600, -500, 500) == -500
    assert _clamp(200, -500, 500) == 200


@pytest.mark.unit
def test_move_base_forward(connected_adapter):
    connected_adapter.move_base(0.3, 0.0, 0.0)

    expected = bytes([OP_DRIVE_DIRECT]) + struct.pack(">hh", 300, 300)
    connected_adapter._oi._serial.write.assert_called_with(expected)

@pytest.mark.unit
def test_move_base_spin_ccw(connected_adapter):
    connected_adapter.move_base(0.0, 0.0, 1.0)

    half_wb = WHEELBASE_MM / 2.0
    right = int(1.0 * half_wb)
    left = int(-1.0 * half_wb)
    expected = bytes([OP_DRIVE_DIRECT]) + struct.pack(">hh", right, left)
    connected_adapter._oi._serial.write.assert_called_with(expected)

@pytest.mark.unit
def test_move_base_ignores_vy(connected_adapter):
    connected_adapter.move_base(0.2, 99.0, 0.0)

    expected = bytes([OP_DRIVE_DIRECT]) + struct.pack(">hh", 200, 200)
    connected_adapter._oi._serial.write.assert_called_with(expected)

@pytest.mark.unit
def test_stop_base(connected_adapter):
    connected_adapter.stop_base()

    expected = bytes([OP_DRIVE_DIRECT]) + struct.pack(">hh", 0, 0)
    connected_adapter._oi._serial.write.assert_called_with(expected)

@pytest.mark.unit
def test_emergency_stop(connected_adapter):
    connected_adapter.emergency_stop()

    expected = bytes([OP_DRIVE_DIRECT]) + struct.pack(">hh", 0, 0)
    connected_adapter._oi._serial.write.assert_called_with(expected)


@pytest.mark.unit
def test_move_base_raises_if_not_connected(adapter):
    with pytest.raises(RuntimeError, match="not connected"):
        adapter.move_base(0.5, 0.0, 0.0)

@pytest.mark.unit
def test_stop_base_raises_if_not_connected(adapter):
    with pytest.raises(RuntimeError, match="not connected"):
        adapter.stop_base()

@pytest.mark.unit
def test_read_sensors_raises_if_not_connected(adapter):
    with pytest.raises(RuntimeError, match="not connected"):
        adapter.read_sensors()


@pytest.mark.unit
def test_get_telemetry_returns_frame(connected_adapter):
    connected_adapter._oi._serial.read.return_value = b"\x00" * 20
    frame = connected_adapter.get_telemetry()
    assert isinstance(frame, TelemetryFrame)
    assert frame.robot == "irobot_create2"
    assert frame.joints == []
    assert frame.gripper == 0.0

@pytest.mark.unit
def test_get_joint_positions_empty(adapter):
    assert adapter.get_joint_positions() == []


@pytest.mark.unit
def test_odometry_reset():
    a = Create2Adapter(PORT)
    a._x, a._y, a._theta = 1.0, 2.0, 0.5
    a.reset_odometry()
    assert a.get_odometry() == (0.0, 0.0, 0.0)

@pytest.mark.unit
def test_odometry_counts_encoder_ticks(connected_adapter):
    connected_adapter._oi._serial.read.return_value = _sensor_reply(1000, 1000)
    connected_adapter.get_telemetry()
    connected_adapter._oi._serial.read.return_value = _sensor_reply(1100, 1100)
    frame = connected_adapter.get_telemetry()

    x, y, theta = connected_adapter.get_odometry()
    assert x == pytest.approx(100 * MM_PER_COUNT / 1000.0)
    assert (y, theta) == (pytest.approx(0.0), pytest.approx(0.0))
    assert frame.pose[0] == pytest.approx(x)

@pytest.mark.unit
def test_incomplete_sensor_reply_keeps_last_reading(connected_adapter):
    serial = connected_adapter._oi._serial
    serial.read.return_value = _sensor_reply(1000, 1000)
    connected_adapter.get_telemetry()

    serial.read.return_value = _sensor_reply(1000, 1000)[:12]  # cut off before the encoders
    frame = connected_adapter.get_telemetry()
    sensors = connected_adapter.read_sensors()

    assert connected_adapter.get_odometry() == (0.0, 0.0, 0.0)
    assert frame.pose[0] == 0.0
    assert sensors.left_encoder == 1000
    assert sensors.oi_mode == OI_MODE_SAFE
    assert frame.battery_pct == pytest.approx(1500 / 2600 * 100.0)

    serial.read.return_value = _sensor_reply(1100, 1100)
    connected_adapter.get_telemetry()
    assert connected_adapter.get_odometry()[0] == pytest.approx(100 * MM_PER_COUNT / 1000.0)

@pytest.mark.unit
def test_connect_with_incomplete_seed_reading_does_not_jump(monkeypatch):
    a = Create2Adapter(PORT)
    serial = MagicMock()
    serial.is_open = True
    monkeypatch.setattr(a._oi, "open", lambda: setattr(a._oi, "_serial", serial))
    serial.read.return_value = b""

    assert a.connect() is True
    serial.read.return_value = _sensor_reply(30000, 30000)
    a.get_telemetry()

    assert a.get_odometry() == (0.0, 0.0, 0.0)


@pytest.mark.unit
def test_rpc_call_waits_for_sensor_query_reply(connected_adapter):
    port = _ExclusivePort(_sensor_reply())
    connected_adapter._oi._serial = port
    poller = threading.Thread(target=connected_adapter.get_telemetry)
    poller.start()
    assert port.reading.wait(1.0)

    connected_adapter.move_base(0.1, 0.0, 0.0)
    poller.join()

    assert port.interleaved == 0

@pytest.mark.unit
def test_concurrent_telemetry_counts_each_delta_once(connected_adapter, monkeypatch):
    connected_adapter._prev_left_enc = connected_adapter._prev_right_enc = 1000
    connected_adapter._oi._serial.read.return_value = _sensor_reply(1100, 1100)
    real_delta = create2_module.encoder_delta

    def slow_delta(new: int, old: int) -> int:
        time.sleep(0.02)  # widen the gap between reading and storing the previous counts
        return real_delta(new, old)

    monkeypatch.setattr(create2_module, "encoder_delta", slow_delta)
    start = threading.Barrier(2)

    def poll() -> None:
        start.wait()
        connected_adapter.get_telemetry()

    threads = [threading.Thread(target=poll) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert connected_adapter.get_odometry()[0] == pytest.approx(100 * MM_PER_COUNT / 1000.0)

@pytest.mark.unit
def test_emergency_stop_not_blocked_by_navigate_to(connected_adapter):
    driving = threading.Event()
    connected_adapter._oi._serial.write.side_effect = lambda data: driving.set()
    mover = threading.Thread(target=connected_adapter.navigate_to, args=(0.05, 0.0))
    mover.start()
    try:
        assert driving.wait(1.0)
        t0 = time.monotonic()
        connected_adapter.emergency_stop()
        assert time.monotonic() - t0 < 0.2
    finally:
        mover.join()

@pytest.mark.unit
def test_emergency_stop_ends_navigate_to(connected_adapter):
    writes: list[bytes] = []
    driving = threading.Event()

    def write(data: bytes) -> None:
        writes.append(bytes(data))
        driving.set()

    connected_adapter._oi._serial.write.side_effect = write
    outcome: dict[str, bool] = {}
    mover = threading.Thread(
        target=lambda: outcome.update(result=connected_adapter.navigate_to(1.0, 0.0)),
        daemon=True,
    )
    mover.start()
    assert driving.wait(1.0)

    connected_adapter.emergency_stop()
    mover.join(timeout=1.0)

    assert not mover.is_alive(), "navigate_to() kept driving after the stop"
    assert outcome["result"] is False
    assert writes[-1] == bytes([OP_DRIVE_DIRECT]) + struct.pack(">hh", 0, 0)
    assert writes.count(writes[-1]) == 1, "a stop command went out before the e-stop's"


@pytest.mark.unit
def test_check_mode_reversion_re_enters_safe(connected_adapter):
    connected_adapter._sensors.oi_mode = OI_MODE_PASSIVE

    connected_adapter._check_mode_reversion()

    expected = bytes([OP_SAFE])
    connected_adapter._oi._serial.write.assert_called_with(expected)

@pytest.mark.unit
def test_check_mode_reversion_noop_in_safe(connected_adapter):
    connected_adapter._sensors.oi_mode = OI_MODE_SAFE
    connected_adapter._oi._serial.reset_mock()

    connected_adapter._check_mode_reversion()

    connected_adapter._oi._serial.write.assert_not_called()


@pytest.mark.unit
def test_registry_knows_create2():
    from monorobot.hal.registry import _ADAPTER_MAP, PORT_REGISTRY
    assert "irobot_create2" in _ADAPTER_MAP
    assert "irobot_create2" in PORT_REGISTRY
    assert PORT_REGISTRY["irobot_create2"] == (5569, 5570)


def _query_writes(serial: MagicMock) -> list[bytes]:
    return [bytes(c.args[0]) for c in serial.write.call_args_list]


@pytest.mark.unit
def test_get_sensors_gives_the_safety_sensors_as_plain_values(connected_adapter):
    connected_adapter._oi._serial.read.return_value = _sensor_reply(
        bumps_drops=0x02 | 0x04, cliffs=bytes([0, 0, 1, 0]), mode=OI_MODE_PASSIVE, light_bumper=0b100101,
    )
    readings = connected_adapter.get_sensors()

    assert readings == {
        "bump_left": True, "bump_right": False,
        "cliff_left": False, "cliff_front_left": False, "cliff_front_right": True, "cliff_right": False,
        "wheel_drop_left": False, "wheel_drop_right": True,
        "light_bumper": 0b100101, "oi_mode": OI_MODE_PASSIVE,
        "any_bump": True, "any_cliff": True, "any_wheel_drop": True,
        "age_s": readings["age_s"],
    }
    assert 0.0 <= readings["age_s"] < 1.0


@pytest.mark.unit
def test_get_sensors_crosses_the_robot_process_boundary(connected_adapter):
    from monorobot.hal.rpc_protocol import Response, decode_response, encode_response

    connected_adapter._oi._serial.read.return_value = _sensor_reply(bumps_drops=0x01)
    readings = connected_adapter.get_sensors()

    decoded = decode_response(encode_response(Response(id=1, ok=True, result=readings)))
    assert decoded.result == readings
    with pytest.raises(TypeError):
        encode_response(Response(id=2, ok=True, result=connected_adapter.read_sensors()))


@pytest.mark.unit
def test_get_sensors_reads_no_port_after_a_recent_poll(connected_adapter):
    serial = connected_adapter._oi._serial
    serial.read.return_value = _sensor_reply(bumps_drops=0x01)
    connected_adapter.get_telemetry()
    serial.reset_mock()

    readings = connected_adapter.get_sensors()

    assert readings["bump_right"] is True
    serial.write.assert_not_called()
    serial.read.assert_not_called()


@pytest.mark.unit
def test_get_sensors_polls_once_when_nothing_polled_lately(connected_adapter):
    serial = connected_adapter._oi._serial
    serial.read.return_value = _sensor_reply(1000, 1000)
    connected_adapter._polled_at = time.monotonic() - 10 * SENSORS_FRESH_S

    connected_adapter.get_sensors()
    connected_adapter.get_sensors()

    queries = [w for w in _query_writes(serial) if w[0] == OP_QUERY_LIST]
    assert queries == [bytes([OP_QUERY_LIST, len(_DEFAULT_SENSOR_IDS)] + _DEFAULT_SENSOR_IDS)]


@pytest.mark.unit
def test_get_sensors_on_a_silent_port_keeps_the_last_reading_and_its_age(connected_adapter):
    serial = connected_adapter._oi._serial
    serial.read.return_value = _sensor_reply(bumps_drops=0x02)
    first = connected_adapter.get_sensors()
    serial.read.return_value = b""
    connected_adapter._polled_at = time.monotonic() - 10 * SENSORS_FRESH_S
    connected_adapter._sensors_at = time.monotonic() - 3.0
    serial.reset_mock()

    stale = [connected_adapter.get_sensors() for _ in range(5)]

    assert first["bump_left"] is True and all(r["bump_left"] is True for r in stale)
    assert all(r["age_s"] >= 3.0 for r in stale)
    assert serial.write.call_count == 1, "a silent port was queried again within SENSORS_FRESH_S"


@pytest.mark.unit
def test_get_sensors_before_any_complete_reading_has_no_age(connected_adapter):
    connected_adapter._oi._serial.read.return_value = b""
    assert connected_adapter.get_sensors()["age_s"] is None


@pytest.mark.unit
def test_get_sensors_never_drives_or_changes_the_mode(connected_adapter):
    serial = connected_adapter._oi._serial
    serial.read.return_value = _sensor_reply(cliffs=bytes([1, 0, 0, 0]), mode=OI_MODE_PASSIVE)

    for _ in range(3):
        connected_adapter._polled_at = None
        connected_adapter.get_sensors()

    assert {w[0] for w in _query_writes(serial)} == {OP_QUERY_LIST}


@pytest.mark.unit
def test_get_sensors_raises_if_not_connected(adapter):
    with pytest.raises(RuntimeError, match="not connected"):
        adapter.get_sensors()


@pytest.mark.unit
def test_get_sensors_is_a_read_the_driver_answers_after_a_stop():
    from monorobot.hal.proxy import _discover_rpc_methods
    from monorobot.hal.safety import CHECKED_METHODS
    from monorobot.hal.subprocess_entry import _runs_after_latch, _runs_after_stop

    assert "get_sensors" in _discover_rpc_methods(Create2Adapter)
    assert _runs_after_stop("get_sensors") and _runs_after_latch("get_sensors")
    assert "get_sensors" not in CHECKED_METHODS


@pytest.mark.unit
def test_emergency_stop_does_not_wait_for_get_sensors(connected_adapter, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    real = create2_module.safety_readings

    def slow(sensors):
        entered.set()
        release.wait(2.0)
        return real(sensors)

    monkeypatch.setattr(create2_module, "safety_readings", slow)
    connected_adapter._polled_at = time.monotonic()
    reader = threading.Thread(target=connected_adapter.get_sensors)
    reader.start()
    try:
        assert entered.wait(1.0)
        t0 = time.monotonic()
        connected_adapter.emergency_stop()
        assert time.monotonic() - t0 < 0.2
        connected_adapter._oi._serial.write.assert_called_with(bytes([OP_DRIVE_DIRECT]) + struct.pack(">hh", 0, 0))
    finally:
        release.set()
        reader.join()


@pytest.mark.unit
def test_telemetry_extra_carries_the_safety_sensors(connected_adapter):
    from monorobot.serve.run_streams import clean_extra

    connected_adapter._oi._serial.read.return_value = _sensor_reply(
        bumps_drops=0x01 | 0x08, cliffs=bytes([1, 0, 0, 0]), light_bumper=6,
    )
    frame = connected_adapter.get_telemetry()

    age = frame.extra.pop("sensors_age_s")
    assert frame.extra == {
        "bump_left": 0.0, "bump_right": 1.0,
        "cliff_left": 1.0, "cliff_front_left": 0.0, "cliff_front_right": 0.0, "cliff_right": 0.0,
        "wheel_drop_left": 1.0, "wheel_drop_right": 0.0,
        "light_bumper": 6.0, "oi_mode": float(OI_MODE_SAFE),
    }
    assert tuple(frame.extra) == TELEMETRY_EXTRA_KEYS and 0.0 <= age < 0.5
    assert clean_extra(frame.model_dump()["extra"]) == frame.extra


@pytest.mark.unit
def test_telemetry_extra_repeats_the_last_reading_after_a_short_one(connected_adapter):
    serial = connected_adapter._oi._serial
    serial.read.return_value = _sensor_reply(bumps_drops=0x02)
    connected_adapter.get_telemetry()
    serial.read.return_value = _sensor_reply(bumps_drops=0x00)[:6]

    assert connected_adapter.get_telemetry().extra["bump_left"] == 1.0


@pytest.mark.unit
def test_telemetry_extra_says_how_old_the_readings_are(connected_adapter):
    serial = connected_adapter._oi._serial
    serial.read.return_value = _sensor_reply(bumps_drops=0x02)
    assert connected_adapter.get_telemetry().extra["sensors_age_s"] < 0.5
    connected_adapter._sensors_at -= 3.0
    serial.read.return_value = b""
    extra = connected_adapter.get_telemetry().extra
    assert extra["sensors_age_s"] >= 3.0 and extra["bump_left"] == 1.0


@pytest.mark.unit
def test_telemetry_extra_has_no_age_before_any_reading(connected_adapter):
    connected_adapter._oi._serial.read.return_value = b""
    assert "sensors_age_s" not in connected_adapter.get_telemetry().extra


@pytest.mark.unit
def test_get_sensors_adds_no_poll_behind_one_that_waited_out_its_timeout(connected_adapter):
    reads: list[float] = []
    reading = threading.Event()

    def silent(n: int) -> bytes:
        reads.append(time.monotonic())
        reading.set()
        time.sleep(2 * SENSORS_FRESH_S)
        return b""

    connected_adapter._oi._serial.read.side_effect = silent
    poller = threading.Thread(target=connected_adapter.get_telemetry)
    poller.start()
    assert reading.wait(1.0)
    connected_adapter.get_sensors()
    poller.join()
    assert len(reads) == 1


@pytest.mark.unit
def test_the_port_waits_for_a_sensor_reply_at_most_the_query_timeout(monkeypatch):
    opened: dict = {}

    def fake_serial(*args, **kwargs):
        opened.update(kwargs)
        port = MagicMock()
        port.is_open = True
        return port

    import serial

    monkeypatch.setattr(serial, "Serial", fake_serial)
    monkeypatch.setattr(create2_module.time, "sleep", lambda s: None)
    controller = OIController(PORT)
    controller.open()
    assert opened["timeout"] == QUERY_TIMEOUT_S <= 0.1


@pytest.mark.unit
def test_a_stop_waits_at_most_the_query_timeout_behind_a_robot_that_doesnt_answer():
    """On a real tty with nothing behind it, pyserial waits out its timeout: the stop goes right after."""
    with pseudo_terminal() as tty:
        adapter = Create2Adapter(port=tty)
        adapter._oi.open()
        adapter._connected = True
        try:
            reader = threading.Thread(target=adapter.get_sensors)
            adapter._polled_at = None
            reader.start()
            time.sleep(0.02)
            t0 = time.monotonic()
            adapter.emergency_stop()
            waited = time.monotonic() - t0
            reader.join()
        finally:
            adapter._oi.close()
    assert waited < 0.25, f"the stop waited {waited:.2f} s behind a sensor read"

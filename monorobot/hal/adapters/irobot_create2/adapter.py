"""iRobot Create 2 mobile-base adapter over the Open Interface (OI) serial protocol.

The link is 115200 baud 8N1 and needs firmware 3.2.6 or later. Multi-byte values are big-endian.
Start enters Passive mode, which sleeps after 5 min idle. Safe mode drops back to Passive on a cliff,
wheel-drop or charger event and does not stop on a bump. Full mode has no safety cutoffs and can
deeply discharge the battery.
"""

from __future__ import annotations

import logging
import math
import struct
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from monorobot.hal.base import LocomotionMixin, RobotBase, required_port
from monorobot.hal.protocol import TelemetryFrame

logger = logging.getLogger(__name__)

ROBOT = "irobot_create2"

OP_START = 128
OP_SAFE = 131
OP_FULL = 132
OP_DRIVE = 137
OP_SONG = 140
OP_PLAY = 141
OP_DRIVE_DIRECT = 145
OP_QUERY_LIST = 149
OP_DIGIT_LEDS_ASCII = 164
OP_STOP = 173

SENSOR_BUMPS_DROPS = 7
SENSOR_CLIFF_LEFT = 9
SENSOR_CLIFF_FRONT_LEFT = 10
SENSOR_CLIFF_FRONT_RIGHT = 11
SENSOR_CLIFF_RIGHT = 12
SENSOR_VOLTAGE = 22
SENSOR_CURRENT = 23
SENSOR_BATTERY_CHARGE = 25
SENSOR_BATTERY_CAPACITY = 26
SENSOR_OI_MODE = 35
SENSOR_LEFT_ENCODER = 43
SENSOR_RIGHT_ENCODER = 44
SENSOR_LIGHT_BUMPER = 45

_SENSOR_SIZES: dict[int, int] = {
    SENSOR_BUMPS_DROPS: 1,
    SENSOR_CLIFF_LEFT: 1,
    SENSOR_CLIFF_FRONT_LEFT: 1,
    SENSOR_CLIFF_FRONT_RIGHT: 1,
    SENSOR_CLIFF_RIGHT: 1,
    SENSOR_VOLTAGE: 2,
    SENSOR_CURRENT: 2,
    SENSOR_BATTERY_CHARGE: 2,
    SENSOR_BATTERY_CAPACITY: 2,
    SENSOR_OI_MODE: 1,
    SENSOR_LEFT_ENCODER: 2,
    SENSOR_RIGHT_ENCODER: 2,
    SENSOR_LIGHT_BUMPER: 1,
}

MAX_WHEEL_SPEED_MM_S = 500
WHEELBASE_MM = 235.0
WHEEL_DIAMETER_MM = 72.0
COUNTS_PER_REV = 508.8
MM_PER_COUNT = (WHEEL_DIAMETER_MM * 3.14159265) / COUNTS_PER_REV
DRIVE_STRAIGHT = 0x7FFF

OI_MODE_OFF = 0
OI_MODE_PASSIVE = 1
OI_MODE_SAFE = 2
OI_MODE_FULL = 3

QUERY_TIMEOUT_S = 0.1
"""A stop waits behind a sensor read at most this long. A live robot replies within the FTDI
cable's 16 ms latency timer."""


class OIController:
    """Byte-level Open Interface serial controller. Each transaction holds the port alone."""

    def __init__(self, port: str, baud: int = 115200) -> None:
        self.port = required_port(port, ROBOT)
        self.baud = baud
        self._serial: Any = None
        self._lock = threading.RLock()

    @property
    def is_open(self) -> bool:
        return self._serial is not None and self._serial.is_open

    @contextmanager
    def locked(self) -> Iterator[None]:
        """Hold the port across several sends."""
        with self._lock:
            yield

    def open(self) -> None:
        port = required_port(self.port, ROBOT)
        import serial
        with self._lock:
            self._serial = serial.Serial(
                port, self.baud, timeout=QUERY_TIMEOUT_S,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE,
                bytesize=serial.EIGHTBITS,
                xonxoff=False, rtscts=False, dsrdtr=False,
            )
            time.sleep(0.5)  # wait for Create 2 to wake up
            self._serial.reset_input_buffer()
            self._send(bytes([OP_START]))
            time.sleep(0.1)  # OI spec: 100 ms after Start

    def close(self) -> None:
        with self._lock:
            if self._serial is not None:
                try:
                    self._send(bytes([OP_STOP]))
                except Exception:
                    pass
                self._serial.close()
                self._serial = None

    def enter_safe_mode(self) -> None:
        with self._lock:
            self._send(bytes([OP_SAFE]))
            time.sleep(0.02)  # OI spec: 20 ms after a mode change
            if self._serial is not None:
                self._serial.reset_input_buffer()

    def drive_direct(self, right_mm_s: int, left_mm_s: int) -> None:
        right_mm_s = _clamp(right_mm_s, -MAX_WHEEL_SPEED_MM_S, MAX_WHEEL_SPEED_MM_S)
        left_mm_s = _clamp(left_mm_s, -MAX_WHEEL_SPEED_MM_S, MAX_WHEEL_SPEED_MM_S)
        data = struct.pack(">hh", right_mm_s, left_mm_s)
        self._send(bytes([OP_DRIVE_DIRECT]) + data)

    def drive(self, velocity_mm_s: int, radius_mm: int) -> None:
        """``radius_mm`` is -2000 to 2000, ``DRIVE_STRAIGHT``, or -1 or 1 to spin clockwise or counter-clockwise."""
        velocity_mm_s = _clamp(velocity_mm_s, -MAX_WHEEL_SPEED_MM_S, MAX_WHEEL_SPEED_MM_S)
        data = struct.pack(">hh", velocity_mm_s, radius_mm)
        self._send(bytes([OP_DRIVE]) + data)

    def stop(self) -> None:
        self.drive_direct(0, 0)

    def query_sensors(self, packet_ids: list[int]) -> bytes:
        """Return the raw reply in request order, shorter than requested after a short read."""
        n = len(packet_ids)
        cmd = bytes([OP_QUERY_LIST, n] + packet_ids)
        expected = sum(_SENSOR_SIZES.get(pid, 0) for pid in packet_ids)
        with self._lock:
            if self._serial is not None:
                # Bytes that arrived late after an earlier short read would shift this reply.
                self._serial.reset_input_buffer()
            self._send(cmd)
            return self._read(expected)

    def define_song(self, song_num: int, notes: list[tuple[int, int]]) -> None:
        """Store up to 16 ``(midi_note, duration)`` pairs in slot 0 to 3: MIDI note 31 to 127, duration in 1/64 s."""
        notes = notes[:16]
        n = len(notes)
        data = bytes([OP_SONG, song_num, n])
        for note, dur in notes:
            data += bytes([note, dur])
        self._send(data)

    def play_song(self, song_num: int) -> None:
        self._send(bytes([OP_PLAY, song_num]))

    def display_text(self, text: str) -> None:
        """The 7-segment display takes four ASCII characters, codes 32 to 126."""
        text = text[:4].ljust(4)
        data = bytes([OP_DIGIT_LEDS_ASCII]) + text.encode("ascii")
        self._send(data)

    def _send(self, data: bytes) -> None:
        with self._lock:
            if self._serial is None:
                raise RuntimeError("Serial port not open")
            self._serial.write(data)

    def _read(self, n: int) -> bytes:
        if self._serial is None:
            raise RuntimeError("Serial port not open")
        data = self._serial.read(n)
        if len(data) < n:
            logger.warning(f"Short read: expected {n} bytes, got {len(data)}")
        return data


class Create2Sensors:
    """Parsed sensor data.

    ``current_ma`` is positive while charging, encoder counts are unsigned 16-bit and wrap, and
    ``light_bumper`` is a 6-bit mask of the proximity sensors.
    """

    def __init__(self) -> None:
        self.bump_left: bool = False
        self.bump_right: bool = False
        self.wheel_drop_left: bool = False
        self.wheel_drop_right: bool = False
        self.cliff_left: bool = False
        self.cliff_front_left: bool = False
        self.cliff_front_right: bool = False
        self.cliff_right: bool = False
        self.voltage_mv: int = 0
        self.current_ma: int = 0
        self.battery_charge_mah: int = 0
        self.battery_capacity_mah: int = 0
        self.oi_mode: int = OI_MODE_OFF
        self.left_encoder: int = 0
        self.right_encoder: int = 0
        self.light_bumper: int = 0

    @property
    def any_cliff(self) -> bool:
        return (self.cliff_left or self.cliff_front_left
                or self.cliff_front_right or self.cliff_right)

    @property
    def any_bump(self) -> bool:
        return self.bump_left or self.bump_right

    @property
    def battery_pct(self) -> float:
        if self.battery_capacity_mah == 0:
            return 0.0
        return self.battery_charge_mah / self.battery_capacity_mah * 100.0

    @property
    def voltage_v(self) -> float:
        return self.voltage_mv / 1000.0

def parse_sensors(raw: bytes, packet_ids: list[int]) -> Create2Sensors:
    sensors = Create2Sensors()
    offset = 0

    for pid in packet_ids:
        size = _SENSOR_SIZES.get(pid, 0)
        chunk = raw[offset:offset + size]
        offset += size

        if len(chunk) < size:
            continue

        if pid == SENSOR_BUMPS_DROPS:
            byte = chunk[0]
            sensors.bump_right = bool(byte & 0x01)
            sensors.bump_left = bool(byte & 0x02)
            sensors.wheel_drop_right = bool(byte & 0x04)
            sensors.wheel_drop_left = bool(byte & 0x08)
        elif pid == SENSOR_CLIFF_LEFT:
            sensors.cliff_left = bool(chunk[0])
        elif pid == SENSOR_CLIFF_FRONT_LEFT:
            sensors.cliff_front_left = bool(chunk[0])
        elif pid == SENSOR_CLIFF_FRONT_RIGHT:
            sensors.cliff_front_right = bool(chunk[0])
        elif pid == SENSOR_CLIFF_RIGHT:
            sensors.cliff_right = bool(chunk[0])
        elif pid == SENSOR_VOLTAGE:
            sensors.voltage_mv = struct.unpack(">H", chunk)[0]
        elif pid == SENSOR_CURRENT:
            sensors.current_ma = struct.unpack(">h", chunk)[0]
        elif pid == SENSOR_BATTERY_CHARGE:
            sensors.battery_charge_mah = struct.unpack(">H", chunk)[0]
        elif pid == SENSOR_BATTERY_CAPACITY:
            sensors.battery_capacity_mah = struct.unpack(">H", chunk)[0]
        elif pid == SENSOR_OI_MODE:
            sensors.oi_mode = chunk[0]
        elif pid == SENSOR_LEFT_ENCODER:
            sensors.left_encoder = struct.unpack(">H", chunk)[0]
        elif pid == SENSOR_RIGHT_ENCODER:
            sensors.right_encoder = struct.unpack(">H", chunk)[0]
        elif pid == SENSOR_LIGHT_BUMPER:
            sensors.light_bumper = chunk[0] & 0x3F

    return sensors

def _clamp(val: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, val))

def encoder_delta(new: int, old: int) -> int:
    diff = new - old
    if diff > 32767:
        diff -= 65536
    elif diff < -32767:
        diff += 65536
    return diff

_DEFAULT_SENSOR_IDS: list[int] = [
    SENSOR_BUMPS_DROPS,
    SENSOR_CLIFF_LEFT,
    SENSOR_CLIFF_FRONT_LEFT,
    SENSOR_CLIFF_FRONT_RIGHT,
    SENSOR_CLIFF_RIGHT,
    SENSOR_VOLTAGE,
    SENSOR_CURRENT,
    SENSOR_BATTERY_CHARGE,
    SENSOR_BATTERY_CAPACITY,
    SENSOR_OI_MODE,
    SENSOR_LEFT_ENCODER,
    SENSOR_RIGHT_ENCODER,
    SENSOR_LIGHT_BUMPER,
]

_DEFAULT_SENSOR_BYTES = sum(_SENSOR_SIZES[pid] for pid in _DEFAULT_SENSOR_IDS)

SENSORS_FRESH_S = 0.25

def safety_readings(sensors: Create2Sensors) -> dict[str, bool | int]:
    return {
        "bump_left": sensors.bump_left,
        "bump_right": sensors.bump_right,
        "cliff_left": sensors.cliff_left,
        "cliff_front_left": sensors.cliff_front_left,
        "cliff_front_right": sensors.cliff_front_right,
        "cliff_right": sensors.cliff_right,
        "wheel_drop_left": sensors.wheel_drop_left,
        "wheel_drop_right": sensors.wheel_drop_right,
        "light_bumper": sensors.light_bumper,
        "oi_mode": sensors.oi_mode,
        "any_bump": sensors.any_bump,
        "any_cliff": sensors.any_cliff,
        "any_wheel_drop": sensors.wheel_drop_left or sensors.wheel_drop_right,
    }

TELEMETRY_EXTRA_KEYS: tuple[str, ...] = (
    "bump_left", "bump_right", "cliff_left", "cliff_front_left", "cliff_front_right", "cliff_right",
    "wheel_drop_left", "wheel_drop_right", "light_bumper", "oi_mode",
)


class Create2Adapter(RobotBase, LocomotionMixin):
    """HAL adapter for the iRobot Create 2: locomotion only, in Safe mode.

    A bump stops nothing: an app reads the bumpers with ``get_sensors()``. Odometry is dead-reckoned
    from the wheel encoders.
    """

    CAPABILITIES: dict[str, Any] = {
        "dof": 0,
        "max_reach_m": 0.0,
        "max_base_speed_m_s": 0.5,
        "max_vyaw_rad_s": 4.25,              # 2 * 500 / 235 ≈ 4.26 rad/s
        "has_gripper": False,
        "has_bumper": True,
        "has_cliff_sensor": True,
        "has_encoder": True,
        "extras": {
            "sensors": [
                "bumper", "cliff", "light_bumper", "encoder",
                "battery", "voltage", "current",
            ],
        },
    }

    def __init__(self, port: str, baud: int = 115200) -> None:
        """``port`` is the cable's serial port, opened by ``connect()``.

        It is ``/dev/cu.usbserial-<id>`` on macOS and the cable's ``/dev/serial/by-id/`` name on Linux.
        """
        super().__init__()
        self._oi = OIController(port=port, baud=baud)
        self._connected = False
        self._sensors = Create2Sensors()
        self._polled_at: float | None = None
        self._sensors_at: float | None = None
        # A sensor poll and its odometry update are one step under this lock. Never held across a motion.
        self._state_lock = threading.Lock()

        self._stop_count = 0

        self._prev_left_enc: int | None = None
        self._prev_right_enc: int | None = None
        self._x: float = 0.0
        self._y: float = 0.0
        self._theta: float = 0.0

    def _do_connect(self) -> bool:
        try:
            self._oi.open()
            self._oi.enter_safe_mode()
            with self._state_lock:
                self._prev_left_enc = self._prev_right_enc = None
                if self._poll_sensors():
                    self._update_odometry()
            self._connected = True
            logger.info(f"Create 2 connected on {self._oi.port}")
            return True
        except Exception as e:
            logger.error(f"Create 2 connection failed: {e}")
            self._connected = False
            return False

    def _do_disconnect(self) -> None:
        try:
            self._oi.stop()
        except Exception:
            pass
        self._oi.close()
        self._connected = False
        logger.info("Create 2 disconnected")

    def emergency_stop(self) -> None:
        """Stop both wheels. Safe to call from another thread: a running ``navigate_to()`` then returns False."""
        # Before waiting for the port, so a running navigate_to() sees it at once.
        self._stop_count += 1
        try:
            self._oi.stop()
            logger.warning("EMERGENCY STOP: Create 2 wheels stopped")
        except Exception as e:
            logger.error(f"Emergency stop failed: {e}")

    def is_connected(self) -> bool:
        return self._connected

    def get_joint_positions(self) -> list[float]:
        return []

    def get_telemetry(self) -> TelemetryFrame:
        """Poll sensors, update odometry and return a frame whose pose comes from odometry.

        ``extra`` carries ``TELEMETRY_EXTRA_KEYS`` as floats, and ``sensors_age_s`` once a complete reading
        exists. After an incomplete sensor reply the frame repeats the last good reading.
        """
        with self._state_lock:
            if self._poll_sensors():
                self._update_odometry()
            x, y = self._x, self._y
            battery_pct = self._sensors.battery_pct
            readings = safety_readings(self._sensors)
            at = self._sensors_at
        extra = {key: float(readings[key]) for key in TELEMETRY_EXTRA_KEYS}
        if at is not None:
            extra["sensors_age_s"] = max(0.0, time.monotonic() - at)
        return TelemetryFrame(
            ts=time.time(),
            robot="irobot_create2",
            joints=[],
            pose=[x, y, 0.0, 0.0, 0.0, 0.0, 1.0],
            gripper=0.0,
            is_moving=False,
            base_velocity=[0.0, 0.0, 0.0],
            battery_pct=battery_pct,
            extra=extra,
        )

    def move_base(self, vx: float, vy: float, vyaw: float) -> None:
        """``vy`` is ignored: the base is a differential drive."""
        self._ensure_connected()
        self._check_mode_reversion()

        vx_mm = vx * 1000.0
        half_wb = WHEELBASE_MM / 2.0
        right_mm_s = int(vx_mm + vyaw * half_wb)
        left_mm_s = int(vx_mm - vyaw * half_wb)

        self._oi.drive_direct(right_mm_s, left_mm_s)
        logger.debug(f"DriveDirect(R={right_mm_s}, L={left_mm_s})")

    def navigate_to(self, x: float, y: float, theta: float = 0.0) -> bool:
        """Open-loop: turn toward (x, y) metres at 1 rad/s, then drive there at up to 0.2 m/s.

        ``theta`` is ignored. Returns False if ``emergency_stop()`` is called during the move.
        """
        self._ensure_connected()
        stop_count = self._stop_count

        distance = math.hypot(x, y)
        if distance < 0.02:
            return True

        heading = math.atan2(y, x)
        if abs(heading) > 0.05:
            turn_speed = 1.0 if heading > 0 else -1.0
            turn_time = abs(heading) / abs(turn_speed)
            end = time.time() + turn_time
            while time.time() < end:
                if not self._drive_unless_stopped(stop_count, 0.0, turn_speed):
                    return False
                time.sleep(0.05)

        speed = min(0.2, distance)
        drive_time = distance / speed
        end = time.time() + drive_time
        while time.time() < end:
            if not self._drive_unless_stopped(stop_count, speed, 0.0):
                return False
            time.sleep(0.05)

        self.stop_base()
        return True

    def stop_base(self) -> None:
        self._ensure_connected()
        self._oi.stop()
        logger.info("Create 2 base stopped")

    def read_sensors(self) -> Create2Sensors:
        """Poll and return the sensors. The result cannot cross processes: with ``isolate: true`` use ``get_sensors()``.

        After an incomplete sensor reply this returns the last good reading.
        """
        self._ensure_connected()
        with self._state_lock:
            self._poll_sensors()
            return self._sensors

    def get_sensors(self) -> dict[str, Any]:
        """The bumpers, cliffs, wheel drops, light bumper mask and OI mode as plain values, plus ``age_s``.

        ``age_s`` is the seconds since the reading was taken, None before the first complete one.
        Read only: it never drives or changes the OI mode, and it reads the port only when no poll
        was tried for ``SENSORS_FRESH_S``. With ``isolate: true`` it waits behind a running
        ``navigate_to()``: to watch the bumpers during a move, read ``get_latest_telemetry()["extra"]``.
        """
        self._ensure_connected()
        with self._state_lock:
            if self._polled_at is None or time.monotonic() - self._polled_at > SENSORS_FRESH_S:
                if self._poll_sensors():
                    self._update_odometry()
            readings: dict[str, Any] = dict(safety_readings(self._sensors))
            at = self._sensors_at
        readings["age_s"] = None if at is None else max(0.0, time.monotonic() - at)
        return readings

    def get_odometry(self) -> tuple[float, float, float]:
        """The dead-reckoned pose ``(x_m, y_m, theta_rad)``."""
        with self._state_lock:
            return (self._x, self._y, self._theta)

    def reset_odometry(self) -> None:
        with self._state_lock:
            self._x = 0.0
            self._y = 0.0
            self._theta = 0.0

    def beep(self) -> None:
        """Play a short beep. Uses song slot 0."""
        self._ensure_connected()
        self._oi.define_song(0, [(72, 16)])  # C5, 0.25s
        time.sleep(0.05)
        self._oi.play_song(0)

    def play_notes(self, notes: list[tuple[int, int]], song_slot: int = 1) -> None:
        """Define and play up to 16 ``(midi_note, duration)`` pairs: MIDI note 31 to 127 (60 is C4), duration in 1/64 s.

        ``song_slot`` is 0 to 3; ``beep()`` uses slot 0.
        """
        self._ensure_connected()
        self._oi.define_song(song_slot, notes)
        time.sleep(0.05)
        self._oi.play_song(song_slot)

    def display(self, text: str) -> None:
        """Show up to 4 ASCII characters on the 7-segment display."""
        self._ensure_connected()
        self._oi.display_text(text)

    def _ensure_connected(self) -> None:
        if not self._connected:
            raise RuntimeError("Create 2 adapter not connected. Call connect() first.")

    def _drive_unless_stopped(self, stop_count: int, vx: float, vyaw: float) -> bool:
        """Check for a stop and send the drive command as one serial step, so no drive command follows a stop."""
        with self._oi.locked():
            if self._stop_count != stop_count:
                return False
            self.move_base(vx, 0.0, vyaw)
        return True

    def _check_mode_reversion(self) -> None:
        if self._sensors.oi_mode == OI_MODE_PASSIVE:
            logger.info("OI mode reverted to Passive (cliff/bump event), re-entering Safe")
            self._oi.enter_safe_mode()

    def _poll_sensors(self) -> bool:
        """True if a complete reading replaced the last one. Call with ``_state_lock`` held.

        An incomplete reply is dropped: a zeroed encoder would make odometry jump.
        """
        try:
            raw = self._oi.query_sensors(_DEFAULT_SENSOR_IDS)
        except Exception as e:
            logger.warning(f"Sensor poll failed: {e}")
            return False
        finally:
            # A poll that timed out still counts as tried, so get_sensors() does not add another.
            self._polled_at = time.monotonic()
        if len(raw) < _DEFAULT_SENSOR_BYTES:
            logger.debug(
                f"Incomplete sensor reply ({len(raw)} of {_DEFAULT_SENSOR_BYTES} bytes), "
                "keeping the last reading"
            )
            return False
        self._sensors = parse_sensors(raw, _DEFAULT_SENSOR_IDS)
        self._sensors_at = time.monotonic()
        return True

    def _update_odometry(self) -> None:
        """Call with ``_state_lock`` held, right after a successful ``_poll_sensors()``."""
        if self._prev_left_enc is None or self._prev_right_enc is None:
            self._prev_left_enc = self._sensors.left_encoder
            self._prev_right_enc = self._sensors.right_encoder
            return

        dl = encoder_delta(self._sensors.left_encoder, self._prev_left_enc) * MM_PER_COUNT
        dr = encoder_delta(self._sensors.right_encoder, self._prev_right_enc) * MM_PER_COUNT

        self._prev_left_enc = self._sensors.left_encoder
        self._prev_right_enc = self._sensors.right_encoder

        dist = (dr + dl) / 2.0
        dtheta = (dr - dl) / WHEELBASE_MM

        self._x += (dist * math.cos(self._theta + dtheta / 2.0)) / 1000.0
        self._y += (dist * math.sin(self._theta + dtheta / 2.0)) / 1000.0
        self._theta += dtheta

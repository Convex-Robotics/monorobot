"""Lynxmotion AL5D (PLTW) 4-DOF arm adapter, driven through an SSC-32U servo controller.

The SSC-32U takes ASCII commands at 9600 baud and has no position feedback: joint positions are the
last commanded values. Angle conventions follow the reference URDF:
https://github.com/cognitive-robotics-course/lynxmotion_al5d_description
"""

from __future__ import annotations

import errno
import logging
import math
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np

# The arm's sizes live with the kinematics; they stay importable from here.
from monorobot.hal.adapters.lynxmotion_al5d.kinematics import (
    BASE_HEIGHT_M,  # noqa: F401
    IK_TOLERANCE_M,  # noqa: F401
    JOINT_LIMITS,
    L_ELBOW_WRIST,  # noqa: F401
    L_SHOULDER_ELBOW,  # noqa: F401
    L_WRIST_GRIPPER,  # noqa: F401
    Unreachable,
    fk_rad,
    ik_rad,
)
from monorobot.hal.base import ArmRobot, required_port
from monorobot.hal.protocol import TelemetryFrame

logger = logging.getLogger(__name__)

ROBOT = "lynxmotion_al5d"

CH_BASE = 0          # HS-485HB
CH_SHOULDER = 1      # HS-805BB
CH_ELBOW = 2         # HS-755HB
CH_WRIST = 3         # HS-645MG
CH_WRIST_ROTATE = 4  # HS-225MG
CH_GRIPPER = 5       # HS-422

ARM_DOFS = 4

ALL_CHANNELS = [CH_BASE, CH_SHOULDER, CH_ELBOW, CH_WRIST, CH_GRIPPER, CH_WRIST_ROTATE]
ARM_CHANNELS = [CH_BASE, CH_SHOULDER, CH_ELBOW, CH_WRIST]

# Pulse widths in µs. The SSC-32 manual gives 180° of servo travel over 500 to 2500 µs.
PULSE_MIN = 500
PULSE_MAX = 2500
PULSE_CENTER = 1500

# The SSC-32U answers within 5 ms. A six-channel query and its answer take about 40 ms at 9600 baud.
QUERY_TIMEOUT_S = 0.2

# Measured on the arm with scripts/diagnose_al5d.py.
GRIPPER_OPEN_PULSE = 1350
GRIPPER_CLOSED_PULSE = 1650

# +1 when a longer pulse increases the joint angle, -1 for a servo mounted reversed.
SERVO_DIRECTION = [1, 1, 1, 1]

HOME_RADIANS = np.array([0.0, math.pi / 2, -math.pi / 2, 0.0])
HOME_PULSES = {ch: PULSE_CENTER for ch in ALL_CHANNELS}


class SSC32Controller:
    """SSC-32U serial controller. Each command, or query and its answer, holds the port alone."""

    def __init__(self, port: str, baud: int = 9600) -> None:
        self._port = required_port(port, ROBOT)
        self._baud = baud
        self._ser: Any | None = None
        self._lock = threading.RLock()

    @property
    def port(self) -> str:
        return self._port

    @contextmanager
    def transaction(self) -> Iterator[None]:
        with self._lock:
            yield

    def open(self) -> bool:
        try:
            required_port(self._port, ROBOT)
        except ValueError as e:
            logger.error("%s", e)
            return False
        try:
            import serial
        except ImportError:
            from monorobot.install_hints import core_hint

            logger.error("pyserial is not installed. %s", core_hint("pyserial"))
            return False

        try:
            self._ser = serial.Serial(self._port, self._baud, timeout=1)
            time.sleep(0.5)  # the SSC-32U needs time to initialise after the port opens
            logger.info("SSC-32U opened on %s @ %d baud", self._port, self._baud)
            return True
        except (PermissionError, serial.SerialException) as e:
            # On Linux and macOS pyserial raises SerialException and keeps the errno.
            denied = isinstance(e, PermissionError) or e.errno == errno.EACCES
            fix = _serial_access_fix(self._port) if denied else None
            if fix:
                logger.error("Permission denied on %s. Fix with:  %s", self._port, fix)
            else:
                logger.error("Could not open %s: %s", self._port, e)
            return False
        except Exception:
            logger.exception("Failed to open SSC-32U on %s", self._port)
            return False

    def close(self) -> None:
        with self._lock:
            if self._ser is not None and self._ser.is_open:
                self._ser.close()
                logger.info("SSC-32U serial port closed")
            self._ser = None

    @property
    def is_open(self) -> bool:
        return self._ser is not None and self._ser.is_open

    def move_servos(self, positions: dict[int, int], duration_ms: int | None = 1000) -> None:
        """Move several servos together: the SSC-32U interpolates so all arrive at once.

        ``positions`` maps a channel to its pulse in µs. With ``duration_ms=None`` the servos go at full speed.
        """
        with self._lock:
            if not self.is_open:
                raise RuntimeError("SSC-32U serial port is not open")
            parts = [f"#{ch}P{self._clamp_pulse(pw)}" for ch, pw in positions.items()]
            if duration_ms is not None:
                parts.append(f"T{duration_ms}")
            cmd = " ".join(parts) + "\r"
            self._ser.write(cmd.encode("ascii"))

    def set_servo(self, channel: int, pulse_us: int, speed_us_per_sec: int | None = None) -> None:
        with self._lock:
            if not self.is_open:
                raise RuntimeError("SSC-32U serial port is not open")
            cmd = f"#{channel}P{self._clamp_pulse(pulse_us)}"
            if speed_us_per_sec is not None:
                cmd += f"S{speed_us_per_sec}"
            cmd += "\r"
            self._ser.write(cmd.encode("ascii"))

    def is_moving(self) -> bool:
        with self._lock:
            if not self.is_open:
                return False
            # The SSC-32U answers Q with "+" while a move is running and "." once it is done.
            self._ser.write(b"Q\r")
            resp = self._ser.read(1)
            return resp == b"+"

    def query_pulses(self, channels: list[int]) -> dict[int, int]:
        """The pulse width in µs each channel is outputting now, mid-move included.

        The SSC-32U answers one byte per channel, in 10 µs units. Raises ``RuntimeError`` on a short
        answer or a pulse out of range.
        """
        with self._lock:
            if not self.is_open:
                raise RuntimeError("SSC-32U serial port is not open")
            self._ser.reset_input_buffer()  # drop a late answer to an earlier query
            cmd = " ".join(f"QP {ch}" for ch in channels) + "\r"
            self._ser.write(cmd.encode("ascii"))
            timeout = self._ser.timeout
            self._ser.timeout = QUERY_TIMEOUT_S
            try:
                resp = self._ser.read(len(channels))
            finally:
                self._ser.timeout = timeout
        if len(resp) != len(channels):
            raise RuntimeError(f"SSC-32U answered {len(resp)} of {len(channels)} pulse queries")
        pulses = {ch: byte * 10 for ch, byte in zip(channels, resp)}
        for ch, pw in pulses.items():
            if not PULSE_MIN <= pw <= PULSE_MAX:
                raise RuntimeError(f"SSC-32U reported {pw} µs on channel {ch}")
        return pulses

    @staticmethod
    def _clamp_pulse(pulse: int) -> int:
        return max(PULSE_MIN, min(PULSE_MAX, int(pulse)))

def _serial_access_fix(port: str | None) -> str | None:
    from monorobot.detect.access import serial_access_fix

    return serial_access_fix(port, sys.platform)

def _radians_to_pulse(radians: float, joint_idx: int) -> int:
    lo, hi = JOINT_LIMITS[joint_idx]
    mid = (lo + hi) / 2.0
    half_range = (hi - lo) / 2.0
    if half_range == 0:
        return PULSE_CENTER
    direction = SERVO_DIRECTION[joint_idx]
    normalised = (radians - mid) / half_range
    pulse = PULSE_CENTER + direction * normalised * (PULSE_MAX - PULSE_MIN) / 2
    return int(np.clip(pulse, PULSE_MIN, PULSE_MAX))

def _pulse_to_radians(pulse: int, joint_idx: int) -> float:
    lo, hi = JOINT_LIMITS[joint_idx]
    mid = (lo + hi) / 2.0
    half_range = (hi - lo) / 2.0
    direction = SERVO_DIRECTION[joint_idx]
    normalised = direction * (pulse - PULSE_CENTER) / ((PULSE_MAX - PULSE_MIN) / 2)
    return mid + normalised * half_range


class AL5DAdapter(ArmRobot):
    """Adapter for the Lynxmotion AL5D PLTW arm: four joints and a gripper.

    ``port`` is the SSC-32U's serial port: ``/dev/cu.usbserial-<id>`` on macOS, its ``/dev/serial/by-id/``
    name on Linux, ``COM3`` on Windows. The SSC-32U ships at 9600 baud, shown by LEDs A and B both lit.
    """

    CAPABILITIES: dict[str, Any] = {
        # The useful workspace. The arm reaches 0.51 m fully stretched.
        "max_reach_m": 0.42,
        "min_z_m": 0.0,
        "dof": ARM_DOFS,
        "has_gripper": True,
        "position_feedback": False,
        "joint_limits_lo": JOINT_LIMITS[:, 0].tolist(),
        "joint_limits_hi": JOINT_LIMITS[:, 1].tolist(),
        "extras": {},
    }

    def __init__(self, port: str, baud: int = 9600, **kwargs: Any) -> None:
        super().__init__()
        self._ssc = SSC32Controller(port, baud)
        self._connected = False
        self._current_pulses: dict[int, int] = dict(HOME_PULSES)
        self._last_command_time: float = 0.0
        self._last_duration_ms: int = 0

    def _do_connect(self) -> bool:
        if self._connected:
            logger.warning("AL5DAdapter.connect() called but already connected")
            return True
        if not self._ssc.open():
            checklist = (
                "Could not connect to the AL5D arm.\n"
                "Checklist:\n"
                "  1. Is the USB cable plugged in?\n"
                "  2. Is the 6V power supply on? (both LEDs on the SSC-32U should be lit)"
            )
            fix = _serial_access_fix(self._ssc.port)
            if fix is not None:
                checklist += f"\n  3. Can your user open serial ports? If not, run once:  {fix}"
            logger.error(checklist)
            return False
        self._connected = True
        self.move_to_home()
        logger.info("AL5DAdapter connected on %s", self._ssc.port)
        return True

    def _do_disconnect(self) -> None:
        self._ssc.close()
        self._connected = False
        logger.info("AL5DAdapter disconnected")

    def emergency_stop(self) -> None:
        """Stop the arm where it is, even mid-move.

        The SSC-32U has no stop command: this commands the pulse each servo outputs now, with no move time.
        If that query fails it re-sends the last commanded pulses, and a move in progress finishes at full speed.
        """
        self._ensure_connected()
        with self._ssc.transaction():
            try:
                pulses = self._ssc.query_pulses(ALL_CHANNELS)
            except Exception as e:
                logger.warning(
                    "Could not read the servo positions (%s). Holding the last commanded "
                    "positions instead: a move in progress finishes at full speed.", e,
                )
                pulses = None
            try:
                if pulses is None:
                    self._ssc.move_servos(self._current_pulses, duration_ms=1)
                else:
                    self._ssc.move_servos(pulses, duration_ms=None)
                    self._current_pulses.update(pulses)
                    self._last_command_time = time.time()
                    self._last_duration_ms = 0
                logger.warning("EMERGENCY STOP: AL5D holding its position")
            except Exception:
                logger.exception("emergency_stop failed")

    def is_connected(self) -> bool:
        return self._connected and self._ssc.is_open

    def get_joint_positions(self) -> list[float]:
        """The last commanded angles, not measured ones."""
        self._ensure_connected()
        logger.debug("AL5D: returning estimated state (no position feedback)")
        return [
            _pulse_to_radians(self._current_pulses[ch], i)
            for i, ch in enumerate(ARM_CHANNELS)
        ]

    def get_telemetry(self) -> TelemetryFrame:
        self._ensure_connected()
        joints = self.get_joint_positions()
        pose = self._forward_kinematics(joints)

        # TelemetryFrame gripper: 0.0 is open, 1.0 is closed.
        gripper_hal = self._gripper_fraction(zero_at=GRIPPER_OPEN_PULSE)

        elapsed = time.time() - self._last_command_time
        is_moving = elapsed < (self._last_duration_ms / 1000.0) if self._last_duration_ms > 0 else False

        return TelemetryFrame(
            ts=time.time(),
            robot="lynxmotion_al5d",
            joints=joints,
            pose=pose,
            gripper=gripper_hal,
            is_moving=is_moving,
        )

    def move_to_pose(
        self,
        position: tuple[float, float, float],
        orientation: tuple[float, float, float, float] | None = None,
        speed: float = 0.1,
    ) -> bool:
        """``position`` is in metres with z=0 at the table. ``orientation`` is ignored: the gripper stays horizontal."""
        self._ensure_connected()
        target_joints = self._solve_ik(position)
        if target_joints is None:
            logger.error("IK failed for position=%s", position)
            return False
        return self.move_joints(target_joints, speed=speed)

    def move_joints(
        self,
        joints: list[float],
        speed: float = 0.5,
        duration_ms: int | None = None,
    ) -> bool:
        """Command ``[base, shoulder, elbow, wrist]`` in radians.

        ``speed`` is 0 to 1: the move takes 5 s at 0.0 and 1.5 s at 0.7 or above. ``duration_ms`` overrides it.
        """
        self._ensure_connected()
        if len(joints) < ARM_DOFS:
            logger.error("move_joints requires %d values, got %d", ARM_DOFS, len(joints))
            return False

        clipped = np.clip(joints[:ARM_DOFS], JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1])

        pulses: dict[int, int] = {}
        for i, ch in enumerate(ARM_CHANNELS):
            pulses[ch] = _radians_to_pulse(float(clipped[i]), i)

        if duration_ms is None:
            duration_ms = max(1500, int((1.0 - speed) * 5000))

        # One serial step, so an emergency_stop() on another thread lands wholly before or after it.
        with self._ssc.transaction():
            try:
                self._ssc.move_servos(pulses, duration_ms=duration_ms)
                self._current_pulses.update(pulses)
                self._last_command_time = time.time()
                self._last_duration_ms = duration_ms
                return True
            except Exception:
                logger.exception("move_joints failed")
                return False

    def move_to_home(self) -> bool:
        """Centre every servo, including the gripper and wrist rotate."""
        self._ensure_connected()
        with self._ssc.transaction():
            try:
                self._ssc.move_servos(HOME_PULSES, duration_ms=2000)
                self._current_pulses = dict(HOME_PULSES)
                self._last_command_time = time.time()
                self._last_duration_ms = 2000
                return True
            except Exception:
                logger.exception("move_to_home failed")
                return False

    def get_end_effector_pose(self) -> tuple[np.ndarray, np.ndarray]:
        self._ensure_connected()
        joints = self.get_joint_positions()
        pose7 = self._forward_kinematics(joints)
        return np.array(pose7[:3]), np.array(pose7[3:])

    def gripper_open(self, width: float | None = None) -> bool:
        """``width`` is ignored: the gripper opens fully."""
        self._ensure_connected()
        with self._ssc.transaction():
            try:
                self._ssc.set_servo(CH_GRIPPER, GRIPPER_OPEN_PULSE)
                self._current_pulses[CH_GRIPPER] = GRIPPER_OPEN_PULSE
                return True
            except Exception:
                logger.exception("gripper_open failed")
                return False

    def gripper_close(self, force: float = 10.0) -> bool:
        """``force`` is ignored: the HS-422 servo has no force control."""
        self._ensure_connected()
        with self._ssc.transaction():
            try:
                self._ssc.set_servo(CH_GRIPPER, GRIPPER_CLOSED_PULSE)
                self._current_pulses[CH_GRIPPER] = GRIPPER_CLOSED_PULSE
                return True
            except Exception:
                logger.exception("gripper_close failed")
                return False

    def gripper_get_width(self) -> float:
        """0 is closed and 1 is open, estimated from the last command."""
        self._ensure_connected()
        return self._gripper_fraction(zero_at=GRIPPER_CLOSED_PULSE)

    def _gripper_fraction(self, zero_at: int) -> float:
        pulse_range = abs(GRIPPER_OPEN_PULSE - GRIPPER_CLOSED_PULSE)
        fraction = abs(self._current_pulses[CH_GRIPPER] - zero_at) / max(1, pulse_range)
        return float(np.clip(fraction, 0.0, 1.0))

    def _ensure_connected(self) -> None:
        if not self._connected or not self._ssc.is_open:
            raise RuntimeError("AL5DAdapter is not connected: call connect() first")

    def _forward_kinematics(self, joints: list[float]) -> list[float]:
        return fk_rad(joints)

    def _solve_ik(self, position: tuple[float, float, float]) -> list[float] | None:
        try:
            return ik_rad(position, pitch_rad=0.0, clip=True)
        except Unreachable as exc:
            logger.warning("IK target %s: %s", tuple(round(float(v), 3) for v in position), exc)
            return None


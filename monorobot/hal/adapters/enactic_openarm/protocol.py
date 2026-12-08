"""The CAN messages of the Damiao motors in an OpenArm, as pure functions. Standard library only.

Written from https://github.com/enactic/openarm_can (26b266ae90c36ead9f84dcba2d747c4762a94c18, Apache-2.0),
cross-checked with LeRobot's ``motors/damiao``; no code is copied. Every payload is 8 bytes; a frame is
``(can_id, data)``. A motor answers every command with a state frame on its reply id. This module never sets a
motor's zero or saves its registers.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass

# The id of the register, refresh and save messages; the motor's send id is in the first two data bytes.
PARAM_ID = 0x7FF
# Added to the send id for a position-force frame.
POS_FORCE_OFFSET = 0x300

READ_REGISTER = 0x33
WRITE_REGISTER = 0x55
REFRESH = 0xCC

ENABLE = 0xFC
DISABLE = 0xFD

# Register ids (openarm_can ``dm_motor_constants.hpp``, enum RID).
TIMEOUT = 9
CTRL_MODE = 10
SW_VER = 14
CAN_BR = 35
REGISTER_NAMES = {TIMEOUT: "TIMEOUT", CTRL_MODE: "CTRL_MODE", SW_VER: "sw_ver", CAN_BR: "can_br"}
# Registers whose value is a whole number; the others carry a float (``CanPacketDecoder::is_in_ranges``).
_WHOLE_REGISTERS = frozenset({7, 8, 9, 10, 13, 14, 15, 16, 35, 36})
# The TIMEOUT register counts in steps of 50 microseconds.
TIMEOUT_STEP_MS = 0.05

MIT = 1
POS_VEL = 2
VEL = 3
POS_FORCE = 4
MODE_NAMES = {MIT: "MIT", POS_VEL: "position-velocity", VEL: "velocity", POS_FORCE: "position-force"}

# can_br codes and their (arbitration, data) bit rates in bit/s, from openarm_can. Codes 5 and up are CAN-FD.
BIT_RATES = {
    0: (125_000, 125_000), 1: (200_000, 200_000), 2: (250_000, 250_000), 3: (500_000, 500_000),
    4: (1_000_000, 1_000_000), 5: (1_000_000, 2_000_000), 6: (1_000_000, 2_500_000), 7: (1_000_000, 3_200_000),
    8: (1_000_000, 4_000_000), 9: (1_000_000, 5_000_000), 10: (1_000_000, 8_000_000), 11: (1_000_000, 10_000_000),
}

# The status in the high nibble of a state frame's first byte (``MotorError``). 8 and above are faults.
DISABLED = 0x0
ENABLED = 0x1
FAULT_FROM = 0x8
STATUS_WORDS = {
    0x0: "disabled",
    0x1: "enabled",
    0x8: "over-voltage",
    0x9: "under-voltage",
    0xA: "over-current",
    0xB: "transistor hot",
    0xC: "coil hot",
    0xD: "communication lost",
    0xE: "overload",
}

KP_MAX = 500.0
KD_MAX = 5.0


@dataclass(frozen=True)
class MotorRange:
    """A motor model's MIT scales: position (rad), speed (rad/s) and torque (N m), each +- this."""

    name: str
    p_max: float
    v_max: float
    t_max: float


DM4310 = MotorRange("DM4310", 12.5, 30.0, 10.0)
DM4340 = MotorRange("DM4340", 12.5, 10.0, 28.0)
DM8009 = MotorRange("DM8009", 12.5, 45.0, 54.0)


@dataclass(frozen=True)
class State:
    """One state frame: status nibble, position (rad), speed (rad/s), torque (N m), and the two temperatures."""

    status: int
    position: float
    speed: float
    torque: float
    mos_temp_c: int
    rotor_temp_c: int

    @property
    def enabled(self) -> bool:
        return self.status == ENABLED

    @property
    def fault(self) -> bool:
        return self.status >= FAULT_FROM


def status_words(status: int) -> str:
    return STATUS_WORDS.get(status, f"unknown status 0x{status:x}")


def _id_bytes(send_id: int) -> tuple[int, int]:
    if not 0 <= send_id <= 0x7FF:
        raise ValueError(f"a motor's send id is 0 to 0x7ff, not {send_id!r}")
    return send_id & 0xFF, (send_id >> 8) & 0xFF


def to_uint(value: float, low: float, high: float, bits: int) -> int:
    """Clamped and scaled to ``bits`` bits, rounded down, as openarm_can's ``double_to_uint`` does."""
    value = min(max(value, low), high)
    return int((value - low) / (high - low) * ((1 << bits) - 1))


def from_uint(raw: int, low: float, high: float, bits: int) -> float:
    return raw / ((1 << bits) - 1) * (high - low) + low


def _command(send_id: int, code: int) -> tuple[int, bytes]:
    _id_bytes(send_id)
    return send_id, bytes([0xFF] * 7 + [code])


def enable_frame(send_id: int) -> tuple[int, bytes]:
    """The motor then holds its mode's last target."""
    return _command(send_id, ENABLE)


def disable_frame(send_id: int) -> tuple[int, bytes]:
    """The motor then holds nothing."""
    return _command(send_id, DISABLE)


def refresh_frame(send_id: int) -> tuple[int, bytes]:
    """Asks for a state frame; moves nothing and turns nothing on."""
    lo, hi = _id_bytes(send_id)
    return PARAM_ID, bytes([lo, hi, REFRESH, 0, 0, 0, 0, 0])


def read_register_frame(send_id: int, rid: int) -> tuple[int, bytes]:
    lo, hi = _id_bytes(send_id)
    if not 0 <= rid <= 0xFF:
        raise ValueError(f"a register id is 0 to 255, not {rid!r}")
    return PARAM_ID, bytes([lo, hi, READ_REGISTER, rid, 0, 0, 0, 0])


def write_register_frame(send_id: int, rid: int, value: int) -> tuple[int, bytes]:
    """The value lasts until the motor is switched off: this is never a save."""
    lo, hi = _id_bytes(send_id)
    if rid not in _WHOLE_REGISTERS:
        raise ValueError(f"register {rid} does not hold a whole number")
    if not 0 <= value <= 0xFFFFFFFF:
        raise ValueError(f"a register value is 0 to 2**32 - 1, not {value!r}")
    return PARAM_ID, bytes([lo, hi, WRITE_REGISTER, rid]) + struct.pack("<I", value)


def mode_frame(send_id: int, mode: int) -> tuple[int, bytes]:
    if mode not in MODE_NAMES:
        raise ValueError(f"a control mode is one of {sorted(MODE_NAMES)}, not {mode!r}")
    return write_register_frame(send_id, CTRL_MODE, mode)


def _finite(name: str, value: float) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, not {value!r}")
    return value


def mit_frame(send_id: int, motor: MotorRange, position: float, speed: float, kp: float, kd: float,
              torque: float) -> tuple[int, bytes]:
    """The motor pulls toward ``position`` with stiffness ``kp`` and damping ``kd``, plus ``torque``.
    Position 16 bits, speed 12, kp 12 over 0..500, kd 12 over 0..5, torque 12, each over the motor's range."""
    _id_bytes(send_id)
    q = to_uint(_finite("position", position), -motor.p_max, motor.p_max, 16)
    dq = to_uint(_finite("speed", speed), -motor.v_max, motor.v_max, 12)
    p = to_uint(_finite("kp", kp), 0.0, KP_MAX, 12)
    d = to_uint(_finite("kd", kd), 0.0, KD_MAX, 12)
    t = to_uint(_finite("torque", torque), -motor.t_max, motor.t_max, 12)
    return send_id, bytes([
        (q >> 8) & 0xFF, q & 0xFF,
        dq >> 4, ((dq & 0xF) << 4) | ((p >> 8) & 0xF),
        p & 0xFF,
        d >> 4, ((d & 0xF) << 4) | ((t >> 8) & 0xF),
        t & 0xFF,
    ])


def posforce_frame(send_id: int, position: float, speed_rad_s: float, current_pu: float) -> tuple[int, bytes]:
    """On send id + 0x300: ``position`` as a little-endian float (rad), then the speed limit (rad/s times 100) and
    the current limit (share of the motor's maximum times 10000), each a little-endian uint16 in 0..10000."""
    _id_bytes(send_id)
    speed = int(min(max(_finite("speed_rad_s", speed_rad_s) * 100.0, 0.0), 10000.0))
    current = int(min(max(_finite("current_pu", current_pu), 0.0), 1.0) * 10000.0)
    return send_id + POS_FORCE_OFFSET, struct.pack("<fHH", _finite("position", position), speed, current)


def is_register_answer(data: bytes, send_id: int) -> bool:
    """Both arrive on the reply id. A state frame's second byte is the position's high byte, 0 only at -12.5 rad,
    far outside any joint; a register answer's is the send id's high byte, 0 on an OpenArm."""
    lo, hi = _id_bytes(send_id)
    return len(data) >= 8 and data[0] == lo and data[1] == hi and data[2] in (READ_REGISTER, WRITE_REGISTER)


def parse_register(data: bytes) -> tuple[int, float]:
    if len(data) < 8 or data[2] not in (READ_REGISTER, WRITE_REGISTER):
        raise ValueError(f"not a register answer: {bytes(data).hex()}")
    rid = data[3]
    raw = bytes(data[4:8])
    if rid in _WHOLE_REGISTERS:
        return rid, float(struct.unpack("<I", raw)[0])
    return rid, float(struct.unpack("<f", raw)[0])


def parse_state(data: bytes, motor: MotorRange) -> State:
    """Byte 0 is the motor id with the status in its high nibble, then position 16 bits, speed 12, torque 12 (each
    over the motor's range), and the transistor and coil temperatures."""
    if len(data) < 8:
        raise ValueError(f"a state frame has 8 bytes, not {len(data)}")
    q = (data[1] << 8) | data[2]
    dq = (data[3] << 4) | (data[4] >> 4)
    t = ((data[4] & 0xF) << 8) | data[5]
    return State(
        status=data[0] >> 4,
        position=from_uint(q, -motor.p_max, motor.p_max, 16),
        speed=from_uint(dq, -motor.v_max, motor.v_max, 12),
        torque=from_uint(t, -motor.t_max, motor.t_max, 12),
        mos_temp_c=data[6],
        rotor_temp_c=data[7],
    )


def state_bytes(motor_id: int, status: int, motor: MotorRange, position: float, speed: float = 0.0,
                torque: float = 0.0, mos_temp_c: int = 30, rotor_temp_c: int = 30) -> bytes:
    q = to_uint(position, -motor.p_max, motor.p_max, 16)
    dq = to_uint(speed, -motor.v_max, motor.v_max, 12)
    t = to_uint(torque, -motor.t_max, motor.t_max, 12)
    return bytes([((status & 0xF) << 4) | (motor_id & 0xF), (q >> 8) & 0xFF, q & 0xFF, dq >> 4,
                  ((dq & 0xF) << 4) | ((t >> 8) & 0xF), t & 0xFF, mos_temp_c & 0xFF, rotor_temp_c & 0xFF])


__all__ = [
    "BIT_RATES", "CAN_BR", "CTRL_MODE", "DISABLED", "DM4310", "DM4340", "DM8009", "ENABLED", "FAULT_FROM", "MIT",
    "MODE_NAMES", "PARAM_ID", "POS_FORCE", "POS_FORCE_OFFSET", "POS_VEL", "REGISTER_NAMES", "STATUS_WORDS", "SW_VER",
    "TIMEOUT", "TIMEOUT_STEP_MS", "VEL", "MotorRange", "State", "disable_frame", "enable_frame", "from_uint",
    "is_register_answer", "mit_frame", "mode_frame", "parse_register", "parse_state", "posforce_frame",
    "read_register_frame", "refresh_frame", "state_bytes", "status_words", "to_uint", "write_register_frame",
]

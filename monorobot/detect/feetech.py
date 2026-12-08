"""A read-only Feetech servo bus: it sends PING and READ and nothing that writes.

Feetech SCS/STS protocol 0, little-endian, at 1,000,000 baud on the SO-101's STS3215 servos::

    request : FF FF <id> <len> <instruction> <params...> <chk>    len = len(params) + 2
    reply   : FF FF <id> <len> <error> <data...> <chk>            len = len(data) + 2
    chk     = ~(id + len + instruction_or_error + sum(params_or_data)) & 0xFF
"""

from __future__ import annotations

from typing import Protocol

PING = 0x01
READ = 0x02
ALLOWED_INSTRUCTIONS = frozenset({PING, READ})

MIN_ID = 1
MAX_ID = 252          # 0xFE is broadcast: six motors answering at once would collide

HEADER = b"\xff\xff"
_REPLY_OVERHEAD = 6   # FF FF id len error ... chk

# The STS3215 control table, as (address, size): lerobot's ``motors/feetech/tables.py``.
MODEL_NUMBER = (3, 2)
P_COEFFICIENT = (21, 1)
TORQUE_ENABLE = (40, 1)
PRESENT_POSITION = (56, 2)
PRESENT_VOLTAGE = (62, 1)        # tenths of a volt
PRESENT_TEMPERATURE = (63, 1)    # degrees Celsius

STS3215_MODEL = 777


class SerialLike(Protocol):
    def write(self, data: bytes) -> int | None: ...
    def read(self, size: int = 1) -> bytes: ...
    def reset_input_buffer(self) -> None: ...


def checksum(body: bytes | bytearray) -> int:
    return (~sum(body)) & 0xFF


class FeetechBus:
    def __init__(self, ser: SerialLike) -> None:
        self._ser = ser

    def ping(self, motor_id: int) -> bool:
        return self._request(motor_id, PING, b"", 0) is not None

    def read(self, motor_id: int, address: int, length: int) -> bytes | None:
        if not 0 <= address <= 0xFF or not 1 <= length <= 0xFF - 2:
            raise ValueError(f"cannot read {length} bytes at address {address}")
        return self._request(motor_id, READ, bytes((address, length)), length)

    def _request(self, motor_id: int, instruction: int, params: bytes, reply_length: int) -> bytes | None:
        # A late reply to an earlier request must not be read as this one's.
        self._ser.reset_input_buffer()
        self._tx(motor_id, instruction, params)
        return self._rx(motor_id, reply_length)

    def _tx(self, motor_id: int, instruction: int, params: bytes) -> None:
        # Raised, not asserted: this check must hold under `python -O` too.
        if instruction not in ALLOWED_INSTRUCTIONS:
            raise ValueError(f"FeetechBus sends only PING and READ, not instruction {instruction:#04x}")
        if isinstance(motor_id, bool) or not isinstance(motor_id, int) or not MIN_ID <= motor_id <= MAX_ID:
            raise ValueError(f"FeetechBus talks to one motor id from {MIN_ID} to {MAX_ID}, not {motor_id!r}")
        body = bytes((motor_id, len(params) + 2, instruction)) + params
        self._ser.write(HEADER + body + bytes((checksum(body),)))

    def _rx(self, motor_id: int, length: int) -> bytes | None:
        size = length + _REPLY_OVERHEAD
        buf = bytearray(self._ser.read(size))
        start = buf.find(HEADER)
        if start < 0:
            return None
        while start + 2 < len(buf) and buf[start + 2] == 0xFF:   # FF FF FF: no id is 0xFF
            start += 1
        if start and len(buf) - start < size:
            buf += self._ser.read(size - (len(buf) - start))
        packet = buf[start:start + size]
        if len(packet) < size:
            return None
        reply_id, reply_len = packet[2], packet[3]
        if reply_id != motor_id or reply_len != length + 2:
            return None
        if packet[-1] != checksum(packet[2:-1]):
            return None
        # packet[4] is the servo's status (voltage, overheat, overload bits). The data stays good with a bit set.
        return bytes(packet[5:5 + length])


def u16(data: bytes, offset: int) -> int:
    return data[offset] | (data[offset + 1] << 8)


def sign_magnitude(value: int, sign_bit: int) -> int:
    """Decode a Feetech sign-magnitude register. ``Present_Position`` uses bit 15."""
    magnitude = value & ((1 << sign_bit) - 1)
    return -magnitude if value & (1 << sign_bit) else magnitude


__all__ = [
    "ALLOWED_INSTRUCTIONS",
    "HEADER",
    "MAX_ID",
    "MIN_ID",
    "MODEL_NUMBER",
    "PING",
    "PRESENT_POSITION",
    "PRESENT_TEMPERATURE",
    "PRESENT_VOLTAGE",
    "P_COEFFICIENT",
    "READ",
    "STS3215_MODEL",
    "TORQUE_ENABLE",
    "FeetechBus",
    "SerialLike",
    "checksum",
    "sign_magnitude",
    "u16",
]

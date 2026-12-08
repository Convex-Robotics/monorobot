"""A fake serial port with Feetech servos behind it, for the probe tests.

``FakeFeetechPort`` parses requests on its own and does not reuse ``detect.feetech``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

PING = 0x01
READ = 0x02

Fault = Literal["silent", "refuse_long", "refuse_long_status", "short", "bad_checksum", "wrong_id", "noise"]


def checksum(body: bytes) -> int:
    return (~sum(body)) & 0xFF


def reply(motor_id: int, data: bytes = b"", *, status: int = 0) -> bytes:
    """A servo's reply packet: ``FF FF id len status data chk``."""
    body = bytes((motor_id, len(data) + 2, status)) + data
    return b"\xff\xff" + body + bytes((checksum(body),))


@dataclass(frozen=True)
class Request:
    motor_id: int
    instruction: int
    params: bytes


@dataclass
class FakeServo:
    """One STS3215, whose model number is 777."""

    model: int = 777
    volts: float = 12.1
    p_coef: int = 16
    torque: int = 0
    pos: int = 2048
    temp_c: int = 31
    fault: Fault | None = None

    def table(self) -> bytearray:
        regs = bytearray(256)
        regs[3], regs[4] = self.model & 0xFF, self.model >> 8
        regs[5] = 0
        regs[21] = self.p_coef
        regs[40] = self.torque
        raw = (abs(self.pos) & 0x7FFF) | (0x8000 if self.pos < 0 else 0)
        regs[56], regs[57] = raw & 0xFF, raw >> 8
        regs[62] = round(self.volts * 10)
        regs[63] = self.temp_c
        return regs


def follower(**changes) -> dict[int, FakeServo]:
    return {i: FakeServo(**{"volts": 12.1, "p_coef": 16, **changes}) for i in range(1, 7)}


def leader(**changes) -> dict[int, FakeServo]:
    """Six leader motors, which keep the factory P coefficient of 32."""
    return {i: FakeServo(**{"volts": 5.0, "p_coef": 32, **changes}) for i in range(1, 7)}


@dataclass
class FakeFeetechPort:
    servos: dict[int, FakeServo] = field(default_factory=dict)
    written: list[bytes] = field(default_factory=list)
    requests: list[Request] = field(default_factory=list)
    malformed: list[bytes] = field(default_factory=list)
    resets: int = 0
    closed: bool = False
    read_error: BaseException | None = None
    _pending: bytearray = field(default_factory=bytearray)


    def write(self, data: bytes) -> int:
        data = bytes(data)
        self.written.append(data)
        request = self._parse(data)
        if request is None:
            self.malformed.append(data)
        else:
            self.requests.append(request)
            self._pending += self._answer(request)
        return len(data)

    def read(self, size: int = 1) -> bytes:
        if self.read_error is not None:
            raise self.read_error
        out = bytes(self._pending[:size])
        del self._pending[:size]
        return out

    def reset_input_buffer(self) -> None:
        self.resets += 1
        self._pending.clear()

    def close(self) -> None:
        self.closed = True


    @staticmethod
    def _parse(data: bytes) -> Request | None:
        if len(data) < 6 or data[:2] != b"\xff\xff":
            return None
        motor_id, length, instruction = data[2], data[3], data[4]
        if len(data) != length + 4 or data[-1] != checksum(data[2:-1]):
            return None
        return Request(motor_id, instruction, bytes(data[5:-1]))

    def _answer(self, request: Request) -> bytes:
        servo = self.servos.get(request.motor_id)
        if servo is None or servo.fault == "silent":
            return b""
        if request.instruction == PING:
            return reply(request.motor_id)
        if request.instruction != READ or len(request.params) != 2:
            return b""
        address, length = request.params
        if length > 30 and servo.fault == "refuse_long":
            return b""
        if length > 30 and servo.fault == "refuse_long_status":
            return reply(request.motor_id, status=0x08)
        packet = bytearray(reply(request.motor_id, bytes(servo.table()[address:address + length])))
        if servo.fault == "short":
            return bytes(packet[:-3])
        if servo.fault == "bad_checksum":
            packet[-1] ^= 0x5A
        if servo.fault == "wrong_id":
            body = bytes((request.motor_id + 10,)) + bytes(packet[3:-1])
            packet = bytearray(b"\xff\xff" + body + bytes((checksum(body),)))
        if servo.fault == "noise":
            packet = bytearray(b"\x00\x13") + packet
        return bytes(packet)

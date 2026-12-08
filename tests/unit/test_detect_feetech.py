"""The read-only Feetech bus (``detect/feetech.py``) against a fake serial port. No hardware."""

from __future__ import annotations

import pytest

from monorobot.detect import feetech
from monorobot.detect.feetech import FeetechBus, checksum, sign_magnitude, u16

from .feetech_fakes import FakeFeetechPort, FakeServo, Request, reply


class _ScriptedPort:
    def __init__(self, *answers: bytes) -> None:
        self.answers = list(answers)
        self.written: list[bytes] = []
        self.pending = bytearray()
        self.resets = 0

    def write(self, data: bytes) -> int:
        self.written.append(bytes(data))
        self.pending += self.answers.pop(0) if self.answers else b""
        return len(data)

    def read(self, size: int = 1) -> bytes:
        out = bytes(self.pending[:size])
        del self.pending[:size]
        return out

    def reset_input_buffer(self) -> None:
        self.resets += 1
        self.pending.clear()


def test_read_packet_is_exactly_the_protocol_0_read() -> None:
    port = _ScriptedPort()
    FeetechBus(port).read(1, 3, 61)
    # FF FF id len=4 READ addr n chk, chk = ~(1 + 4 + 2 + 3 + 61) & 0xFF
    assert port.written == [bytes.fromhex("ffff 0104 02 03 3d b8")]


def test_ping_packet_is_exactly_the_protocol_0_ping() -> None:
    port = _ScriptedPort()
    FeetechBus(port).ping(1)
    assert port.written == [bytes.fromhex("ffff 0102 01 fb")]


def test_checksum_is_the_inverted_low_byte_of_the_sum() -> None:
    assert checksum(bytes((1, 4, 2, 3, 61))) == 0xB8
    assert checksum(bytes((0xFF, 0xFF, 0xFF))) == (~(3 * 0xFF)) & 0xFF


@pytest.mark.parametrize("instruction", [0x03, 0x04, 0x05, 0x06, 0x82, 0x83, 0x00, 0xFF])
def test_tx_refuses_every_instruction_but_ping_and_read(instruction: int) -> None:
    port = _ScriptedPort()
    with pytest.raises(ValueError, match="only PING and READ"):
        FeetechBus(port)._tx(1, instruction, b"\x28\x01")
    assert port.written == []


@pytest.mark.parametrize("motor_id", [0, 253, 254, 255, -1, True, "1", 1.0])
def test_tx_refuses_broadcast_and_ids_outside_1_to_252(motor_id: object) -> None:
    port = _ScriptedPort()
    bus = FeetechBus(port)
    with pytest.raises(ValueError, match="one motor id"):
        bus._tx(motor_id, feetech.READ, b"\x03\x01")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="one motor id"):
        bus.ping(motor_id)  # type: ignore[arg-type]
    assert port.written == []


@pytest.mark.parametrize(("address", "length"), [(-1, 1), (256, 1), (3, 0), (3, 254)])
def test_read_refuses_an_impossible_range(address: int, length: int) -> None:
    port = _ScriptedPort()
    with pytest.raises(ValueError):
        FeetechBus(port).read(1, address, length)
    assert port.written == []


def test_only_ping_and_read_exist_as_instructions() -> None:
    assert feetech.ALLOWED_INSTRUCTIONS == {feetech.PING, feetech.READ} == {0x01, 0x02}


def test_read_returns_the_data_of_a_good_reply() -> None:
    port = _ScriptedPort(reply(3, b"\x09\x03"))
    assert FeetechBus(port).read(3, 3, 2) == b"\x09\x03"


def test_read_keeps_the_data_when_the_servo_reports_a_status_bit() -> None:
    port = _ScriptedPort(reply(3, b"\x09\x03", status=0x01))   # voltage out of its range
    assert FeetechBus(port).read(3, 3, 2) == b"\x09\x03"


def test_ping_is_true_only_with_an_answer() -> None:
    assert FeetechBus(_ScriptedPort(reply(2))).ping(2) is True
    assert FeetechBus(_ScriptedPort(b"")).ping(2) is False


@pytest.mark.parametrize("answer", [
    pytest.param(b"", id="silence"),
    pytest.param(reply(3, b"\x09\x03")[:-1], id="short"),
    pytest.param(reply(3, b"\x09")[:5], id="header-only"),
    pytest.param(reply(3, b"\x09\x03")[:-1] + b"\x00", id="bad-checksum"),
    pytest.param(reply(4, b"\x09\x03"), id="another-id"),
    pytest.param(reply(3), id="status-without-data"),
    pytest.param(reply(3, b"\x09\x03\x00"), id="longer-than-asked"),
    pytest.param(b"\x00\x01\x02\x03\x04\x05\x06\x07", id="no-header"),
])
def test_a_bad_reply_reads_as_no_reply(answer: bytes) -> None:
    assert FeetechBus(_ScriptedPort(answer)).read(3, 3, 2) is None


def test_noise_before_the_reply_is_skipped() -> None:
    port = _ScriptedPort(b"\x00\x42\x13" + reply(3, b"\x09\x03"))
    assert FeetechBus(port).read(3, 3, 2) == b"\x09\x03"


def test_an_extra_ff_before_the_reply_is_skipped() -> None:
    port = _ScriptedPort(b"\xff" + reply(3, b"\x09\x03"))
    assert FeetechBus(port).read(3, 3, 2) == b"\x09\x03"


def test_the_input_buffer_is_reset_before_every_request() -> None:
    port = _ScriptedPort(reply(1, b"\x01"), reply(2, b"\x02"))
    port.pending += reply(9, b"\x99")
    bus = FeetechBus(port)
    assert bus.read(1, 40, 1) == b"\x01"
    assert bus.read(2, 40, 1) == b"\x02"
    assert port.resets == 2


def test_a_whole_control_table_from_the_fake_servo() -> None:
    port = FakeFeetechPort({1: FakeServo(model=777, volts=12.1, p_coef=16, torque=1, pos=2048, temp_c=33)})
    data = FeetechBus(port).read(1, 3, 61)
    assert data is not None and len(data) == 61
    assert u16(data, 0) == 777
    assert data[21 - 3] == 16
    assert data[40 - 3] == 1
    assert u16(data, 56 - 3) == 2048
    assert data[62 - 3] == 121
    assert data[63 - 3] == 33
    assert port.requests == [Request(1, feetech.READ, bytes((3, 61)))]


def test_registers_decode() -> None:
    assert u16(b"\x09\x03", 0) == 777
    assert sign_magnitude(2048, 15) == 2048
    assert sign_magnitude(0x8000 | 100, 15) == -100
    assert sign_magnitude(0, 15) == 0


def test_a_port_error_is_raised_as_it_comes() -> None:
    port = FakeFeetechPort({1: FakeServo()}, read_error=OSError(6, "Device not configured"))
    with pytest.raises(OSError):
        FeetechBus(port).read(1, 3, 61)

"""The OpenArm protocol module: each frame's bytes, worked out by hand from the maker's openarm_can library
(``dm_motor_control.cpp``)."""

from __future__ import annotations

import struct

import pytest

from monorobot.hal.adapters.enactic_openarm import adapter as openarm
from monorobot.hal.adapters.enactic_openarm import protocol as wire

pytestmark = pytest.mark.unit


def test_enable_disable_and_refresh() -> None:
    assert wire.enable_frame(0x03) == (0x03, bytes.fromhex("FFFFFFFFFFFFFFFC"))
    assert wire.disable_frame(0x08) == (0x08, bytes.fromhex("FFFFFFFFFFFFFFFD"))
    assert wire.refresh_frame(0x05) == (0x7FF, bytes([0x05, 0x00, 0xCC, 0, 0, 0, 0, 0]))


def test_register_read_and_write() -> None:
    assert wire.read_register_frame(0x01, wire.TIMEOUT) == (0x7FF, bytes([0x01, 0x00, 0x33, 9, 0, 0, 0, 0]))
    assert wire.mode_frame(0x08, wire.POS_FORCE) == (0x7FF, bytes([0x08, 0x00, 0x55, 10, 4, 0, 0, 0]))
    assert wire.write_register_frame(0x02, wire.TIMEOUT, 0x01020304) == \
        (0x7FF, bytes([0x02, 0x00, 0x55, 9, 0x04, 0x03, 0x02, 0x01]))
    with pytest.raises(ValueError, match="whole number"):
        wire.write_register_frame(0x02, 21, 1)
    with pytest.raises(ValueError, match="control mode"):
        wire.mode_frame(0x02, 7)


def test_no_function_sets_a_zero_or_saves() -> None:
    names = [name for name in dir(wire) if callable(getattr(wire, name))]
    assert not [n for n in names if "zero" in n.lower() or "save" in n.lower()]
    assert not hasattr(wire, "SET_ZERO") and 0xFE not in (wire.ENABLE, wire.DISABLE)
    with pytest.raises(ValueError):
        wire.write_register_frame(0x01, 0xAA, 1)


def test_an_mit_frame_at_zero_on_a_dm4310() -> None:
    # q 0 over +-12.5 in 16 bits: int(0.5 * 65535) = 32767 = 0x7FFF. dq 0 over +-30 in 12 bits: 2047 = 0x7FF.
    # kp 10 over 0..500: int(10 / 500 * 4095) = 81 = 0x051. kd 0.5 over 0..5: 409 = 0x199. tau 0: 0x7FF.
    frame = wire.mit_frame(0x05, wire.DM4310, 0.0, 0.0, 10.0, 0.5, 0.0)
    assert frame == (0x05, bytes([0x7F, 0xFF, 0x7F, 0xF0, 0x51, 0x19, 0x97, 0xFF]))


def test_an_mit_frame_at_one_radian_on_a_dm8009() -> None:
    # q 1.0: int(13.5 / 25 * 65535) = 35388 = 0x8A3C. kp 70: int(70 / 500 * 4095) = 573 = 0x23D.
    # kd 2.75: int(2.75 / 5 * 4095) = 2252 = 0x8CC.
    frame = wire.mit_frame(0x01, wire.DM8009, 1.0, 0.0, 70.0, 2.75, 0.0)
    assert frame == (0x01, bytes([0x8A, 0x3C, 0x7F, 0xF2, 0x3D, 0x8C, 0xC7, 0xFF]))


def test_an_mit_target_is_clamped_to_the_motor_s_range() -> None:
    assert wire.mit_frame(0x03, wire.DM4340, 20.0, 0.0, 0.0, 0.0, 0.0)[1][:2] == b"\xff\xff"
    with pytest.raises(ValueError, match="finite"):
        wire.mit_frame(0x03, wire.DM4340, float("nan"), 0.0, 0.0, 0.0, 0.0)


def test_the_gripper_s_position_force_frame_carries_current_bytes_2222() -> None:
    frame_id, data = wire.posforce_frame(0x08, -0.5, openarm.GRIPPER_SPEED_RAD_S, openarm.GRIPPER_CURRENT_PU)
    assert frame_id == 0x308
    position, speed, current = struct.unpack("<fHH", data)
    assert position == pytest.approx(-0.5)
    assert speed == 5000
    assert current == 2222
    assert data[6:8] == bytes([0xAE, 0x08])           # 2222, little-endian
    assert current != 10000, "never full current into a pinch gripper"


def test_position_force_limits_are_clamped() -> None:
    _, data = wire.posforce_frame(0x08, 0.0, 500.0, 3.0)
    assert struct.unpack("<fHH", data)[1:] == (10000, 10000)
    _, data = wire.posforce_frame(0x08, 0.0, -1.0, -1.0)
    assert struct.unpack("<fHH", data)[1:] == (0, 0)


def test_a_state_frame_reads_back() -> None:
    data = wire.state_bytes(3, wire.ENABLED, wire.DM4340, 0.75, speed=1.0, torque=-2.0, mos_temp_c=41,
                            rotor_temp_c=44)
    assert data[0] == 0x13
    state = wire.parse_state(data, wire.DM4340)
    assert state.status == wire.ENABLED and state.enabled and not state.fault
    assert state.position == pytest.approx(0.75, abs=25 / 65535)
    assert state.speed == pytest.approx(1.0, abs=20 / 4095)
    assert state.torque == pytest.approx(-2.0, abs=56 / 4095)
    assert (state.mos_temp_c, state.rotor_temp_c) == (41, 44)


@pytest.mark.parametrize(("nibble", "words"), [
    (0x0, "disabled"), (0x1, "enabled"), (0x8, "over-voltage"), (0x9, "under-voltage"), (0xA, "over-current"),
    (0xB, "transistor hot"), (0xC, "coil hot"), (0xD, "communication lost"), (0xE, "overload"),
])
def test_status_nibbles_in_words(nibble: int, words: str) -> None:
    state = wire.parse_state(bytes([(nibble << 4) | 1, 0x80, 0, 0x80, 0, 0, 0, 0]), wire.DM4310)
    assert wire.status_words(state.status) == words
    assert state.fault is (nibble >= 8)


def test_an_unknown_nibble_is_named_as_such() -> None:
    assert wire.status_words(0x3) == "unknown status 0x3"


def test_a_register_answer_is_told_from_a_state_frame() -> None:
    answer = bytes([0x01, 0x00, 0x33, 9]) + struct.pack("<I", 20000)
    assert wire.is_register_answer(answer, 0x01)
    assert wire.parse_register(answer) == (9, 20000.0)
    state = wire.state_bytes(1, wire.DISABLED, wire.DM8009, 0.0)
    assert not wire.is_register_answer(state, 0x01)
    float_answer = bytes([0x01, 0x00, 0x33, 21]) + struct.pack("<f", 12.5)
    assert wire.parse_register(float_answer) == (21, 12.5)


def test_bit_rate_codes() -> None:
    assert wire.BIT_RATES[4] == (1_000_000, 1_000_000)
    assert wire.BIT_RATES[9] == (1_000_000, 5_000_000)

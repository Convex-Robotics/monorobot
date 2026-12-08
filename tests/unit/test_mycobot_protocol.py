"""The Elephant Robotics arms' serial frames, byte for byte, as pymycobot 4.0.7 builds them (``common.py``
``DataProcessor._mesg``, ``generate.py``), and the reading of each reply."""

from __future__ import annotations

import inspect

import pytest

from monorobot.hal.adapters.elephant_mycobot import protocol as wire

pytestmark = pytest.mark.unit


def test_each_command_is_the_maker_s_code() -> None:
    # pymycobot 4.0.7 common.py ProtocolCode.
    assert (wire.SOFTWARE_VERSION, wire.GET_ERROR_INFO, wire.SET_FRESH_MODE, wire.GET_ANGLES, wire.SEND_ANGLES,
            wire.STOP, wire.IS_IN_POSITION, wire.IS_MOVING, wire.GET_BASIC_VERSION) == (
        0x02, 0x07, 0x16, 0x20, 0x22, 0x29, 0x2A, 0x2B, 0xC1)
    assert wire.MOTION_CODES == {0x22}


@pytest.mark.parametrize(("build", "expected"), [
    (wire.get_angles, "fefe0220fa"),
    (wire.stop, "fefe0229fa"),
    (wire.is_moving, "fefe022bfa"),
    (wire.get_error_info, "fefe0207fa"),
    (wire.software_version, "fefe0202fa"),
    (wire.get_basic_version, "fefe02c1fa"),
    (lambda: wire.set_fresh_mode(1), "fefe031601fa"),
    (lambda: wire.set_fresh_mode(0), "fefe031600fa"),
])
def test_the_bytes_of_each_question(build, expected: str) -> None:
    assert build().hex() == expected


def test_send_angles_is_six_hundredths_then_the_speed() -> None:
    frame = wire.send_angles([0.0, 10.0, -10.0, 90.5, -165.0, 175.0], 50)
    assert frame.hex() == "fefe0f22" + "0000" + "03e8" + "fc18" + "235a" + "bf8c" + "445c" + "32" + "fa"
    assert frame[2] == len(frame) - 3


def test_is_in_position_takes_the_six_angles_and_the_flag_for_angles() -> None:
    frame = wire.is_in_position([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    assert frame.hex() == "fefe0f2a" + "0064" + "00c8" + "012c" + "0190" + "01f4" + "0258" + "00" + "fa"


@pytest.mark.parametrize("degrees", [0.0, 0.01, -0.01, 12.34, -12.34, 179.99, -180.0, 327.67, -327.68])
def test_an_angle_survives_the_round_trip(degrees: float) -> None:
    assert wire.decode_angle(wire.encode_angle(degrees)) == pytest.approx(degrees, abs=1e-9)


def test_an_angle_that_does_not_fit_is_refused() -> None:
    with pytest.raises(ValueError, match="does not fit"):
        wire.encode_angle(400.0)


@pytest.mark.parametrize("speed", [0, 101, 1.5, True, -1])
def test_a_speed_outside_1_to_100_is_refused(speed) -> None:
    with pytest.raises(ValueError, match="1 to 100"):
        wire.send_angles([0.0] * 6, speed)


def test_six_angles_exactly() -> None:
    with pytest.raises(ValueError, match="6 angles"):
        wire.send_angles([0.0] * 5, 10)
    with pytest.raises(ValueError, match="6 angles"):
        wire.is_in_position([0.0] * 7)


def test_there_is_no_frame_that_releases_powers_off_or_calibrates() -> None:
    # pymycobot 4.0.7: POWER_OFF 0x11, RELEASE_ALL_SERVOS 0x13, SET_FREE_MODE 0x1A, RELEASE_SERVO 0x56, the
    # calibration and the id and limit writes.
    for code in (0x04, 0x10, 0x11, 0x13, 0x18, 0x1A, 0x4C, 0x4D, 0x52, 0x54, 0x55, 0x56):
        assert code not in wire.SENT_CODES
        with pytest.raises(ValueError, match="not a command this driver sends"):
            wire.frame(code)
    names = {name.lower() for name, _ in inspect.getmembers(wire)}
    for word in ("release", "power", "free", "calibrat", "focus", "brake", "set_id", "servo"):
        assert not [name for name in names if word in name], word


def test_frames_are_split_from_noise_and_a_partial_frame_waits() -> None:
    angles = bytes.fromhex("fefe0e20" + "0064" * 6 + "fa")
    frames, rest = wire.split_frames(b"\x00\x12" + angles + bytes.fromhex("fefe0302"))
    assert frames == [wire.Frame(0x20, bytes.fromhex("0064" * 6))]
    assert rest == bytes.fromhex("fefe0302")
    frames, rest = wire.split_frames(rest + bytes.fromhex("23fa"))
    assert frames == [wire.Frame(0x02, b"\x23")] and rest == b""


def test_a_frame_with_a_wrong_footer_or_length_is_dropped() -> None:
    good = bytes.fromhex("fefe032b01fa")
    frames, _ = wire.split_frames(bytes.fromhex("fefe032b01ff") + good)
    assert frames == [wire.Frame(0x2B, b"\x01")]
    frames, _ = wire.split_frames(bytes.fromhex("fefe01") + good)
    assert frames == [wire.Frame(0x2B, b"\x01")]
    frames, _ = wire.split_frames(bytes.fromhex("fefefe032b00fa"))
    assert frames == [wire.Frame(0x2B, b"\x00")]


def test_a_last_header_byte_is_kept_for_the_next_read() -> None:
    assert wire.split_frames(b"\x00\xfe") == ([], b"\xfe")


def test_the_angles_reply_is_six_signed_hundredths() -> None:
    data = bytes.fromhex("0000" + "03e8" + "fc18" + "235a" + "bf8c" + "445c")
    assert wire.angles_from(wire.Frame(0x20, data)) == [0.0, 10.0, -10.0, 90.5, -165.0, 175.0]


@pytest.mark.parametrize(("reply", "words"), [
    (None, "did not answer"),
    (wire.Frame(0x20, b""), "no data"),
    (wire.Frame(0x20, bytes.fromhex("ffff")), "with -1"),
    (wire.Frame(0x20, bytes(10)), "10 bytes, not 12"),
    (wire.Frame(0x20, bytes(14)), "14 bytes, not 12"),
    (wire.Frame(0x22, bytes(12)), "command 0x22"),
])
def test_a_bad_angles_reply_is_an_error_never_zeros(reply, words: str) -> None:
    with pytest.raises(wire.ReplyError, match=words):
        wire.angles_from(reply)


def test_flags_versions_and_errors() -> None:
    assert wire.flag_from(wire.Frame(0x2A, b"\x01"), 0x2A, "q") is True
    assert wire.flag_from(wire.Frame(0x2B, b"\x00"), 0x2B, "q") is False
    for bad in (b"\xff", b"\x02", b"\x00\x01"):
        with pytest.raises(wire.ReplyError):
            wire.flag_from(wire.Frame(0x2A, bad), 0x2A, "q")
    assert wire.version_from(wire.Frame(0x02, b"\x23"), 0x02, "q") == 3.5
    for bad in (b"\x00", b"\xff", b"\x23\x01"):
        with pytest.raises(wire.ReplyError):
            wire.version_from(wire.Frame(0x02, bad), 0x02, "q")
    assert wire.error_from(wire.Frame(0x07, b"\x10")) == 16
    assert wire.error_from(wire.Frame(0x07, b"\x00\x20")) == 32
    with pytest.raises(wire.ReplyError):
        wire.error_from(wire.Frame(0x07, b"\x00\x00\x00"))


def test_error_codes_in_words() -> None:
    assert wire.error_words(0) == "no error"
    assert wire.error_words(3) == "joint 3 is past its limit"
    assert wire.error_words(17) == "collision protection"
    assert wire.error_words(32) == "no solution for the pose"
    assert wire.error_words(99) == "error code 99"


def test_the_module_carries_the_maker_s_licence() -> None:
    text = inspect.getsource(wire)
    assert "Copyright () 2020 Elephant Robotics" in text and "MIT License" in text
    assert "cbcde96238af4a1a30a6ee38ba584164ea8aae00340c5afc0e7e811366d4adc4" in text
    assert "import serial" not in text

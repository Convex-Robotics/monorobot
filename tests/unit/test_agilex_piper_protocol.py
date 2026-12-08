"""The AgileX arms' CAN frames, byte for byte, and the firmware profiles, against numbers worked out by hand from the
maker's protocol (big-endian; 0.001 degree, 0.001 mm, 0.1 degree for the arm's own limits)."""

from __future__ import annotations

import math

import pytest

from monorobot.hal.adapters.agilex_piper import protocol as wire

pytestmark = pytest.mark.unit


def test_a_known_angle_is_the_known_bytes() -> None:
    frames = wire.joint_frames([0.0, math.pi / 2, -math.pi / 2, math.radians(1.0), math.radians(-0.001), 0.0])
    assert frames == [
        (0x155, bytes.fromhex("00000000" "00015f90")),        # 0 and 90 000 thousandths of a degree
        (0x156, bytes.fromhex("fffea070" "000003e8")),        # -90 000 and 1 000
        (0x157, bytes.fromhex("ffffffff" "00000000")),        # -1 (one thousandth of a degree)
    ]


def test_a_seventh_joint_rides_alone_on_its_own_frame() -> None:
    frames = wire.joint_frames([0.0] * 6 + [math.radians(45.0)])
    assert [frame_id for frame_id, _ in frames] == [0x155, 0x156, 0x157, 0x170]
    assert frames[3][1] == bytes.fromhex("0000afc8" "00000000")    # 45 000


def test_the_joint_feedback_of_the_maker_s_candump_reads_as_degrees() -> None:
    # The NERO first-use guide's candump: "2A5 [8] FF FF F5 24 FF FF F8 DE".
    first, second = wire.pair(bytes.fromhex("fffff524fffff8de"))
    assert (first, second) == (-2780, -1826)
    assert wire.from_millidegrees(first) == pytest.approx(math.radians(-2.78))


def test_the_mode_frame_asks_can_control_a_planned_move_and_a_percent() -> None:
    assert wire.mode_frame(wire.MOVE_J, 30) == (0x151, bytes.fromhex("01011e0000000000"))
    assert wire.mode_frame(wire.MOVE_P, 100) == (0x151, bytes.fromhex("0100640000000000"))
    with pytest.raises(ValueError):
        wire.mode_frame(0x04, 50)                  # the MIT mode is never sent
    with pytest.raises(ValueError):
        wire.mode_frame(wire.MOVE_J, 101)


def test_the_stop_the_reset_and_enable() -> None:
    assert wire.stop_frame() == (0x150, bytes.fromhex("0100000000000000"))
    assert wire.reset_frame() == (0x150, bytes.fromhex("0200000000000000"))
    assert wire.enable_frame(7) == (0x471, bytes.fromhex("0702000000000000"))
    assert wire.enable_frame(0xFF) == (0x471, bytes.fromhex("ff02000000000000"))


def test_a_known_pose_is_the_known_bytes() -> None:
    frames = wire.pose_frames((0.1, -0.2, 0.3), (math.pi, 0.0, -math.pi / 2))
    assert frames == [
        (0x152, bytes.fromhex("000186a0" "fffcf2c0")),        # 100 000 and -200 000 thousandths of a mm
        (0x153, bytes.fromhex("000493e0" "0002bf20")),        # 300 000, then 180 000 thousandths of a degree
        (0x154, bytes.fromhex("00000000" "fffea070")),        # 0 and -90 000
    ]


def test_the_gripper_frame_is_stroke_effort_and_enable() -> None:
    assert wire.gripper_frame(0.035, 1.0) == (0x159, bytes.fromhex("000088b8" "03e8" "01" "00"))
    assert wire.decode_gripper(bytes.fromhex("000088b8" "03e8" "4000")) == (pytest.approx(0.035), 1.0)


def test_the_questions_and_their_answers() -> None:
    assert wire.limit_query_frame(3) == (0x472, bytes.fromhex("0301000000000000"))
    assert wire.tool_speed_query_frame() == (0x477, bytes.fromhex("0100000003000000"))
    assert wire.firmware_query_frame() == (0x4AF, bytes.fromhex("0100000000000000"))
    # Joint 1: upper 150.0 degrees, lower -150.0, top speed 3.000 rad/s.
    answer = wire.decode_limit(bytes.fromhex("01" "05dc" "fa24" "0bb8" "00"))
    assert (answer.joint, answer.top_speed) == (1, 3.0)
    assert (answer.lo, answer.hi) == (pytest.approx(math.radians(-150.0)), pytest.approx(math.radians(150.0)))
    assert wire.decode_tool_speed(bytes.fromhex("01f403e801f401f4")) == 0.5


def test_the_status_frame() -> None:
    status = wire.decode_status(bytes.fromhex("01" "07" "01" "00" "01" "00" "0003"))
    assert status == wire.Status(control_mode=0x01, arm_status=0x07, mode_feedback=0x01, teach_status=0,
                                 motion_status=1, trajectory=0, error_code=3)
    assert wire.ARM_STATES[status.arm_status] == "collision"
    assert wire.driver_enabled(bytes.fromhex("00f0002620400000")) is True
    assert wire.driver_enabled(bytes.fromhex("00f0002620000000")) is False


def test_what_moves_the_arm() -> None:
    moving = [wire.mode_frame(wire.MOVE_J, 10), *wire.joint_frames([0.0] * 7), *wire.pose_frames((0, 0, 0), (0, 0, 0)),
              wire.gripper_frame(0.0, 1.0), wire.enable_frame(7), wire.reset_frame(), (0x15A, bytes(8))]
    still = [wire.stop_frame(), wire.limit_query_frame(1), wire.tool_speed_query_frame(), wire.firmware_query_frame()]
    assert all(wire.is_motion(*frame) for frame in moving)
    assert not any(wire.is_motion(*frame) for frame in still)
    # A stop frame that also asks to replay a taught trajectory is not a plain stop.
    assert wire.is_motion(0x150, bytes.fromhex("0100030000000000"))


def test_numbers_too_big_for_a_frame_are_refused() -> None:
    with pytest.raises(ValueError):
        wire.to_millidegrees(1e9)
    with pytest.raises(ValueError):
        wire.to_micrometres(1e4)
    with pytest.raises(ValueError):
        wire.joint_frames([0.0] * 5)


@pytest.mark.parametrize(("roll", "pitch", "yaw"), [(0.0, 0.0, 0.0), (0.3, -0.4, 1.2), (math.pi - 0.01, 0.2, -2.0)])
def test_rotations_round_trip(roll: float, pitch: float, yaw: float) -> None:
    quat = wire.rpy_to_quat(roll, pitch, yaw)
    assert sum(q * q for q in quat) == pytest.approx(1.0)
    assert wire.quat_to_rpy(*quat) == pytest.approx((roll, pitch, yaw))


def test_a_quarter_turn_about_z_is_yaw() -> None:
    assert wire.rpy_to_quat(0.0, 0.0, math.pi / 2) == pytest.approx((0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)))
    with pytest.raises(ValueError):
        wire.quat_to_rpy(0.0, 0.0, 0.0, 0.0)


# ---------------------------------------------------------------------------------------------- firmware


def test_the_firmware_text_is_found_in_the_joined_answer() -> None:
    joined = b"\x00\x01S-V1.8-8\x00\x00\x00\x00\x00\x00"
    assert wire.firmware_text(joined, wire.PIPER) == "S-V1.8-8"
    assert wire.firmware_text(joined, wire.NERO) is None
    assert wire.says_piper(joined)
    assert wire.firmware_text(b"\x00\x011.12\x00\x00", wire.NERO) == "1.12"
    assert wire.firmware_text(b"\x00\x011.12\x00\x00", wire.PIPER) is None
    assert wire.firmware_text(b"\x00\x01S-V1.", wire.PIPER) is None          # not all of it yet


PIPER_PROFILES = [
    ("S-V1.6-3", "default", 0x04, True), ("S-V1.8-2", "default", 0x04, True), ("S-V1.8-3", "v183", 0x04, True),
    ("S-V1.8-4", "v183", 0x04, True), ("S-V1.8-5", "v183", 0x04, False), ("S-V1.8-7", "v183", 0x04, False),
    ("S-V1.8-8", "v188", 0x06, False), ("S-V1.8-9", "v189", 0x06, False), ("S-V1.8-12", "v189", 0x06, False),
]


@pytest.mark.parametrize(("version", "name", "mit", "reset_to_leave"), PIPER_PROFILES)
def test_each_piper_firmware_picks_its_profile(version: str, name: str, mit: int, reset_to_leave: bool) -> None:
    profile = wire.profile_for(wire.PIPER, version)
    assert (profile.name, profile.mit_mode_code, profile.reset_to_leave_mit) == (name, mit, reset_to_leave)
    assert not profile.poses_need_correction
    assert not wire.is_newer_than_known(profile)


NERO_PROFILES = [
    ("1.9", "default", 0x04, True), ("1.10", "default", 0x04, True), ("1.11", "v111", 0x06, False),
    ("1.12", "v112", 0x06, False), ("1.19", "v112", 0x06, False), ("1.20", "v120", 0x06, False),
    ("1.21", "v121", 0x06, False),
]


@pytest.mark.parametrize(("version", "name", "mit", "poses"), NERO_PROFILES)
def test_each_nero_firmware_picks_its_profile(version: str, name: str, mit: int, poses: bool) -> None:
    profile = wire.profile_for(wire.NERO, version)
    assert (profile.name, profile.mit_mode_code) == (name, mit)
    assert profile.poses_need_correction == poses
    assert not profile.reset_to_leave_mit


def test_a_newer_firmware_takes_the_newest_profile_and_says_so() -> None:
    assert wire.profile_for(wire.PIPER, "S-V1.9-0").name == "v189"
    assert wire.is_newer_than_known(wire.profile_for(wire.PIPER, "S-V1.9-0"))
    assert wire.profile_for(wire.NERO, "1.30").name == "v121"
    assert wire.is_newer_than_known(wire.profile_for(wire.NERO, "1.30"))


@pytest.mark.parametrize(("line", "version"), [("piper", "1.12"), ("piper", "S-V1.8"), ("nero", "S-V1.8-8"),
                                               ("nero", "banana"), ("arm", "1.0")])
def test_a_version_of_the_wrong_line_is_refused(line: str, version: str) -> None:
    with pytest.raises(ValueError):
        wire.profile_for(line, version)

"""The AgileX arms' CAN messages: ids, units and byte layouts, and the firmware profiles. Standard library only.

Written from the maker's MIT ``piper_sdk`` 0.6.2 (``piper_sdk/piper_msgs/msg_v2/can_id.py``, the message files under
``piper_msgs/msg_v2/`` and ``protocol/protocol_v2/piper_protocol_v2.py``, commit
c9e8a28174e71eeaac448593cb65f8ab258a92fe) and, for the model and firmware differences, the documents of the maker's
``pyAgxArm`` 1.0.0 (``docs/piper/firmware_reference.md``, ``docs/nero/firmware_reference.md``,
``docs/piper/piper_api.md``, ``docs/nero/nero_api.md``, commit d90e234ba8e408cfa964b38aa9120b3131fc9f85). No code of
either is copied; every number here is a fact read from them. Read 2026-11-11.

Every multi-byte field is big-endian. Angles travel in 0.001 degree, positions in 0.001 mm, the gripper's stroke in
0.001 mm and its effort in 0.001 N m, and the arm's own joint limits in 0.1 degree.

NERO's seventh joint: no protocol table in those sources names its frames. This module sends its target on
``0x170`` (the documents list ``0x155``, ``0x156``, ``0x157`` and ``0x170`` as the frames that carry a NERO leader's
seven joint angles) and reads it from ``0x2A9`` (the ``candump`` example of the NERO first-use guide shows ``0x2A9``
after the six-joint feedback ``0x2A5`` to ``0x2A7``). Both are unconfirmed on a real NERO.

NERO's motor enable: this module enables every motor of a NERO with ``0xFF`` in byte 0 of ``0x471``. The source is
that pyAgxArm's ``enable()`` takes ``255`` for every joint of a NERO (``docs/nero/nero_api.md:1427, 1434``); that the
number goes on the wire unchanged is not written in those sources, so it too is unconfirmed on a real NERO. A Piper
gets ``7``, as piper_sdk 0.6.2 sends it.
"""

from __future__ import annotations

import math
import re
import struct
from collections.abc import Sequence
from dataclasses import dataclass

# ---------------------------------------------------------------------------------------------- ids

EMERGENCY_STOP = 0x150         # motion control 1: byte 0 is the emergency stop word
MODE = 0x151                   # motion control 2: control mode, move mode, speed percent, MIT flag
POSE_COMMAND = (0x152, 0x153, 0x154)    # x and y; z and rx; ry and rz
JOINT_COMMAND = (0x155, 0x156, 0x157)   # joints 1 and 2; 3 and 4; 5 and 6
JOINT7_COMMAND = 0x170         # NERO's seventh joint (see the module docstring)
GRIPPER_COMMAND = 0x159
MIT_COMMANDS = tuple(range(0x15A, 0x160))
ENABLE = 0x471                 # motor enable or disable
LIMIT_QUERY = 0x472            # ask one joint's angle limits and top speed
LIMIT_ANSWER = 0x473
PARAM_QUERY = 0x477            # parameter enquiry; 0x01 asks the tool's speed limits
TOOL_SPEED_ANSWER = 0x478
FIRMWARE = 0x4AF               # the firmware query and its answers share the id

STATUS = 0x2A1
POSE_FEEDBACK = (0x2A2, 0x2A3, 0x2A4)
JOINT_FEEDBACK = (0x2A5, 0x2A6, 0x2A7)
GRIPPER_FEEDBACK = 0x2A8
JOINT7_FEEDBACK = 0x2A9        # NERO's seventh joint (see the module docstring)
DRIVER_FEEDBACK_FIRST = 0x261  # one low-speed driver frame per joint: 0x261 is joint 1

# ---------------------------------------------------------------------------------------------- words

STOP_NOW = 0x01                # 0x150 byte 0: the electronic emergency stop, a damped descent
RESET = 0x02                   # 0x150 byte 0: "resume", which resets the arm and lets it go limp at once
CAN_CONTROL = 0x01             # 0x151 byte 0
MOVE_P, MOVE_J = 0x00, 0x01    # 0x151 byte 1: the controller's planned pose move and joint move
POSITION_SPEED = 0x00          # 0x151 byte 3: position and speed mode (never 0xAD, the MIT pass-through)
ENABLE_ON = 0x02               # 0x471 byte 1
GRIPPER_ENABLE = 0x01          # 0x159 byte 6
ASK_TOOL_SPEEDS = 0x01         # 0x477 byte 0
NO_LOAD_CHANGE = 0x03          # 0x477 byte 4: "invalid", so the query changes no payload setting
ASK_ANGLE_AND_SPEED = 0x01     # 0x472 byte 1
DRIVER_ENABLED_BIT = 1 << 6    # low-speed driver frame byte 5

CONTROL_MODES = {
    0x00: "standby", 0x01: "CAN control", 0x02: "teaching", 0x03: "Ethernet control", 0x04: "Wi-Fi control",
    0x05: "remote control", 0x06: "leader (linkage teaching input)", 0x07: "offline trajectory", 0x08: "TCP control",
}
ARM_STATES = {
    0x00: "normal", 0x01: "emergency stop", 0x02: "no solution", 0x03: "singular point",
    0x04: "target past a limit", 0x05: "joint communication error", 0x06: "joint brake not released",
    0x07: "collision", 0x08: "overspeed while dragged", 0x09: "joint error", 0x0A: "other error",
    0x0B: "teaching record", 0x0C: "teaching execution", 0x0D: "teaching pause",
    0x0E: "main controller over temperature", 0x0F: "release resistor over temperature",
}
NORMAL, STOPPED_BY_EMERGENCY = 0x00, 0x01
REACHED = 0x00                 # motion status: the target is reached; 0x01 while it is not


def _i32(value: int) -> bytes:
    return struct.pack(">i", value)


def _u16(value: int) -> bytes:
    return struct.pack(">H", value)


def _pad(data: bytes) -> bytes:
    return data + bytes(8 - len(data))


# ---------------------------------------------------------------------------------------------- units

def to_millidegrees(rad: float) -> int:
    """Radians to the wire's 0.001 degree, rounded."""
    value = round(math.degrees(rad) * 1000.0)
    if not -(2 ** 31) <= value < 2 ** 31:
        raise ValueError(f"{rad} rad does not fit in a joint frame")
    return value


def from_millidegrees(value: int) -> float:
    return math.radians(value / 1000.0)


def to_micrometres(metres: float) -> int:
    """Metres to the wire's 0.001 mm, rounded."""
    value = round(metres * 1_000_000.0)
    if not -(2 ** 31) <= value < 2 ** 31:
        raise ValueError(f"{metres} m does not fit in a pose frame")
    return value


def from_micrometres(value: int) -> float:
    return value / 1_000_000.0


def pair(data: bytes) -> tuple[int, int]:
    """The two signed 32-bit numbers of a joint or pose frame."""
    return struct.unpack(">ii", bytes(data[:8]))


# ---------------------------------------------------------------------------------------------- commands

def stop_frame() -> tuple[int, bytes]:
    """The electronic emergency stop: the arm lowers itself slowly with damping, and stays stopped until reset."""
    return EMERGENCY_STOP, _pad(bytes([STOP_NOW]))


def reset_frame() -> tuple[int, bytes]:
    """The reset after a stop. The arm goes limp at once, so it falls from wherever it is."""
    return EMERGENCY_STOP, _pad(bytes([RESET]))


def mode_frame(move_mode: int, percent: int) -> tuple[int, bytes]:
    """CAN control, the given planned move mode, the speed percent (1 to 100), position and speed mode."""
    if move_mode not in (MOVE_P, MOVE_J):
        raise ValueError(f"move mode 0x{move_mode:02x} is not one this driver sends")
    if not isinstance(percent, int) or not 0 <= percent <= 100:
        raise ValueError(f"the speed percent must be 0 to 100, not {percent!r}")
    return MODE, _pad(bytes([CAN_CONTROL, move_mode, percent, POSITION_SPEED]))


def joint_frames(joints: Sequence[float]) -> list[tuple[int, bytes]]:
    """The joint targets (radians), two to a frame; a seventh joint goes alone on its own frame."""
    if len(joints) not in (6, 7):
        raise ValueError(f"an AgileX arm takes 6 or 7 joints, not {len(joints)}")
    values = [to_millidegrees(v) for v in joints]
    frames = [(frame_id, _i32(values[2 * i]) + _i32(values[2 * i + 1])) for i, frame_id in enumerate(JOINT_COMMAND)]
    if len(values) == 7:
        frames.append((JOINT7_COMMAND, _pad(_i32(values[6]))))
    return frames


def pose_frames(position: Sequence[float], rpy: Sequence[float]) -> list[tuple[int, bytes]]:
    """The tool target: metres and roll, pitch, yaw in radians (``R = Rz(yaw) Ry(pitch) Rx(roll)``)."""
    x, y, z = (to_micrometres(v) for v in position)
    rx, ry, rz = (to_millidegrees(v) for v in rpy)
    return [(POSE_COMMAND[0], _i32(x) + _i32(y)), (POSE_COMMAND[1], _i32(z) + _i32(rx)),
            (POSE_COMMAND[2], _i32(ry) + _i32(rz))]


def gripper_frame(width_m: float, force_n: float) -> tuple[int, bytes]:
    """The gripper's stroke (metres) and effort, enabled. The effort travels in thousandths."""
    stroke = to_micrometres(width_m)
    effort = round(force_n * 1000.0)
    if not 0 <= effort <= 0xFFFF:
        raise ValueError(f"gripper force {force_n} does not fit")
    return GRIPPER_COMMAND, _i32(stroke) + _u16(effort) + bytes([GRIPPER_ENABLE, 0x00])


def enable_frame(motors: int) -> tuple[int, bytes]:
    """Enable the motors: ``7`` on a Piper (as the maker's SDK does), ``0xFF`` for every motor of a NERO (unconfirmed,
    see the module docstring)."""
    return ENABLE, _pad(bytes([motors, ENABLE_ON]))


def limit_query_frame(joint: int) -> tuple[int, bytes]:
    """Ask joint ``joint`` (1-based) for its angle limits and top speed; it answers on ``LIMIT_ANSWER``."""
    return LIMIT_QUERY, _pad(bytes([joint, ASK_ANGLE_AND_SPEED]))


def tool_speed_query_frame() -> tuple[int, bytes]:
    """Ask the tool's speed and acceleration limits; the arm answers on ``TOOL_SPEED_ANSWER``."""
    return PARAM_QUERY, _pad(bytes([ASK_TOOL_SPEEDS, 0x00, 0x00, 0x00, NO_LOAD_CHANGE]))


def firmware_query_frame() -> tuple[int, bytes]:
    return FIRMWARE, _pad(bytes([0x01]))


def is_motion(frame_id: int, data: bytes) -> bool:
    """Whether a frame sent to the arm can move it: a planned move, its mode, the gripper, enabling the motors, the
    MIT pass-through, or the reset (which lets the arm fall). The emergency stop and the queries are not."""
    if frame_id in (MODE, GRIPPER_COMMAND, ENABLE, JOINT7_COMMAND, *POSE_COMMAND, *JOINT_COMMAND, *MIT_COMMANDS):
        return True
    if frame_id == EMERGENCY_STOP:
        return bytes(data[:1]) != bytes([STOP_NOW]) or any(bytes(data[1:3]))
    return False


# ---------------------------------------------------------------------------------------------- feedback

@dataclass(frozen=True)
class Status:
    """The arm's status frame, ``0x2A1``."""

    control_mode: int
    arm_status: int
    mode_feedback: int
    teach_status: int
    motion_status: int
    trajectory: int
    error_code: int


def decode_status(data: bytes) -> Status:
    b = bytes(data[:8])
    return Status(b[0], b[1], b[2], b[3], b[4], b[5], struct.unpack(">H", b[6:8])[0])


@dataclass(frozen=True)
class JointLimit:
    """One joint's answer to ``limit_query_frame``: radians, and radians a second."""

    joint: int
    lo: float
    hi: float
    top_speed: float


def decode_limit(data: bytes) -> JointLimit:
    b = bytes(data[:8])
    joint = b[0]
    hi, lo = struct.unpack(">hh", b[1:5])
    speed = struct.unpack(">H", b[5:7])[0]
    return JointLimit(joint, math.radians(lo / 10.0), math.radians(hi / 10.0), speed / 1000.0)


def decode_tool_speed(data: bytes) -> float:
    """The tool's top linear speed, m/s, from ``TOOL_SPEED_ANSWER``."""
    return struct.unpack(">H", bytes(data[:2]))[0] / 1000.0


def decode_gripper(data: bytes) -> tuple[float, float]:
    """The gripper's stroke (metres) and effort, from ``GRIPPER_FEEDBACK``."""
    stroke = struct.unpack(">i", bytes(data[:4]))[0]
    effort = struct.unpack(">h", bytes(data[4:6]))[0]
    return from_micrometres(stroke), effort / 1000.0


def driver_enabled(data: bytes) -> bool:
    """A low-speed driver frame says its joint's motor is enabled."""
    return bool(bytes(data[5:6])[0] & DRIVER_ENABLED_BIT) if len(data) > 5 else False


# ---------------------------------------------------------------------------------------------- firmware

PIPER, NERO = "piper", "nero"
_PIPER_VERSION = re.compile(rb"S-V(\d+)\.(\d+)-(\d+)")
_NERO_VERSION = re.compile(rb"(?<![\d.])(\d+)\.(\d{1,2})(?![\d.])")
_PIPER_WORDS = re.compile(r"S-V(\d+)\.(\d+)-(\d+)")
_NERO_WORDS = re.compile(r"(\d+)\.(\d{1,2})")


@dataclass(frozen=True)
class Profile:
    """What this driver does differently for one firmware. The names are the maker's SDK profile names."""

    name: str
    line: str                      # PIPER or NERO
    version: str                   # as the arm says it: "S-V1.8-8", "1.12"
    mit_mode_code: int             # what the status frame's mode feedback says in MIT pass-through
    # A Piper below S-V1.8-5 in the fast follower mode takes no planned move until it is reset (pyAgxArm's move_js
    # note, docs/piper/piper_api.md:1778). The maker's SDK enters that mode with move J and the 0xAD flag, so the
    # status frame says move J and the mode cannot be seen: the driver moves such an arm only once it is known fresh.
    reset_to_leave_mit: bool = False
    # NERO 1.10 and older send and take poses in a form the maker's SDK corrects; this driver does not, so it
    # refuses poses there.
    poses_need_correction: bool = False


def firmware_text(buffer: bytes, line: str) -> str | None:
    """The version in the bytes the arm sent on ``FIRMWARE``, joined in order; None when there is none yet.

    A Piper says ``S-V<major>.<minor>-<patch>`` (the maker's SDK reads those 8 bytes). A NERO says ``<major>.<minor>``
    (``1.10``); the bytes around it are not documented, so the first such number is taken."""
    if line == PIPER:
        found = _PIPER_VERSION.search(buffer)
        return found.group(0).decode("ascii") if found else None
    if _PIPER_VERSION.search(buffer):
        return None
    found = _NERO_VERSION.search(buffer)
    return found.group(0).decode("ascii") if found else None


def says_piper(buffer: bytes) -> bool:
    return _PIPER_VERSION.search(buffer) is not None


def profile_for(line: str, version: str) -> Profile:
    """The firmware profile of a version string; ValueError when it is not one of the line's.

    Piper: S-V1.8-9 or later ``v189``, S-V1.8-8 ``v188``, S-V1.8-3 to S-V1.8-7 ``v183``, S-V1.8-2 or earlier
    ``default``. NERO: 1.21 or later ``v121``, 1.20 ``v120``, 1.12 to 1.19 ``v112``, 1.11 ``v111``, 1.10 or earlier
    ``default``."""
    if line == PIPER:
        found = _PIPER_WORDS.fullmatch(version.strip())
        if not found:
            raise ValueError(f"{version!r} is not a Piper firmware version (S-V1.8-8, say)")
        number = tuple(int(n) for n in found.groups())
        if number >= (1, 8, 9):
            name = "v189"
        elif number == (1, 8, 8):
            name = "v188"
        elif number >= (1, 8, 3):
            name = "v183"
        else:
            name = "default"
        mit = 0x06 if name in ("v188", "v189") else 0x04
        return Profile(name, PIPER, version.strip(), mit, reset_to_leave_mit=number < (1, 8, 5))
    if line == NERO:
        found = _NERO_WORDS.fullmatch(version.strip())
        if not found:
            raise ValueError(f"{version!r} is not a NERO firmware version (1.12, say)")
        major, minor = (int(n) for n in found.groups())
        number = (major, minor)
        if number >= (1, 21):
            name = "v121"
        elif number == (1, 20):
            name = "v120"
        elif number >= (1, 12):
            name = "v112"
        elif number == (1, 11):
            name = "v111"
        else:
            name = "default"
        return Profile(name, NERO, version.strip(), 0x06 if number >= (1, 11) else 0x04,
                       poses_need_correction=number <= (1, 10))
    raise ValueError(f"unknown arm line {line!r}")


def is_newer_than_known(profile: Profile) -> bool:
    """A version past the newest one the maker's documents describe, run with the newest profile."""
    if profile.line == PIPER:
        found = _PIPER_WORDS.fullmatch(profile.version)
        return found is not None and tuple(int(n) for n in found.groups())[:2] > (1, 8)
    found = _NERO_WORDS.fullmatch(profile.version)
    return found is not None and (int(found.group(1)), int(found.group(2))) > (1, 21)


# ---------------------------------------------------------------------------------------------- rotations

def rpy_to_quat(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    """(qx, qy, qz, qw) of ``R = Rz(yaw) Ry(pitch) Rx(roll)``, the arm's pose convention."""
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy)


def quat_to_rpy(qx: float, qy: float, qz: float, qw: float) -> tuple[float, float, float]:
    """Roll, pitch, yaw of a quaternion, the inverse of ``rpy_to_quat``. ValueError for a zero quaternion."""
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm < 1e-9:
        raise ValueError("orientation is not a rotation: the quaternion has no length")
    qx, qy, qz, qw = qx / norm, qy / norm, qz / norm, qw / norm
    roll = math.atan2(2 * (qw * qx + qy * qz), 1 - 2 * (qx * qx + qy * qy))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (qw * qy - qz * qx))))
    yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    return roll, pitch, yaw


__all__ = [
    "ARM_STATES", "CONTROL_MODES", "DRIVER_FEEDBACK_FIRST", "EMERGENCY_STOP", "ENABLE", "FIRMWARE", "GRIPPER_COMMAND",
    "GRIPPER_FEEDBACK", "JOINT7_COMMAND", "JOINT7_FEEDBACK", "JOINT_COMMAND", "JOINT_FEEDBACK", "LIMIT_ANSWER",
    "LIMIT_QUERY", "MODE", "MOVE_J", "MOVE_P", "NERO", "NORMAL", "PARAM_QUERY", "PIPER", "POSE_COMMAND",
    "POSE_FEEDBACK", "REACHED", "STATUS", "STOPPED_BY_EMERGENCY", "TOOL_SPEED_ANSWER", "JointLimit", "Profile",
    "Status", "decode_gripper", "decode_limit", "decode_status", "decode_tool_speed", "driver_enabled",
    "enable_frame", "firmware_query_frame", "firmware_text", "from_micrometres", "from_millidegrees",
    "gripper_frame", "is_motion", "is_newer_than_known", "joint_frames", "limit_query_frame", "mode_frame", "pair",
    "pose_frames", "profile_for", "quat_to_rpy", "reset_frame", "rpy_to_quat", "says_piper", "stop_frame",
    "to_micrometres", "to_millidegrees", "tool_speed_query_frame",
]

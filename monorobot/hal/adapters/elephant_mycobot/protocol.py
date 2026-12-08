"""The serial commands of the Elephant Robotics M5 arms (myCobot 280, myCobot 320, mechArm 270).

Every frame is ``0xFE 0xFE``, a length byte (the data's length plus 2), the command byte, the data, then ``0xFA``.
Angles are signed 16-bit big-endian integers of degrees times 100. A reply has the same framing and command byte.

The command codes, the framing and the reply parsing are copied from pymycobot 4.0.7 (``pymycobot/common.py``,
``ProtocolCode``, ``DataProcessor._mesg``, ``_process_received``, ``generate.py``; wheel sha256
cbcde96238af4a1a30a6ee38ba584164ea8aae00340c5afc0e7e811366d4adc4), under its MIT licence:

    MIT License

    Copyright () 2020 Elephant Robotics

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

There is no frame for releasing the servos, free mode, power off, or any calibration, id or limit write: each would
let the arm fall or change it for good. ``frame()`` refuses every code not in ``SENT_CODES``.
"""

from __future__ import annotations

import struct
from collections.abc import Sequence
from dataclasses import dataclass

HEADER = 0xFE
FOOTER = 0xFA

SOFTWARE_VERSION = 0x02
GET_ERROR_INFO = 0x07
SET_FRESH_MODE = 0x16
GET_ANGLES = 0x20
SEND_ANGLES = 0x22
STOP = 0x29
IS_IN_POSITION = 0x2A
IS_MOVING = 0x2B
GET_BASIC_VERSION = 0xC1

SENT_CODES = frozenset({
    SOFTWARE_VERSION, GET_ERROR_INFO, SET_FRESH_MODE, GET_ANGLES, SEND_ANGLES, STOP, IS_IN_POSITION, IS_MOVING,
    GET_BASIC_VERSION,
})
MOTION_CODES = frozenset({SEND_ANGLES})

JOINTS = 6
SPEED_RANGE = (1, 100)
# Fresh mode 1: the arm runs the latest command at once. 0 queues them.
FRESH_LATEST = 1
# GET_ERROR_INFO codes (pymycobot 4.0.7 mycobot280.py get_error_information).
ERROR_WORDS = {
    0: "no error",
    **{j: f"joint {j} is past its limit" for j in range(1, 7)},
    **{c: "collision protection" for c in range(16, 20)},
    32: "no solution for the pose",
    33: "no straight-line path to the pose",
    34: "no straight-line path to the pose",
}


class ReplyError(ValueError):
    """A reply that is missing, short, too long or says -1: never read as zeros."""


@dataclass(frozen=True)
class Frame:
    code: int
    data: bytes


def frame(code: int, data: bytes = b"") -> bytes:
    if code not in SENT_CODES:
        raise ValueError(f"0x{code:02X} is not a command this driver sends")
    return bytes([HEADER, HEADER, len(data) + 2, code]) + bytes(data) + bytes([FOOTER])


def encode_angle(degrees: float) -> bytes:
    value = round(float(degrees) * 100)
    if not -32768 <= value <= 32767:
        raise ValueError(f"{degrees} degrees does not fit the arm's angle encoding")
    return struct.pack(">h", value)


def decode_angle(data: bytes) -> float:
    return struct.unpack(">h", bytes(data))[0] / 100.0


def _angles(angles_deg: Sequence[float]) -> bytes:
    if len(angles_deg) != JOINTS:
        raise ValueError(f"the arm takes {JOINTS} angles, not {len(angles_deg)}")
    return b"".join(encode_angle(a) for a in angles_deg)


def _speed(speed: int) -> int:
    if isinstance(speed, bool) or not isinstance(speed, int) or not SPEED_RANGE[0] <= speed <= SPEED_RANGE[1]:
        raise ValueError(f"the arm's speed is a whole number from 1 to 100, not {speed!r}")
    return speed


def get_angles() -> bytes:
    return frame(GET_ANGLES)


def send_angles(angles_deg: Sequence[float], speed: int) -> bytes:
    return frame(SEND_ANGLES, _angles(angles_deg) + bytes([_speed(speed)]))


def stop() -> bytes:
    return frame(STOP)


def is_in_position(angles_deg: Sequence[float]) -> bytes:
    """The trailing flag 0 asks about angles, not coordinates."""
    return frame(IS_IN_POSITION, _angles(angles_deg) + bytes([0]))


def is_moving() -> bytes:
    return frame(IS_MOVING)


def get_error_info() -> bytes:
    return frame(GET_ERROR_INFO)


def software_version() -> bytes:
    return frame(SOFTWARE_VERSION)


def get_basic_version() -> bytes:
    return frame(GET_BASIC_VERSION)


def set_fresh_mode(mode: int = FRESH_LATEST) -> bytes:
    if mode not in (0, 1):
        raise ValueError(f"fresh mode is 0 or 1, not {mode!r}")
    return frame(SET_FRESH_MODE, bytes([mode]))


def split_frames(buffer: bytes) -> tuple[list[Frame], bytes]:
    """The whole frames in ``buffer`` and the incomplete rest. Bytes that cannot start a frame are dropped."""
    frames: list[Frame] = []
    data = bytes(buffer)
    i = 0
    while True:
        start = data.find(bytes([HEADER, HEADER]), i)
        if start < 0:
            # Keep a last 0xFE: it may be the first byte of the next header.
            return frames, data[-1:] if data[-1:] == bytes([HEADER]) else b""
        if len(data) - start < 4:
            return frames, data[start:]
        length = data[start + 2]
        if length == HEADER:
            # Three 0xFE in a row: the header starts one later.
            i = start + 1
            continue
        if length < 2 or length > 64:
            i = start + 2
            continue
        end = start + 3 + length
        if len(data) < end:
            return frames, data[start:]
        if data[end - 1] != FOOTER:
            i = start + 2
            continue
        frames.append(Frame(code=data[start + 3], data=data[start + 4:end - 1]))
        i = end


def _check(reply: Frame | None, code: int, what: str) -> bytes:
    if reply is None:
        raise ReplyError(f"the arm did not answer {what}")
    if reply.code != code:
        raise ReplyError(f"the arm answered {what} with command 0x{reply.code:02X}")
    if not reply.data:
        raise ReplyError(f"the arm answered {what} with no data")
    return reply.data


def angles_from(reply: Frame | None) -> list[float]:
    data = _check(reply, GET_ANGLES, "the angle question")
    if len(data) == 2 and struct.unpack(">h", data)[0] == -1:
        raise ReplyError("the arm answered the angle question with -1")
    if len(data) != 2 * JOINTS:
        raise ReplyError(f"the arm answered the angle question with {len(data)} bytes, not {2 * JOINTS}")
    return [decode_angle(data[i:i + 2]) for i in range(0, len(data), 2)]


def flag_from(reply: Frame | None, code: int, what: str) -> bool:
    data = _check(reply, code, what)
    if len(data) != 1 or data[0] not in (0, 1):
        raise ReplyError(f"the arm answered {what} with {data.hex()}, not 0 or 1")
    return data[0] == 1


def version_from(reply: Frame | None, code: int, what: str) -> float:
    """One byte of tenths (``35`` is 3.5); 0 and 0xFF are no version."""
    data = _check(reply, code, what)
    if len(data) != 1 or data[0] in (0, 0xFF):
        raise ReplyError(f"the arm answered {what} with {data.hex()}, not a version")
    return round(data[0] / 10.0, 2)


def error_from(reply: Frame | None) -> int:
    """One byte, or two where the second is the code, as pymycobot reads them."""
    data = _check(reply, GET_ERROR_INFO, "the error question")
    if len(data) == 1:
        return data[0]
    if len(data) == 2:
        return data[1]
    raise ReplyError(f"the arm answered the error question with {len(data)} bytes")


def error_words(code: int) -> str:
    return ERROR_WORDS.get(code, f"error code {code}")


__all__ = [
    "ERROR_WORDS", "FOOTER", "FRESH_LATEST", "GET_ANGLES", "GET_BASIC_VERSION", "GET_ERROR_INFO", "HEADER",
    "IS_IN_POSITION", "IS_MOVING", "JOINTS", "MOTION_CODES", "SEND_ANGLES", "SENT_CODES", "SET_FRESH_MODE",
    "SOFTWARE_VERSION", "SPEED_RANGE", "STOP", "Frame", "ReplyError", "angles_from", "decode_angle", "encode_angle",
    "error_from", "error_words", "flag_from", "frame", "get_angles", "get_basic_version", "get_error_info",
    "is_in_position", "is_moving", "send_angles", "set_fresh_mode", "software_version", "split_frames", "stop",
    "version_from",
]

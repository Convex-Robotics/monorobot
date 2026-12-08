"""A stand-in for an AgileX arm on CAN, written from the maker's protocol: it answers the firmware, limit and tool
speed questions, pushes status, joint, pose, gripper and driver frames, and runs the planned moves it is sent.

It is a ``CanResponder`` for ``tests.robots.fake_can.fake_can_module``. Its joints move toward the last joint target
at the commanded percent of ``TOP_SPEED_RAD_S``; a pose move slides the reported pose the same way (``pose_speedup``
times faster, as a joint-interpolated move whose tool outruns its percent), and drives the joints toward
``pose_solution`` when that is set, as the controller's own solution of the pose. The damped stop
freezes the joints where they are and marks the status an emergency stop; the reset clears it and turns the motors
off. Every frame it is sent is checked against the layouts of ``protocol.py`` by its own decoding here."""

from __future__ import annotations

import math
import struct
import threading
import time
from collections.abc import Callable, Sequence

from tests.robots.fake_can import Frame, fake_can_module
from tests.robots.record import Recorder

TOP_SPEED_RAD_S = 3.0           # what the fake reports as every joint's top speed, and moves at 100 %
TOOL_SPEED_M_S = 0.5            # what it reports as the tool's top speed
GRIPPER_SPEED_M_S = 0.05

# The frames that move the arm: the planned move frames and their mode, the gripper, enabling the motors, the MIT
# pass-through, and the reset. Written apart from the driver's own list.
_MOVING_IDS = frozenset({0x151, 0x152, 0x153, 0x154, 0x155, 0x156, 0x157, 0x159, 0x170, 0x471,
                         0x15A, 0x15B, 0x15C, 0x15D, 0x15E, 0x15F})


def moves(frame: Frame) -> bool:
    if frame.arbitration_id in _MOVING_IDS:
        return True
    if frame.arbitration_id == 0x150:
        return frame.data[:1] != b"\x01" or any(frame.data[1:3])
    return False


def is_stop(frame_id: str, data: bytes) -> bool:
    return frame_id == "0x150" and data[:1] == b"\x01"


def _i32(v: int) -> bytes:
    return struct.pack(">i", v)


def _mdeg(rad: float) -> int:
    return round(math.degrees(rad) * 1000)


class FakePiper:
    """One arm. ``joints`` is 6 for a Piper, 7 for a NERO. ``firmware`` is the version string it says;
    ``firmware_bytes`` overrides the bytes of its answer (None: answer nothing)."""

    def __init__(self, *, joints: int = 6, firmware: str = "S-V1.8-8", firmware_bytes: bytes | None = b"",
                 limits_deg: Sequence[tuple[float, float]] | None = None, start: Sequence[float] | None = None,
                 has_gripper: bool = True) -> None:
        self.count = joints
        self.firmware = firmware
        self._firmware_bytes = firmware_bytes
        self.limits_deg = list(limits_deg) if limits_deg is not None else [(-150.0, 150.0)] * joints
        self.q = list(start) if start is not None else [0.0] * joints
        self.target: list[float] | None = None
        self.pose = [0.056, 0.0, 0.213, 0.0, math.radians(85.0), 0.0]    # metres and radians
        self.pose_target: list[float] | None = None
        self.gripper = 0.0
        self.gripper_target: float | None = None
        self.has_gripper = has_gripper
        self.enabled = False
        self.arm_status = 0x00
        self.control_mode = 0x00
        self.mode_feedback = 0x01
        self.percent = 0
        self.move_mode: int | None = None
        self.silent = False             # pushes nothing and answers nothing, as an arm that is off
        self.answers_limits = True
        self.answers_tool_speed = True
        self.ignore_moves = False       # takes the frames but never moves, as a blocked arm
        self.pose_solution: list[float] | None = None    # the joints a pose move drives toward, when set
        self.pose_speedup = 1.0         # how much faster than its percent a pose move slides the tool
        self.lock = threading.Lock()
        self._pending: dict[int, int] = {}
        self._last = time.monotonic()
        self.decoded: list[tuple[str, tuple]] = []

    # ------------------------------------------------------------------------------------------ answers

    def _firmware_frames(self) -> list[Frame]:
        if self._firmware_bytes is None:
            return []
        text = self._firmware_bytes or self.firmware.encode("ascii")
        padded = b"\x00\x01" + text + b"\x00" * (14 - len(text))      # some bytes before and after, as on the wire
        return [Frame(0x4AF, padded[i:i + 8].ljust(8, b"\x00")) for i in range(0, len(padded), 8)]

    def on_frame(self, frame: Frame) -> list[Frame]:
        if self.silent:
            return []
        fid, data = frame.arbitration_id, bytes(frame.data)
        with self.lock:
            if fid == 0x4AF:
                self.decoded.append(("firmware?", ()))
                return self._firmware_frames()
            if fid == 0x472:
                joint = data[0]
                self.decoded.append(("limits?", (joint, data[1])))
                if not self.answers_limits or not 1 <= joint <= self.count:
                    return []
                lo, hi = self.limits_deg[joint - 1]
                body = bytes([joint]) + struct.pack(">hhH", round(hi * 10), round(lo * 10),
                                                     round(TOP_SPEED_RAD_S * 1000)) + b"\x00"
                return [Frame(0x473, body)]
            if fid == 0x477:
                self.decoded.append(("params?", tuple(data)))
                if not self.answers_tool_speed or data[0] != 0x01:
                    return []
                return [Frame(0x478, struct.pack(">HHHH", round(TOOL_SPEED_M_S * 1000), 1000, 500, 500))]
            if fid == 0x150:
                self.decoded.append(("stop" if data[0] == 0x01 else "reset", (data[0],)))
                if data[0] == 0x01:
                    self.arm_status = 0x01
                    self.target = self.pose_target = self.gripper_target = None
                elif data[0] == 0x02:
                    self.arm_status = 0x00
                    self.enabled = False
                    self.target = self.pose_target = None
                return []
            if fid == 0x471:
                self.decoded.append(("enable", (data[0], data[1])))
                if data[1] == 0x02 and data[0] in (7, 0xFF):
                    self.enabled = True
                return []
            if fid == 0x151:
                self.decoded.append(("mode", (data[0], data[1], data[2], data[3])))
                self.control_mode, self.move_mode, self.percent = data[0], data[1], data[2]
                self.mode_feedback = data[1]
                return []
            if fid in (0x155, 0x156, 0x157):
                a, b = struct.unpack(">ii", data)
                first = 2 * (fid - 0x155)
                self._pending[first], self._pending[first + 1] = a, b
                self.decoded.append(("joints", (fid, a, b)))
                if self.count == 6 and fid == 0x157:
                    self._take_joints()
                return []
            if fid == 0x170:
                self._pending[6] = struct.unpack(">i", data[:4])[0]
                self.decoded.append(("joint7", (self._pending[6],)))
                if self.count == 7:
                    self._take_joints()
                return []
            if fid in (0x152, 0x153, 0x154):
                a, b = struct.unpack(">ii", data)
                self.decoded.append(("pose", (fid, a, b)))
                first = 2 * (fid - 0x152)
                self._pending[100 + first], self._pending[101 + first] = a, b
                if fid == 0x154:
                    self._take_pose()
                return []
            if fid == 0x159:
                stroke, effort = struct.unpack(">iH", data[:6])
                self.decoded.append(("gripper", (stroke, effort, data[6])))
                if self.enabled and self.arm_status == 0 and self.has_gripper:
                    self.gripper_target = stroke / 1_000_000
                return []
            self.decoded.append(("other", (fid, data)))
            return []

    def _take_joints(self) -> None:
        if len(self._pending) < self.count or not self.enabled or self.arm_status != 0 or self.move_mode != 0x01:
            return
        if self.ignore_moves:
            return
        self.target = [math.radians(self._pending[i] / 1000) for i in range(self.count)]

    def _take_pose(self) -> None:
        if not self.enabled or self.arm_status != 0 or self.move_mode != 0x00 or self.ignore_moves:
            return
        p = self._pending
        self.pose_target = [p[100] / 1e6, p[101] / 1e6, p[102] / 1e6, math.radians(p[103] / 1000),
                            math.radians(p[104] / 1000), math.radians(p[105] / 1000)]
        if self.pose_solution is not None:
            self.target = list(self.pose_solution)

    # ------------------------------------------------------------------------------------------ feedback

    def _step(self) -> None:
        now = time.monotonic()
        dt, self._last = now - self._last, now
        fraction = max(self.percent, 1) / 100.0
        if self.target is not None:
            step = TOP_SPEED_RAD_S * fraction * dt
            self.q = [t if abs(t - q) <= step else q + math.copysign(step, t - q) for q, t in zip(self.q, self.target)]
            if self.q == self.target:
                self.target = None
        if self.pose_target is not None:
            step = TOOL_SPEED_M_S * fraction * self.pose_speedup * dt
            delta = [t - p for p, t in zip(self.pose[:3], self.pose_target[:3])]
            distance = math.sqrt(sum(d * d for d in delta))
            if distance <= step:
                self.pose = list(self.pose_target)
                self.pose_target = None
            else:
                self.pose = [p + d / distance * step for p, d in zip(self.pose[:3], delta)] + self.pose[3:]
        if self.gripper_target is not None:
            step = GRIPPER_SPEED_M_S * dt
            if abs(self.gripper_target - self.gripper) <= step:
                self.gripper, self.gripper_target = self.gripper_target, None
            else:
                self.gripper += math.copysign(step, self.gripper_target - self.gripper)

    def periodic(self) -> list[Frame]:
        if self.silent:
            return []
        with self.lock:
            self._step()
            moving = self.target is not None or self.pose_target is not None
            status = bytes([self.control_mode, self.arm_status, self.mode_feedback, 0, 1 if moving else 0, 0, 0, 0])
            q = [_mdeg(v) for v in self.q]
            frames = [Frame(0x2A1, status),
                      Frame(0x2A5, _i32(q[0]) + _i32(q[1])), Frame(0x2A6, _i32(q[2]) + _i32(q[3])),
                      Frame(0x2A7, _i32(q[4]) + _i32(q[5]))]
            if self.count == 7:
                frames.append(Frame(0x2A9, _i32(q[6]) + _i32(0)))
            x, y, z = (round(v * 1e6) for v in self.pose[:3])
            rx, ry, rz = (_mdeg(v) for v in self.pose[3:])
            frames += [Frame(0x2A2, _i32(x) + _i32(y)), Frame(0x2A3, _i32(z) + _i32(rx)),
                       Frame(0x2A4, _i32(ry) + _i32(rz))]
            if self.has_gripper:
                frames.append(Frame(0x2A8, _i32(round(self.gripper * 1e6)) + struct.pack(">h", 0) + b"\x40\x00"))
            enabled = 0x40 if self.enabled else 0x00
            frames += [Frame(0x261 + i, bytes([0, 240, 0, 38, 32, enabled, 0, 0])) for i in range(self.count)]
            return frames


def fake_can_for(arm: FakePiper, recorder: Recorder | None = None, period_s: float = 0.005):
    """The stand-in python-can module wired to ``arm``, and the recorder of what was sent."""
    recorder = recorder or Recorder.still()
    return fake_can_module(arm, recorder, moves=moves, period_s=period_s), recorder


def stand_in(joints: int = 6, **kwargs) -> Callable[[], FakePiper]:
    return lambda: FakePiper(joints=joints, **kwargs)


__all__ = ["TOOL_SPEED_M_S", "TOP_SPEED_RAD_S", "FakePiper", "fake_can_for", "is_stop", "moves", "stand_in"]

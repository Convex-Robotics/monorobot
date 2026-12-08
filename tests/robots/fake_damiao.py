"""A stand-in for the eight Damiao motors of one OpenArm 2.0 arm on one CAN bus, written from the maker's openarm_can
library (``dm_motor_control.cpp``, ``dm_motor_constants.hpp``). Each motor answers with a state frame on its reply
id (0x11..0x18), and turns off after ``timeout_s`` with no command, as the motors' CAN timeout does.
"""

from __future__ import annotations

import struct
import threading
import time
import types
from collections.abc import Mapping, Sequence
from typing import Any

from tests.robots.fake_can import Frame, fake_can_module
from tests.robots.record import Recorder

STILL_RAD = 0.002
# The motor models' MIT scales, joint 1 to the gripper: (position, speed, torque), each +- this.
RANGES = [(12.5, 45.0, 54.0)] * 2 + [(12.5, 10.0, 28.0)] * 2 + [(12.5, 30.0, 10.0)] * 4
GRIPPER = 7


def _to_uint(value: float, low: float, high: float, bits: int) -> int:
    value = min(max(value, low), high)
    return int((value - low) / (high - low) * ((1 << bits) - 1))


def _from_uint(raw: int, low: float, high: float, bits: int) -> float:
    return raw / ((1 << bits) - 1) * (high - low) + low


def decode_mit(index: int, data: bytes) -> tuple[float, float, float, float, float]:
    """(position, speed, kp, kd, torque) of an MIT frame to motor ``index`` (0 to 7)."""
    p_max, v_max, t_max = RANGES[index]
    q = (data[0] << 8) | data[1]
    dq = (data[2] << 4) | (data[3] >> 4)
    kp = ((data[3] & 0xF) << 8) | data[4]
    kd = (data[5] << 4) | (data[6] >> 4)
    tau = ((data[6] & 0xF) << 8) | data[7]
    return (_from_uint(q, -p_max, p_max, 16), _from_uint(dq, -v_max, v_max, 12), _from_uint(kp, 0.0, 500.0, 12),
            _from_uint(kd, 0.0, 5.0, 12), _from_uint(tau, -t_max, t_max, 12))


def decode_posforce(data: bytes) -> tuple[float, int, int]:
    """(position, speed raw, current raw) of a position-force frame."""
    position, speed, current = struct.unpack("<fHH", bytes(data))
    return position, speed, current


class _Motor:
    def __init__(self, position: float) -> None:
        self.position = position
        self.enabled = False
        self.status = 0
        self.mode = 1
        self.last_command = 0.0


class FakeDamiaoArm:
    """``start`` holds the positions, joint 1 to the gripper. ``registers`` maps rid to the value every motor answers
    (``sw_ver`` 14, ``TIMEOUT`` 9, ``CTRL_MODE`` 10, ``can_br`` 35)."""

    def __init__(self, *, start: Sequence[float] | None = None, timeout_s: float | None = None,
                 registers: Mapping[int, int] | None = None, fd: bool = True) -> None:
        self.motors = [_Motor(v) for v in (start if start is not None else [0.0] * 8)]
        self.registers = {14: 0x507, 9: 20_000, 10: 1, 35: 9, **(registers or {})}
        self.unanswered_registers: set[int] = set()
        for motor in self.motors:
            motor.mode = int(self.registers[10])
        self.motors[GRIPPER].mode = 1
        self.timeout_s = timeout_s
        self.fd = fd
        self.load_nm = [0.0] * 8
        self.gripper_block: float | None = None
        self.silent: set[int] = set()
        self.fail_with: type[Exception] | None = None
        self.lock = threading.Lock()
        self.decoded: list[tuple[Any, ...]] = []


    def positions(self) -> list[float]:
        with self.lock:
            return [m.position for m in self.motors]

    def enabled(self) -> list[bool]:
        with self.lock:
            return [m.enabled for m in self.motors]

    def fault(self, index: int, status: int = 0xA) -> None:
        with self.lock:
            self.motors[index].status = status
            self.motors[index].enabled = False

    def seen(self, kind: str) -> list[tuple[Any, ...]]:
        with self.lock:
            return [d for d in self.decoded if d[0] == kind]

    def _state(self, index: int) -> Frame:
        motor = self.motors[index]
        p_max, v_max, t_max = RANGES[index]
        status = motor.status if motor.status >= 8 else (1 if motor.enabled else 0)
        q = _to_uint(motor.position, -p_max, p_max, 16)
        dq = _to_uint(0.0, -v_max, v_max, 12)
        tau = _to_uint(0.0, -t_max, t_max, 12)
        data = bytes([(status << 4) | (index + 1), q >> 8, q & 0xFF, dq >> 4, ((dq & 0xF) << 4) | (tau >> 8),
                      tau & 0xFF, 30, 31])
        return Frame(0x11 + index, data, False, self.fd, self.fd)

    def _answer(self, index: int, data: bytes) -> Frame:
        return Frame(0x11 + index, bytes(data), False, self.fd, self.fd)


    def moves(self, frame: Frame) -> bool:
        fid, data = frame.arbitration_id, bytes(frame.data)
        with self.lock:
            if 0x01 <= fid <= 0x08:
                index = fid - 1
                if data == bytes([0xFF] * 7 + [0xFC]):
                    return True
                if data[:7] == bytes([0xFF] * 7):
                    return False
                target = decode_mit(index, data)[0]
                return abs(target - self.motors[index].position) > STILL_RAD
            if 0x301 <= fid <= 0x308:
                index = fid - 0x301
                return abs(decode_posforce(data)[0] - self.motors[index].position) > STILL_RAD
        return False

    @staticmethod
    def limp(frame: Frame) -> bool:
        return 0x01 <= frame.arbitration_id <= 0x08 and bytes(frame.data) == bytes([0xFF] * 7 + [0xFD])


    def on_frame(self, frame: Frame) -> list[Frame]:
        if self.fail_with is not None:
            raise self.fail_with("the CAN bus is gone")
        fid, data = frame.arbitration_id, bytes(frame.data)
        now = time.monotonic()
        with self.lock:
            if fid == 0x7FF:
                index = (data[0] | (data[1] << 8)) - 1
                if not 0 <= index < 8 or index in self.silent:
                    return []
                if data[2] == 0xCC:
                    self.decoded.append(("refresh", index))
                    return [self._state(index)]
                if data[2] == 0x33:
                    rid = data[3]
                    self.decoded.append(("read", index, rid))
                    if rid in self.unanswered_registers:
                        return []
                    value = self.motors[index].mode if rid == 10 else int(self.registers.get(rid, 0))
                    return [self._answer(index, data[:4] + struct.pack("<I", value))]
                if data[2] == 0x55:
                    rid, value = data[3], struct.unpack("<I", data[4:8])[0]
                    self.decoded.append(("write", index, rid, value))
                    if rid == 10:
                        self.motors[index].mode = value
                    return [self._answer(index, data)]
                if data[2] == 0xAA:
                    self.decoded.append(("save", index))
                    return []
                return []
            if 0x01 <= fid <= 0x08:
                index = fid - 1
                if index in self.silent:
                    return []
                motor = self.motors[index]
                if data[:7] == bytes([0xFF] * 7):
                    word = {0xFC: "enable", 0xFD: "disable", 0xFE: "set_zero"}.get(data[7], "other")
                    self.decoded.append((word, index))
                    if word == "enable" and motor.status < 8:
                        motor.enabled = True
                        motor.last_command = now
                    elif word == "disable":
                        motor.enabled = False
                    return [self._state(index)]
                q, dq, kp, kd, tau = decode_mit(index, data)
                self.decoded.append(("mit", index, q, kp, kd))
                if motor.enabled and motor.mode == 1:
                    motor.last_command = now
                    motor.position = q - (self.load_nm[index] / kp if kp > 0 else 0.0)
                return [self._state(index)]
            if 0x301 <= fid <= 0x308:
                index = fid - 0x301
                if index in self.silent:
                    return []
                motor = self.motors[index]
                position, speed, current = decode_posforce(data)
                self.decoded.append(("posforce", index, position, speed, current))
                if motor.enabled and motor.mode == 4:
                    motor.last_command = now
                    block = self.gripper_block
                    motor.position = block if block is not None and abs(position) < abs(block) else position
                return [self._state(index)]
            self.decoded.append(("other", fid, data))
            return []

    def periodic(self) -> list[Frame]:
        if self.timeout_s is None:
            return []
        now = time.monotonic()
        with self.lock:
            for motor in self.motors:
                if motor.enabled and now - motor.last_command > self.timeout_s:
                    motor.enabled = False
                    motor.status = 0xD
        return []


def fake_can_for(arms: Mapping[str, FakeDamiaoArm], recorder: Recorder | None = None,
                 period_s: float = 0.005) -> tuple[types.ModuleType, Recorder]:
    """A python-can stand-in with one fake arm per channel; ``Bus`` on an unknown channel raises ``OSError``."""
    recorder = recorder or Recorder.still()
    modules = {channel: fake_can_module(arm, recorder, moves=arm.moves, period_s=period_s)
               for channel, arm in arms.items()}
    first = next(iter(modules.values()))
    module = types.ModuleType("can")

    def bus(channel: Any = None, interface: str | None = None, **kwargs: Any) -> Any:
        if channel not in modules:
            raise OSError(f"no CAN channel {channel!r}")
        return modules[channel].Bus(channel=channel, interface=interface, **kwargs)

    interface = types.ModuleType("can.interface")
    interface.Bus = bus  # type: ignore[attr-defined]
    module.Bus = bus  # type: ignore[attr-defined]
    module.Message = first.Message  # type: ignore[attr-defined]
    module.CanError = first.CanError  # type: ignore[attr-defined]
    module.interface = interface  # type: ignore[attr-defined]
    return module, recorder


def limp_since(recorder: Recorder, mark: int) -> list[str]:
    """Each disable sent after ``mark``, as ``0x0N``."""
    return [s.what for s in recorder.since(mark)
            if s.channel == "can" and FakeDamiaoArm.limp(Frame(int(s.what, 16), bytes(s.args[0])))]


def mit_bytes(index: int, position: float, kp: float, kd: float) -> bytes:
    """The bytes of an MIT frame with no speed and no torque, encoded apart from the driver."""
    p_max, v_max, t_max = RANGES[index]
    q = _to_uint(position, -p_max, p_max, 16)
    dq = _to_uint(0.0, -v_max, v_max, 12)
    p = _to_uint(kp, 0.0, 500.0, 12)
    d = _to_uint(kd, 0.0, 5.0, 12)
    t = _to_uint(0.0, -t_max, t_max, 12)
    return bytes([q >> 8, q & 0xFF, dq >> 4, ((dq & 0xF) << 4) | (p >> 8), p & 0xFF, d >> 4,
                  ((d & 0xF) << 4) | (t >> 8), t & 0xFF])


__all__ = ["GRIPPER", "RANGES", "STILL_RAD", "FakeDamiaoArm", "decode_mit", "decode_posforce", "fake_can_for",
           "limp_since", "mit_bytes"]

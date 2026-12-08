"""A small pure-Python client for a Universal Robots controller: the dashboard server, the secondary interface and
RTDE, over plain sockets. Standard library only.

Protocol facts are from the maker's documents: the RTDE guide
(https://docs.universal-robots.com/tutorials/communication-protocol-tutorials/rtde-guide.html: a 3-byte header of
uint16 size and uint8 type, big-endian; the package types; protocol version 2 recipes; the robot mode, safety mode
and program state numbers), the dashboard server articles (port 29999, one command per line), and the client
interface overview (port 30002 takes URScript; in Local mode an e-Series controller takes no script and drops the
connection).

This module knows nothing about the engine. ``adapter.py`` builds on it.
"""

from __future__ import annotations

import logging
import math
import socket
import struct
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

logger = logging.getLogger(__name__)

DASHBOARD_PORT = 29999
SECONDARY_PORT = 30002
RTDE_PORT = 30004

CONNECT_TIMEOUT_S = 2.0
ANSWER_TIMEOUT_S = 2.0

# RTDE package types (the guide's table).
REQUEST_PROTOCOL_VERSION = ord("V")
GET_URCONTROL_VERSION = ord("v")
TEXT_MESSAGE = ord("M")
DATA_PACKAGE = ord("U")
SETUP_OUTPUTS = ord("O")
SETUP_INPUTS = ord("I")
START = ord("S")
PAUSE = ord("P")

RTDE_PROTOCOL = 2
_HEADER = struct.Struct(">HB")

# RTDE data types and their struct codes. VECTOR6D is six doubles.
_TYPES = {
    "BOOL": "?", "UINT8": "B", "INT32": "i", "UINT32": "I", "UINT64": "Q", "DOUBLE": "d",
    "VECTOR3D": "3d", "VECTOR6D": "6d", "VECTOR6INT32": "6i", "VECTOR6UINT32": "6I",
}

# What the driver reads, in this order, then the output int register its programs mark themselves in (see
# ``outputs``). ``safety_mode`` is read rather than ``safety_status`` because CB3 controllers have only the first;
# both use the same numbers.
OUTPUTS = ("timestamp", "actual_q", "actual_qd", "actual_TCP_pose", "robot_mode", "safety_mode", "runtime_state")
# CB3 controllers send at most 125 Hz, e-Series up to 500 Hz; 125 Hz works on both.
OUTPUT_HZ = 125.0
STALE_AFTER_S = 0.5

ROBOT_MODES = {
    -1: "NO_CONTROLLER", 0: "DISCONNECTED", 1: "CONFIRM_SAFETY", 2: "BOOTING", 3: "POWER_OFF", 4: "POWER_ON",
    5: "IDLE", 6: "BACKDRIVE", 7: "RUNNING", 8: "UPDATING", 9: "POWERING_OFF", 10: "ARM_BOOTING",
    11: "ARM_UPDATING",
}
RUNNING = 7
SAFETY_MODES = {
    1: "NORMAL", 2: "REDUCED", 3: "PROTECTIVE_STOP", 4: "RECOVERY", 5: "SAFEGUARD_STOP",
    6: "SYSTEM_EMERGENCY_STOP", 7: "ROBOT_EMERGENCY_STOP", 8: "VIOLATION", 9: "FAULT",
}
SAFE_TO_MOVE = (1, 2)            # NORMAL, REDUCED
PROGRAM_STATES = {0: "STOPPING", 1: "STOPPED", 2: "PLAYING", 3: "PAUSING", 4: "PAUSED", 5: "RESUMING"}
PLAYING = 2
STOPPED = 1
PAUSED = 4
# A program is still on: playing, pausing, paused or resuming.
RUNNING_STATES = (2, 3, 4, 5)


def outputs(register: int) -> tuple[str, ...]:
    """The RTDE outputs the driver asks for: ``OUTPUTS`` and ``output_int_register_<register>``."""
    return (*OUTPUTS, f"output_int_register_{register}")


class UrError(RuntimeError):
    """The controller could not be reached, or answered something this client does not take. The message says why
    in words a person can act on."""


def _open(host: str, port: int, what: str) -> socket.socket:
    try:
        sock = socket.create_connection((host, port), timeout=CONNECT_TIMEOUT_S)
    except OSError as exc:
        raise UrError(f"could not reach the {what} at {host}:{port}: {exc}") from exc
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return sock


def _close(sock: socket.socket | None) -> None:
    if sock is None:
        return
    try:
        sock.close()
    except OSError:
        pass


# ---------------------------------------------------------------------------------------------- dashboard


class Dashboard:
    """The dashboard server: one text command per line, one line back."""

    def __init__(self, host: str, port: int = DASHBOARD_PORT) -> None:
        self.host, self.port = host, port
        self._sock: socket.socket | None = None
        self._buffer = b""
        self._lock = threading.Lock()
        self.banner = ""

    def open(self) -> str:
        self._sock = _open(self.host, self.port, "dashboard server")
        self._sock.settimeout(ANSWER_TIMEOUT_S)
        try:
            self.banner = self._line()
        except UrError:
            self.close()
            raise
        return self.banner

    def _line(self) -> str:
        assert self._sock is not None
        while b"\n" not in self._buffer:
            try:
                data = self._sock.recv(4096)
            except OSError as exc:
                raise UrError(f"the dashboard server at {self.host}:{self.port} did not answer: {exc}") from exc
            if not data:
                raise UrError(f"the dashboard server at {self.host}:{self.port} closed the connection")
            self._buffer += data
        line, self._buffer = self._buffer.split(b"\n", 1)
        return line.decode("utf-8", "replace").strip()

    def ask(self, command: str) -> str:
        """Send one command and return the answer line."""
        with self._lock:
            if self._sock is None:
                raise UrError("the dashboard server is not connected")
            try:
                self._sock.sendall(command.encode("ascii") + b"\n")
            except OSError as exc:
                raise UrError(f"could not send {command!r} to the dashboard server: {exc}") from exc
            return self._line()

    def close(self) -> None:
        with self._lock:
            sock, self._sock = self._sock, None
            self._buffer = b""
        _close(sock)


def understood(answer: str) -> bool:
    """False for the dashboard's answer to a command its software does not have."""
    return not answer.lower().startswith("could not understand")


def after_colon(answer: str) -> str:
    """``"Robotmode: RUNNING"`` -> ``"RUNNING"``."""
    return answer.split(":", 1)[1].strip() if ":" in answer else answer.strip()


def software_version(answer: str) -> tuple[int, ...] | None:
    """The numbers of a ``PolyscopeVersion`` answer such as ``URSoftware 5.15.0.12345 (Jan 1 2024)``; None if
    there are none."""
    for word in answer.replace("-", " ").split():
        parts = word.split(".")
        if len(parts) >= 2 and all(part.isdigit() for part in parts):
            return tuple(int(part) for part in parts)
    return None


# ---------------------------------------------------------------------------------------------- secondary


class Secondary:
    """The secondary client interface: URScript programs go in. The controller also streams its state here about
    ten times a second; a thread reads and drops it, so the controller never blocks on a full buffer."""

    def __init__(self, host: str, port: int = SECONDARY_PORT) -> None:
        self.host, self.port = host, port
        self._sock: socket.socket | None = None
        self._lock = threading.Lock()
        self._halt = threading.Event()
        self._drain: threading.Thread | None = None
        self.alive = False

    def open(self) -> None:
        sock = _open(self.host, self.port, "secondary interface")
        sock.settimeout(0.1)
        self._sock = sock
        self._halt.clear()
        self.alive = True
        self._drain = threading.Thread(target=self._drop_state, args=(sock,), daemon=True, name="ur-secondary")
        self._drain.start()

    def _drop_state(self, sock: socket.socket) -> None:
        while not self._halt.is_set():
            try:
                data = sock.recv(65536)
            except TimeoutError:
                continue
            except OSError:
                break
            if not data:
                break
        self.alive = False

    def send(self, program: str) -> None:
        """Send one program. Raises UrError when it could not be sent."""
        with self._lock:
            if self._sock is None or not self.alive:
                raise UrError("the secondary interface is not connected")
            try:
                self._sock.sendall(program.encode("ascii"))
            except OSError as exc:
                self.alive = False
                raise UrError(f"could not send the program: {exc}") from exc

    def close(self) -> None:
        self._halt.set()
        with self._lock:
            sock, self._sock = self._sock, None
            self.alive = False
        _close(sock)
        if self._drain is not None and self._drain is not threading.current_thread():
            self._drain.join(timeout=1.0)
        self._drain = None


def send_once(host: str, port: int, program: str) -> None:
    """Open the secondary interface, send one program and close: the stop's way when the open link has died."""
    sock = _open(host, port, "secondary interface")
    try:
        sock.sendall(program.encode("ascii"))
    except OSError as exc:
        raise UrError(f"could not send the program: {exc}") from exc
    finally:
        _close(sock)


# ---------------------------------------------------------------------------------------------- RTDE


@dataclass(frozen=True)
class State:
    """One RTDE data package, in SI units: radians, rad/s, metres and a rotation vector."""

    timestamp: float
    q: tuple[float, ...]
    qd: tuple[float, ...]
    tcp: tuple[float, ...]            # x, y, z, rx, ry, rz in the base frame
    robot_mode: int
    safety_mode: int
    runtime_state: int
    token: int                        # the output int register a program of the driver marks itself in
    received_at: float                # time.monotonic() on this computer


def pack(kind: int, payload: bytes = b"") -> bytes:
    """One RTDE package: size (header included) and type, then the payload."""
    return _HEADER.pack(_HEADER.size + len(payload), kind) + payload


def _format(types: Sequence[str]) -> struct.Struct:
    codes = []
    for name in types:
        if name not in _TYPES:
            raise UrError(f"RTDE sent a type this client does not read: {name}")
        codes.append(_TYPES[name])
    return struct.Struct(">" + "".join(codes))


def decode_state(types: Sequence[str], data: bytes, received_at: float) -> State:
    """A data package's payload (after the recipe id) for the ``outputs(register)`` recipe."""
    values = _format(types).unpack(data)
    return State(
        timestamp=float(values[0]), q=tuple(values[1:7]), qd=tuple(values[7:13]), tcp=tuple(values[13:19]),
        robot_mode=int(values[19]), safety_mode=int(values[20]), runtime_state=int(values[21]),
        token=int(values[22]), received_at=received_at,
    )


class Rtde:
    """An RTDE client: version 2 handshake, one output recipe (``outputs(register)``), one input recipe (one int
    register, the heartbeat),
    then a reader thread that keeps the newest ``State``."""

    def __init__(self, host: str, port: int = RTDE_PORT) -> None:
        self.host, self.port = host, port
        self._sock: socket.socket | None = None
        self._buffer = b""
        self._send_lock = threading.Lock()
        self._halt = threading.Event()
        self._reader: threading.Thread | None = None
        self._state: State | None = None
        self._state_lock = threading.Lock()
        self._output_types: tuple[str, ...] = ()
        self._output_id = 0
        self._input_id = 0
        self.on_lost: Callable[[str], None] | None = None
        self.lost: str | None = None
        # At 125 Hz a package comes every 8 ms; this long with none means the link is gone.
        self.stale_after_s = STALE_AFTER_S

    # setup

    def open(self, register: int, wait_s: float = 1.0) -> State:
        """Connect, agree on protocol 2, set up the recipes, start, and return the first state."""
        self._sock = _open(self.host, self.port, "RTDE interface")
        self._sock.settimeout(ANSWER_TIMEOUT_S)
        try:
            self._handshake(register)
            return self._first_state(wait_s)
        except BaseException:
            self.close()
            raise

    def _handshake(self, register: int) -> None:
        self._send(REQUEST_PROTOCOL_VERSION, struct.pack(">H", RTDE_PROTOCOL))
        if not self._reply(REQUEST_PROTOCOL_VERSION)[:1] == b"\x01":
            raise UrError("the controller does not speak RTDE protocol version 2; update its software")
        self._reply_to(GET_URCONTROL_VERSION, b"")
        names = outputs(register)
        answer = self._reply_to(SETUP_OUTPUTS, struct.pack(">d", OUTPUT_HZ) + ",".join(names).encode("ascii"))
        self._output_id = answer[0] if answer else 0
        types = tuple(answer[1:].decode("ascii", "replace").split(","))
        if self._output_id == 0 or "NOT_FOUND" in types or "IN_USE" in types or len(types) != len(names):
            missing = [name for name, kind in zip(names, types, strict=False) if kind in ("NOT_FOUND", "IN_USE")]
            hint = ""
            if names[-1] in missing:
                hint = ("; registers 24 to 47 need newer software, or pick one of 0 to 23 that no fieldbus uses, "
                        "with watchdog_register")
            raise UrError(f"the controller has no RTDE output {', '.join(missing) or 'of those asked'}{hint}")
        _format(types)
        self._output_types = types
        name = f"input_int_register_{register}"
        answer = self._reply_to(SETUP_INPUTS, name.encode("ascii"))
        self._input_id = answer[0] if answer else 0
        kind = answer[1:].decode("ascii", "replace")
        if kind == "IN_USE":
            raise UrError(f"{name} is used by another program on the controller (a fieldbus, a PLC or another "
                          f"RTDE client); give the driver a free one with watchdog_register")
        if self._input_id == 0 or kind != "INT32":
            raise UrError(f"the controller has no RTDE input {name} ({kind}); registers 24 to 47 need newer "
                          f"software, or pick one of 0 to 23 that no fieldbus uses, with watchdog_register")
        if self._reply_to(START, b"")[:1] != b"\x01":
            raise UrError("the controller refused to start sending RTDE data")

    def _first_state(self, wait_s: float) -> State:
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline:
            try:
                kind, payload = self._packet()
            except OSError as exc:
                raise UrError(f"the controller sent no RTDE data: {exc}") from exc
            if kind == DATA_PACKAGE and payload[:1] == bytes([self._output_id]):
                state = decode_state(self._output_types, payload[1:], time.monotonic())
                with self._state_lock:
                    self._state = state
                assert self._sock is not None
                self._sock.settimeout(0.1)
                self._reader = threading.Thread(target=self._read, daemon=True, name="ur-rtde")
                self._reader.start()
                return state
        raise UrError("the controller sent no RTDE data within a second")

    # wire

    def _send(self, kind: int, payload: bytes) -> None:
        with self._send_lock:
            if self._sock is None:
                raise UrError("RTDE is not connected")
            try:
                self._sock.sendall(pack(kind, payload))
            except OSError as exc:
                raise UrError(f"could not send to RTDE: {exc}") from exc

    def _fill(self, size: int) -> None:
        assert self._sock is not None
        while len(self._buffer) < size:
            data = self._sock.recv(65536)
            if not data:
                raise UrError("the controller closed the RTDE connection")
            self._buffer += data

    def _packet(self) -> tuple[int, bytes]:
        """The next package. Socket timeouts reach the caller; a partly read package stays in the buffer."""
        self._fill(_HEADER.size)
        size, kind = _HEADER.unpack(self._buffer[:_HEADER.size])
        if size < _HEADER.size:
            raise UrError(f"RTDE sent a package of size {size}")
        self._fill(size)
        payload, self._buffer = self._buffer[_HEADER.size:size], self._buffer[size:]
        return kind, payload

    def _reply(self, kind: int) -> bytes:
        try:
            while True:
                got, payload = self._packet()
                if got == kind:
                    return payload
                if got != TEXT_MESSAGE and got != DATA_PACKAGE:
                    raise UrError(f"RTDE answered package {chr(got)!r} to {chr(kind)!r}")
        except OSError as exc:
            raise UrError(f"RTDE did not answer: {exc}") from exc

    def _reply_to(self, kind: int, payload: bytes) -> bytes:
        self._send(kind, payload)
        return self._reply(kind)

    # running

    def _read(self) -> None:
        while not self._halt.is_set():
            try:
                kind, payload = self._packet()
            except TimeoutError:
                state = self.state
                if state is not None and time.monotonic() - state.received_at > self.stale_after_s:
                    self._lose(f"the controller sent no RTDE data for {self.stale_after_s} s")
                    return
                continue
            except (OSError, UrError) as exc:
                self._lose(f"the RTDE connection broke: {exc}")
                return
            if kind == DATA_PACKAGE and payload[:1] == bytes([self._output_id]):
                try:
                    state = decode_state(self._output_types, payload[1:], time.monotonic())
                except struct.error as exc:
                    self._lose(f"RTDE sent a data package of the wrong size: {exc}")
                    return
                with self._state_lock:
                    self._state = state

    def _lose(self, why: str) -> None:
        if self._halt.is_set() or self.lost is not None:
            return
        self.lost = why
        callback = self.on_lost
        if callback is not None:
            callback(why)

    @property
    def state(self) -> State | None:
        with self._state_lock:
            return self._state

    def write_register(self, value: int) -> None:
        """Set the input register of the recipe (an int32)."""
        self._send(DATA_PACKAGE, bytes([self._input_id]) + struct.pack(">i", value))

    def close(self) -> None:
        self._halt.set()
        sock = self._sock
        if sock is not None:
            try:
                with self._send_lock:
                    sock.sendall(pack(PAUSE))
            except OSError:
                pass
        if self._reader is not None and self._reader is not threading.current_thread():
            self._reader.join(timeout=1.0)
        self._reader = None
        self._sock = None
        self._buffer = b""
        _close(sock)


# ---------------------------------------------------------------------------------------------- URScript


def _number(value: float) -> str:
    if not math.isfinite(value):
        raise ValueError(f"{value} is not a finite number")
    return f"{value:.6f}"


def _list(values: Sequence[float]) -> str:
    return ", ".join(_number(v) for v in values)


# How long the controller waits for the computer's next heartbeat before it stops the program on its own.
WATCHDOG_S = 0.5


def moving_program(name: str, motion: str, register: int, token: int) -> str:
    """A program that moves the arm, guarded and marked.

    Guarded: its first line is the maker's ``rtde_set_watchdog`` (URScript manual): when the RTDE input register
    ``register`` gets no update for ``WATCHDOG_S`` (this computer died, or the network went), the controller stops
    the program, and with it the arm. The controller removes the watchdog when the program ends.

    Marked: the program writes ``token`` to the output int register of the same number before it moves, and
    ``-token`` once the motion is done, so the driver can tell its own program from any other one, and a program that
    ran to its end from one that was stopped."""
    if not 0 < token < 2 ** 31:
        raise ValueError(f"the program's token must be a positive int32, not {token}")
    return (
        f"def {name}():\n"
        f"  rtde_set_watchdog(\"input_int_register_{register}\", {_number(1.0 / WATCHDOG_S)}, \"stop\")\n"
        f"  write_output_integer_register({register}, {token})\n"
        f"  {motion}\n"
        f"  write_output_integer_register({register}, {-token})\n"
        f"end\n"
    )


def movej_program(q: Sequence[float], a: float, v: float, register: int, token: int) -> str:
    """``movej(q, a, v)``: joint positions in radians, the leading joint's acceleration in rad/s^2 and speed in
    rad/s."""
    motion = f"movej([{_list(q)}], a={_number(a)}, v={_number(v)})"
    return moving_program("monorobot_movej", motion, register, token)


def movel_program(pose: Sequence[float], a: float, v: float, register: int, token: int) -> str:
    """``movel(p[x, y, z, rx, ry, rz], a, v)``: metres and a rotation vector in the base frame, the tool's
    acceleration in m/s^2 and speed in m/s."""
    motion = f"movel(p[{_list(pose)}], a={_number(a)}, v={_number(v)})"
    return moving_program("monorobot_movel", motion, register, token)


def stop_program(deceleration: float) -> str:
    """``stopj(a)``: decelerate every joint at ``a`` rad/s^2 to a stop. A program sent to the secondary interface
    replaces the one running."""
    return f"def monorobot_stop():\n  stopj({_number(deceleration)})\nend\n"


# ---------------------------------------------------------------------------------------------- rotations


def rotvec_to_quat(r: Sequence[float]) -> tuple[float, float, float, float]:
    """A rotation vector (axis times angle, radians) as a quaternion (qx, qy, qz, qw)."""
    rx, ry, rz = (float(x) for x in r)
    angle = math.sqrt(rx * rx + ry * ry + rz * rz)
    if angle < 1e-12:
        return 0.0, 0.0, 0.0, 1.0
    s = math.sin(angle / 2.0) / angle
    return rx * s, ry * s, rz * s, math.cos(angle / 2.0)


def quat_to_rotvec(q: Sequence[float]) -> tuple[float, float, float]:
    """A quaternion (qx, qy, qz, qw) as a rotation vector of at most pi radians."""
    x, y, z, w = (float(v) for v in q)
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if not math.isfinite(norm) or norm < 1e-9:
        raise ValueError("the orientation is not a quaternion (its length is zero)")
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    if w < 0.0:
        x, y, z, w = -x, -y, -z, -w
    sin_half = math.sqrt(x * x + y * y + z * z)
    if sin_half < 1e-12:
        return 0.0, 0.0, 0.0
    angle = 2.0 * math.atan2(sin_half, w)
    return x / sin_half * angle, y / sin_half * angle, z / sin_half * angle


def rotation_between(a: Sequence[float], b: Sequence[float]) -> float:
    """The angle in radians between two rotation vectors' rotations."""
    qa, qb = rotvec_to_quat(a), rotvec_to_quat(b)
    dot = abs(sum(x * y for x, y in zip(qa, qb, strict=True)))
    return 2.0 * math.acos(min(1.0, dot))


__all__ = [
    "DASHBOARD_PORT", "OUTPUTS", "PAUSED", "PLAYING", "RTDE_PORT", "RUNNING", "RUNNING_STATES", "SAFE_TO_MOVE",
    "SECONDARY_PORT", "STOPPED", "WATCHDOG_S", "Dashboard", "Rtde", "Secondary", "State", "UrError", "after_colon",
    "decode_state", "movej_program", "movel_program", "moving_program", "outputs", "pack", "quat_to_rotvec",
    "rotation_between", "rotvec_to_quat", "send_once", "software_version", "stop_program", "understood",
]

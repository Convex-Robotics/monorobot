"""A stand-in for a Universal Robots controller on 127.0.0.1: a dashboard server that answers mode words, a
secondary port that records and runs each program, and an RTDE server (handshake, recipes, data packages, input
registers) whose joints move toward the last ``movej`` target at its ``v``.

Written from the maker's documents (the RTDE guide, the URScript manual and the dashboard and client interface
articles), the same ones the driver was written from, so it checks the driver against its own reading of them, not
against a controller. The arm model is plain: joints move in a straight line in joint space, ``movel`` moves the
tool position in a straight line and sets its rotation at the end, and ``movej`` leaves the tool pose as it was (no
kinematics). Motion starts at full speed but ends with a deceleration.

A program runs line by line in the ways the driver uses: ``rtde_set_watchdog(name, hz, "stop")`` arms a watchdog
on an input register; ``write_output_integer_register(n, value)`` sets an output register; ``movej`` and ``movel``
move until there; ``stopj(a)`` slows the arm at ``a`` while the program plays. A program that arrives while another
plays ends the old one first: its motion slows at ``program_stop_decel`` while nothing plays.

Knobs that make it act more like a controller than a quick stand-in: ``start_delay_s`` (a program starts playing
this long after it arrives), ``gap_s`` (the time with no program playing between an old one ending and a new one
starting), ``speed_scaling`` (the speed slider, 0..1), ``pause()``/``resume()``, ``deaf`` (heartbeats no longer
arrive), ``cut_cable()`` and ``play_foreign()`` (a program from the teach pendant).
"""

from __future__ import annotations

import math
import re
import struct
import threading
import time
from collections.abc import Sequence
from typing import Any

from tests.robots.fake_net import Conn, FakeTcpServer
from tests.robots.record import Recorder

HZ = 125.0
_HEADER = struct.Struct(">HB")
_OUTPUT_TYPES = {
    "timestamp": "DOUBLE", "actual_q": "VECTOR6D", "actual_qd": "VECTOR6D", "actual_TCP_pose": "VECTOR6D",
    "robot_mode": "INT32", "safety_mode": "INT32", "runtime_state": "UINT32",
}
_CODES = {"DOUBLE": "d", "VECTOR6D": "6d", "INT32": "i", "UINT32": "I"}
_MODE_WORDS = {3: "POWER_OFF", 5: "IDLE", 7: "RUNNING"}
_MOTION_WORDS = ("movej", "movel", "movep", "movec", "servoj", "servoc", "speedj", "speedl")
_DASHBOARD_MOTION = ("power on", "brake release", "play", "unlock protective stop", "restart safety")
_NUMBERS = r"([-0-9., e]+)"
_MOVEJ = re.compile(r"movej\(\[" + _NUMBERS + r"\], a=([0-9.]+), v=([0-9.]+)\)")
_MOVEL = re.compile(r"movel\(p\[" + _NUMBERS + r"\], a=([0-9.]+), v=([0-9.]+)\)")
_STOPJ = re.compile(r"stopj\(([0-9.]+)\)")
_WATCHDOG = re.compile(r'rtde_set_watchdog\("(input_int_register_\d+)", ([0-9.]+), "(stop|pause|ignore)"\)')
_WRITE = re.compile(r"write_output_integer_register\((\d+), (-?\d+)\)")
_OUT_REGISTER = re.compile(r"output_int_register_(\d+)")
STOPPING, STOPPED, PLAYING, PAUSED = 0, 1, 2, 4

DASHBOARD = "tcp:dashboard"
SECONDARY = "tcp:secondary"
RTDE = "tcp:rtde"


def ur_moves(channel: str, what: str, args: tuple, kwargs: dict) -> bool:
    """A program with a motion command, or a dashboard command that powers, releases or plays, moves the arm."""
    if channel == SECONDARY:
        return any(word + "(" in what for word in _MOTION_WORDS)
    if channel == DASHBOARD:
        return what.strip().lower() in _DASHBOARD_MOTION
    return False


def _numbers(text: str) -> tuple[float, ...]:
    return tuple(float(x) for x in text.split(","))


class _Server(FakeTcpServer):
    """A FakeTcpServer that can greet each new client first, and stop taking new ones."""

    def __init__(self, *args: Any, greet: Any = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._greet = greet

    def _serve(self, conn: Conn) -> None:
        if self._greet is not None:
            try:
                self._greet(conn)
            except OSError:
                return
        super()._serve(conn)

    def drop_clients(self) -> None:
        for conn in list(self.conns):
            conn.close()

    def stop_listening(self) -> None:
        try:
            self._listener.close()
        except OSError:
            pass


class FakeUrController:
    """Three servers and one arm. ``recorder`` records dashboard commands and programs; ``heartbeats`` counts the
    register writes; ``watchdog_trips`` counts the programs the watchdog stopped. Change the knobs before connect:
    ``version``, ``model``, ``remote``, ``robot_mode``, ``safety_mode``, ``register_answer``; and at any time the
    ones the module docstring names."""

    def __init__(self, recorder: Recorder | None = None, *, version: str = "5.15.0.12345", model: str = "UR5",
                 q: Sequence[float] = (0.0, -1.5708, 0.0, -1.5708, 0.0, 0.0)) -> None:
        self.recorder = recorder if recorder is not None else Recorder(ur_moves)
        self.version = version
        self.model = model
        self.remote: str | None = "true"           # None: the software has no such command
        self.robot_mode = 7
        self.safety_mode = 1
        self.register_answer = "INT32"            # or IN_USE, NOT_FOUND
        self.silent = False                       # True: RTDE sends no more data packages
        self.deaf = False                         # True: RTDE input writes no longer arrive
        self.start_delay_s = 0.02
        self.gap_s = 0.01
        self.speed_scaling = 1.0
        self.program_stop_decel = 4.0             # how a program that ends early slows the arm
        self.q = list(q)
        self.qd = [0.0] * 6
        self.tcp = [0.4, 0.1, 0.3, 0.0, math.pi, 0.0]
        self.runtime_state = STOPPED
        self.programs: list[str] = []
        self.output_registers: dict[int, int] = {}
        self.heartbeats = 0
        self.last_heartbeat: int | None = None
        self.watchdog_trips = 0
        self._last_beat_at = time.monotonic()
        self._lock = threading.Lock()
        # The program: what is left of it, and the one waiting to start.
        self._lines: list[str] | None = None
        self._pending: list[str] | None = None
        self._pending_at = 0.0
        self._foreign = False
        self._watchdog_hz: float | None = None
        self._watchdog_action = "stop"
        # The motion: "joints", "tool" or None; a unit direction, the speed now, the commanded speed, the goal.
        self._mode: str | None = None
        self._dir: list[float] = []
        self._speed = 0.0
        self._v = 0.0
        self._goal: list[float] = []
        self._decel: float | None = None          # set: slowing to a stop at this rate
        self._stopj = False                       # the slowing is the program's own stopj
        self._recipe: list[str] = []
        self._program_lines: dict[int, list[str]] = {}
        self._buffers: dict[int, bytes] = {}
        self._started: list[Conn] = []
        self._halt = threading.Event()
        self.dashboard = _Server(self._dashboard_line, lines=True, greet=self._greet_dashboard)
        self.secondary = _Server(self._secondary_line, lines=True, greet=self._greet_secondary)
        self.rtde = _Server(self._rtde_bytes)
        self._world = threading.Thread(target=self._run, daemon=True, name="fake-ur-world")

    # ------------------------------------------------------------------------------------------ life

    def start(self) -> FakeUrController:
        self.dashboard.start()
        self.secondary.start()
        self.rtde.start()
        self._world.start()
        return self

    def close(self) -> None:
        self._halt.set()
        for server in (self.dashboard, self.secondary, self.rtde):
            server.close()
        self._world.join(timeout=1.0)

    def __enter__(self) -> FakeUrController:
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.close()

    @property
    def settings(self) -> dict[str, Any]:
        """The driver's settings that point at this fake."""
        return {"host": "127.0.0.1", "net_port": self.dashboard.port, "secondary_port": self.secondary.port,
                "rtde_port": self.rtde.port}

    def refuse_connections(self) -> None:
        """The dashboard server goes away: the next connect fails at its first step."""
        self.dashboard.close()

    def cut_cable(self, *, secondary_reconnects: bool = False) -> None:
        """The network goes: no more RTDE data either way, and the open secondary connections drop. With
        ``secondary_reconnects`` a new secondary connection still gets through (the old one broke but the
        controller is still reachable)."""
        with self._lock:
            self.silent = True
            self.deaf = True
        self.secondary.drop_clients()
        if not secondary_reconnects:
            self.secondary.stop_listening()

    def protective_stop(self) -> None:
        with self._lock:
            self.safety_mode = 3
            self._end_program()
            self._still()

    def pause(self) -> None:
        """The pause button on the teach pendant: a playing program pauses and the arm stands."""
        with self._lock:
            if self.runtime_state == PLAYING:
                self.runtime_state = PAUSED
                self._speed = 0.0
                self.qd = [0.0] * 6

    def resume(self) -> None:
        with self._lock:
            if self.runtime_state == PAUSED:
                self.runtime_state = PLAYING

    def play_foreign(self) -> None:
        """A program from the teach pendant plays, and does not end until ``stop_foreign``."""
        with self._lock:
            self._foreign = True
            self.runtime_state = PLAYING

    def stop_foreign(self) -> None:
        with self._lock:
            if self._foreign:
                self._foreign = False
                self.runtime_state = STOPPED

    @property
    def moving(self) -> bool:
        with self._lock:
            return self._mode is not None or self._speed > 0.0

    def wait_still(self, timeout: float = 2.0) -> bool:
        """True once the arm stands, within ``timeout`` seconds."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if not self.moving:
                return True
            time.sleep(0.005)
        return not self.moving

    # ------------------------------------------------------------------------------------------ dashboard

    def _greet_dashboard(self, conn: Conn) -> None:
        conn.send(b"Connected: Universal Robots Dashboard Server\n")

    def _major(self) -> int:
        return int(self.version.split(".")[0])

    def _dashboard_line(self, data: bytes, conn: Conn) -> None:
        command = data.decode("ascii", "replace").strip()
        self.recorder.add(DASHBOARD, command)
        conn.send((self._answer(command) + "\n").encode("ascii"))

    def _answer(self, command: str) -> str:
        word = command.lower()
        major = self._major()
        if word == "polyscopeversion":
            return f"URSoftware {self.version} (Jan 01 2026)"
        if word == "get robot model":
            return self.model
        if word == "robotmode":
            return f"Robotmode: {_MODE_WORDS.get(self.robot_mode, 'POWER_ON')}"
        if word == "safetystatus" and major >= 5:
            return "Safetystatus: NORMAL" if self.safety_mode == 1 else "Safetystatus: PROTECTIVE_STOP"
        if word == "safetymode":
            return "Safetymode: NORMAL" if self.safety_mode == 1 else "Safetymode: PROTECTIVE_STOP"
        if word == "is in remote control" and major >= 5 and self.remote is not None:
            return self.remote
        if word == "power on":
            self.robot_mode = 5
            return "Powering on"
        if word == "brake release":
            self.robot_mode = 7
            return "Brake releasing"
        return f"could not understand: '{command}'"

    # ------------------------------------------------------------------------------------------ secondary

    def _greet_secondary(self, conn: Conn) -> None:
        # A real controller streams its state here; the driver must read it and drop it.
        conn.send(struct.pack(">iB", 9, 16) + b"\x00\x00\x00\x00")

    def _secondary_line(self, data: bytes, conn: Conn) -> None:
        lines = self._program_lines.setdefault(id(conn), [])
        line = data.decode("ascii", "replace").rstrip("\n")
        lines.append(line)
        if line != "end":
            return
        program = "\n".join(lines) + "\n"
        lines.clear()
        self.programs.append(program)
        self.recorder.add(SECONDARY, program)
        with self._lock:
            now = time.monotonic()
            wait = self.start_delay_s
            if self._lines is not None or self._foreign:
                # A new program ends the one playing; the arm slows while nothing plays.
                self._end_program()
                wait += self.gap_s
            self._pending = [part.strip() for part in program.splitlines()]
            self._pending_at = now + wait

    # ------------------------------------------------------------------------------------------ programs

    def _end_program(self) -> None:
        """The program ends here (stopped, replaced or done): the arm slows at ``program_stop_decel``."""
        self._lines = None
        self._foreign = False
        self._watchdog_hz = None
        self.runtime_state = STOPPED
        if self._speed > 0.0 and self._decel is None:
            self._decel = self.program_stop_decel
        elif self._speed <= 0.0:
            self._mode = None
        self._stopj = False

    def _still(self) -> None:
        self._mode = None
        self._speed = 0.0
        self._decel = None
        self._stopj = False
        self.qd = [0.0] * 6

    def _start_program(self, lines: list[str]) -> None:
        if self.robot_mode != 7 or self.safety_mode not in (1, 2):
            return
        self._lines = [line for line in lines if line and not line.startswith(("def ", "end"))]
        self.runtime_state = PLAYING
        self._advance()

    def _advance(self) -> None:
        """Run the program's lines until one takes time (a motion or a stopj), or the program's end."""
        while self._lines:
            line = self._lines.pop(0)
            found = _WATCHDOG.search(line)
            if found:
                self._watchdog_hz = float(found.group(2))
                self._watchdog_action = found.group(3)
                self._last_beat_at = time.monotonic()
                continue
            found = _WRITE.search(line)
            if found:
                self.output_registers[int(found.group(1))] = int(found.group(2))
                continue
            found = _MOVEJ.search(line)
            if found:
                self._aim("joints", list(_numbers(found.group(1))), float(found.group(3)))
                return
            found = _MOVEL.search(line)
            if found:
                self._aim("tool", list(_numbers(found.group(1))), float(found.group(3)))
                return
            found = _STOPJ.search(line)
            if found:
                if self._speed > 0.0:
                    self._decel = float(found.group(1))
                    self._stopj = True
                    return
                self._still()
                continue
        self._end_program()

    def _aim(self, mode: str, goal: list[float], v: float) -> None:
        self._mode = mode
        self._goal = goal
        self._v = v
        self._decel = None
        self._stopj = False
        self._speed = v
        here = self.q if mode == "joints" else self.tcp[:3]
        left = [g - p for g, p in zip(goal[:len(here)], here, strict=True)]
        most = max(abs(x) for x in left) if mode == "joints" else math.sqrt(sum(x * x for x in left))
        self._dir = [x / most if most > 1e-12 else 0.0 for x in left]

    def _watch(self, now: float) -> None:
        if self._watchdog_hz is None or self.runtime_state not in (PLAYING, PAUSED):
            return
        if now - self._last_beat_at <= 1.0 / self._watchdog_hz:
            return
        if self._watchdog_action == "stop":
            self.watchdog_trips += 1
            self._end_program()
        elif self._watchdog_action == "pause" and self.runtime_state == PLAYING:
            self.runtime_state = PAUSED
            self._speed = 0.0

    # ------------------------------------------------------------------------------------------ RTDE

    def _rtde_bytes(self, data: bytes, conn: Conn) -> None:
        buffer = self._buffers.get(id(conn), b"") + data
        while len(buffer) >= _HEADER.size:
            size, kind = _HEADER.unpack(buffer[:_HEADER.size])
            if len(buffer) < size:
                break
            payload, buffer = buffer[_HEADER.size:size], buffer[size:]
            self._rtde_package(chr(kind), payload, conn)
        self._buffers[id(conn)] = buffer

    def _reply(self, conn: Conn, kind: str, payload: bytes) -> None:
        try:
            conn.send(_HEADER.pack(_HEADER.size + len(payload), ord(kind)) + payload)
        except OSError:
            pass                                 # the driver closed first, as it may after a pause

    @staticmethod
    def _output_type(name: str) -> str:
        if _OUT_REGISTER.fullmatch(name):
            return "INT32"
        return _OUTPUT_TYPES.get(name, "NOT_FOUND")

    def _rtde_package(self, kind: str, payload: bytes, conn: Conn) -> None:
        if kind == "U":
            if payload[:1] == b"\x02" and len(payload) == 5:
                with self._lock:
                    if self.deaf:
                        return
                    self.heartbeats += 1
                    self.last_heartbeat = struct.unpack(">i", payload[1:])[0]
                    self._last_beat_at = time.monotonic()
            return
        self.recorder.add(RTDE, kind, (payload,))
        if kind == "V":
            self._reply(conn, "V", b"\x01" if struct.unpack(">H", payload)[0] == 2 else b"\x00")
        elif kind == "v":
            numbers = [int(n) for n in self.version.split(".")] + [0, 0, 0, 0]
            self._reply(conn, "v", struct.pack(">IIII", *numbers[:4]))
        elif kind == "O":
            names = payload[8:].decode("ascii").split(",")
            types = [self._output_type(name) for name in names]
            recipe = 0 if "NOT_FOUND" in types else 1
            if recipe:
                with self._lock:
                    self._recipe = names
            self._reply(conn, "O", bytes([recipe]) + ",".join(types).encode("ascii"))
        elif kind == "I":
            answer = self.register_answer
            recipe = 2 if answer == "INT32" else 0
            self._reply(conn, "I", bytes([recipe]) + answer.encode("ascii"))
        elif kind == "S":
            self._reply(conn, "S", b"\x01")
            with self._lock:
                self._started.append(conn)
        elif kind == "P":
            with self._lock:
                if conn in self._started:
                    self._started.remove(conn)
            self._reply(conn, "P", b"\x01")

    def _package(self) -> bytes:
        codes, values = [], []
        for name in self._recipe:
            register = _OUT_REGISTER.fullmatch(name)
            if register:
                codes.append("i")
                values.append(self.output_registers.get(int(register.group(1)), 0))
                continue
            codes.append(_CODES[_OUTPUT_TYPES[name]])
            value = {
                "timestamp": time.monotonic(), "actual_q": self.q, "actual_qd": self.qd, "actual_TCP_pose": self.tcp,
                "robot_mode": self.robot_mode, "safety_mode": self.safety_mode, "runtime_state": self.runtime_state,
            }[name]
            values.extend(value if isinstance(value, list) else [value])
        data = struct.pack(">" + "".join(codes), *values)
        return _HEADER.pack(_HEADER.size + 1 + len(data), ord("U")) + b"\x01" + data

    # ------------------------------------------------------------------------------------------ the arm

    def _move(self, dt: float) -> None:
        """Move along the direction at the speed now for ``dt`` seconds; at the goal, run the program on."""
        if self._mode == "joints":
            left = [g - q for g, q in zip(self._goal, self.q, strict=True)]
            most = max(abs(x) for x in left)
            if self._decel is None and (most < 1e-9 or self._speed * dt >= most):
                self.q = list(self._goal)
                self._still()
                self._advance()
                return
            if self._decel is None:
                self._dir = [x / most for x in left]
            step = min(self._speed * dt, most)
            self.q = [q + d * step for q, d in zip(self.q, self._dir, strict=True)]
            self.qd = [d * self._speed for d in self._dir]
        elif self._mode == "tool":
            left = [g - p for g, p in zip(self._goal[:3], self.tcp[:3], strict=True)]
            most = math.sqrt(sum(x * x for x in left))
            if self._decel is None and (most < 1e-9 or self._speed * dt >= most):
                self.tcp = list(self._goal)
                self._still()
                self._advance()
                return
            if self._decel is None:
                self._dir = [x / most for x in left]
            step = min(self._speed * dt, most)
            self.tcp[:3] = [p + d * step for p, d in zip(self.tcp[:3], self._dir, strict=True)]

    def _step(self, dt: float) -> None:
        now = time.monotonic()
        self._watch(now)
        if self._pending is not None and now >= self._pending_at:
            pending, self._pending = self._pending, None
            self._start_program(pending)
        if self.runtime_state == PAUSED and self._lines is not None:
            return
        if self._decel is not None:
            self._speed = max(0.0, self._speed - self._decel * dt)
            if self._speed <= 0.0:
                was_stopj = self._stopj
                self._still()
                if was_stopj and self._lines is not None:
                    self._advance()
                return
            self._move(dt)
        elif self._mode is not None:
            self._speed = self._v * max(0.0, min(1.0, self.speed_scaling))
            self._move(dt)

    def _run(self) -> None:
        period = 1.0 / HZ
        while not self._halt.wait(period):
            with self._lock:
                self._step(period)
                if self.silent or not self._recipe:
                    continue
                package = self._package()
                conns = list(self._started)
            for conn in conns:
                try:
                    conn.send(package)
                except OSError:
                    with self._lock:
                        if conn in self._started:
                            self._started.remove(conn)


__all__ = ["DASHBOARD", "RTDE", "SECONDARY", "FakeUrController", "ur_moves"]

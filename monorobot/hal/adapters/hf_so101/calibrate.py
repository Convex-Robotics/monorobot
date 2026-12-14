"""SO-101 calibration, step by step, for serve's calibration job.

It takes the steps of lerobot's ``calibrate()`` in the same order, but reads its answers as commands on stdin and
reports on stdout, one JSON object per line. Nothing here turns torque on or moves the arm: only a person does.
"""

from __future__ import annotations

import errno
import json
import logging
import os
import queue
import re
import sys
import threading
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import IO, Any

from monorobot import switches
from monorobot.detect.so101 import FAMILY
from monorobot.detect.types import ROBOT_TYPES
from monorobot.fileio import write_private_atomic
from monorobot.hal.adapters.hf_so101.follower import (
    ARM_MOTOR_NAMES,
    GRIPPER_MOTOR_NAME,
    _close_bus_quietly,
    _lerobot_calibration_root,
    _lock_port,
    _port_was_busy,
    _refuse_a_held_port,
)

logger = logging.getLogger(__name__)

# lerobot's motors, in bus order: ids 1 to 6.
MOTORS: tuple[str, ...] = (*ARM_MOTOR_NAMES, GRIPPER_MOTOR_NAME)
MOTOR_IDS: dict[str, int] = {name: i + 1 for i, name in enumerate(MOTORS)}
# wrist_roll turns all the way round, so its range is the full turn, as in lerobot.
FULL_TURN_MOTOR = "wrist_roll"
FULL_TURN: tuple[int, int] = (0, 4095)
MAX_POSITION = 4095                  # an STS3215 counts 4096 steps a turn
POSITION_MODE = 0                    # the STS3215's Operating_Mode for lerobot's set_operating_mode("position")
LIVE_INTERVAL_S = 0.05
COMMANDS: tuple[str, ...] = ("middle", "range", "range_done", "rest", "save")
ERROR_CODES: tuple[str, ...] = (
    "sim_only", "port_busy", "port_denied", "port_gone", "no_answer", "holding", "bad_command", "failed",
)
LABEL = "SO-101"

# Where lerobot keeps each role's file. Every model of the family is the same LeRobot class, so the same folders.
_ROLE_FOLDERS: dict[str, tuple[str, str]] = {
    "follower": ("robots", "so_follower"),
    "leader": ("teleoperators", "so_leader"),
}
# The family's arms, from the robot table: {type: (model, role)}.
_ARMS: dict[str, tuple[str, str]] = {
    slug: (rt.model, rt.role) for slug, rt in ROBOT_TYPES.items() if rt.family == FAMILY and rt.role in _ROLE_FOLDERS
}
TYPES: tuple[str, ...] = tuple(_ARMS)
_CALIBRATION_FOLDERS: dict[str, tuple[str, str]] = {slug: _ROLE_FOLDERS[role] for slug, (_, role) in _ARMS.items()}
_FOLLOWERS = frozenset(slug for slug, (_, role) in _ARMS.items() if role == "follower")
_ROBOT_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")

Emit = Callable[[dict[str, Any]], None]


class SessionError(Exception):
    """The session can't go on: ``code`` is one of ``ERROR_CODES``."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def model_label(type_slug: str) -> str:
    """The arm's model as the robot table names it ("SO-101", "SO-100"); LABEL for a type not of this family."""
    return _ARMS.get(type_slug, (LABEL, ""))[0]


def calibration_file(type_slug: str, robot_id: str) -> Path:
    """Where lerobot keeps this arm's calibration: under its calibration id, in its type's folder."""
    if type_slug not in _CALIBRATION_FOLDERS:
        raise ValueError(f"{type_slug!r} is not an SO-101 arm")
    if not _ROBOT_ID_RE.fullmatch(robot_id):
        raise ValueError(f"a calibration id is 1 to 64 letters, digits, _ or -, not {robot_id!r}")
    return _lerobot_calibration_root().joinpath(*_CALIBRATION_FOLDERS[type_slug], f"{robot_id}.json")


def open_device(type_slug: str, port: str, robot_id: str) -> Any:
    """lerobot's ``SOFollower`` or ``SOLeader`` for the arm, built but not connected: nothing is opened yet."""
    folder = calibration_file(type_slug, robot_id).parent
    if type_slug in _FOLLOWERS:
        from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig

        return SOFollower(SOFollowerRobotConfig(port=port, id=robot_id, calibration_dir=folder))
    from lerobot.teleoperators.so_leader import SOLeader, SOLeaderTeleopConfig

    return SOLeader(SOLeaderTeleopConfig(port=port, id=robot_id, calibration_dir=folder))


# lerobot 0.7's serial port (rustypot) raises an OSError with no errno, only the message of ENOENT, ENXIO or ENODEV.
_GONE_TEXTS = ("no such file or directory", "no such device or address", "no such device", "device not configured")


def _errno_in_chain(exc: BaseException, numbers: set[int], texts: tuple[str, ...] = ()) -> bool:
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, FileNotFoundError) or (
            isinstance(current, OSError) and current.errno in numbers
        ):
            return True
        if texts and isinstance(current, OSError) and current.errno is None \
                and any(text in str(current).lower() for text in texts):
            return True
        current = current.__cause__ or current.__context__
    return False


def connect_error_code(exc: BaseException) -> str:
    if _port_was_busy(exc):
        return "port_busy"
    from monorobot.detect.access import denied_errno

    if denied_errno(exc):
        return "port_denied"
    if _errno_in_chain(exc, {errno.ENOENT, errno.ENXIO, errno.ENODEV}, _GONE_TEXTS):
        return "port_gone"
    text = str(exc)
    if isinstance(exc, RuntimeError) and ("motor check failed" in text or "Missing motor" in text):
        return "no_answer"
    return "failed"


def to_degrees(position: int, range_min: int, range_max: int) -> float:
    """A raw position in degrees, as lerobot's ``DEGREES`` mode reads it: 0 at the middle of the range."""
    return (position - (range_min + range_max) / 2) * 360 / MAX_POSITION


class CalibrationSession:
    """One calibration of one arm, driven by ``commands``.

    ``device`` is lerobot's ``SOFollower`` or ``SOLeader`` (only its ``bus`` is used); ``commands`` yields one
    command at a time, ``None`` when stdin closed; ``emit`` writes one protocol line.
    """

    def __init__(
        self,
        device: Any,
        *,
        port: str,
        file: Path,
        commands: queue.Queue[str | None],
        emit: Emit,
        interval: float = LIVE_INTERVAL_S,
        label: str = LABEL,
    ) -> None:
        self.label = label                   # the arm's model, in log lines: "SO-101" or "SO-100"
        self.device = device
        self.bus = device.bus
        self.port = port
        self.file = file
        self._commands = commands
        self._emit = emit
        self._interval = interval
        self.homings: dict[str, int] | None = None
        self.ranges: dict[str, tuple[int, int]] | None = None
        self.rest_pose_deg: list[float] | None = None

    def run(self) -> int:
        """Run until ``save`` or the end of stdin (0), or a failure (1, after an ``error`` line)."""
        try:
            self._connect()
            return self._serve()
        except SessionError as exc:
            logger.error("calibration stopped: %s", exc.message)
            self._emit({"event": "error", "code": exc.code, "message": exc.message})
            return 1
        except Exception as exc:  # noqa: BLE001 - whatever happened, serve hears why
            logger.exception("calibration failed")
            self._emit({"event": "error", "code": "failed", "message": f"{type(exc).__name__}: {exc}"})
            return 1
        finally:
            _close_bus_quietly(self.device, self.label)   # closes the port; torque stays off

    def _connect(self) -> None:
        if switches.sim_only():
            raise SessionError("sim_only", "MONOROBOT_SIM_ONLY=1 is set, so no serial port is opened")
        try:
            # The bus only: lerobot's connect() would configure the motors and turn their torque back on.
            _refuse_a_held_port(self.port)
            self.bus.connect()
            _lock_port(self.bus, self.port, self.label)
        except Exception as exc:  # noqa: BLE001 - sorted into the protocol's codes
            code = connect_error_code(exc)
            if code == "port_busy":
                message = f"Another program is using {self.port}. Quit it, then try again."
            elif code == "port_denied":
                from monorobot.detect.access import access_fix, denied_message, fix_words

                message = f"{denied_message()} ({self.port}) {fix_words(access_fix(self.port))}"
            elif code == "port_gone":
                message = f"{self.port} is gone. Plug the arm in again."
            elif code == "no_answer":
                message = f"The motors on {self.port} are not answering. Check the arm's power supply."
            else:
                message = f"{type(exc).__name__}: {exc}"
            raise SessionError(code, message) from exc
        # A motor with torque on means the arm is holding, and turning torque off would drop it.
        torque = self.bus.sync_read("Torque_Enable", list(MOTORS), normalize=False, num_retry=2)
        holding = [motor for motor in MOTORS if torque.get(motor)]
        if holding:
            raise SessionError("holding", f"the arm is holding its position (torque on: {', '.join(holding)})")
        # As lerobot's calibrate(): torque off (and the EEPROM unlocked), then position mode.
        self.bus.disable_torque()
        for motor in MOTORS:
            self.bus.write("Operating_Mode", motor, POSITION_MODE)
        logger.info("%s on %s: torque off on every motor", self.label, self.port)
        self._emit({"event": "connected", "motors": list(MOTORS)})

    def _serve(self) -> int:
        while True:
            command = self._commands.get()
            if command is None:
                logger.info("stdin closed before save: nothing was written")
                return 0
            if command == "middle":
                self._middle()
            elif command == "range" and self.homings is not None:
                if not self._range():
                    logger.info("stdin closed while recording the ranges: nothing was written")
                    return 0
            elif command == "rest" and self.ranges is not None:
                self._rest()
            elif command == "save" and self.ranges is not None:
                self._save()
                return 0
            else:
                raise SessionError("bad_command", f"{command!r} can't come now")

    def _middle(self) -> None:
        homings = self.bus.set_half_turn_homings()
        self.homings = {motor: int(homings[motor]) for motor in MOTORS}
        self.ranges = None
        self.rest_pose_deg = None
        self._emit({"event": "middle", "homing_offsets": dict(self.homings)})

    def _range(self) -> bool:
        """Stream the positions until ``range_done`` with every joint moved (True), or stdin closes (False)."""
        recorded = [motor for motor in MOTORS if motor != FULL_TURN_MOTOR]
        first = self._positions()
        mins = {motor: first[motor] for motor in recorded}
        maxes = dict(mins)
        while True:
            positions = self._positions()
            for motor in recorded:
                mins[motor] = min(mins[motor], positions[motor])
                maxes[motor] = max(maxes[motor], positions[motor])
            self._emit({"event": "live", "joints": self._live(positions, mins, maxes)})
            try:
                command = self._commands.get(timeout=self._interval)
            except queue.Empty:
                continue
            if command is None:
                return False
            if command != "range_done":
                raise SessionError("bad_command", f"{command!r} can't come while the ranges are recorded")
            still = [motor for motor in recorded if mins[motor] == maxes[motor]]
            if still:
                self._emit({"event": "range_incomplete", "joints": still})
                continue
            self.ranges = {motor: (mins[motor], maxes[motor]) for motor in recorded}
            self.ranges[FULL_TURN_MOTOR] = FULL_TURN
            self._emit({"event": "range", "ranges": {m: list(r) for m, r in self.ranges.items()}})
            return True

    def _rest(self) -> None:
        assert self.ranges is not None
        positions = self._positions()
        self.rest_pose_deg = [
            round(to_degrees(positions[motor], *self.ranges[motor]), 1) for motor in ARM_MOTOR_NAMES
        ]
        self._emit({"event": "rest", "rest_pose_deg": list(self.rest_pose_deg)})

    def _save(self) -> None:
        from lerobot.motors import MotorCalibration

        assert self.homings is not None and self.ranges is not None
        entries = {
            motor: {
                "id": MOTOR_IDS[motor], "drive_mode": 0, "homing_offset": self.homings[motor],
                "range_min": self.ranges[motor][0], "range_max": self.ranges[motor][1],
            }
            for motor in MOTORS
        }
        # As lerobot's calibrate(): to the motors first, then the file, in lerobot's own format.
        self.bus.write_calibration({motor: MotorCalibration(**entry) for motor, entry in entries.items()})
        self.file.parent.mkdir(parents=True, exist_ok=True)
        write_private_atomic(self.file, json.dumps(entries, indent=4) + "\n")
        logger.info("calibration saved to %s", self.file)
        self._emit({"event": "saved", "path": str(self.file)})

    def _positions(self) -> dict[str, int]:
        values = self.bus.sync_read("Present_Position", list(MOTORS), normalize=False, num_retry=5)
        return {motor: int(values[motor]) for motor in MOTORS}

    @staticmethod
    def _live(
        positions: Mapping[str, int], mins: Mapping[str, int], maxes: Mapping[str, int],
    ) -> list[dict[str, Any]]:
        return [
            {
                "name": motor, "pos": positions[motor],
                "min": mins.get(motor, FULL_TURN[0]), "max": maxes.get(motor, FULL_TURN[1]),
            }
            for motor in MOTORS
        ]


def read_commands(stream: IO[str]) -> queue.Queue[str | None]:
    """Commands from ``stream``, one per line, on a daemon thread; ``None`` once it closes."""
    commands: queue.Queue[str | None] = queue.Queue()

    def pump() -> None:
        try:
            for line in stream:
                text = line.strip()
                if text:
                    commands.put(text)
        except (OSError, ValueError):
            pass
        commands.put(None)

    threading.Thread(target=pump, daemon=True, name="calibrate-stdin").start()
    return commands


def line_writer(out: IO[str]) -> Emit:
    lock = threading.Lock()

    def emit(event: dict[str, Any]) -> None:
        text = json.dumps(event, separators=(",", ":"))
        with lock:
            try:
                out.write(text + "\n")
                out.flush()
            except (OSError, ValueError):
                logger.warning("serve stopped reading: %s", text[:200])

    return emit


def protocol_stream() -> IO[str]:
    """The real stdout, kept for the protocol: anything else printed goes to stderr from now on.

    lerobot prints here and there, which would otherwise break the JSON lines.
    """
    try:
        fd = sys.stdout.fileno()
    except (AttributeError, OSError, ValueError):
        return sys.stdout          # not a real file (a test's runner): use it as it is
    sys.stdout.flush()
    protocol = os.fdopen(os.dup(fd), "w", encoding="utf-8")
    os.dup2(sys.stderr.fileno(), fd)
    return protocol


def main(
    type_slug: str,
    port: str,
    robot_id: str,
    *,
    stdin: IO[str] | None = None,
    out: IO[str] | None = None,
) -> int:
    """``monorobot robot calibrate-session``: run one session on stdin and stdout. Returns the exit code."""
    emit = line_writer(out if out is not None else protocol_stream())
    if switches.sim_only():
        emit({"event": "error", "code": "sim_only",
              "message": f"{switches.SIM_ONLY_ENV}=1 is set, so no serial port is opened"})
        return 1
    try:
        file = calibration_file(type_slug, robot_id)
    except ValueError as exc:
        emit({"event": "error", "code": "bad_command", "message": str(exc)})
        return 1
    try:
        device = open_device(type_slug, port, robot_id)
    except ImportError as exc:
        emit({"event": "error", "code": "failed",
              "message": f"lerobot can't be imported here ({exc}); install monorobot[hf_so101]"})
        return 1
    commands = read_commands(stdin if stdin is not None else sys.stdin)
    return CalibrationSession(device, port=port, file=file, commands=commands, emit=emit,
                              label=model_label(type_slug)).run()


__all__ = [
    "COMMANDS",
    "ERROR_CODES",
    "FULL_TURN",
    "FULL_TURN_MOTOR",
    "MOTORS",
    "TYPES",
    "CalibrationSession",
    "SessionError",
    "calibration_file",
    "connect_error_code",
    "line_writer",
    "main",
    "open_device",
    "read_commands",
    "to_degrees",
]

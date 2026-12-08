"""Elephant Robotics M5 arms (myCobot 280, myCobot 320, mechArm 270): six joints over USB serial at 115200 baud.

The M5 base board must run the maker's Transponder firmware, and the top board the maker's firmware for it. Whether
opening the port resets the board, and what the servos do while it restarts, is not confirmed: hold the arm the
first time. The arm's speed number (1 to 100) has no unit in the maker's documents. The arms have no brakes and their
zero pose points straight up, so there is no pose to fold to at the end of an app. The grippers are separate
accessories with their own commands; this driver drives none.

Joint limits (``description/SOURCE.txt``) are, joint by joint, the tightest of pymycobot 4.0.7's ``robot_info.py``,
the maker's URDF (mycobot_ros commit c0d6fbe8f7d9b18b46a9fcb0b041e5bc2d66196b) and the maker's product parameters
page, read 2026-11-14.
"""

from __future__ import annotations

import logging
import math
import threading
import time
import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from monorobot.hal.adapters.elephant_mycobot import protocol as wire
from monorobot.hal.base import ArmRobot
from monorobot.hal.hold import HoldsAtStop
from monorobot.hal.limits import capability_limits, tighter
from monorobot.hal.protocol import TelemetryFrame

logger = logging.getLogger(__name__)

DESCRIPTION = Path(__file__).resolve().parent / "description"

BAUD = 115200
# The maker's library waits this long after opening a 280's port.
OPEN_WAIT_S = 1.5
READ_TIMEOUT_S = 0.05
# As the maker's library on macOS and Linux: wait 0.5 s for an answer, ask three times.
ANSWER_WAIT_S = 0.5
ASK_TRIES = 3
POLL_S = 0.1
REACHED_DEG = 1.0
TIME_FACTOR = 1.5
TIME_SLACK_S = 2.0
MAX_MOVE_S = 60.0
# A reading this far past a limit refuses the connect and stops a move.
READING_SLACK_DEG = 2.0
MARGIN_DEG = 0.5
# Previews cap the joints at half of the speed map.
PREVIEW_SPEED_SHARE = 0.5
STOP_REPEATS = 3
STOP_GAP_S = 0.02
WAYPOINT_HZ = 20.0
WAYPOINT_S = 1.0 / WAYPOINT_HZ
TIP_SPEED_CAP_M_S = 0.1
POSE_TOLERANCE_M = 0.005
TURN_TOLERANCE_RAD = 0.05
# In the solver, one metre of tip error weighs as much as 10 radians of turn.
IK_ITERATIONS = 30
IK_TURN_WEIGHT_M = 0.1
IK_STEP_RAD = 1e-6
IK_DAMPING = 0.01
IK_MOST_RAD = 0.2
HOME_SPEED = 0.2

SUPPORT_WORDS = "support the arm before switching it off: it has no brakes and falls when its power is cut"


def _urdf_limits(urdf: Path, joints: tuple[str, ...]) -> tuple[tuple[float, float], ...]:
    found: dict[str, tuple[float, float]] = {}
    for joint in ElementTree.parse(urdf).getroot().findall("joint"):
        limit = joint.find("limit")
        if joint.get("type") == "revolute" and limit is not None:
            found[str(joint.get("name"))] = (float(limit.attrib["lower"]), float(limit.attrib["upper"]))
    return tuple(found[name] for name in joints)


def _chain_reach(urdf: Path, joints: tuple[str, ...]) -> float:
    total = 0.0
    for joint in ElementTree.parse(urdf).getroot().findall("joint"):
        if joint.get("name") in joints:
            origin = joint.find("origin")
            if origin is not None:
                total += math.dist((0.0, 0.0, 0.0), [float(v) for v in origin.get("xyz", "0 0 0").split()])
    return total


def _rad(pairs: tuple[tuple[float, float], ...]) -> tuple[tuple[float, float], ...]:
    return tuple((math.radians(lo), math.radians(hi)) for lo, hi in pairs)


@dataclass(frozen=True)
class ElephantModel:
    slug: str
    name: str
    urdf: str
    urdf_joints: tuple[str, ...]
    tip_frame: str
    # What speed number 100 means, in our map.
    top_deg_s: float
    library_deg: tuple[tuple[float, float], ...]
    page_deg: tuple[tuple[float, float], ...]

    @property
    def urdf_path(self) -> Path:
        return DESCRIPTION / self.urdf

    @property
    def urdf_rad(self) -> tuple[tuple[float, float], ...]:
        return _urdf_limits(self.urdf_path, self.urdf_joints)

    @property
    def source_rad(self) -> tuple[tuple[float, float], ...]:
        return tighter(tighter(_rad(self.library_deg), self.urdf_rad), _rad(self.page_deg))

    @property
    def limits_rad(self) -> tuple[tuple[float, float], ...]:
        margin = math.radians(MARGIN_DEG)
        return tuple((lo + margin, hi - margin) for lo, hi in self.source_rad)

    @property
    def joint_names(self) -> tuple[str, ...]:
        return tuple(f"joint{i}" for i in range(1, 7))


_COBOT_JOINTS = ("joint2_to_joint1", "joint3_to_joint2", "joint4_to_joint3", "joint5_to_joint4", "joint6_to_joint5",
                 "joint6output_to_joint6")
_MECHARM_JOINTS = ("joint1_to_base", "joint2_to_joint1", "joint3_to_joint2", "joint4_to_joint3", "joint5_to_joint4",
                   "joint6_to_joint5")
_ANY = (-math.inf, math.inf)

MODELS: dict[str, ElephantModel] = {m.slug: m for m in (
    ElephantModel(
        "elephant_mycobot_280", "myCobot 280", "mycobot_280_m5.urdf", _COBOT_JOINTS, "joint6_flange",
        # The URDF's joint velocity, 2.7925 rad/s.
        160.0,
        ((-168, 168), (-140, 140), (-150, 150), (-150, 150), (-155, 160), (-180, 180)),
        ((-165, 165), (-165, 165), (-165, 165), (-165, 165), (-165, 165), (-175, 175)),
    ),
    ElephantModel(
        "elephant_mycobot_320", "myCobot 320", "new_mycobot_pro_320_m5_2022.urdf", _COBOT_JOINTS, "link6",
        # No source names a joint speed.
        120.0,
        ((-168, 168), (-135, 135), (-145, 145), (-145, 145), (-168, 168), (-180, 180)),
        ((-165, 165), (-165, 165), (-165, 165), (-165, 165), (-165, 165), (-175, 175)),
    ),
    ElephantModel(
        "elephant_mecharm_270", "mechArm 270", "mecharm_270_m5.urdf", _MECHARM_JOINTS, "link6",
        # The maker's page gives 120 deg/s as the top joint speed.
        120.0,
        ((-160, 160), (-75, 120), (-175, 65), (-155, 155), (-115, 115), (-180, 180)),
        ((-160, 160), (-85, 90), (-180, 45), (-160, 160), (-100, 100), _ANY),
    ),
)}


def capabilities(model: ElephantModel) -> dict[str, Any]:
    return {
        "kind": "arm", "dof": 6, "has_gripper": False, "position_feedback": True,
        "max_reach_m": round(_chain_reach(model.urdf_path, model.urdf_joints), 4),
        "min_z_m": 0.0,
        **capability_limits(model.limits_rad),
        "extras": {"bus": "USB serial 115200", "joint_speed_deg_s": model.top_deg_s * PREVIEW_SPEED_SHARE},
    }


def solve_pose(model: ElephantModel, target: np.ndarray, seed: Any) -> tuple[list[float], float, float]:
    """Joints (radians) that put the flange at ``target`` (4x4, base frame), solved from ``seed`` within the declared
    limits, and the remaining error in metres and radians. It stays on the seed's branch, where ikpy's solver may jump.
    """
    from scipy.spatial.transform import Rotation

    chain = kinematics(model)
    lo = np.array([a for a, _ in model.limits_rad])
    hi = np.array([b for _, b in model.limits_rad])
    q = np.clip(np.asarray(seed, dtype=float), lo, hi)

    def errors(here: np.ndarray) -> np.ndarray:
        return np.concatenate([target[:3, 3] - here[:3, 3],
                               IK_TURN_WEIGHT_M * Rotation.from_matrix(target[:3, :3] @ here[:3, :3].T).as_rotvec()])

    for _ in range(IK_ITERATIONS):
        here = chain.fk(q)
        error = errors(here)
        if np.linalg.norm(error[:3]) < 1e-5 and np.linalg.norm(error[3:]) < 1e-5 * IK_TURN_WEIGHT_M:
            break
        jacobian = np.zeros((6, 6))
        for j in range(6):
            moved = q.copy()
            moved[j] += IK_STEP_RAD
            there = chain.fk(moved)
            jacobian[:3, j] = (there[:3, 3] - here[:3, 3]) / IK_STEP_RAD
            jacobian[3:, j] = IK_TURN_WEIGHT_M * Rotation.from_matrix(
                there[:3, :3] @ here[:3, :3].T).as_rotvec() / IK_STEP_RAD
        step = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + IK_DAMPING ** 2 * np.eye(6), error)
        biggest = float(np.max(np.abs(step)))
        if biggest > IK_MOST_RAD:
            step *= IK_MOST_RAD / biggest
        q = np.clip(q + step, lo, hi)
    error = errors(chain.fk(q))
    return [float(v) for v in q], float(np.linalg.norm(error[:3])), float(np.linalg.norm(error[3:]) / IK_TURN_WEIGHT_M)


_kinematics: dict[str, Any] = {}
_kinematics_lock = threading.Lock()


def kinematics(model: ElephantModel) -> Any:
    with _kinematics_lock:
        if model.slug not in _kinematics:
            from monorobot.hal.kinematics import URDFChainKinematics

            _kinematics[model.slug] = URDFChainKinematics(model.urdf_path, model.urdf_joints,
                                                          target_frame=model.tip_frame,
                                                          joint_limits_rad=model.limits_rad)
        return _kinematics[model.slug]


def _positive(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a number above 0, not {value!r}")
    return float(value)


def _finite(values: Any, count: int, what: str) -> tuple[float, ...]:
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{what} must be {count} numbers")
    try:
        out = tuple(float(v) for v in values)
    except (TypeError, ValueError):
        raise ValueError(f"{what} must be {count} numbers") from None
    if len(out) != count:
        raise ValueError(f"{what} must be {count} numbers, not {len(out)}")
    if not all(math.isfinite(v) for v in out):
        raise ValueError(f"{what} holds a number that is not finite: {list(out)}")
    return out


class _ElephantBase(ArmRobot, HoldsAtStop):
    MODEL: ClassVar[ElephantModel]
    CAPABILITIES: ClassVar[dict[str, Any]]
    # The servos hold by themselves, with no program running.
    HOLD_NEEDS_THE_PROCESS: ClassVar[bool] = False
    TELEMETRY_HZ = 10.0
    RPC_TIMEOUT_S = TIME_FACTOR * MAX_MOVE_S + TIME_SLACK_S + 30.0
    DISCONNECT_TIMEOUT_S = 5.0

    def __init__(self, port: str) -> None:
        """``port``: the arm's serial device (``/dev/cu.usbserial-...`` on macOS, ``/dev/ttyUSB0`` or
        ``/dev/ttyACM0`` on Linux)."""
        super().__init__()
        if not isinstance(port, str) or not port.strip():
            raise ValueError(f"{type(self).__name__} needs the arm's serial port (port); none is ever guessed")
        self.port = port.strip()
        self._serial: Any = None
        self._reader: threading.Thread | None = None
        self._halt = threading.Event()
        self._buffer = b""
        self._replies: dict[int, tuple[float, wire.Frame]] = {}
        # The board may echo a frame back, and an echo is no answer.
        self._sent: dict[int, wire.Frame] = {}
        self._cond = threading.Condition()
        self._connected = False
        self._lost: str | None = None
        self._versions: dict[str, float] = {}
        # Bumped by every stop under _write_lock; a move that sees it change ends with False.
        self._stops = 0
        # Set by a stop from the user and never cleared: no motion is sent from then on.
        self._latched = False
        self._write_lock = threading.Lock()
        self._ask_lock = threading.Lock()
        self._move_lock = threading.Lock()
        self._moving = False
        self._gripper_warned = False
        self.exit_effect: str | None = None

    @property
    def _name(self) -> str:
        return self.MODEL.name

    def _joint_target(self, joints: Any, what: str = "joints") -> tuple[float, ...]:
        names = self.MODEL.joint_names
        target = _finite(joints, 6, what)
        for i, (value, (lo, hi)) in enumerate(zip(target, self.MODEL.limits_rad, strict=True)):
            if not lo <= value <= hi:
                raise ValueError(f"{what}: joint {i} ({names[i]}) at {value:.4f} rad is outside {lo:.4f}..{hi:.4f}")
        return target

    def speed_number(self, speed: float) -> int:
        """The arm's speed number for ``speed`` (0..1 of the preview's top joint speed), rounded down so never
        faster than asked."""
        speed = _positive("speed", speed)
        number = math.floor(min(speed, 1.0) * PREVIEW_SPEED_SHARE * 100 + 1e-9)
        if number < 1:
            raise ValueError(f"speed {speed} is under the arm's slowest, 0.02")
        return number

    def joint_speed_deg_s(self, number: int) -> float:
        return number / 100.0 * self.MODEL.top_deg_s

    def _write(self, data: bytes) -> float:
        with self._write_lock:
            return self._write_locked(data)

    def _write_locked(self, data: bytes) -> float:
        port = self._serial
        if port is None:
            raise RuntimeError(f"{self._name}'s port is closed")
        frames, _ = wire.split_frames(data)
        with self._cond:
            for sent in frames:
                self._sent[sent.code] = sent
        at = time.monotonic()
        try:
            port.write(data)
        except Exception as exc:  # noqa: BLE001 - pyserial and the OS fail in their own ways
            raise RuntimeError(f"writing to {self.port} failed: {exc}") from exc
        return at

    def _read(self) -> None:
        port = self._serial
        while not self._halt.is_set():
            try:
                waiting = port.in_waiting
                chunk = port.read(waiting if waiting > 0 else 1)
            except Exception as exc:  # noqa: BLE001 - pyserial and the OS fail in their own ways
                if not self._halt.is_set():
                    self._lost = f"reading {self.port} failed: {exc}"
                    logger.error("%s: %s", self._name, self._lost)
                return
            if not chunk:
                continue
            frames, self._buffer = wire.split_frames(self._buffer + bytes(chunk))
            if not frames:
                continue
            now = time.monotonic()
            with self._cond:
                for found in frames:
                    if self._sent.get(found.code) == found:
                        continue
                    self._replies[found.code] = (now, found)
                self._cond.notify_all()

    def _ask(self, question: bytes, code: int) -> wire.Frame | None:
        with self._ask_lock:
            for _ in range(ASK_TRIES):
                if self._serial is None or self._halt.is_set():
                    return None
                sent_at = self._write(question)
                deadline = sent_at + ANSWER_WAIT_S
                with self._cond:
                    while True:
                        found = self._replies.get(code)
                        if found is not None and found[0] >= sent_at:
                            return found[1]
                        left = deadline - time.monotonic()
                        if left <= 0 or self._halt.is_set():
                            break
                        self._cond.wait(left)
            return None

    def _read_angles_deg(self) -> list[float]:
        try:
            return wire.angles_from(self._ask(wire.get_angles(), wire.GET_ANGLES))
        except wire.ReplyError as exc:
            raise RuntimeError(f"{self._name}: could not read the joints: {exc}") from None

    def _do_connect(self) -> bool:
        if self.is_connected():
            return True
        if self._latched:
            logger.error("%s was stopped by the user: this driver does not start it again (start a new one)",
                         self._name)
            return False
        self._close_all()
        try:
            import serial
        except ImportError:
            logger.error("%s needs pyserial, a core dependency of monorobot", self._name)
            return False
        try:
            report = self._open(serial)
        except Exception as exc:  # noqa: BLE001 - pyserial, the OS and the arm each fail in their own way
            self._close_all()
            logger.error("%s on %s: %s", self._name, self.port, exc)
            return False
        self.exit_effect = None
        logger.info("%s on %s connected: %s", self._name, self.port, report)
        return True

    def _open(self, serial: Any) -> str:
        port = serial.Serial()
        port.port = self.port
        port.baudrate = BAUD
        port.timeout = READ_TIMEOUT_S
        # As the maker's library: RTS low before the port opens. DTR stays at pyserial's default, since changing
        # it can reset the board.
        port.rts = False
        port.open()
        self._serial = port
        self._buffer = b""
        with self._cond:
            self._replies.clear()
            self._sent.clear()
        self._lost = None
        self._halt.clear()
        self._reader = threading.Thread(target=self._read, daemon=True, name="elephant-serial-reader")
        self._reader.start()
        time.sleep(OPEN_WAIT_S)
        hint = (" Is the arm on, on this port, with the maker's Transponder firmware on its base board and its top "
                "board's firmware on the top?")
        try:
            system = wire.version_from(self._ask(wire.software_version(), wire.SOFTWARE_VERSION),
                                       wire.SOFTWARE_VERSION, "the system version question")
            basic = wire.version_from(self._ask(wire.get_basic_version(), wire.GET_BASIC_VERSION),
                                      wire.GET_BASIC_VERSION, "the base board version question")
            angles = wire.angles_from(self._ask(wire.get_angles(), wire.GET_ANGLES))
        except wire.ReplyError as exc:
            raise RuntimeError(f"{exc}.{hint}") from None
        problem = self._past_limits(angles)
        if problem:
            raise RuntimeError(f"{problem}. Is this a {self._name}? Pick the type of the arm you have.")
        self._versions = {"system": system, "basic": basic}
        self._write(wire.set_fresh_mode(wire.FRESH_LATEST))
        self._connected = True
        return (f"system {system}, base board {basic}, angles "
                + ", ".join(f"{a:.1f}" for a in angles) + " degrees")

    def _past_limits(self, angles_deg: list[float]) -> str | None:
        for i, (value, (lo, hi)) in enumerate(zip(angles_deg, self.MODEL.limits_rad, strict=True)):
            lo_deg, hi_deg = math.degrees(lo), math.degrees(hi)
            if value < lo_deg - READING_SLACK_DEG or value > hi_deg + READING_SLACK_DEG:
                return (f"joint {i + 1} reads {value:.1f} degrees, past its limits {lo_deg:.1f}..{hi_deg:.1f} by more "
                        f"than {READING_SLACK_DEG:.0f}")
        return None

    def _close_all(self) -> None:
        self._halt.set()
        with self._cond:
            self._cond.notify_all()
        reader, self._reader = self._reader, None
        if reader is not None and reader is not threading.current_thread():
            reader.join(timeout=1.0)
        with self._write_lock:
            port, self._serial = self._serial, None
        if port is not None:
            try:
                port.close()
            except Exception:  # noqa: BLE001 - closing what is left; nothing else to do
                logger.debug("closing %s failed", self.port, exc_info=True)
        self._connected = False

    def _do_disconnect(self) -> None:
        """Sends nothing: the arm stays where it is, holding."""
        held = self._connected
        self._close_all()
        if held:
            self.exit_effect = "hold"
            logger.warning("%s: the arm stays where it is, holding while it has power; %s", self._name,
                           SUPPORT_WORDS)

    def is_connected(self) -> bool:
        reader = self._reader
        return (self._connected and self._lost is None and self._serial is not None and reader is not None
                and reader.is_alive())

    def _state_ready(self) -> None:
        if not self.is_connected():
            why = f" ({self._lost})" if self._lost else ""
            raise RuntimeError(f"{self._name} is not connected{why}; call connect() first")

    def emergency_stop(self) -> None:
        """Send the stop command three times, 20 ms apart: the servos hold where they are, never released. Safe
        from any thread; a move in progress returns False."""
        with self._write_lock:
            self._stops += 1
            if self._serial is None:
                return
        problem = None
        for i in range(STOP_REPEATS):
            if i:
                time.sleep(STOP_GAP_S)
            try:
                self._write(wire.stop())
            except RuntimeError as exc:
                problem = exc
        if problem is not None:
            logger.error("%s: the stop could not be sent (%s); hold the arm and switch it off", self._name, problem)
        else:
            logger.warning("%s: stopped; the servos hold where they are", self._name)

    def _stop_and_latch(self) -> None:
        """Once latched, no motion is sent and connect is refused. Nothing unlatches."""
        self._latched = True
        self.emergency_stop()

    def _stop_count(self, what: str) -> int | None:
        """Read the stop count and the latch together, first, so a later Stop ends what follows; None when latched."""
        with self._write_lock:
            latched, count = self._latched, self._stops
        if latched:
            logger.warning("%s: %s not sent: the arm was stopped by the user", self._name, what)
            return None
        return count

    def _stopped_since(self, stops: int) -> bool:
        return self._latched or self._stops != stops

    def _send_motion(self, data: bytes, stops: int) -> bool:
        with self._write_lock:
            if self._stopped_since(stops) or self._serial is None:
                return False
            try:
                self._write_locked(data)
                return True
            except RuntimeError as exc:
                problem = str(exc)
        logger.error("%s: the move was not sent: %s", self._name, problem)
        return False

    def get_joint_positions(self) -> list[float]:
        self._state_ready()
        return [math.radians(a) for a in self._read_angles_deg()]

    def get_joint_limits(self) -> list[list[float]]:
        return [[lo, hi] for lo, hi in self.MODEL.limits_rad]

    def get_firmware_versions(self) -> dict[str, float]:
        """The firmware versions read at connect: ``system`` and ``basic`` (the base board's)."""
        self._state_ready()
        return dict(self._versions)

    def get_error_info(self) -> dict[str, Any]:
        """The arm's error code and its words: ``{"code": 0, "words": "no error"}``."""
        self._state_ready()
        try:
            code = wire.error_from(self._ask(wire.get_error_info(), wire.GET_ERROR_INFO))
        except wire.ReplyError as exc:
            raise RuntimeError(f"{self._name}: could not read its error code: {exc}") from None
        return {"code": code, "words": wire.error_words(code)}

    def is_arm_moving(self) -> bool:
        self._state_ready()
        try:
            return wire.flag_from(self._ask(wire.is_moving(), wire.IS_MOVING), wire.IS_MOVING, "the moving question")
        except wire.ReplyError as exc:
            raise RuntimeError(f"{self._name}: {exc}") from None

    def _tip(self, joints_rad: list[float]) -> tuple[np.ndarray, np.ndarray]:
        from monorobot.hal.kinematics import xyz_quat_from_pose

        return xyz_quat_from_pose(kinematics(self.MODEL).fk(joints_rad))

    def get_end_effector_pose(self) -> tuple[np.ndarray, np.ndarray]:
        return self._tip(self.get_joint_positions())

    def get_telemetry(self) -> TelemetryFrame:
        joints = self.get_joint_positions()
        try:
            position, quat = self._tip(joints)
            pose = [*map(float, position), *map(float, quat)]
        except Exception:  # noqa: BLE001 - a frame with no pose is better than none
            pose = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        return TelemetryFrame(ts=time.time(), robot=self.MODEL.slug, joints=joints, pose=pose, gripper=0.0,
                              is_moving=self._moving)

    def _one_move(self) -> threading.Lock:
        if not self._move_lock.acquire(blocking=False):
            raise RuntimeError(f"{self._name} is already moving: one move at a time")
        return self._move_lock

    def _log_error(self) -> None:
        try:
            info = self.get_error_info()
        except RuntimeError as exc:
            logger.error("%s: %s", self._name, exc)
            return
        logger.error("%s: the arm reports %s (code %d)", self._name, info["words"], info["code"])

    def _wait_there(self, target_deg: list[float], stops: int, planned_s: float, began: float | None = None) -> bool:
        deadline = (time.monotonic() if began is None else began) + TIME_FACTOR * planned_s + TIME_SLACK_S
        question = wire.is_in_position(target_deg)
        while True:
            if self._stopped_since(stops):
                return False
            if not self.is_connected():
                logger.error("%s: the link was lost during the move", self._name)
                return False
            try:
                now = self._read_angles_deg()
            except RuntimeError as exc:
                logger.warning("%s", exc)
                now = None
            if now is not None:
                if max(abs(a - b) for a, b in zip(now, target_deg, strict=True)) <= REACHED_DEG:
                    return True
                problem = self._past_limits(now)
                if problem:
                    logger.error("%s: %s; stopping the move", self._name, problem)
                    self.emergency_stop()
                    return False
                try:
                    if wire.flag_from(self._ask(question, wire.IS_IN_POSITION), wire.IS_IN_POSITION,
                                      "the position question"):
                        logger.debug("%s says it is in position; its angles are not within %.1f degree yet",
                                     self._name, REACHED_DEG)
                except wire.ReplyError:
                    pass
            if time.monotonic() > deadline:
                logger.error("%s: the move did not get within %.1f degree of its target in time; stopping it",
                             self._name, REACHED_DEG)
                # Stop first: a stuck arm keeps pushing until the stop goes out, and the error code stays readable.
                self.emergency_stop()
                self._log_error()
                return False
            time.sleep(POLL_S)

    def move_joints(self, joints: list[float], speed: float = 0.5) -> bool:
        """``speed`` is 0..1 of the preview's top joint speed (``CAPABILITIES["extras"]["joint_speed_deg_s"]``).
        Blocks until there (True) or stopped or out of time (False)."""
        target = self._joint_target(joints)
        number = self.speed_number(speed)
        stops = self._stop_count("move_joints")
        if stops is None:
            return False
        lock = self._one_move()
        try:
            self._state_ready()
            start = self._read_angles_deg()
            target_deg = [math.degrees(v) for v in target]
            planned = max(abs(a - b) for a, b in zip(target_deg, start, strict=True)) / self.joint_speed_deg_s(number)
            if planned > MAX_MOVE_S:
                raise ValueError(f"this move would take about {planned:.0f} s, more than {MAX_MOVE_S:.0f} s: raise "
                                 f"speed or move a shorter way")
            self._moving = True
            if not self._send_motion(wire.send_angles(target_deg, number), stops):
                return False
            return self._wait_there(target_deg, stops, planned)
        finally:
            self._moving = False
            lock.release()

    def move_to_home(self) -> bool:
        """Move to the maker's zero pose (straight up on the 280 and 320). The end of an app does not call it."""
        return self.move_joints([0.0] * 6, speed=HOME_SPEED)

    def _plan_line(self, start: list[float], xyz: tuple[float, ...], quat: tuple[float, ...] | None,
                   tip_speed: float) -> list[tuple[list[float], int]]:
        from monorobot.hal.kinematics import cartesian_path, pose_from_xyz_quat

        chain = kinematics(self.MODEL)
        limits = self.MODEL.limits_rad
        # The solver starts inside the limits: a joint resting on a bound may read a hair past it.
        seed = [min(max(v, lo + 1e-6), hi - 1e-6) for v, (lo, hi) in zip(start, limits, strict=True)]
        begin = chain.fk(seed)
        end = pose_from_xyz_quat(xyz, quat)
        if quat is None:
            end[:3, :3] = begin[:3, :3]
        seconds = max(math.dist(begin[:3, 3], xyz) / tip_speed, WAYPOINT_S)
        if seconds > MAX_MOVE_S:
            raise ValueError(f"this move would take about {seconds:.0f} s, more than {MAX_MOVE_S:.0f} s: raise speed")
        cap = self.speed_number(1.0)
        top = self.joint_speed_deg_s(cap)
        steps = max(1, math.ceil(seconds * WAYPOINT_HZ))
        for _ in range(2):
            joints, previous, need = [], seed, 0.0
            for pose in cartesian_path(begin, end, steps + 1)[1:]:
                solved, off_m, off_rad = solve_pose(self.MODEL, pose, previous)
                if off_m > POSE_TOLERANCE_M or off_rad > TURN_TOLERANCE_RAD:
                    raise ValueError(f"{self._name} cannot follow a straight line to {list(xyz)} within its joint "
                                     f"limits (off by {off_m:.3f} m and {math.degrees(off_rad):.1f} degrees)")
                point = list(self._joint_target([float(v) for v in solved], "a point of the line"))
                step = max(abs(math.degrees(a - b)) for a, b in zip(point, previous, strict=True))
                need = max(need, step / WAYPOINT_S)
                joints.append(point)
                previous = point
            if need <= top:
                break
            steps = math.ceil(steps * need / top) + 1
            if steps / WAYPOINT_HZ > MAX_MOVE_S:
                break
        if need > top:
            raise ValueError(f"{self._name}'s joints cannot follow this line at {tip_speed} m/s within "
                             f"{top:.0f} deg/s (it passes near a pose where a joint must turn fast): lower speed "
                             f"or move by joints")
        plan = []
        previous = seed
        for point in joints:
            step = max(abs(math.degrees(a - b)) for a, b in zip(point, previous, strict=True))
            number = max(1, min(cap, math.ceil(step / WAYPOINT_S / self.MODEL.top_deg_s * 100 - 1e-9)))
            plan.append(([math.degrees(v) for v in point], number))
            previous = point
        return plan

    def move_to_pose(
        self,
        position: tuple[float, float, float],
        orientation: tuple[float, float, float, float] | None = None,
        speed: float = 0.1,
    ) -> bool:
        """Move the flange in a straight line to ``position`` (metres, base frame) and ``orientation`` (qx, qy, qz,
        qw; None keeps the present one). ``speed`` is the tip's speed in m/s, capped at ``TIP_SPEED_CAP_M_S``.
        Blocks until there (True), or stopped or out of time (False)."""
        xyz = _finite(position, 3, "position")
        quat = None if orientation is None else _finite(orientation, 4, "orientation")
        tip = min(_positive("speed", speed), TIP_SPEED_CAP_M_S)
        reach = self.CAPABILITIES["max_reach_m"]
        distance = math.dist((0.0, 0.0, 0.0), xyz)
        if distance > reach:
            raise ValueError(f"{list(xyz)} is {distance:.3f} m from the base, past the {self._name}'s reach of "
                             f"{reach} m")
        if xyz[2] < 0.0:
            raise ValueError(f"z = {xyz[2]:.3f} m is below the plane the base stands on")
        stops = self._stop_count("move_to_pose")
        if stops is None:
            return False
        lock = self._one_move()
        try:
            self._state_ready()
            start = [math.radians(a) for a in self._read_angles_deg()]
            plan = self._plan_line(start, xyz, quat, tip)
            self._moving = True
            began = time.monotonic()
            for i, (point, number) in enumerate(plan):
                wait = began + i * WAYPOINT_S - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
                if not self._send_motion(wire.send_angles(point, number), stops):
                    return False
            return self._wait_there(plan[-1][0], stops, len(plan) * WAYPOINT_S, began)
        finally:
            self._moving = False
            lock.release()

    def _no_gripper(self) -> bool:
        if not self._gripper_warned:
            self._gripper_warned = True
            logger.warning("%s: this driver drives no gripper; gripper calls do nothing and return False",
                           self._name)
        return False

    def gripper_open(self, width: float | None = None) -> bool:
        return self._no_gripper()

    def gripper_close(self, force: float = 10.0) -> bool:
        return self._no_gripper()

    def gripper_get_width(self) -> float:
        return 0.0


class MyCobot280Adapter(_ElephantBase):
    """Elephant Robotics myCobot 280 M5. Preview: not yet run on a real robot."""

    MODEL = MODELS["elephant_mycobot_280"]
    CAPABILITIES = capabilities(MODEL)


class MyCobot320Adapter(_ElephantBase):
    """Elephant Robotics myCobot 320 M5. Preview: not yet run on a real robot."""

    MODEL = MODELS["elephant_mycobot_320"]
    CAPABILITIES = capabilities(MODEL)


class MechArm270Adapter(_ElephantBase):
    """Elephant Robotics mechArm 270 M5. Preview: not yet run on a real robot."""

    MODEL = MODELS["elephant_mecharm_270"]
    CAPABILITIES = capabilities(MODEL)


ADAPTERS: dict[str, type[_ElephantBase]] = {
    cls.MODEL.slug: cls for cls in (MyCobot280Adapter, MyCobot320Adapter, MechArm270Adapter)
}

__all__ = [
    "ADAPTERS", "MODELS", "ElephantModel", "MechArm270Adapter", "MyCobot280Adapter", "MyCobot320Adapter",
    "capabilities", "kinematics", "solve_pose",
]

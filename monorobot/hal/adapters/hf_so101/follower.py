"""SO-101 follower adapter: the powered SO-ARM101 arm (5 joints + gripper) driven through lerobot.

Six Feetech STS3215 servos (IDs 1-6) share one USB serial bus. Joints are in radians at the adapter's boundary and
gripper widths run from 0.0 (closed) to 1.0 (open).
"""

from __future__ import annotations

import errno
import json
import logging
import math
import numbers
import os
import shutil
import statistics
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Literal, NamedTuple

import numpy as np

from monorobot.detect.holders import Holder, holders_text, port_holders
from monorobot.hal import pacing
from monorobot.hal.base import ArmRobot, required_port
from monorobot.hal.hold import HoldsAtStop
from monorobot.hal.protocol import TelemetryFrame
from monorobot.install_hints import install_hint

logger = logging.getLogger(__name__)

# lerobot motor names in bus order; the gripper is the sixth motor.
ARM_MOTOR_NAMES: tuple[str, ...] = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
)
GRIPPER_MOTOR_NAME: str = "gripper"
ARM_DOFS: int = 5
_MOTORS: tuple[str, ...] = (*ARM_MOTOR_NAMES, GRIPPER_MOTOR_NAME)

# Vendored from TheRobotStudio's SO-ARM100 repository (Apache-2.0, see urdf/LICENSE).
_URDF_PATH = Path(__file__).parent / "urdf" / "so101_new_calib.urdf"
_URDF_TARGET_FRAME = "gripper_frame_link"


def _urdf_joint_limits_rad(path: Path = _URDF_PATH) -> tuple[tuple[float, float], ...]:
    from monorobot.hal.limits import urdf_joint_limits

    return urdf_joint_limits(path, ARM_MOTOR_NAMES)


JOINT_LIMITS_RAD: tuple[tuple[float, float], ...] = _urdf_joint_limits_rad()
JOINT_LIMITS_DEG: tuple[tuple[float, float], ...] = tuple(
    (math.degrees(lo), math.degrees(hi)) for lo, hi in JOINT_LIMITS_RAD
)
REST_POSE_MARGIN_DEG = 2.0
# A calibrated rest pose rests on the stops, at or a little past a URDF limit; further past than this is refused.
REST_POSE_TOLERANCE_DEG = 10.0

ConnectMode = Literal["configure", "attach"]
CONNECT_MODES: tuple[str, ...] = ("configure", "attach")

EXTRA_INTERVAL_S: float = 1.0

HOME_JOINT_POSITIONS_DEG: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0)
HOME_JOINT_POSITIONS_RAD: list[float] = [math.radians(d) for d in HOME_JOINT_POSITIONS_DEG]

# lerobot's gripper scale: 0 = closed, 100 = open (same direction as the HAL's 0.0-1.0 width).
GRIPPER_OPEN_LEROBOT: float = 100.0
GRIPPER_CLOSED_LEROBOT: float = 0.0

_PACKAGED_DEFAULT_CALIBRATION = (
    Path(__file__).parent / "calibrations" / "follower_default.json"
)

# STS3215 servos are position-controlled and get jerky with coarse waypoints or very fast command streams.
_MOVE_CARTESIAN_STEP_M: float = 0.005
_MOVE_STREAM_RATE_HZ: int = 60
_MOVE_MIN_DURATION_S: float = 0.20
_MOVE_DEFAULT_SPEED_MPS: float = 0.10
_MOVE_IK_MAX_ITERS_PER_STEP: int = 50
_MOVE_IK_POS_TOL_M: float = 5e-4
_MOVE_IK_REACH_TOL_M: float = 5e-3

OnExit = Literal["rest", "hold", "release"]
ON_EXIT_CHOICES: tuple[str, ...] = ("rest", "hold", "release")

# The folded rest pose, 2 to 6 degrees short of the end stops an unpowered SO-101 rests on (about -102, +96, -100).
# Gravity pulls each of these joints toward its stop there, so the arm settles onto them once torque is off.
REST_POSE_DEG: dict[str, float] = {"shoulder_lift": -98.0, "elbow_flex": 94.0, "wrist_flex": -94.0}
# The same pose in lerobot's -100..100 units (use_degrees=False).
REST_POSE_RANGE: dict[str, float] = {"shoulder_lift": -95.0, "elbow_flex": 97.0, "wrist_flex": -92.5}
REST_SPEED_DEG_S: float = 30.0
# Torque goes off after the fold only with every arm joint measured within this of the rest pose: torque off short
# of rest drops the arm.
REST_REACHED_TOL_DEG: float = 3.0
# Heights are measured from the table: z = 0 at the base's underside.
_TABLE_CHECK_FRAMES: tuple[str, ...] = ("lower_arm_link", "wrist_link", "gripper_link", "gripper_frame_link")
_TABLE_CLEARANCE_M: float = 0.01
_TABLE_SLACK_M: float = 0.003

# lerobot halves the STS3215 position gain (P_Coefficient 16), so under the arm's weight a joint stops 1-2 degrees
# short of its goal, about 15 mm at the tip. The settle step at the end of a move corrects that.
_MOVE_SETTLE_WAIT_S: float = 0.2
_MOVE_SETTLE_TOL_DEG: float = 0.3             # ~3 encoder ticks of 0.088 deg; ~2 mm at the tip
_MOVE_SETTLE_GAIN: float = 0.8
_MOVE_SETTLE_MAX_CORRECTIONS: int = 3
# Twice the sag seen on hardware; it caps the push on a blocked joint.
_MOVE_SETTLE_MAX_CORRECTION_DEG: float = 4.0




@dataclass(frozen=True)
class ArmModel:
    name: str
    label: str
    follower_type: str
    leader_type: str
    lerobot_follower: str
    lerobot_leader: str
    urdf: Path
    target_frame: str
    table_frames: tuple[str, ...]
    limits_rad: tuple[tuple[float, float], ...]
    rest_pose_deg: Mapping[str, float]
    rest_pose_range: Mapping[str, float]
    follower_calibration: Path | None
    leader_calibration: Path | None
    # Other models' packaged starter calibrations, (model, file): a cache file that is a copy of one is refused.
    other_models_calibrations: tuple[tuple[str, Path], ...] = ()

    @property
    def limits_deg(self) -> tuple[tuple[float, float], ...]:
        return tuple((math.degrees(lo), math.degrees(hi)) for lo, hi in self.limits_rad)


SO101 = ArmModel(
    name="SO-101",
    label="SO101",
    follower_type="hf_so101_follower",
    leader_type="hf_so101_leader",
    lerobot_follower="so101_follower",
    lerobot_leader="so101_leader",
    urdf=_URDF_PATH,
    target_frame=_URDF_TARGET_FRAME,
    table_frames=_TABLE_CHECK_FRAMES,
    limits_rad=JOINT_LIMITS_RAD,
    rest_pose_deg=REST_POSE_DEG,
    rest_pose_range=REST_POSE_RANGE,
    follower_calibration=_PACKAGED_DEFAULT_CALIBRATION,
    leader_calibration=Path(__file__).parent / "calibrations" / "leader_default.json",
)


_CALIBRATION_READ_MAX = 64 * 1024


def _read_json(path: Path) -> Any:
    try:
        with path.open("rb") as handle:
            data = handle.read(_CALIBRATION_READ_MAX + 1)
        return None if len(data) > _CALIBRATION_READ_MAX else json.loads(data)
    except (OSError, ValueError):
        return None


def other_models_calibration(target: Path, arm: ArmModel) -> tuple[str, Path] | None:
    """The other model's packaged starter calibration the file at ``target`` is a copy of, as (model, file), or None.

    The board answers an SO-100 as an SO-101, so an SO-100's calibration file can hold the SO-101's packaged copy.
    """
    if not arm.other_models_calibrations:
        return None
    mine = _read_json(target)
    if mine is None:
        return None
    for model, packaged in arm.other_models_calibrations:
        if _read_json(packaged) == mine:
            return model, packaged
    return None


def refuse_other_models_calibration(target: Path, arm: ArmModel, who: str, command: str) -> bool:
    copied = other_models_calibration(target, arm)
    if copied is None:
        return False
    logger.error(
        "%s: the calibration at %s is a copy of the %s's packaged starter calibration (%s), not one made on this "
        "arm, so it is not used. Calibrate this arm with `%s`, then connect again.",
        who, target, copied[0], copied[1].name, command,
    )
    return True


def _new_kinematics(arm: ArmModel = SO101) -> Any:
    from monorobot.hal.kinematics import RobotKinematicsWrapper

    return RobotKinematicsWrapper(
        urdf_path=arm.urdf,
        joint_names=list(ARM_MOTOR_NAMES),
        target_frame=arm.target_frame,
    )


def _lerobot_calibration_root() -> Path:
    """lerobot 0.7's calibration directory, without importing lerobot.

    ``$HF_LEROBOT_CALIBRATION``, else ``$HF_LEROBOT_HOME/calibration``, else ``$HF_HOME/lerobot/calibration``.
    """
    hf_home = os.path.expandvars(os.path.expanduser(os.getenv(
        "HF_HOME", os.path.join(os.getenv("XDG_CACHE_HOME", str(Path.home() / ".cache")), "huggingface"),
    )))
    lerobot_home = Path(os.getenv("HF_LEROBOT_HOME", Path(hf_home) / "lerobot")).expanduser()
    return Path(os.getenv("HF_LEROBOT_CALIBRATION", lerobot_home / "calibration")).expanduser()


class SO101CalibrationError(RuntimeError):
    """The arm needs a calibration that monorobot cannot apply without asking a person."""


class SO101PortBusy(RuntimeError):
    pass


def _port_busy_message(port: str, holders: Sequence[Holder] = ()) -> str:
    named = f": {holders_text(holders)}" if holders else ""
    return f"Another program is using {port}{named}. Quit it, then try again."


_BUSY_ERRNOS = frozenset({errno.EBUSY, errno.EAGAIN, errno.EWOULDBLOCK})
# lerobot 0.7's serial port (rustypot, on the Rust serialport crate) raises an OSError with no errno, only the
# message: TIOCEXCL's EBUSY when another program has the port open in exclusive mode, the flock's when another
# program holds the port's lock.
_BUSY_TEXTS = ("resource busy", "unable to acquire exclusive lock")


def _no_errno_text(exc: BaseException) -> str | None:
    """The lowercase message of an ``OSError`` that carries no errno, as rustypot raises; else None."""
    if isinstance(exc, OSError) and exc.errno is None:
        return str(exc).lower()
    return None


def _port_was_busy(exc: BaseException) -> bool:
    """lerobot wraps the open's failure in a ``ConnectionError``: an ``EBUSY``, or rustypot's message for it."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, SO101PortBusy):
            return True
        if isinstance(current, OSError) and current.errno in _BUSY_ERRNOS:
            return True
        text = _no_errno_text(current)
        if text is not None and any(mark in text for mark in _BUSY_TEXTS):
            return True
        current = current.__cause__ or current.__context__
    return False


# What lerobot raises when the motors don't answer on a port that opened (their power is off, a cable is out):
# the connect check's "Missing motor IDs", and lerobot 0.7's read with no reply, where rustypot passes on the
# serial port's "Operation timed out" ("motor 1: Operation timed out"). Matched in lower case. rustypot's own
# "Timeout error" is a write or flush that failed, a port that went away, so it is not one of these.
_SILENT_MARKS = ("missing motor ids", "operation timed out", "there is no status packet", "no status packet")


def motors_silent(exc: BaseException) -> bool:
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        text = str(current).lower()
        if any(mark in text for mark in _SILENT_MARKS):
            return True
        current = current.__cause__ or current.__context__
    return False


def _busy_text(failure: BaseException, port: str) -> str:
    seen: set[int] = set()
    current: BaseException | None = failure
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, SO101PortBusy):
            return str(current)
        current = current.__cause__ or current.__context__
    return _port_busy_message(port)


def _log_warning(message: str) -> None:
    logger.warning("%s", message)


def _refuse_a_held_port(port: str) -> None:
    """Raise ``SO101PortBusy`` when another program has ``port`` open. Call it before the bus opens.

    lerobot 0.7's bus (rustypot) sets ``TIOCEXCL`` at its open, and gives no file descriptor to clear it with. Left
    on a port another program already has open, it refuses that program's later opens until it quits, so a port
    held by another program is refused before the bus opens it. ``_lock_port`` looks again after the open.
    """
    holders = port_holders(port)
    if holders:
        raise SO101PortBusy(_port_busy_message(port, holders))


def _lock_port(bus: Any, port: str, label: str, warn: Callable[[str], None] = _log_warning) -> None:
    """Refuse ``port`` when another program has it open. Call it right after the bus opens.

    lerobot 0.7's bus (rustypot) opens the port with ``TIOCEXCL`` and an exclusive ``flock`` itself, so no later
    open can share it, and a second driver fails at the open with a busy error. ``TIOCEXCL`` does not close a port
    that was already open, so this still looks for other holders: raises ``SO101PortBusy`` when there is one.
    ``_refuse_a_held_port`` before the open catches most of them; this catches one that opened in between.
    ``bus``, ``label`` and ``warn`` are kept for the callers; the bus has no file descriptor to lock any more.
    """
    del bus, label, warn
    _refuse_a_held_port(port)


def _torque_on(bus: Any) -> dict[str, bool]:
    values = bus.sync_read("Torque_Enable", list(_MOTORS), normalize=False, num_retry=2)
    return {motor: int(values[motor]) != 0 for motor in _MOTORS}


def _hold_where_it_is(bus: Any, torque: Mapping[str, bool]) -> list[str]:
    limp = [motor for motor in _MOTORS if not torque[motor]]
    if limp:
        present = bus.sync_read("Present_Position", limp, normalize=False, num_retry=2)
        for motor in limp:
            bus.write("Goal_Position", motor, present[motor], normalize=False, num_retry=2)
        bus.enable_torque(limp)
    return limp


def _read_extra(bus: Any) -> dict[str, float]:
    volts = bus.sync_read("Present_Voltage", list(_MOTORS), normalize=False)
    temps = bus.sync_read("Present_Temperature", list(_MOTORS), normalize=False)
    return {
        "supply_v": round(statistics.median(int(volts[motor]) for motor in _MOTORS) / 10, 1),
        "max_temp_c": float(max(int(temps[motor]) for motor in _MOTORS)),
    }


class _TelemetryExtra:
    """Reads the telemetry ``extra`` about once a second, only when the bus is free: it never waits for the lock."""

    def __init__(self, label: str) -> None:
        self._label = label
        self._last_at: float | None = None

    def due(self, bus_lock: threading.RLock, device: Any) -> dict[str, float] | None:
        now = time.monotonic()
        if self._last_at is not None and now - self._last_at < EXTRA_INTERVAL_S:
            return None
        if device is None or not bus_lock.acquire(blocking=False):
            return None
        try:
            extra = _read_extra(device.bus)
        except Exception as exc:  # noqa: BLE001 - a frame without extra beats no frame
            logger.debug("%s telemetry extra skipped: %s", self._label, exc)
            extra = None
        finally:
            bus_lock.release()
        self._last_at = now
        return extra


def _write_file_calibration(
    device: Any, label: str, calibrate_command: str, warn: Callable[[str], None] = _log_warning,
) -> None:
    """Write the calibration file to the motors, as ENTER at lerobot's prompt does.

    lerobot's ``calibrate()`` waits on ``input()`` and would hang an isolated driver. As lerobot 0.7's own
    ``_keep_calibration_file``, torque goes off first, which also unlocks the servos' EEPROM for the write; this
    runs only on the way to ``configure()``, which turns torque off anyway.
    """
    if not device.calibration:
        raise SO101CalibrationError(
            f"{label} has no calibration file at {device.calibration_fpath}. Calibrate the arm once "
            f"with `{calibrate_command}`, or pass calibration_path=... or use_default_calibration=True."
        )
    warn(
        f"{label} motors' stored calibration differs from {device.calibration_fpath}; "
        "writing the file's calibration to the motors."
    )
    device.bus.disable_torque()
    device.bus.write_calibration(device.calibration)


def _close_bus_quietly(device: Any, label: str) -> None:
    """Close the port and cameras after a failed ``connect()``: lerobot's own ``disconnect()`` refuses to run then."""
    try:
        if device.bus.is_connected:
            device.bus.disconnect(disable_torque=False)
    except Exception:  # noqa: BLE001
        logger.debug("%s: closing the port after a failed connect raised", label, exc_info=True)
    for name, camera in getattr(device, "cameras", {}).items():
        try:
            if camera.is_connected:
                camera.disconnect()
        except Exception:  # noqa: BLE001
            logger.debug("%s: closing camera %r after a failed connect raised", label, name, exc_info=True)


def _on_exit(value: Any) -> str:
    if value not in ON_EXIT_CHOICES:
        raise ValueError(f"on_exit must be 'rest', 'hold' or 'release', got {value!r}")
    return value


def connect_mode_value(value: Any) -> str:
    if value not in CONNECT_MODES:
        raise ValueError(f"connect_mode must be 'configure' or 'attach', got {value!r}")
    return value


def rest_pose_value(value: Any, arm: ArmModel = SO101) -> np.ndarray | None:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != ARM_DOFS or not all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in value
    ):
        raise ValueError(f"rest_pose_deg must be {ARM_DOFS} numbers of degrees, got {value!r}")
    pose = np.array(value, dtype=float)
    lo, hi = np.array(arm.limits_deg).T
    if np.any(pose < lo - REST_POSE_TOLERANCE_DEG) or np.any(pose > hi + REST_POSE_TOLERANCE_DEG):
        raise ValueError(f"rest_pose_deg {list(value)} is outside the arm's joint ranges")
    return pose


def rest_target(current_deg: np.ndarray, rest_pose_deg: np.ndarray | None, arm: ArmModel = SO101) -> np.ndarray:
    """The rest pose to fold to, in degrees. A calibrated one records the arm on its stops, which no goal may reach."""
    if rest_pose_deg is not None:
        lo, hi = np.array(arm.limits_deg).T
        return np.clip(np.array(rest_pose_deg, dtype=float), lo + REST_POSE_MARGIN_DEG, hi - REST_POSE_MARGIN_DEG)
    target = np.array(current_deg, dtype=float)
    for name, value in arm.rest_pose_deg.items():
        target[ARM_MOTOR_NAMES.index(name)] = value
    return target


def _step_limit(value: Any, name: str) -> float:
    # lerobot 0.7.1's ensure_safe_goal_position raises TypeError on an int, which is how YAML reads `10`.
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not (
        math.isfinite(value) and value > 0
    ):
        raise ValueError(f"{name} must be a positive number, got {value!r}")
    return float(value)


def _max_relative_target(value: Any) -> float | dict[str, float] | None:
    if value is None:
        return None
    if isinstance(value, dict):
        motors = (*ARM_MOTOR_NAMES, GRIPPER_MOTOR_NAME)
        # Every command carries all six motors, and lerobot needs a limit for each one it gets.
        if set(value) != set(motors):
            raise ValueError(
                f"max_relative_target needs a value for each motor: {', '.join(motors)}"
            )
        return {name: _step_limit(v, f"max_relative_target[{name!r}]") for name, v in value.items()}
    return _step_limit(value, "max_relative_target")


class _LeadCaps(NamedTuple):
    arm_deg: np.ndarray
    gripper: float | None


def _lead_caps(
    max_relative_target: float | dict[str, float] | None,
    units_a_degree: np.ndarray | None = None,
    most: float = pacing.MAX_LEAD_DEG,
) -> _LeadCaps:
    if max_relative_target is None:
        return _LeadCaps(np.full(ARM_DOFS, float(most)), None)
    per_degree = np.ones(ARM_DOFS) if units_a_degree is None else np.asarray(units_a_degree, dtype=float)
    if isinstance(max_relative_target, dict):
        arm = np.array([max_relative_target[name] for name in ARM_MOTOR_NAMES])
        gripper = max_relative_target[GRIPPER_MOTOR_NAME]
    else:
        arm, gripper = np.full(ARM_DOFS, float(max_relative_target)), max_relative_target
    return _LeadCaps(np.minimum(arm / per_degree, float(most)), gripper)


class _CappedAction(NamedTuple):
    action: dict[str, float]
    cut_deg: float
    away: float
    most: float


def _cap_action(
    action: Mapping[str, float],
    present: Mapping[str, float],
    arm_caps: np.ndarray,
    gripper_cap: float | None,
    units_a_degree: np.ndarray,
) -> _CappedAction:
    asked = _arm_units(action)
    goal = asked / units_a_degree
    here = np.array([float(present[name]) for name in ARM_MOTOR_NAMES]) / units_a_degree
    capped, cut_by = pacing.cap_lead(goal, here, arm_caps)
    arm = np.where(np.abs(goal - here) > arm_caps, capped * units_a_degree, asked)
    safe = dict(action)
    for i, name in enumerate(ARM_MOTOR_NAMES):
        safe[f"{name}.pos"] = float(arm[i])
    grip = f"{GRIPPER_MOTOR_NAME}.pos"
    if gripper_cap is not None:
        capped, _ = pacing.cap_lead([float(action[grip])], [float(present[GRIPPER_MOTOR_NAME])], gripper_cap)
        safe[grip] = float(capped[0])
    away, most = _cut_joint(goal, here, arm_caps)
    return _CappedAction(safe, cut_by, away, most)


class _NewHolds(NamedTuple):
    holds: list[tuple[str, float, float]]
    said: np.ndarray


def _new_holds(
    decided: Any, asked_deg: np.ndarray, here_deg: np.ndarray, said: np.ndarray | None,
) -> _NewHolds:
    cut = decided.held & (np.abs(np.asarray(asked_deg, dtype=float) - np.asarray(here_deg, dtype=float)) > decided.caps)
    before = np.zeros_like(cut) if said is None else said
    holds = [
        (ARM_MOTOR_NAMES[i], float(decided.caps[i]), float(decided.progress[i])) for i in np.flatnonzero(cut & ~before)
    ]
    return _NewHolds(holds, decided.held & (before | cut))


def _cut_joint(goal_deg: np.ndarray, here_deg: np.ndarray, caps_deg: np.ndarray) -> tuple[float, float]:
    lead = np.abs(np.asarray(goal_deg, dtype=float) - np.asarray(here_deg, dtype=float))
    caps = np.broadcast_to(np.asarray(caps_deg, dtype=float), lead.shape)
    joint = int(np.argmax(lead - caps)) if np.any(lead > caps) else int(np.argmax(lead))
    return float(lead[joint]), float(caps[joint])


# Encoder steps in one turn of an STS3215, as lerobot's degrees count them: a degree is 4095 / 360 steps.
_STEPS_A_TURN = 4095


def _range_units_a_degree(device: Any, warn: Callable[[str], None] = _log_warning, name: str = "SO-101") -> np.ndarray:
    """With ``use_degrees=False``: lerobot's -100..100 units in one degree, for each arm joint.

    lerobot spreads -100..100 over a joint's calibrated range. An unreadable range is taken as a full turn, so a bound
    in degrees is never looser than it says.
    """
    calibration = getattr(getattr(device, "bus", None), "calibration", None)
    if not isinstance(calibration, Mapping) or not calibration:
        calibration = getattr(device, "calibration", None)
    units: list[float] = []
    unread: list[str] = []
    for motor in ARM_MOTOR_NAMES:
        try:
            entry = calibration[motor]  # type: ignore[index]
            low, high = entry.range_min, entry.range_max
        except Exception:  # noqa: BLE001 - no calibration, or not lerobot's: a full turn
            low = high = None
        numeric = all(isinstance(v, numbers.Real) and not isinstance(v, bool) for v in (low, high))
        steps = float(high - low) if numeric else 0.0
        if not 0.0 < steps <= _STEPS_A_TURN:
            unread.append(motor)
            steps = float(_STEPS_A_TURN)
        units.append(200.0 * _STEPS_A_TURN / (360.0 * steps))
    if unread:
        warn(
            f"{name}: could not read the calibrated range of {', '.join(unread)}, so each is taken as a full "
            "turn: with use_degrees=False the cut to 10 degrees (90 in teleop) from the arm may be tighter there "
            "than it needs."
        )
    return np.array(units)


def require_finite(values: Any, what: str) -> None:
    """Raise ``ValueError`` unless every value is finite: ``pacing.cap_lead`` lets a NaN or infinite goal out uncut."""
    array = np.atleast_1d(np.asarray(values, dtype=float))
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{what} {array.tolist()} holds a value that is not a finite number; nothing was sent")


def check_pose_args(position: Any, orientation: Any, speed: Any) -> None:
    require_finite(position, "move_to_pose: position")
    if orientation is not None:
        require_finite(orientation, "move_to_pose: orientation")
    require_finite(speed, "move_to_pose: speed")


def _plan_move(
    kin: Any,
    kin_lock: threading.Lock,
    q_start: np.ndarray,
    position: tuple[float, float, float],
    orientation: tuple[float, float, float, float] | None,
    speed: float,
    label: str,
) -> tuple[list[np.ndarray], float] | None:
    """Plan a straight-line move, IK solved for every waypoint before anything is sent.

    Returns the joint solutions and the time between waypoints, or None when IK misses a waypoint.
    """
    from monorobot.hal.kinematics import pose_from_xyz_quat

    check_pose_args(position, orientation, speed)
    with kin_lock:
        T_current = kin.fk(q_start)
    T_target = pose_from_xyz_quat(position, orientation)
    orientation_weight = 0.0 if orientation is None else 0.05

    distance_m = float(np.linalg.norm(T_target[:3, 3] - T_current[:3, 3]))
    num_waypoints = max(2, int(np.ceil(distance_m / _MOVE_CARTESIAN_STEP_M)) + 1)
    path = kin.plan_cartesian_path(T_current, T_target, num_waypoints=num_waypoints)

    duration_s = max(_MOVE_MIN_DURATION_S, distance_m / max(speed, 1e-3))
    waypoint_period_s = max(1.0 / _MOVE_STREAM_RATE_HZ, duration_s / num_waypoints)

    planning_started = time.monotonic()
    q = np.asarray(q_start, dtype=float)
    plan: list[np.ndarray] = []
    for i, T_wp in enumerate(path):
        with kin_lock:
            q, iters_used, pos_err = kin.ik_converge(
                T_wp,
                q,
                orientation_weight=orientation_weight,
                max_iters=_MOVE_IK_MAX_ITERS_PER_STEP,
                pos_tol_m=_MOVE_IK_POS_TOL_M,
            )
        if not (math.isfinite(pos_err) and np.all(np.isfinite(q))):
            logger.error(
                "%s move_to_pose: IK gave no finite answer for waypoint %d/%d. The arm was not moved.",
                label, i + 1, num_waypoints,
            )
            return None
        if pos_err > _MOVE_IK_REACH_TOL_M:
            logger.error(
                "%s move_to_pose: IK misses waypoint %d/%d by %.1fmm after %d iterations, so the "
                "target is probably out of reach. The arm was not moved.",
                label, i + 1, num_waypoints, pos_err * 1000, iters_used,
            )
            return None
        plan.append(np.array(q, dtype=float))

    logger.info(
        "%s move_to_pose: %.1fmm in %d waypoints @ %.1fHz, target duration=%.2fs, planned in %.1fms",
        label,
        distance_m * 1000,
        num_waypoints,
        1.0 / waypoint_period_s,
        duration_s,
        (time.monotonic() - planning_started) * 1000,
    )
    return plan, waypoint_period_s


def _joint_path(start: np.ndarray, target: np.ndarray, max_step: float) -> list[np.ndarray]:
    start = np.asarray(start, dtype=float)
    target = np.asarray(target, dtype=float)
    steps = max(1, math.ceil(float(np.max(np.abs(target - start))) / max_step))
    return [start + (target - start) * (i / steps) for i in range(1, steps + 1)]


def _stream_plan(
    plan: list[np.ndarray],
    waypoint_period_s: float,
    send: Callable[[np.ndarray], bool],
    read_joints: Callable[[], list[float]],
    stopped: Callable[[], bool],
    label: str,
    move: str = "move_to_pose",
    cut: Callable[[], float] | None = None,
) -> bool:
    if not _stream_waypoints(plan, waypoint_period_s, send, label, move, cut):
        return False
    return _settle_at(plan[-1], send, read_joints, stopped, label, move)


def _stream_waypoints(
    plan: list[np.ndarray],
    waypoint_period_s: float,
    send: Callable[[np.ndarray], bool],
    label: str,
    move: str,
    cut: Callable[[], float] | None = None,
) -> bool:
    for i, q in enumerate(plan):
        t0 = time.monotonic()
        if not send(q):
            logger.warning(
                "%s %s: emergency stop after %d/%d waypoints; move abandoned.",
                label, move, i, len(plan),
            )
            return False
        elapsed = time.monotonic() - t0
        if elapsed < waypoint_period_s:
            time.sleep(waypoint_period_s - elapsed)
    return cut is None or _catch_up(plan[-1], waypoint_period_s, send, cut, label, move)


def _catch_up(
    goal: np.ndarray,
    period_s: float,
    send: Callable[[np.ndarray], bool],
    cut: Callable[[], float],
    label: str,
    move: str,
) -> bool:
    deadline = time.monotonic() + pacing.CATCH_UP_S
    while (short := cut()) > 0.0:
        if time.monotonic() >= deadline:
            logger.warning(
                "%s %s: after %g s the arm still trails its target by %.0f degrees more than a goal may "
                "lead it; is it blocked? Move abandoned.", label, move, pacing.CATCH_UP_S, short,
            )
            return False
        time.sleep(period_s)
        if not send(goal):
            logger.warning("%s %s: emergency stop while the arm caught up; move abandoned.", label, move)
            return False
    return True


class _GoalCuts:
    def __init__(self, label: str, unit: str = "degrees", every_s: float = 5.0) -> None:
        self.label = label
        self.unit = unit
        self.every_s = every_s
        self.count = 0
        self._said_at: float | None = None
        self._unsaid = 0
        self._farthest = 0.0

    def note(self, away: float, most: float) -> str | None:
        self.count += 1
        now = time.monotonic()
        if self._said_at is None:
            self._said_at = now
            return (
                f"{self.label}: a goal {away:.0f} {self.unit} from where the arm is was cut to {most:g} {self.unit} "
                f"from it; the arm lags its goals (blocked, overloaded, or sent a far goal) and catches up "
                f"{most:g} {self.unit} a goal"
            )
        self._unsaid += 1
        self._farthest = max(self._farthest, away)
        if now - self._said_at < self.every_s:
            return None
        line = (
            f"{self.label}: {self._unsaid} more goal(s) cut to {most:g} {self.unit} from where the arm is in "
            f"{now - self._said_at:.0f} s (the farthest {self._farthest:.0f} {self.unit} away)"
        )
        self._said_at, self._unsaid, self._farthest = now, 0, 0.0
        return line


class _HoldLines:
    def __init__(self, label: str, every_s: float = 5.0) -> None:
        self.label = label
        self.every_s = every_s
        self.count = 0
        self._said_at: float | None = None
        self._unsaid: dict[str, list[float]] = {}

    def note(self, holds: list[tuple[str, float, float]]) -> list[str]:
        lines: list[str] = []
        now = time.monotonic()
        for joint, cap, progress in holds:
            self.count += 1
            if self._said_at is None:
                self._said_at = now
                lines.append(
                    f"{self.label}: {joint} is held to {cap:g} degrees from the arm in teleop: it moved {progress:.2f} "
                    f"degrees toward its goal since the last call, under {pacing.STALL_PROGRESS_DEG:g} twice in a row "
                    f"({_why_held(progress)}); it widens again once its goal is within {pacing.MAX_LEAD_DEG:g} "
                    f"degrees of the goal sent"
                )
            else:
                self._unsaid.setdefault(joint, []).append(progress)
        if self._unsaid and self._said_at is not None and now - self._said_at >= self.every_s:
            each = ", ".join(
                f"{joint} {len(moved)} (moved {min(moved):.2f} to {max(moved):.2f})"
                for joint, moved in self._unsaid.items()
            )
            count = sum(len(moved) for moved in self._unsaid.values())
            lines.append(f"{self.label}: {count} more teleop hold(s) in {now - self._said_at:.0f} s: {each}")
            self._said_at, self._unsaid = now, {}
        return lines


def _why_held(progress: float) -> str:
    if progress < 0.0:
        return "moved away from its goal: coasting through a turn, or pushed back"
    return "blocked, or too weak at that error for its load"


def _settle_at(
    q_goal: np.ndarray,
    send: Callable[[np.ndarray], bool],
    read_joints: Callable[[], list[float]],
    stopped: Callable[[], bool],
    label: str,
    move: str = "move_to_pose",
) -> bool:
    """Correct the servos' gravity sag at the end of a move, so the joints read ``q_goal``. False only on a stop."""
    tol = math.radians(_MOVE_SETTLE_TOL_DEG)
    cap = math.radians(_MOVE_SETTLE_MAX_CORRECTION_DEG)
    correction = np.zeros_like(q_goal)
    corrections = 0
    started = time.monotonic()
    while True:
        time.sleep(_MOVE_SETTLE_WAIT_S)
        error = q_goal - np.asarray(read_joints(), dtype=float)
        if stopped():
            logger.warning("%s %s: emergency stop while settling; move abandoned.", label, move)
            return False
        worst = float(np.max(np.abs(error)))
        if worst <= tol or corrections == _MOVE_SETTLE_MAX_CORRECTIONS:
            break
        step = _MOVE_SETTLE_GAIN * np.where(np.abs(error) > tol, error, 0.0)
        correction = np.clip(correction + step, -cap, cap)
        if not send(q_goal + correction):
            logger.warning("%s %s: emergency stop while settling; move abandoned.", label, move)
            return False
        corrections += 1

    logger.info(
        "%s %s: settled %.2f deg from the plan (worst joint) after %d correction(s) in %.2fs",
        label, move, math.degrees(worst), corrections, time.monotonic() - started,
    )
    return True


def _arm_units(values: Mapping[str, Any]) -> np.ndarray:
    return np.array([float(values[f"{name}.pos"]) for name in ARM_MOTOR_NAMES])


def _rest_pose(
    joints: np.ndarray, use_degrees: bool, rest_pose_deg: np.ndarray | None = None, arm: ArmModel = SO101,
) -> np.ndarray:
    if use_degrees:
        return np.radians(rest_target(np.degrees(np.asarray(joints, dtype=float)), rest_pose_deg, arm))
    target = np.array(joints, dtype=float)
    for name, value in arm.rest_pose_range.items():
        target[ARM_MOTOR_NAMES.index(name)] = value
    return target


def at_rest(target_deg: Any, measured_deg: Any, label: str) -> bool:
    gap = np.abs(np.asarray(measured_deg, dtype=float) - np.asarray(target_deg, dtype=float))
    if np.all(gap <= REST_REACHED_TOL_DEG):
        return True
    worst = int(np.argmax(np.where(np.isnan(gap), np.inf, gap)))
    logger.warning(
        "%s move to rest: the arm ended %.1f degrees from its rest pose (%s), more than the %g degrees "
        "every joint must be within for torque to go off.",
        label, gap[worst], ARM_MOTOR_NAMES[worst], REST_REACHED_TOL_DEG,
    )
    return False


class _RestPathBlocked(RuntimeError):
    """The straight path to the rest pose would take part of the arm into the table."""


def _check_rest_path(
    plan: list[np.ndarray],
    start: np.ndarray,
    get_kinematics: Callable[[], Any],
    kin_lock: threading.Lock,
    label: str,
    frames: tuple[str, ...] = _TABLE_CHECK_FRAMES,
) -> None:
    """Raise ``_RestPathBlocked`` if a waypoint takes the arm into the table.

    Each frame keeps ``_TABLE_CLEARANCE_M`` above the table or, if it starts lower, goes no lower.
    """
    from monorobot.hal.kinematics import KinematicsExtraNotInstalled

    try:
        kin = get_kinematics()
    except KinematicsExtraNotInstalled:
        logger.info("%s: without the kinematics extra, the path to rest is not checked against the table.", label)
        return
    with kin_lock:
        floor = np.minimum(kin.frame_heights(start, frames), _TABLE_CLEARANCE_M) - _TABLE_SLACK_M
        for q in plan:
            heights = kin.frame_heights(q, frames)
            if (heights < floor).any():
                worst = int(np.argmin(heights - floor))
                raise _RestPathBlocked(
                    f"{label}: the path to the rest pose would take {frames[worst]} "
                    f"{heights[worst] * 100:.1f} cm from the table's surface"
                )


def _stream_to_rest(
    start: np.ndarray,
    use_degrees: bool,
    send: Callable[[np.ndarray], bool],
    read_joints: Callable[[], list[float]],
    stopped: Callable[[], bool],
    label: str,
    get_kinematics: Callable[[], Any],
    kin_lock: threading.Lock,
    rest_pose_deg: np.ndarray | None = None,
    cut: Callable[[], float] | None = None,
    units_a_degree: np.ndarray | None = None,
    arm: ArmModel = SO101,
) -> bool:
    step = REST_SPEED_DEG_S / _MOVE_STREAM_RATE_HZ
    target = _rest_pose(start, use_degrees, rest_pose_deg, arm)
    plan = _joint_path(start, target, math.radians(step) if use_degrees else step)
    if use_degrees:
        _check_rest_path(plan, start, get_kinematics, kin_lock, label, arm.table_frames)
    else:
        logger.info("%s: with use_degrees=False, the path to rest is not checked against the table.", label)
    if not _stream_plan(
        plan, 1.0 / _MOVE_STREAM_RATE_HZ, send, read_joints, stopped, label, move="move to rest", cut=cut,
    ):
        return False
    measured = np.asarray(read_joints(), dtype=float)
    if stopped():
        return False
    if use_degrees:
        return at_rest(np.degrees(target), np.degrees(measured), label)
    per_degree = np.ones(ARM_DOFS) if units_a_degree is None else np.asarray(units_a_degree, dtype=float)
    return at_rest(target / per_degree, measured / per_degree, label)


class SO101FollowerAdapter(ArmRobot, HoldsAtStop):
    """SO-ARM101 follower arm through lerobot.

    ``robot_id`` names lerobot's calibration file, ``robots/so_follower/<id>.json``; a missing one is copied from
    ``calibration_path``, else with ``use_default_calibration`` from the approximate packaged default. ``connect()``
    never prompts. ``use_degrees=False`` passes lerobot's -100..100 range through instead of radians.
    ``max_relative_target`` (lerobot units, one number or one per motor) can tighten the built-in caps on the arm
    joints, never loosen them; the gripper has no other cap, since a grip holds by commanding past the object.

    ``on_exit="rest"`` folds slowly to the rest pose (``rest_pose_deg``, degrees) and turns torque off, but holds
    after a stop or short of rest; ``"hold"`` keeps torque on; ``"release"`` turns torque off where the arm is, so it
    falls. ``exit_effect`` says which happened, or ``"unreachable"`` (motors stopped answering), or None (the
    torque-off write failed). ``connect_mode="attach"``, or an arm found holding, is taken over with torque left on.
    """

    ARM: ClassVar[ArmModel] = SO101
    _calibration_refused: bool = False

    # SafetyMonitor checks move_joints against these limits, in radians. send_teleop_action is not checked.
    CAPABILITIES: dict[str, Any] = {
        "dof": ARM_DOFS,
        "joint_limits_lo": [lo for lo, _ in JOINT_LIMITS_RAD],
        "joint_limits_hi": [hi for _, hi in JOINT_LIMITS_RAD],
    }

    # Covers on_exit="rest" from any pose (about 7.4 s), pacing.CATCH_UP_S and loading the kinematics (about 1.5 s).
    DISCONNECT_TIMEOUT_S: float = 12.0
    # A first run imports torch through lerobot, and teleop starts two drivers at once.
    READY_TIMEOUT_S: float = 30.0
    # The slowest paced move, a full turn of wrist_roll at pacing.MIN_SPEED, takes about 45 s.
    RPC_TIMEOUT_S: float = 60.0
    # Declared on this class itself: build_proxy_class reads only the class's own __dict__.
    HOLDS_WHEN_LATCHED: ClassVar[bool] = True

    def __init__(
        self,
        port: str,
        robot_id: str = "hf_so101_follower",
        *,
        calibrate_on_connect: bool = True,
        require_calibration: bool = True,
        calibration_path: str | Path | None = None,
        use_default_calibration: bool = False,
        use_degrees: bool = True,
        max_relative_target: float | dict[str, float] | None = None,
        cameras: dict[str, Any] | None = None,
        on_exit: OnExit = "rest",
        connect_mode: ConnectMode = "configure",
        rest_pose_deg: list[float] | None = None,
    ) -> None:
        super().__init__()
        self._on_exit = _on_exit(on_exit)
        self._connect_mode = connect_mode_value(connect_mode)
        self._rest_pose_deg = rest_pose_value(rest_pose_deg, self.ARM)
        if self._rest_pose_deg is not None and not use_degrees:
            logger.warning("%s: rest_pose_deg needs use_degrees=True; folding to the default rest pose.", self.ARM.name)
            self._rest_pose_deg = None
        if not use_degrees:
            # move_joints then takes lerobot's -100..100 units, which radian limits don't describe.
            self.CAPABILITIES = {"dof": ARM_DOFS}
        self._port = required_port(port, self.ARM.follower_type)
        self._robot_id = robot_id
        self._calibrate_on_connect = calibrate_on_connect
        self._require_calibration = require_calibration
        self._calibration_path = Path(calibration_path) if calibration_path else None
        self._use_default_calibration = use_default_calibration
        self._use_degrees = use_degrees
        self._max_relative_target = _max_relative_target(max_relative_target)
        self._units_a_degree = np.ones(ARM_DOFS)
        self._set_caps()
        self._cuts = _GoalCuts(self.ARM.name)
        self._teleop_cuts = _GoalCuts(self.ARM.name)
        self._teleop: pacing.TeleopStream | None = None
        self._holds_said: np.ndarray | None = None
        self._holds = _HoldLines(self.ARM.name)
        self._last_cut_deg = 0.0
        self._camera_configs = cameras or {}

        self._follower = None  # type: ignore[assignment]
        self._last_commanded_gripper: float = GRIPPER_OPEN_LEROBOT
        self._last_goal: np.ndarray | None = None

        # Held per bus transaction, never a whole move, so a stop gets through. Nothing is logged at INFO or above
        # while it is held: a blocked log write must never keep a stop off the bus.
        self._bus_lock = threading.RLock()

        # emergency_stop() calls so far: a command that sees it change sends nothing more.
        self._stop_count = 0
        self._stops_at_last_send = 0
        self._latched = False
        # The stop count when a stop last had the open bus. A stop counted since is owed its freeze, which the
        # disconnect writes before the bus closes.
        self._stop_had_bus_at = 0

        self._kinematics: Any | None = None
        # placo keeps one joint state for FK and IK, so telemetry FK and move IK take turns.
        self._kin_lock = threading.Lock()

        self._telemetry_extra = _TelemetryExtra(self.ARM.label)
        self.exit_effect: str | None = None
        self._freeze_failure: str | None = None
        self.motors_unreachable = False

    def _do_connect(self) -> bool:
        self._teleop = None
        self._last_goal = None
        self._freeze_failure = None
        self.motors_unreachable = False
        # A stop that came while there was no bus is owed nothing on this one.
        self._stop_had_bus_at = self._stop_count
        try:
            from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig
        except ImportError:
            logger.error(
                "lerobot is not installed. " + install_hint("hf_so101")
            )
            return False

        if not self._resolve_calibration():
            if self._calibration_refused:
                return False
            if self._require_calibration:
                if self.ARM.follower_calibration is None:
                    logger.error(
                        "%s calibration file not found at %s. Fix one of the following:\n"
                        "  (a) Run `%s` for per-arm accuracy.\n"
                        "  (b) Pass calibration_path=... pointing at an existing lerobot-format JSON.\n"
                        "There is no packaged starter calibration for the %s.",
                        self.ARM.name, self._cache_calibration_path(), self._calibrate_command(), self.ARM.name,
                    )
                    return False
                logger.error(
                    "%s calibration file not found at %s and no fallback "
                    "was configured. Fix one of the following:\n"
                    "  (a) Run `%s` for per-arm accuracy.\n"
                    "  (b) Pass calibration_path=... pointing at an existing "
                    "lerobot-format JSON.\n"
                    "  (c) Pass use_default_calibration=True to seed from the "
                    "packaged starter (approximate, may drift a few degrees).",
                    self.ARM.name,
                    self._cache_calibration_path(),
                    self._calibrate_command(),
                )
                return False

        config = SOFollowerRobotConfig(
            port=self._port,
            id=self._robot_id,
            calibration_dir=self._cache_calibration_path().parent,
            use_degrees=self._use_degrees,
            # Applied here instead, with pacing's caps (_send): lerobot's check logs under the bus lock.
            max_relative_target=None,
            cameras=self._camera_configs,
        )
        follower = SOFollower(config)
        # Nothing here calls lerobot's calibrate(), which prompts on stdin; this keeps it from ever doing so.
        follower.calibrate = self._calibrate_without_prompt
        self._follower = follower

        notes: list[str] = []
        failure: Exception | None = None
        gripper: float | None = None
        how = ""
        with self._bus_lock:
            try:
                how = self._open(follower, notes)
            except Exception as exc:  # noqa: BLE001 - reported below as a connection failure
                failure = exc
                _close_bus_quietly(follower, self.ARM.name)
                self._follower = None
            else:
                # lerobot's send_action commands an omitted motor to 0, so arm-only moves resend the gripper's goal.
                if not self._use_degrees:
                    self._units_a_degree = _range_units_a_degree(follower, warn=notes.append, name=self.ARM.name)
                    self._set_caps(self._units_a_degree)
                try:
                    obs = follower.get_observation()
                    gripper = float(obs[f"{GRIPPER_MOTOR_NAME}.pos"])
                    self._last_goal = _arm_units(obs)
                except Exception:  # noqa: BLE001
                    notes.append("Could not read initial gripper position: using open as default")
        self._last_commanded_gripper = GRIPPER_OPEN_LEROBOT if gripper is None else gripper

        for note in notes:
            logger.warning("%s", note)
        if failure is not None:
            if isinstance(failure, SO101CalibrationError):
                logger.error("%s", failure)
            elif _port_was_busy(failure):
                logger.error("%s", _busy_text(failure, self._port))
            else:
                self.motors_unreachable = motors_silent(failure)
                logger.error("%s connect failed: %s", self.ARM.name, failure, exc_info=failure)
            return False
        if how == "holding":
            logger.info("%s: found the arm holding; taking over without letting go", self.ARM.name)
        logger.info("%s connected on %s (id=%s, %s)", self.ARM.name, self._port, self._robot_id, how)
        return True

    def _open(self, follower: Any, notes: list[str]) -> str:
        """lerobot 0.7.1's ``SOFollower.connect()`` steps, with a torque read before ``configure()``.

        ``configure()`` turns torque off while it writes, which drops a holding arm, so one found with torque on is
        taken over instead. Returns ``"configure"``, ``"attach"`` or ``"holding"``.
        """
        bus = follower.bus
        _refuse_a_held_port(self._port)
        bus.connect()
        _lock_port(bus, self._port, self.ARM.name, warn=notes.append)
        torque = _torque_on(bus)
        if self._connect_mode == "attach" or any(torque[name] for name in ARM_MOTOR_NAMES):
            for camera in follower.cameras.values():
                camera.connect()
            _hold_where_it_is(bus, torque)
            return "attach" if self._connect_mode == "attach" else "holding"
        if self._calibrate_on_connect and not follower.is_calibrated:
            _write_file_calibration(follower, self.ARM.name, self._calibrate_command(), warn=notes.append)
        for camera in follower.cameras.values():
            camera.connect()
        follower.configure()
        return "configure"

    def _do_disconnect(self) -> None:
        # Outside the bus lock: the move to rest takes it per waypoint, so telemetry and a stop get through.
        finished = self.is_connected()
        keep_torque = self._finish_for_exit() if finished else False
        failure: Exception | None = None
        owed_failure: Exception | None = None
        owed = False
        with self._bus_lock:
            if self._follower is None:
                return
            if finished:
                # Checked again under the bus lock a stop's freeze takes: a stop after the fold's last check holds.
                keep_torque = keep_torque or self._stopped_since_last_command()
            if finished and keep_torque and self._stop_count != self._stop_had_bus_at and self._follower.is_connected:
                # A stop waiting for this lock would find the bus closed, so its freeze is written here.
                owed = True
                owed_failure = self._freeze_locked()
            unreachable = finished and keep_torque and self._freeze_failure is not None and not self._motors_answer()
            closed = False
            try:
                if self._follower.is_connected:
                    # lerobot 0.7.1 turns torque off on disconnect unless its config says otherwise.
                    self._follower.config.disable_torque_on_disconnect = not keep_torque
                    self._follower.disconnect()
                    closed = True
            except Exception as exc:  # noqa: BLE001
                failure = exc
            finally:
                self._follower = None
                self._last_goal = None
                self._teleop = None
            if finished:
                # "rest" and "release" say torque is off, so they are set only once lerobot's disconnect wrote it.
                if keep_torque:
                    self.exit_effect = "unreachable" if unreachable else "hold"
                elif closed:
                    self.exit_effect = "release" if self._on_exit == "release" else "rest"
        if owed and owed_failure is None:
            logger.warning("%s emergency stop: frozen at current pose as the bus closed", self.ARM.name)
        elif owed:
            logger.error("%s emergency_stop failed: %s", self.ARM.name, owed_failure, exc_info=owed_failure)
        if unreachable:
            logger.warning(
                "%s: its motors don't answer (%s), so whether the arm still holds can't be told. Support the "
                "arm, then check its power supply and its cable.", self.ARM.name, self._freeze_failure,
            )
        if failure is not None:
            logger.warning("%s disconnect raised: %s", self.ARM.name, failure)

    def _motors_answer(self) -> bool:
        try:
            _torque_on(self._follower.bus)
        except Exception as exc:  # noqa: BLE001 - no answer, whatever the bus raised
            logger.debug("%s: the motors don't answer at the end: %s", self.ARM.name, exc)
            return False
        return True

    def _stopped_since_last_command(self) -> bool:
        return self._latched or (self._on_exit == "rest" and self._stop_count != self._stops_at_last_send)

    def _finish_for_exit(self) -> bool:
        """Do what ``on_exit`` asks before the port closes; True to keep torque on through the disconnect."""
        if self._latched:
            logger.warning("%s: stopped by the user, so the arm holds where it stopped, with torque on.", self.ARM.name)
            return True
        if self._on_exit == "release":
            return False
        if self._on_exit == "hold":
            logger.info("%s holds its pose with torque on (on_exit='hold').", self.ARM.name)
            return True
        # One read for both the check and the fold's snapshot: two reads would leave a gap a stop could fall into.
        stops = self._stop_count
        if stops != self._stops_at_last_send:
            logger.warning(
                "%s: the last command was an emergency stop, so the arm holds where it stopped, "
                "with torque on, instead of moving to rest.", self.ARM.name,
            )
            return True
        try:
            if self._move_to_rest(stops):
                logger.info("%s at rest; turning torque off.", self.ARM.name)
                return False
            if self._latched or self._stop_count != stops:
                logger.warning(
                    "%s: emergency stop during the move to rest; holding there with torque on.", self.ARM.name,
                )
            else:
                logger.warning(
                    "%s: the arm could not follow the move to rest (blocked, or too slow) and is not at "
                    "rest, so it holds where it is, with torque on, instead of letting go short of rest.",
                    self.ARM.name,
                )
        except _RestPathBlocked as exc:
            logger.warning("%s, so the arm holds where it is, with torque on.", exc)
        except Exception as exc:  # noqa: BLE001
            self._freeze_failure = str(exc) or type(exc).__name__
            logger.exception("%s: the move to rest failed; holding with torque on.", self.ARM.name)
        return True

    def _move_to_rest(self, stop_count: int) -> bool:
        """Fold the arm slowly to the rest pose; True only with every joint measured at rest.

        Short of rest, the goal is set where the arm is, so it holds without pushing on.
        """
        gripper_frac = self._last_commanded_gripper / GRIPPER_OPEN_LEROBOT
        folded = _stream_to_rest(
            np.array(self.get_joint_positions(), dtype=float),
            self._use_degrees,
            send=lambda q: self._send_move_goal(q, gripper_frac, stop_count),
            read_joints=self.get_joint_positions,
            stopped=lambda: self._stop_count != stop_count,
            label=self.ARM.label,
            get_kinematics=self._get_kinematics,
            kin_lock=self._kin_lock,
            rest_pose_deg=self._rest_pose_deg,
            cut=lambda: self._last_cut_deg,
            units_a_degree=self._units_a_degree,
            arm=self.ARM,
        )
        if not folded and not (self._latched or self._stop_count != stop_count):
            self._hold_here(stop_count)
        return folded

    def _hold_here(self, stop_count: int) -> None:
        try:
            with self._bus_lock:
                obs = self._observe()
                action = {key: float(value) for key, value in obs.items() if key.endswith(".pos")}
                present = {name: action[f"{name}.pos"] for name in _MOTORS}
                self._send_locked(action, stop_count, present)
        except Exception as exc:  # noqa: BLE001 - it holds its last goal instead
            logger.warning(
                "%s: could not set the arm's goal where it is (%s); it holds its last goal.", self.ARM.name, exc,
            )

    def is_connected(self) -> bool:
        follower = self._follower
        return follower is not None and bool(follower.is_connected)

    @property
    def cut_goals(self) -> int:
        return self._cuts.count + self._teleop_cuts.count

    def _stop_and_latch(self) -> None:
        """Latch, then stop the arm: no goal is sent after, even by a running command, and ``disconnect()`` holds."""
        self._latched = True
        self.emergency_stop()

    def emergency_stop(self) -> None:
        """Freeze the arm at its current position, with torque left on. A running call sends nothing more.

        Feetech servos hold their last goal, so resending the measured position as the goal cancels any motion.
        """
        self._stop_count += 1  # before waiting for the bus, so a running move sees it at once
        with self._bus_lock:
            self._teleop = None
            if not self.is_connected():
                return
            failure = self._freeze_locked()
        if failure is None:
            logger.warning("%s emergency stop: frozen at current pose", self.ARM.name)
        else:
            logger.error("%s emergency_stop failed: %s", self.ARM.name, failure, exc_info=failure)

    def _freeze_locked(self) -> Exception | None:
        """Under the bus lock, set every motor's goal where it reads; covers every stop counted when it begins."""
        counted = self._stop_count
        failure: Exception | None = None
        try:
            obs = self._follower.get_observation()
            action = {k: v for k, v in obs.items() if k.endswith(".pos")}
            self._follower.send_action(action)
            self._last_commanded_gripper = float(obs.get(f"{GRIPPER_MOTOR_NAME}.pos", self._last_commanded_gripper))
            self._last_goal = _arm_units(obs)
            self._last_cut_deg = 0.0
        except Exception as exc:  # noqa: BLE001
            failure = exc
        self._freeze_failure = None if failure is None else (str(failure) or type(failure).__name__)
        self._stop_had_bus_at = counted
        return failure

    def get_joint_positions(self) -> list[float]:
        """The 5 arm joint positions in radians, gripper excluded."""
        obs = self._observe()
        return [self._from_lerobot(float(obs[f"{name}.pos"])) for name in ARM_MOTOR_NAMES]

    def get_telemetry(self) -> TelemetryFrame:
        """About once a second the frame carries ``extra`` (``supply_v``, ``max_temp_c``)."""
        obs = self._observe()
        extra = self._telemetry_extra.due(self._bus_lock, self._follower)
        joint_positions = [self._from_lerobot(float(obs[f"{n}.pos"])) for n in ARM_MOTOR_NAMES]
        gripper_open_frac = float(obs[f"{GRIPPER_MOTOR_NAME}.pos"]) / GRIPPER_OPEN_LEROBOT

        # TelemetryFrame.gripper is 0.0 = open, 1.0 = closed: the inverse of lerobot's scale.
        gripper_normalised = 1.0 - gripper_open_frac

        try:
            from monorobot.hal.kinematics import xyz_quat_from_pose
            T = self._fk(joint_positions)
            pos, quat = xyz_quat_from_pose(T)
            pose_field = [*pos.tolist(), *quat.tolist()]
        except Exception as exc:  # noqa: BLE001
            logger.debug("%s telemetry FK unavailable, using identity: %s", self.ARM.label, exc)
            pose_field = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]

        return TelemetryFrame(
            ts=time.time(),
            robot=self.ARM.follower_type,
            joints=joint_positions,
            pose=pose_field,
            gripper=gripper_normalised,
            is_moving=False,  # lerobot doesn't expose motion status
            extra=extra,
        )

    def move_to_pose(
        self,
        position: tuple[float, float, float],
        orientation: tuple[float, float, float, float] | None = None,
        speed: float = _MOVE_DEFAULT_SPEED_MPS,
    ) -> bool:
        """Move the end effector along a straight line; blocks until the move and its settle step are done.

        ``position`` in metres in the base frame (+X forward, +Y left, +Z up), ``orientation`` ``(qx, qy, qz, qw)`` or
        None, ``speed`` in m/s. With 5 joints some poses are out of reach. False, before anything moves, if IK misses
        a waypoint by more than 5 mm, or on a stop. Raises ``KinematicsExtraNotInstalled`` without the
        ``hf_so101_ik`` extra.
        """
        self._require_connected()
        stop_count = self._stop_count
        check_pose_args(position, orientation, speed)    # before the kinematics load: a NaN is refused at once

        kin = self._get_kinematics()
        q_current = np.array(self.get_joint_positions(), dtype=float)
        planned = _plan_move(kin, self._kin_lock, q_current, position, orientation, speed, self.ARM.label)
        if planned is None:
            return False
        plan, waypoint_period_s = planned

        gripper_frac = self._last_commanded_gripper / GRIPPER_OPEN_LEROBOT
        return _stream_plan(
            plan,
            waypoint_period_s,
            send=lambda q: self._send_move_goal(q, gripper_frac, stop_count),
            read_joints=self.get_joint_positions,
            stopped=lambda: self._stop_count != stop_count,
            label=self.ARM.label,
            cut=lambda: self._last_cut_deg,
        )

    def move_joints(self, joints: list[float], speed: float = 0.5) -> bool:
        """Move the 5 arm joints (radians, ``ARM_MOTOR_NAMES`` order); the gripper stays put.

        A target more than 3 degrees away is paced (``hal.pacing``) at most ``speed`` x 180 degrees a second, and the
        call blocks until the last goal is sent whole. False on a stop, or when the arm still lags after
        ``pacing.CATCH_UP_S``. With ``use_degrees=False`` the units are lerobot's -100..100.
        """
        stop_count = self._stop_count  # first, so a stop that comes while this waits for the bus cancels it
        self._require_connected()
        if len(joints) != ARM_DOFS:
            raise ValueError(
                f"move_joints expects {ARM_DOFS} values (arm joints only), got {len(joints)}"
            )
        require_finite(joints, "move_joints: joints")
        goal = np.array([self._to_lerobot(float(value)) for value in joints])
        start = self._last_goal if self._last_goal is not None else _arm_units(self._observe())
        plan = pacing.waypoints(start, goal, speed)

        def send(q: np.ndarray) -> bool:
            return self._send(self._arm_action(q), stop_count)

        period, cut = 1.0 / pacing.RATE_HZ, lambda: self._last_cut_deg
        if len(plan) == 1:
            return send(plan[0]) and _catch_up(plan[0], period, send, cut, self.ARM.label, "move_joints")
        return _stream_waypoints(plan, period, send, self.ARM.label, "move_joints", cut)

    def move_to_home(self) -> bool:
        return self.move_joints(HOME_JOINT_POSITIONS_RAD)

    def get_end_effector_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """``(xyz_m, quat_xyzw)`` of the tip in the base frame.

        Raises ``KinematicsExtraNotInstalled`` without the ``hf_so101_ik`` extra.
        """
        from monorobot.hal.kinematics import xyz_quat_from_pose

        self._require_connected()
        self._get_kinematics()  # the install hint comes before any bus read
        T = self._fk(self.get_joint_positions())
        return xyz_quat_from_pose(T)

    def _get_kinematics(self):
        with self._kin_lock:
            if self._kinematics is None:
                self._kinematics = _new_kinematics(self.ARM)
            return self._kinematics

    def _fk(self, joints_rad: Any) -> np.ndarray:
        kin = self._get_kinematics()
        with self._kin_lock:
            return kin.fk(np.array(joints_rad, dtype=float))

    def gripper_open(self, width: float | None = None) -> bool:
        """Open the gripper fully. ``width`` is ignored; use ``send_teleop_action`` for partial openings."""
        return self._set_gripper(GRIPPER_OPEN_LEROBOT)

    def gripper_close(self, force: float = 10.0) -> bool:
        """Close the gripper. ``force`` is ignored: lerobot exposes no force control on the STS3215.

        lerobot caps the gripper motor's torque (``Max_Torque_Limit=500``) when it configures the bus.
        """
        return self._set_gripper(GRIPPER_CLOSED_LEROBOT)

    def gripper_get_width(self) -> float:
        """Gripper opening, 0.0 closed to 1.0 fully open."""
        obs = self._observe()
        return float(obs[f"{GRIPPER_MOTOR_NAME}.pos"]) / GRIPPER_OPEN_LEROBOT

    def send_teleop_action(
        self, arm_joints_rad: list[float], gripper_width: float
    ) -> bool:
        """Command the 5 arm joints (radians) and the gripper (0.0 closed, 1.0 open) at once.

        A gripper-only call re-commands the arm where it reads it mid-motion, which cancels an arm move. A goal
        within 10 degrees of the last is cut to ``pacing.TELEOP_MAX_LEAD_DEG`` from the arm; any other, and a joint
        held after a stall, to ``pacing.MAX_LEAD_DEG``. False, having sent nothing, after a stop.
        """
        stop_count = self._stop_count
        self._require_connected()
        require_finite(arm_joints_rad, "send_teleop_action: arm_joints_rad")
        return self._send(self._action_from_radians(arm_joints_rad, gripper_width), stop_count, teleop=True)

    def _action_from_radians(self, arm_joints_rad: Any, gripper_width: float) -> dict[str, float]:
        if len(arm_joints_rad) != ARM_DOFS:
            raise ValueError(
                f"send_teleop_action expects {ARM_DOFS} arm joint values, "
                f"got {len(arm_joints_rad)}"
            )
        if not 0.0 <= gripper_width <= 1.0:      # False for NaN too
            raise ValueError(
                f"gripper_width must be in [0.0, 1.0], got {gripper_width}"
            )

        action: dict[str, float] = {
            f"{name}.pos": self._to_lerobot(arm_joints_rad[i])
            for i, name in enumerate(ARM_MOTOR_NAMES)
        }
        action[f"{GRIPPER_MOTOR_NAME}.pos"] = gripper_width * GRIPPER_OPEN_LEROBOT
        return action

    def _set_gripper(self, lerobot_value: float) -> bool:
        stop_count = self._stop_count
        with self._bus_lock:
            obs = self._observe()
            action: dict[str, float] = {
                f"{name}.pos": float(obs[f"{name}.pos"]) for name in ARM_MOTOR_NAMES
            }
            action[f"{GRIPPER_MOTOR_NAME}.pos"] = lerobot_value
            present = {name: float(obs[f"{name}.pos"]) for name in _MOTORS}
            sent, note = self._send_locked(action, stop_count, present)
        if note is not None:
            logger.warning("%s", note)
        return sent

    def _arm_action(self, arm_units: np.ndarray) -> dict[str, float]:
        action = {f"{name}.pos": float(arm_units[i]) for i, name in enumerate(ARM_MOTOR_NAMES)}
        action[f"{GRIPPER_MOTOR_NAME}.pos"] = self._last_commanded_gripper
        return action

    def _send_move_goal(self, q: np.ndarray, gripper_frac: float, stop_count: int) -> bool:
        return self._send(self._action_from_radians(q.tolist(), gripper_frac), stop_count)

    def _observe(self) -> dict[str, Any]:
        with self._bus_lock:
            self._require_connected()
            return self._follower.get_observation()

    def _send(self, action: dict[str, float], stop_count: int, *, teleop: bool = False) -> bool:
        """Read where the motors are, then write the goal, as one bus step.

        False, sending nothing, if a stop came since ``stop_count`` was read. A servo given a far goal goes there at
        full speed, so each arm joint's goal is cut to its lead cap from where the joint is.
        """
        with self._bus_lock:
            sent, note = self._send_locked(action, stop_count, teleop=teleop)
        for line in note.split("\n") if note else ():
            logger.warning("%s", line)
        return sent

    def _send_locked(
        self,
        action: dict[str, float],
        stop_count: int,
        present: Mapping[str, float] | None = None,
        *,
        teleop: bool = False,
    ) -> tuple[bool, str | None]:
        """``_send`` under the bus lock: whether it sent, and a line to log once the lock is released."""
        require_finite(list(action.values()), f"{self.ARM.name} goal")
        if self._latched or self._stop_count != stop_count:
            return False, None
        self._require_connected()
        if present is None:
            present = self._follower.bus.sync_read("Present_Position", list(_MOTORS), num_retry=2)
            if self._latched or self._stop_count != stop_count:   # a stop counted itself during the read
                return False, None
        caps, decided = self._arm_caps, None
        if teleop:
            asked = _arm_units(action) / self._units_a_degree
            here = np.array([float(present[name]) for name in ARM_MOTOR_NAMES]) / self._units_a_degree
            decided = pacing.teleop_caps(self._teleop, asked, here, self._arm_caps, self._teleop_arm_caps)
            caps = decided.caps
        safe, note = self._capped(action, present, caps)
        holds: list[str] = []
        if decided is not None:
            said = self._holds_said if self._teleop is not None else None
            new, self._holds_said = _new_holds(decided, asked, here, said)
            holds = self._holds.note(new) if new else []
        # Ended before the write: a goal whose write fails leaves no stream open.
        self._teleop = None
        self._follower.send_action(safe)
        self._last_commanded_gripper = float(safe[f"{GRIPPER_MOTOR_NAME}.pos"])
        # A paced move after a teleop goal starts from where the arm is, not from a goal up to 90 ahead of it.
        self._last_goal = None if teleop else _arm_units(safe)
        if decided is not None:
            self._teleop = pacing.next_stream(asked, _arm_units(safe) / self._units_a_degree, here, decided)
        if holds:
            note = "\n".join([*holds, *([note] if note else [])])
        self._stops_at_last_send = stop_count
        return True, note

    def _capped(
        self, action: dict[str, float], present: Mapping[str, float], arm_caps: np.ndarray,
    ) -> tuple[dict[str, float], str | None]:
        """``action`` cut to the caps, and the line to log when a joint was cut. Sets ``_last_cut_deg``."""
        safe, self._last_cut_deg, away, most = _cap_action(
            action, present, arm_caps, self._gripper_cap, self._units_a_degree,
        )
        if self._last_cut_deg <= 0.0:
            return safe, None
        cuts = self._teleop_cuts if most > pacing.MAX_LEAD_DEG else self._cuts
        return safe, cuts.note(away, most)

    def _set_caps(self, units_a_degree: np.ndarray | None = None) -> None:
        self._arm_caps, self._gripper_cap = _lead_caps(self._max_relative_target, units_a_degree)
        self._teleop_arm_caps, _ = _lead_caps(self._max_relative_target, units_a_degree, pacing.TELEOP_MAX_LEAD_DEG)

    def _calibrate_without_prompt(self) -> None:
        """Replaces lerobot's ``calibrate()`` on the SOFollower; see ``_write_file_calibration``."""
        _write_file_calibration(self._follower, self.ARM.name, self._calibrate_command())

    def _calibrate_command(self) -> str:
        # lerobot registers the arm as so101_follower (so100_follower); hf_so101_follower is only monorobot's name.
        return (
            f"lerobot-calibrate --robot.type={self.ARM.lerobot_follower} "
            f"--robot.port={self._port} --robot.id={self._robot_id}"
        )

    def _require_connected(self) -> None:
        if not self.is_connected():
            raise RuntimeError(
                f"{self.ARM.name} is not connected. Call connect() first."
            )

    def _from_lerobot(self, value: float) -> float:
        return math.radians(value) if self._use_degrees else value

    def _to_lerobot(self, value: float) -> float:
        return math.degrees(value) if self._use_degrees else value

    def _cache_calibration_path(self) -> Path:
        return _lerobot_calibration_root() / "robots" / "so_follower" / f"{self._robot_id}.json"

    def _resolve_calibration(self) -> bool:
        """Put a calibration file in lerobot's cache, never overwriting one; False if none is available."""
        target = self._cache_calibration_path()
        self._calibration_refused = False

        if target.exists():
            if refuse_other_models_calibration(target, self.ARM, self.ARM.name, self._calibrate_command()):
                self._calibration_refused = True
                return False
            logger.info(
                "%s using existing calibration at %s", self.ARM.name, target
            )
            return True

        target.parent.mkdir(parents=True, exist_ok=True)

        if self._calibration_path is not None:
            if not self._calibration_path.exists():
                logger.error(
                    "calibration_path=%s does not exist — cannot use it as calibration source",
                    self._calibration_path,
                )
                return False
            shutil.copyfile(self._calibration_path, target)
            logger.info(
                "%s copied calibration from %s → %s (per user-provided path)",
                self.ARM.name,
                self._calibration_path,
                target,
            )
            return True

        packaged = self.ARM.follower_calibration
        if self._use_default_calibration and packaged is not None and packaged.exists():
            shutil.copyfile(packaged, target)
            logger.warning(
                "%s seeded calibration from packaged default (%s → %s). "
                "This is an APPROXIMATE calibration: motion will work but "
                "may drift a few degrees from your specific arm's true zero. "
                "For accuracy, run `%s` and type c at its first prompt to "
                "replace it with a per-arm calibration.",
                self.ARM.name,
                packaged,
                target,
                self._calibrate_command(),
            )
            return True

        return False

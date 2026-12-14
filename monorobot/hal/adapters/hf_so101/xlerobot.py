"""XLeRobot with its omni base, wired: two SO-101 follower arms, a head of two servos and three omni wheels on two
Feetech buses, each board on its own USB cable to the computer.

The bus layout is XLeRobot's own (``software/src/robots/xlerobot/xlerobot.py`` of
https://github.com/Vector-Wangel/XLeRobot at b017b5e6354bd9f61f4247a920c72622ca0aade0, Apache-2.0): the left board
holds the left arm (1 to 6) and the head (7, 8), the right board the right arm (1 to 6) and the wheels (7 to 9).
XLeRobot's own ``configure()`` and ``disconnect()`` are never called: each turns torque off on both buses, which drops
both arms. No source gives the head servos' range, so nothing moves the head. If the driver stops or a cable comes
out, the wheels keep their last speed until the robot's power is cut.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import threading
import time
import types
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar, Literal, get_args

import numpy as np

from monorobot.hal.adapters.hf_so101.bimanual import (
    FREEZE_WAIT_S,
    SIDES,
    SharedStopFollower,
    SharedStops,
    SO101BimanualAdapter,
    _grips,
    _ports,
    _split,
    _telemetry,
    pair_capabilities,
    pair_exit_effect,
    together,
)
from monorobot.hal.adapters.hf_so101.follower import (
    _CALIBRATION_READ_MAX,
    _MOTORS,
    _MOVE_DEFAULT_SPEED_MPS,
    EXTRA_INTERVAL_S,
    GRIPPER_MOTOR_NAME,
    GRIPPER_OPEN_LEROBOT,
    HOME_JOINT_POSITIONS_RAD,
    SO101,
    ArmModel,
    SO101FollowerAdapter,
    _arm_units,
    _busy_text,
    _close_bus_quietly,
    _hold_where_it_is,
    _lerobot_calibration_root,
    _lock_port,
    _port_was_busy,
    _refuse_a_held_port,
    motors_silent,
    require_finite,
)
from monorobot.hal.adapters.hf_so101.lekiwi import (
    GRIPPER_CAPS,
    POSITION_MODE,
    STOP_RETRIES,
    VELOCITY_MODE,
    WHEELS,
    _configure_motor,
    wheel_steps,
)
from monorobot.hal.base import ManipulatorMixin, MobileBimanualRobot
from monorobot.hal.hold import HoldsAtStop
from monorobot.hal.protocol import TelemetryFrame
from monorobot.install_hints import install_hint

logger = logging.getLogger(__name__)

ROBOT_TYPE = "xlerobot_omni"

# XLeRobot's servo names: each arm's are the SO-101's with "<side>_arm_" in front.
ARM_MOTORS: dict[str, dict[str, str]] = {side: {name: f"{side}_arm_{name}" for name in _MOTORS} for side in SIDES}
HEAD: tuple[str, ...] = ("head_motor_1", "head_motor_2")
# Each bus's servos by id: the left board's arm and head, the right board's arm and wheels.
MOTOR_IDS: dict[str, dict[str, int]] = {
    "left": {**{ARM_MOTORS["left"][name]: i + 1 for i, name in enumerate(_MOTORS)},
             **{servo: i + 7 for i, servo in enumerate(HEAD)}},
    "right": {**{ARM_MOTORS["right"][name]: i + 1 for i, name in enumerate(_MOTORS)},
              **{wheel: i + 7 for i, wheel in enumerate(WHEELS)}},
}
# The seventeen servos of XLeRobot's calibration file.
ALL_MOTORS: tuple[str, ...] = (*MOTOR_IDS["left"], *MOTOR_IDS["right"])

# The gains XLeRobot's configure() writes to the arms and the head: P lower than the servo's 32, to avoid shaking.
# Its comment says D 32; its code writes 43.
GAINS: dict[str, int] = {"P_Coefficient": 16, "I_Coefficient": 0, "D_Coefficient": 43}

# Our caps, half a LeKiwi's: a base wired to the computer can pull its own cable out, and its wheels keep turning.
MAX_BASE_SPEED_M_S = 0.1
MAX_VYAW_RAD_S = 0.5

# The single arm's "release" is refused: an XLeRobot arm is never let go short of rest.
XLeRobotOnExit = Literal["rest", "hold"]
EXIT_CHOICES: tuple[str, ...] = get_args(XLeRobotOnExit)

# The terminal's words at a stop and at the end of an app.
POWER_WORDS = "Its arms hold only while the power station has charge."
HEAD_WORDS = "The head still holds; switch the robot off to let it go."
_WHEELS_NOT_STOPPED = "the wheels' stop did not go out: they may keep turning, so cut the robot's power"
_WHEELS_UNREACHED = ("the right board is not connected, so no wheel stop went out: if the wheels turn, cut the "
                     "robot's power")
_ARM_ENDS: dict[str | None, str] = {
    "rest": "is at rest with its torque off",
    "hold": "holds where it is",
    "unreachable": "doesn't answer, so whether it holds can't be told: support it",
    None: "may still hold: its torque-off write failed. Support it",
}


class XLeRobotSetupError(RuntimeError):
    """XLeRobot's servos are not set up as this driver drives them, and it changes nothing on a holding arm."""


def calibration_path(robot_id: str) -> Path:
    return _lerobot_calibration_root() / "robots" / "xlerobot" / f"{robot_id}.json"


def calibrate_command(left_port: str, right_port: str, robot_id: str) -> str:
    """XLeRobot's own calibration, through its LeRobot plugin. ``port1`` is the left board, ``port2`` the right."""
    return (f"lerobot-calibrate --robot.type=xlerobot --robot.port1={left_port} --robot.port2={right_port} "
            f"--robot.id={robot_id}")


def read_calibration(path: Path, calibration_class: Any) -> tuple[dict[str, Any] | None, str]:
    """XLeRobot's calibration file as LeRobot's ``MotorCalibration``s, or None and why not.

    Each entry's servo id must be the one its bus gives that servo.
    """
    try:
        with path.open("rb") as handle:
            data = handle.read(_CALIBRATION_READ_MAX + 1)
    except FileNotFoundError:
        return None, f"no calibration file at {path}"
    except OSError as exc:
        return None, f"the calibration file at {path} can't be read ({exc})"
    ids = {name: motor_id for side in SIDES for name, motor_id in MOTOR_IDS[side].items()}
    try:
        if len(data) > _CALIBRATION_READ_MAX:
            raise ValueError("it is too large")
        entries = json.loads(data)
        if not isinstance(entries, dict):
            raise ValueError("it is not one entry per servo")
        missing = [name for name in ALL_MOTORS if name not in entries]
        if missing:
            raise ValueError(f"it has no entry for {', '.join(missing)}")
        fields = ("id", "drive_mode", "homing_offset", "range_min", "range_max")
        calibration = {}
        for name in ALL_MOTORS:
            entry = entries[name]
            values = {key: entry[key] for key in fields} if isinstance(entry, dict) else None
            if values is None or not all(isinstance(v, int) and not isinstance(v, bool) for v in values.values()):
                raise ValueError(f"its entry for {name} is not five whole numbers")
            if values["id"] != ids[name]:
                raise ValueError(f"its entry for {name} names servo {values['id']}, not {ids[name]}")
            calibration[name] = calibration_class(**values)
    except (ValueError, KeyError, TypeError) as exc:
        return None, f"the calibration file at {path} is not an XLeRobot calibration: {exc}"
    return calibration, ""


def _motors(side: str, motor_class: Any, norm_modes: Any) -> dict[str, Any]:
    motors = {}
    for name, motor_id in MOTOR_IDS[side].items():
        if name.endswith(GRIPPER_MOTOR_NAME):
            mode = norm_modes.RANGE_0_100
        elif name in WHEELS:
            mode = norm_modes.RANGE_M100_100
        else:
            mode = norm_modes.DEGREES
        motors[name] = motor_class(motor_id, "sts3215", mode)
    return motors


def _side_arm(side: str) -> ArmModel:
    return dataclasses.replace(SO101, name=f"XLeRobot {side} arm", label=f"XLeRobot {side}", follower_type=ROBOT_TYPE,
                               lerobot_follower="xlerobot", follower_calibration=None)


class _ArmBus:
    """One XLeRobot bus as the SO-101 follower's code sees it: that side's six arm servos under their SO-101 names."""

    def __init__(self, bus: Any, names: Mapping[str, str]) -> None:
        self._bus = bus
        self._arm = dict(names)

    @property
    def is_connected(self) -> bool:
        return bool(self._bus.is_connected)

    def _names(self, motors: Sequence[str] | None) -> list[str]:
        return [self._arm[name] for name in (_MOTORS if motors is None else motors)]

    def connect(self) -> None:
        self._bus.connect()

    def disconnect(self, disable_torque: bool = True) -> None:
        """Close the port. ``disable_torque`` turns the arm's torque off first, never the head's or the wheels'.
        The port closes even when that fails, as lerobot 0.7.1's own ``disconnect()`` does."""
        if not self._bus.is_connected:
            return
        try:
            if disable_torque:
                self._bus.disable_torque(self._names(None), num_retry=5)
        finally:
            self._bus.disconnect(disable_torque=False)

    def sync_read(self, data_name: str, motors: Sequence[str] | None = None, *, normalize: bool = True,
                  num_retry: int = 0) -> dict[str, Any]:
        names = list(_MOTORS if motors is None else motors)
        values = self._bus.sync_read(data_name, self._names(names), normalize=normalize, num_retry=num_retry)
        return {name: values[self._arm[name]] for name in names}

    def write(self, data_name: str, motor: str, value: Any, *, normalize: bool = True, num_retry: int = 0) -> None:
        self._bus.write(data_name, self._arm[motor], value, normalize=normalize, num_retry=num_retry)

    def enable_torque(self, motors: Sequence[str] | None = None, num_retry: int = 0) -> None:
        self._bus.enable_torque(self._names(motors), num_retry=num_retry)

    def disable_torque(self, motors: Sequence[str] | None = None, num_retry: int = 0) -> None:
        self._bus.disable_torque(self._names(motors), num_retry=num_retry)


class _Side:
    """What the SO-101 follower's code drives in place of ``SOFollower``: one XLeRobot arm on its board's bus."""

    def __init__(self, side: str, bus: Any, calibration_fpath: Path) -> None:
        self.side = side
        self.xl_bus = bus
        self.bus = _ArmBus(bus, ARM_MOTORS[side])
        self.cameras: dict[str, Any] = {}
        self.calibration_fpath = calibration_fpath
        # Read by the follower's disconnect, as LeRobot's config: False keeps the arm's torque on.
        self.config = types.SimpleNamespace(disable_torque_on_disconnect=True)
        # Whether this board's disconnect sent its wheel stop; None when none was tried.
        self.wheels_stopped: bool | None = None

    @property
    def is_connected(self) -> bool:
        return bool(self.xl_bus.is_connected)

    def get_observation(self) -> dict[str, float]:
        names = ARM_MOTORS[self.side]
        values = self.xl_bus.sync_read("Present_Position", [names[n] for n in _MOTORS], num_retry=2)
        return {f"{name}.pos": values[names[name]] for name in _MOTORS}

    def send_action(self, action: Mapping[str, float]) -> dict[str, float]:
        names = ARM_MOTORS[self.side]
        goals = {names[key.removesuffix(".pos")]: float(value) for key, value in action.items()}
        if set(goals) != set(names.values()):
            raise ValueError(f"an XLeRobot {self.side} arm goal names all six arm servos")
        self.xl_bus.sync_write("Goal_Position", goals)
        return dict(action)

    def stop_wheels(self) -> None:
        self.xl_bus.sync_write("Goal_Velocity", dict.fromkeys(WHEELS, 0), num_retry=STOP_RETRIES)

    def disconnect(self) -> None:
        """On the right board, stop the wheels before the arm's torque goes off and the port closes."""
        try:
            if self.side == "right":
                self.wheels_stopped = False
                self.stop_wheels()
                self.wheels_stopped = True
        finally:
            self.bus.disconnect(self.config.disable_torque_on_disconnect)


def _torque(bus: Any, names: Sequence[str]) -> dict[str, bool]:
    return {name: int(value) != 0
            for name, value in bus.sync_read("Torque_Enable", list(names), normalize=False, num_retry=2).items()}


def _check_modes(side: str, modes: Mapping[str, Any]) -> None:
    for name in MOTOR_IDS[side]:
        want = VELOCITY_MODE if name in WHEELS else POSITION_MODE
        if int(modes[name]) != want:
            stopped = " (the wheels in velocity mode were sent zero speed)" if side == "right" else ""
            raise XLeRobotSetupError(
                f"XLeRobot: {name}'s Operating_Mode reads {int(modes[name])}, not {want} "
                f"({'velocity' if want == VELOCITY_MODE else 'position'}). The {side} arm holds with torque on, so no "
                f"setting was changed{stopped}: support both arms, switch the robot off and on, then connect again."
            )


def _hold_servos(bus: Any, torque: Mapping[str, bool], names: Sequence[str]) -> list[str]:
    limp = [name for name in names if not torque[name]]
    if limp:
        present = bus.sync_read("Present_Position", limp, normalize=False, num_retry=2)
        for name in limp:
            bus.write("Goal_Position", name, present[name], normalize=False, num_retry=2)
        bus.enable_torque(limp)
    return limp


def _set_up(bus: Any, limp: Sequence[str], calibration: Mapping[str, Any], calibrate: bool, fpath: Path,
            notes: list[str]) -> None:
    """Set the limp servos of one bus up as XLeRobot's ``configure()`` does, plus the SO-101 gripper caps."""
    if calibrate and limp and not bus.is_calibrated:
        notes.append(f"XLeRobot: the servos' stored calibration differs from {fpath}; writing the file's calibration "
                     "to the servos that are limp.")
        # cache=False: LeRobot would otherwise keep only these servos' entries, and a holding servo could no longer
        # be read in degrees.
        bus.write_calibration({name: calibration[name] for name in limp}, cache=False)
    for name in limp:
        _configure_motor(bus, name)
        if name in WHEELS:
            bus.write("Operating_Mode", name, VELOCITY_MODE)
            continue
        bus.write("Operating_Mode", name, POSITION_MODE)
        for register, value in GAINS.items():
            bus.write(register, name, value)
        if name.endswith(GRIPPER_MOTOR_NAME):
            for register, value in GRIPPER_CAPS.items():
                bus.write(register, name, value)


def _open_right(device: _Side, port: str, calibration: Mapping[str, Any], calibrate: bool,
                notes: list[str]) -> str:
    """Open the right board's bus (the right arm and the wheels) as LeKiwi's; ``"configure"`` or ``"holding"``."""
    bus = device.xl_bus
    every = list(MOTOR_IDS["right"])
    arm = list(ARM_MOTORS["right"].values())
    _refuse_a_held_port(port)
    bus.connect()
    _lock_port(bus, port, "XLeRobot right board", warn=notes.append)
    torque = _torque(bus, every)
    if any(torque[name] for name in arm):
        modes = bus.sync_read("Operating_Mode", every, normalize=False, num_retry=2)
        # A driver that died may have left the wheels turning: stop them before any refusal.
        turning = [wheel for wheel in WHEELS if int(modes[wheel]) == VELOCITY_MODE]
        if turning:
            bus.sync_write("Goal_Velocity", dict.fromkeys(turning, 0), num_retry=STOP_RETRIES)
        _check_modes("right", modes)
        device.stop_wheels()
        _hold_where_it_is(device.bus, {name: torque[ARM_MOTORS["right"][name]] for name in _MOTORS})
        limp_wheels = [wheel for wheel in WHEELS if not torque[wheel]]
        if limp_wheels:
            bus.enable_torque(limp_wheels)
        return "holding"
    limp = [name for name in every if not torque[name]]
    holding_wheels = [wheel for wheel in WHEELS if torque[wheel]]
    if holding_wheels:
        modes = bus.sync_read("Operating_Mode", holding_wheels, normalize=False, num_retry=2)
        turning = [wheel for wheel in holding_wheels if int(modes[wheel]) == VELOCITY_MODE]
        if turning:     # stopped first, in case a later step fails
            bus.sync_write("Goal_Velocity", dict.fromkeys(turning, 0), num_retry=STOP_RETRIES)
        wrong = [wheel for wheel in holding_wheels if int(modes[wheel]) != VELOCITY_MODE]
        if wrong:
            bus.disable_torque(wrong)
            limp += wrong
    _set_up(bus, limp, calibration, calibrate, device.calibration_fpath, notes)
    present = bus.sync_read("Present_Position", arm, normalize=False, num_retry=2)
    for name in arm:
        bus.write("Goal_Position", name, present[name], normalize=False, num_retry=2)
    bus.sync_write("Goal_Velocity", dict.fromkeys(WHEELS, 0), num_retry=STOP_RETRIES)
    bus.enable_torque(limp)
    return "configure"


def _open_left(device: _Side, port: str, calibration: Mapping[str, Any], calibrate: bool,
               notes: list[str]) -> str:
    """Open the left board's bus (the left arm and the head) and set it up; ``"configure"`` or ``"holding"``.

    A head servo holding in another mode than position is let go first, since a mode is written with torque off.
    With any arm servo's torque on, no setting is written. Either way the head then holds where it is.
    """
    bus = device.xl_bus
    every = list(MOTOR_IDS["left"])
    arm = list(ARM_MOTORS["left"].values())
    _refuse_a_held_port(port)
    bus.connect()
    _lock_port(bus, port, "XLeRobot left board", warn=notes.append)
    torque = _torque(bus, every)
    if any(torque[name] for name in arm):
        _check_modes("left", bus.sync_read("Operating_Mode", every, normalize=False, num_retry=2))
        _hold_where_it_is(device.bus, {name: torque[ARM_MOTORS["left"][name]] for name in _MOTORS})
        _hold_servos(bus, torque, HEAD)
        return "holding"
    limp = [name for name in every if not torque[name]]
    holding_head = [servo for servo in HEAD if torque[servo]]
    if holding_head:
        modes = bus.sync_read("Operating_Mode", holding_head, normalize=False, num_retry=2)
        wrong = [servo for servo in holding_head if int(modes[servo]) != POSITION_MODE]
        if wrong:
            bus.disable_torque(wrong)
            limp += wrong
    _set_up(bus, limp, calibration, calibrate, device.calibration_fpath, notes)
    present = bus.sync_read("Present_Position", limp, normalize=False, num_retry=2)
    for name in limp:
        bus.write("Goal_Position", name, present[name], normalize=False, num_retry=2)
    bus.enable_torque(limp)
    return "configure"


class _XLeRobotArm(SharedStopFollower):
    """The SO-101 follower's code on one XLeRobot board's bus; its stop count and latch are the robot's."""

    def __init__(self, *, side: str, port: str, robot_id: str, calibrate_on_connect: bool,
                 max_relative_target: float | dict[str, float] | None, on_exit: XLeRobotOnExit, shared: SharedStops,
                 command: str) -> None:
        super().__init__(shared=shared, arm=_side_arm(side), port=port, robot_id=robot_id,
                         calibrate_on_connect=calibrate_on_connect, max_relative_target=max_relative_target,
                         on_exit=on_exit)
        self.side = side
        self._command = command
        # This bus's entries of the robot's calibration file, set by the robot before each connect.
        self.calibration: dict[str, Any] = {}

    @property
    def device(self) -> _Side | None:
        return self._follower  # type: ignore[return-value]

    def _cache_calibration_path(self) -> Path:
        return calibration_path(self._robot_id)

    def _calibrate_command(self) -> str:
        return self._command

    def _do_connect(self) -> bool:
        self._teleop = None
        self._last_goal = None
        self._freeze_failure = None
        self.motors_unreachable = False
        try:
            from lerobot.motors import Motor, MotorNormMode, SerialMotorsBus
        except ImportError:
            logger.error("lerobot is not installed. " + install_hint("hf_so101"))
            return False
        bus = SerialMotorsBus(port=self._port, motors=_motors(self.side, Motor, MotorNormMode),
                              calibration=dict(self.calibration))
        device = _Side(self.side, bus, self._cache_calibration_path())
        self._follower = device  # type: ignore[assignment]
        opener = _open_left if self.side == "left" else _open_right

        notes: list[str] = []
        failure: Exception | None = None
        gripper: float | None = None
        how = ""
        with self._bus_lock:
            try:
                how = opener(device, self._port, self.calibration, self._calibrate_on_connect, notes)
            except Exception as exc:  # noqa: BLE001 - reported below as a connection failure
                failure = exc
                _close_bus_quietly(device, self.ARM.name)
                self._follower = None
            else:
                try:
                    obs = device.get_observation()
                    gripper = float(obs[f"{GRIPPER_MOTOR_NAME}.pos"])
                    self._last_goal = _arm_units(obs)
                except Exception:  # noqa: BLE001
                    notes.append(f"{self.ARM.name}: could not read the gripper's position: taken as open")
        self._last_commanded_gripper = GRIPPER_OPEN_LEROBOT if gripper is None else gripper

        for note in notes:
            logger.warning("%s", note)
        if failure is not None:
            if isinstance(failure, XLeRobotSetupError):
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


class _HeadReading:
    """The head's two servos in radians, about once a second, only when the left bus is free; a failed read gives
    nothing, never zeros."""

    def __init__(self) -> None:
        self._last_at: float | None = None

    def due(self, bus_lock: threading.RLock, device: _Side | None) -> dict[str, float] | None:
        now = time.monotonic()
        if self._last_at is not None and now - self._last_at < EXTRA_INTERVAL_S:
            return None
        if device is None or not bus_lock.acquire(blocking=False):
            return None
        try:
            values = device.xl_bus.sync_read("Present_Position", list(HEAD), num_retry=1)
        except Exception as exc:  # noqa: BLE001 - a frame without the head beats no frame
            logger.debug("XLeRobot head reading skipped: %s", exc)
            values = None
        finally:
            bus_lock.release()
        self._last_at = now
        if values is None:
            return None
        return {f"{servo}_rad": math.radians(float(values[servo])) for servo in HEAD}


def xlerobot_capabilities() -> dict[str, Any]:
    return {**pair_capabilities(), "max_base_speed_m_s": MAX_BASE_SPEED_M_S, "max_vyaw_rad_s": MAX_VYAW_RAD_S}


class XLeRobotArmView(ManipulatorMixin):
    """One arm of ``XLeRobotAdapter``; ``move_to_pose`` is in that arm's own base frame.

    With ``isolate: true`` it reaches the app as ``{"side": side, "joint_positions": [...]}``, read when asked.
    """

    def __init__(self, robot: XLeRobotAdapter, side: str) -> None:
        self._robot = robot
        self.side = side

    def _arm(self) -> _XLeRobotArm:
        return self._robot._arms[self.side]

    def _move(self, what: str, call: Callable[..., Any], *args: Any) -> bool:
        arm = self._arm()
        return self._robot._arm_move(what, lambda stops: arm.since(stops, call, *args), (self.side,))

    def get_joint_positions(self) -> list[float]:
        return self._arm().get_joint_positions()

    def move_joints(self, joints: list[float], speed: float = 0.5) -> bool:
        return self._move("move_joints", self._arm().move_joints, joints, speed)

    def move_to_home(self) -> bool:
        return self._move("move_to_home", self._arm().move_to_home)

    def move_to_pose(self, position: tuple[float, float, float],
                     orientation: tuple[float, float, float, float] | None = None,
                     speed: float = _MOVE_DEFAULT_SPEED_MPS) -> bool:
        return self._move("move_to_pose", self._arm().move_to_pose, position, orientation, speed)

    def get_end_effector_pose(self) -> tuple[np.ndarray, np.ndarray]:
        return self._arm().get_end_effector_pose()

    def gripper_open(self, width: float | None = None) -> bool:
        return self._move("gripper_open", self._arm().gripper_open, width)

    def gripper_close(self, force: float = 10.0) -> bool:
        return self._move("gripper_close", self._arm().gripper_close, force)

    def gripper_get_width(self) -> float:
        return self._arm().gripper_get_width()

    def send_teleop_action(self, arm_joints_rad: list[float], gripper_width: float) -> bool:
        return self._move("send_teleop_action", self._arm().send_teleop_action, arm_joints_rad, gripper_width)

    def model_dump(self) -> dict[str, Any]:
        return {"side": self.side, "joint_positions": self.get_joint_positions()}

    def __repr__(self) -> str:
        return f"XLeRobotArmView({self.side!r})"


class XLeRobotAdapter(MobileBimanualRobot, HoldsAtStop):
    """XLeRobot with its omni base, wired by two USB cables. Preview: not yet run on a real robot.

    ``left_port`` (left arm and head) and ``right_port`` (right arm and wheels) must name different devices.
    ``robot_id`` names the calibration file of all seventeen servos, ``robots/xlerobot/<id>.json``, made with
    XLeRobot's own ``lerobot-calibrate --robot.type=xlerobot``; connect refuses without it. ``on_exit`` is ``"rest"``
    or ``"hold"``. ``move_joints`` takes ten joints, left then right; ``move_to_pose`` is one arm's, through
    ``get_left_arm()`` or ``get_right_arm()``. The head's two servos are read in the telemetry's ``extra``.
    """

    HOLD_NEEDS_THE_PROCESS: ClassVar[bool] = False
    CAPABILITIES: ClassVar[dict[str, Any]] = xlerobot_capabilities()
    DISCONNECT_TIMEOUT_S: float = SO101FollowerAdapter.DISCONNECT_TIMEOUT_S
    READY_TIMEOUT_S: float = SO101BimanualAdapter.READY_TIMEOUT_S

    def __init__(
        self,
        left_port: str,
        right_port: str,
        robot_id: str = ROBOT_TYPE,
        *,
        calibrate_on_connect: bool = True,
        max_relative_target: float | dict[str, float] | None = None,
        on_exit: XLeRobotOnExit = "rest",
    ) -> None:
        super().__init__()
        if on_exit not in EXIT_CHOICES:
            raise ValueError(f"on_exit must be 'rest' or 'hold', got {on_exit!r}: an XLeRobot arm turns its torque "
                             "off only at rest, once it measured there")
        ports = dict(zip(SIDES, _ports(left_port, right_port, ROBOT_TYPE), strict=True))
        self._robot_id = robot_id
        self._command = calibrate_command(ports["left"], ports["right"], robot_id)
        shared = SharedStops(lambda: self._stops, lambda: self._latched)
        self._arms: dict[str, _XLeRobotArm] = {
            side: _XLeRobotArm(side=side, port=ports[side], robot_id=robot_id,
                               calibrate_on_connect=calibrate_on_connect, max_relative_target=max_relative_target,
                               on_exit=on_exit, shared=shared, command=self._command)
            for side in SIDES
        }
        self._on_exit = on_exit
        self._views = {side: XLeRobotArmView(self, side) for side in SIDES}
        self._head = _HeadReading()
        # Whether the last wheel stop went out, for the terminal's line.
        self._wheels_stopped: bool | None = None
        self.exit_effect: str | None = None


    def _do_connect(self) -> bool:
        self.exit_effect = None
        try:
            from lerobot.motors import MotorCalibration
        except ImportError:
            logger.error("lerobot is not installed. " + install_hint("hf_so101"))
            return False
        path = calibration_path(self._robot_id)
        calibration, why = read_calibration(path, MotorCalibration)
        if calibration is None:
            logger.error(
                "XLeRobot: %s. Calibrate it once from a terminal with XLeRobot's own tools (its LeRobot plugin): "
                "`%s`, then connect again. That command turns torque off on every servo first, so support both "
                "arms before you run it. The window doesn't calibrate an XLeRobot.", why, self._command,
            )
            return False
        for side, arm in self._arms.items():
            arm.calibration = {name: calibration[name] for name in MOTOR_IDS[side]}
        right, left = self._arms["right"], self._arms["left"]
        # The right board first: it carries the wheels, which a driver that died may have left turning.
        if not right._do_connect():
            return False
        if left._do_connect():
            return True
        logger.error("XLeRobot: the left board did not connect, so the right arm is let go holding where it is, its "
                     "wheels stopped.")
        right._on_exit = "hold"
        try:
            right._do_disconnect()
        finally:
            right._on_exit = self._on_exit
            right.exit_effect = None
        return False

    def _do_disconnect(self) -> None:
        """Both arms end as the SO-101 follower does, at once; the wheels keep their torque on, the head its torque.

        The end's line says the wheels are stopped only if every wheel stop went out.
        """
        connected = [side for side in SIDES if self._arms[side]._follower is not None]
        board = self._arms["right"].device          # gone once its arm disconnects
        together({side: self._arms[side]._do_disconnect for side in connected})
        if not connected:
            return
        effects = {side: self._arms[side].exit_effect for side in connected}
        self.exit_effect = pair_exit_effect(list(effects.values()))
        stops = [self._wheels_stopped, None if board is None else board.wheels_stopped]
        tried = [stop for stop in stops if stop is not None]
        logger.warning("%s", end_line(all(tried) if tried else None, effects))

    def is_connected(self) -> bool:
        return all(arm.is_connected() for arm in self._arms.values())

    def _require_connected(self) -> None:
        if not self.is_connected():
            raise RuntimeError("XLeRobot is not connected. Call connect() first.")

    def get_joint_positions(self) -> list[float]:
        """The left arm's five joints, then the right's, in radians."""
        return [q for side in SIDES for q in self._arms[side].get_joint_positions()]

    def get_telemetry(self) -> TelemetryFrame:
        """The pair's frame, with the head's two servos in ``extra`` about once a second."""
        frame = _telemetry(ROBOT_TYPE, {side: self._arms[side].get_telemetry() for side in SIDES})
        left = self._arms["left"]
        head = self._head.due(left._bus_lock, left.device)
        if head:
            frame.extra = {**(frame.extra or {}), **head}
        return frame


    def _wheels(self) -> _Side | None:
        device = self._arms["right"].device
        if device is None or not device.is_connected:
            return None
        return device

    def _do_move_base(self, vx: float, vy: float, vyaw: float) -> None:
        device = self._wheels()
        if device is None:
            raise RuntimeError("XLeRobot is not connected. Call connect() first.")
        steps = wheel_steps(vx, vy, vyaw)
        with self._arms["right"]._bus_lock:
            device.xl_bus.sync_write("Goal_Velocity", steps)

    def _do_stop_base(self) -> None:
        device = self._wheels()
        if device is None:
            self._wheels_stopped = None
            return
        try:
            with self._arms["right"]._bus_lock:
                device.stop_wheels()
        except Exception:
            self._wheels_stopped = False
            raise
        self._wheels_stopped = True

    def _do_freeze_arms(self) -> None:
        """Freeze both arms where they are with torque on; the right's freeze does not wait for the left's bus."""
        up = [side for side in SIDES if self._arms[side].is_connected()]
        left = threading.Thread(target=self._arms["left"].emergency_stop, daemon=True, name="xlerobot-left-stop")
        left.start()
        try:
            self._arms["right"].emergency_stop()
        finally:
            left.join(FREEZE_WAIT_S)
        if up:
            logger.warning("%s", stop_line(self._wheels_stopped,
                                           {side: self._arms[side]._freeze_failure for side in up}))


    def get_left_arm(self) -> XLeRobotArmView:
        return self._views["left"]

    def get_right_arm(self) -> XLeRobotArmView:
        return self._views["right"]

    def get_end_effector_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """The right arm's tip in its own base frame; ``get_left_arm().get_end_effector_pose()`` for the left."""
        return self._arms["right"].get_end_effector_pose()

    def _both(self, what: str, calls: Mapping[str, Callable[[_XLeRobotArm], Any]]) -> bool:
        def run(stops: int) -> bool:
            results = together({
                side: (lambda side=side, call=call: self._arms[side].since(stops, call, self._arms[side]))
                for side, call in calls.items()
            })
            return all(results[side] is True for side in calls)
        return self._arm_move(what, run, tuple(calls))

    def move_joints(self, joints: list[float], speed: float = 0.5) -> bool:
        """Move both arms together: ten joints in radians, left then right. False if either move is cut short."""
        halves = _split(joints, "move_joints")
        self._require_connected()
        return self._both("move_joints", {side: (lambda arm, half=halves[side]: arm.move_joints(half, speed))
                                          for side in SIDES})

    def move_to_home(self) -> bool:
        return self.move_joints(list(HOME_JOINT_POSITIONS_RAD) * 2)

    def move_to_pose(self, position: tuple[float, float, float],
                     orientation: tuple[float, float, float, float] | None = None,
                     speed: float = _MOVE_DEFAULT_SPEED_MPS) -> bool:
        """Raises ``ValueError``: a pose is one arm's."""
        raise ValueError("move_to_pose moves one arm: use get_left_arm() or get_right_arm(), in the driver's own "
                         "process only (with isolate: true, the default, those two give an app each arm's side and "
                         "joint positions, so it has no call for one arm alone)")

    def gripper_open(self, width: float | None = None) -> bool:
        """Open both grippers fully. ``width`` is ignored, as on one SO-101."""
        return self._both("gripper_open", dict.fromkeys(SIDES, lambda arm: arm.gripper_open(width)))

    def gripper_close(self, force: float = 10.0) -> bool:
        """Close both grippers. ``force`` is ignored, as on one SO-101.

        On an arm found holding, no setting is written, so its gripper squeezes at whatever limits its servo holds.
        """
        return self._both("gripper_close", dict.fromkeys(SIDES, lambda arm: arm.gripper_close(force)))

    def gripper_get_width(self) -> float:
        """The two grippers' mean opening, 0.0 closed to 1.0 fully open."""
        return sum(self.gripper_get_widths()) / 2

    def gripper_get_widths(self) -> tuple[float, float]:
        """Each gripper's opening, left then right, 0.0 closed to 1.0 fully open."""
        return self._arms["left"].gripper_get_width(), self._arms["right"].gripper_get_width()

    def send_teleop_action(self, arm_joints_rad: list[float], gripper_width: float | Sequence[float]) -> bool:
        """Send each arm its half of ten joints (radians, left then right) and its grip, one opening for both or two
        (left, right), 0.0 closed to 1.0 open. False once a stop came."""
        halves = _split(arm_joints_rad, "send_teleop_action")
        grips = _grips(gripper_width)
        require_finite(list(grips.values()), "send_teleop_action: gripper_width")
        self._require_connected()

        def run(stops: int) -> bool:
            sent = True
            for side in SIDES:
                arm = self._arms[side]
                sent = arm.since(stops, arm.send_teleop_action, halves[side], grips[side]) is True and sent
            return sent
        return self._arm_move("send_teleop_action", run)

    @property
    def cut_goals(self) -> int:
        return sum(arm.cut_goals for arm in self._arms.values())


def stop_line(wheels_stopped: bool | None, freeze_failures: Mapping[str, str | None]) -> str:
    """The terminal's line at a stop. ``wheels_stopped`` is None when the right board is not connected."""
    wheels = {True: "the wheels were sent zero speed", False: _WHEELS_NOT_STOPPED,
              None: _WHEELS_UNREACHED}[wheels_stopped]
    arms = "; ".join(
        f"the {side} arm holds where it is" if failure is None
        else f"the {side} arm's freeze failed ({failure}), so whether it holds can't be told: support it"
        for side, failure in freeze_failures.items()
    )
    return f"XLeRobot stopped: {wheels}; {arms}. The head holds where it is. {POWER_WORDS}"


def end_line(wheels_stopped: bool | None, effects: Mapping[str, str | None]) -> str:
    """The terminal's line at the end of an app. ``wheels_stopped`` is None when the right board is not connected."""
    wheels = {True: "the wheels are stopped, their torque on", False: _WHEELS_NOT_STOPPED,
              None: _WHEELS_UNREACHED}[wheels_stopped]
    arms = "; ".join(f"the {side} arm {_ARM_ENDS.get(effect, _ARM_ENDS[None])}" for side, effect in effects.items())
    line = f"XLeRobot: {wheels}; {arms}. {HEAD_WORDS}"
    if any(effect != "rest" for effect in effects.values()):
        line = f"{line} {POWER_WORDS}"
    return line


__all__ = [
    "ALL_MOTORS", "ARM_MOTORS", "GAINS", "HEAD", "HEAD_WORDS", "MAX_BASE_SPEED_M_S", "MAX_VYAW_RAD_S", "MOTOR_IDS",
    "POWER_WORDS", "ROBOT_TYPE", "XLeRobotAdapter", "XLeRobotArmView", "XLeRobotSetupError", "calibrate_command",
    "calibration_path", "end_line", "read_calibration", "stop_line", "xlerobot_capabilities",
]

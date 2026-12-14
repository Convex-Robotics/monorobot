"""LeKiwi, wired: an SO-101 follower arm and three omni wheels on one Feetech bus, on the computer's USB cable.

The arm is servos 1 to 6 and the wheels 7 to 9, as in LeRobot 0.7.1's ``lekiwi.py``. LeRobot's ``LeKiwi.connect()``
is never called: its ``configure()`` turns torque off on all nine motors first, which drops a holding arm. If the
driver stops or the cable comes out, the wheels keep their last speed until the robot's power is cut.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import types
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from monorobot.hal.adapters.hf_so101.bimanual import SharedStopFollower, SharedStops
from monorobot.hal.adapters.hf_so101.follower import (
    _CALIBRATION_READ_MAX,
    _MOTORS,
    _MOVE_DEFAULT_SPEED_MPS,
    ARM_DOFS,
    GRIPPER_MOTOR_NAME,
    GRIPPER_OPEN_LEROBOT,
    JOINT_LIMITS_RAD,
    SO101,
    OnExit,
    SO101CalibrationError,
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
)
from monorobot.hal.base import MobileArmRobot, required_port
from monorobot.hal.hold import HoldsAtStop
from monorobot.hal.limits import capability_limits
from monorobot.hal.protocol import TelemetryFrame
from monorobot.install_hints import install_hint

logger = logging.getLogger(__name__)

ROBOT_TYPE = "lerobot_lekiwi"

# LeRobot 0.7.1's motor names: the arm's are the SO-101's with "arm_" in front.
ARM_MOTORS: dict[str, str] = {name: f"arm_{name}" for name in _MOTORS}
WHEELS: tuple[str, ...] = ("base_left_wheel", "base_back_wheel", "base_right_wheel")
MOTOR_IDS: dict[str, int] = {**{ARM_MOTORS[name]: i + 1 for i, name in enumerate(_MOTORS)},
                             **{wheel: i + 7 for i, wheel in enumerate(WHEELS)}}
ALL_MOTORS: tuple[str, ...] = tuple(MOTOR_IDS)

# The STS3215's Operating_Mode values (LeRobot 0.7.1's OperatingMode).
POSITION_MODE = 0
VELOCITY_MODE = 1
# LeKiwi's arm gains, written by LeRobot 0.7.1's LeKiwi.configure(): P lower than the servo's 32, to avoid shaking.
ARM_GAINS: dict[str, int] = {"P_Coefficient": 16, "I_Coefficient": 0, "D_Coefficient": 32}

# LeRobot 0.7.1's wheel kinematics (LeKiwi._body_to_wheel_raw).
WHEEL_ANGLES_DEG: tuple[float, ...] = (240.0, 0.0, 120.0)   # each minus 90, in WHEELS order
WHEEL_RADIUS_M = 0.05
BASE_RADIUS_M = 0.125
MAX_WHEEL_STEPS_S = 3000
STEPS_A_DEGREE = 4096.0 / 360.0
# The SO-101 follower's gripper caps, written by LeRobot 0.7.1's SOFollower.configure() but not LeKiwi.configure().
GRIPPER_CAPS: dict[str, int] = {"Max_Torque_Limit": 500, "Protection_Current": 250, "Overload_Torque": 25}
# LeRobot's stop_base() tries its zero speed write this many more times.
STOP_RETRIES = 5

# Our caps, under LeRobot's own keyboard presets (0.3 m/s and 90 degrees a second).
MAX_BASE_SPEED_M_S = 0.2
MAX_VYAW_RAD_S = 1.0

LEKIWI_ARM = dataclasses.replace(SO101, name="LeKiwi", label="LeKiwi", follower_type=ROBOT_TYPE,
                                 lerobot_follower="lekiwi", follower_calibration=None)


class LeKiwiSetupError(RuntimeError):
    """The LeKiwi's motors are not set up as this driver drives them, and it changes nothing on a holding arm."""


def wheel_steps(vx: float, vy: float, vyaw: float) -> dict[str, int]:
    """Each wheel's steps a second for ``vx``, ``vy`` m/s (forward, left) and ``vyaw`` rad/s (left), as LeRobot 0.7.1.

    Past ``MAX_WHEEL_STEPS_S`` on any wheel all three are scaled down together, so the base keeps its heading.
    """
    degps = []
    for angle in WHEEL_ANGLES_DEG:
        a = math.radians(angle - 90.0)
        linear = math.cos(a) * vx + math.sin(a) * vy + BASE_RADIUS_M * vyaw
        degps.append(math.degrees(linear / WHEEL_RADIUS_M))
    biggest = max(abs(d) * STEPS_A_DEGREE for d in degps)
    if biggest > MAX_WHEEL_STEPS_S:
        degps = [d * MAX_WHEEL_STEPS_S / biggest for d in degps]
    steps = [max(-0x7FFF, min(0x7FFF, int(round(d * STEPS_A_DEGREE)))) for d in degps]
    return dict(zip(WHEELS, steps, strict=True))


def read_calibration(path: Path, calibration_class: Any) -> tuple[dict[str, Any] | None, str]:
    try:
        with path.open("rb") as handle:
            data = handle.read(_CALIBRATION_READ_MAX + 1)
    except FileNotFoundError:
        return None, f"no calibration file at {path}"
    except OSError as exc:
        return None, f"the calibration file at {path} can't be read ({exc})"
    try:
        if len(data) > _CALIBRATION_READ_MAX:
            raise ValueError("it is too large")
        entries = json.loads(data)
        if not isinstance(entries, dict):
            raise ValueError("it is not one entry per motor")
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
            calibration[name] = calibration_class(**values)
    except (ValueError, KeyError, TypeError) as exc:
        return None, f"the calibration file at {path} is not a LeKiwi calibration: {exc}"
    return calibration, ""


def _motors(motor_class: Any, norm_modes: Any) -> dict[str, Any]:
    motors = {}
    for name, motor_id in MOTOR_IDS.items():
        if name == ARM_MOTORS[GRIPPER_MOTOR_NAME]:
            mode = norm_modes.RANGE_0_100
        elif name in WHEELS:
            mode = norm_modes.RANGE_M100_100
        else:
            mode = norm_modes.DEGREES
        motors[name] = motor_class(motor_id, "sts3215", mode)
    return motors


class _ArmBus:
    """The LeKiwi's bus as the SO-101 follower's code sees it: the six arm motors under their SO-101 names."""

    def __init__(self, bus: Any) -> None:
        self._bus = bus

    @property
    def is_connected(self) -> bool:
        return bool(self._bus.is_connected)

    def _names(self, motors: Sequence[str] | None) -> list[str]:
        return [ARM_MOTORS[name] for name in (_MOTORS if motors is None else motors)]

    def connect(self) -> None:
        self._bus.connect()

    def disconnect(self, disable_torque: bool = True) -> None:
        """Close the port. ``disable_torque`` turns the arm's torque off first, never the wheels'. The port closes even
        when that fails, as lerobot 0.7.1's own ``disconnect()`` does."""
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
        return {name: values[ARM_MOTORS[name]] for name in names}

    def write(self, data_name: str, motor: str, value: Any, *, normalize: bool = True, num_retry: int = 0) -> None:
        self._bus.write(data_name, ARM_MOTORS[motor], value, normalize=normalize, num_retry=num_retry)

    def enable_torque(self, motors: Sequence[str] | None = None, num_retry: int = 0) -> None:
        self._bus.enable_torque(self._names(motors), num_retry=num_retry)

    def disable_torque(self, motors: Sequence[str] | None = None, num_retry: int = 0) -> None:
        self._bus.disable_torque(self._names(motors), num_retry=num_retry)


class _LeKiwiDevice:
    """What the SO-101 follower's code drives (LeRobot's ``SOFollower`` there): the LeKiwi's arm on its bus."""

    def __init__(self, bus: Any, calibration_fpath: Path) -> None:
        self.lekiwi_bus = bus
        self.bus = _ArmBus(bus)
        self.cameras: dict[str, Any] = {}
        self.calibration_fpath = calibration_fpath
        # Read by the follower's disconnect, as LeRobot's config: False keeps the arm's torque on.
        self.config = types.SimpleNamespace(disable_torque_on_disconnect=True)

    @property
    def is_connected(self) -> bool:
        return bool(self.lekiwi_bus.is_connected)

    def get_observation(self) -> dict[str, float]:
        values = self.lekiwi_bus.sync_read("Present_Position", [ARM_MOTORS[n] for n in _MOTORS], num_retry=2)
        return {f"{name}.pos": values[ARM_MOTORS[name]] for name in _MOTORS}

    def send_action(self, action: Mapping[str, float]) -> dict[str, float]:
        goals = {ARM_MOTORS[key.removesuffix(".pos")]: float(value) for key, value in action.items()}
        if set(goals) != set(ARM_MOTORS.values()):
            raise ValueError("a LeKiwi arm goal names all six arm motors")
        self.lekiwi_bus.sync_write("Goal_Position", goals)
        return dict(action)

    def stop_wheels(self) -> None:
        self.lekiwi_bus.sync_write("Goal_Velocity", dict.fromkeys(WHEELS, 0), num_retry=STOP_RETRIES)

    def disconnect(self) -> None:
        """Stop the wheels, torque left on, before the arm's torque goes off and the port closes."""
        try:
            self.stop_wheels()
        finally:
            self.bus.disconnect(self.config.disable_torque_on_disconnect)


class _LeKiwiArm(SharedStopFollower):
    """The SO-101 follower's code on the LeKiwi's bus; its stop count and latch are the robot's."""

    def __init__(self, *, port: str, robot_id: str, calibrate_on_connect: bool,
                 max_relative_target: float | dict[str, float] | None, on_exit: OnExit, shared: SharedStops) -> None:
        super().__init__(shared=shared, arm=LEKIWI_ARM, port=port, robot_id=robot_id,
                         calibrate_on_connect=calibrate_on_connect, max_relative_target=max_relative_target,
                         on_exit=on_exit)

    @property
    def device(self) -> _LeKiwiDevice | None:
        return self._follower  # type: ignore[return-value]

    def _cache_calibration_path(self) -> Path:
        return _lerobot_calibration_root() / "robots" / "lekiwi" / f"{self._robot_id}.json"

    def _calibrate_command(self) -> str:
        """Cameras off: ``LeKiwiConfig`` opens ``/dev/video0`` and ``/dev/video2`` by default, which fails on a Mac and
        opens the computer's own cameras on Linux."""
        return (f"lerobot-calibrate --robot.type=lekiwi --robot.port={self._port} --robot.id={self._robot_id} "
                "--robot.cameras='{}'")

    def _do_connect(self) -> bool:
        self._teleop = None
        self._last_goal = None
        self._freeze_failure = None
        self.motors_unreachable = False
        try:
            from lerobot.motors import Motor, MotorCalibration, MotorNormMode, SerialMotorsBus
        except ImportError:
            logger.error("lerobot is not installed. " + install_hint("hf_so101"))
            return False
        path = self._cache_calibration_path()
        calibration, why = read_calibration(path, MotorCalibration)
        if calibration is None:
            logger.error(
                "LeKiwi: %s. Calibrate the LeKiwi once from a terminal with `%s`, then connect again. That command "
                "turns torque off on every motor first, so support the arm before you run it. The window's "
                "calibration is for one SO-101 arm only.", why, self._calibrate_command(),
            )
            return False
        bus = SerialMotorsBus(port=self._port, motors=_motors(Motor, MotorNormMode), calibration=calibration)
        device = _LeKiwiDevice(bus, path)
        self._follower = device  # type: ignore[assignment]

        notes: list[str] = []
        failure: Exception | None = None
        gripper: float | None = None
        how = ""
        with self._bus_lock:
            try:
                how = self._open_lekiwi(device, calibration, notes)
            except Exception as exc:  # noqa: BLE001 - reported below as a connection failure
                failure = exc
                _close_bus_quietly(device, "LeKiwi")
                self._follower = None
            else:
                try:
                    obs = device.get_observation()
                    gripper = float(obs[f"{GRIPPER_MOTOR_NAME}.pos"])
                    self._last_goal = _arm_units(obs)
                except Exception:  # noqa: BLE001
                    notes.append("LeKiwi: could not read the gripper's position: taken as open")
        self._last_commanded_gripper = GRIPPER_OPEN_LEROBOT if gripper is None else gripper

        for note in notes:
            logger.warning("%s", note)
        if failure is not None:
            if isinstance(failure, (SO101CalibrationError, LeKiwiSetupError)):
                logger.error("%s", failure)
            elif _port_was_busy(failure):
                logger.error("%s", _busy_text(failure, self._port))
            else:
                self.motors_unreachable = motors_silent(failure)
                logger.error("LeKiwi connect failed: %s", failure, exc_info=failure)
            return False
        if how == "holding":
            logger.info("LeKiwi: found the arm holding; taking over without letting go")
        logger.info("LeKiwi connected on %s (id=%s, %s)", self._port, self._robot_id, how)
        return True

    def _open_lekiwi(self, device: _LeKiwiDevice, calibration: Mapping[str, Any], notes: list[str]) -> str:
        """Open the bus and set the motors up; ``"configure"`` or ``"holding"``.

        A limp arm is set up as LeRobot 0.7.1's ``LeKiwi.configure()`` does, then holds where it is. With any arm
        motor's torque on, no setting is written: a motor in another mode is refused, after the wheels are stopped.
        """
        bus = device.lekiwi_bus
        _refuse_a_held_port(self._port)
        bus.connect()
        _lock_port(bus, self._port, "LeKiwi", warn=notes.append)
        torque = {name: int(value) != 0 for name, value in
                  bus.sync_read("Torque_Enable", list(ALL_MOTORS), normalize=False, num_retry=2).items()}
        if any(torque[ARM_MOTORS[name]] for name in _MOTORS):
            modes = bus.sync_read("Operating_Mode", list(ALL_MOTORS), normalize=False, num_retry=2)
            # A driver that died may have left the wheels turning: stop them before any refusal.
            turning = [wheel for wheel in WHEELS if int(modes[wheel]) == VELOCITY_MODE]
            if turning:
                bus.sync_write("Goal_Velocity", dict.fromkeys(turning, 0), num_retry=STOP_RETRIES)
            _check_modes(modes)
            device.stop_wheels()
            _hold_where_it_is(device.bus, {name: torque[ARM_MOTORS[name]] for name in _MOTORS})
            limp_wheels = [wheel for wheel in WHEELS if not torque[wheel]]
            if limp_wheels:
                bus.enable_torque(limp_wheels)
            return "holding"
        # A wheel holding in another mode than velocity is let go first: a mode is written with torque off.
        limp = [name for name in ALL_MOTORS if not torque[name]]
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
        if self._calibrate_on_connect and not bus.is_calibrated:
            notes.append(f"LeKiwi motors' stored calibration differs from {device.calibration_fpath}; writing the "
                         "file's calibration to the motors.")
            bus.write_calibration({name: calibration[name] for name in limp})
        for name in limp:
            _configure_motor(bus, name)
            if name in WHEELS:
                bus.write("Operating_Mode", name, VELOCITY_MODE)
                continue
            bus.write("Operating_Mode", name, POSITION_MODE)
            for register, value in ARM_GAINS.items():
                bus.write(register, name, value)
            if name == ARM_MOTORS[GRIPPER_MOTOR_NAME]:
                for register, value in GRIPPER_CAPS.items():
                    bus.write(register, name, value)
        arm = [ARM_MOTORS[n] for n in _MOTORS]
        present = bus.sync_read("Present_Position", arm, normalize=False, num_retry=2)
        for name in arm:
            bus.write("Goal_Position", name, present[name], normalize=False, num_retry=2)
        bus.sync_write("Goal_Velocity", dict.fromkeys(WHEELS, 0), num_retry=STOP_RETRIES)
        bus.enable_torque(limp)
        return "configure"


def _check_modes(modes: Mapping[str, Any]) -> None:
    for name in ALL_MOTORS:
        want = VELOCITY_MODE if name in WHEELS else POSITION_MODE
        if int(modes[name]) != want:
            raise LeKiwiSetupError(
                f"LeKiwi: {name}'s Operating_Mode reads {int(modes[name])}, not {want} "
                f"({'velocity' if want == VELOCITY_MODE else 'position'}). The arm holds with torque on, so no "
                "setting was changed (the wheels in velocity mode were sent zero speed): support the arm, switch the "
                "robot off and on, then connect again."
            )


def _configure_motor(bus: Any, name: str) -> None:
    """Set up one limp motor as LeRobot 0.7.1's ``configure_motors()`` does.

    Clearing bit 4 of Phase makes the STS3215 read its angle from 0 to 4095.
    """
    bus.write("Lock", name, 0)
    bus.write("Return_Delay_Time", name, 0)
    bus.write("Maximum_Acceleration", name, 254)
    bus.write("Acceleration", name, 254)
    phase = int(bus.read("Phase", name, normalize=False))
    if phase & 0x10:
        bus.write("Phase", name, phase & ~0x10)


def lekiwi_capabilities() -> dict[str, Any]:
    return {
        "dof": ARM_DOFS,
        **capability_limits(JOINT_LIMITS_RAD),
        "max_base_speed_m_s": MAX_BASE_SPEED_M_S,
        "max_vyaw_rad_s": MAX_VYAW_RAD_S,
    }


class LeKiwiAdapter(MobileArmRobot, HoldsAtStop):
    """LeKiwi, wired by USB: an SO-101 follower arm on a three-wheel omni base. Preview: not yet run on a real robot.

    ``robot_id`` names LeRobot's calibration file, ``robots/lekiwi/<id>.json``, made with ``lerobot-calibrate
    --robot.type=lekiwi``; connect refuses without it. The other settings are as on ``SO101FollowerAdapter``.
    ``navigate_to`` is open loop and timed, with no odometry. ``move_to_pose`` is in the arm's own base frame.
    """

    HOLD_NEEDS_THE_PROCESS: ClassVar[bool] = False
    CAPABILITIES: ClassVar[dict[str, Any]] = lekiwi_capabilities()
    DISCONNECT_TIMEOUT_S: float = SO101FollowerAdapter.DISCONNECT_TIMEOUT_S
    READY_TIMEOUT_S: float = SO101FollowerAdapter.READY_TIMEOUT_S

    def __init__(
        self,
        port: str,
        robot_id: str = "lerobot_lekiwi",
        *,
        calibrate_on_connect: bool = True,
        max_relative_target: float | dict[str, float] | None = None,
        on_exit: OnExit = "rest",
    ) -> None:
        super().__init__()
        self._arm = _LeKiwiArm(
            port=required_port(port, ROBOT_TYPE), robot_id=robot_id, calibrate_on_connect=calibrate_on_connect,
            max_relative_target=max_relative_target, on_exit=on_exit,
            shared=SharedStops(lambda: self._stops, lambda: self._latched),
        )
        self.exit_effect: str | None = None


    def _do_connect(self) -> bool:
        self.exit_effect = None
        return self._arm._do_connect()

    def _do_disconnect(self) -> None:
        """The arm ends as the SO-101 follower does; the wheels, already stopped, keep their torque on."""
        was_up = self._arm.device is not None
        self._arm._do_disconnect()
        if was_up:
            self.exit_effect = self._arm.exit_effect

    def is_connected(self) -> bool:
        return self._arm.is_connected()

    def get_joint_positions(self) -> list[float]:
        """The arm's five joints in radians (the gripper is not one)."""
        return self._arm.get_joint_positions()

    def get_telemetry(self) -> TelemetryFrame:
        return self._arm.get_telemetry()


    def _bus(self) -> Any:
        device = self._arm.device
        if device is None or not device.is_connected:
            return None
        return device

    def _do_move_base(self, vx: float, vy: float, vyaw: float) -> None:
        device = self._bus()
        if device is None:
            raise RuntimeError("LeKiwi is not connected. Call connect() first.")
        steps = wheel_steps(vx, vy, vyaw)
        with self._arm._bus_lock:
            device.lekiwi_bus.sync_write("Goal_Velocity", steps)

    def _do_stop_base(self) -> None:
        device = self._bus()
        if device is None:
            return
        with self._arm._bus_lock:
            device.stop_wheels()

    def _do_freeze_arm(self) -> None:
        self._arm.emergency_stop()


    def _arm_call(self, what: str, call: Any, *args: Any) -> bool:
        return self._arm_move(what, lambda stops: self._arm.since(stops, call, *args))

    def move_joints(self, joints: list[float], speed: float = 0.5) -> bool:
        """The arm's five joints, in radians, paced as on one SO-101."""
        return self._arm_call("move_joints", self._arm.move_joints, joints, speed)

    def move_to_home(self) -> bool:
        return self._arm_call("move_to_home", self._arm.move_to_home)

    def move_to_pose(self, position: tuple[float, float, float],
                     orientation: tuple[float, float, float, float] | None = None,
                     speed: float = _MOVE_DEFAULT_SPEED_MPS) -> bool:
        """As on one SO-101, in the arm's own base frame."""
        return self._arm_call("move_to_pose", self._arm.move_to_pose, position, orientation, speed)

    def get_end_effector_pose(self) -> tuple[np.ndarray, np.ndarray]:
        return self._arm.get_end_effector_pose()

    def gripper_open(self, width: float | None = None) -> bool:
        return self._arm_call("gripper_open", self._arm.gripper_open, width)

    def gripper_close(self, force: float = 10.0) -> bool:
        """Close the gripper. ``force`` is ignored: LeRobot exposes no force control on the STS3215.

        The torque cap is written only when the arm was found limp. On a LeKiwi found holding, no setting is written,
        so the gripper squeezes at whatever limits its servo already holds.
        """
        return self._arm_call("gripper_close", self._arm.gripper_close, force)

    def gripper_get_width(self) -> float:
        return self._arm.gripper_get_width()

    def send_teleop_action(self, arm_joints_rad: list[float], gripper_width: float) -> bool:
        """The arm's five joints and its gripper at once, as on one SO-101."""
        return self._arm_call("send_teleop_action", self._arm.send_teleop_action, arm_joints_rad, gripper_width)

    @property
    def cut_goals(self) -> int:
        return self._arm.cut_goals


__all__ = [
    "ALL_MOTORS", "ARM_MOTORS", "BASE_RADIUS_M", "MAX_BASE_SPEED_M_S", "MAX_VYAW_RAD_S", "MAX_WHEEL_STEPS_S",
    "MOTOR_IDS", "ROBOT_TYPE", "WHEELS", "WHEEL_ANGLES_DEG", "WHEEL_RADIUS_M", "LeKiwiAdapter", "LeKiwiSetupError",
    "lekiwi_capabilities", "read_calibration", "wheel_steps",
]

"""SO-101 leader adapter: the hand-moved SO-ARM101 teleop arm, driven through lerobot.

Reads always work: the encoders are live whatever the torque. Writes need torque on (``TorqueMode.HOLD`` or
``TorqueMode.TRACK``). The STS3215 has no torque control, so GRAVITY_COMP and FORCE_FEEDBACK are refused.
"""

from __future__ import annotations

import logging
import math
import shutil
import threading
import time
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from monorobot.hal import pacing
from monorobot.hal.adapters.hf_so101.follower import (
    _MOTORS,
    _MOVE_DEFAULT_SPEED_MPS,
    ARM_DOFS,
    ARM_MOTOR_NAMES,
    GRIPPER_CLOSED_LEROBOT,
    GRIPPER_MOTOR_NAME,
    GRIPPER_OPEN_LEROBOT,
    HOME_JOINT_POSITIONS_RAD,
    SO101,
    ArmModel,
    ConnectMode,
    OnExit,
    SO101CalibrationError,
    SO101FollowerAdapter,
    _arm_units,
    _busy_text,
    _cap_action,
    _close_bus_quietly,
    _GoalCuts,
    _hold_where_it_is,
    _lead_caps,
    _lerobot_calibration_root,
    _lock_port,
    _new_kinematics,
    _on_exit,
    _plan_move,
    _port_was_busy,
    _range_units_a_degree,
    _refuse_a_held_port,
    _RestPathBlocked,
    _stream_plan,
    _stream_to_rest,
    _stream_waypoints,
    _TelemetryExtra,
    _torque_on,
    _write_file_calibration,
    connect_mode_value,
    refuse_other_models_calibration,
    require_finite,
    rest_pose_value,
)
from monorobot.hal.base import (
    LeaderArm,
    TorqueMode,
    UnsupportedTorqueModeError,
    required_port,
)
from monorobot.hal.protocol import TelemetryFrame
from monorobot.install_hints import install_hint

logger = logging.getLogger(__name__)

_PACKAGED_DEFAULT_CALIBRATION = (
    Path(__file__).parent / "calibrations" / "leader_default.json"
)


class SO101LeaderAdapter(LeaderArm):
    """SO-ARM101 leader arm through lerobot's ``SOLeader``.

    ``robot_id`` names lerobot's calibration file, ``teleoperators/so_leader/<id>.json``; the calibration settings,
    ``on_exit`` and ``rest_pose_deg`` are as on ``SO101FollowerAdapter``, the last two in HOLD or TRACK only.
    ``initial_torque_mode`` is applied right after ``connect()``. ``connect_mode="configure"`` turns torque off for a
    moment (lerobot 0.7.1), so a held arm can sag; ``"attach"`` only opens the bus.
    """

    ARM: ClassVar[ArmModel] = SO101
    _calibration_refused: bool = False

    DISCONNECT_TIMEOUT_S: float = SO101FollowerAdapter.DISCONNECT_TIMEOUT_S
    # A first run imports torch through lerobot, and teleop starts two drivers at once.
    READY_TIMEOUT_S: float = 30.0
    RPC_TIMEOUT_S: float = SO101FollowerAdapter.RPC_TIMEOUT_S

    SUPPORTED_TORQUE_MODES = {
        TorqueMode.OFF,
        TorqueMode.HOLD,
        TorqueMode.TRACK,
    }

    def __init__(
        self,
        port: str,
        robot_id: str = "hf_so101_leader",
        *,
        calibrate_on_connect: bool = True,
        require_calibration: bool = True,
        calibration_path: str | Path | None = None,
        use_default_calibration: bool = False,
        use_degrees: bool = True,
        initial_torque_mode: TorqueMode | str = TorqueMode.OFF,
        on_exit: OnExit = "rest",
        connect_mode: ConnectMode = "configure",
        rest_pose_deg: list[float] | None = None,
    ) -> None:
        initial_torque_mode = self._supported_torque_mode(initial_torque_mode)

        super().__init__()
        self._on_exit = _on_exit(on_exit)
        self._connect_mode = connect_mode_value(connect_mode)
        self._rest_pose_deg = rest_pose_value(rest_pose_deg, self.ARM)
        if self._rest_pose_deg is not None and not use_degrees:
            logger.warning(
                "%s leader: rest_pose_deg needs use_degrees=True; folding to the default rest pose.", self.ARM.name,
            )
            self._rest_pose_deg = None
        self._port = required_port(port, self.ARM.leader_type)
        self._robot_id = robot_id
        self._calibrate_on_connect = calibrate_on_connect
        self._require_calibration = require_calibration
        self._calibration_path = Path(calibration_path) if calibration_path else None
        self._use_default_calibration = use_default_calibration
        self._use_degrees = use_degrees
        self._initial_torque_mode = initial_torque_mode

        self._leader = None  # type: ignore[assignment]
        self._torque_mode: TorqueMode = TorqueMode.OFF
        self._last_commanded_gripper: float = GRIPPER_OPEN_LEROBOT
        self._units_a_degree = np.ones(ARM_DOFS)
        self._arm_caps, _ = _lead_caps(None)
        self._last_cut_deg = 0.0
        self._cuts = _GoalCuts(f"{self.ARM.name} leader")
        # The target last asked for, not the goal sent once cut: a hand holding the leader cuts every goal.
        self._last_asked_goal: np.ndarray | None = None

        # Every bus transaction holds this lock, and nothing is logged at INFO or above while it is held.
        self._bus_lock = threading.RLock()

        # emergency_stop() calls so far: a move that sees it change sends nothing more.
        self._stop_count = 0

        self._kinematics: Any | None = None
        # placo keeps one joint state for FK and IK, so telemetry FK and move IK take turns.
        self._kin_lock = threading.Lock()

        self._telemetry_extra = _TelemetryExtra(f"{self.ARM.label} leader")
        self.exit_effect: str | None = None
        self._folded = False

    def _do_connect(self) -> bool:
        try:
            from lerobot.teleoperators.so_leader import SOLeader, SOLeaderTeleopConfig
        except ImportError:
            logger.error(
                "lerobot is not installed. " + install_hint("hf_so101")
            )
            return False

        if not self._resolve_calibration():
            if self._calibration_refused:
                return False
            if self._require_calibration:
                if self.ARM.leader_calibration is None:
                    logger.error(
                        "%s leader calibration file not found at %s. Fix one of:\n"
                        "  (a) Run `%s` for per-arm accuracy.\n"
                        "  (b) Pass calibration_path=... pointing at an existing JSON.\n"
                        "There is no packaged starter calibration for the %s leader.",
                        self.ARM.name, self._cache_calibration_path(), self._calibrate_command(), self.ARM.name,
                    )
                    return False
                logger.error(
                    "%s leader calibration file not found at %s. Fix one of:\n"
                    "  (a) Run `%s` for per-arm accuracy.\n"
                    "  (b) Pass calibration_path=... pointing at an existing JSON.\n"
                    "  (c) Pass use_default_calibration=True to seed from the "
                    "packaged starter (approximate).",
                    self.ARM.name,
                    self._cache_calibration_path(),
                    self._calibrate_command(),
                )
                return False

        config = SOLeaderTeleopConfig(
            port=self._port,
            id=self._robot_id,
            # lerobot's own default, given explicitly so it reads the file checked or seeded above.
            calibration_dir=self._cache_calibration_path().parent,
            use_degrees=self._use_degrees,
        )
        leader = SOLeader(config)
        # Nothing here calls lerobot's calibrate(), which prompts on stdin; this keeps it from ever doing so.
        leader.calibrate = self._calibrate_without_prompt
        self._leader = leader

        notes: list[str] = []
        failure: Exception | None = None
        gripper: float | None = None
        with self._bus_lock:
            try:
                self._open(leader, notes)
            except Exception as exc:  # noqa: BLE001 - reported below as a connection failure
                failure = exc
                _close_bus_quietly(leader, f"{self.ARM.name} leader")
                self._leader = None
            else:
                if not self._use_degrees:
                    self._units_a_degree = _range_units_a_degree(leader, warn=notes.append, name=self.ARM.name)
                # Every feedback action carries all six motors, so arm-only moves resend the gripper's last goal.
                try:
                    action = leader.get_action()
                    gripper = float(action[f"{GRIPPER_MOTOR_NAME}.pos"])
                    self._last_asked_goal = _arm_units(action)
                except Exception:  # noqa: BLE001
                    gripper = None
        self._last_commanded_gripper = GRIPPER_OPEN_LEROBOT if gripper is None else gripper

        for note in notes:
            logger.warning("%s", note)
        if failure is not None:
            if isinstance(failure, SO101CalibrationError):
                logger.error("%s", failure)
            elif _port_was_busy(failure):
                logger.error("%s", _busy_text(failure, self._port))
            else:
                logger.error("%s leader connect failed: %s", self.ARM.name, failure, exc_info=failure)
            return False

        # configure() leaves torque disabled, which matches OFF; attach leaves it as it was.
        if not self.set_torque_mode(self._initial_torque_mode):
            logger.warning(
                "Could not apply initial torque mode %s; leader is in %s.",
                self._initial_torque_mode.value,
                self._torque_mode.value,
            )

        logger.info(
            "%s leader connected on %s (id=%s, torque_mode=%s, %s)",
            self.ARM.name,
            self._port,
            self._robot_id,
            self._torque_mode.value,
            self._connect_mode,
        )
        return True

    def _open(self, leader: Any, notes: list[str]) -> None:
        """lerobot 0.7.1's ``SOLeader.connect()`` steps; with ``connect_mode="attach"`` only the first, the bus."""
        bus = leader.bus
        _refuse_a_held_port(self._port)
        bus.connect()
        _lock_port(bus, self._port, f"{self.ARM.name} leader", warn=notes.append)
        if self._connect_mode == "attach":
            return
        if self._calibrate_on_connect and not leader.is_calibrated:
            _write_file_calibration(leader, f"{self.ARM.name} leader", self._calibrate_command(), warn=notes.append)
        leader.configure()

    def _do_disconnect(self) -> None:
        # Outside the bus lock: the move to rest takes it per waypoint, so a stop gets through.
        finished = self.is_connected()
        keep_torque = self._finish_for_exit() if finished else False
        failure: Exception | None = None
        with self._bus_lock:
            if self._leader is None:
                return
            # Under the bus lock a stop's torque-off takes: a stop since the fold has let go of the arm.
            keep_torque = keep_torque and self._torque_mode != TorqueMode.OFF
            try:
                if self._leader.is_connected and keep_torque:
                    # lerobot's SOLeader.disconnect() always turns torque off first.
                    self._leader.bus.disconnect(disable_torque=False)
                else:
                    if self._leader.is_connected and self._torque_mode != TorqueMode.OFF:
                        self._leader.disable_torque()
                        self._torque_mode = TorqueMode.OFF
                    if self._leader.is_connected:
                        self._leader.disconnect()
            except Exception as exc:  # noqa: BLE001
                failure = exc
            finally:
                self._leader = None
                self._last_asked_goal = None
            if finished:
                # "rest" and "release" say torque is off, so they are set only once it was written.
                if keep_torque:
                    self.exit_effect = "hold"
                elif self._torque_mode == TorqueMode.OFF:
                    self.exit_effect = "rest" if self._folded else "release"
        if failure is not None:
            logger.warning("%s leader disconnect raised: %s", self.ARM.name, failure)

    def _finish_for_exit(self) -> bool:
        """Do what ``on_exit`` asks before the port closes; True to keep torque on through the disconnect."""
        if self._torque_mode == TorqueMode.OFF or self._on_exit == "release":
            return False
        if self._on_exit == "hold":
            logger.info("%s leader holds its pose with torque on (on_exit='hold').", self.ARM.name)
            return True
        try:
            if self._move_to_rest():
                self._folded = True
                logger.info("%s leader at rest; turning torque off.", self.ARM.name)
                return False
        except _RestPathBlocked as exc:
            logger.warning("%s, so the arm holds where it is, with torque on.", exc)
            return True
        except Exception:  # noqa: BLE001
            logger.exception("%s leader: the move to rest failed; holding with torque on.", self.ARM.name)
            return self._torque_mode != TorqueMode.OFF
        if self._torque_mode == TorqueMode.OFF:
            return False    # an emergency stop cut in, and it has turned torque off already
        logger.warning(
            "%s leader: the arm is not at rest (blocked, or too slow), so it holds where it is, with "
            "torque on, instead of letting go short of rest.", self.ARM.name,
        )
        return True

    def _move_to_rest(self) -> bool:
        """Fold the arm slowly to the rest pose; True only with every joint measured at rest.

        Short of rest, the goal is set where the arm is, so it holds without pushing on.
        """
        stop_count = self._stop_count
        folded = _stream_to_rest(
            np.array(self.get_joint_positions(), dtype=float),
            self._use_degrees,
            send=lambda q: self._send_move_goal(q, stop_count),
            read_joints=self.get_joint_positions,
            stopped=lambda: self._stop_count != stop_count,
            label=f"{self.ARM.label} leader",
            get_kinematics=self._get_kinematics,
            kin_lock=self._kin_lock,
            rest_pose_deg=self._rest_pose_deg,
            cut=lambda: self._last_cut_deg,
            units_a_degree=self._units_a_degree,
            arm=self.ARM,
        )
        if not folded and self._stop_count == stop_count:
            self._hold_here(stop_count)
        return folded

    def _hold_here(self, stop_count: int) -> None:
        try:
            self._send_move_goal(np.array(self.get_joint_positions(), dtype=float), stop_count)
        except Exception as exc:  # noqa: BLE001 - it holds its last goal instead
            logger.warning(
                "%s leader: could not set the arm's goal where it is (%s); it holds its last goal.", self.ARM.name, exc,
            )

    def is_connected(self) -> bool:
        leader = self._leader
        return leader is not None and bool(leader.is_connected)

    def emergency_stop(self) -> None:
        """Cut torque and switch to OFF, handing the arm back to the person. A running call sends nothing more."""
        self._stop_count += 1  # before waiting for the bus, so a running move sees it at once
        failure: Exception | None = None
        with self._bus_lock:
            if not self.is_connected():
                return
            try:
                self._leader.disable_torque()
                self._torque_mode = TorqueMode.OFF
                self._last_asked_goal, self._last_cut_deg = None, 0.0
            except Exception as exc:  # noqa: BLE001
                failure = exc
        if failure is None:
            logger.warning("%s leader emergency stop: torque disabled", self.ARM.name)
        else:
            logger.error("%s leader emergency_stop failed: %s", self.ARM.name, failure, exc_info=failure)

    @property
    def torque_mode(self) -> TorqueMode:
        return self._torque_mode

    @classmethod
    def _supported_torque_mode(cls, mode: TorqueMode | str) -> TorqueMode:
        supported = sorted(m.value for m in cls.SUPPORTED_TORQUE_MODES)
        try:
            mode = TorqueMode(mode)
        except ValueError as exc:
            raise UnsupportedTorqueModeError(
                f"Unknown torque mode {mode!r}. Supported: {supported}."
            ) from exc
        if mode not in cls.SUPPORTED_TORQUE_MODES:
            raise UnsupportedTorqueModeError(
                f"{cls.ARM.name} leader does not support {mode.value}. Supported: {supported}."
            )
        return mode

    def set_torque_mode(self, mode: TorqueMode | str) -> bool:
        """Switch torque mode.

        HOLD and TRACK first set each limp motor's goal where it is, or torque coming on drives it to an old goal at
        full speed.
        """
        mode = self._supported_torque_mode(mode)
        self._require_connected()

        try:
            with self._bus_lock:
                if mode == TorqueMode.OFF:
                    self._leader.disable_torque()
                    self._last_asked_goal, self._last_cut_deg = None, 0.0
                elif mode in (TorqueMode.HOLD, TorqueMode.TRACK):
                    _hold_where_it_is(self._leader.bus, _torque_on(self._leader.bus))
                self._torque_mode = mode
            if mode == TorqueMode.TRACK:
                logger.warning(
                    "%s leader in TRACK mode: STS3215 servos are low-torque; "
                    "DAgger intervention feedback will be soft. For firm bilateral "
                    "feedback, use an active leader such as the YAM Pro.", self.ARM.name,
                )
            logger.info("%s leader torque_mode → %s", self.ARM.name, mode.value)
            return True
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to set torque mode %s: %s", mode.value, exc)
            return False

    def get_joint_positions(self) -> list[float]:
        """The 5 arm joint positions in radians, gripper excluded."""
        action = self._read()
        return [self._from_lerobot(float(action[f"{name}.pos"])) for name in ARM_MOTOR_NAMES]

    def get_telemetry(self) -> TelemetryFrame:
        """About once a second the frame carries ``extra`` (``supply_v``, ``max_temp_c``)."""
        action = self._read()
        extra = self._telemetry_extra.due(self._bus_lock, self._leader)
        joint_positions = [self._from_lerobot(float(action[f"{n}.pos"])) for n in ARM_MOTOR_NAMES]
        gripper_open_frac = float(action[f"{GRIPPER_MOTOR_NAME}.pos"]) / GRIPPER_OPEN_LEROBOT
        gripper_normalised = 1.0 - gripper_open_frac  # protocol: 0=open, 1=closed

        try:
            from monorobot.hal.kinematics import xyz_quat_from_pose
            T = self._fk(joint_positions)
            pos, quat = xyz_quat_from_pose(T)
            pose_field = [*pos.tolist(), *quat.tolist()]
        except Exception as exc:  # noqa: BLE001
            logger.debug("%s leader telemetry FK unavailable, using identity: %s", self.ARM.label, exc)
            pose_field = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]

        return TelemetryFrame(
            ts=time.time(),
            robot=self.ARM.leader_type,
            joints=joint_positions,
            pose=pose_field,
            gripper=gripper_normalised,
            is_moving=False,
            extra=extra,
        )

    def gripper_get_width(self) -> float:
        """Gripper opening, 0.0 closed to 1.0 fully open."""
        action = self._read()
        return float(action[f"{GRIPPER_MOTOR_NAME}.pos"]) / GRIPPER_OPEN_LEROBOT

    def move_joints(self, joints: list[float], speed: float = 0.5) -> bool:
        """Move the 5 arm joints (radians), in HOLD or TRACK only; the gripper stays put.

        A target more than 3 degrees away is paced as on the follower; a nearer one is one goal, sent once, so a hand
        holding the leader back never holds up a TRACK stream. False on a stop or an arm that can't follow.
        """
        stop_count = self._stop_count
        self._require_connected()
        self._require_position_control_mode()
        if len(joints) != ARM_DOFS:
            raise ValueError(
                f"move_joints expects {ARM_DOFS} arm joint values, got {len(joints)}"
            )
        require_finite(joints, "move_joints: joints")
        goal = np.array([self._to_lerobot(float(value)) for value in joints])
        start = self._last_asked_goal if self._last_asked_goal is not None else _arm_units(self._read())
        plan = pacing.waypoints(start, goal, speed)
        if len(plan) == 1:
            # No stop_count here: a stop turns torque off, so a goal after it raises.
            return self._write(self._arm_action(plan[0]))

        def send(q: np.ndarray) -> bool:
            return self._write(self._arm_action(q), stop_count)

        label = f"{self.ARM.label} leader"
        if _stream_waypoints(plan, 1.0 / pacing.RATE_HZ, send, label, "move_joints", lambda: self._last_cut_deg):
            return True
        self._last_asked_goal = None
        return False

    def move_to_home(self) -> bool:
        return self.move_joints(HOME_JOINT_POSITIONS_RAD)

    def move_to_pose(
        self,
        position: tuple[float, float, float],
        orientation: tuple[float, float, float, float] | None = None,
        speed: float = _MOVE_DEFAULT_SPEED_MPS,
    ) -> bool:
        """As ``SO101FollowerAdapter.move_to_pose``, in HOLD or TRACK only."""
        self._require_connected()
        self._require_position_control_mode()
        stop_count = self._stop_count

        kin = self._get_kinematics()
        q_current = np.array(self.get_joint_positions(), dtype=float)
        planned = _plan_move(kin, self._kin_lock, q_current, position, orientation, speed, f"{self.ARM.label} leader")
        if planned is None:
            return False
        plan, waypoint_period_s = planned

        return _stream_plan(
            plan,
            waypoint_period_s,
            send=lambda q: self._send_move_goal(q, stop_count),
            read_joints=self.get_joint_positions,
            stopped=lambda: self._stop_count != stop_count,
            label=f"{self.ARM.label} leader",
            cut=lambda: self._last_cut_deg,
        )

    def get_end_effector_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """``(xyz_m, quat_xyzw)`` of the tip in the base frame, in every torque mode.

        Raises ``KinematicsExtraNotInstalled`` without the ``hf_so101_ik`` extra.
        """
        from monorobot.hal.kinematics import xyz_quat_from_pose

        self._require_connected()
        self._get_kinematics()  # the install hint comes before any bus read
        return xyz_quat_from_pose(self._fk(self.get_joint_positions()))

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
        return self._set_gripper(GRIPPER_OPEN_LEROBOT)

    def gripper_close(self, force: float = 10.0) -> bool:
        return self._set_gripper(GRIPPER_CLOSED_LEROBOT)

    @property
    def cut_goals(self) -> int:
        return self._cuts.count

    def _set_gripper(self, lerobot_value: float) -> bool:
        self._require_connected()
        self._require_position_control_mode()
        with self._bus_lock:  # read and write as one step
            action = self._read()
            goals: dict[str, float] = {
                f"{name}.pos": float(action[f"{name}.pos"]) for name in ARM_MOTOR_NAMES
            }
            goals[f"{GRIPPER_MOTOR_NAME}.pos"] = lerobot_value
            present = {name: float(action[f"{name}.pos"]) for name in _MOTORS}
            _, note = self._write_locked(goals, None, present)
        if note is not None:
            logger.warning("%s", note)
        return True

    def _arm_action(self, arm_units: np.ndarray) -> dict[str, float]:
        action = {f"{name}.pos": float(arm_units[i]) for i, name in enumerate(ARM_MOTOR_NAMES)}
        action[f"{GRIPPER_MOTOR_NAME}.pos"] = self._last_commanded_gripper
        return action

    def _send_move_goal(self, q: np.ndarray, stop_count: int) -> bool:
        return self._write(self._arm_action(np.array([self._to_lerobot(float(v)) for v in q])), stop_count)

    def _read(self) -> dict[str, float]:
        with self._bus_lock:
            self._require_connected()
            return self._leader.get_action()

    def _write(self, goals: dict[str, float], stop_count: int | None = None) -> bool:
        """Read where the motors are, then write the goal (all six motors), as one bus step.

        Each arm joint is cut to ``pacing.MAX_LEAD_DEG`` from where it is. With ``stop_count``, False and nothing sent
        after a stop.
        """
        with self._bus_lock:
            sent, note = self._write_locked(goals, stop_count)
        if note is not None:
            logger.warning("%s", note)
        return sent

    def _write_locked(
        self, goals: dict[str, float], stop_count: int | None, present: dict[str, float] | None = None,
    ) -> tuple[bool, str | None]:
        require_finite(list(goals.values()), f"{self.ARM.name} leader goal")
        # Checked and sent as one bus step, so no goal goes out after a stop cuts torque.
        if stop_count is not None and self._stop_count != stop_count:
            return False, None
        self._require_connected()
        # Again under the lock: no goal may follow a stop's torque cut on another thread.
        self._require_position_control_mode()
        if present is None:
            present = self._leader.bus.sync_read("Present_Position", list(_MOTORS), num_retry=2)
        safe, self._last_cut_deg, away, most = _cap_action(goals, present, self._arm_caps, None, self._units_a_degree)
        self._leader.send_feedback(safe)
        self._last_commanded_gripper = float(safe[f"{GRIPPER_MOTOR_NAME}.pos"])
        self._last_asked_goal = _arm_units(goals)
        if self._last_cut_deg <= 0.0:
            return True, None
        return True, self._cuts.note(away, most)

    def _calibrate_without_prompt(self) -> None:
        """Replaces lerobot's ``calibrate()`` on the SOLeader; see ``_write_file_calibration``."""
        _write_file_calibration(self._leader, f"{self.ARM.name} leader", self._calibrate_command())

    def _calibrate_command(self) -> str:
        # lerobot registers the arm as so101_leader (so100_leader); hf_so101_leader is only monorobot's name.
        return (
            f"lerobot-calibrate --teleop.type={self.ARM.lerobot_leader} "
            f"--teleop.port={self._port} --teleop.id={self._robot_id}"
        )

    def _require_connected(self) -> None:
        if not self.is_connected():
            raise RuntimeError(f"{self.ARM.name} leader is not connected. Call connect() first.")

    def _from_lerobot(self, value: float) -> float:
        return math.radians(value) if self._use_degrees else value

    def _to_lerobot(self, value: float) -> float:
        return math.degrees(value) if self._use_degrees else value

    def _cache_calibration_path(self) -> Path:
        return _lerobot_calibration_root() / "teleoperators" / "so_leader" / f"{self._robot_id}.json"

    def _resolve_calibration(self) -> bool:
        """As the follower: the existing cache file, then calibration_path, then the packaged default."""
        target = self._cache_calibration_path()
        self._calibration_refused = False
        if target.exists():
            if refuse_other_models_calibration(target, self.ARM, f"{self.ARM.name} leader", self._calibrate_command()):
                self._calibration_refused = True
                return False
            logger.info("%s leader using existing calibration at %s", self.ARM.name, target)
            return True

        target.parent.mkdir(parents=True, exist_ok=True)

        if self._calibration_path is not None:
            if not self._calibration_path.exists():
                logger.error(
                    "calibration_path=%s does not exist", self._calibration_path
                )
                return False
            shutil.copyfile(self._calibration_path, target)
            logger.info(
                "%s leader copied calibration from %s → %s",
                self.ARM.name,
                self._calibration_path,
                target,
            )
            return True

        packaged = self.ARM.leader_calibration
        if self._use_default_calibration and packaged is not None and packaged.exists():
            shutil.copyfile(packaged, target)
            logger.warning(
                "%s leader seeded calibration from packaged default (%s → %s). "
                "APPROXIMATE calibration: motion works but may drift a few degrees. "
                "For accuracy, run `%s` and type c at its first prompt.",
                self.ARM.name,
                packaged,
                target,
                self._calibrate_command(),
            )
            return True

        return False

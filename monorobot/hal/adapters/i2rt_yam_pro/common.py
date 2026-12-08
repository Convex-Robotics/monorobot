"""Shared implementation of the I2RT YAM Pro leader and follower adapters.

Only the I2RT SDK pinned at revision cbe48976 is supported. Opening it enables the motors, and a
linear gripper calibrates by moving, so constructors and imports never touch hardware.
"""

from __future__ import annotations

import inspect
import logging
import math
import threading
import time
from contextlib import contextmanager
from typing import Any

import numpy as np

from monorobot.hal.protocol import TelemetryFrame

logger = logging.getLogger(__name__)

ARM_DOFS = 6
GRIPPER_INDEX = 6
# Nominal joint limits (rad) of the pinned I2RT factory, without the SDK's extra command buffer.
YAM_PRO_JOINT_LIMITS = np.array([
    [-2.617, 3.13], [0.0, 3.65], [0.0, 3.13],
    [-1.57, 1.57], [-1.57, 1.57], [-2.09, 2.09],
])
HOME_JOINT_POSITIONS = np.array([0.0, 0.0, 0.0, 1.57, 0.0, 0.0])
ACTIVE_GRIPPERS = {"linear_3507", "linear_4310", "crank_4310"}
JOINT_SPEED_CEILING_RAD_S = 0.5
MIN_MOVE_S = 0.02
STREAM_HZ = 50
STREAM_PERIOD_S = 0.02
CARTESIAN_STEP_M = 0.005
CARTESIAN_STEP_RAD = 0.05


class YAMCommon:
    ROBOT_NAME = "i2rt_yam_pro_follower"
    IS_LEADER = False
    CAPABILITIES: dict[str, Any] = {
        "kind": "arm", "dof": ARM_DOFS, "has_gripper": True,
        "position_feedback": True,
        "joint_limits_lo": YAM_PRO_JOINT_LIMITS[:, 0].tolist(),
        "joint_limits_hi": YAM_PRO_JOINT_LIMITS[:, 1].tolist(),
        "extras": {"transport": "socketcan", "sdk_revision": "cbe48976"},
    }

    def __init__(
        self, *, channel: str, gripper_type: str,
        allow_gripper_calibration: bool = False,
        zero_gravity_mode: bool = False,
        max_relative_target: float = 0.1,
        home_joints: list[float] | None = None,
        sim: bool = False,
        arm_type: str | None = None,
    ) -> None:
        super().__init__()
        for name, value in (
            ("allow_gripper_calibration", allow_gripper_calibration),
            ("zero_gravity_mode", zero_gravity_mode),
        ):
            if type(value) is not bool:
                raise ValueError(f"{name} must be a bool (True or False)")
        if not isinstance(channel, str) or not channel.strip():
            raise ValueError("channel must be a non-empty CAN interface name: none is ever guessed")
        if gripper_type not in ACTIVE_GRIPPERS | {"yam_teaching_handle"}:
            raise ValueError(f"Unsupported YAM gripper_type: {gripper_type!r}")
        if not math.isfinite(max_relative_target) or max_relative_target <= 0:
            raise ValueError("max_relative_target must be finite and positive (radians)")
        self._channel = channel
        self._gripper_type_name = gripper_type
        self._allow_gripper_calibration = allow_gripper_calibration
        self._zero_gravity_mode = zero_gravity_mode
        self._max_relative_target = max_relative_target
        self._sim = sim
        self._arm_type = arm_type
        self._has_motor_gripper = gripper_type in ACTIVE_GRIPPERS
        self._home = self._validate_joints(
            HOME_JOINT_POSITIONS if home_joints is None else home_joints
        )
        self._robot: Any = None
        self._connected = False
        self._lock = threading.RLock()
        self._trajectory_lock = threading.Lock()
        self._stopped = threading.Event()
        self._motion_generation = 0
        self._last_target: np.ndarray | None = None
        self._kin: Any = None
        self._model: Any = None
        self._pose_warning_logged = False

    @staticmethod
    def _validate_joints(joints: Any) -> np.ndarray:
        values = np.asarray(joints, dtype=float)
        if values.shape != (ARM_DOFS,) or not np.all(np.isfinite(values)):
            raise ValueError("Expected exactly six finite arm joint angles in radians")
        if np.any(values < YAM_PRO_JOINT_LIMITS[:, 0]) or np.any(
            values > YAM_PRO_JOINT_LIMITS[:, 1]
        ):
            raise ValueError("Joint target exceeds the configured YAM limits")
        return values.copy()

    @staticmethod
    def _validate_width(width: float) -> float:
        width = float(width)
        if not math.isfinite(width) or not 0.0 <= width <= 1.0:
            raise ValueError("gripper width must be finite and in [0, 1]")
        return width

    def _do_connect(self) -> bool:
        if self.is_connected():
            return True
        try:
            if self._robot is not None:
                self._do_disconnect()
            from i2rt.robots.get_robot import get_yam_robot
            from i2rt.robots.utils import GripperType

            gripper = GripperType.from_string_name(self._gripper_type_name)
            if (self._gripper_type_name.startswith("linear_")
                    and not self._allow_gripper_calibration and not self._sim):
                raise RuntimeError(
                    "This I2RT linear gripper calibrates by moving on connect. "
                    "Clear its travel and explicitly set allow_gripper_calibration=True."
                )
            params = inspect.signature(get_yam_robot).parameters
            kwargs: dict[str, Any] = {
                "channel": self._channel, "gripper_type": gripper,
                # With False the SDK immediately commands the measured pose clipped to its limits.
                "zero_gravity_mode": True,
            }
            if "arm_type" in params:
                from monorobot.install_hints import missing

                why = "This adapter supports only the YAM models of the pinned I2RT SDK"
                raise RuntimeError(missing(
                    "i2rt_yam_pro", why=why, end=".",
                    checkout=f"{why}. Install the pinned SDK in a copy of monorobot's source "
                             "(uv sync --extra i2rt_yam_pro --group i2rt_yam_pro); newer arm_type factories need "
                             "separate model and hardware validation."))
            elif self._arm_type is not None:
                raise ValueError("The legacy I2RT SDK does not accept arm_type")
            if self._sim:
                if "sim" not in params:
                    raise RuntimeError("The pinned legacy I2RT factory has no sim backend")
                kwargs["sim"] = True
            logger.warning(
                "Opening powered YAM %s on %s (%s)%s",
                "leader" if self.IS_LEADER else "follower", self._channel,
                self._gripper_type_name,
                "; gripper calibration permitted" if self._allow_gripper_calibration else "",
            )
            if self._gripper_type_name.startswith("linear_"):
                logger.warning(
                    "I2RT linear-gripper calibration does not position-hold the arm. "
                    "Arm joints can move during startup; physical forearm/wrist "
                    "support is required as well as clear gripper travel."
                )
            self._robot = get_yam_robot(**kwargs)
            self._connected = True
            self._stopped.clear()
            self._last_target = self._read_full_positions()
            self._after_connect()
            return True
        except BaseException as exc:
            logger.exception("YAM connection failed on %s", self._channel)
            try:
                self._do_disconnect()
            except Exception:
                logger.exception("YAM cleanup after failed connection also failed")
            if not isinstance(exc, Exception):
                raise
            return False

    def _after_connect(self) -> None:
        if not self._zero_gravity_mode:
            self._command_guarded_hold()

    def _do_disconnect(self) -> None:
        self._stopped.set()
        with self._lock:
            self._motion_generation += 1
            robot, self._robot = self._robot, None
            self._connected = False
            self._last_target = None
            self._kin = self._model = None
            if robot is not None:
                robot.close()

    def is_connected(self) -> bool:
        if not self._connected or self._robot is None:
            return False
        chain = getattr(self._robot, "motor_chain", None)
        server = getattr(self._robot, "_server_thread", None)
        stopped = getattr(self._robot, "_stop_event", None)
        return (
            bool(getattr(chain, "running", True))
            and (server is None or server.is_alive())
            and (stopped is None or not stopped.is_set())
        )

    def _ensure_connected(self) -> None:
        if not self.is_connected():
            raise RuntimeError("YAM is not connected; call connect() first")

    def _require_motion_allowed(self) -> None:
        self._ensure_connected()
        if self._stopped.is_set():
            raise RuntimeError("YAM is stopped; call reset_emergency_stop() to re-arm")

    def _read_full_positions(self) -> np.ndarray:
        self._ensure_connected()
        q = np.asarray(self._robot.get_joint_pos(), dtype=float).copy()
        expected = ARM_DOFS + int(self._has_motor_gripper)
        if q.shape != (expected,) or not np.all(np.isfinite(q)):
            raise RuntimeError(f"Invalid YAM state: expected {expected} finite joint values")
        return q

    def get_joint_positions(self) -> list[float]:
        with self._lock:
            return self._read_full_positions()[:ARM_DOFS].tolist()

    def gripper_get_width(self) -> float:
        with self._lock:
            self._ensure_connected()
            if self._has_motor_gripper:
                return self._validate_width(self._read_full_positions()[GRIPPER_INDEX])
            chain = self._robot.motor_chain
            getter = getattr(chain, "get_same_bus_device_states", None)
            states = getter() if callable(getter) else chain.same_bus_device_states
            if not states:
                raise RuntimeError("YAM teaching-handle encoder has not reported a state")
            # Same mapping as I2RT's leader example: opening = 1 - handle position.
            return self._validate_width(1.0 - float(states[0].position))

    def _send_trajectory_step(self, target: np.ndarray, generation: int) -> bool:
        with self._lock:
            if generation != self._motion_generation or self._stopped.is_set():
                return False
            self._require_motion_allowed()
            self._command_target(target)
            return True

    def _send_direct_target(self, target: np.ndarray) -> None:
        with self._lock:
            self._require_motion_allowed()
            if self._trajectory_lock.locked():
                raise RuntimeError("A YAM trajectory is already in progress")
            self._command_target(target)

    def _command_target(self, target: np.ndarray) -> None:
        self._validate_sdk_target(target)
        self._robot.command_joint_pos(target.copy())
        self._last_target = target.copy()

    def _command_guarded_hold(self) -> np.ndarray:
        """Hold the measured position. The SDK clamps targets, so a clamped hold would move an idle arm."""
        target = self._read_full_positions()
        self._validate_sdk_target(target, context="HOLD unavailable")
        self._robot.command_joint_pos(target.copy())
        self._last_target = target.copy()
        return target

    def _validate_sdk_target(
        self, target: np.ndarray, *, context: str = "Position command refused",
    ) -> None:
        """Reject a target the SDK would silently clip.

        Reads the SDK's private ``_joint_limits``, valid only for the pinned revision.
        """
        expected = ARM_DOFS + int(self._has_motor_gripper)
        if target.shape != (expected,) or not np.all(np.isfinite(target)):
            raise RuntimeError(f"{context}: expected {expected} finite joint values")
        limits = np.asarray(getattr(self._robot, "_joint_limits", None), dtype=float)
        if (limits.shape != (ARM_DOFS, 2) or not np.all(np.isfinite(limits))
                or np.any(limits[:, 0] >= limits[:, 1])):
            raise RuntimeError(f"{context}: SDK command joint limits are invalid or missing")
        for index, value in enumerate(target[:ARM_DOFS]):
            lo, hi = limits[index]
            if not lo <= value <= hi:
                raise RuntimeError(
                    f"{context}: joint {index + 1} measured {value:.5f} rad "
                    f"outside SDK command limits [{lo:.5f}, {hi:.5f}]; "
                    "refusing a clamped position target"
                )
        if self._has_motor_gripper and not 0.0 <= target[GRIPPER_INDEX] <= 1.0:
            raise RuntimeError(f"{context}: measured gripper opening is outside [0, 1]")

    def _enter_gravity_idle(self) -> None:
        """Cancel position tracking without erasing the factory's cached gains."""
        self._ensure_connected()
        count = ARM_DOFS + int(self._has_motor_gripper)
        self._robot.command_joint_state({
            "pos": np.zeros(count), "vel": np.zeros(count),
            "kp": np.zeros(count), "kd": np.zeros(count),
        })
        self._last_target = None
        self._on_gravity_idle()

    def _on_gravity_idle(self) -> None:
        pass

    def emergency_stop(self) -> None:
        """Latch commands and hold the measured position under power.

        This is not a physical power stop: it needs a working CAN link, and power loss does not hold
        the arm. If the hold would be clamped, falls back to gravity compensation and raises.
        Safe to call from another thread during a trajectory, which then returns False.
        """
        self._stopped.set()
        if self._robot is None:
            return
        with self._lock:
            # Set again under the lock: a concurrent reset may have cleared the first set.
            self._stopped.set()
            self._motion_generation += 1
            try:
                self._command_guarded_hold()
            except Exception:
                try:
                    self._enter_gravity_idle()
                except Exception:
                    logger.exception("YAM powered hold and gravity-idle fallback failed")
                raise

    def reset_emergency_stop(self) -> bool:
        """Re-arm at the measured pose, without replaying old targets."""
        with self._lock:
            self._ensure_connected()
            self._command_guarded_hold()
            self._motion_generation += 1
            self._stopped.clear()
        return True

    def is_stopped(self) -> bool:
        return self._stopped.is_set()

    def move_joints(
        self, joints: list[float], speed: float = 0.5,
        duration_s: float | None = None,
    ) -> bool:
        with self._trajectory():
            return self._move_joints(joints, speed, duration_s)

    @contextmanager
    def _trajectory(self):
        # The SDK IK object is mutable, so one trajectory at a time. Stop and mode changes take only
        # _lock and never wait for a trajectory.
        if not self._trajectory_lock.acquire(blocking=False):
            raise RuntimeError("A YAM trajectory is already in progress")
        try:
            yield
        finally:
            self._trajectory_lock.release()

    def _move_joints(self, joints, speed, duration_s) -> bool:
        target_arm = self._validate_joints(joints)
        if not math.isfinite(speed) or not 0.0 < speed <= 1.0:
            raise ValueError("speed must be finite and in (0, 1]")
        self._require_motion_allowed()
        with self._lock:
            start = self._read_full_positions()
            self._validate_sdk_target(start)
            generation = self._motion_generation
            target = start.copy()
            target[:ARM_DOFS] = target_arm
            if self._has_motor_gripper and self._last_target is not None:
                target[GRIPPER_INDEX] = self._last_target[GRIPPER_INDEX]
            self._validate_sdk_target(target)
        minimum = max(
            MIN_MOVE_S,
            float(np.max(np.abs(target_arm - start[:ARM_DOFS]))) / (JOINT_SPEED_CEILING_RAD_S * speed),
        )
        if duration_s is None:
            duration_s = minimum
        elif not math.isfinite(duration_s) or duration_s < minimum:
            raise ValueError(f"duration_s must be at least {minimum:.3f}s for this move")
        return self._stream_joint_path(start, [target], [duration_s], generation)

    def _stream_joint_path(self, start, targets, durations, generation) -> bool:
        """Stream segments at STREAM_HZ at most, with no catch-up bursts."""
        for target, duration in zip(targets, durations, strict=True):
            steps = max(1, math.ceil(duration * STREAM_HZ))
            for i in range(1, steps + 1):
                if self._stopped.is_set():
                    return False
                tick = time.monotonic()
                if not self._send_trajectory_step(start + (target - start) * (i / steps), generation):
                    return False
                remaining = tick + STREAM_PERIOD_S - time.monotonic()
                if remaining > 0 and self._stopped.wait(remaining):
                    return False
            start = target
        with self._lock:
            return generation == self._motion_generation and not self._stopped.is_set()

    def move_to_home(self) -> bool:
        return self.move_joints(self._home.tolist(), speed=0.3)

    def gripper_open(self, width: float | None = None) -> bool:
        if width is not None:
            raise NotImplementedError(
                "YAM physical-width commands are not calibrated; use full open"
            )
        return self._set_gripper(1.0)

    def gripper_close(self, force: float | None = None) -> bool:
        # The pinned SDK fixes the gripper force limit at construction.
        if force is not None:
            raise NotImplementedError("Per-command YAM gripper force is not supported")
        return self._set_gripper(0.0)

    def _set_gripper(self, opening: float) -> bool:
        self._require_motion_allowed()
        if not self._has_motor_gripper:
            raise NotImplementedError("The teaching handle has a sensor, not a powered gripper")
        with self._lock:
            target = (
                self._last_target.copy()
                if self._last_target is not None else self._read_full_positions()
            )
            target[GRIPPER_INDEX] = opening
            self._send_direct_target(target)
        return True

    def _ensure_model(self) -> None:
        self._ensure_connected()
        if self._model is None:
            import mujoco

            model = mujoco.MjModel.from_xml_path(self._robot.xml_path)
            site_name = (
                "tcp_site" if self._gripper_type_name == "yam_teaching_handle" else "grasp_site"
            )
            site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
            if site_id < 0:
                raise RuntimeError(f"YAM model has no {site_name!r} end-effector site")
            if model.nq != ARM_DOFS:
                raise RuntimeError("This YAM model needs an explicit kinematics joint mapping")
            self._model = model
            self._site_name = site_name
            self._site_id = site_id
            self._model_data = mujoco.MjData(model)

    def _get_kinematics(self) -> Any:
        self._ensure_model()
        if self._kin is None:
            from i2rt.robots.kinematics import Kinematics

            self._kin = Kinematics(self._robot.xml_path, self._site_name)
        return self._kin

    def get_end_effector_pose(self) -> tuple[np.ndarray, np.ndarray]:
        self._ensure_connected()
        import mujoco
        from scipy.spatial.transform import Rotation

        with self._lock:
            self._ensure_model()
            self._model_data.qpos[:] = self.get_joint_positions()
            mujoco.mj_forward(self._model, self._model_data)
            position = self._model_data.site_xpos[self._site_id].copy()
            rotation = self._model_data.site_xmat[self._site_id].reshape(3, 3).copy()
            return position, Rotation.from_matrix(rotation).as_quat()

    def move_to_pose(
        self, position: tuple[float, float, float],
        orientation: tuple[float, float, float, float] | None = None,
        speed: float = 0.1,
    ) -> bool:
        """Follow a straight Cartesian path, with every waypoint solved before the first command.

        ``speed`` is metres per second; ``orientation=None`` keeps the starting orientation.
        Returns False when IK fails or when a stop, reset, disconnect or leader mode change cancels
        the move. Raises ValueError on an invalid or discontinuous IK solution.
        """
        with self._trajectory():
            return self._move_to_pose(position, orientation, speed)

    def _move_to_pose(self, position, orientation, speed) -> bool:
        from scipy.spatial.transform import Rotation, Slerp

        xyz = np.asarray(position, dtype=float)
        if xyz.shape != (3,) or not np.all(np.isfinite(xyz)):
            raise ValueError("position must contain three finite metres")
        if not math.isfinite(speed) or speed <= 0:
            raise ValueError("Cartesian speed must be finite and positive (metres/second)")
        target_rotation = None
        if orientation is not None:
            quat = np.asarray(orientation, dtype=float)
            if quat.shape != (4,) or not np.all(np.isfinite(quat)):
                raise ValueError("orientation must be a finite XYZW quaternion")
            target_rotation = Rotation.from_quat(quat)
        with self._lock:
            self._require_motion_allowed()
            generation = self._motion_generation
            start = self._read_full_positions()
            self._validate_sdk_target(start)
            if self._has_motor_gripper and self._last_target is not None:
                start[GRIPPER_INDEX] = self._last_target[GRIPPER_INDEX]
                self._validate_sdk_target(start)
            kin = self._get_kinematics()
            initial_pose = np.asarray(kin.fk(start[:ARM_DOFS].copy()), dtype=float).copy()
            site_name = self._site_name
        if initial_pose.shape != (4, 4) or not np.all(np.isfinite(initial_pose)):
            raise RuntimeError("YAM FK must return a finite 4x4 pose")
        initial_rotation = Rotation.from_matrix(initial_pose[:3, :3])
        if target_rotation is None:
            target_rotation = initial_rotation
        slerp = Slerp([0.0, 1.0], Rotation.from_quat([
            initial_rotation.as_quat(), target_rotation.as_quat(),
        ]))
        distance = float(np.linalg.norm(xyz - initial_pose[:3, 3]))
        angle = float((target_rotation * initial_rotation.inv()).magnitude())
        if not math.isfinite(distance) or not math.isfinite(distance / speed):
            raise ValueError("Cartesian path length and duration must be finite")
        segments = max(1, math.ceil(distance / CARTESIAN_STEP_M), math.ceil(angle / CARTESIAN_STEP_RAD))
        targets, durations = [], []
        previous = start.copy()
        for index in range(1, segments + 1):
            with self._lock:
                if generation != self._motion_generation or self._stopped.is_set():
                    return False
                # Not _require_motion_allowed(): a stop arriving now ends this move with False, not a raise.
                self._ensure_connected()
            fraction = index / segments
            pose = initial_pose.copy()
            pose[:3, 3] += (xyz - initial_pose[:3, 3]) * fraction
            pose[:3, :3] = slerp(fraction).as_matrix()
            # Solve without holding _lock, so stop and mode changes never wait on IK.
            success, solution = kin.ik(
                pose, site_name=site_name, init_q=previous[:ARM_DOFS].copy(),
            )
            with self._lock:
                if generation != self._motion_generation or self._stopped.is_set():
                    return False
                self._ensure_connected()
                if not success:
                    logger.error("YAM IK failed at waypoint %d/%d; no target sent", index, segments)
                    return False
                target = previous.copy()
                target[:ARM_DOFS] = self._validate_joints(solution)
                joint_delta = float(np.max(np.abs(target[:ARM_DOFS] - previous[:ARM_DOFS])))
                if joint_delta > self._max_relative_target:
                    raise ValueError("Cartesian IK waypoint exceeds max_relative_target")
                self._validate_sdk_target(target)
            targets.append(target)
            durations.append(max(MIN_MOVE_S, distance / speed / segments, joint_delta / JOINT_SPEED_CEILING_RAD_S))
            previous = target
        with self._lock:
            if generation != self._motion_generation or self._stopped.is_set():
                return False
            measured = self._read_full_positions()
            self._validate_sdk_target(measured)
            if np.any(np.abs(measured[:ARM_DOFS] - start[:ARM_DOFS]) > self._max_relative_target):
                raise ValueError("YAM moved during Cartesian planning; replan from measured pose")
        return self._stream_joint_path(start, targets, durations, generation)

    def get_telemetry(self) -> TelemetryFrame:
        with self._lock:
            self._ensure_connected()
            obs = self._robot.get_observations()
            joints = self.get_joint_positions()
            velocity = np.asarray(obs.get("joint_vel", np.zeros(ARM_DOFS)), dtype=float)[:ARM_DOFS]
            pose: list[float] = []
            try:
                xyz, quat = self.get_end_effector_pose()
                pose = xyz.tolist() + quat.tolist()
            except (ImportError, RuntimeError, AttributeError, ValueError):
                if not self._pose_warning_logged:
                    logger.warning("YAM FK unavailable; telemetry pose is empty", exc_info=True)
                    self._pose_warning_logged = True
            return TelemetryFrame(
                ts=time.time(), robot=self.ROBOT_NAME, joints=joints, pose=pose,
                gripper=1.0 - self.gripper_get_width(),
                is_moving=bool(np.any(np.abs(velocity) > 0.01)),
            )

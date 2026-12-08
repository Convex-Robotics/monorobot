"""Robot base classes and capability mixins that every adapter builds on."""

from __future__ import annotations

import logging
import math
import numbers
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from enum import Enum
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np

from monorobot.hal.limits import LimitsError, declared_range, outside
from monorobot.hal.safety import SafetyViolation

if TYPE_CHECKING:
    from monorobot.devices.base import Device
    from monorobot.hal.protocol import TelemetryFrame

logger = logging.getLogger(__name__)

class TorqueMode(str, Enum):
    """How a teleoperation leader arm's motors are driven. Each leader lists its modes in ``SUPPORTED_TORQUE_MODES``.

    OFF: limp, the human moves the arm. HOLD: hold the last commanded position. TRACK: follow a moving target
    while the human can override by force. GRAVITY_COMP: cancel the arm's weight. FORCE_FEEDBACK: render forces
    back to the operator. Motion commands work only in HOLD and TRACK.
    """
    OFF             = "off"
    HOLD            = "hold"
    TRACK           = "track"
    GRAVITY_COMP    = "gravity_comp"
    FORCE_FEEDBACK  = "force_feedback"

class UnsupportedTorqueModeError(RuntimeError):
    """Raised when set_torque_mode() is called with a mode this leader can't do."""

def required_port(port: object, robot: str) -> str:
    """Return ``port`` when it names a serial port, else raise ``ValueError`` naming ``robot``.

    No port is ever guessed: the first USB serial port may be another device, and opening it raises its DTR line.
    """
    if isinstance(port, str) and port.strip():
        return port
    what = "has no port set" if port is None or isinstance(port, str) else f"got {port!r} as its port, not a name"
    raise ValueError(
        f"{robot} {what}. Give it its serial port (`port`); none is ever guessed, since the first serial port "
        "may be another device."
    )

_starts_lock = threading.Lock()
_starts_begun = 0

def note_robot_start() -> None:
    """Count a robot start that begins now: from here on a robot may be up."""
    global _starts_begun
    with _starts_lock:
        _starts_begun += 1

def robot_starts() -> int:
    """How many robot starts have begun in this process so far."""
    return _starts_begun

class RobotBase(ABC):
    """Interface every robot adapter implements.

    Adapters implement ``_do_connect`` and ``_do_disconnect``; ``connect`` and ``disconnect`` wrap them and manage
    attached devices. A subclass with its own ``__init__`` must call ``super().__init__()``.
    With ``isolate: true``, ``READY_TIMEOUT_S`` bounds starting and connecting, ``DISCONNECT_TIMEOUT_S`` bounds
    ``disconnect()`` on close, and ``TELEMETRY_HZ`` is how often ``get_telemetry()`` is read and published.
    """

    # Keep equal to supervisor.DEFAULT_READY_TIMEOUT_S.
    READY_TIMEOUT_S: float = 30.0
    DISCONNECT_TIMEOUT_S: float = 2.0
    TELEMETRY_HZ: float = 60.0

    def __init__(self) -> None:
        self._devices: dict[str, Device] = {}
        self._strict_devices: bool = False

    @abstractmethod
    def _do_connect(self) -> bool:
        """Open the robot SDK connection; return success. Leave attached devices to ``connect()``."""

    @abstractmethod
    def _do_disconnect(self) -> None:
        """Close the robot SDK connection. Attached devices are already down when this runs."""

    def connect(self) -> bool:
        """Connect the robot, then every attached device; return whether the robot connected.

        A device that fails is logged and skipped. With strict devices, everything is rolled back and False returned.
        """
        note_robot_start()
        if not self._do_connect():
            return False

        for role_name, dev in list(self._devices.items()):
            try:
                ok = dev.connect()
            except Exception as exc:  # noqa: BLE001
                logger.exception(
                    "%s: attached device %r raised during connect: %s",
                    type(self).__name__, role_name, exc,
                )
                ok = False
            if not ok:
                if self._strict_devices:
                    logger.error(
                        "%s: strict_devices mode — device %r failed. "
                        "Rolling back.", type(self).__name__, role_name,
                    )
                    self.disconnect()
                    return False
                logger.warning(
                    "%s: device %r failed to connect; continuing without it "
                    "(strict_devices=False).",
                    type(self).__name__, role_name,
                )
        return True

    def disconnect(self) -> None:
        """Disconnect devices in reverse attach order, then the robot.

        Safe to repeat and after a partial ``connect()``: a device that never connected must accept ``disconnect``.
        """
        for role_name in reversed(list(self._devices)):
            dev = self._devices[role_name]
            try:
                dev.disconnect()
            except Exception:  # noqa: BLE001
                logger.exception(
                    "%s: device %r raised during disconnect",
                    type(self).__name__, role_name,
                )
        try:
            self._do_disconnect()
        except Exception:  # noqa: BLE001
            logger.exception(
                "%s: _do_disconnect raised", type(self).__name__,
            )

    @abstractmethod
    def emergency_stop(self) -> None:
        """Stop all motion at once. Must be safe at any time, also while another call runs on another thread.

        A call the stop interrupts sends no further command and returns; the stop's commands never interleave with
        its own. With ``isolate: true`` the stop runs as soon as it arrives, a call still queued behind it raises
        ``RuntimeError`` (``get_*`` and ``is_*`` still run), and the driver also calls it, then ``disconnect()``, when
        its app dies or stops answering.
        """

    @abstractmethod
    def is_connected(self) -> bool:
        """Return True if the robot connection is live."""

    @abstractmethod
    def get_joint_positions(self) -> list[float]:
        """Return current joint angles in radians."""

    @abstractmethod
    def get_telemetry(self) -> TelemetryFrame:
        """Return a full telemetry snapshot for ZMQ publishing."""

    @property
    def devices(self) -> Mapping[str, Device]:
        """Read-only mapping of attached devices by role name; change it with attach/detach."""
        return MappingProxyType(self._devices)

    def set_strict_devices(self, strict: bool) -> None:
        """If True, a device that fails to connect aborts ``connect()``. If False (default) it is logged and skipped."""
        self._strict_devices = bool(strict)

    def attach_device(self, name: str, device: Device) -> None:
        """Attach a not-yet-connected device under a unique role name such as ``"wrist_cam"``.

        It connects now if the robot is already connected, otherwise on the next ``connect()``.
        """
        if not name:
            raise ValueError("device role name must be a non-empty string")
        if name in self._devices:
            raise ValueError(
                f"device role name {name!r} already attached; "
                f"detach first or pick a different name"
            )
        self._devices[name] = device

        if self.is_connected():
            try:
                ok = device.connect()
            except Exception as exc:  # noqa: BLE001
                logger.exception(
                    "%s: attached device %r raised during immediate connect: %s",
                    type(self).__name__, name, exc,
                )
                ok = False
            if not ok and self._strict_devices:
                self._devices.pop(name, None)
                raise RuntimeError(
                    f"strict_devices=True: newly attached {name!r} failed to "
                    "connect; the attachment has been rolled back."
                )

    def attach_devices(
        self,
        mapping: Mapping[str, Device] | None = None,
        /,
        **kwargs: Device,
    ) -> None:
        """Attach several devices, from a mapping, keyword arguments, or both::
            arm.attach_devices(wrist_cam=USBCamera(device_index=1), room_mic=USBMicrophone(device_index=0))
        """
        if mapping is not None:
            for name, dev in mapping.items():
                self.attach_device(name, dev)
        for name, dev in kwargs.items():
            self.attach_device(name, dev)

    def detach_device(self, name: str) -> Device:
        """Disconnect and remove a device by role name, and return it."""
        if name not in self._devices:
            raise KeyError(f"no attached device named {name!r}")
        dev = self._devices.pop(name)
        try:
            dev.disconnect()
        except Exception:  # noqa: BLE001
            logger.exception(
                "%s: device %r raised during detach disconnect",
                type(self).__name__, name,
            )
        return dev

    def get_manifest(self) -> dict[str, Any]:
        """JSON-friendly summary: ``{"robot": {"class", "connected"}, "devices": {name: metadata}}``."""
        return {
            "robot": {
                "class": type(self).__name__,
                "connected": self.is_connected(),
            },
            "devices": {
                name: dev.get_metadata() for name, dev in self._devices.items()
            },
        }

    def __enter__(self) -> RobotBase:
        if not self.connect():
            raise RuntimeError(
                f"{type(self).__name__}: connect() returned False"
            )
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.disconnect()

class ManipulatorMixin(ABC):
    """Arm control: joint and Cartesian moves, and the gripper.

    Moves block: they return True once the arm is there and False when ``emergency_stop()`` ends the move. The AL5D
    returns as soon as a move is sent; Pepper's ``move_joints`` and ``move_to_pose`` return once sent; the SO-101
    pairs and the simulated pair send a target within 3 degrees at once, and block for a farther one.
    """

    @abstractmethod
    def move_to_pose(
        self,
        position: tuple[float, float, float],
        orientation: tuple[float, float, float, float] | None = None,
        speed: float = 0.1,
    ) -> bool:
        """Move the end effector to ``position`` (x, y, z metres, the arm's base frame); ``orientation`` is a
        quaternion (qx, qy, qz, qw), None for position only.

        ``speed`` is the tip's speed in m/s; the Piper, xArm, UR, FR3 and the kinematic twins cap it at a top tool
        speed. On the AL5D it is the 0 to 1 speed of ``move_joints``, on Pepper a 0 to 1 share of the top joint speed.
        """

    @abstractmethod
    def move_joints(self, joints: list[float], speed: float = 0.5) -> bool:
        """Move every arm joint to ``joints`` (radians). ``speed`` is a fraction of the arm's top joint speed, 0 to 1.

        Raises ``SafetyViolation`` for a target past the robot's joint limits, before it reaches the robot.
        On the SO-101 arms a target more than 3 degrees away is paced (``hal.pacing``): the call blocks until the arm
        is there (True) or a stop or a blocked arm ends it (False). Other robots may treat ``speed`` their own way.
        """

    @abstractmethod
    def move_to_home(self) -> bool:
        """Move to predefined safe home configuration."""

    @abstractmethod
    def get_end_effector_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (position_xyz, quaternion_xyzw) of end-effector."""

    @abstractmethod
    def gripper_open(self, width: float | None = None) -> bool:
        """Open the gripper to ``width`` metres between the fingers; None opens it fully.

        The Piper, the FR3, the xArm gripper and G2, and the kinematic twins raise ``ValueError`` for a width past the
        stroke. The SO-101 pairs, the simulated pair, the AL5D, Pepper and the Lite 6 ignore the width and open fully;
        the YAM Pro raises ``NotImplementedError`` for any width. An arm with no gripper returns False.
        """

    @abstractmethod
    def gripper_close(self, force: float = 10.0) -> bool:
        """Close gripper. force in Newtons."""

    @abstractmethod
    def gripper_get_width(self) -> float:
        """Return normalised gripper opening (0.0 = closed, 1.0 = fully open)."""

class LocomotionMixin(ABC):
    """Base locomotion interface (wheeled or legged)."""

    @abstractmethod
    def move_base(self, vx: float, vy: float, vyaw: float) -> None:
        """Set base velocity and return at once. vx/vy in m/s, vyaw in rad/s."""

    @abstractmethod
    def navigate_to(self, x: float, y: float, theta: float = 0.0) -> bool:
        """Go to (x, y) metres in the robot's own frame where it stands when called: +x straight ahead, +y to its
        left. Blocks until there (True); False if the move fails or ``emergency_stop()`` cuts it short.

        No driver keeps a map. The Go2 walks straight there without turning; the Create 2 turns to face the point,
        then drives. Both are open loop (timed, no odometry) and ignore ``theta``. Pepper hands (x, y, theta) to
        NAOqi's ``moveTo``, so it also turns by ``theta`` radians.
        """

    @abstractmethod
    def stop_base(self) -> None:
        """Stop all locomotion immediately."""

class LeggedMixin(LocomotionMixin):
    """Legged-robot interface on top of locomotion."""

    @abstractmethod
    def stand(self) -> bool:
        """Transition robot to standing pose."""

    @abstractmethod
    def sit(self) -> bool:
        """Transition robot to sitting / low pose."""

    @abstractmethod
    def recover(self) -> bool:
        """Attempt to recover from a fall."""

    @abstractmethod
    def set_gait(self, gait: str) -> bool:
        """Set locomotion gait.

        Canonical gaits every adapter must support: ``"walk"``, ``"trot"``.
        Additional gaits are listed in ``CAPABILITIES["extras"]["gaits"]``.
        """

    @abstractmethod
    def body_pose(self, roll: float, pitch: float, yaw: float) -> bool:
        """Set body orientation (radians) while standing or walking; True if accepted."""

class ArmRobot(RobotBase, ManipulatorMixin):
    """Single desktop or floor-mounted arm."""

class LeaderArm(RobotBase, ManipulatorMixin):
    """Teleoperation leader arm: mostly read (a human moves it), written only in some torque modes.

    Subclasses declare ``SUPPORTED_TORQUE_MODES`` and call ``_require_position_control_mode()`` at the top of
    their motion methods. Read methods work in every mode.
    """

    SUPPORTED_TORQUE_MODES: set[TorqueMode] = {TorqueMode.OFF}

    _MODES_ALLOWING_POSITION_WRITES: set[TorqueMode] = {
        TorqueMode.HOLD,
        TorqueMode.TRACK,
    }

    @property
    @abstractmethod
    def torque_mode(self) -> TorqueMode:
        """Return the current torque mode."""

    @abstractmethod
    def set_torque_mode(self, mode: TorqueMode) -> bool:
        """Switch torque mode. Raises ``UnsupportedTorqueModeError`` for a mode not in ``SUPPORTED_TORQUE_MODES``."""

    def _require_position_control_mode(self) -> None:
        if self.torque_mode not in self._MODES_ALLOWING_POSITION_WRITES:
            raise UnsupportedTorqueModeError(
                f"Motion command requires torque_mode in "
                f"{sorted(m.value for m in self._MODES_ALLOWING_POSITION_WRITES)}, "
                f"but leader is currently in {self.torque_mode.value}. "
                f"Call set_torque_mode(TorqueMode.HOLD) first."
            )

class BimanualArmRobot(RobotBase, ManipulatorMixin):
    """Two coordinated arms; ``get_left_arm()`` / ``get_right_arm()`` return per-arm views."""

    @abstractmethod
    def get_left_arm(self) -> ManipulatorMixin: ...

    @abstractmethod
    def get_right_arm(self) -> ManipulatorMixin: ...

class WheeledHumanoidRobot(RobotBase, LocomotionMixin, ManipulatorMixin):
    """Wheeled humanoid with two arms (Pepper): omnidirectional base plus bimanual arms."""

    @abstractmethod
    def get_left_arm(self) -> ManipulatorMixin: ...

    @abstractmethod
    def get_right_arm(self) -> ManipulatorMixin: ...

class QuadrupedRobot(RobotBase, LeggedMixin):
    """Four-legged robot without an arm (Unitree Go2). Adapters override ``_do_trick`` and ``_do_toggle_trick``."""

    def trick(self, name: str) -> bool:
        """Run a one-shot trick (e.g. ``"hello"``, ``"front_flip"``); True if accepted.

        Raises ``ValueError`` unless the name is in ``CAPABILITIES["extras"]["tricks"]``.
        """
        extras = getattr(self, "CAPABILITIES", {}).get("extras", {})
        supported = extras.get("tricks", [])
        if name not in supported:
            raise ValueError(
                f"Unknown trick: {name!r}. "
                f"Supported by this robot: {supported}"
            )
        return self._do_trick(name)

    def toggle_trick(self, name: str, activate: bool) -> bool:
        """Start or stop a sustained trick (e.g. ``"handstand"``); True if accepted.

        Raises ``ValueError`` unless the name is in ``CAPABILITIES["extras"]["toggle_tricks"]``.
        """
        extras = getattr(self, "CAPABILITIES", {}).get("extras", {})
        supported = extras.get("toggle_tricks", [])
        if name not in supported:
            raise ValueError(
                f"Unknown toggle trick: {name!r}. "
                f"Supported by this robot: {supported}"
            )
        return self._do_toggle_trick(name, activate)

    def _do_trick(self, name: str) -> bool:
        raise NotImplementedError(f"{type(self).__name__} has not implemented trick {name!r}")

    def _do_toggle_trick(self, name: str, activate: bool) -> bool:
        raise NotImplementedError(
            f"{type(self).__name__} has not implemented toggle trick {name!r}"
        )

class QuadrupedWithArmRobot(RobotBase, LeggedMixin, ManipulatorMixin):
    """Four-legged robot with a mounted arm."""

HEAD_RANGES: dict[str, str] = {
    "roll": "rad", "pitch": "rad", "yaw": "rad", "body_yaw": "rad", "antenna": "rad", "duration_s": "s",
    "look_at_m": "m",
}
HEAD_POSE_KEYS = ("roll", "pitch", "yaw", "body_yaw", "right_antenna", "left_antenna")
# Pepper also has a move_head, with other arguments, so a method's name alone does not make a head.
HEAD_CALLS = ("move_head", "look_at", "set_antennas", "turn_body", "get_head_pose", "wake_up", "sleep")


class HeadRobot(RobotBase):
    """A head that tilts and turns on a body that turns, with two antennas (Reachy Mini).

    Units are radians, metres and seconds; head angles are relative to the body. Moves block until done (True) or
    stopped (False), one at a time (``RuntimeError`` otherwise). Each number is checked against its ``[lower,
    upper]`` pair in ``CAPABILITIES["head"]`` (keys ``HEAD_RANGES``) before the driver sees it: ``SafetyViolation``
    past a pair, ``LimitsError`` for a missing pair, and nothing is sent. Drivers implement ``get_head_pose`` and
    the ``_do_*`` hooks; a move hook sends nothing once ``_stopped_since(stops)`` is True.
    """

    def __init__(self) -> None:
        super().__init__()
        self._stops = 0
        self._stop_cond = threading.Condition()
        self._latched = False
        self._move_lock = threading.Lock()
    # ------------------------------------------------------------------------------------------ moves

    def move_head(self, roll: float, pitch: float, yaw: float, duration: float = 1.0) -> bool:
        """Turn the head to ``roll``, ``pitch`` and ``yaw`` radians relative to the body, taking ``duration``
        seconds. Blocks until there (True) or stopped (False)."""
        self._refuse("move_head", roll=roll, pitch=pitch, yaw=yaw, duration=duration)
        self._within("move_head", duration_s=duration, roll=roll, pitch=pitch, yaw=yaw)
        return self._move("move_head", lambda stops: self._do_move_head(
            float(roll), float(pitch), float(yaw), float(duration), stops))

    def look_at(self, x: float, y: float, z: float, duration: float = 1.0) -> bool:
        """Turn the head to look at the point (x, y, z) metres in the robot's base frame, taking ``duration``
        seconds. The driver refuses a point the head cannot turn to (``SafetyViolation``, nothing sent). Blocks
        until there (True) or stopped (False)."""
        self._refuse("look_at", x=x, y=y, z=z, duration=duration)
        self._within("look_at", duration_s=duration, look_at_m=math.sqrt(x * x + y * y + z * z))
        return self._move("look_at", lambda stops: self._do_look_at(
            float(x), float(y), float(z), float(duration), stops))

    def set_antennas(self, right: float, left: float, duration: float = 0.5) -> bool:
        """Turn the right and left antennas to ``right`` and ``left`` radians, taking ``duration`` seconds. Blocks
        until there (True) or stopped (False)."""
        self._refuse("set_antennas", right=right, left=left, duration=duration)
        self._within("set_antennas", duration_s=duration, right_antenna=right, left_antenna=left)
        return self._move("set_antennas", lambda stops: self._do_set_antennas(
            float(right), float(left), float(duration), stops))

    def turn_body(self, yaw: float, duration: float = 1.0) -> bool:
        """Turn the body on its base to ``yaw`` radians, taking ``duration`` seconds. Blocks until there (True) or
        stopped (False)."""
        self._refuse("turn_body", yaw=yaw, duration=duration)
        self._within("turn_body", duration_s=duration, body_yaw=yaw)
        return self._move("turn_body", lambda stops: self._do_turn_body(float(yaw), float(duration), stops))

    def wake_up(self) -> bool:
        """Move from the rest pose to the robot's awake pose. Blocks until there (True) or stopped (False)."""
        return self._move("wake_up", self._do_wake_up)

    def sleep(self) -> bool:
        """Move to the robot's rest pose. Blocks until there (True) or stopped (False)."""
        return self._move("sleep", self._do_sleep)

    @abstractmethod
    def get_head_pose(self) -> dict[str, float]:
        """Where the head, the body and the antennas are now: ``HEAD_POSE_KEYS`` to radians."""

    # ------------------------------------------------------------------------------------------ stop
    def emergency_stop(self) -> None:
        """Count a stop, so a move under way sends nothing more and returns False, then stop the robot
        (``_do_stop``). Safe at any time and from any thread."""
        with self._stop_cond:
            self._stops += 1
            self._stop_cond.notify_all()
        self._do_stop()

    def _stop_and_latch(self) -> None:
        """Latch, then stop. Once latched no move is sent and connect is refused. Nothing unlatches."""
        self._latched = True
        self.emergency_stop()

    def connect(self) -> bool:
        if self._latched:
            logger.error("%s was stopped by the user: this driver does not start it again (start a new one)",
                         type(self).__name__)
            return False
        return super().connect()
    # ------------------------------------------------------------------------------------------ for drivers

    def _stopped_since(self, stops: int) -> bool:
        """True once latched or once a stop came after the count ``stops`` was read."""
        return self._latched or self._stops != stops

    def _wait(self, seconds: float, stops: int) -> bool:
        """Sleep ``seconds``, waking at once on a stop. True when the time was up with no stop since ``stops``."""
        with self._stop_cond:
            self._stop_cond.wait_for(lambda: self._stopped_since(stops), timeout=max(0.0, seconds))
        return not self._stopped_since(stops)

    @abstractmethod
    def _do_move_head(self, roll: float, pitch: float, yaw: float, duration: float, stops: int) -> bool:
        """Send the checked head move and block until it is done (True) or stopped (False)."""

    @abstractmethod
    def _do_look_at(self, x: float, y: float, z: float, duration: float, stops: int) -> bool:
        """Turn the head toward the checked point and block until done (True) or stopped (False). Refuse a point
        that would take the head past its limits by raising ``SafetyViolation``, as the class's own checks do,
        sending nothing."""

    @abstractmethod
    def _do_set_antennas(self, right: float, left: float, duration: float, stops: int) -> bool:
        """Send the checked antenna move and block until it is done (True) or stopped (False)."""

    @abstractmethod
    def _do_turn_body(self, yaw: float, duration: float, stops: int) -> bool:
        """Send the checked body turn and block until it is done (True) or stopped (False)."""

    @abstractmethod
    def _do_wake_up(self, stops: int) -> bool:
        """Move to the awake pose and block until there (True) or stopped (False)."""

    @abstractmethod
    def _do_sleep(self, stops: int) -> bool:
        """Move to the rest pose and block until there (True) or stopped (False)."""

    @abstractmethod
    def _do_stop(self) -> None:
        """Stop the robot now. Safe at any time; never waits for a move."""

    # ------------------------------------------------------------------------------------------ checks
    def _move(self, what: str, run: Callable[[int], bool]) -> bool:
        stops = self._stops            # first, so a stop that comes while this starts ends the move too
        if self._latched:
            logger.warning("%s: %s not sent: the robot was stopped by the user", type(self).__name__, what)
            return False
        if not self._move_lock.acquire(blocking=False):
            raise RuntimeError(f"{type(self).__name__} is already moving: one move at a time")
        try:
            if self._stopped_since(stops):
                return False
            return bool(run(stops))
        finally:
            self._move_lock.release()

    @staticmethod
    def _refuse(method: str, **values: object) -> None:
        """``SafetyViolation`` for a number that is not finite, ``ValueError`` for a value that is not a number."""
        for name, value in values.items():
            if isinstance(value, bool) or not isinstance(value, numbers.Real):
                raise ValueError(f"{method}: {name} must be a number, not {value!r}; refused, nothing was sent")
        for name, value in values.items():
            if not math.isfinite(value):
                raise SafetyViolation(f"{method}: {name} is {value}, not a finite number; refused, nothing was sent")

    def _head_limits(self) -> Mapping[str, object]:
        from monorobot.hal.capabilities import normalize_capabilities

        head = normalize_capabilities(getattr(type(self), "CAPABILITIES", None)).get("head")
        if not isinstance(head, Mapping):
            raise LimitsError(f"{type(self).__name__} declares no CAPABILITIES['head'], so no head move is sent")
        return head

    def _within(self, method: str, **values: float) -> None:
        head = self._head_limits()
        for name, value in values.items():
            key = "antenna" if name.endswith("_antenna") else name
            bounds = declared_range(head, key, "CAPABILITIES['head']")
            if outside(float(value), bounds):
                unit = HEAD_RANGES[key]
                raise SafetyViolation(
                    f"{method}: {name} {float(value):.3f} {unit} is outside {bounds[0]:.3f}..{bounds[1]:.3f} {unit}; "
                    "refused, nothing was sent"
                )

WALK_RANGES: dict[str, str] = {"vx": "m/s", "vy": "m/s", "vyaw": "rad/s", "navigate_m": "m"}
HUMANOID_CALLS = ("move_base", "navigate_to", "stop_base", "gesture", "gestures", "get_left_arm", "get_right_arm",
                  "get_state")
HUMANOID_STATE_KEYS = ("fsm_id", "fsm_mode", "walking_allowed", "battery_pct")


class HumanoidArmReader:
    """One arm of a ``LeggedHumanoidRobot``, read only, in ``CAPABILITIES["arms"][side]`` order.

    With ``isolate: true`` it reaches the app as ``{"side": side, "joint_positions": [...]}``.
    """

    def __init__(self, robot: LeggedHumanoidRobot, side: str) -> None:
        self._robot = robot
        self.side = side

    def get_joint_positions(self) -> list[float]:
        """This arm's joints, in radians."""
        return [float(v) for v in self._robot._arm_joints(self.side)]

    def model_dump(self) -> dict[str, Any]:
        """What reaches an app with ``isolate: true``: the side and its joints now."""
        return {"side": self.side, "joint_positions": self.get_joint_positions()}

    def __repr__(self) -> str:
        return f"HumanoidArmReader({type(self._robot).__name__}, {self.side!r})"


class LeggedHumanoidRobot(RobotBase, LocomotionMixin):
    """A humanoid on two legs whose maker's controller keeps it balanced (Unitree G1, R1).

    Apps walk it, play the maker's named gestures and read each arm's joints; nothing moves a joint by angle.
    Walking numbers are checked against ``CAPABILITIES["walk"]`` (keys ``WALK_RANGES``) as on ``HeadRobot``, and
    walking is refused (``RuntimeError``) while ``_walking_allowed()`` is False. ``navigate_to`` and ``gesture`` run
    one at a time, and ``move_base`` is refused while either runs (``RuntimeError``). A stop never makes the robot go
    limp: it stops walking and the maker's balance controller holds it up; damping belongs to the maker's remote.
    A gesture the robot has started may finish its motion, since the maker's motion cannot be cut short.
    """

    WALK_TICK_S: float = 1.0
    NAVIGATE_SPEED_SHARE: float = 0.6

    def __init__(self) -> None:
        super().__init__()
        self._stops = 0
        self._stop_cond = threading.Condition()
        self._latched = False
        self._move_lock = threading.Lock()
    # ------------------------------------------------------------------------------------------ walking

    def move_base(self, vx: float, vy: float, vyaw: float) -> None:
        """Walk at ``vx`` and ``vy`` m/s (forward, to the left) turning at ``vyaw`` rad/s, for at most
        ``WALK_TICK_S`` seconds, and return at once. Call it again to keep walking; the robot stops by itself when
        the calls stop. Each number must be inside its pair of ``CAPABILITIES["walk"]``. A stop that comes while
        this runs wins: the walk is not sent, or a stop is sent after it."""
        stops = self._stops            # first, so a stop that comes while this runs is seen below
        self._refuse("move_base", vx=vx, vy=vy, vyaw=vyaw)
        self._within("move_base", vx=vx, vy=vy, vyaw=vyaw)
        if self._latched:
            logger.warning("%s: move_base not sent: the robot was stopped by the user", type(self).__name__)
            return
        self._require_walking("move_base")
        if self._move_lock.locked():
            raise RuntimeError(f"{type(self).__name__} is walking to a point or playing a gesture: one move at a time")
        if self._stopped_since(stops):
            logger.warning("%s: move_base not sent: a stop came while it was being checked", type(self).__name__)
            return
        try:
            self._do_walk(float(vx), float(vy), float(vyaw), self.WALK_TICK_S)
        finally:
            # A stop that raced the send gets the last word, also when the walk raised: it may still reach the robot.
            if self._stopped_since(stops):
                self._do_stop()

    def navigate_to(self, x: float, y: float, theta: float = 0.0) -> bool:
        """Walk straight toward (x, y) metres in the robot's own frame where it stands when called (+x ahead, +y to
        its left), without turning, at ``NAVIGATE_SPEED_SHARE`` of the upper ``vx`` bound, for the time the
        distance takes at that speed (open loop: no odometry). ``theta`` is ignored. The distance must be inside
        ``CAPABILITIES["walk"]["navigate_m"]``. Blocks until there (True) or stopped (False)."""
        self._refuse("navigate_to", x=x, y=y, theta=theta)
        distance = math.hypot(float(x), float(y))
        self._within("navigate_to", navigate_m=distance)
        walk = self._walk_limits()
        top = declared_range(walk, "vx", "CAPABILITIES['walk']")[1]
        if top <= 0:
            raise LimitsError(f"{type(self).__name__}: CAPABILITIES['walk']['vx'] has no forward speed to walk at")
        speed = self.NAVIGATE_SPEED_SHARE * top
        vx, vy = (speed * float(x) / distance, speed * float(y) / distance) if distance > 0 else (0.0, 0.0)
        self._within("navigate_to", vx=vx, vy=vy)
        return self._move("navigate_to", lambda stops: self._walk_for(vx, vy, distance / speed, stops))

    def stop_base(self) -> None:
        """Stop walking now and stay standing. Not a latch: the next walking call walks again."""
        self._do_stop()

    def gesture(self, name: str) -> bool:
        """Play the gesture ``name``, one of ``gestures()``. Blocks until it is done (True) or a stop comes (False).
        Raises ``ValueError`` for another name, sending nothing."""
        supported = self._gesture_names()
        if not isinstance(name, str) or name not in supported:
            raise ValueError(f"Unknown gesture: {name!r}. Supported by this robot: {supported}")
        return self._move("gesture", lambda stops: self._do_gesture(name, stops))

    def gestures(self) -> list[str]:
        """The names ``gesture()`` takes on this robot: the type's ``CAPABILITIES["extras"]["gestures"]``, and on
        some robots more, read from the robot itself as it connects."""
        return self._gesture_names()

    def _gesture_names(self) -> list[str]:
        """A driver whose robot reports gestures of its own adds them here, never to the type's ``CAPABILITIES``."""
        extras = self._capabilities().get("extras") or {}
        return list(extras.get("gestures") or [])
    # ------------------------------------------------------------------------------------------ reads

    def get_left_arm(self) -> HumanoidArmReader:
        """The left arm, read only. In the driver's own process it is a ``HumanoidArmReader``. An app with
        ``isolate: true`` (the default) gets ``{"side": "left", "joint_positions": [...]}`` instead: a dict of the
        joints, in radians, read when it asked, with no ``get_joint_positions()``."""
        return HumanoidArmReader(self, "left")

    def get_right_arm(self) -> HumanoidArmReader:
        """The right arm, read only. In the driver's own process it is a ``HumanoidArmReader``. An app with
        ``isolate: true`` (the default) gets ``{"side": "right", "joint_positions": [...]}`` instead: a dict of the
        joints, in radians, read when it asked, with no ``get_joint_positions()``."""
        return HumanoidArmReader(self, "right")

    @abstractmethod
    def get_state(self) -> dict[str, Any]:
        """``{"fsm_id": int | None, "fsm_mode": int | None, "walking_allowed": bool, "battery_pct": float | None}``:
        the maker's controller state as last read, whether walking calls are taken, and the battery."""

    # ------------------------------------------------------------------------------------------ stop
    def emergency_stop(self) -> None:
        """Count a stop, so a walk to a point or a gesture under way sends nothing more and returns False, then stop
        walking (``_do_stop``), leaving the robot standing. Safe at any time and from any thread; never waits on the
        robot."""
        with self._stop_cond:
            self._stops += 1
            self._stop_cond.notify_all()
        self._do_stop()

    def _stop_and_latch(self) -> None:
        """Latch, then stop. Once latched no motion is sent and connect is refused. Nothing unlatches."""
        self._latched = True
        self.emergency_stop()

    def connect(self) -> bool:
        if self._latched:
            logger.error("%s was stopped by the user: this driver does not start it again (start a new one)",
                         type(self).__name__)
            return False
        return super().connect()
    # ------------------------------------------------------------------------------------------ for drivers

    def _stopped_since(self, stops: int) -> bool:
        """True once latched or once a stop came after the count ``stops`` was read."""
        return self._latched or self._stops != stops

    def _wait(self, seconds: float, stops: int) -> bool:
        """Sleep ``seconds``, waking at once on a stop. True when the time was up with no stop since ``stops``."""
        with self._stop_cond:
            self._stop_cond.wait_for(lambda: self._stopped_since(stops), timeout=max(0.0, seconds))
        return not self._stopped_since(stops)

    @abstractmethod
    def _do_walk(self, vx: float, vy: float, vyaw: float, duration: float) -> None:
        """Send one checked walking command the robot follows for ``duration`` seconds at most. Raise
        ``RuntimeError`` with the robot's answer in words when it refuses."""

    @abstractmethod
    def _do_gesture(self, name: str, stops: int) -> bool:
        """Play the checked gesture and block until it is done (True) or stopped (False). Send nothing once
        ``_stopped_since(stops)`` is True."""

    @abstractmethod
    def _do_stop(self) -> None:
        """Stop walking and leave the robot standing; never damp. Safe at any time, also before connect and after
        disconnect, and from any thread; returns at once (the robot call runs on the driver's stop thread)."""

    @abstractmethod
    def _walking_allowed(self) -> bool:
        """True when the robot is in a state the driver knows it walks and plays gestures in."""

    @abstractmethod
    def _arm_joints(self, side: str) -> list[float]:
        """The ``side`` arm's joints, in radians, in ``CAPABILITIES["arms"][side]`` order."""

    # ------------------------------------------------------------------------------------------ checks
    def _walk_for(self, vx: float, vy: float, seconds: float, stops: int) -> bool:
        deadline = time.monotonic() + seconds
        try:
            while True:
                if self._stopped_since(stops):
                    return False
                left = deadline - time.monotonic()
                if left <= 0:
                    return True
                self._do_walk(vx, vy, 0.0, self.WALK_TICK_S)
                if not self._wait(min(left, self.WALK_TICK_S / 2), stops):
                    return False
        finally:
            self._do_stop()

    def _require_walking(self, what: str) -> None:
        if not self._walking_allowed():
            raise RuntimeError(
                f"{type(self).__name__}: {what} refused, nothing was sent: the robot is not in a state this driver "
                "knows it walks in (stand it up with the maker's remote)"
            )

    def _move(self, what: str, run: Callable[[int], bool]) -> bool:
        stops = self._stops            # first, so a stop that comes while this starts ends the move too
        if self._latched:
            logger.warning("%s: %s not sent: the robot was stopped by the user", type(self).__name__, what)
            return False
        self._require_walking(what)
        if not self._move_lock.acquire(blocking=False):
            raise RuntimeError(f"{type(self).__name__} is already moving: one move at a time")
        try:
            if self._stopped_since(stops):
                return False
            return bool(run(stops))
        finally:
            self._move_lock.release()

    _refuse = staticmethod(HeadRobot._refuse)

    def _capabilities(self) -> dict[str, Any]:
        from monorobot.hal.capabilities import normalize_capabilities

        return normalize_capabilities(getattr(type(self), "CAPABILITIES", None))

    def _walk_limits(self) -> Mapping[str, object]:
        walk = self._capabilities().get("walk")
        if not isinstance(walk, Mapping):
            raise LimitsError(f"{type(self).__name__} declares no CAPABILITIES['walk'], so nothing walks")
        for key in WALK_RANGES:            # every pair, so an unsound one stops every walking call
            declared_range(walk, key, "CAPABILITIES['walk']")
        return walk

    def _within(self, method: str, **values: float) -> None:
        walk = self._walk_limits()
        for name, value in values.items():
            bounds = declared_range(walk, name, "CAPABILITIES['walk']")
            if outside(float(value), bounds):
                unit = WALK_RANGES[name]
                raise SafetyViolation(
                    f"{method}: {name} {float(value):.3f} {unit} is outside {bounds[0]:.3f}..{bounds[1]:.3f} {unit}; "
                    "refused, nothing was sent"
                )


MOBILE_BASE_CALLS = ("move_base", "navigate_to", "stop_base")


class MobileArmRobot(RobotBase, LocomotionMixin, ManipulatorMixin):
    """A base that drives, with one arm on it (LeKiwi). Units are metres, radians and seconds.

    Base speeds are checked against ``CAPABILITIES["max_base_speed_m_s"]`` and ``max_vyaw_rad_s``, and a drive to a
    point against ``NAVIGATE_MAX_M`` and ``NAVIGATE_MAX_S``, before the driver sees them (``SafetyViolation``).
    ``move_base`` is refused while ``navigate_to`` runs (``RuntimeError``).
    The tick that stops the wheels ``BASE_TICK_S`` after the last ``move_base`` runs in the driver's process: if
    that process dies or a cable comes out, the wheels keep their last speed until the robot's power is cut.
    Drivers implement the arm calls and the ``_do_*`` hooks, and run each arm move through ``_arm_move``.
    """

    BASE_TICK_S: float = 0.5
    NAVIGATE_SPEED_SHARE: float = 0.6
    NAVIGATE_MAX_M: float = 3.0
    NAVIGATE_MAX_S: float = 40.0
    # A call answers within this; navigate_to's longest drive fits inside it, with room to spare.
    RPC_TIMEOUT_S: float = NAVIGATE_MAX_S + 30.0
    BASE_TICK_RETRY_S: float = 0.1

    def __init__(self) -> None:
        super().__init__()
        self._stops = 0
        self._stop_cond = threading.Condition()
        self._latched = False
        self._navigate_lock = threading.Lock()
        self._arm_lock = threading.Lock()
        # One base command at a time: a speed, or the tick's stop. A stop from the user never takes it.
        self._send_lock = threading.Lock()
        self._tick_cond = threading.Condition()
        self._base_deadline: float | None = None
        self._ticker: threading.Thread | None = None
        self._ticker_closing = threading.Event()
    # ------------------------------------------------------------------------------------------ base

    def move_base(self, vx: float, vy: float, vyaw: float) -> None:
        """Drive at ``vx`` and ``vy`` m/s (forward, to the left) turning at ``vyaw`` rad/s, and return at once. The
        wheels stop by themselves ``BASE_TICK_S`` seconds after the last call, while the driver runs. A stop that
        comes while this runs wins: the speed is not sent, or a stop is sent after it."""
        stops = self._stops            # first, so a stop that comes while this runs is seen below
        self._refuse("move_base", vx=vx, vy=vy, vyaw=vyaw)
        self._within_caps("move_base", float(vx), float(vy), float(vyaw))
        if self._latched:
            logger.warning("%s: move_base not sent: the robot was stopped by the user", type(self).__name__)
            return
        if self._navigate_lock.locked():
            raise RuntimeError(f"{type(self).__name__} is driving to a point: one base move at a time")
        if self._stopped_since(stops):
            logger.warning("%s: move_base not sent: a stop came while it was being checked", type(self).__name__)
            return
        self._drive(float(vx), float(vy), float(vyaw), stops)

    def navigate_to(self, x: float, y: float, theta: float = 0.0) -> bool:
        """Turn to face (x, y) metres in the robot's own frame where it stands when called (+x ahead, +y to its
        left), then drive straight there, each at ``NAVIGATE_SPEED_SHARE`` of the caps, for the time the angle and
        the distance take at that speed (open loop: no odometry). ``theta`` is ignored. Blocks until there (True)
        or stopped (False)."""
        self._refuse("navigate_to", x=x, y=y, theta=theta)
        distance = math.hypot(float(x), float(y))
        if distance > self.NAVIGATE_MAX_M:
            raise SafetyViolation(
                f"navigate_to: ({float(x):.3f}, {float(y):.3f}) is {distance:.3f} m away, farther than "
                f"{self.NAVIGATE_MAX_M:.3f} m; refused, nothing was sent"
            )
        speed_cap, turn_cap = self._caps_of_base()
        speed, turn = self.NAVIGATE_SPEED_SHARE * speed_cap, self.NAVIGATE_SPEED_SHARE * turn_cap
        heading = math.atan2(float(y), float(x)) if distance > 0 else 0.0
        seconds = abs(heading) / turn + distance / speed
        if seconds > self.NAVIGATE_MAX_S:
            raise SafetyViolation(
                f"navigate_to: ({float(x):.3f}, {float(y):.3f}) takes {seconds:.1f} s to turn and drive at this "
                f"robot's caps, longer than {self.NAVIGATE_MAX_S:.1f} s; refused, nothing was sent"
            )
        if self._latched:
            logger.warning("%s: navigate_to not sent: the robot was stopped by the user", type(self).__name__)
            return False
        stops = self._stops
        if not self._navigate_lock.acquire(blocking=False):
            raise RuntimeError(f"{type(self).__name__} is already driving to a point: one base move at a time")
        try:
            if self._stopped_since(stops):
                return False
            try:
                turn_rate = math.copysign(turn, heading)
                if heading and not self._drive_for(0.0, 0.0, turn_rate, abs(heading) / turn, stops):
                    return False
                return self._drive_for(speed, 0.0, 0.0, distance / speed, stops)
            finally:
                self.stop_base()
        finally:
            self._navigate_lock.release()

    def stop_base(self) -> None:
        """Stop the wheels now. Not a latch: the next base call drives again."""
        with self._send_lock:
            self._set_deadline(None)
            self._do_stop_base()

    # ------------------------------------------------------------------------------------------ stop
    def emergency_stop(self) -> None:
        """Count a stop, so a move under way sends nothing more and returns False, then stop the wheels and then
        freeze the arm. Safe at any time and from any thread; never waits on a move."""
        with self._stop_cond:
            self._stops += 1
            self._stop_cond.notify_all()
        self._set_deadline(None)
        try:
            self._do_stop_base()
        finally:
            self._do_freeze_arm()

    def _stop_and_latch(self) -> None:
        """Latch, then stop. Once latched no motion is sent and connect is refused. Nothing unlatches."""
        self._latched = True
        self.emergency_stop()

    def connect(self) -> bool:
        if self._latched:
            logger.error("%s was stopped by the user: this driver does not start it again (start a new one)",
                         type(self).__name__)
            return False
        return super().connect()

    def disconnect(self) -> None:
        """Stop the wheels here whatever ``_do_disconnect`` does, since the tick that would have stopped them ends."""
        self._end_ticker()
        with self._send_lock:
            self._set_deadline(None)
            try:
                self._do_stop_base()
            except Exception:  # noqa: BLE001 - the disconnect goes on; the driver's own disconnect comes next
                logger.exception("%s: the wheels could not be stopped at disconnect", type(self).__name__)
        super().disconnect()
    # ------------------------------------------------------------------------------------------ for drivers

    def _stopped_since(self, stops: int) -> bool:
        """True once latched or once a stop came after the count ``stops`` was read."""
        return self._latched or self._stops != stops

    def _wait(self, seconds: float, stops: int) -> bool:
        """Sleep ``seconds``, waking at once on a stop. True when the time was up with no stop since ``stops``."""
        with self._stop_cond:
            self._stop_cond.wait_for(lambda: self._stopped_since(stops), timeout=max(0.0, seconds))
        return not self._stopped_since(stops)

    def _arm_move(self, what: str, run: Callable[[int], bool]) -> bool:
        """Run one arm move: False with nothing sent once latched, ``RuntimeError`` while another arm move runs.
        ``run`` gets the stop count read before anything else."""
        stops = self._stops            # first, so a stop that comes while this starts ends the move too
        if self._latched:
            logger.warning("%s: %s not sent: the robot was stopped by the user", type(self).__name__, what)
            return False
        if not self._arm_lock.acquire(blocking=False):
            raise RuntimeError(f"{type(self).__name__}'s arm is already moving: one arm move at a time")
        try:
            if self._stopped_since(stops):
                return False
            return bool(run(stops))
        finally:
            self._arm_lock.release()

    @abstractmethod
    def _do_move_base(self, vx: float, vy: float, vyaw: float) -> None:
        """Set the checked base speed. Raise ``RuntimeError`` with the robot's answer in words when it refuses."""

    @abstractmethod
    def _do_stop_base(self) -> None:
        """Set the wheels' speed to zero, leaving them able to hold the base still. Safe at any time, also before
        connect and after disconnect, and from any thread."""

    @abstractmethod
    def _do_freeze_arm(self) -> None:
        """Hold the arm where it is now. Never turns its motors off. Safe at any time, also before connect and after
        disconnect, and from any thread; never waits on a move."""

    # ------------------------------------------------------------------------------------------ the tick
    def _drive(self, vx: float, vy: float, vyaw: float, stops: int) -> None:
        with self._send_lock:
            try:
                self._do_move_base(vx, vy, vyaw)
            finally:
                if self._stopped_since(stops):
                    self._set_deadline(None)
                    self._do_stop_base()
                else:
                    # Also when the send raised: a speed whose answer did not come may still reach the wheels.
                    self._set_deadline(time.monotonic() + self.BASE_TICK_S)
                    self._start_ticker()

    def _drive_for(self, vx: float, vy: float, vyaw: float, seconds: float, stops: int) -> bool:
        """Send the speed every half ``BASE_TICK_S`` for ``seconds``. False on a stop; the caller stops the wheels."""
        deadline = time.monotonic() + seconds
        while True:
            if self._stopped_since(stops):
                return False
            left = deadline - time.monotonic()
            if left <= 0:
                return True
            self._drive(vx, vy, vyaw, stops)
            if not self._wait(min(left, self.BASE_TICK_S / 2), stops):
                return False

    def _set_deadline(self, when: float | None) -> None:
        with self._tick_cond:
            self._base_deadline = when
            self._tick_cond.notify_all()

    def _start_ticker(self) -> None:
        with self._tick_cond:
            if self._ticker is not None and self._ticker.is_alive():
                return
            closing = threading.Event()
            self._ticker_closing = closing
            self._ticker = threading.Thread(target=self._tick, args=(closing,), daemon=True,
                                            name=f"{type(self).__name__}-base-tick")
            self._ticker.start()

    def _end_ticker(self) -> None:
        with self._tick_cond:
            ticker, self._ticker = self._ticker, None
            self._ticker_closing.set()
            self._tick_cond.notify_all()
        if ticker is not None and ticker is not threading.current_thread():
            ticker.join(2.0)

    def _tick(self, closing: threading.Event) -> None:
        while True:
            with self._tick_cond:
                while not closing.is_set():
                    deadline = self._base_deadline
                    now = time.monotonic()
                    if deadline is not None and now >= deadline:
                        break
                    self._tick_cond.wait(None if deadline is None else deadline - now)
                if closing.is_set():
                    return
                self._base_deadline = None
            with self._send_lock:
                if self._base_deadline is not None:
                    continue           # a new speed came while this waited for the send: it stands
                try:
                    self._do_stop_base()
                except Exception:  # noqa: BLE001 - the tick goes on and tries again
                    # A stalled app sends nothing more, so the tick retries until a stop goes through.
                    logger.exception("%s: the base tick could not stop the wheels; trying again in %.1f s",
                                     type(self).__name__, self.BASE_TICK_RETRY_S)
                    self._set_deadline(time.monotonic() + self.BASE_TICK_RETRY_S)
                else:
                    logger.info("%s: no move_base for %.1f s: the wheels are stopped", type(self).__name__,
                                self.BASE_TICK_S)
    # ------------------------------------------------------------------------------------------ checks

    _refuse = staticmethod(HeadRobot._refuse)

    def _caps_of_base(self) -> tuple[float, float]:
        """``max_base_speed_m_s`` and ``max_vyaw_rad_s``, each a finite number above zero, else ``LimitsError``."""
        from monorobot.hal.capabilities import normalize_capabilities

        caps = normalize_capabilities(getattr(type(self), "CAPABILITIES", None))
        out = []
        for key in ("max_base_speed_m_s", "max_vyaw_rad_s"):
            value = caps.get(key)
            if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value) \
                    or value <= 0:
                raise LimitsError(
                    f"{type(self).__name__} declares CAPABILITIES[{key!r}] as {value!r}, not a number above zero, "
                    "so the base is not driven"
                )
            out.append(float(value))
        return out[0], out[1]

    def _within_caps(self, method: str, vx: float, vy: float, vyaw: float) -> None:
        speed_cap, turn_cap = self._caps_of_base()
        speed = math.hypot(vx, vy)
        if speed > speed_cap:
            raise SafetyViolation(
                f"{method}: speed {speed:.3f} m/s is above {speed_cap:.3f} m/s; refused, nothing was sent"
            )
        if abs(vyaw) > turn_cap:
            raise SafetyViolation(
                f"{method}: vyaw {vyaw:.3f} rad/s is outside {-turn_cap:.3f}..{turn_cap:.3f} rad/s; refused, "
                "nothing was sent"
            )


# The arms of a base with two arms, in the order its joints, limits and grips are given.
MOBILE_PAIR_SIDES: tuple[str, str] = ("left", "right")


class MobileBimanualRobot(RobotBase, LocomotionMixin, ManipulatorMixin):
    """A base that drives, with two arms on it (XLeRobot). Units are metres, radians and seconds.

    The base, its tick and its checks are ``MobileArmRobot``'s own functions. ``get_left_arm()`` and
    ``get_right_arm()`` drive one arm each; the robot's own ``move_joints`` takes the left arm's joints, then the
    right's, and its gripper calls act on both grippers. Drivers implement the arm calls, the two views and the
    ``_do_*`` hooks, and run each arm move through ``_arm_move``, one move at a time on each arm.
    """

    BASE_TICK_S: float = MobileArmRobot.BASE_TICK_S
    NAVIGATE_SPEED_SHARE: float = MobileArmRobot.NAVIGATE_SPEED_SHARE
    NAVIGATE_MAX_M: float = MobileArmRobot.NAVIGATE_MAX_M
    NAVIGATE_MAX_S: float = MobileArmRobot.NAVIGATE_MAX_S
    RPC_TIMEOUT_S: float = MobileArmRobot.RPC_TIMEOUT_S
    BASE_TICK_RETRY_S: float = MobileArmRobot.BASE_TICK_RETRY_S

    def __init__(self) -> None:
        super().__init__()
        # The state MobileArmRobot's base calls read, under the same names.
        self._stops = 0
        self._stop_cond = threading.Condition()
        self._latched = False
        self._navigate_lock = threading.Lock()
        self._send_lock = threading.Lock()
        self._tick_cond = threading.Condition()
        self._base_deadline: float | None = None
        self._ticker: threading.Thread | None = None
        self._ticker_closing = threading.Event()
        self._arm_locks = {side: threading.Lock() for side in MOBILE_PAIR_SIDES}

    # ------------------------------------------------------------------------------------------ base
    move_base = MobileArmRobot.move_base
    navigate_to = MobileArmRobot.navigate_to
    stop_base = MobileArmRobot.stop_base
    # ------------------------------------------------------------------------------------------ stop

    def emergency_stop(self) -> None:
        """Count a stop, so a move under way sends nothing more and returns False, then stop the wheels and then
        freeze both arms. Safe at any time and from any thread; never waits on a move."""
        with self._stop_cond:
            self._stops += 1
            self._stop_cond.notify_all()
        self._set_deadline(None)
        try:
            self._do_stop_base()
        finally:
            self._do_freeze_arms()

    _stop_and_latch = MobileArmRobot._stop_and_latch

    def connect(self) -> bool:
        if self._latched:
            logger.error("%s was stopped by the user: this driver does not start it again (start a new one)",
                         type(self).__name__)
            return False
        return super().connect()

    def disconnect(self) -> None:
        """Stop the wheels here whatever ``_do_disconnect`` does, since the tick that would have stopped them ends."""
        self._end_ticker()
        with self._send_lock:
            self._set_deadline(None)
            try:
                self._do_stop_base()
            except Exception:  # noqa: BLE001 - the disconnect goes on; the driver's own disconnect comes next
                logger.exception("%s: the wheels could not be stopped at disconnect", type(self).__name__)
        super().disconnect()
    # ------------------------------------------------------------------------------------------ for drivers

    _stopped_since = MobileArmRobot._stopped_since
    _wait = MobileArmRobot._wait

    def _arm_move(self, what: str, run: Callable[[int], bool],
                  sides: tuple[str, ...] = MOBILE_PAIR_SIDES) -> bool:
        """Run one move of the arms in ``sides``: False with nothing sent once latched, ``RuntimeError`` while
        another move of one of those arms runs. ``run`` gets the stop count read before anything else."""
        stops = self._stops            # first, so a stop that comes while this starts ends the move too
        unknown = [side for side in sides if side not in self._arm_locks]
        if unknown or not sides:
            raise ValueError(f"{what}: {sides!r} names no arm of {MOBILE_PAIR_SIDES}")
        if self._latched:
            logger.warning("%s: %s not sent: the robot was stopped by the user", type(self).__name__, what)
            return False
        taken: list[threading.Lock] = []
        try:
            for side in sides:
                if not self._arm_locks[side].acquire(blocking=False):
                    raise RuntimeError(
                        f"{type(self).__name__}'s {side} arm is already moving: one move at a time on each arm"
                    )
                taken.append(self._arm_locks[side])
            if self._stopped_since(stops):
                return False
            return bool(run(stops))
        finally:
            for lock in reversed(taken):
                lock.release()

    @abstractmethod
    def get_left_arm(self) -> ManipulatorMixin: ...

    @abstractmethod
    def get_right_arm(self) -> ManipulatorMixin: ...

    @abstractmethod
    def _do_move_base(self, vx: float, vy: float, vyaw: float) -> None:
        """Set the checked base speed. Raise ``RuntimeError`` with the robot's answer in words when it refuses."""

    @abstractmethod
    def _do_stop_base(self) -> None:
        """Set the wheels' speed to zero, leaving them able to hold the base still. Safe at any time, also before
        connect and after disconnect, and from any thread."""

    @abstractmethod
    def _do_freeze_arms(self) -> None:
        """Hold both arms where they are now. Never turns a motor off. Safe at any time, also before connect and
        after disconnect, and from any thread; never waits on a move."""

    # ------------------------------------------------------------------------------------------ the tick
    _drive = MobileArmRobot._drive
    _drive_for = MobileArmRobot._drive_for
    _set_deadline = MobileArmRobot._set_deadline
    _start_ticker = MobileArmRobot._start_ticker
    _end_ticker = MobileArmRobot._end_ticker
    _tick = MobileArmRobot._tick

    # ------------------------------------------------------------------------------------------ checks
    _refuse = staticmethod(HeadRobot._refuse)
    _caps_of_base = MobileArmRobot._caps_of_base
    _within_caps = MobileArmRobot._within_caps

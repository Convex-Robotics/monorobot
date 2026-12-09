"""Kinematic twins: one simulated adapter for any arm with a URDF, built from a description of that arm.

A twin stands in for a real arm type: an app made for the real arm runs on it if it uses the calls below (the real
drivers' other calls are not there). It needs no hardware, no extra and
no download: its joints live in the state file ``~/.monorobot/sim/<robot_id>.json`` (``monorobot.hal.sim``), its
forward and inverse kinematics come from the real arm's URDF through ikpy (``URDFChainKinematics``), and its joint
limits are exactly the real driver's ``CAPABILITIES``. It does not run the robot's own software: there is no
controller, firmware or motion planner of the maker in it, so it says where the arm would go, not how the real arm
would get there.

- ``move_joints(joints, speed)`` moves every joint on a straight line in joint space, each joint at most at
  ``min(speed, max_speed)`` of its top speed (the arm's top joint speed, or the joint's own where the description
  gives one), so the move takes as long as its slowest joint needs, and blocks until the arm is there (True) or a stop
  cuts in (False). A target outside the limits is refused with ``ValueError`` before anything moves, as the real
  drivers do.
- ``move_to_pose(position, orientation, speed)`` moves the tip frame on a straight line to the pose in the base
  frame (``orientation`` None keeps the present one), at ``speed`` m/s capped by ``max_tool_speed_m_s``. Every
  waypoint is solved before anything moves; a pose out of reach, or a line that would need a jump of the joints,
  returns False with the arm unmoved. The joints keep to the driver's ``CAPABILITIES`` limits: on the FR3 that is
  the rectangular set, though the real FR3's ``move_to_pose`` is bounded only by the arm's own limits.
- ``move_to_home()`` moves at the real driver's home speed, and ``max_speed`` and ``max_tool_speed_m_s`` default to
  the real driver's.
- ``emergency_stop()`` freezes the arm where it is, motors on, so every twin's type says it ``stops``. A twin does
  not act out the real arm's own stop (the Piper's slow lowering, say). ``_stop_and_latch()`` also refuses every
  later move and connect.
- The gripper, on a twin of an arm whose driver has one: ``gripper_open(width)`` with ``width`` in metres up to the
  stroke, ``gripper_close()``, ``gripper_get_width()`` 0.0 closed to 1.0 open. A twin of an arm with no gripper
  returns False from the gripper calls, as its driver does with none set.
- ``disconnect()`` leaves the arm where it is, motors off; the next connect starts from there.
"""

from __future__ import annotations

import copy
import logging
import math
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from monorobot.hal.base import ArmRobot
from monorobot.hal.protocol import TelemetryFrame
from monorobot.hal.sim.arm import SimArm, SimStateError, positive_scale

logger = logging.getLogger(__name__)

# The longest move a call may ask for, in real time; a slower one is refused before anything moves.
MAX_MOVE_S = 90.0
# A Cartesian move is solved at waypoints this far apart, and this many radians of turn apart.
STEP_M = 0.01
STEP_RAD = 0.05
# A waypoint IK misses by more than this is out of reach; consecutive waypoints further apart than this, on any
# joint, mean the straight line passes a singularity.
REACH_TOLERANCE_M = 0.001
TURN_TOLERANCE_RAD = 0.01
MAX_JOINT_STEP_RAD = 0.35
# How much longer than its estimate a move may take before it is given up.
SLACK_S = 2.0


# The settings a twin may take, each only when its real driver takes it too.
TWIN_SETTINGS = frozenset({"max_speed", "max_tool_speed_m_s", "home_joints"})


@dataclass(frozen=True)
class ArmDescription:
    """What a twin needs to know about the arm it stands in for."""

    slug: str                                  # the twin's own type
    name: str                                  # shown in messages: "Simulated xArm 6"
    stands_in_for: str                         # the real type
    capabilities: dict[str, Any]               # the real driver's CAPABILITIES, joint limits in radians
    urdf: Path
    urdf_joints: tuple[str, ...]               # the chain's movable joints in the URDF, root first
    tip_frame: str                             # the URDF link whose pose the real driver reports
    home_rad: tuple[float, ...]                # the real driver's default home pose
    top_joint_speed_rad_s: float               # what ``speed`` 1.0 means for the joint that leads
    # What ``speed`` 1.0 means for each joint, where the real driver gives each its own; None: the top on every one.
    joint_speeds_rad_s: tuple[float, ...] | None = None
    gripper_stroke_m: float | None = None      # None: the real driver drives no gripper by default
    # The real driver's defaults, so an app moves on the twin as fast as on the arm.
    max_speed: float = 0.25                    # the top ``speed`` fraction of a joint move
    max_tool_speed_m_s: float = 0.25           # the top tip speed of ``move_to_pose``
    home_speed: float = 0.1                    # the ``speed`` of ``move_to_home``
    # Which of ``max_speed``, ``max_tool_speed_m_s`` and ``home_joints`` the real driver takes as a setting. The
    # twin refuses the others, so a settings file made for the twin fits the real arm.
    settings: frozenset[str] = TWIN_SETTINGS
    max_move_s: float = MAX_MOVE_S              # the longest move the real driver takes, in seconds

    @property
    def joint_speeds(self) -> tuple[float, ...]:
        """Each joint's speed in rad/s at ``speed`` 1.0."""
        if self.joint_speeds_rad_s is None:
            return (self.top_joint_speed_rad_s,) * self.dof
        return self.joint_speeds_rad_s

    @property
    def limits_rad(self) -> tuple[tuple[float, float], ...]:
        caps = self.capabilities
        return tuple(zip(caps["joint_limits_lo"], caps["joint_limits_hi"], strict=True))

    @property
    def dof(self) -> int:
        return int(self.capabilities["dof"])

    def check(self) -> None:
        """Raise ``ValueError`` for a description whose parts disagree."""
        if len(self.urdf_joints) != self.dof or len(self.home_rad) != self.dof:
            raise ValueError(f"{self.slug}: {self.dof} joints, {len(self.urdf_joints)} URDF joints and "
                             f"{len(self.home_rad)} home angles")
        if bool(self.capabilities.get("has_gripper")) != (self.gripper_stroke_m is not None):
            raise ValueError(f"{self.slug}: a gripper stroke goes with a driver that has a gripper, and only then")
        for i, (value, (lo, hi)) in enumerate(zip(self.home_rad, self.limits_rad, strict=True)):
            if not lo <= value <= hi:
                raise ValueError(f"{self.slug}: home joint {i} at {value} is outside {lo}..{hi}")
        if not self.urdf.is_file():
            raise ValueError(f"{self.slug}: no URDF at {self.urdf}")
        if not (0.0 < self.max_speed <= 1.0 and 0.0 < self.home_speed <= 1.0 and 0.0 < self.max_tool_speed_m_s):
            raise ValueError(f"{self.slug}: its speeds must be above 0, and its speed fractions at most 1")
        if self.joint_speeds_rad_s is not None and (
                len(self.joint_speeds_rad_s) != self.dof or not all(v > 0.0 for v in self.joint_speeds_rad_s)):
            raise ValueError(f"{self.slug}: one joint speed above 0 for each of its {self.dof} joints")
        if not self.max_move_s > 0.0:
            raise ValueError(f"{self.slug}: its longest move must be above 0 s")
        if not self.settings <= TWIN_SETTINGS:
            raise ValueError(f"{self.slug}: a twin's settings are among {sorted(TWIN_SETTINGS)}")


def real_capabilities(cls: type) -> dict[str, Any]:
    """A copy of a real driver class's ``CAPABILITIES``."""
    return copy.deepcopy(dict(cls.CAPABILITIES))


_kinematics: dict[str, Any] = {}
_kinematics_lock = threading.Lock()


def kinematics(description: ArmDescription) -> Any:
    """The twin's FK and IK (``URDFChainKinematics``), bounded by the real driver's limits; built once."""
    with _kinematics_lock:
        found = _kinematics.get(description.slug)
        if found is None:
            from monorobot.hal.kinematics import URDFChainKinematics

            found = URDFChainKinematics(description.urdf, description.urdf_joints, target_frame=description.tip_frame,
                                        joint_limits_rad=description.limits_rad)
            _kinematics[description.slug] = found
        return found


def _positive(name: str, value: Any, top: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) \
            or not 0.0 < value <= top:
        raise ValueError(f"{name} must be a number above 0 and at most {top}, not {value!r}")
    return float(value)


def _finite(values: Any, count: int, what: str) -> tuple[float, ...]:
    try:
        out = tuple(float(v) for v in values)
    except (TypeError, ValueError):
        raise ValueError(f"{what} must be {count} numbers") from None
    if len(out) != count:
        raise ValueError(f"{what} must be {count} numbers, not {len(out)}")
    if not all(math.isfinite(v) for v in out):
        raise ValueError(f"{what} holds a number that is not finite: {list(out)}")
    return out


def _turn(a: np.ndarray, b: np.ndarray) -> float:
    """The angle in radians between two rotation matrices."""
    cosine = (float(np.trace(a.T @ b)) - 1.0) / 2.0
    return math.acos(max(-1.0, min(1.0, cosine)))


class SimArmAdapter(ArmRobot):
    """A kinematic twin. Use the subclass of the arm (``SimXArm6Adapter``, ...): each carries its description.

    ``robot_id`` names the state file ``<state_dir>/<robot_id>.json`` (``robot_id`` defaults to the twin's robot
    type, as a real arm's id does; ``state_dir`` to ``~/.monorobot/sim``). ``max_speed``: the top ``speed``
    fraction any joint move runs at (0..1). ``max_tool_speed_m_s``: the top tip speed of ``move_to_pose``.
    ``home_joints``: the pose of ``move_to_home()``, in radians. Each defaults to the real driver's default, and a
    twin takes only the ones its real driver takes (the FR3's takes none of them): another is refused with
    ``ValueError``. ``time_scale`` is for tests: how much faster than real time the arm moves.
    """

    SIMULATED = True
    DESCRIPTION: ClassVar[ArmDescription]
    STANDS_IN_FOR: ClassVar[str]
    CAPABILITIES: ClassVar[dict[str, Any]]
    # Where a newly added arm starts, in degrees: the real driver's home. Serve writes it into the state file.
    START_POSE_DEG: ClassVar[tuple[float, ...]]
    # A call may wait for the longest move, then stop and answer.
    RPC_TIMEOUT_S = MAX_MOVE_S * 1.5 + 30.0
    DISCONNECT_TIMEOUT_S = 5.0
    TELEMETRY_HZ = 30.0

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """A twin's class names its ``DESCRIPTION``; its real type, capabilities and start pose follow from it, on
        the class itself."""
        super().__init_subclass__(**kwargs)
        description = cls.__dict__.get("DESCRIPTION")
        if description is None:
            return
        description.check()
        cls.STANDS_IN_FOR = description.stands_in_for
        cls.CAPABILITIES = copy.deepcopy(description.capabilities)
        cls.START_POSE_DEG = tuple(math.degrees(v) for v in description.home_rad)

    def __init__(
        self,
        robot_id: str | None = None,
        *,
        state_dir: str | Path | None = None,
        max_speed: float | None = None,
        max_tool_speed_m_s: float | None = None,
        home_joints: list[float] | None = None,
        time_scale: float = 1.0,
    ) -> None:
        super().__init__()
        description = self.DESCRIPTION
        given = {"max_speed": max_speed, "max_tool_speed_m_s": max_tool_speed_m_s, "home_joints": home_joints}
        for name, value in given.items():
            if value is not None and name not in description.settings:
                raise ValueError(f"{name}: the real arm's driver takes no such setting, so its twin takes none")
        self.max_speed = _positive("max_speed", description.max_speed if max_speed is None else max_speed, 1.0)
        self.max_tool_speed_m_s = _positive(
            "max_tool_speed_m_s", description.max_tool_speed_m_s if max_tool_speed_m_s is None else max_tool_speed_m_s,
            2.0)
        self._limits = description.limits_rad
        home = description.home_rad if home_joints is None else home_joints
        self._home = self._joint_target(home, "home_joints")
        if robot_id is None:  # As a real arm's id defaults to its type.
            robot_id = description.slug
        self._arm = SimArm(
            slug=description.slug, label=description.name, robot_id=robot_id, state_dir=state_dir,
            time_scale=positive_scale(time_scale), start_pose_deg=np.degrees(np.asarray(description.home_rad)),
            limits_deg=[(math.degrees(lo), math.degrees(hi)) for lo, hi in self._limits], start_words="at home",
        )
        self._stops = 0
        self._latched = False
        self._move_lock = threading.Lock()
        self._kin_lock = threading.Lock()
        self._gripper_warned = False

    # ------------------------------------------------------------------------------------------ checks

    def _joint_target(self, joints: Any, what: str = "joints") -> tuple[float, ...]:
        names = self.DESCRIPTION.urdf_joints
        target = _finite(joints, len(self._limits), what)
        for i, (value, (lo, hi)) in enumerate(zip(target, self._limits, strict=True)):
            if not lo <= value <= hi:
                raise ValueError(f"{what}: joint {i} ({names[i]}) at {value:.4f} rad is outside {lo:.4f}..{hi:.4f}")
        return target

    def _refused_by_latch(self, what: str) -> bool:
        if self._latched:
            logger.warning("%s: %s not done: the arm was stopped by the user", self.DESCRIPTION.name, what)
            return True
        return False

    def _one_move(self) -> threading.Lock:
        if not self._move_lock.acquire(blocking=False):
            raise RuntimeError(f"{self.DESCRIPTION.name} is already moving: one move at a time")
        return self._move_lock

    def _stopped_since(self, stops: int) -> Callable[[], bool]:
        return lambda: self._latched or self._stops != stops

    # ------------------------------------------------------------------------------------------ connect

    def _do_connect(self) -> bool:
        arm = self._arm
        name = self.DESCRIPTION.name
        if self._latched:
            logger.error("%s was stopped by the user: this driver does not start it again (start a new one)", name)
            return False
        if arm.session:
            return not arm.unplugged
        try:
            state = arm.load()
        except SimStateError as exc:
            logger.error("%s", exc)
            return False
        if state is not None and state.get("connected") is False:
            logger.error("%s %s is unplugged (simulated); plug it in first.", name, arm.robot_id)
            return False
        if state is not None and state.get("powered") is False:
            logger.error("%s %s: its motors' power is off (simulated). Switch its power on.", name, arm.robot_id)
            return False
        with arm.lock:
            arm.torque_on = True
            arm.held = False
            arm.goal = arm.q.copy()
            arm.gripper_goal = arm.gripper
        try:
            arm.write()
        except OSError as exc:
            logger.error("%s: could not write %s: %s", name, arm.path, exc)
            return False
        arm.start()
        try:
            kinematics(self.DESCRIPTION)
        except Exception as exc:  # noqa: BLE001 - reads and joint moves still work
            logger.warning("%s: no FK/IK (%s); poses read as the identity and move_to_pose fails.", name, exc)
        logger.info("%s connected (id=%s)", name, arm.robot_id)
        return True

    def _do_disconnect(self) -> None:
        """Leave the arm where it is, motors off."""
        arm = self._arm
        if not arm.session:
            return
        with arm.lock:
            arm.freeze()
            arm.torque_on = False
            arm.held = False
        arm.stop()

    def is_connected(self) -> bool:
        return self._arm.session and not self._arm.unplugged

    # ------------------------------------------------------------------------------------------ stop

    def emergency_stop(self) -> None:
        """Freeze the arm where it is. Safe at any time and from any thread; a move in progress returns False."""
        self._stops += 1   # first, so a running move sees it at once
        arm = self._arm
        with arm.lock:     # after any goal that passed its stop check: the freeze comes last
            if not arm.session or arm.unplugged:
                return
            arm.freeze()
        arm.write_soon()
        logger.warning("%s: stopped where it is", self.DESCRIPTION.name)

    def _stop_and_latch(self) -> None:
        """Latch, then stop. Once latched nothing moves and connect is refused. Nothing unlatches."""
        self._latched = True
        self.emergency_stop()

    # ------------------------------------------------------------------------------------------ state

    def get_joint_positions(self) -> list[float]:
        """The joint angles in radians, in the real driver's order."""
        self._arm.check()
        self._arm.advance()
        return self._arm.joints_rad()

    def get_end_effector_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """The tip frame's position (metres) and quaternion (qx, qy, qz, qw) in the base frame, from FK."""
        from monorobot.hal.kinematics import xyz_quat_from_pose

        joints = self.get_joint_positions()
        kin = kinematics(self.DESCRIPTION)
        with self._kin_lock:
            return xyz_quat_from_pose(kin.fk(joints))

    def get_telemetry(self) -> TelemetryFrame:
        arm = self._arm
        joints = self.get_joint_positions()
        with arm.lock:
            opening = arm.gripper
            moving = arm.moving
        try:
            position, quat = self.get_end_effector_pose()
            pose = [*position.tolist(), *quat.tolist()]
        except Exception as exc:  # noqa: BLE001 - a frame without a pose beats no frame
            logger.debug("%s telemetry FK unavailable, using identity: %s", self.DESCRIPTION.slug, exc)
            pose = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        has_gripper = self.DESCRIPTION.gripper_stroke_m is not None
        return TelemetryFrame(
            ts=time.time(), robot=self.DESCRIPTION.slug, joints=joints, pose=pose,
            gripper=(1.0 - opening) if has_gripper else 0.0,      # TelemetryFrame: 0.0 open, 1.0 closed
            is_moving=moving,
        )

    # ------------------------------------------------------------------------------------------ motion

    def _send(self, goal_rad: Sequence[float], gripper: float | None, stops: int, cap_rad_s: float) -> bool:
        """Set a new goal, unless a stop came since the move began (then False, nothing set)."""
        arm = self._arm
        with arm.lock:
            if self._stopped_since(stops)():
                return False
            arm.check()
            arm.advance()
            arm.set_goal(np.degrees(np.asarray(goal_rad, dtype=float)), gripper, cap_deg_s=math.degrees(cap_rad_s))
            arm.held = False
        return True

    def _wait(self, stops: int, timeout_s: float) -> bool:
        if not self._arm.wait_until_reached(self._stopped_since(stops), timeout_s):
            if not self._stopped_since(stops)():
                logger.warning("%s: the move ended before the target", self.DESCRIPTION.name)
            return False
        return True

    def joint_speed(self, speed: float) -> float:
        """The leading joint's speed in rad/s for a ``speed`` fraction: ``min(speed, max_speed)`` of the top."""
        speed = _positive("speed", speed, 1.0)
        return min(speed, self.max_speed) * self.DESCRIPTION.top_joint_speed_rad_s

    def joint_move_seconds(self, start: Sequence[float], target: Sequence[float], speed: float) -> float:
        """Simulated seconds a joint move from ``start`` to ``target`` takes at a ``speed`` fraction: the longest any
        joint needs at ``min(speed, max_speed)`` of its top speed."""
        fraction = min(_positive("speed", speed, 1.0), self.max_speed)
        return max(abs(a - b) / (fraction * top)
                   for a, b, top in zip(target, start, self.DESCRIPTION.joint_speeds, strict=True))

    def move_joints(self, joints: list[float], speed: float = 0.5) -> bool:
        """Move every joint to ``joints`` (radians). ``speed``: 0..1 of each joint's top speed, capped by
        ``max_speed``. Blocks until there (True) or stopped (False)."""
        target = self._joint_target(joints)
        v = self.joint_speed(speed)
        if self._refused_by_latch("move_joints"):
            return False
        lock = self._one_move()
        try:
            stops = self._stops
            arm = self._arm
            start = self.get_joint_positions()
            travel = max(abs(a - b) for a, b in zip(target, start, strict=True))
            seconds = self.joint_move_seconds(start, target, speed)
            if seconds > 0.0:
                v = travel / seconds        # the leading joint's speed, so every joint keeps to its own
            estimate = seconds / arm.time_scale
            longest = self.DESCRIPTION.max_move_s
            if estimate > longest:
                raise ValueError(f"this move would take about {estimate:.0f} s, more than {longest:.0f} s: "
                                 f"raise speed or move a shorter way")
            if not self._send(target, None, stops, v):
                return False
            return self._wait(stops, 1.5 * estimate + SLACK_S)
        finally:
            lock.release()

    def move_to_home(self) -> bool:
        """``move_joints`` to the home pose (``home_joints``) at the real driver's home speed."""
        return self.move_joints(list(self._home), speed=self.DESCRIPTION.home_speed)

    def _plan(self, start: np.ndarray, position: tuple[float, ...],
              quat: tuple[float, ...] | None) -> list[np.ndarray] | None:
        """Joint solutions along the straight line from the tip's present pose, or None when one is missed."""
        from monorobot.hal.kinematics import cartesian_path, pose_from_xyz_quat

        name = self.DESCRIPTION.name
        kin = kinematics(self.DESCRIPTION)
        with self._kin_lock:
            here = kin.fk(start)
        target = pose_from_xyz_quat(position, quat)
        if quat is None:
            target[:3, :3] = here[:3, :3]
        distance = float(np.linalg.norm(target[:3, 3] - here[:3, 3]))
        turn = _turn(here[:3, :3], target[:3, :3])
        count = max(2, math.ceil(distance / STEP_M) + 1, math.ceil(turn / STEP_RAD) + 1)
        q = np.asarray(start, dtype=float)
        plan = []
        for i, waypoint in enumerate(cartesian_path(here, target, count)[1:], start=1):
            with self._kin_lock:
                solved, _, missed = kin.ik_converge(waypoint, q, orientation_weight=1.0, pos_tol_m=REACH_TOLERANCE_M)
                reached = kin.fk(solved)
            solved = np.asarray(solved, dtype=float)
            if not (np.all(np.isfinite(solved)) and math.isfinite(missed)) or missed > REACH_TOLERANCE_M \
                    or _turn(reached[:3, :3], waypoint[:3, :3]) > TURN_TOLERANCE_RAD:
                logger.error("%s move_to_pose: waypoint %d of %d is out of reach; the arm was not moved", name, i,
                             count - 1)
                return None
            if float(np.max(np.abs(solved - q))) > MAX_JOINT_STEP_RAD:
                logger.error("%s move_to_pose: the straight line needs a jump of the joints at waypoint %d of %d (a "
                             "singularity on the way); the arm was not moved", name, i, count - 1)
                return None
            plan.append(solved)
            q = solved
        return plan

    def move_to_pose(
        self,
        position: tuple[float, float, float],
        orientation: tuple[float, float, float, float] | None = None,
        speed: float = 0.1,
    ) -> bool:
        """Move the tip frame in a straight line to ``position`` (metres, base frame) and ``orientation`` (qx, qy,
        qz, qw; None keeps the present one). ``speed``: the tip's speed in m/s, capped by ``max_tool_speed_m_s``.
        False, with the arm unmoved, when the pose is out of reach."""
        xyz = _finite(position, 3, "position")
        quat = None if orientation is None else _finite(orientation, 4, "orientation")
        if quat is not None and math.sqrt(sum(v * v for v in quat)) < 1e-9:
            raise ValueError("orientation is a quaternion of length zero")
        v = min(_positive("speed", speed, math.inf), self.max_tool_speed_m_s)
        caps = self.CAPABILITIES
        distance = math.sqrt(sum(c * c for c in xyz))
        if distance > caps["max_reach_m"]:
            raise ValueError(f"{xyz} is {distance:.3f} m from the base, past the arm's reach of "
                             f"{caps['max_reach_m']} m")
        if xyz[2] < caps["min_z_m"]:
            raise ValueError(f"z = {xyz[2]:.3f} m is below the plane the base stands on")
        if self._refused_by_latch("move_to_pose"):
            return False
        lock = self._one_move()
        try:
            stops = self._stops
            arm = self._arm
            start = np.asarray(self.get_joint_positions(), dtype=float)
            plan = self._plan(start, xyz, quat)
            if plan is None:
                return False
            tops = np.asarray(self.DESCRIPTION.joint_speeds, dtype=float)
            top = self.DESCRIPTION.top_joint_speed_rad_s
            kin = kinematics(self.DESCRIPTION)
            periods, caps_rad_s = [], []
            q = start
            for solved in plan:
                with self._kin_lock:
                    step_m = float(np.linalg.norm(kin.fk(solved)[:3, 3] - kin.fk(q)[:3, 3]))
                step = np.abs(solved - q)
                joints_s = float(np.max(step / tops))
                periods.append(max(step_m / v, joints_s) / arm.time_scale)
                # The leading joint's speed that keeps every joint to its own top speed.
                caps_rad_s.append(float(np.max(step)) / joints_s if joints_s > 0.0 else top)
                q = solved
            if sum(periods) > self.DESCRIPTION.max_move_s:
                raise ValueError(f"this move would take about {sum(periods):.0f} s, more than "
                                 f"{self.DESCRIPTION.max_move_s:.0f} s: "
                                 f"raise speed")
            stopped = self._stopped_since(stops)
            for solved, period, cap in zip(plan, periods, caps_rad_s, strict=True):
                if not self._send(solved, None, stops, cap):
                    return False
                deadline = time.monotonic() + period
                while (left := deadline - time.monotonic()) > 0:
                    if stopped():
                        return False
                    time.sleep(min(left, 0.005))
            return self._wait(stops, SLACK_S + sum(periods))
        finally:
            lock.release()

    # ------------------------------------------------------------------------------------------ gripper

    def _no_gripper(self) -> bool:
        if not self._gripper_warned:
            self._gripper_warned = True
            logger.warning("%s: the real driver drives no gripper by default, so neither does this twin: gripper "
                           "calls do nothing and return False", self.DESCRIPTION.name)
        return False

    def _grip(self, opening: float) -> bool:
        if self._refused_by_latch("the gripper move"):
            return False
        lock = self._one_move()
        try:
            stops = self._stops
            here = self.get_joint_positions()
            if not self._send(here, opening, stops, self.DESCRIPTION.top_joint_speed_rad_s):
                return False
            return self._wait(stops, SLACK_S + 1.0 / self._arm.time_scale)
        finally:
            lock.release()

    def gripper_open(self, width: float | None = None) -> bool:
        """Open the gripper: fully with ``width`` None, else to ``width`` metres. False on a twin with no gripper."""
        stroke = self.DESCRIPTION.gripper_stroke_m
        if width is not None:
            width = float(width)
            top = stroke if stroke is not None else math.inf
            if not math.isfinite(width) or not 0.0 <= width <= top:
                raise ValueError(f"width must be 0 to {top} m, not {width!r}")
        if stroke is None:
            return self._no_gripper()
        return self._grip(1.0 if width is None else width / stroke)

    def gripper_close(self, force: float = 10.0) -> bool:
        """Close the gripper. ``force`` is not simulated. False on a twin with no gripper."""
        _positive("force", force, math.inf)
        if self.DESCRIPTION.gripper_stroke_m is None:
            return self._no_gripper()
        return self._grip(0.0)

    def gripper_get_width(self) -> float:
        """How far open the gripper is, 0.0 closed to 1.0 open; 0.0 on a twin with no gripper."""
        if self.DESCRIPTION.gripper_stroke_m is None:
            return 0.0
        self._arm.check()
        with self._arm.lock:
            return float(self._arm.gripper)


__all__ = ["MAX_MOVE_S", "TWIN_SETTINGS", "ArmDescription", "SimArmAdapter", "kinematics", "real_capabilities"]

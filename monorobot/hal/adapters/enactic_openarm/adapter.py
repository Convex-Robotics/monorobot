"""OpenArm 2.0 and 1.0 by Enactic: one arm, two arms, and their leaders, over CAN-FD. Preview.

Each arm has its own bus, brought up by the owner, for example
``sudo ip link set can0 type can bitrate 1000000 dbitrate 5000000 fd on`` then ``up``. A Stop holds the arm with
its motors on only while this process and the bus live: after that the motors' timeout turns them off and the arm
falls. MIT mode has no gravity term, so a loaded joint sits below its target by its gravity torque over its stiffness.
"""

from __future__ import annotations

import functools
import logging
import math
import os
import threading
import time
import xml.etree.ElementTree as ElementTree
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Literal

import numpy as np

from monorobot.hal.adapters.enactic_openarm import protocol as wire
from monorobot.hal.base import (
    ArmRobot,
    BimanualArmRobot,
    LeaderArm,
    ManipulatorMixin,
    TorqueMode,
    UnsupportedTorqueModeError,
)
from monorobot.hal.hold import HoldsAtStop
from monorobot.hal.limits import capability_limits, tighter
from monorobot.hal.protocol import TelemetryFrame

logger = logging.getLogger(__name__)

DESCRIPTION = Path(__file__).resolve().parent / "description"
URDF = DESCRIPTION / "v2.urdf"
URDF_V1 = DESCRIPTION / "v1.urdf"
SIDES = ("right", "left")
JOINT_NAMES = tuple(f"joint{i}" for i in range(1, 8))
MOTOR_NAMES = (*JOINT_NAMES, "gripper")
SEND_IDS = tuple(range(0x01, 0x09))
REPLY_OFFSET = 0x10
# The motor models, joint 1 to the gripper (openarm_pedestal.yaml motor_config.types).
MOTORS = (wire.DM8009, wire.DM8009, wire.DM4340, wire.DM4340, wire.DM4310, wire.DM4310, wire.DM4310, wire.DM4310)
GRIPPER = 7

# The maker's pedestal gains for joints 1 to 7 (openarm_pedestal.yaml control_gains).
KP = (70.0, 70.0, 70.0, 60.0, 10.0, 10.0, 10.0)
KD = (2.75, 2.5, 2.0, 2.0, 0.7, 0.6, 0.5)
# The maker's velocity table for joints 1 to 7, rad/s (openarm_pedestal.yaml joint_velocity_limits).
VELOCITY_RAD_S = (2.0, 2.0, 3.3, 3.3, 6.3, 6.3, 6.3)
PREVIEW_SPEED_CAP = 0.25
# The maker's gripper_posforce_limits [50.0, 1.0]; its driver turns the 1.0 into a current share of 1.0 / 4.5.
GRIPPER_SPEED_RAD_S = 50.0
GRIPPER_CURRENT_PU = 1.0 / 4.5
# The keep-alive's rate, as the maker's driver streams its targets.
TICK_HZ = 50.0
TICK_S = 1.0 / TICK_HZ
REACHED_RAD = 0.02
OUTSIDE_SLACK_RAD = 0.1
# Hanging straight down, with joint 4 just off its stop at 0.
REST_JOINT4_RAD = 0.05
REST_SPEED = 0.2
TIP_SPEED_CAP_M_S = 0.25
POSE_TOLERANCE_M = 0.005
ANSWER_WAIT_S = 0.3
ENABLE_WAIT_S = 0.5
STALE_AFTER_S = 0.5
MAX_MOVE_S = 60.0
POLL_S = 0.005
GRIPPER_SETTLE_S = 0.3
GRIPPER_WAIT_S = 3.0
GRIPPER_TOLERANCE_RAD = 0.02

BUS_FAILED = "the CAN bus failed: the arm may fall after the motors' timeout. Support it."
ZERO_WORDS = ("the arm's zero does not match. Run the maker's zero calibration, or set this arm's offsets.")
LEADER_ON_WORDS = "a motor of this leader is on. Support the arm, then switch its power off and on."
FOLLOWER_ON_WORDS = (
    "a motor of this arm is already on, so another program may be driving it. Stop that program, or support the "
    "arm, then switch its power off and on.")
HELD_WORDS = (
    "{slug} is still held by its driver (process {pid}): lower it or release it first (monorobot robot lower {slug})")
FOLLOWER_SLUGS = ("enactic_openarm", "enactic_openarm_bimanual", "enactic_openarm_v1", "enactic_openarm_v1_bimanual")


def _sym(value: float) -> tuple[float, float]:
    return (-value, value)


# The v2 URDF (description/v2.urdf, openarm_description 8cc96e5f103463cb0142ff593e6d9cf08bafced8), joints 1 to 7.
URDF_RAD: dict[str, tuple[tuple[float, float], ...]] = {
    "right": ((-1.3963, 3.4907), (-0.17453, 3.3161), _sym(1.5708), (0.0, 2.4435), _sym(1.5708), _sym(0.7854),
              _sym(1.5708)),
    "left": ((-3.4907, 1.3963), (-3.3161, 0.17453), _sym(1.5708), (0.0, 2.4435), _sym(1.5708), _sym(0.7854),
             _sym(1.5708)),
}
# The maker's pedestal config (openarm_driver 5c73d835b31875057695f1b8688e0bf9c0bf87b0,
# src/openarm_driver/configs/openarm_pedestal.yaml, joint_limits), joints 1 to 7.
PEDESTAL_RAD: dict[str, tuple[tuple[float, float], ...]] = {
    "right": ((-1.3963, 3.4907), (-0.17453, 3.3161), _sym(1.5708), (0.0, 2.4435), _sym(1.5708), _sym(0.7854),
              _sym(1.5708)),
    "left": ((-3.4907, 1.3963), (-3.3161, 0.17453), _sym(1.5708), (0.0, 2.4435), _sym(1.5708), _sym(0.7854),
             _sym(1.5708)),
}
# LeRobot's per-side defaults, in degrees (lerobot e6ffde60312365c5452c46189a26872483943154,
# src/lerobot/robots/openarm_follower/config_openarm_follower.py, LEFT_ and RIGHT_DEFAULT_JOINTS_LIMITS).
LEROBOT_DEG: dict[str, tuple[tuple[float, float], ...]] = {
    "right": ((-75.0, 75.0), (-9.0, 90.0), (-85.0, 85.0), (0.0, 135.0), (-85.0, 85.0), (-40.0, 40.0),
              (-80.0, 80.0)),
    "left": ((-75.0, 75.0), (-90.0, 9.0), (-85.0, 85.0), (0.0, 135.0), (-85.0, 85.0), (-40.0, 40.0),
             (-80.0, 80.0)),
}
LEROBOT_RAD = {side: tuple((math.radians(lo), math.radians(hi)) for lo, hi in pairs)
               for side, pairs in LEROBOT_DEG.items()}
LIMITS_RAD: dict[str, tuple[tuple[float, float], ...]] = {
    side: tighter(tighter(URDF_RAD[side], PEDESTAL_RAD[side]), LEROBOT_RAD[side]) for side in SIDES
}
# The v2 URDF finger joint and the pedestal joint8. Closed is 0: the maker's zero is taken with the gripper closed.
URDF_GRIPPER_RAD = {"right": (-0.7854, 0.0), "left": (0.0, 0.7854)}
PEDESTAL_GRIPPER_RAD = {"right": (-1.0472, 0.4), "left": (-0.4, 1.0472)}
GRIPPER_RAD = {side: tighter([URDF_GRIPPER_RAD[side]], [PEDESTAL_GRIPPER_RAD[side]])[0] for side in SIDES}
GRIPPER_CLOSED_RAD = 0.0
GRIPPER_OPEN_RAD = {"right": GRIPPER_RAD["right"][0], "left": GRIPPER_RAD["left"][1]}

REST_RAD = (0.0, 0.0, 0.0, REST_JOINT4_RAD, 0.0, 0.0, 0.0)

# The 1.0 URDF (description/v1.urdf, openarm_description 38c64af1dd6f3bc246883754875cbb4259dce0fc), joints 1 to 7:
# the 2.0 URDF's numbers with more digits.
V1_URDF_RAD: dict[str, tuple[tuple[float, float], ...]] = {
    "right": ((-1.396263, 3.490659), (-0.17453267320510335, 3.3161253267948965), _sym(1.570796), (0.0, 2.443461),
              _sym(1.570796), _sym(0.785398), _sym(1.570796)),
    "left": ((-3.490659, 1.396263), (-3.3161253267948965, 0.17453267320510335), _sym(1.570796), (0.0, 2.443461),
             _sym(1.570796), _sym(0.785398), _sym(1.570796)),
}
V1_LIMITS_RAD: dict[str, tuple[tuple[float, float], ...]] = {
    side: tighter(tighter(V1_URDF_RAD[side], PEDESTAL_RAD[side]), LEROBOT_RAD[side]) for side in SIDES
}
# The 1.0 linkage gripper: each finger travels 0 (closed) to 0.044 m (open), which the maker's openarm_ros2
# (openarm_simple_hardware.cpp, 8f23aeabb372c256f7807b9a74d48e035fc68386) maps to the motor's 0..-1.0472 rad with no
# sign per side. The left mirror, 0..+1.0472 rad, follows the pedestal joint8 and is not confirmed on a real arm.
V1_FINGER_OPEN_M = 0.044
V1_GRIPPER_MOTOR_OPEN_RAD = {"right": -1.0472, "left": 1.0472}
V1_GRIPPER_RAD = {
    side: tighter([(min(0.0, V1_GRIPPER_MOTOR_OPEN_RAD[side]), max(0.0, V1_GRIPPER_MOTOR_OPEN_RAD[side]))],
                  [PEDESTAL_GRIPPER_RAD[side]])[0]
    for side in SIDES
}
# The tool point: openarm_<side>_hand_tcp, this far past the flange along its z (v1.urdf).
V1_TCP_PAST_FLANGE_M = 0.09


def v1_finger_to_motor_rad(side: str, width_m: float) -> float:
    return width_m / V1_FINGER_OPEN_M * V1_GRIPPER_MOTOR_OPEN_RAD[side]


def v1_motor_rad_to_finger(side: str, motor_rad: float) -> float:
    return motor_rad / V1_GRIPPER_MOTOR_OPEN_RAD[side] * V1_FINGER_OPEN_M


def urdf_joints(side: str) -> list[str]:
    return [f"openarm_{side}_joint{i}" for i in range(1, 8)]


def _numbers_of(text: str | None) -> list[float]:
    return [float(v) for v in (text or "0 0 0").split()]


def _origin(joint: ElementTree.Element) -> np.ndarray:
    """A URDF joint's origin as a 4x4 transform; rpy turns about fixed x, then y, then z."""
    origin = joint.find("origin")
    xyz = _numbers_of(None if origin is None else origin.get("xyz"))
    roll, pitch, yaw = _numbers_of(None if origin is None else origin.get("rpy"))
    cr, sr, cp, sp, cy, sy = (math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw),
                              math.sin(yaw))
    out = np.eye(4)
    out[:3, :3] = (np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
                   @ np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
                   @ np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]]))
    out[:3, 3] = xyz
    return out


def _joints_by_child(urdf: Path) -> dict[str, ElementTree.Element]:
    found = {}
    for joint in ElementTree.parse(urdf).getroot().findall("joint"):
        parent, child = joint.find("parent"), joint.find("child")
        if parent is not None and child is not None:
            found[child.get("link", "")] = joint
    return found


def _base_transform(urdf: Path, base_link: str) -> np.ndarray:
    """The arm's base frame in the URDF's root frame: at the base link, with the body's axes (x forward, z up).
    The 1.0 base link is turned 90 degrees about x; the 2.0 one is not."""
    by_child, link, out = _joints_by_child(urdf), base_link, np.eye(4)
    mount: np.ndarray | None = None
    while link in by_child:
        joint = by_child[link]
        if joint.get("type") != "fixed":
            raise ValueError(f"{urdf.name}: {joint.get('name')} above {base_link} is not a fixed joint")
        if mount is None:
            mount = _origin(joint)
        out = _origin(joint) @ out
        link = joint.find("parent").get("link", "")  # type: ignore[union-attr]
    if mount is not None:
        out[:3, :3] = out[:3, :3] @ mount[:3, :3].T
    return out


def _chain_length(urdf: Path, base_link: str, flange: str) -> float:
    by_child, link, total = _joints_by_child(urdf), flange, 0.0
    while link != base_link:
        joint = by_child[link]
        total += float(np.linalg.norm(_origin(joint)[:3, 3]))
        link = joint.find("parent").get("link", "")  # type: ignore[union-attr]
    return total


@dataclass(frozen=True)
class Version:
    name: str
    urdf: Path
    base_link: str
    flange_link: str
    tcp_link: str | None
    limits: dict[str, tuple[tuple[float, float], ...]]
    gripper_rad: dict[str, tuple[float, float]]
    gripper_open_rad: dict[str, float]
    unread_gripper_reads_closed: bool

    def link(self, template: str, side: str) -> str:
        return template.format(side=side)

    @functools.cached_property
    def reach_m(self) -> float:
        return round(_chain_length(self.urdf, self.link(self.base_link, "right"),
                                   self.link(self.flange_link, "right")), 4)


V2 = Version("2.0", URDF, "openarm_{side}_base_link", "openarm_{side}_ee_base_link", None, LIMITS_RAD, GRIPPER_RAD,
             GRIPPER_OPEN_RAD, True)
V1 = Version("1.0", URDF_V1, "openarm_{side}_link0", "openarm_{side}_hand", "openarm_{side}_hand_tcp",
             V1_LIMITS_RAD, V1_GRIPPER_RAD, V1_GRIPPER_MOTOR_OPEN_RAD, False)
VERSIONS = {"2.0": V2, "1.0": V1}

MAX_REACH_M = V2.reach_m
V1_MAX_REACH_M = V1.reach_m


def capabilities(side: str = "right", version: str = "2.0") -> dict[str, Any]:
    spec = VERSIONS[version]
    extras: dict[str, Any] = {"side": side, "bus": "CAN-FD 1/5 Mbit/s", "gripper_rad": list(spec.gripper_rad[side]),
                              "joint_speed_rad_s": [v * PREVIEW_SPEED_CAP for v in VELOCITY_RAD_S]}
    if spec is not V2:
        extras.update(_version_extras(spec, side))
    return {
        "kind": "arm", "dof": 7, "has_gripper": True, "position_feedback": True, "max_reach_m": spec.reach_m,
        **capability_limits(spec.limits[side]),
        "extras": extras,
    }


def _version_extras(spec: Version, side: str) -> dict[str, Any]:
    return {"version": spec.name, "flange": spec.link(spec.flange_link, side),
            "tcp": spec.link(spec.tcp_link, side) if spec.tcp_link else None,
            "tcp_past_flange_m": V1_TCP_PAST_FLANGE_M, "finger_open_m": V1_FINGER_OPEN_M,
            "hold_gains": "2.0, not yet measured on a 1.0 arm"}


def pair_capabilities(version: str = "2.0") -> dict[str, Any]:
    spec = VERSIONS[version]
    arms = {side: capability_limits(spec.limits[side]) for side in ("left", "right")}
    extras: dict[str, Any] = {"bus": "CAN-FD 1/5 Mbit/s, one bus per arm",
                              "joint_speed_rad_s": [v * PREVIEW_SPEED_CAP for v in VELOCITY_RAD_S]}
    if spec is not V2:
        extras.update(_version_extras(spec, "right"))
        extras.pop("flange")
        extras.pop("tcp")
    return {
        "kind": "arm", "dof": 14, "has_gripper": True, "position_feedback": True, "max_reach_m": spec.reach_m,
        "joint_limits_lo": arms["left"]["joint_limits_lo"] + arms["right"]["joint_limits_lo"],
        "joint_limits_hi": arms["left"]["joint_limits_hi"] + arms["right"]["joint_limits_hi"],
        "arms": arms,
        "extras": extras,
    }


def leader_pair_capabilities() -> dict[str, Any]:
    caps = pair_capabilities()
    caps.pop("arms")
    caps["has_gripper"] = False
    return caps


_kinematics: dict[tuple[str, str], Any] = {}
_kinematics_lock = threading.Lock()


def frames(side: str, version: str = "2.0") -> tuple[Any, np.ndarray]:
    with _kinematics_lock:
        if (side, version) not in _kinematics:
            from monorobot.hal.kinematics import URDFChainKinematics

            spec = VERSIONS[version]
            _kinematics[(side, version)] = (
                URDFChainKinematics(spec.urdf, urdf_joints(side), target_frame=spec.link(spec.flange_link, side),
                                    joint_limits_rad=spec.limits[side]),
                _base_transform(spec.urdf, spec.link(spec.base_link, side)),
            )
        return _kinematics[(side, version)]


def kinematics(side: str) -> Any:
    """The 2.0 flange chain and its base link's translation (the 2.0 base link is not turned)."""
    chain, base = frames(side, "2.0")
    return chain, base[:3, 3]


def tip_in_base(side: str, version: str, joints: Sequence[float]) -> np.ndarray:
    chain, base = frames(side, version)
    return np.linalg.inv(base) @ chain.fk(joints)


def _channel(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must name the arm's CAN channel (can0, can1); none is ever guessed")
    return value.strip()


def _side(value: Any) -> str:
    if value not in SIDES:
        raise ValueError(f"side must be 'right' or 'left', not {value!r}")
    return str(value)


def _fd(value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"fd must be true or false, not {value!r}")
    return value


def _offsets(value: Any, name: str) -> tuple[float, ...]:
    if value is None:
        return (0.0,) * 8
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ValueError(f"{name} must be eight numbers in radians, joints 1 to 7 then the gripper, not {value!r}")
    if len(value) != 8:
        raise ValueError(f"{name} must be eight numbers (joints 1 to 7, then the gripper), not {len(value)}")
    out = []
    for v in value:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or abs(v) > math.pi:
            raise ValueError(f"{name} holds {v!r}: each offset is a finite number of radians within +-pi")
        out.append(float(v))
    return tuple(out)


def _speed(value: Any, name: str = "speed") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a number above 0, not {value!r}")
    return float(value)


def _force(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"force must be a number of newtons, 0 or more, not {value!r}")
    return float(value)


def _numbers(values: Any, count: int, what: str) -> tuple[float, ...]:
    try:
        out = tuple(float(v) for v in values)
    except (TypeError, ValueError):
        raise ValueError(f"{what} must be {count} numbers") from None
    if len(out) != count:
        raise ValueError(f"{what} must be {count} numbers, not {len(out)}")
    if not all(math.isfinite(v) for v in out):
        raise ValueError(f"{what} holds a number that is not finite: {list(out)}")
    return out


def joint_seconds(start: Sequence[float], end: Sequence[float], speed: float) -> float:
    fraction = min(speed, 1.0) * PREVIEW_SPEED_CAP
    return max(abs(b - a) / (v * fraction) for a, b, v in zip(start, end, VELOCITY_RAD_S, strict=True))


class MotorsAlreadyOn(RuntimeError):
    pass


def _holder_words() -> str | None:
    try:
        from monorobot.hal.hold import read_hold_records

        held = [r for r in read_hold_records() if r.robot in FOLLOWER_SLUGS and r.pid != os.getpid()]
    except Exception:  # noqa: BLE001 - only the words depend on it; the refusal stands either way
        return None
    return HELD_WORDS.format(slug=held[0].robot, pid=held[0].pid) if held else None


class _Stops:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.count = 0
        self.latched = False
        self.arms: list[_Arm] = []

    def stop(self) -> None:
        with self.lock:
            self.count += 1
            self.latched = True

    def fail(self) -> None:
        self.stop()
        for arm in self.arms:
            arm.hold_last_target()


class _Arm:
    """One arm on one bus. A joint's angle is the motor's reading minus its offset, as the maker's driver applies
    offsets, so positions are in the URDF's frame."""

    def __init__(self, side: str, channel: str, fd: bool, offsets: tuple[float, ...], stops: _Stops, *,
                 leader: bool, label: str, version: Version = V2) -> None:
        self.side, self.channel, self.fd, self.offsets = side, channel, fd, offsets
        self.stops, self.leader, self.label = stops, leader, label
        self.version = version
        self.limits = version.limits[side]
        # A motor angle in radians, never a finger width.
        self.gripper_open_rad = version.gripper_open_rad[side]
        self._can: Any = None
        self._bus: Any = None
        self._lock = threading.Lock()
        # A stop waits on this for a tick in flight.
        self._send_lock = threading.Lock()
        self._halt = threading.Event()
        self._threads: list[threading.Thread] = []
        self._states: list[wire.State | None] = [None] * 8
        self._state_at = [0.0] * 8
        self._registers: dict[tuple[int, int], tuple[float, float]] = {}
        self.engaged = False
        # This process turned these motors on and has not turned them off, so a reconnect may find them on.
        self.on_by_us = False
        self._targets: list[float] = [0.0] * 8
        self._plan: tuple[list[float], list[float], float, float] | None = None
        self._plan_sent = False
        self._failed_logged = False
        self._faults_logged: set[int] = set()
        self._paused_until = 0.0
        self.move_lock = threading.Lock()
        stops.arms.append(self)


    @property
    def opened(self) -> bool:
        return self._bus is not None

    def _message(self, frame: tuple[int, bytes]) -> Any:
        frame_id, data = frame
        return self._can.Message(arbitration_id=frame_id, data=bytes(data), is_extended_id=False, is_fd=self.fd,
                                 bitrate_switch=self.fd)

    def _send(self, frames: Sequence[tuple[int, bytes]]) -> None:
        """The caller holds ``_send_lock``."""
        for frame in frames:
            self._bus.send(self._message(frame))

    def _read(self) -> None:
        bus = self._bus
        while not self._halt.is_set():
            try:
                message = bus.recv(timeout=0.02)
            except Exception as exc:  # noqa: BLE001 - python-can's errors differ by interface
                if not self._halt.is_set():
                    self._bus_failed(f"reading: {exc}")
                return
            if message is None or getattr(message, "is_extended_id", False):
                continue
            index = int(message.arbitration_id) - REPLY_OFFSET - 1
            if not 0 <= index < 8:
                continue
            data = bytes(message.data)
            try:
                if wire.is_register_answer(data, SEND_IDS[index]):
                    rid, value = wire.parse_register(data)
                    with self._lock:
                        self._registers[(index, rid)] = (value, time.monotonic())
                    continue
                state = wire.parse_state(data, MOTORS[index])
            except ValueError:
                logger.debug("%s: a frame from motor %d could not be read", self.label, index + 1)
                continue
            with self._lock:
                self._states[index] = state
                self._state_at[index] = time.monotonic()
                engaged = self.engaged
            if state.fault and engaged and index not in self._faults_logged:
                self._faults_logged.add(index)
                logger.error("%s: %s reports %s; the driver is latched and keeps sending the hold",
                             self.label, MOTOR_NAMES[index], wire.status_words(state.status))
                self.stops.fail()

    def _bus_failed(self, why: str) -> None:
        if not self._failed_logged:
            self._failed_logged = True
            logger.error("%s: %s (%s)", self.label, BUS_FAILED, why)
        self.stops.fail()

    def _wait_for(self, test: Callable[[], bool], wait_s: float) -> bool:
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline:
            if test():
                return True
            time.sleep(POLL_S)
        return test()

    def _ask_state(self, index: int) -> wire.State | None:
        sent_at = time.monotonic()
        with self._send_lock:
            self._send([wire.refresh_frame(SEND_IDS[index])])

        def answered() -> bool:
            with self._lock:
                return self._state_at[index] > sent_at

        if not self._wait_for(answered, ANSWER_WAIT_S):
            return None
        with self._lock:
            return self._states[index]

    def _ask_register(self, index: int, rid: int) -> float | None:
        sent_at = time.monotonic()
        with self._send_lock:
            self._send([wire.read_register_frame(SEND_IDS[index], rid)])

        def answered() -> bool:
            with self._lock:
                found = self._registers.get((index, rid))
            return found is not None and found[1] > sent_at

        if not self._wait_for(answered, ANSWER_WAIT_S):
            return None
        with self._lock:
            return self._registers[(index, rid)][0]


    def open(self, can: Any) -> str:
        """Check every motor and the arm's zero, then start reading. Moves nothing and turns nothing on."""
        self._can = can
        self._bus = can.Bus(interface="socketcan", channel=self.channel, fd=self.fd)
        self._halt.clear()
        self._states = [None] * 8
        self._state_at = [0.0] * 8
        self._registers = {}
        self.engaged = False
        self._plan = None
        self._failed_logged = False
        self._faults_logged = set()
        reader = threading.Thread(target=self._read, daemon=True, name=f"openarm-{self.side}-reader")
        reader.start()
        self._threads = [reader]
        for index in range(8):
            state = self._ask_state(index)
            if state is None:
                raise RuntimeError(
                    f"{MOTOR_NAMES[index]} (motor id 0x{SEND_IDS[index]:02x}) did not answer on {self.channel}. Is the "
                    f"arm on, on this channel, with the bus up at the motors' bit rate?")
            if state.fault:
                raise RuntimeError(f"{MOTOR_NAMES[index]} reports {wire.status_words(state.status)}. Switch the arm's "
                                   f"power off and on, then connect again.")
        if self.leader and any(s is not None and s.enabled for s in self._states):
            raise RuntimeError(LEADER_ON_WORDS)
        for index in range(8):
            for rid in (wire.SW_VER, wire.TIMEOUT, wire.CTRL_MODE, wire.CAN_BR):
                if self._ask_register(index, rid) is None:
                    logger.warning("%s: %s did not answer the register %s", self.label, MOTOR_NAMES[index],
                                   wire.REGISTER_NAMES[rid])
        for index, name in enumerate(JOINT_NAMES):
            value = self.position(index)
            lo, hi = self.limits[index]
            if value < lo - OUTSIDE_SLACK_RAD or value > hi + OUTSIDE_SLACK_RAD:
                raise RuntimeError(f"joint {index + 1} reads {value:.3f} rad, outside its range: {ZERO_WORDS}")
        if any(s is not None and s.enabled for s in self._states):
            if not self.on_by_us:
                # SocketCAN lets two programs send on one bus, so another driver may hold this arm: send nothing.
                raise MotorsAlreadyOn(FOLLOWER_ON_WORDS)
            logger.warning("%s: a motor is still on from this driver; the first move holds it where it is",
                           self.label)
        ticker = threading.Thread(target=self._tick, daemon=True, name=f"openarm-{self.side}-keepalive")
        ticker.start()
        self._threads.append(ticker)
        return self.describe()

    def describe(self) -> str:
        parts = []
        for index, name in enumerate(MOTOR_NAMES):
            info = self.motor_registers()[index]
            parts.append(f"{name} firmware {info['firmware']}, mode {info['mode']}, timeout "
                         f"{info['timeout_ms']} ms, bit rate {info['bit_rate']}")
        return "; ".join(parts)

    def close(self) -> None:
        """Sends nothing."""
        self._halt.set()
        for thread in self._threads:
            if thread is not threading.current_thread():
                thread.join(timeout=1.0)
        self._threads = []
        bus, self._bus = self._bus, None
        if bus is not None:
            try:
                bus.shutdown()
            except Exception:  # noqa: BLE001 - closing what is left
                logger.debug("closing the CAN bus failed", exc_info=True)
        self.engaged = False
        self._plan = None

    def turn_off(self) -> None:
        """Never raises."""
        self._halt.set()
        for thread in self._threads:
            if thread is not threading.current_thread() and thread.name.endswith("keepalive"):
                thread.join(timeout=1.0)
        if self._bus is not None and not self.leader:
            with self._send_lock:
                try:
                    self._send([wire.disable_frame(send_id) for send_id in SEND_IDS])
                except Exception as exc:  # noqa: BLE001 - the motors turn off after their timeout anyway
                    logger.error("%s: the motors could not be turned off (%s); they turn off after their timeout",
                                 self.label, exc)
                else:
                    self.on_by_us = False
        self.close()


    def fresh(self) -> bool:
        if self._bus is None:
            return False
        now = time.monotonic()
        with self._lock:
            return all(now - at <= STALE_AFTER_S for at in self._state_at)

    def position(self, index: int) -> float:
        with self._lock:
            state = self._states[index]
        if state is None:
            raise RuntimeError(f"{self.label}: {MOTOR_NAMES[index]} has not answered yet")
        return state.position - self.offsets[index]

    def joints(self) -> list[float]:
        return [self.position(i) for i in range(7)]

    def gripper(self) -> float:
        return self.position(GRIPPER)

    def gripper_width(self) -> float:
        """0.0 closed to 1.0 open. An unread gripper reads 0.0 on 2.0 and raises RuntimeError on 1.0."""
        try:
            value = self.gripper()
        except RuntimeError:
            if self.version.unread_gripper_reads_closed:
                return 0.0
            raise
        span = self.gripper_open_rad - GRIPPER_CLOSED_RAD
        return max(0.0, min(1.0, (value - GRIPPER_CLOSED_RAD) / span))

    def statuses(self) -> list[str]:
        with self._lock:
            return [wire.status_words(s.status) if s is not None else "no answer" for s in self._states]

    def all_enabled(self) -> bool:
        with self._lock:
            return all(s is not None and s.enabled for s in self._states)

    def motor_registers(self) -> list[dict[str, Any]]:
        out = []
        with self._lock:
            registers = dict(self._registers)
        for index, name in enumerate(MOTOR_NAMES):
            def read(rid: int) -> float | None:
                found = registers.get((index, rid))
                return None if found is None else found[0]

            version, timeout, mode, rate = (read(r) for r in (wire.SW_VER, wire.TIMEOUT, wire.CTRL_MODE, wire.CAN_BR))
            rates = wire.BIT_RATES.get(int(rate)) if rate is not None else None
            out.append({
                "motor": name,
                "firmware": None if version is None else int(version),
                "mode": None if mode is None else wire.MODE_NAMES.get(int(mode), f"mode {int(mode)}"),
                "timeout_ms": None if timeout is None else round(timeout * wire.TIMEOUT_STEP_MS, 3),
                "bit_rate": None if rate is None else (f"{rates[0]}/{rates[1]} bit/s" if rates else
                                                       f"code {int(rate)}"),
            })
        return out


    def _hold_frames(self, targets: Sequence[float]) -> list[tuple[int, bytes]]:
        frames = [wire.mit_frame(SEND_IDS[i], MOTORS[i], targets[i] + self.offsets[i], 0.0, KP[i], KD[i], 0.0)
                  for i in range(7)]
        frames.append(wire.posforce_frame(SEND_IDS[GRIPPER], targets[GRIPPER] + self.offsets[GRIPPER],
                                          GRIPPER_SPEED_RAD_S, GRIPPER_CURRENT_PU))
        return frames

    def _next_targets(self, now: float) -> list[float]:
        """The caller holds ``_lock``."""
        if self._plan is not None and not self._plan_sent:
            start, end, began, seconds = self._plan
            share = 1.0 if seconds <= 0 else min(1.0, (now - began) / seconds)
            self._targets[:7] = [a + (b - a) * share for a, b in zip(start, end, strict=True)]
            self._plan_sent = share >= 1.0
        return list(self._targets)

    def _tick(self) -> None:
        next_at = time.monotonic()
        while not self._halt.is_set():
            now = time.monotonic()
            with self._send_lock:
                if self._halt.is_set():
                    return
                with self._lock:
                    engaged = self.engaged
                    targets = self._next_targets(now) if engaged else None
                if now >= self._paused_until:
                    if targets is not None:
                        frames = self._hold_frames(targets)
                    else:
                        frames = [wire.refresh_frame(send_id) for send_id in SEND_IDS]
                    try:
                        self._send(frames)
                    except Exception as exc:  # noqa: BLE001 - python-can's errors differ by interface
                        if engaged:
                            self._bus_failed(str(exc))
                        else:
                            logger.warning("%s: reading the motors failed: %s", self.label, exc)
            next_at += TICK_S
            delay = next_at - time.monotonic()
            if delay > 0:
                self._halt.wait(delay)
            else:
                next_at = time.monotonic()

    def pause_keep_alive(self, seconds: float) -> None:
        """Send nothing for ``seconds``, so the motors' timeout can be tested with the arm supported."""
        self._paused_until = time.monotonic() + seconds


    def engage(self, stops: int) -> bool:
        """Turn the motors on, each held at once where it reads. False if a stop came first or a motor stayed off."""
        if self.engaged:
            return True
        with self._send_lock:
            with self.stops.lock:
                if self.stops.count != stops:
                    return False
            measured = [self.position(i) for i in range(8)]
            with self._lock:
                registers = dict(self._registers)
            sent_at = time.monotonic()
            try:
                for index, send_id in enumerate(SEND_IDS):
                    wanted = wire.POS_FORCE if index == GRIPPER else wire.MIT
                    mode = registers.get((index, wire.CTRL_MODE))
                    if mode is None or int(mode[0]) != wanted:
                        self._send([wire.mode_frame(send_id, wanted)])
                    self._send([wire.enable_frame(send_id), self._hold_frames(measured)[index]])
            except Exception as exc:  # noqa: BLE001 - python-can's errors differ by interface
                self._bus_failed(str(exc))
                return False
            with self._lock:
                self._targets = list(measured)
                self._plan = None
                self.engaged = True
                self.on_by_us = True

        def on() -> bool:
            with self._lock:
                return all(s is not None and s.enabled and at > sent_at
                           for s, at in zip(self._states, self._state_at, strict=True))

        if not self._wait_for(on, ENABLE_WAIT_S):
            logger.error("%s: not every motor said it is on: %s", self.label, ", ".join(self.statuses()))
            self.stops.fail()
            return False
        return True

    def start(self) -> list[float]:
        """The last target sent once the motors are on, else where the joints read."""
        with self._lock:
            if self.engaged:
                return list(self._targets[:7])
        return self.joints()

    def plan(self, end: Sequence[float], seconds: float) -> None:
        with self._lock:
            self._plan = (list(self._targets[:7]), list(end), time.monotonic(), seconds)
            self._plan_sent = False

    def set_gripper(self, target: float) -> None:
        with self._lock:
            self._targets[GRIPPER] = target

    def hold_last_target(self) -> None:
        """Joints hold the last target, not the reading, which would let a loaded arm sag further. The gripper holds
        where it reads, so it stops closing."""
        with self._lock:
            self._plan = None
            state = self._states[GRIPPER]
            if state is not None:
                self._targets[GRIPPER] = state.position - self.offsets[GRIPPER]

    def freeze(self) -> None:
        """Waits for a tick in flight, so nothing new follows the stop."""
        with self._send_lock:
            self.hold_last_target()

    def reached(self, end: Sequence[float]) -> bool:
        try:
            now = self.joints()
        except RuntimeError:
            return False
        return max(abs(a - b) for a, b in zip(now, end, strict=True)) <= REACHED_RAD

    def moving(self) -> bool:
        with self._lock:
            return self._plan is not None and not self._plan_sent


class _OpenArmBase:
    TELEMETRY_HZ = 30.0
    RPC_TIMEOUT_S = 1.5 * MAX_MOVE_S + 30.0
    DISCONNECT_TIMEOUT_S = 45.0
    STOPPED_DISCONNECT_TIMEOUT_S = 5.0

    VERSION: ClassVar[str] = "2.0"
    _ROBOT: ClassVar[str] = "enactic_openarm"

    _arms: dict[str, _Arm]
    _stops: _Stops
    exit_effect: str | None

    def _model(self) -> str:
        return type(self).__name__.removesuffix("Adapter")

    @property
    def _version(self) -> Version:
        return VERSIONS[self.VERSION]

    @property
    def _label(self) -> str:
        return "OpenArm" if self.VERSION == "2.0" else f"OpenArm {self.VERSION}"

    def _gripper_angles(self) -> dict[str, float]:
        self._ready()
        return {side: arm.gripper() for side, arm in self._arms.items()}


    def _open_arms(self) -> bool:
        if all(arm.fresh() for arm in self._arms.values()):
            return True
        self._close_arms()
        try:
            import can
        except ImportError:
            from monorobot.install_hints import missing

            logger.error("%s needs %s", self._model(), missing(
                "enactic_openarm", why="python-can", checkout="python-can: install the enactic_openarm extra"))
            return False
        try:
            for arm in self._arms.values():
                report = arm.open(can)
                logger.info("%s on %s connected: %s", arm.label, arm.channel, report)
                for info in arm.motor_registers():
                    if info["timeout_ms"] == 0:
                        logger.warning("%s: %s has its TIMEOUT at 0; read the maker's motor setup page", arm.label,
                                       info["motor"])
        except MotorsAlreadyOn as exc:
            logger.error("%s: %s", self._model(), _holder_words() or exc)
            self._close_arms()
            return False
        except Exception as exc:  # noqa: BLE001 - python-can, the OS and the motors each fail their own way
            logger.error("%s: %s", self._model(), exc)
            self._close_arms()
            return False
        self.exit_effect = None
        return True

    def _close_arms(self) -> None:
        for arm in self._arms.values():
            arm.close()

    def is_connected(self) -> bool:
        return all(arm.fresh() for arm in self._arms.values())

    def _ready(self) -> None:
        if not self.is_connected():
            raise RuntimeError(f"{self._model()} is not connected; call connect() first")


    def emergency_stop(self) -> None:
        """The motors stay on at their last target and the driver latches. Never turns a motor off, nor on before
        the first move. Safe from any thread."""
        self._stops.stop()
        for arm in self._arms.values():
            if arm.engaged:
                arm.freeze()
        if any(arm.engaged for arm in self._arms.values()):
            logger.warning("%s: stopped; it holds where it is while this computer and this driver keep running",
                           self._model())

    def _stop_and_latch(self) -> None:
        self.emergency_stop()

    def _latched(self, what: str) -> bool:
        if self._stops.latched:
            logger.warning("%s: %s not sent: the arm was stopped", self._model(), what)
            return True
        return False

    def _stop_count(self, what: str, *, past_latch: bool = False) -> int | None:
        """Read with the latch in one step before anything else, so a later Stop ends what follows. None when
        latched, unless ``past_latch``."""
        with self._stops.lock:
            latched, count = self._stops.latched, self._stops.count
        if latched and not past_latch:
            logger.warning("%s: %s not sent: the arm was stopped", self._model(), what)
            return None
        return count

    def _turned_off(self, sides: Iterable[str]) -> bool:
        if all(self._arms[side].engaged for side in sides):
            return False
        logger.error("%s: the motors were turned off during the move", self._model())
        return True


    def _move(self, targets: dict[str, Sequence[float]], speed: float, *, past_latch: bool = False,
              stops: int | None = None) -> bool:
        """Blocks until there (True) or until a stop, a fault, a release or the time limit (False). ``stops`` is
        the stop count the caller read first, so a Stop after that read ends the move."""
        speed = _speed(speed)
        for side, target in targets.items():
            for i, (value, (lo, hi)) in enumerate(zip(target, self._arms[side].limits, strict=True)):
                if not lo <= value <= hi:
                    raise ValueError(f"{side} joint {i + 1} at {value:.4f} rad is outside {lo:.4f}..{hi:.4f}")
        if stops is None:
            stops = self._stop_count("the move", past_latch=past_latch)
            if stops is None:
                return False
        locks = [self._arms[side].move_lock for side in targets]
        taken = []
        try:
            for lock in locks:
                if not lock.acquire(blocking=False):
                    raise RuntimeError(f"{self._model()} is already moving: one move at a time")
                taken.append(lock)
            self._ready()
            estimate = max(joint_seconds(self._arms[side].start(), target, speed) for side, target in targets.items())
            if estimate > MAX_MOVE_S:
                raise ValueError(f"this move would take about {estimate:.0f} s, more than {MAX_MOVE_S:.0f} s: raise "
                                 f"speed or move a shorter way")
            for side in targets:
                if not self._arms[side].engage(stops):
                    return False
            seconds = max(joint_seconds(self._arms[side].start(), target, speed) for side, target in targets.items())
            with self._stops.lock:
                if self._stops.count != stops:
                    return False
                for side, target in targets.items():
                    self._arms[side].plan(target, seconds)
            deadline = time.monotonic() + 1.5 * seconds + 2.0
            while True:
                with self._stops.lock:
                    if self._stops.count != stops:
                        return False
                if self._turned_off(targets):
                    return False
                if all(self._arms[side].reached(target) and not self._arms[side].moving()
                       for side, target in targets.items()):
                    return True
                if time.monotonic() > deadline:
                    logger.error("%s: the move did not get within %.2f rad of its target in time; it holds there",
                                 self._model(), REACHED_RAD)
                    return False
                time.sleep(POLL_S)
        finally:
            for lock in taken:
                lock.release()

    def _pose_target(self, side: str, position: Any, orientation: Any, speed: float) -> tuple[list[float], float]:
        """The joints of a flange pose, and the joint-speed share for ``_move`` that keeps the tip at ``speed``."""
        xyz = _numbers(position, 3, "position")
        quat = None if orientation is None else _numbers(orientation, 4, "orientation")
        tip = min(_speed(speed), TIP_SPEED_CAP_M_S)
        distance = math.dist((0.0, 0.0, 0.0), xyz)
        reach = self._version.reach_m
        if distance > reach:
            raise ValueError(f"{xyz} is {distance:.3f} m from the arm's base, past its reach of {reach} m")
        from monorobot.hal.kinematics import pose_from_xyz_quat

        chain, base = frames(side, self.VERSION)
        start = self._arms[side].joints()
        # The solver starts inside the limits: a joint resting on a bound may read a hair past it.
        inside = [min(max(v, lo + 1e-6), hi - 1e-6)
                  for v, (lo, hi) in zip(start, self._arms[side].limits, strict=True)]
        target = base @ pose_from_xyz_quat(xyz, quat)
        joints, _, error = chain.ik_converge(target, inside, orientation_weight=0.01 if quat is not None else 0.0)
        if error > POSE_TOLERANCE_M:
            raise ValueError(f"the {side} arm cannot reach {xyz} within its joint limits (off by {error:.3f} m)")
        now_tip = tip_in_base(side, self.VERSION, start)[:3, 3]
        seconds = max(math.dist(now_tip, xyz) / tip, joint_seconds(start, joints, 1.0))
        share = joint_seconds(start, joints, 1.0) / seconds if seconds > 0 else 1.0
        return [float(v) for v in joints], max(share, 1e-6)

    def _tip_pose(self, side: str) -> tuple[np.ndarray, np.ndarray]:
        from monorobot.hal.kinematics import xyz_quat_from_pose

        return xyz_quat_from_pose(tip_in_base(side, self.VERSION, self._arms[side].joints()))

    def _grip(self, sides: Sequence[str], close: bool) -> bool:
        stops = self._stop_count("the gripper")
        if stops is None:
            return False
        locks = [self._arms[side].move_lock for side in sides]
        taken = []
        try:
            for lock in locks:
                if not lock.acquire(blocking=False):
                    raise RuntimeError(f"{self._model()} is already moving: one move at a time")
                taken.append(lock)
            self._ready()
            for side in sides:
                if not self._arms[side].engage(stops):
                    return False
            goals = {side: GRIPPER_CLOSED_RAD if close else self._arms[side].gripper_open_rad for side in sides}
            with self._stops.lock:
                if self._stops.count != stops:
                    return False
                for side, goal in goals.items():
                    self._arms[side].set_gripper(goal)
            sent_at = time.monotonic()
            last: dict[str, float] = {}
            still_since = sent_at
            while time.monotonic() < sent_at + GRIPPER_WAIT_S:
                with self._stops.lock:
                    if self._stops.count != stops:
                        return False
                if self._turned_off(sides):
                    return False
                now = {side: self._arms[side].gripper() for side in sides}
                if all(abs(now[side] - goals[side]) <= GRIPPER_TOLERANCE_RAD for side in sides):
                    return True
                if not last or any(abs(now[s] - last[s]) > GRIPPER_TOLERANCE_RAD / 4 for s in sides):
                    last, still_since = now, time.monotonic()
                elif time.monotonic() - still_since >= GRIPPER_SETTLE_S:
                    return True                 # held by what it closed on
                time.sleep(POLL_S)
            logger.error("%s: the gripper did not settle within %.0f s", self._model(), GRIPPER_WAIT_S)
            return False
        finally:
            for lock in taken:
                lock.release()


    def _to_rest(self, *, past_latch: bool, stops: int | None = None) -> bool:
        engaged = {side: list(REST_RAD) for side, arm in self._arms.items() if arm.engaged}
        if not engaged:
            return True
        try:
            return self._move(engaged, REST_SPEED, past_latch=past_latch, stops=stops)
        except Exception as exc:  # noqa: BLE001 - the arm holds where it is; the caller says so
            logger.error("%s: the move to rest was refused: %s", self._model(), exc)
            return False

    def _do_disconnect(self) -> None:
        """With no Stop, move to rest then turn the motors off. After a Stop or a fault, keep holding."""
        if not any(arm.opened for arm in self._arms.values()):
            return
        if not any(arm.engaged for arm in self._arms.values()):
            self._close_arms()
            self.exit_effect = None
            return
        if self._stops.latched:
            self.exit_effect = "hold"
            logger.warning("%s: holds where it stopped while this computer and this driver keep running",
                           self._model())
            return
        logger.info("%s: the app ended: moving by itself to hang straight down, then turning the motors off",
                    self._model())
        if self._to_rest(past_latch=False):
            self._turn_off()
            self.exit_effect = "rest"
            return
        if not any(arm.engaged for arm in self._arms.values()):
            return                      # released meanwhile: the motors are off, nothing holds
        self._stops.fail()
        self.exit_effect = "hold"
        logger.error("%s: did not reach its rest pose, so it holds where it is", self._model())

    def lower_to_rest(self) -> bool:
        """Hang straight down, then turn the motors off: True. A stop or a failure leaves the arm holding: False.
        Runs even after a stop; an app cannot call it."""
        stops = self._stop_count("the lowering", past_latch=True)
        if not any(arm.opened for arm in self._arms.values()):
            return True
        if not any(arm.engaged for arm in self._arms.values()):
            self._close_arms()
            self.exit_effect = None
            return True
        if not self._to_rest(past_latch=True, stops=stops):
            if any(arm.engaged for arm in self._arms.values()):
                logger.warning("%s: not lowered, so it holds where it is", self._model())
            else:
                logger.warning("%s: not lowered: its motors were turned off, so it holds nothing", self._model())
            return False
        self._turn_off()
        self.exit_effect = "rest"
        return True

    def _turn_off(self) -> None:
        for arm in self._arms.values():
            if arm.engaged:
                arm.turn_off()
            else:
                arm.close()

    def release(self) -> None:
        """Turn every motor off now: the arm drops. Never raises; an app cannot call it."""
        for arm in self._arms.values():
            try:
                arm.turn_off()
            except Exception:  # noqa: BLE001 - nothing more can be done
                logger.exception("%s: turning the motors off failed", arm.label)
        self.exit_effect = "release"


    def get_motor_registers(self) -> list[dict[str, Any]]:
        """Firmware, control mode, timeout (ms) and bit rate per motor, as read at connect; None where unread."""
        return [info for arm in self._arms.values() for info in arm.motor_registers()]

    def get_motor_status(self) -> list[str]:
        return [word for arm in self._arms.values() for word in arm.statuses()]

    def is_motors_enabled(self) -> bool:
        self._ready()
        return all(arm.all_enabled() for arm in self._arms.values())

    def _pause_keep_alive(self, seconds: float) -> None:
        for arm in self._arms.values():
            arm.pause_keep_alive(seconds)


class OpenArmAdapter(_OpenArmBase, ArmRobot, HoldsAtStop):
    """OpenArm 2.0, one arm. Preview: not yet run on a real robot."""

    HOLD_NEEDS_THE_PROCESS: ClassVar[bool] = True
    CAPABILITIES: ClassVar[dict[str, Any]] = capabilities("right")

    def __init__(self, channel: str, side: Literal["right", "left"] = "right", fd: bool = True,
                 offsets: list[float] | None = None) -> None:
        """``channel``: the maker uses ``can0`` for the right arm and ``can1`` for the left. ``fd=False`` is classic
        CAN at 1 Mbit/s. ``offsets``: eight radians, joints 1 to 7 then the gripper, from the maker's calibration."""
        super().__init__()
        self.side = _side(side)
        self.CAPABILITIES = capabilities(self.side, self.VERSION)  # type: ignore[misc]
        self._stops = _Stops()
        self._arms = {self.side: _Arm(self.side, _channel(channel, "channel"), _fd(fd), _offsets(offsets, "offsets"),
                                      self._stops, leader=False, label=f"{self._label} ({self.side})",
                                      version=self._version)}
        self.exit_effect = None

    def _do_connect(self) -> bool:
        return self._open_arms()

    @property
    def _arm(self) -> _Arm:
        return self._arms[self.side]

    def get_joint_positions(self) -> list[float]:
        self._ready()
        return self._arm.joints()

    def get_joint_limits(self) -> list[list[float]]:
        return [[lo, hi] for lo, hi in self._arm.limits]

    def get_end_effector_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """The flange's pose in the arm's base frame."""
        self._ready()
        return self._tip_pose(self.side)

    def get_telemetry(self) -> TelemetryFrame:
        self._ready()
        try:
            position, quat = self._tip_pose(self.side)
            pose = [*map(float, position), *map(float, quat)]
        except Exception:  # noqa: BLE001 - a frame with no pose is better than none
            pose = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        return TelemetryFrame(ts=time.time(), robot=self._ROBOT, joints=self._arm.joints(), pose=pose,
                              gripper=1.0 - self._arm.gripper_width(), is_moving=self._arm.moving())

    def move_joints(self, joints: list[float], speed: float = 0.5) -> bool:
        """Each joint moves at most ``speed`` times the velocity table times ``PREVIEW_SPEED_CAP``. Blocks until there
        (True) or stopped (False)."""
        return self._move({self.side: _numbers(joints, 7, "joints")}, speed)

    def move_to_home(self) -> bool:
        """Hang straight down; the motors stay on."""
        return self._move({self.side: list(REST_RAD)}, REST_SPEED)

    def move_to_pose(self, position: tuple[float, float, float],
                     orientation: tuple[float, float, float, float] | None = None, speed: float = 0.1) -> bool:
        """Move the flange in the arm's base frame. ``speed`` is the tip's speed in m/s, capped at
        ``TIP_SPEED_CAP_M_S``."""
        _numbers(position, 3, "position")
        if self._latched("move_to_pose"):
            return False
        self._ready()
        joints, share = self._pose_target(self.side, position, orientation, speed)
        return self._move({self.side: joints}, share)

    def gripper_open(self, width: float | None = None) -> bool:
        """Opens fully only: a width raises ValueError."""
        if width is not None:
            raise ValueError("this gripper opens fully only: call gripper_open() with no width")
        return self._grip([self.side], close=False)

    def gripper_close(self, force: float = 10.0) -> bool:
        """Closes at a fixed current limit, whatever ``force``."""
        _force(force)
        return self._grip([self.side], close=True)

    def gripper_get_width(self) -> float:
        return self._arm.gripper_width()


class OpenArmArmView(ManipulatorMixin):
    """One arm of ``OpenArmBimanualAdapter``. With ``isolate: true`` it reaches the app only as
    ``{"side": side, "joint_positions": [...]}``."""

    def __init__(self, pair: OpenArmBimanualAdapter, side: str) -> None:
        self._pair = pair
        self.side = side

    def get_joint_positions(self) -> list[float]:
        self._pair._ready()
        return self._pair._arms[self.side].joints()

    def move_joints(self, joints: list[float], speed: float = 0.5) -> bool:
        return self._pair._move({self.side: _numbers(joints, 7, "joints")}, speed)

    def move_to_home(self) -> bool:
        return self._pair._move({self.side: list(REST_RAD)}, REST_SPEED)

    def move_to_pose(self, position: tuple[float, float, float],
                     orientation: tuple[float, float, float, float] | None = None, speed: float = 0.1) -> bool:
        _numbers(position, 3, "position")
        if self._pair._latched("move_to_pose"):
            return False
        self._pair._ready()
        joints, share = self._pair._pose_target(self.side, position, orientation, speed)
        return self._pair._move({self.side: joints}, share)

    def get_end_effector_pose(self) -> tuple[np.ndarray, np.ndarray]:
        self._pair._ready()
        return self._pair._tip_pose(self.side)

    def gripper_open(self, width: float | None = None) -> bool:
        if width is not None:
            raise ValueError("this gripper opens fully only: call gripper_open() with no width")
        return self._pair._grip([self.side], close=False)

    def gripper_close(self, force: float = 10.0) -> bool:
        _force(force)
        return self._pair._grip([self.side], close=True)

    def gripper_get_width(self) -> float:
        return self._pair._arms[self.side].gripper_width()

    def model_dump(self) -> dict[str, Any]:
        return {"side": self.side, "joint_positions": self.get_joint_positions()}

    def __repr__(self) -> str:
        return f"OpenArmArmView({self.side!r})"


class OpenArmBimanualAdapter(_OpenArmBase, BimanualArmRobot, HoldsAtStop):
    """OpenArm 2.0, two arms, one bus each. Preview: not yet run on a real robot.

    Joints are the left arm's then the right's; gripper calls act on both. ``move_to_pose`` works only per arm, in
    the driver's own process."""

    HOLD_NEEDS_THE_PROCESS: ClassVar[bool] = True
    CAPABILITIES: ClassVar[dict[str, Any]] = pair_capabilities()
    _ROBOT: ClassVar[str] = "enactic_openarm_bimanual"

    def __init__(self, right_channel: str, left_channel: str, fd: bool = True,
                 right_offsets: list[float] | None = None, left_offsets: list[float] | None = None) -> None:
        """The maker uses ``can0`` for the right arm and ``can1`` for the left; the two must differ."""
        super().__init__()
        right, left = _channel(right_channel, "right_channel"), _channel(left_channel, "left_channel")
        if right == left:
            raise ValueError("right_channel and left_channel must differ: both arms use the motor ids 0x01..0x08")
        fd = _fd(fd)
        self._stops = _Stops()
        self._arms = {
            "left": _Arm("left", left, fd, _offsets(left_offsets, "left_offsets"), self._stops, leader=False,
                         label=f"{self._label} left", version=self._version),
            "right": _Arm("right", right, fd, _offsets(right_offsets, "right_offsets"), self._stops, leader=False,
                          label=f"{self._label} right", version=self._version),
        }
        self._views = {side: OpenArmArmView(self, side) for side in ("left", "right")}
        self.exit_effect = None

    def _do_connect(self) -> bool:
        return self._open_arms()

    def get_left_arm(self) -> OpenArmArmView:
        return self._views["left"]

    def get_right_arm(self) -> OpenArmArmView:
        return self._views["right"]

    def get_joint_positions(self) -> list[float]:
        """The left arm's seven joints, then the right's."""
        self._ready()
        return self._arms["left"].joints() + self._arms["right"].joints()

    def get_joint_limits(self) -> list[list[float]]:
        return [[lo, hi] for side in ("left", "right") for lo, hi in self._arms[side].limits]

    def get_end_effector_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """The right arm's flange in its base frame."""
        self._ready()
        return self._tip_pose("right")

    def get_telemetry(self) -> TelemetryFrame:
        self._ready()
        try:
            position, quat = self._tip_pose("right")
            pose = [*map(float, position), *map(float, quat)]
        except Exception:  # noqa: BLE001 - a frame with no pose is better than none
            pose = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        closed = 1.0 - (self._arms["left"].gripper_width() + self._arms["right"].gripper_width()) / 2
        return TelemetryFrame(ts=time.time(), robot=self._ROBOT, joints=self.get_joint_positions(),
                              pose=pose, gripper=closed,
                              is_moving=any(arm.moving() for arm in self._arms.values()))

    def move_joints(self, joints: list[float], speed: float = 0.5) -> bool:
        """14 joints, the left arm's then the right's, moved together."""
        values = _numbers(joints, 14, "joints")
        return self._move({"left": values[:7], "right": values[7:]}, speed)

    def move_to_home(self) -> bool:
        return self._move({"left": list(REST_RAD), "right": list(REST_RAD)}, REST_SPEED)

    def move_to_pose(self, position: tuple[float, float, float],
                     orientation: tuple[float, float, float, float] | None = None, speed: float = 0.1) -> bool:
        raise ValueError("move_to_pose moves one arm: use get_left_arm() or get_right_arm(), in the driver's own "
                         "process only (with isolate: true, the default, those two give an app each arm's side and "
                         "joint positions, so it has no call for one arm alone)")

    def gripper_open(self, width: float | None = None) -> bool:
        """Open both grippers fully."""
        if width is not None:
            raise ValueError("these grippers open fully only: call gripper_open() with no width")
        return self._grip(["left", "right"], close=False)

    def gripper_close(self, force: float = 10.0) -> bool:
        """Close both grippers at their fixed current limit, whatever ``force``."""
        _force(force)
        return self._grip(["left", "right"], close=True)

    def gripper_get_width(self) -> float:
        """The two grippers' mean opening."""
        return (self._arms["left"].gripper_width() + self._arms["right"].gripper_width()) / 2


class _LeaderBase(LeaderArm):
    """Read only: the motors are never turned on, and every move raises ``UnsupportedTorqueModeError``."""

    SUPPORTED_TORQUE_MODES: set[TorqueMode] = {TorqueMode.OFF}
    TELEMETRY_HZ = 30.0
    DISCONNECT_TIMEOUT_S = 3.0
    # A 1.0 leader reads the same: a leader never moves, so the version's frames and gripper do not matter.
    VERSION: ClassVar[str] = "2.0"

    _arms: dict[str, _Arm]
    _order: tuple[str, ...]

    def _model(self) -> str:
        return type(self).__name__.removesuffix("Adapter")

    def _do_connect(self) -> bool:
        if all(arm.fresh() for arm in self._arms.values()):
            return True
        self._do_disconnect()
        try:
            import can
        except ImportError:
            from monorobot.install_hints import missing

            logger.error("%s needs %s", self._model(), missing(
                "enactic_openarm", why="python-can", checkout="python-can: install the enactic_openarm extra"))
            return False
        try:
            for side in self._order:
                logger.info("%s on %s connected: %s", self._arms[side].label, self._arms[side].channel,
                            self._arms[side].open(can))
        except Exception as exc:  # noqa: BLE001 - python-can, the OS and the motors each fail their own way
            logger.error("%s: %s", self._model(), exc)
            self._do_disconnect()
            return False
        return True

    def _do_disconnect(self) -> None:
        for arm in self._arms.values():
            arm.close()

    def is_connected(self) -> bool:
        return all(arm.fresh() for arm in self._arms.values())

    def _ready(self) -> None:
        if not self.is_connected():
            raise RuntimeError(f"{self._model()} is not connected; call connect() first")

    def emergency_stop(self) -> None:
        pass

    @property
    def torque_mode(self) -> TorqueMode:
        return TorqueMode.OFF

    def set_torque_mode(self, mode: TorqueMode) -> bool:
        if TorqueMode(mode) not in self.SUPPORTED_TORQUE_MODES:
            raise UnsupportedTorqueModeError(f"{self._model()} supports only torque mode 'off'")
        return True

    def get_joint_positions(self) -> list[float]:
        self._ready()
        return [v for side in self._order for v in self._arms[side].joints()]

    def get_gripper_positions(self) -> list[float]:
        """Each gripper's motor angle in radians."""
        self._ready()
        return [self._arms[side].gripper() for side in self._order]

    def get_motor_registers(self) -> list[dict[str, Any]]:
        return [info for side in self._order for info in self._arms[side].motor_registers()]

    def get_telemetry(self) -> TelemetryFrame:
        self._ready()
        width = sum(self._arms[side].gripper_width() for side in self._order) / len(self._order)
        return TelemetryFrame(ts=time.time(), robot=self._robot, joints=self.get_joint_positions(),
                              pose=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], gripper=1.0 - width, is_moving=False)

    _robot = "enactic_openarm_leader"

    def get_end_effector_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """The first arm's flange in its base frame."""
        self._ready()
        from monorobot.hal.kinematics import xyz_quat_from_pose

        side = self._order[0]
        return xyz_quat_from_pose(tip_in_base(side, self.VERSION, self._arms[side].joints()))

    def move_joints(self, joints: list[float], speed: float = 0.5) -> bool:
        self._require_position_control_mode()
        return False

    def move_to_pose(self, position: tuple[float, float, float],
                     orientation: tuple[float, float, float, float] | None = None, speed: float = 0.1) -> bool:
        self._require_position_control_mode()
        return False

    def move_to_home(self) -> bool:
        self._require_position_control_mode()
        return False

    def gripper_open(self, width: float | None = None) -> bool:
        self._require_position_control_mode()
        return False

    def gripper_close(self, force: float = 10.0) -> bool:
        self._require_position_control_mode()
        return False

    def gripper_get_width(self) -> float:
        return sum(self._arms[side].gripper_width() for side in self._order) / len(self._order)


class OpenArmLeaderAdapter(_LeaderBase):
    """OpenArm 2.0 as a leader, one arm, moved by hand. Preview: not yet run on a real robot."""

    CAPABILITIES: ClassVar[dict[str, Any]] = {**capabilities("right"), "has_gripper": False}

    def __init__(self, channel: str, side: Literal["right", "left"] = "right", fd: bool = True,
                 offsets: list[float] | None = None) -> None:
        """The settings of ``OpenArmAdapter``, so a leader's readings and its follower's targets share a frame."""
        super().__init__()
        self.side = _side(side)
        self.CAPABILITIES = {**capabilities(self.side), "has_gripper": False}  # type: ignore[misc]
        self._order = (self.side,)
        self._arms = {self.side: _Arm(self.side, _channel(channel, "channel"), _fd(fd), _offsets(offsets, "offsets"),
                                      _Stops(), leader=True, label=f"OpenArm leader ({self.side})")}


class OpenArmBimanualLeaderAdapter(_LeaderBase):
    """OpenArm 2.0 as a leader, two arms, left then right. Preview: not yet run on a real robot."""

    CAPABILITIES: ClassVar[dict[str, Any]] = leader_pair_capabilities()
    _robot = "enactic_openarm_bimanual_leader"

    def __init__(self, right_channel: str, left_channel: str, fd: bool = True,
                 right_offsets: list[float] | None = None, left_offsets: list[float] | None = None) -> None:
        super().__init__()
        right, left = _channel(right_channel, "right_channel"), _channel(left_channel, "left_channel")
        if right == left:
            raise ValueError("right_channel and left_channel must differ: both arms use the motor ids 0x01..0x08")
        fd = _fd(fd)
        self._order = ("left", "right")
        self._arms = {
            "left": _Arm("left", left, fd, _offsets(left_offsets, "left_offsets"), _Stops(), leader=True,
                         label="OpenArm leader left"),
            "right": _Arm("right", right, fd, _offsets(right_offsets, "right_offsets"), _Stops(), leader=True,
                          label="OpenArm leader right"),
        }


class OpenArmV1Adapter(OpenArmAdapter):
    """OpenArm 1.0, one arm. Preview: not yet run on a real robot.

    The flange is ``openarm_<side>_hand``. The hold uses the 2.0 gains, not yet measured on a 1.0 arm."""

    VERSION: ClassVar[str] = "1.0"
    CAPABILITIES: ClassVar[dict[str, Any]] = capabilities("right", "1.0")
    _ROBOT: ClassVar[str] = "enactic_openarm_v1"

    def gripper_get_width(self) -> float:
        """The fingers' opening as a share of 0.044 m. Raises when not connected."""
        self._ready()
        return self._arm.gripper_width()


class OpenArmV1BimanualAdapter(OpenArmBimanualAdapter):
    """OpenArm 1.0, two arms, one bus each. Preview: not yet run on a real robot.

    The hold uses the 2.0 gains, not yet measured on a 1.0 arm."""

    VERSION: ClassVar[str] = "1.0"
    CAPABILITIES: ClassVar[dict[str, Any]] = pair_capabilities("1.0")
    _ROBOT: ClassVar[str] = "enactic_openarm_v1_bimanual"

    def gripper_get_width(self) -> float:
        self._ready()
        return super().gripper_get_width()


ADAPTERS: dict[str, type] = {
    "enactic_openarm": OpenArmAdapter,
    "enactic_openarm_bimanual": OpenArmBimanualAdapter,
    "enactic_openarm_leader": OpenArmLeaderAdapter,
    "enactic_openarm_bimanual_leader": OpenArmBimanualLeaderAdapter,
    "enactic_openarm_v1": OpenArmV1Adapter,
    "enactic_openarm_v1_bimanual": OpenArmV1BimanualAdapter,
}

__all__ = [
    "ADAPTERS", "GRIPPER_CURRENT_PU", "GRIPPER_RAD", "LEROBOT_DEG", "LIMITS_RAD", "MAX_REACH_M", "PEDESTAL_RAD",
    "REST_RAD", "URDF", "URDF_RAD", "URDF_V1", "V1", "V1_FINGER_OPEN_M", "V1_GRIPPER_MOTOR_OPEN_RAD",
    "V1_GRIPPER_RAD", "V1_LIMITS_RAD", "V1_MAX_REACH_M", "V1_URDF_RAD", "V2", "VERSIONS", "OpenArmAdapter",
    "OpenArmArmView", "OpenArmBimanualAdapter", "OpenArmBimanualLeaderAdapter", "OpenArmLeaderAdapter",
    "OpenArmV1Adapter", "OpenArmV1BimanualAdapter", "Version", "capabilities", "frames", "joint_seconds",
    "kinematics", "pair_capabilities", "tip_in_base", "v1_finger_to_motor_rad", "v1_motor_rad_to_finger",
]

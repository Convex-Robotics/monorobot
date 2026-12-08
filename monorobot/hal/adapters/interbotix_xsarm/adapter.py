"""Interbotix X-series arms by Trossen Robotics: Dynamixel servos on protocol 2.0 at 1 Mbit/s through a U2D2.

Preview: not yet run on a real robot. Limits are the tighter of the vendored URDF and the maker's Position Limits,
each ``LIMIT_MARGIN_RAD`` inside; the sources are in ``description/SOURCE.txt``.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from monorobot.hal.adapters.dynamixel_bus import registers as reg
from monorobot.hal.adapters.dynamixel_bus.bus import BusError, DynamixelBus, rad_to_ticks, ticks_to_rad
from monorobot.hal.base import ArmRobot, LeaderArm, TorqueMode, UnsupportedTorqueModeError, required_port
from monorobot.hal.hold import HoldsAtStop
from monorobot.hal.limits import capability_limits, tighter, urdf_joint_limits, urdf_velocity_limits
from monorobot.hal.protocol import TelemetryFrame
from monorobot.hal.rest_path import (
    WORDS_LIMITS,
    WORDS_START_OUTSIDE,
    WORDS_START_UNREAD,
    WORDS_SURFACE,
    WORDS_UNCHECKED,
    RestPathBlocked,
    plan_rest_path,
)

logger = logging.getLogger(__name__)

DESCRIPTION = Path(__file__).resolve().parent / "description"
JOINT_NAMES = ("waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate")

LIMIT_MARGIN_RAD = 0.02
# Every move runs at most this share of the URDF's velocity limit.
PREVIEW_SPEED_CAP = 0.5
MAX_STEP_HZ = 50.0
# A step lasts at least this many times one read of every servo: one goal write, one fault read.
STEP_READS = 3.0
REACHED_RAD = 0.02
# The move to the sleep pose: its speed share, and how close it must get before torque off.
REST_SPEED = 0.2
REST_REACHED_RAD = 0.05
# That move's Profile Velocity, in the servo's units of 0.229 rev/min (27 is 0.65 rad/s). It must never be looser
# than the fence for an app's moves.
REST_FENCE_TIMES = 2.0
REST_PROFILE_VELOCITY = 27
# A loaded joint sits below its goal, and writing the goal where it reads would let it sag again, so on an arm taken
# over holding a Goal Position within this many ticks of the reading is kept.
GOAL_KEPT_TICKS = 30
# After a release the shoulder and the elbow settle a few degrees onto the frame's own stops, which may sit past the
# Position Limits; a limp joint this far past may be taken back by torque on, one further past is refused.
PAST_LIMIT_RAD = 0.1
# The staged pose when the direct way to the sleep pose is blocked, from Interbotix ALOHA's sleep_arms(home_first=True)
# (aloha/robot_utils.py 199-220 of https://github.com/Interbotix/aloha at 4fa6b2c).
ALOHA_STAGED = (0.0, -0.96, 1.16, 0.0, -0.3, 0.0)
# The URDF links kept clear of the table on the way down: six-joint arms, five-joint arms, and the PincherX 100.
INTERBOTIX_REST_FRAMES = ("upper_forearm_link", "wrist_link", "gripper_link", "ee_gripper_link")
FIVE_JOINT_REST_FRAMES = ("forearm_link", "wrist_link", "gripper_link", "ee_gripper_link")
PX100_REST_FRAMES = ("forearm_link", "gripper_link", "ee_gripper_link")
# How far apart a joint's two servos may read, and below which gap connect recalibrates the shadow, as the maker's
# driver does.
SHADOW_AGREE_TICKS = 20
SHADOW_CALIBRATE_TICKS = 200
# In the servo's units of 214.577 rev/min^2: about 7.5 rad/s^2.
PROFILE_ACCELERATION = 20
TIP_SPEED_CAP_M_S = 0.25
WAYPOINT_M = 0.01
POSE_TOLERANCE_M = 0.005
# Telemetry keeps to this share of the bus's time, so moves and a Stop are not kept waiting.
TELEMETRY_BUS_SHARE = 1 / 3
MAX_MOVE_S = 60.0
GRIPPER_WAIT_S = 3.0
GRIPPER_SETTLE_S = 0.3
GRIPPER_TOLERANCE_RAD = 0.03
# Gripper force fences: Goal PWM out of the XL430's 885 (it has no current sensing), and the XM430's Goal Current
# from the maker's aloha_vx300s.yaml (Current_Limit: 200).
WX250S_GRIP_PWM = 300
VX300S_GRIP_CURRENT = 200

SETUP_WORDS = "run the maker's setup once, with the arm resting"
ATTACH_WORDS = "so it can't be lowered from here. Support the arm, then switch its power off."
NO_LOWER_ATTACH_WORDS = "so it can't be taken over from here. Support the arm, then switch its power off."
WATCHDOG_TRIPPED_WORDS = ("servo {servo}'s bus watchdog has tripped, so it ignores new goals: support the arm, then "
                          "switch its power off and on")
WATCHDOG_SET_WORDS = ("servo {servo} has a bus watchdog set by other software: support the arm, then switch its "
                      "power off and on")
FAULT_WORDS = ("if it turned its torque off the arm may have dropped. Support it, then power the arm off and on.")
LEADER_ON_WORDS = "support the arm, then switch its power off and on"
PAST_LIMIT_WORDS = ("servo {servo} ({name}) lies {degrees:.1f} degrees past its servo's position limit, further than "
                    "torque on may take it back by itself, so torque was left off and nothing moved: support the arm, "
                    "move that joint back inside by hand, then try again")
GOAL_NOT_TAKEN_WORDS = ("servo {servo} ({name}) did not take its Goal Position (it reads {found}, not {wanted}), so "
                        "torque was left off and nothing moved: support the arm, then switch its power off and on")
PARTIAL_WORDS = ("some servos have torque on and some do not: support the arm, then switch its power off and on")
# A servo set to turn its torque on at power-up comes back on after every power cycle, and its Startup Configuration
# is writable only with torque off, so the servo maker's tool has to clear it.
STARTUP_WORDS = ("so a power cycle turns it back on. Support the arm, then clear bit 0 of its Startup Configuration "
                 "with Dynamixel Wizard, the servo maker's tool (turning torque off there lets the arm drop unless "
                 "held), then connect again")
PORT_WORDS = "Its port could not be opened: check that its board is plugged in, then try again."
BUS_WORDS = "Its servos did not answer as expected: check the arm's power supply and its cable, then try again."
SURFACE_WORDS = "The way to its {pose} passes too close to the table, so it holds where it is."
LIMITS_WORDS = "The way to its {pose} would leave its joint limits, so it holds where it is."
UNCHECKED_WORDS = "The way to its {pose} can't be checked, so it holds where it is."
OUTSIDE_WORDS = "It is outside its joint limits, so it holds where it is."
UNREAD_WORDS = "Its joints could not be read, so it holds where it is."
NOT_THERE_WORDS = "It couldn't reach its {pose}, so it holds where it is."
STOPPED_WORDS = "It was stopped, so it holds where it is."
LIMP_STOPPED_WORDS = "It was stopped before its motors came on, so it lies as it was."
CHANGED_WORDS = "Its servos changed since it was taken over, so it holds as it is."
UNANSWERED_WORDS = ("Some of its servos did not answer, so it may still hold. Support the arm, then switch its power "
                    "off.")
PARTLY_WORDS = "Some of its servos may still hold. Support the arm, then switch its power off."
RESTING_WORDS = "It is already resting with its motors off."
LIMP_WORDS = {
    WORDS_SURFACE: "It lies with its motors off; its way down to its {pose} passes too close to the table, so nothing "
                   "was moved.",
    WORDS_LIMITS: "It lies with its motors off; its way down to its {pose} would leave its joint limits, so nothing "
                  "was moved.",
    WORDS_UNCHECKED: "It lies with its motors off; its way down to its {pose} can't be checked, so nothing was moved.",
    WORDS_START_OUTSIDE: "It lies with its motors off, outside its joint limits, so nothing was moved.",
    WORDS_START_UNREAD: "It lies with its motors off; its joints could not be read, so nothing was moved.",
}
LIMP_NOT_THERE_WORDS = "It lies with its motors off; its way down to its {pose} can't be taken, so nothing was moved."
LIMP_UNREADIED_WORDS = ("It lies with its motors off; its servos could not be readied for torque on, so nothing "
                        "was moved.")
NO_REST_WORDS = "It has no rest pose, so it holds where it is. Support it, then switch it off."


@dataclass(frozen=True)
class Servo:
    """One servo as the maker's config sets it up."""

    id: int
    name: str
    model: int
    reverse: bool                   # Drive Mode bit 0
    mode: int                       # Operating Mode: 3, or 5 for a gripper with current sensing
    limits: tuple[int, int] | None  # Min and Max Position Limit to write, in ticks; None: left as found
    shadow_of: int | None = None    # the primary's ID: this servo's Secondary ID


@dataclass(frozen=True)
class Gripper:
    """How 0..1 and a width in metres map onto the gripper servo's angle."""

    closed_rad: float
    open_rad: float
    # The maker's horn geometry and the URDF's span of one finger, in metres; None when the angle is the opening.
    horn_radius: float | None = None
    arm_length: float | None = None
    finger_m: tuple[float, float] | None = None
    pwm: int | None = None          # Goal PWM fence, for a gripper with no current sensing
    current: int | None = None      # Goal Current fence, in current-based position mode


@dataclass(frozen=True)
class ArmTable:
    model: str
    slug: str
    urdf: Path
    tip: str
    servos: tuple[Servo, ...]
    joint_ids: tuple[int, ...]
    gripper_id: int | None
    gripper: Gripper | None
    # The rest pose of the app end and the Lower; None: the app end holds where it is.
    sleep: tuple[float, ...] | None
    home: tuple[float, ...]
    velocity_limit: int | None      # Velocity Limit written on every servo; None: left as found
    joints: tuple[str, ...] = JOINT_NAMES
    urdf_joints: tuple[str, ...] = JOINT_NAMES
    # Limits from a maker's spec page, radians per joint; None: the URDF and the registers only.
    spec_limits: tuple[tuple[float, float], ...] | None = None
    # A staged pose for when the direct way to ``sleep`` is blocked, the links kept clear of the table, and the name
    # the words give ``sleep``.
    staged: tuple[float, ...] | None = None
    rest_frames: tuple[str, ...] = ()
    rest_name: str = "sleep pose"

    @property
    def ids(self) -> tuple[int, ...]:
        return tuple(s.id for s in self.servos)

    @property
    def primaries(self) -> tuple[int, ...]:
        return tuple(s.id for s in self.servos if s.shadow_of is None)

    def servo(self, servo_id: int) -> Servo:
        return next(s for s in self.servos if s.id == servo_id)

    def joint_of(self, servo_id: int) -> str:
        return self.servo(servo_id).name


KNOWN_ARMS: list[ArmTable] = []


def register_arm(table: ArmTable) -> ArmTable:
    """Make ``table`` known, so a wrong arm on the port is named."""
    if all(t.model != table.model for t in KNOWN_ARMS):
        KNOWN_ARMS.append(table)
    return table


# One servo of a maker's config YAML: ID, name, Model Number, Drive Mode bit 0 (``Drive_Mode: 1``), Min and Max
# Position Limit in ticks (None: left as found), and the primary it shadows (``Secondary_ID``; None for 255).
Row = tuple[int, str, int, bool, tuple[int, int] | None, int | None]


def _interbotix(model: str, slug: str, urdf: str, rows: Sequence[Row], sleep: Sequence[float], gripper: Gripper,
                gripper_mode: int, staged: Sequence[float] | None = None,
                rest_frames: Sequence[str] = INTERBOTIX_REST_FRAMES) -> ArmTable:
    """An arm's table from its maker's YAML rows in ID order, the gripper last. Directions come from the rows: on
    some models the shadow is the reversed servo, on others the primary. The URDF's ``<model>/base_link`` sits at
    the bottom of the base, and the Lower takes that plane as the table."""
    *arm, grip = rows
    if grip[1] != "gripper" or [r[0] for r in rows] != sorted(r[0] for r in rows):
        raise ValueError(f"{model}: the rows must be in ID order and end with the gripper")
    servos = tuple(
        Servo(id=i, name=name, model=number, reverse=reverse,
              mode=gripper_mode if name == "gripper" else reg.POSITION_MODE, limits=limits, shadow_of=shadow_of)
        for i, name, number, reverse, limits, shadow_of in rows)
    primaries = tuple((r[0], r[1]) for r in arm if r[5] is None)
    joints = tuple(name for _, name in primaries)
    prefix = urdf.removesuffix(".urdf")
    return ArmTable(model=model, slug=slug, urdf=DESCRIPTION / urdf, tip=f"{prefix}/ee_gripper_link", servos=servos,
                    joint_ids=tuple(i for i, _ in primaries), gripper_id=grip[0], gripper=gripper,
                    sleep=tuple(sleep), home=(0.0,) * len(joints), velocity_limit=131, joints=joints,
                    urdf_joints=joints, staged=None if staged is None else tuple(staged),
                    rest_frames=tuple(f"{prefix}/{name}" for name in rest_frames))


def finger_to_angle(finger_m: float, horn_radius: float, arm_length: float) -> float:
    """The gripper servo's angle for one finger's place, metres from the middle (``xs_driver.cpp`` 812-826:
    pi/2 - acos((r^2 + f^2 - L^2) / (2 r f)))."""
    ratio = (horn_radius ** 2 + finger_m ** 2 - arm_length ** 2) / (2 * horn_radius * finger_m)
    return math.pi / 2 - math.acos(max(-1.0, min(1.0, ratio)))


def angle_to_finger(angle: float, horn_radius: float, arm_length: float) -> float:
    """One finger's place for the gripper servo's angle (``xs_driver.cpp`` 828-838: a1 + a2)."""
    a1 = horn_radius * math.sin(angle)
    c = math.sqrt(max(0.0, horn_radius ** 2 - a1 ** 2))
    return a1 + math.sqrt(max(0.0, arm_length ** 2 - c ** 2))


def _horn_gripper(horn: float, arm: float, finger: tuple[float, float], **fence: int) -> Gripper:
    return Gripper(closed_rad=finger_to_angle(finger[0], horn, arm), open_rad=finger_to_angle(finger[1], horn, arm),
                   horn_radius=horn, arm_length=arm, finger_m=finger, **fence)


# The rows are the maker's interbotix_xsarm_control/config/<model>.yaml of interbotix_ros_manipulators at
# 0bb2b0e6d0e619bff02cf74dbd5af5681dcf80c9, which sets Velocity_Limit 131 on every servo; the Model Numbers are from
# interbotix_xsarms_docs docs/_data/servos_<model>.csv at f1ee35e. The grippers' horn geometry is the YAML's grippers:
# block, the finger span the URDF's left_finger.
_XM430, _XM540, _XL430 = reg.XM430_W350, reg.XM540_W270, reg.XL430_W250
_FULL = (0, 4095)

WX250S = register_arm(_interbotix(
    "WidowX 250 S", "interbotix_wx250s", "wx250s.urdf",
    ((1, "waist", _XM430, False, _FULL, None),
     (2, "shoulder", _XM430, False, (819, 3345), None),
     (3, "shoulder_shadow", _XM430, True, (819, 3345), 2),
     (4, "elbow", _XM430, False, (648, 3094), None),
     (5, "elbow_shadow", _XM430, True, (648, 3094), 4),
     (6, "forearm_roll", _XM430, False, _FULL, None),
     (7, "wrist_angle", _XM430, True, (910, 3447), None),
     (8, "wrist_rotate", _XL430, False, _FULL, None),
     (9, "gripper", _XL430, False, _FULL, None)),
    (0.0, -1.80, 1.55, 0.0, 0.8, 0.0), _horn_gripper(0.014, 0.024, (0.015, 0.037), pwm=WX250S_GRIP_PWM),
    reg.POSITION_MODE, ALOHA_STAGED))
# The maker's sleep shoulder is -1.85; -1.83 keeps it inside our margin of the shoulder's limit.
VX300S = register_arm(_interbotix(
    "ViperX 300 S", "interbotix_vx300s", "vx300s.urdf",
    ((1, "waist", _XM540, False, _FULL, None),
     (2, "shoulder", _XM540, True, (841, 2867), None),
     (3, "shoulder_shadow", _XM540, False, (841, 2867), 2),
     (4, "elbow", _XM540, True, (898, 3094), None),
     (5, "elbow_shadow", _XM540, False, (898, 3094), 4),
     (6, "forearm_roll", _XM540, False, _FULL, None),
     (7, "wrist_angle", _XM540, True, (830, 3504), None),
     (8, "wrist_rotate", _XM430, False, _FULL, None),
     (9, "gripper", _XM430, False, _FULL, None)),
    (0.0, -1.83, 1.55, 0.0, 0.8, 0.0), _horn_gripper(0.022, 0.036, (0.021, 0.057), current=VX300S_GRIP_CURRENT),
    reg.CURRENT_BASED_POSITION_MODE, ALOHA_STAGED))

# The other X-series arms have no forearm roll, and no maker file gives them a staged pose.


def _small_gripper(**fence: int) -> Gripper:
    return _horn_gripper(0.014, 0.024, (0.015, 0.037), **fence)


PX100 = register_arm(_interbotix(
    "PincherX 100", "interbotix_px100", "px100.urdf",
    ((1, "waist", _XL430, False, _FULL, None),
     (2, "shoulder", _XL430, True, (784, 3265), None),
     (3, "elbow", _XL430, True, (671, 3094), None),
     (4, "wrist_angle", _XL430, True, (910, 3447), None),
     (5, "gripper", _XL430, False, _FULL, None)),
    (0.0, -1.88, 1.5, 0.8), _small_gripper(pwm=WX250S_GRIP_PWM), reg.POSITION_MODE,
    rest_frames=PX100_REST_FRAMES))
PX150 = register_arm(_interbotix(
    "PincherX 150", "interbotix_px150", "px150.urdf",
    ((1, "waist", _XL430, False, _FULL, None),
     (2, "shoulder", _XL430, False, (762, 3311), None),
     (3, "shoulder_shadow", _XL430, True, (762, 3311), 2),
     (4, "elbow", _XL430, False, (682, 3129), None),
     (5, "elbow_shadow", _XL430, True, (682, 3129), 4),
     (6, "wrist_angle", _XL430, True, (910, 3447), None),
     (7, "wrist_rotate", _XL430, False, _FULL, None),
     (8, "gripper", _XL430, False, _FULL, None)),
    (0.0, -1.80, 1.55, 0.8, 0.0), _small_gripper(pwm=WX250S_GRIP_PWM), reg.POSITION_MODE,
    rest_frames=FIVE_JOINT_REST_FRAMES))
RX150 = register_arm(_interbotix(
    "ReactorX 150", "interbotix_rx150", "rx150.urdf",
    ((1, "waist", _XM430, False, _FULL, None),
     (2, "shoulder", _XM430, True, (841, 3185), None),
     (3, "elbow", _XM430, True, (887, 3129), None),
     (4, "wrist_angle", _XL430, True, (910, 3447), None),
     (5, "wrist_rotate", _XL430, False, _FULL, None),
     (6, "gripper", _XL430, False, _FULL, None)),
    (0.0, -1.80, 1.55, 0.8, 0.0), _small_gripper(pwm=WX250S_GRIP_PWM), reg.POSITION_MODE,
    rest_frames=FIVE_JOINT_REST_FRAMES))
# Its waist is an XL430 (servos_rx200.csv).
RX200 = register_arm(_interbotix(
    "ReactorX 200", "interbotix_rx200", "rx200.urdf",
    ((1, "waist", _XL430, False, _FULL, None),
     (2, "shoulder", _XM430, False, (819, 3333), None),
     (3, "shoulder_shadow", _XM430, True, (819, 3333), 2),
     (4, "elbow", _XM430, True, (819, 3106), None),
     (5, "wrist_angle", _XL430, True, (910, 3447), None),
     (6, "wrist_rotate", _XL430, False, _FULL, None),
     (7, "gripper", _XL430, False, _FULL, None)),
    (0.0, -1.80, 1.55, 0.8, 0.0), _small_gripper(pwm=WX250S_GRIP_PWM), reg.POSITION_MODE,
    rest_frames=FIVE_JOINT_REST_FRAMES))
# The maker's sleep shoulder is -1.88, past our margin of its limit; -1.86 keeps it inside.
WX200 = register_arm(_interbotix(
    "WidowX 200", "interbotix_wx200", "wx200.urdf",
    ((1, "waist", _XM430, False, _FULL, None),
     (2, "shoulder", _XM430, False, (819, 3333), None),
     (3, "shoulder_shadow", _XM430, True, (819, 3333), 2),
     (4, "elbow", _XM430, True, (819, 3106), None),
     (5, "wrist_angle", _XM430, True, (910, 3447), None),
     (6, "wrist_rotate", _XL430, False, _FULL, None),
     (7, "gripper", _XL430, False, _FULL, None)),
    (0.0, -1.86, 1.5, 0.8, 0.0), _small_gripper(pwm=WX250S_GRIP_PWM), reg.POSITION_MODE,
    rest_frames=FIVE_JOINT_REST_FRAMES))
WX250 = register_arm(_interbotix(
    "WidowX 250", "interbotix_wx250", "wx250.urdf",
    ((1, "waist", _XM430, False, _FULL, None),
     (2, "shoulder", _XM430, False, (819, 3345), None),
     (3, "shoulder_shadow", _XM430, True, (819, 3345), 2),
     (4, "elbow", _XM430, False, (648, 3094), None),
     (5, "elbow_shadow", _XM430, True, (648, 3094), 4),
     (6, "wrist_angle", _XM430, True, (910, 3447), None),
     (7, "wrist_rotate", _XL430, False, _FULL, None),
     (8, "gripper", _XL430, False, _FULL, None)),
    (0.0, -1.80, 1.55, 0.8, 0.0), _small_gripper(pwm=WX250S_GRIP_PWM), reg.POSITION_MODE,
    rest_frames=FIVE_JOINT_REST_FRAMES))
VX250 = register_arm(_interbotix(
    "ViperX 250", "interbotix_vx250", "vx250.urdf",
    ((1, "waist", _XM540, False, _FULL, None),
     (2, "shoulder", _XM540, True, (887, 3185), None),
     (3, "shoulder_shadow", _XM540, False, (887, 3185), 2),
     (4, "elbow", _XM540, True, (887, 3094), None),
     (5, "wrist_angle", _XM430, True, (910, 3447), None),
     (6, "wrist_rotate", _XM430, False, _FULL, None),
     (7, "gripper", _XM430, False, _FULL, None)),
    (0.0, -1.76, 1.55, 0.8, 0.0), _small_gripper(current=VX300S_GRIP_CURRENT), reg.CURRENT_BASED_POSITION_MODE,
    rest_frames=FIVE_JOINT_REST_FRAMES))
# The maker's sleep shoulder is -1.85; -1.83 keeps it inside our margin, as on the ViperX 300 S.
VX300 = register_arm(_interbotix(
    "ViperX 300", "interbotix_vx300", "vx300.urdf",
    ((1, "waist", _XM540, False, _FULL, None),
     (2, "shoulder", _XM540, True, (841, 2867), None),
     (3, "shoulder_shadow", _XM540, False, (841, 2867), 2),
     (4, "elbow", _XM540, True, (898, 3094), None),
     (5, "elbow_shadow", _XM540, False, (898, 3094), 4),
     (6, "wrist_angle", _XM540, True, (830, 3504), None),
     (7, "wrist_rotate", _XM430, False, _FULL, None),
     (8, "gripper", _XM430, False, _FULL, None)),
    (0.0, -1.83, 1.55, 0.8, 0.0), _horn_gripper(0.022, 0.036, (0.021, 0.057), current=VX300S_GRIP_CURRENT),
    reg.CURRENT_BASED_POSITION_MODE, rest_frames=FIVE_JOINT_REST_FRAMES))


def register_limits(table: ArmTable) -> tuple[tuple[float, float], ...]:
    """Each joint's Min and Max Position Limit, in radians."""
    out = []
    for servo_id in table.joint_ids:
        lo, hi = table.servo(servo_id).limits or (0, 4095)
        out.append((ticks_to_rad(lo), ticks_to_rad(hi)))
    return tuple(out)


def margined(limits: Sequence[tuple[float, float]]) -> tuple[tuple[float, float], ...]:
    return tuple((lo + LIMIT_MARGIN_RAD, hi - LIMIT_MARGIN_RAD) for lo, hi in limits)


def source_limits(table: ArmTable) -> tuple[tuple[float, float], ...]:
    """The tighter of the URDF, the registers and any spec page, with no margin: where the arm may lie."""
    found = tighter(urdf_joint_limits(table.urdf, table.urdf_joints), register_limits(table))
    if table.spec_limits is not None:
        found = tighter(found, table.spec_limits)
    return tuple(found)


def joint_limits(table: ArmTable) -> tuple[tuple[float, float], ...]:
    """The tighter of the URDF, the registers and any spec page, each ``LIMIT_MARGIN_RAD`` inside."""
    return margined(source_limits(table))


def joint_speeds(table: ArmTable) -> tuple[float, ...]:
    """Each joint's top speed in rad/s: the URDF's velocity limit times ``PREVIEW_SPEED_CAP``."""
    return tuple(v * PREVIEW_SPEED_CAP for v in urdf_velocity_limits(table.urdf, table.urdf_joints))


def max_reach(table: ArmTable) -> float:
    """The sum of the joint origins' lengths from the base to the tip: no tip goes further."""
    import xml.etree.ElementTree as ElementTree

    root = ElementTree.parse(table.urdf).getroot()
    by_child = {}
    for joint in root.findall("joint"):
        child = joint.find("child")
        if child is not None:
            by_child[child.get("link")] = joint
    total, link = 0.0, table.tip
    while link in by_child:
        joint = by_child[link]
        origin = joint.find("origin")
        if origin is not None:
            total += math.dist((0.0, 0.0, 0.0), [float(v) for v in origin.get("xyz", "0 0 0").split()])
        link = joint.find("parent").get("link")  # type: ignore[union-attr]
    return round(total, 4)


def capabilities(table: ArmTable, *, gripper: bool = True) -> dict[str, Any]:
    return {
        "kind": "arm", "dof": len(table.joints), "has_gripper": gripper and table.gripper is not None,
        "position_feedback": True, "max_reach_m": max_reach(table), **capability_limits(joint_limits(table)),
        "extras": {"bus": "Dynamixel protocol 2.0, 1 Mbit/s", "joint_speed_rad_s": list(joint_speeds(table))},
    }


_kinematics: dict[str, Any] = {}
_kinematics_lock = threading.Lock()


def kinematics(table: ArmTable) -> Any:
    """The URDF chain to the tip (ikpy), within the driver's limits; built once per model."""
    with _kinematics_lock:
        if table.slug not in _kinematics:
            from monorobot.hal.kinematics import URDFChainKinematics

            _kinematics[table.slug] = URDFChainKinematics(table.urdf, list(table.urdf_joints), target_frame=table.tip,
                                                          joint_limits_rad=joint_limits(table))
        return _kinematics[table.slug]


def _baudrate(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"baudrate must be a whole number of bit/s above 0, not {value!r}")
    return value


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


SETUP_REGISTERS = (reg.FIRMWARE_VERSION, reg.BAUD_RATE, reg.RETURN_DELAY_TIME, reg.DRIVE_MODE, reg.OPERATING_MODE,
                   reg.SECONDARY_ID, reg.MIN_POSITION_LIMIT, reg.MAX_POSITION_LIMIT, reg.VELOCITY_LIMIT,
                   reg.SHUTDOWN, reg.TORQUE_ENABLE, reg.HARDWARE_ERROR_STATUS, reg.HOMING_OFFSET, reg.BUS_WATCHDOG)


def read_setup(bus: DynamixelBus, table: ArmTable) -> dict[int, dict[str, int | None]]:
    """Each servo's setup registers by name, and its Startup Configuration (None below firmware V45)."""
    out: dict[int, dict[str, int | None]] = {}
    for servo in table.servos:
        values: dict[str, int | None] = {r.name: bus.read(servo.id, r) for r in SETUP_REGISTERS}
        values[reg.STARTUP_CONFIGURATION.name] = bus.startup_configuration(servo.id)
        out[servo.id] = values
    return out


class NoAnswer(RuntimeError):
    """A servo of the table did not answer its ping at connect; ``words`` say so for a person, without the SDK's
    message or the port."""

    def __init__(self, message: str, words: str) -> None:
        super().__init__(message)
        self.words = words


class Refusal(RuntimeError):
    """This driver will not take the arm over as it is. The words are its own, for a person."""


def _a(name: str) -> str:
    """``name`` after "a" or "an"; a leading X is said "ex", so it takes "an"."""
    return f"{'an' if name[:1] in ('A', 'E', 'I', 'O', 'X') else 'a'} {name}"


def check_models(bus: DynamixelBus, table: ArmTable, port: str, *, one_past: bool = True) -> None:
    """Ping each servo and refuse an arm whose Model Numbers are not the table's, naming the arm it looks like. A
    silent servo raises ``NoAnswer`` (perhaps a smaller arm). ``one_past`` also refuses an answer from the ID one past
    the table's last, so a bigger arm whose first servos match is not taken for this one."""
    found: dict[int, int] = {}
    for servo in table.servos:
        try:
            found[servo.id] = bus.ping(servo.id)
        except BusError as exc:
            words = (f"servo {servo.id} did not answer: this may be a smaller arm than {_a(table.model)}, or its "
                     f"power is off")
            raise NoAnswer(f"{words} ({exc}; on {port}, at 1 Mbit/s)", words) from None
    wanted = {s.id: s.model for s in table.servos}
    if found == wanted:
        if one_past:
            extra = max(table.ids) + 1
            try:
                bus.ping(extra)
            except BusError:
                return
            raise Refusal(f"this arm has more servos than {_a(table.model)}: servo {extra} answers")
        return
    for other in KNOWN_ARMS:
        if (other.model != table.model and set(other.ids) == set(found)
                and all(found[s.id] == s.model for s in other.servos)):
            raise Refusal(f"this looks like {_a(other.model)}, not {_a(table.model)}")
    servo_id = next(i for i in wanted if found[i] != wanted[i])
    name = reg.MODEL_NAMES.get(found[servo_id], f"model {found[servo_id]}")
    raise Refusal(f"this looks like another arm, not {_a(table.model)}: servo {servo_id} is {_a(name)} "
                  f"({found[servo_id]}), not the {reg.MODEL_NAMES[wanted[servo_id]]} {_a(table.model)} has")


@dataclass(frozen=True)
class Difference:
    servo: int
    register: reg.Register
    found: int | None
    wanted: int
    words: str
    writable: bool


def differences(table: ArmTable, setup: Mapping[int, Mapping[str, int | None]]) -> list[Difference]:
    """Every setup register that is not as the table wants it, in the servos' order."""
    out = []
    for servo in table.servos:
        values = setup[servo.id]

        def add(register: reg.Register, wanted: int, words: str, writable: bool = True, *,
                values: Mapping[str, int | None] = values, servo: Servo = servo) -> None:
            found = values.get(register.name)
            if found is not None and found != wanted:
                out.append(Difference(servo.id, register, found, wanted, words, writable))

        add(reg.BAUD_RATE, reg.BAUD_1M, f"servo {servo.id} Baud Rate is {values[reg.BAUD_RATE.name]}, not 3 "
            f"(1 Mbit/s)", False)
        add(reg.SECONDARY_ID, servo.shadow_of if servo.shadow_of is not None else 255,
            f"servo {servo.id} Secondary ID is {values[reg.SECONDARY_ID.name]}, not "
            f"{servo.shadow_of if servo.shadow_of is not None else 255}", False)
        drive = int(values[reg.DRIVE_MODE.name] or 0)
        if reg.bit(drive, reg.DRIVE_REVERSE_BIT) != servo.reverse:
            out.append(Difference(servo.id, reg.DRIVE_MODE, drive,
                                  reg.with_bit(drive, reg.DRIVE_REVERSE_BIT, servo.reverse),
                                  f"servo {servo.id} is {'not ' if servo.reverse else ''}reversed", False))
        if reg.bit(drive, reg.DRIVE_TIME_PROFILE_BIT):
            out.append(Difference(servo.id, reg.DRIVE_MODE, drive,
                                  reg.with_bit(drive, reg.DRIVE_TIME_PROFILE_BIT, False),
                                  f"servo {servo.id} Drive Mode is time-based", True))
        if reg.bit(drive, reg.DRIVE_TORQUE_ON_BY_GOAL_BIT):
            out.append(Difference(servo.id, reg.DRIVE_MODE, drive,
                                  reg.with_bit(drive, reg.DRIVE_TORQUE_ON_BY_GOAL_BIT, False),
                                  f"servo {servo.id} Drive Mode turns torque on by a goal", True))
        add(reg.RETURN_DELAY_TIME, 0, f"servo {servo.id} Return Delay Time is {values[reg.RETURN_DELAY_TIME.name]}, "
            f"not 0")
        add(reg.OPERATING_MODE, servo.mode, f"servo {servo.id} Operating Mode is "
            f"{values[reg.OPERATING_MODE.name]}, not {servo.mode}")
        if servo.limits is not None:
            add(reg.MIN_POSITION_LIMIT, servo.limits[0], f"servo {servo.id} Min Position Limit is "
                f"{values[reg.MIN_POSITION_LIMIT.name]}, not {servo.limits[0]}")
            add(reg.MAX_POSITION_LIMIT, servo.limits[1], f"servo {servo.id} Max Position Limit is "
                f"{values[reg.MAX_POSITION_LIMIT.name]}, not {servo.limits[1]}")
        if table.velocity_limit is not None:
            add(reg.VELOCITY_LIMIT, table.velocity_limit, f"servo {servo.id} Velocity Limit is "
                f"{values[reg.VELOCITY_LIMIT.name]}, not {table.velocity_limit}")
        startup = values.get(reg.STARTUP_CONFIGURATION.name)
        if startup is not None and reg.bit(startup, reg.STARTUP_TORQUE_ON_BIT):
            out.append(Difference(servo.id, reg.STARTUP_CONFIGURATION, startup, reg.with_bit(startup, 0, False),
                                  f"servo {servo.id} turns its torque on at power-up", True))
    return out


def _kept_goals(present: Mapping[int, int], goals: Mapping[int, int]) -> dict[int, int]:
    return {i: goals[i] if abs(goals[i] - present[i]) <= GOAL_KEPT_TICKS else present[i] for i in present}


def _sentence(words: str) -> str:
    words = words.strip()
    words = words[:1].upper() + words[1:]
    return words if words.endswith((".", "!", "?")) else words + "."


def _shadow_pairs(table: ArmTable) -> list[tuple[int, int]]:
    return [(s.shadow_of, s.id) for s in table.servos if s.shadow_of is not None]


class _Stops:
    """Every stop and fault counts and latches. ``stops_owing_hold`` counts the Stops owed a hold,
    ``holds_written`` how many of them a written hold covers."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.count = 0
        self.latched = False
        self.stops_owing_hold = 0
        self.holds_written = 0

    def stop(self, *, hold: bool = False) -> None:
        with self.lock:
            self.count += 1
            self.latched = True
            if hold:
                self.stops_owing_hold += 1


class _XSArmBase(ArmRobot, HoldsAtStop):
    """An X-series arm whose servos hold by themselves: one table (``TABLE``) of servos, limits and poses."""

    TABLE: ClassVar[ArmTable]
    HOLD_NEEDS_THE_PROCESS: ClassVar[bool] = False
    LOWER: ClassVar[str | None] = "release"
    # The longest lower_to_rest() takes, connect excluded: 2.5 t + 7 s for the slowest way down t, rounded up to the
    # next 10 s; a test recomputes it.
    LOWER_MOST_S: ClassVar[float] = 50.0
    TELEMETRY_HZ = 30.0
    RPC_TIMEOUT_S = 1.5 * MAX_MOVE_S + 30.0
    DISCONNECT_TIMEOUT_S = 75.0
    EXTRA = "interbotix_xsarm"

    def __init__(self, port: str, baudrate: int = 1_000_000) -> None:
        """``port``: the U2D2's serial port (``/dev/ttyUSB0``, ``/dev/cu.usbserial-...``), never guessed.
        ``baudrate``: 1 Mbit/s, as the maker sets it."""
        super().__init__()
        self.port = required_port(port, self.TABLE.model)
        self.baudrate = _baudrate(baudrate)
        self._bus: DynamixelBus | None = None
        self._stops = _Stops()
        self._move_lock = threading.Lock()
        self._setup: dict[int, dict[str, int | None]] = {}
        self._engaged = False           # torque on, from this driver or as found at connect
        self._prepared = False          # goals, profiles and the gripper's fence written
        self._moving = False
        self._step_s = 1.0 / MAX_STEP_HZ
        self._frame_began: float | None = None   # when the last telemetry frame began its reads
        self._frame_s = 0.0                      # how long those reads took, waiting for the bus included
        self._kept_start: list[float] | None = None   # the first move's start on an arm taken over holding
        self._fault_words: str | None = None
        self.exit_effect: str | None = None
        # What the last connect or Lower found, for the window's Lower.
        self.lower_words: str | None = None
        self.motors_unreachable = False
        self.partly_released = False
        # Each joint as read under the bus lock just before the last release turned torque off, in radians.
        self.arrived_at: list[float] | None = None
        # Whether the motors were on since the last connect or Lower began. False only when every servo was found
        # with torque off and no torque on was sent since, so the arm lies as it was; None before a connect.
        self.lower_engaged: bool | None = None


    def _model(self) -> str:
        return self.TABLE.model

    def _do_connect(self) -> bool:
        if self.is_connected():
            return True
        self._close()
        self.lower_words, self.motors_unreachable, self.partly_released = None, False, False
        self.lower_engaged = None
        try:
            import dynamixel_sdk
        except ImportError:
            from monorobot.install_hints import missing

            return self._refused(f"{self._model()} needs " + missing(
                self.EXTRA, why="dynamixel-sdk", checkout=f"dynamixel-sdk: install the {self.EXTRA} extra"),
                                 "The servo maker's dynamixel-sdk package is not installed here.")
        bus = DynamixelBus(dynamixel_sdk, self.port, self.baudrate, self._model())
        try:
            bus.open()
        except BusError as exc:
            bus.close()
            return self._refused(f"{self._model()}: {exc}", PORT_WORDS)
        try:
            check_models(bus, self.TABLE, self.port)
            self._measure(bus)
            setup = read_setup(bus, self.TABLE)
            self._log_setup(setup)
            for servo_id, values in setup.items():
                if values[reg.HARDWARE_ERROR_STATUS.name]:
                    raise Refusal(
                        f"servo {servo_id} ({self.TABLE.joint_of(servo_id)}) reports "
                        f"{reg.hardware_error_words(int(values[reg.HARDWARE_ERROR_STATUS.name] or 0))}: support "
                        f"the arm, then switch its power off and on")
            self._refuse_watchdog(setup)
            torque = {i: bool(values[reg.TORQUE_ENABLE.name]) for i, values in setup.items()}
            if all(torque.values()):
                self._attach(bus, setup)
                self._engaged = True
            elif not any(torque.values()):
                setup = self._configure(bus, setup)
                self._engaged = False
            else:
                self.motors_unreachable = True
                self._refuse_startup(setup)
                raise Refusal(PARTIAL_WORDS)
        except NoAnswer as exc:
            self.motors_unreachable = True
            bus.close()
            return self._refused(f"{self._model()}: {exc}", _sentence(exc.words))
        except Refusal as exc:
            bus.close()
            return self._refused(f"{self._model()}: {exc}", _sentence(str(exc)))
        except BusError as exc:
            bus.close()
            return self._refused(f"{self._model()}: {exc}", BUS_WORDS)
        except RuntimeError as exc:
            bus.close()
            return self._refused(f"{self._model()}: {exc}", None)
        self._bus, self._setup = bus, setup
        self._prepared = False
        self.exit_effect = None
        self.lower_engaged = self._engaged
        return True

    def _refused(self, log_words: str, words: str | None) -> bool:
        """Log a refused connect and, on an arm with a Lower, put ``words`` in ``lower_words``: this driver's own
        sentence, never what the SDK or the system said. None leaves the helper's own words. Returns False."""
        logger.error("%s", log_words)
        if self.LOWER is not None:
            self.lower_words = words
        return False

    def _measure(self, bus: DynamixelBus) -> None:
        _, seconds = bus.timed_sync_read(reg.PRESENT_POSITION, self.TABLE.ids)
        self._step_s = max(1.0 / MAX_STEP_HZ, STEP_READS * seconds)
        self._frame_began, self._frame_s = None, 2 * seconds     # a frame: the joints, then the gripper
        logger.info("%s: one read of its %d servos took %.1f ms; moves step at %.0f Hz, telemetry at most %.0f Hz",
                    self._model(), len(self.TABLE.ids), seconds * 1000, 1.0 / self._step_s,
                    self.get_telemetry_rate())

    def _log_setup(self, setup: Mapping[int, Mapping[str, int | None]]) -> None:
        for servo in self.TABLE.servos:
            values = setup[servo.id]
            line = (f"servo {servo.id} ({servo.name}) {reg.MODEL_NAMES.get(servo.model, servo.model)} firmware "
                    f"V{values[reg.FIRMWARE_VERSION.name]}, Shutdown {values[reg.SHUTDOWN.name]}")
            if servo.id == self.TABLE.gripper_id:
                logger.info("%s: the gripper, %s (left as found)", self._model(), line)
            else:
                logger.info("%s: %s (left as found)", self._model(), line)

    def _configure(self, bus: DynamixelBus, setup: dict[int, dict[str, int | None]]) -> dict[
            int, dict[str, int | None]]:
        """Torque off on every servo: write each value that differs, then read every servo back by its own ID."""
        found = differences(self.TABLE, setup)
        fixed = [d for d in found if not d.writable]
        if fixed:
            raise Refusal(f"{fixed[0].words}: {SETUP_WORDS}")
        # A primary before its shadow, the maker's order (xs_driver.cpp 145-190). The e-Manual says EEPROM cannot be
        # written through a Secondary ID, but each write is still checked against the servo's value now.
        for servo in self.TABLE.servos:
            # Drive Mode one bit at a time, the direction bit as read, so a shadow that took its primary's write gets
            # its own value back.
            value = int(setup[servo.id][reg.DRIVE_MODE.name] or 0)
            for number in (reg.DRIVE_TIME_PROFILE_BIT, reg.DRIVE_TORQUE_ON_BY_GOAL_BIT):
                value = reg.with_bit(value, number, False)
                now = bus.read(servo.id, reg.DRIVE_MODE)
                if now != value:
                    bus.write_eeprom(servo.id, reg.DRIVE_MODE, value)
                    logger.info("%s: servo %d Drive Mode %s written as %s", self._model(), servo.id,
                                format(now, "04b"), format(value, "04b"))
            for diff in (d for d in found if d.servo == servo.id and d.register is not reg.DRIVE_MODE):
                if diff.register is reg.STARTUP_CONFIGURATION:
                    bus.write_eeprom_bit(servo.id, reg.STARTUP_CONFIGURATION, reg.STARTUP_TORQUE_ON_BIT, False,
                                         int(diff.found or 0))
                elif bus.read(servo.id, diff.register) != diff.wanted:
                    bus.write_eeprom(servo.id, diff.register, diff.wanted)
                logger.info("%s: %s; written", self._model(), diff.words)
        self._calibrate_shadows(bus)
        after = read_setup(bus, self.TABLE)
        left = differences(self.TABLE, after)
        if left:
            raise Refusal(f"{left[0].words} after the setup was written: {SETUP_WORDS}")
        self._check_shadows(bus)
        return after

    def _refuse_watchdog(self, setup: Mapping[int, Mapping[str, int | None]]) -> None:
        """Refuse a Bus Watchdog that is not 0: set by other software (positive), or tripped (-1), when the servo
        ignores new goals. Never written."""
        for servo in self.TABLE.servos:
            value = setup[servo.id].get(reg.BUS_WATCHDOG.name)
            if value is None or value == 0:
                continue
            words = WATCHDOG_TRIPPED_WORDS if value < 0 else WATCHDOG_SET_WORDS
            raise Refusal(words.format(servo=servo.id))

    def _attach(self, bus: DynamixelBus, setup: Mapping[int, Mapping[str, int | None]]) -> None:
        """Torque on on every servo: write nothing and refuse any difference."""
        self._refuse_startup(setup)
        found = differences(self.TABLE, setup)
        if found:
            words = ATTACH_WORDS if self.LOWER is not None else NO_LOWER_ATTACH_WORDS
            raise Refusal(f"its servos are set up differently ({found[0].words}), {words}")
        self._check_shadows(bus)
        logger.info("%s: its servos hold with torque on; taken over as they are", self._model())

    def _refuse_startup(self, setup: Mapping[int, Mapping[str, int | None]]) -> None:
        """Refuse a servo with torque on that turns its torque on at power-up: a power cycle would not help."""
        for diff in differences(self.TABLE, setup):
            if diff.register is reg.STARTUP_CONFIGURATION and setup[diff.servo][reg.TORQUE_ENABLE.name]:
                raise Refusal(f"{diff.words}, {STARTUP_WORDS}")

    def _check_shadows(self, bus: DynamixelBus) -> None:
        if not _shadow_pairs(self.TABLE):
            return
        present = bus.sync_read(reg.PRESENT_POSITION, self.TABLE.ids)
        for primary, shadow in _shadow_pairs(self.TABLE):
            if abs(present[primary] - present[shadow]) > SHADOW_AGREE_TICKS:
                raise Refusal(
                    f"the {self.TABLE.joint_of(primary)}'s two servos disagree ({present[primary]} and "
                    f"{present[shadow]}): run the maker's setup once, or power cycle with the arm resting")

    def _calibrate_shadows(self, bus: DynamixelBus) -> None:
        """With torque off, give a shadow that is off its primary the Homing Offset of the maker's formula
        (``xs_driver.cpp`` 1269-1300)."""
        for primary, shadow in _shadow_pairs(self.TABLE):
            gap = abs(bus.read(primary, reg.PRESENT_POSITION) - bus.read(shadow, reg.PRESENT_POSITION))
            if gap <= SHADOW_AGREE_TICKS or gap >= SHADOW_CALIBRATE_TICKS:
                continue
            bus.write_eeprom(shadow, reg.HOMING_OFFSET, 0)
            master = bus.read(primary, reg.PRESENT_POSITION)
            position = bus.read(shadow, reg.PRESENT_POSITION)
            drive = bus.read(shadow, reg.DRIVE_MODE)
            offset = position - master if reg.bit(drive, reg.DRIVE_REVERSE_BIT) else master - position
            bus.write_eeprom(shadow, reg.HOMING_OFFSET, offset)
            logger.info("%s: the %s's shadow (servo %d) was %d ticks off; its Homing Offset is now %d", self._model(),
                        self.TABLE.joint_of(primary), shadow, gap, offset)

    def _close(self) -> None:
        """Close the bus, first writing under the bus lock the hold a waiting Stop still owes: the bus never closes
        between a Stop and its hold."""
        bus, self._bus = self._bus, None
        if bus is None:
            self._forget_the_bus()
            return
        with bus.lock:
            if self._engaged:
                try:
                    if self._hold_for_the_stops(bus):
                        logger.warning("%s: stopped; its hold was written as the bus closed, so it holds where it "
                                       "is while it has power", self._model())
                except BusError as exc:
                    logger.error("%s: the stop's hold could not be written (%s); each servo holds its last goal",
                                 self._model(), exc)
            bus.close()
            self._forget_the_bus()

    def _forget_the_bus(self) -> None:
        with self._stops.lock:
            # A Stop from here on finds no bus, so nothing is owed to it on the next one.
            self._stops.holds_written = self._stops.stops_owing_hold
        self._engaged = False
        self._prepared = False
        self._kept_start = None

    def is_connected(self) -> bool:
        return self._bus is not None and self._bus.opened

    def _ready(self) -> DynamixelBus:
        bus = self._bus
        if bus is None or not bus.opened:
            raise RuntimeError(f"{self._model()} is not connected; call connect() first")
        return bus


    def emergency_stop(self) -> None:
        """Hold where it is: each primary's goal written where it reads, torque left on, the driver latched. Safe at
        any time and from any thread. On an arm found with torque off, before its first move, it writes nothing."""
        self._stops.stop(hold=True)
        bus = self._bus
        if bus is None or not bus.opened or not self._engaged:
            return
        try:
            with bus.lock:
                if not self._engaged:       # torque went off at the sleep pose while this waited, or the bus closed
                    return
                self._hold_for_the_stops(bus)
        except BusError as exc:
            logger.error("%s: the stop's hold could not be written (%s); each servo holds its last goal",
                         self._model(), exc)
        logger.warning("%s: stopped; it holds where it is while it has power", self._model())

    def _hold_for_the_stops(self, bus: DynamixelBus) -> bool:
        """Under the bus lock, write the hold the Stops are owed: each primary's and the gripper's goal where it
        reads, or its kept goal on an arm taken over holding that has not moved (``GOAL_KEPT_TICKS``). True when it
        wrote one. Raises BusError."""
        with self._stops.lock:
            asked = self._stops.stops_owing_hold
            owed = asked != self._stops.holds_written
        if not owed or not bus.opened:
            return False
        ids = [*self.TABLE.joint_ids, *([self.TABLE.gripper_id] if self.TABLE.gripper_id else [])]
        present = bus.sync_read(reg.PRESENT_POSITION, ids)
        goals = present
        if self._engaged and not self._prepared:
            goals = _kept_goals(present, bus.sync_read(reg.GOAL_POSITION, ids))
        bus.sync_write(reg.GOAL_POSITION, goals)
        with self._stops.lock:
            self._stops.holds_written = max(self._stops.holds_written, asked)
        return True

    def _stop_and_latch(self) -> None:
        self.emergency_stop()

    def _stop_count(self, what: str, *, past_latch: bool = False) -> int | None:
        with self._stops.lock:
            latched, count = self._stops.latched, self._stops.count
        if latched and not past_latch:
            logger.warning("%s: %s not sent: the arm was stopped", self._model(), what)
            return None
        return count

    def _stopped(self, stops: int) -> bool:
        with self._stops.lock:
            return self._stops.count != stops

    def _fault(self, words: str) -> None:
        self._fault_words = words
        self._stops.stop()
        logger.error("%s: %s", self._model(), words)

    def _watch(self, bus: DynamixelBus) -> bool:
        """Read every servo's Hardware Error Status; a fault or a silent servo latches and returns False. A servo that
        overloads or overheats turns its own torque off, so the arm can drop; the driver never reboots a servo."""
        try:
            errors = bus.sync_read(reg.HARDWARE_ERROR_STATUS, self.TABLE.ids)
        except BusError as exc:
            self._fault(f"{exc}: {FAULT_WORDS}")
            return False
        for servo_id, status in errors.items():
            if status:
                self._fault(f"servo {servo_id} ({self.TABLE.joint_of(servo_id)}) reports "
                            f"{reg.hardware_error_words(status)}: {FAULT_WORDS}")
                return False
        return True


    def _profile(self, share: float = 1.0) -> dict[int, int]:
        """Each servo's Profile Velocity: ``share`` of its joint's top speed (a gripper takes the fastest joint's),
        at least 1, since 0 means no limit."""
        speeds = joint_speeds(self.TABLE)
        top = max(speeds)
        out = {}
        for servo in self.TABLE.servos:
            joint = self._joint_index(servo.id)
            speed = speeds[joint] if joint is not None else top
            out[servo.id] = max(1, math.ceil(share * speed / reg.VELOCITY_UNIT_RAD_S))
        return out

    def _rest_profile(self) -> dict[int, int]:
        rest = self._profile(REST_FENCE_TIMES * REST_SPEED)
        return {servo_id: min(REST_PROFILE_VELOCITY, value) for servo_id, value in rest.items()}

    def _joint_index(self, servo_id: int) -> int | None:
        servo = self.TABLE.servo(servo_id)
        primary = servo.shadow_of if servo.shadow_of is not None else servo_id
        return self.TABLE.joint_ids.index(primary) if primary in self.TABLE.joint_ids else None

    def _engage(self, stops: int) -> bool:
        """Under one hold of the bus lock: goals where the servos read, profiles, the gripper's fence, then torque on
        on the primaries. A servo sends no reply to a sync write, so on an arm found with torque off every goal is
        read back first: torque on with a goal not taken would drive to an older one."""
        if self._engaged and self._prepared:
            return True
        bus = self._ready()
        table = self.TABLE
        try:
            with bus.lock:
                if self._stopped(stops):
                    return False
                present = bus.sync_read(reg.PRESENT_POSITION, table.ids)
                goals = present
                if self._engaged:
                    goals = _kept_goals(present, bus.sync_read(reg.GOAL_POSITION, table.ids))
                    self._kept_start = [ticks_to_rad(goals[i]) for i in table.joint_ids]
                else:
                    goals, words = self._goals_inside_limits(present)
                    if words is not None:
                        self._fault(words)
                        return False
                bus.sync_write(reg.GOAL_POSITION, goals)
                if not self._engaged:
                    words = self._goal_not_taken(goals, bus.sync_read(reg.GOAL_POSITION, table.ids))
                    if words is not None:
                        self._fault(words)
                        return False
                bus.sync_write(reg.PROFILE_VELOCITY, self._profile())
                bus.sync_write(reg.PROFILE_ACCELERATION, {i: PROFILE_ACCELERATION for i in table.ids})
                grip = table.gripper
                if grip is not None and table.gripper_id is not None:
                    if grip.pwm is not None:
                        bus.write_ram(table.gripper_id, reg.GOAL_PWM, grip.pwm)
                    if grip.current is not None:
                        bus.write_ram(table.gripper_id, reg.GOAL_CURRENT, grip.current)
                if not self._engaged:
                    self.lower_engaged = True
                    bus.torque_on(table.primaries)
                    on = bus.sync_read(reg.TORQUE_ENABLE, table.ids)
                    off = [i for i, v in on.items() if not v]
                    if off:
                        self._engaged = any(on.values())
                        self._fault(f"servo {off[0]} ({table.joint_of(off[0])}) did not turn its torque on: "
                                    f"{FAULT_WORDS}")
                        return False
                self._engaged = True
                self._prepared = True
        except BusError as exc:
            self._fault(f"{exc}: {FAULT_WORDS}")
            return False
        return True

    def _goals_inside_limits(self, present: Mapping[int, int]) -> tuple[dict[int, int], str | None]:
        """Each servo's goal where it reads, or at its Position Limit when it lies at most ``PAST_LIMIT_RAD`` past it:
        in position mode a Goal Position must be inside the limits. The words of a servo further past, or None."""
        goals = dict(present)
        most = PAST_LIMIT_RAD * reg.TICKS_PER_TURN / (2 * math.pi)
        for servo in self.TABLE.servos:
            setup = self._setup.get(servo.id, {})
            lo, hi = setup.get(reg.MIN_POSITION_LIMIT.name), setup.get(reg.MAX_POSITION_LIMIT.name)
            if setup.get(reg.OPERATING_MODE.name) != reg.POSITION_MODE or lo is None or hi is None:
                continue
            at = present[servo.id]
            inside = min(max(at, int(lo)), int(hi))
            if abs(at - inside) > most:
                degrees = math.degrees(abs(ticks_to_rad(at) - ticks_to_rad(inside)))
                return goals, PAST_LIMIT_WORDS.format(servo=servo.id, name=servo.name, degrees=degrees)
            if inside != at:
                goals[servo.id] = inside
                logger.info("%s: servo %d (%s) lies %d ticks past its limit; torque on moves it to the limit first",
                            self._model(), servo.id, servo.name, abs(at - inside))
        return goals, None

    def _goal_not_taken(self, goals: Mapping[int, int], taken: Mapping[int, int]) -> str | None:
        """The words for the first servo whose Goal Position does not read back as written, or None. A shadow takes
        its primary's writes, so its primary's goal counts as taken."""
        for servo in self.TABLE.servos:
            wanted = {goals[servo.id], *([goals[servo.shadow_of]] if servo.shadow_of in goals else [])}
            if taken[servo.id] not in wanted:
                return GOAL_NOT_TAKEN_WORDS.format(servo=servo.id, name=servo.name, found=taken[servo.id],
                                                   wanted=goals[servo.id])
        return None

    def joint_seconds(self, start: Sequence[float], end: Sequence[float], speed: float) -> float:
        """How long a straight joint-space move takes with each joint at most ``speed`` (0..1) of its top speed."""
        share = min(speed, 1.0)
        return max(abs(b - a) / (v * share) for a, b, v in zip(start, end, joint_speeds(self.TABLE), strict=True))

    def _check(self, target: Sequence[float]) -> None:
        for i, (value, (lo, hi)) in enumerate(zip(target, joint_limits(self.TABLE), strict=True)):
            if not lo <= value <= hi:
                raise ValueError(f"{self.TABLE.joints[i]} at {value:.4f} rad is outside {lo:.4f}..{hi:.4f}")

    def _joints_now(self, bus: DynamixelBus) -> list[float]:
        present = bus.sync_read(reg.PRESENT_POSITION, self.TABLE.joint_ids)
        return [ticks_to_rad(present[i]) for i in self.TABLE.joint_ids]

    def _move(self, path: Sequence[Sequence[float]], seconds: Sequence[float], *, past_latch: bool = False,
              stops: int | None = None, reached: float = REACHED_RAD, profile: Mapping[int, int] | None = None) -> bool:
        """Stream one goal per joint per step through each target of ``path``, each segment taking its ``seconds``.
        True once every joint reads within ``reached`` of the last; False on a stop, a fault or the time limit, after
        which each joint holds where it reads. ``profile`` is written first as a fence behind the goals."""
        for target in path:
            self._check(target)
        if stops is None:
            stops = self._stop_count("the move", past_latch=past_latch)
            if stops is None:
                return False
        with self._stops.lock:
            asked = self._stops.stops_owing_hold
        streamed = False
        if not self._move_lock.acquire(blocking=False):
            raise RuntimeError(f"{self._model()} is already moving: one move at a time")
        try:
            bus = self._ready()
            if sum(seconds) > MAX_MOVE_S:
                raise ValueError(f"this move would take about {sum(seconds):.0f} s, more than {MAX_MOVE_S:.0f} s: "
                                 f"raise speed or move a shorter way")
            if not self._engage(stops):
                return False
            if profile is not None:
                with bus.lock:
                    if self._stopped(stops):
                        return False
                    bus.sync_write(reg.PROFILE_VELOCITY, dict(profile))
                    bus.sync_write(reg.PROFILE_ACCELERATION, {i: PROFILE_ACCELERATION for i in self.TABLE.ids})
            self._moving = True
            start, self._kept_start = self._kept_start or self._joints_now(bus), None
            for target, segment in zip(path, seconds, strict=True):
                steps = max(1, math.ceil(segment / self._step_s))
                began = time.monotonic()
                for k in range(1, steps + 1):
                    share = k / steps
                    goal = [a + (b - a) * share for a, b in zip(start, target, strict=True)]
                    with bus.lock:
                        if self._stopped(stops):
                            return False
                        streamed = True
                        bus.sync_write(reg.GOAL_POSITION,
                                       {i: rad_to_ticks(g) for i, g in zip(self.TABLE.joint_ids, goal, strict=True)})
                    if not self._watch(bus):
                        return self._hold_after_a_fault(bus, asked)
                    delay = began + k * segment / steps - time.monotonic()
                    if delay > 0:
                        time.sleep(delay)
                start = list(target)
            end = path[-1]
            deadline = time.monotonic() + 1.5 * sum(seconds) + 2.0
            while True:
                if self._stopped(stops):
                    return False
                if not self._watch(bus):
                    return self._hold_after_a_fault(bus, asked)
                now = self._joints_now(bus)
                if max(abs(a - b) for a, b in zip(now, end, strict=True)) <= reached:
                    return True
                if time.monotonic() > deadline:
                    self._hold_here(bus)
                    logger.error("%s: the move did not get within %.2f rad of its target in time; it holds where it "
                                 "is", self._model(), reached)
                    return False
                time.sleep(self._step_s)
        except BusError as exc:
            self._fault(f"{exc}: {FAULT_WORDS}")
            return self._hold_after_a_fault(bus, asked) if streamed else False
        finally:
            self._moving = False
            self._move_lock.release()

    def _hold_here(self, bus: DynamixelBus) -> None:
        """Each joint's goal where it reads, so a blocked arm stops pushing and holds there."""
        with bus.lock:
            present = bus.sync_read(reg.PRESENT_POSITION, self.TABLE.joint_ids)
            bus.sync_write(reg.GOAL_POSITION, present)

    def _hold_after_a_fault(self, bus: DynamixelBus, asked: int) -> bool:
        """After a fault mid-move, write each answering joint's goal where it reads, one servo at a time, so a blocked
        joint stops pushing; a silent one keeps its last goal. Nothing when a Stop's own hold covers it. Never raises;
        returns False."""
        with self._stops.lock:
            if self._stops.stops_owing_hold != asked:
                return False
        held: dict[int, int] = {}
        silent: list[int] = []
        try:
            with bus.lock:
                if not bus.opened:
                    return False
                for servo_id in self.TABLE.joint_ids:
                    try:
                        # One servo per packet, read as a sync read is: a servo that reports an error still answers.
                        held[servo_id] = bus.sync_read(reg.PRESENT_POSITION, [servo_id])[servo_id]
                    except BusError:
                        silent.append(servo_id)
                if held:
                    bus.sync_write(reg.GOAL_POSITION, held)
        except BusError as exc:
            logger.error("%s: after the fault, the hold could not be written (%s); each servo holds its last goal",
                         self._model(), exc)
            return False
        if silent:
            names = ", ".join(f"servo {i} ({self.TABLE.joint_of(i)})" for i in silent)
            logger.error("%s: after the fault, no hold could be written for %s, which did not answer: its last goal "
                         "stands. The other joints hold where they are", self._model(), names)
        else:
            logger.warning("%s: after the fault, each joint holds where it is", self._model())
        return False

    def _joint_move(self, target: Sequence[float], speed: float, *, past_latch: bool = False,
                    stops: int | None = None) -> bool:
        speed = _speed(speed)
        self._check(target)
        if stops is None:
            stops = self._stop_count("the move", past_latch=past_latch)
            if stops is None:
                return False
        bus = self._ready()
        try:
            start = self._joints_now(bus)
        except BusError as exc:
            self._fault(f"{exc}: {FAULT_WORDS}")
            return False
        return self._move([list(target)], [self.joint_seconds(start, target, speed)], stops=stops)

    def move_joints(self, joints: list[float], speed: float = 0.5) -> bool:
        return self._joint_move(_numbers(joints, len(self.TABLE.joints), "joints"), speed)

    def move_to_home(self) -> bool:
        """``move_joints`` to the maker's home pose (every joint 0) at ``REST_SPEED``; torque stays on."""
        return self._joint_move(self.TABLE.home, REST_SPEED)

    def move_to_pose(self, position: tuple[float, float, float],
                     orientation: tuple[float, float, float, float] | None = None, speed: float = 0.1) -> bool:
        """Move the tip in a straight line to ``position`` (metres, the arm's base frame) and ``orientation``
        (qx, qy, qz, qw; None for position only). ``speed``: the tip's speed in m/s, capped at
        ``TIP_SPEED_CAP_M_S``. Every waypoint is solved on the URDF and checked first."""
        xyz = _numbers(position, 3, "position")
        quat = None if orientation is None else _numbers(orientation, 4, "orientation")
        tip = min(_speed(speed), TIP_SPEED_CAP_M_S)
        stops = self._stop_count("move_to_pose")
        if stops is None:
            return False
        reach = max_reach(self.TABLE)
        if math.dist((0.0, 0.0, 0.0), xyz) > reach:
            raise ValueError(f"{xyz} is past the arm's reach of {reach} m")
        from monorobot.hal.kinematics import pose_from_xyz_quat

        chain = kinematics(self.TABLE)
        bus = self._ready()
        start = self._joints_now(bus)
        limits = joint_limits(self.TABLE)
        seed = [min(max(v, lo + 1e-6), hi - 1e-6) for v, (lo, hi) in zip(start, limits, strict=True)]
        begin = chain.fk(start)
        target = pose_from_xyz_quat(xyz, quat)
        if quat is None:
            target[:3, :3] = begin[:3, :3]
        distance = math.dist(begin[:3, 3], xyz)
        count = max(1, math.ceil(distance / WAYPOINT_M))
        poses = chain.plan_cartesian_path(begin, target, count + 1)[1:]
        path, seconds, previous = [], [], list(start)
        for pose in poses:
            joints, _, error = chain.ik_converge(pose, seed, orientation_weight=0.01 if quat is not None else 0.0)
            if error > POSE_TOLERANCE_M:
                raise ValueError(f"the arm cannot reach {list(xyz)} along a straight line within its joint limits "
                                 f"(off by {error:.3f} m)")
            joints = [float(v) for v in joints]
            self._check(joints)
            seconds.append(max(distance / count / tip, self.joint_seconds(previous, joints, 1.0)))
            path.append(joints)
            previous, seed = joints, joints
        return self._move(path, seconds, stops=stops)


    def _gripper_angle(self) -> float:
        bus = self._ready()
        if self.TABLE.gripper_id is None:
            raise RuntimeError(f"{self._model()} has no gripper")
        return ticks_to_rad(bus.read(self.TABLE.gripper_id, reg.PRESENT_POSITION))

    def _width_share(self, angle: float) -> float:
        grip = self.TABLE.gripper
        assert grip is not None
        if grip.horn_radius is not None and grip.arm_length is not None and grip.finger_m is not None:
            finger = angle_to_finger(angle, grip.horn_radius, grip.arm_length)
            lo, hi = grip.finger_m
            return max(0.0, min(1.0, (finger - lo) / (hi - lo)))
        return max(0.0, min(1.0, (angle - grip.closed_rad) / (grip.open_rad - grip.closed_rad)))

    def _open_angle(self, width: float | None) -> float:
        grip = self.TABLE.gripper
        assert grip is not None
        if width is None:
            return grip.open_rad
        value = _numbers([width], 1, "width")[0]
        if grip.finger_m is None or grip.horn_radius is None or grip.arm_length is None:
            raise ValueError("this gripper opens fully only: call gripper_open() with no width")
        lo, hi = 2 * grip.finger_m[0], 2 * grip.finger_m[1]
        if not lo <= value <= hi:
            raise ValueError(f"width {value} m is outside the fingers' span, {lo:.3f} to {hi:.3f} m")
        return finger_to_angle(value / 2, grip.horn_radius, grip.arm_length)

    def _grip(self, goal: float) -> bool:
        stops = self._stop_count("the gripper")
        if stops is None:
            return False
        if not self._move_lock.acquire(blocking=False):
            raise RuntimeError(f"{self._model()} is already moving: one move at a time")
        gripper = self.TABLE.gripper_id
        assert gripper is not None
        try:
            bus = self._ready()
            if not self._engage(stops):
                return False
            with bus.lock:
                if self._stopped(stops):
                    return False
                bus.sync_write(reg.GOAL_POSITION, {gripper: rad_to_ticks(goal)})
            sent_at = still_since = time.monotonic()
            last: float | None = None
            while time.monotonic() < sent_at + GRIPPER_WAIT_S:
                if self._stopped(stops) or not self._watch(bus):
                    return False
                now = self._gripper_angle()
                if abs(now - goal) <= GRIPPER_TOLERANCE_RAD:
                    return True
                if last is None or abs(now - last) > GRIPPER_TOLERANCE_RAD / 4:
                    last, still_since = now, time.monotonic()
                elif time.monotonic() - still_since >= GRIPPER_SETTLE_S:
                    return True                 # held by what it closed on
                time.sleep(self._step_s)
            logger.error("%s: the gripper did not settle within %.0f s", self._model(), GRIPPER_WAIT_S)
            return False
        except BusError as exc:
            self._fault(f"{exc}: {FAULT_WORDS}")
            return False
        finally:
            self._move_lock.release()

    def gripper_open(self, width: float | None = None) -> bool:
        """Open to ``width`` metres between the fingers (inside the URDF's span); None opens fully."""
        return self._grip(self._open_angle(width))

    def gripper_close(self, force: float = 10.0) -> bool:
        """Close the gripper with its fixed force fence, whatever ``force``. Blocks until shut or holding. Squeezing
        hard can trip the servo's overload, and the gripper lets go."""
        _force(force)
        grip = self.TABLE.gripper
        assert grip is not None
        return self._grip(grip.closed_rad)

    def gripper_get_width(self) -> float:
        return self._width_share(self._gripper_angle())


    def _holds(self, words: str, detail: str | None = None) -> bool:
        """It holds where it is: set ``lower_words``, log the detail, return False."""
        self.lower_words = words
        logger.error("%s: %s%s", self._model(), words, f" ({detail})" if detail else "")
        return False

    def _stopped_words(self) -> str:
        return LIMP_STOPPED_WORDS if self.lower_engaged is False else STOPPED_WORDS

    def _start(self, bus: DynamixelBus) -> list[float]:
        """Where the way down starts: each joint where it reads, or its kept goal on an arm taken over holding that
        has not moved yet."""
        table = self.TABLE
        with bus.lock:
            present = bus.sync_read(reg.PRESENT_POSITION, table.joint_ids)
            if self._engaged and not self._prepared:
                present = _kept_goals(present, bus.sync_read(reg.GOAL_POSITION, table.joint_ids))
        return [ticks_to_rad(present[i]) for i in table.joint_ids]

    def rest_path(self, start: Sequence[float]) -> list[list[float]]:
        """The joint goals of the way down from ``start``: the sleep pose, or the staged pose then the sleep pose.
        Raises ``RestPathBlocked`` when neither passes the check (``hal.rest_path``). Reads nothing."""
        table = self.TABLE
        if table.sleep is None:
            raise RestPathBlocked(WORDS_UNCHECKED, "it has no rest pose")
        try:
            kin = kinematics(table)
        except Exception as exc:  # noqa: BLE001 - with no kinematics nothing is checked, so nothing moves
            raise RestPathBlocked(WORDS_UNCHECKED, str(exc)) from None
        # The start and the sleep pose may sit on the sources' own ends, where an arm settles after a release.
        path = plan_rest_path(kin, list(start), list(table.sleep), staged=table.staged, frames=table.rest_frames,
                              limits=joint_limits(table), goal_limits=source_limits(table),
                              clearance_m=self.LOWER_CLEARANCE_M)
        return [[float(v) for v in target] for target in path]

    def _blocked_words(self, blocked: RestPathBlocked) -> str:
        pose = self.TABLE.rest_name
        if self.lower_engaged is False:
            return LIMP_WORDS.get(blocked.words, LIMP_WORDS[WORDS_UNCHECKED]).format(pose=pose)
        if blocked.words == WORDS_SURFACE:
            return SURFACE_WORDS.format(pose=pose)
        if blocked.words == WORDS_LIMITS:
            return LIMITS_WORDS.format(pose=pose)
        if blocked.words == WORDS_START_OUTSIDE:
            return OUTSIDE_WORDS
        if blocked.words == WORDS_START_UNREAD:
            return UNREAD_WORDS
        return UNCHECKED_WORDS.format(pose=pose)

    def _fold(self, stops: int, start: Sequence[float]) -> bool:
        """The checked way down from ``start`` to the sleep pose, then the release. True once every servo reads
        torque off; else it holds and ``lower_words`` says why."""
        table = self.TABLE
        try:
            path = self.rest_path(start)
        except RestPathBlocked as blocked:
            return self._holds(self._blocked_words(blocked), blocked.detail)
        seconds, previous = [], list(start)
        for target in path:
            seconds.append(self.joint_seconds(previous, target, REST_SPEED))
            previous = target
        self._fault_words = None
        try:
            there = self._move(path, seconds, stops=stops, reached=REST_REACHED_RAD, profile=self._rest_profile())
        except ValueError as exc:
            words = LIMP_NOT_THERE_WORDS if self.lower_engaged is False else NOT_THERE_WORDS
            return self._holds(words.format(pose=table.rest_name), str(exc))
        if not there:
            if self._fault_words is not None:
                # A refusal before torque on: the motors never came on, so the arm did not drop.
                if self.lower_engaged is False:
                    return self._holds(LIMP_UNREADIED_WORDS, self._fault_words)
                return self._holds(_sentence(FAULT_WORDS))
            if self._stopped(stops):
                return self._holds(self._stopped_words())
            return self._holds(NOT_THERE_WORDS.format(pose=table.rest_name))
        return self._release_at_rest(stops)

    def _release_at_rest(self, stops: int) -> bool:
        """Under the bus lock, with no Stop since ``stops`` and every joint at the sleep pose: torque off distal first
        (the gripper, then the primaries from the wrist down; a shadow takes its primary's writes through its Secondary
        ID), read back on every servo by its own ID. True only when every one reads 0. The one place this driver turns
        torque off."""
        table = self.TABLE
        assert table.sleep is not None, "only after a fold to the sleep pose"
        bus = self._ready()
        order = [*([table.gripper_id] if table.gripper_id is not None else []), *reversed(table.joint_ids)]
        try:
            with bus.lock:
                # A Stop after the move ended and before this lock keeps it holding, torque on.
                if self._stopped(stops) or self._stops.latched:
                    return self._holds(STOPPED_WORDS, f"stopped at its {table.rest_name}")
                now = self._joints_now(bus)
                off = [(name, abs(a - b)) for name, a, b in zip(table.joints, now, table.sleep, strict=True)
                       if not abs(a - b) <= REST_REACHED_RAD]
                if off:
                    return self._holds(NOT_THERE_WORDS.format(pose=table.rest_name),
                                       f"{off[0][0]} is {off[0][1]:.3f} rad from it")
                self.arrived_at = list(now)
                try:
                    bus._torque_off(order)
                except BusError as exc:
                    logger.error("%s: torque off at its %s failed (%s)", self._model(), table.rest_name, exc)
                still: list[int] = []
                for servo_id in table.ids:
                    try:
                        if bus.read(servo_id, reg.TORQUE_ENABLE) != 0:
                            still.append(servo_id)
                    except BusError:
                        still.append(servo_id)
                self._engaged = bool(still)
        except BusError as exc:
            self._fault(f"{exc}: {FAULT_WORDS}")
            return self._holds(_sentence(FAULT_WORDS))
        if still:
            self.partly_released = True
            return self._holds(PARTLY_WORDS, f"servo {still[0]} still reads torque on or did not answer")
        return True

    def fold_and_release(self) -> bool:
        """The end of an app: the checked way down to the sleep pose, then torque off (True). Blocked, not there, or
        stopped, it holds with torque on (False) and ``lower_words`` says why."""
        stops = self._stop_count("the move to the sleep pose")
        if stops is None:
            return False
        self.lower_words, self.partly_released, self.arrived_at = None, False, None
        if self.TABLE.sleep is None:
            return self._holds(NO_REST_WORDS)
        try:
            start = self._start(self._ready())
        except BusError as exc:
            self._fault(f"{exc}: {FAULT_WORDS}")
            return self._holds(_sentence(FAULT_WORDS))
        return self._fold(stops, start)

    def lower_to_rest(self) -> bool:
        """The window's Lower (see ``HoldsAtStop``): the checked way down to the sleep pose, then torque off. True
        when every servo reads torque off; False when it holds (``lower_words`` says why) or some servos may still
        hold (``partly_released``). An arm found with torque off at its sleep pose or past a register limit is left as
        it is (True). It always ends with the bus closed."""
        self.lower_words, self.partly_released, self.arrived_at = None, False, None
        self.lower_engaged = self._engaged
        try:
            lowered = self._lower()
        finally:
            self._close()
        self.exit_effect = "rest" if lowered else "hold"
        return lowered

    def _lower(self) -> bool:
        table = self.TABLE
        if table.sleep is None:
            return self._holds(NO_REST_WORDS)
        stops = self._stop_count("the Lower")
        if stops is None:
            return self._holds(self._stopped_words())
        bus = self._ready()
        try:
            with bus.lock:
                torque = bus.sync_read(reg.TORQUE_ENABLE, table.ids)
                start = self._start(bus)
        except BusError as exc:
            self.motors_unreachable = True
            return self._holds(UNANSWERED_WORDS, str(exc))
        on = [i for i, value in torque.items() if value]
        if (len(on) == len(torque)) != self._engaged or 0 < len(on) < len(torque):
            return self._holds(CHANGED_WORDS, f"torque on {on}")
        if not self._engaged:
            # Past a register limit, torque on would drive the joint back inside it (Goal Position is held to the
            # register limits), so such an arm is left as it is.
            bounds = register_limits(table)
            past = [name for name, value, (lo, hi) in zip(table.joints, start, bounds, strict=True)
                    if not lo <= value <= hi]
            resting = all(abs(a - b) <= REST_REACHED_RAD for a, b in zip(start, table.sleep, strict=True))
            if past or resting:
                self.lower_words = RESTING_WORDS
                logger.info("%s: %s%s", self._model(), RESTING_WORDS,
                            f" ({past[0]} lies past its limit, so it is left as it is)" if past else "")
                return True
        return self._fold(stops, start)

    def _do_disconnect(self) -> None:
        """With no Stop, fold to the sleep pose and turn torque off; after a Stop or a fault, or with no sleep pose,
        hold. Torque never on: just close."""
        bus = self._bus
        if bus is None:
            return
        if not self._engaged:
            self._close()
            self.exit_effect = None
            return
        if self._stops.latched:
            logger.warning("%s: holds where it stopped while it has power", self._model())
            self.exit_effect = self._hold_effect(bus)
            self._close()
            return
        if self.TABLE.sleep is None:
            logger.info("%s: the app ended: it holds where it is with torque on, since it has no rest pose; support "
                        "it, then switch it off", self._model())
            self.exit_effect = self._hold_effect(bus)
            self._close()
            return
        logger.info("%s: the app ended: moving by itself to its sleep pose, then turning torque off", self._model())
        folded = self.fold_and_release()
        self.exit_effect = "rest" if folded else self._hold_effect(bus)
        self._close()

    def _hold_effect(self, bus: DynamixelBus) -> str:
        """``"hold"``, or ``"unreachable"`` when no servo answers a ping."""
        for servo_id in self.TABLE.ids:
            try:
                bus.ping(servo_id)
                return "hold"
            except BusError:
                continue
        logger.error("%s: no servo answers, so whether it holds is not known", self._model())
        return "unreachable"


    def get_joint_positions(self) -> list[float]:
        return self._joints_now(self._ready())

    def get_joint_limits(self) -> list[list[float]]:
        return [[lo, hi] for lo, hi in joint_limits(self.TABLE)]

    def get_end_effector_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """The tip's position (metres) and quaternion (qx, qy, qz, qw) in the base frame, from the URDF."""
        from monorobot.hal.kinematics import xyz_quat_from_pose

        return xyz_quat_from_pose(kinematics(self.TABLE).fk(self.get_joint_positions()))

    def get_telemetry(self) -> TelemetryFrame:
        """The joints, the tip's pose and the gripper, read now; it first waits as needed to keep telemetry within
        ``TELEMETRY_BUS_SHARE`` of the bus's time."""
        if self._frame_began is not None:
            wait = self._frame_began + self._frame_s / TELEMETRY_BUS_SHARE - time.monotonic()
            if wait > 0:
                time.sleep(wait)
        began = time.monotonic()
        try:
            joints = self.get_joint_positions()
            gripper = None
            if self.TABLE.gripper_id is not None:
                gripper = 1.0 - self.gripper_get_width()
        finally:
            self._frame_began, self._frame_s = began, time.monotonic() - began
        try:
            from monorobot.hal.kinematics import xyz_quat_from_pose

            position, quat = xyz_quat_from_pose(kinematics(self.TABLE).fk(joints))
            pose = [*map(float, position), *map(float, quat)]
        except Exception:  # noqa: BLE001 - a frame with no pose is better than none
            pose = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        return TelemetryFrame(ts=time.time(), robot=self.TABLE.slug, joints=joints, pose=pose, gripper=gripper,
                              is_moving=self._moving)

    def get_servo_setup(self) -> list[dict[str, Any]]:
        """Each servo's setup registers as read at connect (after any write), with its ID and joint."""
        return [{"id": s.id, "servo": s.name, "model": reg.MODEL_NAMES.get(s.model, s.model),
                 **self._setup.get(s.id, {})} for s in self.TABLE.servos]

    def get_servo_states(self) -> list[dict[str, Any]]:
        """Each servo's temperature (degrees C), input voltage (V) and hardware error, read now."""
        bus = self._ready()
        temperature = bus.sync_read(reg.PRESENT_TEMPERATURE, self.TABLE.ids)
        voltage = bus.sync_read(reg.PRESENT_INPUT_VOLTAGE, self.TABLE.ids)
        errors = bus.sync_read(reg.HARDWARE_ERROR_STATUS, self.TABLE.ids)
        return [{"id": i, "servo": self.TABLE.joint_of(i), "temperature_c": temperature[i],
                 "voltage_v": voltage[i] / 10, "error": reg.hardware_error_words(errors[i])} for i in self.TABLE.ids]

    def get_step_rate(self) -> float:
        """The rate moves step at, in Hz, as connect chose it from one read of every servo."""
        return 1.0 / self._step_s

    def get_telemetry_rate(self) -> float:
        """The fastest telemetry can come, in Hz, from the last frame's bus time (at connect, two reads' worth)."""
        if self._frame_s <= 0:
            return self.TELEMETRY_HZ
        return min(self.TELEMETRY_HZ, TELEMETRY_BUS_SHARE / self._frame_s)


class _XSLeaderBase(LeaderArm):
    """An X-series arm as a leader: moved by hand and read. It never writes a register."""

    TABLE: ClassVar[ArmTable]
    ROBOT: ClassVar[str]
    SUPPORTED_TORQUE_MODES: set[TorqueMode] = {TorqueMode.OFF}
    TELEMETRY_HZ = 30.0
    DISCONNECT_TIMEOUT_S = 3.0
    EXTRA = "interbotix_xsarm"

    def __init__(self, port: str, baudrate: int = 1_000_000) -> None:
        """The settings of the follower: ``port`` (never guessed) and ``baudrate``."""
        super().__init__()
        self.port = required_port(port, f"{self.TABLE.model} leader")
        self.baudrate = _baudrate(baudrate)
        self._bus: DynamixelBus | None = None

    def _model(self) -> str:
        return f"{self.TABLE.model} leader"

    def _do_connect(self) -> bool:
        if self.is_connected():
            return True
        self._do_disconnect()
        try:
            import dynamixel_sdk
        except ImportError:
            logger.error("%s needs dynamixel-sdk: install the %s extra", self._model(), self.EXTRA)
            return False
        bus = DynamixelBus(dynamixel_sdk, self.port, self.baudrate, self._model())
        try:
            bus.open()
            # A leader moves nothing, so the ID one past the table is not checked.
            check_models(bus, self.TABLE, self.port, one_past=False)
            torque = bus.sync_read(reg.TORQUE_ENABLE, self.TABLE.ids)
            on = [i for i, v in torque.items() if v]
            if on:
                raise RuntimeError(f"servo {on[0]} of this leader has torque on: {LEADER_ON_WORDS}")
            drive = bus.sync_read(reg.DRIVE_MODE, self.TABLE.ids)
            for servo in self.TABLE.servos:
                if reg.bit(drive[servo.id], reg.DRIVE_REVERSE_BIT) != servo.reverse:
                    raise RuntimeError(f"servo {servo.id} is {'not ' if servo.reverse else ''}reversed, so its "
                                       f"readings would be mirrored: {SETUP_WORDS}")
        except (BusError, RuntimeError) as exc:
            logger.error("%s: %s", self._model(), exc)
            bus.close()
            return False
        self._bus = bus
        return True

    def _do_disconnect(self) -> None:
        bus, self._bus = self._bus, None
        if bus is not None:
            bus.close()

    def is_connected(self) -> bool:
        return self._bus is not None and self._bus.opened

    def _ready(self) -> DynamixelBus:
        if self._bus is None or not self._bus.opened:
            raise RuntimeError(f"{self._model()} is not connected; call connect() first")
        return self._bus

    def emergency_stop(self) -> None:
        """A leader moves nothing, so there is nothing to stop. Safe at any time."""

    @property
    def torque_mode(self) -> TorqueMode:
        return TorqueMode.OFF

    def set_torque_mode(self, mode: TorqueMode) -> bool:
        """Only ``TorqueMode.OFF``: this leader never turns torque on."""
        if TorqueMode(mode) not in self.SUPPORTED_TORQUE_MODES:
            raise UnsupportedTorqueModeError(f"{self._model()} supports only torque mode 'off'")
        return True

    def get_joint_positions(self) -> list[float]:
        bus = self._ready()
        present = bus.sync_read(reg.PRESENT_POSITION, self.TABLE.joint_ids)
        return [ticks_to_rad(present[i]) for i in self.TABLE.joint_ids]

    def get_gripper_position(self) -> float:
        """The gripper (or handle) servo's angle in radians; read only."""
        if self.TABLE.gripper_id is None:
            raise RuntimeError(f"{self._model()} has no gripper")
        return ticks_to_rad(self._ready().read(self.TABLE.gripper_id, reg.PRESENT_POSITION))

    def get_end_effector_pose(self) -> tuple[np.ndarray, np.ndarray]:
        from monorobot.hal.kinematics import xyz_quat_from_pose

        return xyz_quat_from_pose(kinematics(self.TABLE).fk(self.get_joint_positions()))

    def gripper_get_width(self) -> float:
        grip = self.TABLE.gripper
        if grip is None:
            return 0.0
        angle = self.get_gripper_position()
        if grip.horn_radius is not None and grip.arm_length is not None and grip.finger_m is not None:
            lo, hi = grip.finger_m
            return max(0.0, min(1.0, (angle_to_finger(angle, grip.horn_radius, grip.arm_length) - lo) / (hi - lo)))
        return max(0.0, min(1.0, (angle - grip.closed_rad) / (grip.open_rad - grip.closed_rad)))

    def get_telemetry(self) -> TelemetryFrame:
        return TelemetryFrame(ts=time.time(), robot=self.ROBOT, joints=self.get_joint_positions(),
                              pose=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], gripper=1.0 - self.gripper_get_width(),
                              is_moving=False)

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


class WX250sAdapter(_XSArmBase):
    """WidowX 250 S. Preview: not yet run on a real robot."""

    TABLE: ClassVar[ArmTable] = WX250S
    CAPABILITIES: ClassVar[dict[str, Any]] = capabilities(WX250S)


class VX300sAdapter(_XSArmBase):
    """ViperX 300 S. Preview: not yet run on a real robot."""

    TABLE: ClassVar[ArmTable] = VX300S
    CAPABILITIES: ClassVar[dict[str, Any]] = capabilities(VX300S)


# The other followers' Lower is the direct way only, so their bound is shorter. The ReactorX 200's shoulder has a URDF
# velocity limit of 1 rad/s, so its Lower and its app end's fold take far longer.


class PX100Adapter(_XSArmBase):
    """PincherX 100. Preview: not yet run on a real robot."""

    TABLE: ClassVar[ArmTable] = PX100
    CAPABILITIES: ClassVar[dict[str, Any]] = capabilities(PX100)
    LOWER_MOST_S: ClassVar[float] = 40.0


class PX150Adapter(_XSArmBase):
    """PincherX 150. Preview: not yet run on a real robot."""

    TABLE: ClassVar[ArmTable] = PX150
    CAPABILITIES: ClassVar[dict[str, Any]] = capabilities(PX150)
    LOWER_MOST_S: ClassVar[float] = 40.0


class RX150Adapter(_XSArmBase):
    """ReactorX 150. Preview: not yet run on a real robot."""

    TABLE: ClassVar[ArmTable] = RX150
    CAPABILITIES: ClassVar[dict[str, Any]] = capabilities(RX150)
    LOWER_MOST_S: ClassVar[float] = 40.0


class RX200Adapter(_XSArmBase):
    """ReactorX 200. Preview: not yet run on a real robot."""

    TABLE: ClassVar[ArmTable] = RX200
    CAPABILITIES: ClassVar[dict[str, Any]] = capabilities(RX200)
    LOWER_MOST_S: ClassVar[float] = 110.0
    DISCONNECT_TIMEOUT_S = 110.0


class WX200Adapter(_XSArmBase):
    """WidowX 200. Preview: not yet run on a real robot."""

    TABLE: ClassVar[ArmTable] = WX200
    CAPABILITIES: ClassVar[dict[str, Any]] = capabilities(WX200)
    LOWER_MOST_S: ClassVar[float] = 40.0


class WX250Adapter(_XSArmBase):
    """WidowX 250. Preview: not yet run on a real robot."""

    TABLE: ClassVar[ArmTable] = WX250
    CAPABILITIES: ClassVar[dict[str, Any]] = capabilities(WX250)
    LOWER_MOST_S: ClassVar[float] = 40.0


class VX250Adapter(_XSArmBase):
    """ViperX 250. Preview: not yet run on a real robot."""

    TABLE: ClassVar[ArmTable] = VX250
    CAPABILITIES: ClassVar[dict[str, Any]] = capabilities(VX250)
    LOWER_MOST_S: ClassVar[float] = 40.0


class VX300Adapter(_XSArmBase):
    """ViperX 300. Preview: not yet run on a real robot."""

    TABLE: ClassVar[ArmTable] = VX300
    CAPABILITIES: ClassVar[dict[str, Any]] = capabilities(VX300)
    LOWER_MOST_S: ClassVar[float] = 40.0


class WX250sLeaderAdapter(_XSLeaderBase):
    """WidowX 250 S as a leader: moved by hand and read; torque is never turned on.
    Preview: not yet run on a real robot."""

    TABLE: ClassVar[ArmTable] = WX250S
    ROBOT: ClassVar[str] = "interbotix_wx250s_leader"
    CAPABILITIES: ClassVar[dict[str, Any]] = capabilities(WX250S, gripper=False)


class VX300sLeaderAdapter(_XSLeaderBase):
    """ViperX 300 S as a leader: moved by hand and read; torque is never turned on, so it falls when let go unless
    held or resting. Preview: not yet run on a real robot."""

    TABLE: ClassVar[ArmTable] = VX300S
    ROBOT: ClassVar[str] = "interbotix_vx300s_leader"
    CAPABILITIES: ClassVar[dict[str, Any]] = capabilities(VX300S, gripper=False)


ADAPTERS: dict[str, type] = {
    "interbotix_wx250s": WX250sAdapter,
    "interbotix_vx300s": VX300sAdapter,
    "interbotix_wx250s_leader": WX250sLeaderAdapter,
    "interbotix_vx300s_leader": VX300sLeaderAdapter,
    "interbotix_px100": PX100Adapter,
    "interbotix_px150": PX150Adapter,
    "interbotix_rx150": RX150Adapter,
    "interbotix_rx200": RX200Adapter,
    "interbotix_wx200": WX200Adapter,
    "interbotix_wx250": WX250Adapter,
    "interbotix_vx250": VX250Adapter,
    "interbotix_vx300": VX300Adapter,
}

__all__ = [
    "ADAPTERS", "ALOHA_STAGED", "KNOWN_ARMS", "LIMIT_MARGIN_RAD", "PREVIEW_SPEED_CAP", "PX100", "PX150", "RX150",
    "RX200", "VX250", "VX300", "VX300S", "WX200", "WX250", "WX250S", "ArmTable", "Gripper", "NoAnswer", "PX100Adapter",
    "PX150Adapter", "RX150Adapter", "RX200Adapter", "Servo", "VX250Adapter", "VX300Adapter", "VX300sAdapter",
    "VX300sLeaderAdapter", "WX200Adapter", "WX250Adapter", "WX250sAdapter", "WX250sLeaderAdapter", "angle_to_finger",
    "capabilities", "differences", "finger_to_angle", "joint_limits", "joint_speeds", "kinematics", "register_arm",
    "register_limits", "source_limits",
]

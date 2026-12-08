"""ROBOTIS OMX-F follower, OMX-L leader and OpenMANIPULATOR-X, on Dynamixel servos over protocol 2.0.

Preview: not yet run on a real robot. The Interbotix arms' code (``interbotix_xsarm.adapter``) with the ROBOTIS tables.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, ClassVar

from monorobot.hal.adapters.dynamixel_bus import registers as reg
from monorobot.hal.adapters.interbotix_xsarm.adapter import (
    ArmTable,
    Gripper,
    Servo,
    _XSArmBase,
    _XSLeaderBase,
    capabilities,
    register_arm,
)

DESCRIPTION = Path(__file__).resolve().parent / "description"
JOINT_NAMES = ("joint1", "joint2", "joint3", "joint4", "joint5")
# The gripper's Goal Current in current-based position mode, as LeRobot 0.6.1's OMX leader trigger (Current_Limit 100).
GRIP_CURRENT = 100
# Joint ranges in degrees from the maker's hardware page (ai.robotis.com/omx/hardware_omx.html).
SPEC_DEG = ((-270.0, 360.0), (-120.0, 90.0), (-120.0, 90.0), (-100.0, 100.0), (-270.0, 270.0))
# The gripper spans 0 to 100 degrees on the hardware page; open is the maker's "open" in omx_f.srdf (1 rad).
GRIPPER_DEG = (0.0, 100.0)
GRIPPER_OPEN_RAD = 1.0
# On many boards of the OpenRB-150's family, opening the port at 1200 bit/s asks for a reset, which cuts the servos'
# power.
RESET_BAUD = 1200
OPEN_MANIPULATOR_X_JOINTS = ("joint1", "joint2", "joint3", "joint4")
# The OpenMANIPULATOR-X gripper's unit line (open_manipulator_x_position.ros2_control.xacro, servo 15): metres per
# tick and offset, so tick 2048 is 0 m. Its ends are "close" and "open" in open_manipulator_x.srdf.
OMX_X_GRIPPER_M_PER_TICK = 0.000017626621790
OMX_X_GRIPPER_OFFSET_M = -0.036099321
OMX_X_GRIPPER_CLOSE_M = -0.010
OMX_X_GRIPPER_OPEN_M = 0.019
# The maker's Goal Current for that gripper (the same xacro).
OMX_X_GRIP_CURRENT = 200


def _not_the_reset_rate(baudrate: int) -> int:
    if baudrate == RESET_BAUD:
        raise ValueError("baudrate 1200 can reset the OMX's board, which may cut the servos' power: use 1000000")
    return baudrate


def _spec() -> tuple[tuple[float, float], ...]:
    return tuple((math.radians(lo), math.radians(hi)) for lo, hi in SPEC_DEG)


def gripper_rad(finger_m: float) -> float:
    """The OpenMANIPULATOR-X gripper servo's angle in radians from tick 2048 for a finger position in metres."""
    return ((finger_m - OMX_X_GRIPPER_OFFSET_M) / OMX_X_GRIPPER_M_PER_TICK - 2048) * 2 * math.pi / 4096


# From omx_f.ros2_control.xacro. Tick 2048 is each joint's zero, as the maker's dynamixel_hardware_interface reads it
# (description/SOURCE.txt). Joint 1 runs in position mode, one turn, where the maker uses extended position mode.
# The rest pose is the maker's "home" (omx_f.srdf) with joint 3 at 1.55; the maker doesn't say it is safe with the
# motors off, so the arm may settle there.
OMX_F = register_arm(ArmTable(
    model="OMX-F", slug="robotis_omx_f", urdf=DESCRIPTION / "omx_f.urdf", tip="end_effector_link",
    servos=(
        Servo(11, "joint1", reg.XL430_W250, False, reg.POSITION_MODE, (0, 4095)),
        Servo(12, "joint2", reg.XL430_W250, False, reg.POSITION_MODE, (830, 3129)),
        Servo(13, "joint3", reg.XL430_W250, False, reg.POSITION_MODE, (1024, 3140)),
        Servo(14, "joint4", reg.XL330_M288, False, reg.POSITION_MODE, (0, 4095)),
        Servo(15, "joint5", reg.XL330_M288, False, reg.POSITION_MODE, (0, 4095)),
        Servo(16, "gripper", reg.XL330_M288, False, reg.CURRENT_BASED_POSITION_MODE, None),
    ),
    joint_ids=(11, 12, 13, 14, 15), gripper_id=16,
    gripper=Gripper(closed_rad=math.radians(GRIPPER_DEG[0]) + 0.02, open_rad=GRIPPER_OPEN_RAD, current=GRIP_CURRENT),
    sleep=(0.0, -1.57, 1.55, 1.57, 0.0), home=(0.0,) * 5, velocity_limit=None, joints=JOINT_NAMES,
    urdf_joints=JOINT_NAMES, spec_limits=_spec(), staged=(0.0,) * 5,
    rest_frames=("link3", "link4", "link5", "end_effector_link"), rest_name="rest pose",
))
# The OMX-L URDF has no tip link, so the tip is its flange, link5. The maker's xacro sets no servo position limits.
OMX_L = register_arm(ArmTable(
    model="OMX-L", slug="robotis_omx_l", urdf=DESCRIPTION / "omx_l.urdf", tip="link5",
    servos=tuple(Servo(i, f"joint{i}", reg.XL330_M288, False, reg.POSITION_MODE, None) for i in range(1, 6))
    + (Servo(6, "handle", reg.XL330_M077, False, reg.CURRENT_BASED_POSITION_MODE, None),),
    joint_ids=(1, 2, 3, 4, 5), gripper_id=6,
    gripper=Gripper(closed_rad=math.radians(GRIPPER_DEG[0]) + 0.02, open_rad=GRIPPER_OPEN_RAD),
    sleep=(0.0,) * 5, home=(0.0,) * 5, velocity_limit=None, joints=JOINT_NAMES, urdf_joints=JOINT_NAMES,
    spec_limits=_spec(),
))


# From open_manipulator_x_position.ros2_control.xacro: the gripper reversed (Drive Mode bit 0), no servo position
# limits. The maker names no rest pose, so there is none.
OPEN_MANIPULATOR_X = register_arm(ArmTable(
    model="OpenMANIPULATOR-X", slug="robotis_open_manipulator_x", urdf=DESCRIPTION / "open_manipulator_x.urdf",
    tip="end_effector_link",
    servos=(
        Servo(11, "joint1", reg.XM430_W350, False, reg.POSITION_MODE, None),
        Servo(12, "joint2", reg.XM430_W350, False, reg.POSITION_MODE, None),
        Servo(13, "joint3", reg.XM430_W350, False, reg.POSITION_MODE, None),
        Servo(14, "joint4", reg.XM430_W350, False, reg.POSITION_MODE, None),
        Servo(15, "gripper", reg.XM430_W350, True, reg.CURRENT_BASED_POSITION_MODE, None),
    ),
    joint_ids=(11, 12, 13, 14), gripper_id=15,
    gripper=Gripper(closed_rad=gripper_rad(OMX_X_GRIPPER_CLOSE_M), open_rad=gripper_rad(OMX_X_GRIPPER_OPEN_M),
                    current=OMX_X_GRIP_CURRENT),
    sleep=None, home=(0.0,) * 4, velocity_limit=None, joints=OPEN_MANIPULATOR_X_JOINTS,
    urdf_joints=OPEN_MANIPULATOR_X_JOINTS,
))


class OMXFollowerAdapter(_XSArmBase):
    """ROBOTIS OMX-F. Preview: not yet run on a real robot."""

    TABLE: ClassVar[ArmTable] = OMX_F
    CAPABILITIES: ClassVar[dict[str, Any]] = capabilities(OMX_F)
    EXTRA = "robotis_omx"

    def __init__(self, port: str, baudrate: int = 1_000_000) -> None:
        super().__init__(port, _not_the_reset_rate(baudrate))


class OMXLeaderAdapter(_XSLeaderBase):
    """ROBOTIS OMX-L: moved by hand and read; torque is never turned on. Preview: not yet run on a real robot."""

    TABLE: ClassVar[ArmTable] = OMX_L
    ROBOT: ClassVar[str] = "robotis_omx_l"
    CAPABILITIES: ClassVar[dict[str, Any]] = capabilities(OMX_L, gripper=False)
    EXTRA = "robotis_omx"

    def __init__(self, port: str, baudrate: int = 1_000_000) -> None:
        super().__init__(port, _not_the_reset_rate(baudrate))


class OpenManipulatorXAdapter(_XSArmBase):
    """ROBOTIS OpenMANIPULATOR-X: holds where it is at the end of an app; no Lower.

    Preview: not yet run on a real robot."""

    TABLE: ClassVar[ArmTable] = OPEN_MANIPULATOR_X
    CAPABILITIES: ClassVar[dict[str, Any]] = capabilities(OPEN_MANIPULATOR_X)
    EXTRA = "robotis_omx"
    LOWER: ClassVar[str | None] = None

    def __init__(self, port: str, baudrate: int = 1_000_000) -> None:
        super().__init__(port, _not_the_reset_rate(baudrate))


ADAPTERS: dict[str, type] = {"robotis_omx_f": OMXFollowerAdapter, "robotis_omx_l": OMXLeaderAdapter,
                             "robotis_open_manipulator_x": OpenManipulatorXAdapter}

__all__ = ["ADAPTERS", "GRIP_CURRENT", "OMX_F", "OMX_L", "OMX_X_GRIP_CURRENT", "OPEN_MANIPULATOR_X", "RESET_BAUD",
           "SPEC_DEG", "OMXFollowerAdapter", "OMXLeaderAdapter", "OpenManipulatorXAdapter", "gripper_rad"]

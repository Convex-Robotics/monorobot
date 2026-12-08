"""SO-100 adapters: the SO-101's driver with the SO-100's URDF, joint limits and rest pose.

Preview: not yet run on a real robot. The SO-100 is the SO-101's first version: the same six Feetech STS3215
servos on the same board, driven through the same LeRobot classes (LeRobot 0.6.1 sets ``SO100Follower =
SOFollower`` and ``SO100Leader = SOLeader``), with the same joints in the same order. What differs is held in
``SO100``: the URDF (``urdf/so100_middle_zero.urdf``, written from the maker's ``urdf/so100.urdf``), the joint
limits, the rest pose, the tip frame and LeRobot's type names. ``urdf/SO100_SOURCE.txt`` says where each number
comes from.

The motors cannot tell an SO-100 from an SO-101, so a plugged-in board is found as an SO-101; an SO-100 is added
by hand. There is no packaged starter calibration for the SO-100: calibrate the arm once (``lerobot-calibrate``,
or the window's calibration), or give ``calibration_path``.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, ClassVar

from monorobot.hal.adapters.hf_so101.follower import (
    ARM_DOFS,
    ARM_MOTOR_NAMES,
    SO101,
    ArmModel,
    ConnectMode,
    OnExit,
    SO101FollowerAdapter,
)
from monorobot.hal.adapters.hf_so101.leader import SO101LeaderAdapter
from monorobot.hal.base import TorqueMode
from monorobot.hal.limits import capability_limits, urdf_joint_limits

URDF_PATH: Path = Path(__file__).parent / "urdf" / "so100_middle_zero.urdf"

# The URDF's limits: each the tighter of the maker's and MuJoCo Menagerie's, as half the range about its middle
# (scripts/derive_so100_urdf.py writes them), so the inverse kinematics of move_to_pose, solved on this URDF, keeps
# inside the limits SafetyMonitor checks.
JOINT_LIMITS_RAD: tuple[tuple[float, float], ...] = urdf_joint_limits(URDF_PATH, ARM_MOTOR_NAMES)
JOINT_LIMITS_DEG: tuple[tuple[float, float], ...] = tuple(
    (math.degrees(lo), math.degrees(hi)) for lo, hi in JOINT_LIMITS_RAD
)

# The folded rest pose: the SO-101's fold (the same joints, turned the same way), at least 2 degrees inside the
# limits above. Not measured on an SO-100: on the SO-101 the end stops sit a few degrees past its rest pose, and the
# arm settles onto them once torque is off. The limits, and so this pose, assume the URDF's limits are the arm's
# end stops, centred where LeRobot's calibration centres them; scripts/check_so100.py records the real stops.
REST_POSE_DEG: dict[str, float] = {"shoulder_lift": -98.0, "elbow_flex": 87.5, "wrist_flex": -93.0}
# With use_degrees=False: five hundredths of the calibrated range short of each joint's end.
REST_POSE_RANGE: dict[str, float] = {"shoulder_lift": -95.0, "elbow_flex": 95.0, "wrist_flex": -95.0}

SO100 = ArmModel(
    name="SO-100",
    label="SO100",
    follower_type="hf_so100_follower",
    leader_type="hf_so100_leader",
    lerobot_follower="so100_follower",
    lerobot_leader="so100_leader",
    urdf=URDF_PATH,
    target_frame="gripper_frame_link",
    table_frames=("lower_arm", "wrist", "gripper", "gripper_frame_link"),
    limits_rad=JOINT_LIMITS_RAD,
    rest_pose_deg=REST_POSE_DEG,
    rest_pose_range=REST_POSE_RANGE,
    follower_calibration=None,
    leader_calibration=None,
    # The board answers as an SO-101, so the SO-101's starter may be left in this arm's file: refused.
    other_models_calibrations=tuple(
        (SO101.name, packaged) for packaged in (SO101.follower_calibration, SO101.leader_calibration) if packaged
    ),
)

class SO100FollowerAdapter(SO101FollowerAdapter):
    """SO-100 follower arm via HuggingFace lerobot. Preview: not yet run on a real robot.

    Everything is as on ``SO101FollowerAdapter``: radians at the boundary, gripper widths 0.0 closed to 1.0 open,
    ``move_joints`` paced and blocking, ``move_to_pose`` speed the tip's in m/s, the same stop (frozen where it is,
    torque on), latch and ``on_exit``. Only the arm model differs (``SO100``). ``use_default_calibration`` finds no
    packaged calibration for the SO-100, so ``connect()`` then needs a calibration file or ``calibration_path``.
    """

    ARM: ClassVar[ArmModel] = SO100

    # The proxy reads this from the class's own __dict__, never inherited: a stop latches the arm holding where it
    # is, as on the SO-101, so the app closes it beside its peers.
    HOLDS_WHEN_LATCHED: ClassVar[bool] = True

    # SafetyMonitor checks move_joints against these limits, in radians. send_teleop_action is not checked.
    CAPABILITIES: dict[str, Any] = {"dof": ARM_DOFS, **capability_limits(JOINT_LIMITS_RAD)}

    def __init__(
        self,
        port: str,
        robot_id: str = "hf_so100_follower",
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
        super().__init__(
            port, robot_id,
            calibrate_on_connect=calibrate_on_connect, require_calibration=require_calibration,
            calibration_path=calibration_path, use_default_calibration=use_default_calibration,
            use_degrees=use_degrees, max_relative_target=max_relative_target, cameras=cameras, on_exit=on_exit,
            connect_mode=connect_mode, rest_pose_deg=rest_pose_deg,
        )


class SO100LeaderAdapter(SO101LeaderAdapter):
    """SO-100 leader arm via HuggingFace lerobot's ``SOLeader``. Preview: not yet run on a real robot.

    Everything is as on ``SO101LeaderAdapter`` (reads in every torque mode, moves in HOLD or TRACK only, a stop
    cuts torque), with the SO-100's arm model. Unlike the SO-101 leader it declares its joint limits, so
    ``move_joints`` past one is refused before anything is sent.
    """

    ARM: ClassVar[ArmModel] = SO100

    CAPABILITIES: dict[str, Any] = {"dof": ARM_DOFS, **capability_limits(JOINT_LIMITS_RAD)}

    def __init__(
        self,
        port: str,
        robot_id: str = "hf_so100_leader",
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
        super().__init__(
            port, robot_id,
            calibrate_on_connect=calibrate_on_connect, require_calibration=require_calibration,
            calibration_path=calibration_path, use_default_calibration=use_default_calibration,
            use_degrees=use_degrees, initial_torque_mode=initial_torque_mode, on_exit=on_exit,
            connect_mode=connect_mode, rest_pose_deg=rest_pose_deg,
        )
        if not use_degrees:
            # move_joints then takes lerobot's -100..100 units, which radian limits don't describe.
            self.CAPABILITIES = {"dof": ARM_DOFS}


__all__ = [
    "JOINT_LIMITS_DEG",
    "JOINT_LIMITS_RAD",
    "REST_POSE_DEG",
    "SO100",
    "URDF_PATH",
    "SO100FollowerAdapter",
    "SO100LeaderAdapter",
]

"""The six kinematic twins: the AgileX Piper, the UFACTORY xArm 6, xArm 7 and Lite 6, the Franka FR3 and the UR5e.

Each description takes from the real driver its ``CAPABILITIES`` (so the joint limits are exactly the driver's),
its default home pose, its top joint speed, its default ``max_speed`` and ``max_tool_speed_m_s`` and which of those
and ``home_joints`` it takes as settings (read from its ``__init__``), and names the URDF it moves by:

- Piper: the maker's URDF the AgileX driver vendors (``agilex_piper/urdf/``), to ``link6``, the flange the driver's
  pose moves (move P). Top joint speed: the driver's figure for an arm that reports none, 3 rad/s. Gripper stroke:
  the driver's default, 0.07 m.
- xArm 6, xArm 7, Lite 6: URDFs written from the maker's xarm_ros2 files (``ufactory_xarm/description/``), to
  ``link_eef``, the flange, where the SDK's pose is with no tool offset set. Top joint speed: the SDK's 4 rad/s.
  No gripper: the driver's ``gripper`` setting is ``none`` by default.
- FR3: the URDF the Franka driver vendors (``franka/description/fr3.urdf``), to ``fr3_hand_tcp``, the Franka Hand's
  TCP, the end effector Desk sets with the hand on. Joint speeds: each joint's of the driver's safe rectangular
  set (1.0 to 3.0 rad/s) times the driver's ``dynamics`` default of 0.1, as the real joint move runs. Gripper
  stroke: the hand's 0.08 m. The real FR3 takes none of the twin's settings, homes at half speed, caps no joint
  speed fraction, and runs its tip at most at 3.0 m/s times its ``dynamics`` default of 0.1.
- UR5e: a URDF written from the maker's Universal_Robots_ROS2_Description files
  (``universal_robots/description/ur5e.urdf``), from ``base``, the controller's base frame, to ``tool0``, the
  flange with no TCP offset. Top joint speed: the driver's, the slowest joint's top speed.
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

from monorobot.hal.adapters.agilex_piper import adapter as piper
from monorobot.hal.adapters.franka import adapter as franka
from monorobot.hal.adapters.sim_arms.twin import TWIN_SETTINGS, ArmDescription, SimArmAdapter, real_capabilities
from monorobot.hal.adapters.ufactory_xarm import adapter as xarm
from monorobot.hal.adapters.universal_robots import adapter as ur

ADAPTERS = Path(__file__).resolve().parents[1]
XARM_DESCRIPTION = ADAPTERS / "ufactory_xarm" / "description"


def _driver_settings(cls: type) -> dict[str, Any]:
    """The real driver's own defaults for the settings a twin shares with it, read from its ``__init__``, and
    which of them it takes at all."""
    parameters = inspect.signature(cls.__init__).parameters
    takes = frozenset(name for name in TWIN_SETTINGS if name in parameters)
    out: dict[str, Any] = {"settings": takes}
    for name in ("max_speed", "max_tool_speed_m_s"):
        if name in takes:
            out[name] = float(parameters[name].default)
    return out


def _xarm(model: str, cls: type, urdf: str) -> ArmDescription:
    real = xarm.MODELS[model]
    return ArmDescription(
        slug=f"sim_{model}", name=f"Simulated {real.model}", stands_in_for=model, capabilities=real_capabilities(cls),
        urdf=XARM_DESCRIPTION / urdf, urdf_joints=real.joint_names, tip_frame="link_eef",
        home_rad=(0.0,) * real.axis, top_joint_speed_rad_s=xarm.SDK_TOP_JOINT_SPEED_RAD_S, **_driver_settings(cls),
    )


# The real FR3's move_to_home speed, and the default of its ``dynamics`` setting.
FR3_HOME_SPEED = 0.5
FR3_DYNAMICS = float(inspect.signature(franka.FrankaFR3Adapter.__init__).parameters["dynamics"].default)

PIPER = ArmDescription(
    slug="sim_agilex_piper", name="Simulated Piper", stands_in_for="agilex_piper",
    capabilities=real_capabilities(piper.PiperAdapter),
    urdf=ADAPTERS / "agilex_piper" / "urdf" / "piper_description.urdf",
    urdf_joints=piper.MODELS["agilex_piper"].joint_names, tip_frame="link6",
    home_rad=(0.0,) * len(piper.MODELS["agilex_piper"].limits_rad),
    top_joint_speed_rad_s=piper.FALLBACK_JOINT_SPEED_RAD_S, gripper_stroke_m=piper.GRIPPER_STROKES_M[0],
    **_driver_settings(piper.PiperAdapter),
)
XARM6 = _xarm("ufactory_xarm6", xarm.XArm6Adapter, "xarm6.urdf")
XARM7 = _xarm("ufactory_xarm7", xarm.XArm7Adapter, "xarm7.urdf")
LITE6 = _xarm("ufactory_lite6", xarm.Lite6Adapter, "lite6.urdf")
FR3 = ArmDescription(
    slug="sim_franka_fr3", name="Simulated FR3", stands_in_for=franka.SLUG,
    capabilities=real_capabilities(franka.FrankaFR3Adapter),
    urdf=ADAPTERS / "franka" / "description" / "fr3.urdf",
    urdf_joints=tuple(f"fr3_joint{i}" for i in range(1, 8)), tip_frame="fr3_hand_tcp",
    home_rad=franka.HOME_RAD, top_joint_speed_rad_s=min(franka.JOINT_SPEEDS_RAD_S) * FR3_DYNAMICS,
    joint_speeds_rad_s=tuple(v * FR3_DYNAMICS for v in franka.JOINT_SPEEDS_RAD_S),
    gripper_stroke_m=franka.GRIPPER_WIDTH_M, **_driver_settings(franka.FrankaFR3Adapter),
    # The real FR3 runs a joint move at speed times its default dynamics factor of each joint's limit, caps no
    # joint speed fraction and homes at half speed; its tip runs at most at franky's translation limit times the
    # same factor, and it refuses a move longer than its driver's longest.
    max_speed=1.0, home_speed=FR3_HOME_SPEED,
    max_tool_speed_m_s=franka.TRANSLATION_SPEED_M_S * FR3_DYNAMICS, max_move_s=franka.MAX_MOVE_S,
)
UR5E = ArmDescription(
    slug="sim_universal_robots_ur5e", name="Simulated UR5e", stands_in_for="universal_robots_ur5e",
    capabilities=real_capabilities(ur.UR5eAdapter),
    urdf=ADAPTERS / "universal_robots" / "description" / "ur5e.urdf",
    urdf_joints=tuple(f"{name}_joint" for name in ur.JOINT_NAMES), tip_frame="tool0",
    home_rad=ur.HOME_RAD, top_joint_speed_rad_s=ur.MODELS["universal_robots_ur5e"].top_speed_rad_s,
    **_driver_settings(ur.UR5eAdapter),
)


class SimPiperAdapter(SimArmAdapter):
    """Simulated AgileX Piper: its URDF and its driver's limits. It does not run the robot's own software."""

    DESCRIPTION = PIPER


class SimXArm6Adapter(SimArmAdapter):
    """Simulated UFACTORY xArm 6: its URDF and its driver's limits. It does not run the robot's own software."""

    DESCRIPTION = XARM6


class SimXArm7Adapter(SimArmAdapter):
    """Simulated UFACTORY xArm 7: its URDF and its driver's limits. It does not run the robot's own software."""

    DESCRIPTION = XARM7


class SimLite6Adapter(SimArmAdapter):
    """Simulated UFACTORY Lite 6: its URDF and its driver's limits. It does not run the robot's own software."""

    DESCRIPTION = LITE6


class SimFR3Adapter(SimArmAdapter):
    """Simulated Franka FR3: its URDF and its driver's limits. It does not run the robot's own software."""

    DESCRIPTION = FR3


class SimUR5eAdapter(SimArmAdapter):
    """Simulated Universal Robots UR5e: its URDF and its driver's limits. It does not run the robot's own
    software."""

    DESCRIPTION = UR5E


ADAPTERS_BY_SLUG: dict[str, type[SimArmAdapter]] = {
    cls.DESCRIPTION.slug: cls
    for cls in (SimPiperAdapter, SimXArm6Adapter, SimXArm7Adapter, SimLite6Adapter, SimFR3Adapter, SimUR5eAdapter)
}

__all__ = [
    "ADAPTERS_BY_SLUG", "FR3", "LITE6", "PIPER", "UR5E", "XARM6", "XARM7", "SimFR3Adapter", "SimLite6Adapter",
    "SimPiperAdapter", "SimUR5eAdapter", "SimXArm6Adapter", "SimXArm7Adapter",
]

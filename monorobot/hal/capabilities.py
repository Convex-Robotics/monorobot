"""RobotCapabilities: typed descriptor of a robot adapter's specs.

An adapter's ``CAPABILITIES`` may be this dataclass or a plain dict; read it through ``normalize_capabilities()``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class RobotCapabilities:
    """Typed descriptor of a robot adapter's specifications. Every field is optional.

    ``kind`` is a morphology label (``"arm"``, ``"leader_arm"``, ``"bimanual_arm"``, ``"quadruped"``,
    ``"wheeled_humanoid"``, ``"head"``, ``"custom"``). ``dof`` counts the gripper. Joint limits are in radians, one
    per joint. A head's ranges have no field here: a ``hal.base.HeadRobot`` declares them in a plain dict, under
    ``"head"``.
    ``native_*`` list what is built into the robot; host-attached devices are in ``robot.devices``.
    ``position_feedback`` is False for open-loop robots that only report commanded positions (AL5D on an SSC-32).
    ``extras`` holds anything else (``"gaits"``, ``"tricks"``, ``"sensors"``, ``"config"``, ...).
    """

    kind: str = "custom"
    dof: int = 0
    max_reach_m: float | None = None
    payload_kg: float | None = None
    has_gripper: bool = False
    max_base_speed_m_s: float | None = None
    max_yaw_rate_rad_s: float | None = None
    native_cameras: list[str] = field(default_factory=list)
    native_microphones: list[str] = field(default_factory=list)
    native_speakers: list[str] = field(default_factory=list)
    joint_limits_lo: list[float] | None = None
    joint_limits_hi: list[float] | None = None
    position_feedback: bool = True
    extras: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.joint_limits_lo is not None and self.dof > 0:
            if len(self.joint_limits_lo) != self.dof:
                raise ValueError(
                    f"joint_limits_lo has {len(self.joint_limits_lo)} entries "
                    f"but dof={self.dof}"
                )
        if self.joint_limits_hi is not None and self.dof > 0:
            if len(self.joint_limits_hi) != self.dof:
                raise ValueError(
                    f"joint_limits_hi has {len(self.joint_limits_hi)} entries "
                    f"but dof={self.dof}"
                )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

def normalize_capabilities(
    caps: RobotCapabilities | dict[str, Any] | None,
) -> dict[str, Any]:
    """Coerce a ``CAPABILITIES`` value (dataclass, dict or None) into a plain dict."""
    if caps is None:
        return {}
    if isinstance(caps, RobotCapabilities):
        return caps.to_dict()
    if isinstance(caps, dict):
        return dict(caps)
    raise TypeError(
        f"CAPABILITIES must be RobotCapabilities, dict, or None; got {type(caps).__name__}"
    )

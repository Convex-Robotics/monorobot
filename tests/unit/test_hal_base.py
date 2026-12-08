"""Unit tests for the HAL base class hierarchy."""

import pytest

from monorobot.hal.base import (
    ArmRobot,
    LeggedMixin,
    LocomotionMixin,
    ManipulatorMixin,
    QuadrupedRobot,
    WheeledHumanoidRobot,
)


@pytest.mark.unit
def test_arm_robot_is_abstract():
    with pytest.raises(TypeError):
        ArmRobot()

@pytest.mark.unit
def test_quadruped_robot_is_abstract():
    with pytest.raises(TypeError):
        QuadrupedRobot()

@pytest.mark.unit
def test_class_hierarchy():
    assert issubclass(ArmRobot, ManipulatorMixin)
    assert issubclass(QuadrupedRobot, LeggedMixin)
    assert issubclass(LeggedMixin, LocomotionMixin)
    assert issubclass(WheeledHumanoidRobot, LocomotionMixin)
    assert issubclass(WheeledHumanoidRobot, ManipulatorMixin)


@pytest.mark.unit
def test_ready_timeout_matches_supervisor_default():
    from monorobot.hal.base import RobotBase
    from monorobot.hal.supervisor import DEFAULT_READY_TIMEOUT_S

    assert RobotBase.READY_TIMEOUT_S == DEFAULT_READY_TIMEOUT_S


@pytest.mark.unit
def test_importing_base_does_not_load_the_supervisor():
    """Every adapter imports base; the supervisor sets fork hooks and checks the install at import time."""
    import subprocess
    import sys

    code = "import sys, monorobot.hal.base; print('monorobot.hal.supervisor' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=60)
    assert out.stdout.strip() == "False"

"""``URDFChainKinematics.frame_heights``: each link frame's height on an ikpy chain, on a toy arm and the SO-101."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from monorobot.hal.kinematics import URDFChainKinematics

pytestmark = pytest.mark.unit

TOY_URDF = """<?xml version="1.0"?>
<robot name="toy">
  <link name="base_link"/>
  <link name="upper_arm"/>
  <link name="forearm"/>
  <link name="tip"/>
  <link name="camera"/>
  <joint name="shoulder" type="revolute">
    <parent link="base_link"/><child link="upper_arm"/>
    <origin xyz="0 0 0.1" rpy="0 0 0"/><axis xyz="0 1 0"/>
    <limit lower="-3" upper="3" effort="1" velocity="1"/>
  </joint>
  <joint name="elbow" type="revolute">
    <parent link="upper_arm"/><child link="forearm"/>
    <origin xyz="0.2 0 0" rpy="0 0 0"/><axis xyz="0 1 0"/>
    <limit lower="-3" upper="3" effort="1" velocity="1"/>
  </joint>
  <joint name="tip_joint" type="fixed">
    <parent link="forearm"/><child link="tip"/>
    <origin xyz="0.1 0 0" rpy="0 0 0"/>
  </joint>
  <joint name="camera_joint" type="fixed">
    <parent link="base_link"/><child link="camera"/>
    <origin xyz="0 0 0.5" rpy="0 0 0"/>
  </joint>
</robot>
"""
FRAMES = ("base_link", "upper_arm", "forearm", "tip")


@pytest.fixture
def toy(tmp_path: Path) -> URDFChainKinematics:
    urdf = tmp_path / "toy.urdf"
    urdf.write_text(TOY_URDF, encoding="utf-8")
    return URDFChainKinematics(urdf, ["shoulder", "elbow"], target_frame="tip")


def _by_hand(shoulder: float, elbow: float) -> list[float]:
    # A pitch of a about y takes the x axis to (cos a, 0, -sin a): each link along x drops by its length times sin.
    forearm = 0.1 - 0.2 * math.sin(shoulder)
    return [0.0, 0.1, forearm, forearm - 0.1 * math.sin(shoulder + elbow)]


@pytest.mark.parametrize("joints", [(0.0, 0.0), (0.5, 0.0), (-0.7, 1.2), (1.5707963, -1.5707963), (2.5, 0.4)])
def test_the_heights_match_the_hand_worked_ones(toy: URDFChainKinematics, joints: tuple[float, float]) -> None:
    heights = toy.frame_heights(list(joints), FRAMES)
    assert isinstance(heights, np.ndarray) and heights.shape == (4,)
    assert heights == pytest.approx(_by_hand(*joints), abs=1e-9)


def test_the_tip_height_is_the_forward_kinematics_height(toy: URDFChainKinematics) -> None:
    joints = [0.3, -0.9]
    assert toy.frame_heights(joints, ["tip"])[0] == pytest.approx(toy.fk(joints)[2, 3], abs=1e-12)


def test_frames_come_back_in_the_order_asked(toy: URDFChainKinematics) -> None:
    heights = toy.frame_heights([0.4, 0.2], ["tip", "base_link", "tip"])
    expected = _by_hand(0.4, 0.2)
    assert heights == pytest.approx([expected[3], expected[0], expected[3]], abs=1e-9)
    assert toy.frame_heights([0.4, 0.2], []).shape == (0,)


@pytest.mark.parametrize("frame", ["camera", "no_such_link", "shoulder"])
def test_a_frame_off_the_chain_is_named(toy: URDFChainKinematics, frame: str) -> None:
    with pytest.raises(ValueError, match=f"^{frame!r} is not a link of the chain"):
        toy.frame_heights([0.0, 0.0], ["tip", frame])


def test_a_wrong_joint_count_is_refused(toy: URDFChainKinematics) -> None:
    with pytest.raises(ValueError, match="expected 2 joints"):
        toy.frame_heights([0.0], ["tip"])


SO101_JOINTS = [(0.0, 0.0, 0.0, 0.0, 0.0), (0.3, -0.5, 0.8, 0.2, -1.0), (-1.2, 1.1, -0.4, 1.3, 2.0)]


@pytest.fixture(scope="module")
def so101() -> URDFChainKinematics:
    from monorobot.hal.adapters.hf_so101.follower import _URDF_PATH, _URDF_TARGET_FRAME, ARM_MOTOR_NAMES

    return URDFChainKinematics(_URDF_PATH, ARM_MOTOR_NAMES, target_frame=_URDF_TARGET_FRAME)


@pytest.mark.parametrize("joints", SO101_JOINTS)
def test_on_the_so101_the_gripper_frame_height_is_the_forward_kinematics_height(
    so101: URDFChainKinematics, joints: tuple[float, ...],
) -> None:
    assert so101.frame_heights(list(joints), ["gripper_frame_link"])[0] == pytest.approx(
        so101.fk(list(joints))[2, 3], abs=1e-12)


@pytest.mark.parametrize("joints", SO101_JOINTS)
def test_on_the_so101_each_checked_frame_is_the_end_of_a_shorter_chain(
    so101: URDFChainKinematics, joints: tuple[float, ...],
) -> None:
    from monorobot.hal.adapters.hf_so101.follower import _TABLE_CHECK_FRAMES, _URDF_PATH, ARM_MOTOR_NAMES

    heights = so101.frame_heights(list(joints), _TABLE_CHECK_FRAMES)
    assert heights.shape == (len(_TABLE_CHECK_FRAMES),)
    for frame, height in zip(_TABLE_CHECK_FRAMES, heights, strict=True):
        moved = {"lower_arm_link": 3, "wrist_link": 4, "gripper_link": 5, "gripper_frame_link": 5}[frame]
        alone = URDFChainKinematics(_URDF_PATH, ARM_MOTOR_NAMES[:moved], target_frame=frame)
        assert height == pytest.approx(alone.fk(list(joints[:moved]))[2, 3], abs=1e-12), frame

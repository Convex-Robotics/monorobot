"""The two-arm SO-101 sets and LeKiwi take their arm limits from the vendored SO-101 URDF; the base caps are ours."""

from __future__ import annotations

import xml.etree.ElementTree as ElementTree
from pathlib import Path

import pytest

from monorobot.detect.types import ROBOT_TYPES
from monorobot.hal.adapters.hf_so101 import LeKiwiAdapter, SO101BimanualAdapter, SO101BimanualLeaderAdapter
from monorobot.hal.adapters.hf_so101.follower import _URDF_PATH, ARM_MOTOR_NAMES

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[2]
PIN = "7629d2ad9853d10fb903093a33ef6114099d97e5"
SLUGS = ("hf_so101_bimanual", "hf_so101_bimanual_leader", "lerobot_lekiwi")


def _urdf() -> tuple[list[float], list[float]]:
    limits = {}
    for joint in ElementTree.parse(_URDF_PATH).getroot().iter("joint"):
        limit = joint.find("limit")
        if joint.get("type") == "revolute" and limit is not None:
            limits[joint.get("name")] = (float(limit.get("lower")), float(limit.get("upper")))
    return [limits[n][0] for n in ARM_MOTOR_NAMES], [limits[n][1] for n in ARM_MOTOR_NAMES]


def test_each_arm_of_a_pair_has_the_urdfs_limits() -> None:
    lo, hi = _urdf()
    for cls in (SO101BimanualAdapter, SO101BimanualLeaderAdapter):
        caps = cls.CAPABILITIES
        assert caps["joint_limits_lo"] == lo + lo and caps["joint_limits_hi"] == hi + hi
    for side in ("left", "right"):
        assert SO101BimanualAdapter.CAPABILITIES["arms"][side] == {"joint_limits_lo": lo, "joint_limits_hi": hi}


def test_the_lekiwis_arm_has_the_urdfs_limits_and_the_base_our_caps() -> None:
    lo, hi = _urdf()
    caps = LeKiwiAdapter.CAPABILITIES
    assert (caps["joint_limits_lo"], caps["joint_limits_hi"]) == (lo, hi)
    assert (caps["max_base_speed_m_s"], caps["max_vyaw_rad_s"]) == (0.2, 1.0)


@pytest.mark.parametrize("slug", SLUGS)
def test_the_row_is_a_preview_naming_the_vendored_urdf_at_its_pin(slug: str) -> None:
    row = ROBOT_TYPES[slug]
    assert row.preview is True and row.tested_against
    assert "monorobot/hal/adapters/hf_so101/urdf/so101_new_calib.urdf" in row.limits_source
    assert PIN in row.limits_source and "TheRobotStudio/SO-ARM100" in row.limits_source


def test_the_notice_carries_the_urdf_pin_and_lerobots_lekiwi_numbers() -> None:
    notice = (REPO / "NOTICE").read_text(encoding="utf-8")
    assert f"Pinned:   {PIN}" in notice
    assert "LeRobot 0.6.1 LeKiwi" in notice and "lerobot/robots/lekiwi/lekiwi.py" in notice

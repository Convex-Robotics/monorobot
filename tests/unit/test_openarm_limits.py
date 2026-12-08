"""The OpenArm driver's limits equal its sources: the v2 URDF, the maker's vendored files and LeRobot's per-side
defaults, each read or copied here on its own."""

from __future__ import annotations

import hashlib
import math
import xml.etree.ElementTree as ElementTree
from pathlib import Path

import pytest
import yaml

from monorobot.detect.types import ROBOT_TYPES
from monorobot.hal.adapters.enactic_openarm import adapter as openarm
from monorobot.hal.capabilities import normalize_capabilities
from monorobot.hal.safety import RobotCapabilities, SafetyMonitor, SafetyViolation
from tests.robots.limits import ONE_DEGREE, read_urdf_limits

pytestmark = pytest.mark.unit

FOLDER = Path(openarm.__file__).parent / "description"
REPO = Path(__file__).resolve().parents[2]
DESCRIPTION_COMMIT = "8cc96e5f103463cb0142ff593e6d9cf08bafced8"
DRIVER_COMMIT = "5c73d835b31875057695f1b8688e0bf9c0bf87b0"
LEROBOT_COMMIT = "e6ffde60312365c5452c46189a26872483943154"

# LeRobot e6ffde60312365c5452c46189a26872483943154, src/lerobot/robots/openarm_follower/
# config_openarm_follower.py, RIGHT_ and LEFT_DEFAULT_JOINTS_LIMITS (degrees), joints 1 to 7.
LEROBOT_RIGHT = [(-75.0, 75.0), (-9.0, 90.0), (-85.0, 85.0), (0.0, 135.0), (-85.0, 85.0), (-40.0, 40.0), (-80.0, 80.0)]
LEROBOT_LEFT = [(-75.0, 75.0), (-90.0, 9.0), (-85.0, 85.0), (0.0, 135.0), (-85.0, 85.0), (-40.0, 40.0), (-80.0, 80.0)]


def _urdf(side: str) -> list[tuple[float, float]]:
    found = read_urdf_limits(FOLDER / "v2.urdf")
    return [found[f"openarm_{side}_joint{i}"] for i in range(1, 8)]


def _pedestal(side: str) -> list[tuple[float, float]]:
    data = yaml.safe_load((FOLDER / "openarm_pedestal_limits.yaml").read_text(encoding="utf-8"))
    return [(float(lo), float(hi)) for lo, hi in data["joint_limits"][f"{side}_arm"]]


def _by_hand(*sources: list[tuple[float, float]]) -> list[tuple[float, float]]:
    return [(max(lo for lo, _ in pairs), min(hi for _, hi in pairs)) for pairs in zip(*sources, strict=True)]


def _lerobot(side: str) -> list[tuple[float, float]]:
    table = LEROBOT_RIGHT if side == "right" else LEROBOT_LEFT
    return [(math.radians(lo), math.radians(hi)) for lo, hi in table]


@pytest.mark.parametrize("side", ["right", "left"])
def test_each_source_is_what_the_driver_copied(side: str) -> None:
    assert list(openarm.URDF_RAD[side]) == _urdf(side)
    assert list(openarm.PEDESTAL_RAD[side]) == _pedestal(side)[:7]
    assert [tuple(map(math.radians, pair)) for pair in openarm.LEROBOT_DEG[side]] == _lerobot(side)


def test_the_arm_s_own_limit_file_is_the_urdf_s_right_arm() -> None:
    data = yaml.safe_load((FOLDER / "joint_limits.yaml").read_text(encoding="utf-8"))
    assert [(float(data[f"joint{i}"]["limit"]["lower"]), float(data[f"joint{i}"]["limit"]["upper"]))
            for i in range(1, 8)] == _urdf("right")


@pytest.mark.parametrize("side", ["right", "left"])
def test_the_limits_are_the_tighter_of_the_three(side: str) -> None:
    expected = _by_hand(_urdf(side), _pedestal(side)[:7], _lerobot(side))
    assert list(openarm.LIMITS_RAD[side]) == expected
    caps = normalize_capabilities(openarm.capabilities(side))
    assert caps["joint_limits_lo"] == [lo for lo, _ in expected]
    assert caps["joint_limits_hi"] == [hi for _, hi in expected]


def test_joint_2_is_lerobot_s_range_on_each_side() -> None:
    assert openarm.LIMITS_RAD["right"][1] == pytest.approx((-0.15708, 1.5708), abs=1e-5)
    assert openarm.LIMITS_RAD["left"][1] == pytest.approx((-1.5708, 0.15708), abs=1e-5)


@pytest.mark.parametrize("side", ["right", "left"])
def test_the_gripper_is_the_tighter_of_the_finger_and_the_pedestal_joint8(side: str) -> None:
    finger = read_urdf_limits(FOLDER / "v2.urdf")[f"openarm_{side}_finger_joint1"]
    joint8 = _pedestal(side)[7]
    assert openarm.GRIPPER_RAD[side] == (max(finger[0], joint8[0]), min(finger[1], joint8[1]))
    pinch = yaml.safe_load((FOLDER / "pinch_gripper_joint_limits.yaml").read_text(encoding="utf-8"))
    assert (pinch["joint1"]["limit"]["lower"], pinch["joint1"]["limit"]["upper"]) == read_urdf_limits(
        FOLDER / "v2.urdf")["openarm_right_finger_joint1"]


@pytest.mark.parametrize("side", ["right", "left"])
def test_one_degree_past_each_bound_is_refused(side: str) -> None:
    monitor = SafetyMonitor(RobotCapabilities.from_dict(openarm.capabilities(side)))
    limits = openarm.LIMITS_RAD[side]
    middle = [(lo + hi) / 2 for lo, hi in limits]
    monitor.validate("move_joints", {"joints": middle})
    for i, (lo, hi) in enumerate(limits):
        for past in (lo - ONE_DEGREE, hi + ONE_DEGREE):
            target = list(middle)
            target[i] = past
            with pytest.raises(SafetyViolation, match=f"Joint {i}"):
                monitor.validate("move_joints", {"joints": target})


def test_the_pair_declares_each_arm_left_then_right() -> None:
    caps = openarm.pair_capabilities()
    assert caps["arms"]["left"]["joint_limits_lo"] == [lo for lo, _ in openarm.LIMITS_RAD["left"]]
    assert caps["arms"]["right"]["joint_limits_hi"] == [hi for _, hi in openarm.LIMITS_RAD["right"]]
    assert caps["joint_limits_lo"] == caps["arms"]["left"]["joint_limits_lo"] + caps["arms"]["right"]["joint_limits_lo"]


def test_the_rest_pose_is_inside_both_sides_limits() -> None:
    for side in ("right", "left"):
        for value, (lo, hi) in zip(openarm.REST_RAD, openarm.LIMITS_RAD[side], strict=True):
            assert lo <= value <= hi
    assert openarm.REST_RAD[3] == 0.05 and openarm.LIMITS_RAD["right"][3][0] == 0.0


def test_the_reach_is_the_chain_s_length() -> None:
    root = ElementTree.parse(FOLDER / "v2.urdf").getroot()
    lengths = []
    for joint in root.findall("joint"):
        if joint.get("name") in [f"openarm_right_joint{i}" for i in range(1, 8)]:
            xyz = [float(v) for v in joint.find("origin").get("xyz").split()]
            lengths.append(math.sqrt(sum(v * v for v in xyz)))
    assert openarm.MAX_REACH_M == pytest.approx(sum(lengths), abs=1e-4)


def test_the_files_are_the_copied_ones_and_the_urdf_has_no_shapes() -> None:
    lines = (FOLDER / "SOURCE.txt").read_text(encoding="utf-8").splitlines()
    text = "\n".join(lines)
    assert DESCRIPTION_COMMIT in text and DRIVER_COMMIT in text and LEROBOT_COMMIT in text
    sums = {parts[0]: parts[1] for parts in (line.split() for line in lines) if len(parts) == 2 and len(parts[1]) == 64}
    assert sorted(sums) == sorted(["joint_limits.yaml", "pinch_gripper_joint_limits.yaml",
                                   "openarm_pedestal_limits.yaml", "LICENSE", "v2.urdf"])
    for name, digest in sums.items():
        assert hashlib.sha256((FOLDER / name).read_bytes()).hexdigest() == digest, name
    urdf = (FOLDER / "v2.urdf").read_text(encoding="utf-8")
    for word in ("<mesh", "<visual", "<collision"):
        assert word not in urdf


def test_the_licence_and_notices_are_there() -> None:
    licence = (FOLDER / "LICENSE").read_text(encoding="utf-8")
    assert "Apache License" in licence and "Version 2.0, January 2004" in licence
    assert "Copyright 2026 Enactic, Inc." in (FOLDER / "NOTICE").read_text(encoding="utf-8")
    notice = (REPO / "NOTICE").read_text(encoding="utf-8")
    assert "Vendored: monorobot/hal/adapters/enactic_openarm/description/" in notice
    assert f"Pinned:   {DESCRIPTION_COMMIT}" in notice
    assert "26b266ae90c36ead9f84dcba2d747c4762a94c18" in notice and LEROBOT_COMMIT in notice


@pytest.mark.parametrize("slug", ["enactic_openarm", "enactic_openarm_bimanual", "enactic_openarm_leader",
                                  "enactic_openarm_bimanual_leader"])
def test_each_row_names_its_source(slug: str) -> None:
    row = ROBOT_TYPES[slug]
    assert row.preview is True
    assert row.tested_against == ("a stand-in for the Damiao motors' CAN messages, written from the maker's "
                                  "openarm_can library")
    assert row.limits_source is not None
    for commit in (DESCRIPTION_COMMIT, DRIVER_COMMIT, LEROBOT_COMMIT):
        assert commit in row.limits_source
    assert (row.macos, row.linux, row.connect, row.extra, row.maker) == ("no", "by_hand", "can", "enactic_openarm",
                                                                         "Enactic")
    assert row.add_by_hand == ()
    assert row.stop_effect == ("released" if row.role == "leader" else "holds")
    assert len(row.joints) == (14 if "bimanual" in slug else 7)

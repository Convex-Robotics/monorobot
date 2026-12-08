"""The Elephant Robotics driver's limits are the tightest of three sources, 0.5 degree inside each end.

The sources: the maker's URDFs, pymycobot 4.0.7's ``robot_info.py`` and the maker's product parameters pages.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import pytest

from monorobot.detect.types import ROBOT_TYPES
from monorobot.hal.adapters.elephant_mycobot import adapter as elephant
from monorobot.hal.capabilities import normalize_capabilities
from tests.robots.limits import assert_each_limit_is_refused, read_urdf_limits

pytestmark = pytest.mark.unit

FOLDER = Path(elephant.__file__).parent / "description"
REPO = Path(elephant.__file__).parents[4]
COMMIT = "c0d6fbe8f7d9b18b46a9fcb0b041e5bc2d66196b"
WHEEL = "cbcde96238af4a1a30a6ee38ba584164ea8aae00340c5afc0e7e811366d4adc4"
SLUGS = sorted(elephant.ADAPTERS)
COBOT = ["joint2_to_joint1", "joint3_to_joint2", "joint4_to_joint3", "joint5_to_joint4", "joint6_to_joint5",
         "joint6output_to_joint6"]
MECHARM = ["joint1_to_base", "joint2_to_joint1", "joint3_to_joint2", "joint4_to_joint3", "joint5_to_joint4",
           "joint6_to_joint5"]
URDFS = {
    "elephant_mycobot_280": ("mycobot_280_m5.urdf", COBOT),
    "elephant_mycobot_320": ("new_mycobot_pro_320_m5_2022.urdf", COBOT),
    "elephant_mecharm_270": ("mecharm_270_m5.urdf", MECHARM),
}
# pymycobot 4.0.7 pymycobot/robot_info.py, angles_min and angles_max of MyCobot280, MyCobot320 and MechArm270.
LIBRARY = {
    "elephant_mycobot_280": ([-168, -140, -150, -150, -155, -180], [168, 140, 150, 150, 160, 180]),
    "elephant_mycobot_320": ([-168, -135, -145, -145, -168, -180], [168, 135, 145, 145, 168, 180]),
    "elephant_mecharm_270": ([-160, -75, -175, -155, -115, -180], [160, 120, 65, 155, 115, 180]),
}
# The maker's product parameters pages (degrees); the mechArm 270's gives no limit for joint 6.
PAGE = {
    "elephant_mycobot_280": ([-165] * 5 + [-175], [165] * 5 + [175]),
    "elephant_mycobot_320": ([-165] * 5 + [-175], [165] * 5 + [175]),
    "elephant_mecharm_270": ([-160, -85, -180, -160, -100, -math.inf], [160, 90, 45, 160, 100, math.inf]),
}
# The table the driver was built to, in degrees: the tightest of the three, rounded.
TABLE = {
    "elephant_mycobot_280": [(-165, 165), (-140, 140), (-150, 150), (-150, 150), (-155, 160), (-175, 175)],
    "elephant_mycobot_320": [(-165, 165), (-134.6, 134.6), (-145, 145), (-145, 145), (-165, 165), (-175, 175)],
    "elephant_mecharm_270": [(-160, 160), (-75, 90), (-175, 45), (-155, 155), (-100, 100), (-180, 180)],
}
MARGIN = math.radians(0.5)


def _caps(slug: str) -> list[tuple[float, float]]:
    caps = normalize_capabilities(elephant.ADAPTERS[slug].CAPABILITIES)
    return list(zip(caps["joint_limits_lo"], caps["joint_limits_hi"], strict=True))


def _tightest(slug: str) -> list[tuple[float, float]]:
    name, joints = URDFS[slug]
    urdf = read_urdf_limits(FOLDER / name)
    out = []
    for i, joint in enumerate(joints):
        lows = [urdf[joint][0], math.radians(LIBRARY[slug][0][i]), math.radians(PAGE[slug][0][i])]
        highs = [urdf[joint][1], math.radians(LIBRARY[slug][1][i]), math.radians(PAGE[slug][1][i])]
        out.append((max(lows), min(highs)))
    return out


@pytest.mark.parametrize("slug", SLUGS)
def test_the_limits_are_the_tightest_source_half_a_degree_inside(slug: str) -> None:
    for i, ((lo, hi), (s_lo, s_hi)) in enumerate(zip(_caps(slug), _tightest(slug), strict=True)):
        assert lo == pytest.approx(s_lo + MARGIN, abs=1e-12), f"{slug} joint {i + 1} lower"
        assert hi == pytest.approx(s_hi - MARGIN, abs=1e-12), f"{slug} joint {i + 1} upper"


@pytest.mark.parametrize("slug", SLUGS)
def test_the_tightest_source_is_the_table_within_a_tenth_of_a_degree(slug: str) -> None:
    # The URDFs give radians to four or five places, so a few of their ends sit a hair inside the round number.
    for i, ((lo, hi), (t_lo, t_hi)) in enumerate(zip(_tightest(slug), TABLE[slug], strict=True)):
        assert math.degrees(lo) == pytest.approx(t_lo, abs=0.1), f"{slug} joint {i + 1}"
        assert math.degrees(hi) == pytest.approx(t_hi, abs=0.1), f"{slug} joint {i + 1}"


@pytest.mark.parametrize("slug", SLUGS)
def test_each_limit_is_inside_every_source(slug: str) -> None:
    name, joints = URDFS[slug]
    urdf = read_urdf_limits(FOLDER / name)
    for i, (lo, hi) in enumerate(_caps(slug)):
        assert lo > urdf[joints[i]][0] and hi < urdf[joints[i]][1]
        assert math.degrees(lo) > LIBRARY[slug][0][i] and math.degrees(hi) < LIBRARY[slug][1][i]
        assert math.degrees(lo) > PAGE[slug][0][i] and math.degrees(hi) < PAGE[slug][1][i]


@pytest.mark.parametrize("slug", SLUGS)
def test_one_degree_past_each_limit_is_refused(slug: str) -> None:
    middle = [(lo + hi) / 2 for lo, hi in _caps(slug)]
    assert_each_limit_is_refused(elephant.ADAPTERS[slug], middle)


def test_the_speed_map_is_the_one_written_down() -> None:
    # 280: the URDF's joint velocity; 270: the maker's page; 320: our number.
    urdf = FOLDER / "mycobot_280_m5.urdf"
    import xml.etree.ElementTree as ElementTree

    velocities = {float(j.find("limit").get("velocity")) for j in ElementTree.parse(urdf).getroot().findall("joint")
                  if j.get("type") == "revolute"}
    assert velocities == {2.792526803190927}
    assert elephant.MODELS["elephant_mycobot_280"].top_deg_s == pytest.approx(math.degrees(2.792526803190927), abs=0.01)
    assert elephant.MODELS["elephant_mecharm_270"].top_deg_s == 120.0
    assert elephant.MODELS["elephant_mycobot_320"].top_deg_s == 120.0


@pytest.mark.parametrize("slug", SLUGS)
def test_the_reach_is_the_chain_s_length(slug: str) -> None:
    import xml.etree.ElementTree as ElementTree

    name, joints = URDFS[slug]
    total = 0.0
    for joint in ElementTree.parse(FOLDER / name).getroot().findall("joint"):
        if joint.get("name") in joints:
            total += math.dist((0, 0, 0), [float(v) for v in joint.find("origin").get("xyz").split()])
    assert elephant.ADAPTERS[slug].CAPABILITIES["max_reach_m"] == pytest.approx(total, abs=1e-4)


@pytest.mark.parametrize("slug", SLUGS)
def test_the_row_names_its_sources_and_its_joints(slug: str) -> None:
    row = ROBOT_TYPES[slug]
    assert row.preview is True
    assert row.tested_against == "a stand-in for the arm's serial commands, written from pymycobot 4.0.7"
    assert row.joints == tuple(f"joint{i}" for i in range(1, 7))
    assert row.stop_effect == "holds" and row.connect == "usb" and row.add_by_hand == ("usb",)
    assert row.capabilities == ("arm",) and row.usb_ids == ()
    assert row.macos == row.linux == "by_hand" and row.role == "follower" and row.extra == ""
    source = row.limits_source or ""
    assert "pymycobot 4.0.7 robot_info.py" in source and COMMIT in source and URDFS[slug][0] in source
    assert "product parameters page" in source and "tightest" in source


def test_the_files_are_the_copied_ones_and_the_urdfs_have_no_shapes() -> None:
    lines = (FOLDER / "SOURCE.txt").read_text(encoding="utf-8").splitlines()
    text = "\n".join(lines)
    assert COMMIT in text and WHEEL in text and "notes" not in text
    here = text.split("SHA-256 of each file here:", 1)[1].split("\n\n", 1)[0]
    sums = {parts[0]: parts[1] for parts in (line.split() for line in here.splitlines()) if len(parts) == 2}
    assert sorted(sums) == sorted(["LICENSE", *(name for name, _ in URDFS.values())])
    for name, digest in sums.items():
        assert hashlib.sha256((FOLDER / name).read_bytes()).hexdigest() == digest, name
    for name, _ in URDFS.values():
        urdf = (FOLDER / name).read_text(encoding="utf-8")
        for word in ("<mesh", "<visual", "<collision"):
            assert word not in urdf, name
    assert sorted(p.name for p in FOLDER.iterdir()) == sorted(["LICENSE", "SOURCE.txt",
                                                               *(name for name, _ in URDFS.values())])


def test_the_licence_and_the_notice_are_there() -> None:
    licence = (FOLDER / "LICENSE").read_text(encoding="utf-8")
    assert licence.startswith("BSD 3-Clause License") and "Copyright (c) 2023, [fullname]" in licence
    notice = (REPO / "NOTICE").read_text(encoding="utf-8")
    assert "Vendored: monorobot/hal/adapters/elephant_mycobot/description/" in notice
    assert f"Pinned:   {COMMIT}" in notice
    assert "[fullname]" in notice
    assert "Copyright () 2020 Elephant Robotics" in notice and WHEEL in notice

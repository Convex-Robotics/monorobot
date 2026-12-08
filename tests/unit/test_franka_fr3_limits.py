"""The FR3 driver's limits against the maker's page and the vendored description files."""

from __future__ import annotations

import hashlib
import importlib.util
import math
import sys
from pathlib import Path

import pytest
import yaml

from monorobot.detect.types import ROBOT_TYPES
from monorobot.hal.adapters.franka import adapter as franka
from monorobot.hal.capabilities import normalize_capabilities
from tests.robots.limits import assert_each_limit_is_refused, assert_limits_equal_urdf, read_urdf_limits
from tests.robots.urdf_chain import UrdfChain

pytestmark = pytest.mark.unit

FOLDER = Path(franka.__file__).parent / "description"
URDF = FOLDER / "fr3.urdf"
COMMIT = "7aeeddc449edf8d62b594f9e36a81da53e7796f9"
PAGE = "https://frankarobotics.github.io/docs/robot_specifications.html"
REPO = Path(__file__).resolve().parents[2]
URDF_JOINTS = [f"fr3_joint{i}" for i in range(1, 8)]

# Copied from the maker's page (read 2026-11-11), "Limits for Franka Research 3 (FR3)", joint-space limits.
PAGE_Q_MAX = (2.9007, 1.8361, 2.9007, -0.1169, 2.8763, 4.6216, 3.0508)
PAGE_Q_MIN = (-2.9007, -1.8361, -2.9007, -3.0770, -2.8763, 0.4398, -3.0508)
PAGE_DQ_MAX = (2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26)
# The same page, "Suggested rectangular position-velocity limits".
PAGE_RECT_Q_MAX = (2.3476, 1.5454, 2.4937, -0.4226, 2.5100, 4.2841, 2.7045)
PAGE_RECT_Q_MIN = (-2.3476, -1.5454, -2.4937, -2.7714, -2.5100, 0.7773, -2.7045)
PAGE_RECT_DQ_MAX = (2, 1, 1.5, 1.25, 3, 1.5, 3)


def _yaml(name: str) -> dict:
    return yaml.safe_load((FOLDER / name).read_text(encoding="utf-8"))


def test_the_table_is_the_maker_s_page() -> None:
    assert franka.FR3_TABLE_RAD == tuple(zip(PAGE_Q_MIN, PAGE_Q_MAX, strict=True))
    assert franka.FR3_TABLE_SPEEDS_RAD_S == PAGE_DQ_MAX


def test_the_rectangular_set_is_the_maker_s_page() -> None:
    assert franka.RECTANGLE_RAD == tuple(zip(PAGE_RECT_Q_MIN, PAGE_RECT_Q_MAX, strict=True))
    assert franka.RECTANGLE_SPEEDS_RAD_S == tuple(float(v) for v in PAGE_RECT_DQ_MAX)


def test_the_table_is_the_description_s_joint_limits_file() -> None:
    limits = _yaml("joint_limits.yaml")
    assert list(limits) == [f"joint{i}" for i in range(1, 8)]
    for i, name in enumerate(limits):
        entry = limits[name]["limit"]
        assert (entry["lower"], entry["upper"]) == franka.FR3_TABLE_RAD[i], name
        assert entry["velocity"] == franka.FR3_TABLE_SPEEDS_RAD_S[i], name


def test_the_table_is_the_urdf_s() -> None:
    source = read_urdf_limits(URDF)
    assert [source[name] for name in URDF_JOINTS] == list(franka.FR3_TABLE_RAD)


def test_the_driver_declares_the_tighter_of_the_two_joint_by_joint() -> None:
    expected = tuple((max(a_lo, b_lo), min(a_hi, b_hi)) for (a_lo, a_hi), (b_lo, b_hi)
                     in zip(franka.FR3_TABLE_RAD, franka.RECTANGLE_RAD, strict=True))
    assert franka.JOINT_LIMITS_RAD == expected
    # On the FR3 the rectangular set lies inside the table on every joint, so it is what the driver declares.
    assert franka.JOINT_LIMITS_RAD == franka.RECTANGLE_RAD
    assert franka.JOINT_SPEEDS_RAD_S == tuple(min(a, b) for a, b in zip(PAGE_DQ_MAX, PAGE_RECT_DQ_MAX, strict=True))
    assert_limits_equal_urdf(franka.FrankaFR3Adapter.CAPABILITIES, URDF, URDF_JOINTS,
                             tighter=dict(zip(URDF_JOINTS, franka.RECTANGLE_RAD, strict=True)))
    caps = normalize_capabilities(franka.FrankaFR3Adapter.CAPABILITIES)
    assert caps["dof"] == 7 and caps["has_gripper"] is True
    assert caps["extras"]["joint_speed_rad_s"] == list(franka.JOINT_SPEEDS_RAD_S)


def test_one_degree_past_each_limit_is_refused() -> None:
    assert_each_limit_is_refused(franka.FrankaFR3Adapter, list(franka.HOME_RAD))


def test_home_is_inside_the_limits() -> None:
    for value, (lo, hi) in zip(franka.HOME_RAD, franka.JOINT_LIMITS_RAD, strict=True):
        assert lo < value < hi


def test_the_hand_opens_to_twice_a_finger_s_travel() -> None:
    source = read_urdf_limits(URDF)
    assert source["fr3_finger_joint1"] == source["fr3_finger_joint2"] == (0.0, 0.04)
    assert franka.GRIPPER_WIDTH_M == pytest.approx(2 * 0.04)


def test_the_reach_bounds_the_tcp_from_the_base() -> None:
    kinematics = _yaml("kinematics.yaml")
    offsets = [math.dist((0, 0, 0), (k["kinematic"]["x"], k["kinematic"]["y"], k["kinematic"]["z"]))
               for k in kinematics.values()]
    hand = UrdfChain(URDF).transform("fr3_hand_tcp")[:3, 3] - UrdfChain(URDF).transform("fr3_link8")[:3, 3]
    total = sum(offsets) + float(abs(hand).sum())
    assert total <= franka.MAX_REACH_M < total + 0.01
    chain = UrdfChain(URDF)
    angles = dict(zip(URDF_JOINTS, franka.HOME_RAD, strict=True))
    assert float(math.dist((0, 0, 0), chain.position("fr3_hand_tcp", angles))) < franka.MAX_REACH_M


def test_the_files_are_the_downloaded_ones() -> None:
    lines = (FOLDER / "SOURCE.txt").read_text(encoding="utf-8").splitlines()
    assert any(COMMIT in line for line in lines)
    sums = {}
    for line in lines:
        parts = line.split()
        if len(parts) == 2 and len(parts[1]) == 64:
            sums[parts[0]] = parts[1]
    assert sorted(sums) == sorted(["joint_limits.yaml", "kinematics.yaml", "fr3.urdf.xacro", "franka_arm.xacro",
                                   "franka_hand.xacro", "LICENSE", "NOTICE"])
    for name, digest in sums.items():
        assert hashlib.sha256((FOLDER / name).read_bytes()).hexdigest() == digest, name


def _derive_script():
    spec = importlib.util.spec_from_file_location("derive_fr3_urdf", REPO / "scripts" / "derive_fr3_urdf.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["derive_fr3_urdf"] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.source_tree
def test_the_urdf_is_what_the_script_writes_and_holds_no_mesh() -> None:
    text = URDF.read_text(encoding="utf-8")
    assert _derive_script().derive() == text
    for word in ("<mesh", "<visual", "<collision", "<inertial", "<dynamics"):
        assert word not in text
    assert COMMIT in text


def test_the_licence_and_the_maker_s_notice_are_beside_the_files() -> None:
    licence = (FOLDER / "LICENSE").read_text(encoding="utf-8")
    assert "Apache License" in licence and "Version 2.0, January 2004" in licence
    assert "Copyright 2023 Franka Robotics GmbH" in (FOLDER / "NOTICE").read_text(encoding="utf-8")


def test_notice_attributes_the_description() -> None:
    notice = (REPO / "NOTICE").read_text(encoding="utf-8")
    assert "Vendored: monorobot/hal/adapters/franka/description/" in notice
    assert f"Pinned:   {COMMIT}" in notice
    assert "Copyright 2023 Franka Robotics GmbH" in notice


def test_the_row_names_its_source() -> None:
    row = ROBOT_TYPES["franka_fr3"]
    assert row.preview is True
    assert row.tested_against == "a stand-in for franky-control 2.0.0"
    assert row.limits_source is not None
    assert PAGE in row.limits_source and COMMIT in row.limits_source and "rectangular" in row.limits_source
    assert row.joints == franka.JOINT_NAMES
    assert row.stop_effect == "stops" and row.capabilities == ("arm", "gripper")
    assert (row.macos, row.linux, row.extra) == ("no", "by_hand", "franka")
    assert row.add_by_hand == ("address",) and row.address_kwargs == ("host",) and row.default_net_port is None


def test_notice_states_franky_s_licence_as_its_source_does() -> None:
    notice = (REPO / "NOTICE").read_text(encoding="utf-8")
    entry = notice[notice.index("franky-control 2.0.0"):]
    assert entry.startswith("franky-control 2.0.0 (MIT License, Copyright (c) 2019-2026 Tim Schneider, Nick Walker, "
                            "and Lars Berscheid)")
    assert "installed as its own package, never bundled" in entry.split("\n\n")[0]

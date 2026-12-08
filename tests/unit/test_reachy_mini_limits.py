"""The Reachy Mini driver's limits equal its sources: the vendored joints file, read here with the kit's own parser,
and the maker's numbers the SOURCE file cites."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import pytest

from monorobot.detect.types import ROBOT_TYPES
from monorobot.hal.adapters.pollen_reachy_mini import adapter as reachy
from monorobot.hal.base import HEAD_POSE_KEYS, HEAD_RANGES
from tests.robots.limits import read_urdf_limits

pytestmark = pytest.mark.unit

FOLDER = reachy.URDF_PATH.parent
WHEEL_SHA256 = "7fc5fb12d209d59ee053590ac43f13ee712c9906793b00f733bef67f554f77b9"
MOTOR_JOINTS = ("yaw_body", "stewart_1", "stewart_2", "stewart_3", "stewart_4", "stewart_5", "stewart_6",
                "right_antenna", "left_antenna")


def test_body_yaw_and_antennas_equal_the_urdf() -> None:
    source = read_urdf_limits(reachy.URDF_PATH)
    assert tuple(source) == MOTOR_JOINTS
    assert tuple(reachy.HEAD_LIMITS["body_yaw"]) == source["yaw_body"] == (-2.79253, 2.79253)
    assert source["right_antenna"] == source["left_antenna"] == (-math.pi, math.pi)
    assert tuple(reachy.HEAD_LIMITS["antenna"]) == source["right_antenna"]


def test_the_body_yaw_is_the_solvers_160_degrees() -> None:
    # The daemon's solver bounds the body to np.deg2rad(160); the URDF writes it to five decimals.
    assert reachy.HEAD_LIMITS["body_yaw"][1] == pytest.approx(math.radians(160.0), abs=1e-5)


def test_head_angles_are_the_makers_numbers() -> None:
    assert reachy.HEAD_LIMITS["roll"] == reachy.HEAD_LIMITS["pitch"] == [-math.radians(40.0), math.radians(40.0)]
    assert reachy.HEAD_LIMITS["yaw"] == [-math.radians(65.0), math.radians(65.0)]


def test_every_head_range_is_declared_and_the_row_names_the_pose() -> None:
    caps = reachy.ReachyMiniAdapter.CAPABILITIES
    assert set(caps["head"]) == set(HEAD_RANGES)
    assert caps["dof"] == len(HEAD_POSE_KEYS)
    row = ROBOT_TYPES["pollen_reachy_mini"]
    assert row.joints == HEAD_POSE_KEYS
    assert row.kind == "head" and row.capabilities == ("head",) and row.stop_effect == "stops"
    assert row.preview is True and row.tested_against == "a stand-in for the Reachy Mini daemon"
    assert WHEEL_SHA256 in row.limits_source and "1.14.0" in row.limits_source


def test_the_files_are_the_written_ones() -> None:
    lines = (FOLDER / "SOURCE.txt").read_text(encoding="utf-8").splitlines()
    assert any(WHEEL_SHA256 in line for line in lines)
    here = lines.index("SHA-256 of each file here:")
    sums = dict(line.split() for line in lines[here + 1:here + 3])
    assert set(sums) == {"reachy_mini_joints.urdf", "LICENSE"}
    for name, digest in sums.items():
        assert hashlib.sha256((FOLDER / name).read_bytes()).hexdigest() == digest, name


def test_the_licence_is_apache_and_beside_the_files() -> None:
    text = (FOLDER / "LICENSE").read_text(encoding="utf-8")
    assert "Apache License" in text and "Version 2.0, January 2004" in text
    assert "Copyright 2025 Pollen Robotics" in text


def test_the_joints_file_holds_no_mesh() -> None:
    text = reachy.URDF_PATH.read_text(encoding="utf-8")
    assert "<mesh" not in text and "<visual" not in text and "<collision" not in text


def test_notice_names_the_vendored_folder() -> None:
    package = Path(reachy.__file__).parents[4]
    notice = (package / "NOTICE").read_text(encoding="utf-8")
    assert "Vendored: monorobot/hal/adapters/pollen_reachy_mini/description/" in notice
    assert WHEEL_SHA256 in notice

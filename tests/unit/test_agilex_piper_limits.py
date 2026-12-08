"""The AgileX driver's declared limits equal their sources: the maker's Piper URDF, read here on its own, and the
maker's SDK presets, written here as the numbers the sources give.

The URDF ships beside the driver, so its rows check against the file itself. pyAgxArm is LGPL-3.0 and cannot be
vendored, so the rows of the Piper H, Piper L, Piper X and NERO check against numbers copied by hand from its pinned
source (file and lines at each table below): they catch a slip between the source and the driver, read twice."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import pytest

from monorobot.detect.types import ROBOT_TYPES
from monorobot.hal.adapters.agilex_piper import adapter as agx
from monorobot.hal.capabilities import normalize_capabilities
from tests.robots.limits import assert_each_limit_is_refused, assert_limits_equal_urdf, read_urdf_limits

pytestmark = pytest.mark.unit

FOLDER = Path(agx.__file__).parent / "urdf"
URDF = FOLDER / "piper_description.urdf"
URDF_COMMIT = "017ffefa64511bc6325bd77ddc4e16065c152051"
PIPER_JOINTS = [f"joint{i}" for i in range(1, 7)]

# piper_sdk 0.6.2, piper_param/piper_param_manager.py:29-34 (radians).
PIPER_SDK = {"joint1": (-2.6179, 2.6179), "joint2": (0.0, 3.14), "joint3": (-2.967, 0.0),
             "joint4": (-1.745, 1.745), "joint5": (-1.22, 1.22), "joint6": (-2.09439, 2.09439)}


def _deg(*pairs: tuple[float, float]) -> list[tuple[float, float]]:
    return [(math.radians(lo), math.radians(hi)) for lo, hi in pairs]


# pyAgxArm 1.0.0's presets in degrees: pyAgxArm/api/constants.py:77-119 (ROBOT_JOINT_LIMIT_PRESET_DEG), commit
# d90e234ba8e408cfa964b38aa9120b3131fc9f85 of https://github.com/agilexrobotics/pyAgxArm, read 2026-11-11.
PYAGXARM_DEG = {
    "agilex_piper": [(-150, 150), (0, 180), (-170, 0), (-100, 100), (-70, 70), (-170, 170)],
    "agilex_piper_h": [(-150, 150), (0, 180), (-170, 0), (-135, 135), (-89.5, 89.5), (-170, 170)],
    "agilex_piper_l": [(-150, 150), (0, 180), (-170, 0), (-127, 127), (-89.5, 89.5), (-170, 170)],
    "agilex_piper_x": [(-150, 150), (0, 180), (-170, 0), (-89, 89), (-89, 89), (-170, 170)],
    "agilex_nero": [(-155, 155), (-100, 100), (-158, 158), (-58, 123), (-158, 158), (-42, 50), (-90, 90)],
}


def _flat(pairs: list[tuple[float, float]]) -> list[float]:
    return [v for pair in pairs for v in pair]


def _caps(slug: str) -> list[tuple[float, float]]:
    caps = normalize_capabilities(agx.ADAPTERS[slug].CAPABILITIES)
    return list(zip(caps["joint_limits_lo"], caps["joint_limits_hi"], strict=True))


def test_the_piper_s_limits_are_the_urdf_s_or_the_sdk_s_tighter_ones() -> None:
    source = read_urdf_limits(URDF)
    tighter = {name: PIPER_SDK[name] for name in PIPER_JOINTS
               if PIPER_SDK[name][0] > source[name][0] or PIPER_SDK[name][1] < source[name][1]}
    assert sorted(tighter) == ["joint1", "joint6"]
    assert_limits_equal_urdf(agx.PiperAdapter.CAPABILITIES, URDF, PIPER_JOINTS, tighter=tighter)


def test_the_urdf_s_joint_6_is_120_degrees_and_the_newer_sdk_s_170() -> None:
    assert read_urdf_limits(URDF)["joint6"] == (-2.0944, 2.0944)
    assert _caps("agilex_piper")[5] == (-2.09439, 2.09439)
    assert math.degrees(_caps("agilex_piper")[5][1]) == pytest.approx(120.0, abs=0.01)


@pytest.mark.parametrize("slug", sorted(agx.ADAPTERS))
def test_every_limit_is_inside_the_sdk_preset(slug: str) -> None:
    for i, ((lo, hi), (p_lo, p_hi)) in enumerate(zip(_caps(slug), _deg(*PYAGXARM_DEG[slug]), strict=True)):
        assert lo >= p_lo - 1e-6 and hi <= p_hi + 1e-6, f"{slug} joint {i + 1}"


@pytest.mark.parametrize("slug", ["agilex_piper_h", "agilex_piper_l", "agilex_piper_x"])
def test_the_other_pipers_are_the_presets(slug: str) -> None:
    assert _flat(_caps(slug)) == pytest.approx(_flat(_deg(*PYAGXARM_DEG[slug])), abs=1e-6)


def test_nero_is_the_tighter_of_its_document_and_its_presets() -> None:
    document = [(-2.705261, 2.705261), (-1.745330, 1.745330), (-2.757621, 2.757621), (-1.012291, 2.146755),
                (-2.757621, 2.757621), (-0.733039, 0.959932), (-1.570797, 1.570797)]   # nero_api.md:196-202
    caps = _caps("agilex_nero")
    assert caps[:5] == document[:5] and caps[6] == document[6]
    assert caps[5] == (-0.733039, pytest.approx(math.radians(50.0), abs=1e-6))
    assert _flat(caps) == pytest.approx(_flat(_deg(*PYAGXARM_DEG["agilex_nero"])), abs=2e-6)


@pytest.mark.parametrize("slug", sorted(agx.ADAPTERS))
def test_one_degree_past_each_limit_is_refused(slug: str) -> None:
    middle = [(lo + hi) / 2 for lo, hi in _caps(slug)]
    assert_each_limit_is_refused(agx.ADAPTERS[slug], middle)


@pytest.mark.parametrize("slug", sorted(agx.ADAPTERS))
def test_the_row_names_its_source_and_its_joints(slug: str) -> None:
    row = ROBOT_TYPES[slug]
    model = agx.MODELS[slug]
    assert row.preview is True and row.limits_source and row.tested_against
    assert row.joints == model.joint_names
    assert row.stop_effect == "settles" and row.connect == "can" and row.add_by_hand == ()
    assert row.capabilities == (("arm", "gripper") if model.has_gripper else ("arm",))
    if slug == "agilex_piper":
        assert URDF_COMMIT in row.limits_source and "piper_param_manager.py:29-34" in row.limits_source
    assert "pyAgxArm 1.0.0" in row.limits_source and "narrowed at connect" in row.limits_source
    assert "commit d90e234ba8e408cfa964b38aa9120b3131fc9f85" in row.limits_source


def test_the_files_are_the_downloaded_ones() -> None:
    text = (FOLDER / "SOURCE.txt").read_text(encoding="utf-8")
    assert URDF_COMMIT in text
    # Every source is one a reader can open: a pinned commit, never private notes.
    assert "d90e234ba8e408cfa964b38aa9120b3131fc9f85" in text and "notes" not in text
    assert hashlib.sha256(URDF.read_bytes()).hexdigest() in text
    assert hashlib.sha256((FOLDER / "LICENSE").read_bytes()).hexdigest() in text


def test_the_licence_is_beside_the_file_and_no_mesh_ships() -> None:
    assert "Permission is hereby granted, free of charge" in (FOLDER / "LICENSE").read_text(encoding="utf-8")
    assert sorted(p.name for p in FOLDER.iterdir()) == ["LICENSE", "SOURCE.txt", "piper_description.urdf"]


def test_notice_names_the_vendored_urdf_and_the_protocol_sources() -> None:
    notice = (Path(agx.__file__).parents[4] / "NOTICE").read_text(encoding="utf-8")
    assert "Vendored: monorobot/hal/adapters/agilex_piper/urdf/" in notice
    assert f"Pinned:   {URDF_COMMIT}" in notice
    assert "piper_sdk" in notice and "python-can" in notice

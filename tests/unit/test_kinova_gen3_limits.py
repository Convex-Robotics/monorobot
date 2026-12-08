"""The Gen3 driver's limits come from the maker's description files vendored beside the driver.

The endless joints are held to one turn, and each limit lies 0.02 rad inside its end.
"""

from __future__ import annotations

import hashlib
import math
import xml.etree.ElementTree as ElementTree
from pathlib import Path

import pytest
import yaml

from monorobot.detect.types import ROBOT_TYPES
from monorobot.hal.adapters.kinova_gen3 import adapter as kinova
from monorobot.hal.capabilities import normalize_capabilities
from tests.robots.limits import assert_each_limit_is_refused, read_urdf_limits

pytestmark = pytest.mark.unit

FOLDER = Path(kinova.__file__).parent / "description"
COMMIT = "b2aa46b29ae8fadd5b293c57e3500925c61eb8e8"
REPO = Path(__file__).resolve().parents[2]
XACRO = "{http://ros.org/wiki/xacro}"
MODELS = {"kinova_gen3_7dof": (kinova.GEN3_7DOF, kinova.KinovaGen3Adapter, "gen3_7dof"),
          "kinova_gen3_6dof": (kinova.GEN3_6DOF, kinova.KinovaGen3SixAdapter, "gen3_6dof")}


def _xacro_joints(folder: str) -> dict[str, ElementTree.Element]:
    root = ElementTree.parse(FOLDER / folder / "gen3_macro.xacro").getroot()
    found: dict[str, ElementTree.Element] = {}

    def walk(element: ElementTree.Element) -> None:
        for child in element:
            value = child.get("value", "")
            if child.tag == f"{XACRO}if" and ("use_external_cable" in value or "vision" in value):
                continue
            if child.tag == f"{XACRO}unless" and "sim_gazebo" in value:
                continue
            if child.tag == "joint" and child.find("parent") is not None:
                found[child.get("name", "").replace("${prefix}", "")] = child
            elif child.tag != "joint":
                walk(child)

    walk(root)
    return found


def _urdf_joints(folder: str) -> dict[str, ElementTree.Element]:
    root = ElementTree.parse(FOLDER / f"{folder}.urdf").getroot()
    return {j.get("name", ""): j for j in root.iter("joint")}


@pytest.mark.parametrize("slug", sorted(MODELS))
def test_the_urdf_is_the_maker_s_macro_with_one_turn_for_the_endless_joints(slug: str) -> None:
    model, _, folder = MODELS[slug]
    source = _xacro_joints(folder)
    written = _urdf_joints(folder)
    assert sorted(written) == sorted(set(source) - {"base_joint"})
    for name, joint in written.items():
        maker = source[name]
        for tag, attrs in (("origin", ("xyz", "rpy")), ("parent", ("link",)), ("child", ("link",))):
            for attr in attrs:
                expected = maker.find(tag).get(attr).replace("${prefix}", "")
                assert joint.find(tag).get(attr) == expected, f"{name} {tag} {attr}"
        if maker.get("type") == "continuous":
            assert joint.get("type") == "revolute"
            limit = joint.find("limit")
            assert (float(limit.get("lower")), float(limit.get("upper"))) == (-math.pi, math.pi)
        else:
            assert joint.get("type") == maker.get("type")
            if maker.find("limit") is not None:
                for attr in ("lower", "upper", "effort", "velocity"):
                    assert joint.find("limit").get(attr) == maker.find("limit").get(attr), f"{name} {attr}"
        if maker.get("type") != "fixed":
            assert joint.find("axis").get("xyz") == maker.find("axis").get("xyz")
    text = (FOLDER / f"{folder}.urdf").read_text(encoding="utf-8")
    for word in ("<mesh", "<visual", "<collision", "<inertial"):
        assert word not in text
    assert COMMIT in text


@pytest.mark.parametrize("slug", sorted(MODELS))
def test_the_joints_that_turn_without_end_are_the_maker_s(slug: str) -> None:
    model, _, folder = MODELS[slug]
    source = _xacro_joints(folder)
    continuous = tuple(i for i, name in enumerate(model.joint_names) if source[name].get("type") == "continuous")
    assert model.continuous == continuous
    assert continuous == ((0, 2, 4, 6) if model.dof == 7 else (0, 3, 5))


@pytest.mark.parametrize("slug", sorted(MODELS))
def test_the_bounds_are_the_urdf_s_and_the_limits_lie_0_02_inside(slug: str) -> None:
    model, cls, folder = MODELS[slug]
    source = read_urdf_limits(FOLDER / f"{folder}.urdf")
    assert [source[name] for name in model.joint_names] == list(model.bounds)
    # A joint that turns without end keeps its one turn, -pi to pi, with no margin: it has no end to keep off.
    expected = [(lo, hi) if i in model.continuous else (lo + 0.02, hi - 0.02)
                for i, (lo, hi) in enumerate(model.bounds)]
    caps = normalize_capabilities(cls.CAPABILITIES)
    assert caps["joint_limits_lo"] == pytest.approx([lo for lo, _ in expected], abs=1e-12)
    assert caps["joint_limits_hi"] == pytest.approx([hi for _, hi in expected], abs=1e-12)
    assert caps["dof"] == model.dof and caps["has_gripper"] is True


@pytest.mark.parametrize("slug", sorted(MODELS))
def test_the_speed_cap_is_half_the_maker_s_top_joint_speed(slug: str) -> None:
    model, cls, folder = MODELS[slug]
    limits = yaml.safe_load((FOLDER / folder / "joint_limits.yaml").read_text(encoding="utf-8"))
    assert limits["maximum_velocities"] == [kinova.JOINT_SPEED_LIMIT_RAD_S] * model.dof
    assert [n.replace("$(arg prefix)", "") for n in limits["joint_names"]] == list(model.joint_names)
    assert cls.CAPABILITIES["extras"]["joint_speed_rad_s"] == [kinova.JOINT_SPEED_LIMIT_RAD_S * 0.5] * model.dof


@pytest.mark.parametrize("slug", sorted(MODELS))
def test_one_degree_past_each_limit_is_refused(slug: str) -> None:
    model, cls, _ = MODELS[slug]
    assert_each_limit_is_refused(cls, [0.0] * model.dof, endless=model.continuous)
    assert cls.CAPABILITIES["extras"]["continuous_joints"] == list(model.continuous)


@pytest.mark.parametrize("slug", sorted(MODELS))
def test_the_reach_bounds_the_flange_from_the_base(slug: str) -> None:
    model, cls, folder = MODELS[slug]
    offsets = sum(math.dist((0, 0, 0), tuple(float(v) for v in j.find("origin").get("xyz").split()))
                  for j in _urdf_joints(folder).values())
    assert offsets <= model.max_reach_m < offsets + 0.01
    assert cls.CAPABILITIES["max_reach_m"] == model.max_reach_m


def test_the_files_are_the_downloaded_ones() -> None:
    lines = (FOLDER / "SOURCE.txt").read_text(encoding="utf-8").splitlines()
    assert any(COMMIT in line for line in lines)
    sums = {}
    for line in lines:
        parts = line.split()
        if len(parts) == 2 and len(parts[1]) == 64:
            sums[parts[0]] = parts[1]
    assert sorted(sums) == sorted(["gen3_7dof/gen3_macro.xacro", "gen3_7dof/joint_limits.yaml",
                                   "gen3_6dof/gen3_macro.xacro", "gen3_6dof/joint_limits.yaml", "LICENSE"])
    for name, digest in sums.items():
        assert hashlib.sha256((FOLDER / name).read_bytes()).hexdigest() == digest, name
    assert (FOLDER / "LICENSE").read_text(encoding="utf-8").startswith("Copyright (c) 2018, Kinova inc.")


def test_notice_attributes_the_api_copy_and_the_description() -> None:
    notice = (REPO / "NOTICE").read_text(encoding="utf-8")
    entry = notice[notice.index("Kinova Kortex API"):]
    assert "Copyright (c) 2018, Kinova inc." in entry
    assert "Vendored: monorobot/hal/adapters/kinova_sdk/" in entry
    assert "Vendored: monorobot/hal/adapters/kinova_gen3/description/" in entry
    assert f"Pinned:   {COMMIT}" in entry
    assert "9782b6baca1a69a1a5204f9de8924d2dec7159aa" in entry


@pytest.mark.parametrize("slug", sorted(MODELS))
def test_the_row_names_its_source(slug: str) -> None:
    model, _, folder = MODELS[slug]
    row = ROBOT_TYPES[slug]
    assert row.preview is True
    assert row.tested_against == "a stand-in for the Kortex API 2.8.0 server, written from the maker's .proto files"
    assert row.limits_source is not None
    assert f"kortex_description/arms/gen3/{model.dof}dof/" in row.limits_source and COMMIT in row.limits_source
    assert "our number" in row.limits_source and "our margin" in row.limits_source
    assert row.joints == model.joint_names and row.name == model.name
    assert row.stop_effect == "holds" and row.capabilities == ("arm", "gripper")
    assert (row.macos, row.linux, row.extra, row.connect) == ("by_hand", "by_hand", "kinova_gen3", "network")
    assert row.add_by_hand == ("address",) and row.address_kwargs == ("host",) and row.default_net_port is None
    assert row.machines == () and row.python_below is None

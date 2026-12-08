"""The Universal Robots driver's limits equal the maker's joint_limits.yaml files, read here on their own."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import pytest
import yaml

from monorobot.detect.types import ROBOT_TYPES
from monorobot.hal.adapters.universal_robots import adapter as ur
from monorobot.hal.capabilities import normalize_capabilities
from tests.robots.limits import assert_each_limit_is_refused

pytestmark = pytest.mark.unit

FOLDER = Path(ur.__file__).parent / "joint_limits"
COMMIT = "0eb1a861f7772fceb38510d90fa2f98ec668070c"
SLUGS = sorted(ur.ADAPTERS)


class _Loader(yaml.SafeLoader):
    """The files write angles as ``!degrees 180.0``."""


_Loader.add_constructor("!degrees", lambda loader, node: math.radians(float(loader.construct_scalar(node))))


def _source(slug: str) -> dict[str, dict]:
    folder = slug.removeprefix("universal_robots_")
    data = yaml.load((FOLDER / folder / "joint_limits.yaml").read_text(encoding="utf-8"), Loader=_Loader)
    return data["joint_limits"]


@pytest.mark.parametrize("slug", SLUGS)
def test_position_limits_equal_the_source(slug: str) -> None:
    source = _source(slug)
    caps = normalize_capabilities(ur.ADAPTERS[slug].CAPABILITIES)
    model = ur.MODELS[slug]
    assert list(source) == [f"{name}_joint" for name in ur.JOINT_NAMES]
    for i, name in enumerate(ur.JOINT_NAMES):
        entry = source[f"{name}_joint"]
        if name in model.unbounded_in_source:
            # No limit there; the driver bounds the joint as the family's other wrists.
            assert entry["has_position_limits"] is False and "min_position" not in entry
            assert (caps["joint_limits_lo"][i], caps["joint_limits_hi"][i]) == (-2 * math.pi, 2 * math.pi)
            continue
        assert entry["has_position_limits"] is True
        assert caps["joint_limits_lo"][i] == entry["min_position"], f"{slug} {name} lower"
        assert caps["joint_limits_hi"][i] == entry["max_position"], f"{slug} {name} upper"


@pytest.mark.parametrize("slug", SLUGS)
def test_joint_speeds_equal_the_source(slug: str) -> None:
    source = _source(slug)
    model = ur.MODELS[slug]
    assert model.joint_speeds_rad_s == tuple(source[f"{name}_joint"]["max_velocity"] for name in ur.JOINT_NAMES)
    assert model.top_speed_rad_s == min(model.joint_speeds_rad_s)


def test_every_joint_is_a_full_turn_each_way_but_the_elbow() -> None:
    lo, hi = zip(*ur.joint_limits_rad(), strict=True)
    assert lo == (-2 * math.pi, -2 * math.pi, -math.pi, -2 * math.pi, -2 * math.pi, -2 * math.pi)
    assert hi == tuple(-x for x in lo)


@pytest.mark.parametrize("slug", SLUGS)
def test_one_degree_past_each_limit_is_refused(slug: str) -> None:
    assert_each_limit_is_refused(ur.ADAPTERS[slug], list(ur.HOME_RAD))


def test_the_files_are_the_downloaded_ones() -> None:
    lines = (FOLDER / "SOURCE.txt").read_text(encoding="utf-8").splitlines()
    assert any(COMMIT in line for line in lines)
    sums = {}
    for line in lines:
        parts = line.split()
        if len(parts) == 2 and len(parts[1]) == 64:
            sums[parts[0]] = parts[1]
    assert len(sums) == 10
    for name, digest in sums.items():
        assert hashlib.sha256((FOLDER / name).read_bytes()).hexdigest() == digest, name


def test_the_licence_is_beside_the_files() -> None:
    text = (FOLDER / "LICENSE").read_text(encoding="utf-8")
    assert "Redistribution and use in source and binary forms" in text
    assert "Neither the name of the copyright holder" in text


@pytest.mark.parametrize("slug", SLUGS)
def test_the_row_names_its_source(slug: str) -> None:
    row = ROBOT_TYPES[slug]
    assert row.preview is True
    assert row.limits_source is not None
    assert COMMIT in row.limits_source
    assert f"config/{slug.removeprefix('universal_robots_')}/joint_limits.yaml" in row.limits_source
    assert row.joints == ur.JOINT_NAMES
    assert row.stop_effect == "stops" and row.capabilities == ("arm",)


def test_notice_names_every_vendored_licence() -> None:
    """Files from other projects ship inside the package; NOTICE attributes each, as their licences require."""
    package = Path(ur.__file__).parents[4]
    notice = (package / "NOTICE").read_text(encoding="utf-8")
    vendored = sorted(p.parent for p in (package / "monorobot").rglob("LICENSE*"))
    assert vendored
    for folder in vendored:
        assert f"Vendored: {folder.relative_to(package).as_posix()}/" in notice, f"NOTICE does not name {folder}"
    assert f"Pinned:   {COMMIT}" in notice

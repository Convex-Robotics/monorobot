"""The shared joint limits helper, and the SO-101 numbers it must keep."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import pytest

from monorobot.hal.adapters.hf_so101.follower import JOINT_LIMITS_DEG, JOINT_LIMITS_RAD, SO101FollowerAdapter
from monorobot.hal.limits import (
    LimitsError,
    capability_limits,
    declared_range,
    in_degrees,
    outside,
    tighter,
    urdf_joint_limits,
    urdf_velocity_limits,
)

# repr() of each float of today's SO-101 limits, read from the vendored URDF. They must never change.
SO101_RAD = (
    ("-1.91986", "1.91986"),
    ("-1.74533", "1.74533"),
    ("-1.69", "1.69"),
    ("-1.65806", "1.65806"),
    ("-2.74385", "2.84121"),
)
SO101_DEG = (
    ("-109.99987525598623", "109.99987525598623"),
    ("-100.00004285756798", "100.00004285756798"),
    ("-96.82986737710912", "96.82986737710912"),
    ("-94.99984017946129", "94.99984017946129"),
    ("-157.21102461697095", "162.78934171036462"),
)


def _reprs(limits) -> tuple[tuple[str, str], ...]:
    assert type(limits) is tuple
    for pair in limits:
        assert type(pair) is tuple and len(pair) == 2
        assert all(type(x) is float for x in pair)
    return tuple((repr(lo), repr(hi)) for lo, hi in limits)


def test_the_so101_limits_are_the_same_numbers() -> None:
    assert _reprs(JOINT_LIMITS_RAD) == SO101_RAD
    assert _reprs(JOINT_LIMITS_DEG) == SO101_DEG
    caps = SO101FollowerAdapter.CAPABILITIES
    assert [repr(x) for x in caps["joint_limits_lo"]] == [lo for lo, _ in SO101_RAD]
    assert [repr(x) for x in caps["joint_limits_hi"]] == [hi for _, hi in SO101_RAD]


# The helper on small URDFs of the test's own.


def _urdf(tmp_path: Path, joints: str, extra: str = "") -> Path:
    path = tmp_path / "robot.urdf"
    path.write_text(f'<?xml version="1.0"?>\n<robot name="r">\n{joints}\n{extra}\n</robot>\n', encoding="utf-8")
    return path


def _joint(name: str, kind: str = "revolute", limit: str = '<limit lower="-1" upper="1" velocity="2"/>') -> str:
    return f'<joint name="{name}" type="{kind}"><parent link="a"/><child link="b"/>{limit}</joint>'


def test_limits_come_in_the_order_asked(tmp_path) -> None:
    path = _urdf(
        tmp_path,
        _joint("a", limit='<limit lower="-1.5" upper="0.5" velocity="3"/>')
        + _joint("b", kind="prismatic", limit='<limit lower="0" upper="0.04" velocity="0.1"/>'),
    )
    assert urdf_joint_limits(path, ["b", "a"]) == ((0.0, 0.04), (-1.5, 0.5))
    assert urdf_velocity_limits(path, ["a", "b"]) == (3.0, 0.1)


def test_the_helper_reads_the_so101_urdf_as_the_driver_does() -> None:
    from monorobot.hal.adapters.hf_so101.follower import _URDF_PATH, ARM_MOTOR_NAMES

    assert _reprs(urdf_joint_limits(_URDF_PATH, ARM_MOTOR_NAMES)) == SO101_RAD


def test_a_joint_inside_a_transmission_is_ignored(tmp_path) -> None:
    transmission = (
        '<transmission name="t"><joint name="ghost"><limit lower="-9" upper="9"/></joint>'
        '<joint name="a"><limit lower="-9" upper="9"/></joint></transmission>'
    )
    path = _urdf(tmp_path, _joint("a"), transmission)
    assert urdf_joint_limits(path, ["a"]) == ((-1.0, 1.0),)
    with pytest.raises(LimitsError, match="'ghost' is missing"):
        urdf_joint_limits(path, ["ghost"])


@pytest.mark.parametrize(
    ("joint", "words"),
    [
        (_joint("x", kind="continuous"), "'a' is continuous"),
        (_joint("x", kind="fixed"), "'a' is 'fixed'"),
        (_joint("x", limit=""), "'a' has no <limit>"),
        (_joint("x", limit='<limit upper="1"/>'), "'a' has no lower limit"),
        (_joint("x", limit='<limit lower="-1"/>'), "'a' has no upper limit"),
        (_joint("x", limit='<limit lower="nan" upper="1"/>'), "not a finite number"),
        (_joint("x", limit='<limit lower="-1" upper="inf"/>'), "not a finite number"),
        (_joint("x", limit='<limit lower="-1" upper="one"/>'), "not a number"),
        (_joint("x", limit='<limit lower="1" upper="1"/>'), "'a' has lower 1.0 not below upper 1.0"),
        (_joint("x", limit='<limit lower="2" upper="1"/>'), "'a' has lower 2.0 not below upper 1.0"),
    ],
)
def test_a_bad_joint_is_refused_by_name(tmp_path, joint, words) -> None:
    path = _urdf(tmp_path, joint.replace('name="x"', 'name="a"'))
    with pytest.raises(LimitsError, match=words):
        urdf_joint_limits(path, ["a"])


def test_a_missing_joint_is_refused_by_name(tmp_path) -> None:
    with pytest.raises(LimitsError, match="'b' is missing"):
        urdf_joint_limits(_urdf(tmp_path, _joint("a")), ["a", "b"])


def test_a_joint_written_twice_is_refused(tmp_path) -> None:
    with pytest.raises(LimitsError, match="'a' is there twice"):
        urdf_joint_limits(_urdf(tmp_path, _joint("a") + _joint("a")), ["a"])


def test_a_file_that_is_not_xml_is_refused(tmp_path) -> None:
    path = tmp_path / "robot.urdf"
    path.write_text("<robot", encoding="utf-8")
    with pytest.raises(LimitsError, match="cannot read it"):
        urdf_joint_limits(path, ["a"])
    with pytest.raises(LimitsError, match="cannot read it"):
        urdf_joint_limits(tmp_path / "nothing.urdf", ["a"])


@pytest.mark.parametrize(
    ("limit", "words"),
    [
        ('<limit lower="-1" upper="1"/>', "'a' has no velocity limit"),
        ('<limit lower="-1" upper="1" velocity="0"/>', "'a' has velocity 0.0, not above zero"),
        ('<limit lower="-1" upper="1" velocity="-2"/>', "not above zero"),
        ('<limit lower="-1" upper="1" velocity="inf"/>', "not a finite number"),
    ],
)
def test_a_bad_velocity_is_refused(tmp_path, limit, words) -> None:
    with pytest.raises(LimitsError, match=words):
        urdf_velocity_limits(_urdf(tmp_path, _joint("a", limit=limit)), ["a"])


def test_tighter_takes_the_inner_bounds() -> None:
    assert tighter([(-2.0, 1.0), (-1.0, 3.0)], [(-1.0, 2.0), (-3.0, 0.5)]) == ((-1.0, 1.0), (-1.0, 0.5))


def test_tighter_refuses_unequal_lengths_and_no_overlap() -> None:
    with pytest.raises(LimitsError, match="2 joints with limits for 1"):
        tighter([(-1.0, 1.0), (-1.0, 1.0)], [(-1.0, 1.0)])
    with pytest.raises(LimitsError, match="joint 1: the two limits do not overlap"):
        tighter([(-1.0, 1.0), (-1.0, 0.0)], [(-1.0, 1.0), (0.0, 1.0)])
    with pytest.raises(LimitsError, match="no joints"):
        tighter((), ())


def test_capability_limits_and_degrees() -> None:
    limits = ((-math.pi, math.pi / 2), (0.0, 0.04))
    assert capability_limits(limits) == {"joint_limits_lo": [-math.pi, 0.0], "joint_limits_hi": [math.pi / 2, 0.04]}
    assert in_degrees(limits[:1]) == ((-180.0, 90.0),)
    assert in_degrees(JOINT_LIMITS_RAD) == JOINT_LIMITS_DEG


def test_declared_range_reads_a_sound_pair() -> None:
    assert declared_range({"yaw": [-1, 1.5]}, "yaw") == (-1.0, 1.5)
    assert declared_range({"yaw": (-0.5, 0.5)}, "yaw", "CAPABILITIES['head']") == (-0.5, 0.5)


@pytest.mark.parametrize(("table", "message"), [
    ({}, r"CAPABILITIES\['head'\]\['yaw'\] must be \[lower, upper\], not None"),
    ({"yaw": [1.0]}, r"must be \[lower, upper\]"),
    ({"yaw": "-1..1"}, r"must be \[lower, upper\]"),
    ({"yaw": ["a", 1.0]}, "must hold two numbers"),
    ({"yaw": [-math.inf, 1.0]}, "must hold finite numbers"),
    ({"yaw": [math.nan, 1.0]}, "must hold finite numbers"),
    ({"yaw": [1.0, 1.0]}, "lower 1.0 not below upper 1.0"),
    (None, r"must be \[lower, upper\]"),
])
def test_declared_range_refuses_an_unsound_pair(table: object, message: str) -> None:
    with pytest.raises(LimitsError, match=message):
        declared_range(table, "yaw", "CAPABILITIES['head']")  # type: ignore[arg-type]


def test_outside_keeps_both_bounds_inside() -> None:
    assert not outside(-1.0, (-1.0, 1.0)) and not outside(1.0, (-1.0, 1.0)) and not outside(0.0, (-1.0, 1.0))
    assert outside(-1.0001, (-1.0, 1.0)) and outside(1.0001, (-1.0, 1.0))


def test_the_helper_imports_no_numpy() -> None:
    code = "import sys, monorobot.hal.limits; print('numpy' in sys.modules)"
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"

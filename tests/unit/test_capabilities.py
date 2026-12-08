"""Unit tests for RobotCapabilities + normalize_capabilities."""

from __future__ import annotations

import pytest

from monorobot.hal.capabilities import (
    RobotCapabilities,
    normalize_capabilities,
)


def test_defaults():
    c = RobotCapabilities()
    assert c.kind == "custom"
    assert c.dof == 0
    assert c.max_reach_m is None
    assert c.payload_kg is None
    assert c.has_gripper is False
    assert c.native_cameras == []
    assert c.native_microphones == []
    assert c.native_speakers == []
    assert c.joint_limits_lo is None
    assert c.joint_limits_hi is None
    assert c.position_feedback is True
    assert c.extras == {}

def test_field_assignment():
    c = RobotCapabilities(
        kind="arm",
        dof=5,
        max_reach_m=0.45,
        payload_kg=0.5,
        has_gripper=True,
        joint_limits_lo=[-3.14, -1.57, -2.0, -3.14, -1.57],
        joint_limits_hi=[ 3.14,  1.57,  2.0,  3.14,  1.57],
        extras={"servo": "XM430"},
    )
    assert c.dof == 5
    assert c.max_reach_m == 0.45
    assert c.extras["servo"] == "XM430"

def test_joint_limits_lo_length_must_match_dof():
    with pytest.raises(ValueError, match="joint_limits_lo has"):
        RobotCapabilities(dof=5, joint_limits_lo=[0.0, 0.0])

def test_joint_limits_hi_length_must_match_dof():
    with pytest.raises(ValueError, match="joint_limits_hi has"):
        RobotCapabilities(dof=3, joint_limits_hi=[0.0, 0.0])

def test_joint_limits_allowed_without_dof():
    # dof=0 means "not applicable", so lengths aren't checked.
    c = RobotCapabilities(joint_limits_lo=[0.0, 1.0, 2.0])
    assert c.joint_limits_lo == [0.0, 1.0, 2.0]

def test_to_dict_shape_matches_untyped_dict_form():
    c = RobotCapabilities(kind="arm", dof=5, max_reach_m=0.3, has_gripper=True)
    d = c.to_dict()
    assert d["kind"] == "arm"
    assert d["dof"] == 5
    assert d["max_reach_m"] == 0.3
    assert d["has_gripper"] is True
    assert "extras" in d

def test_normalize_none_returns_empty():
    assert normalize_capabilities(None) == {}

def test_normalize_dataclass_returns_dict():
    c = RobotCapabilities(kind="quadruped", dof=12)
    d = normalize_capabilities(c)
    assert isinstance(d, dict)
    assert d["kind"] == "quadruped"
    assert d["dof"] == 12

def test_normalize_dict_returns_shallow_copy():
    original = {"kind": "arm", "dof": 5, "extras": {"a": 1}}
    d = normalize_capabilities(original)
    assert d == original
    assert d is not original
    assert d["extras"] is original["extras"]

def test_normalize_rejects_bad_type():
    with pytest.raises(TypeError):
        normalize_capabilities("just a string")

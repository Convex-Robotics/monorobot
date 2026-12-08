"""Unit tests for register_adapter / unregister_adapter, plus a smoke test of the FakeArm example."""

from __future__ import annotations

import pytest

from monorobot.hal.base import RobotBase
from monorobot.hal.registry import (
    _ADAPTER_MAP,
    PORT_REGISTRY,
    RegistrationError,
    list_robots,
    load_adapter,
    register_adapter,
    unregister_adapter,
)


class _StubBot(RobotBase):
    def __init__(self) -> None:
        super().__init__()
        self._connected = False

    def _do_connect(self) -> bool:
        self._connected = True
        return True

    def _do_disconnect(self) -> None:
        self._connected = False

    def is_connected(self) -> bool:
        return self._connected

    def emergency_stop(self) -> None:
        pass

    def get_joint_positions(self) -> list[float]:
        return []

    def get_telemetry(self) -> object:
        return None

class _NotARobot:
    pass

@pytest.fixture
def cleanup_registration():
    registered: list[str] = []
    yield registered
    for name in registered:
        try:
            unregister_adapter(name)
        except KeyError:
            pass

def test_register_class_form(cleanup_registration):
    register_adapter("test_bot_1", _StubBot, cmd_port=9001, tel_port=9002)
    cleanup_registration.append("test_bot_1")

    assert "test_bot_1" in list_robots()
    assert PORT_REGISTRY["test_bot_1"] == (9001, 9002)
    module_path, class_name = _ADAPTER_MAP["test_bot_1"]
    assert class_name == "_StubBot"

def test_register_class_form_load_returns_instance(cleanup_registration):
    register_adapter("test_bot_load", _StubBot, cmd_port=9003, tel_port=9004)
    cleanup_registration.append("test_bot_load")
    inst = load_adapter("test_bot_load")
    assert isinstance(inst, _StubBot)
    assert not inst.is_connected()

def test_register_string_form(cleanup_registration):
    register_adapter(
        "test_bot_str",
        "tests.unit.test_custom_robot_registration._StubBot",
        cmd_port=9005, tel_port=9006,
    )
    cleanup_registration.append("test_bot_str")

    module_path, class_name = _ADAPTER_MAP["test_bot_str"]
    assert module_path == "tests.unit.test_custom_robot_registration"
    assert class_name == "_StubBot"
    inst = load_adapter("test_bot_str")
    assert isinstance(inst, _StubBot)

def test_empty_name_rejected():
    with pytest.raises(RegistrationError, match="non-empty"):
        register_adapter("", _StubBot, cmd_port=9010, tel_port=9011)

def test_non_string_name_rejected():
    with pytest.raises(RegistrationError, match="non-empty"):
        register_adapter(123, _StubBot, cmd_port=9010, tel_port=9011)  # type: ignore[arg-type]

def test_non_robotbase_class_rejected():
    with pytest.raises(RegistrationError, match="does not inherit from RobotBase"):
        register_adapter("bad", _NotARobot, cmd_port=9010, tel_port=9011)  # type: ignore[arg-type]

def test_bad_string_form_rejected():
    with pytest.raises(RegistrationError, match="dotted path"):
        register_adapter("bad", "nomodule", cmd_port=9010, tel_port=9011)

def test_wrong_type_rejected():
    with pytest.raises(RegistrationError, match="cls_or_path must"):
        register_adapter("bad", 42, cmd_port=9010, tel_port=9011)  # type: ignore[arg-type]

def test_cmd_equals_tel_rejected():
    with pytest.raises(RegistrationError, match="must differ"):
        register_adapter("bad", _StubBot, cmd_port=9020, tel_port=9020)

def test_port_out_of_range_rejected():
    with pytest.raises(RegistrationError, match="out of valid range"):
        register_adapter("bad", _StubBot, cmd_port=0, tel_port=9022)
    with pytest.raises(RegistrationError, match="out of valid range"):
        register_adapter("bad", _StubBot, cmd_port=9021, tel_port=99999)

def test_duplicate_name_rejected_without_override(cleanup_registration):
    register_adapter("dup", _StubBot, cmd_port=9030, tel_port=9031)
    cleanup_registration.append("dup")
    with pytest.raises(RegistrationError, match="already registered"):
        register_adapter("dup", _StubBot, cmd_port=9032, tel_port=9033)

def test_duplicate_name_allowed_with_override(cleanup_registration):
    register_adapter("dup2", _StubBot, cmd_port=9040, tel_port=9041)
    cleanup_registration.append("dup2")
    register_adapter(
        "dup2", _StubBot,
        cmd_port=9042, tel_port=9043,
        override=True,
    )
    assert PORT_REGISTRY["dup2"] == (9042, 9043)

def test_port_collision_rejected(cleanup_registration):
    register_adapter("first", _StubBot, cmd_port=9050, tel_port=9051)
    cleanup_registration.append("first")
    with pytest.raises(RegistrationError, match="port collision"):
        register_adapter("second", _StubBot, cmd_port=9050, tel_port=9052)

def test_port_collision_reports_offender(cleanup_registration):
    register_adapter("occupant", _StubBot, cmd_port=9060, tel_port=9061)
    cleanup_registration.append("occupant")
    with pytest.raises(RegistrationError) as exc:
        register_adapter("newbie", _StubBot, cmd_port=9062, tel_port=9061)
    assert "occupant" in str(exc.value)

def test_registering_over_builtin_requires_override(cleanup_registration):
    with pytest.raises(RegistrationError, match="already registered"):
        register_adapter(
            "hf_so101_follower", _StubBot,
            cmd_port=9070, tel_port=9071,
        )

def test_unregister_removes_from_both_maps():
    register_adapter("temp", _StubBot, cmd_port=9080, tel_port=9081)
    assert "temp" in list_robots()
    unregister_adapter("temp")
    assert "temp" not in list_robots()
    assert "temp" not in PORT_REGISTRY

def test_unregister_unknown_raises():
    with pytest.raises(KeyError):
        unregister_adapter("never_registered")

def test_fake_arm_example_registers_and_runs():
    from examples.custom_robot.fake_arm import FakeArm, MockCamera

    assert "fake_arm" in list_robots()

    arm = load_adapter("fake_arm")
    assert isinstance(arm, FakeArm)
    arm.attach_device("mock_cam", MockCamera())

    with arm:
        assert arm.is_connected()
        arm.move_joints([0.1, 0.2, 0.3, 0.4, 0.5], speed=1.0)
        joints = arm.get_joint_positions()
        assert joints == [0.1, 0.2, 0.3, 0.4, 0.5]

        arm.gripper_close()
        assert arm.gripper_get_width() == 0.0

        arm.gripper_open()
        assert arm.gripper_get_width() == 1.0

        assert "mock_cam" in arm.devices

        tel = arm.get_telemetry()
        assert tel.robot == "fake_arm_1"
        assert len(tel.joints) == 5
        assert len(tel.pose) == 7

        m = arm.get_manifest()
        assert m["robot"]["class"] == "FakeArm"
        assert "mock_cam" in m["devices"]

def test_fake_arm_capabilities_declared_correctly():
    from examples.custom_robot.fake_arm import FakeArm
    from monorobot.hal.capabilities import RobotCapabilities, normalize_capabilities

    assert isinstance(FakeArm.CAPABILITIES, RobotCapabilities)
    d = normalize_capabilities(FakeArm.CAPABILITIES)
    assert d["kind"] == "arm"
    assert d["dof"] == 5
    assert d["has_gripper"] is True

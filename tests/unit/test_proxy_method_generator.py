"""Unit tests for the AdapterProxy method generator, without spawning a subprocess."""

from __future__ import annotations

import pytest

from monorobot.hal.base import ArmRobot
from monorobot.hal.proxy import (
    _LOCAL_ONLY,
    AdapterProxy,
    _discover_rpc_methods,
    build_proxy_class,
)


class _FakeAdapterForIntrospection(ArmRobot):
    def __init__(self) -> None:
        super().__init__()

    def _do_connect(self) -> bool: return True
    def _do_disconnect(self) -> None: pass
    def emergency_stop(self) -> None:
        """Cut motor power immediately."""
    def is_connected(self) -> bool: return True
    def get_joint_positions(self) -> list[float]: return []
    def get_telemetry(self) -> object: return None

    def move_to_pose(self, position, orientation=None, speed=0.1) -> bool:
        """Cartesian move."""
        return True
    def move_joints(self, joints, speed=0.5) -> bool: return True
    def move_to_home(self) -> bool: return True
    def get_end_effector_pose(self): return (None, None)
    def gripper_open(self, width=None) -> bool: return True
    def gripper_close(self, force=10.0) -> bool: return True
    def gripper_get_width(self) -> float: return 1.0

    def send_teleop_action(self, joints, gripper) -> bool: return True

    def _internal_helper(self) -> None: pass

def test_discover_includes_public_methods():
    methods = _discover_rpc_methods(_FakeAdapterForIntrospection)
    for m in (
        "move_joints", "move_to_home", "move_to_pose",
        "get_joint_positions", "get_telemetry", "emergency_stop",
        "is_connected", "gripper_open", "gripper_close",
        "send_teleop_action",
    ):
        assert m in methods, f"{m} missing from proxy method set"

def test_discover_skips_private_methods():
    methods = _discover_rpc_methods(_FakeAdapterForIntrospection)
    assert "_internal_helper" not in methods
    assert "_do_connect" not in methods
    assert "_do_disconnect" not in methods

def test_discover_skips_local_only_methods():
    methods = _discover_rpc_methods(_FakeAdapterForIntrospection)
    for m in _LOCAL_ONLY:
        assert m not in methods, f"{m} leaked into RPC methods but is _LOCAL_ONLY"

def test_discover_skips_devices_property():
    methods = _discover_rpc_methods(_FakeAdapterForIntrospection)
    assert "devices" not in methods

def test_discover_returns_sorted_list():
    methods = _discover_rpc_methods(_FakeAdapterForIntrospection)
    assert methods == sorted(methods)

def test_proxy_class_has_all_expected_stubs():
    proxy_cls = build_proxy_class(_FakeAdapterForIntrospection)
    for m in (
        "move_joints", "move_to_home", "get_joint_positions",
        "gripper_open", "send_teleop_action",
    ):
        assert hasattr(proxy_cls, m), f"proxy stub for {m!r} is missing"

def test_proxy_class_inherits_from_AdapterProxy():
    proxy_cls = build_proxy_class(_FakeAdapterForIntrospection)
    assert issubclass(proxy_cls, AdapterProxy)

def test_proxy_class_name_reflects_adapter():
    proxy_cls = build_proxy_class(_FakeAdapterForIntrospection)
    assert proxy_cls.__name__ == "_FakeAdapterForIntrospectionProxy"

def test_proxy_class_is_cached_per_adapter():
    a = build_proxy_class(_FakeAdapterForIntrospection)
    b = build_proxy_class(_FakeAdapterForIntrospection)
    assert a is b

def test_proxy_stub_preserves_docstring():
    proxy_cls = build_proxy_class(_FakeAdapterForIntrospection)
    stub = proxy_cls.__dict__["emergency_stop"]
    assert stub.__doc__ == "Cut motor power immediately."

def test_proxy_stub_preserves_name():
    proxy_cls = build_proxy_class(_FakeAdapterForIntrospection)
    stub = proxy_cls.__dict__["move_to_pose"]
    assert stub.__name__ == "move_to_pose"

def test_proxy_class_has_working_devices_api():
    proxy_cls = build_proxy_class(_FakeAdapterForIntrospection)
    inst = proxy_cls.__new__(proxy_cls)
    inst._device_proxies = {}  # type: ignore[attr-defined]
    assert inst.devices == {}
    with pytest.raises(KeyError):
        inst.detach_device("nope")

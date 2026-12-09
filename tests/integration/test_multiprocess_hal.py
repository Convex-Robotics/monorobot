"""Integration tests for ``load_adapter(..., isolate=True)``: the FakeArm example through the whole stack.

Supervisor, child interpreter, RpcServer and sockets are real; no hardware.
"""

from __future__ import annotations

import logging
import time

import pytest

# Loading fake_arm module registers the "fake_arm" adapter slug.
from examples.custom_robot.fake_arm import FakeArm  # noqa: F401
from monorobot.hal.registry import load_adapter
from monorobot.hal.supervisor import AdapterProcessDied
from tests.waiting import until

logger = logging.getLogger(__name__)

# A hang past 30 s is a real bug, not slowness.
pytestmark = pytest.mark.timeout(30)

@pytest.fixture
def isolated_fake_arm():
    arm = load_adapter("fake_arm", isolate=True)
    try:
        yield arm
    finally:
        arm.close()

def test_isolate_true_returns_a_proxy():
    arm = load_adapter("fake_arm", isolate=True)
    try:
        from monorobot.hal.proxy import AdapterProxy
        assert isinstance(arm, AdapterProxy)
        assert "FakeArm" in repr(arm)
    finally:
        arm.close()

def test_isolate_true_subprocess_is_alive_after_load():
    arm = load_adapter("fake_arm", isolate=True)
    try:
        assert arm.is_connected_proxy()
    finally:
        arm.close()

def test_close_terminates_subprocess():
    arm = load_adapter("fake_arm", isolate=True)
    arm.close()
    assert not arm.is_connected_proxy()

def test_context_manager_lifecycle():
    with load_adapter("fake_arm", isolate=True) as arm:
        assert arm.is_connected_proxy()
        assert arm.is_connected() is True
    assert not arm.is_connected_proxy()

def test_close_disconnects_the_adapter_before_sigterm(monkeypatch):
    monkeypatch.setenv("MONOROBOT_LOG_LEVEL", "INFO")  # the child logs both steps at INFO
    arm = load_adapter("fake_arm", isolate=True)
    arm.close()
    tail = arm._supervisor.stderr_tail(50)
    powered_off = [i for i, line in enumerate(tail) if "powering off" in line]
    sigterm = [i for i, line in enumerate(tail) if "signal 15 received" in line]
    assert powered_off and sigterm, tail
    assert powered_off[0] < sigterm[0], tail

def test_rpc_get_joint_positions(isolated_fake_arm):
    joints = isolated_fake_arm.get_joint_positions()
    assert isinstance(joints, list)
    assert len(joints) == 5
    assert all(j == 0.0 for j in joints)

def test_rpc_move_joints_updates_state(isolated_fake_arm):
    ok = isolated_fake_arm.move_joints([0.1, 0.2, 0.3, 0.4, 0.5], speed=1.0)
    assert ok is True
    joints = isolated_fake_arm.get_joint_positions()
    assert joints == [0.1, 0.2, 0.3, 0.4, 0.5]

def test_rpc_move_to_home_resets_joints(isolated_fake_arm):
    isolated_fake_arm.move_joints([0.5] * 5, speed=1.0)
    isolated_fake_arm.move_to_home()
    joints = isolated_fake_arm.get_joint_positions()
    assert all(j == 0.0 for j in joints)

def test_rpc_gripper_open_close_get_width(isolated_fake_arm):
    isolated_fake_arm.gripper_open()
    assert isolated_fake_arm.gripper_get_width() == 1.0
    isolated_fake_arm.gripper_close()
    assert isolated_fake_arm.gripper_get_width() == 0.0

def test_rpc_get_end_effector_pose_returns_numpy_via_wire(isolated_fake_arm):
    """FakeArm returns (np.ndarray, np.ndarray); enc_hook converts to lists."""
    pos, quat = isolated_fake_arm.get_end_effector_pose()
    assert isinstance(pos, list)
    assert isinstance(quat, list)
    assert len(pos) == 3
    assert len(quat) == 4

def test_rpc_get_telemetry_returns_dict(isolated_fake_arm):
    """Pydantic TelemetryFrame goes through enc_hook (.model_dump())."""
    tel = isolated_fake_arm.get_telemetry()
    assert isinstance(tel, dict)
    assert tel["robot"] == "fake_arm_1"
    assert len(tel["joints"]) == 5

def test_telemetry_stream_populates_latest_telemetry(isolated_fake_arm):
    tel = None
    for _ in range(20):
        tel = isolated_fake_arm.get_latest_telemetry()
        if tel is not None:
            break
        time.sleep(0.1)
    assert tel is not None, "no telemetry frame received within 2s"
    assert tel["robot"] == "fake_arm_1"

def test_telemetry_callback_fires_on_each_frame(isolated_fake_arm):
    received = []
    isolated_fake_arm.subscribe_telemetry(lambda frame: received.append(frame))
    until(lambda: len(received) >= 3, "3 telemetry frames")   # ~30 in 0.5 s at the default 60 Hz

def test_telemetry_reflects_joint_updates(isolated_fake_arm):
    isolated_fake_arm.move_joints([0.7, 0.6, 0.5, 0.4, 0.3], speed=1.0)
    # A fresh frame shows the new joints; one from before the move may still be the latest for a moment.
    until(lambda: (tel := isolated_fake_arm.get_latest_telemetry()) is not None
          and tel["joints"] == [0.7, 0.6, 0.5, 0.4, 0.3], "a telemetry frame with the new joints")

def test_error_from_adapter_method_propagates_with_type(isolated_fake_arm):
    with pytest.raises(ValueError):
        isolated_fake_arm.move_joints([0.1, 0.2])  # wrong length

def test_attach_device_rejects_non_device_object(isolated_fake_arm):
    """Attaching a non-Device object must fail; the exception type varies by Python version."""
    with pytest.raises((RuntimeError, ValueError, AttributeError, TypeError, ImportError, ModuleNotFoundError)):
        isolated_fake_arm.attach_device("nope", object())

def test_rpc_after_close_raises(isolated_fake_arm):
    isolated_fake_arm.close()
    from monorobot.hal.proxy import ProxyClosed
    with pytest.raises((ProxyClosed, AdapterProcessDied)):
        isolated_fake_arm.get_joint_positions()

def test_manifest_reflects_isolated_state(isolated_fake_arm):
    m = isolated_fake_arm.get_manifest()
    assert m["robot"]["class"] == "FakeArm"
    assert m["robot"]["isolated"] is True
    assert m["robot"]["connected"] is True
    assert m["robot"]["endpoints"]["cmd"].startswith(("tcp://", "ipc://"))
    assert m["robot"]["endpoints"]["tel"].startswith(("tcp://", "ipc://"))
    assert m["devices"] == {}

def test_concurrent_rpc_calls_from_many_threads(isolated_fake_arm):
    """DEALER on the proxy and ROUTER on the server must not deadlock or lose answers under many threads."""
    import threading

    N = 20
    results = [None] * N
    errors: list[Exception] = []

    def worker(i: int) -> None:
        try:
            results[i] = isolated_fake_arm.get_joint_positions()
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(N)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)

    assert not errors, f"threads reported errors: {errors[:3]}"
    assert all(r is not None for r in results)
    assert all(len(r) == 5 for r in results)

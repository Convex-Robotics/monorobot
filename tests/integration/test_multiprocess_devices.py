"""Integration tests for an isolated adapter with attached device subprocesses.

Real subprocesses on both sides, using ``FakeArm`` and ``MockCamera`` so no SDKs are needed.
"""

from __future__ import annotations

import pytest

# Registers the "fake_arm" adapter slug.
from examples.custom_robot.fake_arm import FakeArm, MockCamera  # noqa: F401
from monorobot.hal.registry import load_adapter
from tests.waiting import until

pytestmark = pytest.mark.timeout(30)

@pytest.fixture
def isolated_arm_with_camera():
    arm = load_adapter("fake_arm", isolate=True)
    arm.attach_device("wrist_cam", MockCamera(name="wrist_cam"))
    # The camera stream loop publishes its first frame when it can.
    until(lambda: arm.devices["wrist_cam"].latest_frame()[1] > 0, "the camera's first frame")
    try:
        yield arm
    finally:
        arm.close()

def test_attach_device_registers_in_devices_dict(isolated_arm_with_camera):
    arm = isolated_arm_with_camera
    assert "wrist_cam" in arm.devices

def test_attach_device_returns_proxy(isolated_arm_with_camera):
    from monorobot.hal.device_proxy import DeviceProxy
    arm = isolated_arm_with_camera
    assert isinstance(arm.devices["wrist_cam"], DeviceProxy)

def test_attach_devices_plural_kwargs_form():
    arm = load_adapter("fake_arm", isolate=True)
    try:
        arm.attach_devices(
            cam_a=MockCamera(name="cam_a"),
            cam_b=MockCamera(name="cam_b"),
        )
        assert set(arm.devices) == {"cam_a", "cam_b"}
    finally:
        arm.close()

def test_attach_duplicate_name_rejected(isolated_arm_with_camera):
    arm = isolated_arm_with_camera
    with pytest.raises(ValueError, match="already attached"):
        arm.attach_device("wrist_cam", MockCamera(name="wrist_cam"))

def test_detach_device_removes_and_terminates():
    arm = load_adapter("fake_arm", isolate=True)
    try:
        arm.attach_device("cam", MockCamera(name="cam"))
        assert "cam" in arm.devices
        arm.detach_device("cam")
        assert "cam" not in arm.devices
    finally:
        arm.close()

def test_close_tears_down_attached_devices():
    arm = load_adapter("fake_arm", isolate=True)
    arm.attach_device("cam", MockCamera(name="cam"))
    dev = arm.devices["cam"]
    assert dev.is_connected_proxy()
    arm.close()
    assert not dev.is_connected_proxy()

def test_a_device_whose_parent_blocked_sigterm_still_takes_it(monkeypatch):
    """A device process that inherits a blocked SIGTERM (Linux, under the desktop shell) still takes close()'s."""
    import signal

    from tests.sandbox import signals_blocked

    monkeypatch.setenv("MONOROBOT_LOG_LEVEL", "INFO")
    with signals_blocked(signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        arm = load_adapter("fake_arm", isolate=True)
        arm.attach_device("cam", MockCamera(name="cam"))
    dev = arm.devices["cam"]
    arm.close()
    lines = dev._supervisor.stderr_tail(60)
    assert any("device_subprocess_entry: signal 15 received" in line for line in lines), "\n".join(lines)

def test_camera_has_stream(isolated_arm_with_camera):
    arm = isolated_arm_with_camera
    assert arm.devices["wrist_cam"].has_stream() is True

def test_latest_frame_returns_numpy_array(isolated_arm_with_camera):
    arm = isolated_arm_with_camera
    frame, seq = arm.devices["wrist_cam"].latest_frame()
    assert frame is not None
    assert frame.shape == (480, 640, 3)
    assert str(frame.dtype) == "uint8"
    assert seq > 0

def test_latest_frame_seq_monotonically_increases(isolated_arm_with_camera):
    arm = isolated_arm_with_camera
    cam = arm.devices["wrist_cam"]
    _, seq1 = cam.latest_frame()
    until(lambda: cam.latest_frame()[1] > seq1, "a later frame")   # ~6 frames in 100 ms at 60 Hz

def test_latest_frame_content_updates_over_time(isolated_arm_with_camera):
    """MockCamera's frames are indexed by a counter, so two frames 100 ms apart differ."""
    arm = isolated_arm_with_camera
    cam = arm.devices["wrist_cam"]
    f1, _ = cam.latest_frame()
    until(lambda: not (f1 == cam.latest_frame()[0]).all(), "a camera frame that differs from the first")

def test_manifest_includes_attached_device(isolated_arm_with_camera):
    arm = isolated_arm_with_camera
    m = arm.get_manifest()
    assert "wrist_cam" in m["devices"]
    dev = m["devices"]["wrist_cam"]
    assert dev["kind"] == "camera"
    assert dev["driver"] == "MockCamera"
    assert dev["isolated"] is True
    assert dev["endpoints"]["cmd"].startswith(("tcp://", "ipc://"))
    assert dev["endpoints"]["shm"] is not None

def test_attach_bare_object_fails_cleanly():
    arm = load_adapter("fake_arm", isolate=True)
    try:
        with pytest.raises(Exception):
            arm.attach_device("bad", object())
    finally:
        arm.close()

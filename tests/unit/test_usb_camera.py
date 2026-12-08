"""Tests for USBCamera against a fake cv2."""

from __future__ import annotations

import importlib.machinery
import sys
import types
from unittest.mock import MagicMock

import numpy as np
import pytest

from monorobot.devices.base import DeviceConnectionError


def _install_fake_cv2(monkeypatch: pytest.MonkeyPatch, cap_openable: bool = True, cap_read_ok: bool = True):
    """Put a fake ``cv2`` in ``sys.modules`` and return ``(fake_cv2_module, fake_cap_instance)``.

    ``monkeypatch`` puts the real cv2 back after the test: popping it instead leaves its submodules behind,
    and the next ``import cv2`` fails as a partially initialized module.
    """
    cap = MagicMock()
    cap.isOpened.return_value = cap_openable
    cap.release = MagicMock()
    cap.set = MagicMock()

    def _get(prop):
        return {
            3: 640.0,   # CAP_PROP_FRAME_WIDTH
            4: 480.0,   # CAP_PROP_FRAME_HEIGHT
            5: 30.0,    # CAP_PROP_FPS
        }.get(prop, 0.0)
    cap.get.side_effect = _get

    frame = np.full((480, 640, 3), 128, dtype=np.uint8)
    cap.read.return_value = (cap_read_ok, frame if cap_read_ok else None)

    fake_cv2 = types.ModuleType("cv2")
    fake_cv2.__spec__ = importlib.machinery.ModuleSpec("cv2", loader=None)  # type: ignore[attr-defined]
    fake_cv2.VideoCapture = MagicMock(return_value=cap)  # type: ignore[attr-defined]
    fake_cv2.CAP_PROP_FRAME_WIDTH = 3  # type: ignore[attr-defined]
    fake_cv2.CAP_PROP_FRAME_HEIGHT = 4  # type: ignore[attr-defined]
    fake_cv2.CAP_PROP_FPS = 5  # type: ignore[attr-defined]
    fake_cv2.CAP_AVFOUNDATION, fake_cv2.CAP_V4L2 = 1200, 200  # type: ignore[attr-defined]
    fake_cv2.COLOR_BGR2RGB = 4  # type: ignore[attr-defined]
    fake_cv2.cvtColor = MagicMock(  # type: ignore[attr-defined]
        side_effect=lambda img, code: img[:, :, ::-1].copy()
    )
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)
    return fake_cv2, cap

@pytest.fixture(autouse=True)
def _real_cameras_allowed(switch_env):
    """Sim only off, so USBCamera goes to OpenCV: here OpenCV is always a fake, and nothing opens."""
    switch_env(MONOROBOT_SIM_ONLY=None)

@pytest.fixture
def fake_cv2(monkeypatch):
    return _install_fake_cv2(monkeypatch)

def test_default_name_uses_device_index(fake_cv2):
    from monorobot.devices.camera import USBCamera
    cam = USBCamera(device_index=3)
    assert cam.name == "usb_camera_3"

def test_explicit_name_overrides_default(fake_cv2):
    from monorobot.devices.camera import USBCamera
    cam = USBCamera(device_index=1, name="wrist_cam")
    assert cam.name == "wrist_cam"

def test_resolution_and_fps_stored(fake_cv2):
    from monorobot.devices.camera import USBCamera
    cam = USBCamera(device_index=0, resolution=(1920, 1080), fps=60)
    assert cam.resolution == (1920, 1080)
    assert cam.fps == 60

def test_connect_success(fake_cv2):
    from monorobot.devices.camera import USBCamera
    cam = USBCamera(device_index=0)
    assert cam.connect() is True
    assert cam.is_connected() is True

def test_connect_failure_when_device_wont_open(monkeypatch):
    _install_fake_cv2(monkeypatch, cap_openable=False)
    from monorobot.devices.camera import USBCamera
    cam = USBCamera(device_index=99)
    assert cam.connect() is False
    assert cam.is_connected() is False

def test_disconnect_is_idempotent(fake_cv2):
    from monorobot.devices.camera import USBCamera
    cam = USBCamera(device_index=0)
    cam.connect()
    cam.disconnect()
    cam.disconnect()
    assert not cam.is_connected()

def test_disconnect_when_never_connected_is_noop(fake_cv2):
    from monorobot.devices.camera import USBCamera
    cam = USBCamera(device_index=0)
    cam.disconnect()
    assert not cam.is_connected()

def test_get_frame_requires_connect(fake_cv2):
    from monorobot.devices.camera import USBCamera
    cam = USBCamera(device_index=0)
    with pytest.raises(DeviceConnectionError):
        cam.get_frame()

def test_get_frame_returns_rgb_uint8_hw3(fake_cv2):
    from monorobot.devices.camera import USBCamera
    cam = USBCamera(device_index=0)
    cam.connect()
    frame = cam.get_frame()
    assert frame.dtype == np.uint8
    assert frame.ndim == 3
    assert frame.shape[2] == 3

def test_get_frame_raises_on_read_failure(monkeypatch):
    _install_fake_cv2(monkeypatch, cap_openable=True, cap_read_ok=False)
    from monorobot.devices.camera import USBCamera
    cam = USBCamera(device_index=0)
    cam.connect()
    with pytest.raises(RuntimeError, match="failed to read"):
        cam.get_frame()

def test_get_reading_delegates_to_get_frame(fake_cv2):
    from monorobot.devices.camera import USBCamera
    cam = USBCamera(device_index=0)
    cam.connect()
    frame = cam.get_reading()
    assert frame.dtype == np.uint8
    assert frame.ndim == 3

def test_discover_probes_indices_and_returns_openable(monkeypatch):
    """Only indices 0 and 2 open; the Mac's slots 0 to 10 are probed, whatever OS runs the test."""
    cv2, _cap = _install_fake_cv2(monkeypatch)
    monkeypatch.setattr(sys, "platform", "darwin")

    def _factory(index, *args, **kwargs):
        cap = MagicMock()
        cap.isOpened.return_value = index in (0, 2)
        cap.get.side_effect = lambda p: {3: 640.0, 4: 480.0, 5: 30.0}.get(p, 0.0)
        cap.release = MagicMock()
        return cap

    cv2.VideoCapture = MagicMock(side_effect=_factory)  # type: ignore[attr-defined]

    from monorobot.devices.camera import USBCamera
    found = USBCamera.discover()
    assert len(found) == 2
    assert {c.device_index for c in found} == {0, 2}
    for c in found:
        assert not c.is_connected(), "discover() must return un-connected instances"

def test_discover_returns_empty_when_no_opencv(monkeypatch):
    monkeypatch.delitem(sys.modules, "cv2", raising=False)

    import importlib.util as u
    real_find_spec = u.find_spec

    def _no_cv2(name, *args, **kwargs):
        if name == "cv2":
            return None
        return real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(u, "find_spec", _no_cv2)

    from monorobot.devices.camera import USBCamera
    assert USBCamera.discover() == []

def test_metadata_includes_device_index(fake_cv2):
    from monorobot.devices.camera import USBCamera
    cam = USBCamera(device_index=2, name="workspace_cam", resolution=(1280, 720), fps=24)
    m = cam.get_metadata()
    assert m["kind"] == "camera"
    assert m["driver"] == "USBCamera"
    assert m["device_index"] == 2
    assert m["resolution"] == [1280, 720]
    assert m["fps"] == 24
    assert m["connected"] is False


def test_on_linux_discover_probes_the_nodes_sysfs_lists(monkeypatch, tmp_path):
    """Every /dev/videoN that sysfs lists, above video10 too, and no other."""
    from monorobot.devices.camera import usb

    cv2, _cap = _install_fake_cv2(monkeypatch)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(usb, "V4L_SYSFS", tmp_path)
    for n in (0, 1, 12, 13):
        (tmp_path / f"video{n}").mkdir()
    asked = []

    def _factory(index, *args, **kwargs):
        asked.append((index, *args))
        cap = MagicMock()
        cap.isOpened.return_value = index in (0, 12)
        cap.get.side_effect = lambda p: {3: 640.0, 4: 480.0, 5: 30.0}.get(p, 0.0)
        return cap

    cv2.VideoCapture = MagicMock(side_effect=_factory)  # type: ignore[attr-defined]
    found = usb.USBCamera.discover()
    assert [c.device_index for c in found] == [0, 12]
    assert asked == [(0, 200), (1, 200), (12, 200), (13, 200)]

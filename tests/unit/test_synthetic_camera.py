"""Tests for the synthetic camera and the camera test switches.

OpenCV is a fake that records every ``VideoCapture`` call, so no test opens a camera or raises the macOS prompt.
"""

from __future__ import annotations

import importlib.machinery
import sys
import types
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from monorobot.devices import scan
from monorobot.devices.base import DeviceConnectionError
from monorobot.devices.camera import USBCamera, synthetic
from monorobot.devices.camera.synthetic import SyntheticCamera, render
from monorobot.devices.registry import device_class

pytestmark = pytest.mark.unit


@pytest.fixture
def cv2(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    """A fake OpenCV whose ``VideoCapture`` records each call and never opens anything."""
    fake = types.ModuleType("cv2")
    fake.__spec__ = importlib.machinery.ModuleSpec("cv2", loader=None)  # type: ignore[attr-defined]
    fake.opened = []  # type: ignore[attr-defined]

    def video_capture(index: int, *backend: int) -> Any:
        fake.opened.append(index)  # type: ignore[attr-defined]
        raise AssertionError(f"a real camera was asked for: slot {index}")

    fake.VideoCapture = video_capture  # type: ignore[attr-defined]
    fake.CAP_AVFOUNDATION, fake.CAP_V4L2 = 1200, 200  # type: ignore[attr-defined]
    fake.imwrite = MagicMock(return_value=True)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "cv2", fake)
    return fake


class Clock:
    """A clock that moves only when someone sleeps on it."""

    def __init__(self) -> None:
        self.now = 50.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(round(seconds, 6))
        self.now += seconds


def test_frames_have_the_right_shape_and_change_between_reads() -> None:
    camera = SyntheticCamera(fps=0)
    assert camera.connect() and camera.is_connected()
    first, second = camera.get_frame(), camera.get_frame()
    assert first.shape == (480, 640, 3) and first.dtype == np.uint8
    assert second.shape == first.shape
    assert not np.array_equal(first, second)
    assert scan.picture_kind(first) == "color"
    assert camera.frames_sent == 2
    camera.disconnect()
    assert not camera.is_connected()


def test_the_requested_size_is_kept() -> None:
    camera = SyntheticCamera(resolution=(320, 240), fps=0)
    camera.connect()
    assert camera.get_frame().shape == (240, 320, 3)
    assert not SyntheticCamera(resolution=(0, 240)).connect()


def test_the_bar_moves_and_the_frame_number_is_drawn() -> None:
    a, b = render(1), render(2)
    bar_a = np.flatnonzero((a[200:300] == 255).all(axis=(0, 2)))
    bar_b = np.flatnonzero((b[200:300] == 255).all(axis=(0, 2)))
    assert bar_b[0] - bar_a[0] == synthetic.BAR_STEP
    corner = slice(0, 7 * synthetic.DIGIT_SCALE)
    assert (render(1)[corner, corner] == 0).any()   # black digit cells on the white box
    assert not np.array_equal(render(1)[corner, corner], render(8)[corner, corner])


def test_two_test_cameras_never_look_the_same() -> None:
    assert not np.array_equal(render(1, device_index=0), render(1, device_index=1))


def test_frames_come_at_the_requested_rate() -> None:
    clock = Clock()
    camera = SyntheticCamera(fps=10, clock=clock, sleep=clock.sleep)
    camera.connect()
    for _ in range(3):
        camera.get_frame()
    assert clock.sleeps == [0.1, 0.1]   # the first frame is ready at once
    clock.now += 5   # a slow reader gets the next frame at once, and no burst after it
    camera.get_frame()
    camera.get_frame()
    assert clock.sleeps == [0.1, 0.1, 0.1]


def test_a_frame_before_connect_is_refused() -> None:
    with pytest.raises(DeviceConnectionError):
        SyntheticCamera().get_frame()


def test_metadata_says_it_is_synthetic() -> None:
    camera = SyntheticCamera(device_index=2)
    assert camera.name == "test_camera_2"
    meta = camera.get_metadata()
    assert (meta["kind"], meta["device_index"], meta["synthetic"]) == ("camera", 2, True)


def test_a_covered_slot_is_the_test_pattern_and_opencv_is_never_asked(switch_env, cv2: types.ModuleType) -> None:
    switch_env(MONOROBOT_FAKE_CAMERAS="2")
    camera = USBCamera(device_index=1, name="wrist")
    assert camera.connect() is True and camera.is_connected()
    frame = camera.get_frame()
    assert frame.shape == (480, 640, 3) and frame.dtype == np.uint8
    assert camera.get_metadata()["synthetic"] is True
    camera.disconnect()
    assert not camera.is_connected()
    assert cv2.opened == []


def test_a_camera_device_from_robot_yaml_gets_the_test_pattern(switch_env, cv2: types.ModuleType) -> None:
    switch_env(MONOROBOT_FAKE_CAMERAS="1")
    camera = device_class("camera")(name="camera", device_index=0)
    assert camera.connect()
    assert camera.get_frame().shape == (480, 640, 3)
    assert cv2.opened == []


@pytest.mark.parametrize("switches, index", [
    ({}, 0),                                                      # the tests' default: sim only, no fakes
    ({"MONOROBOT_FAKE_CAMERAS": "1"}, 1),                         # past the fakes, under sim only
    ({"MONOROBOT_SIM_ONLY": None, "MONOROBOT_FAKE_CAMERAS": "1"}, 1),   # any fake: only fakes open
])
def test_a_slot_the_switches_dont_cover_refuses_to_open(
    switch_env, cv2: types.ModuleType, caplog: pytest.LogCaptureFixture, switches: dict[str, str | None], index: int,
) -> None:
    switch_env(**switches)
    camera = USBCamera(device_index=index)
    assert camera.connect() is False
    assert not camera.is_connected()
    assert cv2.opened == []
    assert "not a test camera" in caplog.text


def test_discover_lists_the_test_cameras_without_opening_any(switch_env, cv2: types.ModuleType) -> None:
    assert USBCamera.discover() == []
    switch_env(MONOROBOT_FAKE_CAMERAS="3")
    found = USBCamera.discover()
    assert [c.device_index for c in found] == [0, 1, 2]
    assert not any(c.is_connected() for c in found)
    assert [c.device_index for c in SyntheticCamera.discover()] == [0, 1, 2]
    assert cv2.opened == []


def test_sim_only_scans_find_no_camera_and_open_none(cv2: types.ModuleType) -> None:
    logged: list[str] = []
    assert scan.scan_cameras(log=logged.append) == []
    assert cv2.opened == []
    assert logged == ["Using 0 test cameras. No real camera is opened"]


@pytest.mark.parametrize("sim_only", ["1", None])
def test_scans_report_the_test_cameras(switch_env, cv2: types.ModuleType, sim_only: str | None) -> None:
    switch_env(MONOROBOT_SIM_ONLY=sim_only, MONOROBOT_FAKE_CAMERAS="2")
    found = scan.scan_cameras()
    assert [(c.index, c.width, c.height, c.fps, c.picture, c.name, c.snapshot) for c in found] == [
        (0, 640, 480, 30.0, "color", "Test camera 1", None),
        (1, 640, 480, 30.0, "color", "Test camera 2", None),
    ]
    assert cv2.opened == []


def test_a_test_camera_snapshot_is_written_by_opencv(switch_env, cv2: types.ModuleType, tmp_path: Path) -> None:
    switch_env(MONOROBOT_FAKE_CAMERAS="1")
    (slot,) = scan.scan_cameras(tmp_path)
    assert slot.snapshot == tmp_path / "camera-0.png"
    (call,) = cv2.imwrite.call_args_list
    path, frame = call.args
    assert path == str(tmp_path / "camera-0.png")
    assert np.array_equal(frame, render(1)[:, :, ::-1])   # BGR, as OpenCV writes
    assert cv2.opened == []


def test_no_opencv_means_no_test_camera_snapshot(switch_env, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    switch_env(MONOROBOT_FAKE_CAMERAS="1")
    monkeypatch.setattr(scan, "_module_available", lambda name: False)
    (slot,) = scan.scan_cameras(tmp_path)
    assert slot.snapshot is None and slot.picture == "color"


def test_the_module_lists_what_it_exports() -> None:
    assert set(synthetic.__all__) <= set(dir(synthetic))

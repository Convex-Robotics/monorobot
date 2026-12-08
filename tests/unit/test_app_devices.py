"""The App's devices: short type names, optional devices, devices a run leaves out."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pytest
import yaml

from examples.custom_robot.fake_arm import FakeArm  # noqa: F401 - registers the fake_arm slug
from monorobot.devices.camera.usb import USBCamera
from monorobot.devices.microphone.usb import USBMicrophone
from monorobot.devices.registry import device_class
from monorobot.devices.speaker.usb import USBSpeaker
from monorobot.sdk.app import App
from monorobot.sdk.app_config import AppConfig
from tests.unit.app_device_helpers import CountingCamera

FAILING = "tests.unit.app_device_helpers.FailingCamera"
COUNTING = "tests.unit.app_device_helpers.CountingCamera"


@pytest.mark.parametrize(("short", "slug", "cls"), [
    ("camera", "usb_camera", USBCamera),
    ("microphone", "usb_microphone", USBMicrophone),
    ("speaker", "usb_speaker", USBSpeaker),
])
def test_short_names_and_slugs_resolve_to_the_class_paths_class(short: str, slug: str, cls: type) -> None:
    path = f"{cls.__module__}.{cls.__name__}"
    assert device_class(short) is device_class(slug) is device_class(path) is cls


def test_the_app_builds_a_short_named_device_from_its_class(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_camera(self: Any) -> bool:
        raise AssertionError("a test must never open a camera")

    monkeypatch.setattr(USBCamera, "connect", no_camera)

    class Robot:
        def __init__(self) -> None:
            self.attached: dict[str, Any] = {}

        def attach_device(self, name: str, device: Any) -> None:
            self.attached[name] = device

    config = AppConfig.from_dict({
        "robot": {"type": "fake_arm"},
        "devices": [{"name": "wrist", "type": "camera", "kwargs": {"device_index": 3}}],
    })
    robot = Robot()
    App(config)._attach_devices_from_config(robot, config.devices)
    wrist = robot.attached["wrist"]
    assert type(wrist) is USBCamera and (wrist.name, wrist.device_index) == ("wrist", 3)


class _Recorder(App):
    default_rate_hz = 100

    def setup(self) -> None:
        self.devices_seen = sorted(self.robot.devices)
        self.shutdowns = 0

    def loop(self) -> None:
        if self.tick >= 2:
            self.finish()

    def on_shutdown(self) -> None:
        self.shutdowns += 1


def _yaml(tmp_path: Path, devices: list[dict[str, Any]]) -> Path:
    path = tmp_path / "robot.yaml"
    path.write_text(yaml.safe_dump({
        "rate_hz": 100, "robot": {"type": "fake_arm", "isolate": False}, "devices": devices,
    }))
    return path


def test_an_optional_camera_that_does_not_open_is_left_out_and_the_app_runs(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    path = _yaml(tmp_path, [
        {"name": "wrist", "type": FAILING, "required": False},
        {"name": "room", "type": COUNTING},
    ])
    app = _Recorder.from_config(path)
    with caplog.at_level(logging.WARNING):
        assert app.run() == 0
    assert app.devices_seen == ["room"]
    assert app.shutdowns == 1
    assert "camera wrist not found, running without it" in caplog.text


def test_a_required_camera_that_does_not_open_fails_the_start(tmp_path: Path) -> None:
    app = _Recorder.from_config(_yaml(tmp_path, [{"name": "wrist", "type": FAILING}]))
    with pytest.raises(RuntimeError, match="device 'wrist' did not start"):
        app.run()
    assert not hasattr(app, "shutdowns")      # setup() never ran
    assert not app.robot.is_connected()


def test_an_optional_device_that_cannot_even_be_built_is_left_out(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    path = _yaml(tmp_path, [{"name": "wrist", "type": "no_such_module.Camera", "required": False}])
    app = _Recorder.from_config(path)
    with caplog.at_level(logging.WARNING):
        assert app.run() == 0
    assert app.devices_seen == []
    assert "device wrist not found, running without it" in caplog.text


def test_a_required_device_that_cannot_be_built_fails_the_start(tmp_path: Path) -> None:
    app = _Recorder.from_config(_yaml(tmp_path, [{"name": "wrist", "type": "no_such_module.Camera"}]))
    with pytest.raises(ModuleNotFoundError):
        app.run()


def test_a_device_the_run_leaves_out_is_never_opened(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(CountingCamera, "built", 0)
    monkeypatch.setattr(CountingCamera, "opened", 0)
    path = _yaml(tmp_path, [
        {"name": "wrist", "type": COUNTING, "required": False, "kwargs": {"device_index": 0}},
        {"name": "room", "type": COUNTING, "kwargs": {"device_index": 1}},
    ])
    app = _Recorder.from_config(path, leave_out_devices=["wrist"])
    assert [dev.name for dev in app.config.devices] == ["room"]
    assert app.run() == 0
    assert app.devices_seen == ["room"]
    assert (CountingCamera.built, CountingCamera.opened) == (1, 1)


def test_a_required_device_cannot_be_left_out(tmp_path: Path) -> None:
    path = _yaml(tmp_path, [{"name": "room", "type": COUNTING}])
    with pytest.raises(ValueError, match="'room' is required"):
        App.from_config(path, leave_out_devices=["room"])

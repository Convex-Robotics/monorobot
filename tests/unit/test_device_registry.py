"""Unit tests for ``devices.registry.device_kind`` and ``device_class``: every way a ``robot.yaml`` names a device."""

from __future__ import annotations

import pytest

from monorobot.devices.registry import DEVICE_KINDS, SHORT_NAMES, device_class, device_kind

SPELLINGS = {
    "camera": ("camera", "usb_camera", "monorobot.devices.camera.usb.USBCamera", "monorobot.devices.camera.USBCamera"),
    "microphone": (
        "microphone", "usb_microphone", "monorobot.devices.microphone.usb.USBMicrophone",
        "monorobot.devices.microphone.USBMicrophone",
    ),
    "speaker": ("speaker", "usb_speaker", "monorobot.devices.speaker.usb.USBSpeaker",
                "monorobot.devices.speaker.USBSpeaker"),
}


def test_the_kinds_are_camera_microphone_and_speaker() -> None:
    assert DEVICE_KINDS == ("camera", "microphone", "speaker")
    assert set(SPELLINGS) == set(DEVICE_KINDS)
    assert "audio" not in SHORT_NAMES   # audio is only the env extra


@pytest.mark.parametrize("kind, spelling", [(k, s) for k, spellings in SPELLINGS.items() for s in spellings])
def test_every_spelling_of_a_kind(kind: str, spelling: str) -> None:
    assert device_kind(spelling) == kind


@pytest.mark.parametrize("value", [
    "", "audio", "Camera", "usb_lidar", "lidar", "acme.devices.camera.Cam", "monorobot.devices.camera",
    "monorobot.devices.camera.", "monorobot.devices.lidar.usb.Lidar", "monorobot.devices.cameras.X",
    "xmonorobot.devices.camera.usb.USBCamera", None, 3,
])
def test_an_unknown_type_has_no_kind(value) -> None:
    assert device_kind(value) is None


@pytest.mark.parametrize("kind", DEVICE_KINDS)
def test_every_spelling_opens_the_same_class(kind: str) -> None:
    classes = {device_class(spelling) for spelling in SPELLINGS[kind]}
    assert len(classes) == 1
    assert device_class(kind) is device_class(SHORT_NAMES[kind])


def test_device_class_names_the_camera_class() -> None:
    from monorobot.devices.camera import USBCamera

    assert device_class("camera") is device_class("usb_camera") is USBCamera
    assert device_class("monorobot.devices.camera.usb.USBCamera") is USBCamera


def test_device_class_imports_any_class_path() -> None:
    from monorobot.devices.base import Device

    assert device_class("monorobot.devices.base.Device") is Device
    with pytest.raises(ModuleNotFoundError):
        device_class("no_such_package.Thing")
    with pytest.raises(AttributeError):
        device_class("monorobot.devices.base.NoSuchClass")


@pytest.mark.parametrize("value", ["lidar", "audio", "", ".Thing", "monorobot."])
def test_device_class_refuses_what_is_not_a_device_type(value: str) -> None:
    with pytest.raises(ValueError, match="Unknown device type"):
        device_class(value)

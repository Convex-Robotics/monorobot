"""Unit tests for devices.registry, the lazy-import dispatch layer."""

from __future__ import annotations

import pytest

from monorobot.devices.registry import (
    _DEVICE_MAP,
    discover_devices,
    list_device_types,
    load_device,
)


def test_list_device_types_returns_registered_slugs():
    kinds = list_device_types()
    assert "usb_camera" in kinds
    assert "usb_microphone" in kinds
    assert "usb_speaker" in kinds
    assert kinds == sorted(kinds)

def test_map_entries_point_at_kind_packages_not_submodules():
    for slug, (module_path, class_name) in _DEVICE_MAP.items():
        assert not module_path.endswith(".usb"), (
            f"{slug!r} points at submodule {module_path!r}; should point at "
            "the kind package instead."
        )
        assert module_path.startswith("monorobot.devices."), (
            f"{slug!r} module_path {module_path!r} doesn't live in the "
            "devices namespace."
        )

def test_load_device_unknown_kind_raises_with_helpful_message():
    with pytest.raises(ValueError, match="Unknown device kind"):
        load_device("nonexistent_thing", name="x")

def test_load_device_usb_camera_returns_class_instance():
    cam = load_device("usb_camera", name="test_cam", device_index=0)
    from monorobot.devices.camera import USBCamera
    assert isinstance(cam, USBCamera)
    assert cam.name == "test_cam"
    assert cam.device_index == 0
    assert not cam.is_connected()

def test_load_device_usb_microphone_returns_class_instance():
    mic = load_device(
        "usb_microphone", name="test_mic", sample_rate=16000
    )
    from monorobot.devices.microphone import USBMicrophone
    assert isinstance(mic, USBMicrophone)
    assert mic.name == "test_mic"
    assert mic.sample_rate == 16000
    assert not mic.is_connected()

def test_load_device_usb_speaker_returns_class_instance():
    spk = load_device(
        "usb_speaker", name="test_spk", sample_rate=22050
    )
    from monorobot.devices.speaker import USBSpeaker
    assert isinstance(spk, USBSpeaker)
    assert spk.name == "test_spk"
    assert not spk.is_connected()

def test_discover_devices_unknown_kind_raises():
    with pytest.raises(ValueError, match="Unknown device kind"):
        discover_devices("nonexistent_thing")

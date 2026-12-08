"""Unit tests for ``monorobot.devices.avfoundation``: AVFoundation's camera list and OpenCV's order.

A stand-in answers for the Objective-C runtime: no framework loads, no camera is listed or opened.
"""

from __future__ import annotations

import contextlib
import sys
from collections.abc import Iterator
from typing import Any

import pytest

from monorobot.devices import avfoundation
from monorobot.devices.avfoundation import CaptureDevice, Unavailable, capture_devices, opencv_sort_key

pytestmark = pytest.mark.unit

# What a Mac's AVFoundation answers, video devices in the system's order.
REALSENSE = {"localizedName": "Intel(R) RealSense(TM) Depth Camera 435i Depth", "uniqueID": "0x123000080860b3a",
             "modelID": "UVC Camera VendorID_32902 ProductID_2874", "deviceType": "AVCaptureDeviceTypeExternal"}
MACBOOK = {"localizedName": "MacBook Pro Camera", "uniqueID": "6C707041-05AC-0010-0005-000000000001",
           "modelID": "MacBook Pro Camera", "deviceType": "AVCaptureDeviceTypeBuiltInWideAngleCamera"}
# AVFoundation's constant for a Mac's own camera, as the framework exports it.
CONSTANTS = {"AVCaptureDeviceTypeBuiltInWideAngleCamera": "AVCaptureDeviceTypeBuiltInWideAngleCamera"}
CAPTURE_CARD = {"localizedName": "Capture card", "uniqueID": "0x1410000c4564ab", "modelID": ""}


class Runtime:
    """Stands in for the Objective-C runtime: devices are dicts of their string properties."""

    def __init__(self, lists: dict[str, list[dict[str, str]]], constants: dict[str, str] = CONSTANTS) -> None:
        self.lists = lists
        self.constants = constants
        self.asked: list[str] = []
        self.pools = 0
        self.open_pools = 0

    @contextlib.contextmanager
    def pool(self) -> Iterator[None]:
        self.pools += 1
        self.open_pools += 1
        try:
            yield
        finally:
            self.open_pools -= 1

    def media_devices(self, media_type: str) -> list[Any]:
        assert self.open_pools == 1, "the list is asked for inside an autorelease pool"
        self.asked.append(media_type)
        if media_type not in self.lists:
            raise Unavailable(f"AVFoundation has no {media_type}")
        return list(self.lists[media_type])

    def text_property(self, obj: Any, name: str) -> str | None:
        assert self.open_pools == 1
        return obj.get(name)

    def constant_text(self, name: str) -> str | None:
        assert self.open_pools == 1
        return self.constants.get(name)


def test_the_video_devices_then_the_muxed_ones_in_the_systems_order() -> None:
    runtime = Runtime({"AVMediaTypeVideo": [MACBOOK, REALSENSE], "AVMediaTypeMuxed": [CAPTURE_CARD]})
    assert capture_devices(runtime) == [
        CaptureDevice(name="MacBook Pro Camera", unique_id="6C707041-05AC-0010-0005-000000000001",
                      model_id="MacBook Pro Camera", device_type="AVCaptureDeviceTypeBuiltInWideAngleCamera",
                      built_in=True),
        CaptureDevice(name="Intel(R) RealSense(TM) Depth Camera 435i Depth", unique_id="0x123000080860b3a",
                      model_id="UVC Camera VendorID_32902 ProductID_2874", device_type="AVCaptureDeviceTypeExternal",
                      built_in=False),
        # "" is no model id; no deviceType (before macOS 10.15) says nothing about being built in.
        CaptureDevice(name="Capture card", unique_id="0x1410000c4564ab", model_id=None, device_type=None,
                      built_in=None),
    ]
    assert runtime.asked == ["AVMediaTypeVideo", "AVMediaTypeMuxed"] == list(avfoundation.MEDIA_TYPES)
    assert (runtime.pools, runtime.open_pools) == (1, 0)


def test_a_device_that_says_nothing_is_kept_in_its_place() -> None:
    # Dropping it would move every later camera off its OpenCV slot.
    runtime = Runtime({"AVMediaTypeVideo": [{}, REALSENSE], "AVMediaTypeMuxed": []})
    blank, realsense = capture_devices(runtime)
    assert blank == CaptureDevice(name="", unique_id=None, model_id=None, device_type=None, built_in=None)
    assert realsense.unique_id == "0x123000080860b3a"


def test_without_the_built_in_constant_no_device_says_it_is_built_in() -> None:
    runtime = Runtime({"AVMediaTypeVideo": [MACBOOK, REALSENSE], "AVMediaTypeMuxed": []}, constants={})
    assert [(d.device_type, d.built_in) for d in capture_devices(runtime)] == [
        ("AVCaptureDeviceTypeBuiltInWideAngleCamera", None), ("AVCaptureDeviceTypeExternal", None),
    ]


def test_no_cameras() -> None:
    assert capture_devices(Runtime({"AVMediaTypeVideo": [], "AVMediaTypeMuxed": []})) == []


def test_a_failed_question_raises_and_the_pool_still_ends() -> None:
    runtime = Runtime({"AVMediaTypeVideo": [MACBOOK]})
    with pytest.raises(Unavailable, match="AVMediaTypeMuxed"):
        capture_devices(runtime)
    assert (runtime.pools, runtime.open_pools) == (1, 0)


def test_opencvs_order_is_by_unique_id_as_nsstring_compare_has_it() -> None:
    # [d1.uniqueID compare:d2.uniqueID]: case sensitive, character by character ("0" < "6" < "B" < "a").
    ids = ["6C707041-05AC-0010-0005-000000000001", "a1", "0x123000080860b3a", "B1", "0x1410000c4564ab", "0x12", None]
    assert sorted(ids, key=opencv_sort_key) == [
        None, "0x12", "0x123000080860b3a", "0x1410000c4564ab", "6C707041-05AC-0010-0005-000000000001", "B1", "a1",
    ]


def test_this_macs_cameras_in_opencvs_order() -> None:
    devices = capture_devices(Runtime({"AVMediaTypeVideo": [MACBOOK, REALSENSE], "AVMediaTypeMuxed": []}))
    ordered = sorted(devices, key=lambda device: opencv_sort_key(device.unique_id))
    assert [device.name for device in ordered] == ["Intel(R) RealSense(TM) Depth Camera 435i Depth",
                                                   "MacBook Pro Camera"]


def test_other_systems_cannot_ask(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    avfoundation._runtime.cache_clear()
    try:
        with pytest.raises(Unavailable, match="only on macOS"):
            capture_devices()
    finally:
        avfoundation._runtime.cache_clear()


def test_the_module_lists_what_it_exports() -> None:
    assert set(avfoundation.__all__) <= set(dir(avfoundation))

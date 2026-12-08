"""Unit tests for ``monorobot.devices.camera_names``: the cameras' names in OpenCV's order, nothing opened.

Neither AVFoundation nor ``system_profiler`` is asked here: their answers are recorded fixtures.
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from monorobot import proc
from monorobot.devices import camera_names
from monorobot.devices.avfoundation import CaptureDevice, Unavailable
from monorobot.devices.camera_names import (
    CameraName,
    camera_kind,
    display_name,
    fresh_names,
    from_device,
    list_names,
    named_view,
    opencv_order,
    parse_system_profiler,
    usb_ids,
)
from monorobot.devices.scan import CameraSlot
from monorobot.serve.cameras import merge
from tests.unit.v4l_fakes import Sysfs, layout

pytestmark = pytest.mark.unit

_RUN_SYSTEM_PROFILER = camera_names._run_system_profiler   # the real one, before the fixture below replaces it

# `system_profiler SPCameraDataType -json` on a Mac with its own camera, the D435i and a USB webcam.
RECORDED = {
    "SPCameraDataType": [
        {"_name": "FaceTime HD Camera", "spcamera_model-id": "FaceTime HD Camera",
         "spcamera_unique-id": "47B4B64B70674B9CAD2BAE273A71F4B5"},
        {"_name": "Intel(R) RealSense(TM) Depth Camera 435i RGB",
         "spcamera_model-id": "UVC Camera VendorID_32902 ProductID_2874",
         "spcamera_unique-id": "0x1420000080860b3a"},
        {"_name": "USB 2.0 Camera", "spcamera_model-id": "UVC Camera VendorID_3141 ProductID_25771",
         "spcamera_unique-id": "0x1410000c4564ab"},
    ],
}


# AVFoundation's answer on a Mac with the D435i, its own camera and a USB webcam, in the system's order
# (``devicesWithMediaType:``). OpenCV numbers them by unique id: the D435i is slot 0 (its id is
# "0x123..."), the webcam slot 1 ("0x141..."), the Mac's camera slot 2 ("6C70...").
DEVICES = [
    CaptureDevice(name="MacBook Pro Camera", unique_id="6C707041-05AC-0010-0005-000000000001",
                  model_id="MacBook Pro Camera", device_type="AVCaptureDeviceTypeBuiltInWideAngleCamera",
                  built_in=True),
    CaptureDevice(name="USB 2.0 Camera", unique_id="0x1410000c4564ab",
                  model_id="UVC Camera VendorID_3141 ProductID_25771", device_type="AVCaptureDeviceTypeExternal",
                  built_in=False),
    CaptureDevice(name="Intel(R) RealSense(TM) Depth Camera 435i Depth", unique_id="0x123000080860b3a",
                  model_id="UVC Camera VendorID_32902 ProductID_2874", device_type="AVCaptureDeviceTypeExternal",
                  built_in=False),
]
# The same cameras as system_profiler lists them, in yet another order.
PROFILED = {
    "SPCameraDataType": [
        {"_name": "Intel(R) RealSense(TM) Depth Camera 435i Depth",
         "spcamera_model-id": "UVC Camera VendorID_32902 ProductID_2874", "spcamera_unique-id": "0x123000080860b3a"},
        {"_name": "MacBook Pro Camera", "spcamera_model-id": "MacBook Pro Camera",
         "spcamera_unique-id": "6C707041-05AC-0010-0005-000000000001"},
        {"_name": "USB 2.0 Camera", "spcamera_model-id": "UVC Camera VendorID_3141 ProductID_25771",
         "spcamera_unique-id": "0x1410000c4564ab"},
    ],
}


class Lister:
    """Stands in for asking AVFoundation: counts the calls and answers ``devices``, or raises ``error``."""

    def __init__(self, devices: list[CaptureDevice] = DEVICES) -> None:
        self.devices = list(devices)
        self.error: Exception | None = None
        self.calls = 0

    def __call__(self) -> list[CaptureDevice]:
        self.calls += 1
        if self.error is not None:
            raise self.error
        return list(self.devices)


class Profiler:
    """Stands in for running ``system_profiler``: counts the runs and answers ``text``."""

    def __init__(self, text: str | None = json.dumps(RECORDED)) -> None:
        self.text = text
        self.runs = 0

    def __call__(self) -> str | None:
        self.runs += 1
        return self.text


@pytest.fixture(autouse=True)
def profiler(monkeypatch: pytest.MonkeyPatch) -> Profiler:
    fake = Profiler()
    monkeypatch.setattr(camera_names, "_run_system_profiler", fake)
    camera_names.clear_cache()
    yield fake
    camera_names.clear_cache()


@pytest.fixture(autouse=True)
def lister(monkeypatch: pytest.MonkeyPatch) -> Lister:
    fake = Lister()
    monkeypatch.setattr(camera_names, "_list_capture_devices", fake)
    return fake


@pytest.fixture
def no_avfoundation(lister: Lister) -> Lister:
    lister.error = Unavailable("could not load the Objective-C runtime or AVFoundation")
    return lister


@pytest.fixture
def a_mac(switch_env, monkeypatch: pytest.MonkeyPatch) -> None:
    switch_env(MONOROBOT_SIM_ONLY=None)
    monkeypatch.setattr(sys, "platform", "darwin")


def test_an_avfoundation_device_gives_a_name_ids_and_a_kind() -> None:
    macbook, webcam, realsense = (from_device(device) for device in DEVICES)
    # macOS names the D435i's depth module "... Depth": the name keeps that view, as Linux names each view.
    assert realsense == CameraName(
        name="Intel RealSense D435i \u00b7 depth", model_id="UVC Camera VendorID_32902 ProductID_2874",
        unique_id="0x123000080860b3a", vid="8086", pid="0b3a", kind="realsense", view="depth",
    )
    assert (webcam.name, webcam.vid, webcam.pid, webcam.kind) == ("USB 2.0 Camera", "0c45", "64ab", "usb")
    assert (macbook.name, macbook.model_id, macbook.unique_id, macbook.vid, macbook.kind) == (
        "MacBook Pro Camera", "MacBook Pro Camera", "6C707041-05AC-0010-0005-000000000001", None, "builtin",
    )
    assert from_device(CaptureDevice(name="", unique_id=None, model_id=None)).name == "Camera"
    # No USB vendor id, but AVFoundation says it isn't the Mac's own: an iPhone used as a camera.
    iphone = CaptureDevice(name="iPhone Camera", unique_id="9A3F", model_id="iPhone15,3",
                           device_type="AVCaptureDeviceTypeContinuityCamera", built_in=False)
    assert from_device(iphone).kind == "usb"


def test_opencvs_order_is_by_unique_id() -> None:
    names = opencv_order(from_device(device) for device in DEVICES)
    assert [n.unique_id for n in names] == [
        "0x123000080860b3a", "0x1410000c4564ab", "6C707041-05AC-0010-0005-000000000001",
    ]


def test_a_recorded_answer_gives_names_ids_and_kinds() -> None:
    builtin, realsense, webcam = parse_system_profiler(RECORDED)
    assert builtin == CameraName(
        name="FaceTime HD Camera", model_id="FaceTime HD Camera", unique_id="47B4B64B70674B9CAD2BAE273A71F4B5",
        vid=None, pid=None, kind="builtin",
    )
    assert realsense == CameraName(
        name="Intel RealSense D435i \u00b7 color", model_id="UVC Camera VendorID_32902 ProductID_2874",
        unique_id="0x1420000080860b3a", vid="8086", pid="0b3a", kind="realsense", view="color",
    )
    assert (webcam.name, webcam.vid, webcam.pid, webcam.kind) == ("USB 2.0 Camera", "0c45", "64ab", "usb")
    assert list(realsense.to_dict()) == ["name", "model_id", "unique_id", "vid", "pid", "kind", "view"]


def test_usb_ids_are_four_hex_digits_from_decimal_or_hex() -> None:
    assert usb_ids("UVC Camera VendorID_32902 ProductID_2874") == ("8086", "0b3a")
    assert usb_ids("UVC Camera VendorID_0x8086 ProductID_0x0B3A") == ("8086", "0b3a")
    assert usb_ids("UVC Camera VendorID_1133 ProductID_2085") == ("046d", "0825")
    assert usb_ids("FaceTime HD Camera") == (None, None)
    assert usb_ids(None) == (None, None)


@pytest.mark.parametrize("raw, shown", [
    ("Intel(R) RealSense(TM) Depth Camera 435i RGB", "Intel RealSense D435i"),
    ("Intel(R) RealSense(TM) Depth Camera 455  RGB", "Intel RealSense D455"),
    ("Intel® RealSense™ Depth Camera 405", "Intel RealSense D405"),
    ("FaceTime HD Camera", "FaceTime HD Camera"),
    ("  USB   2.0  Camera ", "USB 2.0 Camera"),
    ("Webcam(TM) 4K", "Webcam 4K"),
])
def test_display_names_drop_trademark_marks(raw: str, shown: str) -> None:
    assert display_name(raw) == shown


@pytest.mark.parametrize("raw, view", [
    ("Intel(R) RealSense(TM) Depth Camera 435i RGB", "color"),
    ("Intel(R) RealSense(TM) Depth Camera 455 Color", "color"),
    ("Intel(R) RealSense(TM) Depth Camera 435i Colour", "color"),
    ("Intel(R) RealSense(TM) Depth Camera 435i Infrared", "infrared"),
    ("Intel(R) RealSense(TM) Depth Camera 435i IR", "infrared"),
    ("Intel(R) RealSense(TM) Depth Camera 435i Depth", "depth"),
    # "Depth Camera" is the model's own name, not a view; a name that ends at the model says none.
    ("Intel(R) RealSense(TM) Depth Camera 435i", None),
    ("Intel® RealSense™ Depth Camera 405", None),
    ("Intel(R) RealSense(TM) Depth Camera 435i Y", None),
    # Only a depth camera's name says a view.
    ("USB Camera RGB", None),
    ("FaceTime HD Camera", None),
])
def test_a_depth_cameras_own_mac_name_says_its_view(raw: str, view: str | None) -> None:
    assert named_view(raw) == view
    device = CaptureDevice(name=raw, unique_id="0x1420000080860b3a",
                           model_id="UVC Camera VendorID_32902 ProductID_2874")
    named = from_device(device)
    assert named.view == (view if named.kind == "realsense" else None)
    assert named.name == display_name(raw) + (f" \u00b7 {named.view}" if named.view else "")


def test_the_recovered_macs_two_cameras() -> None:
    names = opencv_order(from_device(d) for d in [
        CaptureDevice(name="MacBook Pro Camera", unique_id="6C707041-05AC-0010-0005-000000000001",
                      model_id="MacBook Pro Camera", built_in=True),
        CaptureDevice(name="Intel(R) RealSense(TM) Depth Camera 435i RGB", unique_id="0x24000080860b3a",
                      model_id="UVC Camera VendorID_32902 ProductID_2874", built_in=False),
    ])
    assert [(n.name, n.kind, n.view) for n in names] == [
        ("Intel RealSense D435i \u00b7 color", "realsense", "color"), ("MacBook Pro Camera", "builtin", None)]


def test_kinds() -> None:
    assert camera_kind("Intel(R) RealSense(TM) Depth Camera 435i RGB", "8086") == "realsense"
    assert camera_kind("Intel(R) RealSense(TM) Depth Camera 435i Depth", "8086", built_in=False) == "realsense"
    assert camera_kind("FaceTime HD Camera", None) == "builtin"
    assert camera_kind("FaceTime HD Camera (Built-in)", "05ac") == "builtin"
    assert camera_kind("USB 2.0 Camera", "0c45") == "usb"
    # The system doesn't say (system_profiler): no USB vendor id means it isn't on USB.
    assert camera_kind("MacBook Pro Camera", None) == "builtin"
    # AVFoundation says (its deviceType), and its word wins.
    assert camera_kind("MacBook Pro Camera", None, built_in=True) == "builtin"
    assert camera_kind("iPhone Camera", None, built_in=False) == "usb"
    assert camera_kind("Studio Display Camera", "05ac", built_in=False) == "usb"


@pytest.mark.parametrize("data", [
    None, [], "text", {}, {"SPCameraDataType": {}}, {"SPCameraDataType": ["x", 3, None]},
    {"SPCameraDataType": [{"spcamera_model-id": "no name"}, {"_name": "  "}]},
])
def test_answers_of_another_shape_give_no_cameras(data: Any) -> None:
    assert parse_system_profiler(data) == []


def test_missing_ids_are_none() -> None:
    (camera,) = parse_system_profiler({"SPCameraDataType": [{"_name": "Cam", "spcamera_model-id": ""}]})
    assert (camera.model_id, camera.unique_id, camera.vid, camera.pid) == (None, None, None, None)


def test_avfoundation_is_asked_at_most_once_a_minute(a_mac: None, lister: Lister, profiler: Profiler) -> None:
    now = [100.0]
    names = list_names(clock=lambda: now[0])
    assert [n.name for n in names] == ["Intel RealSense D435i \u00b7 depth", "USB 2.0 Camera", "MacBook Pro Camera"]
    now[0] += 59
    assert list_names(clock=lambda: now[0]) == names
    assert lister.calls == 1
    now[0] += 2
    list_names(clock=lambda: now[0])
    assert lister.calls == 2
    list_names(fresh=True, clock=lambda: now[0])
    assert lister.calls == 3
    assert profiler.runs == 0


def test_no_camera_from_avfoundation_is_its_answer(a_mac: None, lister: Lister, profiler: Profiler) -> None:
    lister.devices = []
    assert list_names() == []
    assert (lister.calls, profiler.runs) == (1, 0)


def test_a_new_process_is_asked_with_system_profiler_never_this_ones_list(
    a_mac: None, lister: Lister, profiler: Profiler,
) -> None:
    # This process's AVFoundation lists nothing (a stale view of macOS's camera service); a new process sees two.
    lister.devices = []
    assert list_names(fresh=True) == []
    seen = fresh_names()
    assert [(n.name, n.kind) for n in seen or []] == [
        ("USB 2.0 Camera", "usb"), ("Intel RealSense D435i \u00b7 color", "realsense"),
        ("FaceTime HD Camera", "builtin")]
    assert profiler.runs == 1 and lister.calls == 1
    profiler.text = None                       # system_profiler can't answer: no answer, not "none"
    assert fresh_names() is None
    profiler.text = "not json"
    assert fresh_names() is None


def test_no_new_process_is_asked_off_macos_or_under_the_test_switches(
    profiler: Profiler, monkeypatch: pytest.MonkeyPatch, switch_env,
) -> None:
    assert fresh_names() is None               # the test switches: synthetic cameras only
    switch_env(MONOROBOT_SIM_ONLY=None)
    monkeypatch.setattr(sys, "platform", "linux")
    assert fresh_names() is None
    assert profiler.runs == 0


def test_when_avfoundation_fails_system_profiler_answers_in_opencvs_order(
    a_mac: None, no_avfoundation: Lister, profiler: Profiler, caplog: pytest.LogCaptureFixture,
) -> None:
    profiler.text = json.dumps(PROFILED)
    with caplog.at_level(logging.WARNING, logger="monorobot.devices.camera_names"):
        names = list_names()
    assert "could not ask AVFoundation" in caplog.text
    assert (no_avfoundation.calls, profiler.runs) == (1, 1)
    assert [n.name for n in names] == ["Intel RealSense D435i \u00b7 depth", "USB 2.0 Camera", "MacBook Pro Camera"]
    assert [n.kind for n in names] == ["realsense", "usb", "builtin"]
    assert names == list_names(fresh=True) == opencv_order(from_device(device) for device in DEVICES)


def test_a_failed_or_garbled_answer_gives_no_cameras(
    a_mac: None, no_avfoundation: Lister, profiler: Profiler, caplog: pytest.LogCaptureFixture,
) -> None:
    profiler.text = None
    assert list_names() == []
    profiler.text = "not json"
    with caplog.at_level(logging.WARNING, logger="monorobot.devices.camera_names"):
        assert list_names(fresh=True) == []
    assert "not JSON" in caplog.text


def test_other_systems_have_no_list(switch_env, monkeypatch: pytest.MonkeyPatch, lister: Lister,
                                    profiler: Profiler) -> None:
    switch_env(MONOROBOT_SIM_ONLY=None)
    monkeypatch.setattr(sys, "platform", "win32")
    assert list_names() == []
    assert (lister.calls, profiler.runs) == (0, 0)


def test_sim_only_lists_no_camera_and_never_asks_the_system(monkeypatch: pytest.MonkeyPatch, lister: Lister,
                                                             profiler: Profiler) -> None:
    monkeypatch.setattr(sys, "platform", "darwin")   # the tests' default: MONOROBOT_SIM_ONLY=1
    assert list_names() == [] and list_names(fresh=True) == []
    assert (lister.calls, profiler.runs) == (0, 0)


@pytest.mark.parametrize("sim_only", ["1", None])
def test_fake_cameras_are_the_only_ones(switch_env, monkeypatch: pytest.MonkeyPatch, lister: Lister,
                                        profiler: Profiler, sim_only: str | None) -> None:
    monkeypatch.setattr(sys, "platform", "darwin")
    switch_env(MONOROBOT_SIM_ONLY=sim_only, MONOROBOT_FAKE_CAMERAS="2")
    names = list_names()
    assert [(n.name, n.kind, n.unique_id, n.vid) for n in names] == [
        ("Test camera 1", "usb", "test-camera-1", None), ("Test camera 2", "usb", "test-camera-2", None),
    ]
    assert (lister.calls, profiler.runs) == (0, 0)


# What each OpenCV slot shows on the Mac above: slot 0 the D435i's infrared view, slot 1 the
# webcam, slot 2 the Mac's own camera.
SLOT_PICTURES = {0: "gray", 1: "color", 2: "color"}
SLOT_SIZES = {0: (640, 480), 1: (1280, 720), 2: (1920, 1080)}


def _slots(*indexes: int) -> list[CameraSlot]:
    return [CameraSlot(index=i, width=SLOT_SIZES[i][0], height=SLOT_SIZES[i][1], fps=30.0,
                       picture=SLOT_PICTURES[i]) for i in indexes]


@pytest.mark.parametrize("source", ["avfoundation", "system_profiler"])
def test_each_slot_gets_its_own_cameras_name(a_mac: None, lister: Lister, profiler: Profiler,
                                             source: str) -> None:
    if source == "system_profiler":
        lister.error = Unavailable("no AVFoundation")
        profiler.text = json.dumps(PROFILED)
    cameras = merge(_slots(0, 1, 2), list_names())
    assert [(c["index"], c["name"], c["unique_id"], c["width"], c["picture"]) for c in cameras] == [
        (0, "Intel RealSense D435i \u00b7 depth", "0x123000080860b3a", 640, "gray"),
        (1, "USB 2.0 Camera", "0x1410000c4564ab", 1280, "color"),
        (2, "MacBook Pro Camera", "6C707041-05AC-0010-0005-000000000001", 1920, "color"),
    ]
    assert [c["kind"] for c in cameras] == ["realsense", "usb", "builtin"]


def test_a_slot_that_fails_to_open_moves_no_other_name(a_mac: None) -> None:
    names = list_names()
    cameras = merge(_slots(1, 2), names)   # slot 0, the D435i, didn't open
    assert [(c["index"], c["name"]) for c in cameras] == [(1, "USB 2.0 Camera"), (2, "MacBook Pro Camera")]
    cameras = merge(_slots(0, 2), names)   # the webcam was busy
    assert [(c["index"], c["name"]) for c in cameras] == [
        (0, "Intel RealSense D435i \u00b7 depth"), (2, "MacBook Pro Camera")]


def test_system_profiler_runs_with_the_child_environment_and_a_time_limit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    calls: list[dict[str, Any]] = []

    def run(argv: list[str], *, env: dict[str, str], timeout: float) -> subprocess.CompletedProcess[str]:
        calls.append({"argv": argv, "env": env, "timeout": timeout})
        return subprocess.CompletedProcess(argv, 0, stdout=json.dumps(RECORDED), stderr="")

    tool = tmp_path / "system_profiler"   # never run: proc.run is the fake above
    tool.write_text("")
    monkeypatch.setattr(camera_names, "SYSTEM_PROFILER", str(tool))
    monkeypatch.setattr(proc, "run", run)
    assert _RUN_SYSTEM_PROFILER() == json.dumps(RECORDED)
    (call,) = calls
    assert call["argv"] == [str(tool), "SPCameraDataType", "-json"]
    assert call["timeout"] == camera_names.TIMEOUT_S == 3.0
    assert call["env"] == proc.child_env()

    monkeypatch.setattr(proc, "run", lambda argv, **_: subprocess.CompletedProcess(argv, 1, stdout="", stderr="x"))
    assert _RUN_SYSTEM_PROFILER() is None

    def times_out(argv: list[str], **_: Any) -> None:
        raise subprocess.TimeoutExpired(argv, 3.0)

    monkeypatch.setattr(proc, "run", times_out)
    assert _RUN_SYSTEM_PROFILER() is None


def test_the_module_lists_what_it_exports() -> None:
    assert set(camera_names.__all__) <= set(dir(camera_names))


D435I_SERIAL = "143322071584"
D435I_COLOR_ID = f"usb-8086_0b3a_{D435I_SERIAL}-if03"
D435I_DEPTH_ID = f"usb-8086_0b3a_{D435I_SERIAL}-if00"
D435I_INFRARED_ID = f"usb-8086_0b3a_{D435I_SERIAL}-if00-index2"
D435I_MODEL = "UVC Camera VendorID_32902 ProductID_2874"
# This webcam sends "01.00.00" as its serial: a firmware version every unit of its model shares, so it counts as
# none and the id names the port.
WEBCAM_ID = "usb-04f2_b76b-3-1-if00"


@pytest.fixture
def sysfs(tmp_path: Path) -> Iterator[Sysfs]:
    camera_names.forget_serials_in_memory()
    yield Sysfs(tmp_path / "sys").build(layout())
    camera_names.forget_serials_in_memory()


@pytest.fixture
def a_linux_machine(switch_env, monkeypatch: pytest.MonkeyPatch, sysfs: Sysfs) -> Sysfs:
    switch_env(MONOROBOT_SIM_ONLY=None)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(camera_names, "SYSFS", sysfs.root)
    return sysfs


def test_linux_lists_capture_nodes_by_name_with_their_slot_and_a_usb_id(sysfs: Sysfs) -> None:
    """Slot N is ``/dev/videoN``. A metadata node is no camera."""
    webcam, depth, infrared, color = camera_names.read_v4l(sysfs.root)
    assert webcam == CameraName(
        name="HP HD Camera", model_id="UVC Camera VendorID_1266 ProductID_46955", unique_id=WEBCAM_ID,
        vid="04f2", pid="b76b", kind="builtin", slot=0,
    )
    assert color == CameraName(
        name="Intel RealSense D435i \u00b7 color", model_id=D435I_MODEL, unique_id=D435I_COLOR_ID,
        vid="8086", pid="0b3a", kind="realsense", slot=6, view="color",
    )
    assert (depth.name, depth.slot, depth.unique_id, depth.view, depth.kind) == (
        "Intel RealSense D435i \u00b7 depth", 2, D435I_DEPTH_ID, "depth", "realsense")
    assert (infrared.name, infrared.slot, infrared.unique_id, infrared.view) == (
        "Intel RealSense D435i \u00b7 infrared", 4, D435I_INFRARED_ID, "infrared")
    assert usb_ids(color.model_id) == ("8086", "0b3a")
    assert list(color.to_dict()) == ["name", "model_id", "unique_id", "vid", "pid", "kind", "view"]


def test_the_d435is_views_keep_their_ids_in_another_port(sysfs: Sysfs) -> None:
    """Their ids come from the USB serial and the interface, in the manner of ``/dev/v4l/by-id``, never the port."""
    sysfs.replug("2-2", "4-1", {"video2": "video8", "video3": "video9", "video4": "video10", "video5": "video11",
                                "video6": "video2", "video7": "video3"})
    realsense = [(n.view, n.unique_id, n.slot) for n in camera_names.read_v4l(sysfs.root) if n.vid == "8086"]
    assert realsense == [("color", D435I_COLOR_ID, 2), ("depth", D435I_DEPTH_ID, 8),
                         ("infrared", D435I_INFRARED_ID, 10)]
    sysfs.unplug("4-1")
    assert [n.name for n in camera_names.read_v4l(sysfs.root)] == ["HP HD Camera"]


def test_a_camera_without_a_serial_is_known_by_its_port(sysfs: Sysfs) -> None:
    """With no serial, its id names the port, as ``/dev/v4l/by-path`` does."""
    no_serial = layout()
    del no_serial["usb"]["3-1"]["serial"]
    sysfs.build(no_serial).replug("3-1", "3-4", {})
    webcam = camera_names.read_v4l(sysfs.root)[0]
    assert webcam.unique_id == "usb-04f2_b76b-3-4-if00"


def _identical_pair(sysfs: Sysfs, serial: str = "01.00.00", ports: tuple[str, ...] = ("3-2", "3-3")) -> Sysfs:
    """Two webcams of one model that report one ``serial``, as cheap UVC cameras often do."""
    pair = layout()
    for port, nodes in zip(ports, (("video8", "video9"), ("video10", "video11")), strict=False):
        pair["usb"][port] = {"idVendor": "0c45", "idProduct": "6366", "product": "USB 2.0 Camera",
                             "serial": serial, "removable": "removable",
                             "interfaces": {f"{port}:1.0": {"bInterfaceNumber": "00", "interface": "USB 2.0 Camera"}}}
        for index, node in enumerate(nodes):
            pair["video"][node] = {"interface": f"{port}:1.0", "name": "USB 2.0 Camera: USB 2.0 Camera",
                                   "index": str(index)}
    return sysfs.build(pair)


def test_two_cameras_that_share_a_serial_are_known_by_their_ports_too(sysfs: Sysfs) -> None:
    """One id for both would open one camera for the other, so each gets its port too."""
    names = camera_names.read_v4l(_identical_pair(sysfs, serial="A1B2C3D4").root)
    pair = [(n.slot, n.unique_id) for n in names if n.vid == "0c45"]
    assert pair == [(8, "usb-0c45_6366_A1B2C3D4-3-2-if00"), (10, "usb-0c45_6366_A1B2C3D4-3-3-if00")]
    ids = [n.unique_id for n in names if n.unique_id is not None]
    assert len(ids) == len(set(ids))
    assert next(n for n in names if n.vid == "04f2").unique_id == WEBCAM_ID


@pytest.mark.parametrize("serial", [
    "01.00.00", "1.0", "0", "0000000000", "SN0001", "0001", "1", "200901010001", "123456789", "0123456789",
    "None", "N/A", "unknown", "Default", "FFFFFFFF", "xxxxxx", "sn",
    "--", "_._", "#", "A1", "Q7Z", "   ", " \t ",                    # empty-ish: no letter or digit, or under four
])
def test_a_serial_firmware_sends_on_every_unit_counts_as_none(sysfs: Sysfs, serial: str) -> None:
    """A sibling with the same fake serial, plugged in alone, would be taken for the robot's camera in any socket."""
    one = _identical_pair(sysfs, serial=serial, ports=("3-2",))
    (camera,) = [n for n in camera_names.read_v4l(one.root) if n.vid == "0c45"]
    assert camera.unique_id == "usb-0c45_6366-3-2-if00"
    assert camera_names.trusted_serial("143322071584") and camera_names.trusted_serial("207122077043")
    assert camera_names.trusted_serial("A1B2") and camera_names.trusted_serial("SN-4F2A")


def test_a_sibling_alone_in_another_socket_is_not_the_robots_camera(sysfs: Sysfs) -> None:
    first = [n for n in camera_names.read_v4l(_identical_pair(sysfs, ports=("3-2",)).root) if n.vid == "0c45"]
    second = [n for n in camera_names.read_v4l(_identical_pair(sysfs, ports=("3-3",)).root) if n.vid == "0c45"]
    assert first[0].unique_id != second[0].unique_id
    assert [n.unique_id for n in second] == ["usb-0c45_6366-3-3-if00"]


def test_a_serial_once_seen_on_two_cameras_is_never_trusted_alone(sysfs: Sysfs) -> None:
    """The serial is remembered in ``~/.monorobot/camera-serials.json``, so it holds after serve restarts."""
    seen = camera_names.read_v4l(_identical_pair(sysfs, serial="A1B2C3D4").root)
    assert [n.unique_id for n in seen if n.vid == "0c45"] == [
        "usb-0c45_6366_A1B2C3D4-3-2-if00", "usb-0c45_6366_A1B2C3D4-3-3-if00"]
    camera_names.forget_serials_in_memory()                    # as a new serve, which reads the file
    alone = camera_names.read_v4l(_identical_pair(sysfs, serial="A1B2C3D4", ports=("3-3",)).root)
    assert [n.unique_id for n in alone if n.vid == "0c45"] == ["usb-0c45_6366_A1B2C3D4-3-3-if00"]
    other = camera_names.read_v4l(_identical_pair(sysfs, serial="Z9Y8X7W6", ports=("3-3",)).root)
    assert [n.unique_id for n in other if n.vid == "0c45"] == ["usb-0c45_6366_Z9Y8X7W6-if00"]


def test_an_id_that_would_still_repeat_names_no_camera(sysfs: Sysfs) -> None:
    """A serial and a port can spell one id: a serial "SERX-3-2", and a unit of "SERX" on port 3-2."""
    changed = layout()
    for port, serial, node in (("3-2", "SERX", "video8"), ("3-3", "SERX", "video10"), ("3-4", "SERX-3-2", "video12")):
        interfaces = {f"{port}:1.0": {"bInterfaceNumber": "00", "interface": "USB 2.0 Camera"}}
        changed["usb"][port] = {"idVendor": "0c45", "idProduct": "6366", "product": "USB 2.0 Camera",
                                "serial": serial, "removable": "removable", "interfaces": interfaces}
        changed["video"][node] = {"interface": f"{port}:1.0", "name": "USB 2.0 Camera", "index": "0"}
    names = {n.slot: n.unique_id for n in camera_names.read_v4l(sysfs.build(changed).root) if n.vid == "0c45"}
    assert names == {8: None, 10: "usb-0c45_6366_SERX-3-3-if00", 12: None}


@pytest.mark.parametrize("labels", ["Depth and RGB", "none", "RGB only"])
def test_without_its_descriptors_a_realsense_is_its_color_function_whatever_its_labels_say(
    sysfs: Sysfs, labels: str,
) -> None:
    """The color function is the one whose label ends in "RGB", else the highest interface number: it comes last
    on the D4xx."""
    changed = layout()
    del changed["usb"]["2-2"]["uvc"]
    interfaces = changed["usb"]["2-2"]["interfaces"]
    if labels in ("none", "RGB only"):
        del interfaces["2-2:1.0"]["interface"]
    if labels == "none":
        del interfaces["2-2:1.3"]["interface"]
    (realsense,) = [n for n in camera_names.read_v4l(sysfs.build(changed).root) if n.vid == "8086"]
    assert (realsense.slot, realsense.unique_id, realsense.name, realsense.view) == (
        6, D435I_COLOR_ID, "Intel RealSense D435i", None)


def _realsense_views(sysfs: Sysfs, changed: dict[str, Any]) -> list[tuple[int | None, str | None, str]]:
    return [(n.slot, n.view, n.name) for n in camera_names.read_v4l(sysfs.build(changed).root) if n.vid == "8086"]


def test_a_views_name_comes_from_its_streams_formats_not_its_place(sysfs: Sysfs) -> None:
    """With the depth function's streaming terminals in the other order, its first node is the infrared view."""
    changed = layout()
    depth, infrared = changed["usb"]["2-2"]["uvc"]["functions"][0]["streams"]
    changed["usb"]["2-2"]["uvc"]["functions"][0]["streams"] = [infrared, depth]
    assert _realsense_views(sysfs, changed) == [
        (2, "infrared", "Intel RealSense D435i \u00b7 infrared"), (4, "depth", "Intel RealSense D435i \u00b7 depth"),
        (6, "color", "Intel RealSense D435i \u00b7 color"),
    ]


def test_on_a_kernel_with_no_metadata_nodes_each_node_is_a_view(sysfs: Sysfs) -> None:
    changed = layout()
    changed["video"] = {
        "video0": {"interface": "3-1:1.0", "name": "HP HD Camera: HP HD Camera", "index": "0"},
        "video1": {"interface": "2-2:1.0", "name": "Intel(R) RealSense(TM) Depth Ca", "index": "0"},
        "video2": {"interface": "2-2:1.0", "name": "Intel(R) RealSense(TM) Depth Ca", "index": "1"},
        "video3": {"interface": "2-2:1.3", "name": "Intel(R) RealSense(TM) Depth Ca", "index": "0"},
    }
    assert [(slot, view) for slot, view, _ in _realsense_views(sysfs, changed)] == [
        (1, "depth"), (2, "infrared"), (3, "color")]


@pytest.mark.parametrize("problem", ["nodes", "garbled", "gone"])
def test_nodes_that_dont_pair_with_their_streams_fall_back_to_one_plain_camera(sysfs: Sysfs, problem: str) -> None:
    """Three nodes for two streams, or descriptors that cannot be read as a UVC device's: no view is guessed."""
    changed = layout()
    if problem == "nodes":
        changed["video"]["video5"]["index"] = "7"
    paths = Sysfs(sysfs.root).build(changed)
    descriptors = next(paths.root.rglob("2-2/descriptors"))
    if problem == "garbled":
        descriptors.write_bytes(descriptors.read_bytes()[:40] + b"\x00\x01")
    elif problem == "gone":
        descriptors.unlink()
    realsense = [(n.slot, n.view, n.name) for n in camera_names.read_v4l(paths.root) if n.vid == "8086"]
    assert realsense == [(6, None, "Intel RealSense D435i")]


def test_a_plain_camera_with_two_streams_is_listed_once(sysfs: Sysfs) -> None:
    """A webcam with a second stream (H.264 beside MJPEG) has a node per stream."""
    changed = layout()
    changed["usb"]["3-1"]["uvc"]["functions"][0]["streams"].append({"interface": 2, "formats": ["H264"]})
    changed["video"]["video8"] = {"interface": "3-1:1.0", "name": "HP HD Camera: HP HD Camera", "index": "2"}
    changed["video"]["video9"] = {"interface": "3-1:1.0", "name": "HP HD Camera: HP HD Camera", "index": "3"}
    webcam = [(n.slot, n.view, n.name) for n in camera_names.read_v4l(sysfs.build(changed).root) if n.vid == "04f2"]
    assert webcam == [(0, None, "HP HD Camera")]


def test_a_cut_off_node_name_is_never_shown(sysfs: Sysfs) -> None:
    """V4L2 keeps a node's name in 32 bytes."""
    changed = layout()
    del changed["usb"]["2-2"]["uvc"]
    for interface in changed["usb"]["2-2"]["interfaces"].values():
        del interface["interface"]
    (realsense,) = [n for n in camera_names.read_v4l(sysfs.build(changed).root) if n.vid == "8086"]
    assert realsense.name == "Intel RealSense D435i"                    # the product string, whole
    del changed["usb"]["2-2"]["product"]
    (realsense,) = [n for n in camera_names.read_v4l(sysfs.build(changed).root) if n.vid == "8086"]
    assert realsense.name == "Intel RealSense Depth"                    # never "Intel RealSense Depth Ca"


@pytest.mark.parametrize("own, whole", [
    ("Intel(R) RealSense(TM) Depth Ca", "Intel(R) RealSense(TM) Depth"),
    ("HP HD Camera: HP HD Camera", "HP HD Camera: HP HD Camera"),
    ("Integrated Camera: Integrated C", "Integrated Camera: Integrated"),
    ("unicam-image", "unicam-image"),
    ("A" * 31, ""),
    ("  short  ", "short"),
])
def test_whole_name_drops_a_cut_word(own: str, whole: str) -> None:
    assert camera_names.whole_name(own) == whole


@pytest.mark.parametrize("formats, view", [
    (["Z16 "], "depth"), (["Z16 ", "Y8  "], "depth"), (["INVZ", "INVI"], "depth"),
    (["GREY", "Y8I ", "Y12I", "Y16 "], "infrared"), (["GREY", "UYVY", "RW16"], "infrared"),
    (["YUY2"], "color"), (["YUY2", "BYR2"], "color"), (["MJPG", "GREY"], "color"), ([], "color"),
])
def test_a_streams_formats_say_its_view(formats: list[str], view: str) -> None:
    assert camera_names.view_of(formats) == view


def test_usb_streams_reads_one_configuration_and_refuses_what_it_cant_pair() -> None:
    from tests.unit.v4l_fakes import uvc_descriptors

    functions = layout()["usb"]["2-2"]["uvc"]["functions"]
    raw = uvc_descriptors("8086", "0b3a", functions, extra_interfaces=1)
    assert camera_names.usb_streams(raw) == {
        0: [frozenset({"Z16 "}), frozenset({"GREY", "Y8I ", "Y12I", "Y16 ", "UYVY"})], 3: [frozenset({"YUY2"})]}
    second = raw[18:27] + uvc_descriptors("8086", "0b3a", [{"control": 7, "streams": [
        {"interface": 8, "formats": ["Z16 "]}]}])[27:]
    assert camera_names.usb_streams(raw + second) == camera_names.usb_streams(raw)   # a second configuration
    assert camera_names.usb_streams(b"") is None
    assert camera_names.usb_streams(raw[:-3]) is None                                  # cut in a descriptor
    assert camera_names.usb_streams(bytes(18) + raw[18:]) is None                      # no device descriptor
    out = bytearray(raw)
    at = out.find(bytes([8, 0x24, 0x02, 1, 0x01, 0x02]))
    out[at + 4:at + 6] = (0x0101).to_bytes(2, "little")                                # a streaming input terminal
    assert camera_names.usb_streams(bytes(out)) is None


def test_another_cameras_two_functions_are_both_cameras(sysfs: Sysfs) -> None:
    """Only Intel's depth cameras are narrowed to one function: another camera with two keeps both."""
    two = layout()
    two["usb"]["3-1"]["interfaces"]["3-1:1.2"] = {"bInterfaceNumber": "02", "interface": "IR Camera"}
    two["video"]["video12"] = {"interface": "3-1:1.2", "name": "HP HD Camera: IR Camera", "index": "0"}
    webcam = [n for n in camera_names.read_v4l(sysfs.build(two).root) if n.vid == "04f2"]
    assert [(n.slot, n.name) for n in webcam] == [(0, "HP HD Camera"), (12, "IR Camera")]


def test_what_a_camera_says_of_itself_is_cleaned(sysfs: Sysfs) -> None:
    """A device's own strings reach the log and the API. Its serial is cleaned the way udev cleans by-id names."""
    odd = layout()
    odd["usb"]["3-1"]["serial"] = "A/B\x1b[31m" + "x" * 300
    odd["usb"]["3-1"]["interfaces"]["3-1:1.0"]["interface"] = "HP\x1b]0;title\x07 HD Camera"
    webcam = camera_names.read_v4l(sysfs.build(odd).root)[0]
    assert webcam.unique_id is not None and webcam.unique_id.startswith("usb-04f2_b76b_A_B__31mxxx")
    assert len(webcam.unique_id) <= len("usb-04f2_b76b_-if00") + 64
    assert all(32 <= ord(c) < 127 for c in webcam.unique_id)
    assert all(ord(c) >= 32 and ord(c) != 127 for c in webcam.name), webcam.name
    assert display_name("A\x00B\tC\nD") == "AB C D"


def test_a_node_sysfs_describes_only_in_part_is_named_as_it_can_be(sysfs: Sysfs) -> None:
    """A camera that is not on USB, such as a CSI camera, keeps its node's own name and has no USB id."""
    csi = sysfs.root / "devices" / "platform" / "csi0" / "video4linux" / "video12"
    csi.mkdir(parents=True)
    (csi / "name").write_text("unicam-image\n")
    (csi / "index").write_text("0\n")
    (csi / "device").symlink_to("../..")
    (sysfs.root / "class" / "video4linux" / "video12").symlink_to(
        "../../devices/platform/csi0/video4linux/video12")
    (sysfs.root / "class" / "video4linux" / "video13").symlink_to("../../devices/gone/video13")
    csi_camera = camera_names.read_v4l(sysfs.root)[-1]
    assert (csi_camera.name, csi_camera.slot, csi_camera.vid, csi_camera.unique_id, csi_camera.kind) == (
        "unicam-image", 12, None, None, "builtin")
    assert camera_names.read_v4l(sysfs.root / "nothing-here") == []


def test_linux_names_are_read_from_sysfs_once_a_minute(a_linux_machine: Sysfs, lister: Lister,
                                                         profiler: Profiler) -> None:
    now = [100.0]
    names = list_names(clock=lambda: now[0])
    assert [(n.name, n.slot) for n in names] == [
        ("HP HD Camera", 0), ("Intel RealSense D435i \u00b7 depth", 2), ("Intel RealSense D435i \u00b7 infrared", 4),
        ("Intel RealSense D435i \u00b7 color", 6)]
    a_linux_machine.unplug("2-2")
    assert list_names(clock=lambda: now[0]) == names
    assert [n.name for n in list_names(fresh=True, clock=lambda: now[0])] == ["HP HD Camera"]
    assert (lister.calls, profiler.runs) == (0, 0)


def test_on_linux_the_test_switches_name_only_the_synthetic_cameras(
    a_linux_machine: Sysfs, switch_env, monkeypatch: pytest.MonkeyPatch,
) -> None:
    switch_env(MONOROBOT_SIM_ONLY="1")
    assert list_names(fresh=True) == []
    monkeypatch.setattr(camera_names, "SYSFS", Path("/nonexistent"))
    switch_env(MONOROBOT_FAKE_CAMERAS="1")
    assert [n.name for n in list_names(fresh=True)] == ["Test camera 1"]


def test_on_linux_a_scans_slot_gets_the_name_of_its_own_node(sysfs: Sysfs) -> None:
    names = camera_names.read_v4l(sysfs.root)
    slots = [CameraSlot(index=0, width=1280, height=720, fps=30.0, picture="color"),
             CameraSlot(index=6, width=640, height=480, fps=30.0, picture="color"),
             CameraSlot(index=9, width=640, height=480, fps=30.0, picture="color", name="Some Camera: Some")]
    cameras = merge(slots, names)
    assert [(c["index"], c["name"], c["unique_id"], c["view"]) for c in cameras] == [
        (0, "HP HD Camera", WEBCAM_ID, None),
        (6, "Intel RealSense D435i \u00b7 color", D435I_COLOR_ID, "color"),
        (9, "Some Camera: Some", None, None),
    ]

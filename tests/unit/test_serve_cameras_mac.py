"""What ``GET /v0/cameras`` says when macOS lists no camera, or misses one that is on USB.

macOS's camera service can stop listing every camera while they stay plugged in, and a process that has been
running can keep that empty view after the service recovers.
"""

from __future__ import annotations

import plistlib
from typing import Any

import pytest

from monorobot.devices.camera_names import CameraName
from monorobot.devices.usb_cameras import UsbCamera, parse_ioreg
from monorobot.serve import cameras as cameras_module
from monorobot.serve.cameras import FRESH_RECHECK_MS, CameraService, mark_usb
from monorobot.serve.deps import ServeDeps

pytestmark = pytest.mark.unit

START = 1_800_000_000_000
D435I_ID = "0x24000080860b3a"
D435I = CameraName(name="Intel RealSense D435i · color", model_id="UVC Camera VendorID_32902 ProductID_2874",
                   unique_id=D435I_ID, vid="8086", pid="0b3a", kind="realsense", view="color")
MACBOOK = CameraName(name="MacBook Pro Camera", model_id="MacBook Pro Camera",
                     unique_id="6C707041-05AC-0010-0005-000000000001", vid=None, pid=None, kind="builtin")
D435I_ON_USB = UsbCamera(name="Intel(R) RealSense(TM) Depth Camera 435i", vid="8086", pid="0b3a",
                         location_id=0x240000)


class World:
    """macOS as the service sees it: what this process's camera list says, what USB has, what a new process sees."""

    def __init__(self) -> None:
        self.names: list[CameraName] = [MACBOOK, D435I]
        self.usb: list[UsbCamera] | None = [D435I_ON_USB]
        self.fresh: list[CameraName] | None = []
        self.now = START
        self.usb_reads = 0
        self.fresh_asks = 0
        self.scans = 0

    def camera_names(self, *, fresh: bool = False) -> list[CameraName]:
        return list(self.names)

    def usb_cameras(self) -> list[UsbCamera] | None:
        self.usb_reads += 1
        return None if self.usb is None else list(self.usb)

    def fresh_camera_names(self) -> list[CameraName] | None:
        self.fresh_asks += 1
        return None if self.fresh is None else list(self.fresh)

    def camera_scan(self, *, listed: int | None = None, on_probe: Any = None) -> list[Any]:
        self.scans += 1
        return []                              # nothing opens: macOS offers no camera to OpenCV either

    def service(self) -> CameraService:
        deps = ServeDeps(clock_ms=lambda: self.now, camera_names=self.camera_names, camera_scan=self.camera_scan,
                         usb_cameras=self.usb_cameras, fresh_camera_names=self.fresh_camera_names)
        return CameraService(deps, jobs=None)  # type: ignore[arg-type] - no job here starts


class Ctx:
    """Enough of a job's context for the scan."""

    def step(self, *_: Any) -> None: ...
    def check(self) -> None: ...
    def log(self, _: str) -> None: ...
    def message(self, _: str) -> None: ...


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    monkeypatch.setattr(cameras_module, "_mac_list", lambda: True)
    return World()


def _read(service: CameraService, world: World, *, later_ms: int = 3_000) -> dict[str, Any]:
    world.now += later_ms                       # past the names' max age, so each read asks the system again
    return service.list()


def _rows(answer: dict[str, Any]) -> list[tuple[Any, ...]]:
    return [(c["name"], c["present"], c["usb_only"], c["index"]) for c in answer["cameras"]]


def test_while_macos_lists_every_camera_usb_is_never_read(world: World) -> None:
    service = world.service()
    answer = _read(service, world)
    assert _rows(answer) == [("MacBook Pro Camera", True, False, None),
                             ("Intel RealSense D435i · color", True, False, None)]
    assert (answer["none_listed"], answer["restart_needed"]) == (False, False)
    assert (world.usb_reads, world.fresh_asks) == (0, 0)


def test_macos_lists_none_the_d435i_is_plugged_in_but_not_offered_and_the_macs_own_is_missing(world: World) -> None:
    service = world.service()
    _read(service, world)
    world.names = []
    answer = _read(service, world)
    assert answer["none_listed"] is True
    assert answer["restart_needed"] is False    # a new process sees none either: macOS itself shows none
    # The Mac's own camera is not on USB: it is just missing. The D435i is still on USB: plugged in, not offered.
    assert _rows(answer) == [("MacBook Pro Camera", False, False, None),
                             ("Intel RealSense D435i · color", False, True, None)]
    # A camera that isn't offered never gets a slot, so nothing tries to open it.
    assert service.slot_of({"index": 1, "unique_id": D435I_ID}) is None
    assert world.usb_reads == 1 and world.fresh_asks == 1

    world.usb = []
    assert _rows(_read(service, world))[1] == ("Intel RealSense D435i · color", False, False, None)

    world.names, world.usb = [MACBOOK, D435I], [D435I_ON_USB]
    answer = _read(service, world)
    assert _rows(answer) == [("MacBook Pro Camera", True, False, None),
                             ("Intel RealSense D435i · color", True, False, None)]
    assert answer["none_listed"] is False


def test_a_fresh_engine_that_never_saw_the_camera_names_it_from_usb(world: World) -> None:
    world.names = []
    service = world.service()
    answer = _read(service, world)
    assert answer["none_listed"] is True
    (row,) = answer["cameras"]
    assert (row["name"], row["kind"], row["unique_id"], row["vid"], row["pid"]) == (
        "Intel RealSense D435i", "realsense", D435I_ID, "8086", "0b3a")
    assert (row["present"], row["usb_only"], row["index"], row["in_use_by"]) == (False, True, None, None)

    # macOS offers it again under the id AVFoundation gives it: the same camera, no second row.
    world.names = [D435I]
    answer = _read(service, world)
    assert _rows(answer) == [("Intel RealSense D435i · color", True, False, None)]
    # Gone from USB while macOS still listed none: the row goes with it.
    world.names, world.usb = [], []
    assert _read(service, world)["cameras"] == [
        dict(answer["cameras"][0], present=False, usb_only=False)]


def test_a_camera_missing_from_a_list_that_has_others_is_looked_for_on_usb(world: World) -> None:
    service = world.service()
    _read(service, world)
    world.names = [MACBOOK]
    answer = _read(service, world)
    assert answer["none_listed"] is False and answer["restart_needed"] is False
    assert _rows(answer)[1] == ("Intel RealSense D435i · color", False, True, None)
    assert world.usb_reads == 1 and world.fresh_asks == 0    # a list with cameras in it: no new process asked


def test_a_new_process_that_sees_cameras_means_a_restart_and_is_asked_again_only_now_and_then(world: World) -> None:
    service = world.service()
    _read(service, world)
    world.names = []
    world.fresh = [MACBOOK, D435I]
    answer = _read(service, world)
    assert (answer["none_listed"], answer["restart_needed"]) == (True, True)
    assert world.fresh_asks == 1
    for _ in range(5):                          # every few seconds, as the watcher reads: no new process each time
        assert _read(service, world)["restart_needed"] is True
    assert world.fresh_asks == 1
    world.fresh = []
    world.now += FRESH_RECHECK_MS
    assert _read(service, world)["restart_needed"] is False
    assert world.fresh_asks == 2
    # A scan asks again at once.
    world.fresh = [MACBOOK]
    service._scan(Ctx())  # type: ignore[arg-type]
    answer = service.list()
    assert (answer["none_listed"], answer["restart_needed"]) == (True, True)
    assert world.fresh_asks == 3
    assert _rows(answer) == [("Intel RealSense D435i", False, True, None)]   # the scan's list, USB's camera in it
    # The list comes back: the next time it empties, a new process is asked again at once.
    world.names = [MACBOOK]
    assert _read(service, world)["restart_needed"] is False
    world.names = []
    _read(service, world)
    assert world.fresh_asks == 4


def test_usb_that_cant_be_read_or_a_new_process_that_cant_answer_claims_nothing(world: World) -> None:
    world.names, world.usb, world.fresh = [], None, None
    answer = _read(world.service(), world)
    assert (answer["none_listed"], answer["restart_needed"], answer["cameras"]) == (True, False, [])


def test_on_linux_nothing_changes(monkeypatch: pytest.MonkeyPatch) -> None:
    world = World()
    monkeypatch.setattr(cameras_module, "_mac_list", lambda: False)
    service = world.service()
    _read(service, world)
    world.names = []
    answer = _read(service, world)
    assert (answer["none_listed"], answer["restart_needed"]) == (False, False)
    assert [(c["present"], c["usb_only"]) for c in answer["cameras"]] == [(False, False), (False, False)]
    assert (world.usb_reads, world.fresh_asks) == (0, 0)


def test_mark_usb_matches_by_avfoundations_id_then_by_vendor_and_product() -> None:
    known = {"name": "Intel RealSense D435i · color", "unique_id": "0x1420000080860b3a", "vid": "8086",
             "pid": "0b3a", "present": False}
    # Plugged into another port: another location, the same vendor and product.
    (marked,) = mark_usb([known], [D435I_ON_USB])
    assert marked["usb_only"] is True
    # A camera macOS lists is never usb_only, and its USB device adds no row.
    (listed,) = mark_usb([dict(known, present=True)], [D435I_ON_USB])
    assert listed["usb_only"] is False
    (macbook,) = mark_usb([{"name": "MacBook Pro Camera", "unique_id": "6C70", "present": False}], [])
    assert macbook["usb_only"] is False


def _usb_device(name: str, vid: int, pid: int, location: int, interfaces: list[int]) -> dict[str, Any]:
    return {
        "IOObjectClass": "IOUSBHostDevice", "IORegistryEntryName": name, "USB Product Name": name,
        "idVendor": vid, "idProduct": pid, "locationID": location,
        "IORegistryEntryChildren": [
            {"IOObjectClass": "IOUSBHostInterface", "bInterfaceClass": cls, "bInterfaceNumber": n}
            for n, cls in enumerate(interfaces)
        ],
    }


def test_ioreg_gives_each_usb_device_with_a_video_interface() -> None:
    # The shape `ioreg -a -r -c IOUSBHostDevice -l` answers on a Mac: hubs as roots, the D435i under one (five video
    # interfaces and one HID), a USB network adapter and an arm's serial board.
    hub = _usb_device("USB3.1 Hub", 0x05E3, 0x0626, 0x200000, [9])
    hub["IORegistryEntryChildren"] += [
        _usb_device("USB 10/100/1000 LAN", 0x0BDA, 0x8153, 0x210000, [2, 10]),
        _usb_device("Intel(R) RealSense(TM) Depth Camera 435i", 0x8086, 0x0B3A, 0x240000, [14, 14, 14, 14, 14, 3]),
    ]
    serial = _usb_device("USB Single Serial", 0x1A86, 0x55D3, 0x1100000, [2, 10])
    found = parse_ioreg(plistlib.dumps([hub, serial]))
    assert found == [D435I_ON_USB]
    assert found[0].unique_id == D435I_ID       # what AVFoundation calls the same camera
    assert parse_ioreg(b"") == [] and parse_ioreg(b"not a plist") == []
    assert UsbCamera(name="", vid=None, pid="0b3a", location_id=1).unique_id is None

"""The camera routes over HTTP: ``GET /v0/cameras`` and the ``cameras_scan`` job."""

from __future__ import annotations

import http.client
import json
import logging
import threading
import time
from collections.abc import Iterator
from typing import Any

import pytest

from monorobot.detect.store import StoredRobot
from monorobot.devices import camera_names, scan
from monorobot.devices.camera_names import CameraName
from monorobot.devices.scan import CameraSlot, SlotProbe
from monorobot.serve.cameras import CAMERA_FIELDS
from monorobot.serve.deps import ServeDeps
from monorobot.serve.server import EngineServer
from tests.e2e.wsclient import WSClient
from tests.unit.v4l_fakes import Sysfs, layout

pytestmark = pytest.mark.integration

START = 1_791_800_000_000
FACETIME = CameraName(name="FaceTime HD Camera", model_id="FaceTime HD Camera", unique_id="47B4B64B",
                      vid=None, pid=None, kind="builtin")
REALSENSE = CameraName(name="Intel RealSense D435i", model_id="UVC Camera VendorID_32902 ProductID_2874",
                       unique_id="0x1420000080860b3a", vid="8086", pid="0b3a", kind="realsense")
SLOTS = [
    CameraSlot(index=0, width=1920, height=1080, fps=30.0, picture="color"),
    CameraSlot(index=1, width=640, height=480, fps=29.97, picture="gray"),
    CameraSlot(index=2, width=640, height=480, fps=0.0, picture="dark"),
]


class Cameras:
    def __init__(self) -> None:
        self.slots: list[CameraSlot] = list(SLOTS)
        self.names: list[CameraName] = [FACETIME, REALSENSE]
        self.scans = 0
        self.listed: list[int | None] = []
        self.probes: list[SlotProbe] = []
        self.name_calls: list[bool] = []
        self.hold = threading.Event()
        self.hold.set()
        self.scanning = threading.Event()
        self.opened: list[int] = []
        self.reader: Any = None

    def source(self, index: int) -> None:
        self.opened.append(index)
        return None

    def scan(self, *, listed: int | None = None, on_probe: Any = None) -> list[CameraSlot]:
        self.scans += 1
        self.listed.append(listed)
        for probe in self.probes:
            on_probe(probe)
        self.scanning.set()
        assert self.hold.wait(10)
        return list(self.slots)

    def list_names(self, *, fresh: bool = False) -> list[CameraName]:
        self.name_calls.append(fresh)
        return list(self.reader() if self.reader is not None else self.names)


class FakeRuns:
    def __init__(self, in_use: dict[int, str]) -> None:
        self.in_use = in_use

    def cameras_in_use(self) -> dict[int, str]:
        return dict(self.in_use)


@pytest.fixture
def cams() -> Cameras:
    return Cameras()


@pytest.fixture
def clock() -> list[int]:
    return [START]


def _serve(deps: ServeDeps) -> Iterator[EngineServer]:
    server = EngineServer(deps=deps)
    server.start()
    try:
        yield server
    finally:
        server.stop()


@pytest.fixture
def engine(cams: Cameras, clock: list[int]) -> Iterator[EngineServer]:
    yield from _serve(ServeDeps(clock_ms=lambda: clock[0], camera_scan=cams.scan, camera_names=cams.list_names,
                                camera_source=cams.source))


@pytest.fixture
def real_engine() -> Iterator[EngineServer]:
    yield from _serve(ServeDeps())


@pytest.fixture
def nothing_real(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a real camera, AVFoundation or system_profiler was asked for")

    monkeypatch.setattr(scan, "_probe_camera", refuse)
    monkeypatch.setattr(camera_names, "_list_capture_devices", refuse)
    monkeypatch.setattr(camera_names, "_run_system_profiler", refuse)
    camera_names.clear_cache()


def _call(server: EngineServer, method: str, path: str, body: Any = None) -> tuple[int, Any]:
    conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=15)
    try:
        headers = {"Host": server.host_header, "Authorization": f"Bearer {server.token}"}
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        conn.request(method, path, body=data, headers=headers)
        resp = conn.getresponse()
        return resp.status, json.loads(resp.read())
    finally:
        conn.close()


def _get(server: EngineServer, path: str = "/v0/cameras") -> Any:
    status, answer = _call(server, "GET", path)
    assert status == 200, answer
    return answer


def _scan(server: EngineServer) -> dict[str, Any]:
    status, answer = _call(server, "POST", "/v0/cameras/scan", {})
    assert status == 202, answer
    assert list(answer) == ["job"]
    return answer["job"]


def _wait(server: EngineServer, job_id: str, timeout: float = 15.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while True:
        job = _get(server, f"/v0/jobs/{job_id}")["job"]
        if job["state"] in ("done", "failed", "cancelled"):
            return job
        assert time.monotonic() < deadline, f"the scan job is still {job['state']}"
        time.sleep(0.02)


def _scanned(server: EngineServer) -> dict[str, Any]:
    job = _wait(server, _scan(server)["id"])
    assert job["state"] == "done", job
    return _get(server)


def test_before_a_scan_the_list_is_names_only_and_nothing_opens(engine: EngineServer, cams: Cameras,
                                                                clock: list[int]) -> None:
    answer = _get(engine)
    assert list(answer) == ["cameras", "scanned_at", "names_only", "none_listed", "restart_needed"]
    # Only on macOS, outside the test switches.
    assert (answer["none_listed"], answer["restart_needed"]) == (False, False)
    assert answer["names_only"] is True and answer["scanned_at"] == START
    facetime, realsense = answer["cameras"]
    assert list(realsense) == list(CAMERA_FIELDS)
    assert realsense == {
        "index": None, "name": "Intel RealSense D435i", "model_id": "UVC Camera VendorID_32902 ProductID_2874",
        "unique_id": "0x1420000080860b3a", "vid": "8086", "pid": "0b3a", "kind": "realsense", "view": None,
        "width": None, "height": None, "fps": None, "picture": None, "present": True, "usb_only": False,
        "in_use_by": None, "attached_to": [],
    }
    assert (facetime["name"], facetime["kind"], facetime["vid"]) == ("FaceTime HD Camera", "builtin", None)

    clock[0] += 1_999
    assert _get(engine) == answer   # the cache answers
    assert (cams.scans, cams.name_calls) == (0, [True])
    clock[0] += 1
    assert _get(engine) == answer   # read again, and nothing changed: nor does the answer, its time included
    assert (cams.scans, cams.name_calls) == (0, [True, True])
    clock[0] += 2_000
    cams.names = [REALSENSE]   # unplugged meanwhile
    answer = _get(engine)
    assert [(c["name"], c["present"], c["index"]) for c in answer["cameras"]] == [
        ("FaceTime HD Camera", False, None), ("Intel RealSense D435i", True, None)]
    assert answer["scanned_at"] == START + 4_000
    assert (cams.scans, cams.name_calls) == (0, [True, True, True])


def test_a_scan_gives_each_slot_the_name_at_its_own_index(engine: EngineServer, cams: Cameras,
                                                          clock: list[int]) -> None:
    clock[0] += 5_000
    job = _scan(engine)
    assert (job["kind"], job["target"], job["steps"]) == ("cameras_scan", "", ["scan"])
    job = _wait(engine, job["id"])
    assert (job["state"], job["result"]) == ("done", {"count": 3})

    answer = _get(engine)
    assert (answer["names_only"], answer["scanned_at"]) == (False, START + 5_000)
    facetime, realsense, third = answer["cameras"]
    assert (facetime["index"], facetime["name"], facetime["kind"], facetime["width"], facetime["height"],
            facetime["fps"], facetime["picture"]) == (0, "FaceTime HD Camera", "builtin", 1920, 1080, 30, "color")
    assert (realsense["index"], realsense["name"], realsense["pid"], realsense["fps"], realsense["picture"]) == (
        1, "Intel RealSense D435i", "0b3a", 30, "gray",
    )
    # A slot past the last name gets its own. A picture too dark to judge, or none at all, says no picture word.
    assert (third["index"], third["name"], third["kind"], third["model_id"], third["fps"], third["picture"]) == (
        2, "Camera 3", "usb", None, None, None,
    )
    assert all(list(c) == list(CAMERA_FIELDS) for c in answer["cameras"])
    assert cams.name_calls == [True]   # the job asks for fresh names

    clock[0] += 120_000
    assert _get(engine) == answer   # the same cameras plugged in: a scanned list stays until the next scan
    assert cams.scans == 1

    # A listed camera that didn't open stays, plugged in, known by name only (no slot).
    cams.slots = SLOTS[:1]
    assert [(c["index"], c["name"], c["present"]) for c in _scanned(engine)["cameras"]] == [
        (0, "FaceTime HD Camera", True), (None, "Intel RealSense D435i", True)]

    # Slot 0 didn't open this time: slot 1 keeps its own name, it doesn't take slot 0's.
    cams.slots = SLOTS[1:]
    assert [(c["index"], c["name"], c["picture"]) for c in _scanned(engine)["cameras"]] == [
        (None, "FaceTime HD Camera", None), (1, "Intel RealSense D435i", "gray"), (2, "Camera 3", None),
    ]

    # Found, but no frame came (a blank one says no more): no picture word, never "color".
    cams.slots = [CameraSlot(index=0, width=1280, height=720, fps=30.0, picture=""),
                  CameraSlot(index=1, width=640, height=480, fps=30.0, picture="blank")]
    assert [(c["index"], c["width"], c["picture"]) for c in _scanned(engine)["cameras"]] == [
        (0, 1280, None), (1, 640, None),
    ]


def test_a_scan_logs_one_line_per_slot(engine: EngineServer, cams: Cameras,
                                       caplog: pytest.LogCaptureFixture) -> None:
    cams.probes = [
        SlotProbe(index=0, found=True, backend="AVFOUNDATION", frame_size=(1920, 1080), seconds=1.21),
        SlotProbe(index=1, found=False, seconds=1.73, attempts=2,
                  reason="did not open (OpenCV: error in [AVCaptureDeviceInput initWithDevice:error:])"),
        SlotProbe(index=2, found=True, backend="AVFOUNDATION", reason="timed out: no frame in 4.0 s", seconds=5.0),
        SlotProbe(index=3, found=False, reason="did not open (OpenCV: out device of bound (0-2): 3)"),
    ]
    with caplog.at_level(logging.INFO, logger="monorobot.serve"):
        _scanned(engine)
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("camera scan: ")]
    assert lines == [
        'camera scan: slot 0: found, backend AVFOUNDATION, first frame 1920x1080, 1.21 s, 1 try; '
        'name "FaceTime HD Camera" (47B4B64B)',
        'camera scan: slot 1: not found, did not open (OpenCV: error in [AVCaptureDeviceInput initWithDevice:error:]), '
        '1.73 s, 2 tries; name "Intel RealSense D435i" (0x1420000080860b3a)',
        'camera scan: slot 2: found, timed out: no frame in 4.0 s, backend AVFOUNDATION, 5.00 s, 1 try; '
        'no listed name',
        'camera scan: slot 3: not found, did not open (OpenCV: out device of bound (0-2): 3), 0.00 s, 1 try; '
        'no listed name',
    ]
    assert all(r.levelno == logging.INFO for r in caplog.records if r.getMessage().startswith("camera scan: "))
    assert cams.listed == [2]   # the names come first: the scan retries the two listed slots


def test_a_second_scan_waits_its_turn(engine: EngineServer, cams: Cameras) -> None:
    cams.hold.clear()
    first = _scan(engine)
    assert cams.scanning.wait(10)
    status, answer = _call(engine, "POST", "/v0/cameras/scan", {})
    assert status == 409 and answer["error"]["code"] == "busy"
    assert answer["error"]["info"] == {"job_id": first["id"]}
    cams.hold.set()
    assert _wait(engine, first["id"])["state"] == "done"
    assert _wait(engine, _scan(engine)["id"])["state"] == "done"


def test_a_cancelled_scan_keeps_the_list(engine: EngineServer, cams: Cameras) -> None:
    before = _get(engine)
    cams.hold.clear()
    job = _scan(engine)
    assert cams.scanning.wait(10)
    status, _ = _call(engine, "POST", f"/v0/jobs/{job['id']}/cancel", {})
    assert status == 200
    cams.hold.set()
    assert _wait(engine, job["id"])["state"] == "cancelled"
    assert _get(engine) == before


def test_a_scan_that_fails_keeps_the_list(engine: EngineServer, cams: Cameras) -> None:
    before = _scanned(engine)

    def broken(**_: Any) -> list[CameraSlot]:
        raise RuntimeError("OpenCV went away")

    engine.cameras._deps = ServeDeps(camera_scan=broken, camera_names=cams.list_names)
    job = _wait(engine, _scan(engine)["id"])
    assert job["state"] == "failed" and job["error"]["code"] == "internal"
    assert _get(engine) == before


def test_no_scan_while_a_run_uses_a_camera(engine: EngineServer) -> None:
    _scanned(engine)
    engine.runs = FakeRuns({1: "r_3f9a1c7be2d4"})   # type: ignore[attr-defined]
    status, answer = _call(engine, "POST", "/v0/cameras/scan", {})
    assert status == 409 and answer["error"]["code"] == "camera_in_use"
    assert "r_3f9a1c7be2d4" in answer["error"]["detail"]
    assert len(_get(engine, "/v0/jobs")["jobs"]) == 1   # no job was made for the refused scan
    assert [c["in_use_by"] for c in _get(engine)["cameras"]] == [None, "r_3f9a1c7be2d4", None]

    engine.runs.in_use = {}   # type: ignore[attr-defined]
    assert _wait(engine, _scan(engine)["id"])["state"] == "done"


def test_a_broken_run_manager_hides_nothing(engine: EngineServer) -> None:
    class Broken:
        def cameras_in_use(self) -> dict[int, str]:
            raise RuntimeError("boom")

    engine.runs = Broken()   # type: ignore[attr-defined]
    assert [c["in_use_by"] for c in _scanned(engine)["cameras"]] == [None, None, None]


def test_attached_to_follows_the_robots_cameras(engine: EngineServer) -> None:
    _scanned(engine)
    store = engine.robots.store
    store.put(StoredRobot(id="sim-follower-1", type="sim_so101_follower", name="SO-101 follower", via="sim",
                          cameras=[{"name": "wrist", "index": 1, "unique_id": None, "label": "Intel RealSense D435i"}]))
    store.put(StoredRobot(id="sim-leader-1", type="sim_so101_leader", name="SO-101 leader", via="sim"))
    cameras = _get(engine)["cameras"]
    assert [c["attached_to"] for c in cameras] == [[], [{"robot_id": "sim-follower-1", "name": "wrist"}], []]

    # What a robot's PATCH writes: its cameras replaced. A unique id wins over a slot that moved.
    store.update("sim-follower-1", cameras=[
        {"name": "top", "index": 7, "unique_id": "0x1420000080860b3a", "label": None},
        {"name": "face", "index": 0, "unique_id": None, "label": None},
    ])
    store.update("sim-leader-1", cameras=[{"name": "room", "index": 0, "unique_id": "47B4B64B", "label": None}])
    cameras = _get(engine)["cameras"]
    assert cameras[0]["attached_to"] == [{"robot_id": "sim-follower-1", "name": "face"},
                                         {"robot_id": "sim-leader-1", "name": "room"}]
    assert cameras[1]["attached_to"] == [{"robot_id": "sim-follower-1", "name": "top"}]
    assert cameras[2]["attached_to"] == []

    store.update("sim-leader-1", cameras=[{"name": "room", "index": 0, "unique_id": "another", "label": None}])
    assert _get(engine)["cameras"][0]["attached_to"] == [{"robot_id": "sim-follower-1", "name": "face"}]


def test_a_robots_camera_label_comes_from_the_list(engine: EngineServer) -> None:
    assert engine.cameras.find(unique_id="0x1420000080860b3a")["name"] == "Intel RealSense D435i"
    assert engine.cameras.find(index=1) is None   # names only: no slot yet
    _scanned(engine)
    assert engine.cameras.find(index=1)["name"] == "Intel RealSense D435i"
    assert engine.cameras.find(index=9) is None


def _robot_with_cameras(server: EngineServer, cameras: list[dict[str, Any]]) -> str:
    status, answer = _call(server, "POST", "/v0/robots", {"via": "sim", "type": "sim_so101_follower"})
    assert status == 200, answer
    robot_id = answer["robot"]["id"]
    status, answer = _call(server, "PATCH", f"/v0/robots/{robot_id}", {"cameras": cameras})
    assert status == 200, answer
    return robot_id


def _preview(server: EngineServer, robot_id: str, name: str) -> tuple[int, str]:
    status, answer = _call(server, "GET", f"/v0/robots/{robot_id}/cameras/{name}.mjpeg")
    return status, answer["error"]["code"]


def test_a_robots_camera_opens_by_its_unique_id_after_a_rescan(engine: EngineServer, cams: Cameras) -> None:
    _scanned(engine)   # the Mac's camera at slot 0, the D435i at slot 1
    robot = _robot_with_cameras(engine, [
        {"name": "wrist", "index": 1, "unique_id": REALSENSE.unique_id},
        {"name": "room", "index": 0, "unique_id": None},
    ])
    assert _preview(engine, robot, "wrist") == (404, "no_camera")   # the fake source opens nothing
    assert cams.opened == [1]

    # Plugged in again: the D435i is slot 0 now. Its stored slot 1 is the Mac's camera.
    cams.names, cams.slots = [REALSENSE, FACETIME], SLOTS[:2]
    _scanned(engine)
    _preview(engine, robot, "wrist")
    _preview(engine, robot, "room")   # no unique id: its stored slot
    assert cams.opened == [1, 0, 0]

    # Unplugged: nothing opens, rather than the camera now at its old slot.
    cams.names, cams.slots = [FACETIME], SLOTS[:1]
    _scanned(engine)
    assert _preview(engine, robot, "wrist") == (404, "no_camera")
    assert cams.opened == [1, 0, 0]


def test_before_a_scan_a_robots_camera_opens_at_its_place_in_the_names(engine: EngineServer,
                                                                       cams: Cameras) -> None:
    # The names come in OpenCV's slot order: the D435i, second, is slot 1, whatever its entry stored.
    robot = _robot_with_cameras(engine, [
        {"name": "wrist", "index": 0, "unique_id": REALSENSE.unique_id},
        {"name": "gone", "index": 0, "unique_id": "0x9990000000000000"},
    ])
    _preview(engine, robot, "wrist")
    assert _preview(engine, robot, "gone") == (404, "no_camera")
    assert cams.opened == [1]
    assert engine.cameras.slot_of({"index": 4, "unique_id": None}) == 4
    assert engine.cameras.slot_of({"index": None, "unique_id": None}) is None


# Linux cameras as camera_names.read_v4l names them: each name says its slot, its /dev/videoN.
LINUX_WEBCAM = CameraName(name="HP HD Camera", model_id="UVC Camera VendorID_1266 ProductID_46955",
                          unique_id="usb-04f2_b76b-3-1-if00", vid="04f2", pid="b76b", kind="builtin", slot=0)
LINUX_D435I = CameraName(name="Intel RealSense D435i", model_id="UVC Camera VendorID_32902 ProductID_2874",
                         unique_id="usb-8086_0b3a_143322071584-if03", vid="8086", pid="0b3a", kind="realsense", slot=6)
# Two webcams of one model that send one fake "serial" (01.00.00): read_v4l knows each by its port.
FRONT = CameraName(name="USB 2.0 Camera", model_id="UVC Camera VendorID_3141 ProductID_25446",
                   unique_id="usb-0c45_6366-3-2-if00", vid="0c45", pid="6366", kind="usb", slot=8)
WRIST = CameraName(name="USB 2.0 Camera", model_id="UVC Camera VendorID_3141 ProductID_25446",
                   unique_id="usb-0c45_6366-3-3-if00", vid="0c45", pid="6366", kind="usb", slot=10)


@pytest.fixture(autouse=True)
def macos_names(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mac names, whose order is the slots', whatever OS runs the test."""
    monkeypatch.setattr("monorobot.serve.cameras._names_say_slots", lambda: False)


@pytest.fixture
def linux_names(monkeypatch: pytest.MonkeyPatch) -> None:
    """Linux names: they say their slots, and a camera's slot is read again at each open."""
    monkeypatch.setattr("monorobot.serve.cameras._names_say_slots", lambda: True)


def test_on_linux_the_d435is_color_view_is_listed_by_name_before_any_scan(engine: EngineServer, cams: Cameras) -> None:
    cams.names = [LINUX_WEBCAM, LINUX_D435I]
    answer = _get(engine, "/v0/cameras")
    assert answer["names_only"] is True and cams.scans == 0 and cams.opened == []
    realsense = answer["cameras"][1]
    assert list(realsense) == list(CAMERA_FIELDS)                     # the slot stays inside serve
    assert {k: realsense[k] for k in ("index", "name", "unique_id", "vid", "pid", "kind")} == {
        "index": None, "name": "Intel RealSense D435i", "unique_id": LINUX_D435I.unique_id, "vid": "8086",
        "pid": "0b3a", "kind": "realsense",
    }


def test_on_linux_a_robots_camera_follows_a_replug_with_no_scan(
    engine: EngineServer, cams: Cameras, linux_names: None,
) -> None:
    cams.names = [LINUX_WEBCAM, LINUX_D435I]
    robot = _robot_with_cameras(engine, [{"name": "wrist", "index": 6, "unique_id": LINUX_D435I.unique_id}])
    _preview(engine, robot, "wrist")
    assert cams.opened == [6]
    cams.names = [CameraName(**{**LINUX_D435I.__dict__, "slot": 2}), LINUX_WEBCAM]
    _preview(engine, robot, "wrist")
    assert cams.opened == [6, 2]
    attached = _get(engine, "/v0/cameras")["cameras"]
    assert any(c["attached_to"] == [{"robot_id": robot, "name": "wrist"}] for c in attached)
    _scanned(engine)                                                  # a scan changes nothing of it
    _preview(engine, robot, "wrist")
    assert cams.opened == [6, 2, 2]
    cams.names = [LINUX_WEBCAM]
    assert _preview(engine, robot, "wrist") == (404, "no_camera")
    assert cams.opened == [6, 2, 2]


def test_on_linux_two_identical_cameras_each_open_their_own(
    engine: EngineServer, cams: Cameras, linux_names: None,
) -> None:
    """The list's ids never repeat: the window keys its rows by them."""
    cams.names = [LINUX_WEBCAM, FRONT, WRIST]
    listed = _get(engine, "/v0/cameras")["cameras"]
    ids = [c["unique_id"] for c in listed if c["unique_id"] is not None]
    assert len(ids) == len(set(ids)) == 3
    robot = _robot_with_cameras(engine, [
        {"name": "front", "index": 8, "unique_id": FRONT.unique_id},
        {"name": "wrist", "index": 10, "unique_id": WRIST.unique_id},
    ])
    _preview(engine, robot, "front")
    _preview(engine, robot, "wrist")
    assert cams.opened == [8, 10]
    attached = {c["unique_id"]: c["attached_to"] for c in _get(engine, "/v0/cameras")["cameras"]}
    assert attached[FRONT.unique_id] == [{"robot_id": robot, "name": "front"}]
    assert attached[WRIST.unique_id] == [{"robot_id": robot, "name": "wrist"}]
    # The wrist camera into another socket: a port-bound id, so it is a new camera; the wrist opens nothing.
    moved = CameraName(**{**WRIST.__dict__, "unique_id": WRIST.unique_id.replace("3-3", "3-4"), "slot": 12})
    cams.names = [LINUX_WEBCAM, FRONT, moved]
    assert _preview(engine, robot, "wrist") == (404, "no_camera")
    assert cams.opened == [8, 10]


@pytest.mark.parametrize("on_linux", [True, False])
def test_an_id_two_cameras_share_opens_only_the_stored_slot(
    engine: EngineServer, cams: Cameras, monkeypatch: pytest.MonkeyPatch, on_linux: bool,
) -> None:
    """Two cameras can share an id (names from an older engine, a system that repeats one)."""
    monkeypatch.setattr("monorobot.serve.cameras._names_say_slots", lambda: on_linux)
    twin = "usb-0c45_6366_01.00.00-if00"
    cams.names = [CameraName(**{**FRONT.__dict__, "unique_id": twin, "slot": 0}),
                  CameraName(**{**WRIST.__dict__, "unique_id": twin, "slot": 1})]
    cams.slots = SLOTS[:2]
    if not on_linux:
        cams.names = [CameraName(**{**n.__dict__, "slot": None}) for n in cams.names]
    _scanned(engine)
    robot = _robot_with_cameras(engine, [
        {"name": "front", "index": 0, "unique_id": twin},
        {"name": "wrist", "index": 1, "unique_id": twin},
        {"name": "lost", "index": 7, "unique_id": twin},
    ])
    _preview(engine, robot, "front")
    _preview(engine, robot, "wrist")
    assert _preview(engine, robot, "lost") == (404, "no_camera")
    assert cams.opened == [0, 1]
    attached = [c["attached_to"] for c in _get(engine, "/v0/cameras")["cameras"]]
    assert attached == [[{"robot_id": robot, "name": "front"}], [{"robot_id": robot, "name": "wrist"}]]
    assert engine.cameras.find(index=7, unique_id=twin) is None
    assert engine.cameras.find(index=1, unique_id=twin)["index"] == 1


def test_on_linux_a_camera_plugged_after_an_empty_scan_opens_with_no_scan(
    engine: EngineServer, cams: Cameras, linux_names: None,
) -> None:
    cams.names, cams.slots = [], []
    _scanned(engine)
    assert _get(engine, "/v0/cameras")["cameras"] == []
    robot = _robot_with_cameras(engine, [{"name": "wrist", "index": 6, "unique_id": LINUX_D435I.unique_id}])
    cams.names = [LINUX_D435I]
    _preview(engine, robot, "wrist")
    assert cams.opened == [6]


WEBCAM = CameraName(name="USB 2.0 Camera", model_id="UVC Camera VendorID_3141 ProductID_25771",
                    unique_id="0x1410000c4564ab", vid="0c45", pid="64ab", kind="usb")


def _shown(answer: dict[str, Any]) -> list[tuple[Any, ...]]:
    return [(c["name"], c["present"], c["index"], c["in_use_by"]) for c in answer["cameras"]]


def test_an_unplugged_camera_is_not_plugged_in_and_a_new_one_joins(
    engine: EngineServer, cams: Cameras, clock: list[int],
) -> None:
    cams.slots = SLOTS[:2]
    _scanned(engine)
    cams.names = [FACETIME]
    clock[0] += 2_000
    assert _shown(_get(engine)) == [("FaceTime HD Camera", True, 0, None), ("Intel RealSense D435i", False, None, None)]
    cams.names = [FACETIME, WEBCAM]
    clock[0] += 2_000
    answer = _get(engine)
    assert answer["names_only"] is False and answer["scanned_at"] == START
    assert _shown(answer) == [("FaceTime HD Camera", True, 0, None), ("Intel RealSense D435i", False, None, None),
                              ("USB 2.0 Camera", True, None, None)]
    # The names come in OpenCV's slot order: the webcam now has place 1, so the D435i is back at slot 2.
    cams.names = [FACETIME, WEBCAM, REALSENSE]
    clock[0] += 2_000
    assert _shown(_get(engine)) == [("FaceTime HD Camera", True, 0, None), ("Intel RealSense D435i", True, 2, None),
                                    ("USB 2.0 Camera", True, None, None)]
    assert engine.cameras.slot_of({"index": 1, "unique_id": REALSENSE.unique_id}) == 2
    assert (cams.scans, cams.opened) == (1, [])


def test_a_scan_drops_the_cameras_that_are_gone(engine: EngineServer, cams: Cameras, clock: list[int]) -> None:
    cams.slots = SLOTS[:2]
    _scanned(engine)
    cams.names, cams.slots = [FACETIME], SLOTS[:1]
    clock[0] += 2_000
    assert [c["present"] for c in _get(engine)["cameras"]] == [True, False]
    assert _shown(_scanned(engine)) == [("FaceTime HD Camera", True, 0, None)]


def test_a_camera_in_use_reads_so_by_its_slot_now_and_never_once_unplugged(
    engine: EngineServer, cams: Cameras, clock: list[int],
) -> None:
    """Before any scan, the D435i's slot is its place in OpenCV's order."""
    engine.runs = FakeRuns({1: "r_3f9a1c7be2d4"})   # type: ignore[attr-defined]
    assert [c["in_use_by"] for c in _get(engine)["cameras"]] == [None, "r_3f9a1c7be2d4"]
    cams.names = [FACETIME]
    clock[0] += 2_000
    assert _shown(_get(engine)) == [("FaceTime HD Camera", True, None, None),
                                    ("Intel RealSense D435i", False, None, None)]


def test_a_names_list_that_fails_unplugs_nothing(engine: EngineServer, cams: Cameras, clock: list[int]) -> None:
    before = _get(engine)

    def broken(*, fresh: bool = False) -> list[CameraName]:
        raise RuntimeError("AVFoundation went away")

    engine.cameras._deps = ServeDeps(clock_ms=lambda: clock[0], camera_names=broken)
    clock[0] += 2_000
    assert _get(engine) == before


@pytest.fixture
def watched(cams: Cameras, clock: list[int]) -> Iterator[EngineServer]:
    server = EngineServer(deps=ServeDeps(clock_ms=lambda: clock[0], camera_scan=cams.scan,
                                         camera_names=cams.list_names, camera_source=cams.source))
    server.cameras.watch_interval = 0.02
    server.start()
    try:
        yield server
    finally:
        server.stop()


def _next_cameras(client: WSClient, timeout: float = 5.0) -> dict[str, Any]:
    message = client.recv_until("cameras", timeout=timeout)
    assert message["data"]["event"] == "changed" and message["seq"] is not None
    return message["data"]


def _quiet(client: WSClient, seconds: float = 0.3) -> bool:
    client.sock.settimeout(seconds)
    try:
        client.recv_json()
    except TimeoutError:
        return True
    finally:
        client.sock.settimeout(10)
    return False


def test_a_plug_and_an_unplug_go_out_on_the_cameras_topic(watched: EngineServer, cams: Cameras) -> None:
    client = WSClient(watched, query="?topics=cameras")
    try:
        assert client.recv_json()["topic"] == "system"
        assert _quiet(client)                                           # the first look is kept, not sent
        cams.names = [FACETIME]
        data = _next_cameras(client)
        assert [(c["name"], c["present"]) for c in data["cameras"]] == [
            ("FaceTime HD Camera", True), ("Intel RealSense D435i", False)]
        assert list(data) == ["event", "cameras", "scanned_at", "names_only", "none_listed", "restart_needed"]
        assert {k: v for k, v in data.items() if k != "event"} == _get(watched)
        assert _quiet(client)
        cams.names = [FACETIME, REALSENSE, WEBCAM]
        data = _next_cameras(client)
        assert [(c["name"], c["present"]) for c in data["cameras"]] == [
            ("FaceTime HD Camera", True), ("Intel RealSense D435i", True), ("USB 2.0 Camera", True)]
        watched.runs = FakeRuns({1: "r_3f9a1c7be2d4"})                 # type: ignore[attr-defined]
        data = _next_cameras(client)                                    # a run started with it
        assert [c["in_use_by"] for c in data["cameras"]] == [None, "r_3f9a1c7be2d4", None]
    finally:
        client.close()
    assert (cams.scans, cams.opened) == (0, [])


def test_the_watcher_reads_nothing_while_nobody_listens(watched: EngineServer, cams: Cameras) -> None:
    time.sleep(0.2)
    assert cams.name_calls == []
    client = WSClient(watched, query="?topics=robots")                 # another topic: still nobody
    try:
        time.sleep(0.2)
        assert cams.name_calls == []
    finally:
        client.close()
    client = WSClient(watched, query="?topics=cameras")
    try:
        deadline = time.monotonic() + 5
        while len(cams.name_calls) < 3:
            assert time.monotonic() < deadline
            time.sleep(0.01)
    finally:
        client.close()


def test_a_scan_sends_its_list(watched: EngineServer, cams: Cameras) -> None:
    client = WSClient(watched, query="?topics=cameras")
    try:
        assert client.recv_json()["topic"] == "system"
        assert _quiet(client)
        _wait(watched, _scan(watched)["id"])
        data = _next_cameras(client)
        assert data["names_only"] is False
        assert [c["index"] for c in data["cameras"]] == [0, 1, 2]
    finally:
        client.close()


def test_a_slow_list_in_the_watcher_holds_up_no_answer_and_no_run(watched: EngineServer, cams: Cameras) -> None:
    """The watcher holds no lock while it reads the system's list: Stop's in-use look must not wait on it."""
    _get(watched)
    held, release = threading.Event(), threading.Event()
    reading = cams.list_names

    def slow(*, fresh: bool = False) -> list[CameraName]:
        held.set()
        assert release.wait(10)
        return reading(fresh=fresh)

    watched.cameras._deps = ServeDeps(clock_ms=watched.cameras._deps.clock_ms, camera_names=slow)
    client = WSClient(watched, query="?topics=cameras")
    try:
        assert held.wait(5)
        started = time.monotonic()
        assert [c["name"] for c in _get(watched)["cameras"]] == ["FaceTime HD Camera", "Intel RealSense D435i"]
        assert watched.cameras.slot_of({"index": 1, "unique_id": REALSENSE.unique_id}) == 1
        assert watched.cameras.in_use() == {}
        assert time.monotonic() - started < 1.0
    finally:
        release.set()
        client.close()


@pytest.fixture
def linux_machine(tmp_path: Any, cams: Cameras, monkeypatch: pytest.MonkeyPatch) -> Sysfs:
    monkeypatch.setattr("monorobot.serve.cameras._names_say_slots", lambda: True)
    camera_names.forget_serials_in_memory()
    sysfs = Sysfs(tmp_path / "sys").build(layout())
    cams.reader = lambda: camera_names.read_v4l(sysfs.root)
    return sysfs


def test_on_linux_each_d435i_view_is_listed_by_what_it_shows_and_follows_a_plug(
    engine: EngineServer, cams: Cameras, clock: list[int], linux_machine: Sysfs,
) -> None:
    """Each D435i node is named by its view, never by V4L2's cut-off "Intel RealSense Depth Ca"."""
    cams.slots = [CameraSlot(index=0, width=1280, height=720, fps=30.0, picture="color"),
                  CameraSlot(index=4, width=640, height=480, fps=30.0, picture="gray"),
                  CameraSlot(index=6, width=640, height=480, fps=30.0, picture="color")]
    answer = _scanned(engine)
    assert [(c["index"], c["name"], c["view"], c["present"]) for c in answer["cameras"]] == [
        (0, "HP HD Camera", None, True),
        (None, "Intel RealSense D435i \u00b7 depth", "depth", True),          # listed, didn't open
        (4, "Intel RealSense D435i \u00b7 infrared", "infrared", True),
        (6, "Intel RealSense D435i \u00b7 color", "color", True),
    ]
    assert not any("Depth Ca" in c["name"] for c in answer["cameras"])
    linux_machine.unplug("2-2")
    clock[0] += 2_000
    assert [(c["name"], c["present"], c["index"]) for c in _get(engine)["cameras"]] == [
        ("HP HD Camera", True, 0), ("Intel RealSense D435i \u00b7 depth", False, None),
        ("Intel RealSense D435i \u00b7 infrared", False, None), ("Intel RealSense D435i \u00b7 color", False, None),
    ]
    linux_machine.build(layout()).replug("2-2", "4-1", {"video2": "video8", "video3": "video9", "video4": "video10",
                                                         "video5": "video11", "video6": "video2", "video7": "video3"})
    clock[0] += 2_000
    assert [(c["name"], c["present"], c["index"]) for c in _get(engine)["cameras"]] == [
        ("HP HD Camera", True, 0), ("Intel RealSense D435i \u00b7 depth", True, None),
        ("Intel RealSense D435i \u00b7 infrared", True, 10), ("Intel RealSense D435i \u00b7 color", True, 2),
    ]
    assert cams.opened == []


def test_on_linux_a_slot_no_name_was_listed_at_follows_its_node(
    engine: EngineServer, cams: Cameras, clock: list[int], linux_names: None,
) -> None:
    nodes = {0, 9}
    engine.cameras._deps = ServeDeps(clock_ms=lambda: clock[0], camera_scan=cams.scan,
                                     camera_names=cams.list_names, video_node=lambda index: index in nodes)
    cams.names = [LINUX_WEBCAM]
    cams.slots = [CameraSlot(index=0, width=1280, height=720, fps=30.0, picture="color"),
                  CameraSlot(index=9, width=640, height=480, fps=30.0, picture="color", name="Some Camera")]
    assert [(c["index"], c["name"]) for c in _scanned(engine)["cameras"]] == [(0, "HP HD Camera"), (9, "Some Camera")]
    nodes.discard(9)
    clock[0] += 2_000
    assert [(c["name"], c["present"], c["index"]) for c in _get(engine)["cameras"]] == [
        ("HP HD Camera", True, 0), ("Some Camera", False, None)]


def test_health_lists_cameras(engine: EngineServer) -> None:
    assert "cameras" in _get(engine, "/v0/health")["capabilities"]


def test_sim_only_has_no_camera(nothing_real: None, real_engine: EngineServer) -> None:
    assert _get(real_engine)["cameras"] == []
    job = _wait(real_engine, _scan(real_engine)["id"])
    assert (job["state"], job["result"]) == ("done", {"count": 0})
    assert _get(real_engine) == {"cameras": [], "scanned_at": _get(real_engine)["scanned_at"], "names_only": False,
                                 "none_listed": False, "restart_needed": False}


def test_fake_cameras_are_listed_and_scanned_with_no_camera_opened(
    nothing_real: None, switch_env, caplog: pytest.LogCaptureFixture,
) -> None:
    switch_env(MONOROBOT_FAKE_CAMERAS="2")
    caplog.set_level(logging.INFO, logger="monorobot.serve")
    for server in _serve(ServeDeps()):
        names = _get(server)
        assert names["names_only"] is True
        assert [(c["name"], c["index"]) for c in names["cameras"]] == [("Test camera 1", None),
                                                                        ("Test camera 2", None)]
        cameras = _scanned(server)["cameras"]
        assert [(c["index"], c["name"], c["kind"], c["width"], c["height"], c["fps"], c["picture"])
                for c in cameras] == [
            (0, "Test camera 1", "usb", 640, 480, 30, "color"),
            (1, "Test camera 2", "usb", 640, 480, 30, "color"),
        ]
        assert [c["unique_id"] for c in cameras] == ["test-camera-1", "test-camera-2"]
        # A robot's camera kept by its id opens at its slot, also where names are read again at each open (Linux).
        for says_slots in (False, True):
            with pytest.MonkeyPatch.context() as linux:
                linux.setattr("monorobot.serve.cameras._names_say_slots", lambda: says_slots)
                assert server.cameras.slot_of({"index": 0, "unique_id": "test-camera-2"}) == 1, says_slots
        assert [r.getMessage() for r in caplog.records if r.getMessage().startswith("camera scan: ")] == [
            'camera scan: slot 0: found, backend synthetic, first frame 640x480, 0.00 s, 1 try; '
            'name "Test camera 1" (test-camera-1)',
            'camera scan: slot 1: found, backend synthetic, first frame 640x480, 0.00 s, 1 try; '
            'name "Test camera 2" (test-camera-2)',
        ]


def test_fake_cameras_plugged_in_and_out_go_out_live_with_nothing_opened(
    nothing_real: None, switch_env, clock: list[int],
) -> None:
    """Changing ``MONOROBOT_FAKE_CAMERAS`` while serve runs stands in for cameras plugged in and out."""
    switch_env(MONOROBOT_FAKE_CAMERAS="2")
    server = EngineServer(deps=ServeDeps(clock_ms=lambda: clock[0]))
    server.cameras.watch_interval = 0.02
    server.start()
    client = WSClient(server, query="?topics=cameras")
    try:
        assert client.recv_json()["topic"] == "system"
        assert [(c["index"], c["present"]) for c in _scanned(server)["cameras"]] == [(0, True), (1, True)]
        _next_cameras(client)                                             # the scan's list
        switch_env(MONOROBOT_FAKE_CAMERAS="1")                           # "Test camera 2" unplugged
        data = _next_cameras(client)
        assert [(c["name"], c["index"], c["present"]) for c in data["cameras"]] == [
            ("Test camera 1", 0, True), ("Test camera 2", None, False)]
        switch_env(MONOROBOT_FAKE_CAMERAS="3")                           # back, and a third one
        data = _next_cameras(client)
        assert [(c["name"], c["index"], c["present"]) for c in data["cameras"]] == [
            ("Test camera 1", 0, True), ("Test camera 2", 1, True), ("Test camera 3", None, True)]
        assert server.cameras.slot_of({"index": 0, "unique_id": "test-camera-3"}) == 2
    finally:
        client.close()
        server.stop()

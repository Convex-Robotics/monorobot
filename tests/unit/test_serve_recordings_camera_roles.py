"""``serve/recordings.py`` with camera roles: the run plan's ``record`` says which camera a run records."""

from __future__ import annotations

import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from monorobot.serve.frames import Frame
from monorobot.serve.recordings import recordings_dir
from monorobot.serve.run_plan import CameraUse, RecordCamera
from tests.unit.test_serve_recordings import HOOK_S, T0, Hubs, Setup, Sub, _wait, pictures

pytestmark = [pytest.mark.unit, pytest.mark.timeout(120),
              pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups and pipes")]


class WaitingHubs(Hubs):
    """``Hubs`` that keeps what each subscription asked for: the camera's index and how long it would wait."""

    def __init__(self) -> None:
        super().__init__()
        self.asked: list[tuple[int, float]] = []

    def subscribe(self, index: int, *, wait_s: float = 1.0) -> Sub:
        self.asked.append((index, wait_s))
        return super().subscribe(index, wait_s=wait_s)


class EndsSub(Sub):
    """A subscription whose camera never opens: no picture, then it ends, as the hub ends it, with a reason."""

    def __init__(self, after_s: float = 0.2) -> None:
        super().__init__([], 0.002)
        self.reason = ""
        threading.Timer(after_s, self._end).start()

    def _end(self) -> None:
        self.reason = "camera 4 didn't open"
        self.ended = True


@pytest.fixture
def setup(tmp_path: Path) -> Iterator[Setup]:
    made = Setup(tmp_path)
    made.hubs = WaitingHubs()
    made.service._frames = made.hubs
    made.clips._frames = made.hubs
    yield made
    made.close()


def make(setup: Setup, run_id: str, cameras: tuple[CameraUse, ...], record: RecordCamera | None) -> Any:
    run = setup.runs.make(run_id, cameras=bool(cameras))
    run.plan = SimpleNamespace(**{**vars(run.plan), "cameras": cameras, "record": record})
    return run


def test_a_run_with_no_camera_records_the_camera_its_request_named_from_serves_own_pictures(setup: Setup) -> None:
    run = make(setup, "r_0000000000a1", (), RecordCamera(camera="top", index=4, device=None))
    sub = Sub(pictures(3, source="camera"), 0.002)
    setup.hubs.subs.append(sub)
    setup.runs.spawn(run)
    took = setup.runs.report(run)
    assert took < HOOK_S, took                                   # the hook never waits for the camera to open
    assert setup.hubs.asked == [(4, 0.0)]                        # on the run's thread, waiting for nothing
    _wait(lambda: (setup.get(run.id) or {}).get("to_ms", 0) >= 2000)
    rec = setup.get(run.id)
    assert (rec["camera"], rec["state"], rec["problem"], rec["started_at"]) == ("top", "recording", None, T0)
    took = setup.runs.end(run)
    assert took < HOOK_S, took
    _wait(lambda: setup.get(run.id)["state"] == "ended")
    assert setup.get(run.id)["problem"] is None


def test_a_camera_serve_opens_that_gives_no_picture_is_no_pictures_never_the_run(setup: Setup) -> None:
    run = make(setup, "r_0000000000a2", (), RecordCamera(camera="top", index=4, device=None))
    setup.hubs.subs.append(EndsSub())
    setup.runs.spawn(run)
    assert setup.runs.report(run) < HOOK_S
    _wait(lambda: setup.get(run.id) is not None)
    rec = setup.get(run.id)
    assert (rec["state"], rec["problem"], rec["to_ms"], rec["camera"]) == ("ended", "no_pictures", 0, "top")
    _wait(lambda: not (recordings_dir() / run.id).exists())       # its child let go, its folder went
    assert run.active                                             # the run goes on, unrecorded
    setup.runs.end(run)
    _wait(lambda: setup.get(run.id) is None)                      # it goes with its run, as a no-video recording does
    events = [(e["event"], e["recording"]["problem"]) for e in setup.drain()]
    assert events == [("started", "no_pictures"), ("removed", "no_pictures")]


def test_a_camera_serve_cant_subscribe_to_is_no_pictures_at_once(setup: Setup) -> None:
    run = make(setup, "r_0000000000a3", (), RecordCamera(camera="top", index=4, device=None))
    setup.hubs.refuse = True
    setup.runs.spawn(run)
    assert setup.runs.report(run) < HOOK_S
    rec = setup.get(run.id)
    assert rec is not None and (rec["state"], rec["problem"]) == ("ended", "no_pictures")
    setup.runs.end(run)
    assert setup.get(run.id) is None


def test_a_run_with_no_camera_and_no_camera_named_records_nothing(setup: Setup) -> None:
    run = make(setup, "r_0000000000a4", (), None)
    setup.runs.spawn(run)
    setup.runs.report(run)
    assert setup.recorder(run.id) is None and setup.hubs.asked == [] and setup.service.list() == []
    setup.runs.end(run)


def test_a_run_with_cameras_records_the_one_its_plan_names_from_the_apps_ring(setup: Setup) -> None:
    cameras = (CameraUse("wrist", "cam_a", 0), CameraUse("env", "cam_b", 1))
    run = make(setup, "r_0000000000a5", cameras, RecordCamera(camera="cam_b", index=1, device="env"))
    mixed = pictures(1, source="camera") + pictures(3, start_ms=T0 + 5000)  # the idle preview's never count
    setup.hubs.subs.append(Sub(mixed, 0.002))
    setup.runs.spawn(run)
    run.state = "running"
    report = {"devices": {"wrist": {}, "env": {"shm": {"shm_name": "mr_env", "slot_shape": [240, 320, 3],
                                                       "slot_dtype": "uint8", "num_slots": 4}}}}
    began = time.perf_counter()
    for fn in setup.runs.report_listeners:
        fn(run, report)
    assert time.perf_counter() - began < HOOK_S
    assert setup.hubs.asked[0][0] == 1                           # the env camera's hub
    _wait(lambda: (setup.get(run.id) or {}).get("to_ms", 0) >= 2000)
    rec = setup.get(run.id)
    assert (rec["camera"], rec["started_at"]) == ("cam_b", T0 + 5000)
    setup.end(run)


def test_a_plan_from_before_record_records_its_first_camera(setup: Setup) -> None:
    run = setup.runs.make("r_0000000000a6")                       # no ``record`` at all: its first camera
    setup.hubs.subs.append(Sub(pictures(2), 0.002))
    setup.runs.spawn(run)
    setup.runs.report(run)
    _wait(lambda: (setup.get(run.id) or {}).get("to_ms", 0) >= 1000)
    assert setup.get(run.id)["camera"] == "wrist"
    setup.end(run)


def test_a_serve_opened_recording_keeps_the_hubs_own_and_ring_pictures(setup: Setup) -> None:
    """The hub hands serve's own pictures, then (another run took the camera) that run's ring: both are the
    camera's, and both are kept, times only growing."""
    run = make(setup, "r_0000000000a7", (), RecordCamera(camera="top", index=4, device=None))
    frames = pictures(1.5, source="camera") + [
        Frame(seq=100 + i, jpeg=f.jpeg, width=f.width, height=f.height, ts_ms=T0 + 1500 + i * 100, source="ring")
        for i, f in enumerate(pictures(1.5))]
    setup.hubs.subs.append(Sub(frames, 0.002))
    setup.runs.spawn(run)
    setup.runs.report(run)
    _wait(lambda: (setup.get(run.id) or {}).get("to_ms", 0) >= 2000)
    setup.end(run)


def test_a_camera_serve_opens_counts_as_open_only_while_it_records(setup: Setup) -> None:
    run = make(setup, "r_0000000000a8", (), RecordCamera(camera="top", index=4, device=None))
    sub = Sub(pictures(30, source="camera"), 0.05)
    setup.hubs.subs.append(sub)
    setup.runs.spawn(run)
    assert setup.service.cameras_open() == {}                     # not before the report subscribed
    setup.runs.report(run)
    _wait(lambda: setup.service.cameras_open() == {4: run.id})
    setup.runs.end(run)
    assert setup.service.cameras_open() == {}                     # its end lets go at once
    _wait(lambda: run.id not in setup.service._live, timeout=30)
    setup.video.recording = False                                 # recordings off: nothing opens, nothing in use
    off = make(setup, "r_0000000000a9", (), RecordCamera(camera="top", index=4, device=None))
    setup.runs.spawn(off)
    setup.runs.report(off)
    assert setup.service.cameras_open() == {} and setup.recorder(off.id) is None
    setup.runs.end(off)


def test_no_picture_and_a_run_that_ends_at_once_leave_no_folder(setup: Setup) -> None:
    """The camera ends before its first picture and the run ends before the recorder child does: the folder still
    goes (once the child let go of it), and nothing is listed for a run that already ended."""
    run = make(setup, "r_0000000000aa", (), RecordCamera(camera="top", index=4, device=None))
    setup.hubs.subs.append(EndsSub(after_s=0.05))
    setup.runs.spawn(run)
    setup.runs.report(run)
    recorder = setup.recorder(run.id)
    _wait(lambda: recorder.child is not None or recorder.done.is_set())
    _wait(lambda: recorder.no_pictures is not None)
    setup.runs.end(run)
    _wait(lambda: recorder.done.is_set(), timeout=30)
    _wait(lambda: not (recordings_dir() / run.id).exists())
    assert setup.get(run.id) is None and run.id not in setup.service._live

"""``serve/recordings.py``: run recordings, their retention, the part cache, the part and summary jobs.

The stand-in hub hands out pictures stamped 100 ms apart as fast as a test wants, so a minute of recording takes
a second or two.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from monorobot.serve import recordings as recordings_mod
from monorobot.serve.api import ApiError
from monorobot.serve.clips import ClipService, ClipsUnavailable, index_path
from monorobot.serve.deps import ServeDeps
from monorobot.serve.events import EventBus
from monorobot.serve.frames import Frame, NoCamera
from monorobot.serve.jobs import JobManager
from monorobot.serve.recordings import (
    QUEUE_PICTURES,
    RECORDING_FIELDS,
    START_FREE,
    STOP_FREE,
    RecordingService,
    mark_folder,
    recordings_dir,
)
from monorobot.serve.request import Request
from monorobot.serve.routes import recordings as routes
from monorobot.serve.run_plan import CameraUse
from monorobot.store.errors import DiskFullError
from monorobot.video import mp4
from monorobot.video.codec import FAKE, Choice
from monorobot.video.recorder import Recorder
from monorobot.words import this_computer
from tests.unit.video_helpers import decode, jpeg

pytestmark = [pytest.mark.unit, pytest.mark.timeout(120),
              pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups and pipes")]

T0 = 1_791_800_000_000
RING = {"shm_name": "mr_test_ring", "slot_shape": [240, 320, 3], "slot_dtype": "uint8", "num_slots": 4}
SLEEPER = [sys.executable, "-c", "import time\nwhile True: time.sleep(60)"]
HOOK_S = 0.25                       # a hook that waited on a child would take seconds: this is far below
GAP_S = 0.5
# The real recorder child behind a stdin whose reads each wait 20 ms, so it takes only a few pictures a second.
SLOW = [sys.executable, "-P", "-c", (
    "import runpy, sys, time\n"
    "raw = sys.stdin.buffer\n"
    "class Slow:\n"
    "    def read(self, n=-1):\n"
    "        time.sleep(0.02)\n"
    "        return raw.read(n)\n"
    "    def readline(self, n=-1):\n"
    "        return raw.readline(n)\n"
    "class In:\n"
    "    buffer = Slow()\n"
    "sys.stdin = In()\n"
    "runpy.run_module('monorobot.video.recorder', run_name='__main__')\n")]


class Clock:
    def __init__(self, ms: int = T0) -> None:
        self.ms = ms

    def __call__(self) -> int:
        return self.ms


class Sub:
    """A hub subscription handing out ``frames``: the first ``slow`` 10 ms apart (the child starts meanwhile),
    then ``pace`` s apart. ``calls`` keeps when each ``next`` was asked, to show nothing ever waited on it."""

    def __init__(self, frames: list[Frame], pace: float, slow: int = 40) -> None:
        self._frames = iter(frames)
        self.pace = pace
        self.slow = slow
        self.given = 0
        self.ended = False
        self.calls: list[float] = []
        self.gate = threading.Event()
        self.gate.set()
        # When set, a picture is handed out only once ``room()`` says the recorder can queue it, as a camera that
        # never outruns the child: on a loaded runner the child falls behind and drops pictures otherwise, which
        # moves the keyframes and so every span a test checks. The tests of dropping leave it None.
        self.room: Callable[[], bool] | None = None

    def next(self, timeout: float) -> Frame | None:
        self.calls.append(time.monotonic())
        if self.ended:
            return None
        self.gate.wait(timeout)
        if self.room is not None:
            deadline = time.monotonic() + 60
            while not self.ended and not self.room() and time.monotonic() < deadline:
                time.sleep(0.002)
        time.sleep(0.01 if self.given < self.slow else self.pace)
        frame = next(self._frames, None)
        if frame is None:
            time.sleep(min(timeout, 0.05))
            return None
        self.given += 1
        return frame

    def close(self) -> None:
        self.ended = True


class Hubs:
    """``FrameHubs`` as the recorder sees it: ``subscribe(index)`` gives the next prepared subscription."""

    def __init__(self) -> None:
        self.subs: list[Sub] = []
        self.refuse = False

    def subscribe(self, _index: int, *, wait_s: float = 1.0) -> Sub:
        if self.refuse or not self.subs:
            raise NoCamera("no camera here")
        return self.subs.pop(0)


def pictures(seconds: float, *, start_ms: int = T0, source: str = "ring") -> list[Frame]:
    levels = [jpeg(level, (240, 320)) for level in (50, 110, 170, 230)]
    return [Frame(seq=i + 1, jpeg=levels[i % 4], width=320, height=240, ts_ms=start_ms + i * 100, source=source)
            for i in range(int(seconds * 10))]


class Runs:
    """The run manager as the recorder sees it: its three hooks and ``run(id)``."""

    def __init__(self) -> None:
        self.runs: dict[str, Any] = {}
        self.spawn_listeners: list[Callable[[Any], None]] = []
        self.report_listeners: list[Callable[[Any, Any], None]] = []
        self.end_listeners: list[Callable[[Any], None]] = []

    def before_spawn(self, fn: Any) -> None:
        self.spawn_listeners.append(fn)

    def on_report(self, fn: Any) -> None:
        self.report_listeners.append(fn)

    def on_end(self, fn: Any) -> None:
        self.end_listeners.append(fn)

    def run(self, run_id: str) -> Any:
        if run_id not in self.runs:
            raise ApiError(404, "not_found", "That run is gone.", run_id)
        return self.runs[run_id]

    def make(self, run_id: str, robot_id: str = "sim-follower-1", cameras: bool = True) -> Any:
        plan = SimpleNamespace(app="wave-hello", key="convex-robotics/wave-hello", version="0.1.0",
                               robot=SimpleNamespace(robot_id=robot_id, type="sim_so101_follower"),
                               cameras=(CameraUse("front", "wrist", 0),) if cameras else ())
        run = SimpleNamespace(id=run_id, state="starting", active=True, plan=plan)
        self.runs[run_id] = run
        return run

    def spawn(self, run: Any) -> float:
        began = time.perf_counter()
        for fn in self.spawn_listeners:
            fn(run)
        return time.perf_counter() - began

    def report(self, run: Any, ring: bool = True) -> float:
        run.state = "running"
        report = {"devices": {"front": {"shm": RING} if ring else {}}}
        began = time.perf_counter()
        for fn in self.report_listeners:
            fn(run, report)
        return time.perf_counter() - began

    def end(self, run: Any) -> float:
        run.state, run.active = "stopped", False
        began = time.perf_counter()
        for fn in self.end_listeners:
            fn(run)
        return time.perf_counter() - began


class Video:
    """The video service as the recorder sees it: both switches, what an encode loads, its listeners."""

    def __init__(self) -> None:
        self.state = "ready"
        self.recording = True
        self.listeners: list[Callable[[dict[str, Any]], None]] = []
        self.failed: list[str] = []

    def record_runs(self) -> bool:
        return self.recording

    def ready(self) -> bool:
        return self.state == "ready"

    def encoder_choice(self) -> Choice:
        if self.state == "ready":
            return FAKE
        raise ClipsUnavailable({"off": "off", "failed": "failed"}.get(self.state, "missing"))

    def encode_failed(self, detail: str) -> None:
        self.failed.append(detail)

    def on_change(self, fn: Callable[[dict[str, Any]], None]) -> None:
        self.listeners.append(fn)

    def switch(self, *, record_runs: bool | None = None, state: str | None = None) -> None:
        if record_runs is not None:
            self.recording = record_runs
        if state is not None:
            self.state = state
        for fn in self.listeners:
            fn({"record_runs": self.recording, "codec": {"state": self.state}})


class Setup:
    def __init__(self, tmp_path: Path, *, argv: list[str] | None = None, total_most: int = 2 * 1024**3) -> None:
        self.clock = Clock()
        self.free = 50 * 1024**3
        self.excluded: list[Path] = []
        self.bus = EventBus()
        self.events, _, _ = self.bus.subscribe(topics=("recordings",))
        self.jobs = JobManager(self.bus, clock_ms=self.clock)
        self.hubs = Hubs()
        self.runs = Runs()
        self.video = Video()
        deps = ServeDeps(clock_ms=self.clock, disk_free=lambda _path: self.free,
                         backup_exclude=self.excluded.append,
                         **({"recorder_argv": lambda: list(argv)} if argv else {}))
        self.clips_dir = tmp_path / "Movies" / "Robot App Store"
        self.clips = ClipService(self.bus, self.jobs, self.hubs, self.runs, video=self.video, deps=deps,
                                 clips_dir=self.clips_dir)
        self.service = RecordingService(self.bus, self.jobs, self.hubs, self.runs, video=self.video,
                                        clips=self.clips, deps=deps, total_most=total_most)
        self.service.follow()
        self.clips.start()
        self.service.start()
        self.heard: list[dict[str, Any]] = []

    def record(self, run_id: str, seconds: float, *, pace: float = 0.002, robot_id: str = "sim-follower-1",
               end: bool = True, wait: bool = True, start_ms: int = T0) -> Any:
        """A run recorded for ``seconds`` of recording time: every picture handed out before its end, when ``wait``."""
        run = self.runs.make(run_id, robot_id)
        sub = Sub(pictures(seconds, start_ms=start_ms), pace)
        sub.room = lambda: (recorder := self.recorder(run_id)) is None or recorder.queue.qsize() < QUEUE_PICTURES
        self.hubs.subs.append(sub)
        self.runs.spawn(run)
        self.runs.report(run)
        if wait:
            _wait(lambda: sub.given >= int(seconds * 10), timeout=60)
            # The recorder child runs at nice 10: on a loaded CI runner writing a minute of pictures can take
            # longer than the minute itself, so the wait scales with the recording.
            _wait(lambda: (self.get(run_id) or {}).get("to_ms", 0) >= seconds * 1000 - 1000, timeout=60 + 2 * seconds)
        if end:
            self.end(run)
        return run

    def end(self, run: Any) -> None:
        self.runs.end(run)
        _wait(lambda: run.id not in self.service._live, timeout=30)

    def recorder(self, run_id: str) -> Any:
        return self.service._live.get(run_id)

    def get(self, run_id: str) -> dict[str, Any] | None:
        try:
            return self.service.get(run_id)
        except ApiError:
            return None

    def drain(self) -> list[dict[str, Any]]:
        while True:
            event = self.events.next(0.05)
            if event is None:
                return self.heard
            self.heard.append(event.data)

    def job(self, job_id: str) -> Any:
        _wait(lambda: not self.jobs.get(job_id).active, timeout=60)
        return self.jobs.get(job_id)

    def close(self) -> None:
        self.service.close()
        self.jobs.shutdown(timeout=2.0)
        self.clips.close()


def _wait(check: Callable[[], bool], timeout: float = 20.0) -> None:
    deadline = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.02)


@pytest.fixture
def setup(tmp_path: Path) -> Iterator[Setup]:
    made = Setup(tmp_path)
    yield made
    made.close()


def _part(service: RecordingService, run_id: str, url: str, range_: str | None = None) -> Any:
    from_ms, to_ms = url.split("-")
    request = Request(params={"run_id": run_id, "from_ms": from_ms, "to_ms": to_ms}, query={}, body={},
                      range=range_)
    return routes._part(SimpleNamespace(recordings=service), request)


def test_a_recording_appears_with_its_first_picture_and_ends_after_its_run(setup: Setup) -> None:
    run = setup.record("r_00000000000a", 12, end=False)
    rec = setup.get(run.id)
    assert rec is not None and list(rec) == list(RECORDING_FIELDS)
    assert {k: rec[k] for k in ("run_id", "app", "key", "version", "robot_id", "robot_type", "camera", "state",
                                "started_at", "ended_at", "from_ms", "dropped_ms", "width", "height", "saved",
                                "expires_at", "problem")} == {
        "run_id": run.id, "app": "wave-hello", "key": "convex-robotics/wave-hello", "version": "0.1.0",
        "robot_id": "sim-follower-1", "robot_type": "sim_so101_follower", "camera": "wrist", "state": "recording",
        "started_at": T0, "ended_at": None, "from_ms": 0, "dropped_ms": 0, "width": 320, "height": 240,
        "saved": 0, "expires_at": None, "problem": None}
    setup.clock.ms = T0 + 20_000
    took = setup.runs.end(run)
    assert took < HOOK_S, took                                  # the end hook never waits for the child
    _wait(lambda: setup.get(run.id)["state"] == "ended")
    rec = setup.get(run.id)
    assert (rec["to_ms"], rec["ended_at"], rec["expires_at"]) == (12_000, T0 + 20_000, T0 + 20_000 + 86_400_000)
    events = setup.drain()
    assert [e["event"] for e in events][0] == "started" and events[-1]["event"] == "ended"
    stored = json.loads((recordings_dir() / run.id / "recording.json").read_text())
    assert stored["schema"] == "monorobot-recording/1" and stored["state"] == "ended" and stored["camera_index"] == 0
    assert {k: stored[k] for k in RECORDING_FIELDS} == rec
    assert setup.service.list() == [rec]


def test_no_recording_without_a_camera_either_switch_or_the_codec(setup: Setup) -> None:
    for run_id, change in (("r_00000000000b", lambda: setattr(setup.video, "recording", False)),
                           ("r_00000000000c", lambda: setattr(setup.video, "state", "missing"))):
        setup.video.recording, setup.video.state = True, "ready"
        change()
        run = setup.runs.make(run_id)
        setup.runs.spawn(run)
        setup.runs.report(run)
        assert setup.recorder(run_id) is None
    run = setup.runs.make("r_00000000000d", cameras=False)
    setup.runs.spawn(run)
    assert setup.recorder(run.id) is None and setup.service.list() == []


def test_no_frame_ring_or_no_room_gives_a_recording_with_no_video_that_goes_with_its_run(setup: Setup) -> None:
    run = setup.runs.make("r_00000000000e")
    setup.runs.spawn(run)
    setup.runs.report(run, ring=False)
    rec = setup.get(run.id)
    assert rec is not None and (rec["state"], rec["problem"], rec["to_ms"]) == ("ended", "no_pictures", 0)
    setup.runs.end(run)
    assert setup.get(run.id) is None
    setup.free = START_FREE - 1
    run = setup.runs.make("r_00000000000f")
    setup.runs.spawn(run)
    rec = setup.get(run.id)
    assert rec is not None and (rec["state"], rec["problem"]) == ("ended", "disk_full")
    assert not (recordings_dir() / run.id).exists()
    setup.runs.report(run)                                       # nothing starts after all
    assert setup.recorder(run.id) is None
    setup.runs.end(run)
    events = [(e["event"], e["recording"]["run_id"], e["recording"]["problem"]) for e in setup.drain()]
    assert events == [("started", "r_00000000000e", "no_pictures"), ("removed", "r_00000000000e", "no_pictures"),
                      ("started", "r_00000000000f", "disk_full"), ("removed", "r_00000000000f", "disk_full")]


def test_only_the_runs_own_pictures_are_recorded_never_the_idle_previews(setup: Setup) -> None:
    run = setup.runs.make("r_000000000010")
    mixed = pictures(2, source="camera") + pictures(3, start_ms=T0 + 5000)
    setup.hubs.subs.append(Sub(mixed, 0.002))
    setup.runs.spawn(run)
    setup.runs.report(run)
    _wait(lambda: (setup.get(run.id) or {}).get("to_ms", 0) >= 2000)
    assert setup.get(run.id)["started_at"] == T0 + 5000
    setup.end(run)


def test_a_run_that_ends_before_its_first_picture_leaves_nothing(setup: Setup) -> None:
    run = setup.runs.make("r_000000000011")
    sub = Sub(pictures(5), 0.002)
    sub.gate.clear()                                              # no picture comes
    setup.hubs.subs.append(sub)
    setup.runs.spawn(run)
    setup.runs.report(run)
    _wait(lambda: setup.recorder(run.id) is not None and setup.recorder(run.id).sub is not None)
    setup.end(run)
    sub.gate.set()
    assert setup.get(run.id) is None and setup.drain() == []
    _wait(lambda: not (recordings_dir() / run.id).exists())


def test_a_run_shorter_than_a_second_keeps_no_recording(setup: Setup) -> None:
    run = setup.record("r_000000000012", 0.6, wait=False, end=False)
    _wait(lambda: setup.get(run.id) is not None)
    setup.end(run)
    _wait(lambda: setup.get(run.id) is None)
    assert [e["event"] for e in setup.drain()][-1] == "removed"


def test_a_hung_recorder_drops_pictures_never_waits_and_is_killed_after_its_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(recordings_mod, "END_KILL_S", 0.5)
    monkeypatch.setattr(recordings_mod, "STALL_S", 1000.0)
    setup = Setup(tmp_path, argv=SLEEPER)
    try:
        run = setup.runs.make("r_000000000013")
        sub = Sub(pictures(30), 0.002, slow=0)
        setup.hubs.subs.append(sub)
        assert setup.runs.spawn(run) < HOOK_S and setup.runs.report(run) < HOOK_S
        _wait(lambda: sub.given == 300, timeout=30)
        gaps = [b - a for a, b in zip(sub.calls, sub.calls[1:], strict=False)]
        assert max(gaps) < GAP_S, max(gaps)                       # the pictures were taken as they came
        rec = setup.get(run.id)
        assert rec is not None and rec["dropped_ms"] >= 20_000    # 3 s queued, some in the pipe, the rest dropped
        child = setup.recorder(run.id).child
        assert setup.runs.end(run) < HOOK_S
        _wait(lambda: child.poll() is not None, timeout=10)
        _wait(lambda: setup.get(run.id) is None)
        removed = [e for e in setup.drain() if e["event"] == "removed"][0]["recording"]
        assert removed["problem"] == "encoder_failed"            # it kept nothing, so it went
    finally:
        setup.close()


def test_a_recorder_that_takes_no_picture_while_pictures_wait_is_killed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(recordings_mod, "STALL_S", 0.5)
    setup = Setup(tmp_path, argv=SLEEPER)
    try:
        run = setup.runs.make("r_000000000014")
        setup.hubs.subs.append(Sub(pictures(60), 0.01, slow=0))
        setup.runs.spawn(run)
        setup.runs.report(run)
        _wait(lambda: setup.get(run.id) is not None)
        child = setup.service._live[run.id].child
        _wait(lambda: child.poll() is not None, timeout=10)
        assert run.active                                          # the run goes on
        _wait(lambda: run.id not in setup.service._live)
        setup.runs.end(run)
    finally:
        setup.close()


def test_a_slow_recorder_drops_pictures_and_keeps_the_rest(tmp_path: Path) -> None:
    setup = Setup(tmp_path, argv=SLOW)
    try:
        run = setup.runs.make("r_000000000015")
        sub = Sub(pictures(20), 0.005, slow=0)
        setup.hubs.subs.append(sub)
        setup.runs.spawn(run)
        setup.runs.report(run)
        _wait(lambda: sub.given == 200, timeout=30)
        assert max(b - a for a, b in zip(sub.calls, sub.calls[1:], strict=False)) < GAP_S
        assert setup.get(run.id)["dropped_ms"] > 0
        assert setup.runs.end(run) < HOOK_S
        _wait(lambda: setup.get(run.id) is not None and setup.get(run.id)["state"] == "ended", timeout=30)
        rec = setup.get(run.id)
        assert rec["problem"] is None and rec["to_ms"] >= 2000         # what it took, it kept
        folder = recordings_dir() / run.id
        kept = mp4.read_fragments(folder)
        assert kept and sum(len(f.samples) for f in kept) >= 10
        with setup.service.part(run.id, kept[0].start_ms, rec["to_ms"]) as part:
            assert len(decode(part)) == sum(len(f.samples) for f in kept)
    finally:
        setup.close()


def test_a_full_disk_stops_recording_and_keeps_what_it_has(setup: Setup) -> None:
    run = setup.runs.make("r_000000000016")
    sub = Sub(pictures(30), 0.01)
    setup.hubs.subs.append(sub)
    setup.runs.spawn(run)
    setup.runs.report(run)
    _wait(lambda: (setup.get(run.id) or {}).get("to_ms", 0) >= 3000)
    setup.free = STOP_FREE - 1
    _wait(lambda: setup.get(run.id)["state"] == "ended")
    rec = setup.get(run.id)
    assert rec["problem"] == "disk_full" and rec["to_ms"] >= 3000 and run.active
    assert sub.ended                                             # it let go of the hub
    setup.runs.end(run)
    assert setup.get(run.id)["problem"] == "disk_full"


def test_turning_either_switch_off_ends_the_recordings_that_run(setup: Setup) -> None:
    for run_id, change in (("r_000000000017", {"record_runs": False}), ("r_000000000018", {"state": "off"})):
        setup.video.recording, setup.video.state = True, "ready"
        run = setup.record(run_id, 4, pace=0.01, end=False)
        setup.video.switch(**change)
        _wait(lambda run=run: setup.get(run.id)["state"] == "ended")
        assert setup.get(run_id)["problem"] is None and run.active
        setup.runs.end(run)


def test_delete_during_its_run_stops_the_recording_and_the_run_goes_on(setup: Setup) -> None:
    run = setup.record("r_000000000019", 3, pace=0.01, end=False, wait=False)
    _wait(lambda: (setup.get(run.id) or {}).get("to_ms", 0) >= 1000)
    child = setup.recorder(run.id).child
    assert setup.service.remove(run.id) == run.id
    assert child.poll() is not None
    assert setup.get(run.id) is None and run.active
    _wait(lambda: not (recordings_dir() / run.id).exists())
    setup.runs.report(run)                                       # a report again records nothing more
    assert setup.recorder(run.id) is None
    setup.runs.end(run)
    with pytest.raises(ApiError) as gone:
        setup.service.remove(run.id)
    assert (gone.value.status, gone.value.message) == (
        404, f"This run's recording isn't on {this_computer()} anymore.")


def test_the_cap_keeps_the_last_span_and_says_so(tmp_path: Path, switch_env: Any) -> None:
    switch_env(MONOROBOT_RECORDING_CAP_S="15")
    setup = Setup(tmp_path)
    try:
        run = setup.record("r_00000000001a", 40)
        rec = setup.get(run.id)
        assert (rec["from_ms"], rec["to_ms"]) == (30_000, 40_000)
        moved = [e["recording"]["from_ms"] for e in setup.drain() if e["event"] == "changed"]
        assert {10_000, 20_000, 30_000} <= set(moved)
        with pytest.raises(ApiError) as before:
            setup.service.still(run.id, 5)
        assert before.value.status == 404
        assert setup.service.still(run.id, 35)[:2] == b"\xff\xd8"
    finally:
        setup.close()


def test_the_next_run_on_the_robot_deletes_its_unsaved_recordings(setup: Setup) -> None:
    first = setup.record("r_00000000001b", 3)
    other = setup.record("r_00000000001c", 3, robot_id="sim-follower-2")
    saved = setup.record("r_00000000001d", 3)
    with setup.service._lock:
        setup.service._recs[saved.id].saved = 1
    busy = setup.record("r_00000000001e", 3)
    with setup.service._lock:
        setup.service._recs[busy.id].jobs.add("j_inflight0000")      # a part being saved from it
    nxt = setup.runs.make("r_00000000001f")
    took = setup.runs.spawn(nxt)
    assert took < HOOK_S
    listed = {r["run_id"] for r in setup.service.list()}
    assert first.id not in listed and {other.id, saved.id, busy.id} <= listed
    _wait(lambda: not (recordings_dir() / first.id).exists())
    setup.runs.end(nxt)


def test_every_recording_goes_24_hours_after_its_run_saved_or_not(setup: Setup) -> None:
    run = setup.record("r_000000000020", 2)
    with setup.service._lock:
        setup.service._recs[run.id].saved = 2
    ended = setup.get(run.id)["ended_at"]
    setup.clock.ms = ended + 86_400_000 - 1
    setup.service.sweep()
    assert setup.get(run.id) is not None
    setup.clock.ms += 1
    setup.service.sweep()
    assert setup.get(run.id) is None
    assert [e["event"] for e in setup.drain()][-1] == "removed"


def test_a_test_retention_sweeps_every_5_seconds(tmp_path: Path, switch_env: Any) -> None:
    switch_env(MONOROBOT_RECORDING_KEEP_S="1")
    setup = Setup(tmp_path)
    try:
        run = setup.record("r_000000000021", 2)
        assert setup.get(run.id)["expires_at"] == setup.get(run.id)["ended_at"] + 1000
        setup.clock.ms += 2000
        _wait(lambda: setup.get(run.id) is None, timeout=12)     # the sweeper's own pass, 5 s at most
    finally:
        setup.close()


def test_past_2_gib_the_oldest_ended_unsaved_recordings_go_first(tmp_path: Path) -> None:
    setup = Setup(tmp_path, total_most=10**12)
    try:
        old = setup.record("r_000000000022", 2)
        saved = setup.record("r_000000000023", 2, robot_id="sim-follower-2", start_ms=T0 + 10_000)
        new = setup.record("r_000000000024", 2, robot_id="sim-follower-3", start_ms=T0 + 20_000)
        with setup.service._lock:
            setup.service._recs[saved.id].saved = 1
        setup.service.sweep()                                     # sizes as they are on disk now
        sizes = {r["run_id"]: r["size_bytes"] for r in setup.service.list()}
        assert len(sizes) == 3
        setup.service.total_most = sizes[saved.id] + sizes[new.id]
        setup.service.sweep()
        assert {r["run_id"] for r in setup.service.list()} == {saved.id, new.id}
        setup.service.total_most = sizes[saved.id]
        setup.service.sweep()
        assert {r["run_id"] for r in setup.service.list()} == {saved.id}   # unsaved before saved, whatever their age
        del old
    finally:
        setup.close()


def _left_by_a_crash(run_id: str, seconds: float) -> Path:
    folder = recordings_dir() / run_id
    folder.mkdir(parents=True, mode=0o700)
    recorder = Recorder(folder, FAKE)
    levels = [jpeg(level, (240, 320)) for level in (60, 140)]
    for i in range(int(seconds * 10)):
        recorder.add(i * 100, levels[i % 2])
    recorder.close()
    with open(folder / "chunk-000001.m4s", "ab") as out:
        out.write(b"\x00" * 333)                                 # a fragment that never got listed
    rec = {"schema": "monorobot-recording/1", "run_id": run_id, "app": "wave-hello", "key": None, "version": "0.1.0",
           "robot_id": "sim-follower-1", "robot_type": "sim_so101_follower", "camera": "wrist",
           "state": "recording", "started_at": T0, "ended_at": None, "from_ms": 0, "to_ms": 2000, "dropped_ms": 0,
           "width": 320, "height": 240, "size_bytes": 0, "saved": 0, "expires_at": None, "problem": None,
           "camera_index": 0, "problem_detail": None}
    (folder / "recording.json").write_text(json.dumps(rec))
    (folder / "parts").mkdir()
    (folder / "parts" / "0-2000.mp4").write_bytes(b"old part")
    return folder


def test_at_start_a_recording_that_died_with_serve_ends_at_its_last_listed_second(tmp_path: Path) -> None:
    folder = _left_by_a_crash("r_000000000025", 6.5)
    chunk = folder / "chunk-000001.m4s"
    whole = chunk.stat().st_size - 333
    (recordings_dir() / "r_000000000026").mkdir()                 # no recording.json: not a recording
    _left_by_a_crash("r_000000000027", 0.5)                       # no whole second
    setup = Setup(tmp_path)
    try:
        rec = setup.get("r_000000000025")
        assert rec is not None and (rec["state"], rec["to_ms"], rec["ended_at"]) == ("ended", 6500, T0 + 6500)
        assert rec["expires_at"] == T0 + 6500 + 86_400_000
        assert chunk.stat().st_size == whole and not list((folder / "parts").iterdir())
        assert setup.get("r_000000000026") is None and setup.get("r_000000000027") is None
        _wait(lambda: not (recordings_dir() / "r_000000000026").exists()
              and not (recordings_dir() / "r_000000000027").exists())
        stored = json.loads((folder / "recording.json").read_text())
        assert stored["state"] == "ended" and stored["to_ms"] == 6500
    finally:
        setup.close()


def test_at_start_a_folder_an_earlier_child_still_holds_is_settled_by_the_sweeper(tmp_path: Path) -> None:
    from monorobot.video.recording import lock

    folder = _left_by_a_crash("r_000000000028", 3)
    held = lock(folder)
    assert held is not None
    setup = Setup(tmp_path)
    try:
        assert setup.get("r_000000000028")["state"] == "ended"
        assert setup.service._recs["r_000000000028"].pending
        torn = (folder / "chunk-000001.m4s").stat().st_size
        os.close(held)
        setup.service.sweep()
        assert not setup.service._recs["r_000000000028"].pending
        assert (folder / "chunk-000001.m4s").stat().st_size == torn - 333      # its tail cut once let go
    finally:
        setup.close()


def test_the_recordings_folder_is_kept_out_of_search_and_backups(setup: Setup, tmp_path: Path) -> None:
    folder = recordings_dir()
    assert not folder.exists() and setup.excluded == []         # a serve that records nothing makes nothing
    setup.record("r_000000000033", 2)
    assert os.stat(folder).st_mode & 0o777 == 0o700
    if sys.platform == "darwin":
        assert (folder / ".metadata_never_index").is_file()
        _wait(lambda: setup.excluded == [folder])
    else:
        assert (folder / "CACHEDIR.TAG").read_text().startswith("Signature: 8a477f597d28d172789f06886806bc55")
    other = tmp_path / "linux"
    other.mkdir()
    mark_folder(other, "linux")
    assert (other / "CACHEDIR.TAG").read_text().startswith("Signature: 8a477f597d28d172789f06886806bc55")
    mark_folder(other, "darwin")
    assert (other / ".metadata_never_index").is_file()


@pytest.mark.skipif(sys.platform != "darwin" or not shutil.which("tmutil"), reason="Time Machine is macOS's")
def test_a_sticky_time_machine_exclusion_on_macos(tmp_path: Path) -> None:
    folder = tmp_path / "recordings"
    folder.mkdir()
    recordings_mod.exclude_from_backups(folder)
    out = subprocess.run(["/usr/bin/tmutil", "isexcluded", str(folder)], capture_output=True, text=True,
                         timeout=20).stdout
    assert "[Excluded]" in out


def test_a_still_is_the_160_px_picture_at_or_before_its_second(setup: Setup) -> None:
    run = setup.record("r_000000000029", 5)
    cv2 = pytest.importorskip("cv2")
    import numpy as np

    for second in (0, 3, 4, 99):
        picture = cv2.imdecode(np.frombuffer(setup.service.still(run.id, second), np.uint8), cv2.IMREAD_COLOR)
        assert picture.shape[:2] == (120, 160)
    with pytest.raises(ApiError) as bad:
        routes._still(SimpleNamespace(recordings=setup.service),
                      Request(params={"run_id": run.id, "s": "x"}, query={}, body={}))
    assert bad.value.status == 400
    with pytest.raises(ApiError) as gone:
        setup.service.still("r_00000000ffff", 1)
    assert gone.value.status == 404


def test_a_part_is_cut_once_and_every_range_is_answered_from_that_cut(setup: Setup) -> None:
    run = setup.record("r_00000000002a", 10, end=False)
    whole = _part(setup.service, run.id, "2000-5000")
    assert whole.status == 200 and whole.content_type == "video/mp4"
    assert dict(whole.headers)["Accept-Ranges"] == "bytes"
    folder = recordings_dir() / run.id / "parts"
    (path,) = folder.iterdir()
    assert path.name.startswith("2000-5000.") and path.suffix == ".mp4"     # a name of its own per cut
    assert os.stat(path).st_mode & 0o777 == 0o600
    one = _part(setup.service, run.id, "2000-5000", "bytes=100-199")
    assert (one.status, one.body, dict(one.headers)["Content-Range"]) == (
        206, whole.body[100:200], f"bytes 100-199/{len(whole.body)}")
    past = _part(setup.service, run.id, "2000-5000", f"bytes={len(whole.body)}-")
    assert past.status == 416
    stamp = path.stat().st_mtime_ns
    _part(setup.service, run.id, "2000-5000", "bytes=0-1")
    assert path.stat().st_mtime_ns == stamp                     # cut once
    with setup.service.part(run.id, 2000, 5000) as clip:
        assert clip == path and len(decode(clip)) == 30
    now = _part(setup.service, run.id, "0-999999")               # past the end: everything on disk
    assert now.status == 200
    setup.end(run)


def test_a_part_answers_at_most_50_mib_at_once(setup: Setup, monkeypatch: pytest.MonkeyPatch) -> None:
    run = setup.record("r_00000000002b", 6)
    monkeypatch.setattr(routes, "PART_MOST", 1000)
    capped = _part(setup.service, run.id, "1000-4000", "bytes=10-")
    with setup.service.part(run.id, 1000, 4000) as path:
        size = path.stat().st_size
    assert (capped.status, len(capped.body), dict(capped.headers)["Content-Range"]) == (
        206, 1000, f"bytes 10-1009/{size}")
    with pytest.raises(ApiError) as whole:
        _part(setup.service, run.id, "1000-4000")
    assert (whole.value.status, whole.value.code) == (413, "too_large")


def _cut(service: RecordingService, run_id: str, from_ms: int, to_ms: int) -> Path:
    with service.part(run_id, from_ms, to_ms) as path:
        return path


def test_the_part_cache_keeps_the_last_three_parts(setup: Setup) -> None:
    run = setup.record("r_00000000002c", 6)
    paths = [_cut(setup.service, run.id, a * 1000, a * 1000 + 1500) for a in range(4)]
    assert not paths[0].exists() and all(p.exists() for p in paths[1:])


def test_a_part_being_read_outlives_its_place_in_the_cache(setup: Setup) -> None:
    """A part that falls out of the cache while an answer reads it is deleted only once that answer lets go of it,
    and a new cut of the same URL never loses its file to the old one's deletion."""
    run = setup.record("r_00000000003a", 8)
    with setup.service.part(run.id, 0, 2000) as held:
        for a in (2, 3, 4):
            _cut(setup.service, run.id, a * 1000, a * 1000 + 1500)
        assert held.exists()                                     # out of the cache, still read
    assert not held.exists()                                     # gone once given back
    again = _cut(setup.service, run.id, 0, 2000)                 # cut anew: a file of its own
    assert again != held and again.exists()
    for a in (2, 3, 4):
        _cut(setup.service, run.id, a * 1000 + 100, a * 1000 + 1600)
    assert not again.exists() and len(setup.service._parts) == 3


def test_refused_part_urls_keep_no_lock(setup: Setup) -> None:
    """A URL is checked before its lock is made, and a cut that fails drops its lock."""
    run = setup.record("r_00000000003b", 3)
    for i in range(50):
        with pytest.raises(ApiError):
            _cut(setup.service, run.id, 100_000 + i, 200_000 + i)
    assert setup.service._parts._cutting == {}


def test_a_whole_part_over_the_cap_is_refused_before_anything_is_cut(
    setup: Setup, monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = setup.record("r_00000000003c", 6)
    monkeypatch.setattr(routes, "PART_MOST", 1000)
    with pytest.raises(ApiError) as whole:
        _part(setup.service, run.id, "1000-4000")
    assert (whole.value.status, whole.value.code) == (413, "too_large")
    assert not list((recordings_dir() / run.id / "parts").iterdir())


@pytest.mark.parametrize(("url", "why"), [
    ("abc-4000", "whole number"), ("1000-x", "whole number"), ("1000-1800", "less than 1 s"),
    ("5500-9000", "less than 1 s"), ("12345678901-1", "whole number"),
])
def test_a_part_the_span_doesnt_hold_is_refused(setup: Setup, url: str, why: str) -> None:
    run = setup.record("r_00000000002d", 6)
    with pytest.raises(ApiError) as refused:
        _part(setup.service, run.id, url)
    assert (refused.value.status, refused.value.code) == (400, "bad_request") and why in refused.value.detail


def test_a_part_before_the_kept_span_is_refused(tmp_path: Path, switch_env: Any) -> None:
    switch_env(MONOROBOT_RECORDING_CAP_S="15")
    setup = Setup(tmp_path)
    try:
        run = setup.record("r_00000000002e", 40)
        with pytest.raises(ApiError) as before:
            _cut(setup.service, run.id, 29_000, 33_000)
        assert before.value.status == 400 and "before the kept span" in before.value.detail
        with setup.service.part(run.id, 30_000, 33_000) as path:
            assert path.is_file()
    finally:
        setup.close()


def test_saving_a_part_adds_a_clip_and_counts_it_on_the_recording(setup: Setup) -> None:
    run = setup.record("r_00000000002f", 8)
    job = setup.service.start_clip(run.id, "part", 2000, 6000)
    assert (job.kind, job.target, job.steps) == ("clip", run.id, ["cut"])
    done = setup.job(job.id)
    assert done.state == "done", done.error
    clip = done.result["clip"]
    assert (clip["kind"], clip["speed"], clip["run_id"], clip["duration_ms"]) == ("part", 1, run.id, 4000)
    assert (clip["width"], clip["height"]) == (320, 240)
    entry = json.loads(index_path().read_text())["clips"][-1]
    video = Path(entry["path"])
    assert video.parent == setup.clips_dir and not video.name.endswith(" summary.mp4")
    assert len(decode(video)) == 40
    assert setup.get(run.id)["saved"] == 1
    assert [e["recording"]["saved"] for e in setup.drain() if e["event"] == "changed"][-1] == 1


def test_a_summary_is_30_s_at_kept_over_30_times_speed(setup: Setup) -> None:
    run = setup.record("r_000000000030", 70)
    job = setup.service.start_clip(run.id, "summary")
    assert job.steps == ["pick", "encode"]
    done = setup.job(job.id)
    assert done.state == "done", done.error
    clip = done.result["clip"]
    assert (clip["kind"], clip["duration_ms"], clip["speed"]) == ("summary", 30_000, 2.33)
    video = Path(json.loads(index_path().read_text())["clips"][-1]["path"])
    assert video.name.endswith(" summary.mp4")
    assert len(decode(video)) == 300
    assert setup.get(run.id)["saved"] == 1


def test_saving_refusals(setup: Setup, monkeypatch: pytest.MonkeyPatch) -> None:
    run = setup.record("r_000000000031", 5)
    with pytest.raises(ApiError) as short:
        setup.service.start_clip(run.id, "summary")
    assert (short.value.status, short.value.code) == (409, "too_short")
    assert short.value.message == "This run is too short for a summary. Save it as a part."
    with pytest.raises(ApiError) as gone:
        setup.service.start_clip("r_00000000ffff", "part", 0, 2000)
    assert (gone.value.status, gone.value.code) == (404, "not_found")
    setup.video.state = "off"
    with pytest.raises(ClipsUnavailable) as off:
        setup.service.start_clip(run.id, "part", 0, 2000)
    assert off.value.reason == "off"
    setup.video.state = "ready"
    setup.free = 10
    with pytest.raises(DiskFullError):
        setup.service.start_clip(run.id, "part", 0, 2000)
    setup.free = 50 * 1024**3
    gate = threading.Event()
    real = setup.clips.store
    monkeypatch.setattr(setup.clips, "store", lambda *a, **k: (gate.wait(10), real(*a, **k))[1])
    first = setup.service.start_clip(run.id, "part", 0, 2000)
    with pytest.raises(ApiError) as busy:
        setup.service.start_clip(run.id, "part", 1000, 3000)
    assert (busy.value.status, busy.value.code, busy.value.info) == (409, "busy", {"job_id": first.id})
    gate.set()
    assert setup.job(first.id).state == "done"
    for body in ({"kind": "whole"}, {"kind": "part", "from_ms": 3000, "to_ms": 2000}, {"kind": "part"},
                 {"kind": "part", "from_ms": -1, "to_ms": 2000}):
        with pytest.raises(ApiError) as bad:
            routes._clip(SimpleNamespace(recordings=setup.service),
                         Request(params={"run_id": run.id}, query={}, body=body))
        assert bad.value.status == 400, body


def test_deleting_a_recording_cancels_a_part_being_saved_from_it(setup: Setup, monkeypatch: pytest.MonkeyPatch) -> None:
    run = setup.record("r_000000000032", 4)
    gate = threading.Event()

    def held(ctx: Any, *args: Any, **kwargs: Any) -> Any:
        while not gate.wait(0.02):
            ctx.check()
        raise AssertionError("not reached")

    monkeypatch.setattr(setup.clips, "store", held)
    job = setup.service.start_clip(run.id, "part", 0, 2000)
    _wait(lambda: setup.jobs.get(job.id).state == "running")
    setup.service.remove(run.id)
    assert setup.job(job.id).state == "cancelled"


def test_health_lists_recordings_while_clips_are_and_recording_is_on(tmp_path: Path, fake_encoder: None) -> None:
    from monorobot.serve.server import EngineServer

    server = EngineServer()
    try:
        server.video.start()
        assert {"clips", "recordings", "video"} <= set(server.live_capabilities())
        server.video.patch(record_runs=False)
        words = server.live_capabilities()
        assert "clips" in words and "recordings" not in words
        server.video.patch(record_runs=True, codec_enabled=False)
        assert not {"clips", "recordings"} & set(server.live_capabilities())
    finally:
        server.server_close()


def test_a_summary_whose_codec_doesnt_load_fails_clips_unavailable_with_its_reason(setup: Setup) -> None:
    import dataclasses

    from monorobot.video.encode import CodecLoadFailed

    run = setup.record("r_000000000034", 62)

    def broken(*_args: Any, **_kwargs: Any) -> Any:
        raise CodecLoadFailed("the library doesn't load here")

    setup.clips._deps = dataclasses.replace(setup.clips._deps, clip_encoder=broken)
    done = setup.job(setup.service.start_clip(run.id, "summary").id)
    assert done.state == "failed"
    assert (done.error["code"], done.error["info"]) == ("clips_unavailable", {"reason": "failed"})
    assert setup.video.failed == ["the library doesn't load here"]
    assert setup.get(run.id)["saved"] == 0 and not list(setup.clips_dir.glob("*.mp4"))


def test_a_run_that_ends_while_its_recorder_starts_never_has_serve_open_the_camera(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The recorder subscribes on the run's thread while the run holds the hub, and the run's end lets go of it
    first, so serve never opens the camera (its light would turn on)."""
    import numpy as np

    from monorobot.serve.frames import FrameHubs

    opened: list[int] = []

    class Camera:
        def get_frame(self) -> Any:
            time.sleep(0.05)
            return np.zeros((48, 64, 3), np.uint8)

        def disconnect(self) -> None:
            pass

    def open_camera(index: int) -> Camera:
        opened.append(index)
        time.sleep(0.3)                                           # a USB camera takes a while to open
        return Camera()

    setup = Setup(tmp_path)
    hubs = FrameHubs(ServeDeps(camera_source=open_camera))
    try:
        setup.service._frames = hubs
        setup.runs.before_spawn(hubs.before_spawn)                # the hubs hook in after the recordings, as serve's
        setup.runs.on_end(hubs.ended)
        real_spawn = recordings_mod.RunRecorder._spawn

        def slow_spawn(self: Any) -> None:
            real_spawn(self)
            time.sleep(0.3)                                       # the child's start on a busy machine

        monkeypatch.setattr(recordings_mod.RunRecorder, "_spawn", slow_spawn)
        run = setup.runs.make("r_000000000035")
        setup.runs.spawn(run)
        setup.runs.report(run)
        setup.runs.end(run)                                       # before the recorder's thread got going
        time.sleep(1.5)
        assert opened == []
        assert hubs.hub(0).subscribers == 0
    finally:
        setup.close()
        hubs.close()


def test_the_next_run_at_once_deletes_a_recording_still_finishing_its_last_second(
    setup: Setup, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Run B starts on the robot right after run A's Stop, while A's child still writes its last second. A's unsaved
    recording goes once it has (``removed``, never ``ended``); one saved from stays."""
    first = setup.record("r_000000000036", 4, end=False)
    kept = setup.record("r_000000000037", 4, end=False, robot_id="sim-follower-2")
    with setup.service._lock:
        setup.service._recs[kept.id].saved = 1
    gate = threading.Event()
    real = setup.service._child_ended

    def held(recorder: Any, code: int) -> None:
        gate.wait(20)                                             # the child still finishing, as long as the test likes
        real(recorder, code)

    monkeypatch.setattr(setup.service, "_child_ended", held)
    setup.runs.end(first)
    setup.runs.end(kept)
    assert first.id in setup.service._live and kept.id in setup.service._live
    for run_id, robot_id in (("r_000000000038", "sim-follower-1"), ("r_000000000039", "sim-follower-2")):
        nxt = setup.runs.make(run_id, robot_id)
        setup.runs.spawn(nxt)
    gate.set()
    _wait(lambda: first.id not in setup.service._live and kept.id not in setup.service._live, timeout=30)
    _wait(lambda: setup.get(first.id) is None)
    assert setup.get(kept.id)["state"] == "ended"
    events = [(e["event"], e["recording"]["run_id"]) for e in setup.drain()]
    assert ("removed", first.id) in events and ("ended", first.id) not in events
    _wait(lambda: not (recordings_dir() / first.id).exists())


def test_a_summary_reads_its_frames_and_their_pictures_from_one_file(
    setup: Setup, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The child may rewrite ``summary.bin`` (thinning, the cap) while a summary is picked; its frames and their
    bytes must come from one generation of the file, or offsets point into another."""
    from monorobot.video import recording as files

    run = setup.record("r_00000000003d", 62)
    path = recordings_dir() / run.id / files.SUMMARY_FILE
    real = files.LogReader.read

    def then_rewritten(self: files.LogReader, pick: Any) -> Any:
        out = real(self, pick)
        log = files.PictureLog.__new__(files.PictureLog)          # the child's rewrite: the oldest picture goes
        log.path, log.dead_bytes = path, 0
        log.entries = [entry for entry, _data in real(files.LogReader(path), lambda entries: entries)]
        log._out = open(path, "ab")                               # noqa: SIM115 - compact closes it
        log.compact(lambda entry: entry is not log.entries[0])
        log.close()
        return out

    monkeypatch.setattr(files.LogReader, "read", then_rewritten)
    done = setup.job(setup.service.start_clip(run.id, "summary").id)
    assert done.state == "done", done.error
    assert done.result["clip"]["duration_ms"] == 30_000


def test_a_recorder_that_cant_start_leaves_no_folder(tmp_path: Path) -> None:
    """The recording reads ``encoder_failed`` with no video, its folder goes at once, and the recording with its run."""
    setup = Setup(tmp_path, argv=[str(tmp_path / "no-such-python")])
    try:
        run = setup.runs.make("r_00000000003e")
        setup.hubs.subs.append(Sub(pictures(3), 0.01))
        setup.runs.spawn(run)
        setup.runs.report(run)
        _wait(lambda: setup.get(run.id) is not None)
        rec = setup.get(run.id)
        assert (rec["state"], rec["problem"], rec["to_ms"]) == ("ended", "encoder_failed", 0)
        _wait(lambda: not (recordings_dir() / run.id).exists())
        setup.runs.end(run)
        assert setup.get(run.id) is None
    finally:
        setup.close()


def test_a_recording_that_cant_be_moved_away_is_deleted_off_the_callers_thread(
    setup: Setup, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When ``.trash`` can't be used, the delete still runs on a thread of its own, never on the run's thread."""
    first = setup.record("r_00000000003f", 2)
    shutil.rmtree(recordings_dir() / ".trash", ignore_errors=True)
    (recordings_dir() / ".trash").write_text("in the way")      # no folder can be moved into it
    real = shutil.rmtree

    def slow_rmtree(path: Any, *args: Any, **kwargs: Any) -> None:
        time.sleep(1.0)
        real(path, *args, **kwargs)

    monkeypatch.setattr(recordings_mod.shutil, "rmtree", slow_rmtree)
    took = setup.runs.spawn(setup.runs.make("r_000000000040"))
    assert took < HOOK_S, took
    assert setup.get(first.id) is None
    _wait(lambda: not (recordings_dir() / first.id).exists(), timeout=10)


def test_a_folder_an_earlier_child_held_at_start_is_settled_soon_after(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Not only by the 10-minute sweep, but once the earlier child's grace has run out."""
    from monorobot.video.recording import lock

    monkeypatch.setattr(recordings_mod, "PENDING_RETRY_S", 0.3)
    folder = _left_by_a_crash("r_000000000041", 3)
    held = lock(folder)
    assert held is not None
    setup = Setup(tmp_path)
    try:
        assert setup.service._recs["r_000000000041"].pending
        os.close(held)
        _wait(lambda: not setup.service._recs["r_000000000041"].pending, timeout=5)
    finally:
        setup.close()


def test_folder_sizes_are_never_read_under_the_services_lock(setup: Setup, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reading a folder's sizes is file I/O, and a run's start and end take this lock."""
    under_lock: list[bool] = []
    real = recordings_mod.files.folder_size

    def watched(folder: Path) -> int:
        under_lock.append(setup.service._lock._is_owned())     # type: ignore[attr-defined]
        return real(folder)

    monkeypatch.setattr(recordings_mod.files, "folder_size", watched)
    monkeypatch.setattr(recordings_mod, "CHANGED_EVERY_S", 0.0)  # every fragment ticks
    run = setup.record("r_000000000042", 4)
    with setup.service.part(run.id, 0, 2000):
        pass
    setup.service.sweep()
    assert under_lock and not any(under_lock)

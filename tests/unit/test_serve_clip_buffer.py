"""``serve/clips.py``: a running camera's last 30 s, the 10 fps timeline, the index, the clip job."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from monorobot.serve import clips as clips_mod
from monorobot.serve.api import ApiError
from monorobot.serve.clips import (
    BUFFER_S,
    CLIP_FIELDS,
    INDEX_SCHEMA,
    OLD_INDEX_SCHEMA,
    ClipBuffer,
    ClipIndex,
    ClipService,
    ClipsUnavailable,
    display_name,
    is_h264_mp4,
    poster_path,
    public,
    timeline,
    video_name,
)
from monorobot.serve.deps import ServeDeps
from monorobot.serve.errors import api_error_for
from monorobot.serve.events import EventBus
from monorobot.serve.frames import Frame, FrameHubs
from monorobot.serve.jobs import JobManager
from monorobot.serve.run_plan import CameraUse
from monorobot.video.codec import FAKE, Choice
from monorobot.video.encode import CodecLoadFailed, EncodeResult


class Clock:
    def __init__(self, ms: int = 1_791_800_000_000) -> None:
        self.ms = ms

    def __call__(self) -> int:
        return self.ms


def frame(seq: int, ts_ms: int, *, jpeg: bytes | None = None) -> Frame:
    return Frame(seq=seq, jpeg=jpeg or b"\xff\xd8" + seq.to_bytes(4, "big") + b"\xff\xd9",
                 width=640, height=480, ts_ms=ts_ms, source="ring")


def _wait(check: Callable[[], bool], timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


def test_the_buffer_keeps_exactly_the_last_300_pictures_at_10_a_second() -> None:
    clock = Clock()
    start = clock.ms
    buffer = ClipBuffer("r_000000000001", "wrist", 0, clock_ms=clock)
    for seq in range(1, 501):                       # 50 s of pictures at 10 a second
        clock.ms = start + (seq - 1) * 100
        buffer.add(frame(seq, clock.ms))
    kept = buffer.frames()
    assert len(kept) == len(buffer) == BUFFER_S * 10 == 300
    assert [f.seq for f in kept] == list(range(201, 501))      # the newest 300, oldest first
    assert kept[0].ts_ms == clock.ms - 29_900
    last5 = buffer.frames(5)
    assert [f.seq for f in last5] == list(range(451, 501))      # 5 s is 50 pictures
    clock.ms += 10_000                                          # nothing for 10 s: older pictures age out
    assert len(buffer.frames()) == 200
    assert buffer.frames(5) == []
    clock.ms += 30_000
    assert buffer.frames() == [] and len(buffer) == 0


def test_the_buffer_keeps_a_hubs_pictures_until_it_is_closed() -> None:
    class Camera:
        def __init__(self) -> None:
            self.n = 0
            self.open = True

        def get_frame(self) -> np.ndarray:
            time.sleep(0.005)
            self.n += 1
            return np.full((48, 64, 3), self.n % 256, dtype=np.uint8)

        def disconnect(self) -> None:
            self.open = False

    cameras: list[Camera] = []

    def source(_index: int) -> Camera:
        cameras.append(Camera())
        return cameras[-1]

    def encode(picture: np.ndarray) -> tuple[bytes, int, int]:
        return b"\xff\xd8" + bytes([int(picture.flat[0])]) + b"\xff\xd9", 64, 48

    hubs = FrameHubs(ServeDeps(camera_source=source), encode=encode, interval_s=0.01)
    try:
        buffer = ClipBuffer("r_000000000001", "wrist", 0, clock_ms=lambda: time.time_ns() // 1_000_000)
        buffer.follow(hubs.subscribe(0))
        _wait(lambda: len(buffer) >= 5)
        seqs = [f.seq for f in buffer.frames()]
        assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)
        buffer.close()
        assert buffer.closed
        _wait(lambda: hubs.hub(0).subscribers == 0 and not cameras[0].open)   # the hub let go of the camera
        kept = len(buffer)
        time.sleep(0.05)
        assert len(buffer) == kept                  # closed: nothing more is kept, what it had stays
    finally:
        hubs.close()


def test_the_timeline_is_one_picture_per_tenth_of_a_second() -> None:
    steady = [frame(n, 1000 + n * 100) for n in range(20)]
    assert timeline(steady) == steady
    jitter = [frame(n, 1000 + n * 100 + (7 if n % 2 else -6)) for n in range(20)]
    assert timeline(jitter) == jitter
    # A missed picture repeats the one before it, so the clip still plays in real time.
    gap = [frame(0, 0), frame(1, 100), frame(2, 400), frame(3, 500)]
    assert [f.seq for f in timeline(gap)] == [0, 1, 1, 1, 2, 3]
    # Two pictures closer than a frame apart: the newer wins.
    close = [frame(0, 0), frame(1, 20), frame(2, 100)]
    assert [f.seq for f in timeline(close)] == [1, 2]
    # A camera slower than 10 a second (7.5) still gives a real-time clip.
    slow = [frame(n, round(n * 133.3)) for n in range(4)]
    assert len(timeline(slow)) == 5
    assert timeline([]) == []
    assert [f.seq for f in timeline(steady, most=5)] == [15, 16, 17, 18, 19]


@pytest.fixture
def utc(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("TZ", "UTC")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


def test_a_clip_is_named_after_its_app_and_its_time(utc: None) -> None:
    assert display_name("wave-hello") == "Wave hello"
    assert display_name("teleop") == "Teleop"
    assert display_name("wave-when-seen") == "Wave when seen"
    moment = 1_791_800_000_000          # 2026-10-12 10:13:20 UTC
    assert video_name("wave-hello", moment) == "Wave hello 2026-10-12 10.13.20.mp4"
    assert video_name("wave-hello", moment, "part") == "Wave hello 2026-10-12 10.13.20.mp4"
    assert video_name("wave-hello", moment, "summary") == "Wave hello 2026-10-12 10.13.20 summary.mp4"


@pytest.mark.parametrize(("reason", "platform", "words"), [
    ("off", "darwin", "Clips are off. Turn on the video codec in Settings."),
    ("off", "linux", "Clips are off. Turn on the video codec in Settings."),
    ("missing", "darwin", "Robot App Store is still getting its video codec. Try again in a minute."),
    ("missing", "linux", "Robot App Store is still getting its video codec. Try again in a minute."),
    ("failed", "darwin", "Clips can't be saved on this Mac right now."),
    ("failed", "linux", "Clips can't be saved on this computer right now."),
])
def test_clips_unavailable_says_the_codecs_state_in_this_computers_words(
    reason: str, platform: str, words: str,
) -> None:
    assert clips_mod.unavailable_words(reason, platform) == words


@pytest.mark.parametrize("reason", ["off", "missing", "failed"])
def test_clips_unavailable_carries_its_reason(reason: str) -> None:
    err = api_error_for(ClipsUnavailable(reason, "why, for the log"))
    assert (err.status, err.code, err.info) == (503, "clips_unavailable", {"reason": reason})
    assert err.message == clips_mod.unavailable_words(reason) and err.detail == "why, for the log"
    with pytest.raises(ValueError):
        ClipsUnavailable("downloading")


def test_an_mp4_without_h264_is_not_taken(tmp_path: Path) -> None:
    path = tmp_path / "x.mp4"
    path.write_bytes(b"\x00\x00\x00\x18ftypisom" + b"mp4v" * 4)
    assert not is_h264_mp4(path)
    path.write_bytes(b"\x00\x00\x00\x18ftypisom" + b"avcC")
    assert is_h264_mp4(path)
    assert not is_h264_mp4(tmp_path / "missing.mp4")


def _entry(clip_id: str, **extra: Any) -> dict[str, Any]:
    entry = {name: None for name in CLIP_FIELDS}
    entry.update(id=clip_id, app="teleop", created_at=1, path=f"/tmp/{clip_id}.mp4")
    entry.update(extra)
    return entry


def test_the_index_keeps_each_clip_with_its_path_privately(tmp_path: Path) -> None:
    index = ClipIndex(tmp_path / "clips" / "index.json")
    assert index.entries() == []
    index.add(_entry("c_aaaaaaaaaaaa"))
    index.add(_entry("c_bbbbbbbbbbbb", camera="wrist"))
    index.add(_entry("c_aaaaaaaaaaaa", camera="top"))        # the same id again replaces it, last
    assert [e["id"] for e in index.entries()] == ["c_bbbbbbbbbbbb", "c_aaaaaaaaaaaa"]
    assert index.get("c_aaaaaaaaaaaa")["camera"] == "top"
    assert index.get("c_nope") is None
    data = json.loads(index.path.read_text())
    assert data["schema"] == INDEX_SCHEMA and data["clips"][0]["path"] == "/tmp/c_bbbbbbbbbbbb.mp4"
    assert os.stat(index.path).st_mode & 0o777 == 0o600
    assert os.stat(index.path.parent).st_mode & 0o777 == 0o700
    clip = public(index.get("c_bbbbbbbbbbbb"))
    assert list(clip) == list(CLIP_FIELDS) and "path" not in clip


def test_an_index_from_before_revision_9_reads_as_last_clips(tmp_path: Path) -> None:
    """An entry of ``monorobot-clips/1`` reads as ``kind: "last"``, ``speed: 1``, ``run_id: null``; the index is
    written back as ``/2``."""
    index = ClipIndex(tmp_path / "index.json")
    old = {name: None for name in CLIP_FIELDS if name not in ("run_id", "kind", "speed")}
    old.update(id="c_aaaaaaaaaaaa", app="teleop", created_at=1, path="/tmp/a.mp4")
    index.path.write_text(json.dumps({"schema": OLD_INDEX_SCHEMA, "clips": [old]}))
    clip = public(index.get("c_aaaaaaaaaaaa"))
    assert (clip["run_id"], clip["kind"], clip["speed"]) == (None, "last", 1)
    index.add(_entry("c_bbbbbbbbbbbb", run_id="r_000000000001", kind="summary", speed=8.4))
    data = json.loads(index.path.read_text())
    assert data["schema"] == INDEX_SCHEMA == "monorobot-clips/2"
    summary = public(index.get("c_bbbbbbbbbbbb"))
    assert (summary["run_id"], summary["kind"], summary["speed"]) == ("r_000000000001", "summary", 8.4)
    odd = public({**old, "kind": "trailer", "speed": True, "run_id": 7})
    assert (odd["run_id"], odd["kind"], odd["speed"]) == (None, "last", 1)


def test_the_index_leaves_out_what_is_not_a_clip(tmp_path: Path) -> None:
    index = ClipIndex(tmp_path / "index.json")
    index.path.write_text(json.dumps({"schema": INDEX_SCHEMA, "clips": [
        _entry("c_aaaaaaaaaaaa"), {"id": "../x", "path": "/tmp/x"}, {"id": "c_nopath"}, "text", None,
    ]}))
    assert [e["id"] for e in index.entries()] == ["c_aaaaaaaaaaaa"]
    index.path.write_text("{not json")
    assert index.entries() == []
    index.path.write_text(json.dumps(["a", "list"]))
    assert index.entries() == []


FAKE_MP4 = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomavc1" + b"\x00" * 64 + b"avcC" + b"\x01" * 32


class FakeRuns:
    """The run manager as the clip service sees it: ``run(id)``, ``before_spawn``, ``on_report`` and ``on_end``."""

    def __init__(self) -> None:
        self.runs: dict[str, Any] = {}
        self.spawn_listeners: list[Any] = []
        self.report_listeners: list[Any] = []
        self.end_listeners: list[Any] = []

    def before_spawn(self, fn: Any) -> None:
        self.spawn_listeners.append(fn)

    def on_report(self, fn: Any) -> None:
        self.report_listeners.append(fn)

    def on_end(self, fn: Any) -> None:
        self.end_listeners.append(fn)

    def run(self, run_id: str) -> Any:
        if run_id not in self.runs:
            raise ApiError(404, "not_found", "That run is gone.", f"no run {run_id}")
        return self.runs[run_id]

    def add(self, run_id: str, *, cameras: tuple[CameraUse, ...] = (CameraUse("front", "wrist", 0),),
            state: str = "running") -> Any:
        plan = SimpleNamespace(
            app="wave-hello", key="convex-robotics/wave-hello", version="0.1.0",
            robot=SimpleNamespace(robot_id="sim-follower-1", type="sim_so101_follower"), cameras=cameras,
        )
        run = SimpleNamespace(id=run_id, state=state, plan=plan)
        run.active = state in ("starting", "running", "stopping")
        self.runs[run_id] = run
        return run

    def spawn(self, run: Any) -> None:
        for fn in self.spawn_listeners:
            fn(run)

    def report(self, run: Any) -> None:
        for fn in self.report_listeners:
            fn(run, {})

    def end(self, run: Any) -> None:
        run.state, run.active = "stopped", False
        for fn in self.end_listeners:
            fn(run)


class Encoder:
    """``ServeDeps.clip_encoder``: writes ``FAKE_MP4``; ``gate`` holds it before it writes, ``fail`` raises."""

    def __init__(self) -> None:
        self.calls: list[tuple[int, Path, float, Choice]] = []
        self.gate = threading.Event()
        self.gate.set()
        self.entered = threading.Event()
        self.fail: BaseException | None = None
        self.data = FAKE_MP4
        self.cancel_hooks: list[Any] = []

    def __call__(self, jpegs: list[bytes], path: Path, fps: float, *, codec: Choice, on_frame: Any = None,
                 on_cancel: Any = None) -> EncodeResult:
        self.calls.append((len(jpegs), path, fps, codec))
        if on_cancel is not None:
            self.cancel_hooks.append(on_cancel(lambda: None))
        self.entered.set()
        while not self.gate.wait(0.02):
            if on_frame is not None:
                on_frame(0)                       # a cancel reaches a waiting encoder too
        if self.fail is not None:
            raise self.fail
        path.write_bytes(self.data)
        for n in range(1, len(jpegs) + 1):
            if on_frame is not None:
                on_frame(n)
        return EncodeResult(640, 480, round(len(jpegs) * 1000 / fps), len(jpegs), (len(jpegs) + 9) // 10)


class Video:
    """``VideoService`` (``serve/video.py``) as the clip service sees it: the codec's state, what an encode loads."""

    def __init__(self) -> None:
        self.state = "ready"
        self.choice: Choice = FAKE
        self.failed: list[str] = []

    def encoder_choice(self) -> Choice:
        if self.state == "ready":
            return self.choice
        raise ClipsUnavailable({"off": "off", "failed": "failed"}.get(self.state, "missing"))

    def encode_failed(self, detail: str) -> None:
        self.failed.append(detail)
        self.state = "failed"


class Setup:
    def __init__(self, tmp_path: Path) -> None:
        self.clock = Clock()
        self.encoder = Encoder()
        self.video = Video()
        self.free = 10 ** 12
        self.bus = EventBus()
        self.jobs = JobManager(self.bus, clock_ms=self.clock)
        self.frames = FrameHubs(ServeDeps(camera_source=lambda _i: None))
        self.runs = FakeRuns()
        deps = ServeDeps(clock_ms=self.clock, clip_encoder=self.encoder, disk_free=lambda _path: self.free)
        self.clips_dir = tmp_path / "Movies" / "Robot App Store"
        self.service = ClipService(self.bus, self.jobs, self.frames, self.runs, video=self.video, deps=deps,
                                   clips_dir=self.clips_dir)
        self.service.follow()
        self.service.start()

    def running(self, run_id: str = "r_00000000000a", **kwargs: Any) -> Any:
        """A running run whose camera's hub is held by it (as the run manager does), and its empty buffer."""
        run = self.runs.add(run_id, **kwargs)
        self.spawn(run)
        self.runs.report(run)
        return run

    def spawn(self, run: Any) -> None:
        """Right before the app starts: the before-spawn listeners, and the run's cameras' hubs held by it."""
        self.runs.spawn(run)
        for use in run.plan.cameras:
            self.frames.release(use.index, run.id)

    def fill(self, run: Any, camera: str = "wrist", count: int = 60) -> list[Frame]:
        buffer = self.service.buffer(run.id, camera)
        assert buffer is not None
        made = []
        for n in range(count):
            self.clock.ms += 100
            made.append(frame(n + 1, self.clock.ms))
            buffer.add(made[-1])
        return made

    def wait_job(self, job_id: str, timeout: float = 5.0) -> dict[str, Any]:
        _wait(lambda: self.jobs.get(job_id).state in ("done", "failed", "cancelled"), timeout)
        return self.jobs.get(job_id).to_dict()

    def close(self) -> None:
        self.service.close()
        self.jobs.shutdown(timeout=2.0)
        self.frames.close()


@pytest.fixture
def setup(tmp_path: Path) -> Iterator[Setup]:
    made = Setup(tmp_path)
    yield made
    made.close()


def test_the_clips_folder_is_made_private_at_start(setup: Setup) -> None:
    assert setup.clips_dir.is_dir()
    assert os.stat(setup.clips_dir).st_mode & 0o777 == 0o700


def test_the_start_sweeps_only_the_temporary_videos_a_dead_serve_left(setup: Setup, tmp_path: Path) -> None:
    folder = setup.clips_dir
    elsewhere = tmp_path / "keep.mp4"
    elsewhere.write_bytes(b"theirs")
    (folder / ".c_aaaaaaaaaaaa.mp4").write_bytes(b"half a clip")
    (folder / ".c_bbbbbbbbbbbb.mp4").symlink_to(elsewhere)            # a link goes, never what it points at
    (folder / ".c_cccccccccccc.mp4").mkdir()                          # a folder is left alone
    for keep in ("Wave hello 2026-10-12 10.13.20.mp4", ".c_short.mp4", "c_aaaaaaaaaaaa.mp4", ".c_aaaaaaaaaaaa.mov"):
        (folder / keep).write_bytes(b"x")
    setup.service.start()
    assert sorted(p.name for p in folder.iterdir()) == sorted([
        ".c_cccccccccccc.mp4", "Wave hello 2026-10-12 10.13.20.mp4", ".c_short.mp4", "c_aaaaaaaaaaaa.mp4",
        ".c_aaaaaaaaaaaa.mov"])
    assert elsewhere.read_bytes() == b"theirs"


def test_a_clip_job_saves_the_video_poster_and_index_entry(setup: Setup, utc: None) -> None:
    sub, _, _ = setup.bus.subscribe(topics=("clips",))
    run = setup.running()
    pictures = setup.fill(run, count=80)
    job = setup.service.start_clip(run.id, seconds=5)
    assert (job.kind, job.target, job.steps) == ("clip", run.id, ["collect", "encode"])
    done = setup.wait_job(job.id)
    assert done["state"] == "done", done
    clip = done["result"]["clip"]
    assert list(clip) == list(CLIP_FIELDS)
    assert clip["id"].startswith("c_") and len(clip["id"]) == 14
    assert {k: clip[k] for k in ("app", "key", "version", "robot_id", "robot_type", "camera")} == {
        "app": "wave-hello", "key": "convex-robotics/wave-hello", "version": "0.1.0",
        "robot_id": "sim-follower-1", "robot_type": "sim_so101_follower", "camera": "wrist",
    }
    assert (clip["run_id"], clip["kind"], clip["speed"]) == (run.id, "last", 1)
    assert setup.encoder.calls[0][0] == 50 and setup.encoder.calls[0][2] == 10      # the last 5 s at 10 fps
    assert setup.encoder.calls[0][3] is FAKE
    assert (clip["duration_ms"], clip["width"], clip["height"]) == (5000, 640, 480)
    assert clip["created_at"] == setup.clock.ms and clip["posted"] is None
    entry = setup.service.index.get(clip["id"])
    video = Path(entry["path"])
    assert video.parent == setup.clips_dir
    assert video.name == time.strftime("Wave hello %Y-%m-%d %H.%M.%S.mp4", time.gmtime(clip["created_at"] / 1000))
    assert video.read_bytes() == FAKE_MP4
    assert clip["sha256"] == hashlib.sha256(FAKE_MP4).hexdigest() and clip["size_bytes"] == len(FAKE_MP4)
    assert poster_path(clip["id"]).read_bytes() == pictures[-50:][25].jpeg          # the middle picture
    assert os.stat(poster_path(clip["id"])).st_mode & 0o777 == 0o600
    assert [p.name for p in setup.clips_dir.iterdir()] == [video.name]
    event = sub.next(1.0)
    assert event is not None and event.topic == "clips"
    assert event.data == {"event": "added", "clip": clip}


def test_clips_saved_in_the_same_second_never_replace_each_other(setup: Setup) -> None:
    run = setup.running()
    setup.fill(run)
    names = []
    for _ in range(3):
        done = setup.wait_job(setup.service.start_clip(run.id, seconds=5).id)
        assert done["state"] == "done", done
        names.append(Path(setup.service.index.get(done["result"]["clip"]["id"])["path"]).name)
    stem = names[0][:-4]
    assert names == [f"{stem}.mp4", f"{stem} 2.mp4", f"{stem} 3.mp4"]


def test_the_camera_by_name_and_the_first_by_default(setup: Setup) -> None:
    run = setup.running(cameras=(CameraUse("front", "wrist", 0), CameraUse("top", "overhead", 1)))
    setup.fill(run, "overhead", count=60)
    done = setup.wait_job(setup.service.start_clip(run.id, seconds=5, camera="overhead").id)
    assert done["result"]["clip"]["camera"] == "overhead"
    with pytest.raises(ApiError) as caught:
        setup.service.start_clip(run.id, camera="side")
    assert (caught.value.status, caught.value.code) == (409, "no_camera")
    setup.fill(run, "wrist", count=60)
    done = setup.wait_job(setup.service.start_clip(run.id, seconds=5).id)
    assert done["result"]["clip"]["camera"] == "wrist"


def _refused(fn: Callable[[], Any]) -> tuple[int, str, dict[str, Any] | None]:
    with pytest.raises(Exception) as caught:       # ApiError, or an engine exception api_error_for maps
        fn()
    err = api_error_for(caught.value)
    return err.status, err.code, err.info


def test_each_refusal(setup: Setup) -> None:
    service = setup.service
    assert _refused(lambda: service.start_clip("r_000000000404"))[:2] == (404, "not_found")
    starting = setup.runs.add("r_00000000000b", state="starting")
    assert _refused(lambda: service.start_clip(starting.id))[:2] == (409, "run_not_active")
    no_camera = setup.running("r_00000000000c", cameras=())
    assert _refused(lambda: service.start_clip(no_camera.id))[:2] == (409, "no_camera")
    unwatched = setup.runs.add("r_00000000000d")      # the clip service never saw it start: no buffer
    assert _refused(lambda: service.start_clip(unwatched.id))[:2] == (409, "no_camera")

    run = setup.running()
    pictures = setup.fill(run, count=100)
    for state, reason in (("off", "off"), ("missing", "missing"), ("downloading", "missing"), ("failed", "failed")):
        setup.video.state = state
        assert _refused(lambda: service.start_clip(run.id)) == (503, "clips_unavailable", {"reason": reason})
    setup.video.state = "ready"
    setup.free = 2 * sum(len(p.jpeg) for p in pictures[-50:]) - 1
    assert _refused(lambda: service.start_clip(run.id, seconds=5)) == (507, "disk_full", None)
    setup.free = 2 * sum(len(p.jpeg) for p in pictures[-50:])
    assert setup.wait_job(service.start_clip(run.id, seconds=5).id)["state"] == "done"
    setup.free = 10 ** 12

    setup.encoder.gate.clear()
    first = service.start_clip(run.id)
    status, code, info = _refused(lambda: service.start_clip(run.id))
    assert (status, code, info) == (409, "busy", {"job_id": first.id})
    setup.encoder.gate.set()
    assert setup.wait_job(first.id)["state"] == "done"

    setup.runs.end(run)
    assert _refused(lambda: service.start_clip(run.id))[:2] == (409, "run_not_active")
    assert service.buffer(run.id, "wrist") is None             # dropped when the run ended
    assert setup.frames.hub(0).subscribers == 0


def test_a_clip_asked_for_as_the_run_turns_running_waits_for_its_pictures(setup: Setup) -> None:
    run = setup.runs.add("r_00000000000a", state="starting")
    setup.spawn(run)
    buffer = setup.service.buffer(run.id, "wrist")
    assert buffer is not None and len(buffer) == 0 and setup.frames.hub(0).subscribers == 0
    # The run manager says running, and only then do its report listeners hear the report.
    run.state = "running"
    job = setup.service.start_clip(run.id, seconds=5)             # not 409 no_camera
    setup.runs.report(run)
    assert setup.service.buffer(run.id, "wrist") is buffer and setup.frames.hub(0).subscribers == 1
    setup.fill(run)
    done = setup.wait_job(job.id)
    assert done["state"] == "done", done
    setup.runs.report(run)                                        # a report read again: still one subscriber
    assert setup.frames.hub(0).subscribers == 1


def test_a_run_that_ends_before_its_report_keeps_no_buffer(setup: Setup) -> None:
    run = setup.runs.add("r_00000000000a", state="starting")
    setup.spawn(run)
    assert setup.service.buffer(run.id, "wrist") is not None
    setup.runs.end(run)
    assert setup.service.buffer(run.id, "wrist") is None
    setup.runs.report(run)                                        # a late report makes none either
    assert setup.service.buffer(run.id, "wrist") is None
    assert setup.frames.hub(0).subscribers == 0


def test_a_clip_asked_for_before_any_picture_fails_with_no_camera(
    setup: Setup, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(clips_mod, "FIRST_PICTURE_WAIT_S", 0.2)
    run = setup.running()
    done = setup.wait_job(setup.service.start_clip(run.id).id)
    assert done["state"] == "failed" and done["error"]["code"] == "no_camera"
    assert setup.encoder.calls == []


def test_a_failed_or_cancelled_clip_leaves_no_file(setup: Setup) -> None:
    run = setup.running()
    setup.fill(run)

    setup.encoder.fail = CodecLoadFailed("the codec library doesn't load: dlopen failed")
    done = setup.wait_job(setup.service.start_clip(run.id, seconds=5).id)
    assert done["state"] == "failed" and done["error"]["code"] == "clips_unavailable"
    assert done["error"]["info"] == {"reason": "failed"}
    assert setup.video.failed and setup.video.state == "failed"         # the codec reads failed
    setup.video.state = "ready"

    setup.encoder.fail = None
    setup.encoder.data = b"\x00\x00\x00\x18ftypisom" + b"mp4v" * 8     # not H.264: never kept
    done = setup.wait_job(setup.service.start_clip(run.id, seconds=5).id)
    assert done["state"] == "failed" and done["error"]["code"] == "internal"

    setup.encoder.data = FAKE_MP4
    setup.encoder.fail = OSError(28, "No space left on device")
    done = setup.wait_job(setup.service.start_clip(run.id, seconds=5).id)
    assert done["state"] == "failed" and done["error"]["code"] == "disk_full"
    assert "info" not in done["error"]

    setup.encoder.fail = None
    setup.encoder.gate.clear()
    setup.encoder.entered.clear()
    job = setup.service.start_clip(run.id, seconds=5)
    assert setup.encoder.entered.wait(2)
    setup.jobs.cancel(job.id)
    assert setup.wait_job(job.id)["state"] == "cancelled"
    setup.encoder.gate.set()
    assert setup.encoder.cancel_hooks                                    # the child's kill was registered

    assert list(setup.clips_dir.iterdir()) == []
    assert setup.service.index.entries() == []
    assert not clips_mod.posters_dir().exists() or list(clips_mod.posters_dir().iterdir()) == []


def test_no_refusal_or_failed_clip_names_a_path(setup: Setup, tmp_path: Path) -> None:
    """The clips folder, a video's path and the index's stay in serve's log."""
    paths = (str(tmp_path), str(setup.clips_dir), str(clips_mod.clips_home()))

    def clean(error: dict[str, Any]) -> dict[str, Any]:
        text = json.dumps(error)
        assert not any(path in text for path in paths), text
        return error

    run = setup.running()
    setup.fill(run, count=100)
    setup.free = 0
    with pytest.raises(Exception) as caught:
        setup.service.start_clip(run.id, seconds=5)
    refused = clean(api_error_for(caught.value).to_dict()["error"])
    assert refused["code"] == "disk_full" and "bytes free on the clips disk" in refused["detail"]
    setup.free = 10 ** 12

    video = str(setup.clips_dir / ".c_000000000000.mp4")
    named = str(setup.clips_dir / "Wave hello 2026-10-18 09.30.12.mp4")
    for fail, code, reason in [
        (OSError(errno.ENOSPC, "No space left on device", video), "disk_full", "No space left on device"),
        (PermissionError(errno.EACCES, "Permission denied", video, None, named), "internal", "Permission denied"),
        (FileExistsError(f"100 clips named {named} already"), "internal", "can't be written"),
    ]:
        setup.encoder.fail = fail
        done = setup.wait_job(setup.service.start_clip(run.id, seconds=5).id)
        assert done["state"] == "failed" and clean(done["error"])["code"] == code, done
        assert reason in done["error"]["detail"]
    setup.encoder.fail = None

    # The encoder wrote no video because the disk filled while it wrote.
    setup.encoder.data = b"\x00\x00\x00\x18ftypisom" + b"mp4v" * 8
    setup.encoder.gate.clear()
    setup.encoder.entered.clear()
    job = setup.service.start_clip(run.id, seconds=5)
    assert setup.encoder.entered.wait(2)
    setup.free = 0
    setup.encoder.gate.set()
    done = setup.wait_job(job.id)
    assert done["state"] == "failed" and clean(done["error"])["code"] == "disk_full"
    setup.free = 10 ** 12
    setup.encoder.data = FAKE_MP4

    # The index can't be written: its folder is a file.
    blocked = tmp_path / "blocked"
    blocked.write_text("not a folder")
    setup.service.index = ClipIndex(blocked / "index.json")
    done = setup.wait_job(setup.service.start_clip(run.id, seconds=5).id)
    assert done["state"] == "failed" and clean(done["error"])["code"] == "internal", done
    assert "Not a directory" in done["error"]["detail"]
    assert list(setup.clips_dir.iterdir()) == []


def test_a_run_that_ends_while_its_clip_saves_still_gets_its_clip(setup: Setup) -> None:
    run = setup.running()
    setup.fill(run)
    setup.encoder.gate.clear()
    setup.encoder.entered.clear()
    job = setup.service.start_clip(run.id, seconds=5)
    assert setup.encoder.entered.wait(2)
    setup.runs.end(run)
    setup.encoder.gate.set()
    done = setup.wait_job(job.id)
    assert done["state"] == "done" and done["result"]["clip"]["duration_ms"] == 5000


def test_closing_the_service_lets_go_of_every_camera(setup: Setup) -> None:
    run = setup.running(cameras=(CameraUse("front", "wrist", 0), CameraUse("top", "overhead", 1)))
    assert setup.frames.hub(0).subscribers == 1 and setup.frames.hub(1).subscribers == 1
    setup.service.close()
    assert setup.service.buffer(run.id, "wrist") is None
    _wait(lambda: setup.frames.hub(0).subscribers == 0 and setup.frames.hub(1).subscribers == 0)
    setup.runs.report(setup.runs.add("r_00000000000e"))       # closed: no new buffer
    assert setup.service.buffer("r_00000000000e", "wrist") is None

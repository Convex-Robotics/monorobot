"""Run recordings: a whole run recorded, saved from and played back, the cap and retention, the events' order,
the Stop with recording on, and the recorder's CPU, against a real serve.

Every serve runs with ``MONOROBOT_SIM_ONLY=1`` and a synthetic camera, so no device is opened. The encoder is the
fake, except in the legs marked ``openh264``, which use the library ``MONOROBOT_OPENH264`` names (skipped without
one, failed under ``RAS_REQUIRE_OPENH264=1``). Stop times, the recorder's CPU and sizes go to the "e2e notes".
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import stat
import struct
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from monorobot.serve.recordings import RECORDING_FIELDS
from monorobot.video import codec, pipe
from monorobot.video.mp4 import find_box
from tests.e2e.harness import (
    CLIPS_DIR_OPTION,
    FINISHED,
    RUN_ENDED,
    Engine,
    EventStream,
    Harness,
    Response,
    note,
    real_encoder_env,
)
from tests.e2e.test_w4_runs import _pip_started, _Preview, _wait_for

FOLLOWER = "sim_so101_follower"
APP = "wave-when-seen"                     # a fixture app with a required camera; it holds still until stopped
APP_TITLE = "Wave when seen"
CAMERA = {"name": "wrist", "index": 0, "unique_id": None}
JPEG_MAGIC = b"\xff\xd8\xff"
FPS = 10                                   # the hub's beat: what the recorder gets
WIDTH, HEIGHT = 640, 480                   # the synthetic camera's pictures, as the hub hands them over
STILL_WIDTH = 160
RECORD_S = 120.0
LAST_AT_S = 60.0                           # [Save last 30 s] at 1:00
LAST_S = 30
PART = (20_000, 40_000)                    # the part saved after the run: 0:20 to 0:40
LIVE_PART_FROM_MS = 50_000                 # a part to "now" asked for during the run (to_ms past the end)
CPU_WARMUP_S = 5.0                         # the recorder's CPU is read from this long after its first picture
CPU_BUDGET = 10.0                          # % of one core at 10 fps on the Mac
VIDEO_MB_PER_MIN = 8.0                     # about 8 MB a minute at most (the keyframe floor on noise)
FOLDER_MB_PER_MIN = 9.0                    # about 270 MB per 30 minutes with stills and summary pictures
KEY_GAP_MS = 1000 + 3 * 1000 / FPS          # one IDR a second, at the first picture at or after it
CHANGED_EVERY_MS = 5000                    # a recording's progress `changed` at most every 5 s
STOP_MS = 300.0                            # a Stop answers within this
STOP_ROUNDS = {"fine": 20, "hung": 12}
PREVIEWS = 4                               # serve's most, two per camera
CAP_S = 15                                 # MONOROBOT_RECORDING_CAP_S in the retention test
KEEP_S = 20                                # MONOROBOT_RECORDING_KEEP_S in the retention test
SWEEP_S = 5.0                              # the sweeper's beat while a test variable is set
_CONFIRMED_RE = re.compile(r"run (r_[A-Za-z0-9]+): .*'s driver confirmed the stop in (\d+) ms")


@pytest.fixture(autouse=True)
def _warm(e2e: Harness) -> None:
    """Python's byte-code caches for the simulated arm's driver, so a first run times like any other."""
    e2e.warm_sim()


def _refused(answer: Response, status: int, code: str) -> dict[str, Any]:
    assert (answer.status, answer.error.get("code")) == (status, code), answer
    return answer.error


def _ok(answer: Response, status: int = 200) -> Any:
    assert answer.status == status, answer
    return answer.body


def _filmed_follower(eng: Engine) -> str:
    """The fixture app installed and a simulated follower with the synthetic camera as its ``wrist``."""
    job = eng.install(f"convex-robotics/{APP}")
    assert job["state"] == "done", job
    follower = str(_ok(eng.post("/v0/robots", {"via": "sim", "type": FOLLOWER}))["robot"]["id"])
    _ok(eng.patch(f"/v0/robots/{follower}", {"cameras": [CAMERA]}))
    return follower


def _running(eng: Engine, run_id: str) -> dict[str, Any]:
    run = eng.wait_run(run_id, states={"running"}, timeout=45.0)
    assert run["state"] == "running", (run, eng.run_log(run_id))
    return run


def _stop(eng: Engine, run_id: str) -> dict[str, Any]:
    _ok(eng.post(f"/v0/runs/{run_id}/stop", {"source": "esc"}))
    run = eng.wait_run(run_id, timeout=30.0)
    assert run["state"] == "stopped", (run, eng.run_log(run_id))
    return run


def _of(stream: EventStream, topic: str, run_id: str, event: str | None = None) -> list[dict[str, Any]]:
    """The ``recordings`` (or ``runs``) messages of one run, in order (``event``: only those)."""
    out = []
    for message in list(stream.messages):
        if message.get("topic") != topic:
            continue
        data = message["data"]
        item = data.get("recording") or data.get("run") or {}
        if item.get("run_id", item.get("id")) != run_id:
            continue
        if event is None or data.get("event") == event:
            out.append(message)
    return out


def _rec_event(stream: EventStream, run_id: str, event: str, timeout: float = 20.0,
               where: Any = None) -> dict[str, Any]:
    return stream.wait("recordings", lambda m: m["data"]["event"] == event
                       and m["data"]["recording"]["run_id"] == run_id and (where is None or where(m)),
                       timeout=timeout)


def _run_state_seq(stream: EventStream, run_id: str, state: str) -> int:
    for message in _of(stream, "runs", run_id):
        if message["data"]["run"]["state"] == state:
            return int(message["seq"])
    raise AssertionError(f"no runs event gave {run_id} the state {state}")


def _recording(eng: Engine, run_id: str) -> dict[str, Any]:
    return dict(_ok(eng.get(f"/v0/recordings/{run_id}"))["recording"])


def _check_recording_shape(rec: dict[str, Any], run_id: str, follower: str) -> None:
    """Its fields in order, no path anywhere, this run's names."""
    assert list(rec) == list(RECORDING_FIELDS), list(rec)
    assert "/" not in json.dumps(rec).replace("convex-robotics/", ""), rec
    assert {k: rec[k] for k in ("run_id", "app", "key", "version", "robot_id", "robot_type", "camera")} == {
        "run_id": run_id, "app": APP, "key": f"convex-robotics/{APP}", "version": "0.1.0", "robot_id": follower,
        "robot_type": FOLLOWER, "camera": "wrist"}, rec
    assert (rec["width"], rec["height"]) == (WIDTH, HEIGHT), rec


def _percentile(values: list[float], fraction: float) -> float:
    """Nearest rank: the smallest value with at least ``fraction`` of the values at or below it."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]


def _spread(values: list[float]) -> str:
    return (f"p50 {_percentile(values, 0.5):.1f} ms, p95 {_percentile(values, 0.95):.1f} ms, "
            f"p99 {_percentile(values, 0.99):.1f} ms, max {max(values):.1f} ms")


def _modes(path: Path) -> tuple[set[int], set[int]]:
    folders, files = {stat.S_IMODE(path.stat().st_mode)}, set()
    for item in path.rglob("*"):
        bits = stat.S_IMODE(item.lstat().st_mode)
        (folders if item.is_dir() else files).add(bits)
    return folders, files


def _children_running(parent: int, text: str) -> list[int]:
    out = subprocess.run(["ps", "-A", "-o", "pid=,ppid=,stat=,command="], capture_output=True, text=True,
                         check=False).stdout
    found = []
    for line in out.splitlines():
        parts = line.split(None, 3)
        if len(parts) == 4 and int(parts[1]) == parent and text in parts[3] and not parts[2].startswith("Z"):
            found.append(int(parts[0]))
    return found


def _cpu_s(pid: int) -> float:
    """The CPU time ``pid`` has used, user and system, in seconds."""
    if sys.platform == "linux":
        after = Path(f"/proc/{pid}/stat").read_text(encoding="ascii").rsplit(")", 1)[1].split()
        return (int(after[11]) + int(after[12])) / os.sysconf("SC_CLK_TCK")
    text = subprocess.run(["ps", "-o", "time=", "-p", str(pid)], capture_output=True, text=True,
                          check=True).stdout.strip()
    days, _, clock = text.rpartition("-")
    seconds = 0.0
    for part in clock.split(":"):
        seconds = seconds * 60 + float(part)
    return seconds + (int(days) * 86400 if days else 0)


@dataclass
class _Cpu:
    """A child's CPU time over a window of wall time."""

    pid: int
    cpu0: float
    wall0: float
    cpu1: float = 0.0
    wall1: float = 0.0

    @classmethod
    def begin(cls, pid: int) -> _Cpu:
        return cls(pid, _cpu_s(pid), time.monotonic())

    def end(self) -> float:
        self.cpu1, self.wall1 = _cpu_s(self.pid), time.monotonic()
        return self.percent

    @property
    def percent(self) -> float:
        return 100.0 * (self.cpu1 - self.cpu0) / max(1e-6, self.wall1 - self.wall0)

    @property
    def window_s(self) -> float:
        return self.wall1 - self.wall0


@dataclass
class _Mp4:
    """What a plain MP4's sample tables say."""

    samples: int
    durations_ms: list[float]
    keys: list[int]                 # 0-based sample numbers of the sync samples
    timescale: int

    @property
    def duration_ms(self) -> float:
        return sum(self.durations_ms)

    def key_times_ms(self) -> list[float]:
        starts, at = [], 0.0
        for duration in self.durations_ms:
            starts.append(at)
            at += duration
        return [starts[k] for k in self.keys]


def _full_box_body(data: bytes, path: list[bytes]) -> bytes:
    """A full box's body, after its size, type, version and flags."""
    return find_box(data, path)[12:]


def _read_mp4(path: Path) -> _Mp4:
    """The video track's samples of a plain MP4 (``ftyp``, ``moov`` with one ``trak``, ``mdat``), read box by box."""
    data = path.read_bytes()
    assert data[4:8] == b"ftyp", path
    stbl = [b"moov", b"trak", b"mdia", b"minf", b"stbl"]
    mdhd = find_box(data, [b"moov", b"trak", b"mdia", b"mdhd"])
    timescale = struct.unpack(">I", mdhd[20:24] if mdhd[8] == 0 else mdhd[28:32])[0]
    stts = _full_box_body(data, [*stbl, b"stts"])
    durations: list[float] = []
    for i in range(struct.unpack(">I", stts[:4])[0]):
        count, delta = struct.unpack(">II", stts[4 + 8 * i:12 + 8 * i])
        durations += [delta * 1000.0 / timescale] * count
    stsz = _full_box_body(data, [*stbl, b"stsz"])
    samples = struct.unpack(">I", stsz[4:8])[0]
    try:
        stss = _full_box_body(data, [*stbl, b"stss"])
        keys = [struct.unpack(">I", stss[4 + 4 * i:8 + 4 * i])[0] - 1 for i in range(struct.unpack(">I", stss[:4])[0])]
    except KeyError:
        keys = list(range(samples))     # no stss: every sample is a sync sample
    assert samples == len(durations), (path, samples, len(durations))
    assert b"avcC" in find_box(data, [*stbl, b"stsd"]), path
    return _Mp4(samples=samples, durations_ms=durations, keys=keys, timescale=timescale)


@dataclass
class _Decoded:
    """What OpenCV's reader got out of a video: its frames' count and size, and how much each frame varies."""

    frames: int
    sizes: set[tuple[int, int]]
    spreads: list[float]            # each frame's standard deviation (0 for a flat gray picture)
    moved: float                    # the mean difference between the first frame and one a second later


def _decode(path: Path) -> _Decoded:
    capture = cv2.VideoCapture(str(path))
    assert capture.isOpened(), f"OpenCV can't open {path}"
    frames, sizes, spreads = 0, set(), []
    first = later = None
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames += 1
            sizes.add((int(frame.shape[1]), int(frame.shape[0])))
            spreads.append(float(np.std(frame)))
            if first is None:
                first = frame.astype(np.int16)
            elif frames == FPS + 1:
                later = frame.astype(np.int16)
    finally:
        capture.release()
    moved = float(np.mean(np.abs(later - first))) if first is not None and later is not None else 0.0
    return _Decoded(frames=frames, sizes=sizes, spreads=spreads, moved=moved)


def _check_plays(path: Path, *, encoder: str, seconds: float, label: str, every_second_key: bool = True) -> str:
    """The clip at ``path`` is H.264 MP4 of about ``seconds``, keyed each second, and decodes frame by frame into
    the camera's pictures: the test pattern with the real encoder, flat gray with the fake. Returns a summary."""
    mp4 = _read_mp4(path)
    assert abs(mp4.duration_ms - seconds * 1000) <= 1500, (label, mp4.duration_ms, seconds)
    assert mp4.keys and mp4.keys[0] == 0, (label, mp4.keys[:5])
    if every_second_key:
        times = mp4.key_times_ms()
        gaps = [b - a for a, b in zip(times, times[1:], strict=False)]
        # An IDR at the first picture of each whole second: a gap is a second, give or take a picture's interval.
        assert gaps and max(gaps) <= KEY_GAP_MS, (label, "a keyframe each second", gaps)
        assert len(mp4.keys) >= int(seconds) - 1, (label, len(mp4.keys), seconds)
    decoded = _decode(path)
    assert decoded.frames == mp4.samples, (label, "OpenCV read every sample", decoded.frames, mp4.samples)
    assert decoded.sizes == {(WIDTH, HEIGHT)}, (label, decoded.sizes)
    if encoder == "openh264":
        # The synthetic camera's gradient and moving bar: never a flat picture, and a second later it moved.
        assert min(decoded.spreads) > 20.0, (label, min(decoded.spreads))
        assert decoded.moved > 1.0, (label, decoded.moved)
    else:
        assert max(decoded.spreads) < 3.0, (label, "the fake encoder's gray", max(decoded.spreads))
    return (f"{label}: {mp4.samples} frames, {mp4.duration_ms / 1000:.1f} s, {len(mp4.keys)} keyframes, "
            f"{path.stat().st_size / 1e6:.2f} MB")


def _clip_file(eng: Engine, e2e: Harness, clip: dict[str, Any]) -> Path:
    """The clip's video, where the engine's own index (``clips/index.json``) says it is: in this serve's clips folder,
    with the clip's size and SHA-256. Never found by its content: with the fake encoder the last 30 s and a summary
    are the same 300 gray pictures, byte for byte, so two clips can share a hash."""
    folder = eng.clips_dir if e2e.serve_has_option(CLIPS_DIR_OPTION) else eng.home / "clips"
    index = json.loads((eng.home / "clips" / "index.json").read_text(encoding="utf-8"))
    (entry,) = [e for e in index["clips"] if e["id"] == clip["id"]]
    path = Path(entry["path"])
    assert path.parent == folder and path.is_file(), (entry, sorted(p.name for p in folder.glob("*")))
    data = path.read_bytes()
    assert (len(data), hashlib.sha256(data).hexdigest()) == (clip["size_bytes"], clip["sha256"]), path
    return path


def _saved_clip(eng: Engine, run_id: str, body: dict[str, Any], steps: list[str], timeout: float = 120.0
                ) -> dict[str, Any]:
    answer = eng.post(f"/v0/recordings/{run_id}/clip", body)
    assert answer.status == 202, answer
    job = answer.body["job"]
    assert (job["kind"], job["target"], job["steps"]) == ("clip", run_id, steps), job
    done = eng.wait_job(job["id"], states=FINISHED, timeout=timeout)
    assert done["state"] == "done", done
    return dict(done["result"]["clip"])


def _encoder_env(encoder: str) -> dict[str, str]:
    return real_encoder_env() if encoder == "openh264" else {}


@pytest.mark.timeout(480)                  # 2 minutes recorded, then the saves and the checks
@pytest.mark.requires("recordings", "clips", "video", "runs", "cameras", "sim")
@pytest.mark.parametrize("encoder", ["fake", "openh264"])
def test_a_two_minute_run_is_recorded_and_its_part_summary_and_last_30_s_play(engine, e2e: Harness,
                                                                              encoder: str) -> None:
    """Record 2 minutes, save the last 30 s at 1:00, a part during the run (to "now") and after it, and a summary;
    each decodes frame by frame. The recorder child's CPU is read over the run, and the recording's size per minute."""
    eng = engine(signed_in="e2e-maker", env={"MONOROBOT_FAKE_CAMERAS": "1", **_encoder_env(encoder)})
    video = _ok(eng.get("/v0/video"))
    assert video["record_runs"] is True and video["codec"]["state"] == "ready", video
    assert video["codec"]["version"] == ("2.7.0" if encoder == "openh264" else "fake"), video
    capabilities = eng.health()["capabilities"]
    assert {"recordings", "clips", "video"} <= set(capabilities), capabilities
    follower = _filmed_follower(eng)
    stream = eng.events(["runs", "recordings", "clips"])

    run = eng.start_run(APP, follower)
    run_id = run["id"]
    _running(eng, run_id)
    started = _rec_event(stream, run_id, "started")["data"]["recording"]
    _check_recording_shape(started, run_id, follower)
    assert (started["state"], started["ended_at"], started["expires_at"], started["problem"], started["saved"]) == (
        "recording", None, None, None, 0), started
    began = time.monotonic()

    # The recorder child: serve's own, one per recorded run.
    (pid,) = _wait_for(lambda: _children_running(eng.proc.pid, "monorobot.video.recorder"),
                       what="the recorder child")
    time.sleep(CPU_WARMUP_S)
    cpu = _Cpu.begin(pid)

    # [Save last 30 s] at 1:00, beside the recording (it has its own buffer and encode child).
    time.sleep(max(0.0, began + LAST_AT_S - time.monotonic()))
    answer = eng.post(f"/v0/runs/{run_id}/clip", {"seconds": LAST_S, "camera": None})
    assert answer.status == 202, answer
    last_job = eng.wait_job(answer.body["job"]["id"], states=FINISHED, timeout=120.0)
    assert last_job["state"] == "done", last_job
    last = last_job["result"]["clip"]
    assert (last["kind"], last["speed"], last["run_id"]) == ("last", 1, run_id), last

    # A part to "now" during the run: to_ms past the end is clamped to what is on disk, and served by range.
    time.sleep(max(0.0, began + LIVE_PART_FROM_MS / 1000 + 15 - time.monotonic()))
    live = eng.request("GET", f"/v0/recordings/{run_id}/part/{LIVE_PART_FROM_MS}-9999999999.mp4",
                       headers={"Range": "bytes=0-99"})
    assert live.status == 206 and isinstance(live.body, bytes) and live.body[4:8] == b"ftyp", live.status
    assert live.headers["content-type"] == "video/mp4", live.headers
    live_size = int(live.headers["content-range"].rsplit("/", 1)[1])
    whole = eng.request("GET", f"/v0/recordings/{run_id}/part/{LIVE_PART_FROM_MS}-9999999999.mp4")
    assert whole.status == 200 and len(whole.body) == live_size, (whole.status, len(whole.body or b""))
    live_file = eng.user_home / "live-part.mp4"
    live_file.write_bytes(whole.body)
    live_mp4 = _read_mp4(live_file)
    assert live_mp4.duration_ms >= 10_000, live_mp4.duration_ms

    time.sleep(max(0.0, began + RECORD_S - time.monotonic()))
    cpu.end()
    _stop(eng, run_id)
    ended = _rec_event(stream, run_id, "ended", timeout=30.0)["data"]["recording"]
    _check_recording_shape(ended, run_id, follower)
    assert ended["state"] == "ended" and ended["problem"] is None, ended
    assert ended["expires_at"] == ended["ended_at"] + 86_400_000, ended
    kept_ms = ended["to_ms"] - ended["from_ms"]
    assert ended["from_ms"] == 0 and abs(ended["to_ms"] - RECORD_S * 1000) <= 3000, ended
    assert ended["dropped_ms"] <= 1000, ended
    assert _recording(eng, run_id) == ended

    # The events' order: `started` after the run's `running`, every `changed` between `started` and
    # `ended`, at most every 5 s while nothing but the time changed, and `ended` after the run's `stopped`.
    seqs = {e: [int(m["seq"]) for m in _of(stream, "recordings", run_id, e)] for e in ("started", "changed", "ended")}
    assert len(seqs["started"]) == 1 and len(seqs["ended"]) == 1, seqs
    assert _run_state_seq(stream, run_id, "running") < seqs["started"][0] < seqs["ended"][0], seqs
    assert all(seqs["started"][0] < s < seqs["ended"][0] for s in seqs["changed"]), seqs
    assert seqs["ended"][0] > _run_state_seq(stream, run_id, "stopped"), seqs
    progress = [m["ts"] for m in _of(stream, "recordings", run_id, "changed")
                if m["data"]["recording"]["state"] == "recording"]
    gaps = [b - a for a, b in zip(progress, progress[1:], strict=False)]
    assert progress and all(gap >= CHANGED_EVERY_MS - 50 for gap in gaps), gaps
    assert len(progress) >= RECORD_S * 1000 / CHANGED_EVERY_MS / 2, len(progress)

    # The folder: 0700 folders, 0600 files, one chunk each 10 s, one fragment a second, marked.
    recordings = eng.home / "recordings"
    folder = recordings / run_id
    folders, files = _modes(folder)
    assert folders == {0o700} and files == {0o600}, (folders, files)
    chunks = sorted(folder.glob("chunk-*.m4s"))
    assert abs(len(chunks) - RECORD_S / 10) <= 1, [c.name for c in chunks]
    fragments = (folder / "fragments.jsonl").read_text(encoding="utf-8").splitlines()
    assert abs(len(fragments) - RECORD_S) <= 3, len(fragments)
    for name in ("init.mp4", "recording.json", "stills.bin", "summary.bin"):
        assert (folder / name).is_file(), name
    mark = ".metadata_never_index" if sys.platform == "darwin" else "CACHEDIR.TAG"
    assert (recordings / mark).is_file(), sorted(p.name for p in recordings.iterdir())
    video_bytes = (folder / "init.mp4").stat().st_size + sum(c.stat().st_size for c in chunks)
    minutes = kept_ms / 60_000
    video_mb_min = video_bytes / 1e6 / minutes
    folder_mb_min = ended["size_bytes"] / 1e6 / minutes
    assert video_mb_min <= VIDEO_MB_PER_MIN, video_mb_min
    assert folder_mb_min <= FOLDER_MB_PER_MIN, folder_mb_min

    # The stills (the timeline's filmstrip): 160 px JPEGs, at or before each second.
    for second in (0, 60, int(RECORD_S) - 2):
        still = eng.request("GET", f"/v0/recordings/{run_id}/still/{second}.jpg")
        assert still.status == 200 and still.headers["content-type"] == "image/jpeg", (second, still.status)
        assert still.body.startswith(JPEG_MAGIC), second
        picture = cv2.imdecode(np.frombuffer(still.body, np.uint8), cv2.IMREAD_COLOR)
        assert picture is not None and picture.shape[1] == STILL_WIDTH, (second, None if picture is None
                                                                         else picture.shape)

    part = _saved_clip(eng, run_id, {"kind": "part", "from_ms": PART[0], "to_ms": PART[1]}, ["cut"])
    assert (part["kind"], part["speed"], part["run_id"], part["camera"]) == ("part", 1, run_id, "wrist"), part
    assert abs(part["duration_ms"] - (PART[1] - PART[0])) <= 1000, part
    summary = _saved_clip(eng, run_id, {"kind": "summary"}, ["pick", "encode"])
    speed = round(kept_ms / 1000 / 30, 2)
    assert (summary["kind"], summary["run_id"]) == ("summary", run_id), summary
    assert abs(summary["speed"] - speed) <= 0.02, (summary["speed"], speed)
    assert abs(summary["duration_ms"] - 30_000) <= 200, summary
    for clip in (last, part, summary):
        assert (clip["width"], clip["height"]) == (WIDTH, HEIGHT) and clip["posted"] is None, clip
    saved = _rec_event(stream, run_id, "changed", where=lambda m: m["data"]["recording"]["saved"] == 2)
    assert saved["data"]["recording"]["state"] == "ended"
    assert _recording(eng, run_id)["saved"] == 2      # parts and summaries only, never the last 30 s
    listed = {c["id"]: c for c in _ok(eng.get("/v0/clips"))["clips"]}
    assert {listed[c["id"]]["kind"] for c in (last, part, summary)} == {"last", "part", "summary"}, listed

    files_of = {name: _clip_file(eng, e2e, clip) for name, clip in
                (("last 30 s", last), ("part", part), ("summary", summary))}
    assert len(set(files_of.values())) == 3, files_of                 # each clip its own file
    assert all(path.name.startswith(f"{APP_TITLE} ") for path in files_of.values()), files_of
    assert files_of["summary"].name.endswith(" summary.mp4"), files_of
    assert not any(path.name.endswith(" summary.mp4") for name, path in files_of.items() if name != "summary")
    assert all(recordings not in path.parents for path in files_of.values())
    lines = [
        _check_plays(files_of["last 30 s"], encoder=encoder, seconds=LAST_S, label="last 30 s"),
        _check_plays(files_of["part"], encoder=encoder, seconds=(PART[1] - PART[0]) / 1000, label="part"),
        _check_plays(files_of["summary"], encoder=encoder, seconds=30, label=f"summary ({summary['speed']}x)"),
        _check_plays(live_file, encoder=encoder, seconds=live_mp4.duration_ms / 1000, label="live part"),
    ]
    note(f"recording ({encoder}): {kept_ms / 1000:.1f} s kept, dropped {ended['dropped_ms']} ms; video "
         f"{video_mb_min:.2f} MB a minute, folder {folder_mb_min:.2f} MB a minute (stills and summary pictures "
         f"included); recorder child {cpu.percent:.1f} % of a core over {cpu.window_s:.0f} s at {FPS} fps "
         f"({sys.platform})")
    note(f"recording ({encoder}) clips: " + "; ".join(lines))
    if encoder == "openh264" and sys.platform == "darwin":
        assert cpu.percent <= CPU_BUDGET, f"the recorder used {cpu.percent:.1f} % of a core, over {CPU_BUDGET} %"
    elif cpu.percent > CPU_BUDGET:
        note(f"WARNING: recorder child ({encoder}, {sys.platform}) {cpu.percent:.1f} % of a core, over "
             f"{CPU_BUDGET} % (asserted only for the real encoder on macOS; Linux has its own check)")


@pytest.mark.timeout(300)
@pytest.mark.requires("recordings", "clips", "runs", "cameras", "sim")
def test_the_cap_the_next_run_and_the_retention_delete_recordings_in_order(engine, e2e: Harness) -> None:
    """With ``MONOROBOT_RECORDING_CAP_S`` and ``MONOROBOT_RECORDING_KEEP_S``: the cap
    drops the oldest chunk with its stills; the next run on the robot deletes an unsaved recording, between its
    ``starting`` and its ``running``; a recording saved from survives that run and still goes at ``expires_at``;
    a deletion due while serve is down happens at its next start. Saved clips stay."""
    env = {"MONOROBOT_FAKE_CAMERAS": "1", "MONOROBOT_RECORDING_CAP_S": str(CAP_S),
           "MONOROBOT_RECORDING_KEEP_S": str(KEEP_S)}
    eng = engine(signed_in="e2e-maker", env=env)
    follower = _filmed_follower(eng)
    stream = eng.events(["runs", "recordings", "clips"])
    recordings = eng.home / "recordings"

    # Run 1, 32 s: the cap drops the first chunks (10 s each) while it runs.
    first = eng.start_run(APP, follower)["id"]
    _running(eng, first)
    _rec_event(stream, first, "started")
    dropped = _rec_event(stream, first, "changed", timeout=40.0,
                         where=lambda m: m["data"]["recording"]["from_ms"] >= 10_000)["data"]["recording"]
    assert dropped["state"] == "recording", dropped
    assert not (recordings / first / "chunk-000001.m4s").exists()
    time.sleep(max(0.0, 32.0 - (time.time() - dropped["started_at"] / 1000)))
    _stop(eng, first)
    one = _rec_event(stream, first, "ended", timeout=30.0)["data"]["recording"]
    assert one["from_ms"] >= 10_000 and one["to_ms"] - one["from_ms"] <= (CAP_S + 10) * 1000, one
    assert one["expires_at"] == one["ended_at"] + KEEP_S * 1000, one
    _refused(eng.get(f"/v0/recordings/{first}/still/2.jpg"), 404, "not_found")
    _refused(eng.get(f"/v0/recordings/{first}/part/0-5000.mp4"), 400, "bad_request")
    assert eng.get(f"/v0/recordings/{first}/still/{one['to_ms'] // 1000 - 1}.jpg").status == 200
    assert sorted(int(p.name[6:12]) for p in (recordings / first).glob("chunk-*.m4s"))[0] >= 2

    # Run 2 on the same robot: run 1's recording (nothing saved from it) goes between run 2's `starting` and its
    # `running`, before run 2's own recording starts.
    second = eng.start_run(APP, follower)["id"]
    _running(eng, second)
    removed = _rec_event(stream, first, "removed")
    _rec_event(stream, second, "started")
    order = [_run_state_seq(stream, second, "starting"), int(removed["seq"]), _run_state_seq(stream, second, "running"),
             int(_of(stream, "recordings", second, "started")[0]["seq"])]
    assert order == sorted(order), order
    assert not (recordings / first).exists()
    _refused(eng.get(f"/v0/recordings/{first}"), 404, "not_found")
    _refused(eng.post(f"/v0/recordings/{second}/clip", {"kind": "summary"}), 409, "too_short")
    time.sleep(4.0)
    part = _saved_clip(eng, second, {"kind": "part", "from_ms": 1000, "to_ms": 3000}, ["cut"])
    _rec_event(stream, second, "changed", where=lambda m: m["data"]["recording"]["saved"] == 1)
    _stop(eng, second)
    two = _rec_event(stream, second, "ended", timeout=30.0)["data"]["recording"]
    assert two["saved"] == 1 and two["expires_at"] == two["ended_at"] + KEEP_S * 1000, two

    # Run 3: run 2's recording, saved from, stays; it still goes at its `expires_at`.
    third = eng.start_run(APP, follower)["id"]
    _running(eng, third)
    _rec_event(stream, third, "started")
    assert _of(stream, "recordings", second, "removed") == []
    listed = [r["run_id"] for r in _ok(eng.get("/v0/recordings"))["recordings"]]
    assert listed == [third, second], listed                       # newest first
    time.sleep(3.0)                                                # whole seconds, so it ends rather than goes
    _stop(eng, third)
    three = _rec_event(stream, third, "ended", timeout=30.0)["data"]["recording"]
    gone = _rec_event(stream, second, "removed", timeout=KEEP_S + SWEEP_S + 15)
    assert two["expires_at"] - 50 <= gone["ts"] <= two["expires_at"] + (SWEEP_S + 3) * 1000, (gone["ts"], two)
    assert gone["seq"] > _run_state_seq(stream, third, "stopped")
    clips = {c["id"]: c for c in _ok(eng.get("/v0/clips"))["clips"]}
    assert part["id"] in clips and _clip_file(eng, e2e, part).is_file()     # saved clips are never deleted

    # Run 3's recording expires while serve is down: serve's next start deletes it before anything asks.
    eng.stop()
    time.sleep(max(0.0, three["expires_at"] / 1000 + 1.0 - time.time()))
    eng.start()
    assert _ok(eng.get("/v0/recordings")) == {"recordings": []}
    _wait_for(lambda: not (recordings / third).exists() and not any((recordings / ".trash").glob("*")),
              timeout=10.0, what="run 3's folder deleted at serve's start")
    assert part["id"] in {c["id"] for c in _ok(eng.get("/v0/clips"))["clips"]}
    note(f"retention (cap {CAP_S} s, keep {KEEP_S} s): kept {one['from_ms'] / 1000:.0f} to "
         f"{one['to_ms'] / 1000:.0f} s of a 32 s run; the saved-from recording went "
         f"{(gone['ts'] - two['expires_at']) / 1000:+.1f} s after its expires_at")


def _confirmed(eng: Engine, run_ids: set[str]) -> list[float]:
    """Each driver's latch time, as serve logs it ("<robot>'s driver confirmed the stop in <n> ms")."""
    out = []
    for line in eng.log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        found = _CONFIRMED_RE.search(line)
        if found and found.group(1) in run_ids:
            out.append(float(found.group(2)))
    return out


@pytest.mark.timeout(420)
@pytest.mark.requires("recordings", "runs", "stop", "envs", "cameras", "sim")
@pytest.mark.parametrize("recorder", ["fine", "hung"])
def test_stop_answers_in_time_while_the_run_is_recorded(engine, e2e: Harness, recorder: str) -> None:
    """The camera app on the simulated follower, run and stopped again and again while another app's environment
    builds, four previews of two synthetic cameras stream, and an events client reads every run stream and the
    recordings. Half the Stops land while the app starts, half while its run is recorded. ``POST /v0/stop``'s
    answer is timed: serve sends it once its latch is written to every driver. ``hung``: the recorder child never
    reads a picture (``recorder_hang``)."""
    if recorder == "hung" and e2e.bundled is not None:
        pytest.skip("a hung recorder swaps this checkout's code: not a bundled engine's")
    hooks = {"recorder": "tests.e2e.recorder_hang"} if recorder == "hung" else None
    eng = engine(signed_in="e2e-maker", env={"MONOROBOT_FAKE_CAMERAS": "2"}, hooks=hooks)
    follower = _filmed_follower(eng)
    job = eng.install("convex-robotics/wave-hello")
    assert job["state"] == "done", job
    eng.restart(env={"FAKE_UV_DELAY_S": "600"})
    shutil.rmtree(eng.home / "envs" / "wave-hello")
    calls = len(eng.fake_uv_calls())
    env_job = eng.start_job("POST", "/v0/apps/wave-hello/env")
    _wait_for(lambda: _pip_started(eng, calls), what="the other app's environment build")
    previews = [_Preview(eng, n % 2) for n in range(PREVIEWS)]
    stream = eng.events(["runs", "robots", "jobs", "recordings", "run/*/log", "run/*/telemetry", "run/*/health"])

    times: dict[str, list[float]] = {"starting": [], "recorded": []}
    run_ids: set[str] = set()
    recorded: list[str] = []
    try:
        for n in range(STOP_ROUNDS[recorder]):
            run = eng.start_run(APP, follower)
            run_ids.add(run["id"])
            if n % 2:
                now = eng.wait_run(run["id"], states={"starting", "running", *RUN_ENDED},
                                   where=lambda r: r["starting_step"] == "connecting" or r["state"] != "starting")
                assert now["state"] in ("starting", "running"), (now, eng.run_log(run["id"]))
                when = "starting" if now["state"] == "starting" else "recorded"
            else:
                _running(eng, run["id"])
                _rec_event(stream, run["id"], "started")
                time.sleep(1.0)                    # a second of pictures through the recorder
                if recorder == "hung":
                    assert _children_running(eng.proc.pid, "recorder_hang"), "the hung recorder child runs"
                recorded.append(run["id"])
                when = "recorded"
            assert eng.job(env_job["id"])["state"] == "running"
            began = time.perf_counter()
            answer = eng.post("/v0/stop", {"source": "esc"})
            ms = (time.perf_counter() - began) * 1000.0
            assert answer.status == 200 and answer.body["runs"] == [run["id"]], answer
            times[when].append(ms)
            ended = eng.wait_run(run["id"], timeout=30.0)
            assert (ended["state"], ended["stopped_by"]) == ("stopped", "esc"), (ended, eng.run_log(run["id"]))
        assert all(preview.parts > 0 for preview in previews), [p.parts for p in previews]
        assert eng.job(env_job["id"])["state"] == "running"
    finally:
        for preview in previews:
            preview.close()
        eng.post(f"/v0/jobs/{env_job['id']}/cancel", {})

    if recorder == "fine":
        # Each recorded run's recording went with the next run's start (none was saved from: removed, never ended).
        # One more run, with nothing after it, ends as a recording should.
        for run_id in recorded[:-1]:
            _rec_event(stream, run_id, "removed", timeout=30.0)
        run = eng.start_run(APP, follower)
        _running(eng, run["id"])
        _rec_event(stream, run["id"], "started")
        time.sleep(2.0)
        _stop(eng, run["id"])
        last = _rec_event(stream, run["id"], "ended", timeout=30.0)["data"]["recording"]
        assert last["problem"] is None and last["to_ms"] >= 1000, last
    else:
        # The hung child is killed (15 s after its run ended at the latest) and its recording, with no whole second,
        # goes; no recorder child is left.
        _rec_event(stream, recorded[-1], "removed", timeout=30.0)
        _wait_for(lambda: not _children_running(eng.proc.pid, "recorder_hang"), timeout=30.0,
                  what="every hung recorder child killed")
        assert "the recorder is killed" in eng.log_path.read_text(encoding="utf-8", errors="replace")
    assert eng.health()["capabilities"], "serve still answers"

    every = times["starting"] + times["recorded"]
    latched = _confirmed(eng, run_ids)
    parts = [f"{len(ms)} while {when}: {_spread(ms)}" for when, ms in times.items() if ms]
    note(f"Stop with recording on ({recorder} recorder), POST /v0/stop, {len(every)} Stops: {_spread(every)}; "
         + "; ".join(parts))
    if latched:
        note(f"Stop with recording on ({recorder} recorder), drivers' latch as serve logs it, {len(latched)} "
             f"confirmations: {_spread(latched)}")
    assert _percentile(every, 0.99) <= STOP_MS, sorted(every)


QUICK_ROUNDS = 30
QUICK_SWEEP_S = (-0.3, 0.25)              # the Stops land from 0.3 s before the report to 0.25 s after it
SERVE_OPENED = "SyntheticCamera"           # serve's own log: serve opened the synthetic camera itself
SLOW_RELEASE = "after a run asked for it"  # frames.py: a run's start waited for serve to close its camera


def _serve_log(eng: Engine, since: int) -> str:
    return eng.log_path.read_text(encoding="utf-8", errors="replace")[since:]


@pytest.mark.timeout(300)
@pytest.mark.requires("recordings", "runs", "stop", "cameras", "sim")
def test_a_run_stopped_as_it_starts_never_holds_the_camera_from_the_next_run(engine, e2e: Harness) -> None:
    """A run with a camera stopped while it starts, then the next run on the same robot at once. A first run gives
    the time its report takes; the Stops then sweep from 0.3 s before it to 0.25 s after, so some land as the app
    writes its report and its recorder is being started, and the app, its stdin closed, exits right after its
    report. Serve never opens the camera itself on the way (a recorder that subscribed to a hub whose run had ended
    would make it), so no run's start waits for serve to let go of it (``RELEASE_TIMEOUT_S``, 3 s), and every next
    run starts as promptly as the first. No preview is open, so a synthetic camera serve's own log says connected
    is one serve opened."""
    eng = engine(signed_in="e2e-maker", env={"MONOROBOT_FAKE_CAMERAS": "1"})
    follower = _filmed_follower(eng)
    stream = eng.events(["runs", "recordings"])
    since = len(eng.log_path.read_text(encoding="utf-8", errors="replace"))
    first = eng.start_run(APP, follower)
    began = time.monotonic()
    _running(eng, first["id"])
    report_s = time.monotonic() - began
    starts = [report_s]
    _rec_event(stream, first["id"], "started")
    _stop(eng, first["id"])
    reported = 0
    low, high = QUICK_SWEEP_S
    for n in range(QUICK_ROUNDS + 1):
        began = time.monotonic()
        run = eng.start_run(APP, follower)
        if n == QUICK_ROUNDS:                  # the last: an ordinary run, started as promptly as the first
            _running(eng, run["id"])
            starts.append(time.monotonic() - began)
            _rec_event(stream, run["id"], "started")
            _stop(eng, run["id"])
            break
        at = max(0.0, report_s + low + (high - low) * n / (QUICK_ROUNDS - 1))
        time.sleep(max(0.0, began + at - time.monotonic()))
        _ok(eng.post(f"/v0/runs/{run['id']}/stop", {"source": "esc"}))
        ended = eng.wait_run(run["id"], timeout=30.0)
        assert ended["state"] == "stopped", (ended, eng.run_log(run["id"]))
        if ended["running_at"] is not None:
            reported += 1
            starts.append((ended["running_at"] - ended["started_at"]) / 1000)
    log = _serve_log(eng, since)
    opened = [line for line in log.splitlines() if SERVE_OPENED in line]
    slow = [line for line in log.splitlines() if SLOW_RELEASE in line]
    note(f"quick re-runs: {QUICK_ROUNDS} runs stopped from {low:+.2f} to {high:+.2f} s around their report "
         f"({report_s:.2f} s in; {reported} had reported), each "
         f"followed at once by the next; start to running {min(starts):.2f} to {max(starts):.2f} s; serve opened "
         f"the camera {len(opened)} times, a start waited for it {len(slow)} times")
    assert opened == [], opened
    assert slow == [], slow
    assert max(starts) <= min(starts) + 2.0, starts


@pytest.mark.timeout(240)
@pytest.mark.requires("recordings", "runs", "stop", "cameras", "sim")
def test_a_stop_then_a_run_at_once_still_deletes_the_unsaved_recording(engine, e2e: Harness) -> None:
    """Run 1 recorded, stopped, and run 2 started on
    the same robot as soon as run 1 reads ``stopped``, before run 1's recorder has written its last second. Run 1's
    recording, nothing saved from it, still goes (a ``removed`` event) and is no longer listed; run 2's stays."""
    eng = engine(signed_in="e2e-maker", env={"MONOROBOT_FAKE_CAMERAS": "1"})
    follower = _filmed_follower(eng)
    stream = eng.events(["runs", "recordings"])
    first = eng.start_run(APP, follower)["id"]
    _running(eng, first)
    _rec_event(stream, first, "started")
    time.sleep(3.0)
    _stop(eng, first)
    second = eng.start_run(APP, follower)["id"]
    _running(eng, second)
    _rec_event(stream, second, "started")
    removed = _rec_event(stream, first, "removed", timeout=20.0)
    assert removed["seq"] > _run_state_seq(stream, second, "starting"), removed
    _refused(eng.get(f"/v0/recordings/{first}"), 404, "not_found")
    assert [r["run_id"] for r in _ok(eng.get("/v0/recordings"))["recordings"]] == [second]
    _wait_for(lambda: not (eng.home / "recordings" / first).exists(), what="run 1's folder deleted")
    _stop(eng, second)


NOISE_S = 60
NOISE_PICTURES = 20                        # different noise pictures, sent in turn
NOISE_VIDEO_MB_PER_MIN = 8.5               # "about 8 MB a minute at most" (noise holds at the keyframe floor)


@pytest.mark.timeout(240)
def test_the_recorder_child_keeps_its_cpu_and_size_budget_on_noise(e2e: Harness) -> None:
    """The recorder child as serve starts it (``python -P -m monorobot.video.recorder``, ``nice 10``), with the
    real OpenH264 library, fed 640x480 JPEGs of pure noise at 10 a second for 60 s. Its CPU time is at most 10 % of
    one core on macOS (reported on Linux) and the video stays at about 8 MB a minute. The synthetic camera of the
    tests above is an easy scene, so this is where the budget is checked."""

    env_vars = real_encoder_env()
    pin = codec.platform_pin()
    assert pin is not None
    root = e2e.root / "noise"
    folder = root / "home" / ".monorobot" / "recordings" / "r_000000000000"
    folder.mkdir(parents=True, mode=0o700)
    env = {"HOME": str(root / "home"), "MONOROBOT_HOME": str(root / "home" / ".monorobot"),
           "PATH": os.environ.get("PATH", "/usr/bin:/bin"), "MONOROBOT_SIM_ONLY": "1", **env_vars}
    rng = np.random.default_rng(7)
    pictures = []
    for _ in range(NOISE_PICTURES):
        ok, jpeg = cv2.imencode(".jpg", rng.integers(0, 256, (HEIGHT, WIDTH, 3), dtype=np.uint8),
                                [cv2.IMWRITE_JPEG_QUALITY, 70])
        assert ok
        pictures.append(jpeg.tobytes())
    child = subprocess.Popen([e2e.engine_python, "-P", "-m", "monorobot.video.recorder"], cwd=root, env=env,
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    events: list[dict[str, Any]] = []

    def read() -> None:
        assert child.stdout is not None
        for line in child.stdout:
            events.append(json.loads(line))

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    assert child.stdin is not None
    try:
        pipe.write_job(child.stdin, {"mode": "record", "folder": str(folder), "fps": FPS, "cap_ms": 1_800_000,
                                     "codec": {"fake": False, "library": env_vars["MONOROBOT_OPENH264"],
                                               "sha256": pin.library_sha256}})
        began = time.monotonic()
        cpu: _Cpu | None = None
        for i in range(NOISE_S * FPS):
            time.sleep(max(0.0, began + i / FPS - time.monotonic()))
            pipe.write_picture(child.stdin, i * 1000 // FPS, pictures[i % NOISE_PICTURES])
            child.stdin.flush()
            if cpu is None and i == 2 * FPS:          # past the codec's load and the first seconds
                cpu = _Cpu.begin(child.pid)
        assert cpu is not None
        cpu.end()
        pipe.write_end(child.stdin, NOISE_S * 1000)
        child.stdin.close()
        assert child.wait(30) == 0, child.stderr.read().decode("utf-8", "replace")[-2000:] if child.stderr else ""
    finally:
        if child.poll() is None:
            child.kill()
    reader.join(5)
    ready = next(e for e in events if e.get("event") == "ready")
    done = next(e for e in events if e.get("event") == "done")
    assert (ready["width"], ready["height"]) == (WIDTH, HEIGHT), ready
    assert str(ready["version"]).startswith(f"{codec.VERSION}."), ready      # the library's own, e.g. 2.7.0.2610
    assert done["nice"] >= 10 and done["received"] == NOISE_S * FPS and done["unreadable"] == 0, done
    assert abs(done["to_ms"] - NOISE_S * 1000) <= 1000, done
    chunks = sorted(folder.glob("chunk-*.m4s"))
    video_mb_min = ((folder / "init.mp4").stat().st_size + sum(c.stat().st_size for c in chunks)) / 1e6 / (
        (done["to_ms"] - done["from_ms"]) / 60_000)
    folder_mb_min = sum(p.stat().st_size for p in folder.rglob("*") if p.is_file()) / 1e6 / (
        (done["to_ms"] - done["from_ms"]) / 60_000)
    note(f"recorder child on noise (OpenH264 {codec.VERSION}, {sys.platform}): {cpu.percent:.1f} % of a core over "
         f"{cpu.window_s:.0f} s at {FPS} fps; {done['encoded']} pictures encoded, {done['skipped']} skipped by rate "
         f"control; video {video_mb_min:.2f} MB a minute, folder {folder_mb_min:.2f} MB a minute")
    assert video_mb_min <= NOISE_VIDEO_MB_PER_MIN, video_mb_min
    if sys.platform == "darwin":
        assert cpu.percent <= CPU_BUDGET, f"the recorder used {cpu.percent:.1f} % of a core, over {CPU_BUDGET} %"
    elif cpu.percent > CPU_BUDGET:
        note(f"WARNING: the recorder child on noise used {cpu.percent:.1f} % of a core on {sys.platform}, over "
             f"{CPU_BUDGET} %: Linux has its own check (the hub hands the recorder raw pictures)")

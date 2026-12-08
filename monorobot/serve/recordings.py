"""Run recordings: each run's camera, recorded on this computer only.

Nothing here is on a run's path or its Stop path: the run hooks return at once and the work runs on threads
of its own. No path is ever in an answer.
"""

from __future__ import annotations

import collections
import contextlib
import errno
import json
import logging
import os
import queue
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from monorobot import proc, switches
from monorobot.fileio import write_private_atomic
from monorobot.paths import ensure_private_dir, monorobot_home
from monorobot.serve.api import ApiError
from monorobot.serve.body import ID_PATTERN
from monorobot.serve.clips import ClipsUnavailable
from monorobot.serve.deps import ServeDeps
from monorobot.serve.events import EventBus
from monorobot.serve.frames import NoCamera, ring_spec
from monorobot.serve.topics import RECORDINGS
from monorobot.store.errors import DiskFullError
from monorobot.video import encode, mp4, pipe
from monorobot.video import recording as files
from monorobot.words import this_computer

if TYPE_CHECKING:
    from monorobot.serve.clips import ClipService
    from monorobot.serve.frames import FrameHubs
    from monorobot.serve.jobs import Job, JobContext, JobManager
    from monorobot.serve.run_plan import CameraUse, RecordCamera, RunPlan
    from monorobot.serve.runs import RunManager
    from monorobot.serve.video import VideoService
    from monorobot.video.codec import Choice

log = logging.getLogger("monorobot.serve")

TOPIC = RECORDINGS
SCHEMA = "monorobot-recording/1"
FPS = 10
QUEUE_PICTURES = 30
START_FREE = 1024**3
STOP_FREE = 500 * 1024**2
TOTAL_MOST = 2 * 1024**3
PART_MOST = 50 * 1024**2
PARTS_KEPT = 3
PARTS_CUTTING = 2
PART_MIN_MS = 1000
SUMMARY_MIN_MS = 60_000
SUMMARY_FRAMES = 300
CHANGED_EVERY_S = 5.0
END_KILL_S = 15.0
STALL_S = 15.0
SWEEP_EVERY_S = 600.0
SWEEP_TEST_EVERY_S = 5.0
# Longer than the recorder child's own grace (``video.recorder.END_GRACE_S``, 10 s).
PENDING_RETRY_S = 12.0
CLOSE_WAIT_S = 1.0
SUBSCRIBE_WAIT_S = 1.0
PUMP_WAIT_S = 0.5
FEED_WAIT_S = 0.2
TRASH_DIR = ".trash"
CACHEDIR_TAG = ("Signature: 8a477f597d28d172789f06886806bc55\n"
                "# This file is a cache directory tag created by Robot App Store.\n"
                "# Run recordings: deleted after 24 hours, never backed up.\n")
NEVER_INDEX = ".metadata_never_index"
_ID_RE = re.compile(ID_PATTERN)
RECORDING_FIELDS = (
    "run_id", "app", "key", "version", "robot_id", "robot_type", "camera", "state", "started_at", "ended_at",
    "from_ms", "to_ms", "dropped_ms", "width", "height", "size_bytes", "saved", "expires_at", "problem",
)
PROBLEMS = (None, "disk_full", "encoder_failed", "no_pictures")


def recordings_dir() -> Path:
    return monorobot_home() / "recordings"


def exclude_from_backups(folder: Path) -> None:
    """A sticky Time Machine exclusion (``tmutil addexclusion`` needs no root). macOS only, best effort."""
    if sys.platform != "darwin":
        return
    try:
        done = proc.run(["/usr/bin/tmutil", "addexclusion", str(folder)], env=proc.child_env(), timeout=20)
    except (OSError, subprocess.SubprocessError) as exc:
        log.warning("the recordings folder can't be kept out of Time Machine: %s", exc)
        return
    if done.returncode != 0:
        log.warning("tmutil addexclusion %s answered %d: %s", folder, done.returncode, done.stderr.strip()[:200])


def mark_folder(folder: Path, platform: str | None = None) -> None:
    """``.metadata_never_index`` keeps Spotlight out on macOS. On Linux, backup tools that honour the cache
    directory standard skip a folder with a ``CACHEDIR.TAG``."""
    system = platform or sys.platform
    name, text = (NEVER_INDEX, "") if system == "darwin" else ("CACHEDIR.TAG", CACHEDIR_TAG)
    path = Path(folder) / name
    if path.exists() or path.is_symlink():
        return
    with contextlib.suppress(FileExistsError):
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            out.write(text)


def recording_gone(run_id: str) -> ApiError:
    return ApiError(404, "not_found", f"This run's recording isn't on {this_computer()} anymore.",
                    f"no recording of run {run_id}")


def _bad(detail: str) -> ApiError:
    return ApiError(400, "bad_request", "Bad request.", detail)


def _too_short(kept_ms: int) -> ApiError:
    return ApiError(409, "too_short", "This run is too short for a summary. Save it as a part.",
                    f"{kept_ms} ms kept; a summary needs {SUMMARY_MIN_MS}")


def _even(value: int) -> int:
    return max(0, int(value) - int(value) % 2)


@dataclass
class Rec:
    run_id: str
    app: str
    key: str | None
    version: str
    robot_id: str
    robot_type: str
    camera: str
    camera_index: int = 0
    state: str = "recording"
    started_at: int | None = None
    ended_at: int | None = None
    from_ms: int = 0
    to_ms: int = 0
    dropped_ms: int = 0
    width: int = 0
    height: int = 0
    size_bytes: int = 0
    saved: int = 0
    problem: str | None = None
    detail: str | None = None
    has_folder: bool = True
    removed: bool = False
    pending: bool = False
    jobs: set[str] = field(default_factory=set)
    recorder: RunRecorder | None = None
    write_lock: threading.Lock = field(default_factory=threading.Lock)
    stills: files.LogReader | None = None
    summary: files.LogReader | None = None
    last_changed: float = 0.0

    @property
    def folder(self) -> Path:
        return recordings_dir() / self.run_id

    def public(self, keep_ms: int) -> dict[str, Any]:
        expires = None if self.state != "ended" or self.ended_at is None else self.ended_at + keep_ms
        values = {**{name: getattr(self, name) for name in RECORDING_FIELDS if name != "expires_at"},
                  "expires_at": expires}
        return {name: values[name] for name in RECORDING_FIELDS}

    def stored(self, keep_ms: int) -> dict[str, Any]:
        return {"schema": SCHEMA, **self.public(keep_ms), "camera_index": self.camera_index,
                "problem_detail": self.detail}

    @classmethod
    def load(cls, data: Any, run_id: str) -> Rec | None:
        if not isinstance(data, dict) or data.get("schema") != SCHEMA or data.get("run_id") != run_id:
            return None
        try:
            rec = cls(run_id=run_id, app=str(data["app"]), key=data.get("key") if isinstance(data.get("key"), str)
                      else None, version=str(data["version"]), robot_id=str(data["robot_id"]),
                      robot_type=str(data["robot_type"]), camera=str(data["camera"]),
                      camera_index=int(data.get("camera_index") or 0), state=str(data["state"]),
                      started_at=_int(data.get("started_at")), ended_at=_int(data.get("ended_at")),
                      dropped_ms=_int(data.get("dropped_ms")) or 0, width=_int(data.get("width")) or 0,
                      height=_int(data.get("height")) or 0, saved=_int(data.get("saved")) or 0,
                      problem=data.get("problem") if data.get("problem") in PROBLEMS else None,
                      detail=data.get("problem_detail") if isinstance(data.get("problem_detail"), str) else None)
        except (KeyError, TypeError, ValueError):
            return None
        if rec.state not in ("recording", "ended") or rec.started_at is None:
            return None
        return rec


def _int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


class RunRecorder:
    def __init__(self, service: RecordingService, rec: Rec, codec: Choice, use: CameraUse | RecordCamera) -> None:
        self.service = service
        self.rec = rec
        self.codec = codec
        self.use = use
        # ``use.device`` None: the app doesn't open the camera, so serve's hub does and its own pictures are kept too.
        self.serve_opens = getattr(use, "device", "") is None
        self.sources = ("ring", "camera") if self.serve_opens else ("ring",)
        self.no_pictures: str | None = None
        self.queue: queue.Queue[tuple[int, bytes]] = queue.Queue(maxsize=QUEUE_PICTURES)
        self.ending = threading.Event()
        self.done = threading.Event()
        self.started = False
        self.published = False
        self.child: subprocess.Popen | None = None
        self.sub: Any = None
        self.end_at: int | None = None
        self.killed_why: str | None = None
        self.delete_when_child_ends = False
        self.last_rel = -1
        self.last_progress = time.monotonic()
        self._lock = threading.Lock()
        self._timer: threading.Timer | None = None
        self.thread: threading.Thread | None = None

    def start(self, sub: Any) -> None:
        with self._lock:
            ending = self.ending.is_set()
            if not ending:
                self.sub = sub
                self.thread = threading.Thread(target=self._run, daemon=True,
                                               name=f"serve-record-{self.rec.run_id}")
        if ending:
            sub.close()
            self.done.set()
            return
        assert self.thread is not None
        self.thread.start()

    def finish(self) -> None:
        """Never blocks. A child that hasn't ended ``END_KILL_S`` later is killed."""
        with self._lock:
            if self.end_at is None:
                self.end_at = self.service.clock_ms()
            first = not self.ending.is_set()
            self.ending.set()
            sub = self.sub
            if self.thread is None:
                self.done.set()
        if sub is not None:
            sub.close()
        if first and self._timer is None and not self.done.is_set():
            self._timer = threading.Timer(END_KILL_S, self._kill, ("it didn't end in time",))
            self._timer.daemon = True
            self._timer.start()

    def abort(self) -> None:
        self.finish()
        self._kill(None)

    def wait(self, timeout: float) -> bool:
        return self.done.wait(timeout)

    def _kill(self, why: str | None) -> None:
        child = self.child
        if child is None or child.poll() is not None:
            return
        if why is not None and self.killed_why is None:
            self.killed_why = why
            log.warning("run %s: the recorder is killed: %s", self.rec.run_id, why)
        if not proc.kill_group(child.pid, signal.SIGKILL):
            with contextlib.suppress(OSError):
                child.kill()

    def _run(self) -> None:
        if self.ending.is_set():
            self.sub.close()
            self.service._discard(self)
            return
        try:
            self._spawn()
        except Exception as exc:  # noqa: BLE001 - never the run's business
            log.warning("run %s: the recorder child can't start: %s", self.rec.run_id, exc)
            self.sub.close()
            self.service._trash(self.rec.folder)
            self.service._no_video(self, "encoder_failed", f"the recorder child can't start: {exc}")
            return
        self._pump(self.sub)

    def _spawn(self) -> None:
        folder = self.rec.folder
        self.service._prepare_dir()
        folder.mkdir(mode=0o700)
        ensure_private_dir(folder / files.PARTS_DIR)
        argv = self.service._deps.recorder_argv()
        self.child = proc.spawn_group(argv, env=proc.child_env(), cwd=ensure_private_dir(monorobot_home()),
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.last_progress = time.monotonic()
        job = {"mode": "record", "folder": os.fspath(folder), "codec": self.codec.job(), "fps": FPS,
               "cap_ms": switches.recording_cap_s() * 1000}
        for target, name in ((self._feed, "feed"), (self._read, "events"), (self._drain, "err")):
            threading.Thread(target=target, args=(job,) if name == "feed" else (), daemon=True,
                             name=f"serve-record-{self.rec.run_id}-{name}").start()

    def _pump(self, sub: Any) -> None:
        """Never blocks the hub: a full queue drops the newest picture."""
        try:
            while not self.ending.is_set():
                frame = sub.next(PUMP_WAIT_S)
                if self.ending.is_set():
                    break
                if frame is None:
                    if sub.ended:
                        break
                    continue
                if frame.source in self.sources:
                    self._offer(frame)
        except Exception:  # noqa: BLE001 - a bug here ends this recording, never the run
            log.exception("run %s: the recorder's pictures failed", self.rec.run_id)
        finally:
            if self.serve_opens and not self.published and not self.ending.is_set() and sub.ended:
                self.no_pictures = f"the camera gave no pictures: {getattr(sub, 'reason', '') or 'it ended'}"
            sub.close()
            self.finish()

    def _offer(self, frame: Any) -> None:
        if not self.published:
            if not self.service._first_picture(self, frame):
                self.finish()
                return
        rel = frame.ts_ms - (self.rec.started_at or frame.ts_ms)
        # A clock that went back: times only grow.
        if rel <= self.last_rel:
            rel = self.last_rel + 1
        gap = min(1000, max(1, rel - self.last_rel)) if self.last_rel >= 0 else 100
        self.last_rel = rel
        try:
            self.queue.put_nowait((rel, frame.jpeg))
        except queue.Full:
            self.service._dropped(self, gap)
            if time.monotonic() - self.last_progress > STALL_S:
                self._kill(f"it took no picture for {STALL_S:.0f} s")

    def _feed(self, job: dict[str, Any]) -> None:
        child = self.child
        assert child is not None and child.stdin is not None
        stdin = child.stdin
        try:
            pipe.write_job(stdin, job)
            stdin.flush()
            while True:
                try:
                    rel, jpeg = self.queue.get(timeout=FEED_WAIT_S)
                except queue.Empty:
                    if self.ending.is_set():
                        break
                    continue
                pipe.write_picture(stdin, rel, jpeg)
                stdin.flush()
            pipe.write_end(stdin, max(0, self.last_rel))
            stdin.flush()
        except (OSError, ValueError):
            pass
        finally:
            with contextlib.suppress(OSError, ValueError):
                stdin.close()

    def _read(self) -> None:
        child = self.child
        assert child is not None and child.stdout is not None
        try:
            for raw in encode.lines(child.stdout):        # type: ignore[arg-type] - each line capped at 64 KiB
                try:
                    message = json.loads(raw)
                except ValueError:
                    continue
                if isinstance(message, dict):
                    self.last_progress = time.monotonic()
                    self.service._child_event(self, message)
        except (OSError, ValueError):
            pass
        finally:
            code = child.wait()
            if self._timer is not None:
                self._timer.cancel()
            with contextlib.suppress(OSError):
                child.stdout.close()                     # type: ignore[union-attr]
            self.ending.set()
            try:
                self.service._child_ended(self, code)
            finally:
                self.done.set()

    def _drain(self) -> None:
        child = self.child
        assert child is not None and child.stderr is not None
        out = encode.StderrLog(collections.deque(maxlen=encode.STDERR_LINES))
        try:
            for raw in encode.lines(child.stderr):        # type: ignore[arg-type]
                out.line(raw)
        except (OSError, ValueError):
            pass
        finally:
            out.end()
            with contextlib.suppress(OSError):
                child.stderr.close()                     # type: ignore[union-attr]


class PartCache:
    """The last ``PARTS_KEPT`` parts cut, across every recording, by URL: ``(run_id, from_ms, to_ms)``.

    A part that falls out of the cache while an answer reads it is deleted only once nobody does.
    """
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._parts: collections.OrderedDict[tuple[str, int, int], Path] = collections.OrderedDict()
        self._cutting: dict[tuple[str, int, int], threading.Lock] = {}
        self._readers: dict[Path, int] = {}
        self._out: set[Path] = set()
        self.cuts = threading.BoundedSemaphore(PARTS_CUTTING)

    def lock_for(self, key: tuple[str, int, int]) -> threading.Lock:
        with self._lock:
            return self._cutting.setdefault(key, threading.Lock())

    def drop_lock(self, key: tuple[str, int, int]) -> None:
        with self._lock:
            if key not in self._parts:
                self._cutting.pop(key, None)

    def take(self, key: tuple[str, int, int]) -> Path | None:
        with self._lock:
            path = self._parts.get(key)
            if path is None:
                return None
            if not path.is_file():
                del self._parts[key]
                return None
            self._parts.move_to_end(key)
            self._readers[path] = self._readers.get(path, 0) + 1
            return path

    def give_back(self, path: Path) -> None:
        with self._lock:
            left = self._readers.get(path, 0) - 1
            if left > 0:
                self._readers[path] = left
                return
            self._readers.pop(path, None)
            if path in self._out:
                self._out.discard(path)
                _unlink(path)

    def put(self, key: tuple[str, int, int], path: Path) -> None:
        """The caller holds ``path`` afterwards and must ``give_back`` it."""
        with self._lock:
            self._parts[key] = path
            self._parts.move_to_end(key)
            self._readers[path] = self._readers.get(path, 0) + 1
            while len(self._parts) > PARTS_KEPT:
                old_key, old = self._parts.popitem(last=False)
                self._cutting.pop(old_key, None)
                if self._readers.get(old):
                    self._out.add(old)
                else:
                    _unlink(old)

    def forget(self, run_id: str) -> None:
        with self._lock:
            for key in [k for k in self._parts if k[0] == run_id]:
                del self._parts[key]
                self._cutting.pop(key, None)
            for key in [k for k in self._cutting if k[0] == run_id]:
                self._cutting.pop(key, None)

    def __len__(self) -> int:
        with self._lock:
            return len(self._parts)


class RecordingService:
    def __init__(self, bus: EventBus, jobs: JobManager, frames: FrameHubs, runs: RunManager, *,
                 video: VideoService, clips: ClipService, deps: ServeDeps | None = None,
                 total_most: int = TOTAL_MOST) -> None:
        self._bus = bus
        self._jobs = jobs
        self._frames = frames
        self._runs = runs
        self._video = video
        self._clips = clips
        self._deps = deps or ServeDeps()
        self.clock_ms: Callable[[], int] = self._deps.clock_ms
        self.total_most = total_most
        self._lock = threading.RLock()
        self._recs: dict[str, Rec] = {}
        self._live: dict[str, RunRecorder] = {}
        self._parts = PartCache()
        self._wake = threading.Event()
        self._closed = threading.Event()
        self._sweeper: threading.Thread | None = None
        self._marked = False

    def follow(self) -> None:
        """Call it before the camera hubs hook into the runs: a run's end closes the recording's subscription first."""
        self._runs.before_spawn(self._spawning)
        self._runs.on_report(self._reported)
        self._runs.on_end(self._ended)
        self._video.on_change(self._switched)

    @property
    def keep_ms(self) -> int:
        return switches.recording_keep_s() * 1000

    def start(self) -> None:
        if recordings_dir().is_dir():
            try:
                self._prepare_dir()
                self._load()
            except OSError as exc:
                log.warning("the recordings folder %s can't be read: %s", recordings_dir(), exc)
        self._sweep()
        self._sweeper = threading.Thread(target=self._sweep_loop, daemon=True, name="serve-recordings-sweep")
        self._sweeper.start()

    def close(self) -> None:
        self._closed.set()
        self._wake.set()
        with self._lock:
            live = list(self._live.values())
        for recorder in live:
            recorder.finish()
        deadline = time.monotonic() + CLOSE_WAIT_S
        for recorder in live:
            recorder.wait(max(0.0, deadline - time.monotonic()))

    def _prepare_dir(self) -> Path:
        folder = ensure_private_dir(recordings_dir())
        if not self._marked:
            self._marked = True
            try:
                mark_folder(folder)
            except OSError as exc:
                log.warning("the recordings folder can't be marked for search and backups: %s", exc)
            if sys.platform == "darwin":
                threading.Thread(target=self._exclude, args=(folder,), daemon=True,
                                 name="serve-recordings-tm").start()
        return folder

    def _exclude(self, folder: Path) -> None:
        try:
            self._deps.backup_exclude(folder)
        except Exception:  # noqa: BLE001 - best effort
            log.exception("the recordings folder can't be kept out of backups")

    def _load(self) -> None:
        folder = recordings_dir()
        for item in sorted(os.scandir(folder), key=lambda i: i.name):
            if item.name == TRASH_DIR:
                continue
            if not item.is_dir(follow_symlinks=False):
                continue
            if not _ID_RE.fullmatch(item.name):
                continue
            try:
                self._load_one(Path(item.path), item.name)
            except OSError as exc:
                log.warning("recordings: %s can't be read again: %s", item.path, exc)

    def _load_one(self, path: Path, run_id: str) -> None:
        try:
            data = json.loads((path / files.RECORDING_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = None
        rec = Rec.load(data, run_id)
        if rec is None:
            log.info("recordings: %s is no recording (no readable recording.json), so it goes", path)
            self._trash(path)
            return
        for part in (path / files.PARTS_DIR).glob("*"):
            _unlink(part)
        held = files.lock(path)
        if held is None:
            # The lock is taken: a child of the last serve still writes its last second.
            rec.pending = True
            found = files.span(path)
        else:
            try:
                found = files.recover(path)
            finally:
                os.close(held)
        if found is None or found.length_ms < PART_MIN_MS:
            if not rec.pending:
                log.info("recordings: %s holds no whole second, so it goes", path)
                self._trash(path)
                return
        self._settle_loaded(rec, found, files.folder_size(path))
        self._recs[rec.run_id] = rec
        self._save(rec)

    def _settle_loaded(self, rec: Rec, found: files.Span | None, size: int) -> None:
        if found is not None:
            rec.from_ms, rec.to_ms = found.from_ms, found.to_ms
        if rec.state == "recording" or rec.ended_at is None:
            rec.state = "ended"
            rec.ended_at = (rec.started_at or 0) + rec.to_ms
            log.info("recordings: %s ended with serve, at %d ms", rec.run_id, rec.to_ms)
        rec.size_bytes = size

    def _spawning(self, run: Any) -> None:
        plan = run.plan
        robot_id = plan.robot.robot_id
        with self._lock:
            unsaved = [rec for rec in self._recs.values()
                       if rec.robot_id == robot_id and rec.state == "ended" and rec.saved == 0 and not rec.jobs
                       and rec.run_id not in self._live]
            for live in self._live.values():
                if (live.rec.robot_id == robot_id and live.rec.run_id != run.id and live.ending.is_set()
                        and live.rec.saved == 0 and not live.rec.jobs):
                    live.delete_when_child_ends = True
        for rec in unsaved:
            self._remove(rec, "the robot's next run started")
        use = _record_use(plan)
        if use is None or self._closed.is_set():
            return
        if not self._video.record_runs():
            return
        try:
            codec = self._video.encoder_choice()
        except ClipsUnavailable:
            return
        rec = Rec(run_id=run.id, app=plan.app, key=plan.key, version=plan.version, robot_id=robot_id,
                  robot_type=plan.robot.type, camera=use.camera, camera_index=use.index)
        recorder = RunRecorder(self, rec, codec, use)
        rec.recorder = recorder
        free = self._free()
        with self._lock:
            if run.id in self._live or run.id in self._recs:
                return
            self._live[run.id] = recorder
        if free is not None and free < START_FREE:
            log.warning("run %s isn't recorded: %d bytes free, and a recording needs %d", run.id, free, START_FREE)
            self._no_video(recorder, "disk_full", f"{free} bytes free when the run started")

    def _reported(self, run: Any, report: Any) -> None:
        """Runs on the run's thread: it never waits for a camera."""
        with self._lock:
            recorder = self._live.get(run.id)
            if recorder is None or recorder.started or recorder.ending.is_set():
                return
            recorder.started = True
        if recorder.serve_opens:
            try:
                sub = self._frames.subscribe(recorder.use.index, wait_s=0.0)
            except NoCamera as exc:
                log.info("run %s: camera %s gives no pictures to record: %s", run.id, recorder.use.camera, exc)
                self._no_video(recorder, "no_pictures", f"the camera's hub gives no pictures: {exc}")
                return
            recorder.start(sub)
            return
        devices = report.get("devices") if isinstance(report, Mapping) else None
        entry = devices.get(recorder.use.device) if isinstance(devices, Mapping) else None
        if ring_spec(entry.get("shm") if isinstance(entry, Mapping) else None) is None:
            log.info("run %s isn't recorded: its camera %s has no frame ring", run.id, recorder.use.device)
            self._no_video(recorder, "no_pictures", "the app's camera has no frame ring")
            return
        # Subscribed here, while the run holds the camera's hub: it opens nothing. Made later on the recorder's
        # thread, it could find the hub idle after the run ended and open the camera itself.
        try:
            sub = self._frames.subscribe(recorder.use.index, wait_s=SUBSCRIBE_WAIT_S)
        except NoCamera as exc:
            log.info("run %s: camera %s gives no pictures to record: %s", run.id, recorder.use.camera, exc)
            self._no_video(recorder, "no_pictures", f"the camera's hub gives no pictures: {exc}")
            return
        recorder.start(sub)

    def _ended(self, run: Any) -> None:
        """Runs on the run's thread: the recorder is asked to end and never waited for."""
        with self._lock:
            recorder = self._live.get(run.id)
            rec = self._recs.get(run.id)
        if recorder is not None:
            recorder.finish()
            if recorder.thread is None:
                self._discard(recorder)
        if rec is not None and not rec.has_folder:
            self._remove(rec, "its run ended and it holds no video")

    def _switched(self, video: dict[str, Any]) -> None:
        """A listener never blocks, so the work goes to a thread."""
        off = video.get("record_runs") is False or (video.get("codec") or {}).get("state") == "off"
        if off:
            threading.Thread(target=self._end_all, daemon=True, name="serve-recordings-off").start()

    def _end_all(self) -> None:
        with self._lock:
            live = list(self._live.values())
        for recorder in live:
            recorder.finish()

    def _first_picture(self, recorder: RunRecorder, frame: Any) -> bool:
        rec = recorder.rec
        # Files are read before the lock is taken, never under it.
        size = files.folder_size(rec.folder)
        with self._lock:
            if recorder.ending.is_set() or rec.removed or self._live.get(rec.run_id) is not recorder:
                return False
            rec.started_at = frame.ts_ms
            rec.width, rec.height = _even(frame.width), _even(frame.height)
            rec.state = "recording"
            rec.size_bytes = size
            recorder.published = True
            self._recs[rec.run_id] = rec
            rec.last_changed = time.monotonic()
            self._publish("started", rec)
        log.info("run %s: recording camera %s", rec.run_id, rec.camera)
        self._save(rec)
        return True

    def _dropped(self, recorder: RunRecorder, ms: int) -> None:
        with self._lock:
            recorder.rec.dropped_ms += ms
        self._tick(recorder.rec)

    def _child_event(self, recorder: RunRecorder, message: dict[str, Any]) -> None:
        rec = recorder.rec
        event = message.get("event")
        if event == "ready":
            width, height = _int(message.get("width")), _int(message.get("height"))
            with self._lock:
                if width and height:
                    rec.width, rec.height = width, height
        elif event == "fragment":
            from_ms, to_ms = _int(message.get("from_ms")), _int(message.get("to_ms"))
            if from_ms is None or to_ms is None:
                return
            with self._lock:
                moved = from_ms != rec.from_ms
                rec.from_ms, rec.to_ms = from_ms, to_ms
            self._tick(rec, force=moved)
            free = self._free()
            if free is not None and free < STOP_FREE and not recorder.ending.is_set():
                log.warning("run %s: recording stops, %d bytes free", rec.run_id, free)
                self._problem(rec, "disk_full", f"{free} bytes free")
                recorder.finish()
        elif event == "error":
            code = str(message.get("code") or "")
            detail = str(message.get("detail") or "")[:500]
            log.warning("run %s: the recorder failed (%s): %s", rec.run_id, code, detail)
            if code == "load":
                reason = message.get("reason")
                public = reason if reason in encode.LOAD_REASONS else "the codec library doesn't load"
                # No path in what serve keeps.
                self._problem(rec, "encoder_failed", f"load: {public}")
                self._video.encode_failed(public)
            else:
                self._problem(rec, "disk_full" if code == "disk_full" else "encoder_failed", code or "the recorder")

    def _problem(self, rec: Rec, problem: str, detail: str) -> None:
        with self._lock:
            if rec.problem is not None:
                return
            rec.problem, rec.detail = problem, detail
            if rec.run_id in self._recs and not rec.removed:
                self._publish("changed", rec)
        self._save(rec)

    def _tick(self, rec: Rec, *, force: bool = False) -> None:
        now = time.monotonic()
        with self._lock:
            if rec.removed or rec.run_id not in self._recs:
                return
            if not force and now - rec.last_changed < CHANGED_EVERY_S:
                return
            rec.last_changed = now
        size = files.folder_size(rec.folder)
        with self._lock:
            if rec.removed or rec.run_id not in self._recs:
                return
            rec.size_bytes = size
            self._publish("changed", rec)
            over = self._total_locked() > self.total_most
        self._save(rec)
        if over:
            self._wake.set()

    def _child_ended(self, recorder: RunRecorder, code: int) -> None:
        rec = recorder.rec
        if rec.removed:
            self._forget(recorder)
            return
        found: files.Span | None = None
        try:
            found = files.recover(rec.folder)
        except OSError as exc:
            log.warning("run %s: the recording's tail can't be cut: %s", rec.run_id, exc)
        size = files.folder_size(rec.folder)
        with self._lock:
            if self._live.get(rec.run_id) is recorder:
                del self._live[rec.run_id]
            if rec.removed:
                return
            if not recorder.published:
                gone = True
            else:
                if found is not None:
                    rec.from_ms, rec.to_ms = found.from_ms, found.to_ms
                failed = recorder.killed_why is not None or code != 0
                if failed and rec.problem is None:
                    rec.problem = "encoder_failed"
                    rec.detail = recorder.killed_why or f"the recorder child ended with {code}"
                rec.state = "ended"
                rec.ended_at = recorder.end_at or self.clock_ms()
                rec.size_bytes = size
                gone = found is None or found.length_ms < PART_MIN_MS
            doomed = recorder.delete_when_child_ends and rec.saved == 0 and not rec.jobs
            rec.recorder = None
        if gone or doomed:
            if recorder.published:
                self._remove(rec, "the robot's next run started" if doomed else "it holds no whole second")
            else:
                self._trash(rec.folder)
                if recorder.no_pictures is not None and self._run_active(rec.run_id):
                    self._no_video(recorder, "no_pictures", recorder.no_pictures)
            return
        log.info("run %s: recording ended at %d ms (%s)", rec.run_id, rec.to_ms, rec.problem or "fine")
        with self._lock:
            if not rec.removed:
                self._publish("ended", rec)
        self._save(rec)

    def _no_video(self, recorder: RunRecorder, problem: str, detail: str) -> None:
        rec = recorder.rec
        now = self.clock_ms()
        with self._lock:
            if self._live.get(rec.run_id) is recorder:
                del self._live[rec.run_id]
            rec.has_folder = False
            rec.recorder = None
            rec.state = "ended"
            rec.started_at = rec.ended_at = now
            rec.problem, rec.detail = problem, detail
            self._recs[rec.run_id] = rec
            self._publish("started", rec)
        recorder.ending.set()
        recorder.done.set()
        run_on = self._run_active(rec.run_id)
        if not run_on:
            self._remove(rec, "its run already ended")

    def _discard(self, recorder: RunRecorder) -> None:
        with self._lock:
            if self._live.get(recorder.rec.run_id) is recorder:
                del self._live[recorder.rec.run_id]
        recorder.ending.set()
        recorder.done.set()

    def _forget(self, recorder: RunRecorder) -> None:
        with self._lock:
            if self._live.get(recorder.rec.run_id) is recorder:
                del self._live[recorder.rec.run_id]

    def cameras_open(self) -> dict[int, str]:
        """``{camera index: run id}`` of the cameras serve's hub has open for a recording right now."""
        with self._lock:
            live = list(self._live.items())
        return {recorder.use.index: run_id for run_id, recorder in live
                if recorder.serve_opens and recorder.sub is not None and not recorder.ending.is_set()}

    def _run_active(self, run_id: str) -> bool:
        try:
            return bool(self._runs.run(run_id).active)
        except ApiError:
            return False

    def list(self) -> list[dict[str, Any]]:
        keep = self.keep_ms
        with self._lock:
            recs = sorted(self._recs.values(), key=lambda r: (r.started_at or 0, r.run_id), reverse=True)
            return [rec.public(keep) for rec in recs]

    def get(self, run_id: str) -> dict[str, Any]:
        with self._lock:
            return self._rec(run_id).public(self.keep_ms)

    def _rec(self, run_id: str) -> Rec:
        rec = self._recs.get(run_id)
        if rec is None or rec.removed:
            raise recording_gone(run_id)
        return rec

    def total_bytes(self) -> int:
        with self._lock:
            return self._total_locked()

    def _total_locked(self) -> int:
        return sum(rec.size_bytes for rec in self._recs.values() if rec.has_folder)

    def still(self, run_id: str, second: int) -> bytes:
        with self._lock:
            rec = self._rec(run_id)
            if not rec.has_folder:
                raise ApiError(404, "not_found", "Not found.", f"recording {run_id} holds no video")
            if rec.stills is None:
                rec.stills = files.LogReader(rec.folder / files.STILLS_FILE)
            reader, not_before = rec.stills, rec.from_ms
        try:
            found = reader.read(lambda entries: [e for e in [files.at_or_before(entries, second * 1000 + 999,
                                                                                not_before=not_before)] if e])
        except OSError:
            found = []
        if not found:
            raise ApiError(404, "not_found", "Not found.", f"recording {run_id} keeps no still at or before {second} s")
        return found[0][1]

    @contextlib.contextmanager
    def part(self, run_id: str, from_ms: int, to_ms: int, *, whole_most: int | None = None) -> Iterator[Path]:
        """The part, cut once into the cache and held while the ``with`` lasts: it is never deleted under its reader.

        ``whole_most``: a part asked for whole whose samples are over it is ``413 too_large``, before any cut.
        """
        path = self._take_part(run_id, from_ms, to_ms, whole_most)
        try:
            yield path
        finally:
            self._parts.give_back(path)

    def _take_part(self, run_id: str, from_ms: int, to_ms: int, whole_most: int | None) -> Path:
        key = (run_id, from_ms, to_ms)
        with self._lock:
            rec = self._rec(run_id)
            if not rec.has_folder:
                raise _bad(f"recording {run_id} holds no video")
        cached = self._parts.take(key)
        if cached is not None:
            return cached
        # Checked first: a refused URL makes no lock and cuts nothing.
        self._check_part(rec, from_ms, to_ms)
        if whole_most is not None:
            estimate = self._part_bytes(rec, from_ms, to_ms)
            if estimate > whole_most:
                raise ApiError(413, "too_large", "Something went wrong. Try again.",
                               f"a part of over {estimate} bytes is read in ranges of at most {whole_most}")
        cut_ok = False
        try:
            with self._parts.lock_for(key):
                cached = self._parts.take(key)
                if cached is not None:
                    cut_ok = True
                    return cached
                with self._parts.cuts:
                    out = self._cut_part(rec, from_ms, to_ms)
                self._parts.put(key, out)
                cut_ok = True
        finally:
            if not cut_ok:
                self._parts.drop_lock(key)
        size = files.folder_size(rec.folder)
        with self._lock:
            rec.size_bytes = size
        return out

    def _cut_part(self, rec: Rec, from_ms: int, to_ms: int) -> Path:
        folder = rec.folder
        name = f"{from_ms}-{to_ms}.{secrets.token_hex(4)}"
        out = folder / files.PARTS_DIR / f"{name}.mp4"
        tmp = folder / files.PARTS_DIR / f".{name}.tmp"
        try:
            ensure_private_dir(folder / files.PARTS_DIR)
            cut = mp4.cut_plain(folder, from_ms, to_ms, tmp)
            if cut.start_ms + cut.duration_ms - from_ms < PART_MIN_MS:
                raise _bad(f"less than 1 s from {from_ms} ms to the end of the cut")
            os.replace(tmp, out)
        except mp4.EmptyCut as exc:
            _unlink(tmp)
            raise _bad(f"nothing of the recording to cut from {from_ms} to {to_ms} ms: {exc}") from exc
        except FileNotFoundError as exc:
            _unlink(tmp)
            if self._recs.get(rec.run_id) is not rec or rec.removed:
                raise recording_gone(rec.run_id) from exc
            raise _bad(f"the part from {from_ms} ms is no longer kept") from exc
        except OSError as exc:
            _unlink(tmp)
            if exc.errno in (errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC)):
                raise DiskFullError(f"the disk is full: {exc.strerror}") from exc
            raise
        except BaseException:
            _unlink(tmp)
            raise
        return out

    def _check_part(self, rec: Rec, from_ms: int, to_ms: int) -> files.Span:
        found = files.span(rec.folder)
        if found is None:
            raise _bad(f"recording {rec.run_id} holds no whole second yet")
        # The first second's keyframe may be a little late.
        first_second = found.from_ms - found.from_ms % 1000
        if from_ms < first_second:
            raise _bad(f"{from_ms} ms is before the kept span, which starts at {found.from_ms} ms")
        if min(to_ms, found.to_ms) - from_ms < PART_MIN_MS:
            raise _bad(f"less than 1 s from {from_ms} ms to the cut's end ({min(to_ms, found.to_ms)} ms)")
        return found

    def start_clip(self, run_id: str, kind: str, from_ms: int | None = None, to_ms: int | None = None) -> Job:
        with self._lock:
            rec = self._rec(run_id)
        codec = self._video.encoder_choice()
        fields = {"app": rec.app, "key": rec.key, "version": rec.version, "robot_id": rec.robot_id,
                  "robot_type": rec.robot_type, "camera": rec.camera, "run_id": run_id, "kind": kind, "speed": 1}
        if kind == "part":
            assert from_ms is not None and to_ms is not None
            if not rec.has_folder:
                raise _bad(f"recording {run_id} holds no video")
            self._check_part(rec, from_ms, to_ms)
            estimate = self._part_bytes(rec, from_ms, to_ms)
            steps = ["cut"]

            def work(ctx: JobContext) -> dict[str, Any]:
                return {"clip": self._save_part(ctx, rec, fields, from_ms, to_ms)}
        else:
            with self._lock:
                span_from, span_to = rec.from_ms, rec.to_ms
            kept = span_to - span_from if rec.has_folder else 0
            if kept < SUMMARY_MIN_MS:
                raise _too_short(kept)
            speed = kept / 1000 / 30
            fields["speed"] = round(speed, 2)
            picked = self._summary_pick(rec, span_from, speed)
            estimate = sum(entry.size for entry in {entry.offset: entry for entry in picked}.values())
            steps = ["pick", "encode"]

            def work(ctx: JobContext) -> dict[str, Any]:
                return {"clip": self._save_summary(ctx, rec, fields, span_from, speed, codec)}
        self._jobs.ensure_free(f"clip:{run_id}")
        try:
            free = self._deps.disk_free(self._clips.clips_dir)
        except OSError as exc:
            log.warning("the free space for clips can't be read: %s", exc)
        else:
            if free < 2 * estimate:
                raise DiskFullError(f"{free} bytes free on the clips disk, and this clip needs about {2 * estimate}")
        job = self._jobs.start("clip", run_id, work, steps=steps, exclusive_key=f"clip:{run_id}",
                               on_end=lambda ended: self._job_ended(rec, ended))
        with self._lock:
            if job.active:
                rec.jobs.add(job.id)
        return job

    def _job_ended(self, rec: Rec, job: Job) -> None:
        with self._lock:
            rec.jobs.discard(job.id)

    def _part_bytes(self, rec: Rec, from_ms: int, to_ms: int) -> int:
        try:
            picked = mp4.pick(mp4.read_fragments(rec.folder), from_ms, to_ms)
        except mp4.EmptyCut as exc:
            raise _bad(f"nothing of the recording to cut from {from_ms} to {to_ms} ms") from exc
        return sum(sample.size for fragment, count in picked for sample in fragment.samples[:count])

    def _summary_pick(self, rec: Rec, from_ms: int, speed: float) -> list[files.Entry]:
        with self._lock:
            if rec.summary is None:
                rec.summary = files.LogReader(rec.folder / files.SUMMARY_FILE)
            reader = rec.summary
        try:
            entries = reader.entries()
        except OSError:
            entries = []
        picked = files.summary_frames(entries, from_ms, speed, SUMMARY_FRAMES)
        if not picked:
            raise _too_short(0)
        return picked

    def _save_part(self, ctx: JobContext, rec: Rec, fields: dict[str, Any], from_ms: int, to_ms: int) -> dict[str, Any]:
        ctx.step("cut", f"Cutting {from_ms} to {to_ms} ms of the recording")
        folder = rec.folder
        made: dict[str, Any] = {}

        def write(tmp: Path) -> Any:
            try:
                found = mp4.read_recording(folder)
                cut = mp4.cut_plain(folder, from_ms, to_ms, tmp, recording=found,
                                    on_bytes=lambda done, total: ctx.progress(done, total))
            except mp4.EmptyCut as exc:
                raise _bad(f"nothing of the recording to cut from {from_ms} to {to_ms} ms: {exc}") from exc
            except FileNotFoundError as exc:
                if rec.removed:
                    raise recording_gone(rec.run_id) from exc
                raise _bad(f"the part from {from_ms} ms is no longer kept") from exc
            made["cut"] = cut
            return SimpleNamespace(width=found.width, height=found.height, duration_ms=cut.duration_ms)

        def poster(_made: Any) -> bytes:
            cut = made["cut"]
            return self._poster(rec, cut.start_ms + cut.duration_ms // 2)

        clip = self._clips.store(ctx, fields, write, poster)
        self._saved(rec)
        return clip

    def _save_summary(self, ctx: JobContext, rec: Rec, fields: dict[str, Any], from_ms: int, speed: float,
                      codec: Choice) -> dict[str, Any]:
        ctx.step("pick", f"Taking {SUMMARY_FRAMES} pictures at {speed:.2f}x")
        with self._lock:
            reader = rec.summary or files.LogReader(rec.folder / files.SUMMARY_FILE)
        frames: list[files.Entry] = []

        def pick(entries: list[files.Entry]) -> list[files.Entry]:
            frames[:] = files.summary_frames(entries, from_ms, speed, SUMMARY_FRAMES)
            return _unique(frames)

        try:
            # One read: the frames and their bytes come from the same file, even if the child rewrites it meanwhile.
            read = reader.read(pick)
        except FileNotFoundError as exc:
            raise recording_gone(rec.run_id) from exc
        data = {entry.offset: jpeg for entry, jpeg in read}
        jpegs = [data[entry.offset] for entry in frames if entry.offset in data]
        if len(jpegs) != SUMMARY_FRAMES:
            raise _too_short(0)
        ctx.progress(SUMMARY_FRAMES, SUMMARY_FRAMES, "items")
        ctx.step("encode", f"Saving {SUMMARY_FRAMES} frames as a video")
        clip = self._clips.store(ctx, fields, lambda tmp: self._clips.encode(ctx, jpegs, tmp, codec),
                                 lambda _made: jpegs[SUMMARY_FRAMES // 2])
        self._saved(rec)
        return clip

    def _poster(self, rec: Rec, t_ms: int) -> bytes:
        """The summary picture nearest ``t_ms``: the engine has no H.264 decoder to take a frame of the part."""
        for name in (files.SUMMARY_FILE, files.STILLS_FILE):
            try:
                found = files.LogReader(rec.folder / name).read(lambda entries: _nearest(entries, t_ms))
            except OSError:
                continue
            if found:
                return found[0][1]
        raise OSError("the recording keeps no picture for a poster")

    def _saved(self, rec: Rec) -> None:
        with self._lock:
            rec.saved += 1
            if rec.removed:
                return
            self._publish("changed", rec)
        self._save(rec)

    def remove(self, run_id: str) -> str:
        with self._lock:
            rec = self._rec(run_id)
        self._remove(rec, "deleted")
        return run_id

    def _remove(self, rec: Rec, why: str) -> None:
        with self._lock:
            if rec.removed:
                return
            rec.removed = True
            recorder = rec.recorder
            jobs = list(rec.jobs)
            listed = self._recs.get(rec.run_id) is rec
            if listed:
                del self._recs[rec.run_id]
            answer = rec.public(self.keep_ms)
        self._parts.forget(rec.run_id)
        if recorder is not None:
            recorder.abort()
            if recorder.child is not None:
                with contextlib.suppress(subprocess.TimeoutExpired, OSError):
                    recorder.child.wait(2.0)
        for job_id in jobs:
            with contextlib.suppress(ApiError):
                self._jobs.cancel(job_id)
        if rec.has_folder:
            self._trash(rec.folder)
        log.info("recording of run %s removed: %s", rec.run_id, why)
        if listed:
            with self._lock:
                self._bus.publish(TOPIC, {"event": "removed", "recording": answer})

    def _trash(self, folder: Path) -> None:
        """Moves ``folder`` away at once and deletes it on a thread of its own, never on the caller's."""
        trash = recordings_dir() / TRASH_DIR
        try:
            ensure_private_dir(trash)
            target = trash / f"{folder.name}-{secrets.token_hex(4)}"
            os.rename(folder, target)
        except FileNotFoundError:
            return
        except OSError as exc:
            log.warning("the recording folder %s can't be moved away, so it is deleted where it is: %s", folder, exc)
            target = folder
        threading.Thread(target=shutil.rmtree, args=(target,), kwargs={"ignore_errors": True}, daemon=True,
                         name="serve-recordings-delete").start()

    def _sweep_loop(self) -> None:
        while not self._closed.is_set():
            every = SWEEP_TEST_EVERY_S if switches.recording_test_times() else SWEEP_EVERY_S
            with self._lock:
                pending = any(rec.pending for rec in self._recs.values())
            self._wake.wait(min(every, PENDING_RETRY_S) if pending else every)
            self._wake.clear()
            if self._closed.is_set():
                return
            try:
                self._sweep()
            except Exception:  # noqa: BLE001 - the next pass tries again
                log.exception("the recordings' sweeper failed")

    def sweep(self) -> None:
        self._sweep()

    def _sweep(self) -> None:
        self._settle_pending()
        now = self.clock_ms()
        keep = self.keep_ms
        with self._lock:
            expired = [rec for rec in self._recs.values()
                       if rec.state == "ended" and rec.ended_at is not None and rec.ended_at + keep <= now
                       and rec.run_id not in self._live]
        for rec in expired:
            self._remove(rec, "24 hours after its run")
        with self._lock:
            measured = [rec for rec in self._recs.values() if rec.has_folder and rec.run_id not in self._live]
        sizes = {rec.run_id: files.folder_size(rec.folder) for rec in measured}
        with self._lock:
            for rec in measured:
                rec.size_bytes = sizes[rec.run_id]
            total = self._total_locked()
            ended = [rec for rec in self._recs.values()
                     if rec.state == "ended" and rec.has_folder and rec.run_id not in self._live]
            ended.sort(key=lambda r: (r.saved > 0, r.started_at or 0))
        for rec in ended:
            if total <= self.total_most:
                break
            total -= rec.size_bytes
            self._remove(rec, f"all recordings were over {self.total_most} bytes")
        trash = recordings_dir() / TRASH_DIR
        with contextlib.suppress(OSError):
            for item in os.scandir(trash):
                if item.is_dir(follow_symlinks=False):
                    shutil.rmtree(item.path, ignore_errors=True)
                else:
                    _unlink(Path(item.path))

    def _settle_pending(self) -> None:
        with self._lock:
            pending = [rec for rec in self._recs.values() if rec.pending]
        for rec in pending:
            held = files.lock(rec.folder) if rec.folder.is_dir() else None
            if held is None:
                continue
            try:
                found = files.recover(rec.folder)
            finally:
                os.close(held)
            size = files.folder_size(rec.folder)
            with self._lock:
                rec.pending = False
                if found is None or found.length_ms < PART_MIN_MS:
                    gone = True
                else:
                    gone = False
                    self._settle_loaded(rec, found, size)
            if gone:
                self._remove(rec, "it holds no whole second")
            else:
                self._save(rec)

    def _publish(self, event: str, rec: Rec) -> None:
        """Called with the lock held, so events go out in order."""
        self._bus.publish(TOPIC, {"event": event, "recording": rec.public(self.keep_ms)})

    def _save(self, rec: Rec) -> None:
        if not rec.has_folder:
            return
        with rec.write_lock:
            with self._lock:
                if rec.removed:
                    return
                data = rec.stored(self.keep_ms)
            try:
                write_private_atomic(rec.folder / files.RECORDING_FILE, json.dumps(data, indent=1) + "\n")
            except OSError as exc:
                log.warning("run %s: recording.json can't be written: %s", rec.run_id, exc)

    def _free(self) -> int | None:
        try:
            return self._deps.disk_free(recordings_dir())
        except OSError as exc:
            log.warning("the free space for recordings can't be read: %s", exc)
            return None


def _record_use(plan: RunPlan) -> CameraUse | RecordCamera | None:
    record: RecordCamera | None = getattr(plan, "record", None)
    if record is not None:
        return record
    cameras = list(plan.cameras)
    return cameras[0] if cameras else None


def _unique(entries: list[files.Entry]) -> list[files.Entry]:
    return list({entry.offset: entry for entry in entries}.values())


def _nearest(entries: list[files.Entry], t_ms: int) -> list[files.Entry]:
    if not entries:
        return []
    return [min(entries, key=lambda entry: abs(entry.t_ms - t_ms))]


def _unlink(path: Path) -> None:
    with contextlib.suppress(FileNotFoundError, IsADirectoryError):
        path.unlink()


__all__ = [
    "PART_MOST",
    "QUEUE_PICTURES",
    "RECORDING_FIELDS",
    "START_FREE",
    "STOP_FREE",
    "SUMMARY_MIN_MS",
    "TOPIC",
    "TOTAL_MOST",
    "PartCache",
    "Rec",
    "RecordingService",
    "RunRecorder",
    "exclude_from_backups",
    "mark_folder",
    "recording_gone",
    "recordings_dir",
]

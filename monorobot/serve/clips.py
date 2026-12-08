"""Clips: the last seconds of a run's camera, saved on this computer as a video.

The encode runs in a child of serve, at low priority and never on the Stop path. A clip's path never leaves
serve: the desktop shell reads it from the index by the clip's id.
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import logging
import os
import re
import secrets
import shutil
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from monorobot.fileio import write_private_atomic
from monorobot.paths import ensure_private_dir, monorobot_home
from monorobot.serve.api import ApiError
from monorobot.serve.deps import ServeDeps
from monorobot.serve.events import EventBus
from monorobot.serve.frames import Frame, FrameHubs, NoCamera, Subscription
from monorobot.serve.topics import CLIPS
from monorobot.store.errors import DiskFullError
from monorobot.video.encode import CodecLoadFailed
from monorobot.words import this_computer

if TYPE_CHECKING:
    from monorobot.serve.jobs import Job, JobContext, JobManager

log = logging.getLogger("monorobot.serve")

TOPIC = CLIPS
KIND = "clip"
STEPS = ["collect", "encode"]
FPS = 10
BUFFER_S = 30
MIN_SECONDS, MAX_SECONDS = 5, 30
INDEX_SCHEMA = "monorobot-clips/2"
OLD_INDEX_SCHEMA = "monorobot-clips/1"
INDEX_FILE = "index.json"
KINDS = ("last", "part", "summary")
FIRST_PICTURE_WAIT_S = 2.0
FOLLOW_WAIT_S = 0.5
SUBSCRIBE_WAIT_S = 1.0
CLOSE_JOIN_S = 1.0
MAX_SAME_NAME = 100
CLIP_FIELDS = (
    "id", "app", "key", "version", "robot_id", "robot_type", "camera", "run_id", "kind", "speed",
    "duration_ms", "width", "height", "size_bytes", "sha256", "created_at", "posted",
)
REASONS = ("off", "missing", "failed")
_CLIP_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")
_TEMP_VIDEO_RE = re.compile(r"\.c_[A-Za-z0-9_-]{12}\.mp4")


class ClipsUnavailable(Exception):
    def __init__(self, reason: str, detail: str = "") -> None:
        if reason not in REASONS:
            raise ValueError(f"no clips_unavailable reason {reason!r}")
        self.reason = reason
        super().__init__(detail or f"the video codec is {reason}")


def unavailable_words(reason: str = "failed", platform: str | None = None) -> str:
    if reason == "off":
        return "Clips are off. Turn on the video codec in Settings."
    if reason == "missing":
        return "Robot App Store is still getting its video codec. Try again in a minute."
    return f"Clips can't be saved on {this_computer(platform)} right now."


def new_clip_id() -> str:
    return "c_" + secrets.token_urlsafe(9)


def clips_home() -> Path:
    return monorobot_home() / "clips"


def default_clips_dir() -> Path:
    return clips_home()


def index_path() -> Path:
    return clips_home() / INDEX_FILE


def posters_dir() -> Path:
    return clips_home() / "posters"


def poster_path(clip_id: str) -> Path:
    return posters_dir() / f"{clip_id}.jpg"


def display_name(app: str) -> str:
    words = app.replace("-", " ").strip() or "Clip"
    return words[0].upper() + words[1:]


def video_name(app: str, created_at_ms: int, kind: str = "last") -> str:
    stamp = time.strftime("%Y-%m-%d %H.%M.%S", time.localtime(created_at_ms / 1000))
    return f"{display_name(app)} {stamp}{' summary' if kind == 'summary' else ''}.mp4"


def disk_free(path: Path) -> int:
    probe = Path(path)
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    return shutil.disk_usage(probe).free


class ClipBuffer:
    """The last ``seconds`` of one run camera's pictures. ``clock_ms`` is the clock the hub stamps pictures with."""

    def __init__(
        self, run_id: str, camera: str, index: int, *, clock_ms: Callable[[], int],
        seconds: int = BUFFER_S, fps: int = FPS,
    ) -> None:
        self.run_id = run_id
        self.camera = camera
        self.index = index
        self._clock_ms = clock_ms
        self._window_ms = seconds * 1000
        self._frames: deque[Frame] = deque(maxlen=seconds * fps)
        self._lock = threading.Lock()
        self._closed = threading.Event()
        self._sub: Subscription | None = None
        self._thread: threading.Thread | None = None
        self.hub_subscribed = False

    def add(self, frame: Frame) -> None:
        with self._lock:
            self._frames.append(frame)
            self._prune_locked(self._clock_ms())

    def _prune_locked(self, now: int) -> None:
        while self._frames and now - self._frames[0].ts_ms >= self._window_ms:
            self._frames.popleft()

    def frames(self, seconds: float | None = None) -> list[Frame]:
        with self._lock:
            now = self._clock_ms()
            self._prune_locked(now)
            if seconds is None:
                return list(self._frames)
            window = seconds * 1000
            return [frame for frame in self._frames if now - frame.ts_ms < window]

    def __len__(self) -> int:
        with self._lock:
            return len(self._frames)

    @property
    def closed(self) -> bool:
        return self._closed.is_set()

    def follow(self, sub: Subscription) -> None:
        self._sub = sub
        self._thread = threading.Thread(
            target=self._follow, args=(sub,), daemon=True, name=f"serve-clip-{self.run_id}-{self.camera}",
        )
        self._thread.start()

    def _follow(self, sub: Subscription) -> None:
        try:
            while not self._closed.is_set():
                frame = sub.next(FOLLOW_WAIT_S)
                if frame is not None:
                    self.add(frame)
                elif sub.ended:
                    return
        except Exception:  # noqa: BLE001 - a bug here ends this buffer, never the run
            log.exception("run %s: the clip buffer of camera %s failed", self.run_id, self.camera)
        finally:
            sub.close()

    def close(self, *, timeout: float = CLOSE_JOIN_S) -> None:
        """What it kept stays readable: a clip job may be reading."""
        self._closed.set()
        if self._sub is not None:
            self._sub.close()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout)


def timeline(frames: Sequence[Frame], fps: int = FPS, *, most: int | None = None) -> list[Frame]:
    """One picture per video frame at ``fps``, so the clip plays in real time: a missed picture repeats the one
    before it."""
    if not frames:
        return []
    step = 1000 / fps
    start = frames[0].ts_ms
    count = max(1, int(round(max(0, frames[-1].ts_ms - start) / step)) + 1)
    out: list[Frame] = []
    i = 0
    for slot in range(count):
        middle = start + slot * step + step / 2
        while i + 1 < len(frames) and frames[i + 1].ts_ms <= middle:
            i += 1
        out.append(frames[i])
    if most is not None and len(out) > most:
        out = out[-most:]
    return out


def is_h264_mp4(path: Path) -> bool:
    """Whether ``path`` is an MP4 (its first box ``ftyp``) holding H.264 video (an ``avcC`` box)."""
    try:
        with path.open("rb") as video:
            head = video.read(64 * 1024)
    except OSError:
        return False
    return head[4:8] == b"ftyp" and b"avcC" in head


def _sha256(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
            size += len(block)
    return digest.hexdigest(), size


def _place(tmp: Path, folder: Path, name: str) -> Path:
    """Give ``tmp`` its name in ``folder`` without ever replacing a file there: ``<name>``, ``<name> 2``, ..."""
    stem, suffix = name.rsplit(".", 1)
    for n in range(1, MAX_SAME_NAME + 1):
        target = folder / (name if n == 1 else f"{stem} {n}.{suffix}")
        try:
            os.link(tmp, target)                            # fails when the name is taken
        except FileExistsError:
            continue
        except OSError:                                     # a disk without hard links
            if target.exists() or target.is_symlink():
                continue
            os.rename(tmp, target)
            return target
        tmp.unlink()
        return target
    raise FileExistsError(f"{MAX_SAME_NAME} clips named {name} already")


def _unlink(path: Path | None) -> None:
    if path is not None:
        with contextlib.suppress(FileNotFoundError):
            path.unlink()


@contextlib.contextmanager
def _write_errors() -> Iterator[None]:
    """Raises a file error again without its paths: they stay in serve's log."""
    try:
        yield
    except OSError as exc:
        log.warning("a clip can't be saved: %s", exc)
        reason = exc.strerror or "a clip's file can't be written"
        if exc.errno in (errno.ENOSPC, errno.EDQUOT):
            raise DiskFullError(f"the disk is full: {reason}") from exc
        if exc.errno is None:
            raise OSError(reason) from exc
        raise OSError(exc.errno, reason) from exc


def public(entry: dict[str, Any]) -> dict[str, Any]:
    """The Clip object of an index entry, never its path. An entry of schema ``/1`` has no ``run_id``, ``kind`` or
    ``speed``."""
    clip = {name: entry.get(name) for name in CLIP_FIELDS}
    if clip["kind"] not in KINDS:
        clip["kind"] = "last"
    speed = clip["speed"]
    if isinstance(speed, bool) or not isinstance(speed, (int, float)) or speed <= 0:
        clip["speed"] = 1
    if not isinstance(clip["run_id"], str):
        clip["run_id"] = None
    clip["posted"] = json.loads(json.dumps(entry.get("posted"))) if isinstance(entry.get("posted"), dict) else None
    return clip


class ClipIndex:
    """``~/.monorobot/clips/index.json``: ``{"schema", "clips": [Clip and its "path"]}``, oldest first.

    Only serve writes it. The desktop shell reads a clip's video path from it.
    """

    def __init__(self, path: Path | None = None) -> None:
        self._path = path
        self._lock = threading.RLock()

    @property
    def path(self) -> Path:
        return self._path or index_path()

    def entries(self) -> list[dict[str, Any]]:
        with self._lock:
            return self._read()

    def get(self, clip_id: str) -> dict[str, Any] | None:
        return next((entry for entry in self.entries() if entry["id"] == clip_id), None)

    def add(self, entry: dict[str, Any]) -> None:
        with self._lock:
            entries = [e for e in self._read() if e["id"] != entry["id"]]
            entries.append(dict(entry))
            self._write(entries)

    def update(self, clip_id: str, change: Callable[[dict[str, Any]], None]) -> dict[str, Any] | None:
        with self._lock:
            entries = self._read()
            entry = next((e for e in entries if e["id"] == clip_id), None)
            if entry is None:
                return None
            change(entry)
            self._write(entries)
            return dict(entry)

    def remove(self, clip_id: str) -> dict[str, Any] | None:
        with self._lock:
            entries = self._read()
            entry = next((e for e in entries if e["id"] == clip_id), None)
            if entry is None:
                return None
            self._write([e for e in entries if e is not entry])
            return entry

    def _read(self) -> list[dict[str, Any]]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return []
        except (OSError, ValueError) as exc:
            log.warning("the clips index %s can't be read, so it starts over: %s", self.path, exc)
            return []
        clips = data.get("clips") if isinstance(data, dict) else None
        if not isinstance(clips, list):
            return []
        return [
            entry for entry in clips
            if isinstance(entry, dict) and isinstance(entry.get("id"), str) and _CLIP_ID_RE.fullmatch(entry["id"])
            and isinstance(entry.get("path"), str)
        ]

    def _write(self, entries: list[dict[str, Any]]) -> None:
        ensure_private_dir(self.path.parent)
        text = json.dumps({"schema": INDEX_SCHEMA, "clips": entries}, indent=1, ensure_ascii=False) + "\n"
        write_private_atomic(self.path, text)


class ClipService:
    def __init__(
        self, bus: EventBus, jobs: JobManager, frames: FrameHubs, runs: Any, *, video: Any,
        deps: ServeDeps | None = None, clips_dir: Path | None = None,
    ) -> None:
        self._bus = bus
        self._jobs = jobs
        self._frames = frames
        self._runs = runs
        self._video = video
        self._deps = deps or ServeDeps()
        self._clock_ms = self._deps.clock_ms
        self.clips_dir = Path(clips_dir) if clips_dir is not None else default_clips_dir()
        self.index = ClipIndex()
        self._lock = threading.Lock()
        self._buffers: dict[tuple[str, str], ClipBuffer] = {}
        self._closed = False

    def follow(self) -> None:
        """Hooks into the run manager. Call it before the hubs hook in: a run's end then drops its buffers before
        a hub may open the camera again.

        A buffer is made before the app starts: the run manager says ``running`` before its report listeners hear
        the report.
        """
        self._runs.before_spawn(self._spawning)
        self._runs.on_report(self._reported)
        self._runs.on_end(self._ended)

    def start(self) -> None:
        """Sweeps the temporary videos a dying serve left (``.c_<id>.mp4``). Nothing else in the folder is touched."""
        try:
            ensure_private_dir(self.clips_dir)
        except OSError as exc:
            log.warning("the clips folder %s can't be made: %s", self.clips_dir, exc)
            return
        try:
            names = [entry.name for entry in os.scandir(self.clips_dir) if _TEMP_VIDEO_RE.fullmatch(entry.name)]
        except OSError as exc:
            log.warning("the clips folder %s can't be read: %s", self.clips_dir, exc)
            return
        for name in names:
            path = self.clips_dir / name
            if path.is_dir() and not path.is_symlink():
                continue
            log.info("deleting %s, left by a clip that was being saved when serve stopped", name)
            _remove_file(path, "temporary video")

    def close(self) -> None:
        with self._lock:
            self._closed = True
            buffers, self._buffers = list(self._buffers.values()), {}
        for buffer in buffers:
            buffer.close()

    def _buffer_locked(self, run: Any, use: Any) -> ClipBuffer | None:
        key = (run.id, use.camera)
        buffer = self._buffers.get(key)
        if buffer is None and not self._closed and run.active:
            buffer = self._buffers[key] = ClipBuffer(run.id, use.camera, use.index, clock_ms=self._clock_ms)
        return buffer

    def _spawning(self, run: Any) -> None:
        with self._lock:
            for use in run.plan.cameras:
                self._buffer_locked(run, use)

    def _reported(self, run: Any, _report: Any) -> None:
        for use in run.plan.cameras:
            key = (run.id, use.camera)
            with self._lock:
                buffer = self._buffer_locked(run, use)
                if buffer is None or buffer.hub_subscribed:
                    continue
                buffer.hub_subscribed = True
            try:
                sub = self._frames.subscribe(use.index, wait_s=SUBSCRIBE_WAIT_S)
            except NoCamera as exc:
                log.info("run %s: camera %s gives no pictures, so no clip can be saved of it: %s",
                         run.id, use.camera, exc)
                continue
            buffer.follow(sub)
            with self._lock:
                gone = self._buffers.get(key) is not buffer     # the run ended meanwhile
            if gone:
                buffer.close()

    def _ended(self, run: Any) -> None:
        with self._lock:
            keys = [key for key in self._buffers if key[0] == run.id]
            buffers = [self._buffers.pop(key) for key in keys]
        for buffer in buffers:
            buffer.close()

    def buffer(self, run_id: str, camera: str) -> ClipBuffer | None:
        with self._lock:
            return self._buffers.get((run_id, camera))

    def start_clip(self, run_id: str, *, seconds: int = BUFFER_S, camera: str | None = None) -> Job:
        run = self._runs.run(run_id)
        if run.state != "running":
            raise ApiError(409, "run_not_active", "The app isn't running anymore.", f"run {run_id} is {run.state}")
        uses = list(run.plan.cameras)
        if not uses:
            raise ApiError(409, "no_camera", "No camera on this robot.", f"run {run_id} uses no camera")
        use = uses[0] if camera is None else next((u for u in uses if u.camera == camera), None)
        if use is None:
            raise ApiError(409, "no_camera", "No camera on this robot.", f"run {run_id} has no camera named {camera}")
        buffer = self.buffer(run.id, use.camera)
        if buffer is None:
            raise ApiError(409, "no_camera", "No camera on this robot.",
                           f"run {run_id}'s camera {use.camera} gives serve no pictures")
        codec = self._video.encoder_choice()
        size = sum(len(frame.jpeg) for frame in buffer.frames(seconds))
        try:
            free = self._deps.disk_free(self.clips_dir)
        except OSError as exc:
            log.warning("the free space for clips in %s can't be read: %s", self.clips_dir, exc)
        else:
            if free < 2 * size:
                log.warning("a clip needs about %d bytes, and %s has %d free", 2 * size, self.clips_dir, free)
                raise DiskFullError(f"{free} bytes free on the clips disk, and a clip needs about {2 * size}")
        plan = run.plan
        fields = {
            "app": plan.app, "key": plan.key, "version": plan.version,
            "robot_id": plan.robot.robot_id, "robot_type": plan.robot.type, "camera": use.camera,
            "run_id": run.id, "kind": "last", "speed": 1,
        }

        def work(ctx: JobContext) -> dict[str, Any]:
            return {"clip": self._make(ctx, buffer, seconds, fields, codec)}

        return self._jobs.start(KIND, run.id, work, steps=list(STEPS), exclusive_key=f"clip:{run.id}")

    def _make(
        self, ctx: JobContext, buffer: ClipBuffer, seconds: int, fields: dict[str, Any], codec: Any,
    ) -> dict[str, Any]:
        ctx.step("collect", f"Taking the last {seconds} s of camera {buffer.camera}")
        frames = buffer.frames(seconds)
        deadline = time.monotonic() + FIRST_PICTURE_WAIT_S
        while not frames and time.monotonic() < deadline:
            ctx.cancelled.wait(0.1)
            ctx.check()
            frames = buffer.frames(seconds)
        if not frames:
            raise ApiError(409, "no_camera", "No camera on this robot.",
                           f"camera {buffer.camera} gave no pictures in the last {seconds} s")
        pictures = timeline(frames, FPS, most=seconds * FPS)
        ctx.progress(len(frames), len(frames), "items")
        ctx.step("encode", f"Saving {len(pictures)} frames as a video")
        return self._save(ctx, pictures, fields, codec)

    def _save(self, ctx: JobContext, pictures: list[Frame], fields: dict[str, Any], codec: Any) -> dict[str, Any]:
        jpegs = [picture.jpeg for picture in pictures]
        return self.store(ctx, fields, lambda tmp: self.encode(ctx, jpegs, tmp, codec),
                          lambda _made: jpegs[len(jpegs) // 2])

    def encode(self, ctx: JobContext, jpegs: Sequence[bytes], path: Path, codec: Any) -> Any:
        total = len(jpegs)
        try:
            return self._deps.clip_encoder(
                list(jpegs), path, FPS, codec=codec,
                on_frame=lambda n: ctx.progress(n, total, "items"), on_cancel=ctx.on_cancel,
            )
        except CodecLoadFailed as exc:
            ctx.check()
            self._video.encode_failed(str(exc))
            raise ClipsUnavailable("failed", f"the video codec doesn't load here: {exc}") from exc

    def store(
        self, ctx: JobContext, fields: dict[str, Any], write: Callable[[Path], Any],
        poster: Callable[[Any], bytes],
    ) -> dict[str, Any]:
        """Saves a clip of any kind. ``write(tmp)`` makes the video at ``tmp`` and returns its ``width``, ``height``
        and ``duration_ms``; ``poster(made)`` gives the poster's JPEG.

        A file in the clips folder is never replaced. A failure, a cancel included, leaves no file behind.
        """
        created_at = self._clock_ms()
        clip_id = new_clip_id()
        tmp: Path | None = None
        video: Path | None = None
        poster_file: Path | None = None
        try:
            with _write_errors():
                folder = ensure_private_dir(self.clips_dir)
                tmp = folder / f".{clip_id}.mp4"
                _unlink(tmp)
                made = write(tmp)
                ctx.check()
                if not is_h264_mp4(tmp):
                    if self._free_or_none() == 0:
                        log.warning("the encoder wrote no video: the disk of %s is full", self.clips_dir)
                        raise DiskFullError("the clips disk is full")
                    raise OSError("the encoder wrote no H.264 video")
                video = _place(tmp, folder, video_name(fields["app"], created_at, fields["kind"]))
                tmp = None
                digest, size = _sha256(video)
                ensure_private_dir(posters_dir())
                poster_file = poster_path(clip_id)
                write_private_atomic(poster_file, poster(made))
                entry = {
                    "id": clip_id, **fields,
                    "duration_ms": int(made.duration_ms), "width": int(made.width), "height": int(made.height),
                    "size_bytes": size, "sha256": digest, "created_at": created_at, "posted": None,
                    "path": str(video),
                }
                ctx.check()
                self.index.add(entry)
        except BaseException:
            _unlink(tmp)
            _unlink(video)
            _unlink(poster_file)
            raise
        clip = public(entry)
        log.info("saved clip %s (%s) of %s as %s", clip_id, fields["kind"], fields["app"], video.name)
        self._bus.publish(TOPIC, {"event": "added", "clip": clip})
        return clip

    def _free_or_none(self) -> int | None:
        try:
            return self._deps.disk_free(self.clips_dir)
        except OSError:
            return None

    def list(self) -> list[dict[str, Any]]:
        entries = self.index.entries()
        order = sorted(range(len(entries)), key=lambda i: (_ms(entries[i].get("created_at")), i), reverse=True)
        return [public(entries[i]) for i in order]

    def get(self, clip_id: str) -> dict[str, Any]:
        return public(self._entry(clip_id))

    def count(self, robot_id: str) -> int:
        return sum(1 for entry in self.index.entries() if entry.get("robot_id") == robot_id)

    def set_posted(self, clip_id: str, posted: dict[str, Any] | None) -> dict[str, Any]:
        value = None if posted is None else {"server_clip_id": posted["server_clip_id"], "at": posted["at"]}
        entry = self.index.update(clip_id, lambda e: e.__setitem__("posted", value))
        if entry is None:
            raise _clip_gone(clip_id)
        clip = public(entry)
        self._bus.publish(TOPIC, {"event": "changed", "clip": clip})
        return clip

    def remove(self, clip_id: str) -> str:
        entry = self.index.remove(clip_id)
        if entry is None:
            raise _clip_gone(clip_id)
        video = Path(entry["path"])
        if video.suffix == ".mp4":              # only ever a video this index names, never another file
            _remove_file(video, "video")
        _remove_file(poster_path(clip_id), "poster")
        log.info("removed clip %s (%s)", clip_id, video.name)
        self._bus.publish(TOPIC, {"event": "removed", "clip": public(entry)})
        return clip_id

    def video_file(self, clip_id: str) -> Path:
        path = Path(self._entry(clip_id)["path"])
        if path.suffix != ".mp4":
            raise ApiError(404, "not_found", "This clip's video is gone.", f"clip {clip_id}'s video is not an MP4")
        return path

    def poster_file(self, clip_id: str) -> Path:
        self._entry(clip_id)
        return poster_path(clip_id)

    def _entry(self, clip_id: str) -> dict[str, Any]:
        entry = self.index.get(clip_id)
        if entry is None:
            raise _clip_gone(clip_id)
        return entry


def _ms(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _clip_gone(clip_id: str) -> ApiError:
    return ApiError(404, "not_found", f"This clip isn't on {this_computer()} anymore.", f"no clip {clip_id}")


def _remove_file(path: Path, what: str) -> None:
    """A link is removed, never what it points at."""
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    except OSError as exc:
        log.warning("the %s %s of a removed clip can't be deleted: %s", what, path, exc)


__all__ = [
    "BUFFER_S",
    "CLIP_FIELDS",
    "FPS",
    "INDEX_SCHEMA",
    "KIND",
    "KINDS",
    "OLD_INDEX_SCHEMA",
    "REASONS",
    "MAX_SECONDS",
    "MIN_SECONDS",
    "STEPS",
    "TOPIC",
    "ClipBuffer",
    "ClipIndex",
    "ClipService",
    "ClipsUnavailable",
    "clips_home",
    "default_clips_dir",
    "disk_free",
    "display_name",
    "index_path",
    "is_h264_mp4",
    "new_clip_id",
    "poster_path",
    "posters_dir",
    "public",
    "timeline",
    "unavailable_words",
    "video_name",
]

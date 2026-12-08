"""The encode child, ``python -P -m monorobot.video.encode``, and serve's side of it.

A clip is encoded in a child of serve's Python, so a codec crash fails the job, never serve. Errors carry fixed
words, never a path: the child's own words and its stderr go to serve's log only.
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import logging
import os
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

from monorobot import proc
from monorobot.paths import ensure_private_dir, monorobot_home
from monorobot.video import codec as video_codec
from monorobot.video import pipe
from monorobot.video.codec import Choice
from monorobot.video.mp4 import EmptyCut, PlainWriter, VideoInfo
from monorobot.video.openh264 import FT_IDR, EncodeError, LoadError

log = logging.getLogger("monorobot.video")

MODULE = "monorobot.video.encode"
NICE = 10
CLIP_TIMEOUT_S = 120.0           # a clip's child that hasn't finished by then is stopped
CHECK_TIMEOUT_S = 60.0
STDERR_LINES = 40
STDERR_PER_MINUTE = 20           # a child's stderr lines logged a minute, at most
MAX_LINE = 64 * 1024             # a child's longest line read (an event or an error), in bytes
CHECK_SIZE = (160, 120)

EXIT_OK, EXIT_FAILED, EXIT_LOAD, EXIT_NO_END = 0, 1, 2, 3
# What a child's error may say in an answer: its codes, and a load error's fixed reasons (openh264.LoadError.public).
CHILD_CODES = ("bad_job", "no_end", "os", "encode", "disk_full", "load")
LOAD_REASONS = (
    "the codec library doesn't load", "the codec library doesn't load (dlopen failed)",
    "the codec library can't be read", "the codec library isn't the pinned file",
    "the codec library is loaded by absolute path only", "the codec's structures don't fit this computer",
    "this platform has no pinned codec library",
)


class CodecLoadFailed(Exception):
    """The codec library doesn't load or encode on this computer, or isn't the pinned file."""


class EncodeFailed(RuntimeError):
    """The encode child ended without a video, for a reason other than the codec or the disk."""


@dataclass(frozen=True)
class EncodeResult:
    width: int
    height: int
    duration_ms: int
    samples: int = 0
    keyframes: int = 0


def open_encoder(choice: Choice, width: int, height: int, fps: float) -> Any:
    """The fake encoder, or the library: ``LoadError`` unless it is this platform's pinned one.

    The library is loaded from a private copy of bytes read once and checked, so a file swapped after its
    check, or in a folder others may write, never changes what is loaded.
    """
    if choice.fake:
        from monorobot.video.fake import FakeEncoder

        return FakeEncoder(width, height, fps)
    from monorobot.video import openh264

    assert choice.library is not None
    pin = video_codec.platform_pin()
    if pin is None:
        raise LoadError("this platform has no pinned codec library", "this platform has no pinned codec library")
    if choice.sha256 != pin.library_sha256:
        raise LoadError(f"serve asked for {choice.sha256}, not the pinned {pin.library_sha256}",
                        "the codec library isn't the pinned file")
    folder, copy = private_copy(choice.library, pin)
    try:
        library = openh264.load(copy)
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    return openh264.Encoder(library, width, height, fps)


def private_copy(path: str, pin: video_codec.Pin) -> tuple[Path, Path]:
    """Returns ``(folder, copy)``: ``path``'s bytes, checked against ``pin``, in a new private folder."""
    not_pinned = "the codec library isn't the pinned file"
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError as exc:
        raise LoadError(f"the codec library can't be read: {exc}", "the codec library can't be read") from exc
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size != pin.library_size:
            raise LoadError(f"{path} isn't a file of the pinned library's size", not_pinned)
        with os.fdopen(os.dup(fd), "rb") as source:
            data = source.read(pin.library_size + 1)
    except OSError as exc:
        raise LoadError(f"the codec library can't be read: {exc}", "the codec library can't be read") from exc
    finally:
        os.close(fd)
    if len(data) != pin.library_size or hashlib.sha256(data).hexdigest() != pin.library_sha256:
        raise LoadError(f"{path} isn't the pinned library", not_pinned)
    folder = Path(tempfile.mkdtemp(prefix="monorobot-codec-"))           # 0700, this child's
    copy = folder / pin.library
    try:
        out = os.open(copy, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o700)
        with os.fdopen(out, "wb") as target:
            target.write(data)
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    return folder, copy


class Pictures:
    """JPEG pictures in, H.264 samples out: decoded, cut to even sides, I420, an IDR forced each whole second.

    ``writer(width, height)`` makes the writer once the first picture's size is known. Times given to ``add``
    grow, in ms; the video's time 0 is the first picture's.
    """

    def __init__(self, codec: Choice, writer: Callable[[int, int], Any], fps: float = 10.0) -> None:
        self.codec = codec
        self._make_writer = writer
        self.fps = fps
        self.interval_ms = max(1, round(1000 / fps))
        self.encoder: Any = None
        self.writer: Any = None
        self.width = self.height = 0
        self.t0_ms: int | None = None
        self.last_ms: int | None = None
        self.received = self.encoded = self.skipped = self.unreadable = 0
        self._second = -1
        self._idr_wanted = False
        self._shape: tuple[int, int] = (0, 0)
        self._i420: Any = None
        self._cv2: Any = None
        self._np: Any = None

    def _libs(self) -> tuple[Any, Any]:
        if self._cv2 is None:
            import numpy as np

            from monorobot.opencv import load_cv2

            self._cv2, self._np = load_cv2(), np
        return self._cv2, self._np

    def _decode(self, jpeg: bytes) -> Any:
        cv2, np = self._libs()
        picture = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if picture is None or picture.ndim != 3:
            return None
        if self.encoder is None:
            self._shape = picture.shape[:2]
            height, width = self._shape
            self.width, self.height = width - width % 2, height - height % 2
            self.encoder = open_encoder(self.codec, self.width, self.height, self.fps)
            self.writer = self._make_writer(self.width, self.height)
        if picture.shape[:2] == self._shape:
            picture = picture[:self.height, :self.width]           # cut to even sides
        else:
            picture = cv2.resize(picture, (self.width, self.height), interpolation=cv2.INTER_AREA)
        # cv2.cvtColor costs about 20 times less than a numpy conversion.
        return np.ascontiguousarray(cv2.cvtColor(picture, cv2.COLOR_BGR2YUV_I420)).reshape(-1)

    def add(self, ts_ms: int, jpeg: bytes | None) -> bool:
        """``jpeg`` None repeats the last picture. False when it was left out: unreadable, or not after the last."""
        if self.last_ms is not None and ts_ms <= self.last_ms:
            return False
        if jpeg is not None:
            i420 = self._decode(jpeg)
            if i420 is None:
                self.unreadable += 1
                return False
            self._i420 = i420
        if self._i420 is None:
            return False                          # a repeat before any picture
        self.received += 1
        if self.t0_ms is None:
            self.t0_ms = ts_ms
        self.last_ms = ts_ms
        at = ts_ms - self.t0_ms
        second = at // 1000
        if second != self._second:
            self._second = second
            self._idr_wanted = True
        if self._idr_wanted:
            self.encoder.force_idr()
        frame_type, nals = self.encoder.encode(self._i420, at)
        if not nals:
            self.skipped += 1
            return True
        key = frame_type == FT_IDR
        if key:
            self._idr_wanted = False
        self.encoded += 1
        self.writer.add(at, nals, key)
        return True

    def abort(self) -> None:
        try:
            if self.writer is not None and hasattr(self.writer, "abort"):
                self.writer.abort()
        finally:
            if self.encoder is not None:
                self.encoder.close()

    def close(self) -> VideoInfo:
        """The last sample lasts until the last picture received plus one interval."""
        try:
            if self.writer is None or self.t0_ms is None or self.last_ms is None:
                raise EmptyCut("no picture could be read")
            return self.writer.close(self.last_ms - self.t0_ms + self.interval_ms, interval_ms=self.interval_ms)
        finally:
            if self.encoder is not None:
                self.encoder.close()


def _lower_priority() -> None:
    with contextlib.suppress(OSError, AttributeError):
        os.nice(max(0, NICE - os.nice(0)))


def one_opencv_thread() -> None:
    """``cv2.setNumThreads(1)`` before any picture, so OpenCV never starts a worker per core beside the control loop.

    Call it after ``_protocol_stdout``: OpenCV may print as it loads.
    """
    from monorobot.opencv import load_cv2

    try:
        cv2 = load_cv2()
    except Exception:  # noqa: BLE001 (reported where a picture first needs it)
        return
    with contextlib.suppress(Exception):
        cv2.setNumThreads(1)


def _niceness() -> int | None:
    try:
        return os.nice(0)
    except (OSError, AttributeError):
        return None


def _protocol_stdout() -> IO[str]:
    """The events' own stdout; anything the codec or OpenCV prints to fd 1 goes to stderr instead."""
    events = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return events


def _clip(job: dict[str, Any], codec: Choice, stdin: IO[bytes], events: IO[str]) -> int:
    out = job.get("out")
    fps = job.get("fps", 10)
    if not isinstance(out, str) or not os.path.isabs(out) or not isinstance(fps, (int, float)) or not 1 <= fps <= 60:
        pipe.event(events, "error", code="bad_job", detail="a clip needs an absolute out path and fps 1 to 60")
        return EXIT_FAILED
    pictures = Pictures(codec, lambda width, height: PlainWriter(Path(out), width, height), float(fps))
    count = 0
    try:
        for ts_ms, jpeg in pipe.read_pictures(stdin):
            ready = pictures.encoder is not None
            pictures.add(ts_ms, jpeg)
            if not ready and pictures.encoder is not None:
                pipe.event(events, "ready", version=pictures.encoder.version)
            count += 1
            pipe.event(events, "frame", n=count)
    except BaseException:
        pictures.abort()                      # the encoder uninitialized and freed, nothing written
        raise
    info = pictures.close()
    pipe.event(events, "done", width=info.width, height=info.height, duration_ms=info.duration_ms,
               samples=info.samples, keyframes=info.keyframes, skipped=pictures.skipped,
               unreadable=pictures.unreadable, nice=_niceness())
    return EXIT_OK


def _check(codec: Choice, events: IO[str]) -> int:
    import numpy as np

    width, height = CHECK_SIZE
    encoder = open_encoder(codec, width, height, 10.0)
    try:
        version = encoder.version
        gray = np.full(width * height * 3 // 2, 128, dtype=np.uint8)
        encoder.force_idr()
        frame_type, nals = encoder.encode(gray, 0)
        if frame_type != FT_IDR or not any(unit and unit[0] & 0x1F == 7 for unit in nals):
            raise EncodeError("the codec made no keyframe of a test picture")
    finally:
        encoder.close()
    pipe.event(events, "done", version=version, nice=_niceness())
    return EXIT_OK


def main() -> int:
    _lower_priority()
    events = _protocol_stdout()
    one_opencv_thread()
    stdin = sys.stdin.buffer
    try:
        job = pipe.read_job(stdin)
        codec = Choice.from_job(job.get("codec"))
        mode = job.get("mode")
        if mode == "check":
            return _check(codec, events)
        if mode == "clip":
            return _clip(job, codec, stdin, events)
        pipe.event(events, "error", code="bad_job", detail=f"no mode {mode!r}")
        return EXIT_FAILED
    except LoadError as exc:
        pipe.event(events, "error", code="load", reason=exc.public, detail=str(exc))
        return EXIT_LOAD
    except pipe.PipeError as exc:
        pipe.event(events, "error", code="no_end", detail=str(exc))
        return EXIT_NO_END
    except OSError as exc:
        full = exc.errno in (errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC))
        pipe.event(events, "error", code="disk_full" if full else "os", detail=exc.strerror or str(exc))
        return EXIT_FAILED
    except (EncodeError, EmptyCut, ValueError) as exc:
        pipe.event(events, "error", code="encode", detail=str(exc))
        return EXIT_FAILED


def _kill(child: subprocess.Popen) -> None:
    if child.poll() is not None:
        return
    if not proc.kill_group(child.pid, signal.SIGKILL):
        with contextlib.suppress(OSError):
            child.kill()


def _feed(child: subprocess.Popen, job: dict[str, Any], pictures: Iterable[tuple[int, bytes | None]]) -> None:
    stdin = child.stdin
    assert stdin is not None
    try:
        pipe.write_job(stdin, job)
        for ts_ms, jpeg in pictures:
            pipe.write_picture(stdin, ts_ms, jpeg)
        pipe.write_end(stdin)
        stdin.flush()
    except (BrokenPipeError, ValueError, OSError):
        pass                                        # the child ended early: its stdout says why
    finally:
        with contextlib.suppress(OSError, ValueError):
            stdin.close()


def lines(stream: IO[bytes], limit: int = MAX_LINE) -> Iterable[bytes]:
    """``stream``'s lines, each at most ``limit`` bytes: a longer one is read to its end and left out."""
    while True:
        raw = stream.readline(limit + 1)
        if not raw:
            return
        if len(raw) > limit:
            while raw and not raw.endswith(b"\n"):            # the rest of an overlong line, dropped
                raw = stream.readline(limit + 1)
            continue
        yield raw


class StderrLog:
    """A child's stderr in serve's log: lines cut at 500 characters, at most ``per_minute`` lines a minute."""

    def __init__(self, keep: deque[str], *, per_minute: int = STDERR_PER_MINUTE,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.keep = keep
        self.per_minute = per_minute
        self.clock = clock
        self._window = clock()
        self._logged = 0
        self.dropped = 0

    def line(self, raw: bytes) -> None:
        text = raw.decode("utf-8", "replace").rstrip()[:500]
        if not text:
            return
        self.keep.append(text)
        now = self.clock()
        if now - self._window >= 60:
            self.end()
            self._window, self._logged = now, 0
        if self._logged < self.per_minute:
            self._logged += 1
            log.info("encoder: %s", text)
        else:
            self.dropped += 1

    def end(self) -> None:
        if self.dropped:
            log.info("encoder: %d more lines left out of the log", self.dropped)
            self.dropped = 0


def _drain(stream: IO[bytes], keep: deque[str]) -> None:
    out = StderrLog(keep)
    for raw in lines(stream):
        out.line(raw)
    out.end()


def run_child(
    job: dict[str, Any], pictures: Iterable[tuple[int, bytes | None]] = (), *,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    on_cancel: Callable[[Callable[[], None]], Callable[[], None]] | None = None,
    timeout_s: float = CLIP_TIMEOUT_S, python: str | None = None,
) -> dict[str, Any]:
    """Run one encode child on ``job`` and ``pictures``; return its ``done`` event or raise the error it maps to.

    ``on_event`` may raise (``JobCancelled``) to kill the child. ``on_cancel(fn)`` registers a kill and returns
    a function that takes it back.
    """
    # sys.executable stays unresolved: in the desktop app it is the venv's link to the signed interpreter
    # allowed to load the codec's dylib, and resolving it would lose the venv.
    argv = [python or sys.executable, "-P", "-m", MODULE]
    child = proc.spawn_group(argv, env=proc.child_env(), cwd=ensure_private_dir(monorobot_home()),
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    take_back = on_cancel(lambda: _kill(child)) if on_cancel is not None else (lambda: None)
    stderr: deque[str] = deque(maxlen=STDERR_LINES)
    feeder = threading.Thread(target=_feed, args=(child, job, pictures), daemon=True, name="video-encode-feed")
    drainer = threading.Thread(target=_drain, args=(child.stderr, stderr), daemon=True, name="video-encode-err")
    timer = threading.Timer(timeout_s, _kill, (child,))
    timer.daemon = True
    feeder.start()
    drainer.start()
    timer.start()
    done: dict[str, Any] | None = None
    error: dict[str, Any] | None = None
    started = time.monotonic()
    try:
        assert child.stdout is not None
        for raw in lines(child.stdout):
            try:
                message = json.loads(raw)
            except ValueError:
                continue
            if not isinstance(message, dict):
                continue
            if on_event is not None:
                on_event(message)
            if message.get("event") == "done":
                done = message
            elif message.get("event") == "error":
                error = message
        try:
            child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            _kill(child)
            child.wait(timeout=10)
    except BaseException:
        _kill(child)
        raise
    finally:
        timer.cancel()
        take_back()
        _kill(child)
        feeder.join(2)
        drainer.join(2)
        for stream in (child.stdout, child.stderr):
            with contextlib.suppress(OSError, ValueError):
                stream.close()   # type: ignore[union-attr]
    if done is not None and child.returncode == EXIT_OK:
        return done
    code = (error or {}).get("code")
    detail = str((error or {}).get("detail") or "")
    # The child's words and its stderr may name files: they go to the log, the answer keeps fixed words.
    log.warning("the encode child ended %s (exit %s): %s %s", code or "without a video", child.returncode, detail,
                " | ".join(list(stderr)[-3:]))
    if code == "load":
        reason = (error or {}).get("reason")
        raise CodecLoadFailed(reason if reason in LOAD_REASONS else "the codec library doesn't load")
    if code == "disk_full":
        from monorobot.store.errors import DiskFullError

        raise DiskFullError("the disk is full")
    if error is None and time.monotonic() - started >= timeout_s:
        raise EncodeFailed(f"the encoder took longer than {timeout_s:.0f} s")
    if code in CHILD_CODES:
        raise EncodeFailed(f"the encoder stopped ({code}, exit {child.returncode})")
    raise EncodeFailed(f"the encoder stopped (exit {child.returncode})")


def clip_pictures(jpegs: Sequence[bytes], fps: float) -> list[tuple[int, bytes | None]]:
    """One picture per frame at ``i * 1000 / fps`` ms; the same object as the one before is sent as a repeat."""
    step = 1000 / fps
    out: list[tuple[int, bytes | None]] = []
    last: bytes | None = None
    for index, jpeg in enumerate(jpegs):
        out.append((round(index * step), None if jpeg is last else jpeg))
        last = jpeg
    return out


def encode_clip(
    jpegs: Sequence[bytes], path: Path, fps: float = 10.0, *, codec: Choice,
    on_frame: Callable[[int], None] | None = None,
    on_cancel: Callable[[Callable[[], None]], Callable[[], None]] | None = None,
    timeout_s: float = CLIP_TIMEOUT_S,
) -> EncodeResult:
    """``jpegs``, one per frame at ``fps``, as a plain H.264 MP4 at ``path`` (an absolute path), in a child."""
    if not jpegs:
        raise ValueError("a clip needs at least one picture")
    job = {"mode": "clip", "out": os.fspath(path), "fps": fps, "codec": codec.job()}

    def heard(message: dict[str, Any]) -> None:
        if message.get("event") == "frame" and on_frame is not None:
            on_frame(int(message.get("n") or 0))

    done = run_child(job, clip_pictures(jpegs, fps), on_event=heard, on_cancel=on_cancel, timeout_s=timeout_s)
    return EncodeResult(int(done["width"]), int(done["height"]), int(done["duration_ms"]),
                        int(done.get("samples") or 0), int(done.get("keyframes") or 0))


def check(
    codec: Choice, *, on_cancel: Callable[[Callable[[], None]], Callable[[], None]] | None = None,
    timeout_s: float = CHECK_TIMEOUT_S,
) -> str:
    """Load the codec in a child and encode one picture: the version it says. ``CodecLoadFailed`` when it can't."""
    try:
        done = run_child({"mode": "check", "codec": codec.job()}, on_cancel=on_cancel, timeout_s=timeout_s)
    except EncodeFailed as exc:
        raise CodecLoadFailed(str(exc)) from exc
    return str(done.get("version") or "")


__all__ = [
    "MODULE",
    "CodecLoadFailed",
    "EncodeFailed",
    "EncodeResult",
    "Pictures",
    "StderrLog",
    "check",
    "clip_pictures",
    "encode_clip",
    "main",
    "lines",
    "one_opencv_thread",
    "open_encoder",
    "private_copy",
    "run_child",
]


if __name__ == "__main__":
    sys.exit(main())

"""The recorder child, ``python -P -m monorobot.video.recorder``: one run's camera as a fragmented H.264 MP4.

It opens no device: it reads serve's pictures, and reads the end of its stdin as serve gone. It holds an
exclusive lock on the folder while it writes, so serve never cuts a tail it still writes.
"""

from __future__ import annotations

import contextlib
import errno
import os
import signal
import sys
from pathlib import Path
from typing import IO, Any

from monorobot.video import pipe
from monorobot.video.codec import Choice
from monorobot.video.encode import Pictures, _lower_priority, _niceness, _protocol_stdout, one_opencv_thread
from monorobot.video.mp4 import EmptyCut, Fragment, FragmentedWriter
from monorobot.video.openh264 import EncodeError, LoadError
from monorobot.video.recording import (
    STILL_QUALITY,
    STILL_WIDTH,
    STILLS_FILE,
    SUMMARY_FILE,
    PictureLog,
    SummaryPictures,
    lock,
)

MODULE = "monorobot.video.recorder"
END_GRACE_S = 10                 # once its input ended, the child has this long to write its last second
EXIT_OK, EXIT_FAILED, EXIT_LOAD = 0, 1, 2


class Recorder:
    """One recording in ``folder``: the video, the stills, the summary pictures and the cap."""

    def __init__(self, folder: Path, codec: Choice, *, fps: float = 10.0, cap_ms: int = 1_800_000,
                 events: IO[str] | None = None) -> None:
        self.folder = Path(folder)
        self.cap_ms = cap_ms
        self.events = events
        self.pictures = Pictures(codec, self._writer, fps)
        self.pictures.t0_ms = 0                   # the pictures' times are recording times already
        self.stills = PictureLog(self.folder / STILLS_FILE)
        self.summary = SummaryPictures(PictureLog(self.folder / SUMMARY_FILE))
        self.fragments: list[Fragment] = []
        self.from_ms = 0
        self._still_second = -1
        self._cv2: Any = None

    def _writer(self, width: int, height: int) -> FragmentedWriter:
        # A fragment is listed only once its bytes are durable, so a power cut never lists bytes that aren't there.
        return FragmentedWriter(self.folder, width, height, t0_ms=0, fsync=True, on_fragment=self._fragment)

    def _event(self, name: str, **fields: Any) -> None:
        if self.events is not None:
            pipe.event(self.events, name, **fields)

    def add(self, ts_ms: int, jpeg: bytes | None) -> bool:
        """False when the picture was left out: unreadable, or not after the last."""
        made = self.pictures.encoder is not None
        if not self.pictures.add(ts_ms, jpeg):
            return False
        if not made and self.pictures.encoder is not None:
            self._event("ready", version=self.pictures.encoder.version, width=self.pictures.width,
                        height=self.pictures.height)
        if jpeg is not None:
            second = ts_ms // 1000
            if second != self._still_second:
                still = self._still(jpeg)
                if still is not None:
                    self.stills.append(ts_ms, still)
                    self._still_second = second
            self.summary.offer(ts_ms, jpeg)
        return True

    def _still(self, jpeg: bytes) -> bytes | None:
        if self._cv2 is None:
            self._cv2, _ = self.pictures._libs()
        cv2 = self._cv2
        import numpy as np

        width = self.pictures.width or STILL_WIDTH
        flag = cv2.IMREAD_COLOR
        for factor, reduced in ((8, cv2.IMREAD_REDUCED_COLOR_8), (4, cv2.IMREAD_REDUCED_COLOR_4),
                                (2, cv2.IMREAD_REDUCED_COLOR_2)):
            if width // factor >= STILL_WIDTH:
                flag = reduced
                break
        picture = cv2.imdecode(np.frombuffer(jpeg, np.uint8), flag)
        if picture is None or picture.ndim != 3:
            return None
        height, got = picture.shape[:2]
        if got != STILL_WIDTH:
            picture = cv2.resize(picture, (STILL_WIDTH, max(2, round(height * STILL_WIDTH / got))),
                                 interpolation=cv2.INTER_AREA)
        ok, data = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, STILL_QUALITY])
        return data.tobytes() if ok else None

    def _fragment(self, fragment: Fragment) -> None:
        self.fragments.append(fragment)
        self._cap(fragment.end_ms)
        self._event("fragment", from_ms=self.from_ms, to_ms=fragment.end_ms)

    def _cap(self, end_ms: int) -> None:
        writer = self.pictures.writer
        current = writer.chunk if writer is not None else None
        dropped: list[str] = []
        while end_ms - self.from_ms > self.cap_ms:
            oldest = self.fragments[0].chunk
            if oldest == current:
                break
            self.fragments = [f for f in self.fragments if f.chunk != oldest]
            dropped.append(oldest)
            self.from_ms = self.fragments[0].start_ms
        if not dropped:
            return
        writer.rewrite_index(self.fragments)              # listed no more, then deleted
        for name in dropped:
            with contextlib.suppress(FileNotFoundError):
                (self.folder / name).unlink()
        self.stills.drop_before(self.from_ms)
        self.summary.log.drop_before(self.from_ms)

    def abort(self) -> None:
        with contextlib.suppress(Exception):
            self.pictures.abort()
        self.stills.close()
        self.summary.log.close()

    def close(self) -> dict[str, Any]:
        try:
            try:
                self.pictures.close()
            except EmptyCut:
                pass                                      # no picture could be read: nothing to keep
        finally:
            self.stills.close()
            self.summary.log.close()
        last = self.fragments[-1].end_ms if self.fragments else 0
        return {"from_ms": self.from_ms, "to_ms": last, "fragments": len(self.fragments),
                "received": self.pictures.received, "encoded": self.pictures.encoded,
                "skipped": self.pictures.skipped, "unreadable": self.pictures.unreadable}


def _ended_input(*_args: Any) -> None:
    with contextlib.suppress(AttributeError, ValueError):
        signal.alarm(END_GRACE_S)


def _record(job: dict[str, Any], codec: Choice, stdin: IO[bytes], events: IO[str]) -> int:
    folder = job.get("folder")
    fps = job.get("fps", 10)
    cap_ms = job.get("cap_ms", 1_800_000)
    if (not isinstance(folder, str) or not os.path.isabs(folder) or not os.path.isdir(folder)
            or not isinstance(fps, (int, float)) or not 1 <= fps <= 60
            or isinstance(cap_ms, bool) or not isinstance(cap_ms, int) or cap_ms < 1000):
        pipe.event(events, "error", code="bad_job", detail="a recording needs its folder, fps 1 to 60 and a cap")
        return EXIT_FAILED
    held = lock(Path(folder))
    if held is None:
        pipe.event(events, "error", code="locked", detail="another recorder writes this recording")
        return EXIT_FAILED
    recorder = Recorder(Path(folder), codec, fps=float(fps), cap_ms=cap_ms, events=events)
    try:
        for ts_ms, jpeg in pipe.read_pictures(stdin, eof_ends=True):
            recorder.add(ts_ms, jpeg)
        _ended_input()
        done = recorder.close()
    except BaseException:
        recorder.abort()                                  # the encoder closed; the seconds listed so far stay
        raise
    finally:
        os.close(held)
    pipe.event(events, "done", nice=_niceness(), **done)
    return EXIT_OK


def main() -> int:
    _lower_priority()
    events = _protocol_stdout()
    one_opencv_thread()
    stdin = sys.stdin.buffer
    try:
        job = pipe.read_job(stdin)
        codec = Choice.from_job(job.get("codec"))
        if job.get("mode") != "record":
            pipe.event(events, "error", code="bad_job", detail=f"no mode {job.get('mode')!r}")
            return EXIT_FAILED
        return _record(job, codec, stdin, events)
    except LoadError as exc:
        pipe.event(events, "error", code="load", reason=exc.public, detail=str(exc))
        return EXIT_LOAD
    except OSError as exc:
        full = exc.errno in (errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC))
        pipe.event(events, "error", code="disk_full" if full else "os", detail=exc.strerror or str(exc))
        return EXIT_FAILED
    except (EncodeError, pipe.PipeError, ValueError) as exc:
        pipe.event(events, "error", code="encode", detail=str(exc))
        return EXIT_FAILED


__all__ = ["END_GRACE_S", "MODULE", "Recorder", "main"]


if __name__ == "__main__":
    sys.exit(main())

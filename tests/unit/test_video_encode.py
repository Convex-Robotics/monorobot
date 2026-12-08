"""``video/encode.py`` and ``video/pipe.py``: the encode child and serve's side of it.

The child runs for real, as serve starts it, with the fake encoder (``codec.FAKE``), so no library is needed.
"""

from __future__ import annotations

import io
import json
import logging
import os
import subprocess
import sys
import tempfile
import time
from collections import deque
from pathlib import Path
from typing import Any

import pytest

from monorobot import proc
from monorobot.paths import monorobot_home
from monorobot.video import codec as video_codec
from monorobot.video import encode, openh264, pipe
from monorobot.video.codec import FAKE, Choice, sha256_of
from monorobot.video.encode import CodecLoadFailed, EncodeFailed, Pictures, clip_pictures, encode_clip
from monorobot.video.mp4 import EmptyCut, PlainWriter
from monorobot.video.openh264 import LoadError
from tests.unit.video_helpers import decode, jpeg, stand_in, table

pytestmark = pytest.mark.unit


class Writer:
    """An MP4 writer's calls, kept."""

    def __init__(self, width: int, height: int) -> None:
        self.size = (width, height)
        self.added: list[tuple[int, bool]] = []
        self.end: int | None = None

    def add(self, ts_ms: int, _nals: Any, key: bool) -> bool:
        self.added.append((ts_ms, key))
        return True

    def close(self, end_ms: int, *, interval_ms: int = 100) -> Any:
        self.end = end_ms
        return self


def _pictures() -> tuple[Pictures, list[Writer]]:
    made: list[Writer] = []

    def writer(width: int, height: int) -> Writer:
        made.append(Writer(width, height))
        return made[-1]

    return Pictures(FAKE, writer, 10), made


def test_the_video_takes_the_first_pictures_size_cut_to_even_sides() -> None:
    pictures, made = _pictures()
    assert pictures.add(1000, jpeg(50, (481, 641)))
    assert made[0].size == (640, 480) and pictures.encoder.width == 640
    assert pictures.add(1100, jpeg(60, (240, 320)))                 # another size is scaled to the first's
    assert pictures.add(1200, jpeg(70, (481, 641)))
    assert len(made) == 1 and len(made[0].added) == 3


def test_an_idr_is_forced_at_the_first_picture_of_every_whole_second() -> None:
    pictures, made = _pictures()
    frame = jpeg()
    for ts in [*range(5000, 7000, 100), 7200, 7300, 8100]:          # 7.0 s and 7.1 s and 8.0 s missing
        pictures.add(ts, frame)
    keys = [ts for ts, key in made[0].added if key]
    assert keys == [0, 1000, 2200, 3100]                            # time 0 is the first picture's
    pictures.close()
    assert made[0].end == 3100 + 100                                # the last picture plus one interval


def test_a_repeat_is_the_last_picture_again_and_an_unreadable_one_is_left_out() -> None:
    pictures, made = _pictures()
    assert not pictures.add(0, None)                                # a repeat before any picture
    assert pictures.add(0, jpeg())
    assert pictures.add(100, None)
    assert not pictures.add(200, b"\xff\xd8 not a jpeg \xff\xd9")
    assert not pictures.add(100, jpeg())                            # times only grow
    assert (pictures.received, pictures.unreadable, len(made[0].added)) == (2, 1, 2)


def test_no_readable_picture_is_no_video() -> None:
    pictures, made = _pictures()
    pictures.add(0, b"junk")
    with pytest.raises(EmptyCut):
        pictures.close()
    assert made == []


def test_pictures_make_a_playable_plain_mp4(tmp_path: Path) -> None:
    path = tmp_path / "clip.mp4"
    pictures = Pictures(FAKE, lambda w, h: PlainWriter(path, w, h), 10)
    frames = [jpeg(level) for level in range(0, 250, 10)]
    for n, frame in enumerate(frames):
        pictures.add(n * 100, frame)
    info = pictures.close()
    assert (info.duration_ms, info.samples, info.keyframes) == (2500, 25, 3)
    assert len(decode(path)) == 25


def test_the_pipe_carries_a_job_pictures_repeats_and_an_end() -> None:
    out = io.BytesIO()
    pipe.write_job(out, {"mode": "clip", "fps": 10})
    pipe.write_picture(out, 0, b"one")
    pipe.write_picture(out, 100, None)
    pipe.write_picture(out, 200, b"two")
    pipe.write_end(out)
    pipe.write_picture(out, 300, b"after the end")
    source = io.BytesIO(out.getvalue())
    assert pipe.read_job(source) == {"mode": "clip", "fps": 10}
    assert list(pipe.read_pictures(source)) == [(0, b"one"), (100, None), (200, b"two")]


def test_a_pipe_that_stops_before_its_end_is_refused() -> None:
    out = io.BytesIO()
    pipe.write_picture(out, 0, b"one")
    for cut in (len(out.getvalue()), len(out.getvalue()) - 1, 5):
        with pytest.raises(pipe.PipeError):
            list(pipe.read_pictures(io.BytesIO(out.getvalue()[:cut])))
    with pytest.raises(pipe.PipeError):
        pipe.read_job(io.BytesIO(b'{"mode": "clip"}'))              # no newline: no whole line
    with pytest.raises(pipe.PipeError):
        pipe.write_picture(io.BytesIO(), 0, b"x" * (pipe.MAX_PICTURE_BYTES + 1))
    huge = pipe.HEADER.pack(0, pipe.MAX_PICTURE_BYTES + 1)
    with pytest.raises(pipe.PipeError):
        list(pipe.read_pictures(io.BytesIO(huge)))


def test_a_clips_timeline_is_one_picture_a_frame_and_a_repeat_is_sent_once() -> None:
    a, b = jpeg(10), jpeg(20)
    assert clip_pictures([a, a, b, b, a], 10) == [(0, a), (100, None), (200, b), (300, None), (400, a)]


def test_a_clip_encoded_in_a_child_plays_one_frame_a_picture(tmp_path: Path) -> None:
    path = tmp_path / "clip.mp4"
    frames = [jpeg(level, (481, 641)) for level in range(0, 240, 10)]
    frames.insert(5, frames[4])                                      # a gap in the timeline: the same picture
    heard: list[int] = []
    result = encode_clip(frames, path, 10, codec=FAKE, on_frame=heard.append)
    assert (result.width, result.height, result.duration_ms) == (640, 480, len(frames) * 100)
    assert (result.samples, result.keyframes) == (len(frames), 3)
    assert heard == list(range(1, len(frames) + 1))
    data = path.read_bytes()
    assert data[4:8] == b"ftyp" and b"avcC" in data
    assert table(data, "stss") == [(1,), (11,), (21,)]
    assert os.stat(path).st_mode & 0o777 == 0o600
    assert len(decode(path)) == len(frames)


def test_the_child_starts_as_the_helpers_do_at_a_lower_priority(tmp_path: Path, monkeypatch) -> None:
    started: list[dict[str, Any]] = []
    spawn = proc.spawn_group

    def watch(argv, **kwargs):
        started.append({"argv": list(argv), **kwargs})
        return spawn(argv, **kwargs)

    monkeypatch.setattr(proc, "spawn_group", watch)
    monkeypatch.setenv("GH_TOKEN", "ghp_never_in_a_child")
    done = encode.run_child({"mode": "check", "codec": FAKE.job()})
    assert done["version"] == "fake" and done["nice"] >= 10
    [call] = started
    assert call["argv"] == [sys.executable, "-P", "-m", "monorobot.video.encode"]
    assert Path(call["cwd"]) == monorobot_home()
    assert "GH_TOKEN" not in call["env"]
    assert call["stdin"] == subprocess.PIPE


@pytest.mark.parametrize("child", ["encode", "recorder"])
def test_each_child_sets_one_opencv_thread_as_it_starts(child: str, monkeypatch) -> None:
    """Otherwise OpenCV starts a worker thread per core beside the robot's control loop."""
    from monorobot.video import recorder

    module = {"encode": encode, "recorder": recorder}[child]
    order: list[Any] = []

    class FakeCv2:
        def setNumThreads(self, n: int) -> None:  # noqa: N802 (OpenCV's own name)
            order.append(("setNumThreads", n))

    class Stdin(io.BytesIO):
        def readline(self, *args: Any) -> bytes:
            order.append("job read")
            return super().readline(*args)

    events = io.StringIO()
    monkeypatch.setitem(sys.modules, "cv2", FakeCv2())
    monkeypatch.setattr(module, "_lower_priority", lambda: None)
    monkeypatch.setattr(module, "_protocol_stdout", lambda: events)
    job = json.dumps({"mode": "nothing", "codec": FAKE.job()}).encode() + b"\n"
    monkeypatch.setattr(sys, "stdin", type("In", (), {"buffer": Stdin(job)})())
    assert module.main() != 0
    assert order == [("setNumThreads", 1), "job read"]
    assert json.loads(events.getvalue())["code"] == "bad_job"


def test_a_child_whose_opencv_does_not_load_still_starts_and_reports_its_job(monkeypatch) -> None:
    events = io.StringIO()
    monkeypatch.setitem(sys.modules, "cv2", None)       # "not installed", as for a plain import
    monkeypatch.setattr(encode, "_lower_priority", lambda: None)
    monkeypatch.setattr(encode, "_protocol_stdout", lambda: events)
    job = json.dumps({"mode": "nothing", "codec": FAKE.job()}).encode() + b"\n"
    monkeypatch.setattr(sys, "stdin", type("In", (), {"buffer": io.BytesIO(job)})())
    encode.main()
    assert json.loads(events.getvalue())["code"] == "bad_job"


def test_the_check_loads_the_codec_and_encodes_one_picture() -> None:
    assert encode.check(FAKE) == "fake"


def test_a_library_that_isnt_the_pinned_file_is_never_loaded(tmp_path: Path) -> None:
    library = tmp_path / "libopenh264.so"
    library.write_bytes(b"\x7fELF not really a library")
    with pytest.raises(CodecLoadFailed, match="isn't the pinned file"):
        encode.check(Choice(library=str(library), sha256="0" * 64))
    with pytest.raises(CodecLoadFailed, match="isn't the pinned file"):
        encode_clip([jpeg()], tmp_path / "clip.mp4", 10, codec=Choice(library=str(library), sha256="0" * 64))
    assert not (tmp_path / "clip.mp4").exists()


@pytest.fixture
def private_tmp(tmp_path: Path, monkeypatch) -> Path:
    """Where ``tempfile`` makes the child's private folders in this test, to see none is left."""
    folder = tmp_path / "tmp"
    folder.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(folder))
    return folder


def test_the_child_trusts_its_own_pin_not_only_the_hash_serve_sends(tmp_path: Path) -> None:
    library = tmp_path / "libopenh264.so"
    library.write_bytes(b"\x7fELF not really a library")
    digest, _ = sha256_of(library)
    with pytest.raises(LoadError) as caught:
        encode.open_encoder(Choice(library=str(library), sha256=digest), 64, 64, 10)
    assert caught.value.public == "the codec library isn't the pinned file"
    with pytest.raises(CodecLoadFailed, match="^the codec library isn't the pinned file$"):
        encode.check(Choice(library=str(library), sha256=digest))


def test_a_pinned_file_is_loaded_from_a_private_copy_then_deleted(
    tmp_path: Path, monkeypatch, private_tmp: Path,
) -> None:
    """The bytes are read once, checked and copied into a 0700 folder of the child's, and dlopen gets that copy."""
    lib = stand_in()
    library = tmp_path / "elsewhere" / lib.pin.library
    library.parent.mkdir()
    library.write_bytes(lib.library)
    monkeypatch.setattr(video_codec, "platform_pin", lambda: lib.pin)
    loaded: list[Path] = []
    real_load = openh264.load

    def watch(path):
        loaded.append(Path(path))
        assert os.stat(Path(path).parent).st_mode & 0o777 == 0o700
        assert Path(path).read_bytes() == lib.library
        return real_load(path)

    monkeypatch.setattr(openh264, "load", watch)
    with pytest.raises(LoadError) as caught:
        encode.open_encoder(Choice(library=str(library), sha256=lib.pin.library_sha256), 64, 64, 10)
    assert caught.value.public == "the codec library doesn't load (dlopen failed)"
    assert loaded and loaded[0] != library and loaded[0].parent.parent == private_tmp
    assert list(private_tmp.iterdir()) == []                       # the copy and its folder are gone
    link = tmp_path / "link.so"
    link.symlink_to(library)                                       # a link is read through: its bytes are checked
    with pytest.raises(LoadError, match="doesn't load"):
        encode.open_encoder(Choice(library=str(link), sha256=lib.pin.library_sha256), 64, 64, 10)


def test_a_file_that_isnt_the_pinned_library_is_never_copied(tmp_path: Path, monkeypatch, private_tmp: Path) -> None:
    lib = stand_in()
    monkeypatch.setattr(video_codec, "platform_pin", lambda: lib.pin)
    path = tmp_path / lib.pin.library
    choice = Choice(library=str(path), sha256=lib.pin.library_sha256)
    path.write_bytes(lib.library[:-1] + b"\x01")                    # the size, not the bytes
    not_pinned = "the codec library isn't the pinned file"
    for prepare, public in (
        (lambda: None, not_pinned),
        (lambda: path.write_bytes(lib.library + b"x"), not_pinned),   # one byte more
        (lambda: path.unlink(), "the codec library can't be read"),
        (lambda: path.mkdir(), not_pinned),                           # a folder
    ):
        prepare()
        with pytest.raises(LoadError) as caught:
            encode.open_encoder(choice, 64, 64, 10)
        assert caught.value.public == public
    assert list(private_tmp.iterdir()) == []
    monkeypatch.setattr(video_codec, "platform_pin", lambda: None)
    with pytest.raises(LoadError) as caught:
        encode.open_encoder(choice, 64, 64, 10)
    assert caught.value.public == "this platform has no pinned codec library"


def test_a_cancel_kills_the_child(tmp_path: Path) -> None:
    killers: list[Any] = []
    taken_back: list[bool] = []

    def on_cancel(fn):
        killers.append(fn)
        return lambda: taken_back.append(True)

    class Cancelled(Exception):
        pass

    def on_frame(n: int) -> None:
        if n == 3:
            killers[0]()                                             # what a job's cancel calls
            raise Cancelled

    started = time.monotonic()
    with pytest.raises(Cancelled):
        encode_clip([jpeg(n) for n in range(100)], tmp_path / "clip.mp4", 10, codec=FAKE, on_frame=on_frame,
                    on_cancel=on_cancel)
    assert time.monotonic() - started < 10
    assert taken_back == [True]
    assert not (tmp_path / "clip.mp4").exists()


def test_a_child_that_takes_too_long_is_stopped(tmp_path: Path) -> None:
    def slow():
        yield 0, jpeg()
        time.sleep(1.5)                                              # serve never sends the rest

    with pytest.raises(EncodeFailed, match="longer than"):
        encode.run_child({"mode": "clip", "out": str(tmp_path / "clip.mp4"), "fps": 10, "codec": FAKE.job()},
                         slow(), timeout_s=0.5)


def test_a_child_with_a_job_it_doesnt_know_says_so(tmp_path: Path) -> None:
    with pytest.raises(EncodeFailed, match="bad_job"):
        encode.run_child({"mode": "nothing", "codec": FAKE.job()})
    with pytest.raises(EncodeFailed, match="bad_job"):
        encode.run_child({"mode": "clip", "out": "relative.mp4", "fps": 10, "codec": FAKE.job()}, [])
    with pytest.raises(ValueError):
        encode_clip([], tmp_path / "clip.mp4", 10, codec=FAKE)


class _Child:
    """A finished encode child as ``proc.spawn_group`` returns it: ``events`` on its stdout, ``stderr`` its lines."""

    pid = 0

    def __init__(self, events: list[dict[str, Any]], stderr: bytes = b"", returncode: int = 1) -> None:
        self.returncode = returncode
        self.stdin = io.BytesIO()
        self.stdout = io.BytesIO(b"".join(json.dumps(e).encode() + b"\n" for e in events))
        self.stderr = io.BytesIO(stderr)

    def poll(self) -> int:
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        return self.returncode


def test_a_full_disk_in_the_child_is_disk_full(monkeypatch) -> None:
    """The child's ``disk_full`` error comes back as ``DiskFullError`` (``507 disk_full``)."""
    from monorobot.store.errors import DiskFullError

    child = _Child([{"event": "error", "code": "disk_full", "detail": "No space left on /Users/someone/Movies"}])
    monkeypatch.setattr(proc, "spawn_group", lambda *_a, **_k: child)
    with pytest.raises(DiskFullError, match="^the disk is full$"):
        encode.run_child({"mode": "clip", "codec": FAKE.job()}, [])


def test_no_word_of_the_child_that_may_name_a_file_reaches_an_answer(
    monkeypatch, caplog: pytest.LogCaptureFixture,
) -> None:
    """A loader's text names the library's path and stderr may name anything, such as the user's name.

    Serve logs them; the errors that become a job's ``error.detail`` say fixed words.
    """
    secret = "/Users/someone/Library/Application Support/x/libopenh264.dylib"
    cases = [
        (_Child([{"event": "error", "code": "load", "reason": "the codec library doesn't load (dlopen failed)",
                  "detail": f"dlopen({secret}, 6): no suitable image found"}]),
         CodecLoadFailed, "the codec library doesn't load (dlopen failed)"),
        (_Child([{"event": "error", "code": "load", "reason": f"made up with {secret}", "detail": secret}]),
         CodecLoadFailed, "the codec library doesn't load"),
        (_Child([{"event": "error", "code": "encode", "detail": f"a picture in {secret}"}], f"{secret}\n".encode()),
         EncodeFailed, "the encoder stopped (encode, exit 1)"),
        (_Child([], f"Traceback: File {secret}\n".encode(), returncode=-11),
         EncodeFailed, "the encoder stopped (exit -11)"),
        (_Child([{"event": "error", "code": f"odd {secret}"}]), EncodeFailed, "the encoder stopped (exit 1)"),
    ]
    for child, kind, words in cases:
        monkeypatch.setattr(proc, "spawn_group", lambda *_a, child=child, **_k: child)
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="monorobot.video"), pytest.raises(kind) as caught:
            encode.run_child({"mode": "clip", "codec": FAKE.job()}, [])
        assert str(caught.value) == words and "/Users" not in str(caught.value)
        assert secret in caplog.text                                       # the log keeps it


def test_a_real_child_that_refuses_a_library_names_no_path(tmp_path: Path) -> None:
    library = tmp_path / "libopenh264.so"
    library.write_bytes(b"\x7fELF not really a library")
    digest, _ = sha256_of(library)
    for choice in (Choice(library=str(library), sha256=digest), Choice(library=str(library), sha256="0" * 64),
                   Choice(library=str(tmp_path / "gone.so"), sha256=digest)):
        with pytest.raises(CodecLoadFailed) as caught:
            encode.check(choice)
        assert str(tmp_path) not in str(caught.value) and str(caught.value) in encode.LOAD_REASONS


def test_a_childs_overlong_line_is_left_out_and_the_next_one_read() -> None:
    stream = io.BytesIO(b"one\n" + b"x" * 100 + b"\n" + b"y" * 25 + b"two\n" + b"three")
    assert list(encode.lines(stream, limit=10)) == [b"one\n", b"three"]


def test_a_childs_stderr_is_logged_at_most_so_many_lines_a_minute(caplog: pytest.LogCaptureFixture) -> None:
    now = [0.0]
    kept: deque[str] = deque(maxlen=3)
    out = encode.StderrLog(kept, per_minute=5, clock=lambda: now[0])
    with caplog.at_level(logging.INFO, logger="monorobot.video"):
        for n in range(12):
            out.line(f"line {n} {'z' * 600}\n".encode())
        now[0] = 61.0
        out.line(b"after a minute\n")
        out.end()
    messages = [r.getMessage() for r in caplog.records]
    assert len([m for m in messages if m.startswith("encoder: line")]) == 5
    assert "encoder: 7 more lines left out of the log" in messages
    assert messages[-1] == "encoder: after a minute"
    assert all(len(m) <= len("encoder: ") + 500 for m in messages)
    assert list(kept)[-1] == "after a minute"                        # the tail for an error keeps every line


def test_an_encode_that_stops_closes_its_encoder(monkeypatch) -> None:
    from monorobot.video.fake import FakeEncoder

    made: list[FakeEncoder] = []

    def tracked(_choice, width, height, fps):
        made.append(FakeEncoder(width, height, fps))
        return made[-1]

    monkeypatch.setattr(encode, "open_encoder", tracked)
    stdin = io.BytesIO()
    pipe.write_picture(stdin, 0, jpeg())                             # then the stream stops: no end record
    events = io.StringIO()
    with pytest.raises(pipe.PipeError):
        encode._clip({"out": "/nowhere/clip.mp4", "fps": 10}, FAKE, io.BytesIO(stdin.getvalue()), events)
    assert made and made[0]._closed
    assert not Path("/nowhere/clip.mp4").exists()

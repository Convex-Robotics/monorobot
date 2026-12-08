"""``video/recording.py`` and ``video/recorder.py``: a run recording's folder and the child that writes it.

The child runs for real with the fake encoder, and once with the pinned OpenH264 library when the run has one.
Nothing is downloaded and no device opens.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from monorobot.video import mp4, pipe, recording
from monorobot.video.codec import FAKE, Choice
from monorobot.video.pipe import HEADER
from monorobot.video.recorder import MODULE, Recorder
from monorobot.video.recording import (
    Entry,
    LogReader,
    PictureLog,
    SummaryPictures,
    at_or_before,
    folder_size,
    lock,
    recover,
    summary_frames,
)
from tests.unit.video_helpers import decode, jpeg

pytestmark = pytest.mark.unit


def test_a_picture_log_appends_records_that_carry_their_own_offsets(tmp_path: Path) -> None:
    path = tmp_path / "stills.bin"
    log = PictureLog(path)
    for t in range(0, 5000, 1000):
        log.append(t, bytes([t // 1000]) * 50)
    log.close()
    assert os.stat(path).st_mode & 0o777 == 0o600
    read = LogReader(path).read(lambda entries: entries)
    assert [(entry.t_ms, data) for entry, data in read] == [(t, bytes([t // 1000]) * 50) for t in range(0, 5000, 1000)]


def test_a_torn_last_record_ends_the_list_and_recover_cuts_it(tmp_path: Path) -> None:
    path = tmp_path / "stills.bin"
    log = PictureLog(path)
    log.append(0, b"a" * 100)
    log.append(1000, b"b" * 100)
    log.close()
    with open(path, "ab") as out:
        out.write(HEADER.pack(2000, 100) + b"c" * 40)        # a crash mid-picture
    reader = LogReader(path)
    assert [e.t_ms for e in reader.entries()] == [0, 1000]
    recover(tmp_path)
    assert path.stat().st_size == 2 * (HEADER.size + 100)


def test_the_reader_follows_a_growing_log_and_a_rewritten_one(tmp_path: Path) -> None:
    path = tmp_path / "summary.bin"
    log = PictureLog(path)
    reader = LogReader(path)
    log.append(0, b"x" * 10)
    assert [e.t_ms for e in reader.entries()] == [0]
    log.append(100, b"y" * 10)
    assert [e.t_ms for e in reader.entries()] == [0, 100]
    log.compact(lambda entry: entry.t_ms == 100)             # a new file renamed over the old one
    log.append(200, b"z" * 10)
    assert [(e.t_ms, data) for e, data in reader.read(lambda es: es)] == [(100, b"y" * 10), (200, b"z" * 10)]
    log.close()


def test_dropped_pictures_are_rewritten_away_once_they_are_as_many_bytes_as_the_live_ones(tmp_path: Path) -> None:
    path = tmp_path / "stills.bin"
    log = PictureLog(path)
    for t in range(0, 40_000, 1000):
        log.append(t, b"p" * 100_000)
    log.drop_before(15_000)                                   # 15 dead, 25 live: kept as dead bytes
    assert log.dead_bytes > 0 and path.stat().st_size == 40 * (HEADER.size + 100_000)
    log.drop_before(21_000)                                   # 21 dead, 19 live: rewritten
    assert log.dead_bytes == 0
    assert path.stat().st_size == 19 * (HEADER.size + 100_000)
    assert [e.t_ms for e in LogReader(path).entries()] == list(range(21_000, 40_000, 1000))
    log.close()


def test_summary_pictures_keep_600_then_thin_out_doubling_their_spacing(tmp_path: Path) -> None:
    summary = SummaryPictures(PictureLog(tmp_path / "summary.bin"))
    for t in range(0, 30 * 60_000, 100):                      # 30 minutes at 10 a second
        summary.offer(t, b"j")
        if t == 59_900:
            assert len(summary.log.entries) == 600 and summary.step_ms == 100
    entries = summary.log.entries
    assert summary.step_ms == 3200                             # 0.1, 0.2, 0.4 ... 3.2 s at 30 minutes
    assert len(entries) <= 600
    gaps = {b.t_ms - a.t_ms for a, b in zip(entries, entries[1:], strict=False)}
    assert gaps == {3200}
    summary.log.close()


def test_a_summary_frame_shows_the_kept_picture_nearest_before_its_time() -> None:
    entries = [Entry(t, 0, 1) for t in (0, 400, 800, 1200)]
    assert [e.t_ms for e in summary_frames(entries, 0, 2.0, 7)] == [0, 0, 400, 400, 800, 800, 1200]
    assert [e.t_ms for e in summary_frames(entries, 400, 4.0, 3)] == [400, 800, 1200]
    late = [Entry(t, 0, 1) for t in (150, 400)]
    assert [e.t_ms for e in summary_frames(late, 100, 1.0, 2)] == [150, 150]   # the first kept, when none is before
    assert at_or_before(entries, 1199) == entries[2]
    assert at_or_before(entries, 300, not_before=400) is None


def test_the_folder_lock_is_held_by_one_process_at_a_time(tmp_path: Path) -> None:
    held = lock(tmp_path)
    assert held is not None
    other = subprocess.run(
        [sys.executable, "-c", "import sys; from monorobot.video.recording import lock; "
                               "from pathlib import Path; sys.exit(0 if lock(Path(sys.argv[1])) is None else 1)",
         str(tmp_path)], timeout=30)
    assert other.returncode == 0                                # refused while this process holds it
    os.close(held)
    assert lock(tmp_path) is not None


def _record(folder: Path, seconds: float, *, cap_ms: int = 1_800_000, codec: Choice = FAKE, step_ms: int = 100,
            drop: set[int] | None = None) -> tuple[Recorder, dict[str, Any]]:
    recorder = Recorder(folder, codec, cap_ms=cap_ms)
    pictures = [jpeg(level) for level in (60, 120, 180)]
    for i in range(int(seconds * 1000 / step_ms)):
        if drop and i in drop:
            continue
        recorder.add(i * step_ms, pictures[i % 3])
    return recorder, recorder.close()


def test_a_recording_is_fragments_of_one_second_with_a_still_each_second(tmp_path: Path) -> None:
    recorder, done = _record(tmp_path, 25)
    assert (done["from_ms"], done["to_ms"], done["fragments"]) == (0, 25_000, 25)
    fragments = mp4.read_fragments(tmp_path)
    assert [f.start_ms for f in fragments] == list(range(0, 25_000, 1000))
    assert sorted(p.name for p in tmp_path.glob("chunk-*")) == ["chunk-000001.m4s", "chunk-000002.m4s",
                                                                "chunk-000003.m4s"]
    stills = LogReader(tmp_path / "stills.bin").read(lambda es: es)
    assert [e.t_ms for e, _ in stills] == list(range(0, 25_000, 1000))
    cv2 = pytest.importorskip("cv2")
    import numpy as np

    picture = cv2.imdecode(np.frombuffer(stills[0][1], np.uint8), cv2.IMREAD_COLOR)
    assert picture.shape[1] == 160 and picture.shape[0] == 120
    assert len(LogReader(tmp_path / "summary.bin").entries()) == 250
    for path in tmp_path.iterdir():
        assert os.stat(path).st_mode & 0o777 == 0o600, path


def test_the_cap_drops_the_oldest_chunk_with_its_stills_and_summary_pictures(tmp_path: Path) -> None:
    recorder, done = _record(tmp_path, 45, cap_ms=25_000)
    assert (done["from_ms"], done["to_ms"]) == (20_000, 45_000)
    assert sorted(p.name for p in tmp_path.glob("chunk-*")) == ["chunk-000003.m4s", "chunk-000004.m4s",
                                                                "chunk-000005.m4s"]
    assert mp4.read_fragments(tmp_path)[0].start_ms == 20_000
    assert [e.t_ms for e in recorder.stills.entries][0] == 20_000
    assert recorder.summary.log.entries[0].t_ms >= 20_000
    assert recover(tmp_path) == recording.Span(20_000, 45_000, 25)
    with pytest.raises(mp4.EmptyCut):
        mp4.cut_plain(tmp_path, 0, 5000, tmp_path / "gone.mp4")


def test_a_dropped_first_picture_still_gives_each_second_its_keyframe(tmp_path: Path) -> None:
    _record(tmp_path, 5, drop={10, 30})                     # the first pictures of seconds 1 and 3
    starts = [f.start_ms for f in mp4.read_fragments(tmp_path)]
    assert starts == [0, 1100, 2000, 3100, 4000]
    cut = mp4.cut_plain(tmp_path, 3000, 5000, tmp_path / "part.mp4")
    assert cut.start_ms == 3100                              # the requested second's own keyframe


def test_recover_cuts_the_bytes_after_the_last_listed_fragment(tmp_path: Path) -> None:
    _record(tmp_path, 12)
    chunk = tmp_path / "chunk-000002.m4s"
    whole = chunk.stat().st_size
    with open(chunk, "ab") as out:
        out.write(b"\x00\x00\x01\x00moof" + b"\x07" * 300)    # a fragment written but never listed
    (tmp_path / "chunk-000003.m4s").write_bytes(b"\x00" * 50)    # a chunk no fragment lists
    with open(tmp_path / mp4.INDEX_NAME, "a", encoding="utf-8") as out:
        out.write('{"chunk": "chunk-0000')                    # a torn line
    found = recover(tmp_path)
    assert found == recording.Span(0, 12_000, 12)
    assert chunk.stat().st_size == whole
    assert not (tmp_path / "chunk-000003.m4s").exists()
    assert (tmp_path / mp4.INDEX_NAME).read_text().endswith("}\n")
    assert len(mp4.read_fragments(tmp_path)) == 12
    assert folder_size(tmp_path) == sum(p.stat().st_size for p in tmp_path.iterdir())


def test_a_recording_with_no_readable_picture_keeps_nothing(tmp_path: Path) -> None:
    recorder = Recorder(tmp_path, FAKE)
    for i in range(20):
        recorder.add(i * 100, b"not a picture")
    done = recorder.close()
    assert (done["to_ms"], done["fragments"], done["unreadable"]) == (0, 0, 20)
    assert recover(tmp_path) is None


def _child(cwd: Path) -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-P", "-m", MODULE], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, cwd=cwd, start_new_session=True)


def _events(child: subprocess.Popen) -> list[dict[str, Any]]:
    child.stdin = None                                        # closed by _feed: communicate() only reads
    out, _err = child.communicate(timeout=60)
    return [json.loads(line) for line in out.decode().splitlines() if line.strip()]


def _feed(child: subprocess.Popen, folder: Path, seconds: float, *, codec: Choice = FAKE, end: bool = True) -> None:
    assert child.stdin is not None
    pipe.write_job(child.stdin, {"mode": "record", "folder": str(folder), "codec": codec.job(), "fps": 10,
                                 "cap_ms": 1_800_000})
    pictures = [jpeg(level) for level in (60, 120, 180)]
    for i in range(int(seconds * 10)):
        pipe.write_picture(child.stdin, i * 100, pictures[i % 3])
    if end:
        pipe.write_end(child.stdin)
    child.stdin.close()


@pytest.mark.timeout(120)
def test_the_child_records_at_nice_10_and_says_each_second(tmp_path: Path) -> None:
    folder = tmp_path / "r_000000000001"
    folder.mkdir(mode=0o700)
    child = _child(tmp_path)
    _feed(child, folder, 3.5)
    events = _events(child)
    assert child.returncode == 0
    assert events[0] == {"event": "ready", "version": "fake", "width": 640, "height": 480}
    assert [e["to_ms"] for e in events if e["event"] == "fragment"] == [1000, 2000, 3000, 3500]
    done = events[-1]
    assert done["event"] == "done" and done["to_ms"] == 3500 and done["nice"] >= 10
    cut = mp4.cut_plain(folder, 0, 3500, folder / "part.mp4")
    assert cut.samples == 35 and len(decode(folder / "part.mp4")) == 35


@pytest.mark.timeout(120)
def test_the_end_of_its_stdin_is_the_childs_end_too(tmp_path: Path) -> None:
    """Serve quit or crashed: no end record, and the child still finishes the second it holds."""
    folder = tmp_path / "rec"
    folder.mkdir()
    child = _child(tmp_path)
    _feed(child, folder, 2.5, end=False)
    events = _events(child)
    assert child.returncode == 0 and events[-1]["event"] == "done" and events[-1]["to_ms"] == 2500


@pytest.mark.timeout(120)
def test_a_killed_child_loses_at_most_the_second_it_held(tmp_path: Path) -> None:
    folder = tmp_path / "rec"
    folder.mkdir()
    child = _child(tmp_path)
    assert child.stdin is not None and child.stdout is not None
    pipe.write_job(child.stdin, {"mode": "record", "folder": str(folder), "codec": FAKE.job(), "fps": 10,
                                 "cap_ms": 1_800_000})
    picture = jpeg(90)
    for i in range(95):
        pipe.write_picture(child.stdin, i * 100, picture)
    child.stdin.flush()
    deadline = time.monotonic() + 30
    seen = 0
    while seen < 9 and time.monotonic() < deadline:
        line = child.stdout.readline()
        seen += json.loads(line).get("event") == "fragment" if line else 0
    os.killpg(child.pid, signal.SIGKILL)
    child.wait(10)
    found = recover(folder)
    assert found is not None and found.to_ms == 9000          # 9.5 s fed: the ninth second's fragment is lost
    cut = mp4.cut_plain(folder, 0, 9000, folder / "part.mp4")
    assert len(decode(folder / "part.mp4")) == cut.samples == 90


@pytest.mark.timeout(60)
def test_the_child_refuses_a_folder_another_recorder_holds(tmp_path: Path) -> None:
    folder = tmp_path / "rec"
    folder.mkdir()
    held = lock(folder)
    try:
        child = _child(tmp_path)
        _feed(child, folder, 0.5)
        events = _events(child)
        assert child.returncode == 1 and events[-1]["code"] == "locked"
        assert not (folder / "init.mp4").exists()
    finally:
        assert held is not None
        os.close(held)


@pytest.mark.timeout(120)
def test_the_child_records_with_the_real_codec(tmp_path: Path, openh264_library: Path) -> None:
    from monorobot.video.codec import platform_pin

    pin = platform_pin()
    assert pin is not None
    folder = tmp_path / "rec"
    folder.mkdir()
    child = _child(tmp_path)
    _feed(child, folder, 4, codec=Choice(library=str(openh264_library), sha256=pin.library_sha256))
    events = _events(child)
    assert child.returncode == 0, events
    assert events[0]["event"] == "ready" and events[0]["version"].startswith("2.7")
    starts = [f.start_ms for f in mp4.read_fragments(folder)]
    assert starts == [0, 1000, 2000, 3000]                   # an IDR at the first picture of every second
    mp4.cut_plain(folder, 1000, 3000, folder / "part.mp4")
    assert len(decode(folder / "part.mp4")) >= 15


def test_recover_keeps_a_recording_whose_leading_chunks_the_cap_deleted(tmp_path: Path) -> None:
    """A power cut after the cap deleted the oldest chunk, but before the new index was on disk, leaves it listed."""
    _record(tmp_path, 25)
    (tmp_path / "chunk-000001.m4s").unlink()
    assert recover(tmp_path) == recording.Span(10_000, 25_000, 15)
    assert mp4.read_fragments(tmp_path)[0].start_ms == 10_000
    (tmp_path / "chunk-000003.m4s").unlink()                  # a hole in the middle still ends the list
    assert recover(tmp_path) == recording.Span(10_000, 20_000, 10)


def test_the_cap_makes_its_new_index_durable_before_it_deletes_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    order: list[str] = []
    real_fsync_dir, real_unlink = mp4.fsync_dir, Path.unlink
    monkeypatch.setattr(mp4, "fsync_dir", lambda folder: (order.append("fsync"), real_fsync_dir(folder))[1])

    def unlink(self: Path, *args: Any, **kwargs: Any) -> None:
        if self.name.startswith("chunk-"):
            order.append("unlink")
        real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", unlink)
    _record(tmp_path, 25, cap_ms=15_000)
    assert order[:2] == ["fsync", "unlink"]

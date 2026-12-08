"""``video/mp4.py``: the plain and fragmented writers and the part cutter.

The samples come from the fake encoder, so every picture is gray; frame-exact cuts of real pictures are in
``test_video_openh264.py``.
"""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path
from typing import Any

import pytest

from monorobot.video import mp4
from monorobot.video.fake import FakeEncoder
from monorobot.video.mp4 import (
    EmptyCut,
    Fragment,
    FragmentedWriter,
    PlainWriter,
    Sample,
    cut_plain,
    pick,
    plain_head,
    read_fragments,
    read_recording,
)
from monorobot.video.openh264 import FT_IDR
from tests.unit.video_helpers import STBL, boxes, child, decode, durations, table

pytestmark = pytest.mark.unit

W, H = 320, 240
TICKS = 90                      # media ticks a millisecond


def _feed(writer, times: list[int], *, encoder: FakeEncoder | None = None) -> FakeEncoder:
    """The fake encoder's picture at each of ``times`` (ms), an IDR at the first picture of each whole second."""
    encoder = encoder or FakeEncoder(W, H)
    second = None
    t0 = times[0]
    for ts in times:
        if (ts - t0) // 1000 != second:
            second = (ts - t0) // 1000
            encoder.force_idr()
        kind, nals = encoder.encode(None, ts)
        writer.add(ts, nals, kind == FT_IDR)
    return encoder


def _every(start: int, end: int, step: int = 100, *, but: tuple[int, ...] = ()) -> list[int]:
    return [t for t in range(start, end, step) if t not in but]


def test_a_plain_mp4_has_its_moov_first_and_each_sample_its_own_duration(tmp_path: Path) -> None:
    path = tmp_path / "clip.mp4"
    writer = PlainWriter(path, W, H)
    _feed(writer, _every(0, 2500, but=(1300,)))                   # a dropped picture at 1.3 s
    info = writer.close(2500)
    data = path.read_bytes()
    assert [kind for kind, _, _ in boxes(data)] == ["ftyp", "moov", "mdat"]
    assert data[8:12] == b"isom"
    assert (info.width, info.height, info.duration_ms, info.samples, info.keyframes) == (W, H, 2500, 24, 3)
    expected = [100] * 12 + [200] + [100] * 11                   # the picture before the gap lasts 200 ms
    assert durations(data) == [ms * TICKS for ms in expected]
    assert table(data, "stss") == [(1,), (11,), (20,)]
    assert table(data, "stsc") == [(1, 24, 1)]
    stco = table(data, "stco")
    mdat = next((start, end) for kind, start, end in boxes(data) if kind == "mdat")
    assert stco == [(mdat[0] + 8,)]
    assert sum(size for (size,) in table(data, "stsz")) == mdat[1] - mdat[0] - 8
    mvhd = child(data, ["moov", "mvhd"])
    assert struct.unpack(">II", mvhd[12:20]) == (1000, 2500)     # movie timescale ms, its length
    mdhd = child(data, ["moov", "trak", "mdia", "mdhd"])
    assert struct.unpack(">II", mdhd[12:20]) == (90_000, 2500 * TICKS)
    avcc = child(data, [*STBL, "stsd"])
    assert b"avc1" in avcc and b"avcC" in avcc
    assert os.stat(path).st_mode & 0o777 == 0o600
    frames = decode(path)
    assert len(frames) == 24 and frames[0].shape == (H, W, 3)


def test_the_last_sample_lasts_until_the_end_it_is_given(tmp_path: Path) -> None:
    """The last picture received plus one interval, not a fixed 100 ms after the last one encoded."""
    path = tmp_path / "clip.mp4"
    writer = PlainWriter(path, W, H)
    _feed(writer, _every(0, 600))                                  # 0 to 500 encoded; 600 to 900 skipped
    info = writer.close(1000)                                      # the last picture received was at 900
    assert info.duration_ms == 1000
    assert durations(path.read_bytes())[-1] == 500 * TICKS
    without = PlainWriter(tmp_path / "b.mp4", W, H)
    _feed(without, _every(0, 600))
    assert without.close().duration_ms == 600                      # no end given: one interval after the last


def test_pictures_before_the_first_keyframe_or_out_of_order_are_dropped(tmp_path: Path) -> None:
    encoder = FakeEncoder(W, H)
    encoder.encode(None, 0)                                         # the IDR, not handed over
    writer = PlainWriter(tmp_path / "clip.mp4", W, H)
    kind, nals = encoder.encode(None, 100)
    assert not writer.add(100, nals, kind == FT_IDR)               # a P picture with no keyframe before it
    encoder.force_idr()
    kind, nals = encoder.encode(None, 200)
    assert writer.add(200, nals, True)
    kind, nals = encoder.encode(None, 300)
    assert writer.add(300, nals, False)
    assert not writer.add(300, nals, False)                        # the same time again
    assert not writer.add(250, nals, False)                        # an earlier time
    info = writer.close(400)
    assert (info.samples, info.duration_ms) == (2, 200)            # time 0 is the first keyframe's


def test_no_keyframe_writes_no_file(tmp_path: Path) -> None:
    writer = PlainWriter(tmp_path / "clip.mp4", W, H)
    with pytest.raises(EmptyCut):
        writer.close(100)
    assert not (tmp_path / "clip.mp4").exists()


def test_parameter_sets_that_change_are_counted(tmp_path: Path) -> None:
    writer = PlainWriter(tmp_path / "clip.mp4", W, H)
    _feed(writer, _every(0, 1000))
    other = FakeEncoder(W + 16, H)                                  # another size: another SPS
    other.force_idr()
    _kind, nals = other.encode(None, 1000)
    writer.add(1000, nals, True)
    assert writer.close(1100).sps_changes == 1


def test_a_file_past_4_gib_gets_64_bit_offsets_and_mdat() -> None:
    samples = [Sample(2**31, 9000, True), Sample(2**31, 9000, False), Sample(2**31, 9000, False)]
    stsd = mp4.stsd(W, H, b"\x67\x42\xc0\x1e", b"\x68\xce")
    head, duration_ms = plain_head(W, H, stsd, samples, [3])
    assert duration_ms == 300
    kinds = [kind for kind, _, _ in boxes(head[:-16])]
    assert kinds == ["ftyp", "moov"]
    assert b"co64" in head and b"stco" not in head
    assert head[-16:-8] == struct.pack(">I4s", 1, b"mdat")         # a 64-bit size follows
    assert struct.unpack(">Q", head[-8:])[0] == 3 * 2**31 + 16


def _record(folder: Path, times: list[int], *, close_at: int | None = None) -> FragmentedWriter:
    folder.mkdir(parents=True, exist_ok=True)
    writer = FragmentedWriter(folder, W, H)
    _feed(writer, times)
    if close_at is not None:
        writer.close(close_at)
    return writer


def test_a_recording_is_an_init_segment_ten_second_chunks_and_a_listed_fragment_per_second(tmp_path: Path) -> None:
    folder = tmp_path / "rec"
    seen: list[Fragment] = []
    folder.mkdir()
    writer = FragmentedWriter(folder, W, H, on_fragment=seen.append)
    _feed(writer, _every(0, 25_000))
    info = writer.close(25_000)
    assert (info.samples, info.keyframes, info.duration_ms) == (250, 25, 25_000)
    names = sorted(p.name for p in folder.iterdir())
    assert names == ["chunk-000001.m4s", "chunk-000002.m4s", "chunk-000003.m4s", "fragments.jsonl", "init.mp4"]
    for name in names:
        assert os.stat(folder / name).st_mode & 0o777 == 0o600
    init = (folder / "init.mp4").read_bytes()
    assert [kind for kind, _, _ in boxes(init)] == ["ftyp", "moov"]
    assert b"mvex" in init and b"trex" in init and b"avcC" in init
    fragments = read_fragments(folder)
    assert fragments == seen and len(fragments) == 25
    assert [f.start_ms for f in fragments] == list(range(0, 25_000, 1000))
    assert [f.chunk for f in fragments[9:11]] == ["chunk-000001.m4s", "chunk-000002.m4s"]
    for fragment in fragments:
        assert fragment.base == fragment.start_ms * TICKS and len(fragment.samples) == 10
        assert [s.key for s in fragment.samples] == [True] + [False] * 9
        with (folder / fragment.chunk).open("rb") as chunk:
            chunk.seek(fragment.offset)
            data = chunk.read(fragment.size)
        assert [kind for kind, _, _ in boxes(data)] == ["moof", "mdat"]
        tfdt = child(data, ["moof", "traf", "tfdt"])
        assert struct.unpack(">Q", tfdt[4:12])[0] == fragment.base
    whole = tmp_path / "whole.mp4"
    whole.write_bytes(init + b"".join((folder / n).read_bytes() for n in names if n.startswith("chunk")))
    assert len(decode(whole)) == 250


def test_a_second_still_in_memory_is_not_listed_and_a_crash_keeps_the_rest(tmp_path: Path) -> None:
    folder = tmp_path / "rec"
    writer = _record(folder, _every(0, 2500))             # never closed: as if killed at 2.5 s
    fragments = read_fragments(folder)
    assert [f.start_ms for f in fragments] == [0, 1000]   # 2.0 s to 2.4 s waits for the next keyframe
    assert writer.info.duration_ms == 2000
    part = tmp_path / "part.mp4"
    cut = cut_plain(folder, 0, 10_000, part)
    assert (cut.start_ms, cut.duration_ms, cut.samples) == (0, 2000, 20)
    assert len(decode(part)) == 20


def test_a_torn_or_broken_last_line_ends_the_list(tmp_path: Path) -> None:
    folder = tmp_path / "rec"
    _record(folder, _every(0, 5000), close_at=5000)
    index = folder / "fragments.jsonl"
    lines = index.read_text().splitlines()
    index.write_text("\n".join(lines[:3]) + "\n" + lines[3][: len(lines[3]) // 2])
    assert [f.start_ms for f in read_fragments(folder)] == [0, 1000, 2000]
    bad = json.loads(lines[3])
    bad["size"] += 1                                       # sizes that don't add up
    index.write_text("\n".join([*lines[:3], json.dumps(bad), lines[4]]) + "\n")
    assert len(read_fragments(folder)) == 3
    index.write_text("\n".join([lines[0], lines[2], lines[1]]) + "\n")      # out of order
    assert len(read_fragments(folder)) == 2
    (folder / "fragments.jsonl").unlink()
    assert read_fragments(folder) == []


def test_a_late_first_picture_makes_a_late_keyframe(tmp_path: Path) -> None:
    folder = tmp_path / "rec"
    _record(folder, _every(0, 6000, but=(3000, 3100)), close_at=6000)
    assert [f.start_ms for f in read_fragments(folder)] == [0, 1000, 2000, 3200, 4000, 5000]


def _fragments(starts: list[int], end: int) -> list[Fragment]:
    """Listed fragments starting at ``starts``, 100 ms samples up to the next start (``end`` for the last)."""
    out = []
    for i, start in enumerate(starts):
        until = starts[i + 1] if i + 1 < len(starts) else end
        count = (until - start) // 100
        samples = tuple(Sample(10, 100 * TICKS, n == 0) for n in range(count))
        out.append(Fragment(f"chunk-{start // 10000 + 1:06d}.m4s", 0, 100 + 8 + 10 * count, 100, start,
                            start * TICKS, samples))
    return out


def test_a_part_starts_at_the_keyframe_of_the_second_asked_for_even_when_it_came_late() -> None:
    fragments = _fragments([0, 1000, 2000, 3200, 4000, 5000], 6000)
    assert pick(fragments, 3000, 5000)[0][0].start_ms == 3200
    assert pick(fragments, 2000, 5000)[0][0].start_ms == 2000
    assert pick(fragments, 3500, 5000)[0][0].start_ms == 4000           # the first keyframe in [3.5 s, 4.5 s)


def test_without_a_keyframe_in_that_second_it_starts_at_the_nearest_earlier_one() -> None:
    fragments = _fragments([0, 1000, 2000, 5000], 6000)                 # nothing listed from 3 s to 4.9 s
    assert pick(fragments, 3000, 6000)[0][0].start_ms == 2000
    assert pick(fragments, 9000, 12_000)[0][0].start_ms == 5000         # past the end: the last one
    with pytest.raises(EmptyCut):
        pick(fragments[3:], 1000, 4000)                                 # nothing at or before 1 s


def test_a_part_ends_with_the_last_picture_before_to_ms_and_never_past_what_is_kept() -> None:
    fragments = _fragments([0, 1000, 2000, 3000], 4000)
    picked = pick(fragments, 1000, 2250)
    assert [(f.start_ms, count) for f, count in picked] == [(1000, 10), (2000, 3)]     # 2.0, 2.1, 2.2 s
    picked = pick(fragments, 1000, 60_000)                               # "now" during a run: all on disk
    assert [(f.start_ms, count) for f, count in picked] == [(1000, 10), (2000, 10), (3000, 10)]
    with pytest.raises(EmptyCut):
        pick(fragments, 0, 0)


def test_a_cut_is_a_byte_copy_of_its_samples_as_a_plain_mp4(tmp_path: Path) -> None:
    folder = tmp_path / "rec"
    _record(folder, _every(0, 12_000), close_at=12_000)
    part = tmp_path / "part.mp4"
    heard: list[tuple[int, int]] = []
    cut = cut_plain(folder, 3000, 7500, part, on_bytes=lambda done, total: heard.append((done, total)))
    assert (cut.start_ms, cut.duration_ms, cut.samples) == (3000, 4500, 45)
    data = part.read_bytes()
    assert [kind for kind, _, _ in boxes(data)] == ["ftyp", "moov", "mdat"]
    assert table(data, "stss") == [(1,), (11,), (21,), (31,), (41,)]
    assert table(data, "stsc") == [(1, 10, 1), (5, 5, 1)]               # a chunk per fragment, the last one cut
    recording = read_recording(folder)
    expected = b""
    for fragment, count in pick(recording.fragments, 3000, 7500):
        with (folder / fragment.chunk).open("rb") as chunk:
            chunk.seek(fragment.offset + fragment.moof + 8)
            expected += chunk.read(sum(s.size for s in fragment.samples[:count]))
    mdat = next((start, end) for kind, start, end in boxes(data) if kind == "mdat")
    assert data[mdat[0] + 8:mdat[1]] == expected
    assert heard[-1] == (len(expected), len(expected)) and len(heard) == 5
    assert os.stat(part).st_mode & 0o777 == 0o600
    assert len(decode(part)) == 45


def test_a_chunk_shorter_than_its_listed_fragment_is_refused(tmp_path: Path) -> None:
    folder = tmp_path / "rec"
    _record(folder, _every(0, 3000), close_at=3000)
    chunk = folder / "chunk-000001.m4s"
    chunk.write_bytes(chunk.read_bytes()[:-10])
    with pytest.raises(EmptyCut):
        cut_plain(folder, 0, 3000, tmp_path / "part.mp4")


def test_an_aborted_recording_keeps_what_it_listed(tmp_path: Path) -> None:
    folder = tmp_path / "rec"
    writer = _record(folder, _every(0, 1500))
    writer.abort()
    assert [f.start_ms for f in read_fragments(folder)] == [0]      # 1.0 s to 1.4 s was in memory: dropped
    assert writer._chunk is None and writer._index is None
    plain = PlainWriter(tmp_path / "clip.mp4", W, H)
    _feed(plain, _every(0, 500))
    plain.abort()
    with pytest.raises(EmptyCut):
        plain.close(500)
    assert not (tmp_path / "clip.mp4").exists()


@pytest.mark.parametrize(("field", "value"), [
    ("chunk", "../init.mp4"), ("chunk", "chunk-1.m4s"), ("chunk", "chunk-000001.m4s/x"), ("offset", -1),
    ("size", -8), ("moof", "100"), ("start_ms", 1.5), ("base", True), ("samples", [[10, 0, 1]]),
    ("samples", [[-10, 9000, 1]]), ("samples", [[10, 9000, 2]]), ("samples", []),
])
def test_a_fragment_line_this_writer_couldnt_have_written_is_refused(field: str, value: Any) -> None:
    good = {"chunk": "chunk-000001.m4s", "offset": 0, "size": 118, "moof": 100, "start_ms": 0, "base": 0,
            "samples": [[10, 9000, 1]]}
    assert Fragment.parse(json.dumps(good)).size == 118
    with pytest.raises(ValueError):
        Fragment.parse(json.dumps({**good, field: value}))

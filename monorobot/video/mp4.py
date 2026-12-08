"""MP4 of our own: a fragmented writer for recordings, a plain writer for saved clips, and the part cutter.

Writers take ``add(ts_ms, nals, key)`` per picture and drop pictures before the first keyframe. SPS and PPS come
from the first keyframe: OpenH264 runs with ``CONSTANT_ID``, so one pair describes the whole video. Each sample
lasts until the next picture, so a skipped picture lengthens the one before and the video plays in real time.
A reader trusts only the fragments ``fragments.jsonl`` lists, and a fragment is listed only once written.
"""

from __future__ import annotations

import json
import os
import re
import struct
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

TIMESCALE = 90_000                    # media ticks a second
TICKS_PER_MS = TIMESCALE // 1000
MOVIE_TIMESCALE = 1000                # movie ticks a second: ms
CHUNK_S = 10                          # a recording's chunk file holds the fragments of this many seconds
KEY_FLAGS = 0x02000000                # sample_depends_on 2: an I picture
NON_KEY_FLAGS = 0x01010000            # sample_depends_on 1, sample_is_non_sync_sample
INIT_NAME = "init.mp4"
INDEX_NAME = "fragments.jsonl"
U32_MAX = 0xFFFFFFFF
CHUNK_NAME = re.compile(r"chunk-\d{6}\.m4s")
_MATRIX = struct.pack(">9I", 0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x40000000)
NAL_SEI, NAL_SPS, NAL_PPS, NAL_AUD = 6, 7, 8, 9


class EmptyCut(ValueError):
    """A cut that holds no picture: nothing of the recording starts before ``to_ms``."""


def box(kind: bytes, *parts: bytes) -> bytes:
    payload = b"".join(parts)
    return struct.pack(">I4s", 8 + len(payload), kind) + payload


def full_box(kind: bytes, version: int, flags: int, *parts: bytes) -> bytes:
    return box(kind, bytes([version]) + flags.to_bytes(3, "big"), *parts)


def mdat_header(payload_size: int) -> bytes:
    """An ``mdat`` box's header for ``payload_size`` bytes: 8 bytes, or 16 with a 64-bit size past 4 GiB."""
    if payload_size + 8 <= U32_MAX:
        return struct.pack(">I4s", payload_size + 8, b"mdat")
    return struct.pack(">I4sQ", 1, b"mdat", payload_size + 16)


def avcc(sps: bytes, pps: bytes) -> bytes:
    """The ``avcC`` box: profile, compatibility and level from the SPS, 4-byte NAL lengths, one SPS and one PPS."""
    return box(b"avcC", bytes([1, sps[1], sps[2], sps[3], 0xFF, 0xE1]), struct.pack(">H", len(sps)), sps,
               bytes([1]), struct.pack(">H", len(pps)), pps)


def stsd(width: int, height: int, sps: bytes, pps: bytes) -> bytes:
    avc1 = box(b"avc1", b"\x00" * 6, struct.pack(">H", 1), b"\x00" * 16, struct.pack(">HH", width, height),
               struct.pack(">II", 0x00480000, 0x00480000), b"\x00" * 4, struct.pack(">H", 1), b"\x00" * 32,
               struct.pack(">Hh", 0x18, -1), avcc(sps, pps))
    return full_box(b"stsd", 0, 0, struct.pack(">I", 1), avc1)


def ftyp(fragmented: bool) -> bytes:
    brands = (b"isom", b"iso5", b"iso6", b"avc1", b"mp41") if fragmented else (b"isom", b"iso2", b"avc1", b"mp41")
    return box(b"ftyp", b"isom", struct.pack(">I", 512), *brands)


def mvhd(duration_ms: int) -> bytes:
    return full_box(b"mvhd", 0, 0, struct.pack(">IIII", 0, 0, MOVIE_TIMESCALE, duration_ms),
                    struct.pack(">IH", 0x10000, 0x100), b"\x00" * 10, _MATRIX, b"\x00" * 24, struct.pack(">I", 2))


def trak(
    width: int, height: int, duration_ms: int, duration_ticks: int, stsd_box: bytes, tables: Iterable[bytes],
) -> bytes:
    tkhd = full_box(b"tkhd", 0, 3, struct.pack(">IIIII", 0, 0, 1, 0, duration_ms), b"\x00" * 8,
                    struct.pack(">hhhH", 0, 0, 0, 0), _MATRIX, struct.pack(">II", width << 16, height << 16))
    mdhd = full_box(b"mdhd", 0, 0, struct.pack(">IIII", 0, 0, TIMESCALE, duration_ticks), struct.pack(">HH", 0x55C4, 0))
    hdlr = full_box(b"hdlr", 0, 0, b"\x00" * 4, b"vide", b"\x00" * 12, b"VideoHandler\x00")
    vmhd = full_box(b"vmhd", 0, 1, b"\x00" * 8)
    dinf = box(b"dinf", full_box(b"dref", 0, 0, struct.pack(">I", 1), full_box(b"url ", 0, 1)))
    stbl = box(b"stbl", stsd_box, *tables)
    return box(b"trak", tkhd, box(b"mdia", mdhd, hdlr, box(b"minf", vmhd, dinf, stbl)))


def find_box(data: bytes, path: Sequence[bytes]) -> bytes:
    """The box at ``path`` (outermost first) inside ``data``, header included. Raises ``KeyError``."""
    start, end = 0, len(data)
    for depth, wanted in enumerate(path):
        found: tuple[int, int] | None = None
        pos = start
        while pos + 8 <= end:
            size, kind = struct.unpack(">I4s", data[pos:pos + 8])
            if size < 8 or pos + size > end:
                raise KeyError(f"a broken box at {pos}")
            if kind == wanted:
                found = (pos, pos + size)
                break
            pos += size
        if found is None:
            raise KeyError(wanted.decode("ascii", "replace"))
        if depth == len(path) - 1:
            return data[found[0]:found[1]]
        start, end = found[0] + 8, found[1]
    raise KeyError("an empty path")


def split_nals(nals: Iterable[bytes]) -> tuple[bytes | None, bytes | None, bytes]:
    """``(sps, pps, sample)``: the other NAL units become one sample with 4-byte lengths, dropping AUD and SEI."""
    sps = pps = None
    out = []
    for unit in nals:
        if not unit:
            continue
        kind = unit[0] & 0x1F
        if kind == NAL_SPS:
            sps = unit
        elif kind == NAL_PPS:
            pps = unit
        elif kind in (NAL_SEI, NAL_AUD):
            continue
        else:
            out.append(struct.pack(">I", len(unit)) + unit)
    return sps, pps, b"".join(out)


@dataclass(frozen=True)
class Sample:
    """One picture in a file: its size in bytes, its duration in media ticks and whether it is a keyframe."""

    size: int
    duration: int
    key: bool


@dataclass
class _Pending:
    ts_ms: int
    data: bytes
    key: bool


def _ticks(ms: int) -> int:
    return ms * TICKS_PER_MS


def _durations(pending: Sequence[_Pending], next_ms: int) -> list[Sample]:
    samples = []
    for i, picture in enumerate(pending):
        until = pending[i + 1].ts_ms if i + 1 < len(pending) else next_ms
        samples.append(Sample(len(picture.data), max(1, _ticks(until - picture.ts_ms)), picture.key))
    return samples


@dataclass
class VideoInfo:
    width: int
    height: int
    duration_ms: int = 0
    samples: int = 0
    keyframes: int = 0
    bytes: int = 0
    sps_changes: int = 0


class _Writer:
    def __init__(self, width: int, height: int, t0_ms: int | None = None) -> None:
        self.width, self.height = width, height
        self.sps: bytes | None = None
        self.pps: bytes | None = None
        self.t0_ms = t0_ms
        self.sps_changes = 0
        self.last_ts_ms: int | None = None

    def _accept(self, ts_ms: int, nals: Iterable[bytes], key: bool) -> bytes | None:
        sps, pps, data = split_nals(nals)
        if sps is not None and pps is not None:
            if self.sps is None:
                self.sps, self.pps = sps, pps
            elif (sps, pps) != (self.sps, self.pps):
                self.sps_changes += 1
        if self.sps is None or not data:
            return None                         # no keyframe with its SPS and PPS yet, or nothing to keep
        if self.last_ts_ms is None:
            if not key:
                return None
            if self.t0_ms is None:
                self.t0_ms = ts_ms
        elif ts_ms <= self.last_ts_ms:
            return None                         # times only grow: a picture out of order is dropped
        self.last_ts_ms = ts_ms
        return data

    def _end_ms(self, end_ms: int | None, interval_ms: int) -> int:
        last = self.last_ts_ms if self.last_ts_ms is not None else 0
        return max(end_ms if end_ms is not None else last + interval_ms, last + 1)


def _stts(samples: Sequence[Sample]) -> bytes:
    runs: list[list[int]] = []
    for sample in samples:
        if runs and runs[-1][1] == sample.duration:
            runs[-1][0] += 1
        else:
            runs.append([1, sample.duration])
    return full_box(b"stts", 0, 0, struct.pack(">I", len(runs)), b"".join(struct.pack(">II", c, d) for c, d in runs))


def _stsc(per_chunk: Sequence[int]) -> bytes:
    entries: list[tuple[int, int]] = []
    for index, count in enumerate(per_chunk):
        if not entries or entries[-1][1] != count:
            entries.append((index + 1, count))
    return full_box(b"stsc", 0, 0, struct.pack(">I", len(entries)),
                    b"".join(struct.pack(">III", first, count, 1) for first, count in entries))


def _chunk_offsets(offsets: Sequence[int], wide: bool) -> bytes:
    if wide:
        return full_box(b"co64", 0, 0, struct.pack(">I", len(offsets)), b"".join(struct.pack(">Q", o) for o in offsets))
    return full_box(b"stco", 0, 0, struct.pack(">I", len(offsets)), b"".join(struct.pack(">I", o) for o in offsets))


def plain_head(
    width: int, height: int, stsd_box: bytes, samples: Sequence[Sample], per_chunk: Sequence[int],
) -> tuple[bytes, int]:
    """``(ftyp + moov + mdat header, length in ms)`` for a plain MP4 whose sample chunks follow in order."""
    ticks = sum(sample.duration for sample in samples)
    duration_ms = round(ticks / TICKS_PER_MS)
    sync = [i + 1 for i, sample in enumerate(samples) if sample.key]
    sizes = [sample.size for sample in samples]
    payload = sum(sizes)
    head = ftyp(False)
    wide = False

    def moov(offsets: Sequence[int]) -> bytes:
        tables = [
            _stts(samples),
            full_box(b"stss", 0, 0, struct.pack(">I", len(sync)), b"".join(struct.pack(">I", s) for s in sync)),
            _stsc(per_chunk),
            full_box(b"stsz", 0, 0, struct.pack(">II", 0, len(sizes)), b"".join(struct.pack(">I", s) for s in sizes)),
            _chunk_offsets(offsets, wide),
        ]
        return box(b"moov", mvhd(duration_ms), trak(width, height, duration_ms, ticks, stsd_box, tables))

    for wide in (False, True):
        mdat = mdat_header(payload)
        start = len(head) + len(moov([0] * len(per_chunk))) + len(mdat)
        if wide or start + payload <= U32_MAX:
            break
    offsets = []
    pos = start
    index = 0
    for count in per_chunk:
        offsets.append(pos)
        pos += sum(sizes[index:index + count])
        index += count
    return head + moov(offsets) + mdat, duration_ms


def _open_new(path: Path, *, append: bool = False) -> BinaryIO:
    flags = os.O_WRONLY | os.O_CREAT | (os.O_APPEND if append else os.O_TRUNC) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags, 0o600)
    try:
        if os.fstat(fd).st_mode & 0o077:
            os.fchmod(fd, 0o600)
    except OSError:
        pass
    return os.fdopen(fd, "ab" if append else "wb")


def fsync_dir(folder: Path) -> None:
    """Best effort: some file systems refuse to fsync a folder."""
    try:
        fd = os.open(folder, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


class PlainWriter(_Writer):
    """A plain MP4 at ``path``, ``moov`` first, written at ``close``. Its samples wait in memory."""

    def __init__(self, path: Path, width: int, height: int, *, t0_ms: int | None = None) -> None:
        super().__init__(width, height, t0_ms)
        self.path = Path(path)
        self._pending: list[_Pending] = []

    def add(self, ts_ms: int, nals: Iterable[bytes], key: bool) -> bool:
        data = self._accept(ts_ms, nals, key)
        if data is None:
            return False
        self._pending.append(_Pending(ts_ms, data, key))
        return True

    def close(self, end_ms: int | None = None, *, interval_ms: int = 100) -> VideoInfo:
        info = VideoInfo(self.width, self.height, sps_changes=self.sps_changes)
        if not self._pending or self.sps is None or self.pps is None:
            raise EmptyCut("no keyframe was encoded, so there is no video to write")
        samples = _durations(self._pending, self._end_ms(end_ms, interval_ms))
        head, duration_ms = plain_head(self.width, self.height, stsd(self.width, self.height, self.sps, self.pps),
                                       samples, [len(samples)])
        with _open_new(self.path) as out:
            out.write(head)
            for picture in self._pending:
                out.write(picture.data)
            out.flush()
            os.fsync(out.fileno())
        info.duration_ms = duration_ms
        info.samples = len(samples)
        info.keyframes = sum(1 for sample in samples if sample.key)
        info.bytes = self.path.stat().st_size
        self._pending = []
        return info

    def abort(self) -> None:
        self._pending = []


def moof(sequence: int, base_ticks: int, samples: Sequence[Sample]) -> bytes:
    """A fragment's ``moof``: its ``trun`` data offset points just past this ``moof`` and its ``mdat`` header."""
    def build(data_offset: int) -> bytes:
        trun = full_box(b"trun", 0, 0x000701, struct.pack(">Ii", len(samples), data_offset),
                        b"".join(struct.pack(">III", s.duration, s.size, KEY_FLAGS if s.key else NON_KEY_FLAGS)
                                 for s in samples))
        traf = box(b"traf", full_box(b"tfhd", 0, 0x020000, struct.pack(">I", 1)),
                   full_box(b"tfdt", 1, 0, struct.pack(">Q", base_ticks)), trun)
        return box(b"moof", full_box(b"mfhd", 0, 0, struct.pack(">I", sequence)), traf)
    return build(len(build(0)) + 8)


def init_segment(width: int, height: int, sps: bytes, pps: bytes) -> bytes:
    empty = [full_box(b"stts", 0, 0, b"\x00" * 4), full_box(b"stsc", 0, 0, b"\x00" * 4),
             full_box(b"stsz", 0, 0, b"\x00" * 8), full_box(b"stco", 0, 0, b"\x00" * 4)]
    mvex = box(b"mvex", full_box(b"trex", 0, 0, struct.pack(">IIIII", 1, 1, 0, 0, 0)))
    return ftyp(True) + box(b"moov", mvhd(0), trak(width, height, 0, 0, stsd(width, height, sps, pps), empty), mvex)


def chunk_name(start_ms: int, chunk_s: int = CHUNK_S) -> str:
    return f"chunk-{start_ms // (chunk_s * 1000) + 1:06d}.m4s"


@dataclass(frozen=True)
class Fragment:
    """One line of ``fragments.jsonl``: where a fragment is, when it starts and its samples."""

    chunk: str
    offset: int
    size: int
    moof: int
    start_ms: int
    base: int
    samples: tuple[Sample, ...]

    @property
    def end_ms(self) -> int:
        return self.start_ms + round(sum(s.duration for s in self.samples) / TICKS_PER_MS)

    def line(self) -> str:
        return json.dumps({
            "chunk": self.chunk, "offset": self.offset, "size": self.size, "moof": self.moof,
            "start_ms": self.start_ms, "base": self.base,
            "samples": [[s.size, s.duration, int(s.key)] for s in self.samples],
        }, separators=(",", ":"))

    @classmethod
    def parse(cls, text: str) -> Fragment:
        """Raises ``ValueError`` for a line this writer could not have written."""
        data = json.loads(text)
        samples = tuple(Sample(_whole(size), _whole(duration), _flag(key)) for size, duration, key in data["samples"])
        fragment = cls(str(data["chunk"]), _whole(data["offset"]), _whole(data["size"]), _whole(data["moof"]),
                       _whole(data["start_ms"]), _whole(data["base"]), samples)
        if not CHUNK_NAME.fullmatch(fragment.chunk) or not samples or any(s.duration < 1 for s in samples):
            raise ValueError("a fragment line this writer couldn't have written")
        if fragment.size != fragment.moof + 8 + sum(s.size for s in samples):
            raise ValueError("a fragment line that doesn't add up")
        return fragment


def _whole(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{value!r} isn't a whole number of at least 0")
    return value


def _flag(value: Any) -> bool:
    if value not in (0, 1) or isinstance(value, float):
        raise ValueError(f"{value!r} isn't a key flag")
    return bool(value)


class FragmentedWriter(_Writer):
    """A recording in ``folder``: ``init.mp4``, the chunk files and ``fragments.jsonl``. One fragment per keyframe."""

    def __init__(
        self, folder: Path, width: int, height: int, *, t0_ms: int | None = None, chunk_s: int = CHUNK_S,
        fsync: bool = False, on_fragment: Callable[[Fragment], None] | None = None,
    ) -> None:
        super().__init__(width, height, t0_ms)
        self.folder = Path(folder)
        self.chunk_s = chunk_s
        self.fsync = fsync
        self.on_fragment = on_fragment
        self._pending: list[_Pending] = []
        self._sequence = 0
        self._chunk_name: str | None = None
        self._chunk: BinaryIO | None = None
        self._index: BinaryIO | None = None
        self.info = VideoInfo(width, height)

    def add(self, ts_ms: int, nals: Iterable[bytes], key: bool) -> bool:
        """A keyframe first writes the fragment before it. True when the picture is kept."""
        data = self._accept(ts_ms, nals, key)
        if data is None:
            return False
        if self._index is None:
            self._start()
        if key and self._pending:
            self._flush(ts_ms)
        self._pending.append(_Pending(ts_ms, data, key))
        return True

    def _start(self) -> None:
        assert self.sps is not None and self.pps is not None
        with _open_new(self.folder / INIT_NAME) as out:
            out.write(init_segment(self.width, self.height, self.sps, self.pps))
        self._index = _open_new(self.folder / INDEX_NAME, append=True)

    def _flush(self, next_ms: int) -> None:
        assert self.t0_ms is not None and self._index is not None
        pending, self._pending = self._pending, []
        samples = _durations(pending, next_ms)
        start_ms = pending[0].ts_ms - self.t0_ms
        base = _ticks(start_ms)
        self._sequence += 1
        head = moof(self._sequence, base, samples)
        payload = b"".join(picture.data for picture in pending)
        data = head + mdat_header(len(payload)) + payload
        name = chunk_name(start_ms, self.chunk_s)
        if name != self._chunk_name:
            if self._chunk is not None:
                self._chunk.close()
            self._chunk_name = name
            self._chunk = _open_new(self.folder / name, append=True)
        assert self._chunk is not None
        offset = self._chunk.tell()
        self._chunk.write(data)
        self._chunk.flush()
        if self.fsync:
            os.fsync(self._chunk.fileno())
        fragment = Fragment(name, offset, len(data), len(head), start_ms, base, tuple(samples))
        self._index.write((fragment.line() + "\n").encode("utf-8"))
        self._index.flush()
        if self.fsync:
            os.fsync(self._index.fileno())
        self.info.samples += len(samples)
        self.info.keyframes += sum(1 for sample in samples if sample.key)
        self.info.bytes += len(data)
        self.info.duration_ms = start_ms + round(sum(s.duration for s in samples) / TICKS_PER_MS)
        if self.on_fragment is not None:
            self.on_fragment(fragment)

    def abort(self) -> None:
        """Close the files, dropping the second still in memory: the fragments listed so far stay readable."""
        self._pending = []
        for handle in (self._chunk, self._index):
            if handle is not None:
                handle.close()
        self._chunk = self._index = None

    def rewrite_index(self, fragments: Sequence[Fragment]) -> None:
        """Rewrite ``fragments.jsonl`` listing only ``fragments``, renamed over the old one so a reader sees one list
        or the other."""
        if self._index is None:
            return
        self._index.close()
        self._index = None
        index = self.folder / INDEX_NAME
        tmp = self.folder / f".{INDEX_NAME}.tmp"
        with _open_new(tmp) as out:
            out.write("".join(fragment.line() + "\n" for fragment in fragments).encode("utf-8"))
            out.flush()
            if self.fsync:
                os.fsync(out.fileno())
        os.replace(tmp, index)
        if self.fsync:
            fsync_dir(self.folder)                  # durable before the cap deletes the chunks it no longer lists
        self._index = _open_new(index, append=True)

    @property
    def chunk(self) -> str | None:
        return self._chunk_name

    def close(self, end_ms: int | None = None, *, interval_ms: int = 100) -> VideoInfo:
        try:
            if self._pending:
                self._flush(self._end_ms(end_ms, interval_ms))
        finally:
            for handle in (self._chunk, self._index):
                if handle is not None:
                    handle.close()
            self._chunk = self._index = None
        self.info.sps_changes = self.sps_changes
        return self.info


@dataclass
class Recording:
    width: int
    height: int
    stsd: bytes
    fragments: list[Fragment] = field(default_factory=list)


def read_fragments(folder: Path) -> list[Fragment]:
    """The fragments ``fragments.jsonl`` lists, in order. A torn or broken line ends the list."""
    try:
        text = (Path(folder) / INDEX_NAME).read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    fragments: list[Fragment] = []
    for line in text.split("\n"):
        if not line.strip():
            continue
        try:
            fragment = Fragment.parse(line)
        except (ValueError, KeyError, TypeError):
            break
        if fragments and fragment.start_ms <= fragments[-1].start_ms:
            break
        fragments.append(fragment)
    return fragments


def read_recording(folder: Path) -> Recording:
    init = (Path(folder) / INIT_NAME).read_bytes()
    stsd_box = find_box(init, (b"moov", b"trak", b"mdia", b"minf", b"stbl", b"stsd"))
    tkhd = find_box(init, (b"moov", b"trak", b"tkhd"))
    width, height = struct.unpack(">II", tkhd[-8:])
    return Recording(width >> 16, height >> 16, stsd_box, read_fragments(folder))


def pick(fragments: Sequence[Fragment], from_ms: int, to_ms: int) -> list[tuple[Fragment, int]]:
    """``[(fragment, how many of its samples)]`` for a part from ``from_ms`` to ``to_ms``; ``EmptyCut`` when none.

    It starts at the first fragment that starts in ``[from_ms, from_ms + 1000)``, since a dropped first picture
    makes a second's keyframe up to 200 ms late, else at the nearest one before ``from_ms``. It ends with the
    last picture that starts before ``to_ms``.
    """
    own = next((i for i, f in enumerate(fragments) if from_ms <= f.start_ms < from_ms + 1000), None)
    if own is None:
        own = max((i for i, f in enumerate(fragments) if f.start_ms < from_ms), default=None)
    if own is None:
        raise EmptyCut(f"no keyframe at or before {from_ms} ms")
    picked: list[tuple[Fragment, int]] = []
    for fragment in fragments[own:]:
        if fragment.start_ms >= to_ms:
            break
        at = fragment.start_ms * TICKS_PER_MS
        count = 0
        for sample in fragment.samples:
            if at >= to_ms * TICKS_PER_MS:
                break
            count += 1
            at += sample.duration
        picked.append((fragment, count))
    if not picked:
        raise EmptyCut(f"nothing starts between {from_ms} and {to_ms} ms")
    return picked


@dataclass(frozen=True)
class Cut:
    start_ms: int
    duration_ms: int
    samples: int
    bytes: int


def cut_plain(
    folder: Path, from_ms: int, to_ms: int, out_path: Path, *, recording: Recording | None = None,
    on_bytes: Callable[[int, int], None] | None = None,
) -> Cut:
    """A part of the recording in ``folder`` as a plain MP4 at ``out_path``: a byte copy of its samples.

    ``on_bytes(done, total)`` may raise to cancel.
    """
    found = recording or read_recording(folder)
    picked = pick(found.fragments, from_ms, to_ms)
    samples = [sample for fragment, count in picked for sample in fragment.samples[:count]]
    head, duration_ms = plain_head(found.width, found.height, found.stsd, samples, [count for _, count in picked])
    total = sum(sample.size for sample in samples)
    done = 0
    with _open_new(Path(out_path)) as out:
        out.write(head)
        for fragment, count in picked:
            size = sum(sample.size for sample in fragment.samples[:count])
            with (Path(folder) / fragment.chunk).open("rb") as chunk:
                chunk.seek(fragment.offset + fragment.moof + 8)
                data = chunk.read(size)
            if len(data) != size:
                raise EmptyCut(f"{fragment.chunk} is shorter than its listed fragment")
            out.write(data)
            done += size
            if on_bytes is not None:
                on_bytes(done, total)
        out.flush()
        os.fsync(out.fileno())
    return Cut(picked[0][0].start_ms, duration_ms, len(samples), Path(out_path).stat().st_size)


__all__ = [
    "CHUNK_S",
    "INDEX_NAME",
    "INIT_NAME",
    "MOVIE_TIMESCALE",
    "TIMESCALE",
    "Cut",
    "EmptyCut",
    "Fragment",
    "FragmentedWriter",
    "PlainWriter",
    "Recording",
    "Sample",
    "VideoInfo",
    "box",
    "chunk_name",
    "cut_plain",
    "find_box",
    "fsync_dir",
    "full_box",
    "init_segment",
    "mdat_header",
    "moof",
    "pick",
    "plain_head",
    "read_fragments",
    "read_recording",
    "split_nals",
    "stsd",
]

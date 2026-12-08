"""``video/openh264.py`` with the real OpenH264 2.7.0 library: the settings, the bitrate cap and frame-exact cuts.

These need ``MONOROBOT_OPENH264=<file>`` (the ``openh264_library`` fixture), else they skip, or fail under
``RAS_REQUIRE_OPENH264=1``. Each picture carries its index in two gray levels, so a decoded frame says which it is.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

import numpy as np
import pytest

from monorobot.video import codec, encode, openh264
from monorobot.video.codec import Choice
from monorobot.video.encode import Pictures, encode_clip
from monorobot.video.mp4 import FragmentedWriter, cut_plain, read_fragments
from monorobot.video.openh264 import FT_IDR, FT_P, FT_SKIP, Encoder, LoadError, load
from tests.unit.video_helpers import decode, table

pytestmark = pytest.mark.unit
W, H = 640, 480


def _choice(library: Path) -> Choice:
    pin = codec.platform_pin()
    assert pin is not None
    return Choice(library=str(library), sha256=pin.library_sha256)


def _coded(index: int) -> np.ndarray:
    """A BGR picture saying ``index``: the top half's gray is ``index % 25``, the bottom half's ``index // 25``."""
    picture = np.empty((H, W, 3), dtype=np.uint8)
    picture[: H // 2] = 20 + 8 * (index % 25)
    picture[H // 2:] = 20 + 8 * (index // 25)
    return picture


def _coded_jpeg(index: int) -> bytes:
    cv2 = pytest.importorskip("cv2")
    ok, data = cv2.imencode(".jpg", _coded(index), [cv2.IMWRITE_JPEG_QUALITY, 90])
    assert ok
    return data.tobytes()


def _read(frame: np.ndarray) -> int:
    """The index a decoded frame says (its halves' middles, away from the edge between them)."""
    gray = frame.mean(axis=2)
    top = gray[H // 8: 3 * H // 8].mean()
    bottom = gray[5 * H // 8: 7 * H // 8].mean()
    return int(round((top - 20) / 8)) + 25 * int(round((bottom - 20) / 8))


def _i420(bgr: np.ndarray) -> np.ndarray:
    cv2 = pytest.importorskip("cv2")
    return np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)).reshape(-1)


def test_the_pinned_library_loads_and_says_2_7(openh264_library: Path, tmp_path: Path) -> None:
    library = load(openh264_library)
    assert library.version.startswith("2.7.0.")
    openh264.check_layout()
    with pytest.raises(LoadError, match="absolute path"):
        load(os.path.relpath(openh264_library))
    junk = tmp_path / "libopenh264.so"
    junk.write_bytes(b"not a library")
    with pytest.raises(LoadError, match="doesn't load"):
        load(junk)


def test_force_intra_frame_takes_the_layer_the_cpp_method_takes() -> None:
    """The C header's vtable says ForceIntraFrame(ISVCEncoder*, bool); the method is (bool bIDR, int iLayerId)."""
    force = dict((name, args) for name, _result, args in openh264._VTABLE)["ForceIntraFrame"]
    assert force[1:] == (ctypes.c_bool, ctypes.c_int) and openh264.ALL_LAYERS == -1


def test_one_sps_and_pps_for_every_idr_and_constrained_baseline(openh264_library: Path) -> None:
    """``CONSTANT_ID``: the default (``INCREASING_ID``) changes the PPS at every IDR, which one ``avcC`` can't hold."""
    encoder = Encoder(load(openh264_library), W, H, 10)
    parameter_sets = set()
    kinds = []
    try:
        for n in range(35):
            if n % 10 == 0:
                encoder.force_idr()
            kind, nals = encoder.encode(_i420(_coded(n)), n * 100)
            kinds.append(kind)
            if kind == FT_IDR:
                sps = next(unit for unit in nals if unit[0] & 0x1F == 7)
                pps = next(unit for unit in nals if unit[0] & 0x1F == 8)
                parameter_sets.add((sps, pps))
                assert not any(unit[0] & 0x1F == 6 for unit in nals)          # no SEI
    finally:
        encoder.close()
    assert [n for n, kind in enumerate(kinds) if kind == FT_IDR] == [0, 10, 20, 30]
    assert all(kind in (FT_P, FT_SKIP) for n, kind in enumerate(kinds) if n % 10)
    assert len(parameter_sets) == 1
    [(sps, _pps)] = parameter_sets
    assert sps[1] == 66 and sps[2] & 0x40                 # Baseline, constraint_set1: Constrained Baseline


def test_pure_noise_holds_at_the_keyframe_floor(openh264_library: Path) -> None:
    """Timestamp rate control with frame skip holds noise at about one keyframe a second, about 1.06 Mbit/s.

    The pictures are what the hub hands over: JPEGs of quality 70, decoded.
    """
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(7)
    encoder = Encoder(load(openh264_library), W, H, 10)
    seconds: list[int] = []
    skipped = 0
    try:
        for n in range(100):                                       # 10 s at 10 a second
            if n % 10 == 0:
                encoder.force_idr()
                seconds.append(0)
            noise = rng.integers(0, 256, (H, W, 3), dtype=np.uint8)
            hub = cv2.imdecode(cv2.imencode(".jpg", noise, [cv2.IMWRITE_JPEG_QUALITY, 70])[1], cv2.IMREAD_COLOR)
            kind, nals = encoder.encode(_i420(hub), n * 100)
            skipped += kind == FT_SKIP
            seconds[-1] += sum(len(unit) for unit in nals)
            if n % 10 == 0:
                assert kind == FT_IDR                              # forced IDRs are never skipped
    finally:
        encoder.close()
    settled = [size * 8 / 1e6 for size in seconds[1:]]             # the first second's IDR comes before any rate
    assert max(settled) <= 1.2, f"{settled} Mbit/s a second on noise"
    assert sum(seconds) * 8 / 10 / 1e6 <= 1.2
    assert skipped == 90                                           # every P picture: one picture a second


def test_the_qp_floor_keeps_an_easy_scene_well_under_the_cap(openh264_library: Path) -> None:
    """With ``iMinQp`` 26 a camera-like scene takes about 0.2 Mbit/s instead of the whole budget."""
    encoder = Encoder(load(openh264_library), W, H, 10)
    rows = np.linspace(40, 200, H, dtype=np.uint8)[:, None, None]
    scene = np.repeat(np.repeat(rows, W, axis=1), 3, axis=2)
    total = 0
    try:
        for n in range(50):
            if n % 10 == 0:
                encoder.force_idr()
            picture = scene.copy()
            picture[200:260, 10 + 4 * n: 70 + 4 * n] = 255         # a block that moves
            total += sum(len(unit) for unit in encoder.encode(_i420(picture), n * 100)[1])
    finally:
        encoder.close()
    assert total * 8 / 5 <= 400_000, f"{total * 8 / 5 / 1e6:.2f} Mbit/s on an easy scene"


def test_the_check_step_loads_the_real_library_in_a_child(openh264_library: Path) -> None:
    assert encode.check(_choice(openh264_library)).startswith("2.7.0.")


def test_a_clip_encoded_by_the_real_codec_shows_every_picture_in_order(openh264_library: Path, tmp_path: Path) -> None:
    path = tmp_path / "clip.mp4"
    frames = [_coded_jpeg(n) for n in range(40)]
    frames.insert(13, frames[12])                                    # a gap: the same picture twice
    result = encode_clip(frames, path, 10, codec=_choice(openh264_library))
    assert (result.width, result.height, result.duration_ms) == (W, H, 4100)
    data = path.read_bytes()
    assert data[4:8] == b"ftyp" and b"avcC" in data
    decoded = [_read(frame) for frame in decode(path)]
    shown = list(range(13)) + [12] + list(range(13, 40))
    assert decoded == shown[: len(decoded)] and len(decoded) >= 38   # a picture skipped at the end is lengthened
    assert table(data, "stss")[:4] == [(1,), (11,), (21,), (31,)]


def test_a_part_of_a_real_recording_is_frame_exact(openh264_library: Path, tmp_path: Path) -> None:
    folder = tmp_path / "rec"
    folder.mkdir()
    pictures = Pictures(_choice(openh264_library), lambda w, h: FragmentedWriter(folder, w, h), 10)
    for n in range(120):
        pictures.add(5_000_000 + n * 100, _coded_jpeg(n))
    info = pictures.close()
    assert info.duration_ms == 12_000 and pictures.skipped == 0
    part = tmp_path / "part.mp4"
    cut = cut_plain(folder, 3000, 8000, part)
    assert (cut.start_ms, cut.duration_ms, cut.samples) == (3000, 5000, 50)
    assert [_read(frame) for frame in decode(part)] == list(range(30, 80))


def test_a_late_keyframe_starts_the_part_asked_for_at_its_second(openh264_library: Path, tmp_path: Path) -> None:
    folder = tmp_path / "rec"
    folder.mkdir()
    pictures = Pictures(_choice(openh264_library), lambda w, h: FragmentedWriter(folder, w, h), 10)
    for n in range(60):
        if n != 30:
            pictures.add(n * 100, _coded_jpeg(n))
    pictures.close()
    assert [f.start_ms for f in read_fragments(folder)] == [0, 1000, 2000, 3100, 4000, 5000]
    part = tmp_path / "part.mp4"
    assert cut_plain(folder, 3000, 5000, part).start_ms == 3100
    assert [_read(frame) for frame in decode(part)] == list(range(31, 50))


def test_the_child_loads_the_real_library_from_a_copy_it_deletes(
    openh264_library: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tempfile

    folder = tmp_path / "tmp"
    folder.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(folder))
    encoder = encode.open_encoder(_choice(openh264_library), W, H, 10)
    try:
        assert encoder.library.path != openh264_library and encoder.library.path.name == openh264_library.name
        assert list(folder.iterdir()) == []
        kind, _nals = encoder.encode(_i420(_coded(0)), 0)
        assert kind == FT_IDR
    finally:
        encoder.close()

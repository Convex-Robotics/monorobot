"""``video/fake.py``: the gray H.264 stream of ``MONOROBOT_FAKE_ENCODER``, made with no codec.

Its bits are checked by hand, and the result by OpenCV's reader (FFmpeg's H.264 decoder).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from monorobot.video.fake import BitWriter, FakeEncoder, escape, level_for
from monorobot.video.mp4 import PlainWriter
from monorobot.video.openh264 import FT_IDR, FT_P, EncodeError
from tests.unit.video_helpers import decode, i420, table

pytestmark = pytest.mark.unit


def _bits(write) -> str:
    w = BitWriter()
    write(w)
    return "".join(f"{byte:08b}" for byte in w.bytes())


def test_exp_golomb_codes_are_h264s() -> None:
    assert _bits(lambda w: w.ue(0)).startswith("1")
    assert _bits(lambda w: (w.ue(1), w.ue(2), w.ue(3), w.u(1, 1))).startswith("010" "011" "00100" "1")
    assert _bits(lambda w: (w.se(1), w.se(-1), w.se(2))).startswith("010" "011" "00100")
    trailing = BitWriter()
    trailing.u(3, 0b101)
    trailing.trailing()
    assert trailing.bytes() == bytes([0b10110000])


def test_three_bytes_that_would_read_as_a_start_code_are_escaped() -> None:
    escaped = b"\x00\x00\x03\x01\x00\x00\x03\x00\x00\x03\x00\x03\x05"
    assert escape(b"\x00\x00\x01\x00\x00\x00\x00\x00\x03\x05") == escaped
    assert escape(b"\x00\x00\x04") == b"\x00\x00\x04"


def test_the_level_is_the_smallest_whose_frame_size_fits() -> None:
    assert level_for(40 * 30, 10) == 30                 # 640x480
    assert level_for(80 * 45, 10) == 31                 # 1280x720
    assert level_for(99, 10) == 11                      # 99 macroblocks at 30 a second is over level 1


def test_keyframes_come_first_and_when_asked_for() -> None:
    encoder = FakeEncoder(320, 240)
    kinds = []
    for n in range(25):
        if n % 10 == 0:
            encoder.force_idr()
        kind, nals = encoder.encode(None, n * 100)
        kinds.append(kind)
        if kind == FT_IDR:
            assert [unit[0] & 0x1F for unit in nals] == [7, 8, 5]      # SPS, PPS, IDR slice
            assert nals[0][1:4] == bytes([66, 0xC0, encoder.level])     # Constrained Baseline
        else:
            assert [unit[0] & 0x1F for unit in nals] == [1]
    assert kinds == [FT_IDR] + [FT_P] * 9 + [FT_IDR] + [FT_P] * 9 + [FT_IDR] + [FT_P] * 4
    encoder.close()
    with pytest.raises(EncodeError):
        encoder.encode(None, 0)


def test_an_odd_or_tiny_size_is_refused() -> None:
    for width, height in ((641, 480), (640, 481), (8, 480)):
        with pytest.raises(EncodeError):
            FakeEncoder(width, height)


@pytest.mark.parametrize(("width", "height"), [(640, 480), (642, 362), (160, 120), (1280, 720), (18, 34)])
def test_every_size_plays_as_one_gray_at_that_size(tmp_path: Path, width: int, height: int) -> None:
    path = tmp_path / "gray.mp4"
    writer = PlainWriter(path, width, height)
    encoder = FakeEncoder(width, height)
    for n in range(25):
        if n % 10 == 0:
            encoder.force_idr()
        kind, nals = encoder.encode(i420(10, width, height), n * 100)
        writer.add(n * 100, nals, kind == FT_IDR)
    info = writer.close(2500)
    assert (info.duration_ms, info.samples, info.keyframes) == (2500, 25, 3)
    assert table(path.read_bytes(), "stss") == [(1,), (11,), (21,)]
    frames = decode(path)
    assert len(frames) == 25
    for frame in frames:
        assert frame.shape == (height, width, 3)
        assert int(frame.min()) >= 120 and int(frame.max()) <= 136     # Y = U = V = 128: mid gray


def test_frame_num_never_wraps_without_a_keyframe() -> None:
    encoder = FakeEncoder(64, 64)
    kinds = [encoder.encode(None, n)[0] for n in range(600)]
    assert [n for n, kind in enumerate(kinds) if kind == FT_IDR] == [0, 256, 512]

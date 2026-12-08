"""``serve/ranges.py``: one ``Range`` of bytes, and the clip files' answer (``200``, ``206`` or ``416``)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from monorobot.serve.api import ApiError
from monorobot.serve.ranges import ByteRange, RangeNotSatisfiable, file_reply, not_satisfiable, parse_range

pytestmark = pytest.mark.unit

SIZE = 1000


@pytest.mark.parametrize(("header", "expected"), [
    # Answered whole: no Range, or a unit serve doesn't know (HTTP says to ignore it).
    (None, None),
    ("", None),
    ("   ", None),
    ("items=0-5", None),
    ("0-5", None),
    ("bytes=0-0", ByteRange(0, 0)),
    ("bytes=0-499", ByteRange(0, 499)),
    ("bytes=500-999", ByteRange(500, 999)),
    ("bytes=500-5000", ByteRange(500, 999)),        # past the end means the end
    ("bytes=0-", ByteRange(0, 999)),
    ("bytes=999-", ByteRange(999, 999)),
    ("bytes=-1", ByteRange(999, 999)),
    ("bytes=-200", ByteRange(800, 999)),
    ("bytes=-5000", ByteRange(0, 999)),             # the whole file when it is shorter
    ("Bytes=1-2", ByteRange(1, 2)),                  # the unit is read without case
    (" bytes = 3-4 ", ByteRange(3, 4)),
])
def test_one_range_of_bytes(header: str | None, expected: ByteRange | None) -> None:
    assert parse_range(header, SIZE) == expected


@pytest.mark.parametrize("header", [
    "bytes=1000-",            # starts at the end
    "bytes=1000-1001",
    "bytes=5000-",
    "bytes=-0",               # no bytes at all
    "bytes=5-4",              # ends before it starts
    "bytes=0-1,5-6",          # more than one range
    "bytes=0-1, 5-6",
    "bytes=",
    "bytes=-",
    "bytes=a-b",
    "bytes=1-2-3",
    "bytes=+1-2",
    "bytes=0x10-",
    "bytes=1234567890123456789-",   # more digits than any file
    "bytes=0-" + "9" * 300,         # a header over 200 characters
])
def test_a_range_that_cant_be_answered(header: str) -> None:
    with pytest.raises(RangeNotSatisfiable) as caught:
        parse_range(header, SIZE)
    assert caught.value.size == SIZE


@pytest.mark.parametrize("header", ["bytes=0-", "bytes=-1", "bytes=0-0"])
def test_an_empty_file_has_no_range(header: str) -> None:
    with pytest.raises(RangeNotSatisfiable):
        parse_range(header, 0)
    assert parse_range(None, 0) is None


def test_a_byte_range_names_its_slice() -> None:
    wanted = ByteRange(10, 19)
    assert wanted.length == 10
    assert wanted.content_range(SIZE) == "bytes 10-19/1000"


def test_the_416_answer_is_a_bad_request_with_the_size() -> None:
    reply = not_satisfiable(RangeNotSatisfiable(SIZE, "byte 5000 is past the end of 1000 bytes"))
    assert (reply.status, reply.content_type) == (416, "application/json; charset=utf-8")
    assert reply.headers == (("Content-Range", "bytes */1000"),)
    assert isinstance(reply.body, bytes)
    error = json.loads(reply.body)["error"]
    assert error["code"] == "bad_request" and "past the end" in error["detail"]


def _gone() -> ApiError:
    return ApiError(404, "not_found", "Gone.", "gone")


@pytest.fixture
def video(tmp_path: Path) -> Path:
    path = tmp_path / "clip.mp4"
    path.write_bytes(bytes(range(256)) * 4)          # 1024 bytes, each position recognisable
    return path


def test_a_file_whole_or_one_slice(video: Path) -> None:
    data = video.read_bytes()
    whole = file_reply(video, "video/mp4", None, missing=_gone)
    assert (whole.status, whole.content_type, whole.body) == (200, "video/mp4", data)
    assert whole.headers == (("Accept-Ranges", "bytes"),)

    part = file_reply(video, "video/mp4", "bytes=100-199", missing=_gone)
    assert (part.status, part.body) == (206, data[100:200])
    assert dict(part.headers) == {"Accept-Ranges": "bytes", "Content-Range": "bytes 100-199/1024"}

    tail = file_reply(video, "video/mp4", "bytes=-24", missing=_gone)
    assert (tail.status, tail.body) == (206, data[-24:])
    assert dict(tail.headers)["Content-Range"] == "bytes 1000-1023/1024"

    rest = file_reply(video, "video/mp4", "bytes=1000-", missing=_gone)
    assert rest.body == data[1000:]

    refused = file_reply(video, "video/mp4", "bytes=1024-", missing=_gone)
    assert refused.status == 416 and refused.headers == (("Content-Range", "bytes */1024"),)


def test_a_file_that_is_gone_or_not_a_plain_file_is_missing(video: Path, tmp_path: Path) -> None:
    with pytest.raises(ApiError) as caught:
        file_reply(tmp_path / "nothing.mp4", "video/mp4", None, missing=_gone)
    assert caught.value.code == "not_found"

    link = tmp_path / "link.mp4"
    link.symlink_to(video)
    with pytest.raises(ApiError):                     # a link is never followed
        file_reply(link, "video/mp4", None, missing=_gone)

    folder = tmp_path / "folder.mp4"
    folder.mkdir()
    with pytest.raises(ApiError):
        file_reply(folder, "video/mp4", None, missing=_gone)

    pipe = tmp_path / "pipe.mp4"
    os.mkfifo(pipe)
    with pytest.raises(ApiError):                     # never waits on a pipe nobody writes to
        file_reply(pipe, "video/mp4", None, missing=_gone)


def test_a_file_that_got_shorter_while_read_is_missing(video: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real_pread = os.pread
    monkeypatch.setattr(os, "pread", lambda fd, n, at: real_pread(fd, n, at)[: max(0, n - 10)] if at == 0 else b"")
    with pytest.raises(ApiError):
        file_reply(video, "video/mp4", None, missing=_gone)

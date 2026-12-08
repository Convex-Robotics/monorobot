"""The clip routes over HTTP: the list, one clip, posted, delete, the files.

The clips are seeded the way a clip job leaves them, so these tests need no app, no camera and no OpenCV.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from monorobot.serve.clips import CLIP_FIELDS, INDEX_SCHEMA, index_path, poster_path, posters_dir
from monorobot.serve.server import EngineServer

pytestmark = pytest.mark.integration

START = 1_791_800_000_000
VIDEO = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomavc1" + bytes(range(256)) * 40 + b"avcC"
POSTER = b"\xff\xd8\xff\xe0" + b"\x10" * 300 + b"\xff\xd9"


class Answer:
    def __init__(self, status: int, headers: dict[str, str], body: bytes) -> None:
        self.status = status
        self.headers = headers
        self.body = body

    def json(self) -> Any:
        return json.loads(self.body)


def _call(
    server: EngineServer, method: str, path: str, body: Any = None, *, headers: dict[str, str] | None = None,
    token: bool = True,
) -> Answer:
    conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=20)
    try:
        sent = {"Host": server.host_header, **(headers or {})}
        if token:
            sent["Authorization"] = f"Bearer {server.token}"
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            sent["Content-Type"] = "application/json"
        conn.request(method, path, body=data, headers=sent)
        resp = conn.getresponse()
        return Answer(resp.status, {k.lower(): v for k, v in resp.getheaders()}, resp.read())
    finally:
        conn.close()


def _ok(server: EngineServer, method: str, path: str, body: Any = None) -> Any:
    got = _call(server, method, path, body)
    assert got.status == 200, got.body
    return got.json()


def _code(answer: Answer) -> tuple[int, str]:
    return answer.status, answer.json()["error"]["code"]


@pytest.fixture
def server(tmp_path: Path) -> Iterator[EngineServer]:
    made = EngineServer(clips_dir=tmp_path / "Movies" / "Robot App Store")
    made.start()
    try:
        yield made
    finally:
        made.stop()


@pytest.mark.parametrize("fake", [True, False])
def test_health_lists_clips_only_while_the_codec_is_ready(tmp_path: Path, switch_env, fake: bool) -> None:
    """Under the interlock the codec is `ready` only with the fake encoder or a library file."""
    switch_env(MONOROBOT_FAKE_ENCODER="1" if fake else None)
    made = EngineServer(clips_dir=tmp_path / "Clips")
    made.start()
    try:
        words = _ok(made, "GET", "/v0/health")["capabilities"]
        assert ("clips" in words) is fake and "video" in words
        assert _ok(made, "GET", "/v0/clips") == {"clips": []}
    finally:
        made.stop()


def _seed(
    server: EngineServer, clip_id: str, *, created_at: int, robot_id: str = "sim-follower-1", app: str = "teleop",
    video: bytes = VIDEO, name: str | None = None,
) -> dict[str, Any]:
    path = server.clips.clips_dir / (name or f"{app.capitalize()} {clip_id}.mp4")
    path.write_bytes(video)
    posters_dir().mkdir(parents=True, exist_ok=True)
    poster_path(clip_id).write_bytes(POSTER)
    clip = {
        "id": clip_id, "app": app, "key": f"convex-robotics/{app}", "version": "0.1.0", "robot_id": robot_id,
        "robot_type": "sim_so101_follower", "camera": "wrist", "run_id": None, "kind": "last", "speed": 1,
        "duration_ms": 5000, "width": 640, "height": 480,
        "size_bytes": len(video), "sha256": hashlib.sha256(video).hexdigest(), "created_at": created_at,
        "posted": None,
    }
    server.clips.index.add({**clip, "path": str(path)})
    return clip


def _entry(clip_id: str) -> dict[str, Any] | None:
    data = json.loads(index_path().read_text())
    assert data["schema"] == INDEX_SCHEMA
    return next((e for e in data["clips"] if e["id"] == clip_id), None)


def test_the_clips_newest_first_one_clip_and_a_robots_history(server: EngineServer) -> None:
    assert "clips" not in _ok(server, "GET", "/v0/health")["capabilities"]
    assert _ok(server, "GET", "/v0/clips") == {"clips": []}
    follower = _ok(server, "POST", "/v0/robots", {"via": "sim", "type": "sim_so101_follower"})["robot"]["id"]
    leader = _ok(server, "POST", "/v0/robots", {"via": "sim", "type": "sim_so101_leader"})["robot"]["id"]
    assert _ok(server, "GET", f"/v0/robots/{follower}")["history"]["clips"] == 0

    first = _seed(server, "c_aaaaaaaaaaaa", created_at=START + 1000, robot_id=follower)
    third = _seed(server, "c_cccccccccccc", created_at=START + 3000, robot_id=follower, app="wave-hello")
    second = _seed(server, "c_bbbbbbbbbbbb", created_at=START + 2000, robot_id="sim-follower-9")

    clips = _ok(server, "GET", "/v0/clips")["clips"]
    assert [c["id"] for c in clips] == [third["id"], second["id"], first["id"]]
    assert all(list(c) == list(CLIP_FIELDS) for c in clips)          # never the video's path
    assert clips[0] == third
    assert _ok(server, "GET", f"/v0/clips/{first['id']}") == {"clip": first}
    assert _code(_call(server, "GET", "/v0/clips/c_nothing00000")) == (404, "not_found")
    assert _code(_call(server, "GET", "/v0/clips/bad.id")) == (404, "not_found")      # not an id: no route

    assert _ok(server, "GET", f"/v0/robots/{follower}")["history"]["clips"] == 2
    assert _ok(server, "GET", f"/v0/robots/{leader}")["history"]["clips"] == 0
    assert _call(server, "GET", "/v0/clips", token=False).status == 401


def test_posted_round_trip_with_its_events(server: EngineServer) -> None:
    clip = _seed(server, "c_aaaaaaaaaaaa", created_at=START)
    events, _, _ = server.bus.subscribe(topics=("clips",))
    posted = {"server_clip_id": "clp_01J9ZQ4V7K3M2N8P6R5T0W1XYZ", "at": START + 5000}

    answer = _ok(server, "PATCH", f"/v0/clips/{clip['id']}", {"posted": {**posted, "extra": "left out"}})
    assert answer == {"clip": {**clip, "posted": posted}}
    assert _ok(server, "GET", f"/v0/clips/{clip['id']}")["clip"]["posted"] == posted
    assert _entry(clip["id"])["posted"] == posted                    # kept in the index, for the next serve
    event = events.next(5.0)
    assert event is not None and event.topic == "clips"
    assert event.data == {"event": "changed", "clip": {**clip, "posted": posted}}

    assert _ok(server, "PATCH", f"/v0/clips/{clip['id']}", {"posted": None}) == {"clip": clip}
    assert _entry(clip["id"])["posted"] is None
    event = events.next(5.0)
    assert event is not None and event.data == {"event": "changed", "clip": clip}

    for body in [
        {},
        {"posted": "clp_1"},
        {"posted": []},
        {"posted": {"at": START}},
        {"posted": {"server_clip_id": "../etc", "at": START}},
        {"posted": {"server_clip_id": "x" * 65, "at": START}},
        {"posted": {"server_clip_id": "clp_1"}},
        {"posted": {"server_clip_id": "clp_1", "at": -1}},
        {"posted": {"server_clip_id": "clp_1", "at": True}},
        {"posted": {"server_clip_id": "clp_1", "at": 1.5}},
        {"posted": {"server_clip_id": "clp_1", "at": 2**53}},
    ]:
        refused = _call(server, "PATCH", f"/v0/clips/{clip['id']}", body)
        assert _code(refused) == (400, "bad_request"), body
        assert refused.json()["error"]["detail"].startswith("$.posted"), body
    assert _code(_call(server, "PATCH", "/v0/clips/c_nothing00000", {"posted": None})) == (404, "not_found")
    assert events.next(0.2) is None                                  # a refusal changes nothing
    assert _entry(clip["id"])["posted"] is None


def test_the_video_and_poster_whole_and_in_slices(server: EngineServer) -> None:
    clip = _seed(server, "c_aaaaaaaaaaaa", created_at=START)
    video = f"/v0/clips/{clip['id']}/video.mp4"

    whole = _call(server, "GET", video)
    assert whole.status == 200 and whole.body == VIDEO
    assert whole.headers["content-type"] == "video/mp4"
    assert whole.headers["content-length"] == str(len(VIDEO))
    assert whole.headers["accept-ranges"] == "bytes"
    assert whole.headers["cache-control"] == "no-store"
    assert hashlib.sha256(whole.body).hexdigest() == clip["sha256"]

    size = len(VIDEO)
    for header, start, end in [
        ("bytes=0-1", 0, 1),
        ("bytes=100-1099", 100, 1099),
        ("bytes=1000-", 1000, size - 1),
        ("bytes=-64", size - 64, size - 1),
        ("bytes=10-999999", 10, size - 1),
    ]:
        part = _call(server, "GET", video, headers={"Range": header})
        assert part.status == 206, header
        assert part.body == VIDEO[start:end + 1], header
        assert part.headers["content-range"] == f"bytes {start}-{end}/{size}", header
        assert part.headers["content-length"] == str(end - start + 1), header

    for header in ["bytes=999999-", "bytes=-0", "bytes=5-4", "bytes=0-1,4-5", "bytes=nope"]:
        refused = _call(server, "GET", video, headers={"Range": header})
        assert _code(refused) == (416, "bad_request"), header
        assert refused.headers["content-range"] == f"bytes */{size}", header
        assert refused.headers["content-type"].startswith("application/json"), header
    assert _call(server, "GET", video, headers={"Range": "items=0-1"}).body == VIDEO     # an unknown unit: all of it

    poster = _call(server, "GET", f"/v0/clips/{clip['id']}/poster.jpg")
    assert (poster.status, poster.body, poster.headers["content-type"]) == (200, POSTER, "image/jpeg")
    first = _call(server, "GET", f"/v0/clips/{clip['id']}/poster.jpg", headers={"Range": "bytes=0-1"})
    assert (first.status, first.body) == (206, b"\xff\xd8")

    assert _call(server, "GET", video, token=False).status == 401
    assert _code(_call(server, "GET", "/v0/clips/c_nothing00000/video.mp4")) == (404, "not_found")
    assert _code(_call(server, "GET", "/v0/clips/c_nothing00000/poster.jpg")) == (404, "not_found")
    assert _call(server, "POST", video, {}).status == 405


def test_the_files_are_not_streams_so_busy_previews_never_hold_them_up(server: EngineServer) -> None:
    clip = _seed(server, "c_aaaaaaaaaaaa", created_at=START)
    taken = 0
    while server.enter_binary_stream():                  # every preview slot taken
        taken += 1
    try:
        assert taken == 4
        assert _call(server, "GET", f"/v0/clips/{clip['id']}/video.mp4").status == 200
        assert _call(server, "GET", f"/v0/clips/{clip['id']}/poster.jpg").status == 200
        assert server.open_binary_streams == 4
    finally:
        for _ in range(taken):
            server.leave_binary_stream()


def test_a_video_moved_away_or_replaced_by_a_link_is_gone(server: EngineServer, tmp_path: Path) -> None:
    clip = _seed(server, "c_aaaaaaaaaaaa", created_at=START)
    path = Path(_entry(clip["id"])["path"])
    path.unlink()
    assert _code(_call(server, "GET", f"/v0/clips/{clip['id']}/video.mp4")) == (404, "not_found")
    secret = tmp_path / "secret.txt"
    secret.write_text("not a clip")
    path.symlink_to(secret)
    gone = _call(server, "GET", f"/v0/clips/{clip['id']}/video.mp4")
    assert _code(gone) == (404, "not_found") and b"not a clip" not in gone.body
    assert [c["id"] for c in _ok(server, "GET", "/v0/clips")["clips"]] == [clip["id"]]     # still listed
    poster_path(clip["id"]).unlink()
    assert _code(_call(server, "GET", f"/v0/clips/{clip['id']}/poster.jpg")) == (404, "not_found")


def test_delete_removes_the_video_the_poster_and_the_entry(server: EngineServer) -> None:
    clip = _seed(server, "c_aaaaaaaaaaaa", created_at=START)
    kept = _seed(server, "c_bbbbbbbbbbbb", created_at=START + 1)
    video = Path(_entry(clip["id"])["path"])
    events, _, _ = server.bus.subscribe(topics=("clips",))

    assert _ok(server, "DELETE", f"/v0/clips/{clip['id']}", {}) == {"removed": clip["id"]}
    assert not video.exists() and not poster_path(clip["id"]).exists()
    assert _entry(clip["id"]) is None
    event = events.next(5.0)
    assert event is not None and event.data == {"event": "removed", "clip": clip}
    assert _code(_call(server, "GET", f"/v0/clips/{clip['id']}")) == (404, "not_found")
    assert _code(_call(server, "DELETE", f"/v0/clips/{clip['id']}", {})) == (404, "not_found")

    assert [c["id"] for c in _ok(server, "GET", "/v0/clips")["clips"]] == [kept["id"]]
    assert Path(_entry(kept["id"])["path"]).exists() and poster_path(kept["id"]).exists()
    assert os.stat(index_path()).st_mode & 0o777 == 0o600


def test_delete_of_a_clip_whose_files_are_gone_still_removes_it(server: EngineServer) -> None:
    clip = _seed(server, "c_aaaaaaaaaaaa", created_at=START)
    Path(_entry(clip["id"])["path"]).unlink()
    poster_path(clip["id"]).unlink()
    assert _ok(server, "DELETE", f"/v0/clips/{clip['id']}") == {"removed": clip["id"]}     # no body: {}
    assert _ok(server, "GET", "/v0/clips") == {"clips": []}


def test_delete_never_removes_a_file_that_is_not_a_video(server: EngineServer, tmp_path: Path) -> None:
    notes = tmp_path / "notes.txt"
    notes.write_text("keep me")
    clip = _seed(server, "c_aaaaaaaaaaaa", created_at=START)
    server.clips.index.update(clip["id"], lambda entry: entry.__setitem__("path", str(notes)))
    assert _code(_call(server, "GET", f"/v0/clips/{clip['id']}/video.mp4")) == (404, "not_found")
    assert _ok(server, "DELETE", f"/v0/clips/{clip['id']}", {}) == {"removed": clip["id"]}
    assert notes.read_text() == "keep me"

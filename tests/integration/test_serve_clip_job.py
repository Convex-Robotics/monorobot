"""Saving a clip over HTTP: the last seconds of a run's camera, as an H.264 MP4.

The synthetic camera's pictures carry their frame number.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import select
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from monorobot.devices.camera.usb import USBCamera
from monorobot.packaging import envs
from monorobot.packaging.build import build_mrbot
from monorobot.packaging.install import InstallOrigin, install_mrbot
from monorobot.serve.clips import CLIP_FIELDS, FPS, index_path, poster_path, timeline, unavailable_words
from monorobot.serve.deps import ServeDeps
from monorobot.serve.runtime import READY_PREFIX
from monorobot.serve.server import EngineServer
from scripts.serve_call import sim_only
from tests.integration.test_serve_mjpeg import frame_number
from tests.sandbox import sandboxed_env
from tests.unit.fake_uv import FakeUv, write_fake_uv

cv2 = pytest.importorskip("cv2")

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups and pipes"),
]

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = REPO_ROOT / "tests" / "fixtures" / "apps"
STORE = InstallOrigin("store", owner="acme", signed_by="acme", via="app", robot_id="sim-follower-1")
PYPROJECT = """[project]
name = "{name}"
version = "0.1.0"
requires-python = ">=3.12"
dependencies = ["monorobot"]

[tool.monorobot]
description = "A clip fixture."
license = "MIT"
"""
ENDED = ("stopped", "exited", "failed")


class Opens:
    def __init__(self) -> None:
        self.calls: list[int] = []

    def __call__(self, index: int) -> USBCamera | None:
        self.calls.append(index)
        camera = USBCamera(device_index=index, name=f"preview_{index}")
        return camera if camera.connect() else None


@pytest.fixture
def fake_uv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, switch_env) -> Iterator[FakeUv]:
    for var in (envs.ENGINE_WHEEL_ENV, envs.ENGINE_SOURCE_ENV, envs.ENGINE_ID_ENV, envs.PYTHON_ENV, "UV_CACHE_DIR"):
        monkeypatch.delenv(var, raising=False)
    switch_env(MONOROBOT_ENV_NO_ROBOT_EXTRAS="1", MONOROBOT_FAKE_CAMERAS="1")
    fake = write_fake_uv(tmp_path / "fake-uv")
    monkeypatch.setenv(envs.UV_ENV, str(fake.path))
    envs.reset_marks()
    yield fake
    envs.reset_marks()


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, child_home: Path, fake_uv: FakeUv) -> Path:
    monkeypatch.setenv("HOME", str(child_home))
    monkeypatch.setenv("HF_LEROBOT_CALIBRATION", str(tmp_path / "calibration"))
    return child_home


def _install(root: Path, app: str) -> Path:
    project = root / "src" / app
    shutil.copytree(FIXTURES / app, project)
    (project / "pyproject.toml").write_text(PYPROJECT.format(name=app), encoding="utf-8")
    path, _ = install_mrbot(build_mrbot(project, author_handle="acme"), origin=STORE)
    envs.build_env(app, path)
    assert envs.env_status(app).state == "ready"
    return path


def _call(server: EngineServer, method: str, path: str, body: Any = None) -> tuple[int, Any]:
    conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=20)
    try:
        headers = {"Host": server.host_header, "Authorization": f"Bearer {server.token}"}
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        conn.request(method, path, body=data, headers=headers)
        resp = conn.getresponse()
        return resp.status, json.loads(resp.read())
    finally:
        conn.close()


def _ok(server: EngineServer, method: str, path: str, body: Any = None, status: int = 200) -> Any:
    got, answer = _call(server, method, path, body)
    assert got == status, answer
    return answer


def _wait(check: Callable[[], bool], timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.05)


def _job(server: EngineServer, job_id: str, timeout: float = 30.0) -> dict[str, Any]:
    _wait(lambda: _ok(server, "GET", f"/v0/jobs/{job_id}")["job"]["state"] in ("done", "failed", "cancelled"),
          timeout)
    return _ok(server, "GET", f"/v0/jobs/{job_id}")["job"]


def _video_frames(path: Path) -> list[Any]:
    video = cv2.VideoCapture(str(path))
    pictures = []
    try:
        while True:
            ok, picture = video.read()
            if not ok:
                return pictures
            pictures.append(picture)
    finally:
        video.release()


@pytest.mark.timeout(180)
def test_while_the_codec_isnt_ready_a_clip_is_refused_by_its_reason(tmp_path: Path, home: Path) -> None:
    """Under the interlock with no fake encoder and no library the codec is ``missing`` on every OS."""
    _install(tmp_path, "camera")
    server = EngineServer(deps=ServeDeps(camera_source=Opens()), clips_dir=home / "Videos" / "Robot App Store")
    server.start()
    try:
        follower = _ok(server, "POST", "/v0/robots", {"via": "sim", "type": "sim_so101_follower"})["robot"]["id"]
        _ok(server, "PATCH", f"/v0/robots/{follower}", {"cameras": [{"name": "wrist", "index": 0}]})
        run = _ok(server, "POST", "/v0/runs", {"app": "camera", "robot_id": follower})["run"]
        _wait(lambda: _ok(server, "GET", f"/v0/runs/{run['id']}")["run"]["state"] != "starting", timeout=90)
        _wait(lambda: len(server.clips.buffer(run["id"], "wrist") or ()) >= 10, timeout=30)
        health = _ok(server, "GET", "/v0/health")["capabilities"]
        assert "clips" not in health and "video" in health
        for reason in ("missing", "off"):
            if reason == "off":
                _ok(server, "PATCH", "/v0/video", {"codec_enabled": False})
            status, answer = _call(server, "POST", f"/v0/runs/{run['id']}/clip", {"seconds": 5})
            assert (status, answer["error"]["code"], answer["error"]["info"]) == (
                503, "clips_unavailable", {"reason": reason})
            assert answer["error"]["message"] == unavailable_words(reason)
        assert not list((home / "Videos" / "Robot App Store").glob("*.mp4"))
        server.runs.request_stop(run["id"], "stop_button")
        _wait(lambda: _ok(server, "GET", f"/v0/runs/{run['id']}")["run"]["state"] in ENDED, timeout=30)
    finally:
        server.stop()


@pytest.fixture(params=["fake", "openh264"])
def codec(request: pytest.FixtureRequest) -> str:
    request.getfixturevalue("fake_encoder" if request.param == "fake" else "openh264_library")
    return request.param


@pytest.mark.timeout(180)
def test_a_clip_of_a_running_camera_is_an_h264_mp4_with_its_poster_and_index_entry(
    tmp_path: Path, home: Path, codec: str,
) -> None:
    _install(tmp_path, "camera")
    opens = Opens()
    clips_dir = home / "Movies" / "Robot App Store"
    server = EngineServer(deps=ServeDeps(camera_source=opens), clips_dir=clips_dir)
    server.start()
    try:
        assert clips_dir.is_dir() and os.stat(clips_dir).st_mode & 0o777 == 0o700
        events, _, _ = server.bus.subscribe(topics=("clips",))
        follower = _ok(server, "POST", "/v0/robots", {"via": "sim", "type": "sim_so101_follower"})["robot"]["id"]
        _ok(server, "PATCH", f"/v0/robots/{follower}", {"cameras": [{"name": "wrist", "index": 0}]})
        # The run reads running before its report listeners hear the report. Heard first of all, the run
        # already has its buffer then, so a clip asked for at once is never refused with no_camera.
        heard: list[tuple[str, bool]] = []
        server.runs._report_listeners.insert(0, lambda r, _report: heard.append(
            (r.state, server.clips.buffer(r.id, "wrist") is not None)))
        run = _ok(server, "POST", "/v0/runs", {"app": "camera", "robot_id": follower})["run"]
        assert run["cameras"] == [{"name": "wrist", "index": 0, "role": "front"}]
        status, early = _call(server, "POST", f"/v0/runs/{run['id']}/clip", {})
        assert (status, early["error"]["code"]) == (409, "run_not_active")          # still starting
        _wait(lambda: _ok(server, "GET", f"/v0/runs/{run['id']}")["run"]["state"] != "starting", timeout=90)
        assert _ok(server, "GET", f"/v0/runs/{run['id']}")["run"]["state"] == "running"
        _wait(lambda: bool(heard))
        assert heard[0] == ("running", True)

        # The buffer fills from the app's frame ring, about 10 pictures a second.
        _wait(lambda: len(server.clips.buffer(run["id"], "wrist") or ()) >= 55, timeout=30)
        kept = server.clips.buffer(run["id"], "wrist").frames()
        assert all(frame.source == "ring" for frame in kept)
        span_s = (kept[-1].ts_ms - kept[0].ts_ms) / 1000
        # The hub's Throttle (serve/frames.py) hands out at most one picture every 100 ms on a steady beat, so
        # never much over 10 a second. How many fewer a loaded runner's camera gives is the machine's, not serve's.
        assert (len(kept) - 1) / span_s <= 12.0, (len(kept), span_s)

        for body, status, code in [
            ({"seconds": 4}, 400, "bad_request"),
            ({"seconds": 31}, 400, "bad_request"),
            ({"seconds": "5"}, 400, "bad_request"),
            ({"camera": 3}, 400, "bad_request"),
            ({"camera": "side"}, 409, "no_camera"),
        ]:
            got, answer = _call(server, "POST", f"/v0/runs/{run['id']}/clip", body)
            assert (got, answer["error"]["code"]) == (status, code), body
        got, answer = _call(server, "POST", "/v0/runs/r_000000000000/clip", {})
        assert (got, answer["error"]["code"]) == (404, "not_found")

        # What the job takes is the buffer's pictures of the 5 s before it runs: seen here, the clip's length is
        # what clips.timeline makes of them, however late a loaded runner runs the job or its camera.
        buffer = server.clips.buffer(run["id"], "wrist")
        taken: list[Any] = []
        frames_of = buffer.frames

        def frames(seconds: float | None = None) -> list[Any]:
            got = frames_of(seconds)
            if seconds == 5:
                taken.append(got)
            return got

        buffer.frames = frames
        job = _ok(server, "POST", f"/v0/runs/{run['id']}/clip", {"seconds": 5, "camera": None}, status=202)["job"]
        assert (job["kind"], job["target"], job["steps"]) == ("clip", run["id"], ["collect", "encode"])
        done = _job(server, job["id"])
        assert done["state"] == "done", done
        clip = done["result"]["clip"]
        assert list(clip) == list(CLIP_FIELDS)
        assert {k: clip[k] for k in ("app", "key", "version", "robot_id", "robot_type", "camera", "posted")} == {
            "app": "camera", "key": "acme/camera", "version": "0.1.0", "robot_id": follower,
            "robot_type": "sim_so101_follower", "camera": "wrist", "posted": None,
        }
        assert (clip["run_id"], clip["kind"], clip["speed"]) == (run["id"], "last", 1)
        assert (clip["width"], clip["height"]) == (640, 480)

        entry = json.loads(index_path().read_text())["clips"][-1]
        assert entry["id"] == clip["id"] and {k: entry[k] for k in CLIP_FIELDS} == clip
        video = Path(entry["path"])
        assert video.parent == clips_dir
        assert video.name.startswith("Camera ") and video.name.endswith(".mp4")
        data = video.read_bytes()
        assert data[4:8] == b"ftyp" and b"avcC" in data
        assert clip["size_bytes"] == len(data) and clip["sha256"] == hashlib.sha256(data).hexdigest()
        pictures = _video_frames(video)
        collected = taken[-1]
        assert collected and collected[-1].ts_ms - collected[0].ts_ms < 5000
        assert clip["duration_ms"] == len(timeline(collected, FPS, most=5 * FPS)) * 100, (clip, len(collected))
        assert clip["duration_ms"] <= 5000
        assert all(picture.shape == (480, 640, 3) for picture in pictures)
        if codec == "fake":
            assert len(pictures) == clip["duration_ms"] // 100           # one gray frame a tenth of a second
        else:
            # The real codec may skip a picture the rate control can't afford; what it shows is the camera's,
            # frame numbers that only grow.
            assert len(pictures) >= clip["duration_ms"] // 100 - 5
            numbers = [frame_number(cv2.imencode(".jpg", p, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes())
                       for p in pictures]
            read = [n for n in numbers if n is not None]
            assert len(read) >= len(pictures) // 2 and read == sorted(read), numbers

        poster = poster_path(clip["id"]).read_bytes()
        assert poster[:2] == b"\xff\xd8" and frame_number(poster) is not None
        assert os.stat(index_path()).st_mode & 0o777 == 0o600
        event = events.next(5.0)
        assert event is not None and event.data == {"event": "added", "clip": clip}

        # Serve never opened the camera itself: every picture came from the app's ring.
        assert opens.calls == []

        server.runs.request_stop(run["id"], "stop_button")
        _wait(lambda: _ok(server, "GET", f"/v0/runs/{run['id']}")["run"]["state"] in ENDED, timeout=30)
        got, answer = _call(server, "POST", f"/v0/runs/{run['id']}/clip", {})
        assert (got, answer["error"]["code"]) == (409, "run_not_active")
        assert server.clips.buffer(run["id"], "wrist") is None
        _wait(lambda: server.frames.hub(0).subscribers == 0)
        time.sleep(0.5)
        assert opens.calls == []          # the buffer let go before the run's end freed the camera: nothing opened
    finally:
        server.stop()


def _serve_process(tmp_path: Path, child_home: Path, *args: str) -> subprocess.Popen:
    env = sandboxed_env(child_home, NO_COLOR="1")
    log = (tmp_path / "serve.log").open("w")
    return subprocess.Popen(
        [sys.executable, "-c", "from monorobot.cli.main import app; app()", "serve", *args],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, env=env,
    )


def _health(port: int, token: str) -> dict[str, Any]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request("GET", "/v0/health", headers={"Host": f"127.0.0.1:{port}", "Authorization": f"Bearer {token}"})
        return json.loads(conn.getresponse().read())
    finally:
        conn.close()


def test_serve_makes_the_clips_folder_it_is_given(tmp_path: Path, child_home: Path) -> None:
    proc = _serve_process(tmp_path, child_home, "--clips-dir", "~/Movies/Robot App Store")
    try:
        assert proc.stdout is not None
        readable, _, _ = select.select([proc.stdout], [], [], 30)
        assert readable, "no ready line: " + (tmp_path / "serve.log").read_text()
        prefix, port, token = proc.stdout.readline().decode().split()
        assert prefix == READY_PREFIX
        assert sim_only(_health(int(port), token)), "serve is not in sim-only mode"
        folder = child_home / "Movies" / "Robot App Store"          # "~" is the child's home
        assert folder.is_dir() and os.stat(folder).st_mode & 0o777 == 0o700
    finally:
        assert proc.stdin is not None
        proc.stdin.close()
        assert proc.wait(timeout=15) == 0


def test_serve_refuses_a_clips_folder_that_is_a_file(tmp_path: Path, child_home: Path) -> None:
    taken = child_home / "clips.txt"
    taken.write_text("not a folder")
    proc = _serve_process(tmp_path, child_home, "--clips-dir", str(taken))
    assert proc.wait(timeout=30) == 1
    assert "is not a folder" in (tmp_path / "serve.log").read_text()
    assert proc.stdout is not None and proc.stdout.read() == b""        # never ready

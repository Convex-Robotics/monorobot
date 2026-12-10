"""Run recordings over HTTP: a real serve records the ``camera`` fixture app on the simulated follower.

Recording never slows the run or Stop, with a healthy, hung or crashed recorder and a disk that fills.
"""

from __future__ import annotations

import http.client
import json
import os
import signal
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from monorobot.serve import recordings as recordings_mod
from monorobot.serve.clips import CLIP_FIELDS, index_path
from monorobot.serve.deps import ServeDeps
from monorobot.serve.recordings import RECORDING_FIELDS, recordings_dir
from monorobot.serve.server import EngineServer
from tests.integration import test_serve_clip_job as clip_job
from tests.integration.test_serve_clip_job import ENDED, Opens, _call, _install, _job, _ok, _video_frames, _wait

cv2 = pytest.importorskip("cv2")

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups and pipes"),
]

STOP_MS = 300
fake_uv = clip_job.fake_uv
home = clip_job.home
codec = clip_job.codec


def _bytes(server: EngineServer, path: str, headers: dict[str, str] | None = None) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=20)
    try:
        conn.request("GET", path, headers={"Host": server.host_header, "Authorization": f"Bearer {server.token}",
                                           **(headers or {})})
        resp = conn.getresponse()
        return resp.status, {k.lower(): v for k, v in resp.getheaders()}, resp.read()
    finally:
        conn.close()


def _next(events: Any, heard: list[Any], match: Callable[[Any], bool], timeout: float = 15.0) -> Any:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        event = events.next(0.5)
        if event is None:
            continue
        heard.append(event)
        if match(event):
            return event
    raise AssertionError("no such event")


def _drain(events: Any, heard: list[Any]) -> None:
    while (event := events.next(0.2)) is not None:
        heard.append(event)


def _recording(server: EngineServer, run_id: str) -> dict[str, Any]:
    return _ok(server, "GET", f"/v0/recordings/{run_id}")["recording"]


def _start(server: EngineServer, robot_id: str) -> dict[str, Any]:
    run = _ok(server, "POST", "/v0/runs", {"app": "camera", "robot_id": robot_id})["run"]
    _wait(lambda: _ok(server, "GET", f"/v0/runs/{run['id']}")["run"]["state"] != "starting", timeout=90)
    assert _ok(server, "GET", f"/v0/runs/{run['id']}")["run"]["state"] == "running"
    return run


def _stop_ms(server: EngineServer, run_id: str) -> float:
    began = time.perf_counter()
    _ok(server, "POST", "/v0/stop", {"source": "menu"})
    took = (time.perf_counter() - began) * 1000
    _wait(lambda: _ok(server, "GET", f"/v0/runs/{run_id}")["run"]["state"] in ENDED, timeout=30)
    return took


def _follower(server: EngineServer) -> str:
    follower = _ok(server, "POST", "/v0/robots", {"via": "sim", "type": "sim_so101_follower"})["robot"]["id"]
    _ok(server, "PATCH", f"/v0/robots/{follower}", {"cameras": [{"name": "wrist", "index": 0}]})
    return follower


@pytest.mark.timeout(240)
def test_a_run_is_recorded_and_a_part_is_saved_from_it(tmp_path: Path, home: Path, codec: str) -> None:
    _install(tmp_path, "camera")
    opens = Opens()
    server = EngineServer(deps=ServeDeps(camera_source=opens), clips_dir=home / "Movies" / "Robot App Store")
    server.start()
    try:
        assert "recordings" in _ok(server, "GET", "/v0/health")["capabilities"]
        events, _, _ = server.bus.subscribe(topics=("runs", "recordings"))
        heard: list[Any] = []
        follower = _follower(server)
        run = _start(server, follower)
        started = _next(events, heard, lambda e: e.topic == "recordings")
        assert started.data["event"] == "started"
        rec = started.data["recording"]
        assert list(rec) == list(RECORDING_FIELDS)
        assert {k: rec[k] for k in ("run_id", "app", "key", "robot_id", "camera", "state", "ended_at",
                                    "expires_at", "problem", "saved")} == {
            "run_id": run["id"], "app": "camera", "key": "acme/camera", "robot_id": follower, "camera": "wrist",
            "state": "recording", "ended_at": None, "expires_at": None, "problem": None, "saved": 0}
        assert (rec["width"], rec["height"]) == (640, 480)
        _wait(lambda: _recording(server, run["id"])["to_ms"] >= 6000, timeout=30)
        assert _ok(server, "GET", "/v0/recordings")["recordings"][0]["run_id"] == run["id"]

        # A marker file keeps recordings out of search and backups.
        folder = recordings_dir() / run["id"]
        assert os.stat(recordings_dir()).st_mode & 0o777 == 0o700
        assert os.stat(folder).st_mode & 0o777 == 0o700
        assert {p.name for p in folder.iterdir()} >= {"recording.json", "init.mp4", "fragments.jsonl",
                                                       "stills.bin", "summary.bin", "parts", "chunk-000001.m4s"}
        for path in folder.iterdir():
            if path.is_file():
                assert os.stat(path).st_mode & 0o777 == 0o600, path
        mark = ".metadata_never_index" if sys.platform == "darwin" else "CACHEDIR.TAG"
        assert (recordings_dir() / mark).is_file()
        assert not str(folder).startswith(str(server.clips.clips_dir))

        status, headers, still = _bytes(server, f"/v0/recordings/{run['id']}/still/2.jpg")
        assert status == 200 and headers["content-type"] == "image/jpeg"
        assert cv2.imdecode(__import__("numpy").frombuffer(still, "uint8"), cv2.IMREAD_COLOR).shape[1] == 160

        # A growing recording never changes a cached cut.
        url = f"/v0/recordings/{run['id']}/part/1000-4000.mp4"
        status, headers, whole = _bytes(server, url)
        assert status == 200 and headers["content-type"] == "video/mp4" and headers["accept-ranges"] == "bytes"
        assert whole[4:8] == b"ftyp" and b"avcC" in whole
        status, headers, head = _bytes(server, url, {"Range": "bytes=0-1"})
        assert (status, head, headers["content-range"]) == (206, whole[:2], f"bytes 0-1/{len(whole)}")
        status, headers, _ = _bytes(server, url, {"Range": f"bytes={len(whole)}-"})
        assert status == 416 and headers["content-range"] == f"bytes */{len(whole)}"
        part = tmp_path / "part.mp4"
        part.write_bytes(whole)
        least = 27 if codec == "fake" else 10                 # the real codec may skip what it can't afford
        assert least <= len(_video_frames(part)) <= 31        # the hub's real 10 a second
        time.sleep(1.2)
        assert _bytes(server, url)[2] == whole
        for bad in ("abc-4000", "1000-1500", "1000-x"):
            status, _, body = _bytes(server, f"/v0/recordings/{run['id']}/part/{bad}.mp4")
            assert status == 400 and json.loads(body)["error"]["code"] == "bad_request", bad

        job = _ok(server, "POST", f"/v0/recordings/{run['id']}/clip", {"kind": "part", "from_ms": 1000,
                                                                       "to_ms": 4000}, status=202)["job"]
        assert (job["kind"], job["target"], job["steps"]) == ("clip", run["id"], ["cut"])
        done = _job(server, job["id"])
        assert done["state"] == "done", done
        clip = done["result"]["clip"]
        assert list(clip) == list(CLIP_FIELDS)
        assert (clip["kind"], clip["speed"], clip["run_id"]) == ("part", 1, run["id"])
        # mp4.pick: the part starts at the second's keyframe, up to 200 ms late when that second's first picture
        # was dropped, and ends with the last picture that starts before 4000 ms, which lasts until the next one:
        # 100 ms after it at the camera's 10 a second, more when a real camera's picture comes late (3104 seen).
        assert 2800 <= clip["duration_ms"] <= 3200, clip
        entry = json.loads(index_path().read_text())["clips"][-1]
        assert Path(entry["path"]).parent == server.clips.clips_dir
        assert least <= len(_video_frames(Path(entry["path"]))) <= 31
        _wait(lambda: _recording(server, run["id"])["saved"] == 1)
        status, answer = _call(server, "POST", f"/v0/recordings/{run['id']}/clip", {"kind": "summary"})
        assert (status, answer["error"]["code"]) == (409, "too_short")
        assert answer["error"]["message"] == "This run is too short for a summary. Save it as a part."

        took = _stop_ms(server, run["id"])
        assert took < STOP_MS, took
        _wait(lambda: _recording(server, run["id"])["state"] == "ended", timeout=20)
        ended = _recording(server, run["id"])
        assert ended["expires_at"] == ended["ended_at"] + 86_400_000 and ended["problem"] is None
        assert ended["to_ms"] >= 6000 and ended["dropped_ms"] == 0
        # The API says ended a moment before recording.json does: the file is written after, off the lock.
        _wait(lambda: not list(folder.glob("chunk-*"))
              or json.loads((folder / "recording.json").read_text())["state"] == "ended", timeout=10)

        # The next run removes the last unsaved recording and keeps a saved-from one.
        second = _start(server, follower)
        _wait(lambda: any(r["run_id"] == second["id"] and r["to_ms"] >= 2000
                          for r in _ok(server, "GET", "/v0/recordings")["recordings"]), timeout=20)
        _stop_ms(server, second["id"])
        _wait(lambda: _recording(server, second["id"])["state"] == "ended", timeout=20)
        third = _start(server, follower)
        listed = {r["run_id"] for r in _ok(server, "GET", "/v0/recordings")["recordings"]}
        assert run["id"] in listed and second["id"] not in listed
        assert not (recordings_dir() / second["id"]).exists()

        _wait(lambda: third["id"] in {r["run_id"] for r in _ok(server, "GET", "/v0/recordings")["recordings"]},
              timeout=20)
        assert _ok(server, "DELETE", f"/v0/recordings/{third['id']}", {}) == {"removed": third["id"]}
        assert _ok(server, "GET", f"/v0/runs/{third['id']}")["run"]["state"] == "running"
        status, answer = _call(server, "GET", f"/v0/recordings/{third['id']}")
        assert (status, answer["error"]["code"]) == (404, "not_found")
        time.sleep(1.0)
        assert third["id"] not in {r["run_id"] for r in _ok(server, "GET", "/v0/recordings")["recordings"]}
        _stop_ms(server, third["id"])
        assert opens.calls == []                    # every picture came from the app's ring

        # No recordings event precedes the runs event that caused it.
        _drain(events, heard)
        def seq(topic: str, run_id: str, what: Callable[[dict[str, Any]], bool]) -> int:
            key = "run" if topic == "runs" else "recording"
            found = [e.seq for e in heard if e.topic == topic and e.data[key].get("id" if topic == "runs" else
                                                                            "run_id") == run_id and what(e.data)]
            assert found, (topic, run_id)
            return found[0]
        for rid in (run["id"], second["id"]):
            assert seq("runs", rid, lambda d: d["run"]["state"] == "running") < seq(
                "recordings", rid, lambda d: d["event"] == "started")
            assert seq("runs", rid, lambda d: d["run"]["state"] in ENDED) < seq(
                "recordings", rid, lambda d: d["event"] == "ended")
        assert seq("runs", third["id"], lambda d: d["run"]["state"] == "starting") < seq(
            "recordings", second["id"], lambda d: d["event"] == "removed")       # removed by the next run's start
    finally:
        server.stop()


@pytest.mark.timeout(240)
def test_a_hung_recorder_never_slows_the_run_its_stop_or_the_next_run(
    tmp_path: Path, home: Path, fake_encoder: None, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The child never reads stdin, so it keeps no whole second and its recording is removed after the kill."""
    _install(tmp_path, "camera")
    monkeypatch.setattr(recordings_mod, "END_KILL_S", 2.0)
    monkeypatch.setattr(recordings_mod, "STALL_S", 1000.0)
    hung = [sys.executable, "-c", "import time\nwhile True: time.sleep(60)"]
    server = EngineServer(deps=ServeDeps(camera_source=Opens(), recorder_argv=lambda: hung),
                          clips_dir=home / "Movies" / "Robot App Store")
    server.start()
    try:
        events, _, _ = server.bus.subscribe(topics=("recordings",))
        follower = _follower(server)
        run = _start(server, follower)
        _wait(lambda: any(r["run_id"] == run["id"] for r in _ok(server, "GET", "/v0/recordings")["recordings"]),
              timeout=20)
        _wait(lambda: _recording(server, run["id"])["dropped_ms"] > 2000, timeout=30)
        child = server.recordings._live[run["id"]].child
        assert child is not None and child.poll() is None
        frames_before = server.frames.hub(0).pictures
        # The hub never waits on the hung child: it goes on taking the app's pictures (10 a second; a loaded
        # runner may take longer than 0.7 s to hand out 7).
        _wait(lambda: server.frames.hub(0).pictures - frames_before >= 7, timeout=10)
        took = _stop_ms(server, run["id"])
        assert took < STOP_MS, took
        began = time.monotonic()
        second = _start(server, follower)
        assert time.monotonic() - began < 30
        heard: list[dict[str, Any]] = []
        deadline = time.monotonic() + 20
        while not any(e["event"] == "removed" and e["recording"]["run_id"] == run["id"] for e in heard):
            assert time.monotonic() < deadline, heard
            event = events.next(1.0)
            if event is not None:
                heard.append(event.data)
        changed = [e for e in heard if e["recording"]["run_id"] == run["id"] and e["event"] == "changed"]
        assert changed and changed[0]["recording"]["dropped_ms"] > 0
        removed = next(e for e in heard if e["event"] == "removed")["recording"]
        assert (removed["state"], removed["problem"]) == ("ended", "encoder_failed")
        assert removed["dropped_ms"] > 2000
        assert child.poll() is not None
        _stop_ms(server, second["id"])
    finally:
        server.stop()


@pytest.mark.timeout(240)
def test_a_crashed_recorder_and_a_full_disk_end_the_recording_never_the_run(
    tmp_path: Path, home: Path, fake_encoder: None,
) -> None:
    _install(tmp_path, "camera")
    free = {"bytes": 50 * 1024**3}
    server = EngineServer(deps=ServeDeps(camera_source=Opens(), disk_free=lambda _path: free["bytes"]),
                          clips_dir=home / "Movies" / "Robot App Store")
    server.start()
    try:
        follower = _follower(server)

        run = _start(server, follower)
        _wait(lambda: run["id"] in server.recordings._live and server.recordings._live[run["id"]].child is not None,
              timeout=20)
        # Listed only once its first picture is in; until then GET /v0/recordings/<id> answers 404.
        _wait(lambda: any(r["run_id"] == run["id"] for r in _ok(server, "GET", "/v0/recordings")["recordings"])
              and _recording(server, run["id"])["to_ms"] >= 3000, timeout=30)
        child = server.recordings._live[run["id"]].child
        os.killpg(child.pid, signal.SIGKILL)
        _wait(lambda: _recording(server, run["id"])["state"] == "ended", timeout=20)
        rec = _recording(server, run["id"])
        assert rec["problem"] == "encoder_failed" and rec["to_ms"] >= 3000
        assert _ok(server, "GET", f"/v0/runs/{run['id']}")["run"]["state"] == "running"
        status, _, data = _bytes(server, f"/v0/recordings/{run['id']}/part/0-3000.mp4")
        assert status == 200 and data[4:8] == b"ftyp"
        assert _stop_ms(server, run["id"]) < STOP_MS

        run = _start(server, follower)
        _wait(lambda: any(r["run_id"] == run["id"] for r in _ok(server, "GET", "/v0/recordings")["recordings"])
              and _recording(server, run["id"])["to_ms"] >= 2000, timeout=30)
        free["bytes"] = 100 * 1024**2
        _wait(lambda: _recording(server, run["id"])["state"] == "ended", timeout=20)
        rec = _recording(server, run["id"])
        assert rec["problem"] == "disk_full" and rec["to_ms"] >= 2000
        assert _ok(server, "GET", f"/v0/runs/{run['id']}")["run"]["state"] == "running"
        assert _stop_ms(server, run["id"]) < STOP_MS

        # Under 1 GiB free at start: the run starts with an empty recording that goes with it.
        free["bytes"] = 900 * 1024**2
        run = _start(server, follower)
        rec = _recording(server, run["id"])
        assert (rec["state"], rec["problem"], rec["to_ms"]) == ("ended", "disk_full", 0)
        assert not (recordings_dir() / run["id"]).exists()
        _stop_ms(server, run["id"])
        _wait(lambda: _call(server, "GET", f"/v0/recordings/{run['id']}")[0] == 404, timeout=10)
    finally:
        server.stop()

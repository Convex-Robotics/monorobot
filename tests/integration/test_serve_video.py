"""``/v0/video`` over HTTP: the codec's states, both switches and the ``codec`` job.

The codec's download goes to a loopback host (``MONOROBOT_OPENH264_URL`` with the test seams), never the codec's own
host. With ``MONOROBOT_OPENH264`` set, the real library is served from loopback and checked in a child.
"""

from __future__ import annotations

import bz2
import http.client
import json
import os
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from monorobot.serve.deps import ServeDeps
from monorobot.serve.server import EngineServer
from monorobot.video import codec
from monorobot.video.codec import Choice
from tests.unit.video_helpers import Answer, CodecHost, StandIn, pin_for, stand_in

pytestmark = pytest.mark.integration

NOTICE = "OpenH264 Video Codec provided by Cisco Systems, Inc."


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


def _wait(check: Callable[[], bool], timeout: float = 20.0) -> None:
    deadline = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.02)


def _job(server: EngineServer, job_id: str, timeout: float = 60.0) -> dict[str, Any]:
    _wait(lambda: _ok(server, "GET", f"/v0/jobs/{job_id}")["job"]["state"] in ("done", "failed", "cancelled"),
          timeout)
    return _ok(server, "GET", f"/v0/jobs/{job_id}")["job"]


def _words(server: EngineServer) -> list[str]:
    return _ok(server, "GET", "/v0/health")["capabilities"]


def _serve(tmp_path: Path, deps: ServeDeps | None = None) -> EngineServer:
    server = EngineServer(deps=deps, clips_dir=tmp_path / "Clips")
    server.start()
    return server


@pytest.fixture
def host() -> Iterator[CodecHost]:
    made = CodecHost()
    yield made
    made.close()


def test_under_the_interlock_the_codec_is_missing_and_never_fetched(tmp_path: Path) -> None:
    server = _serve(tmp_path)
    try:
        assert _ok(server, "GET", "/v0/video") == {"record_runs": True, "codec": {
            "name": "OpenH264", "version": "2.7.0", "state": "missing", "notice": NOTICE}}
        words = _words(server)
        assert "video" in words and "clips" not in words
        assert _ok(server, "GET", "/v0/jobs")["jobs"] == []                 # serve started no download
        job = _ok(server, "POST", "/v0/video/codec", {}, status=202)["job"]
        assert (job["kind"], job["target"], job["steps"]) == ("codec", "", ["download", "verify", "check"])
        done = _job(server, job["id"])
        assert (done["state"], done["error"]["code"]) == ("failed", "offline")      # no host without a seam
        assert _ok(server, "GET", "/v0/video")["codec"]["state"] == "missing"
    finally:
        server.stop()


def test_both_switches_over_http_with_their_events_and_health(tmp_path: Path, fake_encoder: None) -> None:
    server = _serve(tmp_path)
    try:
        events, _, _ = server.bus.subscribe(topics=("video",))
        assert _ok(server, "GET", "/v0/video")["codec"] == {
            "name": "OpenH264", "version": "fake", "state": "ready", "notice": NOTICE}
        assert "clips" in _words(server)
        off = _ok(server, "PATCH", "/v0/video", {"codec_enabled": False})
        assert off["codec"]["state"] == "off" and "clips" not in _words(server)
        event = events.next(2.0)
        assert event is not None and event.data == {"event": "changed", "video": off}
        status, refused = _call(server, "POST", "/v0/video/codec", {})
        assert (status, refused["error"]["code"], refused["error"]["info"]) == (
            503, "clips_unavailable", {"reason": "off"})
        assert refused["error"]["message"] == "Clips are off. Turn on the video codec in Settings."
        on = _ok(server, "PATCH", "/v0/video", {"codec_enabled": True, "record_runs": False})
        assert on == {"record_runs": False, "codec": {
            "name": "OpenH264", "version": "fake", "state": "ready", "notice": NOTICE}}
        assert "clips" in _words(server)
        assert json.loads((Path(os.environ["MONOROBOT_HOME"]) / "video.json").read_text())["record_runs"] is False
    finally:
        server.stop()


@pytest.mark.parametrize("body", [{}, {"record_runs": "yes"}, {"codec_enabled": 1}, {"other": True}])
def test_a_patch_names_a_switch_true_or_false(tmp_path: Path, body: dict[str, Any]) -> None:
    server = _serve(tmp_path)
    try:
        status, answer = _call(server, "PATCH", "/v0/video", body)
        assert (status, answer["error"]["code"]) == (400, "bad_request")
    finally:
        server.stop()


def test_the_codec_is_fetched_verified_and_checked_at_start(
    tmp_path: Path, host: CodecHost, switch_env,
) -> None:
    lib: StandIn = stand_in()
    host.answers["/" + lib.pin.archive] = Answer(lib.archive)
    switch_env(MONOROBOT_TEST_SEAMS="1", MONOROBOT_OPENH264_URL=host.url)
    checked: list[Choice] = []
    deps = ServeDeps(codec_pin=lambda: lib.pin, codec_check=lambda choice, **_: checked.append(choice) or "2.7.0.0")
    server = _serve(tmp_path, deps)
    try:
        jobs = [j for j in _ok(server, "GET", "/v0/jobs")["jobs"] if j["kind"] == "codec"]
        assert len(jobs) == 1                                               # serve started it itself
        done = _job(server, jobs[0]["id"])
        assert done["state"] == "done", done
        assert done["result"]["codec"]["state"] == "ready"
        _wait(lambda: _ok(server, "GET", "/v0/video")["codec"]["state"] == "ready")
        assert "clips" in _words(server)
        assert host.calls == ["/" + lib.pin.archive]
        library = codec.library_dir() / lib.pin.library
        assert library.read_bytes() == lib.library and checked == [Choice(library=str(library),
                                                                          sha256=lib.pin.library_sha256)]
        assert os.stat(codec.library_dir()).st_mode & 0o777 == 0o700
        assert os.stat(library).st_mode & 0o777 == 0o600
        assert sorted(p.name for p in codec.library_dir().iterdir()) == [lib.pin.library]     # no .bz2 left
        answer = json.dumps(_ok(server, "GET", "/v0/video")) + json.dumps(done)
        assert str(codec.library_dir()) not in answer                       # no path in any answer
    finally:
        server.stop()


def test_a_host_that_serves_another_file_fails_verify(tmp_path: Path, host: CodecHost, switch_env) -> None:
    lib = stand_in()
    other = stand_in()
    host.answers["/" + lib.pin.archive] = Answer(other.archive[: lib.pin.archive_size].ljust(lib.pin.archive_size,
                                                                                             b"\x00"))
    switch_env(MONOROBOT_TEST_SEAMS="1", MONOROBOT_OPENH264_URL=host.url)
    server = _serve(tmp_path, ServeDeps(codec_pin=lambda: lib.pin))
    try:
        [job] = [j for j in _ok(server, "GET", "/v0/jobs")["jobs"] if j["kind"] == "codec"]
        done = _job(server, job["id"])
        assert (done["state"], done["error"]["code"]) == ("failed", "damaged_download")
        _wait(lambda: _ok(server, "GET", "/v0/video")["codec"]["state"] == "failed")
        assert "clips" not in _words(server)
        assert not codec.library_dir().exists() or list(codec.library_dir().iterdir()) == []
    finally:
        server.stop()


def test_the_real_library_named_by_monorobot_openh264_is_ready_with_no_download(
    tmp_path: Path, openh264_library: Path,
) -> None:
    server = _serve(tmp_path)
    try:
        assert _ok(server, "GET", "/v0/video")["codec"] == {
            "name": "OpenH264", "version": "2.7.0", "state": "ready", "notice": NOTICE}
        assert "clips" in _words(server) and not codec.library_dir().exists()
        job = _ok(server, "POST", "/v0/video/codec", {}, status=202)["job"]
        assert _job(server, job["id"])["state"] == "done"                  # the check loads it in a child
    finally:
        server.stop()


def test_the_real_library_downloaded_from_loopback_is_checked_in_a_child(
    tmp_path: Path, host: CodecHost, switch_env, openh264_library: Path,
) -> None:
    library = openh264_library.read_bytes()
    archive = bz2.compress(library, 9)
    real = codec.platform_pin()
    assert real is not None
    pin = pin_for(library, archive, real.library)
    assert pin.library_sha256 == real.library_sha256
    host.answers["/" + pin.archive] = Answer(archive)
    switch_env(MONOROBOT_OPENH264=None, MONOROBOT_TEST_SEAMS="1", MONOROBOT_OPENH264_URL=host.url)
    server = _serve(tmp_path, ServeDeps(codec_pin=lambda: pin))
    try:
        [job] = [j for j in _ok(server, "GET", "/v0/jobs")["jobs"] if j["kind"] == "codec"]
        done = _job(server, job["id"])
        assert done["state"] == "done", done
        _wait(lambda: "clips" in _words(server))
        assert codec.installed(pin) == codec.library_dir() / real.library
    finally:
        server.stop()


def test_no_codec_job_answer_names_a_path(tmp_path: Path, host: CodecHost, switch_env) -> None:
    """A stand-in library is fetched and checked for real in a child, which refuses it; then the codec's folder
    can't be written. Each job's answer says why in fixed words; the home and the library's path stay in the log."""
    lib = stand_in()
    host.answers["/" + lib.pin.archive] = Answer(lib.archive)
    switch_env(MONOROBOT_TEST_SEAMS="1", MONOROBOT_OPENH264_URL=host.url)
    server = _serve(tmp_path, ServeDeps(codec_pin=lambda: lib.pin))
    home = os.environ["MONOROBOT_HOME"]
    try:
        [job] = [j for j in _ok(server, "GET", "/v0/jobs")["jobs"] if j["kind"] == "codec"]
        refused = _job(server, job["id"])
        assert (refused["state"], refused["error"]["code"], refused["error"]["info"]) == (
            "failed", "clips_unavailable", {"reason": "failed"})
        codec.library_dir().mkdir(parents=True, exist_ok=True)
        codec.library_dir().chmod(0o500)                                     # the .bz2 can't be written
        try:
            _wait(lambda: _ok(server, "GET", "/v0/video")["codec"]["state"] == "failed")
            again = _job(server, _ok(server, "POST", "/v0/video/codec", {}, status=202)["job"]["id"])
        finally:
            codec.library_dir().chmod(0o700)
        assert again["state"] == "failed" and again["error"]["code"] == "internal", again
        for answer in (refused, again, _ok(server, "GET", "/v0/video"), _ok(server, "GET", "/v0/jobs")):
            text = json.dumps(answer)
            assert home not in text and str(tmp_path) not in text and lib.pin.library not in text, text
    finally:
        server.stop()

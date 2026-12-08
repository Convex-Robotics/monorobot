"""Camera previews over HTTP: MJPEG from serve's camera or a run's ring.

The synthetic cameras' pictures carry their frame number, which the reader reads back from the JPEG.
"""

from __future__ import annotations

import http.client
import json
import shutil
import socket
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from monorobot import proc
from monorobot.devices.camera.synthetic import _GLYPHS, DIGIT_SCALE
from monorobot.devices.camera.usb import USBCamera
from monorobot.packaging import envs
from monorobot.packaging.build import build_mrbot
from monorobot.packaging.install import InstallOrigin, install_mrbot
from monorobot.serve.deps import ServeDeps
from monorobot.serve.server import MAX_BINARY_STREAMS, EngineServer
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
description = "A preview fixture."
license = "MIT"
"""
ENDED = ("stopped", "exited", "failed")
BOUNDARY_LINE = b"--mrframe\r\n"


class Opens:
    def __init__(self) -> None:
        self.calls: list[int] = []
        self.cameras: list[USBCamera] = []

    def __call__(self, index: int) -> USBCamera | None:
        self.calls.append(index)
        camera = USBCamera(device_index=index, name=f"preview_{index}")
        if not camera.connect():
            return None
        self.cameras.append(camera)
        return camera

    @property
    def open_now(self) -> int:
        return sum(1 for camera in self.cameras if camera.is_connected())


@pytest.fixture
def fake_cameras(switch_env) -> None:
    switch_env(MONOROBOT_FAKE_CAMERAS="1")


@pytest.fixture
def opens() -> Opens:
    return Opens()


def _serve(deps: ServeDeps) -> Iterator[EngineServer]:
    server = EngineServer(deps=deps)
    server.start()
    try:
        yield server
    finally:
        server.stop()
        assert not [r for r in server.runs.list() if r["state"] not in ENDED], "a run outlived serve"


@pytest.fixture
def engine(fake_cameras: None, opens: Opens) -> Iterator[EngineServer]:
    yield from _serve(ServeDeps(camera_source=opens))


def _call(server: EngineServer, method: str, path: str, body: Any = None, *, token: bool = True) -> tuple[int, Any]:
    conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=20)
    try:
        headers = {"Host": server.host_header}
        if token:
            headers["Authorization"] = f"Bearer {server.token}"
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        conn.request(method, path, body=data, headers=headers)
        resp = conn.getresponse()
        return resp.status, json.loads(resp.read())
    finally:
        conn.close()


def _ok(server: EngineServer, method: str, path: str, body: Any = None) -> Any:
    status, answer = _call(server, method, path, body)
    assert status == 200, answer
    return answer


class Mjpeg:
    def __init__(self, server: EngineServer, path: str) -> None:
        self.sock = socket.create_connection(("127.0.0.1", server.port), timeout=10)
        head = (f"GET {path} HTTP/1.1\r\nHost: {server.host_header}\r\n"
                f"Authorization: Bearer {server.token}\r\n\r\n")
        self.sock.sendall(head.encode("ascii"))
        self.file = self.sock.makefile("rb")
        status_line = self.file.readline().decode("latin-1")
        self.status = int(status_line.split(" ")[1])
        self.headers: dict[str, str] = {}
        while (line := self.file.readline()) not in (b"\r\n", b""):
            name, _, value = line.decode("latin-1").partition(":")
            self.headers[name.strip().lower()] = value.strip()

    def json(self) -> Any:
        return json.loads(self.file.read(int(self.headers["content-length"])))

    def part(self) -> tuple[dict[str, str], bytes]:
        line = self.file.readline()
        while line == b"\r\n":
            line = self.file.readline()
        assert line == BOUNDARY_LINE, line
        headers: dict[str, str] = {}
        while (line := self.file.readline()) != b"\r\n":
            assert line, "the stream ended inside a part"
            name, _, value = line.decode("latin-1").partition(":")
            headers[name.strip().lower()] = value.strip()
        body = self.file.read(int(headers["content-length"]))
        assert self.file.read(2) == b"\r\n"
        return headers, body

    def pictures(self, count: int) -> list[bytes]:
        return [self.part()[1] for _ in range(count)]

    def keep_reading(self) -> None:
        """Read on a thread, so serve is never held up by an unread socket."""
        def read() -> None:
            try:
                while True:
                    self.seen.append(self.part()[1])
            except (OSError, ValueError, KeyError, AssertionError):
                return

        self.seen: list[bytes] = []
        self.sock.settimeout(None)       # a run starting on the camera sends nothing for a while; close() ends it
        self._reader = threading.Thread(target=read, daemon=True, name="test-mjpeg-reader")
        self._reader.start()

    def close(self) -> None:
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.sock.close()
        reader = getattr(self, "_reader", None)
        if reader is not None:
            reader.join(5)
        self.file.close()


def _decode(jpeg: bytes) -> np.ndarray:
    picture = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    assert picture is not None, "not a JPEG"
    return picture


def frame_number(jpeg: bytes) -> int | None:
    """The synthetic camera's frame number, read back from its digits at the top left."""
    gray = cv2.cvtColor(_decode(jpeg), cv2.COLOR_BGR2GRAY)
    s = DIGIT_SCALE
    digits = ""
    for position in range(8):
        cells = np.zeros((5, 4), dtype=bool)
        for row in range(5):
            for column in range(4):
                y, x = s + row * s + s // 2, s + position * 4 * s + column * s + s // 2
                if x >= gray.shape[1]:
                    return int(digits) if digits else None
                value = int(gray[y, x])
                if 60 <= value <= 190:
                    return int(digits) if digits else None      # neither black nor white: past the number
                cells[row, column] = value < 60
        if cells[:, 3].any():                                     # the gap after a digit is white
            break
        found = next((digit for digit, glyph in _GLYPHS.items() if np.array_equal(glyph, cells[:, :3])), None)
        if found is None:
            break
        digits += found
    return int(digits) if digits else None


def _wait(check: Callable[[], bool], timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.02)


def test_a_camera_slot_streams_jpeg_parts_about_10_a_second(engine: EngineServer, opens: Opens) -> None:
    started = time.monotonic()
    stream = Mjpeg(engine, "/v0/cameras/0.mjpeg")
    try:
        assert stream.status == 200
        assert stream.headers["content-type"] == "multipart/x-mixed-replace; boundary=mrframe"
        assert stream.headers["cache-control"] == "no-store"
        assert "content-length" not in stream.headers
        parts = [stream.part() for _ in range(3)]
        assert time.monotonic() - started < 1.0, "three pictures took over a second"
        for headers, jpeg in parts:
            assert headers["content-type"] == "image/jpeg"
            assert int(headers["content-length"]) == len(jpeg)
            assert jpeg[:2] == b"\xff\xd8" and jpeg[-2:] == b"\xff\xd9"
            assert _decode(jpeg).shape == (480, 640, 3)          # at most 640 wide
        numbers = [frame_number(jpeg) for _, jpeg in parts]
        assert all(n is not None for n in numbers), numbers
        assert all(b > a for a, b in zip(numbers, numbers[1:], strict=False)), numbers
        # About 10 a second, not the camera's 30: five more pictures take about half a second.
        first = time.monotonic()
        stream.pictures(5)
        assert time.monotonic() - first >= 0.35
        assert opens.calls == [0]
    finally:
        stream.close()
    _wait(lambda: engine.open_binary_streams == 0 and opens.open_now == 0)   # the last one gone: closed


def test_four_previews_share_one_camera_and_a_fifth_is_busy(engine: EngineServer, opens: Opens) -> None:
    streams = [Mjpeg(engine, "/v0/cameras/0.mjpeg") for _ in range(MAX_BINARY_STREAMS)]
    try:
        for stream in streams:
            assert stream.status == 200
            assert stream.part()[1][:2] == b"\xff\xd8"
        assert engine.open_binary_streams == MAX_BINARY_STREAMS
        status, answer = _call(engine, "GET", "/v0/cameras/0.mjpeg")
        assert (status, answer["error"]["code"]) == (503, "busy")
        assert opens.calls == [0]                                 # one capture for all four
        assert engine.frames.hub(0).subscribers == MAX_BINARY_STREAMS
    finally:
        for stream in streams:
            stream.close()
    _wait(lambda: engine.open_binary_streams == 0 and opens.open_now == 0)


def test_no_camera_and_the_other_refusals_answer_json(engine: EngineServer, opens: Opens) -> None:
    follower = _ok(engine, "POST", "/v0/robots", {"via": "sim", "type": "sim_so101_follower"})["robot"]["id"]
    _ok(engine, "PATCH", f"/v0/robots/{follower}", {"cameras": [{"name": "top", "index": 3}]})
    cases = [
        ("/v0/cameras/5.mjpeg", 404, "no_camera"),                 # only test camera 1 exists
        ("/v0/cameras/100.mjpeg", 404, "no_camera"),
        (f"/v0/robots/{follower}/cameras/wrist.mjpeg", 404, "no_camera"),
        (f"/v0/robots/{follower}/cameras/top.mjpeg", 404, "no_camera"),   # named, but that slot has no camera
        ("/v0/robots/sim-follower-9/cameras/wrist.mjpeg", 404, "robot_unknown"),
    ]
    for path, status, code in cases:
        got, answer = _call(engine, "GET", path)
        assert (got, answer["error"]["code"]) == (status, code), path
        if code == "no_camera":
            assert answer["error"]["message"] == "No camera on this robot."
    assert _call(engine, "GET", "/v0/cameras/0.mjpeg", token=False)[0] == 401
    assert opens.calls == [5, 3]                                   # tried, refused by the interlock
    assert engine.open_binary_streams == 0


def test_a_client_that_leaves_while_no_picture_comes_frees_its_stream(engine: EngineServer, opens: Opens) -> None:
    engine.frames.release(0, "r_000000000001")                   # as if a run were starting on it
    stream = Mjpeg(engine, "/v0/cameras/0.mjpeg")
    assert stream.status == 200
    assert engine.open_binary_streams == 1 and opens.calls == []
    stream.close()
    _wait(lambda: engine.open_binary_streams == 0, timeout=5)
    assert engine.frames.hub(0).subscribers == 0
    engine.frames.end_run(0, "r_000000000001")


def test_stopping_serve_ends_a_preview_and_closes_the_camera(fake_cameras: None, opens: Opens) -> None:
    server = EngineServer(deps=ServeDeps(camera_source=opens))
    server.start()
    stream = Mjpeg(server, "/v0/cameras/0.mjpeg")
    try:
        assert stream.part()[1][:2] == b"\xff\xd8"
        server.stop()
        assert server.open_binary_streams == 0
        assert opens.open_now == 0
    finally:
        stream.close()


@pytest.fixture
def fake_uv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, switch_env) -> Iterator[FakeUv]:
    for var in (envs.ENGINE_WHEEL_ENV, envs.ENGINE_SOURCE_ENV, envs.ENGINE_ID_ENV, envs.PYTHON_ENV, "UV_CACHE_DIR"):
        monkeypatch.delenv(var, raising=False)
    switch_env(MONOROBOT_ENV_NO_ROBOT_EXTRAS="1")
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


def _run(server: EngineServer, run_id: str) -> dict[str, Any]:
    return _ok(server, "GET", f"/v0/runs/{run_id}")["run"]


def _rising(stream: Mjpeg, count: int) -> list[int]:
    numbers = [frame_number(jpeg) for jpeg in stream.pictures(count)]
    assert all(n is not None for n in numbers), numbers
    assert all(b > a for a, b in zip(numbers, numbers[1:], strict=False)), numbers
    return numbers  # type: ignore[return-value]


@pytest.mark.timeout(180)
def test_during_a_run_the_robot_camera_streams_from_the_apps_ring(
    tmp_path: Path, home: Path, fake_cameras: None, opens: Opens,
) -> None:
    _install(tmp_path, "camera")
    open_at_spawn: list[int] = []

    def spawn(argv: list[str], **kwargs: Any) -> Any:
        open_at_spawn.append(opens.open_now)                    # serve's camera, when the app starts
        return proc.spawn_group(argv, **kwargs)

    for server in _serve(ServeDeps(camera_source=opens, spawn=spawn)):
        follower = _ok(server, "POST", "/v0/robots", {"via": "sim", "type": "sim_so101_follower"})["robot"]["id"]
        _ok(server, "PATCH", f"/v0/robots/{follower}", {"cameras": [{"name": "wrist", "index": 0}]})
        status, scan = _call(server, "POST", "/v0/cameras/scan", {})
        assert status == 202
        _wait(lambda: _ok(server, "GET", f"/v0/jobs/{scan['job']['id']}")["job"]["state"] == "done")

        # Idle: serve opens the camera itself.
        before = Mjpeg(server, f"/v0/robots/{follower}/cameras/wrist.mjpeg")
        try:
            assert before.status == 200
            _rising(before, 3)
            assert opens.calls == [0] and opens.open_now == 1
            before.keep_reading()                                # this preview stays open through the run

            run = _ok(server, "POST", "/v0/runs", {"app": "camera", "robot_id": follower})["run"]
            assert run["cameras"] == [{"name": "wrist", "index": 0, "role": "front"}]
            deadline = time.monotonic() + 90
            while (state := _run(server, run["id"]))["state"] != "running":
                assert state["state"] == "starting", state
                assert time.monotonic() < deadline, "the run didn't start"
                time.sleep(0.05)
            assert open_at_spawn == [0]                          # serve let go of it before the app started
            _wait(lambda: server.frames.hub(0).mode == "ring")
            camera = next(c for c in _ok(server, "GET", "/v0/cameras")["cameras"] if c["index"] == 0)
            assert camera["in_use_by"] == run["id"]
            assert camera["attached_to"] == [{"robot_id": follower, "name": "wrist"}]

            # The open preview goes on, and a new one shows the app's camera: its frame numbers keep rising.
            seen = len(before.seen)
            _wait(lambda: len(before.seen) >= seen + 3, timeout=30)
            with server.frames.subscribe(0) as probe:
                frame = probe.next(5.0)
                assert frame is not None and frame.source == "ring"
            during = Mjpeg(server, f"/v0/robots/{follower}/cameras/wrist.mjpeg")
            try:
                assert during.status == 200
                _rising(during, 4)
            finally:
                during.close()
            slot = Mjpeg(server, "/v0/cameras/0.mjpeg")              # the picker's route reads the same ring
            try:
                _rising(slot, 2)
            finally:
                slot.close()
            assert opens.calls == [0]                              # serve never opened it during the run

            server.runs.request_stop(run["id"], "stop_button")
            _wait(lambda: _run(server, run["id"])["state"] in ENDED, timeout=30)
            assert _run(server, run["id"])["state"] == "stopped"

            # After the run, serve opens the camera itself again for the preview still open.
            _wait(lambda: server.frames.hub(0).mode == "idle")
            _wait(lambda: opens.calls == [0, 0] and opens.open_now == 1, timeout=10)
            with server.frames.subscribe(0) as probe:
                frame = probe.next(5.0)
                assert frame is not None and frame.source == "camera"
            seen = len(before.seen)
            _wait(lambda: len(before.seen) >= seen + 3)
        finally:
            before.close()
        _wait(lambda: server.open_binary_streams == 0 and opens.open_now == 0)

"""What the Stop tests share: a serve with fixture apps on simulated arms, its HTTP routes, and ways to watch an arm.

An arm's state file is written at least once a second and at once on a stop; its driver's telemetry
(60 frames a second) gives finer timings. No hardware, no network.
"""

from __future__ import annotations

import contextlib
import http.client
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import zmq

from monorobot.hal.adapters.sim_so101 import _state
from monorobot.hal.rpc_protocol import decode_telemetry
from monorobot.packaging import envs
from monorobot.packaging.build import build_mrbot
from monorobot.packaging.install import InstallOrigin, install_mrbot
from monorobot.serve.deps import ServeDeps
from monorobot.serve.run_plan import runs_dir
from monorobot.serve.server import SHELL_KEY_HEADER, EngineServer
from tests.unit.fake_uv import FakeUv, write_fake_uv

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = REPO_ROOT / "tests" / "fixtures" / "apps"
STORE = InstallOrigin("store", owner="acme", signed_by="acme", via="app", robot_id="sim-follower-1")
PYPROJECT = """[project]
name = "{name}"
version = "0.1.0"
requires-python = ">=3.12"
dependencies = ["monorobot"]

[tool.monorobot]
description = "A run fixture."
license = "MIT"
"""
ENDED = ("stopped", "exited", "failed")
ACTIVE = ("starting", "running", "stopping")


def use_fake_uv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, switch_env: Callable[..., None]) -> FakeUv:
    for var in (envs.ENGINE_WHEEL_ENV, envs.ENGINE_SOURCE_ENV, envs.ENGINE_ID_ENV, envs.PYTHON_ENV, "UV_CACHE_DIR"):
        monkeypatch.delenv(var, raising=False)
    switch_env(MONOROBOT_ENV_NO_ROBOT_EXTRAS="1")
    fake = write_fake_uv(tmp_path / "fake-uv")
    monkeypatch.setenv(envs.UV_ENV, str(fake.path))
    envs.reset_marks()
    return fake


def use_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, child_home: Path) -> Path:
    monkeypatch.setenv("HOME", str(child_home))
    monkeypatch.setenv("HF_LEROBOT_CALIBRATION", str(tmp_path / "calibration"))
    return child_home


def install(root: Path, app: str) -> Path:
    project = root / "src" / app
    shutil.copytree(FIXTURES / app, project)
    (project / "pyproject.toml").write_text(PYPROJECT.format(name=app), encoding="utf-8")
    path, _ = install_mrbot(build_mrbot(project, author_handle="acme"), origin=STORE)
    envs.build_env(app, path)
    assert envs.env_status(app).state == "ready"
    return path


@contextlib.contextmanager
def serving(deps: ServeDeps | None = None, **kwargs: Any) -> Iterator[EngineServer]:
    server = EngineServer(deps=deps or ServeDeps(), **kwargs)
    server.start()
    try:
        yield server
    finally:
        server.stop()
        assert not [r for r in server.runs.list() if r["state"] not in ENDED], "a run outlived serve"


def call(
    server: EngineServer | tuple[int, str], method: str, path: str, body: Any = None, *,
    shell_key: str | None = None, timeout: float = 20.0,
) -> tuple[int, Any]:
    port, token = (server.port, server.token) if isinstance(server, EngineServer) else server
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        headers = {"Host": f"127.0.0.1:{port}", "Authorization": f"Bearer {token}"}
        if shell_key is not None:
            headers[SHELL_KEY_HEADER] = shell_key
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        conn.request(method, path, body=data, headers=headers)
        resp = conn.getresponse()
        return resp.status, json.loads(resp.read())
    finally:
        conn.close()


def ok(server: EngineServer | tuple[int, str], method: str, path: str, body: Any = None, **kwargs: Any) -> Any:
    status, answer = call(server, method, path, body, **kwargs)
    assert status == 200, answer
    return answer


def error(server: EngineServer | tuple[int, str], method: str, path: str, body: Any = None,
          **kwargs: Any) -> tuple[int, dict[str, Any]]:
    status, answer = call(server, method, path, body, **kwargs)
    assert list(answer) == ["error"], answer
    return status, answer["error"]


def timed(server: EngineServer | tuple[int, str], method: str, path: str, body: Any = None,
          **kwargs: Any) -> tuple[float, Any]:
    """``(milliseconds, answer)`` of a call that must answer 200."""
    began = time.perf_counter()
    answer = ok(server, method, path, body, **kwargs)
    return (time.perf_counter() - began) * 1000, answer


def start(server: EngineServer | tuple[int, str], app: str, robot_id: str, **body: Any) -> dict[str, Any]:
    return ok(server, "POST", "/v0/runs", {"app": app, "robot_id": robot_id, **body})["run"]


def get_run(server: EngineServer | tuple[int, str], run_id: str) -> dict[str, Any]:
    return ok(server, "GET", f"/v0/runs/{run_id}")["run"]


def until(server: EngineServer | tuple[int, str], run_id: str, check: Callable[[dict[str, Any]], bool],
          timeout: float = 45.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while True:
        run = get_run(server, run_id)
        if check(run):
            return run
        assert time.monotonic() < deadline, f"the run is {run['state']} ({run['starting_step']}): {run}"
        time.sleep(0.05)


def ended(server: EngineServer | tuple[int, str], run_id: str, timeout: float = 45.0) -> dict[str, Any]:
    return until(server, run_id, lambda r: r["state"] in ENDED, timeout)


def running(server: EngineServer | tuple[int, str], run_id: str, timeout: float = 45.0) -> dict[str, Any]:
    return until(server, run_id, lambda r: r["state"] == "running" or r["state"] in ENDED, timeout)


def robot(server: EngineServer | tuple[int, str], robot_id: str) -> dict[str, Any]:
    return ok(server, "GET", f"/v0/robots/{robot_id}")["robot"]


def add_sim(server: EngineServer | tuple[int, str], kind: str = "follower", count: int = 1) -> list[str]:
    return [
        ok(server, "POST", "/v0/robots", {"via": "sim", "type": f"sim_so101_{kind}"})["robot"]["id"]
        for _ in range(count)
    ]


def run_log(run_id: str) -> str:
    try:
        return (runs_dir() / f"{run_id}.log").read_text(encoding="utf-8")
    except FileNotFoundError:
        return ""


def wait_for_line(run_id: str, text: str, timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while text not in run_log(run_id):
        assert time.monotonic() < deadline, f"{text!r} never showed in the log of {run_id}:\n{run_log(run_id)}"
        time.sleep(0.05)


def report(run_id: str) -> dict[str, Any]:
    return json.loads((runs_dir() / f"{run_id}.report.json").read_text(encoding="utf-8"))


def sim_state(robot_id: str) -> dict[str, Any]:
    state = _state.read_state(_state.state_path(robot_id))
    assert state is not None, f"{robot_id} has no state file"
    return state


def joints_deg(robot_id: str) -> list[float]:
    return [float(v) for v in sim_state(robot_id)["joints_deg"]]


def gap_deg(a: list[float], b: list[float]) -> float:
    return max(abs(x - y) for x, y in zip(a, b, strict=True))


def wait_held(robot_id: str, timeout: float = 5.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while True:
        state = sim_state(robot_id)
        if state.get("held") is True:
            return state
        assert time.monotonic() < deadline, f"{robot_id} never held: {state}"
        time.sleep(0.02)


def wait_pose(robot_id: str, pose: list[float], timeout: float = 5.0, limit_deg: float = 0.5) -> None:
    deadline = time.monotonic() + timeout
    while gap_deg(joints_deg(robot_id), pose) >= limit_deg:
        assert time.monotonic() < deadline, f"{robot_id} never got to {pose}: {joints_deg(robot_id)}"
        time.sleep(0.05)


def stays_still(robot_id: str, pose: list[float], seconds: float = 3.0, limit_deg: float = 0.5) -> float:
    worst = 0.0
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        worst = max(worst, gap_deg(joints_deg(robot_id), pose))
        assert worst < limit_deg, f"{robot_id} moved {worst:.2f} degrees from {pose}"
        time.sleep(0.05)
    return worst


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    stat = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True, check=False)
    return bool(stat.stdout.strip()) and not stat.stdout.strip().startswith("Z")


def wait_gone(pid: int, timeout: float) -> float:
    began = time.monotonic()
    while alive(pid):
        assert time.monotonic() - began < timeout, f"process {pid} still runs after {timeout:g} s"
        time.sleep(0.02)
    return time.monotonic() - began


@contextlib.contextmanager
def cpu_hog(child_home: Path) -> Iterator[subprocess.Popen]:
    env = dict(os.environ, HOME=str(child_home))
    hog = subprocess.Popen([sys.executable, "-c", "while True: pass"], env=env)
    try:
        yield hog
    finally:
        hog.kill()
        hog.wait(timeout=10)


class Telemetry:
    """Every telemetry frame of the driver the run report names for ``role``, as ``(received at, joints_deg)``."""

    def __init__(self, run_id: str, role: str = "main") -> None:
        found = report(run_id)
        entry = found["robot"] if role == "main" else found["peers"][role]
        self._ctx = zmq.Context()
        self._sub = self._ctx.socket(zmq.SUB)
        self._sub.setsockopt(zmq.LINGER, 0)
        self._sub.setsockopt(zmq.SUBSCRIBE, b"")
        self._sub.setsockopt(zmq.RCVTIMEO, 100)
        self._sub.connect(entry["tel"])
        self.frames: list[tuple[float, list[float]]] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._read, daemon=True, name="test-telemetry")
        self._thread.start()

    def _read(self) -> None:
        while not self._stop.is_set():
            try:
                payload = self._sub.recv()
            except zmq.Again:
                continue
            except zmq.ZMQError:
                return
            frame = decode_telemetry(payload)
            joints = [v * 180.0 / 3.141592653589793 for v in frame.get("joints") or []]
            with self._lock:
                self.frames.append((time.monotonic(), joints))

    def since(self, at: float) -> list[list[float]]:
        with self._lock:
            return [joints for when, joints in self.frames if when >= at]

    def last_before(self, at: float) -> list[float]:
        with self._lock:
            earlier = [joints for when, joints in self.frames if when < at]
        assert earlier, "no telemetry frame came before then"
        return earlier[-1]

    def wait_moving(self, timeout: float = 20.0, min_deg: float = 1.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            began = time.monotonic()
            time.sleep(0.2)
            frames = self.since(began)
            if len(frames) >= 2 and gap_deg(frames[0], frames[-1]) >= min_deg:
                return
        raise AssertionError("the arm never moved")

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2)
        self._sub.close(linger=0)
        self._ctx.term()


__all__ = [
    "ACTIVE",
    "ENDED",
    "FIXTURES",
    "Telemetry",
    "add_sim",
    "alive",
    "call",
    "cpu_hog",
    "ended",
    "error",
    "gap_deg",
    "get_run",
    "install",
    "joints_deg",
    "ok",
    "report",
    "robot",
    "run_log",
    "running",
    "serving",
    "sim_state",
    "start",
    "stays_still",
    "timed",
    "until",
    "use_fake_uv",
    "use_home",
    "wait_for_line",
    "wait_gone",
    "wait_held",
    "wait_pose",
]

"""Which robot fills a two-robot app's ``also_uses`` role over HTTP: only robots of the main robot's kind.

A port the fake opener calls busy refuses the run with ``409 port_busy`` naming that robot, which shows which
leader a real run took without starting one.
"""

from __future__ import annotations

import http.client
import json
import shutil
import sys
import time
import types
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from monorobot.detect.serial_open import PortBusy
from monorobot.detect.store import RobotStore, StoredRobot
from monorobot.packaging import envs
from monorobot.packaging.build import build_mrbot
from monorobot.packaging.install import InstallOrigin, install_mrbot
from monorobot.serve.deps import ServeDeps
from monorobot.serve.server import EngineServer
from tests.unit.fake_uv import FakeUv, write_fake_uv
from tests.unit.usb_fakes import past_the_interlock

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups and pipes"),
]

REPO_ROOT = Path(__file__).resolve().parents[2]
TELEOP_MAIN = REPO_ROOT / "tests" / "fixtures" / "apps" / "teleop" / "main.py"
STORE = InstallOrigin("store", owner="acme", signed_by="acme", via="app", robot_id=None)
START = 1_791_800_000_000
ENDED = ("stopped", "exited", "failed")

# An app made for the real pair; a simulated pair stands in for it.
ROBOT_YAML = """rate_hz: 30
robot:
  type: hf_so101_follower
  isolate: true
  kwargs: {use_default_calibration: true, ready_timeout_s: 30}
also_uses:
  - name: leader
    type: hf_so101_leader
    required: true
    isolate: true
    kwargs: {use_default_calibration: true, ready_timeout_s: 30}
devices: []
"""
PYPROJECT = """[project]
name = "pair"
version = "0.1.0"
requires-python = ">=3.12"
dependencies = ["monorobot"]

[tool.monorobot]
description = "A teleop fixture made for the real SO-101 pair."
license = "MIT"
"""

FOLLOWER = ("usb-5B3D050214", "hf_so101_follower", "/dev/cu.usbmodem5B3D0502141", "20-1.2")
LEADER = ("usb-5B3D048523", "hf_so101_leader", "/dev/cu.usbmodem5B3D0485231", "20-1.3")
LEADER_2 = ("usb-5B3D099999", "hf_so101_leader", "/dev/cu.usbmodem5B3D0999991", "20-1.4")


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


def _ok(server: EngineServer, method: str, path: str, body: Any = None) -> Any:
    status, answer = _call(server, method, path, body)
    assert status == 200, answer
    return answer


def _refused(server: EngineServer, robot_id: str, also: dict[str, str] | None = None) -> tuple[int, str, Any, str]:
    body: dict[str, Any] = {"app": "pair", "robot_id": robot_id}
    if also is not None:
        body["also"] = also
    status, answer = _call(server, "POST", "/v0/runs", body)
    assert list(answer) == ["error"], answer
    error = answer["error"]
    return status, error["code"], error.get("info"), error["message"]


def _needs(candidates: list[str], reason: str) -> tuple[int, str, dict[str, Any]]:
    return 409, "needs_robot", {"role": "leader", "type": "hf_so101_leader", "candidates": candidates, "reason": reason}


def _add_sim(server: EngineServer, slug: str) -> str:
    return _ok(server, "POST", "/v0/robots", {"via": "sim", "type": slug})["robot"]["id"]


def _run(server: EngineServer, run_id: str) -> dict[str, Any]:
    return _ok(server, "GET", f"/v0/runs/{run_id}")["run"]


def _until(server: EngineServer, run_id: str, check: Callable[[dict[str, Any]], bool], timeout: float = 45.0) -> dict:
    deadline = time.monotonic() + timeout
    while True:
        run = _run(server, run_id)
        if check(run):
            return run
        assert time.monotonic() < deadline, f"the run is {run['state']} ({run['starting_step']}): {run}"
        time.sleep(0.05)


class Ports:
    def __init__(self) -> None:
        self.busy: set[str] = set()
        self.opened: list[str] = []

    def open_serial(self, device: str, baud: int, timeout: float) -> Any:
        self.opened.append(device)
        if device in self.busy:
            raise PortBusy(device, f"Another program is using {device}.")
        return types.SimpleNamespace(close=lambda: None)


@pytest.fixture
def fake_uv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, switch_env: Any) -> Iterator[FakeUv]:
    for var in (envs.ENGINE_WHEEL_ENV, envs.ENGINE_SOURCE_ENV, envs.ENGINE_ID_ENV, envs.PYTHON_ENV, "UV_CACHE_DIR"):
        monkeypatch.delenv(var, raising=False)
    switch_env(MONOROBOT_ENV_NO_ROBOT_EXTRAS="1")
    fake = write_fake_uv(tmp_path / "fake-uv")
    monkeypatch.setenv(envs.UV_ENV, str(fake.path))
    envs.reset_marks()
    yield fake
    envs.reset_marks()


@pytest.fixture
def app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, child_home: Path, fake_uv: FakeUv) -> Path:
    monkeypatch.setenv("HOME", str(child_home))
    monkeypatch.setenv("HF_LEROBOT_CALIBRATION", str(tmp_path / "calibration"))
    project = tmp_path / "src" / "pair"
    project.mkdir(parents=True)
    shutil.copy(TELEOP_MAIN, project / "main.py")
    (project / "robot.yaml").write_text(ROBOT_YAML, encoding="utf-8")
    (project / "pyproject.toml").write_text(PYPROJECT, encoding="utf-8")
    path, _ = install_mrbot(build_mrbot(project, author_handle="acme"), origin=STORE)
    envs.build_env("pair", path)
    assert envs.env_status("pair").state == "ready"
    return path


@pytest.fixture
def ports() -> Ports:
    return Ports()


@pytest.fixture
def real(monkeypatch: pytest.MonkeyPatch) -> None:
    past_the_interlock(monkeypatch, "monorobot.serve.run_plan")
    monkeypatch.setattr("monorobot.serve.server.switches",
                        types.SimpleNamespace(sim_only=lambda: False, usb_watch_enabled=lambda: False))


def _serve(ports: Ports) -> Iterator[EngineServer]:
    server = EngineServer(deps=ServeDeps(open_serial=ports.open_serial))
    server.start()
    try:
        yield server
    finally:
        server.stop()
        assert not [r for r in server.runs.list() if r["state"] not in ENDED], "a run outlived serve"


def _save_usb(robot_id: str, slug: str, port: str, location: str) -> None:
    RobotStore().put(StoredRobot(
        id=robot_id, type=slug, name=robot_id, via="usb", port=port,
        usb={"serial_number": robot_id.removeprefix("usb-"), "vid": "1a86", "pid": "55d3", "location": location},
        role_source="type", added_at=START, last_seen_at=START, state_since=START,
    ))


def _plug_in(server: EngineServer, *robot_ids: str) -> None:
    for robot_id in robot_ids:
        server.robots.set_connected(robot_id, True)
        server.robots.refresh(robot_id)
        assert _ok(server, "GET", f"/v0/robots/{robot_id}")["robot"]["connected"] is True


@pytest.mark.timeout(120)
def test_a_simulated_follower_takes_its_one_simulated_leader_and_two_ask_which(app: Path, ports: Ports) -> None:
    for server in _serve(ports):
        follower = _add_sim(server, "sim_so101_follower")
        status, code, info, message = _refused(server, follower)
        assert (status, code, info) == _needs([], "none")
        assert message == "Plug in the SO-101 leader to run pair."

        first = _add_sim(server, "sim_so101_leader")
        second = _add_sim(server, "sim_so101_leader")
        status, code, info, message = _refused(server, follower)
        assert (status, code, info) == _needs([first, second], "choose")
        assert message == "Choose which SO-101 leader guides pair."
        assert _ok(server, "GET", "/v0/runs?active=1")["runs"] == []

        run = _ok(server, "POST", "/v0/runs", {"app": "pair", "robot_id": follower, "also": {"leader": second}})["run"]
        assert {name: peer["robot_id"] for name, peer in run["peers"].items()} == {"leader": second}
        _until(server, run["id"], lambda r: r["state"] in ("running", *ENDED))
        server.runs.request_stop(run["id"], "esc")
        ended = _until(server, run["id"], lambda r: r["state"] in ENDED)
        assert ended["state"] == "stopped", ended


@pytest.mark.timeout(120)
def test_a_real_leader_plugged_in_beside_the_simulated_pair_changes_nothing(
    app: Path, ports: Ports, real: None,
) -> None:
    _save_usb(*LEADER)
    for server in _serve(ports):
        _plug_in(server, LEADER[0])
        follower = _add_sim(server, "sim_so101_follower")
        leader = _add_sim(server, "sim_so101_leader")
        run = _ok(server, "POST", "/v0/runs", {"app": "pair", "robot_id": follower})["run"]
        assert {name: peer["robot_id"] for name, peer in run["peers"].items()} == {"leader": leader}
        _until(server, run["id"], lambda r: r["state"] in ("running", *ENDED))
        server.runs.request_stop(run["id"], "esc")
        assert _until(server, run["id"], lambda r: r["state"] in ENDED)["state"] == "stopped"
        assert ports.opened == []                    # the real leader's port was never touched


@pytest.mark.timeout(60)
def test_a_real_follower_takes_the_real_leader_over_a_simulated_one(app: Path, ports: Ports, real: None) -> None:
    for arm in (FOLLOWER, LEADER):
        _save_usb(*arm)
    ports.busy.add(LEADER[2])                        # the port check names the leader the run took
    for server in _serve(ports):
        _plug_in(server, FOLLOWER[0], LEADER[0])
        _add_sim(server, "sim_so101_follower")
        _add_sim(server, "sim_so101_leader")
        status, code, info, _ = _refused(server, FOLLOWER[0])
        assert (status, code, info) == (409, "port_busy", {"robot_id": LEADER[0]})
        assert ports.opened == [FOLLOWER[2], LEADER[2]]


@pytest.mark.timeout(60)
def test_a_real_follower_with_two_real_leaders_asks_which_and_takes_the_one_named(
    app: Path, ports: Ports, real: None,
) -> None:
    for arm in (FOLLOWER, LEADER, LEADER_2):
        _save_usb(*arm)
    ports.busy.update({LEADER[2], LEADER_2[2]})
    for server in _serve(ports):
        _plug_in(server, FOLLOWER[0], LEADER[0], LEADER_2[0])
        simulated = _add_sim(server, "sim_so101_leader")
        status, code, info, message = _refused(server, FOLLOWER[0])
        assert (status, code, info) == _needs([LEADER[0], LEADER_2[0]], "choose")    # never the simulated one
        assert message == "Choose which SO-101 leader guides pair."
        assert ports.opened == []                    # refused before any port is opened
        for chosen in (LEADER, LEADER_2):
            status, code, info, _ = _refused(server, FOLLOWER[0], {"leader": chosen[0]})
            assert (status, code, info) == (409, "port_busy", {"robot_id": chosen[0]})

        # A simulated leader stands in only when named: its run passes the leader checks and meets the
        # follower's busy port.
        ports.busy.add(FOLLOWER[2])
        status, code, info, _ = _refused(server, FOLLOWER[0], {"leader": simulated})
        assert (status, code, info) == (409, "port_busy", {"robot_id": FOLLOWER[0]})
        server.robots.set_connected(LEADER[0], False)
        server.robots.set_connected(LEADER_2[0], False)
        status, code, info, message = _refused(server, FOLLOWER[0])
        assert (status, code, info) == _needs([], "none")
        assert message == "Plug in the SO-101 leader to run pair."

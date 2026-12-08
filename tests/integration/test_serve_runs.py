"""Runs over HTTP: start a fixture app on a simulated follower, follow it to its end, read the history.

App environments come from the fake ``uv`` (``tests/unit/fake_uv.py``), whose ``bin/python`` runs this interpreter.
"""

from __future__ import annotations

import http.client
import json
import logging
import os
import re
import shutil
import signal
import stat
import sys
import tempfile
import threading
import time
import types
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from monorobot import proc
from monorobot.detect.store import RobotStore
from monorobot.hal.adapters.sim_so101 import _state
from monorobot.packaging import envs
from monorobot.packaging.build import build_mrbot
from monorobot.packaging.install import InstallOrigin, install_mrbot
from monorobot.paths import app_data_dir
from monorobot.serve import runs as runs_module
from monorobot.serve.deps import ServeDeps
from monorobot.serve.run_plan import MAIN, RunPlan, RunRobot, runs_dir
from monorobot.serve.runs import (
    RUN_FIELDS,
    STOPPED_BY,
    SUMMARY_FIELDS,
    History,
    after_end,
    after_for,
    cause_of,
    driver_pids,
    read_end,
    remove_old_files,
    start_timeout_s,
    stopped_words,
    stored_after,
)
from monorobot.serve.server import EngineServer
from tests.unit.fake_uv import FakeUv, write_fake_uv

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups and pipes"),
]

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = REPO_ROOT / "tests" / "fixtures" / "apps"
STORE = InstallOrigin("store", owner="acme", signed_by="acme", via="app", robot_id="sim-follower-1")
RUN_ID_RE = re.compile(r"r_[0-9a-f]{12}")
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


def _error(server: EngineServer, method: str, path: str, body: Any = None) -> tuple[int, dict[str, Any]]:
    status, answer = _call(server, method, path, body)
    assert list(answer) == ["error"], answer
    return status, answer["error"]


def _start(server: EngineServer, app: str, robot_id: str, **body: Any) -> dict[str, Any]:
    return _ok(server, "POST", "/v0/runs", {"app": app, "robot_id": robot_id, **body})["run"]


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


def _ended(server: EngineServer, run_id: str, timeout: float = 45.0) -> dict[str, Any]:
    return _until(server, run_id, lambda r: r["state"] in ENDED, timeout)


def _robot(server: EngineServer, robot_id: str) -> dict[str, Any]:
    return _ok(server, "GET", f"/v0/robots/{robot_id}")


def _add_followers(server: EngineServer, count: int) -> list[str]:
    return [
        _ok(server, "POST", "/v0/robots", {"via": "sim", "type": "sim_so101_follower"})["robot"]["id"]
        for _ in range(count)
    ]


class Events:
    def __init__(self, server: EngineServer, topic: str) -> None:
        self.sub, _, _ = server.bus.subscribe(topics=(topic,))
        self.seen: list[dict[str, Any]] = []

    def take(self) -> list[dict[str, Any]]:
        while (event := self.sub.next(timeout=0.05)) is not None:
            self.seen.append(event.data)
        return self.seen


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


def _serve(deps: ServeDeps | None = None) -> Iterator[EngineServer]:
    server = EngineServer(deps=deps or ServeDeps())
    server.start()
    try:
        yield server
    finally:
        server.stop()
        assert not [r for r in server.runs.list() if r["state"] not in ENDED], "a run outlived serve"


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _log(run_id: str) -> str:
    return (runs_dir() / f"{run_id}.log").read_text(encoding="utf-8")


def _log_so_far(run_id: str) -> str:
    """Empty until serve has created the log file, which a poll can beat under load."""
    try:
        return _log(run_id)
    except FileNotFoundError:
        return ""


def _stored(robot_id: str) -> str:
    robot = RobotStore().get(robot_id)
    assert robot is not None
    return robot.state


def _sim(robot_id: str) -> dict[str, Any]:
    state = _state.read_state(_state.state_path(robot_id))
    assert state is not None
    return state


@pytest.mark.timeout(120)
def test_a_run_starts_runs_and_ends_with_the_follower_resting(tmp_path: Path, home: Path) -> None:
    _install(tmp_path, "ends")
    for server in _serve():
        follower = _add_followers(server, 1)[0]
        assert follower == "sim-follower-1"
        runs, robots = Events(server, "runs"), Events(server, "robots")
        stored_at_report: list[str] = []
        server.runs.on_report(lambda run, report: stored_at_report.append(_stored(follower)))
        ended: list[str] = []
        server.runs.on_end(lambda run: ended.append(run.id))
        assert app_data_dir("ends").exists() is False

        run = _start(server, "ends", follower)
        assert list(run) == list(RUN_FIELDS)
        assert RUN_ID_RE.fullmatch(run["id"])
        assert (run["app"], run["key"], run["version"]) == ("ends", "acme/ends", "0.1.0")
        assert (run["robot_id"], run["robot_type"], run["peers"], run["cameras"]) == (
            follower, "sim_so101_follower", {}, [])
        assert (run["state"], run["connect_mode"], run["after"], run["cause"]) == ("starting", "configure", None, None)
        assert isinstance(run["started_at"], int) and run["ended_at"] is None

        done = _ended(server, run["id"])
        assert done["state"] == "exited", (done, _log(run["id"]))
        assert (done["exit_code"], done["cause"], done["after"], done["stopped_by"]) == (0, None, "resting", None)
        assert isinstance(done["pid"], int) and done["pgid"] == done["pid"]
        assert done["driver_pids"] and all(isinstance(pid, int) and pid != done["pid"] for pid in done["driver_pids"])
        assert done["started_at"] <= done["running_at"] <= done["ended_at"]
        assert done["starting_step"] is None

        states = [(e["run"]["state"], e["run"]["starting_step"]) for e in runs.take() if e["event"] == "state"]
        assert states[0] == ("starting", None)
        assert ("starting", "connecting") in states
        assert states.index(("starting", "connecting")) < states.index(("running", None))
        assert states[-1] == ("exited", None)
        seen = [e["robot"]["state"] for e in robots.take() if e["robot"]["id"] == follower]
        assert "running" in seen and seen[-1] == "ready", seen
        assert seen.index("starting") < seen.index("running")

        # Stored state: holding as soon as it ran, rest after a clean end its driver confirmed.
        assert stored_at_report == ["holding"]
        assert _stored(follower) == "rest"
        assert read_end(runs_dir() / f"{run['id']}.end.json", (MAIN,)) == {"main": "rest"}
        assert (_sim(follower)["held"], _sim(follower)["torque"]) == (False, "off")
        assert ended == [run["id"]]

        settings = runs_dir() / f"{run['id']}.binding.yaml"
        assert stat.S_IMODE(settings.stat().st_mode) == 0o600
        assert "robot_id: sim-follower-1" in settings.read_text()
        report = json.loads((runs_dir() / f"{run['id']}.report.json").read_text())
        assert driver_pids(report) == done["driver_pids"]
        log = _log(run["id"])
        assert "done" in log and " OK serve: starting ends 0.1.0 on SO-101 follower" in log
        assert " OK serve: ends ended. Resting, torque off." in log
        assert stat.S_IMODE((runs_dir() / f"{run['id']}.log").stat().st_mode) == 0o600
        assert app_data_dir("ends").is_dir()

        line = json.loads((runs_dir() / "index.jsonl").read_text().splitlines()[-1])
        assert line == {
            "id": run["id"], "app": "ends", "version": "0.1.0", "robot_id": follower, "peers": {},
            "started_at": done["started_at"], "running_at": done["running_at"], "ended_at": done["ended_at"],
            "exit_code": 0, "cause_code": None, "stopped_by": None,
        }
        summary = {key: line[key] for key in SUMMARY_FIELDS}
        assert _ok(server, "GET", "/v0/runs/history")["runs"] == [summary]
        assert _ok(server, "GET", f"/v0/runs/history?robot_id={follower}&app=ends")["runs"] == [summary]
        assert _ok(server, "GET", "/v0/runs/history?app=other")["runs"] == []
        app = next(a for a in _ok(server, "GET", "/v0/apps")["apps"] if a["name"] == "ends")
        assert (app["running"], app["run_ids"], app["ran_on"]) == (False, [], [follower])
        assert app["last_run"] == {"at": done["started_at"], "duration_ms": done["ended_at"] - done["started_at"],
                                   "robot_id": follower}
        assert app["data_dir"] == str(app_data_dir("ends"))
        history = _robot(server, follower)["history"]
        assert (history["runs"], history["run_ms"], history["recent"]) == (
            1, done["ended_at"] - done["running_at"], [summary])

        assert _ok(server, "GET", "/v0/runs?active=1")["runs"] == []
        assert _ok(server, "GET", "/v0/runs")["runs"] == [done]
        assert not _alive(done["pid"])


@pytest.mark.timeout(120)
def test_a_failed_run_says_why(tmp_path: Path, home: Path) -> None:
    """Three runs at once on three followers: a raise, a move past the limits, a robot that doesn't start."""
    for app in ("raises", "past_limits", "bad_kwargs"):
        _install(tmp_path, app)
    for server in _serve():
        followers = _add_followers(server, 3)
        started = {app: _start(server, app, robot)["id"] for app, robot in zip(
            ("raises", "past_limits", "bad_kwargs"), followers, strict=True)}
        assert len({r["id"] for r in _ok(server, "GET", "/v0/runs?active=1")["runs"]}) <= 3
        done = {app: _ended(server, run_id) for app, run_id in started.items()}

        raised = done["raises"]
        assert (raised["state"], raised["exit_code"]) == ("failed", 1), _log(raised["id"])
        assert raised["cause"]["code"] == "app_error" and raised["cause"]["info"] == {"exit_code": 1}
        assert raised["running_at"] is not None
        # A failed run holds: the app latched its follower before on_shutdown(), so it never folded.
        assert (raised["after"], _stored(followers[0])) == ("holding", "holding")
        assert "App: the app failed, so every robot was stopped where it is and holds" in _log(raised["id"])
        assert (_sim(followers[0])["held"], _sim(followers[0])["torque"]) == (True, "on")

        unsafe = done["past_limits"]
        assert (unsafe["state"], unsafe["cause"]["code"]) == ("failed", "safety_violation"), _log(unsafe["id"])
        assert "SafetyViolation" in _log(unsafe["id"])
        assert (unsafe["after"], _stored(followers[1])) == ("holding", "holding")
        assert (_sim(followers[1])["held"], _sim(followers[1])["torque"]) == (True, "on")

        broken = done["bad_kwargs"]
        assert (broken["state"], broken["cause"]["code"]) == ("failed", "robot_failed"), _log(broken["id"])
        assert "no_such_setting" in broken["cause"]["info"]["hint"]
        assert broken["running_at"] is None and broken["driver_pids"] == []
        assert "setup() called" not in _log(broken["id"])
        assert (broken["after"], _stored(followers[2])) == ("resting", "rest")      # it never ran: as it was

        index = (runs_dir() / "index.jsonl").read_text().splitlines()
        causes = {line["id"]: line["cause_code"] for line in map(json.loads, index)}
        assert causes == {raised["id"]: "app_error", unsafe["id"]: "safety_violation", broken["id"]: "robot_failed"}


@pytest.mark.timeout(120)
def test_no_run_report_in_time_is_a_start_timeout(tmp_path: Path, home: Path) -> None:
    """The slow_build app sleeps 2 s before it builds its robot; the start timeout is half a second here."""
    _install(tmp_path, "slow_build")
    timeouts: list[float] = []

    def short(plan: Any) -> float:
        timeouts.append(start_timeout_s(plan))
        return 0.5

    for server in _serve(ServeDeps(run_start_timeout=short)):
        follower = _add_followers(server, 1)[0]
        run = _start(server, "slow_build", follower)
        done = _ended(server, run["id"], timeout=30)
        assert (done["state"], done["cause"]["code"]) == ("failed", "start_timeout"), _log(run["id"])
        assert done["running_at"] is None and done["pid"] is not None
        assert "ERROR serve: SO-101 follower didn't answer in 0.5 s; stopping the app" in _log(run["id"])
        assert not _alive(done["pid"])
    assert timeouts == [40.0]          # the run's drivers get 30 s each to start, plus 10 s


@pytest.mark.timeout(120)
def test_a_start_timeout_stops_the_app_as_a_stop_does(tmp_path: Path, home: Path) -> None:
    """The late_start app's follower is up when the start times out. A start timeout closes the app's stdin first,
    as a Stop does: the follower is latched and nothing the app sends afterwards moves it."""
    _install(tmp_path, "late_start")
    for server in _serve(ServeDeps(run_start_timeout=lambda plan: 10.0)):      # the follower is up well before
        follower = _add_followers(server, 1)[0]
        before = _state.read_state(_state.state_path(follower))
        assert before is not None
        run = _start(server, "late_start", follower)
        done = _ended(server, run["id"], timeout=40)
        log = _log(run["id"])
        assert (done["state"], done["cause"]["code"], done["running_at"]) == ("failed", "start_timeout", None), log
        assert "the follower is up; the rest of the start is late" in log
        assert "setup() called" not in log
        # The latch refuses on_shutdown()'s move. The app can't tell who latched its driver, so its line is the
        # neutral one, not "stopped by the user".
        assert "on_shutdown: moving far" in log
        assert ("App: a robot's driver was stopped, so on_shutdown() ended: "
                "SimSO101FollowerAdapter.move_joints was not run") in log, log
        assert "App: stopped by the user" not in log
        after = _state.read_state(_state.state_path(follower))
        assert after is not None and (after["held"], after["torque"]) == (True, "on")
        assert max(abs(a - b) for a, b in zip(after["joints_deg"], before["joints_deg"], strict=True)) < 0.5
        assert read_end(runs_dir() / f"{run['id']}.end.json", (MAIN,)) == {"main": "hold"}
        assert (done["after"], _stored(follower)) == ("holding", "holding")
        assert _robot(server, follower)["robot"]["state"] == "holding"


@pytest.mark.timeout(120)
def test_an_app_killed_before_its_report_leaves_its_follower_holding(tmp_path: Path, home: Path) -> None:
    """The late_start app is killed once its follower is up, before its run report: the driver holds the arm."""
    _install(tmp_path, "late_start")
    for server in _serve():
        follower = _add_followers(server, 1)[0]
        assert _stored(follower) == "rest"
        run = _start(server, "late_start", follower)
        deadline = time.monotonic() + 30
        while "the follower is up" not in _log_so_far(run["id"]):
            assert time.monotonic() < deadline, _log_so_far(run["id"])
            time.sleep(0.05)
        live = _run(server, run["id"])
        assert proc.kill_group(live["pgid"], signal.SIGKILL)
        done = _ended(server, run["id"])
        assert (done["state"], done["exit_code"], done["running_at"]) == ("failed", -signal.SIGKILL, None)
        deadline = time.monotonic() + 10
        while _sim(follower)["held"] is not True:                    # its driver's watchdog stops it
            assert time.monotonic() < deadline, _sim(follower)
            time.sleep(0.05)
        assert _sim(follower)["torque"] == "on"
        assert read_end(runs_dir() / f"{run['id']}.end.json", (MAIN,)) == {"main": "up"}
        assert (done["after"], _stored(follower)) == ("holding", "holding")
        assert _robot(server, follower)["robot"]["state"] == "holding"


@pytest.mark.timeout(120)
def test_a_start_that_raised_after_its_follower_came_up_leaves_it_holding(tmp_path: Path, home: Path) -> None:
    """The own_build app brings its follower up itself, then raises before build_robot() returns."""
    _install(tmp_path, "own_build")
    for server in _serve():
        follower = _add_followers(server, 1)[0]
        done = _ended(server, _start(server, "own_build", follower)["id"])
        log = _log(done["id"])
        assert (done["state"], done["running_at"]) == ("failed", None), log
        assert "robot up; adding my force sensor" in log
        assert read_end(runs_dir() / f"{done['id']}.end.json", (MAIN,)) == {"main": "starting"}
        deadline = time.monotonic() + 10
        while _sim(follower)["held"] is not True:
            assert time.monotonic() < deadline, _sim(follower)
            time.sleep(0.05)
        assert _sim(follower)["torque"] == "on"
        assert (done["after"], _stored(follower)) == ("holding", "holding")
        assert _robot(server, follower)["robot"]["state"] == "holding"


class _ServeProcess:
    """``monorobot serve`` in a process of its own, so it can be killed as a crash would."""

    def __init__(self, cwd: Path) -> None:
        import subprocess

        env = dict(os.environ, MONOROBOT_USB_WATCH="0")
        assert env.get("MONOROBOT_SIM_ONLY") == "1"
        for var in ("HOME", "MONOROBOT_HOME"):
            assert Path(env[var]).resolve().is_relative_to(cwd.resolve()), var
        self._err = open(cwd / "serve.log", "a")  # noqa: SIM115 - closed in stop()
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "monorobot", "serve", "--port", "0"], cwd=cwd, env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._err, text=True,
        )
        assert self.proc.stdout is not None
        line = ""
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline and not line.startswith("MONOROBOT_SERVE_READY"):
            line = self.proc.stdout.readline()
        parts = line.split()
        assert parts and parts[0] == "MONOROBOT_SERVE_READY", (cwd / "serve.log").read_text()
        self.port, self.token = int(parts[1]), parts[2]

    def call(self, method: str, path: str, body: Any = None) -> Any:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        try:
            headers = {"Host": f"127.0.0.1:{self.port}", "Authorization": f"Bearer {self.token}"}
            data = None
            if body is not None:
                data, headers["Content-Type"] = json.dumps(body).encode(), "application/json"
            conn.request(method, path, body=data, headers=headers)
            resp = conn.getresponse()
            answer = json.loads(resp.read())
            assert resp.status == 200, answer
            return answer
        finally:
            conn.close()

    def kill(self) -> None:
        self.proc.kill()
        self.proc.wait(10)

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(20)
            except Exception:  # noqa: BLE001
                self.proc.kill()
        self._err.close()


@pytest.mark.timeout(180)
def test_serve_killed_while_a_run_starts_leaves_the_arm_holding_at_the_next_launch(tmp_path: Path, home: Path) -> None:
    """Serve dies while the late_start app is starting, its follower already up: the app latches it at stdin's end,
    so it holds, torque on."""
    _install(tmp_path, "late_start")
    serve = _ServeProcess(tmp_path)
    try:
        follower = serve.call("POST", "/v0/robots", {"via": "sim", "type": "sim_so101_follower"})["robot"]["id"]
        run = serve.call("POST", "/v0/runs", {"app": "late_start", "robot_id": follower})["run"]
        deadline = time.monotonic() + 40
        while "the follower is up" not in _log_so_far(run["id"]):
            assert time.monotonic() < deadline
            time.sleep(0.05)
        live = serve.call("GET", f"/v0/runs/{run['id']}")["run"]
        assert live["state"] == "starting", live
        serve.kill()
        deadline = time.monotonic() + 15
        while _alive(live["pid"]):
            assert time.monotonic() < deadline, "the app outlived serve"
            time.sleep(0.05)
    finally:
        serve.stop()
    assert (_sim(follower)["held"], _sim(follower)["torque"]) == (True, "on")
    assert _stored(follower) == "holding"

    again = _ServeProcess(tmp_path)
    try:
        assert again.call("GET", f"/v0/robots/{follower}")["robot"]["state"] == "holding"
    finally:
        again.stop()


@pytest.mark.timeout(120)
def test_a_robot_is_stored_holding_from_its_apps_start_and_as_it_was_when_it_never_came_up(
    tmp_path: Path, home: Path,
) -> None:
    """A run whose robot never came up (stopped while its app still imported its packages) puts back what was
    stored before it."""
    _install(tmp_path, "late_start")
    _install(tmp_path, "slow_import")
    for server in _serve():
        follower = _add_followers(server, 1)[0]
        before = RobotStore().get(follower)
        assert before is not None and before.state == "rest"
        run = _start(server, "late_start", follower)
        _until(server, run["id"], lambda r: r["starting_step"] == "connecting")
        assert _stored(follower) == "holding"
        server.runs.request_stop(run["id"], "esc")
        _ended(server, run["id"])

        other = _add_followers(server, 1)[0]
        run = _start(server, "slow_import", other)
        _until(server, run["id"], lambda r: r["starting_step"] == "connecting")
        assert _stored(other) == "holding"
        server.runs.request_stop(run["id"], "esc")
        done = _ended(server, run["id"])
        assert read_end(runs_dir() / f"{run['id']}.end.json", (MAIN,)) is None
        stored = RobotStore().get(other)
        assert stored is not None and stored.state == "rest"
        assert done["after"] == "resting"


@pytest.mark.timeout(120)
def test_an_app_whose_run_report_cant_be_written_never_runs(tmp_path: Path, home: Path) -> None:
    """The run report is the only way serve learns each driver's socket. Here a folder stands where it goes."""
    _install(tmp_path, "idle")
    for server in _serve():
        follower = _add_followers(server, 1)[0]
        before = _sim(follower)["joints_deg"]
        server.runs.before_spawn(lambda run: run.plan.report_path.mkdir(parents=True))
        done = _ended(server, _start(server, "idle", follower)["id"])
        log = _log(done["id"])
        assert (done["state"], done["exit_code"], done["running_at"]) == ("failed", 1, None), log
        assert "could not write the run report" in log
        assert "idling until stopped" not in log                            # setup() never ran
        assert (_sim(follower)["held"], _sim(follower)["torque"]) == (True, "on")
        assert max(abs(a - b) for a, b in zip(_sim(follower)["joints_deg"], before, strict=True)) < 0.5
        assert read_end(runs_dir() / f"{done['id']}.end.json", (MAIN,)) == {"main": "hold"}
        assert (done["after"], _stored(follower)) == ("holding", "holding")


_WHICH_MAIN = """
import logging
from monorobot.sdk.app import App

log = logging.getLogger("{who}")


class Which(App):
    def setup(self):
        log.info("{who} app runs, peers %s", sorted(self.peers))
        self.finish()
"""
_WITH_A_LEADER = """rate_hz: 30
robot:
  type: sim_so101_follower
  isolate: true
  kwargs: {on_exit: rest}
also_uses:
  - name: leader
    type: sim_so101_leader
    required: false
    isolate: true
    kwargs: {robot_id: sim-leader-1}
devices: []
"""


@pytest.mark.timeout(120)
def test_serve_runs_the_installed_app_it_checked_not_a_folder_of_its_name_inside_it(
    tmp_path: Path, home: Path,
) -> None:
    """An app named ``modules`` also ships ``modules/main.py`` and ``modules/robot.yaml``, as build packages
    ``modules/`` whole; that inner robot.yaml starts a leader serve never planned."""
    project = tmp_path / "src" / "modules"
    (project / "modules").mkdir(parents=True)
    (project / "main.py").write_text(_WHICH_MAIN.format(who="outer"), encoding="utf-8")
    shutil.copy(FIXTURES / "idle" / "robot.yaml", project / "robot.yaml")
    (project / "modules" / "main.py").write_text(_WHICH_MAIN.format(who="inner"), encoding="utf-8")
    (project / "modules" / "robot.yaml").write_text(_WITH_A_LEADER, encoding="utf-8")
    (project / "pyproject.toml").write_text(PYPROJECT.format(name="modules"), encoding="utf-8")
    path, _ = install_mrbot(build_mrbot(project, author_handle="acme"), origin=STORE)
    assert (path / "modules" / "robot.yaml").is_file()
    envs.build_env("modules", path)
    for server in _serve():
        follower = _add_followers(server, 1)[0]
        _ok(server, "POST", "/v0/robots", {"via": "sim", "type": "sim_so101_leader"})
        done = _ended(server, _start(server, "modules", follower)["id"])
        log = _log(done["id"])
        assert done["state"] == "exited", log
        assert "outer app runs, peers []" in log and "inner app" not in log
        report = json.loads((runs_dir() / f"{done['id']}.report.json").read_text())
        assert report["peers"] == {} and done["peers"] == {}


_SWAP_V2_YAML = """rate_hz: 30
robot:
  type: sim_so101_follower
  isolate: true
  kwargs: {on_exit: rest}
also_uses:
  - name: leader
    type: sim_so101_leader
    required: false
    isolate: true
    kwargs: {robot_id: sim-leader-1}
devices: []
"""


def _swap_project(root: Path, version: str, robot_yaml: str) -> Path:
    project = root / f"src-{version}" / "swap"
    project.mkdir(parents=True)
    (project / "main.py").write_text(_WHICH_MAIN.format(who="swap"), encoding="utf-8")
    (project / "robot.yaml").write_text(robot_yaml, encoding="utf-8")
    (project / "pyproject.toml").write_text(
        PYPROJECT.format(name="swap").replace('version = "0.1.0"', f'version = "{version}"'), encoding="utf-8")
    return project


@pytest.mark.timeout(180)
def test_nothing_replaces_an_app_between_its_run_checks_and_its_end(tmp_path: Path, home: Path) -> None:
    """An update lands right before the spawn; v2's robot.yaml adds a leader serve never checked."""
    from monorobot.packaging.install import AppRunningError, _not_running
    from monorobot.serve.install import _check_target, _Plan

    v1 = _swap_project(tmp_path, "0.1.0", (FIXTURES / "idle" / "robot.yaml").read_text())
    path, _ = install_mrbot(build_mrbot(v1, author_handle="acme"), origin=STORE)
    envs.build_env("swap", path)
    v2 = build_mrbot(_swap_project(tmp_path, "0.2.0", _SWAP_V2_YAML), author_handle="acme")
    for server in _serve():
        follower = _add_followers(server, 1)[0]
        _ok(server, "POST", "/v0/robots", {"via": "sim", "type": "sim_so101_leader"})
        refused: list[str] = []

        def update_lands(run: Any) -> None:
            plan = _Plan(kind="install", handle="acme", name="swap", version="0.2.0", robot_id="", replace_other=False,
                         accepted=None)
            for attempt in (lambda: _check_target(plan), lambda: install_mrbot(v2, replace=True, origin=STORE)):
                try:
                    attempt()
                except AppRunningError:
                    refused.append("app_running")

        server.runs.before_spawn(update_lands)
        done = _ended(server, _start(server, "swap", follower)["id"])
        log = _log(done["id"])
        assert done["state"] == "exited", log
        assert refused == ["app_running", "app_running"]           # the job's resolve check, and its install step
        assert "swap app runs, peers []" in log
        report = json.loads((runs_dir() / f"{done['id']}.report.json").read_text())
        assert report["peers"] == {}
        assert installed_app_version("swap") == "0.1.0"

        install_mrbot(v2, replace=True, origin=STORE)
        assert installed_app_version("swap") == "0.2.0"

        # A job that works on the app (an install, update, rollback, uninstall or Set up) refuses a run of it.
        gate = threading.Event()
        job = server.jobs.start("env", "swap", lambda ctx: gate.wait(20), steps=["python"], exclusive_key="app:swap")
        try:
            status, error = _error(server, "POST", "/v0/runs", {"app": "swap", "robot_id": follower})
            assert (status, error["code"], error["info"]["job_id"]) == (409, "busy", job.id)
        finally:
            gate.set()
        _until_job_ended(server, job.id)

        # Another program installing or removing it right now (it holds the app's lock alone): refused too.
        with _not_running("swap", path.parent):
            status, error = _error(server, "POST", "/v0/runs", {"app": "swap", "robot_id": follower})
        assert (status, error["code"], error["info"]) == (409, "busy", {"job_id": None, "reason": "another_program"})


def installed_app_version(name: str) -> str:
    from monorobot.packaging.install import installed_app

    found = installed_app(name)
    assert found is not None
    return found.version


def _until_job_ended(server: EngineServer, job_id: str) -> None:
    deadline = time.monotonic() + 20
    while _ok(server, "GET", f"/v0/jobs/{job_id}")["job"]["state"] not in ("done", "failed", "cancelled"):
        assert time.monotonic() < deadline
        time.sleep(0.05)


@pytest.mark.timeout(120)
def test_after_and_the_stored_state_are_what_the_arm_did(tmp_path: Path, home: Path) -> None:
    """The stops_itself app ends with exit code 0, its own emergency stop last: its follower holds, not rests."""
    _install(tmp_path, "stops_itself")
    for server in _serve():
        follower = _add_followers(server, 1)[0]
        done = _ended(server, _start(server, "stops_itself", follower)["id"])
        log = _log(done["id"])
        assert (done["state"], done["exit_code"]) == ("exited", 0), log
        assert (_sim(follower)["held"], _sim(follower)["torque"]) == (True, "on")
        assert read_end(runs_dir() / f"{done['id']}.end.json", (MAIN,)) == {"main": "hold"}
        assert (done["after"], _stored(follower)) == ("holding", "holding")
        assert _robot(server, follower)["robot"]["state"] == "holding"
        assert "OK serve: stops_itself ended. Holding its position, torque on." in log


@pytest.mark.timeout(120)
def test_a_run_that_failed_after_its_follower_folded_stores_it_resting(tmp_path: Path, home: Path) -> None:
    """The exits_nonzero app ends with exit code 3 after a clean end: its follower folded, torque off."""
    _install(tmp_path, "exits_nonzero")
    for server in _serve():
        follower = _add_followers(server, 1)[0]
        done = _ended(server, _start(server, "exits_nonzero", follower)["id"])
        log = _log(done["id"])
        assert (done["state"], done["exit_code"], done["cause"]["code"]) == ("failed", 3, "app_error"), log
        assert done["running_at"] is not None
        assert read_end(runs_dir() / f"{done['id']}.end.json", (MAIN,)) == {"main": "rest"}
        assert (_sim(follower)["held"], _sim(follower)["torque"]) == (False, "off")
        assert (done["after"], _stored(follower)) == ("resting", "rest")
        assert _robot(server, follower)["robot"]["state"] == "ready"


@pytest.mark.timeout(120)
def test_one_app_per_robot_and_runs_on_other_robots_go_ahead(tmp_path: Path, home: Path) -> None:
    _install(tmp_path, "idle")
    for server in _serve():
        first, second, third = _add_followers(server, 3)
        run = _start(server, "idle", first)
        status, error = _error(server, "POST", "/v0/runs", {"app": "idle", "robot_id": first})
        assert (status, error["code"]) == (409, "robot_busy")
        assert error["info"] == {"robot_id": first, "run_id": run["id"], "app": "idle"}

        other = _start(server, "idle", second)
        _until(server, run["id"], lambda r: r["state"] == "running")
        _until(server, other["id"], lambda r: r["state"] == "running")
        assert _robot(server, first)["robot"]["state"] == "running"
        assert _robot(server, first)["robot"]["run_id"] == run["id"]
        assert {r["id"] for r in _ok(server, "GET", "/v0/runs?active=1")["runs"]} == {run["id"], other["id"]}
        app = next(a for a in _ok(server, "GET", "/v0/apps")["apps"] if a["name"] == "idle")
        assert app["running"] is True and set(app["run_ids"]) == {run["id"], other["id"]}

        answers: list[int] = []
        lock = threading.Lock()

        def ask() -> None:
            status, _ = _call(server, "POST", "/v0/runs", {"app": "idle", "robot_id": third})
            with lock:
                answers.append(status)
        threads = [threading.Thread(target=ask) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert sorted(answers) == [200, 409]

        # Stopped (closing stdin, as every Stop does first): the follower holds where it is.
        answer = server.runs.request_stop(run["id"], "stop_button")
        assert (answer["state"], answer["stopped_by"]) == ("stopping", "stop_button")
        assert server.runs.request_stop(run["id"], "esc")["stopped_by"] == "stop_button"
        done = _ended(server, run["id"])
        assert (done["state"], done["after"], done["cause"]) == ("stopped", "holding", None), _log(run["id"])
        assert done["stopped_at"] >= done["running_at"]
        assert _stored(first) == "holding"
        assert _robot(server, first)["robot"]["state"] == "holding"
        assert "STOP serve: stop asked with the Stop button" in _log(run["id"])
        assert _run(server, other["id"])["state"] == "running"


@pytest.mark.timeout(120)
def test_a_stop_before_the_app_starts_means_it_never_starts(tmp_path: Path, home: Path) -> None:
    """A Stop that comes right before the spawn (here, from a before-spawn listener): no process, ever."""
    _install(tmp_path, "idle")
    spawned: list[list[str]] = []

    def spawn(argv: list[str], **kwargs: Any) -> Any:
        spawned.append(argv)
        return proc.spawn_group(argv, **kwargs)

    for server in _serve(ServeDeps(spawn=spawn)):
        follower = _add_followers(server, 1)[0]
        server.runs.before_spawn(lambda run: server.runs.request_stop(run.id, "esc"))
        run = _start(server, "idle", follower)
        done = _ended(server, run["id"])
        assert (done["state"], done["stopped_by"], done["pid"], done["after"]) == ("stopped", "esc", None, "resting")
        assert spawned == []
        assert _stored(follower) == "rest"
        assert not (runs_dir() / f"{run['id']}.report.json").exists()


@pytest.mark.timeout(120)
def test_a_stop_while_the_app_starts_closes_its_stdin_at_once(tmp_path: Path, home: Path) -> None:
    """A Stop that comes while the process starts finds no stdin to close; the spawn path closes it."""
    _install(tmp_path, "idle")
    servers: list[EngineServer] = []
    answers: list[dict[str, Any]] = []

    def spawn(argv: list[str], **kwargs: Any) -> Any:
        run_id = Path(argv[argv.index("--binding") + 1]).name.split(".")[0]
        answers.append(servers[0].runs.request_stop(run_id, "esc"))    # after the check before the spawn
        return proc.spawn_group(argv, **kwargs)

    for server in _serve(ServeDeps(spawn=spawn)):
        servers.append(server)
        follower = _add_followers(server, 1)[0]
        before = _state.read_state(_state.state_path(follower))
        run = _start(server, "idle", follower)
        done = _ended(server, run["id"], timeout=30)
        assert [a["state"] for a in answers] == ["stopping"] and answers[0]["pid"] is None
        assert (done["state"], done["stopped_by"]) == ("stopped", "esc"), _log(run["id"])
        assert isinstance(done["pid"], int) and not _alive(done["pid"])
        assert done["running_at"] is None
        log = _log(run["id"])
        assert "idling until stopped" not in log                  # setup() never ran
        assert done["exit_code"] != -9                            # it ended on the close, not on the SIGKILL
        after = _state.read_state(_state.state_path(follower))
        assert after is not None and before is not None
        assert max(abs(a - b) for a, b in zip(after["joints_deg"], before["joints_deg"], strict=True)) < 0.5
        # The close usually ends the app before its App.run() begins: no robot came up, so it is as it was. When
        # App.run() got there first, the follower came up latched and holds: serve says so.
        if read_end(runs_dir() / f"{run['id']}.end.json", (MAIN,)) is None:
            assert (done["after"], _stored(follower), after["torque"]) == ("resting", "rest", "off")
        else:
            assert (done["after"], _stored(follower), after["held"]) == ("holding", "holding", True)


@pytest.mark.timeout(120)
def test_a_stop_while_the_app_imports_leaves_its_robot_as_it_was(tmp_path: Path, home: Path) -> None:
    """The slow_import app is still importing (as one importing torch does) when the Stop comes."""
    _install(tmp_path, "slow_import")
    for server in _serve():
        follower = _add_followers(server, 1)[0]
        run = _start(server, "slow_import", follower)
        deadline = time.monotonic() + 30
        while "slow_import: importing heavy packages" not in _log_so_far(run["id"]):
            assert time.monotonic() < deadline, _log_so_far(run["id"])
            time.sleep(0.02)
        server.runs.request_stop(run["id"], "esc")
        done = _ended(server, run["id"])
        assert (done["state"], done["running_at"]) == ("stopped", None), _log(run["id"])
        assert read_end(runs_dir() / f"{run['id']}.end.json", (MAIN,)) is None
        assert (_sim(follower)["held"], _sim(follower)["torque"]) == (False, "off")
        assert (done["after"], _stored(follower)) == ("resting", "rest")
        assert _robot(server, follower)["robot"]["state"] == "ready"
        assert "stopped with Esc. Resting, torque off." in _log(run["id"])


@pytest.mark.timeout(120)
def test_a_stop_after_the_follower_folded_says_it_rests(tmp_path: Path, home: Path) -> None:
    """The lingers app finished and its follower folded, torque off, but its process stays."""
    _install(tmp_path, "lingers")
    for server in _serve():
        follower = _add_followers(server, 1)[0]
        run = _start(server, "lingers", follower)
        deadline = time.monotonic() + 30
        while read_end(runs_dir() / f"{run['id']}.end.json", (MAIN,)) != {"main": "rest"}:
            assert time.monotonic() < deadline, _log(run["id"])
            time.sleep(0.02)
        assert _run(server, run["id"])["state"] == "running"
        server.runs.request_stop(run["id"], "stop_button")
        done = _ended(server, run["id"])
        assert done["state"] == "stopped", _log(run["id"])
        assert (_sim(follower)["held"], _sim(follower)["torque"]) == (False, "off")
        assert (done["after"], _stored(follower)) == ("resting", "rest")
        assert _robot(server, follower)["robot"]["state"] == "ready"


@pytest.mark.timeout(120)
def test_a_stale_environment_is_set_up_again_before_the_app_starts(
    tmp_path: Path, home: Path, fake_uv: FakeUv,
) -> None:
    app_path = _install(tmp_path, "ends")

    def make_stale() -> None:
        """The active env's stamp says another engine built it (a failed build takes that folder with it)."""
        if envs.env_status("ends").state != "ready":
            envs.build_env("ends", app_path)
        stamp_file = envs.env_dir("ends", envs.read_pointer("ends").active) / envs.STAMP_FILE
        stamp = json.loads(stamp_file.read_text())
        stamp["engine_version"] = "0.0.1"
        stamp_file.write_text(json.dumps(stamp))
        assert envs.env_status("ends").state == "stale"

    for server in _serve():
        follower = _add_followers(server, 1)[0]
        runs = Events(server, "runs")

        make_stale()
        fake_uv.forget()
        run = _start(server, "ends", follower)
        assert (run["state"], run["starting_step"]) == ("starting", "environment")
        done = _ended(server, run["id"])
        assert done["state"] == "exited", _log(run["id"])
        steps = [e["run"]["starting_step"] for e in runs.take()]
        assert steps[0] == "environment"
        assert steps.index("environment") < steps.index("connecting")
        assert any(argv[:2] == ["pip", "install"] for argv in fake_uv.argvs())
        calls = fake_uv.python_calls()
        starts = [i for i, call in enumerate(calls) if call["argv"][:3] == ["-m", "monorobot", "start"]]
        assert starts and starts[0] > 0
        assert envs.env_status("ends").state == "ready"

        make_stale()
        fake_uv.configure(install_exit=1, install_lines=["error: no matching distribution"])
        failed = _ended(server, _start(server, "ends", follower)["id"])
        assert (failed["state"], failed["cause"]["code"], failed["pid"]) == ("failed", "env_failed", None)
        assert (failed["after"], failed["running_at"]) == ("resting", None)
        assert not (runs_dir() / f"{failed['id']}.report.json").exists()

        fake_uv.configure(install_exit=None, install_lines=None)
        make_stale()
        fake_uv.configure(sleep=30)
        fake_uv.forget()
        stopped = _start(server, "ends", follower)
        _until(server, stopped["id"], lambda r: r["starting_step"] == "environment")
        deadline = time.monotonic() + 10
        while fake_uv.pid() is None:
            assert time.monotonic() < deadline, "uv never started"
            time.sleep(0.05)
        # No app process holds its run lock yet, and it still counts as running.
        assert next(a for a in _ok(server, "GET", "/v0/apps")["apps"] if a["name"] == "ends")["running"] is True
        status, error = _error(server, "DELETE", "/v0/apps/ends", {})
        assert (status, error["code"], error["info"]) == (409, "app_running", {"name": "ends"})
        server.runs.request_stop(stopped["id"], "esc")
        done = _ended(server, stopped["id"], timeout=15)
        assert (done["state"], done["stopped_by"], done["pid"], done["after"]) == ("stopped", "esc", None, "resting")
        assert not (runs_dir() / f"{stopped['id']}.report.json").exists()
        assert not any(call["argv"][:3] == ["-m", "monorobot", "start"] for call in fake_uv.python_calls())
        assert not _alive(fake_uv.pid() or 0)


# An app that writes its run report, says its follower folded to rest, and ends at once (exit code 0).
_REPORTS_THEN_ENDS = """\
import json, os
from pathlib import Path
report = Path(os.environ["MONOROBOT_SERVE_REPORT"])
robot = {"role": "main", "type": "sim_so101_follower", "pid": 999999, "cmd": None, "tel": None}
report.write_text(json.dumps({"schema": "monorobot-run-report/1", "app_pid": os.getpid(), "robot": robot,
                              "peers": {}, "devices": {}}))
end = report.with_name(report.name.replace(".report.json", ".end.json"))
end.write_text(json.dumps({"schema": "monorobot-run-end/1", "robots": {"main": "rest"}}))
"""


@pytest.mark.timeout(120)
def test_a_report_written_just_before_the_app_ends_is_still_read(tmp_path: Path, home: Path) -> None:
    """The app wrote its report and ended before serve's next look (every 50 ms): the run still reached running."""
    _install(tmp_path, "ends")

    def spawn_and_wait(argv: list[str], **kwargs: Any) -> Any:
        child = proc.spawn_group([sys.executable, "-c", _REPORTS_THEN_ENDS], **kwargs)
        child.wait(timeout=30)
        return child

    for server in _serve(ServeDeps(spawn=spawn_and_wait)):
        follower = _add_followers(server, 1)[0]
        reports: list[dict[str, Any]] = []
        server.runs.on_report(lambda _run, found: reports.append(found))
        run = _start(server, "ends", follower)
        done = _ended(server, run["id"])
        assert (done["state"], done["exit_code"], done["driver_pids"]) == ("exited", 0, [999999]), done
        assert done["running_at"] is not None and done["after"] == "resting"
        assert [found["robot"]["pid"] for found in reports] == [999999]
        assert "running on" in _log(run["id"])
        entry = _ok(server, "GET", f"/v0/runs/history?robot_id={follower}")["runs"][0]
        assert (entry["id"], entry["running_at"]) == (run["id"], done["running_at"])


# An app that ends with exit code 1 before its run report, after it wrote what is in END (when anything).
_FAILS_EARLY = """\
import os, sys
from pathlib import Path
report = Path(os.environ["MONOROBOT_SERVE_REPORT"])
end = report.with_name(report.name.replace(".report.json", ".end.json"))
if sys.argv[1] != "-":
    end.write_text(sys.argv[1])
sys.exit(1)
"""


@pytest.mark.timeout(120)
@pytest.mark.parametrize(("end", "stored", "after"), [
    ("not json", "holding", "holding"),         # can't be read: it may have come up, so it holds
    ("-", "rest", "resting"),                   # no end file: no robot began its start, so it is as it was
])
def test_an_app_that_fails_before_running_stores_what_its_end_file_allows(
    end: str, stored: str, after: str, tmp_path: Path, home: Path,
) -> None:
    """Only a missing end file means "never began"."""
    _install(tmp_path, "ends")

    def spawn(argv: list[str], **kwargs: Any) -> Any:
        return proc.spawn_group([sys.executable, "-c", _FAILS_EARLY, end], **kwargs)

    for server in _serve(ServeDeps(spawn=spawn)):
        follower = _add_followers(server, 1)[0]
        assert _stored(follower) == "rest"
        run = _start(server, "ends", follower)
        done = _ended(server, run["id"])
        assert (done["state"], done["exit_code"], done["running_at"]) == ("failed", 1, None), done
        assert done["cause"]["code"] == "app_error"
        assert (done["after"], _stored(follower)) == (after, stored), _log(run["id"])


@pytest.mark.timeout(120)
def test_a_run_sees_no_token_from_serves_environment(
    tmp_path: Path, home: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install(tmp_path, "prints_env")
    secrets = {
        "GH_TOKEN": "gho_test1234567890",
        "MONOROBOT_GITHUB_TOKEN": "gho_test0987654321",
        "HF_TOKEN": "hf_testABCDEFGHIJKLMNOPQRSTUVWXYZ",
        "GITHUB_TOKEN": "ghp_test1122334455",
    }
    for name, value in secrets.items():
        monkeypatch.setenv(name, value)
    for server in _serve():
        follower = _add_followers(server, 1)[0]
        run = _start(server, "prints_env", follower)
        done = _ended(server, run["id"])
        assert done["state"] == "exited", _log(run["id"])
        log = _log(run["id"])
        assert "environment names:" in log and "MONOROBOT_SERVE_REPORT" in log and "MONOROBOT_APP_DATA" in log
        for name, value in secrets.items():
            assert name not in log and value not in log, name


def _environ(pid: int) -> dict[str, str]:
    entries = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
    return dict(entry.decode().split("=", 1) for entry in entries if b"=" in entry)


@pytest.mark.timeout(120)
@pytest.mark.skipif(sys.platform != "linux", reason="/proc and Linux's allowlist")
def test_on_linux_an_app_and_its_drivers_get_the_sound_server_never_the_display_or_the_bus(
    tmp_path: Path, home: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The bus and Wayland get addresses that can't connect; the HAL's ``ipc://`` sockets go under
    ``XDG_RUNTIME_DIR``."""
    # A short folder: a socket path under it must stay below Linux's 108 bytes (hal/supervisor.py).
    runtime = Path(tempfile.mkdtemp(prefix="xdg-", dir=os.environ.get("TMPDIR") or "/tmp"))
    session = {
        "XDG_RUNTIME_DIR": str(runtime),
        "PULSE_SERVER": f"unix:{runtime}/pulse/native",
        "PIPEWIRE_RUNTIME_DIR": str(runtime),
        "XDG_CACHE_HOME": str(tmp_path / "cache"),
    }
    display_and_bus = {
        "DISPLAY": ":0", "WAYLAND_DISPLAY": "wayland-0", "XAUTHORITY": str(tmp_path / "Xauthority"),
        "DBUS_SESSION_BUS_ADDRESS": f"unix:path={runtime}/bus",
    }
    for name, value in {**session, **display_and_bus}.items():
        monkeypatch.setenv(name, value)
    try:
        _install(tmp_path, "teleop")
        for server in _serve():
            follower = _add_followers(server, 1)[0]
            _ok(server, "POST", "/v0/robots", {"via": "sim", "type": "sim_so101_leader"})
            run = _start(server, "teleop", follower)
            running = _until(server, run["id"], lambda r: r["state"] == "running")
            assert len(running["driver_pids"]) == 2, running
            for pid in (running["pid"], *running["driver_pids"]):
                environ = _environ(pid)
                assert {name: environ.get(name) for name in session} == session, pid
                assert {name: environ.get(name) for name in display_and_bus} == {
                    "DISPLAY": None, "XAUTHORITY": None, **proc.BLOCKED_ON_LINUX}, pid
            report = json.loads((runs_dir() / f"{run['id']}.report.json").read_text(encoding="utf-8"))
            endpoints = [report["robot"]["cmd"], report["robot"]["tel"],
                         report["peers"]["leader"]["cmd"], report["peers"]["leader"]["tel"]]
            assert all(e.startswith(f"ipc://{runtime}/convex-") for e in endpoints), endpoints
            server.runs.request_stop(run["id"], "esc")
            assert _ended(server, run["id"])["state"] == "stopped", _log(run["id"])
    finally:
        shutil.rmtree(runtime, ignore_errors=True)


def test_the_history_route_filters_and_bounds(home: Path) -> None:
    history = History()
    for n in range(205):
        history.append({
            "id": f"r_{n:012x}", "app": "teleop" if n % 2 else "wave", "version": "0.1.0",
            "robot_id": "sim-follower-1", "peers": {"leader": "sim-leader-1"} if n % 2 else {},
            "started_at": n, "running_at": n if n % 3 else None, "ended_at": n + 10, "exit_code": 0,
            "cause_code": None, "stopped_by": None,
        })
    for server in _serve():
        newest = _ok(server, "GET", "/v0/runs/history")["runs"]
        assert len(newest) == 50 and newest[0]["id"] == f"r_{204:012x}"
        assert list(newest[0]) == list(SUMMARY_FIELDS)
        assert len(_ok(server, "GET", "/v0/runs/history?limit=500")["runs"]) == 200
        assert len(_ok(server, "GET", "/v0/runs/history?limit=3")["runs"]) == 3
        leader = _ok(server, "GET", "/v0/runs/history?robot_id=sim-leader-1&limit=200")["runs"]
        assert len(leader) == 102 and all(r["app"] == "teleop" for r in leader)
        for bad in ("0", "-1", "x", "1e3"):
            status, error = _error(server, "GET", f"/v0/runs/history?limit={bad}")
            assert (status, error["code"]) == (400, "bad_request"), bad
        status, error = _error(server, "GET", "/v0/runs/r_000000000000")
        assert (status, error["code"]) == (404, "not_found")
        assert _ok(server, "GET", "/v0/runs")["runs"] == []
        assert "runs" in _ok(server, "GET", "/v0/health")["capabilities"]

        status, error = _error(server, "POST", "/v0/runs", {"app": "nothing", "robot_id": "sim-follower-1"})
        assert (status, error["code"]) == (404, "not_installed")
        status, error = _error(server, "POST", "/v0/runs", {"app": "nothing"})
        assert (status, error["code"]) == (400, "bad_request")
        status, error = _error(server, "POST", "/v0/runs", {"app": "x", "robot_id": "a/b"})
        assert (status, error["code"]) == (400, "bad_request")
        status, error = _error(server, "POST", "/v0/runs", {"app": "x", "robot_id": "r", "also": []})
        assert (status, error["code"]) == (400, "bad_request")


def test_old_run_files_go_and_the_history_is_trimmed_at_start(home: Path) -> None:
    folder = runs_dir()
    folder.mkdir(parents=True)
    old = time.time() - 8 * 86400
    for name in ("r_old.log", "r_old.report.json", "r_old.end.json", "r_old.binding.yaml", "keep.txt", "r_new.log"):
        (folder / name).write_text("x")
    for name in ("r_old.log", "r_old.report.json", "r_old.end.json", "r_old.binding.yaml", "keep.txt"):
        os.utime(folder / name, (old, old))
    (folder / "index.jsonl").write_text("".join(json.dumps({"id": f"r_{n}"}) + "\n" for n in range(5010)))
    os.utime(folder / "index.jsonl", (old, old))
    for server in _serve():
        assert server is not None
    assert sorted(p.name for p in folder.iterdir()) == ["index.jsonl", "keep.txt", "r_new.log"]
    lines = (folder / "index.jsonl").read_text().splitlines()
    assert len(lines) == 5000 and json.loads(lines[0]) == {"id": "r_10"}
    assert remove_old_files(folder) == []


def test_the_cause_of_a_failed_run() -> None:
    assert cause_of(1, ["x"] * 300 + ["Traceback", "monorobot.hal.safety.SafetyViolation: too far"])["code"] == (
        "safety_violation")
    # Only the last 200 lines count.
    assert cause_of(1, ["SafetyViolation: long ago"] + ["x"] * 200)["code"] == "app_error"
    hinted = cause_of(1, ["error: robot process exited", "Likely cause: lerobot is not installed  "])
    assert hinted["code"] == "robot_failed" and hinted["info"] == {"hint": "lerobot is not installed"}
    assert hinted["detail"] == "lerobot is not installed"
    secret = cause_of(1, ["Likely cause: bad token gho_abcdefabcdef1234"])
    assert "gho_" not in json.dumps(secret)
    plain = cause_of(-9, ["the app stopped on an error"])
    assert (plain["code"], plain["info"]) == ("app_error", {"exit_code": -9})


def test_what_the_robot_does_after_its_run() -> None:
    follower = {"on_exit": "rest"}
    assert after_for(follower, "holds", exited=True) == "resting"
    assert after_for({"on_exit": "hold"}, "holds", exited=True) == "holding"
    assert after_for({"on_exit": "release"}, "holds", exited=True) == "released"
    assert after_for(follower, "holds", exited=False) == "holding"            # a Stop, or a crash once it ran
    assert after_for({}, "released", exited=True) == "released"               # a leader
    assert after_for({}, "settles", exited=False) == "settled"
    assert after_for({}, "stops", exited=False) == "resting"


def _run_robot(role: str = MAIN, stop_effect: str = "holds", **kwargs: Any) -> RunRobot:
    return RunRobot(
        role=role, robot_id=f"sim-{role}-1", name=role, type="sim_so101_follower", app_type="sim_so101_follower",
        via="sim", port=None, kwargs=kwargs, connect_mode="configure", stop_effect=stop_effect,
    )


def test_what_a_runs_end_file_says_decides_after_and_the_stored_state() -> None:
    """Only a confirmed rest writes rest; a robot that may hold is stored holding."""
    arm = _run_robot(on_exit="rest")
    leader = _run_robot("leader", "released")

    def both(state: str, ends: dict[str, str] | None, *, ran: bool = True, spawned: bool = True) -> tuple:
        return (after_end(arm, state, spawned=spawned, ran=ran, ends=ends),
                stored_after([arm, leader], state, spawned=spawned, ran=ran, ends=ends))

    held = {"sim-main-1": "holding"}
    # Exited: what its driver reported, not what the run's settings asked for.
    assert both("exited", {"main": "rest"}) == ("resting", {"sim-main-1": "rest"})
    assert both("exited", {"main": "release"}) == ("released", {"sim-main-1": "rest"})
    assert both("exited", {"main": "hold"}) == ("holding", held)                 # held instead of folding
    assert both("exited", {"main": "up"}) == ("holding", held)                   # its driver didn't say
    assert both("exited", None) == ("holding", held)                             # no end file: not confirmed
    # A Stop: what its driver said when it says it (it folded before the Stop came: resting), else its stop_effect
    # once it came up or may have; a robot that never came up is as it was.
    assert both("stopped", {"main": "rest"}) == ("resting", {"sim-main-1": "rest"})
    assert both("stopped", {"main": "hold"}, ran=False) == ("holding", held)
    assert both("stopped", {"main": "up"}, ran=False) == ("holding", held)
    assert both("stopped", {"main": "starting"}, ran=False) == ("holding", held)
    assert both("stopped", None) == ("holding", held)                           # it ran: its report named it
    assert both("stopped", None, ran=False) == (None, {})                       # the app never began its start
    assert both("stopped", {}, ran=False) == (None, {})
    # Failed once running, or before it with the robot up or maybe up: holding.
    assert both("failed", {"main": "hold"}) == ("holding", held)
    assert both("failed", {"main": "up"}, ran=False) == ("holding", held)
    assert both("failed", {"main": "starting"}, ran=False) == ("holding", held)
    # It folded on a failed start (another robot didn't start), or in a run that failed once running (an exit code
    # other than 0 after a clean end): resting, as its driver confirmed, and stored so.
    assert both("failed", {"main": "rest"}, ran=False) == ("resting", {"sim-main-1": "rest"})
    assert both("failed", {"main": "release"}) == ("released", {"sim-main-1": "rest"})
    assert both("failed", {"main": "rest"}) == ("resting", {"sim-main-1": "rest"})
    # It never came up, or no app ever started: as it was stored.
    assert both("failed", {}, ran=False) == (None, {})
    assert both("failed", None, ran=False) == (None, {})
    assert both("stopped", None, ran=False, spawned=False) == (None, {})
    # A robot that doesn't hold after a Stop is never stored; with no exit effect, its on_exit or stop_effect.
    plain = _run_robot(stop_effect="stops")
    assert after_end(plain, "exited", spawned=True, ran=True, ends={"main": "up"}) == "resting"
    assert stored_after([plain], "failed", spawned=True, ran=True, ends={"main": "up"}) == {}


def test_a_robot_whose_driver_says_it_holds_is_stored_holding_whatever_its_stop_effect() -> None:
    """A leader can end holding, torque on: its ``on_exit`` held it in HOLD or TRACK, or its fold failed."""
    arm = _run_robot(on_exit="rest")
    leader = _run_robot("leader", "released")
    robots = [arm, leader]
    ran = {"spawned": True, "ran": True}
    assert stored_after(robots, "exited", ends={"main": "rest", "leader": "hold"}, **ran) == {
        "sim-main-1": "rest", "sim-leader-1": "holding"}
    assert stored_after(robots, "exited", ends={"main": "rest", "leader": "release"}, **ran) == {
        "sim-main-1": "rest", "sim-leader-1": "rest"}
    assert stored_after(robots, "exited", ends={"main": "rest", "leader": "up"}, **ran) == {"sim-main-1": "rest"}
    main = _run_robot(MAIN, "released")
    assert after_end(main, "exited", ends={"main": "hold"}, **ran) == "holding"
    assert after_end(main, "exited", ends={"main": "release"}, **ran) == "released"
    assert after_end(main, "exited", ends={"main": "up"}, **ran) == "released"


def test_a_runs_end_file_is_read_only_in_its_shape(tmp_path: Path) -> None:
    """Only a missing file is None; one that can't be read names every role starting."""
    path = tmp_path / "r_0123456789ab.end.json"
    roles = (MAIN, "leader")
    assert read_end(path, roles) is None
    path.write_text(json.dumps({"schema": "monorobot-run-end/1", "robots": {"main": "hold", "leader": "up", "x": 3}}))
    assert read_end(path, roles) == {"main": "hold", "leader": "up"}
    for bad in ("not json", "[]", "", json.dumps({"schema": "other/1", "robots": {}}),
                json.dumps({"schema": "monorobot-run-end/1", "robots": []})):
        path.write_text(bad)
        assert read_end(path, roles) == {"main": "starting", "leader": "starting"}, bad
    path.write_bytes(b"\xff\xfe not text")
    assert read_end(path, roles) == {"main": "starting", "leader": "starting"}
    path.unlink()
    path.mkdir()                                                        # there, but not a file it can read
    assert read_end(path, (MAIN,)) == {"main": "starting"}


def _plan_run(app: str = "teleop") -> runs_module.Run:
    robot = RunRobot(
        role=MAIN, robot_id="sim-follower-1", name="Lefty", type="sim_so101_follower", app_type="sim_so101_follower",
        via="sim", port=None, kwargs={"on_exit": "rest"}, connect_mode="configure", stop_effect="holds",
    )
    plan = RunPlan(
        run_id="r_0123456789ab", app=app, key=None, version="0.1.0", app_dir=Path("/nowhere"), env_state="ready",
        python=None, data_dir=Path("/nowhere"), robot=robot, peers={}, cameras=(), env={},
    )
    return runs_module.Run(plan=plan, started_at=0)


def test_serves_lines_in_a_run_log_are_plain_words() -> None:
    assert stopped_words("esc") == "stopped with Esc."
    if sys.platform == "darwin":                  # Linux's words: tests/unit/test_platform_words.py
        assert stopped_words("cmd_period") == "stopped with Cmd+period."
        assert stopped_words("sleep") == "stopped because the Mac is going to sleep."
    assert stopped_words(None) == "stopped."
    for source in STOPPED_BY:
        words = stopped_words(source)
        assert words.startswith("stopped ") and "_" not in words and "(" not in words and words.endswith("."), source

    run = _plan_run()
    words = runs_module.RunManager._end_words
    run.stopped_by = "esc"
    assert words(run, "stopped", None, "holding") == ("STOP", "stopped with Esc. Holding its position, torque on.")
    assert words(run, "exited", None, "resting") == ("OK", "teleop ended. Resting, torque off.")
    for code, text in {
        "app_error": "teleop stopped with an error.",
        "safety_violation": "teleop asked Lefty to move past its safe limits, so it stopped.",
        "robot_failed": "teleop stopped because a robot didn't start.",
        "start_timeout": "Lefty didn't answer in time, so teleop stopped.",
        "env_failed": "setting up teleop's Python environment failed.",
    }.items():
        level, line = words(run, "failed", {"code": code}, "holding")
        assert (level, line) == ("ERROR", f"{text} Holding its position, torque on."), code
        assert code not in line


def test_the_start_timeout_gives_each_driver_its_time() -> None:
    def plan(*types_: str, cameras: int = 0) -> Any:
        return types.SimpleNamespace(robots=[types.SimpleNamespace(type=t) for t in types_], cameras=[0] * cameras)

    assert start_timeout_s(plan("sim_so101_follower")) == 40.0
    assert start_timeout_s(plan("sim_so101_follower", "sim_so101_leader", cameras=1)) == 100.0
    assert start_timeout_s(plan("softbank_pepper")) == 50.0                   # its own 40 s is longer than 30
    assert start_timeout_s(plan("no_such_type")) == 40.0
    assert runs_module.REPORT_POLL_S == 0.05


OPENROUTER_KEY = "sk-or-v1-" + "9f2c4b5a69780f1e" * 4          # made up, in OpenRouter's shape
KEY_ID = "k_3f9a1c7be2d40a11"
MODEL_SLOT = 'network = true\napi_keys = [{name = "model", providers = ["anthropic", "openrouter"]}, ' \
             '{name = "speech", providers = ["openai"], required = false}]\n'


def _install_with_keys(root: Path, app: str, tool: str = MODEL_SLOT) -> Path:
    project = root / "src" / app
    shutil.copytree(FIXTURES / app, project)
    (project / "pyproject.toml").write_text(PYPROJECT.format(name=app) + tool, encoding="utf-8")
    path, _ = install_mrbot(build_mrbot(project, author_handle="acme"), origin=STORE)
    envs.build_env(app, path)
    return path


def _files_holding(root: Path, value: str) -> list[str]:
    needle = value.encode()
    found = []
    for path in root.rglob("*"):
        try:
            if path.is_file() and not path.is_symlink() and needle in path.read_bytes():
                found.append(str(path))
        except OSError:
            continue
    return found


@pytest.mark.timeout(120)
def test_the_app_gets_the_picked_key_and_nothing_logs_or_keeps_it(tmp_path: Path, home: Path) -> None:
    _install_with_keys(tmp_path, "prints_env")
    for server in _serve():
        follower = _add_followers(server, 1)[0]
        run = _start(server, "prints_env", follower, keys={
            "model": {"provider": "openrouter", "value": OPENROUTER_KEY, "id": KEY_ID, "label": "Work"},
            "speech": None,
        })
        assert run["api_keys"] == [{"slot": "model", "provider": "openrouter", "id": KEY_ID, "label": "Work"}]
        done = _ended(server, run["id"])
        assert done["state"] == "exited", _log(run["id"])
        assert done["api_keys"] == run["api_keys"]
        log = _log(run["id"])
        assert 'uses the openrouter key "Work" for model' in log
        assert "env OPENROUTER_API_KEY=[token]" in log
        assert 'env MONOROBOT_API_KEYS={"model": {"provider": "openrouter", "env": "OPENROUTER_API_KEY"}}' in log
        assert OPENROUTER_KEY not in log
        history = _ok(server, "GET", "/v0/runs/history")["runs"]
        assert OPENROUTER_KEY not in json.dumps(history)
    # The engine's home and the test's HOME (the fake uv's own call record, outside both, is a test double's).
    assert _files_holding(runs_dir().parent, OPENROUTER_KEY) == _files_holding(home, OPENROUTER_KEY) == []


@pytest.mark.timeout(120)
def test_the_sdk_reads_the_key_and_the_apps_own_log_hides_it(tmp_path: Path, home: Path) -> None:
    _install_with_keys(tmp_path, "uses_key")
    for server in _serve():
        follower = _add_followers(server, 1)[0]
        run = _start(server, "uses_key", follower, keys={"model": {"provider": "openrouter", "value": OPENROUTER_KEY}})
        done = _ended(server, run["id"])
        log = _log(run["id"])
        assert done["state"] == "exited", log
        assert f"model key from openrouter, {len(OPENROUTER_KEY)} characters: [token]" in log
        assert "speech key: None" in log
        assert "uses an openrouter key for model" in log
        assert OPENROUTER_KEY not in log


@pytest.mark.timeout(120)
def test_a_run_that_misses_a_required_key_is_refused_and_a_bad_one_is_blanked(tmp_path: Path, home: Path) -> None:
    from monorobot.redact import MASK, redact

    _install_with_keys(tmp_path, "prints_env")
    for server in _serve():
        follower = _add_followers(server, 1)[0]
        status, error = _error(server, "POST", "/v0/runs", {"app": "prints_env", "robot_id": follower})
        assert (status, error["code"], error["message"]) == (409, "needs_api_key", "This app needs an API key.")
        assert error["info"] == {"slots": [{"name": "model", "providers": ["anthropic", "openrouter"]}],
                                 "reason": "missing"}
        stray = "sk-or-v1-" + "77aa88bb99cc00dd" * 4
        status, error = _error(server, "POST", "/v0/runs", {
            "app": "prints_env", "robot_id": follower, "keys": {"model": {"provider": "openai", "value": stray}}})
        assert (status, error["code"]) == (400, "bad_request")
        assert stray not in json.dumps(error)
        assert redact(f"x {stray} y") == f"x {MASK} y"      # registered before the body was judged
        # Even a body that fails before the keys are read registers them.
        odd = "Zq" * 12
        status, error = _error(server, "POST", "/v0/runs", {"app": 3, "keys": {"model": {"value": odd}}})
        assert status == 400 and redact(odd) == MASK
        assert server.runs.list() == []


@pytest.mark.timeout(120)
def test_health_lists_api_keys(tmp_path: Path, home: Path) -> None:
    for server in _serve():
        assert "api_keys" in _ok(server, "GET", "/v0/health")["capabilities"]


@pytest.mark.timeout(120)
@pytest.mark.skipif(sys.platform != "linux", reason="/proc/<pid>/environ")
def test_the_drivers_never_get_the_key(tmp_path: Path, home: Path) -> None:
    _install_with_keys(tmp_path, "idle")
    for server in _serve():
        follower = _add_followers(server, 1)[0]
        run = _start(server, "idle", follower, keys={"model": {"provider": "openrouter", "value": OPENROUTER_KEY}})
        running = _until(server, run["id"], lambda r: r["state"] == "running")
        assert running["driver_pids"], running
        assert _environ(running["pid"])["OPENROUTER_API_KEY"] == OPENROUTER_KEY
        for pid in running["driver_pids"]:
            environ = _environ(pid)
            assert "OPENROUTER_API_KEY" not in environ and environ["MONOROBOT_API_KEYS"] == "{}", pid
        server.runs.request_stop(run["id"], "esc")
        assert _ended(server, run["id"])["state"] == "stopped", _log(run["id"])


def _install_reading(root: Path, *, reads: bool = True) -> Path:
    project = root / "src" / "reads_input"
    shutil.copytree(FIXTURES / "reads_input", project)
    tool = PYPROJECT.format(name="reads_input") + ('inputs = ["text"]\n' if reads else "")
    (project / "pyproject.toml").write_text(tool, encoding="utf-8")
    path, _ = install_mrbot(build_mrbot(project, author_handle="acme"), origin=STORE)
    envs.build_env("reads_input", path)
    return path


def _input(server: EngineServer, run_id: str, text: str) -> tuple[int, Any]:
    return _call(server, "POST", f"/v0/runs/{run_id}/input", {"text": text, "kind": "text"})


def _until_in_log(run_id: str, words: str, timeout: float = 30.0) -> str:
    deadline = time.monotonic() + timeout
    while words not in (log := _log_so_far(run_id)):
        assert time.monotonic() < deadline, f"{words!r} never came: {log}"
        time.sleep(0.05)
    return log


@pytest.mark.timeout(120)
@pytest.mark.parametrize("end", ["exited", "stopped", "failed"])
def test_two_messages_reach_the_app_in_order_and_the_file_goes_with_the_run(
    tmp_path: Path, home: Path, end: str, caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="monorobot.serve")
    _install_reading(tmp_path)
    for server in _serve():
        follower = _add_followers(server, 1)[0]
        assert "run_input" in _ok(server, "GET", "/v0/health")["capabilities"]
        app = next(a for a in _ok(server, "GET", "/v0/apps")["apps"] if a["name"] == "reads_input")
        assert app["inputs"] == ["text"]
        run = _start(server, "reads_input", follower)
        _until(server, run["id"], lambda r: r["state"] == "running")
        _until_in_log(run["id"], "reading input from the run file (named by serve)")
        path = runs_dir() / f"{run['id']}.input.jsonl"
        assert stat.S_IMODE(path.stat().st_mode) == 0o600

        first = _input(server, run["id"], "  put the red\tblock in the bowl \n")
        second = _input(server, run["id"], "now the blue one")
        assert (first[0], second[0]) == (200, 200)
        assert (first[1]["seq"], second[1]["seq"]) == (1, 2)
        assert first[1]["at"] <= second[1]["at"]
        lines = [json.loads(line) for line in path.read_text().splitlines()]
        assert [(m["seq"], m["kind"], m["text"]) for m in lines] == [
            (1, "text", "put the red block in the bowl"), (2, "text", "now the blue one")]
        log = _until_in_log(run["id"], "heard 2 (text): now the blue one")
        assert log.index("heard 1 (text): put the red block in the bowl") < log.index("heard 2")
        serve_lines = [r.getMessage() for r in caplog.records if r.name.startswith("monorobot.serve")]
        assert f"run {run['id']}: input 1 (29 characters)" in serve_lines
        assert f"run {run['id']}: input 2 (16 characters)" in serve_lines
        assert not [line for line in serve_lines if "red block" in line or "blue one" in line]

        if end == "stopped":
            server.runs.request_stop(run["id"], "esc")
        else:
            assert _input(server, run["id"], "done" if end == "exited" else "fail")[0] == 200
        done = _ended(server, run["id"])
        assert done["state"] == end, (done, _log(run["id"]))
        assert not path.exists()
        status, error = _error(server, "POST", f"/v0/runs/{run['id']}/input", {"text": "too late"})
        assert (status, error["code"], error["message"]) == (409, "run_not_active", "The app isn't running anymore.")


@pytest.mark.timeout(120)
def test_an_app_that_reads_no_text_refuses_typed_words(tmp_path: Path, home: Path) -> None:
    _install_reading(tmp_path, reads=False)
    for server in _serve():
        follower = _add_followers(server, 1)[0]
        run = _start(server, "reads_input", follower)
        _until(server, run["id"], lambda r: r["state"] == "running")
        status, error = _error(server, "POST", f"/v0/runs/{run['id']}/input", {"text": "hello"})
        assert (status, error["code"], error["message"]) == (409, "input_not_read", "This app doesn't read typed text.")
        server.runs.request_stop(run["id"], "esc")
        _ended(server, run["id"])


@pytest.mark.timeout(120)
def test_a_first_run_on_another_robot_gets_its_driver_ready_before_the_app_starts(
    tmp_path: Path, home: Path, fake_uv: FakeUv, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An app whose robots need different drivers: the run asks for the robot's driver, which the env lacks."""
    _install(tmp_path, "ends")
    asked: list[tuple[str, list[str]]] = []
    lacking = {"sim_so101_follower"}
    built: list[tuple[str, ...]] = []
    real_build = envs.build_env

    def robots_to_add(app: str, _app_dir: Path, slugs: Any, **_kw: Any) -> list[str]:
        asked.append((app, list(slugs)))
        return [slug for slug in slugs if slug in lacking]

    def build_env(app: str, app_dir: Path, **kwargs: Any) -> Any:
        robots = tuple(kwargs.get("robots", ()))
        built.append(robots)
        if fail_with is not None:
            raise fail_with
        lacking.difference_update(robots)
        return real_build(app, app_dir, **kwargs)

    fail_with: Exception | None = envs.EnvBuildFailed("setting up ends failed: no cyclonedds for this computer",
                                                      reason="sdist_only", package="cyclonedds")
    monkeypatch.setattr(envs, "robots_to_add", robots_to_add)
    monkeypatch.setattr(envs, "build_env", build_env)
    for server in _serve():
        follower = _add_followers(server, 1)[0]

        failed = _ended(server, _start(server, "ends", follower)["id"])
        log = _log(failed["id"])
        assert (failed["state"], failed["cause"]["code"], failed["pid"]) == ("failed", "env_failed", None), log
        assert "first run on the" in log and "getting its driver ready for ends" in log
        assert built == [("sim_so101_follower",)]

        fail_with = None
        run = _start(server, "ends", follower)
        assert (run["state"], run["starting_step"]) == ("starting", "environment")
        done = _ended(server, run["id"])
        assert done["state"] == "exited", _log(run["id"])
        assert built[-1] == ("sim_so101_follower",) and asked[-1] == ("ends", ["sim_so101_follower"])

        # The next run on it sets nothing up.
        count = len(built)
        again = _start(server, "ends", follower)
        assert again["starting_step"] != "environment"
        assert _ended(server, again["id"])["state"] == "exited"
        assert len(built) == count

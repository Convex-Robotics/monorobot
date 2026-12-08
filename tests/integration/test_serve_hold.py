"""Serve and a robot whose hold is its driver's process: adopted, kept ``holding``, lowered, released, lost.

A test row for the fake ``ProcessHoldArm`` stands in for such a robot type. Nothing reaches hardware or the network.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import logging
import os
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from monorobot.detect.store import RobotStore, StoredRobot
from monorobot.detect.types import ROBOT_TYPES
from monorobot.hal.hold import HOLD_WORDS, hold_record_path, read_hold_records
from monorobot.hal.registry import load_adapter, register_adapter
from monorobot.packaging import envs
from monorobot.packaging.build import build_mrbot
from monorobot.packaging.envs import AppEnv
from monorobot.packaging.install import install_mrbot
from monorobot.serve import runs as runs_mod
from monorobot.serve.api import ApiError
from monorobot.serve.deps import ServeDeps
from monorobot.serve.events import StreamEnded
from monorobot.serve.park import helper_argv
from monorobot.serve.run_plan import plan_run
from monorobot.serve.runs import History
from monorobot.serve.server import EngineServer
from tests.integration.stop_helpers import (
    PYPROJECT,
    STORE,
    add_sim,
    alive,
    call,
    ended,
    error,
    ok,
    report,
    robot,
    run_log,
    running,
    serving,
    start,
    until,
    use_fake_uv,
    use_home,
    wait_for_line,
    wait_gone,
)
from tests.integration.stop_helpers import install as install_fixture
from tests.robots.fake_process_hold import ProcessHoldArm, read_trace
from tests.unit.test_serve_run_plan import install as install_app
from tests.unit.usb_fakes import past_the_interlock

REPO_ROOT = Path(__file__).resolve().parents[2]
SLUG = "fake_process_hold"
ROBOT_ID = "addr-fake-arm-1"
RUN_ID = "r_00c0ffee0001"
START = 1_791_800_000_000

pytestmark = [
    pytest.mark.integration,
    pytest.mark.timeout(90),
    pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals and process sessions"),
]


class Scene:
    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path
        self.trace = tmp_path / "trace.txt"
        self.pid: int | None = None
        self.proxy: Any = None

    def hold(self, **kwargs: Any) -> int:
        arm = load_adapter(SLUG, isolate=True, trace_path=str(self.trace), **kwargs)
        self.pid = arm.process_info()["pid"]
        assert arm.move_joints([0.2] * 5) is True
        arm.stop_and_latch()
        arm.close()
        assert arm.exit_effect == "hold"
        self.proxy = arm
        record = _wait_record(self.pid)
        assert record.run_id == RUN_ID
        return self.pid


def _wait_record(pid: int, timeout: float = 10.0) -> Any:
    deadline = time.monotonic() + timeout
    while True:
        found = [record for record in read_hold_records() if record.pid == pid]
        if found:
            return found[0]
        assert time.monotonic() < deadline, f"process {pid} never wrote its hold record"
        time.sleep(0.05)


def _the_fake_row(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, child_home: Path) -> None:
    monkeypatch.setenv("HOME", str(child_home))
    monkeypatch.setenv("HF_LEROBOT_CALIBRATION", str(tmp_path / "calibration"))
    row = dataclasses.replace(
        ROBOT_TYPES["hf_so101_follower"], slug=SLUG, name="Fake held arm", family=SLUG, connect="network",
        add_by_hand=("address",), usb_ids=(), auto_usb_ids=(), stop_effect="holds",
        address_kwargs=("host", "port"), default_net_port=5799,
    )
    monkeypatch.setitem(ROBOT_TYPES, SLUG, row)
    past_the_interlock(monkeypatch, "monorobot.serve.run_plan")
    # The fake's driver runs in this test as an app would run it; the interlock is for real robot types.
    monkeypatch.setattr("monorobot.hal.registry._check_sim_only", lambda *_args, **_kwargs: None)
    register_adapter(SLUG, ProcessHoldArm, cmd_port=5797, tel_port=5798, override=True)
    RobotStore().put(StoredRobot(id=ROBOT_ID, type=SLUG, name="Lefty", via="address", host="127.0.0.1",
                                 role_source="type", added_at=START, last_seen_at=START, state="rest",
                                 state_since=START))


def _kill_the_holds() -> None:
    for record in read_hold_records():
        try:
            os.kill(record.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


@pytest.fixture
def scene(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, child_home: Path) -> Iterator[Scene]:
    monkeypatch.setenv("MONOROBOT_SERVE_REPORT", f"runs/{RUN_ID}.report.json")
    _the_fake_row(tmp_path, monkeypatch, child_home)
    History().append({"id": RUN_ID, "app": "hold_demo", "version": "0.1.0", "robot_id": ROBOT_ID, "peers": {},
                      "started_at": START, "running_at": START, "ended_at": START + 1000, "exit_code": 0,
                      "cause_code": None, "stopped_by": "menu"})
    found = Scene(tmp_path)
    yield found
    _kill_the_holds()


def _serving() -> Iterator[EngineServer]:
    # Lefty is added by its address; nothing listens there, so the run's reach check is skipped.
    server = EngineServer(deps=ServeDeps(camera_names=lambda fresh=False: [], camera_scan=lambda **_: [],
                                         tcp_connect=lambda _host, _port, _timeout: None))
    server.start()
    try:
        yield server
    finally:
        server.stop()


def _job_ended(server: EngineServer, job_id: str, timeout: float = 30.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while True:
        job = ok(server, "GET", f"/v0/jobs/{job_id}")["job"]
        if job["state"] in ("done", "failed", "cancelled"):
            return job
        assert time.monotonic() < deadline, job
        time.sleep(0.05)


def _until(check: Any, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < deadline, "never happened"
        time.sleep(0.05)


def test_a_held_robot_reads_holding_and_refuses_a_run_and_forget(scene: Scene) -> None:
    scene.hold()
    for server in _serving():
        held = robot(server, ROBOT_ID)
        assert held["state"] == "holding" and held["hold_needs_the_process"] is True and held["kept"] is False
        keys = list(held)
        assert keys[keys.index("kept") + 1] == "hold_needs_the_process"
        assert RobotStore().get(ROBOT_ID).state == "holding"

        status, refused = error(server, "DELETE", f"/v0/robots/{ROBOT_ID}")
        assert (status, refused["code"], refused["message"]) == (409, "robot_holding", "Lower or release Lefty first.")

        install_app("hold_demo", f"robot:\n  type: {SLUG}\n", [SLUG])
        with pytest.raises(ApiError) as caught:
            plan_run("hold_demo", ROBOT_ID, robots=server.robots, port_free=lambda _p: True,
                     probe_role=lambda _r: None,
                     envs=lambda _a: AppEnv("ready", key="0123456789ab", built_at=START))
        assert (caught.value.status, caught.value.code) == (409, "robot_holding")
        assert caught.value.message == "Lower or release Lefty first."
        assert alive(scene.pid)


def test_adopting_a_driver_that_holds_an_arm_clears_at_rest(scene: Scene) -> None:
    """No type in today's table both holds through its driver's process and has a Lower that leaves it folded."""
    RobotStore().update(ROBOT_ID, state="holding", at_rest=True, kept=True)
    before = RobotStore().get(ROBOT_ID)
    assert (before.state, before.at_rest, before.kept) == ("holding", True, True)
    scene.hold()
    for server in _serving():
        assert server.holds.held(ROBOT_ID) is not None
        after = RobotStore().get(ROBOT_ID)
        assert (after.state, after.at_rest, after.kept, after.state_since) == (
            "holding", False, False, before.state_since)
        assert {**after.to_dict(), "at_rest": True, "kept": True} == before.to_dict()
        shown = robot(server, ROBOT_ID)
        assert (shown["state"], shown["at_rest"], shown["hold_needs_the_process"]) == ("holding", False, True)


def test_park_lowers_through_the_driver_then_the_robot_rests(scene: Scene) -> None:
    pid = scene.hold()
    for server in _serving():
        status, answer = call(server, "POST", f"/v0/robots/{ROBOT_ID}/park", {})
        assert status == 202, answer
        job = _job_ended(server, answer["job"]["id"])
        assert job["state"] == "done", job
        wait_gone(pid, 10.0)
        after = robot(server, ROBOT_ID)
        assert after["state"] != "holding" and "hold_needs_the_process" not in after
        assert RobotStore().get(ROBOT_ID).state == "rest"
        assert read_trace(scene.trace)[-1] == "lowered"
        assert server.holds.held(ROBOT_ID) is None


def test_a_stop_during_the_lower_leaves_it_holding(scene: Scene) -> None:
    pid = scene.hold(lower_s=8.0)
    for server in _serving():
        status, answer = call(server, "POST", f"/v0/robots/{ROBOT_ID}/park", {})
        assert status == 202, answer
        _until(lambda: "lowering" in read_trace(scene.trace))
        stopped = ok(server, "POST", "/v0/stop", {"robot_id": ROBOT_ID, "source": "menu"})
        assert stopped["parks_cancelled"] == [answer["job"]["id"]]
        job = _job_ended(server, answer["job"]["id"])
        assert job["state"] == "cancelled", job
        _until(lambda: "lower_stopped" in read_trace(scene.trace))
        time.sleep(1.5)
        assert alive(pid)
        after = robot(server, ROBOT_ID)
        assert after["state"] == "holding" and after["hold_needs_the_process"] is True
        assert hold_record_path(pid).exists()


def test_release_needs_the_persons_word_then_the_arm_drops(scene: Scene) -> None:
    pid = scene.hold()
    for server in _serving():
        status, refused = error(server, "POST", f"/v0/robots/{ROBOT_ID}/release", {})
        assert (status, refused["code"]) == (400, "confirm_release")
        assert alive(pid)
        answer = ok(server, "POST", f"/v0/robots/{ROBOT_ID}/release", {"confirmed": True})
        assert answer["robot"]["state"] != "holding" and "hold_needs_the_process" not in answer["robot"]
        wait_gone(pid, 10.0)
        assert read_trace(scene.trace)[-1] == "released"
        assert RobotStore().get(ROBOT_ID).state == "rest"
        status, refused = error(server, "POST", f"/v0/robots/{ROBOT_ID}/release", {"confirmed": True})
        assert (status, refused["code"]) == (409, "no_release")


def test_a_driver_that_ends_gives_hold_lost_and_rest(scene: Scene, caplog: pytest.LogCaptureFixture) -> None:
    pid = scene.hold()
    for server in _serving():
        sub, _, _ = server.bus.subscribe(topics=("robots",))
        assert robot(server, ROBOT_ID)["hold_needs_the_process"] is True
        os.kill(pid, signal.SIGKILL)
        lost = None
        deadline = time.monotonic() + 10
        while lost is None:
            assert time.monotonic() < deadline, "no hold_lost event"
            event = sub.next(timeout=0.1)
            if event is not None and event.data.get("event") == "hold_lost":
                lost = event.data
        assert lost["robot"]["id"] == ROBOT_ID and "hold_needs_the_process" not in lost["robot"]
        assert RobotStore().get(ROBOT_ID).state == "rest"
        assert HOLD_WORDS["lost"].format(robot="Lefty") in caplog.text


def _events(sub: Any, name: str) -> list[dict[str, Any]]:
    found = []
    while (event := sub.next(timeout=0.05)) is not None:
        if event.data.get("event") == name:
            found.append(event.data)
    return found


def test_a_lower_from_the_terminal_is_no_lost_hold(scene: Scene, caplog: pytest.LogCaptureFixture) -> None:
    pid = scene.hold(lower_s=5.0)
    for server in _serving():
        sub, _, _ = server.bus.subscribe(topics=("robots",))
        assert robot(server, ROBOT_ID)["hold_needs_the_process"] is True
        lower = subprocess.Popen([sys.executable, "-m", "monorobot", "robot", "lower", SLUG],
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=REPO_ROOT,
                                 env=dict(os.environ))
        try:
            _until(lambda: "lowering" in read_trace(scene.trace))
            time.sleep(3.5)                    # more than three scans of serve while the driver lowers
            during = robot(server, ROBOT_ID)
            assert during["state"] == "holding" and during["hold_needs_the_process"] is True
            assert server.robots.held_by_process(ROBOT_ID)
            status, refused = error(server, "POST", f"/v0/robots/{ROBOT_ID}/release", {"confirmed": True})
            assert (status, refused["code"]) == (409, "release_failed")
            assert "stop the lower first" in refused["message"]
            out, _ = lower.communicate(timeout=30)
        finally:
            if lower.poll() is None:
                lower.kill()
        assert lower.returncode == 0, out
        wait_gone(pid, 10.0)
        _until(lambda: server.holds.held(ROBOT_ID) is None)
        assert read_trace(scene.trace)[-1] == "lowered"
        assert "released" not in read_trace(scene.trace)
        assert RobotStore().get(ROBOT_ID).state == "rest"
        assert "hold_needs_the_process" not in robot(server, ROBOT_ID)
        assert _events(sub, "hold_lost") == []
        assert HOLD_WORDS["lost"].format(robot="Lefty") not in caplog.text


def test_a_park_while_serve_releases_it_is_refused(scene: Scene) -> None:
    scene.hold()
    for server in _serving():
        held = server.holds.held(ROBOT_ID)
        assert held is not None
        held.ending = True
        try:
            status, refused = error(server, "POST", f"/v0/robots/{ROBOT_ID}/park", {})
        finally:
            held.ending = False
        assert (status, refused["code"]) == (409, "robot_in_use")
        assert alive(scene.pid)


def test_a_driver_that_dies_mid_lower_fails_the_park_saying_its_motors_are_off(scene: Scene) -> None:
    pid = scene.hold(lower_s=30.0)
    for server in _serving():
        status, answer = call(server, "POST", f"/v0/robots/{ROBOT_ID}/park", {})
        assert status == 202, answer
        _until(lambda: "lowering" in read_trace(scene.trace))
        began = time.monotonic()
        os.kill(pid, signal.SIGKILL)
        scene.proxy._supervisor.proc.wait(timeout=5)
        job = _job_ended(server, answer["job"]["id"], timeout=15.0)
        assert time.monotonic() - began < 10.0
        assert job["state"] == "failed", job
        words = json.dumps(job["error"])
        assert "its motors are off" in words and "holds where it is" not in words
        _until(lambda: server.holds.held(ROBOT_ID) is None)
        assert RobotStore().get(ROBOT_ID).state == "rest"


def test_serve_closing_leaves_the_driver_holding_and_the_next_serve_adopts_it(
    scene: Scene, caplog: pytest.LogCaptureFixture,
) -> None:
    pid = scene.hold()
    caplog.set_level(logging.INFO, logger="monorobot.serve")
    for server in _serving():
        sub, _, _ = server.bus.subscribe(topics=("system",))
        assert robot(server, ROBOT_ID)["hold_needs_the_process"] is True
    stopping = None
    with contextlib.suppress(StreamEnded):
        while (event := sub.next(timeout=0.1)) is not None:
            if event.data.get("event") == "stopping":
                stopping = event.data
    assert stopping == {"event": "stopping", "held_by_process": [ROBOT_ID]}
    assert HOLD_WORDS["serve_end"].format(robot="Lefty") in caplog.text
    time.sleep(1.0)
    assert alive(pid)
    for server in _serving():
        assert robot(server, ROBOT_ID)["hold_needs_the_process"] is True
        ok(server, "POST", f"/v0/robots/{ROBOT_ID}/release", {"confirmed": True})
        wait_gone(pid, 10.0)


HOLD_APP = """\
import os
import sys

# The fake driver lives in the tests: this app and the driver it starts import it from the checkout.
sys.path.insert(0, {repo!r})
os.environ["PYTHONPATH"] = {repo!r}

from monorobot.hal.registry import register_adapter
from monorobot.sdk.app import App
from tests.robots.fake_process_hold import ProcessHoldArm

register_adapter("fake_process_hold", ProcessHoldArm, cmd_port=5797, tel_port=5798, override=True)


class HoldDemo(App):
    def loop(self) -> None:
        if self.tick == 0:
            self.robot.move_joints([0.2] * 5)
        if self.tick >= 60 * self.rate_hz:
            self.finish()
"""
HOLD_APP_YAML = """\
rate_hz: 30
robot:
  type: fake_process_hold
  isolate: true
  kwargs: {{trace_path: {trace}, hand_over_s: {hand_over_s}}}
devices: []
"""


@pytest.fixture
def real_runs(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, child_home: Path,
    switch_env: Any,
) -> Path:
    """The param, when given, is how long the fake driver takes to hand over after a Stop."""
    hand_over_s = float(getattr(request, "param", 0.0))
    use_fake_uv(tmp_path, monkeypatch, switch_env)
    monkeypatch.delenv("MONOROBOT_SERVE_REPORT", raising=False)
    _the_fake_row(tmp_path, monkeypatch, child_home)
    trace = tmp_path / "run-trace.txt"
    project = tmp_path / "src" / "hold_demo"
    project.mkdir(parents=True)
    (project / "main.py").write_text(HOLD_APP.format(repo=str(REPO_ROOT)), encoding="utf-8")
    (project / "robot.yaml").write_text(HOLD_APP_YAML.format(trace=json.dumps(str(trace)),
                                                                hand_over_s=hand_over_s), encoding="utf-8")
    (project / "pyproject.toml").write_text(PYPROJECT.format(name="hold_demo"), encoding="utf-8")
    path, _ = install_mrbot(build_mrbot(project, author_handle="acme"), origin=STORE)
    envs.build_env("hold_demo", path)
    assert envs.env_status("hold_demo").state == "ready"
    yield trace
    _kill_the_holds()


@pytest.mark.timeout(180)
@pytest.mark.parametrize(("ending", "real_runs"), [
    ("closed", 0.0), ("killed", 0.0),
    # A slow computer: the app is gone well before its driver has handed over and written its hold record.
    ("killed", 1.5),
    # Slower than the app's heartbeat timeout under serve (1.5 s): the driver hears nothing from the app meanwhile.
    ("killed", 4.0), ("killed", 6.0),
], indirect=["real_runs"], ids=["closed", "killed", "killed_slow_hand_over", "killed_hand_over_4s",
                                "killed_hand_over_6s"])
def test_a_stopped_run_leaves_the_robot_held_by_its_driver(
    request: pytest.FixtureRequest, real_runs: Path, ending: str,
) -> None:
    slow = request.node.callspec.params["real_runs"] > 0
    for server in _serving():
        run = start(server, "hold_demo", ROBOT_ID)
        live = running(server, run["id"])
        assert live["state"] == "running", live
        _until(lambda: "move" in read_trace(real_runs), timeout=30.0)
        if ending == "closed":
            ok(server, "POST", "/v0/stop", {"robot_id": ROBOT_ID, "source": "menu"})
        else:
            os.kill(live["pid"], signal.SIGKILL)
        done = ended(server, run["id"])
        assert done["after"] == "holding", done
        _until(lambda: server.holds.held(ROBOT_ID) is not None)
        held = robot(server, ROBOT_ID)
        assert held["state"] == "holding" and held["hold_needs_the_process"] is True
        assert RobotStore().get(ROBOT_ID).state == "holding"
        driver = server.holds.held(ROBOT_ID).record
        assert driver.run_id == run["id"] and alive(driver.pid)
        assert driver.pid not in (live["pid"],) and not alive(live["pid"])
        wait_for_line(run["id"], HOLD_WORDS["run_end"], timeout=10.0)
        log_text = run_log(run["id"])
        assert "Holding its position, torque on." not in log_text
        waiting = runs_mod._HAND_OVER_WORDS["waiting"]
        if slow:
            assert log_text.index(waiting) < log_text.index(HOLD_WORDS["run_end"])
        elif ending == "closed":
            assert waiting not in log_text
        ok(server, "POST", f"/v0/robots/{ROBOT_ID}/release", {"confirmed": True})
        wait_gone(driver.pid, 10.0)


@pytest.mark.timeout(180)
@pytest.mark.parametrize(("first", "real_runs"), [("app", 6.0), ("driver", 6.0)], indirect=["real_runs"])
def test_a_driver_that_dies_before_it_holds_leaves_the_robot_unheld_in_words_and_state(
    real_runs: Path, first: str,
) -> None:
    for server in _serving():
        run = start(server, "hold_demo", ROBOT_ID)
        live = running(server, run["id"])
        assert live["state"] == "running", live
        _until(lambda: "move" in read_trace(real_runs), timeout=30.0)
        driver = report(run["id"])["robot"]["pid"]
        if first == "driver":
            os.kill(driver, signal.SIGKILL)
            wait_gone(driver, 10.0)
            with contextlib.suppress(ProcessLookupError):
                os.kill(live["pid"], signal.SIGKILL)
            done = ended(server, run["id"])
            assert done["after"] == "released", done
        else:
            os.kill(live["pid"], signal.SIGKILL)
            done = ended(server, run["id"])
            assert done["after"] == "holding", done
            assert "hold" not in read_trace(real_runs)      # still handing over: 6 s
            os.kill(driver, signal.SIGKILL)
        wait_for_line(run["id"], runs_mod._HAND_OVER_WORDS["exited"], timeout=15.0)
        assert until(server, run["id"], lambda r: r["after"] == "released", timeout=5.0)
        assert RobotStore().get(ROBOT_ID).state == "rest"
        assert robot(server, ROBOT_ID)["state"] != "holding"
        assert server.holds.held(ROBOT_ID) is None
        assert HOLD_WORDS["run_end"] not in run_log(run["id"])


# The same app with its driver on other ports: it can come up while the first app's driver is still alive.
SECOND_HOLD_APP = HOLD_APP.replace("cmd_port=5797, tel_port=5798", "cmd_port=5897, tel_port=5898")


def _install_hold_app(tmp_path: Path, name: str, text: str, trace: Path, hand_over_s: float) -> None:
    project = tmp_path / "src" / name
    project.mkdir(parents=True)
    (project / "main.py").write_text(text.format(repo=str(REPO_ROOT)), encoding="utf-8")
    (project / "robot.yaml").write_text(HOLD_APP_YAML.format(trace=json.dumps(str(trace)), hand_over_s=hand_over_s),
                                        encoding="utf-8")
    (project / "pyproject.toml").write_text(PYPROJECT.format(name=name), encoding="utf-8")
    path, _ = install_mrbot(build_mrbot(project, author_handle="acme"), origin=STORE)
    envs.build_env(name, path)
    assert envs.env_status(name).state == "ready"


def _on_disk(robot_id: str) -> str:
    """The robot's state in robots.json on disk, as a serve that died here would leave it."""

    robots = json.loads(RobotStore().path.read_text(encoding="utf-8"))["robots"]
    return next(entry["state"] for entry in robots if entry["id"] == robot_id)


@pytest.mark.timeout(180)
def test_a_driver_that_dies_while_a_later_run_is_on_the_arm_never_stores_the_arm_at_rest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, child_home: Path, switch_env: Any,
) -> None:
    assert "cmd_port=5897" in SECOND_HOLD_APP
    use_fake_uv(tmp_path, monkeypatch, switch_env)
    monkeypatch.delenv("MONOROBOT_SERVE_REPORT", raising=False)
    _the_fake_row(tmp_path, monkeypatch, child_home)
    first_trace, second_trace = tmp_path / "trace-1.txt", tmp_path / "trace-2.txt"
    _install_hold_app(tmp_path, "hold_demo", HOLD_APP, first_trace, hand_over_s=60.0)
    _install_hold_app(tmp_path, "hold_demo_two", SECOND_HOLD_APP, second_trace, hand_over_s=0.0)
    drivers: list[int] = []
    try:
        for server in _serving():
            first = start(server, "hold_demo", ROBOT_ID)
            live = running(server, first["id"])
            assert live["state"] == "running", live
            first_driver = report(first["id"])["robot"]["pid"]
            drivers.append(first_driver)
            _until(lambda: "move" in read_trace(first_trace), timeout=30.0)
            os.kill(live["pid"], signal.SIGKILL)                   # the app is killed; its driver begins to hand over
            assert ended(server, first["id"])["after"] == "holding"
            assert alive(first_driver) and "hold" not in read_trace(first_trace)
            assert server.holds.held(ROBOT_ID) is None
            assert RobotStore().get(ROBOT_ID).state == "holding"

            second = start(server, "hold_demo_two", ROBOT_ID)      # accepted: nothing refuses it yet
            assert running(server, second["id"])["state"] == "running"
            drivers.append(report(second["id"])["robot"]["pid"])
            _until(lambda: "move" in read_trace(second_trace), timeout=30.0)

            os.kill(first_driver, signal.SIGKILL)                  # the first run's driver ends with no record
            wait_for_line(first["id"], runs_mod._HAND_OVER_WORDS["exited"], timeout=15.0)
            assert until(server, first["id"], lambda r: r["after"] == "released", timeout=5.0)
            assert ok(server, "GET", f"/v0/runs/{second['id']}")["run"]["state"] == "running"
            assert RobotStore().get(ROBOT_ID).state == "holding"   # the second run's motors are on
            assert _on_disk(ROBOT_ID) == "holding"
            assert robot(server, ROBOT_ID)["state"] == "running"

            ok(server, "POST", "/v0/stop", {"robot_id": ROBOT_ID, "source": "menu"})
            assert ended(server, second["id"])["after"] == "holding"
            _until(lambda: server.holds.held(ROBOT_ID) is not None)
            assert RobotStore().get(ROBOT_ID).state == "holding"
            second_driver = server.holds.held(ROBOT_ID).record
            assert second_driver.run_id == second["id"] and second_driver.pid != first_driver
            ok(server, "POST", f"/v0/robots/{ROBOT_ID}/release", {"confirmed": True})
            wait_gone(second_driver.pid, 10.0)
            assert RobotStore().get(ROBOT_ID).state == "rest"
    finally:
        _kill_the_holds()
        for pid in drivers:                                        # one still handing over has no record to find it by
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)


SO101_PAYLOAD_KEYS = [
    "id", "type", "name", "via", "port", "host", "net_port", "usb", "calibration", "cameras", "role_source",
    "detection", "added_at", "last_seen_at", "connected", "runnable", "state", "state_since", "kept",
    "run_id", "job_id", "setup", "hold_unknown", "at_rest", "devices",
]


@pytest.mark.timeout(180)
def test_an_so101_run_stop_and_park_are_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, child_home: Path, switch_env: Any,
) -> None:
    use_fake_uv(tmp_path, monkeypatch, switch_env)
    use_home(tmp_path, monkeypatch, child_home)
    install_fixture(tmp_path, "idle")
    with serving() as server:
        sim_id = add_sim(server)[0]
        payload = robot(server, sim_id)
        assert list(payload) == SO101_PAYLOAD_KEYS
        run = start(server, "idle", sim_id)
        assert running(server, run["id"])["state"] == "running"
        ok(server, "POST", "/v0/stop", {"robot_id": sim_id, "source": "esc"})
        done = ended(server, run["id"])
        assert done["after"] == "holding"
        wait_for_line(run["id"], "Holding its position, torque on.", timeout=10.0)
        assert HOLD_WORDS["run_end"] not in run_log(run["id"])
        held = robot(server, sim_id)
        assert held["state"] == "holding" and list(held) == SO101_PAYLOAD_KEYS
        assert server.holds.held_ids() == [] and server.robots.held_by_process(sim_id) is False
        status, answer = call(server, "POST", f"/v0/robots/{sim_id}/park", {})
        assert status == 202, answer
        job = _job_ended(server, answer["job"]["id"])
        assert job["state"] == "done", job
        assert job["steps"] == ["connect", "lower", "release"]
        assert "Reaching the driver" not in json.dumps(job)
        assert list(robot(server, sim_id)) == SO101_PAYLOAD_KEYS
        assert read_hold_records() == []


def test_the_so101_park_helper_argv_is_as_before() -> None:
    arm = StoredRobot(id="usb-5B3D050214", type="hf_so101_follower", name="Lefty", via="usb",
                      port="/dev/cu.usbmodem5B3D0502141", added_at=START, rest_pose_deg=[0.0, -90.0, 90.0, 60.0, 0.0])
    argv = helper_argv(Path("/usr/bin/python3"), arm, [arm])
    assert argv == [
        "/usr/bin/python3", "-P", "-m", "monorobot", "robot", "park", "hf_so101_follower",
        "--port", "/dev/cu.usbmodem5B3D0502141", "--robot-id", arm.calibration_id, "--json",
        "--rest-pose=0.0,-90.0,90.0,60.0,0.0", "--kwarg=use_default_calibration=true",
    ]

"""``POST /v0/robots/{id}/park``, "Lower and release", and every Stop that stops it, with fake park helpers. No
hardware.
"""

from __future__ import annotations

import json
import logging
import os
import stat
import sys
import time
import types
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from monorobot.cli.robot import _parse_kwargs
from monorobot.detect.access import AccessFix
from monorobot.detect.store import RobotStore, StoredRobot
from monorobot.hal.adapters.hf_so101.follower import rest_target
from monorobot.hal.adapters.sim_so101 import _state
from monorobot.packaging import envs
from monorobot.serve import runs as runs_module
from monorobot.serve.calibrate import CalibrationService
from monorobot.serve.deps import ServeDeps
from monorobot.serve.park import STEPS, ParkService, app_python, helper_argv
from monorobot.serve.robots import RobotActivity
from monorobot.serve.run_plan import runs_dir
from monorobot.serve.server import EngineServer
from tests.integration.stop_helpers import (
    add_sim,
    alive,
    call,
    ended,
    error,
    gap_deg,
    install,
    joints_deg,
    ok,
    robot,
    running,
    serving,
    sim_state,
    start,
    timed,
    use_fake_uv,
    use_home,
)
from tests.unit.fake_uv import FakeUv
from tests.unit.usb_fakes import past_the_interlock

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups and pipes"),
]

START = 1_791_800_000_000
LATER = START + 60_000
DRIVER_READY = envs.AppEnv("ready", key="0123456789ab", built_at=START)
SIM_ID = "sim-follower-1"
NEAR = [10.0, -70.0, 70.0, -60.0, 5.0]     # about a second from rest at 30 deg/s
FAR = [10.0, -40.0, 20.0, 20.0, 5.0]       # about 4 seconds from rest (wrist_flex: 114 degrees)
SERIAL = "5B3D050214"
USB_ID = f"usb-{SERIAL}"
PORT = "/dev/cu.usbmodem5B3D0502141"
STOP_MS = 300                              # the shell's fallback fires when a Stop takes longer


def _rest(pose: list[float]) -> list[float]:
    return [float(v) for v in rest_target(np.array(pose), None)]


def _park(server: EngineServer, robot_id: str) -> dict[str, Any]:
    status, answer = _post(server, f"/v0/robots/{robot_id}/park")
    assert status == 202, answer
    return answer["job"]


def _post(server: EngineServer, path: str, body: Any = None) -> tuple[int, Any]:
    return call(server, "POST", path, {} if body is None else body)


def _job(server: EngineServer, job_id: str) -> dict[str, Any]:
    return ok(server, "GET", f"/v0/jobs/{job_id}")["job"]


def _until(server: EngineServer, job_id: str, check: Callable[[dict[str, Any]], bool], timeout: float = 20.0) -> dict:
    deadline = time.monotonic() + timeout
    while True:
        job = _job(server, job_id)
        if check(job):
            return job
        assert time.monotonic() < deadline, f"the job is {job['state']} at {job['step']}: {job}"
        time.sleep(0.02)


def _ended(server: EngineServer, job_id: str, timeout: float = 20.0) -> dict[str, Any]:
    return _until(server, job_id, lambda j: j["state"] in ("done", "failed", "cancelled"), timeout)


def _lowering(server: EngineServer, job_id: str, then: float = 0.8) -> dict[str, Any]:
    job = _until(server, job_id, lambda j: j["step"] == "lower" or j["state"] in ("done", "failed", "cancelled"))
    assert (job["state"], job["step"]) == ("running", "lower"), job
    time.sleep(then)
    return job


class Events:
    def __init__(self, server: EngineServer, topic: str) -> None:
        self.sub, _, _ = server.bus.subscribe(topics=(topic,))

    def take(self) -> list[dict[str, Any]]:
        out = []
        while (event := self.sub.next(timeout=0.05)) is not None:
            out.append(event.data)
        return out


def _hold_at(robot_id: str, pose: list[float], slug: str = "sim_so101_follower") -> None:
    _state.update_state(_state.state_path(robot_id), {
        "type": slug, "joints_deg": list(pose), "gripper": 1.0, "torque": "on", "held": True,
    })


def _save_sim(robot_id: str = SIM_ID, slug: str = "sim_so101_follower", pose: list[float] | None = None,
              **changes: Any) -> None:
    """Call it before serve starts: serve keeps robots.json in memory."""
    fields: dict[str, Any] = dict(
        id=robot_id, type=slug, name="SO-101 follower", via="sim", role_source="type", state="holding",
        added_at=START, last_seen_at=START, state_since=START,
    )
    fields.update(changes)
    RobotStore().put(StoredRobot(**fields))
    _hold_at(robot_id, NEAR if pose is None else pose, slug)


def _let_go(robot_id: str) -> None:
    _state.update_state(_state.state_path(robot_id), {"torque": "off", "held": False})


def _stored(robot_id: str) -> StoredRobot:
    stored = RobotStore().get(robot_id)
    assert stored is not None
    return stored


def _usb_robot(**changes: Any) -> StoredRobot:
    fields: dict[str, Any] = dict(
        id=USB_ID, type="hf_so101_follower", name="Lefty", via="usb",
        usb={"serial_number": SERIAL, "vid": "1a86", "pid": "55d3", "location": "20-1.2"},
        port=PORT, role_source="probe", added_at=START, last_seen_at=START, state="holding", state_since=START,
    )
    fields.update(changes)
    return StoredRobot(**fields)


class World:
    def __init__(self) -> None:
        self.clock = [START]
        self.python: Path | None = None
        self.families: list[str] = []
        self.driver_env: envs.AppEnv | None = DRIVER_READY

    def driver_python(self, family: str) -> Path | None:
        self.families.append(family)
        return self.python

    def deps(self) -> ServeDeps:
        return ServeDeps(clock_ms=lambda: self.clock[0], driver_python=self.driver_python,
                         driver_env=lambda family: self.driver_env,
                         camera_names=lambda fresh=False: [], camera_scan=lambda **_: [])


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, child_home: Path) -> World:
    monkeypatch.setenv("HF_LEROBOT_CALIBRATION", str(tmp_path / "calibration"))
    monkeypatch.setenv("HOME", str(child_home))      # what every process serve starts gets
    return World()


def _engine(world: World) -> Iterator[EngineServer]:
    server = EngineServer(deps=world.deps())
    server.start()
    try:
        yield server
    finally:
        server.stop()


class FakeRuns:
    def __init__(self) -> None:
        self.activity: dict[str, RobotActivity] = {}
        self.stopping = False

    def robot_activity(self, robot_id: str) -> RobotActivity | None:
        return self.activity.get(robot_id)

    def history(self, **_query: Any) -> list[dict[str, Any]]:
        return []


@pytest.mark.timeout(60)
def test_a_held_simulated_follower_is_lowered_slowly_then_released(world: World) -> None:
    _save_sim(kept=True)
    for server in _engine(world):
        assert "park" in ok(server, "GET", "/v0/health")["capabilities"]
        robots = Events(server, "robots")
        jobs = Events(server, "jobs")
        assert robot(server, SIM_ID)["state"] == "holding"
        began = time.monotonic()
        job = _park(server, SIM_ID)
        assert (job["kind"], job["target"], job["steps"]) == ("park", SIM_ID, STEPS)
        assert job["state"] in ("queued", "running")
        lowering = robot(server, SIM_ID)
        assert (lowering["state"], lowering["job_id"]) == ("lowering", job["id"])

        done = _ended(server, job["id"])
        took = time.monotonic() - began
        assert done["state"] == "done", done
        assert done["result"] == {"robot_id": SIM_ID}
        # 34 degrees on wrist_flex at 30 deg/s or slower: more than a second.
        assert took >= gap_deg(NEAR, _rest(NEAR)) / 30.0, took
        state = sim_state(SIM_ID)
        assert gap_deg(state["joints_deg"], _rest(NEAR)) < 0.5
        assert (state["torque"], state["held"]) == ("off", False)
        after = robot(server, SIM_ID)
        assert (after["state"], after["job_id"], after["kept"]) == ("ready", None, False)
        assert (_stored(SIM_ID).state, _stored(SIM_ID).kept) == ("rest", False)

        steps = [e["step"] for e in jobs.take() if e["id"] == job["id"] and e["state"] == "running"]
        assert [s for i, s in enumerate(steps) if s and (i == 0 or steps[i - 1] != s)] == STEPS
        changed = [(e["event"], e["robot"]["state"]) for e in robots.take() if e["robot"]["id"] == SIM_ID]
        assert changed[0] == ("changed", "lowering")
        assert changed[-1] == ("changed", "ready")
        log = ok(server, "GET", f"/v0/jobs/{job['id']}?log=1")["log"]
        assert "at rest, torque off" in log


@pytest.mark.timeout(60)
def test_a_ready_follower_with_its_motors_off_is_parked_too(world: World) -> None:
    _save_sim(state="rest")
    _let_go(SIM_ID)
    for server in _engine(world):
        assert robot(server, SIM_ID)["state"] == "ready"
        done = _ended(server, _park(server, SIM_ID)["id"])
        assert done["state"] == "done", done
        assert sim_state(SIM_ID)["torque"] == "off"
        assert robot(server, SIM_ID)["state"] == "ready"


@pytest.mark.timeout(60)
def test_refusals_in_order(world: World) -> None:
    _save_sim()
    _save_sim("sim-follower-2")
    _save_sim("sim-follower-3")
    _save_sim("sim-follower-4", state="rest", role_source="probe", detection={"role": "unsure"})
    _save_sim("sim-follower-5")
    _save_sim("sim-follower-6", state="rest")
    _let_go("sim-follower-6")
    _save_sim("sim-leader-1", "sim_so101_leader", state="rest")
    _let_go("sim-leader-1")
    _state.update_state(_state.state_path("sim-follower-2"), {"connected": False})
    _state.update_state(_state.state_path("sim-follower-5"), {"connected": False})
    store = RobotStore()
    store.put(_usb_robot())
    store.put(StoredRobot(id="usb-A9X1", type="lynxmotion_al5d", name="AL5D arm", via="usb", port="/dev/cu.x"))
    store.put(StoredRobot(id="net-pepper-local", type="softbank_pepper", name="Pepper", via="address",
                          host="pepper.local"))
    # A real arm's type saved by hand as `via: sim` is not simulated, so the interlock refuses it too.
    store.put(StoredRobot(id="odd-1", type="hf_so101_follower", name="Odd arm", via="sim"))
    for server in _engine(world):
        def refused(robot_id: str) -> tuple[int, str, Any, str]:
            status, err = error(server, "POST", f"/v0/robots/{robot_id}/park", {})
            return status, err["code"], err.get("info"), err["detail"]

        assert refused("sim-follower-9")[:2] == (404, "robot_unknown")
        # The interlock answers first for every robot that isn't simulated, whatever else is true of it.
        for robot_id in (USB_ID, "usb-A9X1", "net-pepper-local", "odd-1"):
            assert refused(robot_id) == (409, "robot_not_runnable", {"robot_id": robot_id}, "sim only"), robot_id
        assert refused("sim-follower-2")[:3] == (409, "robot_offline", {"robot_id": "sim-follower-2"})
        assert refused("sim-leader-1")[:2] == (409, "no_park")                 # a leader lets go after a Stop
        assert robot(server, "sim-follower-4")["state"] == "needs_setup"
        assert refused("sim-follower-4")[:2] == (409, "no_park")
        assert ok(server, "GET", "/v0/jobs")["jobs"] == []

        # In use answers before offline.
        status, calibrating = _post(server, "/v0/robots/sim-follower-6/calibrate")
        assert status == 202, calibrating
        assert refused("sim-follower-6")[:3] == (409, "robot_in_use", {"job_id": calibrating["job"]["id"],
                                                                        "run_id": None})
        ok(server, "POST", f"/v0/jobs/{calibrating['job']['id']}/cancel", {})
        parking = _park(server, SIM_ID)
        assert refused(SIM_ID)[:3] == (409, "robot_in_use", {"job_id": parking["id"], "run_id": None})
        ok(server, "POST", f"/v0/jobs/{parking['id']}/cancel", {})
        assert _ended(server, parking["id"])["state"] == "cancelled"

        runs = FakeRuns()
        server.runs = runs  # type: ignore[assignment]
        runs.activity["sim-follower-3"] = RobotActivity(state="running", run_id="r_0123456789ab")
        runs.activity["sim-follower-5"] = RobotActivity(state="running", run_id="r_0123456789ac")
        assert refused("sim-follower-3")[:3] == (409, "robot_in_use", {"job_id": None, "run_id": "r_0123456789ab"})
        assert refused("sim-follower-5")[:3] == (409, "robot_in_use", {"job_id": None, "run_id": "r_0123456789ac"})
        runs.activity.clear()
        runs.stopping = True
        assert refused("sim-follower-3")[:2] == (503, "shutting_down")
        kinds = {job["kind"] for job in ok(server, "GET", "/v0/jobs")["jobs"]}
        assert kinds == {"calibrate", "park"}
    assert world.families == []


@pytest.mark.timeout(60)
def test_cancelling_the_job_mid_fold_leaves_the_arm_holding_where_it_stopped(world: World) -> None:
    _save_sim(pose=FAR)
    for server in _engine(world):
        job = _park(server, SIM_ID)
        _lowering(server, job["id"])
        ok(server, "POST", f"/v0/jobs/{job['id']}/cancel", {})
        cancelled = _ended(server, job["id"])
        assert (cancelled["state"], cancelled["error"]) == ("cancelled", None)
        _held_mid_fold()
        assert robot(server, SIM_ID)["state"] == "holding"
        assert _stored(SIM_ID).state == "holding"


def _held_mid_fold(robot_id: str = SIM_ID, start: list[float] = FAR) -> list[float]:
    time.sleep(0.2)
    first = joints_deg(robot_id)
    time.sleep(1.2)
    state = sim_state(robot_id)
    assert (state["held"], state["torque"]) == (True, "on"), state
    assert gap_deg(state["joints_deg"], first) < 0.2, (first, state["joints_deg"])
    assert gap_deg(first, start) > 10, first
    assert gap_deg(first, _rest(start)) > 10, first
    return first


@pytest.mark.timeout(60)
@pytest.mark.parametrize("body", [{"source": "menu"}, {"robot_id": SIM_ID, "source": "esc"}])
def test_a_stop_during_lowering_cancels_the_park_and_the_arm_holds(body: dict[str, Any], world: World) -> None:
    _save_sim(pose=FAR)
    for server in _engine(world):
        job = _park(server, SIM_ID)
        _lowering(server, job["id"])
        took, answer = timed(server, "POST", "/v0/stop", body)
        print(f"\nPOST /v0/stop during a park answered in {took:.0f} ms")
        assert took < STOP_MS
        assert (answer["runs"], answer["robots"], answer["parks_cancelled"]) == ([], [SIM_ID], [job["id"]])
        _held_mid_fold()
        cancelled = _ended(server, job["id"])
        assert cancelled["state"] == "cancelled"
        after = robot(server, SIM_ID)
        assert (after["state"], after["job_id"]) == ("holding", None)
        assert _stored(SIM_ID).state == "holding"
        again = ok(server, "POST", "/v0/stop", body)
        assert (again["robots"], again["parks_cancelled"]) == ([], [])


@pytest.mark.timeout(60)
def test_a_stop_on_another_robot_leaves_the_park_alone(world: World) -> None:
    _save_sim()
    _save_sim("sim-follower-2")
    for server in _engine(world):
        job = _park(server, SIM_ID)
        answer = ok(server, "POST", "/v0/stop", {"robot_id": "sim-follower-2", "source": "esc"})
        assert (answer["robots"], answer["parks_cancelled"]) == ([], [])
        assert _ended(server, job["id"])["state"] == "done"
        assert robot(server, SIM_ID)["state"] == "ready"


@pytest.mark.timeout(60)
def test_shutdown_cancels_the_park_and_the_arm_holds(world: World) -> None:
    _save_sim(pose=FAR)
    for server in _engine(world):
        job = _park(server, SIM_ID)
        _lowering(server, job["id"])
        answer = ok(server, "POST", "/v0/shutdown", {})
        assert answer == {"stopping": True, "runs_stopped": []}
        assert _ended(server, job["id"])["state"] == "cancelled"
        _held_mid_fold()
        status, err = error(server, "POST", f"/v0/robots/{SIM_ID}/park", {})
        assert (status, err["code"]) == (503, "shutting_down")


@pytest.mark.timeout(60)
def test_stopping_serve_mid_fold_leaves_the_arm_holding(world: World) -> None:
    _save_sim(pose=FAR)
    for server in _engine(world):
        job = _park(server, SIM_ID)
        _lowering(server, job["id"])
    assert server.jobs.get(job["id"]).state == "cancelled"
    _held_mid_fold()
    assert _stored(SIM_ID).state == "holding"


@pytest.mark.timeout(60)
def test_a_simulated_unplug_during_lowering_fails_the_park_and_the_arm_holds(world: World) -> None:
    _save_sim(pose=FAR)
    for server in _engine(world):
        job = _park(server, SIM_ID)
        _lowering(server, job["id"])
        ok(server, "POST", f"/v0/robots/{SIM_ID}/simulate", {"event": "unplug"})
        failed = _ended(server, job["id"])
        assert failed["state"] == "failed", failed
        assert (failed["error"]["code"], failed["error"]["info"]) == ("robot_offline", {"robot_id": SIM_ID})
        state = sim_state(SIM_ID)
        assert (state["torque"], state["held"], state["connected"]) == ("on", True, False)
        assert _stored(SIM_ID).state == "holding"
        assert robot(server, SIM_ID)["state"] == "offline"


@pytest.fixture
def fake_uv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, switch_env: Any) -> FakeUv:
    return use_fake_uv(tmp_path, monkeypatch, switch_env)


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, child_home: Path, fake_uv: FakeUv) -> Path:
    return use_home(tmp_path, monkeypatch, child_home)


def _run_and_stop(server: EngineServer, robot_id: str) -> dict[str, Any]:
    """Waits for the arm's driver to end too, so nothing but serve writes its state file afterwards."""
    run = start(server, "idle", robot_id)
    live = running(server, run["id"])
    assert live["state"] == "running"
    ok(server, "POST", "/v0/stop", {"robot_id": robot_id, "source": "esc"})
    assert ended(server, run["id"])["after"] == "holding"
    assert all(_gone(pid) for pid in live["driver_pids"])
    assert robot(server, robot_id)["state"] == "holding"
    return run


@pytest.mark.timeout(180)
def test_the_next_run_configures_after_a_park_and_attaches_after_a_stopped_one(tmp_path: Path, home: Path) -> None:
    install(tmp_path, "idle")
    with serving() as server:
        follower = add_sim(server)[0]
        assert _run_and_stop(server, follower)["connect_mode"] == "configure"

        assert _ended(server, _park(server, follower)["id"])["state"] == "done"
        assert (robot(server, follower)["state"], _stored(follower).state) == ("ready", "rest")
        assert _run_and_stop(server, follower)["connect_mode"] == "configure"

        _hold_at(follower, FAR)
        job = _park(server, follower)
        _lowering(server, job["id"])
        ok(server, "POST", "/v0/stop", {"robot_id": follower, "source": "esc"})
        assert _ended(server, job["id"])["state"] == "cancelled"
        held = _held_mid_fold(follower)
        assert _run_and_stop(server, follower)["connect_mode"] == "attach"
        assert gap_deg(joints_deg(follower), held) < 0.5


@pytest.mark.timeout(180)
def test_a_run_and_a_park_or_calibrate_asked_together_never_both_take_the_arm(
    tmp_path: Path, home: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each hook makes the other request arrive after its own checks passed: the one asked second is refused."""
    install(tmp_path, "idle")
    with serving() as server:
        follower = add_sim(server)[0]
        active = ("queued", "running", "needs_confirmation")

        real_plan = runs_module.plan_run
        parked: list[Any] = []

        def plan_then_park(*args: Any, **kwargs: Any) -> Any:
            plan = real_plan(*args, **kwargs)
            parked.append(server.parks.start(follower))
            return plan

        monkeypatch.setattr(runs_module, "plan_run", plan_then_park)
        status, err = error(server, "POST", "/v0/runs", {"app": "idle", "robot_id": follower})
        assert (status, err["code"], err["info"]) == (409, "robot_in_use", {"job_id": parked[0].id, "run_id": None})
        assert ok(server, "GET", "/v0/runs?active=1")["runs"] == []
        assert _ended(server, parked[0].id)["state"] == "done"
        monkeypatch.setattr(runs_module, "plan_run", real_plan)

        for path, service, method in (("calibrate", CalibrationService, "_sim_work"),
                                      ("park", ParkService, "_sim_fold_through_disconnect")):
            real_work = getattr(service, method)
            started: list[dict[str, Any]] = []

            def run_then_work(self: Any, arm: Any, real_work: Any = real_work, started: list = started) -> Any:
                started.append(server.runs.start_run("idle", follower))
                return real_work(self, arm)

            monkeypatch.setattr(service, method, run_then_work)
            status, err = error(server, "POST", f"/v0/robots/{follower}/{path}", {})
            assert (status, err["code"], err["info"]) == (
                409, "robot_in_use", {"job_id": None, "run_id": started[0]["id"]}), path
            assert [job for job in ok(server, "GET", "/v0/jobs")["jobs"] if job["state"] in active] == [], path
            monkeypatch.setattr(service, method, real_work)
            ok(server, "POST", "/v0/stop", {"robot_id": follower, "source": "esc"})
            assert ended(server, started[0]["id"])["state"] == "stopped", path


@pytest.mark.timeout(60)
def test_app_python_is_the_ready_environment_of_an_installed_app(tmp_path: Path, home: Path) -> None:
    install(tmp_path, "idle")
    python = app_python("idle")
    assert python is not None and python == envs.env_status("idle").python
    assert app_python("nothing") is None
    assert app_python("../idle") is None


_HELPER = r'''#!{python}
"""A fake park helper: ``monorobot robot park --json``'s events, with nothing opened."""
import json, os, sys, time
from pathlib import Path

MODE = {mode!r}
RECORD = Path({record!r})
BLOCKED = "The way to its sleep pose passes too close to the table, so it holds where it is."
REFUSED = "Another program is connected to the arm. Close it, then try again."
LIMP = ("It lies with its motors off; its way down to its sleep pose passes too close to the table, so nothing was "
        "moved.")


def say(event):
    sys.stdout.write(json.dumps(event) + "\n")
    sys.stdout.flush()


def record(path, text):
    """Write whole, then rename: the test polls for the file and reads it at once."""
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


record(RECORD, json.dumps({{"argv": sys.argv[1:], "env": dict(os.environ), "pid": os.getpid(),
                           "pgid": os.getpgrp(), "cwd": os.getcwd()}}))
print("fake park helper: taking over", file=sys.stderr, flush=True)
if MODE == "busy":
    say({{"event": "error", "code": "port_busy", "message": "Another program is using the port."}})
    sys.exit(1)
if MODE == "silent":
    say({{"event": "error", "code": "connect_failed", "message": "could not take over: no motor answers"}})
    sys.exit(1)
if MODE == "crash":
    print("Traceback (most recent call last): it broke", file=sys.stderr, flush=True)
    sys.exit(2)
if MODE == "refused":
    # Its driver said why it could not take the arm over.
    say({{"event": "error", "code": "connect_failed", "message": REFUSED, "lower_words": REFUSED}})
    sys.exit(1)
if MODE == "connecting":
    # Its driver is still connecting when the end of its stdin stops it: the arm is never taken over.
    sys.stdin.read()
    record(Path(str(RECORD) + ".stopped"), repr(time.time()))
    say({{"event": "stopped"}})
    sys.exit(70)
if MODE == "stopped_early":
    # Stopped by something other than serve (a Ctrl+C sent to it) while its driver was connecting.
    say({{"event": "stopped"}})
    sys.exit(70)
say({{"event": "connected"}})
if MODE in ("lowered", "slow_lowered", "partly", "own_release", "own_fold", "reasoned", "forged", "limp",
            "limp_fold"):
    # A driver that lowers the arm itself says how long its lower may take.
    say({{"event": "lowering", "most_s": 3.0}})
else:
    say({{"event": "lowering"}})
if MODE == "own_release":
    say({{"event": "released"}})
    sys.exit(0)
if MODE == "lowered":
    say({{"event": "lowered"}})
    sys.exit(0)
if MODE == "slow_lowered":
    time.sleep(1.5)                   # past the job's usual wait, inside most_s
    say({{"event": "lowered"}})
    sys.exit(0)
if MODE == "partly":
    say({{"event": "error", "code": "partly_released", "message": "some of its motors stayed on"}})
    sys.exit(1)
if MODE == "reasoned":
    # Its driver said why it did not lower the arm.
    say({{"event": "error", "code": "holding", "message": BLOCKED, "lower_words": BLOCKED}})
    sys.exit(1)
if MODE == "limp":
    # Its driver found the arm with its motors off and refused the way down before turning them on.
    say({{"event": "error", "code": "holding", "message": LIMP, "lower_words": LIMP, "engaged": False}})
    sys.exit(1)
if MODE == "forged":
    # No helper of ours does this: an exception's text in the key, on a code that never carries it.
    say({{"event": "error", "code": "failed", "message": "RuntimeError: the toy broke",
         "lower_words": "RuntimeError: the toy broke"}})
    sys.exit(1)
if MODE == "normal":
    time.sleep(0.3)
    say({{"event": "released"}})
    sys.exit(0)
if MODE == "cant_fold":
    say({{"event": "error", "code": "holding", "message": "the arm could not fold to rest"}})
    sys.exit(1)
if MODE == "stopped_late":
    # Stopped by something other than serve once it had taken the arm over.
    say({{"event": "stopped"}})
    sys.exit(70)
if MODE == "limp_stopped_late":
    # The same, its driver having found every motor off and turned none on.
    say({{"event": "stopped", "engaged": False}})
    sys.exit(70)
sys.stdin.read()                      # "fold", "own_fold", "limp_fold" and "stubborn": the end of stdin stops it
record(Path(str(RECORD) + ".stopped"), repr(time.time()))
while MODE == "stubborn":
    time.sleep(1)                     # ignores the end of its stdin: serve must stop it
# "limp_fold": stopped before its driver turned any motor on, on an arm found with every motor off.
say({{"event": "stopped", "engaged": False}} if MODE == "limp_fold" else {{"event": "stopped"}})
sys.exit(70)
'''


class Helper:
    def __init__(self, folder: Path, mode: str) -> None:
        self.path = folder / f"fake-python-{mode}"
        self.record = folder / f"helper-{mode}.json"
        self.path.write_text(_HELPER.format(python=sys.executable, mode=mode, record=str(self.record)))
        self.path.chmod(self.path.stat().st_mode | stat.S_IXUSR)

    def seen(self) -> dict[str, Any]:
        deadline = time.monotonic() + 10
        while not self.record.exists():
            assert time.monotonic() < deadline, "the helper never started"
            time.sleep(0.02)
        return json.loads(self.record.read_text())

    def stopped_at(self) -> float:
        path = Path(str(self.record) + ".stopped")
        deadline = time.monotonic() + 5
        while not path.exists():
            assert time.monotonic() < deadline, "the helper's stdin never closed"
            time.sleep(0.01)
        return float(path.read_text())


def _gone(pid: int, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not alive(pid):
            return True
        time.sleep(0.05)
    return False


@pytest.fixture
def real_arm(world: World, monkeypatch: pytest.MonkeyPatch) -> Iterator[EngineServer]:
    past_the_interlock(monkeypatch)
    monkeypatch.setattr("monorobot.serve.server.switches",
                        types.SimpleNamespace(sim_only=lambda: False, usb_watch_enabled=lambda: False))
    RobotStore().put(_usb_robot())
    for server in _engine(world):
        server.robots.set_connected(USB_ID, True)
        server.robots.refresh(USB_ID)
        yield server


def test_a_real_arm_needs_a_python_that_can_drive_it(world: World, real_arm: EngineServer) -> None:
    assert robot(real_arm, USB_ID)["state"] == "holding"
    status, err = error(real_arm, "POST", f"/v0/robots/{USB_ID}/park", {})
    assert (status, err["code"], err["info"]) == (409, "driver_missing", {"family": "hf_so101"})
    assert world.families == ["hf_so101"]
    assert ok(real_arm, "GET", "/v0/jobs")["jobs"] == []


def test_a_resting_arm_that_waits_for_its_driver_gets_driver_missing_not_no_park(
    world: World, monkeypatch: pytest.MonkeyPatch,
) -> None:
    world.driver_env = None
    past_the_interlock(monkeypatch)
    monkeypatch.setattr("monorobot.serve.server.switches",
                        types.SimpleNamespace(sim_only=lambda: False, usb_watch_enabled=lambda: False))
    RobotStore().put(_usb_robot(state="rest"))
    for server in _engine(world):
        server.robots.set_connected(USB_ID, True)
        server.robots.refresh(USB_ID)
        found = robot(server, USB_ID)
        assert (found["state"], found["setup"]) == ("needs_setup", {"reason": "driver", "job_id": None})
        status, err = error(server, "POST", f"/v0/robots/{USB_ID}/park", {})
        assert (status, err["code"], err["info"]) == (409, "driver_missing", {"family": "hf_so101"})
        assert ok(server, "GET", "/v0/jobs")["jobs"] == []


def test_past_the_interlock_an_offline_or_busy_arm(world: World, real_arm: EngineServer) -> None:
    real_arm.robots.set_connected(USB_ID, False)
    status, err = error(real_arm, "POST", f"/v0/robots/{USB_ID}/park", {})
    assert (status, err["code"], err["info"]) == (409, "robot_offline", {"robot_id": USB_ID})
    real_arm.robots.set_connected(USB_ID, True)
    real_arm.robots.set_busy(USB_ID, True)               # another program holds its port: the helper finds out
    assert robot(real_arm, USB_ID)["state"] == "busy"
    status, err = error(real_arm, "POST", f"/v0/robots/{USB_ID}/park", {})
    assert (status, err["code"]) == (409, "driver_missing")
    assert world.families == ["hf_so101"]


@pytest.mark.timeout(60)
def test_a_real_arm_is_lowered_through_the_helper(
    world: World, real_arm: EngineServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GH_TOKEN", "ghp_" + "a" * 36)        # serve's own environment; never the helper's
    started_in = tmp_path / "a-checkout"
    (started_in / "lerobot").mkdir(parents=True)                  # a folder that would shadow the driver
    monkeypatch.chdir(started_in)
    real_arm.robots.store.update(USB_ID, rest_pose_deg=[0.5, -96.0, 95.0, -90.0, 1.0], kept=True)
    helper = Helper(tmp_path, "normal")
    world.python = helper.path
    job = _park(real_arm, USB_ID)
    assert robot(real_arm, USB_ID)["state"] == "lowering"
    done = _ended(real_arm, job["id"])
    assert done["state"] == "done", done
    assert done["result"] == {"robot_id": USB_ID}
    after = robot(real_arm, USB_ID)
    assert (after["state"], after["kept"]) == ("ready", False)
    assert _stored(USB_ID).state == "rest"

    seen = helper.seen()
    assert seen["argv"] == [
        "-P", "-m", "monorobot", "robot", "park", "hf_so101_follower",
        "--port", PORT, "--robot-id", USB_ID, "--json",
        "--rest-pose=0.5,-96.0,95.0,-90.0,1.0", "--kwarg=use_default_calibration=true",
    ]
    assert seen["pgid"] == seen["pid"]
    # In serve's home, never where serve was started; -P keeps that folder off sys.path too.
    assert Path(seen["cwd"]).resolve() == Path(os.environ["MONOROBOT_HOME"]).resolve()
    assert "GH_TOKEN" not in seen["env"]
    assert seen["env"]["MONOROBOT_SIM_ONLY"] == "1"
    assert seen["env"]["HOME"] == os.environ["HOME"]
    assert _gone(seen["pid"])
    log = ok(real_arm, "GET", f"/v0/jobs/{job['id']}?log=1")["log"]
    assert "fake park helper: taking over" in log


@pytest.mark.timeout(60)
def test_the_helper_runs_with_the_python_of_the_app_that_last_ran_on_the_arm(
    world: World, real_arm: EngineServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    helper = Helper(tmp_path, "normal")
    ready = {"teleop": helper.path}
    monkeypatch.setattr("monorobot.serve.park.app_python", lambda app: ready.get(app))
    index = runs_dir() / "index.jsonl"
    index.parent.mkdir(parents=True, exist_ok=True)
    index.write_text(json.dumps({"id": "r_0123456789ab", "app": "teleop", "robot_id": USB_ID, "peers": {}}) + "\n")
    assert _ended(real_arm, _park(real_arm, USB_ID)["id"])["state"] == "done"
    assert helper.seen()["argv"][:2] == ["-P", "-m"]
    assert world.families == []

    # Its environment gone: the first Python that can import the driver.
    ready.clear()
    world.python = helper.path
    assert _ended(real_arm, _park(real_arm, USB_ID)["id"])["state"] == "done"
    assert world.families == ["hf_so101"]


@pytest.mark.timeout(60)
@pytest.mark.parametrize(("mode", "code", "info", "stored"), [
    ("busy", "port_busy", {"robot_id": USB_ID}, "rest"),
    ("silent", "robot_offline", {"robot_id": USB_ID}, "rest"),
    ("crash", "internal", None, "rest"),
    ("cant_fold", "internal", None, "holding"),
])
def test_a_helper_that_fails_fails_the_job(
    mode: str, code: str, info: Any, stored: str, world: World, real_arm: EngineServer, tmp_path: Path,
) -> None:
    """A helper that never took the arm over leaves the stored state as it was; one that did leaves it holding."""
    real_arm.robots.store.update(USB_ID, state="rest")
    real_arm.robots.refresh(USB_ID)
    world.python = Helper(tmp_path, mode).path
    failed = _ended(real_arm, _park(real_arm, USB_ID)["id"])
    assert failed["state"] == "failed", failed
    assert (failed["error"]["code"], failed["error"].get("info")) == (code, info)
    assert _stored(USB_ID).state == stored
    assert robot(real_arm, USB_ID)["state"] == ("holding" if stored == "holding" else "ready")


@pytest.mark.timeout(60)
@pytest.mark.parametrize("mode", ["fold", "stubborn"])
def test_a_stop_closes_the_helpers_stdin_and_the_arm_holds(
    mode: str, world: World, real_arm: EngineServer, tmp_path: Path,
) -> None:
    real_arm.robots.store.update(USB_ID, state="rest")    # stored holding again once the helper takes the arm over
    helper = Helper(tmp_path, mode)
    world.python = helper.path
    job = _park(real_arm, USB_ID)
    _lowering(real_arm, job["id"], then=0.2)
    assert _stored(USB_ID).state == "holding"
    answer = ok(real_arm, "POST", "/v0/stop", {"robot_id": USB_ID, "source": "esc"})
    answered = time.time()
    assert (answer["robots"], answer["parks_cancelled"]) == ([USB_ID], [job["id"]])
    assert helper.stopped_at() - answered < 0.2               # its stdin closed before the answer, or just after
    cancelled = _ended(real_arm, job["id"])
    assert cancelled["state"] == "cancelled"
    assert _gone(helper.seen()["pid"])                                # a helper that ignores its stdin is stopped too
    assert robot(real_arm, USB_ID)["state"] == "holding"
    assert _stored(USB_ID).state == "holding"


def test_the_helpers_command_line_finds_the_calibration_as_a_run_does(world: World, tmp_path: Path) -> None:
    arm = _usb_robot()
    python = Path("/opt/env/bin/python")
    argv = helper_argv(python, arm, [arm])
    assert argv[:7] == [str(python), "-P", "-m", "monorobot", "robot", "park", "hf_so101_follower"]
    assert argv[-1] == "--kwarg=use_default_calibration=true"

    # The default-id file of the only follower this computer knows is copied under its id.
    legacy = tmp_path / "calibration" / "robots" / "so_follower" / "hf_so101_follower.json"
    legacy.parent.mkdir(parents=True)
    legacy.write_text("{}")
    argv = helper_argv(python, arm, [arm])
    assert argv[-1] == f'--kwarg=calibration_path="{legacy}"'
    assert _parse_kwargs([argv[-1].removeprefix("--kwarg=")]) == {"calibration_path": str(legacy)}
    assert _parse_kwargs(["use_default_calibration=true"]) == {"use_default_calibration": True}


TOY_USB = "usb-TOY1"
TOY_NET = "net-toy"


@pytest.fixture
def toy_arms(world: World, monkeypatch: pytest.MonkeyPatch) -> Iterator[EngineServer]:
    """Both holding: one on USB that lets go at rest, one added by its address that its controller holds."""
    from tests.robots import lower_toys

    lower_toys.install(monkeypatch)
    past_the_interlock(monkeypatch)
    monkeypatch.setattr("monorobot.serve.server.switches",
                        types.SimpleNamespace(sim_only=lambda: False, usb_watch_enabled=lambda: False))
    RobotStore().put(StoredRobot(id=TOY_USB, type=lower_toys.RELEASE, name="Bench arm", via="usb",
                                 port="/dev/cu.toyarm", role_source="type", added_at=START, last_seen_at=START,
                                 state="holding", state_since=START))
    RobotStore().put(StoredRobot(id=TOY_NET, type=lower_toys.HOLD, name="Desk arm", via="address",
                                 host="192.168.1.2", role_source="type", added_at=START, last_seen_at=START,
                                 state="holding", state_since=START, kept=True))
    for server in _engine(world):
        server.robots.set_connected(TOY_USB, True)
        server.robots.refresh(TOY_USB)
        server.robots.refresh(TOY_NET)
        yield server


@pytest.mark.timeout(60)
def test_a_toy_release_arm_is_lowered_and_stored_at_rest(world: World, toy_arms: EngineServer,
                                                         tmp_path: Path) -> None:
    from tests.robots.lower_toys import RELEASE

    helper = Helper(tmp_path, "own_release")
    world.python = helper.path
    done = _ended(toy_arms, _park(toy_arms, TOY_USB)["id"])
    assert done["state"] == "done", done
    assert done["result"] == {"robot_id": TOY_USB}
    assert done["message"] == "At rest, torque off. It may settle a little."
    assert _stored(TOY_USB).state == "rest"
    assert helper.seen()["argv"] == ["-P", "-m", "monorobot", "robot", "park", RELEASE, "--port", "/dev/cu.toyarm",
                                     "--robot-id", TOY_USB, "--json"]
    assert world.families == ["lower_toys"]


@pytest.mark.timeout(60)
def test_a_toy_hold_arm_is_stored_holding_at_rest(world: World, toy_arms: EngineServer, tmp_path: Path) -> None:
    from tests.robots.lower_toys import HOLD

    helper = Helper(tmp_path, "lowered")
    world.python = helper.path
    job = _park(toy_arms, TOY_NET)
    done = _ended(toy_arms, job["id"])
    assert done["state"] == "done", done
    assert done["result"] == {"robot_id": TOY_NET, "held_by": "controller"}
    assert done["message"] == "Lowered. Its controller holds it while it has power."
    stored = _stored(TOY_NET)
    assert (stored.state, stored.at_rest, stored.kept) == ("holding", True, False)
    after = robot(toy_arms, TOY_NET)
    assert (after["state"], after["at_rest"]) == ("holding", True)
    assert helper.seen()["argv"] == ["-P", "-m", "monorobot", "robot", "park", HOLD, "--robot-id", TOY_NET,
                                     "--json", '--kwarg=host="192.168.1.2"']


@pytest.mark.timeout(60)
def test_most_s_lengthens_the_wait_for_the_end(world: World, toy_arms: EngineServer, tmp_path: Path,
                                               monkeypatch: pytest.MonkeyPatch) -> None:
    """The helper says ``lowered`` 1.5 s after ``lowering``: past a 0.5 s usual wait, inside its 3 s ``most_s``."""
    monkeypatch.setattr("monorobot.serve.park.FOLD_TIMEOUT_S", 0.5)
    monkeypatch.setattr("monorobot.serve.park.MOST_S_MARGIN_S", 0.0)
    world.python = Helper(tmp_path, "slow_lowered").path
    done = _ended(toy_arms, _park(toy_arms, TOY_NET)["id"])
    assert done["state"] == "done", done
    assert _stored(TOY_NET).at_rest is True


@pytest.mark.timeout(60)
def test_the_same_slow_end_fails_without_most_s(world: World, toy_arms: EngineServer, tmp_path: Path,
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("monorobot.serve.park.FOLD_TIMEOUT_S", 0.5)
    monkeypatch.setattr("monorobot.serve.park.most_s_wait", lambda event: 0.5)
    world.python = Helper(tmp_path, "slow_lowered").path
    failed = _ended(toy_arms, _park(toy_arms, TOY_NET)["id"])
    assert failed["state"] == "failed", failed
    assert _stored(TOY_NET).state == "holding" and _stored(TOY_NET).at_rest is False


@pytest.mark.timeout(60)
def test_a_partly_released_arm_is_stored_hold_unknown(world: World, toy_arms: EngineServer, tmp_path: Path) -> None:
    world.python = Helper(tmp_path, "partly").path
    job = _park(toy_arms, TOY_USB)
    failed = _ended(toy_arms, job["id"])
    assert failed["state"] == "failed", failed
    assert (failed["error"]["code"], failed["error"]["info"]) == ("partly_released", {"robot_id": TOY_USB})
    assert failed["error"]["message"] == ("Some of Bench arm's servos may still hold. Support the arm, then switch "
                                          "its power off.")
    stored = _stored(TOY_USB)
    assert stored.state == "hold_unknown"
    assert stored.hold_unknown == {"reason": "partly_released", "run_id": None, "job_id": job["id"]}
    assert robot(toy_arms, TOY_USB)["hold_unknown"]["reason"] == "partly_released"


@pytest.mark.timeout(60)
def test_a_stop_mid_lower_leaves_it_holding_and_not_at_rest(world: World, toy_arms: EngineServer,
                                                            tmp_path: Path) -> None:
    toy_arms.robots.store.update(TOY_NET, at_rest=True)          # lowered once before: now lowered again
    assert robot(toy_arms, TOY_NET)["at_rest"] is True
    helper = Helper(tmp_path, "own_fold")
    world.python = helper.path
    job = _park(toy_arms, TOY_NET)
    _lowering(toy_arms, job["id"], then=0.2)
    assert _stored(TOY_NET).at_rest is False                     # taken over to move: no longer at rest
    ok(toy_arms, "POST", "/v0/stop", {"robot_id": TOY_NET, "source": "esc"})
    helper.stopped_at()
    assert _ended(toy_arms, job["id"])["state"] == "cancelled"
    stored = _stored(TOY_NET)
    assert (stored.state, stored.at_rest) == ("holding", False)
    assert robot(toy_arms, TOY_NET)["state"] == "holding"


@pytest.mark.timeout(60)
def test_a_stop_while_the_helper_still_connects_cancels_the_job_and_stores_nothing(
    world: World, toy_arms: EngineServer, tmp_path: Path,
) -> None:
    toy_arms.robots.store.update(TOY_NET, at_rest=True)          # folded by a Lower before, and kept holding
    before = _stored(TOY_NET).to_dict()
    assert (before["state"], before["at_rest"], before["kept"]) == ("holding", True, True)
    helper = Helper(tmp_path, "connecting")
    world.python = helper.path
    job = _park(toy_arms, TOY_NET)
    helper.seen()
    waiting = _until(toy_arms, job["id"], lambda j: j["state"] == "running" and j["step"] == "connect")
    assert waiting["error"] is None
    answer = ok(toy_arms, "POST", "/v0/stop", {"robot_id": TOY_NET, "source": "esc"})
    assert (answer["robots"], answer["parks_cancelled"]) == ([TOY_NET], [job["id"]])
    helper.stopped_at()
    cancelled = _ended(toy_arms, job["id"])
    assert (cancelled["state"], cancelled["error"], cancelled["step"]) == ("cancelled", None, "connect")
    assert _gone(helper.seen()["pid"])
    assert _stored(TOY_NET).to_dict() == before
    shown = robot(toy_arms, TOY_NET)
    assert (shown["state"], shown["at_rest"], shown["kept"]) == ("holding", True, True)


@pytest.mark.timeout(60)
@pytest.mark.parametrize(("mode", "words", "taken_over"), [
    ("stopped_early", "the park helper was stopped before it took the arm over, so the arm was not lowered", False),
    ("stopped_late", "the park helper was stopped: the arm holds where it is", True),
])
def test_a_helper_stopped_by_something_else_fails_the_job_and_says_whether_it_had_the_arm(
    mode: str, words: str, taken_over: bool, world: World, toy_arms: EngineServer, tmp_path: Path,
) -> None:
    """Serve did not stop it, so the job fails rather than being cancelled."""
    toy_arms.robots.store.update(TOY_NET, at_rest=True)
    before = _stored(TOY_NET).to_dict()
    world.python = Helper(tmp_path, mode).path
    failed = _ended(toy_arms, _park(toy_arms, TOY_NET)["id"])
    assert failed["state"] == "failed", failed
    assert (failed["error"]["code"], failed["error"]["detail"]) == ("internal", f"ParkFailed: {words}")
    assert "lower_words" not in (failed["error"].get("info") or {})
    after = _stored(TOY_NET).to_dict()
    if taken_over:
        assert after == {**before, "at_rest": False, "kept": False}
    else:
        assert after == before


def test_a_later_run_on_an_arm_held_at_rest_clears_at_rest(world: World, toy_arms: EngineServer) -> None:
    from monorobot.serve.runs import RunManager

    toy_arms.robots.store.update(TOY_NET, at_rest=True)
    runs = types.SimpleNamespace(_robots=toy_arms.robots, _clock_ms=lambda: START + 1)
    RunManager._store_one(runs, TOY_NET, "holding")              # a run starts on it: stored holding
    RunManager._store_one(runs, TOY_NET, "holding")              # and ends holding where the app left it
    assert _stored(TOY_NET).at_rest is False


def test_a_run_that_clears_at_rest_changes_nothing_else_of_the_stored_arm(world: World,
                                                                          toy_arms: EngineServer) -> None:
    """It still holds, and has since the same moment, so ``state_since`` stays: only the mark goes."""
    toy_arms.robots.store.update(TOY_NET, at_rest=True)
    before = _stored(TOY_NET)
    world.clock[0] = START + 60_000
    toy_arms.runs._store_one(TOY_NET, "holding")
    after = _stored(TOY_NET)
    assert (after.state, after.at_rest, after.state_since) == ("holding", False, START)
    assert {**after.to_dict(), "at_rest": True} == before.to_dict()


def test_the_start_of_a_run_on_two_arms_clears_at_rest_only_on_the_arm_that_had_it(world: World,
                                                                                   toy_arms: EngineServer) -> None:
    toy_arms.robots.store.update(TOY_NET, at_rest=True)
    other = _stored(TOY_USB).to_dict()
    arms = [types.SimpleNamespace(robot_id=TOY_USB, role="main", stop_effect="holds"),
            types.SimpleNamespace(robot_id=TOY_NET, role="second", stop_effect="holds")]
    run = types.SimpleNamespace(plan=types.SimpleNamespace(robots=arms), stored_before={})
    world.clock[0] = START + 60_000
    toy_arms.runs._store_before_spawn(run)                       # what a run does just before it starts its app
    folded = _stored(TOY_NET)
    assert (folded.state, folded.at_rest, folded.state_since) == ("holding", False, START)
    assert _stored(TOY_USB).to_dict() == other
    assert sorted(run.stored_before) == [TOY_NET, TOY_USB]


def _held_at_rest(server: EngineServer, robot_id: str) -> StoredRobot:
    """Set by hand: no simulated arm is held by its controller, and a run reads only the stored mark."""
    server.robots.store.update(robot_id, at_rest=True)
    server.robots.refresh(robot_id)
    assert robot(server, robot_id)["at_rest"] is True
    return _stored(robot_id)


class _Spawns:
    """Serve's own spawn, recording each stored robot's state and ``at_rest`` as an app's process is made."""

    def __init__(self) -> None:
        from monorobot.serve.deps import _spawn

        self._spawn = _spawn
        self.seen: list[dict[str, tuple[str, bool]]] = []
        self.fail = False

    def __call__(self, argv: list[str], **kwargs: Any) -> Any:
        self.seen.append({stored.id: (stored.state, stored.at_rest) for stored in RobotStore().list()})
        if self.fail:
            raise OSError(2, "No such file or directory", argv[0])
        return self._spawn(argv, **kwargs)


@pytest.mark.timeout(180)
def test_a_run_clears_at_rest_from_the_moment_its_app_starts(tmp_path: Path, home: Path) -> None:
    install(tmp_path, "idle")
    spawns = _Spawns()
    with serving(ServeDeps(spawn=spawns)) as server:
        follower = add_sim(server)[0]
        _run_and_stop(server, follower)
        before = _held_at_rest(server, follower)
        shown = robot(server, follower)
        run = start(server, "idle", follower)
        assert running(server, run["id"])["state"] == "running"
        # Cleared already as the app's process is made: serve may die at any moment.
        assert spawns.seen[-1][follower] == ("holding", False)
        during = _stored(follower)
        assert (during.state, during.at_rest) == ("holding", False)
        ok(server, "POST", "/v0/stop", {"robot_id": follower, "source": "esc"})
        assert ended(server, run["id"])["after"] == "holding"
        after = _stored(follower)
        assert (after.state, after.at_rest, after.state_since) == ("holding", False, before.state_since)
        held = robot(server, follower)
        assert (held["state"], held["at_rest"]) == ("holding", False)
        # What a window reads is the time the robot last began to read holding, which the run moved.
        assert held["state_since"] > shown["state_since"]


@pytest.mark.timeout(180)
def test_a_run_that_fails_before_its_driver_connects_leaves_at_rest_cleared(tmp_path: Path, home: Path) -> None:
    """Nothing puts the mark back: only a Lower says an arm is folded."""
    install(tmp_path, "idle")
    install(tmp_path, "bad_kwargs")
    with serving() as server:
        follower = add_sim(server)[0]
        _run_and_stop(server, follower)
        before = _held_at_rest(server, follower)
        pose = joints_deg(follower)
        failed = ended(server, start(server, "bad_kwargs", follower)["id"])
        assert (failed["state"], failed["cause"]["code"]) == ("failed", "robot_failed")
        assert (failed["running_at"], failed["driver_pids"], failed["after"]) == (None, [], "holding")
        after = _stored(follower)
        assert (after.state, after.at_rest, after.state_since) == ("holding", False, before.state_since)
        state = sim_state(follower)
        assert (state["held"], state["torque"]) == (True, "on")
        assert gap_deg(joints_deg(follower), pose) < 0.01


@pytest.mark.timeout(180)
def test_a_run_that_is_refused_or_whose_app_never_starts_leaves_at_rest(
    tmp_path: Path, home: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    install(tmp_path, "idle")
    spawns = _Spawns()
    with serving(ServeDeps(spawn=spawns)) as server:
        follower = add_sim(server)[0]
        _run_and_stop(server, follower)
        before = _held_at_rest(server, follower).to_dict()
        runs = [r["id"] for r in ok(server, "GET", "/v0/runs")["runs"]]

        for body in ({"app": "nothing", "robot_id": follower},
                     {"app": "idle", "robot_id": follower, "also": {"leader": "sim-leader-9"}}):
            status, _err = error(server, "POST", "/v0/runs", body)
            assert 400 <= status < 500, body
            assert _stored(follower).to_dict() == before, body
        assert [r["id"] for r in ok(server, "GET", "/v0/runs")["runs"]] == runs

        # Accepted, and its app's process can't be made: the mark, cleared just before, is put back.
        spawns.fail = True
        failed = ended(server, start(server, "idle", follower)["id"])
        spawns.fail = False
        assert (failed["state"], failed["cause"]["code"], failed["pid"]) == ("failed", "env_failed", None)
        assert spawns.seen[-1][follower] == ("holding", False)             # cleared before the process was asked for
        assert _stored(follower).to_dict() == before
        assert robot(server, follower)["at_rest"] is True

        # Accepted, then stopped while its checks still ran: its app is never started, so nothing reached the arm.
        real_plan = runs_module.plan_run

        def plan_then_stop(*args: Any, **kwargs: Any) -> Any:
            plan = real_plan(*args, **kwargs)
            server.runs.stop_robots(follower, "esc")
            return plan

        monkeypatch.setattr(runs_module, "plan_run", plan_then_stop)
        done = ended(server, start(server, "idle", follower)["id"])
        assert (done["state"], done["pid"], done["after"]) == ("stopped", None, "holding")
        assert _stored(follower).to_dict() == before
        assert robot(server, follower)["at_rest"] is True


@pytest.mark.timeout(180)
def test_a_run_on_two_robots_clears_at_rest_only_on_the_one_that_had_it(tmp_path: Path, home: Path) -> None:
    install(tmp_path, "idle")
    install(tmp_path, "follows")
    spawns = _Spawns()
    with serving(ServeDeps(spawn=spawns)) as server:
        follower = add_sim(server)[0]
        leader = add_sim(server, "leader")[0]
        _run_and_stop(server, follower)
        before = _held_at_rest(server, follower)
        other = _stored(leader).to_dict()
        run = start(server, "follows", follower, also={"leader": leader})
        assert running(server, run["id"])["state"] == "running"
        assert spawns.seen[-1][follower] == ("holding", False)
        assert spawns.seen[-1][leader] == (other["state"], other.get("at_rest", False))
        assert (_stored(follower).at_rest, _stored(leader).to_dict()) == (False, other)
        ok(server, "POST", "/v0/stop", {"source": "esc"})
        assert ended(server, run["id"])["state"] == "stopped"
        after = _stored(follower)
        assert (after.state, after.at_rest, after.state_since) == ("holding", False, before.state_since)
        assert _stored(leader).to_dict() == other


BLOCKED = "The way to its sleep pose passes too close to the table, so it holds where it is."
REFUSED = "Another program is connected to the arm. Close it, then try again."


@pytest.mark.timeout(60)
def test_a_drivers_reason_for_not_lowering_is_in_the_jobs_error_on_its_own(
    world: World, toy_arms: EngineServer, tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    world.python = Helper(tmp_path, "reasoned").path
    with caplog.at_level(logging.ERROR):
        failed = _ended(toy_arms, _park(toy_arms, TOY_USB)["id"])
    assert failed["state"] == "failed", failed
    assert failed["error"] == {
        "code": "internal", "message": "Something went wrong in the engine.", "detail": f"ParkFailed: {BLOCKED}",
        "info": {"robot_id": TOY_USB, "lower_words": BLOCKED},
    }
    assert f"ParkFailed: {BLOCKED}" in caplog.text
    assert _stored(TOY_USB).state == "holding"
    assert robot(toy_arms, TOY_USB)["state"] == "holding"
    assert "engaged" not in failed["error"]["info"], "an arm whose motors held it gets no such key"


@pytest.mark.timeout(60)
def test_a_driver_that_says_why_it_could_not_connect_fails_the_job_offline_with_its_reason(
    world: World, toy_arms: EngineServer, tmp_path: Path,
) -> None:
    toy_arms.robots.store.update(TOY_NET, at_rest=True)          # folded by a Lower before
    world.python = Helper(tmp_path, "refused").path
    failed = _ended(toy_arms, _park(toy_arms, TOY_NET)["id"])
    assert failed["state"] == "failed", failed
    assert failed["error"] == {
        "code": "robot_offline", "message": "Desk arm is offline. Plug it in and switch on its power.",
        "detail": REFUSED, "info": {"robot_id": TOY_NET, "lower_words": REFUSED},
    }
    stored = _stored(TOY_NET)
    assert (stored.state, stored.at_rest) == ("holding", True)


LIMP = ("It lies with its motors off; its way down to its sleep pose passes too close to the table, so nothing was "
        "moved.")


LIES = {"state": "rest", "state_since": LATER, "kept": False, "hold_unknown": None, "at_rest": False}
UNKNOWN = {"reason": "motors_unreachable", "run_id": None, "job_id": "job-1"}


@pytest.mark.timeout(60)
@pytest.mark.parametrize(("robot_id", "found", "stored_after"), [
    (TOY_USB, {"state": "rest", "state_since": START - 5000, "kept": False, "hold_unknown": None, "at_rest": False},
     None),
    (TOY_NET, {"state": "holding", "state_since": START, "kept": True, "hold_unknown": None, "at_rest": False}, LIES),
    (TOY_NET, {"state": "holding", "state_since": START, "kept": False, "hold_unknown": None, "at_rest": True}, LIES),
    (TOY_USB, {"state": "hold_unknown", "state_since": START, "kept": False, "hold_unknown": UNKNOWN,
               "at_rest": False}, LIES),
], ids=["stored at rest", "stored holding, kept", "stored holding at rest", "stored hold_unknown"])
def test_a_lower_that_never_had_the_arms_motors_on_stores_the_arm_as_it_lies(
    world: World, toy_arms: EngineServer, tmp_path: Path, robot_id: str, found: dict[str, Any],
    stored_after: dict[str, Any] | None,
) -> None:
    """``engaged: false`` means the driver read every motor off and turned none on. An arm stored as a hold is then
    stored ``rest``; any other arm gets back what it had."""
    toy_arms.robots.store.update(robot_id, **found)
    toy_arms.robots.refresh(robot_id)
    world.clock[0] = LATER
    world.python = Helper(tmp_path, "limp").path
    failed = _ended(toy_arms, _park(toy_arms, robot_id)["id"])
    assert failed["state"] == "failed", failed
    assert failed["error"] == {
        "code": "internal", "message": "Something went wrong in the engine.", "detail": f"ParkFailed: {LIMP}",
        "info": {"robot_id": robot_id, "lower_words": LIMP, "engaged": False},
    }
    stored = _stored(robot_id)
    assert {key: getattr(stored, key) for key in found} == (stored_after or found)
    assert robot(toy_arms, robot_id)["state"] == "ready"


STOPPED_LIMP = "the park helper was stopped before the arm's motors came on: it lies as it was, motors off"


@pytest.mark.timeout(60)
def test_a_stop_before_a_limp_arms_motors_came_on_stores_it_as_it_lies(
    world: World, toy_arms: EngineServer, tmp_path: Path,
) -> None:
    helper = Helper(tmp_path, "limp_fold")
    world.python = helper.path
    world.clock[0] = LATER
    job = _park(toy_arms, TOY_NET)
    _lowering(toy_arms, job["id"], then=0.2)
    assert _stored(TOY_NET).state == "holding"                   # taken over: holding until it says otherwise
    ok(toy_arms, "POST", "/v0/stop", {"robot_id": TOY_NET, "source": "esc"})
    helper.stopped_at()
    assert _ended(toy_arms, job["id"])["state"] == "cancelled"
    stored = _stored(TOY_NET)
    assert {key: getattr(stored, key) for key in LIES} == LIES
    assert robot(toy_arms, TOY_NET)["state"] == "ready"


@pytest.mark.timeout(60)
def test_a_limp_arms_helper_stopped_by_something_else_fails_the_job_and_stores_it_as_it_lies(
    world: World, toy_arms: EngineServer, tmp_path: Path,
) -> None:
    world.python = Helper(tmp_path, "limp_stopped_late").path
    world.clock[0] = LATER
    failed = _ended(toy_arms, _park(toy_arms, TOY_NET)["id"])
    assert failed["state"] == "failed", failed
    assert failed["error"] == {
        "code": "internal", "message": "Something went wrong in the engine.", "detail": f"ParkFailed: {STOPPED_LIMP}",
        "info": {"robot_id": TOY_NET, "engaged": False},
    }
    stored = _stored(TOY_NET)
    assert {key: getattr(stored, key) for key in LIES} == LIES


@pytest.mark.timeout(60)
@pytest.mark.parametrize("mode", ["busy", "silent", "crash", "cant_fold", "partly", "forged", "slow_lowered"])
def test_no_other_failure_of_the_helper_puts_anything_in_lower_words(
    mode: str, world: World, toy_arms: EngineServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    if mode == "slow_lowered":
        monkeypatch.setattr("monorobot.serve.park.FOLD_TIMEOUT_S", 0.5)
        monkeypatch.setattr("monorobot.serve.park.most_s_wait", lambda event: 0.5)
    world.python = Helper(tmp_path, mode).path
    failed = _ended(toy_arms, _park(toy_arms, TOY_USB)["id"])
    assert failed["state"] == "failed", failed
    assert "lower_words" not in (failed["error"].get("info") or {}), failed["error"]


SET_LEFT_SERIAL, SET_RIGHT_SERIAL = "5B3D050214", "5A7A017927"
SET_ID = f"usb-set-{SET_LEFT_SERIAL}"
LEFT_PORT, RIGHT_PORT = "/dev/cu.usbmodem5B3D0502141", "/dev/cu.usbmodem5A7A0179271"
LEFT_ID, RIGHT_ID = f"usb-{SET_LEFT_SERIAL}", "my-right-arm"

_SET_HELPER = r'''#!{python}
"""A fake park helper for one arm of a set: the mode is chosen by the arm's port. Nothing is opened."""
import json, os, sys, time

MODES = {modes!r}
LOG = {log!r}
GATE = {gate!r}
BLOCKED = "The way to its sleep pose passes too close to the table, so it holds where it is."
REFUSED = "Another program is connected to the arm. Close it, then try again."

argv = sys.argv[1:]
port = argv[argv.index("--port") + 1]
mode = MODES[port]


def note(what):
    with open(LOG, "a") as out:
        out.write(json.dumps({{"port": port, "what": what, "at": time.monotonic(), "argv": argv}}) + "\n")


def say(event):
    sys.stdout.write(json.dumps(event) + "\n")
    sys.stdout.flush()


def end(code):
    note("end")
    sys.exit(code)


note("start")
if mode == "silent":
    say({{"event": "error", "code": "motors_unreachable", "message": "no motor answers on " + port}})
    end(1)
if mode == "busy":
    say({{"event": "error", "code": "port_busy", "message": port + " is in use by another program."}})
    end(1)
if mode == "denied":
    say({{"event": "error", "code": "port_denied", "message": port + " can't be opened: permission denied."}})
    end(1)
if mode == "refused":
    say({{"event": "error", "code": "connect_failed", "message": REFUSED, "lower_words": REFUSED}})
    end(1)
say({{"event": "connected"}})
say({{"event": "lowering"}})
if mode == "reasoned":
    say({{"event": "error", "code": "holding", "message": BLOCKED, "lower_words": BLOCKED}})
    end(1)
if mode == "normal":
    time.sleep(0.3)
    say({{"event": "released"}})
    end(0)
if mode == "gated":
    note("folding")                   # until the test opens the gate
    while not os.path.exists(GATE):
        time.sleep(0.02)
    say({{"event": "released"}})
    end(0)
if mode == "cant_fold":
    say({{"event": "error", "code": "holding", "message": "the arm could not fold to rest"}})
    end(1)
if mode == "crash":
    print("Traceback (most recent call last): it broke mid-fold", file=sys.stderr, flush=True)
    end(2)
if mode == "bad_exit":
    say({{"event": "released"}})
    end(1)
sys.stdin.read()                      # "fold": a long fold the end of stdin stops
note("stopped")
say({{"event": "stopped"}})
end(70)
'''


class SetHelper:
    """One fake helper for both arms: ``modes`` maps each arm's port to what its helper does."""

    def __init__(self, folder: Path, modes: dict[str, str]) -> None:
        self.path = folder / "fake-python-set"
        self.log = folder / "set-helper.jsonl"
        self.gate = folder / "set-helper.gate"
        self.path.write_text(_SET_HELPER.format(python=sys.executable, modes=modes, log=str(self.log),
                                                gate=str(self.gate)))
        self.path.chmod(self.path.stat().st_mode | stat.S_IXUSR)

    def open_gate(self) -> None:
        self.gate.write_text("")

    def notes(self) -> list[dict[str, Any]]:
        if not self.log.exists():
            return []
        return [json.loads(line) for line in self.log.read_text().splitlines() if line.strip()]

    def started(self) -> list[str]:
        return [n["port"] for n in self.notes() if n["what"] == "start"]

    def argv(self, port: str) -> list[str]:
        return next(n["argv"] for n in self.notes() if n["what"] == "start" and n["port"] == port)

    def wait_for(self, port: str, what: str, timeout: float = 10.0) -> None:
        deadline = time.monotonic() + timeout
        while not any(n["port"] == port and n["what"] == what for n in self.notes()):
            assert time.monotonic() < deadline, f"the helper on {port} never said {what}"
            time.sleep(0.02)


def _follower_set(**changes: Any) -> StoredRobot:
    fields: dict[str, Any] = dict(
        id=SET_ID, type="hf_so101_bimanual", name="Pair", via="usb", role_source="type",
        devices=[
            {"setting": "left_port", "port": LEFT_PORT, "calibration_id": LEFT_ID,
             "usb": {"serial_number": SET_LEFT_SERIAL, "vid": "1a86", "pid": "55d3", "location": "20-1.2"}},
            {"setting": "right_port", "port": RIGHT_PORT, "calibration_id": RIGHT_ID,
             "usb": {"serial_number": SET_RIGHT_SERIAL, "vid": "1a86", "pid": "55d3", "location": "20-1.3"}},
        ],
        added_at=START, last_seen_at=START, state="holding", state_since=START,
    )
    fields.update(changes)
    return StoredRobot(**fields)


@pytest.fixture
def held_set(world: World, monkeypatch: pytest.MonkeyPatch) -> Iterator[EngineServer]:
    past_the_interlock(monkeypatch)
    monkeypatch.setattr("monorobot.serve.server.switches",
                        types.SimpleNamespace(sim_only=lambda: False, usb_watch_enabled=lambda: False))
    RobotStore().put(_follower_set())
    for server in _engine(world):
        server.robots.set_connected(SET_ID, True)
        server.robots.refresh(SET_ID)
        yield server


def _arm_argv(port: str, robot_id: str) -> list[str]:
    return ["-P", "-m", "monorobot", "robot", "park", "hf_so101_follower", "--port", port, "--robot-id", robot_id,
            "--json", "--kwarg=use_default_calibration=true"]


def test_the_follower_set_row_has_a_lower_and_the_leader_set_none() -> None:
    from monorobot.detect.types import ROBOT_TYPES

    assert ROBOT_TYPES["hf_so101_bimanual"].lower == "release"
    assert ROBOT_TYPES["hf_so101_bimanual_leader"].lower is None
    assert ROBOT_TYPES["hf_so101_bimanual_leader"].stop_effect == "released"


@pytest.mark.timeout(60)
def test_a_set_is_lowered_left_then_right_then_stored_at_rest(world: World, held_set: EngineServer,
                                                              tmp_path: Path) -> None:
    from monorobot.serve.park import SET_STEPS

    helper = SetHelper(tmp_path, {LEFT_PORT: "normal", RIGHT_PORT: "normal"})
    world.python = helper.path
    jobs = Events(held_set, "jobs")
    job = _park(held_set, SET_ID)
    assert (job["kind"], job["target"], job["steps"]) == ("park", SET_ID, SET_STEPS)
    assert SET_STEPS == ["left", "right", "release"]
    assert robot(held_set, SET_ID)["state"] == "lowering"
    done = _ended(held_set, job["id"])
    assert done["state"] == "done", done
    assert done["result"] == {"robot_id": SET_ID}
    assert done["message"] == "Both at rest, torque off"
    assert _stored(SET_ID).state == "rest"
    assert robot(held_set, SET_ID)["state"] == "ready"
    assert world.families == ["hf_so101"]

    # One arm at a time: the right's helper starts only after the left's has ended.
    notes = helper.notes()
    assert [(n["port"], n["what"]) for n in notes] == [
        (LEFT_PORT, "start"), (LEFT_PORT, "end"), (RIGHT_PORT, "start"), (RIGHT_PORT, "end")]
    assert helper.argv(LEFT_PORT) == _arm_argv(LEFT_PORT, LEFT_ID)
    assert helper.argv(RIGHT_PORT) == _arm_argv(RIGHT_PORT, RIGHT_ID)

    said = [(e["step"], e["message"]) for e in jobs.take()
            if e["id"] == job["id"] and e["state"] == "running" and e["step"]]
    words = [w for i, w in enumerate(said) if i == 0 or said[i - 1] != w]
    assert words == [("left", "Lowering the left arm to its rest pose"),
                     ("right", "Lowering the right arm to its rest pose"),
                     ("release", "Both at rest, torque off")]


@pytest.mark.timeout(60)
def test_a_stop_while_the_left_arm_lowers_never_starts_the_right(world: World, held_set: EngineServer,
                                                                 tmp_path: Path) -> None:
    helper = SetHelper(tmp_path, {LEFT_PORT: "fold", RIGHT_PORT: "normal"})
    world.python = helper.path
    job = _park(held_set, SET_ID)
    helper.wait_for(LEFT_PORT, "start")
    _until(held_set, job["id"], lambda j: j["step"] == "left")
    time.sleep(0.2)
    answer = ok(held_set, "POST", "/v0/stop", {"robot_id": SET_ID, "source": "esc"})
    assert (answer["robots"], answer["parks_cancelled"]) == ([SET_ID], [job["id"]])
    helper.wait_for(LEFT_PORT, "stopped")
    assert _ended(held_set, job["id"])["state"] == "cancelled"
    time.sleep(0.3)
    assert helper.started() == [LEFT_PORT]
    assert _stored(SET_ID).state == "holding"
    assert robot(held_set, SET_ID)["state"] == "holding"


@pytest.mark.timeout(60)
def test_a_silent_left_arm_stores_the_set_hold_unknown_and_the_right_is_not_tried(
    world: World, held_set: EngineServer, tmp_path: Path,
) -> None:
    helper = SetHelper(tmp_path, {LEFT_PORT: "silent", RIGHT_PORT: "normal"})
    world.python = helper.path
    job = _park(held_set, SET_ID)
    failed = _ended(held_set, job["id"])
    assert failed["state"] == "failed", failed
    assert (failed["error"]["code"], failed["error"]["info"]) == (
        "motors_unreachable", {"robot_id": SET_ID, "setting": "left_port"})
    stored = _stored(SET_ID)
    assert stored.state == "hold_unknown"
    assert stored.hold_unknown == {"reason": "motors_unreachable", "run_id": None, "job_id": job["id"]}
    assert helper.started() == [LEFT_PORT]


@pytest.mark.timeout(60)
def test_a_silent_right_arm_after_the_left_is_at_rest_stores_the_set_hold_unknown(
    world: World, held_set: EngineServer, tmp_path: Path,
) -> None:
    """Whether the right arm holds can't be told, so the set may hold: never left plain ``holding``."""
    helper = SetHelper(tmp_path, {LEFT_PORT: "normal", RIGHT_PORT: "silent"})
    world.python = helper.path
    job = _park(held_set, SET_ID)
    failed = _ended(held_set, job["id"])
    assert failed["state"] == "failed", failed
    assert (failed["error"]["code"], failed["error"]["info"]) == (
        "motors_unreachable", {"robot_id": SET_ID, "setting": "right_port"})
    assert failed["error"]["message"] == (
        "Robot App Store can't reach Pair, right arm's motors. Check its power supply and its cable.")
    stored = _stored(SET_ID)
    assert stored.state == "hold_unknown"
    assert stored.hold_unknown == {"reason": "motors_unreachable", "run_id": None, "job_id": job["id"]}
    assert robot(held_set, SET_ID)["state"] == "hold_unknown"
    assert [(n["port"], n["what"]) for n in helper.notes()] == [
        (LEFT_PORT, "start"), (LEFT_PORT, "end"), (RIGHT_PORT, "start"), (RIGHT_PORT, "end")]


@pytest.mark.timeout(60)
@pytest.mark.parametrize(("modes", "setting", "started"), [
    ({LEFT_PORT: "cant_fold", RIGHT_PORT: "normal"}, "left_port", [LEFT_PORT]),
    ({LEFT_PORT: "normal", RIGHT_PORT: "crash"}, "right_port", [LEFT_PORT, RIGHT_PORT]),
    ({LEFT_PORT: "normal", RIGHT_PORT: "bad_exit"}, "right_port", [LEFT_PORT, RIGHT_PORT]),
], ids=["left_cant_fold", "right_ends_mid_fold", "right_fails_after_released"])
def test_an_arm_that_was_not_lowered_is_named_in_the_error(
    modes: dict[str, str], setting: str, started: list[str], world: World, held_set: EngineServer, tmp_path: Path,
) -> None:
    helper = SetHelper(tmp_path, modes)
    world.python = helper.path
    failed = _ended(held_set, _park(held_set, SET_ID)["id"])
    assert failed["state"] == "failed", failed
    assert (failed["error"]["code"], failed["error"]["info"]) == ("internal", {"robot_id": SET_ID, "setting": setting})
    assert f"the {setting.removesuffix('_port')} arm" in failed["error"]["detail"], failed["error"]
    time.sleep(0.3)
    assert helper.started() == started
    assert _stored(SET_ID).state == "holding"
    assert robot(held_set, SET_ID)["state"] == "holding"


@pytest.mark.timeout(60)
def test_a_sets_arm_that_was_not_lowered_for_a_reason_of_its_drivers_is_named_with_that_reason(
    world: World, held_set: EngineServer, tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    helper = SetHelper(tmp_path, {LEFT_PORT: "normal", RIGHT_PORT: "reasoned"})
    world.python = helper.path
    with caplog.at_level(logging.ERROR):
        failed = _ended(held_set, _park(held_set, SET_ID)["id"])
    assert failed["state"] == "failed", failed
    assert failed["error"] == {
        "code": "internal", "message": "Something went wrong in the engine.",
        "detail": f"ParkFailed: the right arm: {BLOCKED}",
        "info": {"robot_id": SET_ID, "setting": "right_port", "lower_words": BLOCKED},
    }
    assert f"ParkFailed: {BLOCKED}" in caplog.text                 # serve's log of the job keeps the reason
    assert helper.started() == [LEFT_PORT, RIGHT_PORT]
    assert _stored(SET_ID).state == "holding"


@pytest.mark.timeout(60)
def test_a_sets_arm_whose_driver_says_why_it_could_not_connect_is_named_with_that_reason(
    world: World, held_set: EngineServer, tmp_path: Path,
) -> None:
    helper = SetHelper(tmp_path, {LEFT_PORT: "refused", RIGHT_PORT: "normal"})
    world.python = helper.path
    failed = _ended(held_set, _park(held_set, SET_ID)["id"])
    assert failed["state"] == "failed", failed
    assert failed["error"] == {
        "code": "robot_offline", "message": "Pair, left arm is offline. Plug it in and switch on its power.",
        "detail": REFUSED, "info": {"robot_id": SET_ID, "setting": "left_port", "lower_words": REFUSED},
    }
    assert helper.started() == [LEFT_PORT]
    assert _stored(SET_ID).state == "holding"


@pytest.mark.timeout(60)
def test_an_arm_whose_helper_finds_its_port_refused_gets_the_fix_for_that_port(
    world: World, held_set: EngineServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fix for a refused port depends on its device (the group that owns it on Linux), so it names the arm's."""
    monkeypatch.setattr("monorobot.serve.robots.access_fix",
                        lambda device=None, **_: AccessFix("dialout", f"sudo usermod -aG uucp $USER # {device}"))
    helper = SetHelper(tmp_path, {LEFT_PORT: "normal", RIGHT_PORT: "denied"})
    world.python = helper.path
    failed = _ended(held_set, _park(held_set, SET_ID)["id"])
    assert failed["state"] == "failed", failed
    assert failed["error"]["code"] == "port_denied"
    assert failed["error"]["info"] == {"robot_id": SET_ID, "setting": "right_port", "fix": "dialout",
                                       "command": f"sudo usermod -aG uucp $USER # {RIGHT_PORT}"}
    assert failed["error"]["message"] == "Your account isn't allowed to use Pair, right arm's USB port."
    assert helper.started() == [LEFT_PORT, RIGHT_PORT]
    assert _stored(SET_ID).state == "holding"


@pytest.mark.timeout(60)
def test_the_right_arm_failing_leaves_the_set_holding_and_a_second_lower_folds_both_again(
    world: World, held_set: EngineServer, tmp_path: Path,
) -> None:
    helper = SetHelper(tmp_path, {LEFT_PORT: "normal", RIGHT_PORT: "cant_fold"})
    world.python = helper.path
    failed = _ended(held_set, _park(held_set, SET_ID)["id"])
    assert failed["state"] == "failed", failed
    assert (failed["error"]["code"], failed["error"]["info"]) == (
        "internal", {"robot_id": SET_ID, "setting": "right_port"})
    assert helper.started() == [LEFT_PORT, RIGHT_PORT]
    assert _stored(SET_ID).state == "holding"
    assert robot(held_set, SET_ID)["state"] == "holding"
    assert "the right arm" in failed["error"]["detail"], failed["error"]

    # Pressed again once the right arm can fold: both arms are folded again.
    helper.log.unlink()
    world.python = SetHelper(tmp_path, {LEFT_PORT: "normal", RIGHT_PORT: "normal"}).path
    done = _ended(held_set, _park(held_set, SET_ID)["id"])
    assert done["state"] == "done", done
    assert helper.started() == [LEFT_PORT, RIGHT_PORT]
    assert _stored(SET_ID).state == "rest"


@pytest.mark.timeout(60)
def test_a_set_with_an_arm_out_is_offline_and_names_the_arm(world: World, held_set: EngineServer,
                                                            tmp_path: Path) -> None:
    world.python = SetHelper(tmp_path, {LEFT_PORT: "normal", RIGHT_PORT: "normal"}).path
    held_set.robots.set_connected(SET_ID, False, "right_port")
    held_set.robots.refresh(SET_ID)
    status, err = error(held_set, "POST", f"/v0/robots/{SET_ID}/park", {})
    assert (status, err["code"], err["info"]) == (409, "robot_offline", {"robot_id": SET_ID, "setting": "right_port"})
    assert ok(held_set, "GET", "/v0/jobs")["jobs"] == []


@pytest.mark.timeout(60)
@pytest.mark.parametrize("setting", ["left_port", "right_port"])
@pytest.mark.parametrize("why", ["busy", "denied"])
def test_a_set_with_an_arm_serve_knows_it_cant_open_is_refused_before_anything_moves(
    why: str, setting: str, world: World, held_set: EngineServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The left arm would be lowered and released before the right's helper found its port refused, so nothing
    starts."""
    monkeypatch.setattr("monorobot.serve.robots.access_fix",
                        lambda device=None, **_: AccessFix("dialout", f"sudo usermod -aG uucp $USER # {device}"))
    port = {"left_port": LEFT_PORT, "right_port": RIGHT_PORT}[setting]
    helper = SetHelper(tmp_path, {LEFT_PORT: "normal", RIGHT_PORT: "normal", port: why})
    world.python = helper.path
    if why == "busy":
        held_set.robots.set_busy(SET_ID, True, setting)
    else:
        held_set.robots.set_denied(SET_ID, True, setting)
    held_set.robots.refresh(SET_ID)
    status, err = error(held_set, "POST", f"/v0/robots/{SET_ID}/park", {})
    info = {"robot_id": SET_ID, "setting": setting}
    if why == "busy":
        assert (status, err["code"], err["info"]) == (409, "port_busy", info)
    else:
        assert (status, err["code"], err["info"]) == (409, "port_denied", {
            **info, "fix": "dialout", "command": f"sudo usermod -aG uucp $USER # {port}"})
    assert ok(held_set, "GET", "/v0/jobs")["jobs"] == []
    time.sleep(0.3)
    assert (helper.started(), world.families) == ([], [])
    assert _stored(SET_ID).state == "holding"


@pytest.mark.timeout(60)
def test_an_arm_unplugged_while_the_other_lowers_is_never_started(world: World, held_set: EngineServer,
                                                                  tmp_path: Path) -> None:
    """Its port stays stored, and may name another board by then (Linux gives a freed name to the next board)."""
    helper = SetHelper(tmp_path, {LEFT_PORT: "gated", RIGHT_PORT: "normal"})
    world.python = helper.path
    job = _park(held_set, SET_ID)
    helper.wait_for(LEFT_PORT, "folding")
    held_set.robots.set_connected(SET_ID, False, "right_port")
    held_set.robots.refresh(SET_ID)
    helper.open_gate()                                               # then the left arm is at rest
    failed = _ended(held_set, job["id"])
    assert failed["state"] == "failed", failed
    assert (failed["error"]["code"], failed["error"]["info"]) == (
        "robot_offline", {"robot_id": SET_ID, "setting": "right_port"})
    time.sleep(0.3)
    assert helper.started() == [LEFT_PORT]
    stored = _stored(SET_ID)
    assert stored.state == "holding"
    assert (stored.device("right_port") or {}).get("port") == RIGHT_PORT


def test_each_arms_command_line_and_seed_are_the_single_arms(world: World, tmp_path: Path) -> None:
    from monorobot.serve.park import arm_seed
    from monorobot.serve.robots import arm_view

    pair = _follower_set()
    python = Path("/opt/env/bin/python")
    for setting, port, robot_id in (("left_port", LEFT_PORT, LEFT_ID), ("right_port", RIGHT_PORT, RIGHT_ID)):
        arm = arm_view(pair, setting)
        assert (arm.type, arm.port, arm.calibration_id, arm.rest_pose_deg) == (
            "hf_so101_follower", port, robot_id, None)
        seed = arm_seed(pair, setting, [pair])
        assert seed == {"use_default_calibration": True}
        assert helper_argv(python, arm, [pair], seed=seed) == [str(python), *_arm_argv(port, robot_id)]
        assert helper_argv(python, arm, [pair]) == helper_argv(python, arm, [pair], seed=seed)

    # The set's default-id file seeds an arm with no file of its own; a single arm's file never does.

    folder = tmp_path / "calibration" / "robots" / "so_follower"
    folder.mkdir(parents=True)
    (folder / "hf_so101_follower.json").write_text("{}")
    left_default = folder / "hf_so101_bimanual_left.json"
    left_default.write_text("{}")
    single = _usb_robot()
    left = arm_view(pair, "left_port")
    seed = arm_seed(pair, "left_port", [pair, single])
    assert seed == {"calibration_path": str(left_default)}
    assert helper_argv(python, left, [pair, single], seed=seed)[-1] == f'--kwarg=calibration_path="{left_default}"'
    assert arm_seed(pair, "right_port", [pair, single]) == {"use_default_calibration": True}
    # An arm with its own file is seeded with it, as one arm is.
    (folder / f"{LEFT_ID}.json").write_text("{}")
    assert arm_seed(pair, "left_port", [pair, single]) == {"use_default_calibration": True}


def test_a_leader_set_holds_nothing_and_has_no_lower(world: World, held_set: EngineServer, tmp_path: Path) -> None:
    world.python = SetHelper(tmp_path, {}).path
    leaders = _follower_set(id="usb-set-LEADERL", type="hf_so101_bimanual_leader", name="Leaders", state="rest",
                            devices=[
        {"setting": "left_port", "port": "/dev/cu.leaderL", "calibration_id": "usb-LEADERL",
         "usb": {"serial_number": "LEADERL", "vid": "1a86", "pid": "55d3", "location": "20-2.2"}},
        {"setting": "right_port", "port": "/dev/cu.leaderR", "calibration_id": "usb-LEADERR",
         "usb": {"serial_number": "LEADERR", "vid": "1a86", "pid": "55d3", "location": "20-2.3"}},
    ])
    held_set.robots.store.put(leaders)
    held_set.robots.set_connected(leaders.id, True)
    held_set.robots.refresh(leaders.id)
    status, err = error(held_set, "POST", f"/v0/robots/{leaders.id}/park", {})
    assert (status, err["code"]) == (409, "no_park")
    assert ok(held_set, "GET", "/v0/jobs")["jobs"] == []

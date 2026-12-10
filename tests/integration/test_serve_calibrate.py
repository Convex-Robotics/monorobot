"""The calibration job over HTTP, on simulated arms and a fake calibration helper that opens nothing. No hardware."""

from __future__ import annotations

import dataclasses
import http.client
import json
import os
import stat
import sys
import time
import types
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from monorobot.detect.store import RobotStore, StoredRobot
from monorobot.detect.watcher import BUSY_INTERVAL_S
from monorobot.hal.adapters.sim_so101 import _state
from monorobot.hal.adapters.sim_so101.follower import default_pose
from monorobot.packaging.envs import AppEnv
from monorobot.serve.calibrate import LIVE_INTERVAL_S, STEPS
from monorobot.serve.deps import ServeDeps
from monorobot.serve.robots import RobotActivity
from monorobot.serve.server import EngineServer
from tests.unit.feetech_fakes import leader
from tests.unit.usb_fakes import FakeComports, FakeProber, hold, past_the_interlock
from tests.waiting import until

pytestmark = pytest.mark.integration

START = 1_791_800_000_000
DRIVER_READY = AppEnv("ready", key="0123456789ab", built_at=START)
SIM_ID = "sim-follower-1"
SIM_JOINTS = [10.0, -98.0, 94.0, -94.0, 5.0]
SERIAL = "5B3D050214"
USB_ID = f"usb-{SERIAL}"


def _call(server: EngineServer, method: str, path: str, body: Any = None) -> tuple[int, Any]:
    conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=15)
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


def _error(server: EngineServer, method: str, path: str, body: Any = None) -> tuple[int, dict[str, Any]]:
    status, answer = _call(server, method, path, body)
    assert list(answer) == ["error"], answer
    return status, answer["error"]


def _job(server: EngineServer, job_id: str) -> dict[str, Any]:
    return _ok(server, "GET", f"/v0/jobs/{job_id}")["job"]


def _until(server: EngineServer, job_id: str, check: Callable[[dict[str, Any]], bool], timeout: float = 15.0) -> dict:
    deadline = time.monotonic() + timeout
    while True:
        job = _job(server, job_id)
        if check(job):
            return job
        assert time.monotonic() < deadline, f"the job is {job['state']} at {job['step']}: {job}"
        time.sleep(0.02)


def _waiting(server: EngineServer, job_id: str, step: str) -> dict[str, Any]:
    job = _until(server, job_id, lambda j: j["state"] == "needs_confirmation" or j["state"] in ("failed", "done"))
    assert job["state"] == "needs_confirmation", job
    assert (job["step"], job["confirmation"]["kind"], job["confirmation"]["step"]) == (step, "calibrate_step", step)
    return job


def _ended(server: EngineServer, job_id: str) -> dict[str, Any]:
    return _until(server, job_id, lambda j: j["state"] in ("done", "failed", "cancelled"))


def _confirm(server: EngineServer, job: dict[str, Any], *, accept: bool = True) -> dict[str, Any]:
    body: dict[str, Any] = {"accept": accept}
    if accept:
        body["confirmation_id"] = job["confirmation"]["id"]
    return _ok(server, "POST", f"/v0/jobs/{job['id']}/confirm", body)["job"]


def _calibrate(server: EngineServer, robot_id: str) -> dict[str, Any]:
    return _ok(server, "POST", f"/v0/robots/{robot_id}/calibrate", {}, status=202)["job"]


def _robot(server: EngineServer, robot_id: str) -> dict[str, Any]:
    return _ok(server, "GET", f"/v0/robots/{robot_id}")["robot"]


class FakeRuns:
    def __init__(self) -> None:
        self.activity: dict[str, RobotActivity] = {}

    def robot_activity(self, robot_id: str) -> RobotActivity | None:
        return self.activity.get(robot_id)


def _save_sim(robot_id: str = SIM_ID, slug: str = "sim_so101_follower", **robot: Any) -> None:
    RobotStore().put(StoredRobot(
        id=robot_id, type=slug, name="SO-101 follower", via="sim", role_source="type",
        added_at=START, last_seen_at=START, state_since=START, **robot,
    ))
    _state.update_state(_state.state_path(robot_id), {
        "type": slug, "joints_deg": list(SIM_JOINTS), "gripper": 1.0, "torque": "off", "held": False,
    })


def _usb_robot(**changes: Any) -> StoredRobot:
    fields: dict[str, Any] = dict(
        id=USB_ID, type="hf_so101_follower", name="Lefty", via="usb",
        usb={"serial_number": SERIAL, "vid": "1a86", "pid": "55d3", "location": "20-1.2"},
        port="/dev/cu.usbmodem5B3D0502141", role_source="probe", added_at=START, last_seen_at=START,
    )
    fields.update(changes)
    return StoredRobot(**fields)


class World:
    def __init__(self) -> None:
        self.clock = [START]
        self.python: Path | None = None
        self.families: list[str] = []

    def driver_python(self, family: str) -> Path | None:
        self.families.append(family)
        return self.python

    def deps(self) -> ServeDeps:
        return ServeDeps(clock_ms=lambda: self.clock[0], driver_python=self.driver_python,
                         driver_env=lambda family: DRIVER_READY,
                         camera_names=lambda fresh=False: [], camera_scan=lambda **_: [])


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, child_home: Path) -> World:
    monkeypatch.setenv("HF_LEROBOT_CALIBRATION", str(tmp_path / "calibration"))
    monkeypatch.setenv("HOME", str(child_home))      # what every process serve starts gets
    return World()


def _serve(deps: ServeDeps) -> Iterator[EngineServer]:
    server = EngineServer(deps=deps)
    server.start()
    try:
        yield server
    finally:
        server.stop()


def _engine(world: World) -> Iterator[EngineServer]:
    yield from _serve(world.deps())


class Events:
    def __init__(self, server: EngineServer, topic: str) -> None:
        self.sub, _, _ = server.bus.subscribe(topics=(topic,))

    def take(self) -> list[dict[str, Any]]:
        out = []
        while (event := self.sub.next(timeout=0.05)) is not None:
            out.append(event.data)
        return out


def test_a_simulated_follower_is_calibrated_step_by_step(world: World) -> None:
    _save_sim()
    for server in _engine(world):
        events = Events(server, "robots")
        assert _robot(server, SIM_ID)["calibration"]["state"] == "default"
        job = _calibrate(server, SIM_ID)
        assert (job["kind"], job["target"], job["steps"]) == ("calibrate", SIM_ID, STEPS)
        robot = _robot(server, SIM_ID)
        assert (robot["state"], robot["job_id"]) == ("calibrating", job["id"])

        middle = _waiting(server, job["id"], "middle")
        assert middle["confirmation"] == {"id": "1", "kind": "calibrate_step", "step": "middle", "live": None}
        status, error = _error(server, "POST", f"/v0/jobs/{job['id']}/confirm",
                               {"accept": True, "confirmation_id": "2"})
        assert (status, error["code"]) == (409, "job_not_waiting")
        _confirm(server, middle)

        ranges = _waiting(server, job["id"], "range")
        assert ranges["confirmation"]["id"] == "2"
        joints = ranges["confirmation"]["live"]["joints"]
        assert [j["name"] for j in joints] == [
            "shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper",
        ]
        assert all(set(j) == {"name", "pos", "min", "max"} and j["min"] <= j["pos"] <= j["max"] for j in joints)
        roll = next(j for j in joints if j["name"] == "wrist_roll")
        assert (roll["min"], roll["max"]) == (0, 4095)

        def pan_span(job: dict[str, Any]) -> int:
            pan = job["confirmation"]["live"]["joints"][0]
            return pan["max"] - pan["min"]
        wide = _until(server, job["id"], lambda j: j["confirmation"] is not None and pan_span(j) == 2200)
        assert wide["confirmation"]["id"] == "2"
        assert pan_span(ranges) < 2200                      # the ranges widened over 2 s
        _confirm(server, wide)

        rest = _waiting(server, job["id"], "rest")
        assert rest["confirmation"] == {"id": "3", "kind": "calibrate_step", "step": "rest", "live": None}
        world.clock[0] = START + 60_000
        _confirm(server, rest)

        done = _ended(server, job["id"])
        assert done["state"] == "done", done
        assert done["result"] == {"robot_id": SIM_ID, "calibrated_at": START + 60_000}
        robot = _robot(server, SIM_ID)
        assert robot["calibration"] == {"id": SIM_ID, "state": "calibrated", "at": START + 60_000}
        assert (robot["state"], robot["job_id"]) == ("ready", None)
        assert RobotStore().get(SIM_ID).rest_pose_deg == SIM_JOINTS
        state = _state.read_state(_state.state_path(SIM_ID))
        assert state["calibrated_at"] == START + 60_000
        assert (state["joints_deg"], state["torque"], state["held"]) == (SIM_JOINTS, "off", False)

        changed = [(e["event"], e["robot"]["state"], e["robot"]["calibration"]["state"]) for e in events.take()]
        assert changed[0] == ("changed", "calibrating", "default")
        assert changed[-1] == ("changed", "ready", "calibrated")


def test_live_ranges_go_out_at_most_five_times_a_second(world: World) -> None:
    _save_sim()
    for server in _engine(world):
        job = _calibrate(server, SIM_ID)
        _confirm(server, _waiting(server, job["id"], "middle"))
        _waiting(server, job["id"], "range")
        jobs = Events(server, "jobs")
        began = time.monotonic()
        updates: list[dict[str, Any]] = []

        def heard() -> bool:
            updates.extend(e for e in jobs.take() if e["id"] == job["id"])
            return len(updates) >= 2 and time.monotonic() - began >= 1.2

        until(heard, "2 live updates over 1.2 s")
        took = time.monotonic() - began
        # calibrate.confirm_live waits LIVE_INTERVAL_S (0.2 s) before each one: at most one each 0.2 s, however
        # long a loaded runner took.
        assert len(updates) <= took / LIVE_INTERVAL_S + 1, (len(updates), took)
        assert {e["confirmation"]["id"] for e in updates} == {"2"}
        _ok(server, "POST", f"/v0/jobs/{job['id']}/cancel", {})


@pytest.mark.parametrize("how", ["cancel_during_range", "refuse_at_rest"])
def test_cancel_keeps_the_old_calibration(how: str, world: World) -> None:
    _save_sim(rest_pose_deg=[1.0, 2.0, 3.0, 4.0, 5.0])
    _state.update_state(_state.state_path(SIM_ID), {"calibrated_at": START - 1000})
    for server in _engine(world):
        before = _robot(server, SIM_ID)
        assert before["calibration"] == {"id": SIM_ID, "state": "calibrated", "at": START - 1000}
        job = _calibrate(server, SIM_ID)
        _confirm(server, _waiting(server, job["id"], "middle"))
        if how == "cancel_during_range":
            _waiting(server, job["id"], "range")
            _ok(server, "POST", f"/v0/jobs/{job['id']}/cancel", {})
        else:
            _confirm(server, _waiting(server, job["id"], "range"))
            _confirm(server, _waiting(server, job["id"], "rest"), accept=False)
        assert _ended(server, job["id"])["state"] == "cancelled"
        robot = _robot(server, SIM_ID)
        assert robot["calibration"] == before["calibration"]
        assert (robot["state"], robot["job_id"]) == ("ready", None)
        assert RobotStore().get(SIM_ID).rest_pose_deg == [1.0, 2.0, 3.0, 4.0, 5.0]
        assert _state.read_state(_state.state_path(SIM_ID))["calibrated_at"] == START - 1000


@pytest.mark.parametrize("step", ["middle", "range", "rest"])
def test_a_simulated_unplug_fails_at_the_next_step_and_keeps_the_old_calibration(step: str, world: World) -> None:
    _save_sim()
    for server in _engine(world):
        events = Events(server, "robots")
        job = _calibrate(server, SIM_ID)
        for before in STEPS[1:STEPS.index(step)]:
            _confirm(server, _waiting(server, job["id"], before))
        waiting = _waiting(server, job["id"], step)
        robot = _ok(server, "POST", f"/v0/robots/{SIM_ID}/simulate", {"event": "unplug"})["robot"]
        assert (robot["connected"], robot["state"]) == (False, "offline")
        assert ("lost", SIM_ID) in [(e["event"], e["robot"]["id"]) for e in events.take()]
        _confirm(server, waiting)
        failed = _ended(server, job["id"])
        assert failed["state"] == "failed"
        assert (failed["error"]["code"], failed["error"]["info"]) == ("robot_offline", {"robot_id": SIM_ID})
        assert _state.read_state(_state.state_path(SIM_ID))["calibrated_at"] is None
        assert RobotStore().get(SIM_ID).rest_pose_deg is None
        robot = _robot(server, SIM_ID)
        assert (robot["state"], robot["job_id"], robot["calibration"]["state"]) == ("offline", None, "default")
        _ok(server, "POST", f"/v0/robots/{SIM_ID}/simulate", {"event": "plug"})
        assert _robot(server, SIM_ID)["state"] == "ready"


def test_an_arm_added_through_the_route_calibrates(world: World) -> None:
    for server in _engine(world):
        robot = _ok(server, "POST", "/v0/robots", {"via": "sim", "type": "sim_so101_follower", "name": None})["robot"]
        assert (robot["id"], robot["calibration"]["state"]) == (SIM_ID, "default")
        job = _calibrate(server, SIM_ID)
        for step in ("middle", "range", "rest"):
            _confirm(server, _waiting(server, job["id"], step))
        assert _ended(server, job["id"])["state"] == "done"
        robot = _robot(server, SIM_ID)
        assert (robot["state"], robot["calibration"]["state"]) == ("ready", "calibrated")
        assert RobotStore().get(SIM_ID).rest_pose_deg == [round(float(v), 1) for v in default_pose(None)]


def test_a_simulated_leader_calibrates_too(world: World) -> None:
    _save_sim("sim-leader-1", "sim_so101_leader")
    for server in _engine(world):
        job = _calibrate(server, "sim-leader-1")
        for step in ("middle", "range", "rest"):
            _confirm(server, _waiting(server, job["id"], step))
        assert _ended(server, job["id"])["state"] == "done"
        assert _robot(server, "sim-leader-1")["calibration"]["state"] == "calibrated"


def test_refusals(world: World) -> None:
    _save_sim()
    _save_sim("sim-follower-2", rest_pose_deg=None)
    _save_sim("sim-follower-3")
    _save_sim("sim-follower-4", state="holding")
    _save_sim("sim-follower-5")
    _state.update_state(_state.state_path("sim-follower-2"), {"connected": False})
    _state.update_state(_state.state_path("sim-follower-5"), {"held": True})
    store = RobotStore()
    store.put(_usb_robot())
    store.put(StoredRobot(id="usb-A9X1", type="lynxmotion_al5d", name="AL5D arm", via="usb", port="/dev/cu.x"))
    store.put(StoredRobot(id="net-pepper-local", type="softbank_pepper", name="Pepper", via="address",
                          host="pepper.local"))
    # A real arm's type saved by hand as `via: sim` is not simulated, so the interlock refuses it too.
    store.put(StoredRobot(id="odd-1", type="hf_so101_follower", name="Odd arm", via="sim"))
    for server in _engine(world):
        def refused(robot_id: str) -> tuple[int, str, Any, str]:
            status, error = _error(server, "POST", f"/v0/robots/{robot_id}/calibrate", {})
            return status, error["code"], error.get("info"), error["detail"]

        assert refused("sim-follower-9")[:2] == (404, "robot_unknown")
        # The interlock answers first for every robot that isn't simulated, calibration or not.
        for robot_id in (USB_ID, "usb-A9X1", "net-pepper-local", "odd-1"):
            assert refused(robot_id) == (409, "robot_not_runnable", {"robot_id": robot_id}, "sim only"), robot_id
        # The probe names no robot yet, so its refusal carries no info.
        status, error = _error(server, "POST", "/v0/robots/probe", {"port": "/dev/cu.usbmodem5B3D0502141"})
        assert (status, error["code"], error["detail"], "info" in error) == (
            409, "robot_not_runnable", "sim only", False)
        assert refused("sim-follower-2")[:3] == (409, "robot_offline", {"robot_id": "sim-follower-2"})
        assert refused("sim-follower-4")[:2] == (409, "robot_holding")
        assert refused("sim-follower-5")[:2] == (409, "robot_holding")              # its state file holds
        assert _ok(server, "GET", "/v0/jobs")["jobs"] == []

        job = _calibrate(server, SIM_ID)
        assert refused(SIM_ID)[:3] == (409, "robot_in_use", {"job_id": job["id"], "run_id": None})
        _ok(server, "POST", f"/v0/jobs/{job['id']}/cancel", {})
        _ended(server, job["id"])

        runs = FakeRuns()
        server.runs = runs  # type: ignore[attr-defined]
        runs.activity["sim-follower-3"] = RobotActivity(state="running", run_id="r_0123456789ab")
        assert refused("sim-follower-3")[:3] == (
            409, "robot_in_use", {"job_id": None, "run_id": "r_0123456789ab"},
        )
    assert world.families == []


_HELPER = r'''#!{python}
"""A fake calibration helper: the session's protocol, with nothing opened."""
import json, os, sys, threading, time
from pathlib import Path

MODE = {mode!r}
RECORD = Path({record!r})
MOTORS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
lock = threading.Lock()


def say(event):
    with lock:
        sys.stdout.write(json.dumps(event) + "\n")
        sys.stdout.flush()


args = sys.argv[1:]
RECORD.write_text(json.dumps({{"argv": args, "env": dict(os.environ), "pid": os.getpid(), "pgid": os.getpgrp(),
                              "cwd": os.getcwd()}}))
print("fake helper: torque off", file=sys.stderr, flush=True)
if MODE == "busy":
    say({{"event": "error", "code": "port_busy", "message": "Another program is using the port."}})
    sys.exit(1)
if MODE == "silent":
    say({{"event": "error", "code": "no_answer", "message": "The motors are not answering."}})
    sys.exit(1)
if MODE == "crash":
    print("Traceback (most recent call last): it broke", file=sys.stderr, flush=True)
    sys.exit(2)
if MODE == "holding":
    say({{"event": "error", "code": "holding", "message": "the arm is holding its position (torque on: elbow_flex)"}})
    sys.exit(1)
if MODE == "denied":
    say({{"event": "error", "code": "port_denied", "message": "The port can't be opened: permission denied."}})
    sys.exit(1)
if MODE == "mute":
    sys.stdin.read()                  # says nothing: the job's wait for its first answer runs out
    sys.exit(0)
say({{"event": "connected", "motors": MOTORS}})
streaming = threading.Event()


def stream():
    tick = 0
    while True:
        if streaming.is_set():
            tick += 1
            say({{"event": "live", "joints": [
                {{"name": m, "pos": 2047, "min": 2047 - tick, "max": 2047 + tick}} for m in MOTORS]}})
        time.sleep(0.02)


threading.Thread(target=stream, daemon=True).start()
incomplete = MODE == "incomplete"
robot_id = args[args.index("--robot-id") + 1]
for line in sys.stdin:
    command = line.strip()
    if command == "middle":
        say({{"event": "middle", "homing_offsets": {{m: 0 for m in MOTORS}}}})
    elif command == "range":
        streaming.set()
    elif command == "range_done" and incomplete:
        incomplete = False
        say({{"event": "range_incomplete", "joints": ["gripper"]}})
    elif command == "range_done":
        streaming.clear()
        say({{"event": "range", "ranges": {{}}}})
    elif command == "rest":
        say({{"event": "rest", "rest_pose_deg": [0.5, -96.0, 95.0, -90.0, 1.0]}})
    elif command == "save":
        path = Path(os.environ["HF_LEROBOT_CALIBRATION"]) / "robots" / "so_follower" / (robot_id + ".json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{{}}")
        say({{"event": "saved", "path": str(path)}})
        sys.exit(0)
print("fake helper: stdin closed, nothing written", file=sys.stderr, flush=True)
while MODE == "stubborn":
    time.sleep(1)                     # ignores the end of its stdin: serve must stop it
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


def _gone(pid: int, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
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


def test_refusals_past_the_interlock_a_port_another_program_holds(
    world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    past_the_interlock(monkeypatch)
    monkeypatch.setattr("monorobot.serve.server.switches",
                        types.SimpleNamespace(sim_only=lambda: False, usb_watch_enabled=lambda: False))
    folder = tmp_path / "dev"
    folder.mkdir()
    comports = FakeComports(folder)
    device = comports.plug("cu.usbmodem5B3D0502141", serial=SERIAL).device
    RobotStore().put(_usb_robot(port=device, role_source="type"))     # never probed by the watcher
    for server in _serve(replace(world.deps(), comports=comports)):
        server.usb_watcher.tick()
        assert _robot(server, USB_ID)["state"] == "ready"
        with hold(device):
            world.clock[0] += round(BUSY_INTERVAL_S * 1000)
            server.usb_watcher.tick()
            assert _robot(server, USB_ID)["state"] == "busy"
            status, error = _error(server, "POST", f"/v0/robots/{USB_ID}/calibrate", {})
        assert (status, error["code"], error["detail"], error["info"]) == (
            409, "port_busy", f"{USB_ID}: another program holds {device}", {"robot_id": USB_ID},
        )
        assert _ok(server, "GET", "/v0/jobs")["jobs"] == []
        assert world.families == []

        world.clock[0] += round(BUSY_INTERVAL_S * 1000)
        server.usb_watcher.tick()
        assert _robot(server, USB_ID)["state"] == "ready"
        status, error = _error(server, "POST", f"/v0/robots/{USB_ID}/calibrate", {})
        assert (status, error["code"]) == (409, "driver_missing")
        assert world.families == ["hf_so101"]
        assert _ok(server, "GET", "/v0/jobs")["jobs"] == []


def test_a_robot_offline_answers_before_its_busy_port(world: World, real_arm: EngineServer) -> None:
    real_arm.robots.set_busy(USB_ID, True)
    real_arm.robots.set_connected(USB_ID, False)
    status, error = _error(real_arm, "POST", f"/v0/robots/{USB_ID}/calibrate", {})
    assert (status, error["code"], error["info"]) == (409, "robot_offline", {"robot_id": USB_ID})
    real_arm.robots.set_connected(USB_ID, True)
    status, error = _error(real_arm, "POST", f"/v0/robots/{USB_ID}/calibrate", {})
    assert (status, error["code"]) == (409, "port_busy")
    assert world.families == []
    assert _ok(real_arm, "GET", "/v0/jobs")["jobs"] == []


def test_past_the_interlock_a_type_with_no_calibration_says_so(world: World, real_arm: EngineServer) -> None:
    store = real_arm.robots.store
    store.put(StoredRobot(id="usb-A9X1", type="lynxmotion_al5d", name="AL5D arm", via="usb", port="/dev/cu.x"))
    store.put(StoredRobot(id="net-pepper-local", type="softbank_pepper", name="Pepper", via="address",
                          host="pepper.local"))
    for robot_id in ("usb-A9X1", "net-pepper-local"):
        status, error = _error(real_arm, "POST", f"/v0/robots/{robot_id}/calibrate", {})
        assert (status, error["code"]) == (409, "no_calibration"), robot_id
    assert world.families == []
    assert _ok(real_arm, "GET", "/v0/jobs")["jobs"] == []


def test_a_real_arm_needs_a_python_that_can_drive_it(world: World, real_arm: EngineServer) -> None:
    status, error = _error(real_arm, "POST", f"/v0/robots/{USB_ID}/calibrate", {})
    assert (status, error["code"], error["info"]) == (409, "driver_missing", {"family": "hf_so101"})
    assert world.families == ["hf_so101"]
    assert _ok(real_arm, "GET", "/v0/jobs")["jobs"] == []


def test_a_real_arm_is_calibrated_through_the_helper(
    world: World, real_arm: EngineServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GH_TOKEN", "ghp_" + "a" * 36)        # serve's own environment; never the helper's
    started_in = tmp_path / "a-checkout"
    (started_in / "lerobot").mkdir(parents=True)                  # a folder that would shadow the driver
    monkeypatch.chdir(started_in)
    helper = Helper(tmp_path, "incomplete")
    world.python = helper.path
    job = _calibrate(real_arm, USB_ID)
    assert _robot(real_arm, USB_ID)["state"] == "calibrating"

    _confirm(real_arm, _waiting(real_arm, job["id"], "middle"))
    first = _waiting(real_arm, job["id"], "range")
    assert first["confirmation"]["id"] == "2"
    first_max = first["confirmation"]["live"]["joints"][0]["max"]
    later = _until(real_arm, job["id"], lambda j: j["confirmation"] is not None
                   and j["confirmation"]["live"]["joints"][0]["max"] > first_max)
    assert later["confirmation"]["id"] == "2"
    _confirm(real_arm, later)
    # The gripper never moved, so the helper asks again: a new confirmation for the same step.
    again = _until(real_arm, job["id"], lambda j: j["confirmation"] is not None and j["confirmation"]["id"] == "3")
    assert again["confirmation"]["step"] == "range"
    assert "gripper did not move" in again["message"]
    _confirm(real_arm, again)
    world.clock[0] = START + 5_000
    _confirm(real_arm, _waiting(real_arm, job["id"], "rest"))

    done = _ended(real_arm, job["id"])
    assert done["state"] == "done", done
    assert done["result"] == {"robot_id": USB_ID, "calibrated_at": START + 5_000}
    robot = _robot(real_arm, USB_ID)
    assert robot["calibration"]["state"] == "calibrated"
    assert robot["state"] == "ready"
    assert RobotStore().get(USB_ID).rest_pose_deg == [0.5, -96.0, 95.0, -90.0, 1.0]

    seen = helper.seen()
    assert seen["argv"] == [
        "-P", "-m", "monorobot", "robot", "calibrate-session",
        "--type", "hf_so101_follower", "--port", "/dev/cu.usbmodem5B3D0502141", "--robot-id", USB_ID,
    ]
    assert seen["pgid"] == seen["pid"]
    # In serve's home, never where serve was started; -P keeps that folder off sys.path too.
    assert Path(seen["cwd"]).resolve() == Path(os.environ["MONOROBOT_HOME"]).resolve()
    assert "GH_TOKEN" not in seen["env"]
    assert seen["env"]["MONOROBOT_SIM_ONLY"] == "1"
    assert seen["env"]["HOME"] == os.environ["HOME"]
    assert _gone(seen["pid"])
    log = _ok(real_arm, "GET", f"/v0/jobs/{job['id']}?log=1")["log"]
    assert "fake helper: torque off" in log


@pytest.mark.parametrize("mode", ["normal", "stubborn"])
def test_cancel_closes_the_helpers_stdin_and_nothing_is_written(
    mode: str, world: World, real_arm: EngineServer, tmp_path: Path,
) -> None:
    helper = Helper(tmp_path, mode)
    world.python = helper.path
    job = _calibrate(real_arm, USB_ID)
    _confirm(real_arm, _waiting(real_arm, job["id"], "middle"))
    _waiting(real_arm, job["id"], "range")
    _ok(real_arm, "POST", f"/v0/jobs/{job['id']}/cancel", {})
    assert _ended(real_arm, job["id"])["state"] == "cancelled"
    seen = helper.seen()
    assert _gone(seen["pid"])                   # a helper that ignores its stdin is stopped too
    assert not (tmp_path / "calibration" / "robots" / "so_follower" / f"{USB_ID}.json").exists()
    robot = _robot(real_arm, USB_ID)
    assert (robot["state"], robot["calibration"]["state"]) == ("ready", "default")
    if mode == "normal":
        log = _ok(real_arm, "GET", f"/v0/jobs/{job['id']}?log=1")["log"]
        assert "fake helper: stdin closed, nothing written" in log


@pytest.mark.parametrize(("mode", "status_code"), [
    ("busy", "port_busy"), ("silent", "robot_offline"), ("crash", "internal"), ("holding", "robot_holding"),
])
def test_a_helper_that_fails_fails_the_job(
    mode: str, status_code: str, world: World, real_arm: EngineServer, tmp_path: Path,
) -> None:
    helper = Helper(tmp_path, mode)
    world.python = helper.path
    job = _calibrate(real_arm, USB_ID)
    failed = _ended(real_arm, job["id"])
    assert failed["state"] == "failed"
    assert failed["step"] == "connect"
    assert failed["error"]["code"] == status_code
    if mode in ("silent", "busy"):
        assert failed["error"]["info"] == {"robot_id": USB_ID}
    if mode == "crash":
        assert failed["error"]["detail"].startswith("CalibrationFailed: the calibration helper ended (exit code 2)")
        assert failed["error"].get("info") is None
    robot = _robot(real_arm, USB_ID)
    if mode == "holding":
        # robots.json said rest, but the motors hold: it is stored as holding now.
        assert robot["state"] == "holding"
        assert RobotStore().get(USB_ID).state == "holding"
        status, error = _error(real_arm, "POST", f"/v0/robots/{USB_ID}/calibrate", {})
        assert (status, error["code"]) == (409, "robot_holding")
    else:
        assert robot["state"] == "ready"


LOC_ID = "usb-loc-20-1-2"


@pytest.fixture
def located_arm(
    world: World, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> Iterator[tuple[EngineServer, FakeProber, str]]:
    past_the_interlock(monkeypatch)
    monkeypatch.setattr("monorobot.serve.server.switches",
                        types.SimpleNamespace(sim_only=lambda: False, usb_watch_enabled=lambda: False))
    prober = FakeProber()
    device = str(tmp_path / "cu.usbmodem201")
    Path(device).touch()
    RobotStore().put(_usb_robot(
        id=LOC_ID, usb={"serial_number": None, "vid": "1a86", "pid": "55d3", "location": "20-1.2"},
        port=device, role_source="user",
    ))
    for server in _serve(dataclasses.replace(world.deps(), open_serial=prober.open_serial)):
        server.robots.set_connected(LOC_ID, True)
        server.robots.refresh(LOC_ID)
        yield server, prober, device


def test_a_location_keyed_board_answering_as_the_other_role_is_not_calibrated(
    world: World, located_arm: tuple[EngineServer, FakeProber, str],
) -> None:
    server, prober, device = located_arm
    events = Events(server, "robots")
    prober.boards[device] = leader()            # the arm in that socket now answers as a leader
    status, error = _error(server, "POST", f"/v0/robots/{LOC_ID}/calibrate", {})
    assert (status, error["code"], error["info"]) == (409, "robot_needs_setup", {"robot_id": LOC_ID, "reason": "role"})
    assert _ok(server, "GET", "/v0/jobs")["jobs"] == []
    assert world.families == []
    assert prober.calls == {device: 1}          # one read-only probe
    robot = _robot(server, LOC_ID)
    assert (robot["type"], robot["role_source"], robot["state"]) == ("hf_so101_follower", "probe", "needs_setup")
    assert robot["setup"] == {"reason": "role", "job_id": None}
    assert (robot["detection"]["role"], robot["detection"]["rule"]) == ("unsure", None)
    assert [(e["event"], e["robot"]["state"]) for e in events.take()][-1] == ("changed", "needs_setup")

    _ok(server, "PATCH", f"/v0/robots/{LOC_ID}", {"role": "leader"})
    with hold(device):
        status, error = _error(server, "POST", f"/v0/robots/{LOC_ID}/calibrate", {})
        assert (status, error["code"], error["info"]) == (409, "port_busy", {"robot_id": LOC_ID})
    assert _ok(server, "GET", "/v0/jobs")["jobs"] == []

    status, error = _error(server, "POST", f"/v0/robots/{LOC_ID}/calibrate", {})
    assert (status, error["code"]) == (409, "driver_missing")
    assert world.families == ["hf_so101"]
    assert _robot(server, LOC_ID)["type"] == "hf_so101_leader"
    assert all(port.fd is None for port in prober.ports)


def test_a_board_with_a_serial_number_is_never_probed_before_a_calibration(
    world: World, located_arm: tuple[EngineServer, FakeProber, str],
) -> None:
    server, prober, device = located_arm
    store = server.robots.store
    store.put(_usb_robot(port=device))                          # usb-<serial>: the board says who it is
    server.robots.set_connected(USB_ID, True)
    prober.boards[device] = leader()
    status, error = _error(server, "POST", f"/v0/robots/{USB_ID}/calibrate", {})
    assert (status, error["code"]) == (409, "driver_missing")
    assert prober.total() == 0


RIGHT_SERIAL = "5A7A017927"
SET_ID = f"usb-set-{SERIAL}"
LEFT_PORT, RIGHT_PORT = "/dev/cu.usbmodem5B3D0502141", "/dev/cu.usbmodem5A7A0179271"


@pytest.fixture
def real_set(world: World, monkeypatch: pytest.MonkeyPatch) -> Iterator[EngineServer]:
    past_the_interlock(monkeypatch)
    monkeypatch.setattr("monorobot.serve.server.switches",
                        types.SimpleNamespace(sim_only=lambda: False, usb_watch_enabled=lambda: False))
    RobotStore().put(StoredRobot(
        id=SET_ID, type="hf_so101_bimanual", name="Pair", via="usb", role_source="type",
        devices=[
            {"setting": "left_port", "port": LEFT_PORT, "calibration_id": "my-left-arm",
             "usb": {"serial_number": SERIAL, "vid": "1a86", "pid": "55d3", "location": "20-1.2"}},
            {"setting": "right_port", "port": RIGHT_PORT, "calibration_id": f"usb-{RIGHT_SERIAL}",
             "usb": {"serial_number": RIGHT_SERIAL, "vid": "1a86", "pid": "55d3", "location": "20-1.3"}},
        ],
        added_at=START, last_seen_at=START, state_since=START,
    ))
    RobotStore().put(_usb_robot(id="usb-SINGLE", usb={"serial_number": "SINGLE", "location": "20-1.5"}))
    for server in _engine(world):
        server.robots.set_connected(SET_ID, True)
        server.robots.set_connected("usb-SINGLE", True)
        server.robots.refresh()
        yield server


def test_the_device_rules_of_calibrate(world: World, real_set: EngineServer) -> None:
    for robot_id, body in (
        (SET_ID, {}),                                    # a set says which arm
        (SET_ID, {"device": "middle_port"}),
        (SET_ID, {"device": 1}),
        ("usb-SINGLE", {"device": "left_port"}),         # one board: no device
    ):
        status, error = _error(real_set, "POST", f"/v0/robots/{robot_id}/calibrate", body)
        assert (status, error["code"]) == (400, "bad_request"), (robot_id, body)
    real_set.robots.set_connected(SET_ID, False, "right_port")
    status, error = _error(real_set, "POST", f"/v0/robots/{SET_ID}/calibrate", {"device": "right_port"})
    assert (status, error["code"], error["info"]) == (
        409, "robot_offline", {"robot_id": SET_ID, "setting": "right_port"})
    real_set.robots.set_connected(SET_ID, True)
    real_set.robots.set_busy(SET_ID, True, "left_port")
    status, error = _error(real_set, "POST", f"/v0/robots/{SET_ID}/calibrate", {"device": "left_port"})
    assert (status, error["code"], error["info"]) == (409, "port_busy", {"robot_id": SET_ID, "setting": "left_port"})
    real_set.robots.set_busy(SET_ID, False)
    real_set.robots.store.update(SET_ID, state="holding")
    status, error = _error(real_set, "POST", f"/v0/robots/{SET_ID}/calibrate", {"device": "left_port"})
    assert (status, error["code"]) == (409, "robot_holding")             # its motors would go limp
    assert world.families == []
    assert _ok(real_set, "GET", "/v0/jobs")["jobs"] == []


def test_the_check_before_a_sets_arm_is_calibrated_words_its_refusals_as_the_job_does(
    world: World, real_set: EngineServer, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from monorobot.detect.access import AccessFix

    monkeypatch.setattr("monorobot.serve.robots.access_fix",
                        lambda device=None, **_: AccessFix("dialout", f"sudo usermod -aG uucp $USER # {device}"))
    named = {"robot_id": SET_ID, "setting": "right_port"}
    real_set.robots.set_connected(SET_ID, False, "right_port")
    status, error = _error(real_set, "POST", f"/v0/robots/{SET_ID}/calibrate", {"device": "right_port"})
    assert (status, error["code"], error["message"], error["info"]) == (
        409, "robot_offline", "Pair, right arm is offline. Plug it in and switch on its power.", named)
    real_set.robots.set_connected(SET_ID, True)
    real_set.robots.set_denied(SET_ID, True, "right_port")
    real_set.robots.refresh(SET_ID)
    status, error = _error(real_set, "POST", f"/v0/robots/{SET_ID}/calibrate", {"device": "right_port"})
    assert (status, error["code"], error["message"], error["info"]) == (
        409, "port_denied", "Your account isn't allowed to use Pair, right arm's USB port.",
        {**named, "fix": "dialout", "command": f"sudo usermod -aG uucp $USER # {RIGHT_PORT}"})
    assert world.families == []
    assert _ok(real_set, "GET", "/v0/jobs")["jobs"] == []


def test_a_sets_arm_is_calibrated_as_the_single_arm_it_is(
    world: World, real_set: EngineServer, tmp_path: Path,
) -> None:
    helper = Helper(tmp_path, "normal")
    world.python = helper.path
    job = _ok(real_set, "POST", f"/v0/robots/{SET_ID}/calibrate", {"device": "left_port"}, status=202)["job"]
    assert job["target"] == SET_ID
    assert _robot(real_set, SET_ID)["state"] == "calibrating"
    _confirm(real_set, _waiting(real_set, job["id"], "middle"))
    _confirm(real_set, _until(real_set, job["id"], lambda j: j["confirmation"] is not None
                              and j["confirmation"]["step"] == "range" and j["confirmation"]["live"] is not None))
    world.clock[0] = START + 5_000
    _confirm(real_set, _waiting(real_set, job["id"], "rest"))
    done = _ended(real_set, job["id"])
    assert done["state"] == "done", done
    assert done["result"] == {"robot_id": SET_ID, "device": "left_port", "calibrated_at": START + 5_000}
    assert helper.seen()["argv"] == [
        "-P", "-m", "monorobot", "robot", "calibrate-session",
        "--type", "hf_so101_follower", "--port", LEFT_PORT, "--robot-id", "my-left-arm",
    ]
    robot = _robot(real_set, SET_ID)
    assert [d["calibration"]["state"] for d in robot["devices"]] == ["calibrated", "default"]
    assert RobotStore().get(SET_ID).rest_pose_deg is None                 # a set keeps no rest pose of its own
    assert world.families == ["hf_so101"]


@pytest.mark.parametrize(("mode", "code", "message", "more"), [
    ("denied", "port_denied", "Your account isn't allowed to use Pair, right arm's USB port.",
     {"fix": "dialout", "command": f"sudo usermod -aG uucp $USER # {RIGHT_PORT}"}),
    ("busy", "port_busy", "Another program is using this USB port.", {}),
    ("silent", "robot_offline", "Pair, right arm is offline. Plug it in and switch on its power.", {}),
    ("holding", "robot_holding", "Lower and release Pair first.", {}),
])
def test_a_sets_arm_that_fails_in_its_session_is_named_and_gets_the_fix_for_its_own_port(
    mode: str, code: str, message: str, more: dict[str, Any], world: World, real_set: EngineServer, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fix for a refused port depends on the device (the group that owns it on Linux), so it names the arm's
    own port."""

    from monorobot.detect.access import AccessFix

    monkeypatch.setattr("monorobot.serve.robots.access_fix",
                        lambda device=None, **_: AccessFix("dialout", f"sudo usermod -aG uucp $USER # {device}"))
    world.python = Helper(tmp_path, mode).path
    job = _ok(real_set, "POST", f"/v0/robots/{SET_ID}/calibrate", {"device": "right_port"}, status=202)["job"]
    failed = _ended(real_set, job["id"])
    assert (failed["state"], failed["step"]) == ("failed", "connect"), failed
    error = failed["error"]
    assert (error["code"], error["message"]) == (code, message)
    assert error["info"] == {"robot_id": SET_ID, "setting": "right_port", **more}
    stored = RobotStore().get(SET_ID)
    assert stored is not None and stored.state == ("holding" if mode == "holding" else "rest")
    assert _robot(real_set, SET_ID)["state"] == ("holding" if mode == "holding" else "ready")


@pytest.mark.parametrize(("mode", "said"), [
    ("crash", "the calibration helper ended (exit code 2)"),
    ("mute", "the calibration helper did not answer in 1 s"),
])
def test_a_sets_arm_whose_helper_fails_by_itself_is_named_too(
    mode: str, said: str, world: World, real_set: EngineServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("monorobot.serve.calibrate.CONNECT_TIMEOUT_S", 1.0)
    world.python = Helper(tmp_path, mode).path
    job = _ok(real_set, "POST", f"/v0/robots/{SET_ID}/calibrate", {"device": "right_port"}, status=202)["job"]
    failed = _ended(real_set, job["id"])
    assert (failed["state"], failed["step"]) == ("failed", "connect"), failed
    error = failed["error"]
    assert (error["code"], error["message"]) == ("internal", "Something went wrong in the engine.")
    assert error["detail"].startswith(f"CalibrationFailed: the right arm: {said}"), error["detail"]
    assert error["info"] == {"robot_id": SET_ID, "setting": "right_port"}
    stored = RobotStore().get(SET_ID)
    assert stored is not None and stored.state == "rest"
    assert _robot(real_set, SET_ID)["state"] == "ready"

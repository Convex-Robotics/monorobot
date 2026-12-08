"""Simulated robots in serve: add, unplug and plug, forget, and the state file shared with the arm's adapter."""

from __future__ import annotations

import http.client
import json
import os
import stat
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from monorobot import switches
from monorobot.detect.store import RobotStore, StoredRobot
from monorobot.hal.adapters.sim_so101 import SimSO101FollowerAdapter, SimSO101LeaderAdapter, _state
from monorobot.serve.deps import ServeDeps
from monorobot.serve.events import EventBus
from monorobot.serve.robots import RobotsService
from monorobot.serve.server import EngineServer
from monorobot.serve.sim import SimService

pytestmark = [pytest.mark.integration, pytest.mark.timeout(60)]

START = 1_791_800_000_000
ROBOT_KEYS = [
    "id", "type", "name", "via", "port", "host", "net_port", "usb", "calibration", "cameras", "role_source",
    "detection", "added_at", "last_seen_at", "connected", "runnable", "state", "state_since", "kept", "run_id",
    "job_id", "setup", "hold_unknown", "at_rest", "devices",
]
STATE_KEYS = ["schema", "type", "joints_deg", "gripper", "torque", "held", "connected", "calibrated_at", "updated_at"]
REST_DEG = [0.0, -98.0, 94.0, -94.0, 0.0]     # the real follower's REST_POSE_DEG; the joints it doesn't name at 0
FOLLOWER = {"via": "sim", "type": "sim_so101_follower"}
LEADER = {"via": "sim", "type": "sim_so101_leader"}


def _never(*_args: Any, **_kwargs: Any) -> Any:
    raise AssertionError("a simulated robot reached for a port or the network")


class World:
    def __init__(self) -> None:
        self.clock = [START]

    def deps(self) -> ServeDeps:
        return ServeDeps(
            clock_ms=lambda: self.clock[0], comports=_never, open_serial=_never, tcp_connect=_never,
            camera_names=lambda fresh=False: [], camera_scan=lambda **_: [],
        )


@pytest.fixture
def world() -> World:
    assert switches.sim_only()
    return World()


def _serve(deps: ServeDeps) -> Iterator[EngineServer]:
    server = EngineServer(deps=deps)
    server.start()
    try:
        yield server
    finally:
        server.stop()


@pytest.fixture
def engine(world: World) -> Iterator[EngineServer]:
    yield from _serve(world.deps())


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


def _ok(server: EngineServer, method: str, path: str, body: Any = None) -> Any:
    status, answer = _call(server, method, path, body)
    assert status == 200, answer
    return answer


def _error(server: EngineServer, method: str, path: str, body: Any = None) -> tuple[int, dict[str, Any]]:
    status, answer = _call(server, method, path, body)
    assert list(answer) == ["error"], answer
    return status, answer["error"]


def _add(server: EngineServer, body: dict[str, Any]) -> dict[str, Any]:
    return _ok(server, "POST", "/v0/robots", body)["robot"]


def _simulate(server: EngineServer, robot_id: str, event: str) -> dict[str, Any]:
    return _ok(server, "POST", f"/v0/robots/{robot_id}/simulate", {"event": event})["robot"]


def _robots(server: EngineServer) -> dict[str, dict[str, Any]]:
    return {r["id"]: r for r in _ok(server, "GET", "/v0/robots")["robots"]}


def _file(robot_id: str) -> dict[str, Any]:
    return json.loads(_state.state_path(robot_id).read_text())


def _wait(condition: Callable[[], bool], timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "condition not met in time"
        time.sleep(0.01)


class Events:
    def __init__(self, server: EngineServer) -> None:
        self.sub, _, _ = server.bus.subscribe(topics=("robots",))

    def take(self) -> list[tuple[str, str]]:
        out = []
        while (event := self.sub.next(timeout=0.05)) is not None:
            out.append((event.data["event"], event.data["robot"]["id"]))
        return out


def test_a_simulated_pair_is_added_with_the_next_free_numbers(engine: EngineServer) -> None:
    events = Events(engine)
    answer = _ok(engine, "POST", "/v0/robots", {**FOLLOWER, "name": None})
    assert list(answer) == ["robot", "probe"] and answer["probe"] is None
    follower = answer["robot"]
    assert list(follower) == ROBOT_KEYS
    assert follower == {
        "id": "sim-follower-1", "type": "sim_so101_follower", "name": "SO-101 follower", "via": "sim",
        "port": None, "host": None, "net_port": None, "usb": None,
        "calibration": {"id": "sim-follower-1", "state": "default", "at": None},
        "cameras": [], "role_source": "type", "detection": None,
        "added_at": START, "last_seen_at": START, "connected": True, "runnable": True,
        "state": "ready", "state_since": START, "kept": False, "run_id": None, "job_id": None, "setup": None,
        "hold_unknown": None, "at_rest": False, "devices": None,
    }
    leader = _add(engine, LEADER)
    assert (leader["id"], leader["type"], leader["name"], leader["state"]) == (
        "sim-leader-1", "sim_so101_leader", "SO-101 leader", "ready",
    )
    second = _add(engine, {**FOLLOWER, "name": "  Bench arm  "})
    assert (second["id"], second["name"]) == ("sim-follower-2", "Bench arm")
    assert events.take() == [("found", "sim-follower-1"), ("found", "sim-leader-1"), ("found", "sim-follower-2")]
    assert list(_robots(engine)) == ["sim-follower-1", "sim-leader-1", "sim-follower-2"]
    assert _ok(engine, "GET", "/v0/ports") == {"ports": []}

    saved = json.loads(engine.robots.store.path.read_text())["robots"][0]
    assert {k: saved[k] for k in ("id", "via", "usb", "port", "host", "calibration_id", "role_source", "state")} == {
        "id": "sim-follower-1", "via": "sim", "usb": None, "port": None, "host": None,
        "calibration_id": "sim-follower-1", "role_source": "type", "state": "rest",
    }


def test_a_new_arm_gets_its_own_state_file(engine: EngineServer) -> None:
    _add(engine, FOLLOWER)
    _add(engine, LEADER)
    path = _state.state_path("sim-follower-1")
    state = _file("sim-follower-1")
    assert list(state) == STATE_KEYS
    assert {k: v for k, v in state.items() if k != "updated_at"} == {
        "schema": "monorobot-sim/1", "type": "sim_so101_follower", "joints_deg": REST_DEG, "gripper": 0.0,
        "torque": "off", "held": False, "connected": True, "calibrated_at": None,
    }
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert _state.lock_path(path).exists()
    assert _file("sim-leader-1")["type"] == "sim_so101_leader"


def test_adding_refusals(engine: EngineServer) -> None:
    for body in (
        {"via": "sim"},
        {"via": "sim", "type": "nope"},
        {"via": "sim", "type": "hf_so101_follower"},
        {"via": "sim", "type": "sim_so101_follower", "name": ""},
        {"via": "sim", "type": "sim_so101_follower", "name": "x" * 41},
        {"via": "sim", "type": "sim_so101_follower", "name": "a\nb"},
    ):
        status, error = _error(engine, "POST", "/v0/robots", body)
        assert (status, error["code"]) == (400, "bad_request"), body
    assert _robots(engine) == {}
    assert not list(_state.default_state_dir().glob("*.json"))


def test_forgetting_frees_the_number_and_removes_the_state_file(engine: EngineServer) -> None:
    _add(engine, FOLLOWER)
    _add(engine, FOLLOWER)
    path = _state.state_path("sim-follower-1")
    _state.update_state(path, {"calibrated_at": START + 5})        # as a calibration does
    assert _robots(engine)["sim-follower-1"]["calibration"]["state"] == "calibrated"
    events = Events(engine)
    assert _ok(engine, "DELETE", "/v0/robots/sim-follower-1", {}) == {"removed": "sim-follower-1"}
    assert events.take() == [("removed", "sim-follower-1")]
    assert not path.exists() and not _state.lock_path(path).exists()
    assert _state.state_path("sim-follower-2").exists()

    again = _add(engine, FOLLOWER)
    assert (again["id"], again["calibration"]["state"]) == ("sim-follower-1", "default")
    assert _file("sim-follower-1")["calibrated_at"] is None
    assert list(_robots(engine)) == ["sim-follower-2", "sim-follower-1"]


def test_a_state_file_left_behind_does_not_carry_over(engine: EngineServer) -> None:
    path = _state.state_path("sim-follower-1")
    _state.update_state(path, {"joints_deg": [10, 0, 0, 0, 0], "torque": "on", "held": True,
                               "connected": False, "calibrated_at": START, "made_by": "an older engine"})
    robot = _add(engine, FOLLOWER)
    assert (robot["id"], robot["connected"], robot["calibration"]["state"]) == ("sim-follower-1", True, "default")
    state = _file("sim-follower-1")
    assert (state["joints_deg"], state["torque"], state["held"], state["calibrated_at"]) == (
        REST_DEG, "off", False, None,
    )
    assert "made_by" not in state


def test_a_held_simulated_arm_is_lowered_before_it_is_forgotten(engine: EngineServer) -> None:
    _add(engine, FOLLOWER)
    engine.robots.store.update("sim-follower-1", state="holding")
    assert _robots(engine)["sim-follower-1"]["state"] == "holding"
    status, error = _error(engine, "DELETE", "/v0/robots/sim-follower-1")
    assert (status, error["code"]) == (409, "robot_holding")
    assert _state.state_path("sim-follower-1").exists()
    _simulate(engine, "sim-follower-1", "unplug")
    assert _ok(engine, "DELETE", "/v0/robots/sim-follower-1") == {"removed": "sim-follower-1"}
    assert not _state.state_path("sim-follower-1").exists()


def test_unplug_and_plug(world: World, engine: EngineServer) -> None:
    _add(engine, FOLLOWER)
    _add(engine, LEADER)
    lost: list[str] = []
    engine.robots.on_lost(lost.append)
    events = Events(engine)

    world.clock[0] += 5_000
    leader = _simulate(engine, "sim-leader-1", "unplug")
    assert list(leader) == ROBOT_KEYS
    assert (leader["connected"], leader["state"], leader["last_seen_at"], leader["state_since"]) == (
        False, "offline", START + 5_000, START + 5_000,
    )
    assert events.take() == [("lost", "sim-leader-1")]
    assert lost == ["sim-leader-1"]
    assert _file("sim-leader-1")["connected"] is False
    robots = _robots(engine)
    assert (robots["sim-leader-1"]["state"], robots["sim-follower-1"]["state"]) == ("offline", "ready")
    assert engine.robots.refresh() == []

    assert _simulate(engine, "sim-leader-1", "unplug") == leader
    assert (events.take(), lost) == ([], ["sim-leader-1"])

    world.clock[0] += 5_000
    leader = _simulate(engine, "sim-leader-1", "plug")
    assert (leader["connected"], leader["state"], leader["last_seen_at"]) == (True, "ready", START + 10_000)
    assert events.take() == [("found", "sim-leader-1")]
    assert lost == ["sim-leader-1"]
    assert _file("sim-leader-1")["connected"] is True
    assert _simulate(engine, "sim-leader-1", "plug") == leader
    assert events.take() == []


def test_an_arm_with_no_state_file_can_be_unplugged(engine: EngineServer) -> None:
    _add(engine, FOLLOWER)
    _state.state_path("sim-follower-1").unlink()
    assert _robots(engine)["sim-follower-1"]["connected"] is True      # no file: plugged in
    assert _simulate(engine, "sim-follower-1", "unplug")["state"] == "offline"
    state = _file("sim-follower-1")
    assert (state["connected"], state["joints_deg"], state["torque"]) == (False, REST_DEG, "off")


def test_simulate_refusals(engine: EngineServer) -> None:
    engine.robots.store.put(StoredRobot(
        id="usb-5B3D050214", type="hf_so101_follower", name="Lefty", via="usb",
        usb={"serial_number": "5B3D050214", "vid": "1a86", "pid": "55d3", "location": "20-1.2"},
        port="/dev/cu.usbmodem5B3D0502141",
    ))
    engine.robots.store.put(StoredRobot(id="net-pepper-local", type="softbank_pepper", name="Pepper",
                                        via="address", host="pepper.local"))
    for robot_id in ("usb-5B3D050214", "net-pepper-local"):
        status, error = _error(engine, "POST", f"/v0/robots/{robot_id}/simulate", {"event": "unplug"})
        assert (status, error["code"]) == (409, "not_simulated"), robot_id
    status, error = _error(engine, "POST", "/v0/robots/sim-follower-9/simulate", {"event": "unplug"})
    assert (status, error["code"]) == (404, "robot_unknown")

    _add(engine, FOLLOWER)
    for body in ({}, {"event": "yank"}, {"event": 1}, {"event": "Unplug"}):
        status, error = _error(engine, "POST", "/v0/robots/sim-follower-1/simulate", body)
        assert (status, error["code"]) == (400, "bad_request"), body
    assert _robots(engine)["sim-follower-1"]["connected"] is True


def test_health_says_sim_and_the_interlock_stays_on(engine: EngineServer) -> None:
    health = _ok(engine, "GET", "/v0/health")
    assert health["sim_only"] is True
    words = health["capabilities"]
    assert words.index("robots") < words.index("cameras") < words.index("sim")


def test_a_restart_keeps_the_arms_and_their_plug(world: World) -> None:
    for server in _serve(world.deps()):
        _add(server, FOLLOWER)
        _add(server, LEADER)
        _simulate(server, "sim-leader-1", "unplug")
    for server in _serve(world.deps()):
        robots = _robots(server)
        assert (robots["sim-follower-1"]["state"], robots["sim-leader-1"]["state"]) == ("ready", "offline")
        assert _simulate(server, "sim-leader-1", "plug")["state"] == "ready"
        assert _add(server, FOLLOWER)["id"] == "sim-follower-2"


def test_the_live_state_follows_the_file(engine: EngineServer) -> None:
    _add(engine, FOLLOWER)
    events = Events(engine)
    _state.update_state(_state.state_path("sim-follower-1"), {"calibrated_at": START + 7})
    assert _robots(engine)["sim-follower-1"]["calibration"] == {
        "id": "sim-follower-1", "state": "calibrated", "at": START + 7,
    }
    engine.robots.refresh()            # what the ticker does every second (it may have done it already)
    assert events.take() == [("changed", "sim-follower-1")]


def test_the_state_file_is_read_again_when_it_changes_or_after_a_second(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [100.0]
    robots = RobotsService(EventBus(), RobotStore())
    robots.sim = SimService(robots, monotonic=lambda: now[0])
    robots.sim.add("sim_so101_follower")
    reads: list[Path] = []
    read_state = _state.read_state

    def counting(path: Path) -> dict[str, Any] | None:
        reads.append(path)
        return read_state(path)

    monkeypatch.setattr(_state, "read_state", counting)
    assert robots.payload("sim-follower-1")["connected"] is True
    assert robots.payload("sim-follower-1")["connected"] is True
    assert reads == []                                      # read once when it was added, cached since
    now[0] += 1.0
    robots.payload("sim-follower-1")
    assert len(reads) == 1
    robots.payload("sim-follower-1")
    assert len(reads) == 1
    _state.update_state(_state.state_path("sim-follower-1"), {"connected": False})
    reads.clear()                                           # update_state reads the file too
    assert robots.payload("sim-follower-1")["state"] == "offline"
    assert len(reads) == 1
    robots.sim.state("sim-follower-1")["connected"] = True     # a copy: the cache is not changed through it
    assert robots.payload("sim-follower-1")["connected"] is False


def test_an_arm_in_use_sees_the_unplug_and_its_writes_keep_serves_fields(engine: EngineServer) -> None:
    _add(engine, FOLLOWER)
    arm = SimSO101FollowerAdapter("sim-follower-1", time_scale=20.0)
    try:
        assert arm.connect()
        assert np.allclose(np.degrees(arm.get_joint_positions()), REST_DEG)
        assert (_file("sim-follower-1")["torque"], _file("sim-follower-1")["connected"]) == ("on", True)

        assert _simulate(engine, "sim-follower-1", "unplug")["state"] == "offline"
        _wait(lambda: not arm.is_connected(), timeout=3.0)
        with pytest.raises(RuntimeError, match="not connected"):
            arm.get_joint_positions()
        written = _file("sim-follower-1")["updated_at"]
        _wait(lambda: _file("sim-follower-1")["updated_at"] != written, timeout=5.0)
        state = _file("sim-follower-1")
        assert (state["connected"], state["torque"], state["type"]) == (False, "on", "sim_so101_follower")
    finally:
        arm.disconnect()
    assert _file("sim-follower-1")["connected"] is False
    assert _robots(engine)["sim-follower-1"]["state"] == "offline"
    assert SimSO101FollowerAdapter("sim-follower-1", time_scale=20.0).connect() is False

    assert _simulate(engine, "sim-follower-1", "plug")["state"] == "ready"
    again = SimSO101FollowerAdapter("sim-follower-1", time_scale=20.0, on_exit="hold")
    try:
        assert again.connect()
        assert np.allclose(np.degrees(again.get_joint_positions()), REST_DEG)
    finally:
        again.disconnect()
    assert _file("sim-follower-1")["connected"] is True


def test_a_leader_in_use_sees_the_unplug(engine: EngineServer) -> None:
    _add(engine, LEADER)
    arm = SimSO101LeaderAdapter("sim-leader-1", time_scale=20.0)
    try:
        assert arm.connect()
        _simulate(engine, "sim-leader-1", "unplug")
        _wait(lambda: not arm.is_connected(), timeout=3.0)
        with pytest.raises(RuntimeError, match="not connected"):
            arm.get_joint_positions()
    finally:
        arm.disconnect()
    assert _file("sim-leader-1")["connected"] is False

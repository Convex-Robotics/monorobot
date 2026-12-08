"""The robot routes over HTTP: robot types, ports, probe, add, edit, forget and scan."""

from __future__ import annotations

import http.client
import json
import socket
import sys
import threading
import time
import types
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from monorobot import switches
from monorobot.detect.access import access_fix
from monorobot.detect.serial_open import PortGone
from monorobot.detect.store import RobotStore, StoredRobot
from monorobot.detect.types import ROBOT_TYPES
from monorobot.devices.camera_names import CameraName
from monorobot.packaging.envs import AppEnv
from monorobot.serve.api import ApiError
from monorobot.serve.deps import ServeDeps
from monorobot.serve.robots import RobotActivity
from monorobot.serve.server import EngineServer
from tests.unit.feetech_fakes import follower, leader
from tests.unit.usb_fakes import (
    CH340,
    FTDI,
    FakeComports,
    FakeProber,
    allow,
    arm_device,
    can_be_denied,
    deny,
    hold,
    past_the_interlock,
)

pytestmark = pytest.mark.integration

START = 1_791_800_000_000
DRIVER_READY = AppEnv("ready", key="0123456789ab", built_at=START)
SERIAL = "5B3D050214"
DEVICE_NAME = "cu.usbmodem5B3D0502141"
ROBOT_KEYS = [
    "id", "type", "name", "via", "port", "host", "net_port", "usb", "calibration", "cameras", "role_source",
    "detection", "added_at", "last_seen_at", "connected", "runnable", "state", "state_since", "kept", "run_id",
    "job_id", "setup", "hold_unknown", "at_rest", "devices",
]
TYPE_KEYS = [
    "slug", "name", "model", "maker", "kind", "role", "family", "extra", "macos", "linux", "works_on_this_os",
    "connect", "add_by_hand", "simulated", "stands_in_for", "stop_effect", "capabilities", "joints", "usb_ids",
    "default_net_port", "machines", "runs_on", "preview", "device_kwargs", "lower",
]
REALSENSE = CameraName(name="Intel RealSense D435i", model_id="UVC Camera VendorID_32902 ProductID_2874",
                       unique_id="0x1420000080860b3a", vid="8086", pid="0b3a", kind="realsense")


class FakeRuns:
    def __init__(self) -> None:
        self.activity: dict[str, RobotActivity] = {}

    def robot_activity(self, robot_id: str) -> RobotActivity | None:
        return self.activity.get(robot_id)


class Connects:
    def __init__(self) -> None:
        self.calls: list[tuple[str, int, float]] = []

    def __call__(self, host: str, port: int, timeout: float) -> None:
        self.calls.append((host, port, timeout))
        target = "127.0.0.1" if host in ("127.0.0.1", "localhost") else "192.0.2.1"
        if target != "127.0.0.1":
            raise OSError("no route to host")
        with socket.create_connection((target, port), timeout=timeout):
            pass


class World:
    def __init__(self, folder: Path) -> None:
        self.clock = [START]
        self.comports = FakeComports(folder)
        self.prober = FakeProber()
        self.connects = Connects()
        self.names: list[CameraName] = [REALSENSE]

    def deps(self) -> ServeDeps:
        return ServeDeps(
            clock_ms=lambda: self.clock[0], comports=self.comports, open_serial=self.prober.open_serial,
            tcp_connect=self.connects, camera_names=lambda fresh=False: list(self.names),
            camera_scan=lambda **_: [], driver_env=lambda family: DRIVER_READY,
        )

    def plug(self, name: str = DEVICE_NAME, servos: Any = None, *, serial: str | None = SERIAL, **kwargs: Any) -> str:
        info = self.comports.plug(name, serial=serial, **kwargs)
        self.prober.boards[info.device] = follower() if servos is None else servos
        return info.device

    def opens(self) -> int:
        return len(self.prober.ports)


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> World:
    monkeypatch.setenv("HF_LEROBOT_CALIBRATION", str(tmp_path / "calibration"))
    folder = tmp_path / "dev"
    folder.mkdir()
    return World(folder)


def _serve(deps: ServeDeps) -> Iterator[EngineServer]:
    server = EngineServer(deps=deps)
    server.start()
    try:
        yield server
    finally:
        server.stop()


@pytest.fixture
def sim_engine(world: World) -> Iterator[EngineServer]:
    """Serve with MONOROBOT_SIM_ONLY=1, as every harness runs it."""
    yield from _serve(world.deps())


@pytest.fixture
def engine(world: World, monkeypatch: pytest.MonkeyPatch) -> Iterator[EngineServer]:
    past_the_interlock(monkeypatch)
    monkeypatch.setattr("monorobot.serve.server.switches",
                        types.SimpleNamespace(sim_only=lambda: False, usb_watch_enabled=lambda: False))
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


def _ok(server: EngineServer, method: str, path: str, body: Any = None, status: int = 200) -> Any:
    got, answer = _call(server, method, path, body)
    assert got == status, answer
    return answer


def _error(server: EngineServer, method: str, path: str, body: Any = None) -> tuple[int, dict[str, Any]]:
    status, answer = _call(server, method, path, body)
    assert list(answer) == ["error"], answer
    return status, answer["error"]


def _wait(server: EngineServer, job_id: str, timeout: float = 15.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while True:
        job = _ok(server, "GET", f"/v0/jobs/{job_id}")["job"]
        if job["state"] in ("done", "failed", "cancelled"):
            return job
        assert time.monotonic() < deadline, f"the job is still {job['state']}"
        time.sleep(0.02)


class Events:
    def __init__(self, server: EngineServer) -> None:
        self.sub, _, _ = server.bus.subscribe(topics=("robots",))

    def take(self) -> list[tuple[str, str]]:
        out = []
        while (event := self.sub.next(timeout=0.05)) is not None:
            out.append((event.data["event"], event.data["robot"]["id"]))
        return out


def _usb_robot(device: str, **changes: Any) -> StoredRobot:
    fields: dict[str, Any] = dict(
        id=f"usb-{SERIAL}", type="hf_so101_follower", name="Lefty", via="usb",
        usb={"serial_number": SERIAL, "vid": "1a86", "pid": "55d3", "location": "20-1.2"},
        port=device, role_source="probe", added_at=START - 10_000, last_seen_at=START - 5_000,
    )
    fields.update(changes)
    return StoredRobot(**fields)


def test_robot_types_are_listed_with_names_people_read(sim_engine: EngineServer) -> None:
    types_ = _ok(sim_engine, "GET", "/v0/robot-types")["types"]
    assert len(types_) == len(ROBOT_TYPES)
    assert [t["slug"] for t in types_] == list(ROBOT_TYPES)
    assert all(list(t) == TYPE_KEYS for t in types_)
    slugs = set(ROBOT_TYPES)
    assert not any(slug in t["name"] for t in types_ for slug in slugs)
    follower_type = types_[0]
    assert (follower_type["name"], follower_type["add_by_hand"], follower_type["usb_ids"]) == (
        "SO-101 follower", ["usb"], ["1a86:55d3", "1a86:7523"],
    )
    health = _ok(sim_engine, "GET", "/v0/health")
    assert health["sim_only"] is True
    assert health["capabilities"].index("robots") < health["capabilities"].index("cameras")


def test_sim_only_lists_no_port_and_opens_none(world: World, sim_engine: EngineServer) -> None:
    device = world.plug()
    assert switches.sim_only()
    assert _ok(sim_engine, "GET", "/v0/ports") == {"ports": []}

    status, error = _error(sim_engine, "POST", "/v0/robots/probe", {"port": device})
    assert (status, error["code"], error["detail"]) == (409, "robot_not_runnable", "sim only")
    assert "info" not in error
    for body in (
        {"via": "usb", "port": device, "type": "hf_so101_follower"},
        {"via": "usb", "port": device, "type": "hf_so101_follower", "force": True},
        {"via": "address", "host": "127.0.0.1", "type": "softbank_pepper"},
        {"via": "robot_computer", "host": "127.0.0.1"},
    ):
        status, error = _error(sim_engine, "POST", "/v0/robots", body)
        assert (status, error["code"], error["detail"]) == (409, "robot_not_runnable", "sim only"), body
        assert "info" not in error, body

    job = _wait(sim_engine, _ok(sim_engine, "POST", "/v0/robots/scan", {}, status=202)["job"]["id"])
    assert (job["state"], job["result"]) == ("done", {"found": [], "lost": [], "changed": []})
    assert not sim_engine.usb_watcher.running
    assert (world.comports.calls, world.opens(), world.prober.total(), world.connects.calls) == (0, 0, 0, [])
    assert _ok(sim_engine, "GET", "/v0/robots")["robots"] == []


def test_sim_only_shows_a_saved_usb_follower_offline(world: World) -> None:
    device = world.plug()
    store = RobotStore()
    store.put(_usb_robot(device, role_source="probe"))
    store.put(StoredRobot(id="net-pepper-local", type="softbank_pepper", name="Pepper", via="address",
                          host="pepper.local"))
    for server in _serve(world.deps()):
        robots = {r["id"]: r for r in _ok(server, "GET", "/v0/robots")["robots"]}
        lefty, pepper = robots[f"usb-{SERIAL}"], robots["net-pepper-local"]
        assert (lefty["connected"], lefty["runnable"], lefty["state"]) == (False, False, "offline")
        assert (pepper["connected"], pepper["runnable"], pepper["state"]) == (False, False, "offline")
        renamed = _ok(server, "PATCH", f"/v0/robots/usb-{SERIAL}", {"name": "Still Lefty"})["robot"]
        assert renamed["name"] == "Still Lefty"
        assert _ok(server, "DELETE", "/v0/robots/net-pepper-local") == {"removed": "net-pepper-local"}
    assert (world.comports.calls, world.opens()) == (0, 0)


def test_ports_lists_every_port_with_busy_and_the_saved_robot(world: World, engine: EngineServer) -> None:
    device = world.plug()
    generic = world.comports.plug("cu.usbserial-1410", serial=None, location="20-1.1", ids=CH340).device
    other = world.comports.plug("cu.debug-console", serial=None, location=None, ids=None, description="n/a").device
    ports = _ok(engine, "GET", "/v0/ports")["ports"]
    on_usb = sys.platform == "linux"                # Linux leaves out a port with no USB ids
    assert [p["device"] for p in ports] == sorted([device, generic, *([] if on_usb else [other])])
    by_device = {p["device"]: p for p in ports}
    assert by_device[device] == {
        "device": device, "vid": "1a86", "pid": "55d3", "serial_number": SERIAL, "location": "20-1.2",
        "description": "USB Single Serial", "manufacturer": "", "product": "USB Single Serial",
        "known": {"family": "hf_so101", "auto": True}, "busy": False, "access": "ok", "robot_id": None,
        "setting": None,
    }
    assert by_device[generic]["known"] == {"family": "hf_so101", "auto": False}
    if not on_usb:
        assert (by_device[other]["known"], by_device[other]["vid"]) == (None, None)

    engine.robots.store.put(_usb_robot(device))
    with hold(device), hold(generic):
        ports = {p["device"]: p for p in _ok(engine, "GET", "/v0/ports")["ports"]}
    assert (ports[device]["busy"], ports[device]["robot_id"]) == (True, f"usb-{SERIAL}")
    assert ports[generic]["busy"] is False          # a generic chip is never opened to check
    assert world.opens() == 0


def test_probe_answers_what_the_motors_say(world: World, engine: EngineServer) -> None:
    device = world.plug()
    answer = _ok(engine, "POST", "/v0/robots/probe", {"port": device})
    assert (answer["ok"], answer["role"], answer["type"], answer["rule"], answer["volts"]) == (
        True, "follower", "hf_so101_follower", "volts", 12.1,
    )
    assert [m["id"] for m in answer["motors"]] == [1, 2, 3, 4, 5, 6]
    assert world.opens() == 1 and world.prober.ports[0].closed

    world.prober.boards[device] = leader()
    assert _ok(engine, "POST", "/v0/robots/probe", {"port": device, "type": "hf_so101_follower"})["type"] == (
        "hf_so101_leader"
    )
    world.prober.boards[device] = {}
    answer = _ok(engine, "POST", "/v0/robots/probe", {"port": device})
    assert (answer["ok"], answer["reason"], answer["missing"]) == (False, "no_answer", [1, 2, 3, 4, 5, 6])
    assert _ok(engine, "GET", "/v0/robots")["robots"] == []


def test_probe_of_a_type_without_one_opens_nothing(world: World, engine: EngineServer) -> None:
    device = world.plug("cu.usbserial-AL5D", serial="A9X1", ids=FTDI)
    answer = _ok(engine, "POST", "/v0/robots/probe", {"port": device, "type": "lynxmotion_al5d"})
    assert (answer["ok"], answer["family"], answer["type"]) == (None, "lynxmotion_al5d", "lynxmotion_al5d")
    assert world.opens() == 0


def test_probe_refusals(world: World, engine: EngineServer, tmp_path: Path) -> None:
    device = world.plug()
    assert _error(engine, "POST", "/v0/robots/probe", {"port": device, "type": "nope"})[1]["code"] == "bad_request"
    assert _error(engine, "POST", "/v0/robots/probe", {})[1]["detail"] == "$.port: expected a string"
    status, error = _error(engine, "POST", "/v0/robots/probe", {"port": str(tmp_path / "dev" / "cu.unplugged")})
    assert (status, error["code"]) == (404, "port_gone")
    status, error = _error(engine, "POST", "/v0/robots/probe", {"port": "/etc/passwd"})
    assert (status, error["code"]) == (404, "port_gone")       # only listed ports are ever opened
    with hold(device):
        status, error = _error(engine, "POST", "/v0/robots/probe", {"port": device})
    assert (status, error["code"]) == (409, "port_busy")
    world.prober.errors[device] = PortGone(device, "unplugged")
    status, error = _error(engine, "POST", "/v0/robots/probe", {"port": device})
    assert (status, error["code"]) == (404, "port_gone")
    assert world.opens() == 0


def test_probe_of_a_port_serve_drives_is_busy_and_opens_nothing(world: World, engine: EngineServer) -> None:
    device = world.plug()
    engine.robots.store.put(_usb_robot(device))
    engine.runs = FakeRuns()   # type: ignore[attr-defined]
    engine.runs.activity[f"usb-{SERIAL}"] = RobotActivity(state="running", run_id="r_3f9a1c7be2d4")
    status, error = _error(engine, "POST", "/v0/robots/probe", {"port": device})
    assert (status, error["code"]) == (409, "port_busy")
    assert _ok(engine, "GET", "/v0/ports")["ports"][0]["busy"] is True
    assert world.opens() == 0


def test_add_by_usb_probes_and_saves_with_the_users_type(world: World, engine: EngineServer) -> None:
    events = Events(engine)
    device = world.plug()
    answer = _ok(engine, "POST", "/v0/robots", {"via": "usb", "port": device, "type": "hf_so101_follower",
                                                "name": "  Lefty  "})
    robot, probe = answer["robot"], answer["probe"]
    assert list(answer) == ["robot", "probe"] and list(robot) == ROBOT_KEYS
    assert (robot["id"], robot["type"], robot["name"], robot["via"], robot["port"], robot["role_source"]) == (
        f"usb-{SERIAL}", "hf_so101_follower", "Lefty", "usb", device, "type",
    )
    assert robot["usb"] == {"serial_number": SERIAL, "vid": "1a86", "pid": "55d3", "location": "20-1.2"}
    assert (robot["connected"], robot["runnable"], robot["state"], robot["added_at"]) == (True, True, "ready", START)
    assert robot["detection"] == {
        "usb_id": "1a86:55d3", "port": device, "motors_answered": [1, 2, 3, 4, 5, 6], "missing": [],
        "volts": 12.1, "role": "follower", "rule": "volts",
    }
    assert (probe["ok"], probe["type"]) == (True, "hf_so101_follower")
    assert events.take() == [("found", f"usb-{SERIAL}")]
    assert _ok(engine, "GET", f"/v0/robots/usb-{SERIAL}") == {
        "robot": robot, "history": {"first_seen_at": START, "runs": 0, "run_ms": 0, "clips": 0, "recent": []},
    }
    assert _ok(engine, "GET", "/v0/ports")["ports"][0]["robot_id"] == f"usb-{SERIAL}"

    status, error = _error(engine, "POST", "/v0/robots", {"via": "usb", "port": device, "type": "hf_so101_leader"})
    assert (status, error["code"], error["info"]) == (409, "robot_exists", {"robot_id": f"usb-{SERIAL}"})

    # The watcher leaves a robot whose type the user gave alone.
    engine.usb_watcher.tick()
    world.clock[0] += 1000
    engine.usb_watcher.tick()
    assert engine.usb_watcher.wait_idle(10)
    assert world.prober.total() == 1 and world.opens() == 1


def test_add_by_usb_keeps_the_users_type_when_the_motors_disagree(world: World, engine: EngineServer) -> None:
    device = world.plug(servos=leader())
    robot = _ok(engine, "POST", "/v0/robots", {"via": "usb", "port": device, "type": "hf_so101_follower"})["robot"]
    assert (robot["type"], robot["name"], robot["detection"]["role"]) == (
        "hf_so101_follower", "SO-101 follower", "leader",
    )


def test_a_failed_probe_is_refused_unless_forced(world: World, engine: EngineServer) -> None:
    servos = follower()
    del servos[4]
    device = world.plug(servos=servos)
    body = {"via": "usb", "port": device, "type": "hf_so101_follower"}
    status, error = _error(engine, "POST", "/v0/robots", body)
    assert (status, error["code"], error["info"]) == (
        422, "probe_failed", {"reason": "incomplete", "missing": [4], "models": []},
    )
    other = follower()
    for servo in other.values():
        servo.model = 1060
    world.prober.boards[device] = other
    assert _error(engine, "POST", "/v0/robots", body)[1]["info"] == {
        "reason": "not_so101", "missing": [], "models": [1060],
    }
    assert _ok(engine, "GET", "/v0/robots")["robots"] == []

    world.prober.boards[device] = {}
    answer = _ok(engine, "POST", "/v0/robots", {**body, "force": True})
    assert (answer["probe"]["ok"], answer["probe"]["reason"]) == (False, "no_answer")
    assert answer["robot"]["detection"]["motors_answered"] == []
    assert answer["robot"]["role_source"] == "type"


def test_a_generic_chip_is_probed_when_the_user_adds_it(world: World, engine: EngineServer) -> None:
    device = world.plug("cu.usbserial-1410", serial=None, location="20-1.1", ids=CH340)
    robot = _ok(engine, "POST", "/v0/robots", {"via": "usb", "port": device, "type": "hf_so101_leader"})["robot"]
    assert (robot["id"], robot["type"], robot["detection"]["usb_id"]) == (
        "usb-loc-20-1-1", "hf_so101_leader", "1a86:7523",
    )
    assert world.prober.ports and world.opens() == 1


def test_a_type_without_a_probe_is_saved_unless_the_port_is_held(world: World, engine: EngineServer) -> None:
    device = world.plug("cu.usbserial-AL5D", serial="A9X1", ids=FTDI)
    body = {"via": "usb", "port": device, "type": "lynxmotion_al5d"}
    with hold(device):
        status, error = _error(engine, "POST", "/v0/robots", body)
    assert (status, error["code"]) == (409, "port_busy")
    answer = _ok(engine, "POST", "/v0/robots", body)
    assert answer["probe"] is None
    robot = answer["robot"]
    assert (robot["id"], robot["name"], robot["detection"], robot["calibration"]["state"]) == (
        "usb-A9X1", "AL5D arm", None, "none",
    )
    assert world.opens() == 0


def test_add_by_usb_refusals(world: World, engine: EngineServer, tmp_path: Path) -> None:
    device = world.plug()
    for body, code in (
        ({"via": "usb", "port": device}, "bad_request"),
        ({"via": "usb", "port": device, "type": "nope"}, "bad_request"),
        ({"via": "usb", "port": device, "type": "sim_so101_follower"}, "bad_request"),
        ({"via": "usb", "port": device, "type": "i2rt_yam_pro_follower"}, "bad_request"),
        ({"via": "usb", "port": device, "type": "hf_so101_follower", "name": ""}, "bad_request"),
        ({"via": "usb", "port": device, "type": "hf_so101_follower", "name": "x" * 41}, "bad_request"),
        ({"via": "usb", "port": device, "type": "hf_so101_follower", "name": "a\nb"}, "bad_request"),
        ({"via": "usb", "port": device, "type": "hf_so101_follower", "force": "yes"}, "bad_request"),
        ({"via": "teleport", "type": "hf_so101_follower"}, "bad_request"),
        ({"via": "usb", "port": str(tmp_path / "nothing"), "type": "hf_so101_follower"}, "port_gone"),
    ):
        status, error = _error(engine, "POST", "/v0/robots", body)
        assert error["code"] == code, (body, error)
        assert status == (404 if code == "port_gone" else 400)
    with hold(device):
        assert _error(engine, "POST", "/v0/robots", {"via": "usb", "port": device, "type": "hf_so101_follower"}) == (
            409, {"code": "port_busy", "message": "Another program is using this USB port.",
                  "detail": f"Another program is using {device}."},
        )
    bluetooth = world.comports.plug("cu.Bluetooth", serial=None, location=None, ids=None).device
    status, error = _error(engine, "POST", "/v0/robots", {"via": "usb", "port": bluetooth, "type": "lynxmotion_al5d"})
    # Not a USB board; on Linux not even listed.
    assert (status, error["code"]) == ((404, "port_gone") if sys.platform == "linux" else (400, "bad_request"))
    assert _ok(engine, "GET", "/v0/robots")["robots"] == []


# The port is the test's own pseudo-terminal, set to mode 000 as a root:dialout tty refuses an account
# outside the group.

needs_denial = pytest.mark.skipif(not can_be_denied(), reason="root opens a mode-000 file anyway")


@pytest.fixture(params=["pty", "file"])
def tty(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[str]:
    with arm_device(request.param, tmp_path / "tty") as path:
        yield path


def _plug_tty(world: World, tty: str) -> str:
    world.comports.plug("ttyACM0", serial=SERIAL, location="1-1.2:1.0", device=tty)
    world.prober.boards[tty] = follower()
    return tty


def _denied_answer(error: dict[str, Any], device: str, name: str | None = None) -> None:
    words = f"{name}'s USB port" if name else "this USB port"
    assert error["message"] == f"Your account isn't allowed to use {words}."
    assert "Another program" not in error["message"] + error["detail"]
    fix = access_fix(device).info()
    assert {k: error["info"][k] for k in ("fix", "command")} == fix
    assert fix["fix"] in (("rule", "dialout") if sys.platform.startswith("linux") else ("replug",))


@needs_denial
def test_a_denied_port_is_listed_denied_and_a_probe_or_an_add_says_why(
    world: World, engine: EngineServer, tty: str,
) -> None:
    device = _plug_tty(world, tty)
    deny(device)
    engine.usb_watcher.tick()                   # first seen now: in its first second it isn't denied yet
    assert [(p["access"], p["busy"]) for p in _ok(engine, "GET", "/v0/ports")["ports"]] == [("ok", False)]
    world.clock[0] += 1000
    ports = _ok(engine, "GET", "/v0/ports")["ports"]
    assert [(p["device"], p["access"], p["busy"]) for p in ports] == [(device, "denied", False)]

    status, error = _error(engine, "POST", "/v0/robots/probe", {"port": device})
    assert (status, error["code"]) == (409, "port_denied")
    _denied_answer(error, device)
    assert "robot_id" not in error["info"]
    for body in ({"via": "usb", "port": device, "type": "hf_so101_follower"},
                 {"via": "usb", "port": device, "type": "lynxmotion_al5d"}):
        status, error = _error(engine, "POST", "/v0/robots", body)
        assert (status, error["code"]) == (409, "port_denied"), body
        _denied_answer(error, device)
    assert world.opens() == 0 and _ok(engine, "GET", "/v0/robots")["robots"] == []


@needs_denial
def test_a_robot_on_a_denied_port_needs_setup_for_access_and_is_probed_within_2_s_once_let_in(
    world: World, engine: EngineServer, tty: str,
) -> None:
    device = _plug_tty(world, tty)
    engine.robots.store.put(_usb_robot(device, usb={"serial_number": SERIAL, "vid": "1a86", "pid": "55d3",
                                                    "location": "1-1.2:1.0"}))
    events = Events(engine)
    deny(device)
    engine.usb_watcher.tick()
    robot = _ok(engine, "GET", f"/v0/robots/usb-{SERIAL}")["robot"]
    assert (robot["connected"], robot["state"]) == (True, "ready")
    world.clock[0] += 1000
    engine.usb_watcher.tick()
    robot = _ok(engine, "GET", f"/v0/robots/usb-{SERIAL}")["robot"]
    assert (robot["state"], robot["setup"]) == (
        "needs_setup", {"reason": "access", "job_id": None, **access_fix(device).info()})
    assert world.prober.total() == 0
    for _ in range(3):
        world.clock[0] += 1000
        engine.usb_watcher.tick()
    assert world.prober.total() == 0

    status, error = _error(engine, "POST", f"/v0/robots/usb-{SERIAL}/calibrate", {})
    assert (status, error["code"], error["info"]["robot_id"]) == (409, "port_denied", f"usb-{SERIAL}")
    _denied_answer(error, device, "Lefty")

    allow(device)                                     # the USB rule, or the dialout group
    let_in_at = world.clock[0]
    world.clock[0] += 1000
    engine.usb_watcher.tick()
    assert engine.usb_watcher.wait_idle(10)
    assert world.prober.total() == 1 and world.clock[0] - let_in_at <= 2000
    robot = _ok(engine, "GET", f"/v0/robots/usb-{SERIAL}")["robot"]
    assert (robot["state"], robot["setup"]) == ("ready", None)
    assert ("changed", f"usb-{SERIAL}") in events.take()


def test_a_port_that_refuses_for_its_first_half_second_is_found_with_no_denied_state(
    world: World, engine: EngineServer,
) -> None:
    """pyserial lists a new ttyACM before udev's rule lands: the first refusals are "not ready", never denied."""
    from monorobot.detect.serial_open import port_error

    events = Events(engine)
    device = world.plug("ttyACM0", serial=SERIAL, location="1-1.2:1.0")
    world.prober.errors[device] = port_error(device, PermissionError(13, "Permission denied"))
    engine.usb_watcher.tick()
    world.clock[0] += 500
    engine.usb_watcher.tick()
    assert engine.usb_watcher.wait_idle(10)
    assert world.prober.total() == 1 and _ok(engine, "GET", "/v0/robots")["robots"] == []
    del world.prober.errors[device]                               # udev's rule lands
    world.clock[0] += 500
    engine.usb_watcher.tick()
    assert engine.usb_watcher.wait_idle(10)
    assert world.prober.total() == 2
    robot = _ok(engine, "GET", f"/v0/robots/usb-{SERIAL}")["robot"]
    assert (robot["state"], robot["setup"]) == ("ready", None)
    assert ("found", f"usb-{SERIAL}") in events.take()


@pytest.fixture
def listener() -> Iterator[int]:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    sock.listen(4)
    try:
        yield sock.getsockname()[1]
    finally:
        sock.close()


def _closed_port() -> int:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def test_add_by_address_checks_that_it_answers(world: World, engine: EngineServer, listener: int) -> None:
    events = Events(engine)
    answer = _ok(engine, "POST", "/v0/robots", {"via": "address", "host": "127.0.0.1", "net_port": listener,
                                                "type": "softbank_pepper", "name": None})
    assert list(answer) == ["robot", "probe", "checked"]
    robot = answer["robot"]
    assert (answer["probe"], answer["checked"]) == (None, True)
    assert (robot["id"], robot["via"], robot["host"], robot["net_port"], robot["name"]) == (
        "net-127-0-0-1", "address", "127.0.0.1", listener, "Pepper",
    )
    assert (robot["usb"], robot["port"], robot["runnable"], robot["connected"], robot["detection"]) == (
        None, None, True, True, None,
    )
    assert world.connects.calls == [("127.0.0.1", listener, 1.0)]
    assert events.take() == [("found", "net-127-0-0-1")]
    status, error = _error(engine, "POST", "/v0/robots",
                           {"via": "address", "host": "127.0.0.1", "net_port": listener, "type": "softbank_pepper"})
    assert (status, error["code"], error["info"]) == (409, "robot_exists", {"robot_id": "net-127-0-0-1"})


def test_add_by_address_that_does_not_answer(world: World, engine: EngineServer) -> None:
    port = _closed_port()
    status, error = _error(engine, "POST", "/v0/robots",
                           {"via": "address", "host": "localhost", "net_port": port, "type": "softbank_pepper"})
    assert (status, error["code"]) == (422, "no_answer")
    status, error = _error(engine, "POST", "/v0/robots",
                           {"via": "address", "host": "192.168.1.40", "type": "softbank_pepper"})
    assert (status, error["code"]) == (422, "no_answer")
    assert world.connects.calls[-1] == ("192.168.1.40", 9559, 1.0)       # Pepper's own port
    assert _ok(engine, "GET", "/v0/robots")["robots"] == []


def _on(monkeypatch: pytest.MonkeyPatch, system: str, machine: str) -> None:
    monkeypatch.setattr("platform.system", lambda: system)
    monkeypatch.setattr("platform.machine", lambda: machine)
    monkeypatch.setattr("monorobot.robot_types._schema.environment_python", lambda: (3, 12))


def test_a_type_with_no_port_is_added_without_a_check(
    world: World, engine: EngineServer, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The Go2's driver takes the host alone."""
    _on(monkeypatch, "Darwin", "arm64")
    answer = _ok(engine, "POST", "/v0/robots", {"via": "address", "host": "Go2.local", "type": "unitree_go2"})
    assert (answer["checked"], answer["robot"]["id"], answer["robot"]["host"]) == (False, "net-go2-local", "Go2.local")
    assert (answer["robot"]["net_port"], answer["robot"]["runnable"]) == (None, True)
    _on(monkeypatch, "Linux", "arm64")             # no cyclonedds wheel there
    assert _ok(engine, "GET", "/v0/robots/net-go2-local")["robot"]["runnable"] is False
    assert world.connects.calls == []


@pytest.mark.parametrize("slug", ["franka_fr3", "franka_panda", "unitree_go2w", "unitree_g1_29dof",
                                  "unitree_g1_23dof", "unitree_r1"])
def test_each_robot_added_by_its_host_alone_takes_no_port(
    slug: str, world: World, engine: EngineServer, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _on(monkeypatch, "Linux", "x86_64")
    status, error = _error(engine, "POST", "/v0/robots",
                           {"via": "address", "host": "192.168.1.50", "type": slug, "net_port": 8080})
    assert (status, error["code"], error["detail"]) == (
        400, "bad_request", f"$.net_port: a {ROBOT_TYPES[slug].name} is added by its address alone")
    answer = _ok(engine, "POST", "/v0/robots", {"via": "address", "host": "192.168.1.50", "type": slug})
    assert (answer["checked"], answer["robot"]["net_port"], answer["robot"]["runnable"]) == (False, None, True)
    assert world.connects.calls == []


@pytest.mark.parametrize("host", [
    "", "   ", "-go2", "go2-", "go 2", "go2.local/x", "192.168.1.40:9559", "a" * 254, "évian.local", "[::1]",
])
def test_bad_addresses(world: World, engine: EngineServer, host: str) -> None:
    status, error = _error(engine, "POST", "/v0/robots", {"via": "address", "host": host, "type": "softbank_pepper"})
    assert (status, error["code"]) == (400, "bad_address")
    assert world.connects.calls == []


def test_add_by_address_refusals(world: World, engine: EngineServer) -> None:
    assert _error(engine, "POST", "/v0/robots", {"via": "address", "type": "softbank_pepper"})[1]["code"] == (
        "bad_address"
    )
    for body in (
        {"via": "address", "host": "pepper.local", "type": "hf_so101_follower"},
        {"via": "address", "host": "pepper.local", "type": "softbank_pepper", "net_port": 0},
        {"via": "address", "host": "pepper.local", "type": "softbank_pepper", "net_port": 70000},
    ):
        status, error = _error(engine, "POST", "/v0/robots", body)
        assert (status, error["code"]) == (400, "bad_request"), body
    status, error = _error(engine, "POST", "/v0/robots", {"via": "robot_computer", "host": "go2.local"})
    assert (status, error["code"]) == (501, "coming_soon")
    status, error = _error(engine, "POST", "/v0/robots", {"via": "sim", "type": "hf_so101_follower"})
    assert (status, error["code"]) == (400, "bad_request")
    assert world.connects.calls == []


def test_rename(world: World, engine: EngineServer) -> None:
    device = world.plug()
    _ok(engine, "POST", "/v0/robots", {"via": "usb", "port": device, "type": "hf_so101_follower"})
    events = Events(engine)
    robot = _ok(engine, "PATCH", f"/v0/robots/usb-{SERIAL}", {"name": "  Lefty the Great  "})["robot"]
    assert robot["name"] == "Lefty the Great"
    assert events.take() == [("changed", f"usb-{SERIAL}")]
    assert _ok(engine, "PATCH", f"/v0/robots/usb-{SERIAL}", {"name": "Lefty the Great"})["robot"] == robot
    assert _ok(engine, "PATCH", f"/v0/robots/usb-{SERIAL}", {})["robot"] == robot
    assert events.take() == []
    for name in ("", "  ", "x" * 41, "tab\there", "line break", 7):
        status, error = _error(engine, "PATCH", f"/v0/robots/usb-{SERIAL}", {"name": name})
        assert (status, error["code"]) == (400, "bad_request"), name
    assert _ok(engine, "PATCH", f"/v0/robots/usb-{SERIAL}", {"name": "Bras 🦾 n°1"})["robot"]["name"] == "Bras 🦾 n°1"
    status, error = _error(engine, "PATCH", "/v0/robots/usb-nothing", {"name": "Ghost"})
    assert (status, error["code"]) == (404, "robot_unknown")


def test_a_rename_survives_a_restart(world: World) -> None:
    store = RobotStore()
    store.put(StoredRobot(id="net-pepper-local", type="softbank_pepper", name="Pepper", via="address",
                          host="pepper.local"))
    for server in _serve(world.deps()):
        _ok(server, "PATCH", "/v0/robots/net-pepper-local", {"name": "Pepper at the desk"})
    for server in _serve(world.deps()):
        assert _ok(server, "GET", "/v0/robots/net-pepper-local")["robot"]["name"] == "Pepper at the desk"


def test_answering_the_role_question(world: World, engine: EngineServer) -> None:
    device = world.plug(servos=leader(volts=7.4))
    engine.usb_watcher.tick()
    world.clock[0] += 1000
    engine.usb_watcher.tick()
    assert engine.usb_watcher.wait_idle(10)
    robot = _ok(engine, "GET", f"/v0/robots/usb-{SERIAL}")["robot"]
    assert (robot["state"], robot["setup"], robot["type"]) == (
        "needs_setup", {"reason": "role", "job_id": None}, "hf_so101_follower",
    )
    events = Events(engine)
    robot = _ok(engine, "PATCH", f"/v0/robots/usb-{SERIAL}", {"role": "leader"})["robot"]
    assert (robot["type"], robot["name"], robot["role_source"], robot["state"], robot["setup"]) == (
        "hf_so101_leader", "SO-101 leader", "user", "ready", None,
    )
    assert events.take() == [("changed", f"usb-{SERIAL}")]
    robot = _ok(engine, "PATCH", f"/v0/robots/usb-{SERIAL}", {"role": "follower", "name": "Mine"})["robot"]
    assert (robot["type"], robot["name"]) == ("hf_so101_follower", "Mine")
    robot = _ok(engine, "PATCH", f"/v0/robots/usb-{SERIAL}", {"role": "leader"})["robot"]
    assert (robot["type"], robot["name"]) == ("hf_so101_leader", "Mine")
    assert world.prober.calls == {device: 1}

    assert _error(engine, "PATCH", f"/v0/robots/usb-{SERIAL}", {"role": "boss"})[1]["code"] == "bad_request"
    engine.robots.store.put(StoredRobot(id="net-pepper-local", type="softbank_pepper", name="Pepper", via="address",
                                        host="pepper.local"))
    status, error = _error(engine, "PATCH", "/v0/robots/net-pepper-local", {"role": "leader"})
    assert (status, error["code"], error["detail"]) == (
        400, "bad_request", "$.role: only an SO-101 arm is a follower or a leader",
    )


def test_role_and_cameras_wait_for_a_run_to_end(world: World, engine: EngineServer) -> None:
    device = world.plug()
    _ok(engine, "POST", "/v0/robots", {"via": "usb", "port": device, "type": "hf_so101_follower"})
    engine.runs = FakeRuns()   # type: ignore[attr-defined]
    engine.runs.activity[f"usb-{SERIAL}"] = RobotActivity(state="running", run_id="r_3f9a1c7be2d4")
    for body in ({"role": "leader"}, {"cameras": []}):
        status, error = _error(engine, "PATCH", f"/v0/robots/usb-{SERIAL}", body)
        assert (status, error["code"], error["info"]) == (
            409, "robot_in_use", {"job_id": None, "run_id": "r_3f9a1c7be2d4"},
        ), body
    assert _ok(engine, "PATCH", f"/v0/robots/usb-{SERIAL}", {"name": "Busy Lefty"})["robot"]["state"] == "running"
    engine.runs.activity.clear()
    assert _ok(engine, "PATCH", f"/v0/robots/usb-{SERIAL}", {"role": "leader"})["robot"]["type"] == "hf_so101_leader"


def test_robot_in_use_names_the_run_that_holds_the_robot(world: World, engine: EngineServer) -> None:
    device = world.plug()
    _ok(engine, "POST", "/v0/robots", {"via": "usb", "port": device, "type": "hf_so101_follower"})
    engine.runs = FakeRuns()   # type: ignore[attr-defined]
    engine.runs.activity[f"usb-{SERIAL}"] = RobotActivity(state="starting", run_id="r_0a1b2c3d4e5f")
    for method, body in (("PATCH", {"role": "leader"}), ("PATCH", {"cameras": []}), ("DELETE", {})):
        status, error = _error(engine, method, f"/v0/robots/usb-{SERIAL}", body)
        assert (status, error["code"], error["info"]) == (
            409, "robot_in_use", {"job_id": None, "run_id": "r_0a1b2c3d4e5f"},
        ), (method, body)
        assert error["detail"].endswith(f"usb-{SERIAL} is in use by run r_0a1b2c3d4e5f"), error
    robot = _ok(engine, "GET", f"/v0/robots/usb-{SERIAL}")["robot"]
    assert (robot["type"], robot["state"], robot["run_id"], robot["job_id"]) == (
        "hf_so101_follower", "starting", "r_0a1b2c3d4e5f", None,
    )
    engine.runs.activity.clear()
    assert _ok(engine, "DELETE", f"/v0/robots/usb-{SERIAL}") == {"removed": f"usb-{SERIAL}"}


def test_role_waits_for_a_calibration_to_end(world: World, engine: EngineServer) -> None:
    device = world.plug()
    _ok(engine, "POST", "/v0/robots", {"via": "usb", "port": device, "type": "hf_so101_follower"})
    gate = threading.Event()
    job = engine.jobs.start("calibrate", f"usb-{SERIAL}", lambda ctx: gate.wait(10) and {}, steps=["connect"],
                            exclusive_key=f"robot:usb-{SERIAL}")
    try:
        status, error = _error(engine, "PATCH", f"/v0/robots/usb-{SERIAL}", {"role": "leader"})
        assert (status, error["code"], error["info"]) == (409, "robot_in_use", {"job_id": job.id, "run_id": None})
        assert _ok(engine, "PATCH", f"/v0/robots/usb-{SERIAL}", {"cameras": []})["robot"]["state"] == "calibrating"
        status, error = _error(engine, "DELETE", f"/v0/robots/usb-{SERIAL}")
        assert (status, error["code"], error["info"]) == (409, "robot_in_use", {"job_id": job.id, "run_id": None})
    finally:
        gate.set()
    assert _wait(engine, job.id)["state"] == "done"


def test_cameras_replace_the_list_with_labels(world: World, engine: EngineServer) -> None:
    device = world.plug()
    _ok(engine, "POST", "/v0/robots", {"via": "usb", "port": device, "type": "hf_so101_follower"})
    cameras = [
        {"name": "wrist", "index": 1, "unique_id": "0x1420000080860b3a"},
        {"name": "top", "index": 0, "unique_id": None, "label": "ignored"},
    ]
    robot = _ok(engine, "PATCH", f"/v0/robots/usb-{SERIAL}", {"cameras": cameras})["robot"]
    assert robot["cameras"] == [
        {"name": "wrist", "index": 1, "unique_id": "0x1420000080860b3a", "label": "Intel RealSense D435i"},
        {"name": "top", "index": 0, "unique_id": None, "label": None},
    ]
    attached = _ok(engine, "GET", "/v0/cameras")["cameras"][0]["attached_to"]
    assert attached == [{"robot_id": f"usb-{SERIAL}", "name": "wrist"}]
    assert engine.robots.store.get(f"usb-{SERIAL}").cameras == robot["cameras"]
    assert _ok(engine, "PATCH", f"/v0/robots/usb-{SERIAL}", {"cameras": []})["robot"]["cameras"] == []

    for bad in (
        "wrist", [1], [{"name": "Wrist", "index": 0}], [{"name": "9lives", "index": 0}],
        [{"name": "a" * 33, "index": 0}],
        [{"name": "wrist", "index": -1}], [{"name": "wrist", "index": True}], [{"name": "wrist", "index": "0"}],
        [{"name": "wrist", "index": 100}], [{"name": "wrist", "index": 0, "unique_id": 5}],
        [{"name": "wrist", "index": 0}, {"name": "wrist", "index": 1}],
        [{"name": f"c{i}", "index": i} for i in range(17)],
    ):
        status, error = _error(engine, "PATCH", f"/v0/robots/usb-{SERIAL}", {"cameras": bad})
        assert (status, error["code"]) == (400, "bad_request"), bad


def test_forget(world: World, engine: EngineServer) -> None:
    device = world.plug()
    robot = _ok(engine, "POST", "/v0/robots", {"via": "usb", "port": device, "type": "hf_so101_follower"})["robot"]
    events = Events(engine)
    assert _ok(engine, "DELETE", f"/v0/robots/usb-{SERIAL}", {}) == {"removed": f"usb-{SERIAL}"}
    sent = events.sub.next(timeout=1)
    assert sent is not None and sent.data == {"event": "removed", "robot": robot}
    assert _ok(engine, "GET", "/v0/robots")["robots"] == []
    status, error = _error(engine, "GET", f"/v0/robots/usb-{SERIAL}")
    assert (status, error["code"]) == (404, "robot_unknown")
    status, error = _error(engine, "DELETE", f"/v0/robots/usb-{SERIAL}")
    assert (status, error["code"]) == (404, "robot_unknown")
    assert _ok(engine, "POST", "/v0/robots", {"via": "usb", "port": device, "type": "hf_so101_follower"})


def test_a_holding_arm_is_lowered_before_it_is_forgotten(world: World, engine: EngineServer) -> None:
    holding = follower()
    holding[2].torque = 1
    device = world.plug(servos=holding)
    robot = _ok(engine, "POST", "/v0/robots", {"via": "usb", "port": device, "type": "hf_so101_follower"})["robot"]
    assert robot["state"] == "holding"
    status, error = _error(engine, "DELETE", f"/v0/robots/usb-{SERIAL}")
    assert (status, error["code"]) == (409, "robot_holding")
    world.comports.unplug(DEVICE_NAME)
    engine.usb_watcher.tick()
    assert _ok(engine, "GET", f"/v0/robots/usb-{SERIAL}")["robot"]["state"] == "offline"
    assert _ok(engine, "DELETE", f"/v0/robots/usb-{SERIAL}") == {"removed": f"usb-{SERIAL}"}


def test_a_running_robot_is_not_forgotten(world: World, engine: EngineServer) -> None:
    device = world.plug()
    _ok(engine, "POST", "/v0/robots", {"via": "usb", "port": device, "type": "hf_so101_follower"})
    engine.runs = FakeRuns()   # type: ignore[attr-defined]
    engine.runs.activity[f"usb-{SERIAL}"] = RobotActivity(state="running", run_id="r_3f9a1c7be2d4")
    status, error = _error(engine, "DELETE", f"/v0/robots/usb-{SERIAL}")
    assert (status, error["code"], error["info"]) == (
        409, "robot_in_use", {"job_id": None, "run_id": "r_3f9a1c7be2d4"},
    )


def test_scan_finds_and_loses_robots(world: World, engine: EngineServer) -> None:
    events = Events(engine)
    world.plug()
    world.plug("cu.usbmodem5B3D0611771", leader(), serial="5B3D061177", location="20-1.3")
    engine.usb_watcher.tick()                   # seen; the scan probes them once settled
    world.clock[0] += 1000
    job = _ok(engine, "POST", "/v0/robots/scan", {}, status=202)["job"]
    assert (job["kind"], job["target"], job["steps"]) == ("robots_scan", "", ["scan"])
    job = _wait(engine, job["id"])
    assert (job["state"], job["result"]) == (
        "done", {"found": [f"usb-{SERIAL}", "usb-5B3D061177"], "lost": [], "changed": []},
    )
    listed = _ok(engine, "GET", "/v0/robots")
    assert [(r["id"], r["type"], r["role_source"]) for r in listed["robots"]] == [
        (f"usb-{SERIAL}", "hf_so101_follower", "probe"), ("usb-5B3D061177", "hf_so101_leader", "probe"),
    ]
    assert listed["scanned_at"] == world.clock[0]
    assert events.take() == [("found", f"usb-{SERIAL}"), ("found", "usb-5B3D061177")]

    world.comports.unplug("cu.usbmodem5B3D0611771")
    job = _wait(engine, _ok(engine, "POST", "/v0/robots/scan", {}, status=202)["job"]["id"])
    assert job["result"] == {"found": [], "lost": ["usb-5B3D061177"], "changed": []}
    assert events.take() == [("lost", "usb-5B3D061177")]


def test_one_scan_at_a_time(world: World, engine: EngineServer) -> None:
    world.plug()
    engine.usb_watcher.tick()
    world.clock[0] += 1000
    world.prober.gate.clear()
    first = _ok(engine, "POST", "/v0/robots/scan", {}, status=202)["job"]
    assert world.prober.probing.wait(10)
    status, error = _error(engine, "POST", "/v0/robots/scan", {})
    assert (status, error["code"], error["info"]) == (409, "busy", {"job_id": first["id"]})
    world.prober.gate.set()
    assert _wait(engine, first["id"])["state"] == "done"


RIGHT_SERIAL = "5A7A017927"
SET_ID = f"usb-set-{SERIAL}"
LEFT_ID, RIGHT_ID = f"usb-{SERIAL}", f"usb-{RIGHT_SERIAL}"


def _plug_pair(world: World, right: Any = None) -> tuple[str, str]:
    left_port = world.plug(DEVICE_NAME, location="20-1.2")
    right_port = world.plug("cu.usbmodem5A7A0179271", right, serial=RIGHT_SERIAL, location="20-1.3")
    return left_port, right_port


def _two_singles(engine: EngineServer, left: str, right: str, slug: str = "hf_so101_follower") -> None:
    for port in (left, right):
        _ok(engine, "POST", "/v0/robots", {"via": "usb", "port": port, "type": slug})


def _set_body(left: str, right: str, absorb: list[str] | None = None, **more: Any) -> dict[str, Any]:
    return {"via": "usb", "type": "hf_so101_bimanual", "ports": {"left_port": left, "right_port": right},
            "absorb": [LEFT_ID, RIGHT_ID] if absorb is None else absorb, **more}


def test_a_set_is_made_from_two_single_arms_that_leave_my_robots(world: World, engine: EngineServer) -> None:
    left, right = _plug_pair(world)
    _two_singles(engine, left, right)
    engine.robots.store.update(LEFT_ID, calibration_id="my-left-arm",
                               cameras=[{"name": "wrist", "index": 1, "unique_id": None, "label": None}],
                               rest_pose_deg=[0.0, -100.0, 95.0, 70.0, 0.0])
    events = Events(engine)
    answer = _ok(engine, "POST", "/v0/robots", _set_body(left, right, name="Pair"))
    robot = answer["robot"]
    assert list(answer) == ["robot", "probes"] and list(robot) == ROBOT_KEYS
    assert (robot["id"], robot["type"], robot["name"], robot["port"], robot["usb"], robot["role_source"]) == (
        SET_ID, "hf_so101_bimanual", "Pair", None, None, "type")
    assert (robot["connected"], robot["state"], robot["cameras"]) == (True, "ready", [])   # cameras stay behind
    assert robot["calibration"] == {"id": None, "state": "default", "at": None}
    assert [(d["setting"], d["port"], d["usb"]["serial_number"], d["connected"], d["busy"], d["access"],
             d["calibration"]["id"], d["calibration"]["state"]) for d in robot["devices"]] == [
        ("left_port", left, SERIAL, True, False, "ok", "my-left-arm", "default"),
        ("right_port", right, RIGHT_SERIAL, True, False, "ok", RIGHT_ID, "default"),
    ]
    assert list(robot["devices"][0]) == ["setting", "port", "usb", "connected", "busy", "access", "calibration"]
    assert {s: p["ok"] for s, p in answer["probes"].items()} == {"left_port": True, "right_port": True}
    assert events.take() == [("removed", LEFT_ID), ("removed", RIGHT_ID), ("found", SET_ID)]
    assert engine.robots.store.ids() == [SET_ID]
    stored = engine.robots.store.get(SET_ID)
    assert stored is not None and stored.rest_pose_deg is None
    assert [d["calibration_id"] for d in stored.devices] == ["my-left-arm", RIGHT_ID]
    ports = {p["device"]: (p["robot_id"], p["setting"]) for p in _ok(engine, "GET", "/v0/ports")["ports"]}
    assert ports == {left: (SET_ID, "left_port"), right: (SET_ID, "right_port")}
    status, error = _error(engine, "POST", "/v0/robots", {"via": "usb", "port": right, "type": "hf_so101_follower"})
    assert (status, error["code"], error["info"]) == (409, "robot_exists", {"robot_id": SET_ID})
    assert "robot_sets" in _ok(engine, "GET", "/v0/health")["capabilities"]


def test_a_set_with_no_single_arms_to_absorb_takes_each_boards_id(world: World, engine: EngineServer) -> None:
    left, right = _plug_pair(world)
    status, error = _error(engine, "POST", "/v0/robots", _set_body(left, right, absorb=["usb-NOPE"]))
    assert (status, error["code"]) == (404, "robot_unknown")
    robot = _ok(engine, "POST", "/v0/robots", _set_body(left, right, absorb=[]))["robot"]
    assert [d["calibration"]["id"] for d in robot["devices"]] == [LEFT_ID, RIGHT_ID]
    assert robot["name"] == "SO-101 bimanual"


def test_an_absorbed_robot_in_use_or_on_neither_board_is_refused(world: World, engine: EngineServer) -> None:
    left, right = _plug_pair(world)
    _ok(engine, "POST", "/v0/robots", {"via": "usb", "port": left, "type": "hf_so101_follower"})
    other = world.plug("cu.usbmodemOTHER1", serial="OTHER", location="20-1.5")
    _ok(engine, "POST", "/v0/robots", {"via": "usb", "port": other, "type": "hf_so101_follower"})
    engine.runs = FakeRuns()   # type: ignore[attr-defined]
    engine.runs.activity["usb-OTHER"] = RobotActivity(state="running", run_id="r_0a1b2c3d4e5f")
    status, error = _error(engine, "POST", "/v0/robots", _set_body(left, right, absorb=[LEFT_ID, "usb-OTHER"]))
    assert (status, error["code"], error["info"]["robot_id"], error["info"]["setting"]) == (
        409, "robot_in_use", "usb-OTHER", None)
    engine.runs.activity.clear()
    status, error = _error(engine, "POST", "/v0/robots", _set_body(left, right, absorb=[LEFT_ID, "usb-OTHER"]))
    assert (status, error["code"], error["info"]) == (409, "not_this_arm", {"robot_id": "usb-OTHER", "setting": None})
    assert engine.robots.store.ids() == [LEFT_ID, "usb-OTHER"]


def test_a_board_found_holding_makes_the_set_holding(world: World, engine: EngineServer) -> None:
    left, right = _plug_pair(world, right=follower(torque=1))
    robot = _ok(engine, "POST", "/v0/robots", _set_body(left, right, absorb=[]))["robot"]
    assert robot["state"] == "holding"


def test_every_refusal_of_a_set_and_nothing_is_saved(world: World, engine: EngineServer, tmp_path: Path) -> None:
    left, right = _plug_pair(world)
    _two_singles(engine, left, right)
    gone = str(tmp_path / "nothing")
    bad_requests = (
        {**_set_body(left, right), "port": left},                              # port and ports both
        {**_set_body(left, right), "type": "hf_so101_follower"},              # ports on a one-port type
        {"via": "usb", "type": "hf_so101_bimanual", "port": left},             # a set by one port
        {"via": "usb", "type": "hf_so101_bimanual_leader", "port": left},
        {**_set_body(left, right), "ports": {"left_port": left}},             # wrong keys
        {**_set_body(left, right), "ports": {"left_port": left, "right_port": right, "middle_port": left}},
        {**_set_body(left, right), "ports": {"left_port": left, "right_port": 7}},
        {**_set_body(left, right), "ports": [left, right]},
        {**_set_body(left, right), "force": True},                             # never without the probes
        {**_set_body(left, right), "absorb": ["usb-a/b"]},
        {**_set_body(left, right), "absorb": [LEFT_ID, LEFT_ID]},
    )
    for body in bad_requests:
        status, error = _error(engine, "POST", "/v0/robots", body)
        assert (status, error["code"]) == (400, "bad_request"), (body, error)

    def refused(body: dict[str, Any]) -> tuple[int, str, Any]:
        status, error = _error(engine, "POST", "/v0/robots", body)
        return status, error["code"], error.get("info")

    assert refused(_set_body(left, gone)) == (404, "port_gone", {"setting": "right_port"})
    assert refused(_set_body(left, left))[:2] == (422, "same_board")
    _, error = _error(engine, "POST", "/v0/robots", _set_body(left, left))
    assert error["message"] == "Each arm needs its own board."
    # Another name for the left board (a link, as /dev/serial/by-id is) is the same board.
    link = tmp_path / "dev" / "left-link"
    link.symlink_to(left)
    world.comports.plug("left-link", serial="LINKED", location="20-1.9", device=str(link))
    assert refused(_set_body(left, str(link)))[:2] == (422, "same_board")
    engine.runs = FakeRuns()   # type: ignore[attr-defined]
    engine.runs.activity[RIGHT_ID] = RobotActivity(state="running", run_id="r_0a1b2c3d4e5f")
    assert refused(_set_body(left, right)) == (409, "port_busy", {"setting": "right_port"})   # serve's own port
    engine.runs.activity.clear()
    assert refused(_set_body(left, right, absorb=[LEFT_ID])) == (
        409, "robot_exists", {"robot_id": RIGHT_ID, "setting": "right_port"})
    assert refused(_set_body(left, right, absorb=[LEFT_ID, RIGHT_ID, "usb-NOPE"]))[:2] == (400, "bad_request")
    gate = threading.Event()
    job = engine.jobs.start("calibrate", RIGHT_ID, lambda ctx: gate.wait(10) and {}, steps=["connect"],
                            exclusive_key=f"robot:{RIGHT_ID}")
    try:
        assert refused(_set_body(left, right)) == (409, "port_busy", {"setting": "right_port"})   # a job's port
    finally:
        gate.set()
    assert _wait(engine, job.id)["state"] == "done"
    engine.robots.store.update(RIGHT_ID, state="holding")
    assert refused(_set_body(left, right)) == (409, "robot_holding", {"robot_id": RIGHT_ID, "setting": "right_port"})
    engine.robots.store.update(RIGHT_ID, state="hold_unknown")
    assert refused(_set_body(left, right))[:2] == (409, "robot_holding")
    engine.robots.store.update(RIGHT_ID, state="rest", type="hf_so101_leader")
    assert refused(_set_body(left, right)) == (409, "not_this_arm", {"robot_id": RIGHT_ID, "setting": "right_port"})
    engine.robots.store.update(RIGHT_ID, type="hf_so101_follower")
    world.prober.boards[right] = {}                                            # its supply is off
    status, code, info = refused(_set_body(left, right))
    assert (status, code, info["setting"], info["reason"]) == (422, "probe_failed", "right_port", "no_answer")
    world.prober.boards[right] = leader()
    status, code, info = refused(_set_body(left, right))
    assert (status, code, info) == (409, "robot_needs_setup", {"reason": "role", "setting": "right_port"})
    assert engine.robots.store.ids() == [LEFT_ID, RIGHT_ID]
    world.prober.boards[right] = follower()
    assert _ok(engine, "POST", "/v0/robots", _set_body(left, right))["robot"]["id"] == SET_ID


def test_xlerobot_is_never_made_as_a_set_from_the_window(world: World, engine: EngineServer) -> None:
    """XLeRobot has two boards but is bound from a terminal only."""
    from monorobot.serve.robots import SET_TYPES

    left, right = _plug_pair(world)
    probed = world.prober.total()
    body = {"via": "usb", "type": "xlerobot_omni", "ports": {"left_port": left, "right_port": right}, "absorb": []}
    status, error = _error(engine, "POST", "/v0/robots", body)
    assert (status, error["code"]) == (400, "bad_request")
    assert error["detail"].startswith("$.ports: only a two-arm set"), error
    assert world.prober.total() == probed and engine.robots.store.ids() == []
    assert SET_TYPES == ("hf_so101_bimanual", "hf_so101_bimanual_leader")


def test_an_arm_left_holding_while_the_set_is_probed_is_refused_and_nothing_is_saved(
    world: World, engine: EngineServer,
) -> None:
    """A run on an absorbed arm may end holding between the first checks and the save: the save checks again."""
    left, right = _plug_pair(world)
    _two_singles(engine, left, right)
    world.prober.probing.clear()
    world.prober.gate.clear()
    outcome: list[Any] = []

    def add() -> None:
        try:
            outcome.append(engine.robots.add_set("hf_so101_bimanual", {"left_port": left, "right_port": right},
                                                 absorb=[LEFT_ID, RIGHT_ID]))
        except ApiError as exc:
            outcome.append(exc)

    adding = threading.Thread(target=add)
    adding.start()
    try:
        assert world.prober.probing.wait(10)
        engine.robots.store.update(RIGHT_ID, state="holding")
    finally:
        world.prober.gate.set()
        adding.join(10)
    [error] = outcome
    assert isinstance(error, ApiError)
    assert (error.status, error.code, error.info) == (
        409, "robot_holding", {"robot_id": RIGHT_ID, "setting": "right_port"})
    assert engine.robots.store.ids() == [LEFT_ID, RIGHT_ID]
    assert engine.robots.store.get(RIGHT_ID).state == "holding"


def test_a_leader_set_is_made_from_two_leaders(world: World, engine: EngineServer) -> None:
    left, right = _plug_pair(world, right=leader())
    world.prober.boards[left] = leader()
    _two_singles(engine, left, right, "hf_so101_leader")
    body = {**_set_body(left, right), "type": "hf_so101_bimanual_leader"}
    robot = _ok(engine, "POST", "/v0/robots", body)["robot"]
    assert (robot["type"], robot["state"]) == ("hf_so101_bimanual_leader", "ready")
    engine.robots.store.remove(SET_ID)
    status, error = _error(engine, "POST", "/v0/robots", _set_body(left, right, absorb=[]))
    assert (status, error["code"], error["info"]) == (
        409, "robot_needs_setup", {"reason": "role", "setting": "left_port"})


def test_swap_sides_swaps_ports_boards_and_calibration_ids(world: World, engine: EngineServer) -> None:
    left, right = _plug_pair(world)
    _two_singles(engine, left, right)
    _ok(engine, "POST", "/v0/robots", _set_body(left, right))
    swapped = _ok(engine, "PATCH", f"/v0/robots/{SET_ID}", {"swap_sides": True})["robot"]
    assert swapped["id"] == SET_ID
    assert [(d["setting"], d["port"], d["usb"]["serial_number"], d["calibration"]["id"], d["connected"])
            for d in swapped["devices"]] == [
        ("left_port", right, RIGHT_SERIAL, RIGHT_ID, True), ("right_port", left, SERIAL, LEFT_ID, True)]
    ports = {p["device"]: p["setting"] for p in _ok(engine, "GET", "/v0/ports")["ports"]}
    assert ports == {left: "right_port", right: "left_port"}
    for body in ({"swap_sides": False}, {"swap_sides": "yes"}, {"role": "leader"}):
        status, error = _error(engine, "PATCH", f"/v0/robots/{SET_ID}", body)
        assert (status, error["code"]) == (400, "bad_request"), body
    # With another field it is refused before anything changes: no half-done swap behind a 400.
    for body in ({"swap_sides": True, "role": "leader"}, {"swap_sides": True, "name": "Other"},
                 {"swap_sides": True, "cameras": []}):
        status, error = _error(engine, "PATCH", f"/v0/robots/{SET_ID}", body)
        assert (status, error["code"]) == (400, "bad_request"), body
    still = _ok(engine, "GET", f"/v0/robots/{SET_ID}")["robot"]
    assert ([d["port"] for d in still["devices"]], still["name"]) == ([right, left], swapped["name"])
    engine.robots.store.update(SET_ID, state="holding")
    status, error = _error(engine, "PATCH", f"/v0/robots/{SET_ID}", {"swap_sides": True})
    assert (status, error["code"]) == (409, "robot_holding")
    engine.robots.store.update(SET_ID, state="rest")
    engine.runs = FakeRuns()   # type: ignore[attr-defined]
    engine.runs.activity[SET_ID] = RobotActivity(state="running", run_id="r_0a1b2c3d4e5f")
    status, error = _error(engine, "PATCH", f"/v0/robots/{SET_ID}", {"swap_sides": True})
    assert (status, error["code"]) == (409, "robot_in_use")
    engine.runs.activity.clear()
    single = world.plug("cu.usbmodemSINGLE1", serial="SINGLE", location="20-1.5")
    _ok(engine, "POST", "/v0/robots", {"via": "usb", "port": single, "type": "hf_so101_follower"})
    status, error = _error(engine, "PATCH", "/v0/robots/usb-SINGLE", {"swap_sides": True})
    assert (status, error["code"]) == (400, "bad_request")


def test_a_set_with_no_lower_answers_no_park_not_offline_and_starts_nothing(world: World, engine: EngineServer) -> None:
    """A leader set lets go at a Stop, so it has nothing to lower. A set saves no port of its own (each arm keeps
    its port), and that alone must not read as offline."""
    left, right = _plug_pair(world, right=leader())
    world.prober.boards[left] = leader()
    made = _ok(engine, "POST", "/v0/robots", {**_set_body(left, right, absorb=[]),
                                              "type": "hf_so101_bimanual_leader"})["robot"]
    assert (made["id"], made["port"], made["connected"], made["state"]) == (SET_ID, None, True, "ready")
    assert ROBOT_TYPES["hf_so101_bimanual_leader"].lower is None
    opened = world.opens()
    for stored in ("rest", "holding"):
        engine.robots.store.update(SET_ID, state=stored)
        status, error = _error(engine, "POST", f"/v0/robots/{SET_ID}/park", {})
        assert (status, error["code"]) == (409, "no_park"), stored
        assert error["message"] == "SO-101 bimanual leader has nothing to lower."
        assert _ok(engine, "GET", "/v0/jobs")["jobs"] == []
        assert (engine.robots.store.get(SET_ID).state, world.opens()) == (stored, opened)
    # A board that is really out comes first, as for any robot, and names its arm.
    engine.robots.set_connected(SET_ID, False, "right_port")
    status, error = _error(engine, "POST", f"/v0/robots/{SET_ID}/park", {})
    assert (status, error["code"], error["info"]) == (
        409, "robot_offline", {"robot_id": SET_ID, "setting": "right_port"})
    assert world.opens() == opened


def test_a_set_calibrates_each_arm_once_and_reads_its_worst(world: World, engine: EngineServer, tmp_path: Path) -> None:
    left, right = _plug_pair(world)
    _ok(engine, "POST", "/v0/robots", _set_body(left, right, absorb=[]))
    own = tmp_path / "calibration" / "robots" / "so_follower" / f"{LEFT_ID}.json"
    own.parent.mkdir(parents=True)
    own.write_text(json.dumps({"shoulder_pan": {"id": 1}}))
    robot = _ok(engine, "GET", f"/v0/robots/{SET_ID}")["robot"]
    assert [d["calibration"]["state"] for d in robot["devices"]] == ["calibrated", "default"]
    assert robot["calibration"]["state"] == "default"
    (own.parent / f"{RIGHT_ID}.json").write_text(json.dumps({"shoulder_pan": {"id": 1}}))
    robot = _ok(engine, "GET", f"/v0/robots/{SET_ID}")["robot"]
    assert robot["calibration"]["state"] == "calibrated"

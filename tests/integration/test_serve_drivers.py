"""Robot drivers over HTTP: the list, the ``driver`` job, the install sheet's driver, and the ``driver`` reason a
plugged-in arm needs setting up for."""

from __future__ import annotations

import http.client
import json
import os
import re
import time
import types
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from monorobot.detect.store import StoredRobot
from monorobot.detect.types import ROBOT_TYPES, driver_size_hint
from monorobot.packaging import envs
from monorobot.packaging.envs import AppEnv, driver_envs_dir, read_driver_pointer, read_stamp
from monorobot.paths import cache_root, envs_root
from monorobot.serve.deps import ServeDeps
from monorobot.serve.drivers import DRIVER_FIELDS, READY_TTL_S, DriversService
from monorobot.serve.events import EventBus
from monorobot.serve.jobs import JobManager
from monorobot.serve.server import EngineServer
from monorobot.store.catalog import CATALOG_SCHEMA
from tests.unit.fake_uv import FakeUv, write_fake_uv
from tests.unit.feetech_fakes import follower
from tests.unit.store_helpers import LocalServer, local_server, store_at  # noqa: F401 (a fixture)
from tests.unit.usb_fakes import FakeComports, FakeProber, past_the_interlock

pytestmark = pytest.mark.integration

START = 1_791_800_000_000
FAMILY = "hf_so101"
FAMILIES = ["hf_so101", "i2rt_yam_pro", "unitree_go2", "softbank_pepper", "agilex_piper", "ufactory_xarm", "franka",
            "unitree_humanoid", "enactic_openarm", "interbotix_xsarm", "robotis_omx", "trossen_arm",
            "aldebaran_nao", "kinova_gen3", "rainbow_rby1"]
SERIAL = "5B3D050214"
USB_ID = f"usb-{SERIAL}"
DEVICE_NAME = "cu.usbmodem5B3D0502141"
NETWORK_LINES = ["error: Failed to fetch: `https://pypi.org/simple/numpy/`", "  Caused by: dns error"]
RESOLVE_LINES = ["  x No solution found when resolving dependencies:", "  Because lerobot==9 was not found"]
# A secret in serve's own environment, which must never reach uv (the child environment allowlist).
SECRET = "ghp_" + "s" * 36


def _no_github(token: str | None) -> Any:
    raise AssertionError("these tests never reach GitHub")


@pytest.fixture
def fake_uv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, switch_env) -> Iterator[FakeUv]:
    for var in (envs.ENGINE_WHEEL_ENV, envs.ENGINE_SOURCE_ENV, envs.ENGINE_ID_ENV, envs.PYTHON_ENV, "UV_CACHE_DIR"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("MONOROBOT_GITHUB_TOKEN", SECRET)
    switch_env(MONOROBOT_ENV_NO_ROBOT_EXTRAS="1")
    fake = write_fake_uv(tmp_path / "fake-uv")
    monkeypatch.setenv(envs.UV_ENV, str(fake.path))
    envs.reset_marks()
    yield fake
    envs.reset_marks()


class World:
    def __init__(self, folder: Path) -> None:
        self.clock = [START]
        self.comports = FakeComports(folder)
        self.prober = FakeProber()

    def deps(self) -> ServeDeps:
        return ServeDeps(
            clock_ms=lambda: self.clock[0], comports=self.comports, open_serial=self.prober.open_serial,
            camera_names=lambda fresh=False: [], camera_scan=lambda **_: [], github_factory=_no_github,
        )

    def plug(self) -> str:
        info = self.comports.plug(DEVICE_NAME, serial=SERIAL)
        self.prober.boards[info.device] = follower()
        return info.device


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_uv: FakeUv) -> World:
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
def engine(world: World) -> Iterator[EngineServer]:
    yield from _serve(world.deps())


@pytest.fixture
def usb_engine(world: World, monkeypatch: pytest.MonkeyPatch) -> Iterator[EngineServer]:
    past_the_interlock(monkeypatch)
    monkeypatch.setattr("monorobot.serve.server.switches",
                        types.SimpleNamespace(sim_only=lambda: False, usb_watch_enabled=lambda: False))
    yield from _serve(world.deps())


@pytest.fixture
def catalog(local_server: LocalServer, monkeypatch: pytest.MonkeyPatch) -> LocalServer:  # noqa: F811
    base = f"{local_server.url}/acme/teleop/releases/download/v0.1.0/teleop-0.1.0"
    entry = {
        "mrbot_url": f"{base}.mrbot", "sha256": "c" * 64, "size": 4096, "sig_url": f"{base}.mrbot.sig",
        "signed_by": "acme", "monorobot": ">=0.1.0", "published_at": "2026-10-01T00:00:00+00:00",
        "permissions": {"network": False, "filesystem_write": [], "gpu": "no"},
        "devices": {"required": [], "optional": []}, "also_uses": [],
    }
    apps = {"acme/teleop": {
        "description": "Teleop", "robots": ["hf_so101_follower"], "repo": "https://github.com/acme/teleop",
        "latest": "0.1.0", "versions": {"0.1.0": entry},
    }}
    (local_server.root / "catalog.json").write_text(
        json.dumps({"schema": CATALOG_SCHEMA, "updated": "", "apps": apps}), encoding="utf-8")
    store_at(local_server, monkeypatch)
    return local_server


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


def _prepare(server: EngineServer, family: str = FAMILY) -> dict[str, Any]:
    answer = _ok(server, "POST", f"/v0/drivers/{family}/prepare", {}, status=202)
    assert list(answer) == ["job"]
    return answer["job"]


def _wait(server: EngineServer, job_id: str, timeout: float = 30.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while True:
        job = _ok(server, "GET", f"/v0/jobs/{job_id}")["job"]
        if job["state"] in ("done", "failed", "cancelled"):
            return job
        assert time.monotonic() < deadline, f"the job is still {job['state']} ({job['step']})"
        time.sleep(0.02)


def _until(check: Callable[[], Any], what: str, timeout: float = 15.0) -> Any:
    deadline = time.monotonic() + timeout
    while True:
        found = check()
        if found:
            return found
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        time.sleep(0.02)


def _driver(server: EngineServer, family: str = FAMILY) -> dict[str, Any]:
    drivers = _ok(server, "GET", "/v0/drivers")["drivers"]
    return next(d for d in drivers if d["family"] == family)


def _sheet_driver(server: EngineServer, **query: str) -> dict[str, Any] | None:
    path = "/v0/catalog/acme/teleop/preview"
    if query:
        path += "?" + "&".join(f"{k}={v}" for k, v in query.items())
    return _ok(server, "GET", path)["driver"]


def _env_folders() -> list[str]:
    try:
        return sorted(e for e in os.listdir(driver_envs_dir(FAMILY)) if re.fullmatch(r"[0-9a-f]{12}", e))
    except FileNotFoundError:
        return []


class Events:
    def __init__(self, server: EngineServer, *topics: str) -> None:
        self.sub, _, _ = server.bus.subscribe(topics=topics)
        self.seen: list[tuple[str, dict[str, Any]]] = []

    def take(self, topic: str) -> list[dict[str, Any]]:
        while (event := self.sub.next(timeout=0.05)) is not None:
            self.seen.append((event.topic, event.data))
        return [data for name, data in self.seen if name == topic]


def test_the_list_names_every_family_whose_driver_installs_something(engine: EngineServer) -> None:
    assert "drivers" in _ok(engine, "GET", "/v0/health")["capabilities"]
    drivers = _ok(engine, "GET", "/v0/drivers")["drivers"]
    assert [d["family"] for d in drivers] == FAMILIES
    with_extra = {rt.family for rt in ROBOT_TYPES.values() if rt.extra}
    assert set(FAMILIES) == with_extra
    for driver in drivers:
        assert list(driver) == list(DRIVER_FIELDS)
        assert driver == {"family": driver["family"], "state": "missing",
                          "size_hint": driver_size_hint(driver["family"]), "built_at": None, "job_id": None}
    assert drivers[0]["size_hint"] is not None and drivers[0]["size_hint"] > 0


@pytest.mark.parametrize("family", ["no_such_family", "sim_so101", "lynxmotion_al5d", "irobot_create2"])
def test_a_family_with_nothing_to_prepare_is_not_found(engine: EngineServer, fake_uv: FakeUv, family: str) -> None:
    status, error = _error(engine, "POST", f"/v0/drivers/{family}/prepare", {})
    assert (status, error["code"]) == (404, "not_found")
    assert fake_uv.calls() == [] and _ok(engine, "GET", "/v0/jobs?active=1")["jobs"] == []


def test_prepare_needs_uv(engine: EngineServer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(envs.UV_ENV, "")
    monkeypatch.setenv("PATH", str(tmp_path / "no-uv-here"))
    status, error = _error(engine, "POST", f"/v0/drivers/{FAMILY}/prepare", {})
    assert (status, error["code"]) == (503, "no_uv")
    assert _ok(engine, "GET", "/v0/jobs?active=1")["jobs"] == []


def test_prepare_builds_the_driver_environment_once_then_answers_200(engine: EngineServer, fake_uv: FakeUv) -> None:
    events = Events(engine, "drivers")
    job = _prepare(engine)
    assert (job["kind"], job["target"], job["steps"]) == ("driver", FAMILY, ["python"])
    done = _wait(engine, job["id"])
    assert done["state"] == "done", done
    key = done["result"]["env_key"]
    assert done["result"] == {"family": FAMILY, "env_key": key} and len(key) == 12

    folder = envs_root() / ".drivers" / FAMILY / key
    stamp = read_stamp(folder)
    assert stamp is not None
    assert (stamp["app"], stamp["app_version"], stamp["app_sha256"], stamp["extras"]) == ("", "", "", [])
    assert stamp["built_at"] == START
    assert read_driver_pointer(FAMILY).active == key
    assert (folder / "bin" / "python").exists()

    installs = [argv for argv in fake_uv.argvs() if argv[:2] == ["pip", "install"]]
    assert installs and "--no-build" in installs[0] and "-c" in installs[0]
    for call in fake_uv.calls():
        assert call["env"]["UV_CACHE_DIR"] == str(cache_root() / "uv")
        assert "MONOROBOT_GITHUB_TOKEN" not in call["env"] and SECRET not in json.dumps(call["env"])
    assert any("import monorobot" in " ".join(c["argv"]) for c in fake_uv.python_calls())

    driver = _driver(engine)
    assert driver == {"family": FAMILY, "state": "ready", "size_hint": driver_size_hint(FAMILY),
                      "built_at": START, "job_id": None}

    calls = len(fake_uv.calls())
    assert _ok(engine, "POST", f"/v0/drivers/{FAMILY}/prepare", {}) == {"driver": driver}
    assert len(fake_uv.calls()) == calls
    assert _ok(engine, "GET", "/v0/jobs?active=1")["jobs"] == []

    def ended() -> list[dict[str, Any]] | None:
        found = events.take("drivers")
        return found if found and found[-1]["driver"] == driver else None

    changed = _until(ended, "the event that the job is gone")
    assert all(list(e) == ["event", "driver"] and e["event"] == "changed" for e in changed)
    states = [(e["driver"]["state"], e["driver"]["job_id"]) for e in changed]
    assert states[0] == ("building", job["id"])
    assert states[-1] == ("ready", None)
    assert all(s in ("building", "ready") for s, _ in states)


def test_the_driver_python_is_the_driver_environment(engine: EngineServer) -> None:
    assert engine.deps.driver_python(FAMILY) is None or ".drivers" not in str(engine.deps.driver_python(FAMILY))
    done = _wait(engine, _prepare(engine)["id"])
    assert done["state"] == "done", done
    python = envs_root() / ".drivers" / FAMILY / done["result"]["env_key"] / "bin" / "python"
    assert engine.deps.driver_python(FAMILY) == python
    env = engine.deps.driver_env(FAMILY)
    assert env is not None and (env.state, env.python) == ("ready", python)


def test_a_download_that_fails_ends_the_job_offline(engine: EngineServer, fake_uv: FakeUv) -> None:
    fake_uv.configure(install_exit=1, install_lines=NETWORK_LINES)
    job = _wait(engine, _prepare(engine)["id"])
    assert (job["state"], job["error"]["code"]) == ("failed", "offline"), job
    assert _driver(engine)["state"] == "failed"
    assert _env_folders() == []

    fake_uv.configure(install_lines=RESOLVE_LINES)
    job = _wait(engine, _prepare(engine)["id"])
    assert (job["state"], job["error"]["code"], job["error"]["info"]["reason"]) == (
        "failed", "env_failed", "resolve"), job
    assert _driver(engine)["state"] == "failed"

    fake_uv.configure(install_exit=0, install_lines=[])
    job = _wait(engine, _prepare(engine)["id"])
    assert job["state"] == "done", job
    assert _driver(engine)["state"] == "ready"


def test_a_second_prepare_is_busy_and_a_cancel_leaves_nothing(engine: EngineServer, fake_uv: FakeUv) -> None:
    fake_uv.configure(sleep=30)
    job = _prepare(engine)
    _until(lambda: fake_uv.pid() is not None, "uv to start installing")
    assert _driver(engine) == {"family": FAMILY, "state": "building", "size_hint": driver_size_hint(FAMILY),
                               "built_at": None, "job_id": job["id"]}
    status, error = _error(engine, "POST", f"/v0/drivers/{FAMILY}/prepare", {})
    assert (status, error["code"], error["info"]) == (409, "busy", {"job_id": job["id"]})

    _ok(engine, "POST", f"/v0/jobs/{job['id']}/cancel", {})
    assert _wait(engine, job["id"])["state"] == "cancelled"
    pid = fake_uv.pid()
    assert pid is not None
    _until(lambda: _gone(pid), "uv to stop")
    assert _driver(engine)["state"] == "missing" and _driver(engine)["job_id"] is None
    assert _env_folders() == []


def test_a_driver_another_program_makes_ready_is_announced_at_the_next_read() -> None:
    bus = EventBus()
    ready: list[AppEnv | None] = [None]
    clock = [100.0]
    drivers = DriversService(bus, JobManager(bus), ServeDeps(driver_env=lambda family: ready[0]),
                             clock=lambda: clock[0])
    drivers.start()
    sub, _, _ = bus.subscribe(topics=("drivers",))
    try:
        assert drivers.ready_env(FAMILY) is None
        ready[0] = AppEnv("ready", key="0123456789ab", built_at=START)
        assert drivers.ready_env(FAMILY) is None                    # kept for READY_TTL_S
        clock[0] += READY_TTL_S
        assert drivers.ready_env(FAMILY) == ready[0]
        event = sub.next(timeout=1)
        assert event is not None and event.data == {"event": "changed", "driver": {
            "family": FAMILY, "state": "ready", "size_hint": driver_size_hint(FAMILY), "built_at": START,
            "job_id": None}}
        assert sub.next(timeout=0.05) is None

        ready[0] = None
        clock[0] += READY_TTL_S
        assert drivers.ready_env(FAMILY) is None
        event = sub.next(timeout=1)
        assert event is not None and event.data["driver"]["state"] == "missing"
    finally:
        drivers.stop()


def _gone(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


def test_the_install_sheet_shows_the_driver_building_then_ready(
    engine: EngineServer, catalog: LocalServer, fake_uv: FakeUv,
) -> None:
    missing = {"family": FAMILY, "state": "missing", "size_hint": driver_size_hint(FAMILY)}
    assert _sheet_driver(engine) == missing
    # The same for a simulated target: environments follow the app's robots.
    sim = _ok(engine, "POST", "/v0/robots", {"via": "sim", "type": "sim_so101_follower"})["robot"]
    assert _sheet_driver(engine, robot_id=sim["id"]) == missing

    fake_uv.configure(sleep=1.5)
    job = _prepare(engine)
    _until(lambda: fake_uv.pid() is not None, "uv to start installing")
    assert _sheet_driver(engine) == {**missing, "state": "building"}
    fake_uv.configure(sleep=None)
    assert _wait(engine, job["id"])["state"] == "done"
    assert _sheet_driver(engine) == {**missing, "state": "ready"}
    assert _sheet_driver(engine, robot_id=sim["id"]) == {**missing, "state": "ready"}
    assert catalog.requests_for("teleop-0.1.0.mrbot") == []


def test_a_simulated_arm_never_needs_a_driver(engine: EngineServer) -> None:
    assert _driver(engine)["state"] == "missing"
    for kind in ("sim_so101_follower", "sim_so101_leader"):
        robot = _ok(engine, "POST", "/v0/robots", {"via": "sim", "type": kind})["robot"]
        assert (robot["state"], robot["setup"]) == ("ready", None)
        assert _ok(engine, "GET", f"/v0/robots/{robot['id']}")["robot"]["setup"] is None


def test_only_a_usb_robot_whose_driver_installs_something_needs_it(
    engine: EngineServer, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def robot(type_: str, via: str, **fields: Any) -> StoredRobot:
        return StoredRobot(id=f"x-{type_}", type=type_, name="Robot", via=via, added_at=START, **fields)

    setup_for = engine.drivers.setup_for
    for system in ("Darwin", "Linux"):
        monkeypatch.setattr("monorobot.detect.types.platform.system", lambda: system)
        assert setup_for(robot("hf_so101_follower", "usb", port="/nowhere")) == {"reason": "driver", "job_id": None}
        assert setup_for(robot("hf_so101_leader", "usb", port="/nowhere")) == {"reason": "driver", "job_id": None}
        assert setup_for(robot("sim_so101_follower", "sim")) is None          # simulated: no driver
        assert setup_for(robot("lynxmotion_al5d", "usb", port="/nowhere")) is None    # its driver installs nothing
        assert setup_for(robot("softbank_pepper", "address", host="pepper.local")) is None   # by address
        assert setup_for(robot("i2rt_yam_pro_follower", "usb", port="/nowhere")) is None     # not on this OS
    monkeypatch.setattr("monorobot.detect.types.platform.system", lambda: "Windows")
    assert setup_for(robot("hf_so101_follower", "usb", port="/nowhere")) is None             # no type works there


def test_a_plugged_in_arm_needs_its_driver_until_it_is_ready(
    usb_engine: EngineServer, world: World, fake_uv: FakeUv,
) -> None:
    device = world.plug()
    robot = _ok(usb_engine, "POST", "/v0/robots", {"via": "usb", "port": device, "type": "hf_so101_follower"})["robot"]
    assert (robot["id"], robot["connected"], robot["state"]) == (USB_ID, True, "needs_setup")
    assert robot["setup"] == {"reason": "driver", "job_id": None}
    assert robot["calibration"]["state"] == "default"                  # the driver is the only reason

    events = Events(usb_engine, "robots", "drivers")
    fake_uv.configure(sleep=1.5)
    job = _prepare(usb_engine)
    _until(lambda: fake_uv.pid() is not None, "uv to start installing")
    robot = _ok(usb_engine, "GET", f"/v0/robots/{USB_ID}")["robot"]
    assert (robot["state"], robot["setup"]) == ("needs_setup", {"reason": "driver", "job_id": job["id"]})
    fake_uv.configure(sleep=None)
    assert _wait(usb_engine, job["id"])["state"] == "done"

    robot = _until(lambda: (r := _ok(usb_engine, "GET", f"/v0/robots/{USB_ID}")["robot"])["state"] == "ready" and r,
                   "the arm to read ready")
    assert robot["setup"] is None
    changed = [e["robot"] for e in events.take("robots") if e["event"] == "changed" and e["robot"]["id"] == USB_ID]
    assert changed[0]["setup"] == {"reason": "driver", "job_id": job["id"]}
    assert changed[-1]["state"] == "ready" and changed[-1]["setup"] is None

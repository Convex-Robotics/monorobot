"""The store flow end to end, as the desktop app drives it: browse the store, sign in, install a private app,
update, go back a version, uninstall, sign out.

The store's catalog is public and read without the token, signed in or not. It lists the app's versions as
private (as older engines listed them): installing one needs the sign-in, and its package comes through
GitHub's API with the token.
"""

from __future__ import annotations

import http.client
import json
import re
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from monorobot.cli.init import init_project
from monorobot.packaging import envs
from monorobot.packaging.build import build_mrbot
from monorobot.packaging.hashing import sha256_file
from monorobot.packaging.install import read_manifest
from monorobot.packaging.signing import sign_file
from monorobot.paths import app_data_dir, apps_root, envs_root
from monorobot.serve.deps import DeviceFlow, ServeDeps
from monorobot.serve.install import installed_once_path
from monorobot.serve.server import EngineServer
from monorobot.store.auth import DeviceCode, credentials_path
from monorobot.store.catalog import CATALOG_SCHEMA
from monorobot.store.push import catalog_version_entry
from tests.e2e.wsclient import OP_PING, OP_PONG, OP_TEXT, WSClient
from tests.unit.fake_uv import FakeUv, write_fake_uv
from tests.unit.store_helpers import (  # noqa: F401 (a fixture)
    FakeGitHub,
    LocalServer,
    local_server,
    make_ed25519_key,
    requires_sshsig,
)

# Every package in the store is signed: verifying needs `ssh-keygen -Y`.
pytestmark = [pytest.mark.integration, requires_sshsig]

OWNER = "convex-robotics"
APP = "wave-hello"
KEY = f"{OWNER}/{APP}"
LOGIN = "tinkerbench"
TOKEN = "gho_" + "M2fl0w" * 6
NOTES = "Waves both ways."
ROBOT_ID = "sim-follower-1"
INSTALL_STEPS = ["resolve", "download", "verify", "install", "python"]   # no weights to download
M2_WORDS = {"catalog", "apps", "jobs", "install", "envs", "account"}
TOPICS = "account,catalog,jobs,apps"

CATALOG_PATH = "/store/v1/catalog"


def _json(status: int, value: Any) -> tuple[int, dict[str, str], bytes]:
    return status, {"Content-Type": "application/json"}, json.dumps(value).encode()


@dataclass
class PrivateStore:
    server: LocalServer
    gh: FakeGitHub
    key: Path
    root: Path
    versions: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Exact paths win over the asset API's prefix route (`serve_asset_api`).
        self.server.canned[CATALOG_PATH] = self._catalog

    def _catalog(self, handler: Any) -> tuple[int, dict[str, str], bytes]:
        """The store's catalog: the same to anyone."""
        return _json(200, self.catalog())

    def publish(self, version: str, *, whats_new: str = "") -> Path:
        project = init_project(APP, parent=self.root / f"src-{version}")
        py = project / "pyproject.toml"
        text = re.sub(r'(?m)^version = ".*"$', f'version = "{version}"', py.read_text())
        if whats_new:
            text += f'\n[tool.monorobot]\nwhats_new = "{whats_new}"\n'
        py.write_text(text, encoding="utf-8")
        built = build_mrbot(project, author_handle=OWNER)
        sig = sign_file(built, self.key)
        tag = f"v{version}"
        release = self.gh.create_release(OWNER, APP, tag=tag, name=tag, body="")
        for asset in (built, sig):
            self.gh.upload_release_asset(OWNER, APP, release["id"], asset)
        url = self.gh.release_asset_url(OWNER, APP, tag, built.name)
        digest, size = sha256_file(built)
        self.versions[version] = catalog_version_entry(
            read_manifest(built), mrbot_url=url, sig_url=f"{url}.sig", sha256=digest, size=size,
            signed_by=OWNER, private=True, published_at="2026-10-20T09:00:00+00:00",
        )
        return built

    def catalog(self) -> dict[str, Any]:
        latest = max(self.versions, key=lambda v: tuple(int(p) for p in v.split(".")))
        return {"schema": CATALOG_SCHEMA, "updated": "", "apps": {KEY: {
            "description": "Waves hello.", "robots": ["hf_so101_follower"],
            "repo": f"https://github.com/{OWNER}/{APP}", "latest": latest, "versions": self.versions,
        }}}


@pytest.fixture
def store(local_server: LocalServer, tmp_path: Path, monkeypatch, switch_env) -> PrivateStore:  # noqa: F811
    """Reached through the test seams: nothing points at GitHub or the hosted store itself."""
    switch_env(
        MONOROBOT_TEST_SEAMS="1",
        MONOROBOT_GITHUB_API_URL=f"{local_server.url}/api",
        MONOROBOT_STORE_URL=f"{local_server.url}/store",
    )
    gh = FakeGitHub(local_server, login=LOGIN)
    gh.serve_asset_api()   # private assets: the API with the token, then a short-lived link without it
    gh.add_repo(OWNER, APP, private=True, push=False)
    (tmp_path / "keys").mkdir()
    key, pub = make_ed25519_key(tmp_path / "keys", "publisher")
    gh.keys[OWNER] = [pub]
    found = PrivateStore(local_server, gh, key, tmp_path)
    found.publish("0.1.0")
    found.publish("0.2.0", whats_new=NOTES)
    return found


@pytest.fixture
def fake_uv(tmp_path: Path, monkeypatch, switch_env) -> Iterator[FakeUv]:
    for var in (envs.ENGINE_WHEEL_ENV, envs.ENGINE_SOURCE_ENV, envs.ENGINE_ID_ENV, envs.PYTHON_ENV, "UV_CACHE_DIR"):
        monkeypatch.delenv(var, raising=False)
    switch_env(MONOROBOT_ENV_NO_ROBOT_EXTRAS="1")
    fake = write_fake_uv(tmp_path / "fake-uv")
    monkeypatch.setenv(envs.UV_ENV, str(fake.path))
    envs.reset_marks()
    yield fake
    envs.reset_marks()


class BrowserSignIn:
    def __init__(self) -> None:
        self.polls = 0

    def start(self) -> DeviceCode:
        return DeviceCode("dev-code", "ABCD-1234", "https://github.com/login/device", 5, 900)

    def poll(self, code: DeviceCode, *, sleep: Callable[[float], None]) -> str:
        assert code.device_code == "dev-code"
        while self.polls < 2:
            sleep(0.02)
            self.polls += 1
        return TOKEN


@pytest.fixture
def engine(store: PrivateStore, fake_uv: FakeUv) -> Iterator[EngineServer]:
    def github_factory(token: str | None) -> FakeGitHub:
        store.gh.token = token   # signed out: None, as serve's session says
        return store.gh

    flow = BrowserSignIn()
    deps = ServeDeps(github_factory=github_factory, device_flow=DeviceFlow(start=flow.start, poll=flow.poll))
    server = EngineServer(deps=deps, apps_poll_interval=0.05)
    server.start()
    try:
        yield server
    finally:
        server.stop()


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


def _ok(server: EngineServer, method: str, path: str, body: Any = None, *, status: int = 200) -> Any:
    got, answer = _call(server, method, path, body)
    assert got == status, (method, path, answer)
    return answer


def _job(server: EngineServer, method: str, path: str, body: Any = None) -> dict[str, Any]:
    answer = _ok(server, method, path, body, status=202)
    assert list(answer) == ["job"]
    return answer["job"]


def _wait(server: EngineServer, job_id: str, *states: str, timeout: float = 30.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while True:
        job = _ok(server, "GET", f"/v0/jobs/{job_id}")["job"]
        if job["state"] in states:
            return job
        assert time.monotonic() < deadline, f"job is {job['state']} ({job['step']}), not {states}: {job}"
        time.sleep(0.02)


def _done(server: EngineServer, job_id: str) -> dict[str, Any]:
    job = _wait(server, job_id, "done", "failed", "cancelled", "needs_confirmation")
    assert job["state"] == "done", job
    return job


class Events:
    def __init__(self, server: EngineServer, topics: str) -> None:
        self.client = WSClient(server, query=f"?topics={topics}")
        assert self.client.status == 101, self.client.body
        self.client.sock.settimeout(None)
        self.messages: list[dict[str, Any]] = []
        self._changed = threading.Condition()
        self._thread = threading.Thread(target=self._read, daemon=True, name="m2-flow-events")
        self._thread.start()

    def _read(self) -> None:
        try:
            while True:
                opcode, payload = self.client.recv()
                if opcode == OP_PING:
                    self.client.send(OP_PONG, payload)
                elif opcode == OP_TEXT:
                    with self._changed:
                        self.messages.append(json.loads(payload))
                        self._changed.notify_all()
                else:
                    return   # the close frame
        except (EOFError, OSError, ValueError):
            return

    def wait_for(self, matches: Callable[[dict[str, Any]], bool], *, after: int = 0, timeout: float = 15.0) -> int:
        """The index of the first message from ``after`` on that ``matches``."""
        deadline = time.monotonic() + timeout
        with self._changed:
            while True:
                found = next((i for i in range(after, len(self.messages)) if matches(self.messages[i])), None)
                if found is not None:
                    return found
                left = deadline - time.monotonic()
                assert left > 0, f"not there within {timeout}s: {[m['topic'] for m in self.messages[after:]]}"
                self._changed.wait(left)

    def mark(self) -> int:
        with self._changed:
            return len(self.messages)

    def of_job(self, job_id: str) -> list[dict[str, Any]]:
        with self._changed:
            return [m["data"] for m in self.messages if m["topic"] == "jobs" and m["data"]["id"] == job_id]

    def close(self) -> None:
        self.client.close()
        self._thread.join(timeout=5)


def _is(topic: str, **data: Any) -> Callable[[dict[str, Any]], bool]:
    """A message on ``topic`` whose ``data`` holds each of ``data``."""
    return lambda m: m["topic"] == topic and all(m["data"].get(k) == v for k, v in data.items())


def _job_ended(job_id: str, state: str = "done") -> Callable[[dict[str, Any]], bool]:
    return lambda m: m["topic"] == "jobs" and m["data"]["id"] == job_id and m["data"]["state"] == state


def _the_app(server: EngineServer) -> dict[str, Any]:
    apps = _ok(server, "GET", "/v0/apps")["apps"]
    assert [a["name"] for a in apps] == [APP]
    return apps[0]


def _venvs(fake_uv: FakeUv) -> int:
    return sum(1 for argv in fake_uv.argvs() if argv[:1] == ["venv"])


def test_m2_flow_from_sign_in_to_sign_out(engine: EngineServer, store: PrivateStore, fake_uv: FakeUv) -> None:
    # The harness rule: sim only, checked before the first step.
    health = _ok(engine, "GET", "/v0/health")
    assert health["sim_only"] is True
    assert M2_WORDS <= set(health["capabilities"])

    events = Events(engine, TOPICS)
    try:
        _flow(engine, store, fake_uv, events)
    finally:
        events.close()
    assert TOKEN not in json.dumps(events.messages)


def _flow(engine: EngineServer, store: PrivateStore, fake_uv: FakeUv, events: Events) -> None:
    catalog = _ok(engine, "GET", "/v0/catalog")
    assert (catalog["access"], catalog["private"]) == ("anonymous", False)
    assert [a["id"] for a in catalog["apps"]] == [KEY] and catalog["apps"][0]["latest"]["private"] is True
    assert _ok(engine, "GET", "/v0/account")["signed_in"] is False

    answer = _ok(engine, "POST", "/v0/account/login", {}, status=202)
    assert answer["device"]["user_code"] == "ABCD-1234"
    login = answer["job"]
    assert (login["kind"], login["steps"]) == ("login", ["wait", "save"])
    assert _done(engine, login["id"])["result"] == {"login": LOGIN}
    ended = events.wait_for(_job_ended(login["id"]))
    signed_in = events.wait_for(_is("account", event="changed", signed_in=True, login=LOGIN), after=ended)
    events.wait_for(_is("catalog", event="access", access="signed_in"), after=signed_in)
    assert credentials_path().exists()

    catalog = _ok(engine, "GET", "/v0/catalog")
    assert (catalog["access"], catalog["private"]) == ("anonymous", False)   # the same catalog, signed in or not
    assert [a["id"] for a in catalog["apps"]] == [KEY]
    assert catalog["apps"][0]["latest"]["version"] == "0.2.0"

    sheet = _ok(engine, "GET", f"/v0/catalog/{KEY}/preview?version=0.1.0&robot_id={ROBOT_ID}")
    assert (sheet["app"], sheet["version"], sheet["source"], sheet["listed"]) == (KEY, "0.1.0", "catalog", True)
    assert (sheet["signed_by"], sheet["installed"], sheet["target"]) == (OWNER, None, None)
    assert sheet["confirm"] == {"required": True, "reasons": ["first_install"]}

    mark = events.mark()
    install = _job(engine, "POST", "/v0/apps/install",
                   {"ref": KEY, "version": "0.1.0", "robot_id": ROBOT_ID, "replace": False, "accepted": None})
    assert (install["kind"], install["target"], install["steps"]) == ("install", KEY, INSTALL_STEPS)
    waiting = _wait(engine, install["id"], "needs_confirmation", "done", "failed")
    assert (waiting["state"], waiting["step"]) == ("needs_confirmation", "resolve")
    assert waiting["confirmation"] == {"id": "1", "kind": "install_sheet", "reasons": ["first_install"],
                                       "sheet": sheet}
    assert not store.server.requests_for(f"{APP}-0.1.0.mrbot")
    _ok(engine, "POST", f"/v0/jobs/{install['id']}/confirm", {"accept": True, "confirmation_id": "1"})
    installed = _done(engine, install["id"])
    assert installed["result"] == {"name": APP, "key": KEY, "version": "0.1.0", "path": str(apps_root() / APP),
        "left_out": []}
    assert installed_once_path().exists()
    events.wait_for(_job_ended(install["id"]), after=mark)
    seen = events.of_job(install["id"])
    assert list(dict.fromkeys(s["step"] for s in seen if s["step"])) == INSTALL_STEPS
    assert "needs_confirmation" in [s["state"] for s in seen]
    events.wait_for(lambda m: m["topic"] == "apps" and APP in m["data"].get("added", []), after=mark)
    events.wait_for(lambda m: m["topic"] == "apps" and m["data"].get("event") == "env"
                    and m["data"]["name"] == APP and m["data"]["env"]["state"] == "ready", after=mark)

    # The package came through the API with the token; the short-lived link got none.
    asset_calls = [h for p, h in store.server.requests if p.startswith(f"/api/repos/{OWNER}/{APP}/releases/assets/")]
    assert asset_calls and all(h.get("Authorization") == f"Bearer {TOKEN}" for h in asset_calls)
    links = [h for p, h in store.server.requests if p.startswith(f"/_private/{OWNER}/{APP}/")]
    assert links and not any("Authorization" in h for h in links)

    app = _the_app(engine)
    assert (app["version"], app["key"], app["running"], app["data_dir"]) == ("0.1.0", KEY, False, None)
    origin = app["origin"]
    assert (origin["source"], origin["owner"], origin["signed_by"], origin["via"], origin["robot_id"]) == (
        "store", OWNER, OWNER, "app", ROBOT_ID)
    assert app["env"]["state"] == "ready" and app["env"]["error"] is None
    first_env = app["env"]["key"]

    updates = _ok(engine, "GET", "/v0/apps/updates")["updates"]
    assert [(u["name"], u["key"], u["installed"], u["latest"]["version"], u["notes"], u["needs_engine"],
             u["running"]) for u in updates] == [(APP, KEY, "0.1.0", "0.2.0", NOTES, False, False)]

    # Update with the sheet the window showed: no pause, the version before is kept as the backup.
    accepted = _ok(engine, "GET", f"/v0/catalog/{KEY}/preview")["digest"]
    update = _job(engine, "POST", f"/v0/apps/{APP}/update", {"accepted": accepted})
    assert (update["kind"], update["target"], update["steps"]) == ("update", APP, INSTALL_STEPS)
    assert _done(engine, update["id"])["result"] == {
        "name": APP, "key": KEY, "version": "0.2.0", "path": str(apps_root() / APP), "left_out": []}
    app = _the_app(engine)
    assert (app["version"], app["backup_version"], app["whats_new"]) == ("0.2.0", "0.1.0", NOTES)
    assert app["origin"]["robot_id"] == ROBOT_ID   # still the robot it was installed for
    assert app["env"]["state"] == "ready" and app["env"]["key"] != first_env
    assert _ok(engine, "GET", "/v0/apps/updates")["updates"] == []

    made = _venvs(fake_uv)
    rollback = _job(engine, "POST", f"/v0/apps/{APP}/rollback", {})
    assert (rollback["kind"], rollback["target"], rollback["steps"]) == ("rollback", APP, ["swap", "python"])
    assert _done(engine, rollback["id"])["result"] == {"name": APP, "key": KEY, "version": "0.1.0"}
    app = _the_app(engine)
    assert (app["version"], app["backup_version"]) == ("0.1.0", "0.2.0")
    assert (app["env"]["state"], app["env"]["key"]) == ("ready", first_env)
    assert _venvs(fake_uv) == made

    data = app_data_dir(APP)
    data.mkdir(parents=True)
    (data / "waves.txt").write_text("12\n", encoding="utf-8")   # what a run would have left there
    mark = events.mark()
    uninstall = _job(engine, "DELETE", f"/v0/apps/{APP}", {})
    assert (uninstall["kind"], uninstall["target"], uninstall["steps"]) == ("uninstall", APP, ["remove"])
    assert _done(engine, uninstall["id"])["result"] == {"name": APP, "key": KEY, "version": "0.1.0", "data_kept": True}
    assert _ok(engine, "GET", "/v0/apps")["apps"] == []
    assert not (apps_root() / APP).exists() and not (apps_root() / f"{APP}.backup").exists()
    assert not (envs_root() / APP).exists()
    assert (data / "waves.txt").read_text(encoding="utf-8") == "12\n"
    events.wait_for(lambda m: m["topic"] == "apps" and APP in m["data"].get("removed", []), after=mark)

    # Sign out: the catalog stays readable; the private app's package needs the sign-in again.
    mark = events.mark()
    assert _ok(engine, "POST", "/v0/account/logout", {}) == {"signed_in": False, "key_removed": False}
    signed_out = events.wait_for(_is("account", event="changed", signed_in=False, login=""), after=mark)
    events.wait_for(_is("catalog", event="access", access="anonymous"), after=signed_out)
    assert not credentials_path().exists()
    assert _ok(engine, "GET", "/v0/account")["signed_in"] is False
    assert _ok(engine, "GET", "/v0/catalog?refresh=1")["apps"][0]["id"] == KEY
    read = [h for p, h in store.server.requests if p.split("?")[0] == CATALOG_PATH]
    assert len(read) >= 2 and not any("Authorization" in h for h in read)   # never with the token

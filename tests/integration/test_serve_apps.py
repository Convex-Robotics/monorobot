"""Installed apps over HTTP: ``GET /v0/apps``, updates, and the rollback, uninstall and env jobs.

Environments are built with the fake ``uv`` and without robot extras; the catalog is a local HTTP server.
Nothing leaves this computer.
"""

from __future__ import annotations

import http.client
import json
import re
import shutil
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from monorobot.cli.init import init_project
from monorobot.packaging import envs
from monorobot.packaging.build import build_mrbot
from monorobot.packaging.install import INSTALL_RECORD, InstallOrigin, app_running, install_mrbot, installed_app
from monorobot.paths import app_data_dir, apps_root, envs_root
from monorobot.serve.deps import ServeDeps
from monorobot.serve.server import EngineServer
from monorobot.store.catalog import CATALOG_SCHEMA
from tests.e2e.wsclient import WSClient
from tests.unit.fake_uv import FakeUv, write_fake_uv
from tests.unit.store_helpers import LocalServer, local_server, store_at  # noqa: F401 (a fixture)

pytestmark = pytest.mark.integration

SHA = "c" * 64
STORE = InstallOrigin("store", owner="acme", signed_by="acme", via="app", robot_id="sim-follower-1")


def _package(root: Path, name: str = "wave", version: str = "0.1.0", *, whats_new: str = "",
             leader: bool = False) -> Path:
    project = init_project(name, parent=root / f"src-{name}-{version}")
    py = project / "pyproject.toml"
    text = re.sub(r'(?m)^version = ".*"$', f'version = "{version}"', py.read_text())
    if whats_new:
        text += f'\n[tool.monorobot]\nwhats_new = "{whats_new}"\n'
    py.write_text(text, encoding="utf-8")
    if leader:
        yaml = project / "robot.yaml"
        yaml.write_text(yaml.read_text() + "also_uses:\n  - {name: leader, type: hf_so101_leader}\n", encoding="utf-8")
    return build_mrbot(project, author_handle="acme")


class Apps:
    """Installs app versions straight into the test's home, as an install job would leave them."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def install(self, name: str = "wave", version: str = "0.1.0", *, origin: InstallOrigin = STORE,
                env: bool = True, **package: Any) -> Path:
        """Install ``name`` at ``version`` (over an earlier one, which becomes the backup), with its env built."""
        update = installed_app(name) is not None
        path, _ = install_mrbot(_package(self.root, name, version, **package), origin=origin, replace=update)
        if env:
            envs.build_env(name, path)
        return path


def _listing(app: str, version: str, *, monorobot: str = ">=0.1.0", notes: str = "") -> dict[str, Any]:
    base = f"https://github.com/acme/{app}/releases/download/v{version}/{app}-{version}"
    entry = {
        "mrbot_url": f"{base}.mrbot", "sha256": SHA, "size": 4096, "sig_url": f"{base}.mrbot.sig",
        "monorobot": monorobot, "published_at": "2026-10-01T00:00:00+00:00",
    }
    if notes:
        entry["notes"] = notes   # the manifest's whats_new, as push lists it
    return entry


class Catalog:
    def __init__(self, server: LocalServer) -> None:
        self.server = server
        self.apps: dict[str, Any] = {}
        self.write()

    def list(self, app: str, *versions: str, **fields: Any) -> None:
        """List ``acme/<app>`` with ``versions`` (the last is the latest); ``fields`` go to the latest."""
        listed = {v: _listing(app, v) for v in versions}
        listed[versions[-1]] = _listing(app, versions[-1], **fields)
        self.apps[f"acme/{app}"] = {
            "description": app, "robots": ["hf_so101_follower"], "repo": f"https://github.com/acme/{app}",
            "latest": versions[-1], "versions": listed,
        }
        self.write()

    def write(self) -> None:
        catalog = {"schema": CATALOG_SCHEMA, "updated": "", "apps": self.apps}
        (self.server.root / "catalog.json").write_text(json.dumps(catalog), encoding="utf-8")


@pytest.fixture
def catalog(local_server: LocalServer, monkeypatch) -> Catalog:  # noqa: F811
    store_at(local_server, monkeypatch)
    return Catalog(local_server)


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


@pytest.fixture
def apps(tmp_path: Path, fake_uv: FakeUv) -> Apps:
    return Apps(tmp_path)


@pytest.fixture
def engine(catalog: Catalog, fake_uv: FakeUv) -> Iterator[EngineServer]:
    server = EngineServer(deps=ServeDeps(), apps_poll_interval=0.05)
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


def _get(server: EngineServer, path: str) -> Any:
    status, answer = _call(server, "GET", path)
    assert status == 200, answer
    return answer


def _start(server: EngineServer, method: str, path: str) -> dict[str, Any]:
    status, answer = _call(server, method, path, {})
    assert status == 202, answer
    assert list(answer) == ["job"]
    return answer["job"]


def _wait(server: EngineServer, job_id: str, *states: str, timeout: float = 20.0) -> dict[str, Any]:
    states = states or ("done", "failed", "cancelled")
    deadline = time.monotonic() + timeout
    while True:
        job = _get(server, f"/v0/jobs/{job_id}")["job"]
        if job["state"] in states:
            return job
        assert time.monotonic() < deadline, f"job is {job['state']} ({job['step']}), not {states}: {job}"
        time.sleep(0.02)


def _until_sleeping(fake_uv: FakeUv, timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while fake_uv.pid() is None:
        assert time.monotonic() < deadline, "the fake uv never started its install"
        time.sleep(0.02)


def _app(server: EngineServer, name: str) -> dict[str, Any]:
    return {a["name"]: a for a in _get(server, "/v0/apps")["apps"]}[name]


def _version(name: str, *, backup: bool = False) -> str | None:
    folder = apps_root() / (f"{name}.backup" if backup else name)
    try:
        return json.loads((folder / "manifest.json").read_text())["version"]
    except FileNotFoundError:
        return None


def _venvs(fake_uv: FakeUv) -> int:
    return sum(1 for argv in fake_uv.argvs() if argv[:1] == ["venv"])


def test_a_store_app_says_where_it_came_from_its_env_and_its_data_folder(engine: EngineServer, apps: Apps) -> None:
    apps.install(whats_new="Waves both ways.", leader=True)
    wave = _app(engine, "wave")

    assert wave["ok"] is True and wave["version"] == "0.1.0"
    assert wave["key"] == "acme/wave"
    origin = wave.pop("origin")
    installed_at = origin.pop("installed_at")
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d.*", installed_at)
    assert origin == {"source": "store", "owner": "acme", "signed_by": "acme", "via": "app",
                      "robot_id": "sim-follower-1"}
    assert wave["also_uses"] == [{"name": "leader", "type": "hf_so101_leader", "required": True}]
    assert (wave["remix_of"], wave["whats_new"]) == ("", "Waves both ways.")
    env = wave["env"]
    assert env["state"] == "ready" and env["error"] is None
    assert env["key"] == envs.read_pointer("wave").active
    assert isinstance(env["built_at"], int)
    assert (wave["running"], wave["run_ids"], wave["ran_on"], wave["last_run"]) == (False, [], [], None)
    assert wave["data_dir"] is None   # made just before the first run

    app_data_dir("wave").mkdir(parents=True)
    with app_running("wave"):
        wave = _app(engine, "wave")
    assert wave["running"] is True
    assert wave["data_dir"] == str(app_data_dir("wave"))


def test_apps_from_the_command_line_from_a_file_and_broken_folders(engine: EngineServer, apps: Apps) -> None:
    apps.install("fromfile", origin=InstallOrigin("file", owner="acme"), env=False)
    apps.install("pulled", origin=InstallOrigin("store", owner="acme"), env=False)
    old = apps.install("old", origin=InstallOrigin("store", owner="acme"), env=False)
    record = json.loads((old / INSTALL_RECORD).read_text())
    del record["via"], record["robot_id"]          # written before those fields existed
    (old / INSTALL_RECORD).write_text(json.dumps(record))
    (apps_root() / "bare").mkdir()

    listed = {a["name"]: a for a in _get(engine, "/v0/apps")["apps"]}
    assert (listed["fromfile"]["key"], listed["fromfile"]["origin"]["source"], listed["fromfile"]["origin"]["via"]) \
        == (None, "file", "cli")
    assert (listed["pulled"]["key"], listed["pulled"]["origin"]["via"]) == ("acme/pulled", "cli")
    assert (listed["old"]["origin"]["via"], listed["old"]["origin"]["robot_id"]) == ("cli", "")
    assert all(listed[n]["env"] == {"state": "missing", "key": None, "built_at": None, "error": None}
               for n in ("fromfile", "pulled", "old"))

    bare = listed["bare"]
    assert bare["ok"] is False and bare["problem"]
    assert (bare["key"], bare["origin"]["source"], bare["also_uses"], bare["whats_new"]) == (None, "unknown", [], "")
    assert bare["env"]["state"] == "missing"
    assert (bare["running"], bare["data_dir"]) == (False, None)


def test_a_stale_env_and_a_failed_one(engine: EngineServer, apps: Apps, fake_uv: FakeUv) -> None:
    apps.install()
    stamp_file = envs.env_dir("wave", envs.read_pointer("wave").active) / envs.STAMP_FILE
    stamp = json.loads(stamp_file.read_text())
    stamp["engine_version"] = "0.0.1"
    stamp_file.write_text(json.dumps(stamp))
    assert _app(engine, "wave")["env"]["state"] == "stale"

    fake_uv.configure(install_exit=1, install_lines=["error: no space in the cache"])
    job = _wait(engine, _start(engine, "POST", "/v0/apps/wave/env")["id"])
    assert job["error"]["code"] == "env_failed"
    env = _app(engine, "wave")["env"]
    assert env["state"] == "failed"
    assert (env["error"]["code"], env["error"]["info"]) == ("env_failed", {"reason": "other"})


def test_updates_lists_store_apps_the_catalog_has_newer(engine: EngineServer, apps: Apps, catalog: Catalog) -> None:
    apps.install("wave", env=False)
    apps.install("hello", env=False)
    apps.install("pick", origin=InstallOrigin("file", owner="acme"), env=False)   # from a file: never an update
    apps.install("solo", env=False)                                              # the catalog doesn't list it
    catalog.list("wave", "0.1.0", "0.2.0", notes="Waves both ways.")
    catalog.list("hello", "0.1.0", "0.3.0", monorobot=">=99")
    catalog.list("pick", "0.9.0")

    with app_running("hello"):
        answer = _get(engine, "/v0/apps/updates?refresh=1")
    assert answer["source"] == "network"
    assert isinstance(answer["fetched_at"], int) and isinstance(answer["checked_at"], int)
    found = {u["name"]: u for u in answer["updates"]}
    assert sorted(found) == ["hello", "wave"]
    wave = found["wave"]
    assert (wave["key"], wave["installed"], wave["notes"], wave["needs_engine"], wave["running"]) == (
        "acme/wave", "0.1.0", "Waves both ways.", False, False)
    assert wave["latest"]["version"] == "0.2.0" and wave["latest"]["notes"] == "Waves both ways."
    assert (found["hello"]["needs_engine"], found["hello"]["running"]) == (True, True)

    catalog.list("wave", "0.1.0")
    catalog.list("hello", "0.1.0")
    assert _get(engine, "/v0/apps/updates?refresh=1")["updates"] == []


def test_updates_answers_catalog_errors_as_the_catalog_does(engine: EngineServer, catalog: Catalog) -> None:
    (catalog.server.root / "catalog.json").unlink()
    status, answer = _call(engine, "GET", "/v0/apps/updates")
    assert (status, answer["error"]["code"]) == (503, "store_unavailable")


def test_rollback_swaps_back_and_points_at_the_env_it_had(engine: EngineServer, apps: Apps, fake_uv: FakeUv) -> None:
    apps.install(version="0.1.0")
    first = envs.read_pointer("wave").active
    apps.install(version="0.2.0")
    second = envs.read_pointer("wave").active
    made = _venvs(fake_uv)

    job = _start(engine, "POST", "/v0/apps/wave/rollback")
    assert (job["kind"], job["target"], job["steps"]) == ("rollback", "wave", ["swap", "python"])
    done = _wait(engine, job["id"])
    assert done["result"] == {"name": "wave", "key": "acme/wave", "version": "0.1.0"}
    assert (_version("wave"), _version("wave", backup=True)) == ("0.1.0", "0.2.0")
    assert envs.read_pointer("wave") == envs.Pointer(active=first, previous=second)
    assert _venvs(fake_uv) == made                       # no rebuild
    assert _app(engine, "wave")["env"]["state"] == "ready"

    again = _wait(engine, _start(engine, "POST", "/v0/apps/wave/rollback")["id"])   # and forward again
    assert again["result"]["version"] == "0.2.0"
    assert envs.read_pointer("wave").active == second


def test_rollback_builds_the_env_again_when_the_earlier_one_is_gone(
    engine: EngineServer, apps: Apps, fake_uv: FakeUv,
) -> None:
    apps.install(version="0.1.0")
    first = envs.read_pointer("wave").active
    apps.install(version="0.2.0")
    shutil.rmtree(envs.env_dir("wave", first))
    made = _venvs(fake_uv)

    done = _wait(engine, _start(engine, "POST", "/v0/apps/wave/rollback")["id"])
    assert done["state"] == "done", done
    assert _venvs(fake_uv) == made + 1
    assert envs.env_status("wave").state == "ready"
    assert _version("wave") == "0.1.0"


def test_a_rollback_whose_env_fails_or_is_cancelled_changes_nothing(
    engine: EngineServer, apps: Apps, fake_uv: FakeUv,
) -> None:
    apps.install(version="0.1.0")
    first = envs.read_pointer("wave").active
    apps.install(version="0.2.0")
    shutil.rmtree(envs.env_dir("wave", first))

    fake_uv.configure(install_exit=1)
    client = WSClient(engine, query="?topics=apps")
    try:
        assert client.recv_json()["topic"] == "system"
        failed = _wait(engine, _start(engine, "POST", "/v0/apps/wave/rollback")["id"])
        states: list[str] = []
        while states[-1:] != ["ready"]:
            message = client.recv_json()
            if message["data"].get("event") == "env":
                states.append(message["data"]["env"]["state"])
    finally:
        client.close()
    assert (failed["state"], failed["step"], failed["error"]["code"]) == ("failed", "python", "env_failed")
    assert states == ["building", "failed", "ready"]   # the window learns it has its env again
    assert (_version("wave"), _version("wave", backup=True)) == ("0.2.0", "0.1.0")
    assert envs.env_status("wave").state == "ready"   # the env it had

    fake_uv.configure(install_exit=None, sleep=30)
    job = _start(engine, "POST", "/v0/apps/wave/rollback")
    _until_sleeping(fake_uv)
    _call(engine, "POST", f"/v0/jobs/{job['id']}/cancel", {})
    assert _wait(engine, job["id"])["state"] == "cancelled"
    assert (_version("wave"), _version("wave", backup=True)) == ("0.2.0", "0.1.0")
    assert envs.env_status("wave").state == "ready"


def test_rollback_refusals(engine: EngineServer, apps: Apps, fake_uv: FakeUv) -> None:
    status, answer = _call(engine, "POST", "/v0/apps/wave/rollback", {})
    assert (status, answer["error"]["code"]) == (404, "not_installed")

    apps.install(version="0.1.0")
    status, answer = _call(engine, "POST", "/v0/apps/wave/rollback", {})
    assert (status, answer["error"]["code"]) == (409, "no_backup")

    apps.install(version="0.2.0")
    with app_running("wave"):
        status, answer = _call(engine, "POST", "/v0/apps/wave/rollback", {})
    assert (status, answer["error"]["code"], answer["error"]["info"]) == (409, "app_running", {"name": "wave"})

    shutil.rmtree(envs_root() / "wave")
    fake_uv.configure(sleep=30)
    busy = _start(engine, "POST", "/v0/apps/wave/env")
    _until_sleeping(fake_uv)
    status, answer = _call(engine, "POST", "/v0/apps/wave/rollback", {})
    assert (status, answer["error"]["code"], answer["error"]["info"]) == (409, "busy", {"job_id": busy["id"]})
    _call(engine, "POST", f"/v0/jobs/{busy['id']}/cancel", {})
    _wait(engine, busy["id"])


def test_uninstall_removes_the_app_its_backup_and_envs_and_keeps_its_data(engine: EngineServer, apps: Apps) -> None:
    apps.install(version="0.1.0")
    apps.install(version="0.2.0")
    (app_data_dir("wave")).mkdir(parents=True)
    (app_data_dir("wave") / "notes.txt").write_text("keep me")

    job = _start(engine, "DELETE", "/v0/apps/wave")
    assert (job["kind"], job["target"], job["steps"]) == ("uninstall", "wave", ["remove"])
    done = _wait(engine, job["id"])
    assert done["result"] == {"name": "wave", "key": "acme/wave", "version": "0.2.0", "data_kept": True}
    assert not (apps_root() / "wave").exists() and not (apps_root() / "wave.backup").exists()
    assert not (envs_root() / "wave").exists()
    assert (app_data_dir("wave") / "notes.txt").read_text() == "keep me"
    assert _get(engine, "/v0/apps")["apps"] == []


def test_uninstall_of_an_app_that_never_ran_keeps_no_data(engine: EngineServer, apps: Apps) -> None:
    apps.install("pick", origin=InstallOrigin("file", owner="acme"), env=False)
    done = _wait(engine, _start(engine, "DELETE", "/v0/apps/pick")["id"])
    assert done["result"] == {"name": "pick", "key": None, "version": "0.1.0", "data_kept": False}


def test_uninstall_refusals(engine: EngineServer, apps: Apps, fake_uv: FakeUv) -> None:
    status, answer = _call(engine, "DELETE", "/v0/apps/wave", {})
    assert (status, answer["error"]["code"]) == (404, "not_installed")
    status, answer = _call(engine, "DELETE", "/v0/apps/Not-An-App", {})
    assert (status, answer["error"]["code"]) == (404, "not_installed")

    apps.install(env=False)
    with app_running("wave"):
        status, answer = _call(engine, "DELETE", "/v0/apps/wave", {})
    assert (status, answer["error"]["code"], answer["error"]["info"]) == (409, "app_running", {"name": "wave"})

    fake_uv.configure(sleep=30)
    busy = _start(engine, "POST", "/v0/apps/wave/env")
    _until_sleeping(fake_uv)
    status, answer = _call(engine, "DELETE", "/v0/apps/wave", {})
    assert (status, answer["error"]["code"], answer["error"]["info"]) == (409, "busy", {"job_id": busy["id"]})
    _call(engine, "POST", f"/v0/jobs/{busy['id']}/cancel", {})
    assert _wait(engine, busy["id"])["state"] == "cancelled"
    assert _version("wave") == "0.1.0"


def test_the_env_job_sets_an_app_up(engine: EngineServer, apps: Apps) -> None:
    apps.install(env=False)
    assert _app(engine, "wave")["env"]["state"] == "missing"
    job = _start(engine, "POST", "/v0/apps/wave/env")
    assert (job["kind"], job["target"], job["steps"]) == ("env", "wave", ["python"])
    done = _wait(engine, job["id"])
    key = envs.read_pointer("wave").active
    assert done["result"] == {"name": "wave", "key": "acme/wave", "env_key": key, "left_out": []}
    assert _app(engine, "wave")["env"]["state"] == "ready"

    again = _wait(engine, _start(engine, "POST", "/v0/apps/wave/env")["id"])   # ready already: nothing to build
    assert again["result"]["env_key"] == key


def test_an_env_job_waits_queued_behind_another_build(engine: EngineServer, apps: Apps, fake_uv: FakeUv) -> None:
    apps.install("wave", env=False)
    apps.install("hello", env=False)
    fake_uv.configure(sleep=30)
    first = _start(engine, "POST", "/v0/apps/wave/env")
    _until_sleeping(fake_uv)
    second = _start(engine, "POST", "/v0/apps/hello/env")
    time.sleep(0.3)
    assert _get(engine, f"/v0/jobs/{second['id']}")["job"]["state"] == "queued"

    fake_uv.configure(sleep=None)
    _call(engine, "POST", f"/v0/jobs/{first['id']}/cancel", {})
    assert _wait(engine, first["id"])["state"] == "cancelled"
    assert _wait(engine, second["id"])["state"] == "done"
    assert envs.env_status("wave").state == "missing"
    assert envs.env_status("hello").state == "ready"


def test_an_env_another_program_is_setting_up_fails_busy_with_no_job(
    engine: EngineServer, apps: Apps, fake_uv: FakeUv,
) -> None:
    import fcntl

    apps.install(env=False)
    (envs_root() / "wave").mkdir(parents=True)
    with open(envs_root() / "wave" / envs.LOCK_FILE, "w") as held:     # a terminal `monorobot install --env`
        fcntl.flock(held, fcntl.LOCK_EX)
        job = _wait(engine, _start(engine, "POST", "/v0/apps/wave/env")["id"])
    assert (job["state"], job["error"]["code"]) == ("failed", "busy")
    assert job["error"]["info"] == {"job_id": None, "reason": "another_program"}
    assert fake_uv.calls() == []
    assert _wait(engine, _start(engine, "POST", "/v0/apps/wave/env")["id"])["state"] == "done"


def test_env_refusals(engine: EngineServer, apps: Apps, monkeypatch, tmp_path: Path) -> None:
    status, answer = _call(engine, "POST", "/v0/apps/wave/env", {})
    assert (status, answer["error"]["code"]) == (404, "not_installed")

    apps.install(env=False)
    monkeypatch.delenv(envs.UV_ENV)
    monkeypatch.setenv("PATH", str(tmp_path / "nothing-here"))
    status, answer = _call(engine, "POST", "/v0/apps/wave/env", {})
    assert (status, answer["error"]["code"]) == (503, "no_uv")
    assert _get(engine, "/v0/jobs")["jobs"] == []


def test_the_apps_topic_follows_an_env_build(engine: EngineServer, apps: Apps) -> None:
    apps.install(env=False)
    client = WSClient(engine, query="?topics=apps")
    try:
        assert client.recv_json()["topic"] == "system"
        job = _start(engine, "POST", "/v0/apps/wave/env")
        seen: list[dict[str, Any]] = []
        deadline = time.monotonic() + 20
        while not seen or seen[-1]["env"]["state"] not in ("ready", "failed"):
            assert time.monotonic() < deadline, seen
            message = client.recv_json()
            if message["data"].get("event") == "env":
                seen.append(message["data"])
    finally:
        client.close()
    _wait(engine, job["id"])
    key = envs.read_pointer("wave").active
    assert [(e["name"], e["env"]["state"], e["env"]["key"]) for e in seen] == [
        ("wave", "building", key), ("wave", "ready", key)]
    assert isinstance(seen[-1]["env"]["built_at"], int)


def test_health_lists_the_install_and_envs_words(engine: EngineServer) -> None:
    words = _get(engine, "/v0/health")["capabilities"]
    assert {"catalog", "apps", "jobs", "install", "envs", "account"} <= set(words)

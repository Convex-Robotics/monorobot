"""The install and update jobs end to end, against a local store of signed packages and a fake GitHub."""

from __future__ import annotations

import http.client
import json
import os
import re
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
import yaml

from monorobot.cli.init import init_project
from monorobot.packaging import envs
from monorobot.packaging.build import build_mrbot
from monorobot.packaging.hashing import sha256_file
from monorobot.packaging.install import (
    InstallOrigin,
    app_running,
    install_mrbot,
    installed_app,
    read_manifest,
    read_origin,
)
from monorobot.packaging.signing import sign_file
from monorobot.paths import apps_root, cache_root, envs_root
from monorobot.serve.deps import ServeDeps
from monorobot.serve.install import declared_from_manifest, installed_once_path
from monorobot.serve.server import EngineServer
from monorobot.store.auth import Credentials, save_credentials
from monorobot.store.catalog import CATALOG_SCHEMA, declared_fields
from monorobot.store.errors import SignerKeysUnavailable
from tests.e2e.wsclient import WSClient
from tests.unit.fake_uv import FakeUv, write_fake_uv
from tests.unit.store_helpers import (  # noqa: F401 (a fixture)
    FakeGitHub,
    LocalServer,
    local_server,
    make_ed25519_key,
    requires_sshsig,
    store_at,
)

# Every package in the store is signed: verifying needs `ssh-keygen -Y`.
pytestmark = [pytest.mark.integration, requires_sshsig]

STEPS = ["resolve", "download", "verify", "install", "python"]
CAMERA = {"required": [], "optional": ["camera"]}


@dataclass
class Store:
    server: LocalServer
    gh: FakeGitHub
    key: Path
    root: Path
    apps: dict[str, dict[str, Any]] = field(default_factory=dict)

    def publish(
        self,
        app: str,
        version: str,
        *,
        handle: str = "acme",
        signed: bool = True,
        monorobot: str | None = None,
        declared: dict[str, Any] | None = None,
        noise: int = 0,
        python: str | None = None,
        private: bool = False,
        tool: str = "",
        robot: str | None = None,
    ) -> Path:
        """Build ``app``, serve it as a release asset and list it in the catalog.

        ``declared`` replaces what the listing says the package declares (``{}``: nothing, as older listings).
        ``private`` lists the version with ``"private": true``; the package is still served at its public URL.
        """
        built = self.build(app, version, handle=handle, noise=noise, python=python, tool=tool, robot=robot)
        manifest = read_manifest(built)
        url = f"{self.server.url}/{handle}/{app}/releases/download/v{version}/{app}-{version}.mrbot"
        served = self.server.root / handle / app / "releases" / "download" / f"v{version}" / built.name
        served.parent.mkdir(parents=True, exist_ok=True)
        served.write_bytes(built.read_bytes())
        if signed:
            sign_file(served, self.key)
        digest, size = sha256_file(served)
        entry = {
            "mrbot_url": url, "sha256": digest, "size": size, "sig_url": f"{url}.sig" if signed else None,
            "signed_by": handle, "monorobot": monorobot or manifest.compat.monorobot,
            "published_at": "2026-10-01T00:00:00+00:00",
            **(declared_fields(manifest) if declared is None else declared),
            **({"private": True} if private else {}),
        }
        listing = self.apps.setdefault(f"{handle}/{app}", {
            "description": f"{app} by {handle}", "robots": list(manifest.compat.robots),
            "repo": f"https://github.com/{handle}/{app}", "versions": {},
        })
        listing["versions"][version] = entry
        listing["latest"] = max(listing["versions"], key=lambda v: tuple(int(p) for p in v.split(".")))
        if (handle, app) not in self.gh.repos:
            self.gh.add_repo(handle, app)
        self.write()
        return served

    def build(
        self, app: str, version: str, *, handle: str = "acme", noise: int = 0, python: str | None = None,
        tool: str = "", robot: str | None = None,
    ) -> Path:
        """``tool``: lines for ``[tool.monorobot]``; ``robot``: the main robot type, in robot.yaml."""
        project = init_project(app, parent=self.root / f"src-{handle}-{app}-{version}")
        if robot is not None:
            config = yaml.safe_load((project / "robot.yaml").read_text())
            config["robot"] = {"type": robot, "isolate": True, "kwargs": {}}
            (project / "robot.yaml").write_text(yaml.safe_dump(config))
        py = project / "pyproject.toml"
        text = re.sub(r'(?m)^version = ".*"$', f'version = "{version}"', py.read_text())
        if python is not None or tool:
            text += "\n[tool.monorobot]\n" + (f'python = "{python}"\n' if python is not None else "") + tool
        py.write_text(text, encoding="utf-8")
        if noise:
            (project / "weights").mkdir()
            (project / "weights" / "noise.bin").write_bytes(os.urandom(noise))
        return build_mrbot(project, author_handle=handle)

    def release(
        self, app: str, version: str, *, handle: str = "acme", signed: bool = True, private: bool = False,
        draft: bool = False, **build: Any,
    ) -> Path:
        """Release ``app`` on its repo unlisted, as ``monorobot push`` leaves it: the package and its signature."""
        built = self.build(app, version, handle=handle, **build)
        if (handle, app) not in self.gh.repos:
            self.gh.add_repo(handle, app, private=private)
        package = self.root / "releases" / handle / version / built.name
        package.parent.mkdir(parents=True, exist_ok=True)
        package.write_bytes(built.read_bytes())
        release = self.gh.create_release(handle, app, tag=f"v{version}", name=f"v{version}", body="", draft=draft)
        release["published_at"] = "2026-10-02T00:00:00Z"
        self.gh.upload_release_asset(handle, app, release["id"], package)
        if signed:
            sign_file(package, self.key)
            self.gh.upload_release_asset(handle, app, release["id"], package.with_name(package.name + ".sig"))
        return self.gh._asset_dir(handle, app, release) / package.name

    def write(self) -> None:
        catalog = {"schema": CATALOG_SCHEMA, "updated": "", "apps": self.apps}
        (self.server.root / "catalog.json").write_text(json.dumps(catalog), encoding="utf-8")


@pytest.fixture
def store(local_server: LocalServer, monkeypatch, tmp_path: Path) -> Store:  # noqa: F811
    gh = FakeGitHub(local_server)
    (tmp_path / "keys").mkdir()
    key, pub = make_ed25519_key(tmp_path / "keys", "maker")
    gh.keys["acme"] = [pub]
    gh.keys["lowtorque"] = [pub]
    found = Store(local_server, gh, key, tmp_path)
    found.write()
    store_at(local_server, monkeypatch)
    return found


@pytest.fixture
def fake_uv(tmp_path: Path, monkeypatch) -> Iterator[FakeUv]:
    for var in (envs.ENGINE_WHEEL_ENV, envs.ENGINE_SOURCE_ENV, envs.ENGINE_ID_ENV, envs.PYTHON_ENV, "UV_CACHE_DIR"):
        monkeypatch.delenv(var, raising=False)
    fake = write_fake_uv(tmp_path / "fake-uv")
    monkeypatch.setenv(envs.UV_ENV, str(fake.path))
    envs.reset_marks()
    yield fake
    envs.reset_marks()


def _factory(gh: FakeGitHub):
    def make(token: str | None) -> FakeGitHub:
        gh.token = token   # signed out: None, as serve's session says
        return gh
    return make


@pytest.fixture
def engine(store: Store, fake_uv: FakeUv, switch_env) -> Iterator[EngineServer]:
    switch_env(MONOROBOT_ENV_NO_ROBOT_EXTRAS="1")
    server = EngineServer(deps=ServeDeps(github_factory=_factory(store.gh)), apps_poll_interval=0.05)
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


def _start(server: EngineServer, path: str, body: dict[str, Any]) -> dict[str, Any]:
    status, answer = _call(server, "POST", path, body)
    assert status == 202, answer
    assert list(answer) == ["job"]
    return answer["job"]


def _install(server: EngineServer, ref: str = "acme/wave", **body: Any) -> dict[str, Any]:
    return _start(server, "/v0/apps/install", {"ref": ref, **body})


def _job(server: EngineServer, job_id: str) -> dict[str, Any]:
    status, answer = _call(server, "GET", f"/v0/jobs/{job_id}")
    assert status == 200, answer
    return answer["job"]


def _wait(server: EngineServer, job_id: str, *states: str, timeout: float = 20.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while True:
        job = _job(server, job_id)
        if job["state"] in states:
            return job
        assert time.monotonic() < deadline, f"job is {job['state']} ({job['step']}), not {states}: {job}"
        time.sleep(0.02)


def _confirm(server: EngineServer, job: dict[str, Any], *, accept: bool = True) -> dict[str, Any]:
    body: dict[str, Any] = {"accept": accept}
    if accept:
        body["confirmation_id"] = job["confirmation"]["id"]
    status, answer = _call(server, "POST", f"/v0/jobs/{job['id']}/confirm", body)
    assert status == 200, answer
    return answer["job"]


def _sheet(server: EngineServer, ref: str = "acme/wave") -> dict[str, Any]:
    status, sheet = _call(server, "GET", f"/v0/catalog/{ref}/preview")
    assert status == 200, sheet
    return sheet


def _refresh(server: EngineServer) -> None:
    status, answer = _call(server, "GET", "/v0/catalog?refresh=1")
    assert status == 200, answer


def _installed_once() -> None:
    installed_once_path().parent.mkdir(parents=True, exist_ok=True)
    installed_once_path().write_text("")


def _version_of(name: str) -> str | None:
    found = installed_app(name)
    return found.version if found is not None else None


def _backup_version(name: str) -> str | None:
    backup = apps_root() / f"{name}.backup"
    return read_manifest_dir(backup) if backup.exists() else None


def read_manifest_dir(folder: Path) -> str:
    return json.loads((folder / "manifest.json").read_text())["version"]


def _done(server: EngineServer, ref: str = "acme/wave", **body: Any) -> dict[str, Any]:
    body.setdefault("accepted", _sheet(server, ref)["digest"])
    job = _wait(server, _install(server, ref, **body)["id"], "done", "failed", "cancelled")
    assert job["state"] == "done", job
    return job


def test_a_first_install_waits_for_the_sheet_then_installs_the_app_and_its_env(
    engine: EngineServer, store: Store,
) -> None:
    store.publish("wave", "0.1.0")
    sheet = _sheet(engine)
    job = _install(engine)
    assert (job["kind"], job["target"], job["steps"]) == ("install", "acme/wave", STEPS)

    waiting = _wait(engine, job["id"], "needs_confirmation")
    assert waiting["step"] == "resolve"
    assert waiting["confirmation"] == {"id": "1", "kind": "install_sheet", "reasons": ["first_install"],
                                       "sheet": sheet}
    assert not store.server.requests_for("wave-0.1.0.mrbot")   # nothing downloaded before the answer
    _confirm(engine, waiting)

    done = _wait(engine, job["id"], "done", "failed")
    assert done["result"] == {"name": "wave", "key": "acme/wave", "version": "0.1.0", "path": str(apps_root() / "wave"),
        "left_out": []}
    origin = read_origin(apps_root() / "wave")
    assert (origin.source, origin.owner, origin.signed_by, origin.via, origin.robot_id) == (
        "store", "acme", "acme", "app", "")
    assert envs.env_status("wave").state == "ready"
    assert installed_once_path().exists()


def test_after_the_first_install_a_plain_app_installs_without_asking(engine: EngineServer, store: Store) -> None:
    store.publish("wave", "0.1.0")
    _installed_once()
    job = _wait(engine, _install(engine)["id"], "done", "failed", "needs_confirmation")
    assert job["state"] == "done", job


def test_accepting_the_sheet_digest_skips_the_pause(engine: EngineServer, store: Store) -> None:
    store.publish("wave", "0.1.0")
    job = _wait(engine, _install(engine, accepted=_sheet(engine)["digest"])["id"],
                "done", "failed", "needs_confirmation")
    assert job["state"] == "done", job


def test_a_package_that_declares_other_things_than_its_listing_asks_again(
    engine: EngineServer, store: Store,
) -> None:
    listed = {"permissions": {"network": False, "filesystem_write": [], "gpu": "no"}, "devices": CAMERA,
              "also_uses": []}
    store.publish("wave", "0.1.0", declared=listed)
    _installed_once()
    sheet = _sheet(engine)
    assert sheet["devices"] == CAMERA
    job = _install(engine, accepted=sheet["digest"])

    waiting = _wait(engine, job["id"], "needs_confirmation", "done", "failed")
    assert (waiting["state"], waiting["step"]) == ("needs_confirmation", "verify")
    confirmation = waiting["confirmation"]
    assert (confirmation["kind"], confirmation["reasons"]) == ("install_sheet", ["permissions_changed"])
    assert confirmation["sheet"]["source"] == "manifest"
    assert confirmation["sheet"]["devices"] == {"required": [], "optional": []}   # what the package declares
    assert confirmation["sheet"]["digest"] != sheet["digest"]
    assert not (apps_root() / "wave").exists()
    _confirm(engine, waiting)
    assert _wait(engine, job["id"], "done", "failed")["state"] == "done"


def test_a_listing_that_declares_nothing_asks_after_the_package_is_verified(
    engine: EngineServer, store: Store,
) -> None:
    store.publish("wave", "0.1.0", declared={})
    _installed_once()
    _refresh(engine)                 # the catalog is on disk: the next request is the sheet's look at the package
    store.server.fail_next = 1       # which fails, so nothing is declared before the download
    job = _install(engine)

    waiting = _wait(engine, job["id"], "needs_confirmation", "done", "failed")
    assert (waiting["state"], waiting["step"]) == ("needs_confirmation", "verify")
    assert waiting["confirmation"]["reasons"] == ["not_declared"]
    assert waiting["confirmation"]["sheet"]["source"] == "manifest"
    assert waiting["confirmation"]["sheet"]["permissions"] == {"network": False, "filesystem_write": [], "gpu": "no"}
    _confirm(engine, waiting)
    assert _wait(engine, job["id"], "done", "failed")["state"] == "done"


def test_refusing_the_sheet_installs_nothing(engine: EngineServer, store: Store) -> None:
    store.publish("wave", "0.1.0")
    job = _install(engine)
    _confirm(engine, _wait(engine, job["id"], "needs_confirmation"), accept=False)

    assert _wait(engine, job["id"], "cancelled", "done", "failed")["state"] == "cancelled"
    assert not (apps_root() / "wave").exists()
    assert not (envs_root() / "wave").exists()
    assert not installed_once_path().exists()
    assert not store.server.requests_for("wave-0.1.0.mrbot")


def test_a_robot_id_is_recorded_only_when_it_is_one(engine: EngineServer, store: Store) -> None:
    store.publish("wave", "0.1.0")
    store.publish("hello", "0.1.0")
    _done(engine, robot_id="sim-follower-1")
    assert read_origin(apps_root() / "wave").robot_id == "sim-follower-1"
    _done(engine, "acme/hello", robot_id="not an id")   # still installs
    assert read_origin(apps_root() / "hello").robot_id == ""


def test_a_cancel_during_the_download_leaves_no_app_and_the_retry_resumes(
    engine: EngineServer, store: Store,
) -> None:
    store.publish("wave", "0.1.0", noise=3 * 1024 * 1024)
    _installed_once()
    _refresh(engine)                    # the catalog is on disk: the next full answer is the package's
    store.server.truncate_next = 1      # which stops half way; the download waits, then resumes
    job = _install(engine)
    deadline = time.monotonic() + 15
    while True:
        seen = _job(engine, job["id"])
        if seen["step"] == "download" and seen["progress"]["done"] > 0:
            break
        assert seen["state"] == "running" and time.monotonic() < deadline, seen
        time.sleep(0.005)
    status, _ = _call(engine, "POST", f"/v0/jobs/{job['id']}/cancel", {})
    assert status == 200
    assert _wait(engine, job["id"], "cancelled", "done", "failed")["state"] == "cancelled"
    assert not (apps_root() / "wave").exists()

    store.server.requests.clear()
    _done(engine)
    ranges = [h.get("Range", "") for _p, h in store.server.requests_for("wave-0.1.0.mrbot")]
    resumed = [r for r in ranges if re.fullmatch(r"bytes=[1-9][0-9]*-", r)]
    assert resumed, ranges   # the retry asked only for what was missing
    assert _version_of("wave") == "0.1.0"


def test_an_unsigned_version_is_not_installed(engine: EngineServer, store: Store) -> None:
    store.publish("wave", "0.1.0", signed=False)
    job = _wait(engine, _install(engine, accepted=_sheet(engine)["digest"])["id"], "failed", "done")
    assert (job["step"], job["error"]["code"]) == ("verify", "not_signed")
    assert not (apps_root() / "wave").exists()


def test_a_tampered_package_is_a_damaged_download(engine: EngineServer, store: Store) -> None:
    served = store.publish("wave", "0.1.0")
    served.write_bytes(served.read_bytes()[::-1])
    job = _wait(engine, _install(engine, accepted=_sheet(engine)["digest"])["id"], "failed", "done")
    assert (job["step"], job["error"]["code"]) == ("download", "damaged_download")
    assert not (apps_root() / "wave").exists()


def test_an_app_for_another_python_is_refused_before_it_is_installed(
    engine: EngineServer, store: Store, fake_uv: FakeUv,
) -> None:
    store.publish("wave", "0.1.0", python=">=3.99")
    job = _wait(engine, _install(engine, accepted=_sheet(engine)["digest"])["id"], "failed", "done",
                "needs_confirmation")
    assert (job["state"], job["step"], job["error"]["code"]) == ("failed", "verify", "python_mismatch")
    assert not (apps_root() / "wave").exists()
    assert not (envs_root() / "wave").exists()
    assert fake_uv.calls() == []
    assert not installed_once_path().exists()


def test_an_update_for_another_python_keeps_the_version_there(engine: EngineServer, store: Store) -> None:
    store.publish("wave", "0.1.0")
    _done(engine)
    store.publish("wave", "0.2.0", python=">=3.99")
    _refresh(engine)
    job = _wait(engine, _start(engine, "/v0/apps/wave/update", {})["id"], "failed", "done", "needs_confirmation")
    assert (job["state"], job["error"]["code"]) == ("failed", "python_mismatch")
    assert (_version_of("wave"), _backup_version("wave")) == ("0.1.0", None)
    assert envs.env_status("wave").state == "ready"


def test_a_dropped_connection_is_offline(engine: EngineServer, store: Store) -> None:
    store.publish("wave", "0.1.0")
    digest = _sheet(engine)["digest"]
    store.server.truncate_next = 10    # every try stops half way
    job = _wait(engine, _install(engine, accepted=digest)["id"], "failed", "done")
    assert (job["step"], job["error"]["code"]) == ("download", "offline")


def test_another_makers_app_of_that_name_is_a_clash_unless_replaced(engine: EngineServer, store: Store) -> None:
    other = store.publish("wave", "1.0.0", handle="lowtorque")
    install_mrbot(other, origin=InstallOrigin("store", owner="lowtorque"))
    store.publish("wave", "0.1.0")

    status, answer = _call(engine, "POST", "/v0/apps/install", {"ref": "acme/wave"})
    assert (status, answer["error"]["code"]) == (409, "name_clash")
    assert answer["error"]["info"] == {"name": "wave", "installed_owner": "lowtorque", "incoming_owner": "acme"}
    assert _call(engine, "GET", "/v0/jobs")[1]["jobs"] == []

    _done(engine, replace=True)
    assert read_origin(apps_root() / "wave").owner == "acme"
    assert read_origin(apps_root() / "wave.backup").owner == "lowtorque"


@pytest.mark.parametrize(("body", "status", "code"), [
    ({}, 400, "bad_request"),
    ({"ref": "acme"}, 400, "bad_request"),
    ({"ref": "acme/wave@0.1.0"}, 400, "bad_request"),
    ({"ref": "acme/wave", "version": "../x"}, 400, "bad_request"),
    ({"ref": "acme/wave", "replace": "yes"}, 400, "bad_request"),
    ({"ref": "acme/nothing"}, 404, "not_found"),                     # neither the catalog nor a repo has it
    ({"ref": "acme/wave", "version": "9.9.9"}, 404, "not_found"),    # a listed app: only the catalog's versions
])
def test_bad_requests_and_apps_nobody_has(
    engine: EngineServer, store: Store, body: dict[str, Any], status: int, code: str,
) -> None:
    store.publish("wave", "0.1.0")
    answer = _call(engine, "POST", "/v0/apps/install", body)
    assert (answer[0], answer[1]["error"]["code"]) == (status, code)


def test_a_second_job_on_the_same_app_is_busy(engine: EngineServer, store: Store) -> None:
    store.publish("wave", "0.1.0")
    first = _install(engine)
    _wait(engine, first["id"], "needs_confirmation")
    status, answer = _call(engine, "POST", "/v0/apps/install", {"ref": "acme/wave"})
    assert (status, answer["error"]["code"], answer["error"]["info"]) == (409, "busy", {"job_id": first["id"]})


def test_installing_over_a_running_app_is_refused(engine: EngineServer, store: Store) -> None:
    store.publish("wave", "0.1.0")
    _done(engine)
    with app_running("wave"):
        status, answer = _call(engine, "POST", "/v0/apps/install", {"ref": "acme/wave"})
    assert (status, answer["error"]["code"], answer["error"]["info"]) == (409, "app_running", {"name": "wave"})


def test_an_update_installs_the_newest_version_and_keeps_the_previous_one(
    engine: EngineServer, store: Store,
) -> None:
    store.publish("wave", "0.1.0")
    _done(engine, robot_id="sim-follower-1")
    store.publish("wave", "0.2.0")
    store.publish("wave", "0.3.0")
    _refresh(engine)

    job = _start(engine, "/v0/apps/wave/update", {"accepted": None})
    assert (job["kind"], job["target"], job["steps"]) == ("update", "wave", STEPS)
    done = _wait(engine, job["id"], "done", "failed", "needs_confirmation")
    assert done["result"] == {"name": "wave", "key": "acme/wave", "version": "0.3.0", "path": str(apps_root() / "wave"),
        "left_out": []}
    assert (_version_of("wave"), _backup_version("wave")) == ("0.3.0", "0.1.0")
    assert read_origin(apps_root() / "wave").robot_id == "sim-follower-1"   # still the robot it was installed for
    assert envs.env_status("wave").state == "ready"


def test_an_update_keeps_the_compat_check(engine: EngineServer, store: Store) -> None:
    store.publish("wave", "0.1.0")
    _done(engine)
    store.publish("wave", "0.2.0", monorobot=">=99")
    _refresh(engine)
    job = _wait(engine, _start(engine, "/v0/apps/wave/update", {})["id"], "failed", "done")
    assert (job["step"], job["error"]["code"]) == ("resolve", "needs_update")
    assert _version_of("wave") == "0.1.0"


def test_update_refusals(engine: EngineServer, store: Store) -> None:
    store.publish("wave", "0.1.0")
    store.publish("hello", "0.1.0")

    status, answer = _call(engine, "POST", "/v0/apps/wave/update", {})
    assert (status, answer["error"]["code"]) == (404, "not_installed")

    _done(engine)
    status, answer = _call(engine, "POST", "/v0/apps/wave/update", {})
    assert (status, answer["error"]["code"]) == (409, "up_to_date")

    store.publish("wave", "0.2.0")
    _refresh(engine)
    with app_running("wave"):
        status, answer = _call(engine, "POST", "/v0/apps/wave/update", {})
    assert (status, answer["error"]["code"], answer["error"]["info"]) == (409, "app_running", {"name": "wave"})

    install_mrbot(store.root / "src-acme-hello-0.1.0" / "hello" / "dist" / "hello-0.1.0.mrbot")   # from a file
    status, answer = _call(engine, "POST", "/v0/apps/hello/update", {})
    assert (status, answer["error"]["code"]) == (409, "not_from_store")


def test_a_failed_env_keeps_a_new_app_with_its_env_failed(
    engine: EngineServer, store: Store, fake_uv: FakeUv,
) -> None:
    store.publish("wave", "0.1.0")
    fake_uv.configure(install_exit=1, install_lines=["error: something went wrong"])
    job = _wait(engine, _install(engine, accepted=_sheet(engine)["digest"])["id"], "failed", "done")
    assert (job["step"], job["error"]["code"]) == ("python", "env_failed")
    assert job["error"]["info"]["reason"] == "other"
    assert _version_of("wave") == "0.1.0"           # Set up tries again without a download
    assert envs.env_status("wave").state == "failed"
    assert not installed_once_path().exists()


def test_a_failed_env_on_an_update_goes_back_to_the_version_before(
    engine: EngineServer, store: Store, fake_uv: FakeUv,
) -> None:
    store.publish("wave", "0.1.0")
    _done(engine)
    store.publish("wave", "0.2.0")
    _refresh(engine)
    fake_uv.configure(install_exit=1)
    job = _wait(engine, _start(engine, "/v0/apps/wave/update", {})["id"], "failed", "done")
    assert (job["step"], job["error"]["code"]) == ("python", "env_failed")
    assert (_version_of("wave"), _backup_version("wave")) == ("0.1.0", "0.2.0")
    assert envs.env_status("wave").state == "ready"   # with the env it had


def test_a_cancel_during_the_python_step_removes_a_new_app(
    engine: EngineServer, store: Store, fake_uv: FakeUv,
) -> None:
    store.publish("wave", "0.1.0")
    fake_uv.configure(sleep=30)
    job = _install(engine, accepted=_sheet(engine)["digest"])
    deadline = time.monotonic() + 15
    while fake_uv.pid() is None:
        assert time.monotonic() < deadline and _job(engine, job["id"])["state"] == "running"
        time.sleep(0.02)
    assert _job(engine, job["id"])["step"] == "python"
    _call(engine, "POST", f"/v0/jobs/{job['id']}/cancel", {})

    assert _wait(engine, job["id"], "cancelled", "done", "failed")["state"] == "cancelled"
    assert not (apps_root() / "wave").exists()
    assert not (envs_root() / "wave").exists()


def test_the_jobs_topic_shows_each_step_in_order_with_byte_progress(engine: EngineServer, store: Store) -> None:
    served = store.publish("wave", "0.1.0", noise=256 * 1024)
    digest = _sheet(engine)["digest"]
    client = WSClient(engine, query="?topics=jobs")
    try:
        assert client.recv_json()["topic"] == "system"
        job = _install(engine, accepted=digest)
        seen: list[dict[str, Any]] = []
        deadline = time.monotonic() + 20
        while not seen or seen[-1]["state"] not in ("done", "failed", "cancelled"):
            assert time.monotonic() < deadline, seen[-1:]
            message = client.recv_json()
            if message["topic"] == "jobs" and message["data"]["id"] == job["id"]:
                seen.append(message["data"])
    finally:
        client.close()
    assert seen[-1]["state"] == "done", seen[-1]
    steps = [s["step"] for s in seen if s["step"]]
    assert list(dict.fromkeys(steps)) == STEPS
    downloads = [s["progress"] for s in seen if s["step"] == "download" and s["progress"]["unit"] == "bytes"]
    assert downloads and downloads[-1]["total"] == served.stat().st_size


TOKEN = "gho_" + "U" * 36


def _sign_in(server: EngineServer, monkeypatch) -> None:
    monkeypatch.setenv("MONOROBOT_GITHUB_TOKEN", TOKEN)
    server.session.reload()   # read the credentials again now


def _header(headers: dict[str, str], name: str) -> str | None:
    return next((v for k, v in headers.items() if k.lower() == name.lower()), None)


def _updates(server: EngineServer) -> list[dict[str, Any]]:
    status, answer = _call(server, "GET", "/v0/apps/updates")
    assert status == 200, answer
    return answer["updates"]


def test_an_unlisted_app_is_previewed_from_its_repos_newest_release(engine: EngineServer, store: Store) -> None:
    store.publish("wave", "0.1.0")                 # the catalog lists another app
    store.release("tool", "0.1.0")
    served = store.release("tool", "0.2.0")
    store.server.requests.clear()

    sheet = _sheet(engine, "acme/tool")
    manifest = read_manifest(served)
    assert (sheet["app"], sheet["version"], sheet["listed"], sheet["source"]) == (
        "acme/tool", "0.2.0", False, "manifest")
    assert (sheet["signed_by"], sheet["size"]) == ("acme", served.stat().st_size)
    assert sheet["robots"] == sorted(manifest.compat.robots) and sheet["also_uses"] == []
    assert sheet["digest"] == declared_from_manifest(manifest).digest
    assert sheet["driver"] is not None and sheet["driver"]["family"] == "hf_so101"
    assert (sheet["needs_engine"], sheet["installed"]) == (False, None)
    assert sheet["confirm"] == {"required": True, "reasons": ["first_install"]}
    (_, headers), = store.server.requests_for("tool-0.2.0.mrbot")       # one ranged read, no download
    assert _header(headers, "Range") == "bytes=0-65535"

    status, older = _call(engine, "GET", "/v0/catalog/acme/tool/preview?version=0.1.0")
    assert (status, older["version"], older["listed"]) == (200, "0.1.0", False)
    status, answer = _call(engine, "GET", "/v0/catalog/acme/tool/preview?version=0.3.0")
    assert (status, answer["error"]["code"]) == (404, "not_found")
    # A listed app still answers from the catalog.
    assert (_sheet(engine)["listed"], _sheet(engine)["source"]) == (True, "catalog")


def test_the_newest_release_is_the_highest_v_tag_with_a_package(engine: EngineServer, store: Store) -> None:
    store.release("tool", "0.2.0")
    store.release("tool", "0.9.0", draft=True)                                  # a draft never counts
    store.gh.create_release("acme", "tool", tag="v1.0.0", name="v1.0.0", body="")   # no package in it
    store.gh.create_release("acme", "tool", tag="2.0.0", name="2.0.0", body="")      # not a v tag
    assert _sheet(engine, "acme/tool")["version"] == "0.2.0"


def test_an_unlisted_package_that_cannot_be_read_answers_source_none(engine: EngineServer, store: Store) -> None:
    store.release("tool", "0.1.0")
    _installed_once()
    _refresh(engine)                 # the catalog is on disk: the next request is the sheet's look at the package
    store.server.fail_next = 1
    sheet = _sheet(engine, "acme/tool")
    assert (sheet["source"], sheet["listed"], sheet["robots"], sheet["digest"], sheet["driver"]) == (
        "none", False, [], None, None)
    assert [sheet[k] for k in ("also_uses", "permissions", "devices", "weights_download")] == [None] * 4
    assert sheet["confirm"] == {"required": True, "reasons": ["not_declared"]}


def test_an_unlisted_app_installs_as_a_store_app(engine: EngineServer, store: Store) -> None:
    store.release("tool", "0.1.0")
    job = _done(engine, "acme/tool")
    assert (job["kind"], job["target"]) == ("install", "acme/tool")
    assert job["result"] == {"name": "tool", "key": "acme/tool", "version": "0.1.0", "path": str(apps_root() / "tool"),
        "left_out": []}
    origin = read_origin(apps_root() / "tool")
    assert (origin.source, origin.owner, origin.signed_by, origin.via) == ("store", "acme", "acme", "app")
    app, = _call(engine, "GET", "/v0/apps")[1]["apps"]
    assert (app["key"], app["origin"]["source"], app["env"]["state"]) == ("acme/tool", "store", "ready")


def test_an_unlisted_app_whose_package_was_not_read_asks_after_it_is_verified(
    engine: EngineServer, store: Store,
) -> None:
    store.release("tool", "0.1.0")
    _installed_once()
    _refresh(engine)
    store.server.fail_next = 1       # the job's look at the package fails: nothing is declared before the download
    job = _install(engine, "acme/tool")

    waiting = _wait(engine, job["id"], "needs_confirmation", "done", "failed")
    assert (waiting["state"], waiting["step"]) == ("needs_confirmation", "verify")
    confirmation = waiting["confirmation"]
    assert confirmation["reasons"] == ["not_declared"]
    assert (confirmation["sheet"]["source"], confirmation["sheet"]["listed"]) == ("manifest", False)
    assert confirmation["sheet"]["robots"] == ["hf_so101_follower"]
    assert not (apps_root() / "tool").exists()
    _confirm(engine, waiting)
    assert _wait(engine, job["id"], "done", "failed")["state"] == "done"


def test_an_unsigned_unlisted_release_is_not_installed(engine: EngineServer, store: Store) -> None:
    store.release("tool", "0.1.0", signed=False)
    sheet = _sheet(engine, "acme/tool")
    assert sheet["signed_by"] == ""
    job = _wait(engine, _install(engine, "acme/tool", accepted=sheet["digest"])["id"], "failed", "done")
    assert (job["step"], job["error"]["code"]) == ("verify", "not_signed")
    assert not (apps_root() / "tool").exists()


def test_a_private_unlisted_app_is_read_through_the_api_once_signed_in(
    engine: EngineServer, store: Store, monkeypatch,
) -> None:
    store.gh.serve_asset_api()          # private assets answer only through the API, with the token
    store.release("secret", "0.1.0", private=True)
    status, answer = _call(engine, "GET", "/v0/catalog/acme/secret/preview")
    assert (status, answer["error"]["code"]) == (404, "not_found")     # signed out, GitHub hides the repo
    status, answer = _call(engine, "POST", "/v0/apps/install", {"ref": "acme/secret"})
    assert (status, answer["error"]["code"]) == (404, "not_found")

    _sign_in(engine, monkeypatch)
    store.server.requests.clear()
    sheet = _sheet(engine, "acme/secret")
    assert (sheet["listed"], sheet["source"], sheet["signed_by"]) == (False, "manifest", "acme")
    api = [h for p, h in store.server.requests if p.startswith("/api/repos/acme/secret/releases/assets/")]
    assert api and all(_header(h, "Authorization") == f"Bearer {TOKEN}" for h in api)
    cdn = [h for p, h in store.server.requests if p.startswith("/_private/")]
    assert [_header(h, "Range") for h in cdn] == ["bytes=0-65535"]
    assert all(_header(h, "Authorization") is None for h in cdn)

    _done(engine, "acme/secret", accepted=sheet["digest"])
    origin = read_origin(apps_root() / "secret")
    assert (origin.source, origin.owner, origin.via) == ("store", "acme", "app")


def test_updates_ask_an_unlisted_apps_repo_signed_in_at_most_once_an_hour(
    store: Store, fake_uv: FakeUv, monkeypatch, switch_env,
) -> None:
    from monorobot.serve.events import now_ms

    switch_env(MONOROBOT_ENV_NO_ROBOT_EXTRAS="1")
    later = [0]
    server = EngineServer(
        deps=ServeDeps(github_factory=_factory(store.gh), clock_ms=lambda: now_ms() + later[0]),
        apps_poll_interval=0.05,
    )
    server.start()
    try:
        store.release("tool", "0.1.0")
        _done(server, "acme/tool")
        store.release("tool", "0.2.0")

        def asked() -> int:
            return sum(1 for c in store.gh.calls if c == "list_releases:acme/tool")

        store.gh.calls.clear()
        assert _updates(server) == [] and asked() == 0            # signed out: never asked

        _sign_in(server, monkeypatch)
        update, = _updates(server)
        assert asked() == 1
        assert {k: update[k] for k in ("name", "key", "installed", "notes", "needs_engine", "running")} == {
            "name": "tool", "key": "acme/tool", "installed": "0.1.0", "notes": "", "needs_engine": False,
            "running": False,
        }
        assert (update["latest"]["version"], update["latest"]["signed"], update["latest"]["signed_by"]) == (
            "0.2.0", True, "acme")
        assert update["latest"]["published_at"] == "2026-10-02T00:00:00Z"

        store.release("tool", "0.3.0")
        assert _updates(server)[0]["latest"]["version"] == "0.2.0"   # within the hour: not asked again
        assert asked() == 1
        later[0] += 60 * 60 * 1000
        assert _updates(server)[0]["latest"]["version"] == "0.3.0"
        assert asked() == 2

        job = _wait(server, _start(server, "/v0/apps/tool/update", {"accepted": None})["id"], "done", "failed",
                    "needs_confirmation")
        assert job["state"] == "done", job
        assert job["result"]["version"] == "0.3.0" and _version_of("tool") == "0.3.0"
        status, answer = _call(server, "POST", "/v0/apps/tool/update", {})
        assert (status, answer["error"]["code"]) == (409, "up_to_date")
    finally:
        server.stop()


APP_PRIVATE = "This app is private. Only people its maker invited on GitHub can install it."


def _sign_out(server: EngineServer, monkeypatch) -> None:
    monkeypatch.delenv("MONOROBOT_GITHUB_TOKEN", raising=False)
    server.session.clear()


def _refused(server: EngineServer, path: str, body: dict[str, Any], status: int, code: str) -> dict[str, Any]:
    answer = _call(server, "POST", path, body)
    assert (answer[0], answer[1]["error"]["code"]) == (status, code), answer
    return answer[1]["error"]


def test_signed_out_installing_a_listed_private_app_is_app_private_before_any_job(
    engine: EngineServer, store: Store,
) -> None:
    store.publish("secret", "0.1.0", private=True)
    store.publish("secret", "0.2.0", private=True)
    store.server.requests.clear()

    sheet = _sheet(engine, "acme/secret")
    assert (sheet["version"], sheet["listed"], sheet["private"], sheet["source"]) == ("0.2.0", True, True, "catalog")
    status, older = _call(engine, "GET", "/v0/catalog/acme/secret/preview?version=0.1.0")
    assert (status, older["private"]) == (200, True)
    for body in ({"ref": "acme/secret"}, {"ref": "acme/secret", "version": "0.1.0"},
                 {"ref": "acme/secret", "accepted": sheet["digest"], "replace": True}):
        error = _refused(engine, "/v0/apps/install", body, 403, "app_private")
        assert error["message"] == APP_PRIVATE
    assert _call(engine, "GET", "/v0/jobs")[1]["jobs"] == []
    assert not store.server.requests_for(".mrbot") and not store.server.requests_for(".sig")   # no download
    assert not (apps_root() / "secret").exists()
    # A ref the catalog doesn't list keeps its answer.
    _refused(engine, "/v0/apps/install", {"ref": "acme/nothing"}, 404, "not_found")


def test_with_a_token_a_listed_private_app_installs_as_before(
    engine: EngineServer, store: Store, monkeypatch,
) -> None:
    store.publish("secret", "0.1.0", private=True)
    _sign_in(engine, monkeypatch)
    sheet = _sheet(engine, "acme/secret")
    assert sheet["private"] is True                # signed in or not, the sheet says the same
    _done(engine, "acme/secret", accepted=sheet["digest"])
    assert _version_of("secret") == "0.1.0"


def test_signed_out_an_update_of_a_private_app_is_app_private_and_its_rollback_is_not(
    engine: EngineServer, store: Store, monkeypatch,
) -> None:
    store.publish("secret", "0.1.0", private=True)
    _sign_in(engine, monkeypatch)
    _done(engine, "acme/secret")
    store.publish("secret", "0.2.0", private=True)
    _refresh(engine)
    job = _wait(engine, _start(engine, "/v0/apps/secret/update", {})["id"], "done", "failed", "needs_confirmation")
    assert job["state"] == "done", job
    store.publish("secret", "0.3.0", private=True)
    _refresh(engine)

    _sign_out(engine, monkeypatch)
    store.server.requests.clear()
    jobs = len(_call(engine, "GET", "/v0/jobs")[1]["jobs"])
    error = _refused(engine, "/v0/apps/secret/update", {"accepted": None}, 403, "app_private")
    assert error["message"] == APP_PRIVATE
    assert len(_call(engine, "GET", "/v0/jobs")[1]["jobs"]) == jobs     # no job started
    assert not store.server.requests_for(".mrbot")
    # Going back a version swaps local folders and downloads nothing: no GitHub token needed.
    job = _wait(engine, _start(engine, "/v0/apps/secret/rollback", {})["id"], "done", "failed")
    assert job["state"] == "done", job
    assert (_version_of("secret"), _backup_version("secret")) == ("0.1.0", "0.2.0")


def test_signed_out_an_older_version_still_marked_private_installs_once_the_latest_is_public(
    engine: EngineServer, store: Store,
) -> None:
    """After Make public, 0.1.0 may still say private; the latest listed version decides."""
    store.publish("wave", "0.1.0", private=True)
    store.publish("wave", "0.2.0")
    status, older = _call(engine, "GET", "/v0/catalog/acme/wave/preview?version=0.1.0")
    assert (status, older["version"], older["private"]) == (200, "0.1.0", False)
    assert _done(engine, version="0.1.0", accepted=older["digest"])["result"]["version"] == "0.1.0"

    # A public app updates with no token too.
    job = _wait(engine, _start(engine, "/v0/apps/wave/update", {"accepted": _sheet(engine)["digest"]})["id"],
                "done", "failed", "needs_confirmation")
    assert job["state"] == "done", job
    assert _version_of("wave") == "0.2.0"


def _keys_copy(login: str = "acme") -> Path:
    return cache_root() / "signer-keys" / f"{login}.json"


def test_github_busy_at_verify_uses_a_recent_copy_and_with_none_is_rate_limited(
    engine: EngineServer, store: Store,
) -> None:
    for app in ("wave", "hello", "third"):
        store.publish(app, "0.1.0")
    _done(engine)                                   # GitHub answered: acme's keys are kept
    assert json.loads(_keys_copy().read_text())["keys"] == store.gh.keys["acme"]
    assert oct(_keys_copy().stat().st_mode & 0o777) == "0o600"

    store.gh.signer_keys_error = SignerKeysUnavailable(403, "API rate limit exceeded")
    assert _done(engine, "acme/hello")["result"]["version"] == "0.1.0"   # the copy checks it

    _keys_copy().unlink()
    job = _wait(engine, _install(engine, "acme/third", accepted=_sheet(engine, "acme/third")["digest"])["id"],
                "failed", "done")
    assert (job["step"], job["error"]["code"]) == ("verify", "rate_limited")
    assert job["error"]["message"] == "GitHub is busy. Try again in a few minutes."
    assert not (apps_root() / "third").exists()


def test_sign_out_keeps_the_signer_keys_copy(engine: EngineServer, store: Store) -> None:
    store.publish("wave", "0.1.0")
    save_credentials(Credentials(TOKEN, "someone", "token"))
    engine.session.reload()
    _done(engine)
    assert _keys_copy().is_file()
    status, answer = _call(engine, "POST", "/v0/account/logout", {"keep_key": True})
    assert (status, answer["signed_in"]) == (200, False), answer
    assert _keys_copy().is_file()                   # the keys are public


KEYS_TOOL = 'network = true\napi_keys = [{name = "model", providers = ["anthropic", "openrouter"]}]\n'
MODEL_SLOT = {"name": "model", "providers": ["anthropic", "openrouter"], "required": True, "description": ""}


def test_the_catalog_the_sheet_and_the_app_list_show_the_api_keys(engine: EngineServer, store: Store) -> None:
    store.publish("wave", "0.1.0", tool=KEYS_TOOL)
    _refresh(engine)
    status, app = _call(engine, "GET", "/v0/catalog/acme/wave")
    assert status == 200, app
    assert [v["api_keys"] for v in app["app"]["versions"]] == [[MODEL_SLOT]]
    sheet = _sheet(engine)
    assert sheet["api_keys"] == [MODEL_SLOT]
    assert "network" in sheet["confirm"]["reasons"]
    _done(engine)
    status, apps = _call(engine, "GET", "/v0/apps")
    assert status == 200, apps
    assert [a["api_keys"] for a in apps["apps"] if a["name"] == "wave"] == [[MODEL_SLOT]]


def test_an_app_without_keys_lists_none_and_keeps_its_digest(engine: EngineServer, store: Store) -> None:
    manifest = read_manifest(store.publish("wave", "0.1.0"))
    sheet = _sheet(engine)
    assert sheet["api_keys"] == []
    fields = declared_from_manifest(manifest).fields()
    assert "api_keys" not in fields and sheet["digest"] == declared_from_manifest(manifest).digest


def test_an_update_that_asks_for_a_key_pauses_before_its_download(engine: EngineServer, store: Store) -> None:
    store.publish("wave", "0.1.0", tool="network = true\n")
    first = _sheet(engine)["digest"]
    _done(engine, accepted=first)
    store.publish("wave", "0.2.0", tool=KEYS_TOOL)
    _refresh(engine)
    job = _start(engine, "/v0/apps/wave/update", {"accepted": first})
    waiting = _wait(engine, job["id"], "needs_confirmation", "done", "failed")
    assert (waiting["state"], waiting["step"]) == ("needs_confirmation", "resolve"), waiting
    assert waiting["confirmation"]["sheet"]["api_keys"] == [MODEL_SLOT]
    assert waiting["confirmation"]["sheet"]["digest"] != first
    _confirm(engine, waiting)
    assert _wait(engine, job["id"], "done", "failed")["state"] == "done"
    assert _version_of("wave") == "0.2.0"


def test_a_package_that_asks_for_a_key_its_listing_does_not_show_asks_again(
    engine: EngineServer, store: Store,
) -> None:
    store.publish("wave", "0.1.0", tool=KEYS_TOOL)
    del store.apps["acme/wave"]["versions"]["0.1.0"]["api_keys"]      # listed by a push from before the field
    store.write()
    _installed_once()
    sheet = _sheet(engine)
    assert sheet["api_keys"] is None                        # the listing does not say
    job = _install(engine, accepted=sheet["digest"])
    waiting = _wait(engine, job["id"], "needs_confirmation", "done", "failed")
    assert (waiting["state"], waiting["step"]) == ("needs_confirmation", "verify"), waiting
    confirmation = waiting["confirmation"]
    assert confirmation["reasons"] == ["permissions_changed"]
    assert confirmation["sheet"]["api_keys"] == [MODEL_SLOT]
    _confirm(engine, waiting, accept=False)
    assert not (apps_root() / "wave").exists()


def test_a_listed_app_on_many_drivers_gets_the_driver_its_sheet_named(
    engine: EngineServer, store: Store, monkeypatch,
) -> None:
    """The listing sorts the app's robots, so its sheet can't know the main robot the package names first; the
    install sets up the driver of the robot the sheet showed, not the package's main robot's."""
    from monorobot.detect.types import ROBOT_TYPES
    from monorobot.robot_types._schema import RobotType

    monkeypatch.setattr(RobotType, "works_on", lambda self, *_a, **_k: True)
    robots = ["unitree_go2", "hf_so101_follower", "kinova_gen3_7dof"]
    store.publish("wave", "0.1.0", robot=robots[0], tool=f"robots = {json.dumps(robots[1:])}\n")
    store.apps["acme/wave"]["robots"] = sorted(robots)   # as the store lists them
    store.write()
    _refresh(engine)

    sheet = _sheet(engine)
    assert sheet["robots"] == sorted(robots)
    _done(engine)
    held = envs.env_robots("wave", installed_app("wave").manifest)
    assert held is not None and [ROBOT_TYPES[slug].family for slug in held] == [sheet["driver"]["family"]]
    assert held == ("hf_so101_follower",)

"""The account's apps and the publishing key over HTTP: ``GET /v0/account/apps``, ``GET /v0/account/shared``
and ``POST /v0/account/publishing-key``.

GitHub is ``FakeGitHub`` and the catalog a local HTTP server; nothing leaves this computer.
"""

from __future__ import annotations

import http.client
import json
import re
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from monorobot.cli.init import init_project
from monorobot.packaging.build import build_mrbot
from monorobot.packaging.install import InstallOrigin, install_mrbot
from monorobot.paths import tilde
from monorobot.serve.account import APPS_TTL_MS
from monorobot.serve.deps import DeviceFlow, ServeDeps
from monorobot.serve.server import EngineServer
from monorobot.store import keys as store_keys
from monorobot.store.auth import Credentials, DeviceCode, save_credentials, saved_credentials
from monorobot.store.catalog import CATALOG_SCHEMA
from monorobot.store.errors import AuthError, GitHubError, NetworkError
from monorobot.store.push import APP_TOPIC
from tests.unit.store_helpers import FakeGitHub, LocalServer, local_server, make_ed25519_key, store_at  # noqa: F401

pytestmark = pytest.mark.integration

TOKEN = "gho_" + "A" * 36
START_MS = 1_791_800_000_000
SHA = "c" * 64
DEDICATED = "monorobot_ed25519"


class AppsGitHub(FakeGitHub):
    """FakeGitHub that can fail the repo listing, and hold the key lookup until the test lets it go."""

    def __init__(self, server: LocalServer, *, login: str = "wizard") -> None:
        super().__init__(server, login=login)
        self.list_error: Exception | None = None
        self.key_gate: threading.Event | None = None
        self.key_lookup_started = threading.Event()

    def list_user_repos(self, affiliation: str) -> list[dict[str, Any]]:
        if self.list_error is not None:
            self.calls.append(f"list_user_repos:{affiliation}")
            raise self.list_error
        return super().list_user_repos(affiliation)

    def fetch_ssh_keys(self, handle: str) -> list[str]:
        self.key_lookup_started.set()
        if self.key_gate is not None:
            assert self.key_gate.wait(10.0), "the test never let the key lookup go"
        return super().fetch_ssh_keys(handle)


def _version_entry(owner: str, app: str, version: str, **fields: Any) -> dict[str, Any]:
    base = f"https://github.com/{owner}/{app}/releases/download/v{version}/{app}-{version}"
    return {"mrbot_url": f"{base}.mrbot", "sha256": SHA, "size": 4096, "sig_url": f"{base}.mrbot.sig",
            "monorobot": ">=0.2.0", "published_at": "2026-10-01T00:00:00+00:00", **fields}


def _catalog(server: LocalServer) -> None:
    apps = {
        "wizard/desk-lamp": {
            "description": "Points a lamp where you work.", "robots": ["lynxmotion_al5d", "hf_so101_follower"],
            "repo": "https://github.com/wizard/desk-lamp", "latest": "0.3.0",
            "versions": {v: _version_entry("wizard", "desk-lamp", v, private=True) for v in ("0.2.0", "0.3.0")},
        },
        "convex-robotics/teleop": {
            "description": "Move the leader arm and the follower copies it.", "robots": ["hf_so101_follower"],
            "repo": "https://github.com/Convex-Robotics/teleop", "latest": "0.1.0",
            "versions": {"0.1.0": _version_entry("Convex-Robotics", "teleop", "0.1.0", private=True)},
        },
    }
    (server.root / "catalog.json").write_text(
        json.dumps({"schema": CATALOG_SCHEMA, "updated": "", "apps": apps}), encoding="utf-8",
    )


def _release(gh: FakeGitHub, owner: str, app: str, version: str) -> None:
    gh.releases.setdefault((owner, app), []).append({
        "id": gh._id(), "tag_name": f"v{version}", "draft": False, "author": {"login": owner},
        "assets": [{"name": f"{app}-{version}.mrbot", "id": gh._id()}],
    })


def _repos(gh: AppsGitHub) -> None:
    """The account ``wizard``: two apps of its own, one of an org it belongs to, and repos that are not apps."""
    gh.add_org("Convex-Robotics", members=["wizard"])
    mine = gh.add_repo("wizard", "desk-lamp", private=True)
    mine.update(topics=[APP_TOPIC], description="A lamp (repo words)", pushed_at="2026-10-20T09:00:00Z")
    public = gh.add_repo("wizard", "plant-waterer")
    public.update(topics=["robots", APP_TOPIC], description="Waters plants.", pushed_at="2026-10-21T09:00:00Z")
    _release(gh, "wizard", "plant-waterer", "0.1.0")
    _release(gh, "wizard", "plant-waterer", "0.2.0")
    org = gh.add_repo("Convex-Robotics", "teleop", private=True)
    org.update(topics=[APP_TOPIC], pushed_at="2026-10-19T09:00:00Z")
    gh.add_repo("wizard", "notes", private=True).update(pushed_at="2026-10-22T09:00:00Z")   # no topic: not an app
    shared = gh.add_repo("other-maker", "secret-arm", private=True)
    shared.update(topics=[APP_TOPIC], collaborators=["wizard"], description=None, pushed_at="2026-10-18T09:00:00Z")
    _release(gh, "other-maker", "secret-arm", "0.1.0")
    gh.add_repo("other-maker", "open-arm").update(topics=[APP_TOPIC], collaborators=["wizard"])   # public
    gh.add_repo("other-maker", "dotfiles", private=True).update(collaborators=["wizard"])          # no topic


class FakeFlow:
    """A browser sign-in that waits until its job is cancelled."""

    def start(self) -> DeviceCode:
        return DeviceCode("dev-code", "ABCD-1234", "https://github.com/login/device", 5, 900)

    def poll(self, _code: DeviceCode, *, sleep) -> str:
        while True:
            sleep(0.02)


@dataclass
class World:
    server: EngineServer
    github: AppsGitHub
    clock: list[int]
    root: Path


@pytest.fixture
def world(local_server: LocalServer, monkeypatch, tmp_path: Path) -> Iterator[World]:  # noqa: F811
    _catalog(local_server)
    store_at(local_server, monkeypatch)
    github = AppsGitHub(local_server, login="wizard")
    _repos(github)
    clock = [START_MS]
    flow = FakeFlow()
    deps = ServeDeps(clock_ms=lambda: clock[0], github_factory=lambda _token: github,
                     device_flow=DeviceFlow(start=flow.start, poll=flow.poll))
    server = EngineServer(deps=deps, apps_poll_interval=0.05)
    server.start()
    try:
        yield World(server, github, clock, tmp_path)
    finally:
        if github.key_gate is not None:
            github.key_gate.set()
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


def _wait(server: EngineServer, job_id: str, timeout: float = 20.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while True:
        job = _get(server, f"/v0/jobs/{job_id}")["job"]
        if job["state"] in ("done", "failed", "cancelled"):
            return job
        assert time.monotonic() < deadline, f"job is {job['state']} ({job['step']}): {job}"
        time.sleep(0.02)


def _signed_in(world: World, **key: Any) -> None:
    save_credentials(Credentials(TOKEN, "wizard", "token", **key))
    world.server.session.clear()


def _install(world: World, name: str, version: str, owner: str) -> None:
    project = init_project(name, parent=world.root / f"src-{name}-{version}")
    py = project / "pyproject.toml"
    py.write_text(re.sub(r'(?m)^version = ".*"$', f'version = "{version}"', py.read_text()), encoding="utf-8")
    install_mrbot(build_mrbot(project, author_handle=owner), origin=InstallOrigin("store", owner=owner))


def _ms(iso: str) -> int:
    from datetime import datetime

    return int(datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp() * 1000)


def test_the_accounts_apps_have_the_contract_shape(world: World) -> None:
    _signed_in(world)
    _install(world, "desk-lamp", "0.3.0", "wizard")
    _install(world, "teleop", "0.1.0", "someone-else")   # the same name from another owner is not this app

    apps = _get(world.server, "/v0/account/apps")["apps"]
    assert apps == [
        {"id": "wizard/plant-waterer", "owner": "wizard", "repo": world.github.repo_url("wizard", "plant-waterer"),
         "private": False, "description": "Waters plants.", "latest_version": "0.2.0", "robots": [],
         "listed": False, "shared_by": None, "installed": None, "pushed_at": _ms("2026-10-21T09:00:00Z")},
        {"id": "wizard/desk-lamp", "owner": "wizard", "repo": world.github.repo_url("wizard", "desk-lamp"),
         "private": True, "description": "Points a lamp where you work.", "latest_version": "0.3.0",
         "robots": ["hf_so101_follower", "lynxmotion_al5d"], "listed": True, "shared_by": None,
         "installed": {"name": "desk-lamp", "version": "0.3.0"}, "pushed_at": _ms("2026-10-20T09:00:00Z")},
        {"id": "convex-robotics/teleop", "owner": "Convex-Robotics",
         "repo": world.github.repo_url("Convex-Robotics", "teleop"), "private": True,
         "description": "Move the leader arm and the follower copies it.", "latest_version": "0.1.0",
         "robots": ["hf_so101_follower"], "listed": True, "shared_by": None, "installed": None,
         "pushed_at": _ms("2026-10-19T09:00:00Z")},
    ]
    assert "list_user_repos:owner,organization_member" in world.github.calls
    # The catalog answers for listed apps: only the unlisted one's releases were asked for.
    assert [c for c in world.github.calls if c.startswith("list_releases:")] == ["list_releases:wizard/plant-waterer"]


def test_shared_with_me_lists_private_app_repos_only(world: World) -> None:
    _signed_in(world)
    _install(world, "secret-arm", "0.1.0", "other-maker")

    # Not in the catalog, but installed here: its robots come from the installed copy's manifest.
    assert _get(world.server, "/v0/account/shared") == {"apps": [
        {"id": "other-maker/secret-arm", "owner": "other-maker",
         "repo": world.github.repo_url("other-maker", "secret-arm"), "private": True, "description": "",
         "latest_version": "0.1.0", "robots": ["hf_so101_follower"], "listed": False, "shared_by": "other-maker",
         "installed": {"name": "secret-arm", "version": "0.1.0"}, "pushed_at": _ms("2026-10-18T09:00:00Z")},
    ]}
    assert "list_user_repos:collaborator" in world.github.calls


def test_an_unlisted_apps_robots_come_from_its_installed_copy(world: World) -> None:
    _signed_in(world)
    first = {a["id"]: a for a in _get(world.server, "/v0/account/apps")["apps"]}
    assert first["wizard/plant-waterer"]["robots"] == []   # unlisted and not installed: no robots known

    project = init_project("plant-waterer", parent=world.root / "src-plant-waterer")
    py = project / "pyproject.toml"
    py.write_text(py.read_text() + '\n[tool.monorobot]\nrobots = ["lynxmotion_al5d"]\n', encoding="utf-8")
    install_mrbot(build_mrbot(project, author_handle="wizard"), origin=InstallOrigin("store", owner="wizard"))

    again = {a["id"]: a for a in _get(world.server, "/v0/account/apps")["apps"]}
    assert again["wizard/plant-waterer"]["robots"] == ["hf_so101_follower", "lynxmotion_al5d"]
    assert again["wizard/plant-waterer"]["installed"] == {"name": "plant-waterer", "version": "0.1.0"}
    # A listed app keeps the catalog's robots, whatever its installed copy says.
    assert again["wizard/desk-lamp"]["robots"] == first["wizard/desk-lamp"]["robots"]
    assert [c for c in world.github.calls if c.startswith("list_releases:")] == ["list_releases:wizard/plant-waterer"]


def test_an_app_with_no_release_yet(world: World) -> None:
    _signed_in(world)
    world.github.add_repo("wizard", "fresh").update(topics=[APP_TOPIC])   # no pushed_at either
    fresh = next(a for a in _get(world.server, "/v0/account/apps")["apps"] if a["id"] == "wizard/fresh")
    assert (fresh["latest_version"], fresh["pushed_at"], fresh["listed"]) == (None, None, False)


def test_github_is_asked_once_a_minute_and_installs_show_at_once(world: World) -> None:
    _signed_in(world)

    def lists() -> int:
        return sum(c.startswith("list_user_repos:owner") for c in world.github.calls)

    first = _get(world.server, "/v0/account/apps")["apps"]
    assert all(app["installed"] is None for app in first) and lists() == 1

    _install(world, "plant-waterer", "0.1.0", "wizard")
    world.clock[0] += APPS_TTL_MS - 1
    again = {a["id"]: a for a in _get(world.server, "/v0/account/apps")["apps"]}
    assert again["wizard/plant-waterer"]["installed"] == {"name": "plant-waterer", "version": "0.1.0"}
    assert lists() == 1   # GitHub was not asked again, the install records were read

    _get(world.server, "/v0/account/shared")   # its own list, its own lookup
    assert sum(c == "list_user_repos:collaborator" for c in world.github.calls) == 1

    world.clock[0] += 2
    _get(world.server, "/v0/account/apps")
    assert lists() == 2


def test_signing_in_again_asks_github_again(world: World) -> None:
    _signed_in(world)
    _get(world.server, "/v0/account/apps")
    status, _ = _call(world.server, "POST", "/v0/account/logout", {})
    assert status == 200
    _signed_in(world)
    _get(world.server, "/v0/account/apps")
    assert sum(c.startswith("list_user_repos:owner") for c in world.github.calls) == 2


def test_without_the_catalog_the_apps_still_answer_and_are_asked_again(world: World, monkeypatch) -> None:
    monkeypatch.setenv("MONOROBOT_STORE_URL", f"{world.github.server.url}/gone")   # no catalog there: 404
    _signed_in(world)
    apps = _get(world.server, "/v0/account/apps")["apps"]
    lamp = next(a for a in apps if a["owner"] == "wizard" and a["id"].endswith("desk-lamp"))
    assert (lamp["listed"], lamp["latest_version"], lamp["description"]) == (False, None, "A lamp (repo words)")
    _get(world.server, "/v0/account/apps")
    assert sum(c.startswith("list_user_repos:owner") for c in world.github.calls) == 2   # not kept


def test_signed_out_is_auth_required(world: World) -> None:
    for method, path in (("GET", "/v0/account/apps"), ("GET", "/v0/account/shared"),
                         ("POST", "/v0/account/publishing-key")):
        status, answer = _call(world.server, method, path, {} if method == "POST" else None)
        assert (status, answer["error"]["code"]) == (401, "auth_required"), (path, answer)
    assert not any(c.startswith(("list_user_repos", "fetch_ssh_keys")) for c in world.github.calls)


def test_github_refusing_the_token_reads_as_expired(world: World) -> None:
    _signed_in(world)
    world.github.list_error = AuthError("GitHub rejected the token")
    status, answer = _call(world.server, "GET", "/v0/account/apps")
    assert (status, answer["error"]["code"]) == (401, "auth_required")
    assert _get(world.server, "/v0/account")["expired"] is True
    assert TOKEN not in json.dumps(answer)


@pytest.mark.parametrize(("error", "status", "code"), [
    (NetworkError("GET https://api.github.com/user/repos: connection refused"), 503, "offline"),
    (GitHubError(403, "API rate limit hit", rate_limited=True), 503, "rate_limited"),
])
def test_github_failures(world: World, error: Exception, status: int, code: str) -> None:
    _signed_in(world)
    world.github.list_error = error
    for path in ("/v0/account/apps", "/v0/account/shared"):
        got, answer = _call(world.server, "GET", path)
        assert (got, answer["error"]["code"]) == (status, code)


def test_the_key_job_makes_the_key_and_records_it(world: World) -> None:
    _signed_in(world)
    assert _get(world.server, "/v0/account")["publishing_key"]["state"] == "missing"

    status, answer = _call(world.server, "POST", "/v0/account/publishing-key", {})
    assert status == 202 and list(answer) == ["job"], answer
    job = answer["job"]
    assert (job["kind"], job["target"], job["steps"]) == ("publishing_key", "", ["key"])

    done = _wait(world.server, job["id"])
    key = store_keys.ssh_dir() / DEDICATED
    assert done["state"] == "done", done
    assert done["result"] == {"state": "ready", "path": tilde(key)}
    assert key.is_file() and key.with_name(f"{DEDICATED}.pub").is_file()
    public = key.with_name(f"{DEDICATED}.pub").read_text().split()
    assert f"{public[0]} {public[1]}" in [" ".join(k.split()[:2]) for k in world.github.keys["wizard"]]

    saved = saved_credentials(resolve_gh=False)
    assert saved is not None and saved.token == TOKEN and saved.login == "wizard"
    assert (saved.signing_key, saved.signing_key_registered, saved.signing_key_managed) == (key, True, True)
    assert saved.signing_key_public == f"{public[0]} {public[1]}" and not saved.signing_key_needs_upload
    assert _get(world.server, "/v0/account?verify=1")["publishing_key"] == {
        "state": "ready", "path": tilde(key), "managed": True,
    }

    # Recorded as made by monorobot, so a sign-out that asks for it deletes it.
    status, answer = _call(world.server, "POST", "/v0/account/logout", {"keep_key": False})
    assert (status, answer) == (200, {"signed_in": False, "key_removed": True})
    assert not key.exists()


def test_the_key_job_again_sets_up_the_same_key(world: World) -> None:
    _signed_in(world)
    first = _wait(world.server, _call(world.server, "POST", "/v0/account/publishing-key", {})[1]["job"]["id"])
    second = _wait(world.server, _call(world.server, "POST", "/v0/account/publishing-key", {})[1]["job"]["id"])
    assert first["result"] == second["result"] and second["state"] == "done"
    assert len(world.github.keys["wizard"]) == 1


def test_a_key_already_on_the_account_is_used_and_not_managed(world: World) -> None:
    folder = store_keys.ssh_dir()
    folder.mkdir(parents=True, exist_ok=True)
    own, public = make_ed25519_key(folder, "id_ed25519")
    world.github.keys["wizard"] = [public]
    _signed_in(world)

    done = _wait(world.server, _call(world.server, "POST", "/v0/account/publishing-key", {})[1]["job"]["id"])
    assert done["result"] == {"state": "ready", "path": tilde(own)}
    assert not (folder / DEDICATED).exists()
    assert not any(c.startswith("add_ssh_signing_key") for c in world.github.calls)
    assert _get(world.server, "/v0/account")["publishing_key"] == {"state": "ready", "path": tilde(own),
                                                                    "managed": False}


def test_a_sign_in_that_may_not_add_keys_is_scope_missing(world: World) -> None:
    world.github.can_add_keys = False
    _signed_in(world)

    failed = _wait(world.server, _call(world.server, "POST", "/v0/account/publishing-key", {})[1]["job"]["id"])
    assert failed["state"] == "failed"
    assert failed["error"]["code"] == "scope_missing"
    assert failed["error"]["message"] == "Sign in again to allow publishing."
    assert TOKEN not in json.dumps(failed)

    key = store_keys.ssh_dir() / DEDICATED
    assert _get(world.server, "/v0/account")["publishing_key"] == {
        "state": "needs_upload", "path": tilde(key), "managed": True,
    }
    saved = saved_credentials(resolve_gh=False)
    assert saved is not None and saved.signing_key_needs_upload and not saved.signing_key_registered

    # Signed in again with the scope: the same key goes up.
    world.github.can_add_keys = True
    done = _wait(world.server, _call(world.server, "POST", "/v0/account/publishing-key", {})[1]["job"]["id"])
    assert done["result"] == {"state": "ready", "path": tilde(key)}
    assert _get(world.server, "/v0/account")["publishing_key"]["state"] == "ready"


def test_the_key_job_shares_the_account_slot_and_holds_off_sign_out(world: World) -> None:
    _signed_in(world)
    world.github.key_gate = threading.Event()
    status, answer = _call(world.server, "POST", "/v0/account/publishing-key", {})
    assert status == 202
    job_id = answer["job"]["id"]
    assert world.github.key_lookup_started.wait(10.0)

    status, busy = _call(world.server, "POST", "/v0/account/publishing-key", {})
    assert (status, busy["error"]["code"], busy["error"]["info"]) == (409, "busy", {"job_id": job_id})
    status, busy = _call(world.server, "POST", "/v0/account/login", {})
    assert (status, busy["error"]["code"]) == (409, "busy")
    status, busy = _call(world.server, "POST", "/v0/account/logout", {})
    assert (status, busy["error"]["code"], busy["error"]["info"]) == (409, "busy", {"job_id": job_id})

    world.github.key_gate.set()
    assert _wait(world.server, job_id)["state"] == "done"
    assert saved_credentials(resolve_gh=False) is not None   # still signed in


def test_a_sign_out_from_a_terminal_mid_job_saves_nothing(world: World) -> None:
    _signed_in(world)
    world.github.key_gate = threading.Event()
    job_id = _call(world.server, "POST", "/v0/account/publishing-key", {})[1]["job"]["id"]
    assert world.github.key_lookup_started.wait(10.0)
    from monorobot.store.auth import clear_credentials

    clear_credentials()   # `monorobot logout` in a terminal
    world.github.key_gate.set()
    failed = _wait(world.server, job_id)
    assert (failed["state"], failed["error"]["code"]) == ("failed", "auth_required")
    assert saved_credentials(resolve_gh=False) is None   # the sign-in was not brought back

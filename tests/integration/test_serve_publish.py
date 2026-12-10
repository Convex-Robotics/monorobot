"""Publish, make public and remove through serve, against ``FakeGitHub`` and a fake store that lists what it is
sent (``store_api_fake``)."""

from __future__ import annotations

import http.client
import json
import os
import tarfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from monorobot.packaging.install import read_manifest
from monorobot.serve.deps import ServeDeps
from monorobot.serve.server import EngineServer
from monorobot.store import keys as store_keys
from monorobot.store.auth import Credentials, save_credentials
from monorobot.store.push import catalog_version_entry
from monorobot.store.storeapi import listing_body
from tests.e2e.wsclient import WSClient
from tests.unit.store_api_fake import LIVE, FakeStore, empty_catalog
from tests.unit.store_helpers import FakeGitHub, local_server, make_ed25519_key, requires_sshsig  # noqa: F401

# Publishing signs with ssh-keygen -Y (OpenSSH 8.0 or newer).
pytestmark = [pytest.mark.integration, requires_sshsig]

APP_ORIGIN = "tauri://localhost"
TOKEN = "gho_" + "Q" * 36
RESULT_KEYS = ["ref", "version", "release_url", "catalog_pr_url", "private", "listed", "listed_now", "held"]
MUTATIONS = (
    "create_repo", "create_org_repo", "create_release", "upload_asset", "publish_release", "delete_release",
    "set_repo_visibility",
)


@dataclass
class World:
    server: EngineServer
    github: FakeGitHub
    home: Path
    www: Path
    store: FakeStore
    key: Path | None = None


@pytest.fixture
def world(local_server, child_home: Path, monkeypatch, switch_env) -> World:  # noqa: F811
    monkeypatch.setenv("HOME", str(child_home))   # folders must be in the user's home (body_path)
    store = FakeStore(listing=LIVE, removal=LIVE, catalog=empty_catalog()).start()
    switch_env(MONOROBOT_TEST_SEAMS="1", MONOROBOT_STORE_URL=store.url)
    github = FakeGitHub(local_server, login="wizard")
    server = EngineServer(origins=[APP_ORIGIN], deps=ServeDeps(github_factory=lambda _token: github),
                          apps_poll_interval=0.05)
    server.start()
    try:
        yield World(server, github, child_home, local_server.root, store)
    finally:
        server.stop()
        store.stop()


def _call(server: EngineServer, method: str, path: str, body: Any = None) -> tuple[int, Any]:
    conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=10)
    try:
        headers = {"Host": server.host_header, "Authorization": f"Bearer {server.token}"}
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        conn.request(method, path, body=data, headers=headers)
        resp = conn.getresponse()
        raw = resp.read()
        return resp.status, json.loads(raw) if raw else None
    finally:
        conn.close()


def _wait_job(server: EngineServer, job_id: str, timeout: float = 30.0) -> dict:
    deadline = time.monotonic() + timeout
    while True:
        status, payload = _call(server, "GET", f"/v0/jobs/{job_id}")
        assert status == 200, payload
        job = payload["job"]
        if job["state"] in ("done", "failed", "cancelled"):
            return job
        assert time.monotonic() < deadline, f"job still {job['state']}: {job}"
        time.sleep(0.02)


def _start(world: World, path: str, body: dict[str, Any]) -> dict:
    status, payload = _call(world.server, "POST", path, body)
    assert status == 202, payload
    return payload["job"]


def _run(world: World, path: str, body: dict[str, Any]) -> tuple[dict, list[str]]:
    """Start a job, follow it on the events stream to its end: the ended job and the steps it went through."""
    client = WSClient(world.server, query="?topics=jobs")
    try:
        assert client.status == 101
        job = _start(world, path, body)
        steps: list[str] = []
        deadline = time.monotonic() + 30
        while True:
            assert time.monotonic() < deadline, "the job did not end"
            message = client.recv_json()
            if message["topic"] != "jobs" or message["data"]["id"] != job["id"]:
                continue
            data = message["data"]
            if data["step"] and (not steps or steps[-1] != data["step"]):
                steps.append(data["step"])
            if data["state"] in ("done", "failed", "cancelled"):
                return _wait_job(world.server, job["id"]), steps
    finally:
        client.close()


def _publish(world: World, folder: Path, **body: Any) -> tuple[dict, list[str]]:
    body.setdefault("visibility", "private")
    return _run(world, "/v0/publish", {"folder": str(folder), **body})


def _done(job: dict) -> dict:
    assert job["state"] == "done", job
    return job["result"]


def _failed(job: dict) -> dict:
    assert job["state"] == "failed", job
    assert job["result"] is None
    return job["error"]


def _sign_in(world: World, *, key: bool = True, login: str = "wizard") -> None:
    key_path: Path | None = None
    public = ""
    if key:
        folder = store_keys.ssh_dir()
        folder.mkdir(parents=True, exist_ok=True)
        if world.key is None:
            world.key, _line = make_ed25519_key(folder, "monorobot_ed25519")
        key_path = world.key
        public = (folder / "monorobot_ed25519.pub").read_text().strip()
        world.github.keys[login] = [public]
    save_credentials(Credentials(
        TOKEN, login, "token", signing_key=key_path, signing_key_registered=key,
        signing_key_managed=key, signing_key_public=" ".join(public.split()[:2]),
    ))
    world.server.session.clear()


def _app(world: World, name: str = "desk-lamp", *, version: str = "0.1.0", tool: str = "") -> Path:
    folder = world.home / "robots" / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "pyproject.toml").write_text(
        f'[project]\nname = "{name}"\nversion = "{version}"\ndescription = "Points a lamp where you work."\n'
        f'requires-python = ">=3.12"\ndependencies = ["monorobot"]\n\n{tool}\n', encoding="utf-8",
    )
    (folder / "robot.yaml").write_text(
        "rate_hz: 30\nrobot:\n  type: sim_so101_follower\n  isolate: true\ndevices: []\n", encoding="utf-8",
    )
    (folder / "main.py").write_text(
        "from monorobot.sdk import App\n\n\nclass Lamp(App):\n    def loop(self):\n        pass\n", encoding="utf-8",
    )
    return folder


def _set_version(folder: Path, version: str) -> None:
    py = folder / "pyproject.toml"
    text = py.read_text(encoding="utf-8")
    start = text.index('version = "')
    end = text.index('"', start + len('version = "'))
    py.write_text(f'{text[:start]}version = "{version}{text[end:]}', encoding="utf-8")


def _mutations(github: FakeGitHub) -> list[str]:
    return [c for c in github.calls if c.startswith(MUTATIONS)]


def _apps(world: World) -> dict:
    """What the store lists now, by app."""
    return world.store.catalog["apps"]


def _list_privately(world: World, folder: Path, key: str, version: str = "0.1.0") -> None:
    """List a released version as private, as older engines listed private apps while the store was private."""
    owner, name = key.split("/")
    release = world.github.get_release_by_tag(owner, name, f"v{version}")
    assert release is not None
    assets = {a["name"]: a for a in release["assets"]}
    package = assets[f"{name}-{version}.mrbot"]
    served = world.www / "_private" if world.github.repos[(owner, name)]["private"] else world.www
    built = served / owner / name / "releases" / "download" / f"v{version}" / package["name"]
    entry = catalog_version_entry(
        read_manifest(built), mrbot_url=package["browser_download_url"],
        sig_url=assets[f"{package['name']}.sig"]["browser_download_url"],
        sha256=package["digest"].removeprefix("sha256:"), size=package["size"], signed_by="wizard", private=True,
        published_at="2026-10-20T09:00:00+00:00",
    )
    world.store._list(listing_body(key, version, entry, description="", robots=[],
                                   repo=world.github.repo_url(owner, name)))


def _listed(world: World, *, private: bool) -> Path:
    """A published app (0.1.0) the store lists: public, or private as older engines listed private apps."""
    folder = _app(world)
    result = _done(_publish(world, folder, visibility="private" if private else "public")[0])
    if private:
        _list_privately(world, folder, "wizard/desk-lamp")
    else:
        assert result["listed_now"] is True, result
    return folder


def test_a_listed_publish(world: World) -> None:
    _sign_in(world)
    folder = _app(world)
    job, steps = _publish(world, folder, visibility="public")
    assert (job["kind"], job["target"]) == ("publish", str(folder))
    assert job["steps"] == ["pack", "release", "upload", "list"] and steps == job["steps"]
    result = _done(job)
    assert list(result) == RESULT_KEYS
    assert result == {
        "ref": "wizard/desk-lamp", "version": "0.1.0",
        "release_url": f"{world.github.repo_url('wizard', 'desk-lamp')}/releases/tag/v0.1.0",
        "catalog_pr_url": None, "private": False, "listed": True, "listed_now": True, "held": False,
    }
    entry = _apps(world)["wizard/desk-lamp"]["versions"]["0.1.0"]
    assert "private" not in entry and entry["signed_by"] == "wizard" and entry["sig_url"].endswith(".mrbot.sig")
    repo = world.github.repos[("wizard", "desk-lamp")]
    assert repo["private"] is False and repo["topics"] == ["monorobot-app"]
    assets = [a["name"] for a in world.github.releases[("wizard", "desk-lamp")][0]["assets"]]
    assert assets == ["desk-lamp-0.1.0.mrbot", "desk-lamp-0.1.0.mrbot.sig"]
    status, payload = _call(world.server, "GET", f"/v0/jobs/{job['id']}?log=1")
    assert status == 200 and any("Listing it in the store" in line for line in payload["log"])


def test_the_job_message_follows_the_publish_log(world: World) -> None:
    _sign_in(world)
    folder = _app(world)
    client = WSClient(world.server, query="?topics=jobs")
    try:
        assert client.status == 101
        job = _start(world, "/v0/publish", {"folder": str(folder), "visibility": "public"})
        messages: list[str] = []
        deadline = time.monotonic() + 30
        while True:
            assert time.monotonic() < deadline, "the job did not end"
            data = client.recv_json()["data"]
            if data.get("id") != job["id"]:
                continue
            messages.append(data["message"])
            if data["state"] in ("done", "failed", "cancelled"):
                break
    finally:
        client.close()
    assert data["state"] == "done", data
    assert "Creating public repository " + world.github.repo_url("wizard", "desk-lamp") in messages
    assert "Listing it in the store" in messages
    assert all("\u2014" not in m and "\n" not in m for m in messages)


def test_a_public_publish(world: World) -> None:
    _sign_in(world)
    job, steps = _publish(world, _app(world), visibility="public")
    assert steps == ["pack", "release", "upload", "list"]
    result = _done(job)
    assert result["private"] is False and result["listed"] is True and result["catalog_pr_url"] is None
    entry = _apps(world)["wizard/desk-lamp"]["versions"]["0.1.0"]
    assert "private" not in entry
    assert world.github.repos[("wizard", "desk-lamp")]["private"] is False


def test_a_private_app_not_listed_is_shared(world: World) -> None:
    _sign_in(world)
    job, steps = _publish(world, _app(world), visibility="private", list_private=False)
    assert job["steps"] == ["pack", "release", "upload", "share"] and steps == job["steps"]
    result = _done(job)
    assert result["private"] is True and result["listed"] is False and result["catalog_pr_url"] is None
    assert world.store.listing_calls() == []


def test_the_last_step_follows_the_repo(world: World) -> None:
    _sign_in(world)
    folder = _app(world)
    _done(_publish(world, folder, visibility="private")[0])
    _set_version(folder, "0.2.0")
    # No visibility: the repo says private, so the plan's `list` becomes `share`.
    job, steps = _publish(world, folder, visibility=None)
    assert job["steps"] == ["pack", "release", "upload", "share"] and steps == job["steps"]
    assert _done(job)["version"] == "0.2.0"


def test_store_images_go_up_with_the_package(world: World) -> None:
    from tests.unit.test_packaging_store_media import png_bytes

    _sign_in(world)
    folder = _app(world, tool='[tool.monorobot.store]\nicon = "store/icon.png"\nscreenshots = ["store/big.png"]\n')
    (folder / "store").mkdir()
    (folder / "store" / "icon.png").write_bytes(png_bytes())
    (folder / "store" / "big.png").write_bytes(png_bytes(pad=3 * 1024 * 1024))
    job, _steps = _publish(world, folder, visibility="public")
    _done(job)
    assets = [a["name"] for a in world.github.releases[("wizard", "desk-lamp")][0]["assets"]]
    assert assets == ["desk-lamp-0.1.0.mrbot", "desk-lamp-0.1.0.mrbot.sig", "icon.png"]
    entry = _apps(world)["wizard/desk-lamp"]["versions"]["0.1.0"]
    assert entry["media"] == {"icon": "icon.png", "screenshots": []}
    status, payload = _call(world.server, "GET", f"/v0/jobs/{job['id']}?log=1")
    warned = [line for line in payload["log"] if line.startswith("warning: store/big.png is over 2 MB")]
    assert status == 200 and len(warned) == 1


def test_a_new_app_needs_a_visibility(world: World) -> None:
    _sign_in(world)
    error = _failed(_publish(world, _app(world), visibility=None)[0])
    assert error["code"] == "bad_request"
    assert ("wizard", "desk-lamp") not in world.github.repos


def test_an_organization_owner(world: World) -> None:
    _sign_in(world)
    world.github.add_org("acme", members=["wizard"])
    job, _steps = _publish(world, _app(world), visibility="public", owner="acme")
    result = _done(job)
    assert result["ref"] == "acme/desk-lamp" and result["private"] is False and result["listed_now"] is True
    entry = _apps(world)["acme/desk-lamp"]["versions"]["0.1.0"]
    assert entry["signed_by"] == "wizard" and "private" not in entry
    assert world.github.repos[("acme", "desk-lamp")]["topics"] == ["monorobot-app"]


def test_the_publisher_in_pyproject(world: World) -> None:
    _sign_in(world)
    world.github.add_org("acme", members=["wizard"])
    folder = _app(world, tool='[tool.monorobot]\npublisher = "acme"\n')
    assert _done(_publish(world, folder)[0])["ref"] == "acme/desk-lamp"


def test_already_published(world: World) -> None:
    _sign_in(world)
    folder = _app(world)
    _done(_publish(world, folder)[0])
    uploads = [c for c in world.github.calls if c.startswith("upload_asset")]
    job, steps = _publish(world, folder)
    error = _failed(job)
    assert error["code"] == "already_published" and job["step"] == "release" and steps[-1] == "release"
    assert [c for c in world.github.calls if c.startswith("upload_asset")] == uploads


def test_local_failures_stop_it_at_pack(world: World) -> None:
    _sign_in(world)
    folder = _app(world)
    (folder / "main.py").unlink()
    job, _steps = _publish(world, folder)
    assert _failed(job)["code"] == "missing_files" and job["step"] == "pack"

    bad = _app(world, "lamp-bad", version="1..0")
    job, _steps = _publish(world, bad)
    assert _failed(job)["code"] == "bad_version" and job["step"] == "pack"

    linked = _app(world, "lamp-linked")
    py = linked / "pyproject.toml"
    py.write_text(py.read_text().replace('["monorobot"]', '["lamp @ https://example.com/lamp-1.0-py3-none-any.whl"]'))
    assert _failed(_publish(world, linked)[0])["code"] == "bad_dependency"

    broken = _app(world, "lamp-broken")
    (broken / "robot.yaml").write_text("rate_hz: 30\nrobot: {}\n", encoding="utf-8")
    job, _steps = _publish(world, broken)
    assert _failed(job)["code"] == "build_failed" and job["step"] == "pack"
    assert _mutations(world.github) == []


@pytest.mark.parametrize("robot, detail", [
    ("robot: sim_so101_follower", "`robot:` must be a mapping with `type:`, like robot: {type: sim_so101_follower}"),
    ("robot:\n  type: 5", "`robot.type:` must be a robot type, like type: hf_so101_follower (got int)"),
])
def test_a_robot_yaml_of_the_wrong_shape_stops_it_at_pack(world: World, robot: str, detail: str) -> None:
    _sign_in(world)
    folder = _app(world)
    (folder / "robot.yaml").write_text(f"rate_hz: 30\n{robot}\n", encoding="utf-8")
    job, _steps = _publish(world, folder)
    error = _failed(job)
    assert (error["code"], job["step"]) == ("build_failed", "pack"), job
    assert error["message"] == "Packing the app failed." and detail in error["detail"]
    assert _mutations(world.github) == []


def test_a_modules_folder_that_links_outside_the_app_is_never_published(world: World, tmp_path: Path) -> None:
    _sign_in(world)
    secrets = tmp_path / "not-the-app" / ".ssh"          # a stand-in for ~/.ssh, in the test's folder
    secrets.mkdir(parents=True)
    (secrets / "id_ed25519").write_text("-----BEGIN OPENSSH PRIVATE KEY-----\nnot a real key\n")
    folder = _app(world, "lamp-linked-modules")
    (folder / "modules").symlink_to(secrets, target_is_directory=True)
    job, _steps = _publish(world, folder)
    error = _failed(job)
    assert (error["code"], job["step"]) == ("build_failed", "pack"), job
    assert "modules/ is a symlink" in error["detail"]
    assert _mutations(world.github) == []                 # no repo, no release, nothing uploaded


def test_files_that_look_like_secrets_are_never_uploaded(world: World) -> None:
    _sign_in(world)
    folder = _app(world)
    for rel, text in {
        "modules/helpers.py": "SPEED = 1\n",
        "modules/.env": "OPENAI_API_KEY=sk-not-a-real-key\n",
        "weights/.netrc": "machine huggingface.co login me password not-a-real-token\n",
        "weights/policy.pt": "weights",
    }.items():
        (folder / rel).parent.mkdir(parents=True, exist_ok=True)
        (folder / rel).write_text(text, encoding="utf-8")
    job, _steps = _publish(world, folder)
    _done(job)
    uploaded = folder / "dist" / "desk-lamp-0.1.0.mrbot"     # push builds into the folder's dist/, then uploads it
    assert f"upload_asset:wizard/desk-lamp:{uploaded.name}" in world.github.calls
    with tarfile.open(uploaded, "r:gz") as tar:
        names = {member.name for member in tar.getmembers()}
        manifest = json.loads(tar.extractfile("manifest.json").read())   # type: ignore[union-attr]
    assert names == {"manifest.json", "main.py", "pyproject.toml", "robot.yaml", "modules/helpers.py",
                     "weights/policy.pt"}
    assert [weight["path"] for weight in manifest["weights"]] == ["weights/policy.pt"]
    status, payload = _call(world.server, "GET", f"/v0/jobs/{job['id']}?log=1")
    assert status == 200
    for rel in ("modules/.env", "weights/.netrc"):
        assert f"warning: left out {rel}, which looks like a secret (a key, a password or an .env file)." in (
            payload["log"]
        )


HF_STAND_IN = "hf_" + ("StandIn0" * 5)[:34]      # shaped like a Hugging Face token; not a real one


def test_files_that_hold_a_token_or_a_key_are_never_uploaded(world: World) -> None:
    _sign_in(world)
    folder = _app(world)
    for rel, text in {
        "modules/helpers.py": "SPEED = 1\n",
        "modules/credentials.json": f'{{"token": "{HF_STAND_IN}"}}\n',
        "modules/robot_key": "PuTTY-User-Key-File-3: ssh-ed25519\nEncryption: none\n",
    }.items():
        (folder / rel).parent.mkdir(parents=True, exist_ok=True)
        (folder / rel).write_text(text, encoding="utf-8")
    job, _steps = _publish(world, folder)
    _done(job)
    uploaded = folder / "dist" / "desk-lamp-0.1.0.mrbot"
    assert f"upload_asset:wizard/desk-lamp:{uploaded.name}" in world.github.calls
    with tarfile.open(uploaded, "r:gz") as tar:
        names = {member.name for member in tar.getmembers()}
    assert names == {"manifest.json", "main.py", "pyproject.toml", "robot.yaml", "modules/helpers.py"}
    status, payload = _call(world.server, "GET", f"/v0/jobs/{job['id']}?log=1")
    assert status == 200
    for rel in ("modules/credentials.json", "modules/robot_key"):
        assert f"warning: left out {rel}, which looks like a secret (a key, a password or an .env file)." in (
            payload["log"]
        )


def test_a_token_in_main_py_is_never_published(world: World) -> None:
    """main.py is always packed, so a token in it stops the publish at ``pack``, uploading nothing."""
    _sign_in(world)
    folder = _app(world)
    main = folder / "main.py"
    text = main.read_text(encoding="utf-8")
    main.write_text(text + f'\nHF_TOKEN = "{HF_STAND_IN}"\n', encoding="utf-8")
    line = text.count("\n") + 2
    job, _steps = _publish(world, folder)
    error = _failed(job)
    assert (error["code"], job["step"]) == ("build_failed", "pack"), job
    assert f"main.py line {line} holds what looks like a Hugging Face token" in error["detail"]
    assert HF_STAND_IN not in json.dumps(job)
    assert _mutations(world.github) == []                 # no repo, no release, nothing uploaded


def test_no_publishing_key(world: World) -> None:
    _sign_in(world, key=False)
    job, _steps = _publish(world, _app(world))
    error = _failed(job)
    assert error["code"] == "key_missing" and job["step"] == "pack"
    assert _mutations(world.github) == []


def test_a_key_github_does_not_have(world: World) -> None:
    _sign_in(world)
    world.github.keys["wizard"] = []
    assert _failed(_publish(world, _app(world))[0])["code"] == "key_missing"
    assert _mutations(world.github) == []


def test_a_private_listing_is_refused_before_a_job(world: World) -> None:
    """``list_private`` true (the 0.5.0 app always sends false): the store is public, so it is refused."""
    _sign_in(world)
    status, payload = _call(world.server, "POST", "/v0/publish",
                            {"folder": str(_app(world)), "visibility": "private", "list_private": True})
    assert (status, payload["error"]["code"]) == (409, "store_is_public")
    assert _call(world.server, "GET", "/v0/jobs")[1]["jobs"] == []
    assert _mutations(world.github) == []


def test_a_listing_the_store_cant_take_ends_done_and_unlisted(world: World) -> None:
    _sign_in(world)
    world.store.listing = "post_503"
    job, _steps = _publish(world, _app(world), visibility="public")
    result = _done(job)
    assert (result["listed"], result["listed_now"], result["held"], result["catalog_pr_url"]) == (
        False, False, False, None)
    assert any(line.startswith("catalog: the store couldn't take the listing (unavailable). Run `monorobot push` "
                               "again") for line in _log(world, job))
    assert world.github.get_release_by_tag("wizard", "desk-lamp", "v0.1.0") is not None


def test_a_private_publish_of_an_app_made_public(world: World) -> None:
    """Made public, then its next version published with the wizard's default "Private": refused, not offline."""
    _sign_in(world)
    folder = _listed(world, private=False)
    _set_version(folder, "0.2.0")
    before = _mutations(world.github)
    job, _steps = _publish(world, folder, visibility="private")
    error = _failed(job)
    assert (error["code"], job["step"]) == ("visibility_mismatch", "release"), error
    assert "already public" in error["detail"]
    assert _mutations(world.github) == before
    assert _done(_publish(world, folder, visibility="public")[0])["version"] == "0.2.0"


def test_an_organization_repo_without_push_access(world: World) -> None:
    _sign_in(world)
    world.github.add_org("acme", members=["wizard"])
    world.github.add_repo("acme", "desk-lamp", push=False)
    assert _failed(_publish(world, _app(world), owner="acme")[0])["code"] == "forbidden"


def test_publishing_drops_the_cached_account_apps(world: World) -> None:
    _sign_in(world)
    status, payload = _call(world.server, "GET", "/v0/account/apps")
    assert status == 200 and payload == {"apps": []}
    _done(_publish(world, _app(world))[0])
    deadline = time.monotonic() + 10
    while True:
        status, payload = _call(world.server, "GET", "/v0/account/apps")
        assert status == 200
        if payload["apps"]:
            break
        assert time.monotonic() < deadline, "the account's apps were not read again"
        time.sleep(0.02)
    assert [a["id"] for a in payload["apps"]] == ["wizard/desk-lamp"]


def test_a_cancel_before_the_upload_creates_nothing(world: World) -> None:
    _sign_in(world)
    folder = _app(world)
    entered, release = threading.Event(), threading.Event()
    real_get_user = world.github.get_user

    def slow_user() -> dict:
        entered.set()
        release.wait(10)
        return real_get_user()

    world.github.get_user = slow_user   # type: ignore[method-assign]
    job = _start(world, "/v0/publish", {"folder": str(folder), "visibility": "private"})
    try:
        assert entered.wait(10)
        status, payload = _call(world.server, "POST", "/v0/publish/check", {"folder": str(folder)})
        assert status == 409 and payload["error"]["code"] == "busy"   # one check or publish of a folder at a time
        status, _payload = _call(world.server, "POST", f"/v0/jobs/{job['id']}/cancel", {})
        assert status == 200
    finally:
        release.set()
    assert _wait_job(world.server, job["id"])["state"] == "cancelled"
    assert _mutations(world.github) == []


def test_publish_refusals(world: World, tmp_path: Path) -> None:
    folder = _app(world)
    status, payload = _call(world.server, "POST", "/v0/publish", {"folder": str(folder), "visibility": "private"})
    assert status == 401 and payload["error"]["code"] == "auth_required"
    _sign_in(world)
    status, payload = _call(world.server, "POST", "/v0/publish", {"folder": str(tmp_path / "elsewhere")})
    assert status == 400 and payload["error"]["code"] == "bad_folder"
    status, payload = _call(world.server, "POST", "/v0/publish", {"folder": str(folder), "owner": "not an org"})
    assert status == 400 and payload["error"]["detail"] == "$.owner: expected a GitHub login or organization"
    status, payload = _call(world.server, "POST", "/v0/publish", {"folder": str(folder), "visibility": "secret"})
    assert status == 400 and payload["error"]["code"] == "bad_request"
    status, payload = _call(world.server, "POST", "/v0/publish", {"folder": str(folder), "list_private": "yes"})
    assert status == 400 and payload["error"]["code"] == "bad_request"
    assert _mutations(world.github) == []


def test_health_says_publish(world: World) -> None:
    status, payload = _call(world.server, "GET", "/v0/health")
    assert status == 200 and "publish" in payload["capabilities"]


def test_make_public_lists_an_unlisted_private_app(world: World) -> None:
    _sign_in(world)
    _done(_publish(world, _app(world), visibility="private", list_private=False)[0])
    assert world.store.listing_calls() == []
    job, steps = _run(world, "/v0/publish/wizard/desk-lamp/make-public", {})
    assert (job["kind"], job["target"], job["steps"]) == ("make_public", "wizard/desk-lamp", ["repo", "catalog"])
    assert steps == ["repo", "catalog"]
    assert _done(job) == {"ref": "wizard/desk-lamp", "catalog_pr_url": None, "listed": True, "listed_now": True,
                          "held": False}
    assert world.github.repos[("wizard", "desk-lamp")]["private"] is False
    entry = _apps(world)["wizard/desk-lamp"]
    assert entry["latest"] == "0.1.0" and "private" not in entry["versions"]["0.1.0"]
    assert entry["versions"]["0.1.0"]["signed_by"] == "wizard"


def test_make_public_refusals(world: World) -> None:
    status, payload = _call(world.server, "POST", "/v0/publish/wizard/desk-lamp/make-public", {})
    assert status == 401 and payload["error"]["code"] == "auth_required"
    _sign_in(world)
    for path in ("/v0/publish/wizard/ghost/make-public", "/v0/publish/-bad-/x/make-public",
                 "/v0/publish/wizard/Bad Name/make-public"):
        status, payload = _call(world.server, "POST", path.replace(" ", "%20"), {})
        assert status == 404 and payload["error"]["code"] == "not_found", (path, payload)
    # Another user's app, even one this account may push to.
    world.github.add_repo("someone", "lamp", private=True)
    status, payload = _call(world.server, "POST", "/v0/publish/someone/lamp/make-public", {})
    assert status == 403 and payload["error"]["code"] == "forbidden"
    # An organization's app this account may only read.
    world.github.add_org("acme", members=["wizard"])
    world.github.add_repo("acme", "lamp", private=True, push=False)
    status, payload = _call(world.server, "POST", "/v0/publish/acme/lamp/make-public", {})
    assert status == 403 and payload["error"]["code"] == "forbidden"
    assert _mutations(world.github) == []


def test_make_public_of_an_org_app_needs_admin(world: World) -> None:
    _sign_in(world)
    world.github.add_org("acme", members=["wizard"])
    _done(_publish(world, _app(world), visibility="private", owner="acme")[0])
    world.github.repos[("acme", "desk-lamp")]["permissions"]["admin"] = False
    job, _steps = _run(world, "/v0/publish/acme/desk-lamp/make-public", {})
    assert _failed(job)["code"] == "forbidden"
    assert world.github.repos[("acme", "desk-lamp")]["private"] is True


def test_make_public_of_an_unsigned_release(world: World) -> None:
    from monorobot.store.push import push

    _sign_in(world)
    push(_app(world), gh=world.github, sign=False, visibility="private", sleep=lambda _s: None)
    job, _steps = _run(world, "/v0/publish/wizard/desk-lamp/make-public", {})
    assert _failed(job)["code"] == "not_signed"
    assert world.github.repos[("wizard", "desk-lamp")]["private"] is True


def _respell(world: World, old: str, new: str) -> None:
    """The store spells an app's key ``new``; serve reads it again."""
    _apps(world)[new] = _apps(world).pop(old)
    status, payload = _call(world.server, "GET", "/v0/catalog?refresh=1")
    assert status == 200 and new in [app["id"] for app in payload["apps"]], payload


def test_make_public_and_remove_name_the_app_as_the_catalog_spells_it(world: World) -> None:
    _sign_in(world)
    _listed(world, private=True)
    _respell(world, "wizard/desk-lamp", "Wizard/desk-lamp")   # GitHub's login is "wizard"
    entered, release = threading.Event(), threading.Event()
    real_visibility = world.github.set_repo_visibility

    def slow_visibility(owner: str, repo: str, *, private: bool) -> dict:
        entered.set()
        release.wait(10)
        return real_visibility(owner, repo, private=private)

    world.github.set_repo_visibility = slow_visibility   # type: ignore[method-assign]
    job = _start(world, "/v0/publish/wizard/desk-lamp/make-public", {})
    try:
        assert job["target"] == "Wizard/desk-lamp", job
        assert entered.wait(10)
        # A remove of the same app waits for it, however the handle is spelled.
        for spelled in ("Wizard", "wizard", "WIZARD"):
            status, payload = _call(world.server, "POST", f"/v0/publish/{spelled}/desk-lamp/remove", {})
            assert status == 409 and payload["error"]["code"] == "busy", (spelled, payload)
            assert payload["error"]["info"] == {"job_id": job["id"]}
    finally:
        release.set()
    assert _done(_wait_job(world.server, job["id"])) == {
        "ref": "Wizard/desk-lamp", "catalog_pr_url": None, "listed": True, "listed_now": True, "held": False}
    assert sorted(_apps(world)) == ["Wizard/desk-lamp"]

    # Not listed: the app is named as the request names it.
    world.github.add_repo("wizard", "lamp-two", private=True)
    status, payload = _call(world.server, "POST", "/v0/publish/Wizard/lamp-two/make-public", {})
    assert status == 202 and payload["job"]["target"] == "Wizard/lamp-two", payload
    _wait_job(world.server, payload["job"]["id"])


def test_remove_one_version(world: World) -> None:
    _sign_in(world)
    folder = _listed(world, private=False)
    _set_version(folder, "0.2.0")
    _done(_publish(world, folder, visibility="public")[0])

    job, steps = _run(world, "/v0/publish/wizard/desk-lamp/remove", {"version": "0.2.0", "delete_release": False})
    assert (job["kind"], job["target"], job["steps"]) == ("store_remove", "wizard/desk-lamp", ["catalog", "release"])
    assert steps == ["catalog", "release"]
    assert _done(job) == {
        "ref": "wizard/desk-lamp", "catalog_pr_url": None, "release_deleted": False, "removed_now": True,
    }
    assert sorted(_apps(world)["wizard/desk-lamp"]["versions"]) == ["0.1.0"]
    assert world.github.get_release_by_tag("wizard", "desk-lamp", "v0.2.0") is not None


def test_remove_the_whole_app_and_its_releases(world: World) -> None:
    _sign_in(world)
    _listed(world, private=True)
    job, _steps = _run(world, "/v0/publish/wizard/desk-lamp/remove", {"version": None, "delete_release": True})
    result = _done(job)
    assert result["release_deleted"] is True and result["removed_now"] is True and result["catalog_pr_url"] is None
    assert "wizard/desk-lamp" not in _apps(world)
    assert world.github.get_release_by_tag("wizard", "desk-lamp", "v0.1.0") is None


def test_remove_refusals(world: World) -> None:
    status, payload = _call(world.server, "POST", "/v0/publish/wizard/desk-lamp/remove", {})
    assert status == 401 and payload["error"]["code"] == "auth_required"
    _sign_in(world)
    status, payload = _call(world.server, "POST", "/v0/publish/wizard/desk-lamp/remove", {})
    assert status == 404 and payload["error"]["code"] == "not_found"   # not listed
    _listed(world, private=False)
    status, payload = _call(world.server, "POST", "/v0/publish/wizard/desk-lamp/remove", {"version": "9.9.9"})
    assert status == 404 and payload["error"]["code"] == "not_found"
    status, payload = _call(world.server, "POST", "/v0/publish/wizard/desk-lamp/remove", {"version": "1..x/"})
    assert status == 400 and payload["error"]["code"] == "bad_request"
    status, payload = _call(world.server, "POST", "/v0/publish/wizard/desk-lamp/remove", {"delete_release": 1})
    assert status == 400 and payload["error"]["code"] == "bad_request"


@pytest.fixture
def store(world: World) -> FakeStore:
    """The world's fake store, for the tests that set its answers."""
    return world.store


def _run_said(world: World, path: str, body: dict[str, Any]) -> tuple[dict, dict[str, str]]:
    """Start a job and follow it: the ended job and the words each step started with."""
    client = WSClient(world.server, query="?topics=jobs")
    try:
        assert client.status == 101
        job = _start(world, path, body)
        words: dict[str, str] = {}
        deadline = time.monotonic() + 30
        while True:
            assert time.monotonic() < deadline, "the job did not end"
            message = client.recv_json()
            if message["topic"] != "jobs" or message["data"]["id"] != job["id"]:
                continue
            data = message["data"]
            if data["step"] and data["step"] not in words:
                words[data["step"]] = data["message"]
            if data["state"] in ("done", "failed", "cancelled"):
                return _wait_job(world.server, job["id"]), words
    finally:
        client.close()


def _log(world: World, job: dict) -> list[str]:
    status, payload = _call(world.server, "GET", f"/v0/jobs/{job['id']}?log=1")
    assert status == 200, payload
    return payload["log"]


def test_publish_lists_through_the_store(world: World, store) -> None:
    _sign_in(world)
    job, words = _run_said(world, "/v0/publish", {"folder": str(_app(world)), "visibility": "public"})
    result = _done(job)
    assert list(result) == RESULT_KEYS
    assert (result["listed"], result["listed_now"], result["held"]) == (True, True, False)
    assert result["catalog_pr_url"] is None
    assert words["list"] == "Listing it in the store"
    assert "catalog: listed in the store" in _log(world, job)
    # The catalog is read again at once (its `catalog` event tells Discover), signed out.
    calls = store.calls()
    assert calls.index("POST /v1/listings") < max(i for i, c in enumerate(calls) if c == "GET /v1/catalog")
    status, payload = _call(world.server, "GET", "/v0/catalog")
    assert status == 200 and "wizard/desk-lamp" in json.dumps(payload)


def test_publish_held_and_refused_through_the_store(world: World, store) -> None:
    _sign_in(world)
    store.listing = "post_202_held"
    held = _done(_publish(world, _app(world), visibility="public")[0])
    assert (held["listed"], held["listed_now"], held["held"]) == (True, False, True)
    store.listing = "post_409_other_bytes"
    job, _steps = _publish(world, _app(world, "lamp-two"), visibility="public")
    refused = _done(job)
    assert (refused["listed"], refused["listed_now"], refused["held"], refused["catalog_pr_url"]) == (
        False, False, False, None)
    assert any(line.startswith("catalog: the store refused it: version: 0.2.0 is listed with other bytes")
               for line in _log(world, job))


def test_publish_when_the_store_wont_take_the_token_says_run_it_again(world: World, store) -> None:
    _sign_in(world)
    store.exchange = (403, {}, {"error": {"code": "wrong_app", "message": "", "detail": ""}})
    job, words = _run_said(world, "/v0/publish", {"folder": str(_app(world)), "visibility": "public"})
    result = _done(job)
    assert (result["catalog_pr_url"], result["listed"], result["listed_now"]) == (None, False, False)
    assert words["list"] == "Listing it in the store"
    assert ("catalog: the store couldn't take the listing (wrong_app). Run `monorobot push` again in a few minutes "
            "to list it") in _log(world, job)


def test_make_public_and_remove_through_the_store(world: World, store) -> None:
    _sign_in(world)
    _done(_publish(world, _app(world), visibility="private")[0])
    assert store.listing_calls() == []

    job, words = _run_said(world, "/v0/publish/wizard/desk-lamp/make-public", {})
    assert _done(job) == {"ref": "wizard/desk-lamp", "catalog_pr_url": None, "listed": True, "listed_now": True,
                          "held": False}
    assert words["catalog"] == "Listing wizard/desk-lamp in the store"
    assert world.github.repos[("wizard", "desk-lamp")]["private"] is False

    # The store's catalog lists it now (the catalog repo never did): remove reads that one.
    store.removal = (200, {}, {"app": "wizard/desk-lamp", "removed": ["0.1.0"], "listed": []})
    job, words = _run_said(world, "/v0/publish/wizard/desk-lamp/remove", {"version": "0.1.0"})
    assert _done(job) == {"ref": "wizard/desk-lamp", "catalog_pr_url": None, "release_deleted": False,
                          "removed_now": True}
    assert words["catalog"] == "Taking wizard/desk-lamp@0.1.0 out of the store"
    assert "DELETE /v1/listings/wizard/desk-lamp/0.1.0" in store.calls()
    status, payload = _call(world.server, "POST", "/v0/publish/wizard/desk-lamp/remove", {})
    assert status == 404 and payload["error"]["code"] == "not_found"   # the store doesn't list it any more


# --- organizations ---


def test_a_publish_for_an_org_by_a_non_member_is_forbidden_before_any_release(world: World, store) -> None:
    _sign_in(world)
    world.github.add_org("acme-owner", members=["wizard"])
    store.orgs["get"] = "get_200_not_member"
    job, _steps = _publish(world, _app(world), visibility="public", owner="acme-owner")
    error = _failed(job)
    assert error["code"] == "forbidden"
    assert error["message"] == "Only members of this organization in the store can do this."
    assert error["info"] == {"reason": "org", "org": "acme-owner", "store_code": "not_org_member"}
    assert "monorobot org join acme-owner" in error["detail"]
    assert _mutations(world.github) == [] and store.listing_calls() == []


def test_a_publish_for_an_org_by_a_member_lists_it(world: World, store) -> None:
    _sign_in(world)
    world.github.add_org("acme-owner", members=["wizard"])
    store.orgs["get"] = "get_200_member"
    result = _done(_publish(world, _app(world), visibility="public", owner="acme-owner")[0])
    assert result["ref"] == "acme-owner/desk-lamp" and result["listed_now"] is True
    assert store.listing_calls()[0].body["entry"]["signed_by"] == "wizard"


def _org_listing(world: World, store, signer: str) -> None:
    world.github.add_org("acme", members=["wizard"])
    world.github.add_repo("acme", "arm", push=False)
    store.catalog["apps"]["acme/arm"] = {
        "description": "", "robots": ["sim_so101_follower"], "repo": world.github.repo_url("acme", "arm"),
        "latest": "0.1.0", "versions": {"0.1.0": {
            "mrbot_url": world.github.release_asset_url("acme", "arm", "v0.1.0", "arm-0.1.0.mrbot"),
            "sha256": "a" * 64, "size": 1, "sig_url": None, "signed_by": signer, "monorobot": "",
            "published_at": "",
        }},
    }


def test_with_the_store_on_it_decides_who_takes_an_orgs_version_out(world: World, store) -> None:
    """An org admin in the store, with no push right on GitHub and not the signer: the store takes it out."""
    _sign_in(world)
    _org_listing(world, store, "someone-else")
    store.removal = (200, {}, {"app": "acme/arm", "removed": ["0.1.0"], "listed": []})
    result = _done(_run(world, "/v0/publish/acme/arm/remove", {"version": "0.1.0"})[0])
    assert result["removed_now"] is True and "DELETE /v1/listings/acme/arm/0.1.0" in store.calls()


def test_with_the_store_on_its_refusal_is_the_answer(world: World, store) -> None:
    _sign_in(world)
    _org_listing(world, store, "someone-else")
    store.removal = (403, {}, {"error": {"code": "not_org_member", "message": "Only members of this organization "
                                         "in the store can do this.", "detail": "only admins remove versions others "
                                         "signed"}})
    job, _steps = _run(world, "/v0/publish/acme/arm/remove", {"version": "0.1.0"})
    error = _failed(job)
    assert error["code"] == "forbidden" and "only admins remove versions others signed" in error["message"]
    assert "acme/arm" in _apps(world)


def test_another_users_app_is_still_never_this_accounts(world: World, store) -> None:
    _sign_in(world)
    world.github.add_repo("someone", "arm")
    store.catalog["apps"]["someone/arm"] = {
        "description": "", "robots": [], "repo": world.github.repo_url("someone", "arm"), "latest": "0.1.0",
        "versions": {"0.1.0": {"mrbot_url": world.github.release_asset_url("someone", "arm", "v0.1.0", "a.mrbot"),
                               "sha256": "a" * 64, "size": 1, "sig_url": None, "signed_by": "someone",
                               "monorobot": "", "published_at": ""}},
    }
    status, payload = _call(world.server, "POST", "/v0/publish/someone/arm/remove", {})
    assert status == 403 and payload["error"]["code"] == "forbidden"


def test_make_public_the_store_cant_take_fails_and_says_it_is_public_now(world: World, store) -> None:
    """The 0.5.0 app reads a done make-public as listed: a store that couldn't take it fails the job."""
    _sign_in(world)
    _done(_publish(world, _app(world), visibility="private")[0])
    store.listing = "post_503"
    error = _failed(_run(world, "/v0/publish/wizard/desk-lamp/make-public", {})[0])
    assert error["code"] == "store_unavailable" and "Make it public again" in error["message"]
    assert "is public on GitHub now" in error["detail"]
    assert world.github.repos[("wizard", "desk-lamp")]["private"] is False
    store.listing = "live"
    again = _done(_run(world, "/v0/publish/wizard/desk-lamp/make-public", {})[0])
    assert again["listed_now"] is True and "wizard/desk-lamp" in _apps(world)


def test_make_public_the_store_refuses_fails_forbidden_with_its_reason(world: World, store) -> None:
    _sign_in(world)
    _done(_publish(world, _app(world), visibility="private")[0])
    store.listing = "post_422"
    error = _failed(_run(world, "/v0/publish/wizard/desk-lamp/make-public", {})[0])
    assert error["code"] == "forbidden" and "signature does not verify" in error["message"]
    assert "wizard/desk-lamp" not in _apps(world)


@pytest.mark.parametrize(("answer", "code"), [("post_503", "store_unavailable"), ("post_403_owner", "forbidden")])
def test_a_remove_the_store_cant_take_or_refuses_fails_and_keeps_the_release(
    world: World, store, answer: str, code: str,
) -> None:
    _sign_in(world)
    _listed(world, private=False)
    store.removal = answer
    error = _failed(_run(world, "/v0/publish/wizard/desk-lamp/remove", {"version": None, "delete_release": True})[0])
    assert error["code"] == code
    assert "wizard/desk-lamp" in _apps(world)
    assert world.github.get_release_by_tag("wizard", "desk-lamp", "v0.1.0") is not None


def test_a_remove_of_a_listing_gone_already_is_done(world: World, store) -> None:
    _sign_in(world)
    _listed(world, private=False)
    store.removal = "delete_404"
    result = _done(_run(world, "/v0/publish/wizard/desk-lamp/remove", {"version": None, "delete_release": False})[0])
    assert result["removed_now"] is False


def test_a_publish_the_store_couldnt_list_is_listed_by_publishing_it_again(world: World, store) -> None:
    """The app's retry after `listed: false`: the same version, released already, unlisted, is listed now."""
    _sign_in(world)
    folder = _app(world)
    store.listing = "post_503"
    first = _done(_publish(world, folder, visibility="public")[0])
    assert (first["listed"], first["listed_now"]) == (False, False)
    uploads = [c for c in world.github.calls if c.startswith("upload_asset")]

    store.listing = "live"
    job = _start(world, "/v0/publish/check", {"folder": str(folder), "visibility": "public"})
    check = _done(_wait_job(world.server, job["id"]))
    online = next(line for line in check["checks"] if line["id"] == "online")
    assert (online["state"], check["ready"]) == ("ok", True), online
    again = _done(_publish(world, folder, visibility="public")[0])
    assert (again["listed"], again["listed_now"], again["version"]) == (True, True, "0.1.0")
    assert [c for c in world.github.calls if c.startswith("upload_asset")] == uploads   # nothing uploaded again
    assert "wizard/desk-lamp" in _apps(world)

    # Listed now: the same version again is already published, as before.
    error = _failed(_publish(world, folder, visibility="public")[0])
    assert error["code"] == "already_published"


def _later(folder: Path, name: str, seconds: int = 60) -> None:
    """Move a file's time forward, as an editor save with no edits or a checkout does."""
    path = folder / name
    stamp = path.stat().st_mtime + seconds
    os.utime(path, (stamp, stamp))


def test_a_touched_file_doesnt_stop_publishing_again_from_listing_it(
    world: World, store, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The build time comes from the files' times: touched since, the retry still matches the release."""
    monkeypatch.delenv("SOURCE_DATE_EPOCH", raising=False)
    _sign_in(world)
    folder = _app(world)
    store.listing = "post_503"
    first = _done(_publish(world, folder, visibility="public")[0])
    assert (first["listed"], first["listed_now"]) == (False, False)
    uploads = [c for c in world.github.calls if c.startswith("upload_asset")]

    _later(folder, "main.py")
    store.listing = "live"
    job = _start(world, "/v0/publish/check", {"folder": str(folder), "visibility": "public"})
    check = _done(_wait_job(world.server, job["id"]))
    online = next(line for line in check["checks"] if line["id"] == "online")
    assert (online["state"], check["ready"]) == ("ok", True), online
    again = _done(_publish(world, folder, visibility="public")[0])
    assert (again["listed"], again["listed_now"], again["version"]) == (True, True, "0.1.0")
    assert [c for c in world.github.calls if c.startswith("upload_asset")] == uploads
    assert "wizard/desk-lamp" in _apps(world)


def test_a_changed_file_is_still_refused_when_publishing_again(
    world: World, store, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Built at the released time, other sources give other bytes: the retry doesn't list them."""
    monkeypatch.delenv("SOURCE_DATE_EPOCH", raising=False)
    _sign_in(world)
    folder = _app(world)
    store.listing = "post_503"
    _done(_publish(world, folder, visibility="public")[0])

    (folder / "main.py").write_text("# changed\n", encoding="utf-8")
    store.listing = "live"
    job = _start(world, "/v0/publish/check", {"folder": str(folder), "visibility": "public"})
    online = next(line for line in _done(_wait_job(world.server, job["id"]))["checks"] if line["id"] == "online")
    assert online.get("code") == "already_published", online
    error = _failed(_publish(world, folder, visibility="public")[0])
    assert error["code"] == "already_published"
    assert "wizard/desk-lamp" not in _apps(world)


def test_a_cli_dry_run_doesnt_build_again_to_compare(
    world: World, store, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the desktop check (it passes ``project``) and a refusal need the comparison: a CLI dry run skips it."""
    from monorobot.store import push as push_mod

    monkeypatch.delenv("SOURCE_DATE_EPOCH", raising=False)
    _sign_in(world)
    folder = _app(world)
    store.listing = "post_503"
    _done(_publish(world, folder, visibility="public")[0])
    _later(folder, "main.py")
    store.listing = "live"

    compared: list[Path | None] = []
    real = push_mod._rebuilt_matches

    def spy(asset: dict, where: Path | None, **kwargs: Any) -> bool:
        compared.append(where)
        return real(asset, where, **kwargs)

    monkeypatch.setattr(push_mod, "_rebuilt_matches", spy)
    common: dict[str, Any] = dict(gh=world.github, owner="wizard", sign=None, key_path=world.key, dry_run=True,
                                  visibility="public", sleep=lambda _s: None, check_org=False)
    plain = push_mod.push(folder, **common)
    assert compared == [] and plain.relist is False
    checked = push_mod.push(folder, project=folder, **common)
    assert compared == [folder] and checked.relist is True

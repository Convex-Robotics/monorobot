"""The publishing key, the publish check, publish, make public, remove, remix, apps the store doesn't list,
store images and sign-out, against a real serve.

Every publish goes to fakegh, never to GitHub, and every listing to fakegh's fake store. Every serve runs in its
own sandbox home, so the publishing key is made in the sandbox's ``~/.ssh``; the real ``~/.ssh`` is only listed,
never opened or changed.

The tests share one maker (the ``maker`` fixture). A test that needs an app an earlier one published publishes
it itself when it runs alone (``Maker.ensure``).
"""

from __future__ import annotations

import json
import shutil
import stat
import tomllib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from monorobot.store.keys import DEDICATED_KEY_NAME
from monorobot.store.push import APP_TOPIC
from tests.e2e.harness import FINISHED, Engine, FakeGHProcess, Harness, Response, now_ms
from tests.e2e.store_fixture import ORG, make_png
from tests.sandbox import real_ssh_listing
from tests.unit.store_helpers import make_ed25519_key

SHOWN_KEY = f"~/.ssh/{DEDICATED_KEY_NAME}"     # where the publishing key is, as the account shows it
CHECK_STEPS = ["build", "manifest", "key", "robots", "online"]
LISTED_STEPS = ["pack", "release", "upload", "list"]
SHARED_STEPS = ["pack", "release", "upload", "share"]
# publish-me's checks, in order: no second robot, no remix, no store images.
PLAIN_CHECKS = ["files", "name_version", "robots", "declared", "dependencies", "built", "signed", "description",
                "online"]
ACCOUNT_APP_KEYS = ["id", "owner", "repo", "private", "description", "latest_version", "robots", "listed",
                    "shared_by", "installed", "pushed_at"]
DESCRIPTION = "Holds still for a moment, then ends by itself."
TELEOP_REMIX = "convex-robotics/teleop@0.1.0"
JOB_TIMEOUT_S = 120.0       # a check or publish: a build, a signature, then fakegh


def _refused(answer: Response, status: int, code: str) -> dict[str, Any]:
    assert (answer.status, answer.error.get("code")) == (status, code), answer
    return answer.error


def _account(eng: Engine, *, verify: bool = False) -> dict[str, Any]:
    answer = eng.get("/v0/account" + ("?verify=1" if verify else ""))
    assert answer.status == 200, answer
    return dict(answer.body)


def _account_apps(eng: Engine, *, shared: bool = False) -> dict[str, dict[str, Any]]:
    answer = eng.get("/v0/account/shared" if shared else "/v0/account/apps")
    assert answer.status == 200, answer
    apps = answer.body["apps"]
    assert all(list(app) == ACCOUNT_APP_KEYS for app in apps), apps
    return {app["id"]: app for app in apps}


def _key_job(eng: Engine) -> dict[str, Any]:
    job = eng.start_job("POST", "/v0/account/publishing-key", {})
    assert (job["kind"], job["target"], job["steps"]) == ("publishing_key", "", ["key"]), job
    return eng.wait_job(job["id"], states=FINISHED)


def _public_half(private_key: Path) -> str:
    """``<type> <base64>`` of a key's ``.pub`` file."""
    return " ".join(private_key.with_name(private_key.name + ".pub").read_text(encoding="utf-8").split()[:2])


def _signing_keys(fakegh: FakeGHProcess, login: str) -> set[str]:
    """The signing keys GitHub lists for ``login``, each as ``<type> <base64>``."""
    status, keys = fakegh.api(f"/users/{login}/ssh_signing_keys")
    assert status == 200, keys
    return {" ".join(str(entry["key"]).split()[:2]) for entry in keys}


def _key_files(eng: Engine) -> dict[str, bytes]:
    folder = eng.home_dir / ".ssh"
    return {path.name: path.read_bytes() for path in sorted(folder.iterdir()) if path.is_file()}


def _check(eng: Engine, folder: Path, **body: Any) -> dict[str, Any]:
    """``POST /v0/publish/check`` on ``folder``: the ``PublishCheck`` its job ends with (a check that fails, too)."""
    job = eng.start_job("POST", "/v0/publish/check", {"folder": str(folder), **body})
    assert (job["kind"], job["target"], job["steps"]) == ("publish_check", str(folder), CHECK_STEPS), job
    done = eng.wait_job(job["id"], states=FINISHED, timeout=JOB_TIMEOUT_S)
    assert done["state"] == "done", done
    return dict(done["result"])


def _lines(check: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {line["id"]: line for line in check["checks"]}


def _publish(eng: Engine, folder: Path, *, list_private: bool | None = False, owner: str | None = None,
             visibility: str = "private") -> dict[str, Any]:
    """``POST /v0/publish``, to its end: the job with its log. ``list_private`` None leaves the field out."""
    body: dict[str, Any] = {"folder": str(folder), "visibility": visibility, "owner": owner}
    if list_private is not None:
        body["list_private"] = list_private
    job = eng.start_job("POST", "/v0/publish", body)
    assert (job["kind"], job["target"]) == ("publish", str(folder)), job
    return eng.wait_job(job["id"], states=FINISHED, timeout=JOB_TIMEOUT_S)


def _publish_watched(eng: Engine, folder: Path, **kwargs: Any) -> tuple[dict[str, Any], list[str]]:
    stream = eng.events(["jobs"])
    try:
        done = _publish(eng, folder, **kwargs)
        stream.wait("jobs", lambda m: m["data"].get("id") == done["id"] and m["data"]["state"] in FINISHED)
        seen: list[str] = []
        for message in list(stream.messages):
            data = message.get("data") or {}
            if message.get("topic") == "jobs" and data.get("id") == done["id"] and data["step"]:
                if not seen or seen[-1] != data["step"]:
                    seen.append(data["step"])
    finally:
        stream.close()
    return done, seen


def _listed(fakegh: FakeGHProcess) -> dict[str, Any]:
    """What fakegh's fake store lists now, by app."""
    return dict(fakegh.store_catalog()["apps"])


def _listing_calls(fakegh: FakeGHProcess, since: int) -> list[dict[str, Any]]:
    return [c for c in fakegh.calls(since) if c["area"] == "store" and c["path"].startswith("/v1/listings")]


def _store_app(eng: Engine, key: str) -> dict[str, Any] | None:
    """``key`` in the catalog read again from the store (``GET /v0/catalog?refresh=1``), or None.

    ``source`` is ``cache`` when the store answered that the catalog had not changed (304).
    """
    answer = eng.get("/v0/catalog?refresh=1")
    assert answer.status == 200 and answer.body["source"] in ("network", "cache"), answer
    return next((app for app in answer.body["apps"] if app["id"] == key), None)


def _release_assets(fakegh: FakeGHProcess, token: str, key: str, version: str = "0.1.0") -> list[str]:
    status, release = fakegh.api(f"/repos/{key}/releases/tags/v{version}", token=token)
    assert status == 200, release
    return sorted(str(asset["name"]) for asset in release["assets"])


def _set_version(folder: Path, version: str) -> None:
    path = folder / "pyproject.toml"
    text = path.read_text(encoding="utf-8")
    old = f'version = "{tomllib.loads(text)["project"]["version"]}"'
    assert text.count(old) == 1, text
    path.write_text(text.replace(old, f'version = "{version}"'), encoding="utf-8")


def _store_images(folder: Path, *, icon: tuple[int, int], shots: int = 2) -> dict[str, bytes]:
    """Write the store images ``publish-media`` lists: an icon of ``icon`` pixels and ``shots`` small screenshots."""
    images = {"store/icon.png": make_png(*icon, seed=f"{folder.name}:icon")}
    images.update({f"store/screenshot-{n}.png": make_png(320, 200, seed=f"{folder.name}:{n}")
                   for n in range(1, shots + 1)})
    for name, data in images.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(data)
    return images


class Maker:
    """The module's maker: one serve signed in as ``e2e-maker``, its publishing key set up, made on first use."""

    def __init__(self, e2e: Harness) -> None:
        self.e2e = e2e
        self.fakegh = e2e.fakegh
        self.token = e2e.token_for("e2e-maker")
        self._eng: Engine | None = None

    @property
    def eng(self) -> Engine:
        if self._eng is None:
            eng = self.e2e.engine(signed_in="e2e-maker")
            done = _key_job(eng)
            if done["state"] != "done":
                eng.stop()
                raise AssertionError(f"the maker's publishing key: {json.dumps(done)[:2000]}")
            self._eng = eng
        return self._eng

    def folder(self, name: str, *, source: str = "publish-me") -> Path:
        """``~/robots/<name>`` in the maker's home: a copy of the fixture app ``source``, made once."""
        path = self.eng.home_dir / "robots" / name
        if not path.exists():
            self.eng.copy_app(source, as_name=None if name == source else name)
        return path

    def ensure(self, name: str, *, visibility: str) -> Path:
        """``name``, a copy of publish-me, published by an earlier test or now: ``public`` and listed, or
        ``private`` and not listed."""
        folder = self.folder(name)
        status, _release = self.fakegh.api(f"/repos/{ORG}/{name}/releases/tags/v0.1.0", token=self.token)
        if status != 200:
            done = _publish(self.eng, folder, visibility=visibility)
            assert done["state"] == "done", done
        assert self.eng.get("/v0/catalog?refresh=1").status == 200     # and this serve has read the catalog since
        return folder

    def close(self) -> None:
        if self._eng is not None:
            self._eng.stop()


@pytest.fixture(scope="module")
def maker(e2e: Harness) -> Iterator[Maker]:
    world = Maker(e2e)
    try:
        yield world
    finally:
        world.close()


@pytest.fixture(scope="module", autouse=True)
def ssh_before() -> dict[str, tuple[int, int]]:
    """The real ``~/.ssh`` (names, sizes, modification times) when the module starts."""
    return real_ssh_listing()


@pytest.mark.requires("publish", "account")
def test_the_publishing_key_is_made_in_the_sandbox_and_put_on_the_account(
    engine, e2e: Harness, fakegh: FakeGHProcess, ssh_before: dict[str, tuple[int, int]],
) -> None:
    eng = engine(signed_in="e2e-maker")
    key = eng.home_dir / ".ssh" / DEDICATED_KEY_NAME
    # Signed in from the app, no key is set up yet: where the first publish will make it.
    assert _account(eng)["publishing_key"] == {"state": "missing", "path": SHOWN_KEY, "managed": False}

    since = now_ms()
    done = _key_job(eng)
    assert (done["state"], done["result"]) == ("done", {"state": "ready", "path": SHOWN_KEY}), done
    added = [c for c in fakegh.calls(since) if (c["method"], c["path"]) == ("POST", "/user/ssh_signing_keys")]
    assert [(c["area"], c["auth"], c["status"]) for c in added] == [("api", "e2e-maker", 201)], added
    assert _account(eng, verify=True)["publishing_key"] == {"state": "ready", "path": SHOWN_KEY, "managed": True}

    # Made in the serve's own HOME/.ssh, private, on the account.
    assert key.is_file() and stat.S_IMODE(key.stat().st_mode) == 0o600
    assert _public_half(key) in _signing_keys(fakegh, "e2e-maker")
    assert not (eng.home / "keys").exists()

    # A sign-in that may not add signing keys: the key is still made and recorded, and the job says why.
    noscope = engine(signed_in="e2e-maker", token=e2e.store.tokens["e2e-maker-noscope"])
    failed = _key_job(noscope)
    assert (failed["state"], failed["error"]["code"]) == ("failed", "scope_missing"), failed
    assert _account(noscope)["publishing_key"] == {"state": "needs_upload", "path": SHOWN_KEY, "managed": True}
    assert _public_half(noscope.home_dir / ".ssh" / DEDICATED_KEY_NAME) not in _signing_keys(fakegh, "e2e-maker")

    assert real_ssh_listing() == ssh_before        # the real ~/.ssh: listed, never changed


@pytest.mark.requires("publish", "account", "catalog")
def test_an_app_is_checked_then_published_and_listed_once(
    maker: Maker, e2e: Harness, fakegh: FakeGHProcess,
) -> None:
    eng = maker.eng
    folder = maker.folder("publish-me")

    # The check, as the wizard asks it (list_private left out: false), packed in a temporary folder;
    # no description yet, a warning that never blocks.
    check = _check(eng, folder, visibility="private", online=True)
    assert [line["id"] for line in check["checks"]] == PLAIN_CHECKS, check["checks"]
    lines = _lines(check)
    assert (lines["description"]["state"], lines["description"]["code"]) == ("warn", "no_description"), lines
    assert {k: v["state"] for k, v in lines.items() if k != "description"} == dict.fromkeys(
        set(PLAIN_CHECKS) - {"description"}, "ok"), lines
    assert check["ready"] is True and check["list_private"] is False, check
    assert (check["name"], check["version"], check["owner"]) == ("publish-me", "0.1.0", ORG), check
    assert check["signing"] == {"state": "ready", "login": "e2e-maker"}, check
    assert check["package"]["file"] == "publish-me-0.1.0.mrbot" and check["package"]["files"] >= 3, check
    assert (check["existing"]["published"], check["existing"]["listed"]) == (False, False), check
    assert not (folder / "dist").exists()

    # The description, written into the folder's pyproject.toml, clears the warning.
    answer = eng.post("/v0/publish/description", {"folder": str(folder), "description": DESCRIPTION})
    assert answer.status == 200 and answer.body == {"saved": True, "path": str(folder / "pyproject.toml")}, answer
    assert tomllib.loads((folder / "pyproject.toml").read_text())["tool"]["monorobot"]["description"] == DESCRIPTION
    check = _check(eng, folder, visibility="private")
    assert _lines(check)["description"]["state"] == "ok" and check["description"] == DESCRIPTION, check

    # A folder outside the serve's home, or in the engine's own folder, is refused before any job.
    for place in (e2e.root / "outside" / "publish-me", eng.home / "apps" / "publish-me"):
        _refused(eng.post("/v0/publish/check", {"folder": str(place)}), 400, "bad_folder")
        _refused(eng.post("/v0/publish/description", {"folder": str(place), "description": "x"}), 400, "bad_folder")

    # Offline: the store's checks are skipped, so the app is not ready to publish.
    fakegh.control("offline", {"on": True})
    try:
        offline = _check(eng, folder, visibility="private")
    finally:
        fakegh.control("offline", {"on": False})
    online = _lines(offline)["online"]
    assert (online["state"], online["code"], offline["ready"]) == ("skipped", "offline", False), offline

    # Public and listed, in the store at once: no pull request (catalog_pr_url stays null for the 0.5.0 app).
    check = _check(eng, folder, visibility="public")
    assert (check["list_private"], check["ready"]) == (False, True), check
    since = now_ms()
    done, steps = _publish_watched(eng, folder, owner=ORG, visibility="public")
    assert done["state"] == "done", done
    assert done["steps"] == LISTED_STEPS and steps == LISTED_STEPS, (done["steps"], steps)
    result = done["result"]
    assert {k: result[k] for k in ("ref", "version", "private", "listed", "listed_now", "held", "catalog_pr_url")} == {
        "ref": f"{ORG}/publish-me", "version": "0.1.0", "private": False, "listed": True, "listed_now": True,
        "held": False, "catalog_pr_url": None}, result
    assert result["release_url"].startswith(fakegh.base("web")), result
    listing = [c for c in _listing_calls(fakegh, since) if c["method"] == "POST"]
    assert [(c["status"], c["auth"]) for c in listing] == [(201, "session:e2e-maker")], listing   # never the token

    # GitHub holds the public repo with the app topic, and the release with the package and its signature.
    status, repo = fakegh.api(f"/repos/{ORG}/publish-me", token=maker.token)
    assert status == 200 and repo["private"] is False and APP_TOPIC in repo["topics"], repo
    assert _release_assets(fakegh, maker.token, f"{ORG}/publish-me") == [
        "publish-me-0.1.0.mrbot", "publish-me-0.1.0.mrbot.sig"]
    app = _store_app(eng, f"{ORG}/publish-me")
    assert app is not None and app["description"] == DESCRIPTION, app
    latest = app["latest"]
    assert (latest["version"], latest["private"], latest["signed"], latest["signed_by"]) == (
        "0.1.0", False, True, "e2e-maker"), latest
    assert "private" not in _listed(fakegh)[f"{ORG}/publish-me"]["versions"]["0.1.0"]

    # The same version again: the check says it is published, and a publish uploads and lists nothing.
    again = _check(eng, folder, visibility="public")
    online = _lines(again)["online"]
    assert (online["state"], online["code"], again["ready"]) == ("fail", "already_published", False), again
    assert again["existing"] == {"published": True, "private": False, "listed": True, "latest_version": "0.1.0"}
    since = now_ms()
    failed = _publish(eng, folder, owner=ORG, visibility="public")
    assert (failed["state"], failed["error"]["code"]) == ("failed", "already_published"), failed
    sent = fakegh.calls(since)
    assert not [c for c in sent if c["area"] == "uploads" or (c["method"] == "POST" and "/releases" in c["path"])]
    assert _listing_calls(fakegh, since) == []


@pytest.mark.requires("publish", "account", "catalog")
def test_a_listing_the_store_cant_take_ends_done_and_not_listed(maker: Maker, fakegh: FakeGHProcess) -> None:
    eng = maker.eng
    folder = maker.folder("publish-me-4")
    fakegh.store_listing("unavailable")
    try:
        done = _publish(eng, folder, visibility="public")
    finally:
        fakegh.store_listing("live")
    assert done["state"] == "done", done
    result = done["result"]
    assert (result["listed"], result["listed_now"], result["catalog_pr_url"]) == (False, False, None), result
    assert [line for line in done["log"] if "Run `monorobot push` again" in line], done["log"]
    assert _release_assets(fakegh, maker.token, f"{ORG}/publish-me-4") == [
        "publish-me-4-0.1.0.mrbot", "publish-me-4-0.1.0.mrbot.sig"]
    assert f"{ORG}/publish-me-4" not in _listed(fakegh)


@pytest.mark.requires("publish", "account", "catalog")
def test_the_wizards_private_is_not_listed_and_my_apps_show_both(maker: Maker, fakegh: FakeGHProcess) -> None:
    eng = maker.eng
    maker.ensure("publish-me", visibility="public")
    folder = maker.folder("publish-me-2")
    check = _check(eng, folder, visibility="private")
    assert (check["list_private"], check["ready"]) == (False, True), check

    since = now_ms()
    # Exactly the wizard's body: owner null (the folder's publisher), list_private false.
    done, steps = _publish_watched(eng, folder, list_private=False)
    assert done["state"] == "done", done
    assert done["steps"] == SHARED_STEPS and steps == SHARED_STEPS, (done["steps"], steps)
    result = done["result"]
    assert {k: result[k] for k in ("ref", "version", "catalog_pr_url", "private", "listed")} == {
        "ref": f"{ORG}/publish-me-2", "version": "0.1.0", "catalog_pr_url": None, "private": True, "listed": False}
    assert _release_assets(fakegh, maker.token, f"{ORG}/publish-me-2") == [
        "publish-me-2-0.1.0.mrbot", "publish-me-2-0.1.0.mrbot.sig"]
    assert _listing_calls(fakegh, since) == []           # nothing to list
    assert _store_app(eng, f"{ORG}/publish-me-2") is None

    # My apps: both, the listed one and the one only its people can install.
    apps = _account_apps(eng)
    listed, unlisted = apps[f"{ORG}/publish-me"], apps[f"{ORG}/publish-me-2"]
    assert {k: listed[k] for k in ("owner", "private", "listed", "latest_version", "robots", "shared_by")} == {
        "owner": ORG, "private": False, "listed": True, "latest_version": "0.1.0", "robots": ["hf_so101_follower"],
        "shared_by": None}, listed
    assert {k: unlisted[k] for k in ("owner", "private", "listed", "latest_version", "shared_by", "installed")} == {
        "owner": ORG, "private": True, "listed": False, "latest_version": "0.1.0", "shared_by": None,
        "installed": None}, unlisted


@pytest.mark.requires("publish", "account")
def test_a_private_listing_is_refused_before_any_job(maker: Maker, fakegh: FakeGHProcess) -> None:
    """``list_private`` is still accepted for the 0.5.0 app, which always sends false; true is refused."""
    eng = maker.eng
    folder = maker.folder("publish-me-3")
    since = now_ms()
    jobs_before = [job["id"] for job in eng.get("/v0/jobs").body["jobs"]]
    for route, body in (("/v0/publish/check", {"folder": str(folder), "visibility": "private"}),
                        ("/v0/publish", {"folder": str(folder), "visibility": "private", "owner": None})):
        _refused(eng.post(route, {**body, "list_private": True}), 409, "store_is_public")
    assert [job["id"] for job in eng.get("/v0/jobs").body["jobs"]] == jobs_before
    assert [c for c in fakegh.calls(since) if c["method"] not in ("GET", "HEAD")] == []
    assert fakegh.api(f"/repos/{ORG}/publish-me-3", token=maker.token)[0] == 404


@pytest.mark.requires("publish", "catalog")
def test_make_public_opens_the_repo_and_lists_its_latest_version(maker: Maker, engine, fakegh: FakeGHProcess) -> None:
    eng = maker.eng
    key = f"{ORG}/publish-me-3"
    maker.ensure("publish-me-3", visibility="private")
    assert key not in _listed(fakegh)
    job = eng.start_job("POST", f"/v0/publish/{key}/make-public", {})
    assert (job["kind"], job["target"], job["steps"]) == ("make_public", key, ["repo", "catalog"]), job
    done = eng.wait_job(job["id"], states=FINISHED, timeout=JOB_TIMEOUT_S)
    assert done["state"] == "done", done
    assert done["result"] == {"ref": key, "catalog_pr_url": None, "listed": True, "listed_now": True,
                              "held": False}, done
    status, repo = fakegh.api(f"/repos/{key}", token=maker.token)
    assert status == 200 and repo["private"] is False, repo

    listing = _listed(fakegh)[key]
    assert list(listing["versions"]) == ["0.1.0"] and "private" not in listing["versions"]["0.1.0"], listing
    # The store's catalog is public: signed out, it lists the app too.
    signed_out = engine(signed_in=None).get("/v0/catalog")
    assert signed_out.status == 200 and key in {app["id"] for app in signed_out.body["apps"]}, signed_out

    app = _store_app(eng, key)
    assert app is not None and app["latest"]["private"] is False, app


@pytest.mark.requires("publish", "install", "catalog")
def test_remove_takes_the_listing_out_and_keeps_the_release_and_the_installed_copy(
    maker: Maker, fakegh: FakeGHProcess,
) -> None:
    eng = maker.eng
    key = f"{ORG}/publish-me"
    maker.ensure("publish-me", visibility="public")
    installed = eng.install(key)
    assert installed["state"] == "done", installed

    job = eng.start_job("POST", f"/v0/publish/{key}/remove", {"version": None, "delete_release": False})
    assert (job["kind"], job["target"], job["steps"]) == ("store_remove", key, ["catalog", "release"]), job
    done = eng.wait_job(job["id"], states=FINISHED, timeout=JOB_TIMEOUT_S)
    assert done["state"] == "done", done
    result = done["result"]
    assert result == {"ref": key, "catalog_pr_url": None, "release_deleted": False, "removed_now": True}, result
    assert key not in _listed(fakegh)
    assert _store_app(eng, key) is None

    # The release stays (a pinned install still works), and so does the copy installed on this Mac.
    assert _release_assets(fakegh, maker.token, key) == ["publish-me-0.1.0.mrbot", "publish-me-0.1.0.mrbot.sig"]
    app = eng.apps()["publish-me"]
    assert (app["key"], app["version"]) == (key, "0.1.0"), app
    mine = _account_apps(eng)[key]
    assert (mine["listed"], mine["installed"]) == (False, {"name": "publish-me", "version": "0.1.0"}), mine


@pytest.mark.requires("publish")
def test_only_the_owner_may_make_an_app_public_or_take_it_out(maker: Maker, engine, fakegh: FakeGHProcess) -> None:
    collab = engine(signed_in="e2e-collab")         # reads convex-robotics/teleop, may not change it
    signed_out = engine(signed_in=None)
    jobs_before = [job["id"] for job in maker.eng.get("/v0/jobs").body["jobs"]]
    _refused(collab.post(f"/v0/publish/{ORG}/teleop/make-public", {}), 403, "forbidden")
    for route in ("make-public", "remove"):
        _refused(signed_out.post(f"/v0/publish/{ORG}/teleop/{route}", {}), 401, "auth_required")
        _refused(maker.eng.post(f"/v0/publish/{ORG}/no-such-app/{route}", {}), 404, "not_found")
    _refused(maker.eng.post(f"/v0/publish/{ORG}/teleop/remove", {"version": "9.9.9"}), 404, "not_found")
    # Each was refused before a job started.
    assert collab.get("/v0/jobs").body["jobs"] == [] and signed_out.get("/v0/jobs").body["jobs"] == []
    assert [job["id"] for job in maker.eng.get("/v0/jobs").body["jobs"]] == jobs_before

    # An organization's listing goes to the store, which knows its members and refuses this account.
    job = collab.start_job("POST", f"/v0/publish/{ORG}/teleop/remove", {})
    done = collab.wait_job(job["id"], states=FINISHED, timeout=JOB_TIMEOUT_S)
    assert (done["state"], done["error"]["code"]) == ("failed", "forbidden"), done
    assert [line for line in done["log"] if "the store refused it" in line], done["log"]
    assert f"{ORG}/teleop" in _listed(fakegh)


@pytest.mark.requires("remix", "publish", "install", "catalog")
def test_a_remix_credits_its_original_and_its_listing_says_so(maker: Maker, fakegh: FakeGHProcess) -> None:
    eng = maker.eng
    installed = eng.install(f"{ORG}/teleop")
    assert installed["state"] == "done", installed
    robots = eng.home_dir / "robots"
    copy = robots / "teleop-mine"
    answer = eng.post("/v0/apps/teleop/remix", {"new_name": "teleop-mine", "folder": str(robots)})
    assert answer.status == 200, answer
    assert answer.body == {"path": str(copy), "remix_of": TELEOP_REMIX, "license_note": None}, answer

    # The app as installed, without what the engine adds; a new name, a first version and the credit.
    names = {path.relative_to(copy).as_posix() for path in copy.rglob("*")}
    assert {"main.py", "robot.yaml", "pyproject.toml"} <= names, names
    assert not names & {"manifest.json", ".monorobot-install.json", "dist"}, names
    assert not [name for name in names if "__pycache__" in name], names
    doc = tomllib.loads((copy / "pyproject.toml").read_text(encoding="utf-8"))
    assert (doc["project"]["name"], doc["project"]["version"]) == ("teleop-mine", "0.1.0"), doc
    tool = doc["tool"]["monorobot"]
    assert tool["remix_of"] == TELEOP_REMIX and not {"author", "publisher"} & set(tool), tool

    _refused(eng.post("/v0/apps/teleop/remix", {"new_name": "teleop-mine", "folder": str(robots)}),
             409, "folder_exists")
    _refused(eng.post("/v0/apps/teleop/remix", {"new_name": "Bad Name", "folder": str(robots)}), 400, "bad_name")

    # Published and listed under the organization: its listing carries the credit.
    check = _check(eng, copy, visibility="public")
    assert (_lines(check)["remix"]["state"], check["remix_of"], check["ready"]) == ("ok", TELEOP_REMIX, True), check
    done = _publish(eng, copy, owner=ORG, visibility="public")
    assert done["state"] == "done" and done["result"]["listed_now"] is True, done
    app = _store_app(eng, f"{ORG}/teleop-mine")
    assert app is not None and app["latest"]["remix_of"] == TELEOP_REMIX, app
    listing = _listed(fakegh)[f"{ORG}/teleop-mine"]["versions"]["0.1.0"]
    assert listing["remix_of"] == TELEOP_REMIX, listing


@pytest.mark.requires("account", "install", "publish")
def test_apps_the_store_doesnt_list_install_from_their_repo_and_update_from_its_releases(
    maker: Maker, fakegh: FakeGHProcess,
) -> None:
    eng = maker.eng
    mine = maker.ensure("publish-me-2", visibility="private")      # the maker's own unlisted app

    shared = _account_apps(eng, shared=True)
    assert set(shared) == {"other-maker/secret-arm"}, shared
    secret = shared["other-maker/secret-arm"]
    assert {k: secret[k] for k in ("owner", "private", "listed", "shared_by", "latest_version", "installed")} == {
        "owner": "other-maker", "private": True, "listed": False, "shared_by": "other-maker",
        "latest_version": "0.1.0", "installed": None}, secret

    # Each installs by its ref, from the repo's newest release.
    names = {"other-maker/secret-arm": "secret-arm", f"{ORG}/publish-me-2": "publish-me-2"}
    for key, name in names.items():
        since = now_ms()
        sheet = eng.preview(key)
        assert (sheet["app"], sheet["listed"], sheet["version"]) == (key, False, "0.1.0"), sheet
        assert sheet["source"] in ("manifest", "none"), sheet
        if sheet["source"] == "manifest":       # one ranged read of the package's first bytes
            cdn = [c for c in fakegh.calls(since) if c["area"] == "cdn"]
            assert [c["range"] for c in cdn] == ["bytes=0-65535"], cdn
        job = eng.install(key)
        if job["state"] == "needs_confirmation":       # nothing was declared before the download
            assert sheet["source"] == "none" and job["confirmation"]["reasons"] == ["not_declared"], job
            eng.confirm(job["id"])
            job = eng.wait_job(job["id"], states=FINISHED)
        assert job["state"] == "done", job
        assert (job["result"]["name"], job["result"]["key"], job["result"]["version"]) == (name, key, "0.1.0"), job
        app = eng.apps()[name]
        assert (app["key"], app["origin"]["source"]) == (key, "store"), app
    assert _account_apps(eng, shared=True)["other-maker/secret-arm"]["installed"] == {
        "name": "secret-arm", "version": "0.1.0"}

    # Newer releases: fakegh releases other-maker's 0.2.0, and the maker publishes 0.2.0 of its own, unlisted.
    fakegh.control("publish", {"key": "other-maker/secret-arm", "version": "0.2.0"})
    _set_version(mine, "0.2.0")
    done = _publish(eng, mine)
    assert done["state"] == "done", done
    assert (done["steps"], done["result"]["version"], done["result"]["listed"]) == (SHARED_STEPS, "0.2.0", False)

    answer = eng.get("/v0/apps/updates?refresh=1")
    assert answer.status == 200, answer
    updates = {update["name"]: update for update in answer.body["updates"]}
    for key, name in names.items():
        update = updates.get(name)
        assert update is not None, (name, updates)
        assert (update["key"], update["installed"], update["latest"]["version"]) == (key, "0.1.0", "0.2.0"), update

    sheet = eng.preview(f"{ORG}/publish-me-2", version="0.2.0")
    job = eng.start_job("POST", "/v0/apps/publish-me-2/update", {"accepted": sheet["digest"]})
    done = eng.wait_job(job["id"])
    assert done["state"] == "done" and done["result"]["version"] == "0.2.0", done
    assert eng.apps()["publish-me-2"]["version"] == "0.2.0"


@pytest.mark.requires("publish", "catalog")
def test_store_images_go_up_with_the_package_and_are_kept_once_read(maker: Maker, fakegh: FakeGHProcess) -> None:
    eng = maker.eng
    key = f"{ORG}/publish-media"
    folder = maker.folder("publish-media", source="publish-media")
    images = _store_images(folder, icon=(64, 64))
    check = _check(eng, folder, visibility="public")
    assert _lines(check)["store"]["state"] == "ok" and check["ready"] is True, check
    assert check["store"] == {"icon": "store/icon.png",
                              "screenshots": ["store/screenshot-1.png", "store/screenshot-2.png"]}, check
    done = _publish(eng, folder, visibility="public")
    assert done["state"] == "done" and done["result"]["listed_now"] is True, done
    assert _release_assets(fakegh, maker.token, key) == [
        "icon.png", "publish-media-0.1.0.mrbot", "publish-media-0.1.0.mrbot.sig", "screenshot-1.png",
        "screenshot-2.png"]
    app = _store_app(eng, key)
    assert app is not None, key
    assert app["latest"]["media"] == {"icon": "icon.png", "screenshots": ["screenshot-1.png", "screenshot-2.png"]}

    # Read once from GitHub, then kept: the same request again asks GitHub nothing.
    path = f"/v0/catalog/{key}/media/icon.png?version=0.1.0"
    first = eng.request("GET", path)
    assert first.status == 200 and first.headers["content-type"] == "image/png", first.status
    assert isinstance(first.body, bytes) and first.body == images["store/icon.png"]
    assert first.body.startswith(b"\x89PNG\r\n\x1a\n")
    last = max((c["seq"] for c in fakegh.calls()), default=0)
    again = eng.request("GET", path)
    assert again.status == 200 and again.body == first.body
    assert [c for c in fakegh.calls() if c["seq"] > last] == []
    shot = eng.request("GET", f"/v0/catalog/{key}/media/screenshot-2.png")      # the latest version
    assert shot.status == 200 and shot.body == images["store/screenshot-2.png"]
    _refused(eng.get(f"/v0/catalog/{key}/media/screenshot-9.png?version=0.1.0"), 404, "not_found")

    # An icon over 2 MB is left out with a line naming it, and the publish goes on without it: a warning
    # never blocks.
    big = maker.folder("publish-media-2", source="publish-media")
    _store_images(big, icon=(1024, 1024))
    assert (big / "store" / "icon.png").stat().st_size > 2 * 1024 * 1024
    check = _check(eng, big, visibility="public")
    store = _lines(check)["store"]
    assert (store["state"], store["code"]) == ("warn", "bad_store_image") and "store/icon.png" in store["message"]
    assert check["ready"] is True and check["store"]["icon"] is None, check
    done = _publish(eng, big, visibility="public")
    assert done["state"] == "done" and done["result"]["listed_now"] is True, done
    assert [line for line in done["log"] if "store/icon.png" in line and "warning" in line], done["log"]
    assert "icon.png" not in _release_assets(fakegh, maker.token, f"{ORG}/publish-media-2")
    app = _store_app(eng, f"{ORG}/publish-media-2")
    assert app is not None and app["latest"]["media"] == {
        "icon": None, "screenshots": ["screenshot-1.png", "screenshot-2.png"]}, app
    _refused(eng.get(f"/v0/catalog/{ORG}/publish-media-2/media/icon.png"), 404, "not_found")


@pytest.mark.requires("publish", "account")
def test_signing_out_keeps_the_key_and_removes_only_the_one_monorobot_made(
    engine, e2e: Harness, fakegh: FakeGHProcess,
) -> None:
    eng = engine(signed_in="e2e-maker")
    assert _key_job(eng)["state"] == "done"
    ssh = eng.home_dir / ".ssh"
    key = ssh / DEDICATED_KEY_NAME
    make_ed25519_key(ssh, "id_ed25519")                 # the maker's own key, never monorobot's to delete
    (ssh / "config").write_text("Host *\n", encoding="utf-8")
    kept = _key_files(eng)
    public = _public_half(key)

    # What the app sends: the key files stay, and so does the key on the account.
    since = now_ms()
    answer = eng.post("/v0/account/logout", {"keep_key": True})
    assert answer.status == 200 and answer.body == {"signed_in": False, "key_removed": False}, answer
    assert _key_files(eng) == kept
    assert public in _signing_keys(fakegh, "e2e-maker")
    assert not [c for c in fakegh.calls(since) if c["method"] == "DELETE"]

    # Signed in again (the browser sign-in), it finds the key it kept: ready at once, the same key, with
    # nothing made or uploaded (a sign-in sets up no key; this one was set up before the sign-out).
    since = now_ms()
    stream = eng.events(["account"])
    login = eng.post("/v0/account/login", {})
    assert login.status == 202, login
    signed_in = eng.wait_job(login.body["job"]["id"], states=FINISHED)
    assert signed_in["state"] == "done", signed_in
    stream.wait("account", lambda m: m["data"]["signed_in"] is True, timeout=10.0)
    stream.close()
    assert _account(eng)["publishing_key"] == {"state": "ready", "path": SHOWN_KEY, "managed": True}
    assert _account(eng, verify=True)["publishing_key"] == {"state": "ready", "path": SHOWN_KEY, "managed": True}
    assert not [c for c in fakegh.calls(since) if c["path"] == "/user/ssh_signing_keys"]
    assert _key_files(eng) == kept and _public_half(key) == public
    assert public in _signing_keys(fakegh, "e2e-maker")

    # "Also remove my signing key from this Mac": the key monorobot made goes, nothing else in ~/.ssh does.
    answer = eng.post("/v0/account/logout", {"keep_key": False})
    assert answer.status == 200 and answer.body == {"signed_in": False, "key_removed": True}, answer
    assert _key_files(eng) == {name: data for name, data in kept.items() if not name.startswith(DEDICATED_KEY_NAME)}
    assert public in _signing_keys(fakegh, "e2e-maker")   # releases it signed still verify

    # A key file under the managed name that no longer holds the key monorobot made is left in place.
    eng.restart(signed_in="e2e-maker")
    assert _key_job(eng)["state"] == "done"
    planted_from = e2e.root / "planted-keys" / f"engine-{eng.n}"
    planted_from.mkdir(parents=True)
    other, _line = make_ed25519_key(planted_from, DEDICATED_KEY_NAME)
    for suffix in ("", ".pub"):
        shutil.copyfile(other.with_name(other.name + suffix), key.with_name(key.name + suffix))
    planted = _key_files(eng)
    answer = eng.post("/v0/account/logout", {"keep_key": False})
    assert answer.status == 200 and answer.body == {"signed_in": False, "key_removed": False}, answer
    assert _key_files(eng) == planted


@pytest.mark.requires("publish")
def test_nothing_left_the_machine_and_the_token_went_only_to_the_api(
    fakegh: FakeGHProcess, ssh_before: dict[str, tuple[int, int]],
) -> None:
    assert fakegh.escapes() == []
    sent = [c for c in fakegh.calls() if c["auth"] and not c["auth"].startswith("session:")]
    assert {c["area"] for c in sent} <= {"api", "uploads"}, sorted({(c["area"], c["path"]) for c in sent
                                                                     if c["area"] not in ("api", "uploads")})
    # The store's calls carry its own short sessions, never the token (which goes in the sign-in's body only).
    store = [c for c in fakegh.calls() if c["area"] == "store"]
    assert all(c["auth"] is None or c["auth"].startswith("session:") for c in store), store
    assert real_ssh_listing() == ssh_before

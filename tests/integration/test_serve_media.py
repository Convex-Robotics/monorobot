"""The catalog's store images through serve, with apps pushed into ``FakeGitHub`` and listed in a fake store."""

from __future__ import annotations

import http.client
import json
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from monorobot.packaging.install import read_manifest
from monorobot.packaging.store_media import MAX_IMAGE_BYTES, PNG_MAGIC
from monorobot.serve.deps import ServeDeps
from monorobot.serve.media import media_dir, private_media_dir, private_media_root
from monorobot.serve.server import EngineServer
from monorobot.store import keys as store_keys
from monorobot.store.auth import Credentials, clear_credentials, save_credentials
from monorobot.store.push import catalog_version_entry, push
from monorobot.store.storeapi import listing_body
from tests.unit.store_api_fake import LIVE, FakeStore, empty_catalog
from tests.unit.store_helpers import FakeGitHub, local_server, make_ed25519_key, requires_sshsig  # noqa: F401
from tests.unit.test_packaging_store_media import png_bytes

pytestmark = [pytest.mark.integration, requires_sshsig]

APP_ORIGIN = "tauri://localhost"
TOKEN = "gho_" + "M" * 36
OTHER_TOKEN = "gho_" + "N" * 36
ICON, ONE, TWO = png_bytes(4, 4), png_bytes(8, 6), png_bytes(6, 8)


@dataclass
class World:
    server: EngineServer
    github: FakeGitHub
    home: Path
    www: Path
    key: Path
    store: FakeStore
    others: dict[str, FakeGitHub] = field(default_factory=dict)   # what GitHub shows another token


@pytest.fixture
def world(local_server, child_home: Path, monkeypatch, switch_env) -> World:  # noqa: F811
    monkeypatch.setenv("HOME", str(child_home))
    store = FakeStore(listing=LIVE, removal=LIVE, catalog=empty_catalog()).start()
    switch_env(MONOROBOT_TEST_SEAMS="1", MONOROBOT_STORE_URL=store.url)
    github = FakeGitHub(local_server, login="wizard")
    folder = store_keys.ssh_dir()
    folder.mkdir(parents=True, exist_ok=True)
    key, public = make_ed25519_key(folder, "monorobot_ed25519")
    github.keys["wizard"] = [public]
    others: dict[str, FakeGitHub] = {}
    server = EngineServer(
        origins=[APP_ORIGIN], deps=ServeDeps(github_factory=lambda token: others.get(token or "", github)),
        apps_poll_interval=0.05,
    )
    server.start()
    try:
        yield World(server, github, child_home, local_server.root, key, store, others)
    finally:
        server.stop()
        store.stop()


def _get(server: EngineServer, path: str) -> tuple[int, str, bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=10)
    try:
        conn.request("GET", path, headers={"Host": server.host_header, "Authorization": f"Bearer {server.token}"})
        resp = conn.getresponse()
        return resp.status, resp.getheader("Content-Type") or "", resp.read()
    finally:
        conn.close()


def _error(answer: tuple[int, str, bytes]) -> tuple[int, str]:
    status, ctype, body = answer
    assert ctype.startswith("application/json"), (status, ctype)
    return status, json.loads(body)["error"]["code"]


def _sign_in(world: World) -> None:
    public = (world.key.parent / "monorobot_ed25519.pub").read_text().strip()
    save_credentials(Credentials(TOKEN, "wizard", "token", signing_key=world.key, signing_key_registered=True,
                                 signing_key_managed=True, signing_key_public=" ".join(public.split()[:2])))
    world.server.session.clear()


def _publish(world: World, *, private: bool, version: str = "0.1.0", name: str = "desk-lamp") -> None:
    folder = world.home / "robots" / name
    store = folder / "store"
    store.mkdir(parents=True, exist_ok=True)
    for file, data in (("icon.png", ICON), ("one.png", ONE), ("two.png", TWO)):
        (store / file).write_bytes(data)
    (folder / "pyproject.toml").write_text(
        f'[project]\nname = "{name}"\nversion = "{version}"\ndescription = "A lamp."\n'
        'requires-python = ">=3.12"\ndependencies = ["monorobot"]\n\n'
        '[tool.monorobot.store]\nicon = "store/icon.png"\nscreenshots = ["store/one.png", "store/two.png"]\n',
        encoding="utf-8",
    )
    (folder / "robot.yaml").write_text("robot:\n  type: sim_so101_follower\ndevices: []\n", encoding="utf-8")
    (folder / "main.py").write_text("from monorobot.sdk import App\n", encoding="utf-8")
    result = push(folder, gh=world.github, key_path=world.key, visibility="private" if private else "public",
                  sleep=lambda _s: None)
    if private:
        # Listed as private, as older engines listed private apps while the store was private.
        manifest = read_manifest(folder / "dist" / f"{name}-{version}.mrbot")
        media = {"icon": "icon.png", "screenshots": ["screenshot-1.png", "screenshot-2.png"]}
        entry = catalog_version_entry(
            manifest, mrbot_url=result.mrbot_url, sig_url=result.sig_url, sha256=result.sha256, size=result.size,
            signed_by=result.signed_by, private=True, published_at="2026-10-20T09:00:00+00:00", media=media,
        )
        world.store._list(listing_body(f"wizard/{name}", version, entry, description="A lamp.", robots=[],
                                       repo=result.repo_url))
    else:
        assert result.listed_now, result.catalog_note
    status, _ctype, _body = _get(world.server, "/v0/catalog?refresh=1")
    assert status == 200


def _asset_requests(world: World, asset: str) -> list[tuple[str, dict[str, str]]]:
    return [(p, h) for p, h in world.github.server.requests if p.split("?")[0].endswith(f"/{asset}")]


MEDIA = "/v0/catalog/wizard/desk-lamp/media"


def test_an_image_is_downloaded_once_then_kept(world: World) -> None:
    _publish(world, private=False)
    status, ctype, body = _get(world.server, f"{MEDIA}/icon.png?version=0.1.0")
    assert (status, ctype, body) == (200, "image/png", ICON)
    assert len(_asset_requests(world, "icon.png")) == 1
    assert (media_dir("wizard", "desk-lamp", "0.1.0") / "icon.png").read_bytes() == ICON
    assert oct((media_dir("wizard", "desk-lamp", "0.1.0") / "icon.png").stat().st_mode & 0o777) == "0o600"

    for _ in range(2):
        assert _get(world.server, f"{MEDIA}/icon.png?version=0.1.0")[2] == ICON
    assert len(_asset_requests(world, "icon.png")) == 1          # served from the cache after the first
    assert all("Authorization" not in headers for _path, headers in _asset_requests(world, "icon.png"))

    assert _get(world.server, f"{MEDIA}/screenshot-2.png?version=0.1.0")[2] == TWO
    assert _get(world.server, f"{MEDIA}/screenshot-1.png")[2] == ONE     # no version: the latest


def test_the_latest_version_is_the_default(world: World) -> None:
    _sign_in(world)
    _publish(world, private=False)
    _publish(world, private=False, version="0.2.0")
    _get(world.server, f"{MEDIA}/icon.png")
    paths = [path for path, _headers in _asset_requests(world, "icon.png")]
    assert len(paths) == 1 and "/v0.2.0/" in paths[0]
    assert (media_dir("wizard", "desk-lamp", "0.2.0") / "icon.png").is_file()


def test_assets_not_in_media_are_not_found(world: World) -> None:
    _publish(world, private=False)
    for path in (
        f"{MEDIA}/screenshot-9.png?version=0.1.0",       # not in the version's media
        f"{MEDIA}/desk-lamp-0.1.0.mrbot?version=0.1.0",  # a release asset, but not a store image
        f"{MEDIA}/icon.png?version=9.9.9",               # a version the catalog doesn't list
        f"{MEDIA}/icon.png?version=..",                  # not a version
        "/v0/catalog/wizard/nothing/media/icon.png",     # an app the catalog doesn't list
        "/v0/catalog/-bad-/x/media/icon.png",            # not an app id
    ):
        assert _error(_get(world.server, path)) == (404, "not_found"), path
    assert world.github.server.requests_for(".png") == []


def test_an_app_without_images_has_none(world: World) -> None:
    folder = world.home / "robots" / "plain"
    folder.mkdir(parents=True)
    (folder / "pyproject.toml").write_text(
        '[project]\nname = "plain"\nversion = "0.1.0"\nrequires-python = ">=3.12"\ndependencies = ["monorobot"]\n',
        encoding="utf-8",
    )
    (folder / "robot.yaml").write_text("robot:\n  type: sim_so101_follower\ndevices: []\n", encoding="utf-8")
    (folder / "main.py").write_text("from monorobot.sdk import App\n", encoding="utf-8")
    assert push(folder, gh=world.github, key_path=world.key, visibility="public", sleep=lambda _s: None).listed_now
    status, _ctype, body = _get(world.server, "/v0/catalog/wizard/plain?refresh=1")
    assert status == 200 and json.loads(body)["app"]["latest"]["media"] is None
    assert _error(_get(world.server, "/v0/catalog/wizard/plain/media/icon.png")) == (404, "not_found")


def _served(world: World, asset: str, version: str = "0.1.0", *, private: bool = False) -> Path:
    root = world.www / "_private" if private else world.www
    return root / "wizard" / "desk-lamp" / "releases" / "download" / f"v{version}" / asset


def test_a_file_that_is_not_a_png_is_damaged_and_not_kept(world: World) -> None:
    _publish(world, private=False)
    _served(world, "icon.png").write_bytes(b"\xff\xd8\xff\xe0 a jpeg after all")
    assert _error(_get(world.server, f"{MEDIA}/icon.png?version=0.1.0")) == (502, "damaged_download")
    assert not (media_dir("wizard", "desk-lamp", "0.1.0") / "icon.png").exists()

    _served(world, "screenshot-1.png").write_bytes(PNG_MAGIC + b"\x00" * MAX_IMAGE_BYTES)
    assert _error(_get(world.server, f"{MEDIA}/screenshot-1.png?version=0.1.0")) == (502, "damaged_download")
    assert not (media_dir("wizard", "desk-lamp", "0.1.0") / "screenshot-1.png").exists()

    # Fixed on GitHub: the next request downloads it again, and keeps it.
    _served(world, "icon.png").write_bytes(ICON)
    assert _get(world.server, f"{MEDIA}/icon.png?version=0.1.0")[2] == ICON
    assert len(_asset_requests(world, "icon.png")) == 2


def test_an_image_github_no_longer_has(world: World) -> None:
    _publish(world, private=False)
    _served(world, "screenshot-2.png").unlink()
    assert _error(_get(world.server, f"{MEDIA}/screenshot-2.png?version=0.1.0")) == (404, "not_found")


def test_a_kept_image_that_no_longer_passes_is_fetched_again(world: World) -> None:
    _publish(world, private=False)
    assert _get(world.server, f"{MEDIA}/icon.png?version=0.1.0")[2] == ICON
    (media_dir("wizard", "desk-lamp", "0.1.0") / "icon.png").write_bytes(b"broken")
    assert _get(world.server, f"{MEDIA}/icon.png?version=0.1.0")[2] == ICON
    assert len(_asset_requests(world, "icon.png")) == 2


def test_a_private_app_goes_through_the_api_path(world: World) -> None:
    world.github.serve_asset_api()   # asset API URLs answered over HTTP, as GitHub does: a 302 to a short-lived link
    _sign_in(world)
    _publish(world, private=True)
    assert not _served(world, "icon.png").exists() and _served(world, "icon.png", private=True).is_file()

    status, ctype, body = _get(world.server, f"{MEDIA}/icon.png?version=0.1.0")
    assert (status, ctype, body) == (200, "image/png", ICON)
    api_calls = [(p, h) for p, h in world.github.server.requests if p.startswith("/api/repos/")]
    assert len(api_calls) == 1 and api_calls[0][1].get("Authorization") == f"Bearer {world.github.token}"
    downloads = [(p, h) for p, h in _asset_requests(world, "icon.png") if not p.startswith("/api/")]
    assert len(downloads) == 1 and downloads[0][0].startswith("/_private/") and "?sig=" in downloads[0][0]
    assert "Authorization" not in downloads[0][1]   # the short-lived link never gets the token

    assert _get(world.server, f"{MEDIA}/icon.png?version=0.1.0")[2] == ICON
    assert len([p for p, _h in world.github.server.requests if p.startswith("/api/repos/")]) == 1


def test_signed_out_a_private_image_is_not_found(world: World) -> None:
    _sign_in(world)
    _publish(world, private=True)
    clear_credentials()
    world.server.session.clear()
    # Signed out the public link is tried, and a private repo's asset isn't there.
    assert _error(_get(world.server, f"{MEDIA}/icon.png?version=0.1.0")) == (404, "not_found")


def test_a_private_image_is_answered_only_to_the_token_that_read_it(world: World) -> None:
    world.github.serve_asset_api()
    _sign_in(world)
    _publish(world, private=True)
    assert _get(world.server, f"{MEDIA}/icon.png?version=0.1.0")[2] == ICON
    kept = private_media_dir(TOKEN, "wizard", "desk-lamp", "0.1.0") / "icon.png"
    assert kept.read_bytes() == ICON and oct(kept.stat().st_mode & 0o777) == "0o600"
    assert not (media_dir("wizard", "desk-lamp", "0.1.0") / "icon.png").exists()
    assert TOKEN not in str(kept)

    # Another account signs in: it can read the store's listing, but GitHub shows it no such repo.
    world.others[OTHER_TOKEN] = FakeGitHub(world.github.server, login="stranger")
    save_credentials(Credentials(OTHER_TOKEN, "stranger", "token"))
    world.server.session.clear()
    assert _error(_get(world.server, f"{MEDIA}/icon.png?version=0.1.0")) == (404, "not_found")
    assert _error(_get(world.server, f"{MEDIA}/screenshot-1.png?version=0.1.0")) == (404, "not_found")

    # The first account again: its own kept copy, with no call to GitHub.
    _sign_in(world)
    api_calls = len([p for p, _h in world.github.server.requests if p.startswith("/api/repos/")])
    assert _get(world.server, f"{MEDIA}/icon.png?version=0.1.0")[2] == ICON
    assert len([p for p, _h in world.github.server.requests if p.startswith("/api/repos/")]) == api_calls

    # Signing out deletes every image read from a private repo; a public app's stay.
    _publish(world, private=False, name="desk-lamp-public")
    assert _get(world.server, "/v0/catalog/wizard/desk-lamp-public/media/icon.png?version=0.1.0")[2] == ICON
    assert world.server.account.logout(keep_key=True)["signed_in"] is False
    assert not private_media_root().exists()
    assert (media_dir("wizard", "desk-lamp-public", "0.1.0") / "icon.png").read_bytes() == ICON

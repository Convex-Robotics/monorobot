"""``GET /v0/catalog/{handle}/{app}/preview``: the install sheet, end to end."""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import socket
from pathlib import Path
from typing import Any

import pytest

from monorobot import switches
from monorobot.cli.init import init_project
from monorobot.detect.store import StoredRobot
from monorobot.detect.types import driver_size_hint
from monorobot.packaging.build import build_mrbot
from monorobot.packaging.install import INSTALL_RECORD, read_manifest
from monorobot.paths import apps_root
from monorobot.serve.deps import ServeDeps
from monorobot.serve.install import (
    CONFIRM_REASONS,
    declared_from_manifest,
    digest_of,
    installed_once_path,
)
from monorobot.serve.server import EngineServer
from monorobot.store.catalog import CATALOG_SCHEMA
from tests.unit.store_helpers import FakeGitHub, LocalServer, local_server, store_at  # noqa: F401 (a fixture)

pytestmark = pytest.mark.integration

SHEET_KEYS = [
    "app", "version", "source", "listed", "private", "signed_by", "size", "robots", "also_uses", "permissions",
    "devices", "cameras", "api_keys", "weights_download", "target", "driver", "left_out", "needs_engine", "installed",
    "confirm", "digest",
]
NO_PERMISSIONS = {"network": False, "filesystem_write": [], "gpu": "no"}
NO_DEVICES = {"required": [], "optional": []}
LEADER = {"name": "leader", "type": "hf_so101_leader", "required": True}
# The download size is measured per OS: macOS and Linux differ.
SO101_DRIVER = {"family": "hf_so101", "state": "missing", "size_hint": driver_size_hint("hf_so101")}


def _asset_url(base: str, handle: str, app: str, version: str) -> str:
    return f"{base}/{handle}/{app}/releases/download/v{version}/{app}-{version}.mrbot"


def _version(
    base: str, handle: str, app: str, version: str, *, signed: bool = True, monorobot: str = ">=0.2.0",
    declared: dict[str, Any] | None = None,
) -> dict[str, Any]:
    url = _asset_url(base, handle, app, version)
    entry: dict[str, Any] = {
        "mrbot_url": url, "sha256": "b" * 64, "size": 6_291_456, "sig_url": f"{url}.sig" if signed else None,
        "monorobot": monorobot, "published_at": "2026-10-01T00:00:00+00:00",
    }
    entry.update(declared if declared is not None else {
        "permissions": NO_PERMISSIONS, "devices": NO_DEVICES, "also_uses": [],
    })
    return entry


def _app(handle: str, app: str, robots: list[str], *versions: dict[str, Any]) -> dict[str, Any]:
    """The listing of ``versions``, each made by ``_version``; the last one is the latest."""
    numbers = [v["mrbot_url"].rsplit("-", 1)[1].removesuffix(".mrbot") for v in versions]
    return {
        "description": f"{app} by {handle}", "robots": robots, "repo": f"https://github.com/{handle}/{app}",
        "latest": numbers[-1], "versions": dict(zip(numbers, versions, strict=True)),
    }


def _catalog(base: str) -> dict[str, Any]:
    so101 = ["hf_so101_follower"]
    teleop = {
        "permissions": {"network": True, "filesystem_write": ["app_data"], "gpu": "optional"},
        "devices": {"required": [], "optional": ["camera"]},
        "weights_download": {"files": 2, "size": 350_000_000},
        "also_uses": [LEADER],
    }
    apps = {
        "acme/pick": _app(
            "acme", "pick", so101,
            _version(base, "acme", "pick", "0.1.0", signed=False),
            _version(base, "acme", "pick", "0.2.0", declared=teleop),
        ),
        "lowtorque/pick": _app("lowtorque", "pick", so101, _version(base, "lowtorque", "pick", "1.0.0")),
        "acme/stack": _app("acme", "stack", ["lynxmotion_al5d"], _version(base, "acme", "stack", "1.0.0")),
        "acme/future": _app("acme", "future", so101, _version(base, "acme", "future", "1.0.0", monorobot=">=99")),
        # Listed before monorobot recorded what apps declare: the package itself is read.
        "acme/old": _app("acme", "old", so101, _version(base, "acme", "old", "0.1.0", declared={})),
        "acme/gone": _app("acme", "gone", so101, _version(base, "acme", "gone", "0.1.0", declared={})),
    }
    return {"schema": CATALOG_SCHEMA, "updated": "", "apps": apps}


def _package(tmp_path: Path, name: str, *, noise: int = 100_000) -> Path:
    project = init_project(name, parent=tmp_path / "src")
    (project / "weights").mkdir()
    (project / "weights" / "noise.bin").write_bytes(os.urandom(noise))
    return build_mrbot(project, author_handle="acme")


@pytest.fixture
def store(local_server: LocalServer, monkeypatch, tmp_path: Path) -> LocalServer:  # noqa: F811
    (local_server.root / "catalog.json").write_text(json.dumps(_catalog(local_server.url)), encoding="utf-8")
    store_at(local_server, monkeypatch)
    old = local_server.root / "acme/old/releases/download/v0.1.0/old-0.1.0.mrbot"
    old.parent.mkdir(parents=True)
    old.write_bytes(_package(tmp_path, "old").read_bytes())
    return local_server


@pytest.fixture
def gh(store: LocalServer) -> FakeGitHub:
    fake = FakeGitHub(store)
    for handle, app in (("acme", "pick"), ("acme", "old"), ("acme", "gone"), ("lowtorque", "pick")):
        fake.add_repo(handle, app)
    return fake


def _factory(fake: FakeGitHub):
    def make(token: str | None) -> FakeGitHub:
        fake.token = token   # signed out: None, as serve's session says
        return fake
    return make


@pytest.fixture
def engine(gh: FakeGitHub):
    server = EngineServer(deps=ServeDeps(github_factory=_factory(gh)))
    server.start()
    try:
        yield server
    finally:
        server.stop()


def _call(server: EngineServer, path: str) -> tuple[int, Any]:
    conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=15)
    try:
        conn.request("GET", path, headers={"Host": server.host_header, "Authorization": f"Bearer {server.token}"})
        resp = conn.getresponse()
        return resp.status, json.loads(resp.read())
    finally:
        conn.close()


def _preview(server: EngineServer, ref: str, query: str = "") -> dict[str, Any]:
    status, body = _call(server, f"/v0/catalog/{ref}/preview{query}")
    assert status == 200, body
    assert list(body) == SHEET_KEYS
    return body


def _header(headers: dict[str, str], name: str) -> str | None:
    return next((v for k, v in headers.items() if k.lower() == name.lower()), None)


def _by_hand(fields: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(fields, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _mark_installed_once() -> None:
    path = installed_once_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("")


def _install_folder(name: str, *, owner: str, version: str, source: str = "store") -> None:
    folder = apps_root() / name
    folder.mkdir(parents=True)
    manifest = {"schema": "monorobot/1.0", "name": name, "version": version, "author": {"handle": owner}}
    (folder / "manifest.json").write_text(json.dumps(manifest))
    record = {"schema": "monorobot-install/1", "source": source, "owner": owner, "version": version}
    (folder / INSTALL_RECORD).write_text(json.dumps(record))


def test_a_listing_with_declared_fields_answers_the_whole_sheet(engine: EngineServer) -> None:
    sheet = _preview(engine, "acme/pick")
    assert sheet == {
        "app": "acme/pick", "version": "0.2.0", "source": "catalog", "listed": True, "private": False,
        "signed_by": "acme", "size": 6_291_456,
        "robots": ["hf_so101_follower"],
        "also_uses": [LEADER],
        "permissions": {"network": True, "filesystem_write": ["app_data"], "gpu": "optional"},
        "devices": {"required": [], "optional": ["camera"]},
        "cameras": None,                       # a listing from before camera roles: it doesn't say
        "api_keys": None,                      # and from before API keys
        "weights_download": {"files": 2, "size": 350_000_000},
        "target": None,
        "driver": SO101_DRIVER,
        "left_out": [],
        "needs_engine": False,
        "installed": None,
        "confirm": {"required": True, "reasons": ["first_install", "network", "gpu", "weights"]},
        "digest": sheet["digest"],
    }


def test_the_digest_is_the_sha256_of_the_canonical_declared_fields(engine: EngineServer) -> None:
    sheet = _preview(engine, "acme/pick")
    by_hand = hashlib.sha256(
        b'{"also_uses":[{"name":"leader","required":true,"type":"hf_so101_leader"}],'
        b'"devices":{"optional":["camera"],"required":[]},'
        b'"permissions":{"filesystem_write":["app_data"],"gpu":"optional","network":true},'
        b'"robots":["hf_so101_follower"],'
        b'"weights_download":{"files":2,"size":350000000}}'
    ).hexdigest()
    assert sheet["digest"] == by_hand
    assert digest_of({k: sheet[k] for k in ("also_uses", "devices", "permissions", "robots", "weights_download")}) \
        == by_hand


def test_a_version_is_picked_by_the_query_and_an_unsigned_one_names_no_signer(engine: EngineServer) -> None:
    sheet = _preview(engine, "acme/pick", "?version=0.1.0")
    assert (sheet["version"], sheet["signed_by"], sheet["source"]) == ("0.1.0", "", "catalog")
    assert (sheet["also_uses"], sheet["weights_download"]) == ([], None)
    assert sheet["digest"] == _by_hand({
        "also_uses": [], "devices": NO_DEVICES, "permissions": NO_PERMISSIONS, "robots": ["hf_so101_follower"],
        "weights_download": None,
    })


def test_the_handle_is_case_insensitive(engine: EngineServer) -> None:
    assert _preview(engine, "ACME/pick")["app"] == "acme/pick"


def test_needs_engine_when_the_version_wants_a_newer_monorobot(engine: EngineServer) -> None:
    assert _preview(engine, "acme/future")["needs_engine"] is True
    assert _preview(engine, "acme/pick")["needs_engine"] is False


def test_an_app_whose_robots_need_no_driver_has_none(engine: EngineServer) -> None:
    assert _preview(engine, "acme/stack")["driver"] is None


def test_a_plain_app_asks_only_before_the_first_install(engine: EngineServer) -> None:
    assert _preview(engine, "acme/stack")["confirm"] == {"required": True, "reasons": ["first_install"]}
    _mark_installed_once()
    assert _preview(engine, "acme/stack")["confirm"] == {"required": False, "reasons": []}


def test_each_declared_use_is_a_reason_in_the_contracts_order(engine: EngineServer) -> None:
    _mark_installed_once()
    reasons = _preview(engine, "acme/pick")["confirm"]["reasons"]
    assert reasons == ["network", "gpu", "weights"]
    assert reasons == [r for r in CONFIRM_REASONS if r in reasons]


def test_an_older_listing_reads_the_manifest_from_one_ranged_request(
    engine: EngineServer, store: LocalServer, tmp_path: Path,
) -> None:
    store.requests.clear()
    sheet = _preview(engine, "acme/old")
    manifest = read_manifest(tmp_path / "src/old/dist/old-0.1.0.mrbot")
    assert sheet["source"] == "manifest"
    assert (sheet["robots"], sheet["also_uses"]) == (["hf_so101_follower"], [])
    assert (sheet["permissions"], sheet["devices"], sheet["weights_download"]) == (NO_PERMISSIONS, NO_DEVICES, None)
    assert sheet["digest"] == declared_from_manifest(manifest).digest
    assert sheet["driver"] == SO101_DRIVER
    assert sheet["confirm"]["reasons"] == ["first_install"]
    (_, headers), = store.requests_for("old-0.1.0.mrbot")
    assert _header(headers, "Range") == "bytes=0-65535"
    assert _header(headers, "Authorization") is None


def test_a_package_that_cannot_be_read_answers_source_none(engine: EngineServer, store: LocalServer) -> None:
    _mark_installed_once()
    sheet = _preview(engine, "acme/gone")   # no package at its URL: 404
    assert sheet["source"] == "none"
    assert sheet["robots"] == ["hf_so101_follower"]   # the catalog lists the app's robots
    assert [sheet[k] for k in ("also_uses", "permissions", "devices", "weights_download", "digest")] == [None] * 5
    assert sheet["confirm"] == {"required": True, "reasons": ["not_declared"]}
    assert sheet["driver"] == SO101_DRIVER
    assert len(store.requests_for("gone-0.1.0.mrbot")) == 1


def test_a_package_that_is_another_app_answers_source_none(
    engine: EngineServer, store: LocalServer, tmp_path: Path,
) -> None:
    (store.root / "acme/old/releases/download/v0.1.0/old-0.1.0.mrbot").write_bytes(
        _package(tmp_path / "other", "notold").read_bytes(),
    )
    assert _preview(engine, "acme/old")["source"] == "none"


def test_signed_in_a_private_listing_is_read_through_the_api(
    gh: FakeGitHub, store: LocalServer, tmp_path: Path, monkeypatch,
) -> None:
    monkeypatch.setenv("MONOROBOT_GITHUB_TOKEN", "gho_" + "T" * 36)
    gh.serve_asset_api()
    gh.repos[("acme", "old")]["private"] = True
    release = gh.create_release("acme", "old", tag="v0.1.0", name="v0.1.0", body="")
    package = tmp_path / "src/old/dist/old-0.1.0.mrbot"
    gh.upload_release_asset("acme", "old", release["id"], package)
    signature = package.with_name(package.name + ".sig")
    signature.write_text("listed as signed: the asset must be there, its bytes are checked at install\n")
    gh.upload_release_asset("acme", "old", release["id"], signature)
    server = EngineServer(deps=ServeDeps(github_factory=_factory(gh)))
    server.start()
    try:
        store.requests.clear()
        sheet = _preview(server, "acme/old")
    finally:
        server.stop()
    assert sheet["source"] == "manifest"
    (_, api_headers), = [(p, h) for p, h in store.requests if p.startswith("/api/repos/acme/old/releases/assets/")]
    assert _header(api_headers, "Authorization") == "Bearer gho_" + "T" * 36
    (_, cdn_headers), = [(p, h) for p, h in store.requests if p.startswith("/_private/")]
    assert _header(cdn_headers, "Range") == "bytes=0-65535"
    assert _header(cdn_headers, "Authorization") is None


def test_installed_says_whether_the_installed_app_is_the_same_one(engine: EngineServer) -> None:
    assert _preview(engine, "acme/pick")["installed"] is None
    _install_folder("pick", owner="acme", version="0.1.0")
    assert _preview(engine, "acme/pick")["installed"] == {"name": "pick", "version": "0.1.0", "same_app": True}
    assert _preview(engine, "lowtorque/pick")["installed"] == {"name": "pick", "version": "0.1.0", "same_app": False}


def test_an_app_installed_from_a_file_is_a_clash_for_the_store_one(engine: EngineServer) -> None:
    _install_folder("pick", owner="acme", version="0.1.0", source="file")
    assert _preview(engine, "acme/pick")["installed"]["same_app"] is False


def test_target_is_null_for_a_robot_serve_doesnt_know(engine: EngineServer) -> None:
    assert engine.robots.get("usb-5B3D050214") is None
    assert _preview(engine, "acme/pick", "?robot_id=usb-5B3D050214")["target"] is None


def test_target_names_a_saved_robot(engine: EngineServer) -> None:
    engine.robots.store.put(StoredRobot(id="usb-5B3D050214", type="hf_so101_follower", name="Lefty", via="usb"))
    assert _preview(engine, "acme/pick", "?robot_id=usb-5B3D050214")["target"] == {
        "robot_id": "usb-5B3D050214", "name": "Lefty", "type": "hf_so101_follower",
    }


def test_target_follows_a_rename_through_the_robot_routes(engine: EngineServer) -> None:
    engine.robots.store.put(StoredRobot(id="usb-5B3D050214", type="hf_so101_follower", name="Lefty", via="usb"))
    conn = http.client.HTTPConnection("127.0.0.1", engine.port, timeout=15)
    try:
        conn.request("PATCH", "/v0/robots/usb-5B3D050214", body=json.dumps({"name": "Righty"}), headers={
            "Host": engine.host_header, "Authorization": f"Bearer {engine.token}", "Content-Type": "application/json",
        })
        assert conn.getresponse().status == 200
    finally:
        conn.close()
    assert _preview(engine, "acme/pick", "?robot_id=usb-5B3D050214")["target"] == {
        "robot_id": "usb-5B3D050214", "name": "Righty", "type": "hf_so101_follower",
    }


def test_target_names_a_robot_the_robots_service_knows(engine: EngineServer, monkeypatch) -> None:
    known = {"usb-5B3D050214": {"id": "usb-5B3D050214", "name": "Lefty", "type": "hf_so101_follower"}}
    monkeypatch.setattr(engine.robots, "get", known.get)
    assert _preview(engine, "acme/pick", "?robot_id=usb-5B3D050214")["target"] == {
        "robot_id": "usb-5B3D050214", "name": "Lefty", "type": "hf_so101_follower",
    }
    assert _preview(engine, "acme/pick", "?robot_id=usb-other")["target"] is None
    assert _preview(engine, "acme/pick", "?robot_id=not%20an%20id")["target"] is None
    assert _preview(engine, "acme/pick")["target"] is None


@pytest.mark.parametrize("path", [
    "/v0/catalog/acme/nope/preview",
    "/v0/catalog/acme/pick/preview?version=9.9.9",
    "/v0/catalog/acme/pick/preview?version=..%2F..",
    "/v0/catalog/-bad-/pick/preview",
    "/v0/catalog/acme/Pick/preview",
])
def test_an_app_or_version_the_catalog_does_not_list_is_not_found(engine: EngineServer, path: str) -> None:
    status, body = _call(engine, path)
    assert (status, body["error"]["code"]) == (404, "not_found")


def test_a_store_without_a_catalog_is_store_unavailable(engine: EngineServer, store: LocalServer) -> None:
    (store.root / "catalog.json").unlink()
    status, body = _call(engine, "/v0/catalog/acme/pick/preview")
    assert (status, body["error"]["code"]) == (503, "store_unavailable")


def test_no_network_and_no_copy_is_offline(gh: FakeGitHub, monkeypatch) -> None:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        closed = sock.getsockname()[1]
    monkeypatch.setenv("MONOROBOT_TEST_SEAMS", "1")
    monkeypatch.setenv("MONOROBOT_STORE_URL", f"http://127.0.0.1:{closed}")
    switches.reset()
    server = EngineServer(deps=ServeDeps(github_factory=_factory(gh)))
    server.start()
    try:
        status, body = _call(server, "/v0/catalog/acme/pick/preview")
    finally:
        server.stop()
    assert (status, body["error"]["code"]) == (503, "offline")


def test_the_preview_needs_the_token(engine: EngineServer) -> None:
    conn = http.client.HTTPConnection("127.0.0.1", engine.port, timeout=10)
    try:
        conn.request("GET", "/v0/catalog/acme/pick/preview", headers={"Host": engine.host_header})
        assert conn.getresponse().status == 401
    finally:
        conn.close()

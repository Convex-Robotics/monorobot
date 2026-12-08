"""Tests for the fixture store (``tests/e2e/store_fixture.py``): what is in it, and that fakegh serves it."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import tarfile
import zlib
from pathlib import Path
from typing import Any

import pytest

from monorobot.packaging.install import install_mrbot
from monorobot.packaging.manifest import Manifest
from monorobot.packaging.signing import verify_file
from monorobot.packaging.store_media import MAX_IMAGE_BYTES, is_store_image
from monorobot.store.catalog import Catalog
from tests.e2e.fakegh import STORE_CATALOG, FakeGH
from tests.e2e.store_fixture import (
    ACCOUNTS,
    FIXTURES,
    ORG,
    OTHER_BYTES,
    PNG_MAGIC,
    TOKENS,
    StoreInfo,
    build_store,
    make_png,
)
from tests.unit.store_helpers import sshsig_available

REPO_ROOT = Path(__file__).resolve().parents[2]
TOKEN_SHAPE = re.compile(r"[!-~]{20,255}")     # token-shaped, as ras-server checks it
PROXIES = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy")


@pytest.fixture(scope="module")
def store(tmp_path_factory: pytest.TempPathFactory) -> StoreInfo:
    return build_store(tmp_path_factory.mktemp("store") / "state")


def _root(store: StoreInfo) -> Path:
    return Path(store.state)


def _catalog_bytes(store: StoreInfo) -> bytes:
    return (_root(store) / STORE_CATALOG).read_bytes()


def _catalog(store: StoreInfo) -> Catalog:
    return Catalog.from_json(_catalog_bytes(store).decode("utf-8"))


def _release(store: StoreInfo, key: str, version: str) -> Path:
    owner, name = key.split("/")
    return _root(store) / "repos" / owner / name / "releases" / f"v{version}" / "assets"


def _manifest(mrbot: Path) -> Manifest:
    with tarfile.open(mrbot, "r:gz") as tar:
        first = tar.getmembers()[0]
        stream = tar.extractfile(first)
        assert first.name == "manifest.json" and stream is not None
        return Manifest.from_dict(json.loads(stream.read()))


def _version(store: StoreInfo, key: str, version: str = "0.1.0"):
    app = _catalog(store).get(key)
    assert app is not None, key
    return app.versions[version]


def test_two_builds_give_the_same_catalog_and_packages(store: StoreInfo, tmp_path: Path) -> None:
    again = build_store(tmp_path / "again")
    assert _catalog_bytes(again) == _catalog_bytes(store)
    for fixture in FIXTURES:
        for version in fixture.versions:
            name = f"{fixture.name}-{version}.mrbot"
            first = (_release(store, fixture.key, version) / name).read_bytes()
            assert first == (_release(again, fixture.key, version) / name).read_bytes(), fixture.key
    for fixture in FIXTURES:
        for version in fixture.staged:
            stage = _root(store) / "staged" / f"{fixture.handle}__{fixture.name}@{version}"
            same = _root(again) / stage.relative_to(_root(store))
            assert (same / "stage.json").read_bytes() == (stage / "stage.json").read_bytes(), fixture.key
            name = f"release/assets/{fixture.name}-{version}.mrbot"
            assert (same / name).read_bytes() == (stage / name).read_bytes(), fixture.key


def test_the_cli_prints_the_store_info(tmp_path: Path) -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "tests.e2e.store_fixture", "--state", str(tmp_path / "ui"), "--profile", "ui"],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=300, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    info = json.loads(proc.stdout)
    assert info["profile"] == "ui" and info["catalog"] == {"store": "store", "path": STORE_CATALOG}
    assert info["tokens"]["e2e-maker"] == "gho_e2e_maker_0000000000" and "e2e-friend" in info["logins"]
    assert info["fixtures"]["convex-robotics/unsigned"]["code"] == "not_signed"
    assert info["fixtures"]["convex-robotics/wave-hello"]["staged"] == ["0.2.0"]
    ui = Catalog.from_json((tmp_path / "ui" / STORE_CATALOG).read_text())
    wave = ui.get("convex-robotics/wave-hello")
    assert wave is not None and wave.description == "Your arm waves hello, then folds back to rest. A gentle first app."
    assert set(ui.apps) == {f.key for f in FIXTURES if f.listed}

    again = subprocess.run(
        [sys.executable, "-m", "tests.e2e.store_fixture", "--state", str(tmp_path / "ui")],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=300, check=False,
    )
    assert again.returncode == 1 and "is not empty" in again.stderr


@pytest.mark.skipif(not sshsig_available(), reason="needs ssh-keygen with -Y sign/verify")
def test_every_signed_package_verifies_with_its_owners_key(store: StoreInfo) -> None:
    checked = 0
    for fixture in FIXTURES:
        login = "e2e-maker" if fixture.handle == ORG else "other-maker"
        public = Path(f"{store.keys[login]}.pub").read_text().strip()
        for version in fixture.versions:
            mrbot = _release(store, fixture.key, version) / f"{fixture.name}-{version}.mrbot"
            sig = mrbot.with_name(f"{mrbot.name}.sig")
            if version in fixture.unsigned:
                assert not sig.exists()
                continue
            verify_file(mrbot, sig, principal=login, public_keys=[public])
            checked += 1
    assert checked == sum(len(f.versions) - len(f.unsigned) for f in FIXTURES)


def test_the_accounts_and_repos(store: StoreInfo) -> None:
    root = _root(store)
    accounts = json.loads((root / "accounts.json").read_text())
    assert accounts["orgs"][ORG]["members"] == ["e2e-maker"]
    maker_key = Path(f"{store.keys['e2e-maker']}.pub").read_text().strip()
    assert accounts["users"]["e2e-maker"]["keys"] == [maker_key]
    tokens = json.loads((root / "tokens.json").read_text())
    assert tokens["gho_e2e_maker_noscope_00"] == {"login": "e2e-maker", "scopes": ["repo"]}
    assert set(tokens) == set(store.tokens.values())

    def repo(owner: str, name: str) -> dict[str, Any]:
        return json.loads((root / "repos" / owner / name / "repo.json").read_text())

    assert repo(ORG, "teleop")["collaborators"] == {"e2e-collab": "read"}
    assert repo("other-maker", "wave-hello")["private"] is False
    secret = repo("other-maker", "secret-arm")
    assert secret["private"] is True and secret["collaborators"] == {"e2e-maker": "read"}
    assert all(repo(f.handle, f.name)["topics"] == ["monorobot-app"] for f in FIXTURES)


def test_every_token_is_token_shaped(store: StoreInfo) -> None:
    tokens = [*TOKENS.values(), *(account.token for account in ACCOUNTS), *store.tokens.values()]
    assert tokens and all(TOKEN_SHAPE.fullmatch(token) for token in tokens), [
        token for token in tokens if not TOKEN_SHAPE.fullmatch(token)
    ]
    assert {account.token for account in ACCOUNTS} == set(TOKENS.values()) == set(store.tokens.values())
    for account in ACCOUNTS:
        assert account.token.startswith("gho_") and account.login.replace("-", "_") in account.token, account


def test_the_listings_say_what_the_packages_declare(store: StoreInfo) -> None:
    catalog = _catalog(store)
    wave = catalog.get("convex-robotics/wave-hello")
    assert wave is not None and wave.extra == {"pick": "starter"} and wave.latest == "0.1.0"
    v = wave.versions["0.1.0"]
    assert v.notes == "First version." and v.private is True and v.signed_by == "e2e-maker"
    assert v.devices is not None and v.devices.optional == ["camera"] and v.devices.required == []
    assert v.mrbot_url == "https://github.com/convex-robotics/wave-hello/releases/download/v0.1.0/wave-hello-0.1.0.mrbot"

    teleop = _version(store, "convex-robotics/teleop")
    assert [peer.to_dict() for peer in teleop.also_uses or []] == [
        {"name": "leader", "type": "hf_so101_leader", "required": True},
    ]
    replay = catalog.get("convex-robotics/replay")
    assert replay is not None and replay.robots == ["hf_so101_follower", "lynxmotion_al5d"]
    replay_v = replay.versions["0.1.0"]
    assert replay_v.permissions is not None and replay_v.permissions.filesystem_write == ["app_data"]
    assert [peer.required for peer in replay_v.also_uses or []] == [False]
    net = _version(store, "convex-robotics/net-gpu").permissions
    assert net is not None and net.network is True and net.gpu == "optional"
    seen = _version(store, "convex-robotics/wave-when-seen").devices
    assert seen is not None and seen.required == ["camera"]
    assert _version(store, "convex-robotics/bulky").size > 4 * 1024 * 1024
    other = _version(store, "other-maker/wave-hello")
    assert other.signed_by == "other-maker" and other.private is None
    assert catalog.get("other-maker/secret-arm") is None


def test_each_fixture_carries_its_defect(store: StoreInfo) -> None:
    legacy = _version(store, "convex-robotics/legacy")
    assert not {"permissions", "devices", "weights_download", "also_uses"} & set(legacy.extra)
    assert legacy.also_uses is None and legacy.permissions is None

    drift = _version(store, "convex-robotics/perm-drift")
    assert drift.permissions is not None and drift.permissions.network is False
    package = _manifest(_release(store, "convex-robotics/perm-drift", "0.1.0") / "perm-drift-0.1.0.mrbot")
    assert package.permissions.network is True

    tampered = _version(store, "convex-robotics/tampered")
    real = (_release(store, "convex-robotics/tampered", "0.1.0") / "tampered-0.1.0.mrbot").read_bytes()
    assert tampered.sha256 == hashlib.sha256(OTHER_BYTES).hexdigest() != hashlib.sha256(real).hexdigest()
    assert tampered.size == len(real)

    unsigned = _version(store, "convex-robotics/unsigned")
    raw = json.loads(_catalog_bytes(store))["apps"]["convex-robotics/unsigned"]["versions"]["0.1.0"]
    assert unsigned.sig_url is None and raw["sig_url"] is None and raw["signed_by"] == ""
    assert sorted(p.name for p in _release(store, "convex-robotics/unsigned", "0.1.0").iterdir()) == [
        "unsigned-0.1.0.mrbot",
    ]

    changed = _catalog(store).get("convex-robotics/signer-changed")
    assert changed is not None and changed.latest == "0.2.0"
    assert changed.versions["0.1.0"].signed and not changed.versions["0.2.0"].signed

    newer = _version(store, "convex-robotics/needs-newer")
    assert newer.monorobot == ">=99.0"
    package = _manifest(_release(store, "convex-robotics/needs-newer", "0.1.0") / "needs-newer-0.1.0.mrbot")
    assert package.compat.monorobot == ">=99.0"

    stage = json.loads((_root(store) / "staged" / "convex-robotics__wave-hello@0.2.0" / "stage.json").read_text())
    assert stage["catalog"]["entry"]["notes"] == "Waves both ways." and stage["catalog"]["latest"] is True
    assert not (_root(store) / "repos" / ORG / "wave-hello" / "releases" / "v0.2.0").exists()
    staged = _root(store) / "staged" / "convex-robotics__wave-hello@0.2.0" / "release" / "assets"
    assert _manifest(staged / "wave-hello-0.2.0.mrbot").whats_new == "Waves both ways."


@pytest.mark.skipif(not sshsig_available(), reason="needs ssh-keygen with -Y sign/verify")
def test_an_app_the_store_doesnt_list_stages_a_release_and_no_listing(store: StoreInfo) -> None:
    """``other-maker/secret-arm`` 0.2.0 is released later by ``POST /_control/publish``, the store left alone."""
    folder = _root(store) / "staged" / "other-maker__secret-arm@0.2.0"
    stage = json.loads((folder / "stage.json").read_text())
    assert stage == {"key": "other-maker/secret-arm", "version": "0.2.0", "owner": "other-maker",
                     "repo": "secret-arm", "tag": "v0.2.0"}
    assert not (_root(store) / "repos" / "other-maker" / "secret-arm" / "releases" / "v0.2.0").exists()
    assets = folder / "release" / "assets"
    assert sorted(p.name for p in assets.iterdir()) == ["secret-arm-0.2.0.mrbot", "secret-arm-0.2.0.mrbot.sig"]
    mrbot = assets / "secret-arm-0.2.0.mrbot"
    manifest = _manifest(mrbot)
    assert (manifest.version, manifest.whats_new, manifest.author.handle) == ("0.2.0", "Second version.", "other-maker")
    public = Path(f"{store.keys['other-maker']}.pub").read_text().strip()
    verify_file(mrbot, mrbot.with_name(f"{mrbot.name}.sig"), principal="other-maker", public_keys=[public])
    assert json.loads((folder / "release" / "release.json").read_text())["author"] == "other-maker"


def _png_chunks(data: bytes) -> list[tuple[bytes, bytes]]:
    assert data[:8] == PNG_MAGIC
    chunks, at = [], 8
    while at < len(data):
        size = int.from_bytes(data[at:at + 4], "big")
        kind, body = data[at + 4:at + 8], data[at + 8:at + 8 + size]
        assert int.from_bytes(data[at + 8 + size:at + 12 + size], "big") == zlib.crc32(kind + body)
        chunks.append((kind, body))
        at += 12 + size
    return chunks


def test_make_png_writes_a_real_png_the_same_way_every_time() -> None:
    small = make_png(64, 48, seed="icon")
    assert small == make_png(64, 48, seed="icon") != make_png(64, 48, seed="other")
    chunks = _png_chunks(small)
    assert [kind for kind, _ in chunks] == [b"IHDR", b"IDAT", b"IEND"]
    header = chunks[0][1]
    assert (int.from_bytes(header[:4], "big"), int.from_bytes(header[4:8], "big"), header[8:]) == (
        64, 48, bytes([8, 2, 0, 0, 0]))                       # 8 bit RGB
    rows = zlib.decompress(chunks[1][1])
    assert len(rows) == 48 * (1 + 3 * 64) and rows[:: 1 + 3 * 64] == bytes(48)   # filter 0 on every row
    assert is_store_image(small)
    big = make_png(1024, 1024, seed="icon")                  # random pixels don't compress: over 2 MB
    assert len(big) > MAX_IMAGE_BYTES and not is_store_image(big)
    with pytest.raises(ValueError):
        make_png(0, 1, seed=1)


def test_every_package_installs_its_manifest_first_with_a_fixed_date(store: StoreInfo) -> None:
    for fixture in FIXTURES:
        for version in fixture.versions:
            mrbot = _release(store, fixture.key, version) / f"{fixture.name}-{version}.mrbot"
            manifest = _manifest(mrbot)
            assert (manifest.name, manifest.version, manifest.author.handle) == (
                fixture.name, version, fixture.handle,
            )
            assert manifest.created.startswith("2026-10-2")
            with tarfile.open(mrbot, "r:gz") as tar:
                names = tar.getnames()
                assert {m.mtime for m in tar.getmembers()} == {0}
            assert names[0] == "manifest.json" and {"main.py", "robot.yaml", "pyproject.toml"} <= set(names)
    with tarfile.open(_release(store, "convex-robotics/bulky", "0.1.0") / "bulky-0.1.0.mrbot", "r:gz") as tar:
        blob = tar.extractfile("modules/blob.bin")
        assert blob is not None and len(blob.read()) == 4 * 1024 * 1024


@pytest.mark.parametrize("key", ["convex-robotics/wave-hello", "convex-robotics/teleop", "convex-robotics/replay"])
def test_the_packages_install(store: StoreInfo, tmp_path: Path, key: str) -> None:
    name = key.split("/")[1]
    path, manifest = install_mrbot(_release(store, key, "0.1.0") / f"{name}-0.1.0.mrbot", apps_root=tmp_path)
    assert path == tmp_path / name and manifest.name == name
    assert {"main.py", "robot.yaml", "pyproject.toml"} <= {p.name for p in path.iterdir()}


def test_fakegh_serves_the_store(store: StoreInfo, monkeypatch: pytest.MonkeyPatch) -> None:
    import urllib.error
    import urllib.request

    for var in PROXIES:
        monkeypatch.delenv(var, raising=False)
    direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def get(url: str, token: str | None = None, accept: str = "application/vnd.github.raw+json") -> tuple[int, bytes]:
        req = urllib.request.Request(url, headers={"Accept": accept})
        if token:
            req.add_header("Authorization", f"Bearer {token}")
        try:
            with direct.open(req, timeout=10) as resp:
                return resp.status, resp.read()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read()

    with FakeGH(Path(store.state)) as fake:
        status, body = get(f"{fake.base('store')}/v1/catalog", accept="application/json")   # public: no token
        assert status == 200
        served = Catalog.from_json(body.decode())
        assert served == Catalog.from_json(_catalog_bytes(store).decode().replace(
            "https://github.com/", f"{fake.base('web')}/"))
        wave = served.get("convex-robotics/wave-hello")
        assert wave is not None and wave.versions["0.1.0"].mrbot_url.startswith(f"{fake.base('web')}/convex-robotics/")

        public = served.get("other-maker/wave-hello")
        assert public is not None
        status, body = get(public.versions["0.1.0"].mrbot_url, accept="application/octet-stream")
        assert status == 200 and hashlib.sha256(body).hexdigest() == public.versions["0.1.0"].sha256

        status, body = get(f"{fake.base('api')}/repos/{ORG}/teleop/releases/tags/v0.1.0", store.tokens["e2e-collab"],
                           accept="application/vnd.github+json")
        assert status == 200
        names = sorted(asset["name"] for asset in json.loads(body)["assets"])
        assert names == ["teleop-0.1.0.mrbot", "teleop-0.1.0.mrbot.sig"]


def test_the_store_is_built_only_into_an_empty_folder(tmp_path: Path) -> None:
    (tmp_path / "busy").mkdir()
    (tmp_path / "busy" / "x").write_text("x")
    with pytest.raises(ValueError, match="not empty"):
        build_store(tmp_path / "busy")
    with pytest.raises(ValueError, match="profile"):
        build_store(tmp_path / "new", profile="nope")

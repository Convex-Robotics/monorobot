"""Unit tests for ``monorobot.store.catalog``."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from monorobot.packaging.manifest import Compat, Manifest
from monorobot.store import catalog as catalog_mod
from monorobot.store.catalog import (
    CATALOG_SCHEMA,
    Catalog,
    cached_catalog,
    load_catalog,
    pick_latest,
)
from monorobot.store.errors import CatalogError, NotFoundError, StoreUnavailable

from .store_helpers import local_server  # noqa: F401 — fixture

SHA = "a" * 64
V64 = "1." + "0" * 62   # the longest version allowed
V65 = V64 + "1"
RELEASE_URL = "https://github.com/acme/pick/releases/download/v0.1.0/pick-0.1.0.mrbot"


def _version(url: str = RELEASE_URL, **kw):
    base = {
        "mrbot_url": url, "sha256": SHA, "size": 123, "sig_url": None,
        "monorobot": ">=0.1.0", "published_at": "2026-10-05T00:00:00+00:00",
    }
    base.update(kw)
    return base


def _catalog_dict(**apps):
    return {"schema": CATALOG_SCHEMA, "updated": "", "apps": apps}


def _app(latest: str = "0.1.0", versions: dict | None = None, **kw):
    entry = {
        "description": "Pick things up",
        "robots": ["hf_so101_follower"],
        "repo": "https://github.com/acme/pick",
        "latest": latest,
        "versions": versions or {"0.1.0": _version()},
    }
    entry.update(kw)
    return entry


def test_round_trip_is_deterministic() -> None:
    data = _catalog_dict(**{"zed/app": _app(), "acme/pick": _app()})
    catalog = Catalog.from_dict(data)
    text = catalog.to_json()
    assert text.endswith("\n")
    assert text.index('"acme/pick"') < text.index('"zed/app"')
    assert Catalog.from_json(text).to_json() == text


def test_parses_entry_fields() -> None:
    catalog = Catalog.from_dict(_catalog_dict(**{"acme/pick": _app()}))
    entry = catalog.get("acme/pick")
    assert entry is not None
    assert entry.handle == "acme"
    assert entry.name == "pick"
    assert entry.robots == ["hf_so101_follower"]
    v = entry.resolve(None)
    assert v.version == "0.1.0"
    assert v.sha256 == SHA
    assert v.signed is False
    assert v.signed_by == "acme"   # absent: the publisher itself
    with pytest.raises(NotFoundError, match="no version '9.9.9'"):
        entry.resolve("9.9.9")


def test_signer_is_recorded_per_version_and_defaults_to_the_publisher() -> None:
    data = _catalog_dict(**{"acme/pick": _app(versions={"0.1.0": _version(signed_by="wizard")})})
    catalog = Catalog.from_dict(data)
    assert catalog.get("acme/pick").versions["0.1.0"].signed_by == "wizard"  # type: ignore[union-attr]
    assert '"signed_by": "wizard"' in catalog.to_json()
    # A listing without the field reads as signed by its publisher, and is written back as it was:
    # a rewrite never changes a version it doesn't act on.
    plain = Catalog.from_dict(_catalog_dict(**{"acme/pick": _app()}))
    assert plain.get("acme/pick").versions["0.1.0"].signed_by == "acme"  # type: ignore[union-attr]
    assert '"signed_by"' not in plain.to_json()
    plain.upsert_version(
        _manifest(version="0.2.0"), handle="acme", repo_url="https://github.com/acme/pick",
        mrbot_url=_asset("0.2.0"), sha256=SHA, size=1, sig_url=None, published_at="t", signed_by="member",
    )
    assert plain.get("acme/pick").versions["0.2.0"].signed_by == "member"  # type: ignore[union-attr]
    assert plain.get("acme/pick").versions["0.1.0"].signed_by == "acme"  # type: ignore[union-attr]
    written = json.loads(plain.to_json())["apps"]["acme/pick"]["versions"]
    assert written["0.2.0"]["signed_by"] == "member" and "signed_by" not in written["0.1.0"]
    fresh = Catalog.empty()
    fresh.upsert_version(
        _manifest(version="0.1.0"), handle="acme", repo_url="https://github.com/acme/pick",
        mrbot_url=_asset("0.1.0"), sha256=SHA, size=1, sig_url=None, published_at="t",
    )
    assert json.loads(fresh.to_json())["apps"]["acme/pick"]["versions"]["0.1.0"]["signed_by"] == "acme"


@pytest.mark.parametrize("as_read", ["", None])
def test_an_unsigned_listing_round_trips_byte_for_byte_through_another_apps_upsert(as_read: str | None) -> None:
    """``"signed_by": ""`` stays ``""`` through a rewrite; readers still see the handle."""
    listed = {"mrbot_url": RELEASE_URL.replace("acme", "zed"), "sha256": SHA, "size": 123, "sig_url": None,
              "signed_by": as_read, "monorobot": ">=0.1.0", "published_at": "2026-10-05T00:00:00+00:00"}
    other = _app(versions={"0.1.0": listed}, repo="https://github.com/zed/pick")
    text = json.dumps(_catalog_dict(**{"zed/pick": other}), indent=2, ensure_ascii=False) + "\n"
    catalog = Catalog.from_json(text)
    assert catalog.to_json() == text                          # written by this engine: read and written the same
    assert catalog.get("zed/pick").versions["0.1.0"].signed_by == "zed"  # type: ignore[union-attr]

    catalog.upsert_version(
        _manifest(version="0.2.0"), handle="acme", repo_url="https://github.com/acme/pick",
        mrbot_url=_asset("0.2.0"), sha256=SHA, size=1, sig_url=None, published_at="t", signed_by="acme",
    )
    out = json.loads(catalog.to_json())
    assert out["apps"]["zed/pick"] == json.loads(text)["apps"]["zed/pick"]       # untouched, field for field
    assert out["apps"]["acme/pick"]["versions"]["0.2.0"]["signed_by"] == "acme"
    del out["apps"]["acme/pick"]
    assert json.dumps(out, indent=2, ensure_ascii=False) + "\n" == text          # and byte for byte
    catalog.get("zed/pick").versions["0.1.0"].signed_by = "wizard"  # type: ignore[union-attr]
    assert json.loads(catalog.to_json())["apps"]["zed/pick"]["versions"]["0.1.0"]["signed_by"] == "wizard"


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda d: d.update(schema="monorobot-catalog/9.0"), "unsupported schema"),
        (lambda d: d["apps"].update({"Bad Key": _app()}), "bad app key"),
        (lambda d: d["apps"]["acme/pick"].update(latest="0.2.0"), "latest '0.2.0' is not one"),
        (lambda d: d["apps"]["acme/pick"]["versions"]["0.1.0"].update(sha256="zz"), "sha256 must be 64 hex"),
        (lambda d: d["apps"]["acme/pick"]["versions"]["0.1.0"].update(size="12"), "size must be a non-negative int"),
        (lambda d: d["apps"]["acme/pick"]["versions"]["0.1.0"].update(size=True), "size must be a non-negative int"),
        (lambda d: d["apps"]["acme/pick"]["versions"]["0.1.0"].update(mrbot_url="ftp://x/y.mrbot"), "must be an http"),
        (lambda d: d["apps"]["acme/pick"]["versions"]["0.1.0"].update(signed_by="not a login"), "signed_by must be"),
        (lambda d: d["apps"]["acme/pick"]["versions"]["0.1.0"].update(signed_by=7), "signed_by must be a string"),
        (lambda d: d["apps"]["acme/pick"]["versions"]["0.1.0"].update(mrbot_url="https://x/y z.mrbot"), "whitespace"),
        (lambda d: d["apps"]["acme/pick"]["versions"]["0.1.0"].update(mrbot_url=RELEASE_URL + "?x=1"), "query string"),
        (
            lambda d: d["apps"]["acme/pick"]["versions"]["0.1.0"].update(mrbot_url=RELEASE_URL[:-6] + ".tar.gz"),
            "must point at a .mrbot",
        ),
        (
            lambda d: d["apps"]["acme/pick"]["versions"]["0.1.0"].update(sig_url=RELEASE_URL),
            "must point at a .mrbot.sig",
        ),
        (lambda d: d["apps"].update({"ACME/pick": _app()}), "collides with"),
        (lambda d: d["apps"]["acme/pick"].update(versions={"1.0.0\n": _version()}, latest="1.0.0\n"), "bad version"),
        (
            lambda d: d["apps"]["acme/pick"]["versions"]["0.1.0"].update(mrbot_url="https://[::1/x.mrbot"),
            "not a valid URL",
        ),
        (
            lambda d: d["apps"]["acme/pick"]["versions"]["0.1.0"].update(
                mrbot_url=RELEASE_URL.replace("acme", "Kcme"),  # KELVIN SIGN lookalike for "k"
            ),
            "ASCII",
        ),
        (lambda d: d["apps"]["acme/pick"].update(versions={}), "has no versions"),
        (lambda d: d["apps"]["acme/pick"].update(robots="hf_so101_follower"), "robots must be a list"),
        (lambda d: d["apps"]["acme/pick"]["versions"].update({"1.0 beta": _version()}), "bad version string"),
        (lambda d: d["apps"]["acme/pick"]["versions"].update({V65: _version()}), "bad version string"),
        (lambda d: d.update(apps=[]), "'apps' must be an object"),
    ],
)
def test_rejects_malformed_catalogs(mutate, match: str) -> None:
    data = _catalog_dict(**{"acme/pick": _app()})
    mutate(data)
    with pytest.raises(CatalogError, match=match):
        Catalog.from_dict(data)


def test_a_version_of_64_characters_is_read() -> None:
    assert len(V64) == 64 and len(V65) == 65
    data = _catalog_dict(**{"acme/pick": _app(latest=V64, versions={V64: _version(remix_of=f"acme/pick@{V64}")})})
    entry = Catalog.from_dict(data).get("acme/pick").versions[V64]  # type: ignore[union-attr]
    assert entry.remix_of == f"acme/pick@{V64}"


def test_rejects_non_json_and_non_object_roots() -> None:
    with pytest.raises(CatalogError, match="not valid JSON"):
        Catalog.from_json("{nope")
    with pytest.raises(CatalogError, match="root must be an object"):
        Catalog.from_json("[]")


def test_pick_latest_prefers_stable_over_prerelease() -> None:
    assert pick_latest({"0.1.0": 1, "0.2.0a1": 1}) == "0.1.0"
    assert pick_latest({"0.1.0": 1, "0.2.0": 1, "0.10.0": 1}) == "0.10.0"
    assert pick_latest({"0.2.0a1": 1, "0.1.0rc1": 1}) == "0.2.0a1"
    assert pick_latest({}) is None


def _manifest(name: str = "pick", version: str = "0.1.0", robots: list[str] | None = None) -> Manifest:
    return Manifest(
        name=name, version=version, description="Pick things up",
        compat=Compat(robots=robots or ["hf_so101_follower"], monorobot=">=0.1.0"),
    )


def _asset(version: str) -> str:
    return f"https://github.com/acme/pick/releases/download/v{version}/pick-{version}.mrbot"


def test_upsert_adds_entry_and_tracks_latest() -> None:
    catalog = Catalog.empty()
    common = dict(
        handle="acme", repo_url="https://github.com/acme/pick", sha256=SHA, size=10, sig_url=None, published_at="t1",
    )
    catalog.upsert_version(_manifest(version="0.1.0"), mrbot_url=_asset("0.1.0"), **common)
    catalog.upsert_version(_manifest(version="0.2.0"), mrbot_url=_asset("0.2.0"), **common)
    entry = catalog.get("acme/pick")
    assert entry is not None
    assert entry.latest == "0.2.0"
    assert set(entry.versions) == {"0.1.0", "0.2.0"}

    # An older or pre-release version doesn't steal `latest`.
    catalog.upsert_version(_manifest(version="0.1.5"), mrbot_url=_asset("0.1.5"), **common)
    catalog.upsert_version(_manifest(version="0.3.0b1"), mrbot_url=_asset("0.3.0b1"), **common)
    assert entry.latest == "0.2.0"

    # Description / robots follow the newest push.
    catalog.upsert_version(
        _manifest(version="1.0.0", robots=["i2rt_yam_pro_follower"]), mrbot_url=_asset("1.0.0"), **common,
    )
    assert entry.robots == ["i2rt_yam_pro_follower"]
    assert entry.latest == "1.0.0"
    assert catalog.updated == ""  # push never touches it (would conflict every concurrent PR)
    Catalog.from_json(catalog.to_json())


def test_upsert_reuses_entry_when_handle_case_differs() -> None:
    catalog = Catalog.empty()
    common = dict(repo_url="https://github.com/acme/pick", sha256=SHA, size=10, sig_url=None, published_at="t1")
    catalog.upsert_version(_manifest(version="0.1.0"), handle="Acme", mrbot_url=_asset("0.1.0"), **common)
    catalog.upsert_version(_manifest(version="0.2.0"), handle="acme", mrbot_url=_asset("0.2.0"), **common)
    assert list(catalog.apps) == ["Acme/pick"]
    assert catalog.get("ACME/pick") is catalog.apps["Acme/pick"]
    assert catalog.get("acme/other") is None


def test_build_metadata_never_orders_versions() -> None:
    from monorobot.packaging.install import parse_release

    assert parse_release("1.0.0+build.5") == ((1, 0, 0), False)
    assert pick_latest({"1.0.0+build.5": 1, "1.0.1": 1}) == "1.0.1"


def test_search_matches_key_description_and_robots() -> None:
    catalog = Catalog.from_dict(_catalog_dict(**{
        "acme/pick": _app(description="Pick cubes"),
        "zed/stack": _app(description="Stack blocks", robots=["i2rt_yam_pro_follower"]),
    }))
    assert [e.key for e in catalog.search("")] == ["acme/pick", "zed/stack"]
    assert [e.key for e in catalog.search("CUBES")] == ["acme/pick"]
    assert [e.key for e in catalog.search("zed")] == ["zed/stack"]
    assert [e.key for e in catalog.search("yam")] == ["zed/stack"]
    assert [e.key for e in catalog.search("", robot="hf_so101_follower")] == ["acme/pick"]
    assert catalog.search("nothing-here") == []


def _serve_catalog(server, data: dict) -> str:
    (server.root / "catalog.json").write_text(json.dumps(data), encoding="utf-8")
    return f"{server.url}/catalog.json"


def test_load_catalog_fetches_then_uses_cache(local_server, tmp_path: Path) -> None:  # noqa: F811
    url = _serve_catalog(local_server, _catalog_dict(**{"acme/pick": _app()}))
    cache = tmp_path / "cache"

    first = load_catalog(url=url, cache_dir=cache)
    assert first.source == "network"
    assert first.catalog.get("acme/pick") is not None
    assert (cache / "catalog.json").is_file()
    assert len(local_server.requests) == 1

    second = load_catalog(url=url, cache_dir=cache)
    assert second.source == "cache"
    assert len(local_server.requests) == 1  # no network

    # refresh sends a conditional GET: the 304 keeps "cache" but costs one more request
    third = load_catalog(url=url, cache_dir=cache, refresh=True)
    assert third.source == "cache"
    assert len(local_server.requests) == 2
    assert "If-None-Match" in local_server.requests[-1][1]


def test_load_catalog_expired_cache_refetches_changed_content(local_server, tmp_path: Path) -> None:  # noqa: F811
    url = _serve_catalog(local_server, _catalog_dict(**{"acme/pick": _app()}))
    cache = tmp_path / "cache"
    load_catalog(url=url, cache_dir=cache)
    _serve_catalog(local_server, _catalog_dict(**{"acme/pick": _app(), "zed/stack": _app()}))

    loaded = load_catalog(url=url, cache_dir=cache, max_age_s=0)
    assert loaded.source == "network"
    assert loaded.catalog.get("zed/stack") is not None


def test_load_catalog_falls_back_to_stale_cache_when_offline(local_server, tmp_path: Path) -> None:  # noqa: F811
    url = _serve_catalog(local_server, _catalog_dict(**{"acme/pick": _app()}))
    cache = tmp_path / "cache"
    load_catalog(url=url, cache_dir=cache)
    local_server.stop()

    loaded = load_catalog(url=url, cache_dir=cache, refresh=True)
    assert loaded.source == "stale-cache"
    assert loaded.catalog.get("acme/pick") is not None


def test_load_catalog_reports_when_its_copy_was_fetched(local_server, tmp_path: Path) -> None:  # noqa: F811
    url = _serve_catalog(local_server, _catalog_dict(**{"acme/pick": _app()}))
    cache = tmp_path / "cache"
    before = time.time()
    fetched = load_catalog(url=url, cache_dir=cache)
    assert fetched.source == "network"
    assert before <= fetched.fetched_at <= time.time()

    cached = load_catalog(url=url, cache_dir=cache)
    assert cached.source == "cache"
    assert cached.fetched_at == pytest.approx(fetched.fetched_at)

    local_server.stop()
    stale = load_catalog(url=url, cache_dir=cache, refresh=True)
    assert stale.source == "stale-cache"
    assert stale.fetched_at == pytest.approx(fetched.fetched_at)   # the age of what is shown, not of this call


def _closed_port() -> int:
    import socket

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_load_catalog_without_cache_and_offline_raises(tmp_path: Path) -> None:
    with pytest.raises(CatalogError, match="cannot reach the catalog"):
        load_catalog(url=f"http://127.0.0.1:{_closed_port()}/catalog.json", cache_dir=tmp_path / "cache")


def test_load_catalog_404_is_a_hard_error_even_with_a_cache(local_server, tmp_path: Path) -> None:  # noqa: F811
    url = _serve_catalog(local_server, _catalog_dict(**{"acme/pick": _app()}))
    cache = tmp_path / "cache"
    load_catalog(url=url, cache_dir=cache)
    (local_server.root / "catalog.json").unlink()
    with pytest.raises(StoreUnavailable, match="no catalog at .* 404"):
        load_catalog(url=url, cache_dir=cache, refresh=True)


def test_load_catalog_invalid_payload_is_not_cached(local_server, tmp_path: Path) -> None:  # noqa: F811
    (local_server.root / "catalog.json").write_text("{bad json", encoding="utf-8")
    cache = tmp_path / "cache"
    with pytest.raises(CatalogError, match="not valid JSON"):
        load_catalog(url=f"{local_server.url}/catalog.json", cache_dir=cache)
    assert not (cache / "catalog.json").exists()


def test_load_catalog_cache_is_keyed_by_url(local_server, tmp_path: Path) -> None:  # noqa: F811
    url_a = _serve_catalog(local_server, _catalog_dict(**{"acme/pick": _app()}))
    cache = tmp_path / "cache"
    load_catalog(url=url_a, cache_dir=cache)
    (local_server.root / "other.json").write_text(json.dumps(_catalog_dict()), encoding="utf-8")
    loaded = load_catalog(url=f"{local_server.url}/other.json", cache_dir=cache)
    assert loaded.source == "network"
    assert loaded.catalog.apps == {}


def test_unknown_fields_survive_a_rewrite_at_every_level() -> None:
    """A newer monorobot's fields are written back as they were, so an older CLI's catalog PR can't erase them."""
    version = _version(also_uses=[{"robot": "hf_so101_leader"}], future={"nested": {"x": 1}})
    data = _catalog_dict(**{"acme/pick": _app(versions={"0.1.0": version}, icon_url="https://x/icon.png")})
    data["stats_url"] = "https://x/stats.json"
    catalog = Catalog.from_dict(data)

    catalog.upsert_version(
        _manifest(version="0.2.0"), handle="acme", repo_url="https://github.com/acme/pick",
        mrbot_url=_asset("0.2.0"), sha256=SHA, size=1, sig_url=None, published_at="t",
    )
    out = json.loads(catalog.to_json())
    assert out["stats_url"] == "https://x/stats.json"
    assert out["apps"]["acme/pick"]["icon_url"] == "https://x/icon.png"
    old = out["apps"]["acme/pick"]["versions"]["0.1.0"]
    assert old["also_uses"] == [{"robot": "hf_so101_leader"}]
    assert old["future"] == {"nested": {"x": 1}}
    # Known fields first, in their usual order, then the others in the order they were written.
    # (This listing has no signed_by, and a rewrite leaves it out as it was.)
    assert list(old)[:6] == ["mrbot_url", "sha256", "size", "sig_url", "monorobot", "published_at"]
    assert list(old)[6:] == ["also_uses", "future"]
    new = out["apps"]["acme/pick"]["versions"]["0.2.0"]
    assert list(new)[:7] == ["mrbot_url", "sha256", "size", "sig_url", "signed_by", "monorobot", "published_at"]
    assert list(out)[-1] == "stats_url"
    assert Catalog.from_json(catalog.to_json()).to_json() == catalog.to_json()


def test_the_starter_pick_is_read_and_survives_a_new_version() -> None:
    """``pick`` is set by hand in the catalog repo, so a later push of the app keeps it."""
    catalog = Catalog.from_dict(_catalog_dict(**{"acme/pick": _app(pick="starter"), "zed/app": _app()}))
    assert catalog.get("acme/pick").pick == "starter"  # type: ignore[union-attr]
    assert catalog.get("zed/app").pick is None  # type: ignore[union-attr]

    catalog.upsert_version(
        _manifest(version="0.2.0"), handle="acme", repo_url="https://github.com/acme/pick",
        mrbot_url=_asset("0.2.0"), sha256=SHA, size=1, sig_url=None, published_at="t",
    )
    out = json.loads(catalog.to_json())
    assert out["apps"]["acme/pick"]["pick"] == "starter"
    assert "pick" not in out["apps"]["zed/app"]
    assert Catalog.from_json(catalog.to_json()).get("acme/pick").pick == "starter"  # type: ignore[union-attr]


@pytest.mark.parametrize(
    "value", ["featured", "Starter", "starter ", "", True, 1, ["starter"], {"starter": True}, None],
)
def test_a_pick_this_monorobot_does_not_know_reads_as_none_and_is_kept(value: object) -> None:
    catalog = Catalog.from_dict(_catalog_dict(**{"acme/pick": _app(pick=value)}))
    assert catalog.get("acme/pick").pick is None  # type: ignore[union-attr]
    # Kept as written, like any field a newer monorobot added.
    assert json.loads(catalog.to_json())["apps"]["acme/pick"]["pick"] == value


def test_an_entry_without_declared_fields_round_trips_unchanged() -> None:
    """Old entries gain nothing on a rewrite, so relisting another version leaves them out of the diff."""
    text = Catalog.from_dict(_catalog_dict(**{"acme/pick": _app()})).to_json()
    catalog = Catalog.from_json(text)
    assert catalog.to_json() == text
    v = catalog.get("acme/pick").versions["0.1.0"]  # type: ignore[union-attr]
    assert v.permissions is None and v.devices is None and v.weights_download is None


def _declaring_manifest(version: str = "0.1.0") -> Manifest:
    from monorobot.packaging.manifest import Devices, Permissions, WeightEntry

    manifest = _manifest(version=version)
    manifest.permissions = Permissions(network=True, filesystem_write=["~/datasets"], gpu="optional")
    manifest.devices = Devices(required=["camera"])
    manifest.weights = [
        WeightEntry(path="weights/a.pt", size=3_000, sha256="b" * 64,
                    url="https://huggingface.co/acme/pick/resolve/" + "c" * 40 + "/a.pt"),
        WeightEntry(path="weights/b.pt", size=5, sha256="d" * 64),   # bundled: part of the package size
    ]
    return manifest


def test_upsert_records_what_the_manifest_declares() -> None:
    catalog = Catalog.empty()
    catalog.upsert_version(
        _declaring_manifest(), handle="acme", repo_url="https://github.com/acme/pick",
        mrbot_url=_asset("0.1.0"), sha256=SHA, size=10, sig_url=None, published_at="t",
    )
    raw = json.loads(catalog.to_json())["apps"]["acme/pick"]["versions"]["0.1.0"]
    assert raw["permissions"] == {"network": True, "filesystem_write": ["~/datasets"], "gpu": "optional"}
    assert raw["devices"] == {"required": ["camera"], "optional": []}
    assert raw["weights_download"] == {"files": 1, "size": 3_000}

    v = Catalog.from_json(catalog.to_json()).get("acme/pick").versions["0.1.0"]  # type: ignore[union-attr]
    assert v.permissions is not None and v.permissions.network is True and v.permissions.gpu == "optional"
    assert v.devices is not None and v.devices.required == ["camera"]
    assert v.weights_download is not None and (v.weights_download.files, v.weights_download.size) == (1, 3_000)

    # Nothing referenced on Hugging Face: no weights line, but permissions and devices are always recorded.
    catalog.upsert_version(
        _manifest(version="0.2.0"), handle="acme", repo_url="https://github.com/acme/pick",
        mrbot_url=_asset("0.2.0"), sha256=SHA, size=10, sig_url=None, published_at="t",
    )
    plain = json.loads(catalog.to_json())["apps"]["acme/pick"]["versions"]["0.2.0"]
    assert plain["permissions"] == {"network": False, "filesystem_write": [], "gpu": "no"}
    assert "weights_download" not in plain


@pytest.mark.parametrize(
    "listed",
    [
        {},                                                               # listed before the store recorded them
        {"also_uses": ["x"]},                                             # by a newer monorobot
        {"permissions": {"network": False, "filesystem_write": [], "gpu": "no", "camera_raw": True}},
    ],
)
def test_relisting_the_same_package_leaves_its_entry_unchanged(listed: dict) -> None:
    """A listed version never changes (the catalog's checks refuse it), so relisting it opens no catalog PR."""
    version = _version(url=_asset("0.1.0"), size=10, published_at="t", **listed)
    catalog = Catalog.from_dict(_catalog_dict(**{"acme/pick": _app(versions={"0.1.0": version})}))
    before = catalog.to_json()
    catalog.upsert_version(
        _declaring_manifest(), handle="acme", repo_url="https://github.com/acme/pick",
        mrbot_url=_asset("0.1.0"), sha256=SHA, size=10, sig_url=None, published_at="t",
    )
    assert catalog.to_json() == before
    assert catalog.get("acme/pick").versions["0.1.0"].extra == listed  # type: ignore[union-attr]


@pytest.mark.parametrize(
    "later",
    [
        "2026-10-05T00:00:01+00:00",    # a push a second later: push gives the time of each push
        "2026-10-05T00:00:00Z",         # make public: the release's time, as GitHub writes it
        "",                             # a release that carries no time
    ],
)
def test_relisting_the_same_package_later_keeps_when_it_was_listed(later: str) -> None:
    """``published_at`` is a listed field too, so a relist at another time still changes nothing."""
    version = _version(url=_asset("0.1.0"), size=10, private=True)
    catalog = Catalog.from_dict(_catalog_dict(**{"acme/pick": _app(versions={"0.1.0": version})}))
    before = catalog.to_json()
    catalog.upsert_version(
        _manifest(), handle="acme", repo_url="https://github.com/acme/pick",
        mrbot_url=_asset("0.1.0"), sha256=SHA, size=10, sig_url=None, published_at=later,
    )
    assert catalog.to_json() == before
    assert catalog.get("acme/pick").versions["0.1.0"].published_at == version["published_at"]  # type: ignore[union-attr]


def test_relisting_a_version_with_another_package_records_only_its_own_fields() -> None:
    data = _catalog_dict(**{"acme/pick": _app(versions={"0.1.0": _version(url=_asset("0.1.0"), also_uses=["x"])})})
    catalog = Catalog.from_dict(data)
    # Another package under the same version number: the old one's fields describe something else.
    catalog.upsert_version(
        _manifest(), handle="acme", repo_url="https://github.com/acme/pick",
        mrbot_url=_asset("0.1.0"), sha256="f" * 64, size=10, sig_url=None, published_at="t3",
    )
    v = catalog.get("acme/pick").versions["0.1.0"]  # type: ignore[union-attr]
    assert v.extra["also_uses"] == [] and v.also_uses == []
    assert v.permissions is not None and v.permissions.network is False
    assert v.published_at == "t3"       # and this listing's time


@pytest.mark.parametrize(
    "bad",
    [
        {"permissions": "everything"},
        {"permissions": {"network": "yes"}},
        {"permissions": {"gpu": "lots"}},
        {"devices": ["camera"]},
        {"weights_download": {"files": -1, "size": 3}},
        {"weights_download": {"files": True, "size": 3}},
        {"also_uses": "leader"},
        {"also_uses": ["x"]},
        {"also_uses": [{"name": "leader", "type": "hf_so101_leader"}]},
        {"also_uses": [{"name": "Leader", "type": "hf_so101_leader", "required": True}]},
        {"also_uses": [{"name": "a", "type": "x", "required": True}, {"name": "b", "type": "y", "required": True}]},
        {"notes": 7},
        {"notes": "n" * 501},
        {"remix_of": "teleop"},
        {"remix_of": "acme/pick@1." + "0" * 63},   # a version over 64 characters
        {"private": "yes"},
        {"media": ["icon.png"]},
        {"media": {"icon": "../icon.png", "screenshots": []}},
        {"media": {"icon": None, "screenshots": "screenshot-1.png"}},
        {"media": {"icon": None, "screenshots": [f"screenshot-{i}.png" for i in range(6)]}},
    ],
)
def test_unreadable_declared_fields_hide_without_breaking_the_catalog(bad: dict) -> None:
    """They are only shown before a download, so a bad value must not take the whole store down."""
    data = _catalog_dict(**{"acme/pick": _app(versions={"0.1.0": _version(**bad)})})
    catalog = Catalog.from_dict(data)
    v = catalog.get("acme/pick").versions["0.1.0"]  # type: ignore[union-attr]
    key = next(iter(bad))
    assert getattr(v, key) is None
    assert json.loads(catalog.to_json())["apps"]["acme/pick"]["versions"]["0.1.0"][key] == bad[key]


def _listed(version: dict):
    catalog = Catalog.from_dict(_catalog_dict(**{"acme/pick": _app(versions={"0.1.0": version})}))
    return catalog.apps["acme/pick"].versions["0.1.0"]


def test_new_version_fields_are_none_when_the_listing_lacks_them() -> None:
    v = _listed(_version())
    assert (v.also_uses, v.notes, v.remix_of, v.private, v.media) == (None, None, None, None, None)


def test_new_version_fields_read_from_the_listing() -> None:
    from monorobot.packaging.manifest import AlsoUses
    from monorobot.store.catalog import StoreMedia

    version = _version(
        also_uses=[{"name": "leader", "type": "hf_so101_leader", "required": True}],
        notes="Waves both ways.", remix_of="convex-robotics/wave-hello@0.1.0", private=True,
        media={"icon": "icon.png", "screenshots": ["screenshot-1.png", "screenshot-2.png"]},
    )
    v = _listed(version)
    assert v.also_uses == [AlsoUses(name="leader", type="hf_so101_leader", required=True)]
    assert v.notes == "Waves both ways."
    assert v.remix_of == "convex-robotics/wave-hello@0.1.0"
    assert v.private is True
    assert v.media == StoreMedia(icon="icon.png", screenshots=("screenshot-1.png", "screenshot-2.png"))
    no_icon = _version(media={"icon": None, "screenshots": []}, also_uses=[], private=False)
    w = _listed(no_icon)
    assert (w.media, w.also_uses, w.private) == (StoreMedia(icon=None, screenshots=()), [], False)


def test_declared_fields_carry_the_second_robot_notes_and_remix() -> None:
    from monorobot.packaging.manifest import AlsoUses
    from monorobot.store.catalog import declared_fields

    plain = declared_fields(_manifest())
    assert plain == {
        "permissions": {"network": False, "filesystem_write": [], "gpu": "no"},
        "devices": {"required": [], "optional": []},
        "also_uses": [],
        "cameras": [],
        "api_keys": [],
    }
    manifest = _manifest()
    manifest.schema = "monorobot/1.2"
    manifest.also_uses = [AlsoUses(name="leader", type="hf_so101_leader", required=False)]
    manifest.whats_new = "First version."
    manifest.remix_of = "convex-robotics/teleop@0.1.0"
    out = declared_fields(manifest)
    assert list(out) == ["permissions", "devices", "also_uses", "cameras", "api_keys", "notes", "remix_of"]
    assert out["also_uses"] == [{"name": "leader", "type": "hf_so101_leader", "required": False}]
    assert out["notes"] == "First version." and out["remix_of"] == "convex-robotics/teleop@0.1.0"

    catalog = Catalog.empty()
    catalog.upsert_version(
        manifest, handle="acme", repo_url="https://github.com/acme/pick",
        mrbot_url=_asset("0.1.0"), sha256=SHA, size=10, sig_url=None, published_at="t",
    )
    v = Catalog.from_json(catalog.to_json()).get("acme/pick").versions["0.1.0"]  # type: ignore[union-attr]
    assert v.also_uses == manifest.also_uses and v.notes == "First version."
    assert v.remix_of == "convex-robotics/teleop@0.1.0" and v.private is None


def test_load_catalog_falls_back_to_the_cache_when_the_reply_is_too_big(
    local_server, tmp_path: Path, monkeypatch,  # noqa: F811
) -> None:
    import functools

    url = _serve_catalog(local_server, _catalog_dict(**{"acme/pick": _app()}))
    cache = tmp_path / "cache"
    load_catalog(url=url, cache_dir=cache)
    monkeypatch.setattr(catalog_mod, "request", functools.partial(catalog_mod.request, max_bytes=10))
    _serve_catalog(local_server, _catalog_dict(**{"acme/pick": _app(), "zed/stack": _app()}))

    stale = load_catalog(url=url, cache_dir=cache, refresh=True)
    assert stale.source == "stale-cache"
    assert stale.catalog.get("zed/stack") is None
    with pytest.raises(CatalogError, match="catalog fetch failed: .*exceeds 10 bytes"):
        load_catalog(url=url, cache_dir=tmp_path / "empty")


def test_cached_catalog_reads_any_age_without_the_network(local_server, tmp_path: Path) -> None:  # noqa: F811
    url = _serve_catalog(local_server, _catalog_dict(**{"acme/pick": _app()}))
    cache = tmp_path / "cache"
    assert cached_catalog(url=url, cache_dir=cache) is None
    fetched = load_catalog(url=url, cache_dir=cache)
    local_server.stop()

    meta = json.loads((cache / "catalog.meta.json").read_text())
    (cache / "catalog.meta.json").write_text(json.dumps({**meta, "fetched_at": meta["fetched_at"] - 86400}))
    old = cached_catalog(url=url, cache_dir=cache)
    assert old is not None
    assert old.source == "cache"
    assert old.fetched_at == pytest.approx(fetched.fetched_at - 86400)
    assert old.catalog.get("acme/pick") is not None

    assert cached_catalog(url=f"{local_server.url}/other.json", cache_dir=cache) is None   # another catalog
    (cache / "catalog.json").write_text("{broken", encoding="utf-8")
    assert cached_catalog(url=url, cache_dir=cache) is None

"""The store catalog: the ``monorobot-catalog/1.0`` document the hosted store answers on ``GET /v1/catalog``,
listing every published app, plus its on-disk cache.

Makers write the text it carries, so parsing is strict. Fields this monorobot doesn't know are kept as they are.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
import urllib.parse
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, TypeVar

from monorobot.packaging.hashing import SHA256_HEX_RE
from monorobot.packaging.install import parse_release
from monorobot.packaging.manifest import (
    APP_NAME_PATTERN,
    VERSION_PATTERN,
    AlsoUses,
    ApiKeySlot,
    CameraRole,
    Devices,
    Manifest,
    ManifestError,
    Permissions,
    also_uses_from_list,
    api_key_slots_from_list,
    cameras_from_list,
    check_remix_of,
    check_whats_new,
    declared_cameras,
)
from monorobot.paths import cache_root, ensure_private_dir
from monorobot.store.errors import (
    CatalogError,
    NetworkError,
    NotFoundError,
    StoreError,
    StoreOff,
    StoreUnavailable,
)
from monorobot.store.http import HTTPResult, request
from monorobot.store.ref import HANDLE_PATTERN
from monorobot.store.storeapi import store_catalog_url, store_off_words

log = logging.getLogger("monorobot.store")

CATALOG_SCHEMA = "monorobot-catalog/1.0"
CATALOG_FILENAME = "catalog.json"
META_FILENAME = "catalog.meta.json"
DEFAULT_MAX_AGE_S = 10 * 60
# An app-level catalog field the store sets by hand.
STARTER_PICK = "starter"
PICKS = (STARTER_PICK,)

_KEY_RE = re.compile(rf"^(?P<handle>{HANDLE_PATTERN})/(?P<app>{APP_NAME_PATTERN})$")
HANDLE_RE = re.compile(rf"^{HANDLE_PATTERN}$")
VERSION_RE = re.compile(rf"^{VERSION_PATTERN}$")

# The fields each level is parsed into. Anything else is kept in `extra`, in its order.
_ROOT_FIELDS = ("schema", "updated", "apps")
_APP_FIELDS = ("description", "robots", "repo", "latest", "versions")
_VERSION_FIELDS = ("mrbot_url", "sha256", "size", "sig_url", "signed_by", "monorobot", "published_at")


class _Absent:
    """A version's ``signed_by`` was missing from the catalog: written back missing."""

    def __repr__(self) -> str:
        return "ABSENT"


ABSENT: Any = _Absent()


@dataclass(frozen=True)
class SignerAsRead:
    """A version's ``signed_by`` as the catalog had it (``""``, null or ``ABSENT``), and the login it got."""

    raw: Any
    filled: str

_T = TypeVar("_T")


def catalog_url() -> str:
    """The store's ``/v1/catalog``. ``StoreOff`` when the store is off."""
    url = store_catalog_url()
    if url is None:
        raise StoreOff(store_off_words())
    return url


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise CatalogError(f"catalog: {msg}")


def _str(m: Mapping[str, Any], key: str, ctx: str, *, default: str | None = "") -> str:
    value = m.get(key, default)
    if value is None and default is None:
        return ""
    _require(isinstance(value, str), f"{ctx}.{key} must be a string")
    return value


def _url(value: Any, ctx: str, *, suffix: str) -> str:
    clean = isinstance(value, str) and value.isascii() and not any(ch.isspace() for ch in value)
    _require(clean, f"{ctx} must be an ASCII URL without whitespace")
    try:
        parts = urllib.parse.urlsplit(value)
    except ValueError as exc:
        raise CatalogError(f"catalog: {ctx} is not a valid URL ({exc})") from exc
    _require(parts.scheme in ("https", "http") and bool(parts.netloc), f"{ctx} must be an http(s) URL")
    _require(not parts.query and not parts.fragment, f"{ctx} must not carry a query string or fragment")
    _require(parts.path.endswith(suffix), f"{ctx} must point at a {suffix} file")
    return value


def _unknown(data: Mapping[str, Any], known: tuple[str, ...]) -> dict[str, Any]:
    return {str(k): v for k, v in data.items() if k not in known}


def _with_extra(known: dict[str, Any], extra: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(known)
    for key, value in extra.items():
        out.setdefault(key, value)
    return out


def _declared(value: Any, parse: Callable[[Any], _T]) -> _T | None:
    """A field push copied from the manifest, or None when absent or unreadable.

    These are shown before a download and never trusted, so a bad value hides the line
    instead of breaking the catalog.
    """
    if value is None:
        return None
    try:
        return parse(value)
    except (ManifestError, TypeError, ValueError):
        return None


@dataclass(frozen=True)
class WeightsDownload:
    """Weights the app references on Hugging Face, which install downloads on top of the package."""

    files: int
    size: int

    @classmethod
    def from_dict(cls, data: Any) -> WeightsDownload:
        if not isinstance(data, Mapping):
            raise ValueError("weights_download must be an object")

        def count(value: Any) -> int:
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError("weights_download needs non-negative ints")
            return value

        return cls(files=count(data.get("files")), size=count(data.get("size")))


_MEDIA_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
MAX_SCREENSHOTS = 5


@dataclass(frozen=True)
class StoreMedia:
    """The store images a version's release carries, by release asset name."""

    icon: str | None
    screenshots: tuple[str, ...]

    @classmethod
    def from_dict(cls, data: Any) -> StoreMedia:
        if not isinstance(data, Mapping):
            raise ValueError("media must be an object")

        def name(value: Any) -> str:
            if not isinstance(value, str) or not _MEDIA_NAME_RE.fullmatch(value):
                raise ValueError("media names must be release asset names")
            return value

        icon = data.get("icon")
        shots = data.get("screenshots", [])
        if not isinstance(shots, list) or len(shots) > MAX_SCREENSHOTS:
            raise ValueError(f"media.screenshots must be a list of at most {MAX_SCREENSHOTS} names")
        return cls(icon=None if icon is None else name(icon), screenshots=tuple(name(s) for s in shots))


def _flag(value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError("expected true or false")
    return value


def declared_fields(manifest: Manifest) -> dict[str, Any]:
    """What push copies from the manifest into a version's entry, so the store can show it before a download."""
    out: dict[str, Any] = {
        "permissions": asdict(manifest.permissions),
        "devices": asdict(manifest.devices),
    }
    remote = manifest.remote_weights
    if remote:
        out["weights_download"] = {"files": len(remote), "size": sum(w.size for w in remote)}
    # Always written, so `[]` (no second robot) can be told apart from a listing that predates the field.
    out["also_uses"] = [peer.to_dict() for peer in manifest.also_uses]
    # `[]` is an app with no camera roles. Left out when the package doesn't say.
    cameras = declared_cameras(manifest)
    if cameras is not None:
        out["cameras"] = [camera.to_dict() for camera in cameras]
    # Always written too: `[]` is an app that asks for no API key.
    out["api_keys"] = [slot.to_dict() for slot in manifest.api_keys]
    if manifest.whats_new:
        out["notes"] = manifest.whats_new
    if manifest.remix_of:
        out["remix_of"] = manifest.remix_of
    return out


@dataclass
class VersionEntry:
    version: str
    mrbot_url: str
    sha256: str
    size: int
    sig_url: str | None = None
    monorobot: str = ""
    published_at: str = ""
    # GitHub login whose key signed the release: the publisher for a personal app, the member who pushed
    # for an organization's. Read from a catalog with none, it is the handle.
    signed_by: str = ""
    # Every other field, kept as written: what the manifest declares and anything a newer monorobot added.
    extra: dict[str, Any] = field(default_factory=dict)
    # `signed_by` exactly as the catalog had it, written back by `to_dict` so a rewrite never changes
    # a listing it doesn't act on. None for a version made here.
    signed_by_as_read: SignerAsRead | None = field(default=None, compare=False, repr=False)

    def to_dict(self) -> dict[str, Any]:
        read = self.signed_by_as_read
        signed_by: Any = read.raw if read is not None and read.filled == self.signed_by else self.signed_by
        known = {
            "mrbot_url": self.mrbot_url,
            "sha256": self.sha256,
            "size": self.size,
            "sig_url": self.sig_url,
            "signed_by": signed_by,
            "monorobot": self.monorobot,
            "published_at": self.published_at,
        }
        if signed_by is ABSENT:
            del known["signed_by"]
        return _with_extra(known, self.extra)

    @property
    def permissions(self) -> Permissions | None:
        return _declared(self.extra.get("permissions"), Permissions.from_dict)

    @property
    def devices(self) -> Devices | None:
        return _declared(self.extra.get("devices"), Devices.from_dict)

    @property
    def weights_download(self) -> WeightsDownload | None:
        return _declared(self.extra.get("weights_download"), WeightsDownload.from_dict)

    @property
    def also_uses(self) -> list[AlsoUses] | None:
        """The second robot the app drives (``[]``: none; None: the listing doesn't say)."""
        return _declared(self.extra.get("also_uses"), also_uses_from_list)

    @property
    def cameras(self) -> list[CameraRole] | None:
        """The app's camera roles (``[]``: none; None: the listing doesn't say)."""
        return _declared(self.extra.get("cameras"), cameras_from_list)

    @property
    def api_keys(self) -> list[ApiKeySlot] | None:
        """The API keys the app asks for (``[]``: none; None: the listing doesn't say)."""
        return _declared(self.extra.get("api_keys"), api_key_slots_from_list)

    @property
    def notes(self) -> str | None:
        """The manifest's ``whats_new`` for this version."""
        return _declared(self.extra.get("notes"), check_whats_new)

    @property
    def remix_of(self) -> str | None:
        return _declared(self.extra.get("remix_of"), check_remix_of)

    @property
    def private(self) -> bool | None:
        return _declared(self.extra.get("private"), _flag)

    @property
    def media(self) -> StoreMedia | None:
        return _declared(self.extra.get("media"), StoreMedia.from_dict)

    @classmethod
    def from_dict(cls, version: str, data: Any, ctx: str, *, handle: str = "") -> VersionEntry:
        _require(isinstance(data, Mapping), f"{ctx} must be an object")
        _require(bool(VERSION_RE.fullmatch(version)), f"{ctx}: bad version string {version!r}")
        sha = _str(data, "sha256", ctx).lower()
        _require(bool(SHA256_HEX_RE.fullmatch(sha)), f"{ctx}.sha256 must be 64 hex chars")
        size = data.get("size")
        size_ok = isinstance(size, int) and not isinstance(size, bool) and size >= 0
        _require(size_ok, f"{ctx}.size must be a non-negative int")
        sig_raw = data.get("sig_url")
        sig_url = _url(sig_raw, f"{ctx}.sig_url", suffix=".mrbot.sig") if sig_raw not in (None, "") else None
        as_read = data.get("signed_by", ABSENT)
        signed_by = _str(data, "signed_by", ctx, default=None) or handle
        _require(
            not signed_by or bool(HANDLE_RE.fullmatch(signed_by)),
            f"{ctx}.signed_by must be a GitHub login",
        )
        return cls(
            version=version,
            mrbot_url=_url(data.get("mrbot_url"), f"{ctx}.mrbot_url", suffix=".mrbot"),
            sha256=sha,
            size=size,
            sig_url=sig_url,
            monorobot=_str(data, "monorobot", ctx),
            published_at=_str(data, "published_at", ctx),
            signed_by=signed_by,
            extra=_unknown(data, _VERSION_FIELDS),
            signed_by_as_read=SignerAsRead(raw=as_read, filled=signed_by),
        )

    @property
    def signed(self) -> bool:
        return self.sig_url is not None


def version_sort_key(version: str) -> tuple[int, tuple[int, ...]]:
    release, prerelease = parse_release(version)
    return (0 if prerelease else 1, release)


def pick_latest(versions: Mapping[str, Any]) -> str | None:
    """Highest stable version; falls back to the highest pre-release."""
    if not versions:
        return None
    return max(versions, key=version_sort_key)


@dataclass
class AppEntry:
    handle: str
    name: str
    description: str = ""
    robots: list[str] = field(default_factory=list)
    repo: str = ""
    latest: str = ""
    versions: dict[str, VersionEntry] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def key(self) -> str:
        return f"{self.handle}/{self.name}"

    @property
    def pick(self) -> str | None:
        value = self.extra.get("pick")
        return value if isinstance(value, str) and value in PICKS else None

    def to_dict(self) -> dict[str, Any]:
        return _with_extra({
            "description": self.description,
            "robots": sorted(self.robots),
            "repo": self.repo,
            "latest": self.latest,
            "versions": {v: self.versions[v].to_dict() for v in sorted(self.versions, key=version_sort_key)},
        }, self.extra)

    @classmethod
    def from_dict(cls, key: str, data: Any) -> AppEntry:
        match = _KEY_RE.fullmatch(key)
        _require(match is not None, f"bad app key {key!r} (expected <handle>/<app>)")
        assert match is not None
        ctx = f"apps[{key!r}]"
        _require(isinstance(data, Mapping), f"{ctx} must be an object")
        robots_raw = data.get("robots", [])
        robots_ok = isinstance(robots_raw, list) and all(isinstance(r, str) for r in robots_raw)
        _require(robots_ok, f"{ctx}.robots must be a list of strings")
        versions_raw = data.get("versions", {})
        _require(isinstance(versions_raw, Mapping), f"{ctx}.versions must be an object")
        handle = match.group("handle")
        versions = {
            str(v): VersionEntry.from_dict(str(v), entry, f"{ctx}.versions[{v!r}]", handle=handle)
            for v, entry in versions_raw.items()
        }
        _require(bool(versions), f"{ctx} has no versions")
        latest = _str(data, "latest", ctx)
        _require(latest in versions, f"{ctx}.latest {latest!r} is not one of its versions")
        return cls(
            handle=handle,
            name=match.group("app"),
            description=_str(data, "description", ctx),
            robots=list(robots_raw),
            repo=_str(data, "repo", ctx),
            latest=latest,
            versions=versions,
            extra=_unknown(data, _APP_FIELDS),
        )

    def resolve(self, version: str | None) -> VersionEntry:
        if version is None:
            return self.versions[self.latest]
        entry = self.versions.get(version)
        if entry is None:
            available = ", ".join(sorted(self.versions, key=version_sort_key))
            raise NotFoundError(f"{self.key} has no version {version!r} in the catalog (available: {available})")
        return entry


@dataclass
class Catalog:
    apps: dict[str, AppEntry] = field(default_factory=dict)
    updated: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Any) -> Catalog:
        _require(isinstance(data, Mapping), "root must be an object")
        schema = data.get("schema")
        _require(schema == CATALOG_SCHEMA, f"unsupported schema {schema!r} (this monorobot reads {CATALOG_SCHEMA!r})")
        apps_raw = data.get("apps", {})
        _require(isinstance(apps_raw, Mapping), "'apps' must be an object")
        apps: dict[str, AppEntry] = {}
        seen: dict[str, str] = {}
        for raw_key, value in apps_raw.items():
            key = str(raw_key)
            # GitHub logins are case-insensitive: `Acme/pick` and `acme/pick` are the same repository.
            clash = seen.get(key.lower())
            _require(clash is None, f"apps[{key!r}] collides with apps[{clash!r}] (handles are case-insensitive)")
            seen[key.lower()] = key
            apps[key] = AppEntry.from_dict(key, value)
        return cls(apps=apps, updated=_str(data, "updated", "root"), extra=_unknown(data, _ROOT_FIELDS))

    @classmethod
    def from_json(cls, text: str) -> Catalog:
        try:
            data = json.loads(text)
        except ValueError as exc:
            raise CatalogError(f"catalog is not valid JSON: {exc}") from exc
        return cls.from_dict(data)

    @classmethod
    def empty(cls) -> Catalog:
        return cls()

    def to_dict(self) -> dict[str, Any]:
        return _with_extra({
            "schema": CATALOG_SCHEMA,
            "updated": self.updated,
            "apps": {k: self.apps[k].to_dict() for k in sorted(self.apps)},
        }, self.extra)

    def to_json(self) -> str:
        """Deterministic rendering: the same catalog always gives the same text (and the same digest)."""
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n"

    def get(self, key: str) -> AppEntry | None:
        """Look up ``<handle>/<app>``; the handle half is case-insensitive like GitHub logins."""
        entry = self.apps.get(key)
        if entry is not None:
            return entry
        wanted = key.lower()
        for existing, candidate in self.apps.items():
            if existing.lower() == wanted:
                return candidate
        return None

    def search(self, query: str = "", *, robot: str | None = None) -> list[AppEntry]:
        needle = query.strip().lower()
        out: list[AppEntry] = []
        for key in sorted(self.apps):
            entry = self.apps[key]
            if robot and robot not in entry.robots:
                continue
            haystack = " ".join([key, entry.description, *entry.robots]).lower()
            if needle and needle not in haystack:
                continue
            out.append(entry)
        return out

    def upsert_version(
        self,
        manifest: Manifest,
        *,
        handle: str,
        repo_url: str,
        mrbot_url: str,
        sha256: str,
        size: int,
        sig_url: str | None,
        published_at: str,
        signed_by: str = "",
    ) -> AppEntry:
        key = f"{handle}/{manifest.name}"
        entry = self.get(key)
        if entry is None:
            entry = AppEntry(handle=handle, name=manifest.name)
            self.apps[key] = entry
        entry.description = manifest.description
        entry.robots = list(manifest.compat.robots)
        entry.repo = repo_url
        # A listed version never changes, so relisting the same package keeps its fields exactly as listed,
        # published_at and signed_by included.
        previous = entry.versions.get(manifest.version)
        signer, signer_as_read = signed_by or entry.handle, None
        if previous is not None and previous.sha256 == sha256:
            extra = dict(previous.extra)
            published_at = previous.published_at
            signer, signer_as_read = previous.signed_by, previous.signed_by_as_read
        else:
            extra = declared_fields(manifest)
        entry.versions[manifest.version] = VersionEntry(
            version=manifest.version,
            mrbot_url=mrbot_url,
            sha256=sha256,
            size=size,
            sig_url=sig_url,
            monorobot=manifest.compat.monorobot,
            published_at=published_at,
            signed_by=signer,
            extra=extra,
            signed_by_as_read=signer_as_read,
        )
        entry.latest = pick_latest(entry.versions) or manifest.version
        # `updated` is left alone: the store sets it.
        return entry


def default_cache_dir() -> Path:
    return cache_root()


CatalogSource = Literal["network", "cache", "stale-cache"]


@dataclass(frozen=True)
class LoadedCatalog:
    catalog: Catalog
    source: CatalogSource
    path: Path
    fetched_at: float = 0.0


def _read_meta(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _fetched_at(meta: Mapping[str, Any]) -> float:
    try:
        return float(meta.get("fetched_at", 0) or 0)
    except (TypeError, ValueError):
        return 0.0


def _rate_limited(result: HTTPResult) -> bool:
    if result.status == 429:
        return True
    return result.status == 403 and (
        str(result.headers.get("x-ratelimit-remaining", "")).strip() == "0"
        or result.headers.get("retry-after") is not None
    )


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass
        raise


def _token_copy(meta: Mapping[str, Any]) -> bool:
    return meta.get("fetched_with_token") is True


def forget_token_copy(*, cache_dir: Path | None = None) -> bool:
    """Delete the cached catalog and its meta when an older engine read them with a GitHub token, from the private
    GitHub catalog it used to read. True if deleted. Every load does it once, before anything else."""
    cache_dir = cache_dir or default_cache_dir()
    if not _token_copy(_read_meta(cache_dir / META_FILENAME)):
        return False
    deleted = True
    for name in (CATALOG_FILENAME, META_FILENAME):
        try:
            (cache_dir / name).unlink()
        except FileNotFoundError:
            pass
        except OSError as exc:   # a read never fails on it: a token copy is never answered anyway
            log.warning("could not delete the catalog copy read with a token (%s): %s", name, exc)
            deleted = False
    return deleted


def cached_catalog(*, url: str | None = None, cache_dir: Path | None = None) -> LoadedCatalog | None:
    """The copy ``load_catalog`` cached for ``url`` (the store's catalog), whatever its age, without the network.

    None when there is no readable copy, or the store is off.
    """
    if url is None:
        url = store_catalog_url()
        if url is None:
            return None
    cache_dir = cache_dir or default_cache_dir()
    forget_token_copy(cache_dir=cache_dir)
    cache_path = cache_dir / CATALOG_FILENAME
    meta = _read_meta(cache_dir / META_FILENAME)
    if meta.get("url") != url or _token_copy(meta):
        return None
    try:
        catalog = Catalog.from_json(cache_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, CatalogError):
        return None
    return LoadedCatalog(catalog, "cache", cache_path, _fetched_at(meta))


def load_catalog(
    *,
    url: str | None = None,
    cache_dir: Path | None = None,
    refresh: bool = False,
    max_age_s: float = DEFAULT_MAX_AGE_S,
    timeout: float = 20.0,
) -> LoadedCatalog:
    """Return the store's catalog, preferring a fresh on-disk copy, else fetching with a conditional GET.

    If the store gives no answer and a cached copy exists, that copy is used and ``source == "stale-cache"``.
    Raises ``StoreOff`` when the store is off, ``StoreUnavailable`` when it has no catalog (404), and
    ``CatalogError`` otherwise.
    """
    url = url or catalog_url()
    cache_dir = cache_dir or default_cache_dir()
    ensure_private_dir(cache_dir)
    forget_token_copy(cache_dir=cache_dir)
    cache_path = cache_dir / CATALOG_FILENAME
    meta_path = cache_dir / META_FILENAME
    meta = _read_meta(meta_path)
    has_cache = cache_path.is_file() and meta.get("url") == url and not _token_copy(meta)

    def cached(source: CatalogSource) -> LoadedCatalog:
        catalog = Catalog.from_json(cache_path.read_text(encoding="utf-8"))
        return LoadedCatalog(catalog, source, cache_path, _fetched_at(meta))

    if has_cache and not refresh:
        age = time.time() - _fetched_at(meta)
        if 0 <= age < max_age_s:
            return cached("cache")

    headers = {"Accept": "application/json"}
    if has_cache and meta.get("etag"):
        headers["If-None-Match"] = str(meta["etag"])
    try:
        result = request("GET", url, headers=headers, timeout=timeout)
    except NetworkError as exc:
        if has_cache:
            return cached("stale-cache")
        raise CatalogError(f"cannot reach the catalog at {url}: {exc}") from exc
    except StoreError as exc:
        if has_cache:
            return cached("stale-cache")
        raise CatalogError(f"catalog fetch failed: {exc}") from exc

    if result.status == 304 and has_cache:
        meta["fetched_at"] = time.time()
        _write_atomic(meta_path, json.dumps(meta))
        return cached("cache")
    if _rate_limited(result):
        if has_cache:
            return cached("stale-cache")
        raise CatalogError(f"the store is busy and did not answer its catalog at {url} (HTTP {result.status})")
    if result.status == 404:
        # Not the store, or a store without a catalog: serving a stale copy forever would hide that.
        raise StoreUnavailable(f"no catalog at {url} (HTTP 404)", why="HTTP 404")
    if result.status == 410:
        raise CatalogError(f"no catalog at {url} (HTTP 410)")
    if result.status != 200:
        if has_cache:
            return cached("stale-cache")
        raise CatalogError(f"catalog fetch failed: HTTP {result.status} from {url}")

    try:
        text = result.body.decode("utf-8", errors="strict") if result.body else ""
    except UnicodeDecodeError as exc:
        raise CatalogError(f"catalog at {url} is not valid UTF-8: {exc}") from exc
    # Validate before caching anything.
    catalog = Catalog.from_json(text)
    fetched_at = time.time()
    _write_atomic(cache_path, text)
    _write_atomic(meta_path, json.dumps({"url": url, "etag": result.headers.get("ETag", ""), "fetched_at": fetched_at}))
    return LoadedCatalog(catalog, "network", cache_path, fetched_at)


def read_store_catalog(*, cache_dir: Path | None = None, timeout: float = 20.0) -> Catalog:
    """The hosted store's catalog (``<store>/v1/catalog``), read now, signed out, through the same cache.

    Raises ``StoreUnavailable`` when the store is off, gives no answer, or answers anything but the catalog.
    """
    url = catalog_url()
    try:
        loaded = load_catalog(url=url, cache_dir=cache_dir, refresh=True, timeout=timeout)
    except StoreUnavailable:
        raise
    except StoreError as exc:
        raise StoreUnavailable(f"the store's catalog can't be read: {exc}", why="no catalog") from exc
    if loaded.source == "stale-cache":
        raise StoreUnavailable("the store's catalog can't be read now (only an old copy is left)", why="no answer")
    return loaded.catalog


__all__ = [
    "CATALOG_FILENAME",
    "CATALOG_SCHEMA",
    "DEFAULT_MAX_AGE_S",
    "META_FILENAME",
    "PICKS",
    "STARTER_PICK",
    "AppEntry",
    "Catalog",
    "LoadedCatalog",
    "StoreMedia",
    "VersionEntry",
    "WeightsDownload",
    "cached_catalog",
    "catalog_url",
    "declared_fields",
    "default_cache_dir",
    "forget_token_copy",
    "load_catalog",
    "pick_latest",
    "read_store_catalog",
]

"""What the ``/v0`` endpoints return: health, the store catalog, and the installed-apps watcher.

Strings that come from the catalog or a manifest were written by app makers: a front end shows them as text,
never as markup.
"""

from __future__ import annotations

import dataclasses
import hashlib
import logging
import os
import platform
import re
import shutil
import subprocess
import threading
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from monorobot import __version__, proc, switches
from monorobot.detect.types import effective_type
from monorobot.packaging.manifest import APP_NAME_PATTERN, MANIFEST_FILENAME
from monorobot.paths import apps_root, monorobot_home
from monorobot.redact import redact
from monorobot.serve.events import EventBus
from monorobot.store.catalog import (
    DEFAULT_MAX_AGE_S,
    HANDLE_RE,
    AppEntry,
    LoadedCatalog,
    VersionEntry,
    cached_catalog,
    load_catalog,
    version_sort_key,
)
from monorobot.store.errors import StoreError

log = logging.getLogger("monorobot.serve")

API_VERSION = "v0"
BACKUP_SUFFIX = ".backup"
CATALOG_TIMEOUT_S = 5.0
CATALOG_RETRY_S = 60.0
ENGINE_ID_MAX = 64
UV_VERSION_TIMEOUT_S = 2.0

_APP_NAME_RE = re.compile(rf"^{APP_NAME_PATTERN}$")
_UV_VERSION_RE = re.compile(r"^uv\s+([0-9A-Za-z][0-9A-Za-z.+-]{0,63})(?:\s|$)")


class ApiError(Exception):
    """An error the client sees as ``{"error": {"code", "message", "detail"}}``, plus ``info`` when set.

    ``to_dict`` blanks secrets out of ``detail``, so a hand-made error never sends a token.
    """

    def __init__(
        self, status: int, code: str, message: str, detail: str = "", info: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.detail = detail
        self.info = info

    def to_dict(self) -> dict[str, Any]:
        error: dict[str, Any] = {"code": self.code, "message": self.message, "detail": redact(self.detail)}
        if self.info is not None:
            error["info"] = dict(self.info)
        return {"error": error}

    def copy(self) -> ApiError:
        """A fresh one to raise, so an error shared between threads never shares a traceback."""
        return ApiError(
            self.status, self.code, self.message, self.detail, dict(self.info) if self.info is not None else None,
        )


def health(*, boot: str, capabilities: Iterable[str] = (), shell_key: bool = False) -> dict[str, Any]:
    return {
        "engine": "monorobot",
        "version": __version__,
        "api": API_VERSION,
        "home": str(monorobot_home()),
        "pid": os.getpid(),
        "boot": boot,
        "python": platform.python_version(),
        "engine_id": engine_id(),
        "os": {"system": platform.system(), "machine": platform.machine(), "release": platform.release()},
        "uv": uv_info(),
        "sim_only": switches.sim_only(),
        "shell_key": shell_key,
        "capabilities": list(capabilities),
    }


def engine_id() -> str | None:
    value = os.environ.get("MONOROBOT_ENGINE_ID", "")
    if not value or len(value) > ENGINE_ID_MAX or not value.isprintable():
        return None
    return value


def uv_info() -> dict[str, Any] | None:
    path = os.environ.get("MONOROBOT_UV") or shutil.which("uv")
    if not path:
        return None
    return {"path": path, "version": uv_version(path)}


_uv_versions: dict[tuple[str, int, int], str | None] = {}
_uv_versions_lock = threading.Lock()


def uv_version(path: str) -> str | None:
    try:
        st = os.stat(path)
    except (OSError, ValueError):
        return None
    key = (path, st.st_mtime_ns, st.st_size)
    with _uv_versions_lock:
        if key in _uv_versions:
            return _uv_versions[key]
    version = _read_uv_version(path)
    with _uv_versions_lock:
        _uv_versions[key] = version
    return version


def _read_uv_version(path: str) -> str | None:
    try:
        out = proc.run([path, "--version"], env=proc.child_env(), timeout=UV_VERSION_TIMEOUT_S)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        log.debug("could not ask %s for its version: %s", path, exc)
        return None
    found = _UV_VERSION_RE.match(out.stdout.strip()) if out.returncode == 0 else None
    return found.group(1) if found else None


def _ms(seconds: float) -> int | None:
    return int(seconds * 1000) if seconds > 0 else None


def version_dict(v: VersionEntry) -> dict[str, Any]:
    also_uses, media, cameras, api_keys = v.also_uses, v.media, v.cameras, v.api_keys
    return {
        "version": v.version,
        "published_at": v.published_at,
        "size": v.size,
        "signed": v.signed,
        "signed_by": v.signed_by if v.signed else "",
        "monorobot": v.monorobot,
        "mrbot_url": v.mrbot_url,
        "sha256": v.sha256,
        "sig_url": v.sig_url,
        "permissions": _asdict(v.permissions),
        "devices": _asdict(v.devices),
        "weights_download": _asdict(v.weights_download),
        # also_uses and cameras: null when the listing does not say, [] when there are none.
        "also_uses": [peer.to_dict() for peer in also_uses] if also_uses is not None else None,
        "notes": v.notes or "",
        "remix_of": v.remix_of or "",
        "private": v.private is True,
        "media": {"icon": media.icon, "screenshots": list(media.screenshots)} if media is not None else None,
        "cameras": [camera.to_dict() for camera in cameras] if cameras is not None else None,
        "api_keys": [slot.to_dict() for slot in api_keys] if api_keys is not None else None,
    }


def _asdict(value: Any) -> dict[str, Any] | None:
    return dataclasses.asdict(value) if value is not None else None


def app_summary(entry: AppEntry) -> dict[str, Any]:
    return {
        "id": entry.key,
        "handle": entry.handle,
        "name": entry.name,
        "description": entry.description,
        "robots": list(entry.robots),
        "repo": entry.repo,
        "pick": entry.pick,
        "latest": version_dict(entry.versions[entry.latest]),
    }


def app_detail(entry: AppEntry) -> dict[str, Any]:
    out = app_summary(entry)
    out["versions"] = [
        version_dict(entry.versions[v]) for v in sorted(entry.versions, key=version_sort_key, reverse=True)
    ]
    return out


def _api_error(exc: BaseException) -> ApiError:
    from monorobot.serve.errors import api_error_for  # errors.py imports ApiError from this module

    return api_error_for(exc)


def _store_error(exc: StoreError) -> ApiError:
    return _api_error(exc)


def _robot_slugs(robot: str) -> set[str]:
    return {robot, effective_type(robot)}


class _Flight:
    """One network load of the catalog, which every request that needs one waits on."""

    def __init__(self) -> None:
        self.done = threading.Event()
        self.result: LoadedCatalog | None = None
        self.error: ApiError | None = None


class CatalogService:
    """The store's catalog for the endpoints: the CLI's disk cache, refreshed without keeping requests waiting.

    At most one network load runs at a time: the cache writer names its temp file by process id, so two
    threads must not write at once. With the store off every load answers ``503 store_unavailable``, saying so.
    """

    def __init__(
        self,
        bus: EventBus,
        *,
        loader: Callable[..., LoadedCatalog] = load_catalog,
        reader: Callable[..., LoadedCatalog | None] = cached_catalog,
        timeout: float = CATALOG_TIMEOUT_S,
        retry_after: float = CATALOG_RETRY_S,
        max_age: float = DEFAULT_MAX_AGE_S,
    ) -> None:
        self._bus = bus
        self._loader = loader
        self._reader = reader
        self._timeout = timeout
        self._retry_after = retry_after
        self._max_age = max_age
        self._lock = threading.Lock()
        self._flight: _Flight | None = None
        self._failed_at: float | None = None
        self._failure: ApiError | None = None
        self._digest: str | None = None
        self._newest_fetched_at = -1.0
        self._shown_stale = False

    def load(self, *, refresh: bool) -> LoadedCatalog:
        if refresh:
            return self._fetch(refresh=True)
        cached = self._reader()
        if cached is None:
            return self._fetch(refresh=False)
        age = time.time() - cached.fetched_at
        if 0 <= age < self._max_age:
            self._seen(cached)
            return cached
        stale = dataclasses.replace(cached, source="stale-cache")
        self._seen(stale)
        self._join(background=True)
        return stale

    def reset(self) -> None:
        with self._lock:
            self._failed_at = None
            self._failure = None
            self._flight = None

    def _failed_recently(self) -> bool:
        return self._failed_at is not None and time.monotonic() - self._failed_at < self._retry_after

    def _join(self, *, background: bool, refresh: bool = False) -> _Flight | None:
        """Checks for a recent failure and joins the load in flight in one step under the lock."""
        with self._lock:
            if self._flight is None:
                if not refresh and self._failed_recently():
                    if background:
                        return None
                    if self._failure is not None:
                        raise self._failure.copy()
                self._flight = _Flight()
                threading.Thread(target=self._run, args=(self._flight,), daemon=True, name="serve-catalog").start()
            return self._flight

    def _fetch(self, *, refresh: bool) -> LoadedCatalog:
        flight = self._join(background=False, refresh=refresh)
        assert flight is not None
        flight.done.wait()
        if flight.error is not None:
            raise flight.error.copy()
        assert flight.result is not None
        return flight.result

    def _load_network(self) -> LoadedCatalog:
        return self._loader(refresh=True, timeout=self._timeout)

    def _run(self, flight: _Flight) -> None:
        try:
            try:
                flight.result = self._load_network()
            except Exception as exc:  # noqa: BLE001 — every waiting request gets an answer
                if not isinstance(exc, StoreError):
                    log.exception("loading the catalog failed")
                flight.error = _api_error(exc)
            answered = flight.result is not None and flight.result.source != "stale-cache"
            with self._lock:
                current = self._flight is flight   # False once reset() dropped it: the sign-in changed
                if current:
                    self._failed_at = None if answered else time.monotonic()
                    self._failure = flight.error
            if flight.result is not None:
                self._seen(flight.result, confirmed=answered)
        finally:
            with self._lock:
                if self._flight is flight:
                    self._flight = None
            flight.done.set()

    def _seen(self, loaded: LoadedCatalog, *, confirmed: bool = False) -> None:
        # surrogatepass: maker text may hold a lone surrogate, which JSON allows.
        digest = hashlib.sha256(loaded.catalog.to_json().encode("utf-8", "surrogatepass")).hexdigest()
        with self._lock:
            if loaded.fetched_at < self._newest_fetched_at:
                return
            self._newest_fetched_at = loaded.fetched_at
            changed = self._digest is not None and digest != self._digest
            refreshed = confirmed and self._shown_stale
            self._digest = digest
            if loaded.source == "stale-cache":
                self._shown_stale = True
            elif confirmed:
                self._shown_stale = False
        if changed or refreshed:
            self._bus.publish("catalog", {
                "event": "updated", "source": loaded.source,
                "fetched_at": _ms(loaded.fetched_at), "count": len(loaded.catalog.apps),
            })

    def search(self, *, query: str, robot: str | None, refresh: bool) -> dict[str, Any]:
        loaded = self.load(refresh=refresh)
        matches = loaded.catalog.search(query)
        if robot:
            slugs = _robot_slugs(robot)
            matches = [e for e in matches if slugs & set(e.robots)]
        return {
            "source": loaded.source,
            "fetched_at": _ms(loaded.fetched_at),
            "count": len(matches),
            # Constants: the store's catalog is public. Kept for the 0.5.0 desktop app, which reads them.
            "access": "anonymous",
            "private": False,
            "apps": [app_summary(e) for e in matches],
        }

    def app(self, handle: str, name: str, *, refresh: bool) -> dict[str, Any]:
        key = f"{handle}/{name}"
        if not HANDLE_RE.fullmatch(handle) or not _APP_NAME_RE.fullmatch(name):
            raise ApiError(404, "not_found", "This app is not in the store.", f"{key!r} is not a store app id")
        loaded = self.load(refresh=refresh)
        entry = loaded.catalog.get(key)
        if entry is None:
            raise ApiError(404, "not_found", "This app is not in the store.", f"{key} is not in the catalog")
        return {"source": loaded.source, "fetched_at": _ms(loaded.fetched_at), "app": app_detail(entry)}


def _stat_key(path: Path) -> tuple[int, int, int] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return (st.st_ino, st.st_mtime_ns, st.st_size)


def apps_snapshot(root: Path | None = None) -> dict[str, tuple[Any, ...]]:
    """Per app name, the folder's inode and its manifest's stat: install and update swap whole folders."""
    root = root or apps_root()
    try:
        entries = [e for e in os.scandir(root) if not e.name.startswith(".") and e.is_dir()]
    except (FileNotFoundError, NotADirectoryError):
        return {}
    snap: dict[str, list[Any]] = {}
    for e in entries:
        name = e.name.removesuffix(BACKUP_SUFFIX)
        slot = 1 if e.name.endswith(BACKUP_SUFFIX) else 0
        parts = snap.setdefault(name, [None, None])
        parts[slot] = (e.inode(), _stat_key(Path(e.path) / MANIFEST_FILENAME))
    return {name: tuple(parts) for name, parts in snap.items() if parts[0] is not None}


class AppsWatcher:
    """Polls ``apps/`` and publishes an ``apps`` event when apps are added, removed or replaced.

    An update is two renames, so a change is reported only once ``apps/`` has stopped changing for ``settle`` seconds.
    """

    def __init__(
        self, bus: EventBus, *, interval: float = 1.0, settle: float | None = None, root: Path | None = None,
    ) -> None:
        self._bus = bus
        self._interval = interval
        self._settle = min(0.2, interval) if settle is None else settle
        self._root = root
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last = apps_snapshot(self._root)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, daemon=True, name="serve-apps-watcher")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def check(self) -> None:
        current = apps_snapshot(self._root)
        if current == self._last:
            return
        for _ in range(10):
            if self._stop.wait(self._settle):
                return
            again = apps_snapshot(self._root)
            if again == current:
                break
            current = again
        before = self._last
        self._last = current
        added = sorted(set(current) - set(before))
        removed = sorted(set(before) - set(current))
        changed = sorted(n for n in set(current) & set(before) if current[n] != before[n])
        if added or removed or changed:
            self._bus.publish("apps", {"event": "changed", "added": added, "removed": removed, "changed": changed})

    def _loop(self) -> None:
        while not self._stop.wait(self._interval):
            try:
                self.check()
            except Exception:  # noqa: BLE001 — a bad folder must not end the watcher
                log.exception("checking installed apps failed")


__all__ = [
    "API_VERSION",
    "CATALOG_RETRY_S",
    "CATALOG_TIMEOUT_S",
    "ApiError",
    "AppsWatcher",
    "CatalogService",
    "app_detail",
    "app_summary",
    "apps_snapshot",
    "engine_id",
    "health",
    "uv_info",
    "uv_version",
    "version_dict",
]

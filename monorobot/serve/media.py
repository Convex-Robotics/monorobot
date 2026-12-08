"""Store images: a listed version's icon and screenshots, downloaded once and kept.

Only a PNG of at most 2 MB is kept. An image read from a private repo with a token is answered only to that token.
"""

from __future__ import annotations

import hashlib
import logging
import re
import shutil
import threading
from pathlib import Path
from typing import TYPE_CHECKING

from monorobot.fileio import write_private_atomic
from monorobot.packaging.manifest import APP_NAME_PATTERN
from monorobot.packaging.store_media import MAX_IMAGE_BYTES, is_store_image
from monorobot.paths import cache_root, ensure_private_dir
from monorobot.serve.api import ApiError
from monorobot.serve.request import BinaryReply
from monorobot.store.catalog import HANDLE_RE, VERSION_RE
from monorobot.store.errors import ResponseTooLarge
from monorobot.store.http import request
from monorobot.store.pull import _check_api_asset_url
from monorobot.store.ref import AppRef

if TYPE_CHECKING:
    from monorobot.serve.api import CatalogService
    from monorobot.serve.deps import ServeDeps
    from monorobot.serve.session import Session
    from monorobot.store.github import GitHubClient

log = logging.getLogger("monorobot.serve")

CONTENT_TYPE = "image/png"
_NAME_RE = re.compile(APP_NAME_PATTERN)
NOT_SHOWN = "This store image can't be shown."


def media_dir(handle: str, app: str, version: str) -> Path:
    return cache_root() / "media" / handle.lower() / app / version


def private_media_root() -> Path:
    return cache_root() / "media-private"


def _token_id(token: str) -> str:
    return hashlib.sha256(f"monorobot store media:{token}".encode()).hexdigest()[:32]


def private_media_dir(token: str, handle: str, app: str, version: str) -> Path:
    return private_media_root() / _token_id(token) / handle.lower() / app / version


def forget_private_media() -> bool:
    root = private_media_root()
    if not root.exists() and not root.is_symlink():
        return False
    if root.is_symlink() or not root.is_dir():
        root.unlink(missing_ok=True)
    else:
        shutil.rmtree(root, ignore_errors=True)
    return True


def _not_found(detail: str) -> ApiError:
    return ApiError(404, "not_found", "This app is no longer in the store.", detail)


def _damaged(detail: str) -> ApiError:
    return ApiError(502, "damaged_download", NOT_SHOWN, detail)


class MediaService:
    """Thread-safe: one download per image at a time."""

    def __init__(self, *, catalog: CatalogService, session: Session, deps: ServeDeps) -> None:
        self._catalog = catalog
        self._session = session
        self._deps = deps
        self._lock = threading.Lock()
        self._fetching: dict[Path, threading.Lock] = {}

    def image(self, handle: str, app: str, asset: str, *, version: str | None) -> BinaryReply:
        if not HANDLE_RE.fullmatch(handle) or not _NAME_RE.fullmatch(app):
            raise _not_found(f"{(handle + '/' + app)[:120]!r} is not a store app id")
        if version is not None and not VERSION_RE.fullmatch(version):
            raise _not_found(f"{version[:80]!r} is not a version")
        entry = self._catalog.load(refresh=False).catalog.get(f"{handle}/{app}")
        if entry is None:
            raise _not_found(f"{handle}/{app} is not in the catalog")
        listed = entry.versions.get(version if version is not None else entry.latest)
        if listed is None:
            raise _not_found(f"the catalog does not list {entry.key} {version}")
        media = listed.media
        names = ([media.icon] if media is not None and media.icon else []) + list(
            media.screenshots if media is not None else ()
        )
        if asset not in names:
            raise _not_found(f"{entry.key} {listed.version} has no store image {asset[:80]!r}")
        token = self._session.token()
        public = media_dir(entry.handle, entry.name, listed.version) / asset
        private = private_media_dir(token, entry.handle, entry.name, listed.version) / asset if token else None
        with self._fetch_lock(public):
            data = self._cached(public)
            if data is None and private is not None:
                data = self._cached(private)
            if data is None:
                data, from_private = self._download(token, entry.handle, entry.name, listed.version, asset)
                path = private if from_private and private is not None else public
                ensure_private_dir(path.parent)
                write_private_atomic(path, data)
        return BinaryReply(200, CONTENT_TYPE, data)

    def _fetch_lock(self, path: Path) -> threading.Lock:
        with self._lock:
            return self._fetching.setdefault(path, threading.Lock())

    @staticmethod
    def _cached(path: Path) -> bytes | None:
        try:
            if not path.is_file() or path.is_symlink():
                return None
            data = path.read_bytes()
        except OSError:
            return None
        if is_store_image(data):
            return data
        log.info("dropping a kept store image that no longer passes: %s", path)
        path.unlink(missing_ok=True)
        return None

    def _download(self, token: str | None, handle: str, app: str, version: str, asset: str) -> tuple[bytes, bool]:
        """Returns the image's bytes and whether they came from a private repo."""
        gh = self._deps.github_factory(token)
        url, headers, private = self._source(gh, AppRef(handle, app, version), asset, signed_in=bool(token))
        try:
            result = request("GET", url, headers=headers, max_bytes=MAX_IMAGE_BYTES)
        except ResponseTooLarge as exc:
            raise _damaged(f"{handle}/{app} {version} {asset} is over 2 MB") from exc
        if result.status == 404:
            raise _not_found(f"release v{version} of {handle}/{app} has no {asset}")
        if result.status != 200:
            raise _damaged(f"GitHub answered {result.status} for {handle}/{app} {version} {asset}")
        if not is_store_image(result.body):
            raise _damaged(f"{handle}/{app} {version} {asset} is not a PNG of at most 2 MB")
        log.info("kept the store image %s of %s/%s %s", asset, handle, app, version)
        return result.body, private

    @staticmethod
    def _source(
        gh: GitHubClient, ref: AppRef, asset: str, *, signed_in: bool,
    ) -> tuple[str, dict[str, str], bool]:
        """Returns the URL, the headers to send, and whether the repo is private.

        GitHub serves a private repo's release asset only through its API asset URL, with the token.
        """
        assert ref.version is not None
        tag = f"v{ref.version}"
        public = gh.release_asset_url(ref.handle, ref.app, tag, asset)
        repo = gh.get_repo(ref.handle, ref.app) if signed_in else None
        if not repo or not repo.get("private"):
            return public, {}, False
        release = gh.get_release_by_tag(ref.handle, ref.app, tag)
        found = next(
            (a for a in (release or {}).get("assets") or [] if isinstance(a, dict) and a.get("name") == asset), None,
        )
        if found is None:
            raise _not_found(f"release {tag} of {ref.key} has no {asset}")
        api_url = _check_api_asset_url(str(found.get("url") or ""), ref, gh, "store image")
        url, headers = gh.resolve_asset_download(api_url)
        return url, headers, True


__all__ = [
    "CONTENT_TYPE", "MediaService", "forget_private_media", "media_dir", "private_media_dir", "private_media_root",
]

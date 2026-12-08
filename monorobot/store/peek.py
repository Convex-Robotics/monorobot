"""A package's manifest from its first bytes: one ranged read, no download.

``build`` writes ``manifest.json`` as the first member of the ``.mrbot``, so the first 64 KB are enough.
What comes back is shown, never trusted: install checks the verified package's own manifest again.
"""

from __future__ import annotations

import http.client
import io
import tarfile
import zlib
from collections.abc import Mapping

from monorobot.packaging.manifest import MANIFEST_FILENAME, Manifest, ManifestError
from monorobot.store.catalog import VersionEntry
from monorobot.store.errors import StoreError
from monorobot.store.github import GitHubClient
from monorobot.store.http import open_stream, redact
from monorobot.store.pull import Resolved, _owned_release_segments, _private_release_assets
from monorobot.store.ref import AppRef

PEEK_BYTES = 64 * 1024
PEEK_TIMEOUT_S = 5.0
MAX_MANIFEST_BYTES = 1024**2
# How much the prefix may inflate to: a tar header, a pax header at most, and the manifest.
_MAX_INFLATED = MAX_MANIFEST_BYTES + 64 * 1024
_READ_BLOCK = 16 * 1024


class PeekError(StoreError):
    """The manifest couldn't be read from the package's first bytes."""


def fetch_prefix(
    url: str,
    *,
    headers: Mapping[str, str] | None = None,
    limit: int = PEEK_BYTES,
    timeout: float = PEEK_TIMEOUT_S,
) -> bytes:
    """The first ``limit`` bytes at ``url``, from one ranged ``GET``.

    A server that ignores the range answers 200 with the whole file; only ``limit`` bytes of it are read.
    ``headers`` go to ``url`` only, never to a host it redirects to.
    """
    shown = redact(url)
    sent = dict(headers or {})
    sent["Range"] = f"bytes=0-{limit - 1}"
    try:
        resp = open_stream(url, headers=sent, timeout=timeout, label=shown)
    except StoreError as exc:
        raise PeekError(f"cannot reach {shown}: {exc}") from exc
    with resp:
        status = getattr(resp, "status", None)
        if status not in (200, 206):
            raise PeekError(f"{shown} answered HTTP {status}")
        chunks: list[bytes] = []
        got = 0
        try:
            while got < limit:
                block = resp.read(min(_READ_BLOCK, limit - got))
                if not block:
                    break
                chunks.append(block)
                got += len(block)
        except (http.client.HTTPException, OSError) as exc:
            raise PeekError(f"reading {shown} failed: {exc}") from exc
    return b"".join(chunks)


def manifest_from_bytes(prefix: bytes) -> Manifest:
    """The manifest of the package whose first bytes are ``prefix`` (a gzipped tar, maybe cut short)."""
    try:
        inflated = zlib.decompressobj(16 + zlib.MAX_WBITS).decompress(prefix, _MAX_INFLATED)
    except zlib.error as exc:
        raise PeekError(f"not a gzip stream: {exc}") from exc
    try:
        with tarfile.open(fileobj=io.BytesIO(inflated), mode="r:") as tar:
            member = tar.next()
            if member is None:
                raise PeekError("the package has no members in its first bytes")
            if member.name != MANIFEST_FILENAME:
                raise PeekError(f"the package starts with {member.name!r}, not {MANIFEST_FILENAME}")
            if not member.isfile():
                raise PeekError(f"{MANIFEST_FILENAME} is not a regular file")
            if member.size > MAX_MANIFEST_BYTES:
                raise PeekError(f"{MANIFEST_FILENAME} is {member.size} bytes, more than {MAX_MANIFEST_BYTES}")
            stream = tar.extractfile(member)
            if stream is None:
                raise PeekError(f"cannot read {MANIFEST_FILENAME}")
            raw = stream.read()
    except (tarfile.TarError, EOFError, OSError) as exc:
        raise PeekError(f"cannot read the first tar member: {exc}") from exc
    if len(raw) != member.size:
        raise PeekError(f"{MANIFEST_FILENAME} doesn't fit in the first {len(prefix)} bytes")
    try:
        return Manifest.from_json(raw.decode("utf-8"))
    except (UnicodeDecodeError, ManifestError) as exc:
        raise PeekError(f"{MANIFEST_FILENAME} can't be read: {exc}") from exc


def manifest_from_prefix(
    url: str, *, headers: Mapping[str, str] | None = None, timeout: float = PEEK_TIMEOUT_S,
) -> Manifest:
    return manifest_from_bytes(fetch_prefix(url, headers=headers, timeout=timeout))


def listed_manifest(
    gh: GitHubClient, handle: str, app: str, entry: VersionEntry, *, timeout: float = PEEK_TIMEOUT_S,
) -> Manifest:
    """The manifest of a catalog listing's package, read from its first bytes.

    The package must be a release asset of the app's own repo; any other URL is never fetched.
    """
    ref = AppRef(handle, app, entry.version)
    if _owned_release_segments(entry.mrbot_url, ref, gh) is None:
        raise PeekError(f"{redact(entry.mrbot_url)} is not a release asset of {gh.repo_url(handle, app)}")
    try:
        private = _private_release_assets(gh, ref, entry) if gh.token else None
        if private is None:
            url, headers = entry.mrbot_url, {}
        else:
            url, headers = gh.resolve_asset_download(private[0])
    except StoreError as exc:
        raise PeekError(f"cannot find the package of {ref}: {exc}") from exc
    return manifest_from_prefix(url, headers=headers, timeout=timeout)


def release_manifest(gh: GitHubClient, release: Resolved, *, timeout: float = PEEK_TIMEOUT_S) -> Manifest:
    """The manifest of a package found in its repo's releases (an app the catalog doesn't list)."""
    try:
        if not release.private:
            url, headers = release.mrbot_url, {}
        elif release.api_asset_url is None:
            raise PeekError(f"{release.handle}'s private package has no API download path")
        else:
            url, headers = gh.resolve_asset_download(release.api_asset_url)
    except StoreError as exc:
        raise PeekError(f"cannot find the package of {release.handle} {release.version}: {exc}") from exc
    return manifest_from_prefix(url, headers=headers, timeout=timeout)


__all__ = [
    "MAX_MANIFEST_BYTES",
    "PEEK_BYTES",
    "PEEK_TIMEOUT_S",
    "PeekError",
    "fetch_prefix",
    "listed_manifest",
    "manifest_from_bytes",
    "manifest_from_prefix",
    "release_manifest",
]

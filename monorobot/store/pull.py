"""``monorobot store pull``: resolve a ref, fetch the ``.mrbot``, verify it, install it.

The asset must be a release asset of the publisher's own repo, or it is refused before a byte is fetched.
Once a publisher has shipped a verified signature, or the catalog lists an earlier version as signed,
an unsigned release is refused as a signer change.
"""

from __future__ import annotations

import json
import os
import re
import urllib.parse
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from monorobot.packaging.hashing import sha256_file
from monorobot.packaging.install import (
    InstallError,
    InstallOrigin,
    check_install_target,
    install_mrbot,
    read_manifest,
)
from monorobot.packaging.manifest import APP_NAME_PATTERN, Manifest
from monorobot.packaging.signing import SIG_SUFFIX, SigningError, verify_file
from monorobot.paths import cache_root, ensure_private_dir
from monorobot.store import signer_keys
from monorobot.store.catalog import (
    HANDLE_RE,
    VERSION_RE,
    AppEntry,
    VersionEntry,
    load_catalog,
    pick_latest,
    version_sort_key,
)
from monorobot.store.download import DEFAULT_WORKERS, Progress, download
from monorobot.store.errors import (
    AppPrivate,
    AuthError,
    CatalogError,
    GitHubError,
    NetworkError,
    NotFoundError,
    NotInstallableRelease,
    SignerChangedError,
    StoreError,
    StoreOff,
    StoreUnavailable,
    UnsignedError,
    VerifyError,
)
from monorobot.store.github import GitHubClient
from monorobot.store.ref import AppRef
from monorobot.units import format_size

Log = Callable[[str], None]
Step = Callable[[str], None]

MAX_SIG_BYTES = 64 * 1024
TRUSTED_SIGNERS_FILENAME = "trusted_signers.json"
_SAFE_ASSET_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]{0,199}\.mrbot$")
_APP_FULL_RE = re.compile(APP_NAME_PATTERN)


@dataclass(frozen=True)
class Resolved:
    handle: str
    version: str
    mrbot_url: str
    sig_url: str | None
    sha256: str | None
    size: int | None
    source: Literal["catalog", "github"]
    private: bool = False
    api_asset_url: str | None = None
    sig_api_url: str | None = None
    signed_by: str = ""
    # The catalog's entry, for showing before the download. Not trusted: install checks the package's own manifest.
    listing: VersionEntry | None = None
    # The catalog lists an earlier version of this app as signed, so an unsigned one now is a signer change.
    signed_before: bool = False
    published_at: str = ""

    @property
    def signer(self) -> str:
        return self.signed_by or self.handle


@dataclass
class PullResult:
    ref: AppRef
    manifest: Manifest
    tarball: Path
    source: str
    sha256: str
    size: int
    signed: bool
    signature_note: str
    cached: bool = False
    installed_to: Path | None = None
    private: bool = False
    signed_by: str = ""
    warnings: list[str] = field(default_factory=list)

    @property
    def origin(self) -> InstallOrigin:
        return InstallOrigin(
            "store", owner=self.ref.handle, version=self.manifest.version, signed_by=self.signed_by,
            sha256=self.sha256,
        )


def _discard(*paths: Path) -> None:
    for path in paths:
        try:
            path.unlink()
        except FileNotFoundError:
            pass


def _download_dir(cache_dir: Path, handle: str, app: str, version: str) -> Path:
    return cache_dir / "mrbot" / handle.lower() / app / version


def cached_download_origin(tarball: Path, manifest: Manifest, *, cache_dir: Path | None = None) -> InstallOrigin | None:
    """The store origin of a package ``pull --no-install`` left in the cache, or None for any other file."""
    cache_dir = cache_dir or cache_root()
    try:
        parts = Path(tarball).resolve().relative_to((cache_dir / "mrbot").resolve()).parts
    except (OSError, ValueError):
        return None
    if len(parts) != 4:
        return None
    handle, app, version, _file = parts
    author = manifest.author.handle
    # The folder names are pull's; the manifest must agree (push makes its author the publisher).
    if (app, version) != (manifest.name, manifest.version) or not author or author.lower() != handle.lower():
        return None
    digest, _size = sha256_file(tarball)
    return InstallOrigin("store", owner=author, version=version, sha256=digest)


def _owned_release_segments(url: str, ref: AppRef, gh: GitHubClient) -> list[str] | None:
    """Return the path segments if ``url`` is ``<web_base>/<handle>/<app>/releases/download/<tag>/<file>``."""
    if not url.isascii():
        return None
    try:
        base = urllib.parse.urlsplit(gh.web_base)
        parts = urllib.parse.urlsplit(url)
    except ValueError:
        return None
    if parts.scheme != base.scheme or parts.netloc.lower() != base.netloc.lower():
        return None
    if parts.query or parts.fragment:
        return None
    path = parts.path
    # A test server's web base may sit under a path (`/web`).
    prefix = base.path.rstrip("/")
    if prefix:
        if not path.startswith(f"{prefix}/"):
            return None
        path = path[len(prefix):]
    segments = path.split("/")
    if len(segments) != 7 or segments[0] != "":
        return None
    if not HANDLE_RE.fullmatch(segments[1]) or not _APP_FULL_RE.fullmatch(segments[2]):
        return None
    if segments[1].lower() != ref.handle.lower() or segments[2].lower() != ref.app.lower():
        return None
    if segments[3] != "releases" or segments[4] != "download":
        return None
    for segment in segments[5:]:
        if segment in ("", ".", "..") or "%2e" in segment.lower():
            return None
    return segments


def _check_owned_url(url: str, ref: AppRef, gh: GitHubClient, what: str) -> str:
    """Refuse any URL that isn't a release asset of the author's own repo; return the canonical handle."""
    segments = _owned_release_segments(url, ref, gh)
    if segments is None:
        raise NotInstallableRelease(
            f"refusing {what} for {ref.key}: {url} is not a release asset of {gh.repo_url(ref.handle, ref.app)}"
        )
    return segments[1]


def _version_from_tag(tag: str, ref: AppRef) -> str:
    version = tag[1:] if tag.startswith("v") else tag
    if not VERSION_RE.fullmatch(version):
        raise NotInstallableRelease(
            f"release tag {tag!r} on {ref.key} is not of the form v<version> — refusing to use it"
        )
    return version


def pick_mrbot_asset(assets: list[dict[str, Any]], app: str) -> dict[str, Any] | None:
    candidates = [a for a in assets if isinstance(a, dict) and str(a.get("name", "")).endswith(".mrbot")]
    if not candidates:
        return None
    preferred = [a for a in candidates if str(a["name"]).startswith(f"{app}-")]
    return (preferred or candidates)[0]


def _asset_name(url: str) -> str:
    return urllib.parse.unquote(url.rsplit("/", 1)[-1])


def _private_release_assets(gh: GitHubClient, pinned: AppRef, entry: VersionEntry) -> tuple[str, str | None] | None:
    """The API download paths of a catalog entry's package and signature when its repo is private, else None.

    The catalog lists the public ``releases/download`` URLs, which a private repo answers with 404.
    The catalog's sha256 and size still pin the bytes.
    """
    repo = gh.get_repo(pinned.handle, pinned.app)
    if not repo or not repo.get("private"):
        return None
    tag = f"v{entry.version}"
    release = gh.get_release_by_tag(pinned.handle, pinned.app, tag)
    if release is None:
        raise NotFoundError(
            f"the catalog lists {pinned} but its release {tag} is gone. It may have been deleted. "
            "Try again with --refresh"
        )
    assets = [a for a in release.get("assets") or [] if isinstance(a, dict)]
    name = _asset_name(entry.mrbot_url)
    asset = next((a for a in assets if a.get("name") == name), None)
    if asset is None:
        raise NotFoundError(f"the catalog lists {pinned} but release {tag} has no {name}. Try again with --refresh")
    api_asset_url = _check_api_asset_url(str(asset.get("url") or ""), pinned, gh, "release asset")
    sig_api_url = None
    if entry.sig_url:
        sig = next((a for a in assets if a.get("name") == _asset_name(entry.sig_url)), None)
        if sig is None:
            raise VerifyError(
                f"{pinned} is listed as signed but its signature file is missing ({entry.sig_url}). "
                "It may have been stripped or deleted, so it was not installed"
            )
        sig_api_url = _check_api_asset_url(str(sig.get("url") or ""), pinned, gh, "release signature")
    return api_asset_url, sig_api_url


def listed_private(entry: AppEntry) -> bool:
    """The catalog's latest listed version of the app says ``"private": true``.

    The latest version decides, not the one asked for: after a make-public an older version may still say private.
    """
    latest = entry.versions.get(entry.latest)
    return latest is not None and latest.private is True


def refuse_private(entry: AppEntry, *, token: str | None) -> None:
    if listed_private(entry) and not token:
        raise AppPrivate(
            f"{entry.key} is private. Only people its maker invited on GitHub can install it. "
            "If you're one of them, run `monorobot login` first."
        )


def _resolve_from_catalog(
    ref: AppRef, gh: GitHubClient, *, catalog_url: str | None, cache_dir: Path, refresh: bool, warnings: list[str],
) -> Resolved | None:
    try:
        loaded = load_catalog(url=catalog_url, cache_dir=cache_dir, refresh=refresh)
    except StoreOff:
        warnings.append("the store is off; resolving via GitHub releases")
        return None
    except (CatalogError, StoreUnavailable) as exc:
        warnings.append(f"catalog unavailable ({exc}); resolving via GitHub releases")
        return None
    if loaded.source == "stale-cache":
        warnings.append("catalog could not be refreshed — using the cached copy")
    entry = loaded.catalog.get(ref.key)
    if entry is None:
        return None
    # Before any download, whatever version was asked for.
    refuse_private(entry, token=gh.token)
    try:
        version_entry = entry.resolve(ref.version)
    except NotFoundError:
        return None
    handle = _check_owned_url(version_entry.mrbot_url, ref, gh, "catalog entry")
    if version_entry.sig_url:
        _check_owned_url(version_entry.sig_url, ref, gh, "catalog signature entry")
    # Signed in, a private repo's assets come through the API (signed out, GitHub hides the repo).
    private = (
        _private_release_assets(gh, AppRef(handle, ref.app, version_entry.version), version_entry)
        if gh.token else None
    )
    this_key = version_sort_key(version_entry.version)
    signed_before = any(v.signed for v in entry.versions.values() if version_sort_key(v.version) < this_key)
    return Resolved(
        handle=handle,
        version=version_entry.version,
        mrbot_url=version_entry.mrbot_url,
        sig_url=version_entry.sig_url,
        sha256=version_entry.sha256,
        size=version_entry.size,
        source="catalog",
        private=private is not None,
        api_asset_url=private[0] if private else None,
        sig_api_url=private[1] if private else None,
        signed_by=version_entry.signed_by,
        listing=version_entry,
        signed_before=signed_before,
    )


def newest_release(releases: Iterable[Any], app: str) -> dict[str, Any] | None:
    """The newest of ``releases`` (GitHub's list) whose tag is ``v<version>`` and that carries a ``.mrbot`` asset.

    Newest by version, not GitHub's newest-by-date; drafts never count.
    """
    candidates: dict[str, dict[str, Any]] = {}
    for release in releases:
        if not isinstance(release, dict) or release.get("draft"):
            continue
        tag = str(release.get("tag_name") or "")
        if not tag.startswith("v") or not VERSION_RE.fullmatch(tag[1:]):
            continue
        if pick_mrbot_asset(list(release.get("assets") or []), app) is not None:
            candidates.setdefault(tag[1:], release)
    latest = pick_latest(candidates)
    return candidates[latest] if latest else None


def latest_version_tag_release(gh: GitHubClient, ref: AppRef) -> dict[str, Any] | None:
    """Highest released version, not GitHub's newest-by-date. Any tag that reads as a version counts."""
    candidates: dict[str, dict[str, Any]] = {}
    for release in gh.list_releases(ref.handle, ref.app, limit=100):
        if release.get("draft"):
            continue
        tag = str(release.get("tag_name") or "")
        version = tag[1:] if tag.startswith("v") else tag
        if VERSION_RE.fullmatch(version):
            candidates.setdefault(version, release)
    latest = pick_latest(candidates)
    return candidates[latest] if latest else None


def release_version(
    release: dict[str, Any], ref: AppRef, gh: GitHubClient, *, personal: bool | None = None,
) -> VersionEntry | None:
    """A release of ``ref``'s repo shaped as a catalog version, for showing it. No sha256 and no declared fields.

    ``signed_by`` is the owner of a personal app (``personal``), else the user who created the release.
    None when the release is not a ``v<version>`` package of the app's own repo.
    """
    tag = str(release.get("tag_name") or "")
    assets = [a for a in release.get("assets") or [] if isinstance(a, dict)]
    asset = pick_mrbot_asset(assets, ref.app)
    if not tag.startswith("v") or not VERSION_RE.fullmatch(tag[1:]) or asset is None:
        return None
    mrbot_url = str(asset.get("browser_download_url") or "")
    segments = _owned_release_segments(mrbot_url, ref, gh)
    if segments is None:
        return None
    sig = next((a for a in assets if a.get("name") == f"{asset.get('name')}{SIG_SUFFIX}"), None)
    sig_url = str(sig.get("browser_download_url") or "") if sig is not None else ""
    if sig_url and _owned_release_segments(sig_url, ref, gh) is None:
        sig_url = ""
    size = asset.get("size")
    owner = segments[1]
    if not sig_url:
        signer = ""
    elif personal:
        signer = owner
    elif personal is None:
        signer = _release_author(release) or owner
    else:
        signer = _release_author(release)
    return VersionEntry(
        version=tag[1:],
        mrbot_url=mrbot_url,
        sha256="",
        size=size if isinstance(size, int) and not isinstance(size, bool) and size >= 0 else 0,
        sig_url=sig_url or None,
        published_at=str(release.get("published_at") or ""),
        signed_by=signer,
    )


def _check_api_asset_url(url: str, ref: AppRef, gh: GitHubClient, what: str) -> str:
    """The API download path must belong to the same repo as the ref (private apps)."""
    prefix = gh.asset_api_prefix(ref.handle, ref.app).lower()
    if not url.isascii() or not url.lower().startswith(prefix) or not url[len(prefix):].isdigit():
        raise NotInstallableRelease(
            f"refusing {what} for {ref.key}: {url} is not an asset of {gh.repo_url(ref.handle, ref.app)}"
        )
    return url


def _release_creator(release: dict[str, Any]) -> str:
    """The login GitHub records as the release's creator (a bot's ``name[bot]`` included), or ""."""
    author = release.get("author")
    return str(author.get("login") or "") if isinstance(author, dict) else ""


def _release_author(release: dict[str, Any]) -> str:
    """The creator when it is a user account (the only kind that can hold signing keys), else ""."""
    login = _release_creator(release)
    return login if HANDLE_RE.fullmatch(login) else ""


def _github_signer(ref: AppRef, repo: dict[str, Any], release: dict[str, Any], *, signed: bool) -> str:
    """Whose keys verify a release found directly on GitHub.

    A personal app is signed by its owner, so a collaborator's release must still verify against the owner's keys.
    An organization's app is signed by the member GitHub records as the release's creator.
    """
    if str((repo.get("owner") or {}).get("type") or "") != "Organization":
        return ""
    creator = _release_creator(release)
    author = _release_author(release)
    if signed and creator and not author:
        raise VerifyError(
            f"release v{ref.version or '?'} of {ref.key} was created by @{creator} (an app or bot), whose "
            "signature nobody can verify — the publisher must push from a member's login"
        )
    return author


def _resolve_from_github(ref: AppRef, gh: GitHubClient) -> Resolved:
    url = gh.repo_url(ref.handle, ref.app)
    repo = gh.get_repo(ref.handle, ref.app)
    if repo is None:
        if gh.token:
            hint = "If it's a private app, the account you're logged in with can't see it."
        else:
            hint = "If it's a private app, run `monorobot login` with an account that can see it."
        raise NotFoundError(f"{ref} isn't in the store, and {url} doesn't exist.\n{hint}")
    private = bool(repo.get("private"))
    if ref.version:
        release = gh.get_release_by_tag(ref.handle, ref.app, f"v{ref.version}")
    else:
        release = newest_release(gh.list_releases(ref.handle, ref.app, limit=100), ref.app)
    if release is None:
        which = f"no release v{ref.version}" if ref.version else "no releases yet"
        raise NotFoundError(f"{ref} isn't in the store, and {url} has {which}.")
    assets = release.get("assets") or []
    asset = pick_mrbot_asset(assets, ref.app)
    if asset is None:
        raise NotFoundError(f"release {release.get('tag_name')} of {ref.key} has no .mrbot asset")
    version = _version_from_tag(str(release.get("tag_name") or ""), ref)
    mrbot_url = str(asset.get("browser_download_url") or "")
    handle = _check_owned_url(mrbot_url, ref, gh, "release asset")
    sig = next((a for a in assets if a.get("name") == f"{asset['name']}{SIG_SUFFIX}"), None)
    sig_url = str(sig.get("browser_download_url")) if sig else None
    if sig_url:
        _check_owned_url(sig_url, ref, gh, "release signature")
    api_asset_url = sig_api_url = None
    if private:
        api_asset_url = _check_api_asset_url(str(asset.get("url") or ""), ref, gh, "release asset")
        if sig is not None:
            sig_api_url = _check_api_asset_url(str(sig.get("url") or ""), ref, gh, "release signature")
    size = asset.get("size")
    return Resolved(
        handle=handle,
        version=version,
        mrbot_url=mrbot_url,
        sig_url=sig_url,
        sha256=None,
        size=size if isinstance(size, int) and not isinstance(size, bool) else None,
        source="github",
        private=private,
        api_asset_url=api_asset_url,
        sig_api_url=sig_api_url,
        signed_by=_github_signer(AppRef(handle, ref.app, version), repo, release, signed=sig is not None),
        published_at=str(release.get("published_at") or ""),
    )


def resolve_release(ref: AppRef, gh: GitHubClient) -> Resolved:
    """``ref`` from its repo's releases only, never the catalog: an app the catalog doesn't list."""
    return _resolve_from_github(ref, gh)


def _asset_filename(url: str, fallback: str) -> str:
    name = Path(urllib.parse.unquote(url.rsplit("/", 1)[-1])).name
    return name if _SAFE_ASSET_NAME_RE.fullmatch(name) else fallback


def _trusted_path(cache_dir: Path) -> Path:
    return cache_dir / TRUSTED_SIGNERS_FILENAME


def load_trusted_signers(cache_dir: Path) -> dict[str, str]:
    """Handles (lowercase) whose signatures have verified before, each with the ISO timestamp of the first success."""
    try:
        data = json.loads(_trusted_path(cache_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(k).lower(): str(v) for k, v in data.items() if isinstance(k, str)}


def _remember_trusted_signer(cache_dir: Path, handle: str) -> None:
    trusted = load_trusted_signers(cache_dir)
    if handle.lower() in trusted:
        return
    trusted[handle.lower()] = datetime.now(UTC).isoformat(timespec="seconds")
    path = _trusted_path(cache_dir)
    ensure_private_dir(path.parent)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    _discard(tmp)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(tmp, flags, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(json.dumps(trusted, indent=2, sort_keys=True) + "\n")
        os.replace(tmp, path)
    except BaseException:
        _discard(tmp)
        raise


@dataclass(frozen=True)
class _Fetch:
    url: str
    headers: dict[str, str]
    refresh: Callable[[], str] | None


def _fetch_plan(gh: GitHubClient, public_url: str | None, api_url: str | None, private: bool) -> _Fetch | None:
    if public_url is None:
        return None
    if not private:
        return _Fetch(public_url, {}, None)
    if api_url is None:
        raise StoreError("private app without an API download path — cannot fetch")
    url, headers = gh.resolve_asset_download(api_url)
    if headers:
        # GitHub streams the bytes itself, and that link doesn't expire.
        return _Fetch(url, headers, None)

    def refresh() -> str:
        fresh_url, fresh_headers = gh.resolve_asset_download(api_url)
        if fresh_headers:
            raise StoreError("GitHub stopped redirecting this asset mid-download — run the command again")
        return fresh_url

    return _Fetch(url, {}, refresh)


def _verify_signature(
    tarball: Path,
    sig_url: str | None,
    ref: AppRef,
    gh: GitHubClient,
    *,
    cache_dir: Path,
    require_signed: bool,
    allow_unsigned: bool,
    warnings: list[str],
    sig_fetch: _Fetch | None = None,
    signer: str = "",
    signed_before: bool = False,
) -> tuple[bool, str]:
    """Verify ``tarball`` against its signature, or refuse it unsigned. Returns ``(signed, note)``.

    An unsigned package from a maker who signed before is a signer change. That is checked first,
    so ``require_signed`` still answers with the reason that applies. A check that fails while GitHub
    is busy is rate limited or offline, never "not trusted".
    """
    signer = signer or ref.handle
    if sig_url is None:
        trusted = ref.handle.lower() in load_trusted_signers(cache_dir)
        if (trusted or signed_before) and not allow_unsigned:
            raise SignerChangedError(
                f"{ref.handle} has published signed releases before, but {ref} is unsigned — refusing. "
                "If that is expected, pass --allow-unsigned."
            )
        if require_signed:
            raise UnsignedError(f"{ref} is not signed and --require-signed was given")
        note = "the author has not signed this release"
        warnings.append(note)
        return False, note

    sig_path = tarball.with_name(tarball.name + SIG_SUFFIX)
    _discard(sig_path)
    plan = sig_fetch or _Fetch(sig_url, {}, None)
    try:
        download(
            plan.url, sig_path, headers=plan.headers, max_bytes=MAX_SIG_BYTES,
            resume_key=sig_url, refresh_url=plan.refresh,
        )
    except NotFoundError as exc:
        raise VerifyError(
            f"{ref} is listed as signed but its signature file is missing ({sig_url}) — "
            "it may have been stripped or deleted; refusing to install"
        ) from exc
    try:
        found = signer_keys.lookup(gh, signer, cache_dir=cache_dir)
    except NotFoundError as exc:
        _discard(tarball, sig_path)
        raise VerifyError(
            f"{ref} is signed by {signer!r}, but GitHub publishes no keys for that name (no such user, or an "
            "organization — only a member's account can sign); refusing to install"
        ) from exc
    except StoreError:
        _discard(tarball, sig_path)
        raise
    if found.busy is not None and not found.keys:
        _discard(tarball, sig_path)
        raise _keys_unavailable(found, ref, "and no copy of them from the last 24 hours is kept here")
    try:
        confirmation = verify_file(tarball, sig_path, principal=signer, public_keys=found.keys)
    except SigningError as exc:
        _discard(tarball, sig_path)
        if found.busy is not None:
            raise _keys_unavailable(found, ref, "and the signature doesn't match the keys known here") from exc
        raise VerifyError(str(exc)) from exc
    if found.copy_at is not None:
        age = _format_age(signer_keys.now_ms() - found.copy_at)
        warnings.append(f"GitHub is busy, so the signature was checked against {signer}'s keys as GitHub "
                        f"gave them {age} ago")
    if signer.lower() != ref.handle.lower():
        confirmation = f"{confirmation} (publishing for {ref.handle})"
    _remember_trusted_signer(cache_dir, ref.handle)
    return True, confirmation


def _format_age(ms: float) -> str:
    minutes = max(1, int(ms // 60_000))
    if minutes < 60:
        return f"{minutes} minute{'s' if minutes != 1 else ''}"
    hours = minutes // 60
    return f"{hours} hour{'s' if hours != 1 else ''}"


def _keys_unavailable(found: signer_keys.SignerKeys, ref: AppRef, why: str) -> StoreError:
    """The error of a check GitHub's busy answer kept from being made: offline or rate limited, never "not trusted"."""
    busy = found.busy
    assert busy is not None
    answer = f"HTTP {busy.status}" if busy.status else "no answer"
    text = (f"{found.login}'s signing keys couldn't be fetched from GitHub to check {ref} ({answer}), {why}. "
            "Nothing was installed")
    if busy.offline:
        return NetworkError(f"{text}. Check the connection, then try again")
    return GitHubError(busy.status, f"{text}. GitHub is busy: try again in a few minutes", busy.url,
                       rate_limited=True)


def _cross_check(manifest: Manifest, pinned: AppRef, resolved: Resolved) -> None:
    if manifest.name != pinned.app:
        raise StoreError(
            f"refusing to install: release of {pinned.key} contains an app named {manifest.name!r} "
            f"(it would overwrite ~/.monorobot/apps/{manifest.name})"
        )
    if manifest.version != resolved.version:
        raise StoreError(
            f"refusing to install: release tag says {resolved.version} but the manifest says "
            f"{manifest.version} — the release tag must be v{manifest.version}"
        )
    if manifest.author.handle and manifest.author.handle.lower() != pinned.handle.lower():
        raise StoreError(
            f"refusing to install: manifest author {manifest.author.handle!r} doesn't match publisher {pinned.handle!r}"
        )


def pull(
    ref_text: str,
    *,
    gh: GitHubClient,
    apps_root: Path | None = None,
    cache_dir: Path | None = None,
    force: bool = False,
    replace: bool = False,
    replace_other: bool = False,
    require_signed: bool = False,
    allow_unsigned: bool = False,
    refresh: bool = False,
    install: bool = True,
    catalog_url: str | None = None,
    workers: int = DEFAULT_WORKERS,
    progress: Progress | None = None,
    log: Log = lambda _msg: None,
    before_download: Callable[[AppRef, Resolved], None] | None = None,
    on_step: Step | None = None,
) -> PullResult:
    """Resolve, download and verify ``ref_text``, then install it unless ``install=False``.

    ``before_download`` sees the resolved release before any byte is fetched, and may raise to stop.
    An existing install that would be refused is refused before downloading. ``replace`` is an update:
    the same app is replaced and the compat check still runs (``force`` skips it). ``on_step`` hears
    ``"download"`` and ``"verify"``.
    """
    step = on_step or (lambda _name: None)
    ref = AppRef.parse(ref_text)
    cache_dir = cache_dir or cache_root()
    warnings: list[str] = []

    resolved = _resolve_from_catalog(
        ref, gh, catalog_url=catalog_url, cache_dir=cache_dir, refresh=refresh, warnings=warnings,
    )
    if resolved is None:
        resolved = _resolve_from_github(ref, gh)
        warnings.append(
            "resolved from GitHub releases (not in the catalog yet) — sha256 comes from the download itself"
        )
    pinned = AppRef(resolved.handle, ref.app, resolved.version)
    log(f"Resolved {pinned} via {resolved.source}")
    if install:
        check_install_target(
            pinned.app, InstallOrigin("store", owner=pinned.handle, version=resolved.version),
            apps_root=apps_root, force=force, replace=replace, replace_other=replace_other,
        )
    if before_download is not None:
        before_download(pinned, resolved)

    target_dir = _download_dir(cache_dir, pinned.handle, pinned.app, resolved.version)
    if not target_dir.resolve().is_relative_to(cache_dir.resolve()):
        raise StoreError(f"refusing to write outside the cache for {pinned}")
    tarball = target_dir / _asset_filename(resolved.mrbot_url, f"{pinned.app}-{resolved.version}.mrbot")
    if resolved.private and not gh.token:
        raise StoreError(f"{pinned.key} is a private app — run `monorobot login` as a collaborator to install it")
    step("download")
    plan = _fetch_plan(gh, resolved.mrbot_url, resolved.api_asset_url, resolved.private)
    assert plan is not None
    try:
        fetched = download(
            plan.url, tarball,
            expected_sha256=resolved.sha256, expected_size=resolved.size,
            headers=plan.headers, workers=workers, progress=progress,
            resume_key=resolved.mrbot_url, refresh_url=plan.refresh,
        )
    except NotFoundError as exc:
        if resolved.source == "catalog" and not gh.token:
            # Signed out, a listed app's package answers 404 when its repo is private.
            raise AuthError("This app is private. Sign in with an account that can see it.") from exc
        if resolved.source == "catalog":
            raise NotFoundError(
                f"the catalog lists {pinned} but its package is gone ({resolved.mrbot_url}) — "
                "the release may have been deleted; try again with --refresh"
            ) from exc
        raise
    log("Using cached download" if fetched.cached else f"Downloaded {format_size(fetched.size)}")

    step("verify")
    sig_fetch = _fetch_plan(gh, resolved.sig_url, resolved.sig_api_url, resolved.private)
    signed, note = _verify_signature(
        tarball, resolved.sig_url, pinned, gh,
        cache_dir=cache_dir, require_signed=require_signed, allow_unsigned=allow_unsigned, warnings=warnings,
        sig_fetch=sig_fetch, signer=resolved.signer, signed_before=resolved.signed_before,
    )

    try:
        try:
            manifest = read_manifest(tarball)
        except InstallError as exc:
            raise StoreError(str(exc)) from exc
        _cross_check(manifest, pinned, resolved)
    except StoreError:
        _discard(tarball, tarball.with_name(tarball.name + SIG_SUFFIX))
        raise

    result = PullResult(
        ref=pinned,
        manifest=manifest,
        tarball=tarball,
        source=resolved.source,
        sha256=fetched.sha256,
        size=fetched.size,
        signed=signed,
        signature_note=note,
        cached=fetched.cached,
        private=resolved.private,
        signed_by=resolved.signer if signed else "",
        warnings=warnings,
    )
    if install:
        dest, _ = install_mrbot(
            tarball, apps_root=apps_root, force=force, replace=replace, replace_other=replace_other,
            origin=result.origin, cache_dir=cache_dir, progress=progress, log=log,
        )
        result.installed_to = dest
    return result


__all__ = [
    "PullResult", "Resolved", "cached_download_origin", "latest_version_tag_release", "listed_private",
    "load_trusted_signers", "newest_release", "pick_mrbot_asset", "pull", "refuse_private", "release_version",
    "resolve_release",
]

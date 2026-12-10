"""``monorobot store push``: publish an app as a GitHub release on ``<publisher>/<app>``, then list it.

The release is created as a draft, the ``.mrbot`` (and ``.sig``) uploaded, then published: a draft owns no tag,
so a failed upload leaves nothing behind. Versions are immutable: a re-run for a released version uploads
nothing and only refreshes the store listing.
"""

from __future__ import annotations

import tempfile
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from monorobot.packaging.build import BuildError, _read_project_meta, build_mrbot, large_weight_advice
from monorobot.packaging.hashing import SHA256_HEX_RE, sha256_file
from monorobot.packaging.install import InstallError, parse_release, read_manifest
from monorobot.packaging.manifest import Manifest
from monorobot.packaging.remote import LARGE_BUNDLED_WEIGHT_BYTES, parse_pinned_url
from monorobot.packaging.signing import (
    SIG_SUFFIX,
    SigningError,
    default_key_path,
    sig_path_for,
    sign_file,
    verify_file,
)
from monorobot.packaging.store_media import StoreImages, media_of, read_store_images
from monorobot.paths import cache_root, tilde
from monorobot.store.catalog import (
    HANDLE_RE,
    VERSION_RE,
    Catalog,
    VersionEntry,
    read_store_catalog,
)
from monorobot.store.download import download
from monorobot.store.errors import (
    GitHubError,
    HubError,
    NotFoundError,
    PushError,
    StoreError,
    StoreOff,
    StoreRefused,
    StoreUnavailable,
    VerifyError,
)
from monorobot.store.github import GitHubClient
from monorobot.store.hub import check_public
from monorobot.store.keys import key_is_registered, read_local_key
from monorobot.store.members import current_login
from monorobot.store.orgs import org_standing, unknown_words
from monorobot.store.peek import PeekError, manifest_from_prefix
from monorobot.store.pull import pick_mrbot_asset
from monorobot.store.storeapi import (
    HELD_NOTE,
    LISTED_NOTE,
    Listed,
    list_version,
    listing_body,
    still_listed_note,
    store_off_words,
    store_url,
    unavailable_note,
)
from monorobot.units import format_size

Log = Callable[[str], None]
Step = Callable[[str], None]

# GitHub's per-asset ceiling.
MAX_ASSET_BYTES = 2 * 1024**3
APP_TOPIC = "monorobot-app"
NOT_LISTED = "release published, not listed in the store (--no-list)"


@dataclass
class PushResult:
    handle: str
    name: str
    version: str
    repo_url: str
    release_url: str
    mrbot_url: str
    sig_url: str | None
    sha256: str
    size: int
    created_repo: bool = False
    private: bool = False
    uploaded: bool = True
    catalog_note: str | None = None
    dry_run: bool = False
    signed_by: str = ""
    warnings: list[str] = field(default_factory=list)
    listed: bool = False
    listed_now: bool = False
    held: bool = False
    # The store couldn't take the listing after the release went out: running the same push again lists it.
    unavailable: bool = False
    # The version is released with these bytes and signed, but the store doesn't list it yet: this run lists it.
    relist: bool = False

    @property
    def ref(self) -> str:
        return f"{self.handle}/{self.name}@{self.version}"

    @property
    def organization(self) -> bool:
        return self.signed_by.lower() != self.handle.lower()


def _validate_version(version: str) -> None:
    """Versions become git tags and branch names; refuse anything git would."""
    version = version.strip()
    bad = (
        not VERSION_RE.fullmatch(version)
        or ".." in version
        or version.endswith((".", ".lock"))
    )
    if bad:
        raise StoreError(
            f"version {version!r} can't be used as a release tag — use letters, digits, '.', '-' or '+' "
            "(e.g. 0.3.1, 1.0.0rc1) in pyproject.toml"
        )


def _configured_publisher(source: Path) -> str | None:
    if not source.is_dir():
        return None
    try:
        _name, _version, _proj, tool = _read_project_meta(source)
    except BuildError as exc:
        raise StoreError(f"build failed: {exc}") from exc
    value = tool.get("publisher")
    if value is None or value == "":
        return None
    if not isinstance(value, str) or not HANDLE_RE.fullmatch(value.strip()):
        raise StoreError(
            f"pyproject.toml: `[tool.monorobot] publisher` must be a GitHub login or organization (got {value!r})"
        )
    return value.strip()


def _resolve_publisher(gh: GitHubClient, *, login: str, owner: str | None, source: Path) -> str:
    """Namespace the app is published under: the login, or an organization it belongs to.

    Explicit ``owner`` wins over the project's configured publisher, which wins over the login.
    Another user's account is never a valid publisher.
    """
    wanted = (owner or "").strip() or _configured_publisher(source)
    if wanted is None:
        if not source.is_dir():
            try:
                wanted = read_manifest(source).author.handle or None
            except InstallError as exc:
                raise StoreError(str(exc)) from exc
        if wanted is None:
            return login
    if not HANDLE_RE.fullmatch(wanted):
        raise StoreError(f"{wanted!r} is not a valid GitHub login or organization name")
    if wanted.lower() == login.lower():
        return login
    account = gh.get_account(wanted)
    if account is None:
        raise StoreError(f"no GitHub user or organization named {wanted!r}")
    canonical = str(account.get("login") or wanted)
    if str(account.get("type") or "") != "Organization":
        raise PushError(
            f"{canonical} is a personal account — you are logged in as {login} and can publish under "
            f"{login}/ or under an organization you belong to, not under another user", reason="forbidden",
        )
    return canonical


def _prepare_tarball(source: Path, publisher: str, log: Log) -> tuple[Path, Manifest]:
    if source.is_dir():
        try:
            _name, version, _proj, _tool = _read_project_meta(source)
        except BuildError as exc:
            raise StoreError(f"build failed: {exc}") from exc
        _validate_version(version)
        log(f"Building {source.name} as {publisher}")
        try:
            tarball = build_mrbot(source, author_handle=publisher, log=log)
        except BuildError as exc:
            raise StoreError(f"build failed: {exc}") from exc
        return tarball, read_manifest(tarball)
    try:
        manifest = read_manifest(source)
    except InstallError as exc:
        raise StoreError(str(exc)) from exc
    for entry in manifest.bundled_weights:
        if entry.size >= LARGE_BUNDLED_WEIGHT_BYTES:
            log("warning: " + large_weight_advice(entry, manifest.name))
    if not manifest.author.handle:
        raise StoreError(
            f"{source.name} has no author in its manifest — push the project directory instead "
            f"(push rebuilds it with the publisher's handle), or rebuild with `monorobot build --author {publisher}`"
        )
    if manifest.author.handle.lower() != publisher.lower():
        raise StoreError(
            f"{source.name} was built for author {manifest.author.handle!r} but is being published as {publisher!r}"
        )
    return source, manifest


def _signature_for(
    tarball: Path, *, sign: bool | None, key_path: Path | None, gh: GitHubClient, handle: str, log: Log,
) -> Path | None:
    """Sign, or reuse a signature, according to the mode.

    ``sign=False`` publishes unsigned. ``sign=True`` or a ``key_path`` signs with that key, after checking
    the key is on the author's GitHub account. ``sign=None`` with no key reuses a verified signature left
    beside a prebuilt tarball, or publishes unsigned.
    """
    if sign is False:
        return None
    if key_path is not None or sign is True:
        path = key_path if key_path is not None else default_key_path()
        local = read_local_key(path)
        if local is None:
            raise VerifyError(
                f"signing key {path} not found — run `monorobot login` to set one up, or pass --no-sign"
            )
        if not key_is_registered(gh, handle, local):
            raise VerifyError(
                f"{path} is not registered on github.com/{handle}, so nobody could verify the signature. "
                "Run `monorobot login` to register it (or pass --no-sign to publish unsigned)."
            )
        try:
            sig = sign_file(tarball, path)
        except SigningError as exc:
            raise VerifyError(str(exc)) from exc
        log(f"Signed {tarball.name} with {tilde(path)}")
        return sig
    existing = sig_path_for(tarball)
    if not existing.is_file():
        return None
    # A signature left beside a rebuilt tarball would be stale: prove it matches before shipping it.
    try:
        verify_file(tarball, existing, principal=handle, public_keys=gh.fetch_ssh_keys(handle))
    except SigningError as exc:
        raise VerifyError(
            f"{existing.name} does not verify for {handle} ({exc}). Run `monorobot login` to set up a "
            f"registered key and push again, or delete {existing.name} to publish unsigned"
        ) from exc
    log(f"Using existing signature {existing.name} (verified)")
    return existing


def _store_lists(handle: str, name: str, version: str, sha256: str) -> bool:
    try:
        entry = read_store_catalog().get(f"{handle}/{name}")
    except StoreUnavailable:
        return False
    listed = entry.versions.get(version) if entry is not None else None
    return listed is not None and listed.sha256.lower() == sha256.lower()


def _same_bytes(asset: dict[str, Any], sha256: str) -> bool:
    digest = str(asset.get("digest") or "")
    return digest.startswith("sha256:") and digest[7:].lower() == sha256.lower()


def _unlisted_signed(release: dict[str, Any], asset: dict[str, Any], *, handle: str, name: str, version: str) -> bool:
    """A release with its signature that the store doesn't list yet (its listing failed)."""
    signed = f"{asset.get('name')}{SIG_SUFFIX}" in {a.get("name") for a in release.get("assets") or []}
    if not signed or store_url() is None:
        return False
    try:
        entry = read_store_catalog().get(f"{handle}/{name}")
    except StoreError:
        return False
    return entry is None or version not in entry.versions


def _sha_rebuilt_as_released(source: Path, asset: dict[str, Any], *, publisher: str, log: Log) -> str | None:
    """sha256 of the project built again with the released package's build time, or None if that can't be done.

    The build time comes from the files' times, so touching a file (a save, a checkout) changes the bytes
    though nothing else did: built at the released time, the same sources give the released bytes again.
    Each failure logs its reason: the refusal that follows says to raise the version, and a retry may be enough.
    """
    try:
        released = manifest_from_prefix(str(asset.get("browser_download_url") or ""))
        stamp = int(datetime.fromisoformat(released.created).timestamp())
    except (PeekError, ValueError, OverflowError) as exc:
        log(f"Couldn't read the released package's build time, so it can't be compared: {exc}")
        return None
    if not 0 <= stamp < 1 << 32:
        log(f"The released package's build time is out of range ({stamp}), so it can't be compared")
        return None
    log("Building it again with the released package's build time, to compare")
    with tempfile.TemporaryDirectory(prefix="monorobot-relist-") as out:
        try:
            tarball = build_mrbot(source, out_dir=Path(out), author_handle=publisher, build_time=stamp)
            return sha256_file(tarball)[0]
        except (BuildError, OSError) as exc:
            log(f"Couldn't build it again to compare with the released package: {exc}")
            return None


def _rebuilt_matches(asset: dict[str, Any], folder: Path | None, *, publisher: str, log: Log) -> bool:
    """Whether ``folder`` built at the released time gives the released asset's bytes.

    Not tried without a folder, or when GitHub gives no sha256 digest to compare with.
    """
    if folder is None or not str(asset.get("digest") or "").startswith("sha256:"):
        return False
    rebuilt = _sha_rebuilt_as_released(folder, asset, publisher=publisher, log=log)
    return rebuilt is not None and _same_bytes(asset, rebuilt)


def _previously_signed(handle: str, name: str) -> bool | None:
    """Whether the store lists a signed version of the app: None when the store is on and its catalog can't be read
    (unknown). With the store off, False: nothing could have listed it."""
    if store_url() is None:
        return False
    try:
        entry = read_store_catalog().get(f"{handle}/{name}")
    except StoreError:
        return None
    return entry is not None and any(v.signed for v in entry.versions.values())


def _release_notes(manifest: Manifest, handle: str, sha256: str, signed: bool, *, signer: str = "") -> str:
    lines = [manifest.description.strip() or f"{manifest.name} {manifest.version}", ""]
    lines += ["Install with monorobot:", "", "```"]
    lines += [f"monorobot pull {handle}/{manifest.name}@{manifest.version}", "```", ""]
    if manifest.compat.robots:
        lines.append(f"- robots: {', '.join(manifest.compat.robots)}")
    if manifest.devices.required:
        lines.append(f"- devices: {', '.join(manifest.devices.required)}")
    perms = manifest.permissions
    asks = []
    if perms.network:
        asks.append("network")
    if perms.filesystem_write:
        asks.append("filesystem write: " + ", ".join(perms.filesystem_write))
    if perms.gpu != "no":
        asks.append(f"gpu ({perms.gpu})")
    lines.append(f"- permissions: {'; '.join(asks) if asks else 'none'}")
    needs_mr = manifest.compat.monorobot or "any"
    needs_py = manifest.compat.python or "any"
    lines.append(f"- requires: monorobot {needs_mr}, python {needs_py}")
    lines.append(f"- sha256: `{sha256}`")
    if signed:
        who = f"@{signer}" if signer else "the author"
        lines.append(f"- signed: yes (SSH signature by {who}, verified against their GitHub keys)")
    else:
        lines.append("- signed: no")
    return "\n".join(lines) + "\n"


Visibility = str | Callable[[], str] | None


def _create_repo(
    gh: GitHubClient, handle: str, manifest: Manifest, *, login: str, private: bool,
) -> dict[str, Any]:
    if handle.lower() == login.lower():
        return gh.create_repo(manifest.name, description=manifest.description, private=private)
    repo_url = gh.repo_url(handle, manifest.name)
    kind = "private" if private else "public"
    try:
        return gh.create_org_repo(handle, manifest.name, description=manifest.description, private=private)
    except NotFoundError as exc:
        raise StoreError(
            f"{login} is not a member of the {handle} organization (or the token can't see it) — "
            f"ask an owner to add you, or create {repo_url} on GitHub and push again"
        ) from exc
    except GitHubError as exc:
        if exc.status != 403:
            raise
        raise StoreError(
            f"{handle} does not let you create {kind} repositories — "
            f"ask an organization owner to create {repo_url} (or to allow members to create {kind} "
            "repositories), then push again"
        ) from exc


STORE_IS_PUBLIC = "The store is public, so a private app can't be listed in it."


def _wait_until(check: Callable[[], bool], *, attempts: int, sleep: Callable[[float], None]) -> bool:
    for i in range(attempts):
        if check():
            return True
        if i < attempts - 1:
            sleep(min(1.0 * (i + 1), 3.0))
    return False


def require_store_for_listing(*, again: str) -> None:
    """``StoreOff`` before anything is created when the version would be listed and there is no store to list it."""
    if store_url() is None:
        raise StoreOff(f"{store_off_words()} Nothing can list it while the store is off: unset it, or {again}.")


def _weights_for_audience(
    manifest: Manifest, *, handle: str, private: bool, new_repo: bool, warnings: list[str],
    state: str = "is public",
) -> None:
    """Make sure the people who can install the app can also download its referenced weights.

    Checked anonymously, the way their installs will see it, before anything is created on GitHub.
    """
    if not manifest.remote_weights:
        return
    try:
        results = check_public(manifest.remote_weights)
    except HubError as exc:
        raise StoreError(f"can't check the app's weights on Hugging Face ({exc}) — try again") from exc
    app = f"{handle}/{manifest.name}"
    for item in results:
        ref = parse_pinned_url(item.entry.url)
        repo = ref.repo_id
        if item.problem == "mismatch":
            raise StoreError(f"{item.message} — rebuild the app so it records the file Hugging Face serves now")
        if item.problem == "gated":
            warnings.append(f"{item.message} (they'll be told how when they install)")
        elif item.problem == "private" and private:
            warnings.append(
                f"{item.entry.path} comes from {repo}, which is private on Hugging Face — collaborators also need "
                "access to it there, and to log in with `hf auth login` on their machine"
            )
        elif item.problem == "private":
            hint = "\nOr publish the app privately with: monorobot push --private" if new_repo else ""
            raise PushError(
                f"{app} {state}, but {item.entry.path} comes from {repo}, a private or missing Hugging Face "
                f"repo — nobody else could install the app. Nothing was published.\n"
                f"Make it public at {ref.repo_url}/settings and run the same command again.{hint}",
                reason="weights_private",
            )


def _ensure_repo(
    gh: GitHubClient,
    handle: str,
    manifest: Manifest,
    *,
    login: str,
    visibility: Visibility,
    dry_run: bool,
    log: Log,
    sleep: Callable[[float], None],
    before_create: Callable[[bool], None] | None = None,
) -> tuple[dict[str, Any], bool]:
    repo_url = gh.repo_url(handle, manifest.name)
    repo = gh.get_repo(handle, manifest.name)
    if repo is not None:
        perms = repo.get("permissions") or {}
        if perms and not perms.get("push", False):
            who = f" — only members of {handle} with write access can publish there" if handle != login else ""
            raise PushError(f"you don't have push access to {repo_url}{who}", reason="forbidden")
        if repo.get("archived"):
            raise PushError(f"{repo_url} is archived — unarchive it to publish", reason="forbidden")
        is_private = bool(repo.get("private"))
        if isinstance(visibility, str) and visibility == "public" and is_private:
            raise PushError(
                f"{repo_url} is private — run `monorobot store publish {handle}/{manifest.name}` to make it public",
                reason="repo_is_private",
            )
        if isinstance(visibility, str) and visibility == "private" and not is_private:
            raise PushError(
                f"{repo_url} is already public; change its visibility on GitHub if you want it private",
                reason="repo_is_public",
            )
        default_branch = str(repo.get("default_branch") or "main")
        if gh.get_branch_sha(handle, manifest.name, default_branch) is None:
            raise PushError(
                f"{repo_url} exists but has no commits, so GitHub can't attach a release to it — "
                "push a README to it, or delete it and let `monorobot push` create it",
                reason="repo_empty",
            )
        return repo, False
    if dry_run:
        log(f"Would create repository {repo_url}")
        return {"default_branch": "main", "private": visibility == "private"}, True
    choice = visibility() if callable(visibility) else visibility
    if choice not in ("public", "private"):
        raise StoreError(
            f"{repo_url} doesn't exist yet — say whether the new app is public (listed in the store) "
            "or private (collaborators only): pass --public or --private"
        )
    if before_create is not None:
        before_create(choice == "private")
    log(f"Creating {choice} repository {repo_url}")
    repo = _create_repo(gh, handle, manifest, login=login, private=choice == "private")
    default_branch = str(repo.get("default_branch") or "main")
    # auto_init commits asynchronously; releases need a commit to tag.
    ready = _wait_until(
        lambda: gh.get_branch_sha(handle, manifest.name, default_branch) is not None,
        attempts=8, sleep=sleep,
    )
    if not ready:
        raise PushError(f"GitHub created {repo_url} but it isn't ready yet — re-run push in a moment",
                        reason="repo_not_ready")
    return repo, True


def _add_app_topic(gh: GitHubClient, handle: str, name: str, log: Log) -> None:
    """Best effort: a failure is one warning line, and the push goes on."""
    try:
        gh.add_topic(handle, name, APP_TOPIC)
    except StoreError as exc:
        log(
            f"warning: could not add the {APP_TOPIC} topic to {gh.repo_url(handle, name)} ({exc}); "
            "the desktop app lists the app under your account once the repo has it"
        )


def _delete_stale_drafts(gh: GitHubClient, handle: str, name: str, tag: str, log: Log) -> None:
    for release in gh.list_releases(handle, name, limit=100):
        if release.get("draft") and release.get("tag_name") == tag:
            log(f"Removing an unfinished draft of {tag} from an earlier attempt")
            try:
                gh.delete_release(handle, name, int(release["id"]))
            except StoreError:
                pass


def _store_images(source: Path, *, warnings: list[str]) -> StoreImages | None:
    """The ``[tool.monorobot.store]`` images of a project folder that pass their checks; None for a ``.mrbot``."""
    if not source.is_dir():
        return None
    try:
        _name, _version, _proj, tool = _read_project_meta(source)
    except BuildError:
        return None
    images = read_store_images(source, tool)
    warnings.extend(
        f"{line}, so it is left out of the store page (use a PNG of 2 MB or less, and at most 5 screenshots)"
        for line in images.left_out
    )
    return images if images.images else None


def _upload_images(
    gh: GitHubClient, handle: str, name: str, release_id: int, images: StoreImages | None, log: Log,
    *, present: Iterable[str] = (),
) -> list[str]:
    """Upload the store images as release assets and return the names uploaded. Names in ``present`` are skipped."""
    skip = set(present)
    uploaded: list[str] = []
    for image in images.images if images is not None else ():
        if image.asset in skip:
            continue
        log(f"Uploading {image.asset} ({image.path})")
        gh.upload_release_asset(handle, name, release_id, image.file, name=image.asset, content_type="image/png")
        uploaded.append(image.asset)
    return uploaded


def _asset_names(release: dict[str, Any] | None) -> list[str]:
    return [str(a.get("name")) for a in (release or {}).get("assets") or [] if isinstance(a, dict)]


def _upload(
    gh: GitHubClient, handle: str, name: str, release_id: int, tarball: Path, sig: Path | None, log: Log,
) -> tuple[str, str | None]:
    size = tarball.stat().st_size
    log(f"Uploading {tarball.name} ({format_size(size)})")
    asset = gh.upload_release_asset(handle, name, release_id, tarball, content_type="application/gzip")
    mrbot_url = str(asset.get("browser_download_url") or "")
    sig_url = None
    if sig is not None:
        sig_asset = gh.upload_release_asset(handle, name, release_id, sig, content_type="application/octet-stream")
        sig_url = str(sig_asset.get("browser_download_url") or "")
    return mrbot_url, sig_url


def _published_asset_urls(
    gh: GitHubClient,
    release: dict[str, Any],
    *,
    handle: str,
    name: str,
    tag: str,
    tarball: Path,
    sig: Path | None,
) -> tuple[str, str | None]:
    assets = release.get("assets") or []

    def url_for(asset_name: str) -> str:
        asset = next((a for a in assets if a.get("name") == asset_name), None)
        url = str((asset or {}).get("browser_download_url") or "")
        if not url or "/releases/download/untagged-" in url:
            url = gh.release_asset_url(handle, name, tag, asset_name)
        return url

    return url_for(tarball.name), (url_for(sig.name) if sig is not None else None)


def _sha_of_uploaded_asset(asset: dict[str, Any], *, handle: str, name: str, version: str, log: Log) -> str:
    """sha256 of an asset that is already on GitHub: from its digest, else by downloading it."""
    digest = str(asset.get("digest") or "")
    if digest.startswith("sha256:") and SHA256_HEX_RE.match(digest[7:]):
        return digest[7:]
    url = str(asset.get("browser_download_url") or "")
    log("Hashing the already-uploaded package")
    asset_name = str(asset.get("name") or f"{name}-{version}.mrbot")
    dest = cache_root() / "mrbot" / handle.lower() / name / version / asset_name
    size = asset.get("size")
    expected = size if isinstance(size, int) and not isinstance(size, bool) else None
    return download(url, dest, expected_size=expected).sha256


def _list_version(
    catalog: Catalog,
    manifest: Manifest,
    *,
    handle: str,
    repo_url: str,
    mrbot_url: str,
    sig_url: str | None,
    sha256: str,
    size: int,
    signed_by: str,
    private: bool,
    published_at: str,
    media: dict[str, Any] | None = None,
) -> VersionEntry:
    """List one version in ``catalog`` the way push does, and return its entry.

    A relisted package keeps its fields as first listed, ``media`` included.
    """
    listed = catalog.get(f"{handle}/{manifest.name}")
    before = listed.versions.get(manifest.version) if listed is not None else None
    relisted = before is not None and before.sha256 == sha256
    app = catalog.upsert_version(
        manifest,
        handle=handle,
        repo_url=repo_url,
        mrbot_url=mrbot_url,
        sha256=sha256,
        size=size,
        sig_url=sig_url,
        published_at=published_at,
        signed_by=signed_by,
    )
    entry = app.versions[manifest.version]
    if private:
        entry.extra["private"] = True
    if media is not None and not relisted:
        entry.extra["media"] = media
    return entry


def catalog_version_entry(
    manifest: Manifest,
    *,
    mrbot_url: str,
    sig_url: str | None,
    sha256: str,
    size: int,
    signed_by: str,
    private: bool,
    published_at: str = "",
    media: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The version entry push lists for a version the store doesn't list yet.

    Test stores build their listings with it, so they match push.
    """
    return _list_version(
        Catalog(), manifest, handle=signed_by, repo_url="", mrbot_url=mrbot_url, sig_url=sig_url, sha256=sha256,
        size=size, signed_by=signed_by, private=private, published_at=published_at, media=media,
    ).to_dict()


def store_listing_body(
    manifest: Manifest,
    *,
    handle: str,
    repo_url: str,
    mrbot_url: str,
    sig_url: str | None,
    sha256: str,
    size: int,
    signed_by: str,
    published_at: str,
    media: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The hosted store's ``POST /v1/listings`` body for one version."""
    catalog = Catalog()
    entry = _list_version(
        catalog, manifest, handle=handle, repo_url=repo_url, mrbot_url=mrbot_url, sig_url=sig_url, sha256=sha256,
        size=size, signed_by=signed_by, private=False, published_at=published_at, media=media,
    )
    app = catalog.get(f"{handle}/{manifest.name}")
    assert app is not None
    return listing_body(
        app.key, manifest.version, entry.to_dict(), description=app.description, robots=app.robots, repo=app.repo,
    )


def listed_note(answer: Listed) -> str:
    return HELD_NOTE if answer.held else LISTED_NOTE


def push(
    source: Path,
    *,
    gh: GitHubClient,
    owner: str | None = None,
    sign: bool | None = None,
    key_path: Path | None = None,
    catalog: bool = True,
    dry_run: bool = False,
    visibility: Visibility = None,
    log: Log = lambda _msg: None,
    sleep: Callable[[float], None] = time.sleep,
    on_step: Step | None = None,
    new_version_only: bool = False,
    check_org: bool = True,
    project: Path | None = None,
) -> PushResult:
    """Publish ``source`` (project dir or built ``.mrbot``) as the token's GitHub login.

    ``owner`` publishes under an organization; the login's key still signs. ``sign`` None signs when ``key_path``
    is given, True insists on a signature, False publishes unsigned. ``visibility`` ("public", "private", or a
    callable that asks) is consulted only when the repository has to be created. A private app is never listed.
    ``catalog`` False publishes the release without listing it. ``new_version_only`` refuses a version released
    already, but for one released with these bytes and signed that the store doesn't list yet (``relist``: its
    listing failed), which it lists. Its bytes are compared built at the released time, from ``source`` or from
    ``project``, the folder a prebuilt ``source`` came from, so a file touched since doesn't count as a change.

    A version that would be listed while the store is off is refused (``StoreOff``) before any repository or
    release is touched. When the store can't take the listing once the release is out, the result says
    ``unavailable``: the same push run again lists it.

    With the store on, a public app under an organization the store knows is pushed only by its active members:
    anyone else gets ``OrgRefused`` before any repository or release is touched (``check_org=False`` skips it,
    for a caller that asked already).
    """
    step: Step = on_step or (lambda _name: None)
    source = source.expanduser().resolve()
    if not source.exists():
        raise StoreError(f"{source}: no such project directory or .mrbot file")

    step("pack")

    login = current_login(gh)
    handle = _resolve_publisher(gh, login=login, owner=owner, source=source)

    tarball, manifest = _prepare_tarball(source, handle, log)
    _validate_version(manifest.version)
    sha256, size = sha256_file(tarball)
    if size > MAX_ASSET_BYTES:
        big = any(w.size >= LARGE_BUNDLED_WEIGHT_BYTES for w in manifest.bundled_weights)
        how = (
            "the warnings above show how for each file" if big else
            'e.g. "weights/model.safetensors" = "hf://<your-hf-username>/<repo>/model.safetensors"'
        )
        raise StoreError(
            f"{tarball.name} is {size / 1024**3:.2f} GiB; GitHub release assets are capped at 2 GiB. "
            "Put the large weight files on Hugging Face and reference them under [tool.monorobot.weights] "
            f"in pyproject.toml — {how}."
        )
    sig = _signature_for(tarball, sign=sign, key_path=key_path, gh=gh, handle=login, log=log)
    warnings: list[str] = []
    signed_before_unknown = False
    if sig is None and sign is not False:
        signed_before = _previously_signed(handle, manifest.name)
        signed_before_unknown = signed_before is None
        if signed_before:
            raise VerifyError(
                f"earlier releases of {handle}/{manifest.name} were signed; an unsigned one would be refused "
                "by everyone who installed them. Run `monorobot login` to set up a signing key, "
                "or pass --no-sign to publish unsigned anyway."
            )
        warnings.append("publishing unsigned — run `monorobot login` to set up a signing key")
    images = None if dry_run else _store_images(source, warnings=warnings)

    def check_listing(private: bool | None) -> None:
        """Before anything is made: what a public release needs. ``private`` None: not chosen yet (a dry run)."""
        if private is None:
            if catalog and sig is not None and store_url() is None:
                warnings.append(f"{store_off_words()} A public release of this app couldn't be listed; "
                                "a private one is fine")
            return
        if not private and signed_before_unknown:
            raise VerifyError(
                f"the store's catalog can't be read now, so it can't be told whether earlier releases of "
                f"{handle}/{manifest.name} were signed. Try again in a few minutes, or sign it: run `monorobot login` "
                "to set up a signing key"
            )
        if catalog and not private and sig is not None:
            require_store_for_listing(again="pass --no-list to publish the release without listing it")

    def check_membership(private: bool) -> None:
        """The store lists an active organization's versions from its active members only: stop before releasing."""
        base = store_url()
        if not check_org or private or not catalog or base is None or handle.lower() == login.lower():
            return
        standing = org_standing(gh.token, handle, base=base)
        if standing.unknown:
            warnings.append(unknown_words(handle))
            log(f"warning: {unknown_words(handle)} ({standing.unknown})")
            return
        refusal = standing.refusal
        if refusal is not None:
            raise refusal

    def check_new_repo(private: bool) -> None:
        _weights_for_audience(
            manifest, handle=handle, private=private, new_repo=True, warnings=warnings, state="would be public",
        )
        check_listing(private)
        check_membership(private)

    step("release")
    repo, created = _ensure_repo(
        gh, handle, manifest, login=login, visibility=visibility, dry_run=dry_run, log=log, sleep=sleep,
        before_create=check_new_repo,
    )
    private = bool(repo.get("private"))
    if not created:
        check_listing(private)
    elif dry_run:
        check_listing((visibility == "private") if isinstance(visibility, str) else None)
    if not created or dry_run:
        check_membership(private)
    if not dry_run:
        _add_app_topic(gh, handle, manifest.name, log)
    if not created:
        _weights_for_audience(manifest, handle=handle, private=private, new_repo=False, warnings=warnings)
    elif dry_run:
        _weights_for_audience(manifest, handle=handle, private=visibility == "private", new_repo=True,
                              warnings=warnings, state="would be public")

    name = manifest.name
    tag = f"v{manifest.version}"
    repo_url = gh.repo_url(handle, name)
    release = gh.get_release_by_tag(handle, name, tag)
    existing_asset = pick_mrbot_asset(release.get("assets") or [], name) if release else None
    relist = (
        existing_asset is not None and release is not None and catalog and not private and sig is not None
        and _unlisted_signed(release, existing_asset, handle=handle, name=name, version=manifest.version)
    )
    if relist and existing_asset is not None and not _same_bytes(existing_asset, sha256):
        # Only a refusal or the desktop check (it passes ``project``) needs to know: a plain rerun, or its
        # dry run, refreshes the listing anyway.
        folder = project or (source if source.is_dir() else None)
        relist = (new_version_only or (dry_run and project is not None)) and _rebuilt_matches(
            existing_asset, folder, publisher=handle, log=log,
        )
    if existing_asset is not None and new_version_only and not relist:
        raise PushError(
            f"{handle}/{name} {tag} is already released: raise the version in pyproject.toml to publish your changes",
            reason="already_published",
        )

    result = PushResult(
        handle=handle,
        name=name,
        version=manifest.version,
        repo_url=repo_url,
        release_url=str((release or {}).get("html_url") or f"{repo_url}/releases/tag/{tag}"),
        mrbot_url=gh.release_asset_url(handle, name, tag, tarball.name),
        sig_url=gh.release_asset_url(handle, name, tag, sig.name) if sig else None,
        sha256=sha256,
        size=size,
        created_repo=created,
        private=private,
        dry_run=dry_run,
        signed_by=login,
        warnings=warnings,
        relist=relist,
    )
    if dry_run:
        result.catalog_note = "dry run — nothing was published"
        if existing_asset is not None:
            result.uploaded = False
            result.catalog_note += (
                " (this version is already released; a real run would only refresh the store listing)"
            )
        return result

    _release_tuple, prerelease = parse_release(manifest.version)
    uploaded_images: list[str] = []
    if release is None:
        _delete_stale_drafts(gh, handle, name, tag, log)
        log(f"Creating release {tag} on {repo_url}")
        draft = gh.create_release(
            handle, name,
            tag=tag,
            name=f"{name} {manifest.version}",
            body=_release_notes(manifest, handle, sha256, signed=sig is not None, signer=login),
            prerelease=prerelease,
            draft=True,
        )
        release_id = int(draft["id"])
        try:
            step("upload")
            _upload(gh, handle, name, release_id, tarball, sig, log)
            uploaded_images = _upload_images(gh, handle, name, release_id, images, log)
            release = gh.publish_release(handle, name, release_id, tag=tag)
        except BaseException as exc:
            log("Upload did not complete — removing the draft so this version can be retried")
            try:
                gh.delete_release(handle, name, release_id)
            except StoreError:
                pass
            if isinstance(exc, GitHubError) and exc.status == 422:
                raise StoreError(
                    f"{tag} was published by another push while this one was uploading — "
                    "re-run push to refresh the store listing"
                ) from exc
            raise
        result.release_url = str(release.get("html_url") or result.release_url)
        # Asset URLs reported while the release is a draft live under `/releases/download/untagged-<hash>/`
        # and stop resolving once it is published.
        result.mrbot_url, result.sig_url = _published_asset_urls(
            gh, release, handle=handle, name=name, tag=tag, tarball=tarball, sig=sig,
        )
    elif existing_asset is None:
        log(f"Release {tag} exists but has no package yet — uploading")
        step("upload")
        result.mrbot_url, result.sig_url = _upload(gh, handle, name, int(release["id"]), tarball, sig, log)
        uploaded_images = _upload_images(
            gh, handle, name, int(release["id"]), images, log, present=_asset_names(release),
        )
    else:
        log(f"{tag} is already released — not uploading; refreshing the store listing")
        result.uploaded = False
        result.mrbot_url = str(existing_asset.get("browser_download_url") or result.mrbot_url)
        asset_size = existing_asset.get("size")
        result.size = asset_size if isinstance(asset_size, int) and not isinstance(asset_size, bool) else size
        result.sha256 = _sha_of_uploaded_asset(
            existing_asset, handle=handle, name=name, version=manifest.version, log=log,
        )
        sig_asset = next(
            (a for a in release.get("assets") or [] if a.get("name") == f"{existing_asset.get('name')}{SIG_SUFFIX}"),
            None,
        )
        result.sig_url = str(sig_asset.get("browser_download_url")) if sig_asset else None
    media = media_of(_asset_names(release) + uploaded_images)

    if catalog and private:
        step("share")
        result.catalog_note = (
            f"private — not listed in the store; collaborators install with "
            f"`monorobot pull {handle}/{name}`, and `monorobot store publish {handle}/{name}` makes it public"
        )
    elif catalog and result.sig_url is None:
        result.catalog_note = (
            "not listed in the store — the store lists signed releases only "
            f"(run `monorobot login` to set up a signing key); `monorobot pull {handle}/{name}` still works"
        )
    elif catalog:
        step("list")
        log("Listing it in the store")
        body = store_listing_body(
            manifest, handle=handle, repo_url=result.repo_url, mrbot_url=result.mrbot_url, sig_url=result.sig_url,
            sha256=result.sha256, size=result.size, signed_by=login,
            published_at=datetime.now(UTC).isoformat(timespec="seconds"), media=media,
        )
        try:
            answer = list_version(gh.token, body, base=store_url())
        except StoreUnavailable as exc:
            result.unavailable = True
            result.catalog_note = unavailable_note(exc, "monorobot push")
            log(f"The store couldn't take the listing ({exc.why}); the release is out, run the push again to list it")
        except StoreRefused as exc:
            if exc.status == 429 and not result.uploaded and _store_lists(handle, name, manifest.version,
                                                                          result.sha256):
                result.listed = result.listed_now = True
                result.catalog_note = still_listed_note(exc)
                log(f"The store didn't take the refresh now ({exc.reason}); {handle}/{name}@{manifest.version} "
                    "stays listed")
                return result
            result.catalog_note = exc.note
        else:
            result.listed_now, result.held = answer.listed_now, answer.held
            result.listed = True
            result.catalog_note = listed_note(answer)
    else:
        result.catalog_note = NOT_LISTED
    return result


__all__ = [
    "APP_TOPIC",
    "MAX_ASSET_BYTES",
    "NOT_LISTED",
    "STORE_IS_PUBLIC",
    "PushResult",
    "Step",
    "catalog_version_entry",
    "listed_note",
    "push",
    "require_store_for_listing",
    "store_listing_body",
]

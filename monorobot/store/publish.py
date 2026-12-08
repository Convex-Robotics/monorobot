"""``monorobot store publish``: make a private app's repository public and list one version in the store.

The release already exists; its asset is listed exactly as uploaded, never rebuilt.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

from monorobot.packaging.install import InstallError, read_manifest
from monorobot.packaging.signing import SIG_SUFFIX
from monorobot.packaging.store_media import media_of
from monorobot.paths import cache_root
from monorobot.store.download import download
from monorobot.store.errors import (
    ForbiddenError,
    GitHubError,
    NotFoundError,
    StoreError,
    StoreRefused,
    StoreUnavailable,
    UnsignedError,
)
from monorobot.store.github import GitHubClient
from monorobot.store.members import current_login, repo_permissions, require_write_access
from monorobot.store.orgs import require_member
from monorobot.store.pull import (
    _fetch_plan,
    _release_author,
    _release_creator,
    _version_from_tag,
    latest_version_tag_release,
    pick_mrbot_asset,
)
from monorobot.store.push import (
    _sha_of_uploaded_asset,
    _weights_for_audience,
    listed_note,
    require_store_for_listing,
    store_listing_body,
)
from monorobot.store.ref import AppRef
from monorobot.store.storeapi import list_version, require_store, unavailable_note

Log = Callable[[str], None]
Step = Callable[[str], None]


@dataclass
class PublishResult:
    handle: str
    name: str
    version: str
    made_public: bool
    signed_by: str = ""
    catalog_note: str | None = None
    listed: bool = False
    listed_now: bool = False
    held: bool = False
    # The store couldn't take the listing: running the same publish again lists it.
    unavailable: bool = False
    # The store answered and refused the listing.
    refusal: StoreRefused | None = None

    @property
    def ref(self) -> str:
        return f"{self.handle}/{self.name}@{self.version}"


def publish(
    ref_text: str,
    *,
    gh: GitHubClient,
    make_public: bool = False,
    log: Log = lambda _msg: None,
    sleep: Callable[[float], None] = time.sleep,
    on_step: Step | None = None,
) -> PublishResult:
    """List ``ref_text`` (latest version unless pinned); a private repo is made public only with ``make_public``.

    Refused (``StoreOff``) before anything changes when the store is off.
    """
    step: Step = on_step or (lambda _name: None)
    step("repo")
    ref = AppRef.parse(ref_text)
    require_store_for_listing(again="publish it once the store is on")
    login = current_login(gh)

    repo = require_write_access(gh, login=login, owner=ref.handle, name=ref.app, action="publish")
    name = str(repo.get("name") or ref.app)
    owner = str((repo.get("owner") or {}).get("login") or ref.handle)
    is_org_app = owner.lower() != login.lower()

    if ref.version:
        release = gh.get_release_by_tag(owner, name, f"v{ref.version}")
    else:
        release = latest_version_tag_release(gh, AppRef(owner, name))
    if release is None:
        raise NotFoundError(f"{ref} has no release to publish — run `monorobot push` first")
    version = _version_from_tag(str(release.get("tag_name") or ""), ref)
    assets = release.get("assets") or []
    asset = pick_mrbot_asset(assets, name)
    if asset is None:
        raise NotFoundError(f"release v{version} of {ref.key} has no .mrbot asset")
    sig = next((a for a in assets if a.get("name") == f"{asset['name']}{SIG_SUFFIX}"), None)
    if sig is None:
        raise UnsignedError(
            f"{owner}/{name}@{version} is unsigned and the store lists signed releases only — "
            "re-push it with signing set up (`monorobot login`), then publish that version"
        )
    # The release's creator, attested by GitHub, is the signer the catalog records.
    creator = _release_creator(release)
    signer = _release_author(release)
    if is_org_app:
        if not signer:
            raise StoreError(
                f"release v{version} of {owner}/{name} was created by @{creator or '?'}, which is not a user "
                "account the store can attribute a signature to — re-push the version from a member's login"
            )
    else:
        if creator and creator.lower() != login.lower():
            raise StoreError(
                f"release v{version} of {owner}/{name} was created by @{creator}; apps under your own login "
                "are signed by you — re-push the version from your account"
            )
        signer = login

    is_private = bool(repo.get("private"))
    if is_private and not make_public:
        raise StoreError(
            f"{gh.repo_url(owner, name)} is private — publishing makes it public; confirm with make_public"
        )
    if is_org_app:
        if is_private and not repo_permissions(repo)["admin"]:
            raise ForbiddenError(
                f"making {gh.repo_url(owner, name)} public needs admin rights on the repository — "
                f"ask an owner of {owner} to run `monorobot store publish {owner}/{name}`"
            )
        # The store decides who lists for an organization: stop before the flip when it would refuse.
        require_member(gh.token, owner)

    # Validate the package before the visibility flip, which cannot be undone.
    mrbot_url = str(asset.get("browser_download_url") or "")
    size = asset.get("size")
    size = size if isinstance(size, int) and not isinstance(size, bool) else 0
    dest = cache_root() / "mrbot" / owner.lower() / name / version / str(asset.get("name"))
    api_url = str(asset.get("url") or "")
    if is_private:
        plan = _fetch_plan(gh, mrbot_url, api_url, True)
        assert plan is not None
        fetched = download(
            plan.url, dest, expected_size=size or None, headers=plan.headers,
            resume_key=mrbot_url, refresh_url=plan.refresh,
        )
        sha256 = fetched.sha256
        digest = str(asset.get("digest") or "")
        if digest.startswith("sha256:") and digest[7:].lower() != sha256:
            raise StoreError(f"{owner}/{name}@{version}: downloaded bytes don't match GitHub's digest for the asset")
    else:
        sha256 = _sha_of_uploaded_asset(asset, handle=owner, name=name, version=version, log=log)
        download(mrbot_url, dest, expected_sha256=sha256, expected_size=size or None)
    try:
        manifest = read_manifest(dest)
    except InstallError as exc:
        raise StoreError(str(exc)) from exc
    if manifest.name != name or manifest.version != version:
        raise StoreError(
            f"release v{version} of {owner}/{name} contains {manifest.name}@{manifest.version} — "
            "refusing to list a package that doesn't describe this app"
        )
    if manifest.author.handle and manifest.author.handle.lower() != owner.lower():
        raise StoreError(f"manifest author {manifest.author.handle!r} doesn't match the publisher {owner!r}")
    sig_url = str(sig.get("browser_download_url") or "")
    warnings: list[str] = []
    _weights_for_audience(
        manifest, handle=owner, private=False, new_repo=False, warnings=warnings,
        state="would become public" if is_private else "is public",
    )
    for warning in warnings:
        log(f"warning: {warning}")

    made_public = False
    if is_private:
        log(f"Making {gh.repo_url(owner, name)} public")
        try:
            gh.set_repo_visibility(owner, name, private=False)
        except GitHubError as exc:
            if exc.status not in (403, 422):
                raise
            raise ForbiddenError(
                f"GitHub refused to make {gh.repo_url(owner, name)} public ({exc}) — {owner} may allow only "
                f"organization owners to change repository visibility; ask an owner to run "
                f"`monorobot store publish {owner}/{name}`"
            ) from exc
        made_public = True

    result = PublishResult(handle=owner, name=name, version=version, made_public=made_public, signed_by=signer)

    media = media_of(str(a.get("name")) for a in assets if isinstance(a, dict))

    step("catalog")
    log("Listing it in the store")
    listing = store_listing_body(
        manifest, handle=owner, repo_url=gh.repo_url(owner, name), mrbot_url=mrbot_url, sig_url=sig_url,
        sha256=sha256, size=size, signed_by=signer, published_at=str(release.get("published_at") or ""),
        media=media,
    )
    try:
        answer = list_version(gh.token, listing, base=require_store())
    except StoreUnavailable as exc:
        result.unavailable = True
        result.catalog_note = unavailable_note(exc, f"monorobot store publish {owner}/{name}@{version}")
        log(f"The store couldn't take the listing ({exc.why})")
    except StoreRefused as exc:
        result.refusal = exc
        result.catalog_note = exc.note
    else:
        result.listed_now, result.held = answer.listed_now, answer.held
        result.listed = True
        result.catalog_note = listed_note(answer)
    return result


__all__ = ["PublishResult", "publish"]

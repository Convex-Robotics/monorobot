"""``monorobot store remove``: take a version (or a whole app) out of the store.

Only the listing goes; the GitHub release stays, so a pinned ``pull`` still works, unless ``delete_release`` is set.
The store decides who may take an organization's listing out (an organization's admins any version, its members the
versions they signed).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

from monorobot.store.catalog import Catalog, read_store_catalog
from monorobot.store.errors import NotFoundError, StoreRefused, StoreUnavailable
from monorobot.store.github import GitHubClient
from monorobot.store.members import current_login, require_organization
from monorobot.store.ref import AppRef
from monorobot.store.storeapi import REMOVED_NOTE, NotListed, remove_listing, require_store

Log = Callable[[str], None]
Step = Callable[[str], None]


ALREADY_REMOVED = "the store does not list that any more"


@dataclass
class RemoveResult:
    handle: str
    name: str
    version: str | None
    removed_versions: list[str]
    catalog_note: str | None = None
    deleted_releases: list[str] = field(default_factory=list)
    removed_now: bool = False
    # The store couldn't take the removal: nothing was removed, and running the same command again does it.
    unavailable: bool = False
    # The store answered and refused: nothing was removed (no release deleted either).
    refusal: StoreRefused | None = None

    @property
    def ref(self) -> str:
        return f"{self.handle}/{self.name}" + (f"@{self.version}" if self.version else "")


def listed_catalog() -> Catalog:
    """The store's catalog, read now. ``StoreOff`` when the store is off, ``StoreUnavailable`` when it can't be read."""
    require_store()
    return read_store_catalog()


def remove(
    ref_text: str,
    *,
    gh: GitHubClient,
    delete_release: bool = False,
    log: Log = lambda _msg: None,
    sleep: Callable[[float], None] = time.sleep,
    on_step: Step | None = None,
) -> RemoveResult:
    """Take ``ref_text`` out of the store (all versions when unpinned); ``delete_release`` also deletes them.

    Refused (``StoreOff``, ``StoreUnavailable``) before anything changes when the store is off or its catalog can't
    be read. Releases are deleted only once the store took the listing out (or listed it no more): when it can't
    take the removal (``unavailable``) or refuses it (``refusal``), nothing is removed and no release is deleted.
    """
    step: Step = on_step or (lambda _name: None)
    step("catalog")
    ref = AppRef.parse(ref_text)
    login = current_login(gh)
    require_organization(gh, login=login, owner=ref.handle, name=ref.app, action="remove listings of")

    base = require_store()
    try:
        catalog = read_store_catalog()
    except StoreUnavailable as exc:
        raise StoreUnavailable(
            f"the store can't be asked what it lists ({exc.why}), so nothing was removed: try again in a few minutes",
            why=exc.why,
        ) from exc
    entry = catalog.get(ref.key)
    if entry is None:
        raise NotFoundError(f"{ref.key} is not listed in the store")
    if ref.version is not None and ref.version not in entry.versions:
        available = ", ".join(sorted(entry.versions))
        raise NotFoundError(f"{ref.key} has no listed version {ref.version} (listed: {available})")
    removed = [ref.version] if ref.version else sorted(entry.versions)
    name = entry.name
    key = entry.key
    owner = entry.handle

    result = RemoveResult(handle=owner, name=name, version=ref.version, removed_versions=removed)

    what = f"{key}@{ref.version}" if ref.version else f"{key} (all {len(removed)} version(s))"
    log(f"Taking {what} out of the store")
    try:
        answer = remove_listing(gh.token, owner, name, ref.version, base=base)
    except StoreUnavailable as exc:
        result.unavailable = True
        result.catalog_note = (
            f"the store couldn't take it out ({exc.why}), so nothing was removed. Run the same command again in a "
            "few minutes"
        )
        log(f"The store couldn't take it out ({exc.why}); nothing was removed")
        return result
    except NotListed:
        result.catalog_note = ALREADY_REMOVED
    except StoreRefused as exc:
        # The store keeps listing it: its release stays, or the listing would point at nothing.
        result.refusal = exc
        result.catalog_note = exc.note
        log(f"The store refused to take it out: {exc.reason}; nothing was removed")
        return result
    else:
        result.removed_now = True
        result.removed_versions = answer.removed or removed
        result.catalog_note = REMOVED_NOTE
    _delete_releases(gh, result, owner, name, removed, delete_release=delete_release, log=log, step=step)
    return result


def _delete_releases(
    gh: GitHubClient, result: RemoveResult, owner: str, name: str, versions: list[str], *, delete_release: bool,
    log: Log, step: Step,
) -> None:
    step("release")
    if not delete_release:
        return
    for version in versions:
        tag = f"v{version}"
        release = gh.get_release_by_tag(owner, name, tag)
        if release is None:
            continue
        log(f"Deleting GitHub release {tag}")
        gh.delete_release(owner, name, int(release["id"]))
        result.deleted_releases.append(tag)


__all__ = ["ALREADY_REMOVED", "RemoveResult", "listed_catalog", "remove"]

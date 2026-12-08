"""An app's releases on GitHub, as the store reads them for an app the catalog doesn't list.

``newest_release`` picks the newest ``v<version>`` release that carries a package, and
``release_version`` shapes one as a catalog version. The releases are GitHub's answers as dicts.
"""

from __future__ import annotations

from typing import Any

import pytest

from monorobot.store.github import GitHubClient
from monorobot.store.pull import newest_release, release_version
from monorobot.store.ref import AppRef

WEB = "https://github.com"
GH = GitHubClient(None, web_base=WEB)
REF = AppRef("acme", "tool")


def _release(tag: str, *, draft: bool = False, package: bool = True, signed: bool = True, creator: str = "acme",
             repo: str = "acme/tool", name: str = "tool") -> dict[str, Any]:
    base = f"{WEB}/{repo}/releases/download/{tag}"
    assets: list[dict[str, Any]] = [{"name": "README.md", "browser_download_url": f"{base}/README.md", "size": 3}]
    if package:
        asset = f"{name}-{tag.lstrip('v')}.mrbot"
        assets.append({"name": asset, "browser_download_url": f"{base}/{asset}", "size": 4096})
        if signed:
            assets.append({"name": f"{asset}.sig", "browser_download_url": f"{base}/{asset}.sig", "size": 300})
    return {"tag_name": tag, "draft": draft, "assets": assets, "author": {"login": creator},
            "published_at": "2026-10-02T00:00:00Z"}


def _tags(releases: list[dict[str, Any]]) -> str | None:
    found = newest_release(releases, "tool")
    return found["tag_name"] if found is not None else None


def test_the_newest_is_the_highest_version_not_the_newest_by_date() -> None:
    assert _tags([_release("v0.10.0"), _release("v0.9.0"), _release("v0.2.0")]) == "v0.10.0"
    assert _tags([_release("v0.2.0"), _release("v0.10.0")]) == "v0.10.0"


def test_drafts_tags_without_v_and_releases_without_a_package_never_count() -> None:
    releases = [
        _release("v9.0.0", draft=True),
        _release("8.0.0"),
        _release("v7.0.0", package=False),
        _release("v.1"),
        _release("v0.3.0"),
    ]
    assert _tags(releases) == "v0.3.0"
    assert _tags(releases[:4]) is None
    assert _tags([]) is None


def test_a_stable_version_wins_over_a_newer_pre_release() -> None:
    assert _tags([_release("v1.0.0-rc.1"), _release("v0.9.0")]) == "v0.9.0"
    assert _tags([_release("v1.0.0-rc.1")]) == "v1.0.0-rc.1"


def test_a_release_as_a_catalog_version() -> None:
    version = release_version(_release("v0.2.0"), REF, GH)
    assert version is not None
    assert (version.version, version.size, version.sha256, version.monorobot) == ("0.2.0", 4096, "", "")
    assert version.mrbot_url == f"{WEB}/acme/tool/releases/download/v0.2.0/tool-0.2.0.mrbot"
    assert version.sig_url == f"{version.mrbot_url}.sig"
    assert (version.signed, version.signed_by, version.published_at) == (True, "acme", "2026-10-02T00:00:00Z")
    assert version.permissions is None and version.notes is None

    unsigned = release_version(_release("v0.2.0", signed=False), REF, GH)
    assert unsigned is not None and (unsigned.signed, unsigned.signed_by) == (False, "")


@pytest.mark.parametrize(("personal", "signer"), [(True, "acme"), (False, "member"), (None, "member")])
def test_who_signs_follows_whose_app_it_is(personal: bool | None, signer: str) -> None:
    version = release_version(_release("v0.2.0", creator="member"), REF, GH, personal=personal)
    assert version is not None and version.signed_by == signer


def test_a_bot_created_release_of_an_unknown_kind_of_app_names_the_owner() -> None:
    version = release_version(_release("v0.2.0", creator="ci[bot]"), REF, GH)
    assert version is not None and version.signed_by == "acme"


@pytest.mark.parametrize("release", [
    _release("0.2.0"),                                  # not a v tag
    _release("v0.2.0", package=False),                  # no package
    _release("v0.2.0", repo="mallory/tool"),            # a package of another repo
])
def test_a_release_that_is_not_the_apps_own_package_is_none(release: dict[str, Any]) -> None:
    assert release_version(release, REF, GH) is None


def test_a_signature_from_another_repo_is_not_a_signature() -> None:
    release = _release("v0.2.0")
    release["assets"][-1]["browser_download_url"] = f"{WEB}/mallory/tool/releases/download/v0.2.0/tool-0.2.0.mrbot.sig"
    version = release_version(release, REF, GH)
    assert version is not None and (version.signed, version.signed_by) == (False, "")

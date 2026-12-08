"""``monorobot.store.push`` and ``pull`` against FakeGitHub, a local server for the release assets, and a fake store
that lists what push sends it and answers its catalog."""

from __future__ import annotations

import dataclasses
import re
import shutil
from pathlib import Path

import pytest

from monorobot.cli.init import init_project
from monorobot.packaging.build import build_mrbot
from monorobot.packaging.hashing import sha256_file
from monorobot.packaging.install import read_manifest
from monorobot.packaging.signing import sig_path_for, sign_file
from monorobot.store import push as push_module
from monorobot.store.catalog import Catalog
from monorobot.store.errors import (
    IntegrityError,
    NetworkError,
    NotFoundError,
    SignerChangedError,
    StoreError,
    StoreOff,
    VerifyError,
)
from monorobot.store.publish import publish
from monorobot.store.pull import load_trusted_signers, pull
from monorobot.store.push import push

from .store_api_fake import FakeStore, empty_catalog, listing_store  # noqa: F401
from .store_helpers import FakeGitHub, local_server, make_ed25519_key, requires_sshsig  # noqa: F401

# The store is signed-only, so the default push in these tests signs with a
# key `login` would have set up; that needs ssh-keygen -Y on the host.
pytestmark = requires_sshsig


@pytest.fixture
def gh(local_server, listing_store: FakeStore, tmp_path: Path) -> FakeGitHub:  # noqa: F811
    fake = FakeGitHub(local_server, login="wizard")
    fake.store = listing_store  # type: ignore[attr-defined]
    (tmp_path / "keys").mkdir()
    key, pub = make_ed25519_key(tmp_path / "keys", "monorobot_ed25519")
    fake.keys["wizard"] = [pub]
    fake.signing_key = key  # type: ignore[attr-defined]
    return fake


def _project(tmp_path: Path, name: str = "demo_app", version: str = "0.1.0") -> Path:
    project = init_project(name, parent=tmp_path / "src")
    (project / "weights").mkdir()
    (project / "weights" / "policy.pt").write_bytes(b"\x01\x02\x03" * 500)
    _set_version(project, version)
    return project


def _set_version(project: Path, version: str) -> None:
    py = project / "pyproject.toml"
    py.write_text(re.sub(r'(?m)^version = ".*"$', f'version = "{version}"', py.read_text()), encoding="utf-8")


def _push(gh: FakeGitHub, source: Path, **kw):
    """Push the way the CLI does after `login`: signed with the configured key unless told otherwise."""
    kw.setdefault("visibility", "public")
    if kw.get("sign") is not False:
        kw.setdefault("key_path", gh.signing_key)  # type: ignore[attr-defined]
    return push(source, gh=gh, sleep=lambda _s: None, **kw)


def _pull(gh: FakeGitHub, ref: str, tmp_path: Path, **kw):
    return pull(ref, gh=gh, apps_root=tmp_path / "apps", cache_dir=tmp_path / "cache", **kw)


def store_of(gh: FakeGitHub) -> FakeStore:
    return gh.store  # type: ignore[attr-defined]


def _listed(gh: FakeGitHub, result) -> Catalog:
    """The store's catalog once ``result`` (a push or publish) listed its version there."""
    assert result.listed and result.listed_now, result.catalog_note
    return store_of(gh).listed()


def _serve_catalog(gh: FakeGitHub, catalog: Catalog | None) -> None:
    """What the store lists from now on (None: nothing)."""
    store_of(gh).catalog = catalog.to_dict() if catalog is not None else empty_catalog()


def _served_asset(gh: FakeGitHub, name: str = "demo_app", version: str = "0.1.0") -> Path:
    return gh.server.root / "wizard" / name / "releases" / "download" / f"v{version}" / f"{name}-{version}.mrbot"


def test_push_creates_repo_release_asset_and_lists_it(gh: FakeGitHub, tmp_path: Path) -> None:
    result = _push(gh, _project(tmp_path))

    assert result.ref == "wizard/demo_app@0.1.0"
    assert result.created_repo is True and result.uploaded is True
    release = gh.get_release_by_tag("wizard", "demo_app", "v0.1.0")
    assert release is not None and release["prerelease"] is False and release["draft"] is False
    assert "monorobot pull wizard/demo_app@0.1.0" in release["body"]
    assert sorted(a["name"] for a in release["assets"]) == ["demo_app-0.1.0.mrbot", "demo_app-0.1.0.mrbot.sig"]
    assert result.mrbot_url == release["assets"][0]["browser_download_url"]
    assert "/releases/download/v0.1.0/" in result.mrbot_url   # never a draft's untagged URL
    assert result.sig_url == release["assets"][1]["browser_download_url"]
    assert sha256_file(_served_asset(gh))[0] == result.sha256
    # Draft, then upload, then publish.
    order = [c for c in gh.calls if c.startswith(("create_release", "upload_asset", "publish_release"))]
    assert order[0].endswith("(draft)") and order[-1].startswith("publish_release")

    catalog = _listed(gh, result)
    entry = catalog.get("wizard/demo_app")
    assert entry is not None
    assert entry.latest == "0.1.0"
    assert entry.robots == ["hf_so101_follower"]
    assert entry.repo == gh.repo_url("wizard", "demo_app")
    v = entry.versions["0.1.0"]
    assert (v.mrbot_url, v.sha256, v.size, v.sig_url) == (result.mrbot_url, result.sha256, result.size, result.sig_url)
    assert v.signed is True
    assert catalog.updated == ""  # never churned by push
    [posted] = store_of(gh).listing_calls()
    assert posted.method == "POST" and posted.body["app"] == "wizard/demo_app" and posted.body["version"] == "0.1.0"


def test_push_waits_through_409_while_repo_initialises(gh: FakeGitHub, tmp_path: Path) -> None:
    gh.pending_branch_polls = 3  # GitHub answers 409 "Git Repository is empty" for a moment
    result = _push(gh, _project(tmp_path), catalog=False)
    assert result.created_repo is True
    assert gh.calls.count("get_branch_sha:wizard/demo_app@main") >= 3


def test_push_to_hand_made_empty_repo_is_actionable(gh: FakeGitHub, tmp_path: Path) -> None:
    gh.add_empty_repo("wizard", "demo_app")
    with pytest.raises(StoreError, match="has no commits"):
        _push(gh, _project(tmp_path), catalog=False)
    assert not any(c.startswith("create_release") for c in gh.calls)


def test_push_rerun_for_released_version_uploads_nothing_but_refreshes_catalog(gh: FakeGitHub, tmp_path: Path) -> None:
    project = _project(tmp_path)
    first = _push(gh, project, catalog=False)
    uploads_before = sum(c.startswith("upload_asset") for c in gh.calls)

    (project / "README.md").write_text("edited after release\n", encoding="utf-8")  # local rebuild now differs
    second = _push(gh, project)  # same version, now with the catalog step
    assert second.uploaded is False
    assert second.sha256 == first.sha256   # from the asset's digest, not the local rebuild
    assert second.mrbot_url == first.mrbot_url
    assert sum(c.startswith("upload_asset") for c in gh.calls) == uploads_before
    assert not gh.server.requests_for(".mrbot")  # digest path: nothing downloaded
    assert len(gh.releases[("wizard", "demo_app")]) == 1
    catalog = _listed(gh, second)
    assert catalog.get("wizard/demo_app").versions["0.1.0"].sha256 == first.sha256


def test_push_rerun_hashes_asset_when_github_gives_no_digest(gh: FakeGitHub, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("monorobot.store.push.cache_root", lambda: tmp_path / "cache")
    gh.asset_digests = False
    project = _project(tmp_path)
    first = _push(gh, project, catalog=False)
    second = _push(gh, project)
    assert second.uploaded is False
    assert second.sha256 == first.sha256
    assert gh.server.requests_for(".mrbot")  # it downloaded the asset to hash it


def test_push_failed_upload_leaves_no_release_behind(gh: FakeGitHub, tmp_path: Path) -> None:
    project = _project(tmp_path)
    gh.fail_upload_next = 1
    with pytest.raises(NetworkError):
        _push(gh, project, catalog=False)
    assert gh.releases.get(("wizard", "demo_app"), []) == []
    assert any(c.startswith("delete_release") for c in gh.calls)

    # The version is still free: the retry publishes normally.
    result = _push(gh, project, catalog=False)
    assert result.uploaded is True
    assert gh.get_release_by_tag("wizard", "demo_app", "v0.1.0") is not None


def test_push_race_with_another_publisher_is_explained(gh: FakeGitHub, tmp_path: Path) -> None:
    project = _project(tmp_path)
    original_upload = gh.upload_release_asset
    raced = []

    def upload_then_race(owner, repo, release_id, path, **kw):
        asset = original_upload(owner, repo, release_id, path, **kw)
        if not raced:
            # Someone else publishes v0.1.0 between our upload and our publish.
            raced.append(True)
            other = gh.create_release(owner, repo, tag="v0.1.0", name="demo_app 0.1.0", body="", draft=True)
            gh.publish_release(owner, repo, other["id"])
        return asset

    gh.upload_release_asset = upload_then_race  # type: ignore[method-assign]
    with pytest.raises(StoreError, match="published by another push"):
        _push(gh, project, catalog=False)
    assert sum(not r["draft"] for r in gh.releases[("wizard", "demo_app")]) == 1
    assert not any(r["draft"] for r in gh.releases[("wizard", "demo_app")])  # our draft was removed


def test_push_resumes_a_release_that_lost_its_asset(gh: FakeGitHub, tmp_path: Path) -> None:
    gh.add_repo("wizard", "demo_app")
    gh.create_release("wizard", "demo_app", tag="v0.1.0", name="demo_app 0.1.0", body="")
    result = _push(gh, _project(tmp_path), catalog=False)
    assert result.uploaded is True
    release = gh.get_release_by_tag("wizard", "demo_app", "v0.1.0")
    assert sorted(a["name"] for a in release["assets"]) == ["demo_app-0.1.0.mrbot", "demo_app-0.1.0.mrbot.sig"]


def test_push_cleans_up_a_stale_draft(gh: FakeGitHub, tmp_path: Path) -> None:
    gh.add_repo("wizard", "demo_app")
    gh.create_release("wizard", "demo_app", tag="v0.1.0", name="demo_app 0.1.0", body="", draft=True)
    result = _push(gh, _project(tmp_path), catalog=False)
    assert result.uploaded is True
    releases = gh.releases[("wizard", "demo_app")]
    assert len(releases) == 1 and releases[0]["draft"] is False


@pytest.mark.parametrize("version", ["1.0.lock", "1..0", "1.0.", "1.0 beta", "1.0/evil"])
def test_push_rejects_versions_unusable_as_git_refs(gh: FakeGitHub, tmp_path: Path, version: str) -> None:
    # Filename-unsafe versions are refused by the build itself; ref-unsafe ones by push.
    with pytest.raises(StoreError, match="can't be used as a release tag|may only contain"):
        _push(gh, _project(tmp_path, version=version), catalog=False)
    assert ("wizard", "demo_app") not in gh.repos
    assert not any(c.startswith(("create_repo", "create_release")) for c in gh.calls)


def test_push_refuses_assets_above_github_limit(gh: FakeGitHub, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(push_module, "MAX_ASSET_BYTES", 10)
    with pytest.raises(StoreError, match="capped at 2 GiB"):
        _push(gh, _project(tmp_path), catalog=False)
    assert ("wizard", "demo_app") not in gh.repos


def test_push_prebuilt_tarball_must_match_the_publisher(gh: FakeGitHub, tmp_path: Path) -> None:
    project = _project(tmp_path)
    other = build_mrbot(project, author_handle="someone-else")
    # The manifest's author is the intended publisher: an unknown account is refused ...
    with pytest.raises(StoreError, match="no GitHub user or organization named 'someone-else'"):
        _push(gh, other, catalog=False)
    # ... a real user who isn't you too ...
    gh.keys["someone-else"] = []
    with pytest.raises(StoreError, match="personal account"):
        _push(gh, other, catalog=False)
    # ... and an explicit --owner that contradicts the build.
    with pytest.raises(StoreError, match="built for author 'someone-else' but is being published as 'wizard'"):
        _push(gh, other, owner="wizard", catalog=False)
    with pytest.raises(StoreError, match="not a valid GitHub login"):
        _push(gh, build_mrbot(project, author_handle="bad_handle"), catalog=False)

    anonymous = build_mrbot(project)
    with pytest.raises(StoreError, match="has no author"):
        _push(gh, anonymous, catalog=False)

    mine = build_mrbot(project, author_handle="Wizard")  # case differs, same GitHub account
    result = _push(gh, mine, catalog=False)
    assert result.ref == "wizard/demo_app@0.1.0"


def test_push_missing_path_fails_before_any_network(gh: FakeGitHub, tmp_path: Path) -> None:
    with pytest.raises(StoreError, match="no such project directory"):
        _push(gh, tmp_path / "nope")
    assert gh.calls == []


def test_push_dry_run_publishes_nothing(gh: FakeGitHub, tmp_path: Path) -> None:
    result = _push(gh, _project(tmp_path), dry_run=True)
    assert result.dry_run is True
    assert result.created_repo is True  # "would create"
    assert ("wizard", "demo_app") not in gh.repos
    mutations = ("create_repo", "create_release", "upload_asset", "publish_release", "delete_release")
    assert not any(c.startswith(mutations) for c in gh.calls)
    assert store_of(gh).listing_calls() == []
    assert result.mrbot_url.endswith("/wizard/demo_app/releases/download/v0.1.0/demo_app-0.1.0.mrbot")


def test_push_no_list_lists_nothing(gh: FakeGitHub, tmp_path: Path) -> None:
    result = _push(gh, _project(tmp_path), catalog=False)
    assert result.listed is False and result.unavailable is False
    assert "--no-list" in (result.catalog_note or "")
    assert store_of(gh).listing_calls() == []


@pytest.mark.parametrize("answer", ["post_503", "post_502", (404, {}, {"error": {"code": "not_found"}})])
def test_push_the_store_cannot_take_says_run_it_again_and_keeps_the_release(
    gh: FakeGitHub, tmp_path: Path, answer,
) -> None:
    store_of(gh).listing = answer
    project = _project(tmp_path)
    result = _push(gh, project)
    assert gh.get_release_by_tag("wizard", "demo_app", "v0.1.0") is not None
    assert result.listed is False and result.unavailable is True
    assert "Run `monorobot push` again" in (result.catalog_note or "")
    assert store_of(gh).listed().get("wizard/demo_app") is None

    store_of(gh).listing = "live"
    again = _push(gh, project)   # the same push again: nothing uploaded, now listed
    assert again.uploaded is False and again.listed_now is True and again.unavailable is False
    assert store_of(gh).listed().get("wizard/demo_app").versions["0.1.0"].sha256 == result.sha256


def test_push_with_the_store_gone_says_run_it_again(gh: FakeGitHub, tmp_path: Path) -> None:
    store_of(gh).stop()
    result = _push(gh, _project(tmp_path))
    assert gh.get_release_by_tag("wizard", "demo_app", "v0.1.0") is not None
    assert result.listed is False and result.unavailable is True
    assert "no answer" in (result.catalog_note or "")


def test_push_with_the_store_off_refuses_before_creating_anything(
    gh: FakeGitHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MONOROBOT_STORE_URL", "off")
    with pytest.raises(StoreOff, match="--no-list") as caught:
        _push(gh, _project(tmp_path))
    assert "MONOROBOT_STORE_URL=off" in str(caught.value)
    assert ("wizard", "demo_app") not in gh.repos
    assert not any(c.startswith(("create_repo", "create_release", "upload_asset")) for c in gh.calls)

    with pytest.raises(StoreOff):   # a dry run checks the same
        _push(gh, _project(tmp_path / "dry"), dry_run=True)

    gh.add_repo("wizard", "demo_app")   # an app released before: no new release either
    with pytest.raises(StoreOff):
        _push(gh, _project(tmp_path / "again"))
    assert gh.releases.get(("wizard", "demo_app"), []) == []
    assert not any(c.startswith("add_topic") for c in gh.calls)


def test_push_with_the_store_off_still_publishes_what_is_never_listed(
    gh: FakeGitHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MONOROBOT_STORE_URL", "off")
    assert _push(gh, _project(tmp_path), catalog=False).listed is False
    assert _push(gh, _project(tmp_path / "p", name="private_app"), visibility="private").private is True


def test_push_second_version_extends_existing_entry(gh: FakeGitHub, tmp_path: Path) -> None:
    project = _project(tmp_path)
    first = _push(gh, project)
    _listed(gh, first)

    _set_version(project, "0.2.0")
    second = _push(gh, project)
    catalog = _listed(gh, second)
    entry = catalog.get("wizard/demo_app")
    assert sorted(entry.versions) == ["0.1.0", "0.2.0"]
    assert entry.latest == "0.2.0"
    assert entry.versions["0.1.0"].sha256 == first.sha256


def test_push_prerelease_is_flagged(gh: FakeGitHub, tmp_path: Path) -> None:
    _push(gh, _project(tmp_path, version="0.2.0rc1"), catalog=False)
    release = gh.get_release_by_tag("wizard", "demo_app", "v0.2.0rc1")
    assert release is not None and release["prerelease"] is True


def test_build_removes_a_stale_signature(tmp_path: Path) -> None:
    project = _project(tmp_path)
    dist = project / "dist"
    dist.mkdir(exist_ok=True)
    (dist / "demo_app-0.1.0.mrbot.sig").write_bytes(b"stale")
    out = build_mrbot(project)
    assert not sig_path_for(out).exists()


def test_push_without_key_publishes_unsigned_and_stays_out_of_the_store(gh: FakeGitHub, tmp_path: Path) -> None:
    result = _push(gh, _project(tmp_path), key_path=None)
    assert result.sig_url is None
    assert any("publishing unsigned" in w for w in result.warnings)
    assert result.listed is False
    assert "signed releases only" in (result.catalog_note or "")
    assert store_of(gh).listing_calls() == []
    assert gh.get_release_by_tag("wizard", "demo_app", "v0.1.0") is not None  # the release itself exists


@requires_sshsig
def test_push_refuses_a_key_that_is_not_on_github(gh: FakeGitHub, tmp_path: Path) -> None:
    key, _pub = make_ed25519_key(tmp_path)  # never registered on the account
    with pytest.raises(VerifyError, match="not registered on github.com/wizard"):
        _push(gh, _project(tmp_path), key_path=key, catalog=False)
    assert ("wizard", "demo_app") not in gh.repos


def test_push_sign_true_without_any_key_is_actionable(gh: FakeGitHub, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MONOROBOT_SIGNING_KEY", str(tmp_path / "no_such_key"))
    with pytest.raises(VerifyError, match="signing key .* not found"):
        _push(gh, _project(tmp_path), sign=True, key_path=None, catalog=False)


@requires_sshsig
def test_push_refuses_to_go_unsigned_after_signed_releases(gh: FakeGitHub, tmp_path: Path) -> None:
    key, pub = make_ed25519_key(tmp_path)
    gh.keys["wizard"] = [pub]
    project = _project(tmp_path)
    _listed(gh, _push(gh, project, key_path=key))
    _set_version(project, "0.2.0")
    with pytest.raises(VerifyError, match="earlier releases .* were signed"):
        _push(gh, project, key_path=None)       # no key this time
    result = _push(gh, project, sign=False)     # explicit opt-out still works
    assert result.sig_url is None and not result.warnings
    assert result.listed is False and "signed releases only" in (result.catalog_note or "")


@requires_sshsig
def test_push_signed_uploads_signature_and_catalog_records_it(gh: FakeGitHub, tmp_path: Path) -> None:
    key, pub = make_ed25519_key(tmp_path)
    gh.keys["wizard"] = [pub]
    result = _push(gh, _project(tmp_path), key_path=key)
    release = gh.get_release_by_tag("wizard", "demo_app", "v0.1.0")
    assert sorted(a["name"] for a in release["assets"]) == ["demo_app-0.1.0.mrbot", "demo_app-0.1.0.mrbot.sig"]
    assert result.sig_url and result.sig_url.endswith(".mrbot.sig")
    catalog = _listed(gh, result)
    assert catalog.get("wizard/demo_app").versions["0.1.0"].signed is True


@requires_sshsig
def test_push_refuses_a_stale_signature_beside_a_prebuilt_tarball(gh: FakeGitHub, tmp_path: Path) -> None:
    key, pub = make_ed25519_key(tmp_path)
    gh.keys["wizard"] = [pub]
    project = _project(tmp_path)
    tarball = build_mrbot(project, author_handle="wizard")
    sign_file(tarball, key)
    tarball.write_bytes(tarball.read_bytes() + b"\x00")  # rebuilt / edited after signing
    with pytest.raises(VerifyError, match="does not verify"):
        _push(gh, tarball, key_path=None, catalog=False)  # no login key: reuse-existing-signature path
    assert not any(c.startswith("create_release") for c in gh.calls)


def test_pull_via_catalog_installs_and_verifies(gh: FakeGitHub, tmp_path: Path) -> None:
    result = _push(gh, _project(tmp_path))
    _listed(gh, result)

    pulled = _pull(gh, "wizard/demo_app", tmp_path)
    assert pulled.source == "catalog"
    assert str(pulled.ref) == "wizard/demo_app@0.1.0"
    assert pulled.sha256 == result.sha256
    assert pulled.signed is True and "Good" in pulled.signature_note
    assert pulled.installed_to == tmp_path / "apps" / "demo_app"
    assert (pulled.installed_to / "main.py").is_file()
    assert (pulled.installed_to / "weights" / "policy.pt").is_file()
    assert pulled.manifest.author.handle == "wizard"
    assert pulled.tarball.parent == tmp_path / "cache" / "mrbot" / "wizard" / "demo_app" / "0.1.0"


def test_pull_falls_back_to_github_before_catalog_lists_it(gh: FakeGitHub, tmp_path: Path) -> None:
    _push(gh, _project(tmp_path), catalog=False)  # the store lists nothing
    pulled = _pull(gh, "wizard/demo_app", tmp_path)
    assert pulled.source == "github"
    assert any("not in the catalog yet" in w for w in pulled.warnings)
    assert pulled.installed_to is not None and (pulled.installed_to / "main.py").is_file()


def test_pull_handle_is_case_insensitive(gh: FakeGitHub, tmp_path: Path) -> None:
    _listed(gh, _push(gh, _project(tmp_path)))
    via_catalog = _pull(gh, "WIZARD/demo_app", tmp_path, install=False)
    assert via_catalog.source == "catalog"
    assert via_catalog.ref.handle == "wizard"  # canonical case from the catalog

    _serve_catalog(gh, None)
    via_github = _pull(gh, "Wizard/demo_app@0.1.0", tmp_path, install=False, refresh=True)
    assert via_github.source == "github"
    assert via_github.ref.handle == "wizard"
    assert via_github.tarball.parent == tmp_path / "cache" / "mrbot" / "wizard" / "demo_app" / "0.1.0"


def test_pull_latest_and_pinned(gh: FakeGitHub, tmp_path: Path) -> None:
    project = _project(tmp_path)
    _listed(gh, _push(gh, project))
    _set_version(project, "0.2.0")
    _listed(gh, _push(gh, project))

    latest = _pull(gh, "wizard/demo_app", tmp_path, install=False)
    assert latest.ref.version == "0.2.0"
    pinned = _pull(gh, "wizard/demo_app@0.1.0", tmp_path, install=False)
    assert pinned.ref.version == "0.1.0"
    assert pinned.manifest.version == "0.1.0"


def test_pull_github_latest_is_highest_version_not_newest_release(gh: FakeGitHub, tmp_path: Path) -> None:
    project = _project(tmp_path, version="2.0.0")
    _push(gh, project, catalog=False)
    _set_version(project, "1.0.1")           # a patch for the old line, released later
    _push(gh, project, catalog=False)

    pulled = _pull(gh, "wizard/demo_app", tmp_path, install=False)
    assert pulled.source == "github"
    assert pulled.ref.version == "2.0.0"


def test_pull_pinned_version_missing_from_catalog_falls_back_to_github(gh: FakeGitHub, tmp_path: Path) -> None:
    project = _project(tmp_path)
    _listed(gh, _push(gh, project))
    _set_version(project, "0.2.0")
    _push(gh, project, catalog=False)  # released but not listed

    pulled = _pull(gh, "wizard/demo_app@0.2.0", tmp_path, install=False)
    assert pulled.source == "github"
    assert pulled.ref.version == "0.2.0"


def test_pull_second_time_is_a_cache_hit(gh: FakeGitHub, tmp_path: Path) -> None:
    _listed(gh, _push(gh, _project(tmp_path)))
    first = _pull(gh, "wizard/demo_app", tmp_path)
    asset_requests = len(gh.server.requests_for(".mrbot"))
    second = _pull(gh, "wizard/demo_app", tmp_path, force=True)
    assert first.cached is False and second.cached is True
    assert len(gh.server.requests_for(".mrbot")) == asset_requests


def test_pull_no_install_leaves_tarball_in_cache(gh: FakeGitHub, tmp_path: Path) -> None:
    _listed(gh, _push(gh, _project(tmp_path)))
    pulled = _pull(gh, "wizard/demo_app", tmp_path, install=False)
    assert pulled.installed_to is None
    assert pulled.tarball.is_file()
    assert not (tmp_path / "apps").exists()


def test_pull_unknown_app_is_not_found(gh: FakeGitHub, tmp_path: Path) -> None:
    with pytest.raises(
        NotFoundError,
        match=r"wizard/ghost isn't in the store, and \S+ doesn't exist\.\n"
        r"If it's a private app, the account you're logged in with can't see it\.$",
    ):
        _pull(gh, "wizard/ghost", tmp_path)


def test_pull_unknown_app_suggests_login_when_signed_out(gh: FakeGitHub, tmp_path: Path) -> None:
    gh.token = None
    with pytest.raises(NotFoundError, match=r"doesn't exist\.\nIf it's a private app, run `monorobot login`"):
        _pull(gh, "wizard/ghost", tmp_path)


def test_pull_app_without_releases_says_so(gh: FakeGitHub, tmp_path: Path) -> None:
    gh.add_repo("wizard", "empty_app")
    with pytest.raises(NotFoundError, match=r"wizard/empty_app isn't in the store, and \S+ has no releases yet\."):
        _pull(gh, "wizard/empty_app", tmp_path)
    with pytest.raises(NotFoundError, match=r"has no release v1\.2\.0\."):
        _pull(gh, "wizard/empty_app@1.2.0", tmp_path)


def test_pull_stale_catalog_entry_explains_itself(gh: FakeGitHub, tmp_path: Path) -> None:
    result = _push(gh, _project(tmp_path))
    _listed(gh, result)
    _served_asset(gh).unlink()  # author deleted the release
    with pytest.raises(NotFoundError, match="package is gone .* --refresh"):
        _pull(gh, "wizard/demo_app", tmp_path)


@pytest.mark.parametrize(
    "rewrite",
    [
        lambda url: url.replace("/wizard/demo_app/", "/mallory/demo_app/"),
        lambda url: url.replace("/releases/download/", "/releases/download/../../../mallory/x/releases/download/"),
        lambda url: url.replace("http://", "http://wizard@"),
        lambda url: url.replace("/demo_app/releases/", "/demo_app/Releases/"),
    ],
)
def test_pull_refuses_catalog_urls_outside_author_release_assets(gh: FakeGitHub, tmp_path: Path, rewrite) -> None:
    result = _push(gh, _project(tmp_path))
    catalog = _listed(gh, result)
    entry = catalog.get("wizard/demo_app")
    entry.versions["0.1.0"].mrbot_url = rewrite(result.mrbot_url)
    _serve_catalog(gh, catalog)

    with pytest.raises(StoreError, match="not a release asset of"):
        _pull(gh, "wizard/demo_app", tmp_path, refresh=True)
    assert not gh.server.requests_for(".mrbot")


def test_pull_ignores_release_tags_that_are_not_versions(gh: FakeGitHub, tmp_path: Path) -> None:
    tarball = build_mrbot(_project(tmp_path), author_handle="wizard")
    gh.add_repo("wizard", "demo_app")
    evil_tag = "v" + str(tmp_path / "outside")   # pathlib would treat such a "version" as an absolute path
    release = gh.create_release("wizard", "demo_app", tag=evil_tag, name="x", body="")
    gh.upload_release_asset("wizard", "demo_app", release["id"], tarball)

    with pytest.raises(NotFoundError):
        _pull(gh, "wizard/demo_app", tmp_path)
    assert not (tmp_path / "outside").exists()
    assert not gh.server.requests_for(".mrbot")


def test_pull_detects_tampered_asset(gh: FakeGitHub, tmp_path: Path) -> None:
    result = _push(gh, _project(tmp_path))
    _listed(gh, result)
    served = _served_asset(gh)
    served.write_bytes(served.read_bytes() + b"\x00")

    with pytest.raises(IntegrityError):
        _pull(gh, "wizard/demo_app", tmp_path)
    assert not list((tmp_path / "cache").rglob("*.mrbot"))
    assert not (tmp_path / "apps" / "demo_app").exists()


def test_pull_refuses_manifest_that_names_a_different_app(gh: FakeGitHub, tmp_path: Path) -> None:
    tarball = build_mrbot(_project(tmp_path), author_handle="wizard")  # manifest name: demo_app
    gh.add_repo("wizard", "victim")
    release = gh.create_release("wizard", "victim", tag="v0.1.0", name="victim 0.1.0", body="")
    gh.upload_release_asset("wizard", "victim", release["id"], tarball)

    with pytest.raises(StoreError, match="contains an app named 'demo_app'"):
        _pull(gh, "wizard/victim", tmp_path)
    assert not (tmp_path / "apps").exists()
    assert not list((tmp_path / "cache").rglob("*.mrbot"))  # rejected bytes are not kept


def test_pull_require_signed_rejects_unsigned_release(gh: FakeGitHub, tmp_path: Path) -> None:
    _push(gh, _project(tmp_path), sign=False, catalog=False)  # unsigned: GitHub only, never in the catalog
    with pytest.raises(VerifyError, match="not signed"):
        _pull(gh, "wizard/demo_app", tmp_path, require_signed=True)
    relaxed = _pull(gh, "wizard/demo_app", tmp_path, install=False)
    assert relaxed.signed is False and relaxed.source == "github"


@requires_sshsig
def test_pull_verifies_a_good_signature(gh: FakeGitHub, tmp_path: Path) -> None:
    key, pub = make_ed25519_key(tmp_path)
    gh.keys["wizard"] = ["ssh-rsa AAAAB3NzaC1yc2E= old-laptop", pub]
    _listed(gh, _push(gh, _project(tmp_path), key_path=key))

    pulled = _pull(gh, "wizard/demo_app", tmp_path, require_signed=True)
    assert pulled.signed is True
    assert "Good" in pulled.signature_note
    assert "wizard" in load_trusted_signers(tmp_path / "cache")


@requires_sshsig
def test_pull_rejects_a_signature_from_the_wrong_key(gh: FakeGitHub, tmp_path: Path) -> None:
    key, pub = make_ed25519_key(tmp_path, "author")
    rogue, _rogue_pub = make_ed25519_key(tmp_path, "rogue")
    gh.keys["wizard"] = [pub]
    result = _push(gh, _project(tmp_path), key_path=key)
    _listed(gh, result)

    scratch = tmp_path / "scratch.mrbot"
    shutil.copyfile(_served_asset(gh), scratch)
    shutil.copyfile(sign_file(scratch, rogue), _served_asset(gh).with_name("demo_app-0.1.0.mrbot.sig"))

    with pytest.raises(VerifyError, match="does NOT verify"):
        _pull(gh, "wizard/demo_app", tmp_path)
    assert not list((tmp_path / "cache").rglob("*.mrbot"))
    assert not (tmp_path / "apps" / "demo_app").exists()


@requires_sshsig
def test_pull_signed_release_without_github_keys_is_refused(gh: FakeGitHub, tmp_path: Path) -> None:
    key, pub = make_ed25519_key(tmp_path)
    gh.keys["wizard"] = [pub]
    _listed(gh, _push(gh, _project(tmp_path), key_path=key))
    gh.keys["wizard"] = []  # the author later removed every key from the account
    with pytest.raises(VerifyError, match="no ed25519 public key"):
        _pull(gh, "wizard/demo_app", tmp_path)


@requires_sshsig
def test_pull_advertised_signature_that_is_missing_is_refused(gh: FakeGitHub, tmp_path: Path) -> None:
    key, pub = make_ed25519_key(tmp_path)
    gh.keys["wizard"] = [pub]
    _listed(gh, _push(gh, _project(tmp_path), key_path=key))
    _served_asset(gh).with_name("demo_app-0.1.0.mrbot.sig").unlink()
    with pytest.raises(VerifyError, match="listed as signed but its signature file is missing"):
        _pull(gh, "wizard/demo_app", tmp_path)


@requires_sshsig
def test_pull_refuses_unsigned_release_from_previously_signing_author(gh: FakeGitHub, tmp_path: Path) -> None:
    key, pub = make_ed25519_key(tmp_path)
    gh.keys["wizard"] = [pub]
    project = _project(tmp_path)
    _listed(gh, _push(gh, project, key_path=key))
    _pull(gh, "wizard/demo_app", tmp_path, install=False)  # establishes trust

    _set_version(project, "0.2.0")
    _push(gh, project, sign=False, catalog=False)  # author opts out of signing this time (so: not listed)
    with pytest.raises(VerifyError, match="published signed releases before"):
        _pull(gh, "wizard/demo_app@0.2.0", tmp_path, install=False)
    relaxed = _pull(gh, "wizard/demo_app@0.2.0", tmp_path, install=False, allow_unsigned=True)
    assert relaxed.signed is False


def test_a_listed_unsigned_version_after_a_signed_one_is_a_signer_change_on_a_fresh_computer(
    gh: FakeGitHub, tmp_path: Path,
) -> None:
    project = _project(tmp_path)
    _listed(gh, _push(gh, project))   # 0.1.0, signed
    _set_version(project, "0.2.0")
    _push(gh, project, sign=False, catalog=False)
    # Listed unsigned anyway (push never does; a hand-edited catalog can), next to the signed 0.1.0.
    catalog = store_of(gh).listed()
    entry = catalog.get("wizard/demo_app")
    assert entry is not None and entry.versions["0.1.0"].signed
    served = _served_asset(gh, version="0.2.0")
    entry.versions["0.2.0"] = dataclasses.replace(
        entry.versions["0.1.0"], version="0.2.0", sig_url=None, signed_by="",
        mrbot_url=entry.versions["0.1.0"].mrbot_url.replace("0.1.0", "0.2.0"),
        sha256=sha256_file(served)[0], size=served.stat().st_size,
    )
    entry.latest = "0.2.0"
    _serve_catalog(gh, catalog)

    fresh = tmp_path / "fresh"   # nothing trusted here: the catalog alone says the maker signed before
    for require_signed in (True, False):
        with pytest.raises(SignerChangedError, match="published signed releases before"):
            _pull(gh, "wizard/demo_app@0.2.0", fresh, install=False, require_signed=require_signed)
    assert load_trusted_signers(fresh / "cache") == {}
    relaxed = _pull(gh, "wizard/demo_app@0.2.0", fresh, install=False, allow_unsigned=True)
    assert (relaxed.signed, relaxed.source) == (False, "catalog")
    # The first version has no signed version before it: not a signer change.
    assert _pull(gh, "wizard/demo_app@0.1.0", fresh, install=False, require_signed=True).signed is True


def test_push_new_app_requires_a_visibility_choice(gh: FakeGitHub, tmp_path: Path) -> None:
    with pytest.raises(StoreError, match="pass --public or --private"):
        _push(gh, _project(tmp_path), visibility=None, catalog=False)
    assert ("wizard", "demo_app") not in gh.repos


def test_private_app_is_unlisted_and_only_collaborators_can_pull(gh: FakeGitHub, tmp_path: Path) -> None:
    asked: list[bool] = []

    def ask() -> str:
        asked.append(True)
        return "private"

    project = _project(tmp_path)
    result = _push(gh, project, visibility=ask)
    assert asked == [True]
    assert result.private is True and result.listed is False
    assert "private" in (result.catalog_note or "") and "store publish" in (result.catalog_note or "")
    assert gh.repos[("wizard", "demo_app")]["private"] is True
    assert store_of(gh).listing_calls() == []
    assert not (gh.server.root / "wizard" / "demo_app").exists()  # nothing reachable on the public path

    _set_version(project, "0.2.0")
    second = _push(gh, project, visibility=ask)   # follows the repo: still private, no second question
    assert asked == [True] and second.private is True

    pulled = _pull(gh, "wizard/demo_app", tmp_path)  # the fake client carries a token = a collaborator
    assert pulled.private is True and pulled.source == "github" and pulled.ref.version == "0.2.0"
    assert pulled.signed is True and pulled.installed_to is not None
    assert "resolve_asset_download" in gh.calls
    assert not any(p.startswith("/wizard/") for p, _h in gh.server.requests)  # never tried the public URL

    gh.token = None  # a stranger
    with pytest.raises(NotFoundError, match="private app"):
        _pull(gh, "wizard/demo_app", tmp_path / "stranger")


def test_private_pull_survives_an_expiring_download_link(gh: FakeGitHub, tmp_path: Path) -> None:
    project = _project(tmp_path)
    (project / "weights" / "policy.pt").write_bytes(b"\x07" * (200 * 1024))
    _push(gh, project, visibility="private")
    gh.server.expire_query, gh.server.expire_after = "sig=1", 1   # the first signed link dies after the probe
    pulled = _pull(gh, "wizard/demo_app", tmp_path, install=False)
    assert pulled.private is True
    assert gh.calls.count("resolve_asset_download") >= 2


def test_push_public_flag_on_a_private_app_points_to_publish(gh: FakeGitHub, tmp_path: Path) -> None:
    project = _project(tmp_path)
    _push(gh, project, visibility="private")
    _set_version(project, "0.2.0")
    with pytest.raises(StoreError, match="monorobot store publish"):
        _push(gh, project, visibility="public")
    public_project = init_project("other_app", parent=tmp_path / "src2")
    (public_project / "weights").mkdir()
    _push(gh, public_project, visibility="public", catalog=False)
    with pytest.raises(StoreError, match="already public"):
        _push(gh, public_project, visibility="private", catalog=False)


def test_publish_takes_a_private_app_public_and_lists_its_latest(gh: FakeGitHub, tmp_path: Path) -> None:
    project = _project(tmp_path)
    _push(gh, project, visibility="private")
    _set_version(project, "0.2.0")
    _push(gh, project, visibility="private")

    with pytest.raises(StoreError, match="make_public"):
        publish("wizard/demo_app", gh=gh, sleep=lambda _s: None)
    assert gh.repos[("wizard", "demo_app")]["private"] is True

    result = publish("wizard/demo_app", gh=gh, make_public=True, sleep=lambda _s: None)
    assert result.made_public is True and result.version == "0.2.0"
    assert gh.repos[("wizard", "demo_app")]["private"] is False
    catalog = _listed(gh, result)
    entry = catalog.get("wizard/demo_app")
    assert entry is not None and list(entry.versions) == ["0.2.0"] and entry.versions["0.2.0"].signed
    assert _served_asset(gh, version="0.2.0").is_file()   # now on the public path

    gh.token = None
    pulled = _pull(gh, "wizard/demo_app@0.2.0", tmp_path / "stranger", install=False)
    assert pulled.private is False and pulled.signed is True


def test_publish_specific_version_and_refuses_unsigned(gh: FakeGitHub, tmp_path: Path) -> None:
    project = _project(tmp_path)
    _push(gh, project, visibility="private", sign=False)      # 0.1.0 unsigned
    _set_version(project, "0.2.0")
    _push(gh, project, visibility="private")                  # 0.2.0 signed
    with pytest.raises(VerifyError, match="unsigned"):
        publish("wizard/demo_app@0.1.0", gh=gh, make_public=True, sleep=lambda _s: None)
    assert gh.repos[("wizard", "demo_app")]["private"] is True  # refused before flipping visibility
    result = publish(
        "wizard/demo_app@0.2.0", gh=gh, make_public=True, sleep=lambda _s: None,
    )
    assert result.version == "0.2.0" and result.made_public


def test_publish_with_the_store_off_refuses_before_making_anything_public(
    gh: FakeGitHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _push(gh, _project(tmp_path), visibility="private")
    monkeypatch.setenv("MONOROBOT_STORE_URL", "off")
    with pytest.raises(StoreOff, match="MONOROBOT_STORE_URL=off"):
        publish("wizard/demo_app", gh=gh, make_public=True, sleep=lambda _s: None)
    assert gh.repos[("wizard", "demo_app")]["private"] is True


def test_publish_the_store_cannot_take_says_run_it_again(gh: FakeGitHub, tmp_path: Path) -> None:
    _push(gh, _project(tmp_path), visibility="private")
    store_of(gh).listing = "post_503"
    result = publish("wizard/demo_app", gh=gh, make_public=True, sleep=lambda _s: None)
    assert result.made_public is True and result.listed is False and result.unavailable is True
    assert "Run `monorobot store publish wizard/demo_app@0.1.0` again" in (result.catalog_note or "")
    store_of(gh).listing = "live"
    again = publish("wizard/demo_app@0.1.0", gh=gh, sleep=lambda _s: None)
    assert again.listed_now is True and again.made_public is False


def test_publish_rejects_other_owners_and_missing_apps(gh: FakeGitHub, tmp_path: Path) -> None:
    with pytest.raises(StoreError, match="only publish your own apps"):
        publish("someone/demo_app", gh=gh, make_public=True)
    gh.add_repo("someone", "demo_app")   # a personal account that made you a collaborator is still not yours
    with pytest.raises(StoreError, match="only publish your own apps"):
        publish("someone/demo_app", gh=gh, make_public=True)
    gh.add_org("acme", members=["wizard"])
    gh.add_repo("acme", "demo_app", push=False)
    with pytest.raises(StoreError, match="don't have write access"):
        publish("acme/demo_app", gh=gh, make_public=True)
    with pytest.raises(NotFoundError, match="does not exist"):
        publish("acme/ghost", gh=gh, make_public=True)
    with pytest.raises(NotFoundError, match="does not exist"):
        publish("wizard/ghost", gh=gh, make_public=True)


def _set_publisher(project: Path, publisher: str) -> None:
    py = project / "pyproject.toml"
    text = py.read_text(encoding="utf-8")
    # The template mentions the table only in a comment.
    if not re.search(r"(?m)^\[tool\.monorobot\]\n", text):
        text += "\n[tool.monorobot]\n"
    text = re.sub(r'(?m)^publisher = ".*"\n', "", text)
    text = re.sub(r"(?m)^\[tool\.monorobot\]\n", f'[tool.monorobot]\npublisher = "{publisher}"\n', text, count=1)
    py.write_text(text, encoding="utf-8")


def test_push_to_an_organization_records_the_member_as_signer(gh: FakeGitHub, tmp_path: Path) -> None:
    gh.add_org("Acme", members=["wizard"])
    result = _push(gh, _project(tmp_path), owner="acme")

    assert result.ref == "Acme/demo_app@0.1.0"               # the org's canonical spelling
    assert result.signed_by == "wizard" and result.organization is True
    assert "create_org_repo:Acme/demo_app" in gh.calls
    release = gh.get_release_by_tag("Acme", "demo_app", "v0.1.0")
    assert release is not None and release["author"]["login"] == "wizard"
    assert "signed: yes (SSH signature by @wizard" in release["body"]
    assert "monorobot pull Acme/demo_app@0.1.0" in release["body"]

    catalog = _listed(gh, result)
    entry = catalog.get("acme/demo_app")
    assert entry is not None and entry.handle == "Acme"
    assert entry.versions["0.1.0"].signed_by == "wizard"
    assert '"signed_by": "wizard"' in catalog.to_json()

    # Installing verifies against the *member's* keys and says who signed for whom.
    pulled = _pull(gh, "acme/demo_app", tmp_path)
    assert pulled.source == "catalog" and pulled.signed is True and pulled.signed_by == "wizard"
    assert "for wizard" in pulled.signature_note and "(publishing for Acme)" in pulled.signature_note
    assert pulled.manifest.author.handle == "Acme"
    assert "fetch_ssh_keys:wizard" in gh.calls and "fetch_ssh_keys:Acme" not in gh.calls
    # Before the catalog lists it, GitHub's release author tells pull whose keys to use.
    _serve_catalog(gh, None)
    direct = _pull(gh, "acme/demo_app", tmp_path / "direct", refresh=True)
    assert direct.source == "github" and direct.signed is True and direct.signed_by == "wizard"


def test_push_publisher_comes_from_pyproject_unless_overridden(gh: FakeGitHub, tmp_path: Path) -> None:
    gh.add_org("acme", members=["wizard"])
    gh.add_org("beta", members=["wizard"])
    project = _project(tmp_path)
    _set_publisher(project, "acme")
    assert _push(gh, project, catalog=False).handle == "acme"
    _set_version(project, "0.2.0")
    assert _push(gh, project, owner="beta", catalog=False).handle == "beta"
    _set_version(project, "0.3.0")
    assert _push(gh, project, owner="wizard", catalog=False).handle == "wizard"   # back to yourself
    _set_publisher(project, "not a handle")
    with pytest.raises(StoreError, match="publisher` must be a GitHub login"):
        _push(gh, project, catalog=False)


def test_push_to_an_organization_you_are_not_in_is_explained(gh: FakeGitHub, tmp_path: Path) -> None:
    project = _project(tmp_path)
    with pytest.raises(StoreError, match="no GitHub user or organization named 'nowhere'"):
        _push(gh, project, owner="nowhere", catalog=False)
    gh.add_org("acme", members=["other"])
    with pytest.raises(StoreError, match="wizard is not a member of the acme organization"):
        _push(gh, project, owner="acme", catalog=False)
    gh.add_org("locked", members=["wizard"], can_create=False)
    with pytest.raises(StoreError, match="locked does not let you create public repositories"):
        _push(gh, project, owner="locked", catalog=False)
    gh.add_org("thrifty", members=["wizard"], can_create_private=False)
    with pytest.raises(StoreError, match="thrifty does not let you create private repositories"):
        _push(gh, project, owner="thrifty", visibility="private", catalog=False)
    assert not any(k[1] == "demo_app" for k in gh.repos)

    # An existing org repo the member can't write to.
    gh.add_repo("acme", "demo_app", push=False)
    with pytest.raises(StoreError, match="only members of acme with write access"):
        _push(gh, project, owner="acme", catalog=False)


def test_publish_org_app_needs_admin_to_flip_and_keeps_the_signer(
    gh: FakeGitHub, tmp_path: Path,
) -> None:
    gh.add_org("acme", members=["wizard", "colleague"], owners=["boss"])
    project = _project(tmp_path)
    pushed = _push(gh, project, owner="acme", visibility="private")
    assert pushed.private is True and gh.repos[("acme", "demo_app")]["permissions"]["admin"] is False

    # The member who pushed has write access but not admin: can't flip visibility.
    with pytest.raises(StoreError, match="needs admin rights"):
        publish("acme/demo_app", gh=gh, make_public=True, sleep=lambda _s: None)
    assert gh.repos[("acme", "demo_app")]["private"] is True

    # An owner can; the store decides whether it takes the listing from them.
    gh.repos[("acme", "demo_app")]["permissions"]["admin"] = True
    gh.login = "boss"
    result = publish("acme/demo_app", gh=gh, make_public=True, sleep=lambda _s: None)
    assert result.made_public is True and result.signed_by == "wizard"   # the signer stays the one who pushed
    catalog = _listed(gh, result)
    assert catalog.get("acme/demo_app").versions["0.1.0"].signed_by == "wizard"  # type: ignore[union-attr]

    # A stranger with no write access is refused outright.
    gh.login = "stranger"
    gh.repos[("acme", "demo_app")]["permissions"] = {"admin": False, "push": False, "pull": True}
    with pytest.raises(StoreError, match="don't have write access"):
        publish("acme/demo_app", gh=gh, sleep=lambda _s: None)


def _release_as(gh: FakeGitHub, login: str, key: Path | None, owner: str, project: Path, version: str) -> None:
    """Make and upload a release of ``project`` under ``owner`` as ``login``, signed with ``key`` (None = unsigned)."""
    _set_version(project, version)
    tarball = build_mrbot(project, author_handle=owner)
    sig = sign_file(tarball, key) if key else None
    previous = gh.login
    gh.login = login
    try:
        release = gh.create_release(owner, project.name, tag=f"v{version}", name=version, body="")
        gh.upload_release_asset(owner, project.name, release["id"], tarball, content_type="application/gzip")
        if sig:
            gh.upload_release_asset(owner, project.name, release["id"], sig, content_type="application/octet-stream")
    finally:
        gh.login = previous


def test_pull_personal_app_always_verifies_against_the_owner(gh: FakeGitHub, tmp_path: Path) -> None:
    # mallory has write access on wizard's repo and cut a release signed with *her* key.
    project = _project(tmp_path)
    _push(gh, project, catalog=False)
    mallory_key, mallory_pub = make_ed25519_key(tmp_path / "keys", "mallory")
    gh.keys["mallory"] = [mallory_pub]
    _release_as(gh, "mallory", mallory_key, "wizard", project, "0.2.0")

    with pytest.raises(VerifyError, match="does NOT verify for wizard"):
        _pull(gh, "wizard/demo_app@0.2.0", tmp_path)
    assert "fetch_ssh_keys:mallory" not in gh.calls   # her keys were never even consulted


def test_pull_org_release_created_by_a_bot_cannot_be_verified(gh: FakeGitHub, tmp_path: Path) -> None:
    gh.add_org("acme", members=["wizard"])
    project = _project(tmp_path)
    _push(gh, project, owner="acme", catalog=False)
    _release_as(gh, "github-actions[bot]", gh.signing_key, "acme", project, "0.2.0")  # type: ignore[attr-defined]
    with pytest.raises(VerifyError, match=r"created by @github-actions\[bot\] \(an app or bot\)"):
        _pull(gh, "acme/demo_app@0.2.0", tmp_path)
    # Unsigned bot releases install like any unsigned release, with the warning: nothing to attribute.
    _release_as(gh, "github-actions[bot]", None, "acme", project, "0.3.0")
    pulled = _pull(gh, "acme/demo_app@0.3.0", tmp_path / "u", install=False)
    assert pulled.signed is False and pulled.signed_by == ""


def test_pull_catalog_entry_signed_by_an_org_name_is_refused_clearly(gh: FakeGitHub, tmp_path: Path) -> None:
    gh.add_org("acme", members=["wizard"])
    result = _push(gh, _project(tmp_path), owner="acme")
    catalog = _listed(gh, result)
    catalog.get("acme/demo_app").versions["0.1.0"].signed_by = "acme"  # type: ignore[union-attr]
    _serve_catalog(gh, catalog)
    gh.keys.pop("acme", None)
    with pytest.raises(VerifyError, match="publishes no keys for that name"):
        _pull(gh, "acme/demo_app", tmp_path)


def test_publish_personal_app_whose_release_a_collaborator_created_is_refused(gh: FakeGitHub, tmp_path: Path) -> None:
    project = _project(tmp_path)
    _push(gh, project, visibility="private")
    _release_as(gh, "mallory", gh.signing_key, "wizard", project, "0.2.0")  # type: ignore[attr-defined]
    with pytest.raises(StoreError, match="created by @mallory; apps under your own login are signed by you"):
        publish("wizard/demo_app@0.2.0", gh=gh, make_public=True, sleep=lambda _s: None)
    assert gh.repos[("wizard", "demo_app")]["private"] is True


def test_publish_org_app_when_only_owners_may_change_visibility(gh: FakeGitHub, tmp_path: Path) -> None:
    gh.add_org("acme", owners=["wizard"])
    _push(gh, _project(tmp_path), owner="acme", visibility="private")
    gh.visibility_locked = True
    with pytest.raises(StoreError, match="only organization owners to change repository visibility"):
        publish("acme/demo_app", gh=gh, make_public=True, sleep=lambda _s: None)
    assert gh.repos[("acme", "demo_app")]["private"] is True and store_of(gh).listing_calls() == []


def test_push_prebuilt_tarball_built_for_an_organization(gh: FakeGitHub, tmp_path: Path) -> None:
    gh.add_org("acme", members=["wizard"])
    prebuilt = build_mrbot(_project(tmp_path), author_handle="acme")
    result = _push(gh, prebuilt, catalog=False)
    assert result.handle == "acme" and result.signed_by == "wizard"
    assert ("acme", "demo_app") in gh.repos


def test_publish_org_app_by_its_signer(gh: FakeGitHub, tmp_path: Path) -> None:
    gh.add_org("acme", owners=["wizard"])
    _push(gh, _project(tmp_path), owner="acme", visibility="private")
    result = publish("acme/demo_app", gh=gh, make_public=True, sleep=lambda _s: None)
    assert result.made_public and result.signed_by == "wizard" and result.listed_now


def test_push_lists_what_the_app_says_it_uses(gh: FakeGitHub, tmp_path: Path) -> None:
    project = _project(tmp_path)
    py = project / "pyproject.toml"
    py.write_text(py.read_text() + '\n[tool.monorobot]\nnetwork = true\ngpu = "optional"\n', encoding="utf-8")
    catalog = _listed(gh, _push(gh, project))
    v = catalog.get("wizard/demo_app").versions["0.1.0"]  # type: ignore[union-attr]
    assert v.permissions is not None and v.permissions.network is True and v.permissions.gpu == "optional"
    assert v.devices is not None and v.devices.required == []
    assert v.weights_download is None          # its one weight file is in the package


_ALSO_USES_AND_A_CAMERA = """
also_uses:
  - name: leader
    type: hf_so101_leader
    required: true
    kwargs: {use_default_calibration: true}
devices:
  - {name: wrist, type: camera, required: false}
"""


def test_catalog_version_entry_is_the_entry_push_lists(gh: FakeGitHub, tmp_path: Path) -> None:
    project = _project(tmp_path)
    robot_yaml = project / "robot.yaml"
    robot_yaml.write_text(robot_yaml.read_text().replace("devices: []", "") + _ALSO_USES_AND_A_CAMERA,
                          encoding="utf-8")
    py = project / "pyproject.toml"
    py.write_text(py.read_text() + '\n[tool.monorobot]\nnetwork = true\nwhats_new = "First version."\n',
                  encoding="utf-8")
    result = _push(gh, project, visibility="public")
    assert result.listed_now is True

    listed = store_of(gh).listing_calls()[-1].body["entry"]
    manifest = read_manifest(project / "dist" / "demo_app-0.1.0.mrbot")

    def entry_of(private: bool) -> dict:
        return push_module.catalog_version_entry(
            manifest, mrbot_url=result.mrbot_url, sig_url=result.sig_url, sha256=result.sha256, size=result.size,
            signed_by=result.signed_by, private=private, published_at=listed["published_at"],
        )

    entry = entry_of(False)
    assert entry == listed
    assert list(entry) == list(listed)    # in the same order, so catalog.json reads the same
    assert entry["also_uses"] == [{"name": "leader", "type": "hf_so101_leader", "required": True}]
    assert entry["notes"] == "First version."
    assert entry["devices"] == {"required": [], "optional": ["camera"]}
    assert entry["permissions"]["network"] is True
    assert (entry["signed_by"], entry["sig_url"]) == ("wizard", result.sig_url)
    assert "private" not in entry
    assert entry_of(True) == {**entry, "private": True}   # what a test store lists for a private app


def test_catalog_version_entry_keeps_what_it_is_given(tmp_path: Path) -> None:
    mrbot = build_mrbot(_project(tmp_path), author_handle="wizard")
    entry = push_module.catalog_version_entry(
        read_manifest(mrbot), mrbot_url="https://github.com/wizard/demo_app/releases/download/v0.1.0/x.mrbot",
        sig_url=None, sha256="a" * 64, size=123, signed_by="", private=False,
    )
    assert (entry["signed_by"], entry["sig_url"], entry["published_at"]) == ("", None, "")
    assert (entry["sha256"], entry["size"]) == ("a" * 64, 123)
    assert entry["also_uses"] == [] and "notes" not in entry and "private" not in entry


def test_pull_hands_the_listing_to_before_download(gh: FakeGitHub, tmp_path: Path) -> None:
    _listed(gh, _push(gh, _project(tmp_path)))
    seen = []

    def stop(pinned, resolved) -> None:
        seen.append((str(pinned), resolved.listing))
        raise KeyboardInterrupt   # whatever the hook raises stops the pull

    with pytest.raises(KeyboardInterrupt):
        _pull(gh, "wizard/demo_app", tmp_path, before_download=stop)
    assert seen[0][0] == "wizard/demo_app@0.1.0"
    assert seen[0][1] is not None and seen[0][1].permissions is not None
    assert gh.server.requests_for(".mrbot") == []

    _serve_catalog(gh, None)    # resolved from GitHub: no listing to show
    seen.clear()
    with pytest.raises(KeyboardInterrupt):
        _pull(gh, "wizard/demo_app", tmp_path, before_download=stop, refresh=True)
    assert seen[0][1] is None


def test_pull_records_the_store_origin(gh: FakeGitHub, tmp_path: Path) -> None:
    from monorobot.packaging.install import read_origin

    result = _push(gh, _project(tmp_path))
    _listed(gh, result)
    pulled = _pull(gh, "wizard/demo_app", tmp_path)
    origin = read_origin(pulled.installed_to)
    assert (origin.source, origin.owner, origin.version, origin.signed_by, origin.sha256) == (
        "store", "wizard", "0.1.0", "wizard", result.sha256,
    )


def test_pull_refuses_another_makers_app_of_the_same_name_before_downloading(gh: FakeGitHub, tmp_path: Path) -> None:
    from monorobot.packaging.install import InstallError, NameClashError, install_mrbot, read_origin

    _listed(gh, _push(gh, _project(tmp_path)))
    local = init_project("demo_app", parent=tmp_path / "mine")          # my own demo_app, built here
    install_mrbot(build_mrbot(local, author_handle="zed"), apps_root=tmp_path / "apps")

    with pytest.raises(NameClashError, match="from a .mrbot file by zed, and this one is from wizard/demo_app"):
        _pull(gh, "wizard/demo_app", tmp_path, force=True)
    assert gh.server.requests_for(".mrbot") == []      # refused before any download

    pulled = _pull(gh, "wizard/demo_app", tmp_path, replace_other=True)
    assert read_origin(pulled.installed_to).owner == "wizard"
    assert read_origin(tmp_path / "apps" / "demo_app.backup").owner == "zed"

    # The same app again: an update needs --force and is refused before downloading too.
    requests = len(gh.server.requests_for(".mrbot"))
    with pytest.raises(InstallError, match="already exists. Pass --force"):
        _pull(gh, "wizard/demo_app", tmp_path)
    assert len(gh.server.requests_for(".mrbot")) == requests
    assert _pull(gh, "wizard/demo_app", tmp_path, force=True).installed_to is not None


def test_pull_with_replace_updates_the_same_app_and_keeps_the_compat_check(
    gh: FakeGitHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from monorobot.packaging import install as install_module
    from monorobot.packaging.install import CompatError, NameClashError, install_mrbot, read_origin

    project = _project(tmp_path)
    _listed(gh, _push(gh, project))
    _pull(gh, "wizard/demo_app", tmp_path)
    _set_version(project, "0.2.0")
    _listed(gh, _push(gh, project))

    updated = _pull(gh, "wizard/demo_app", tmp_path, replace=True, refresh=True)
    assert read_origin(updated.installed_to).version == "0.2.0"
    assert read_origin(tmp_path / "apps" / "demo_app.backup").version == "0.1.0"

    with monkeypatch.context() as patch:
        patch.setattr(install_module, "MONOROBOT_VERSION", "0.0.1")    # an engine too old for the package
        with pytest.raises(CompatError, match="needs monorobot"):
            _pull(gh, "wizard/demo_app@0.1.0", tmp_path, replace=True)
    assert read_origin(tmp_path / "apps" / "demo_app").version == "0.2.0"

    other_apps = tmp_path / "other-apps"
    install_mrbot(build_mrbot(init_project("demo_app", parent=tmp_path / "mine"), author_handle="zed"),
                  apps_root=other_apps)
    with pytest.raises(NameClashError):     # replace is for the same app only
        pull("wizard/demo_app", gh=gh, apps_root=other_apps, cache_dir=tmp_path / "cache", replace=True)


def test_a_dry_run_that_has_no_visibility_yet_warns_when_the_store_is_off(
    gh: FakeGitHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The publish check before private or public is chosen: not refused as if public, a warning instead."""
    monkeypatch.setenv("MONOROBOT_STORE_URL", "off")
    for visibility in (None, lambda: "public"):
        result = _push(gh, _project(tmp_path / str(id(visibility))), visibility=visibility, dry_run=True)
        assert result.dry_run is True
        assert any("The store is off" in w and "a private one is fine" in w for w in result.warnings), result.warnings
    with pytest.raises(StoreOff):                     # once public is chosen, refused as before
        _push(gh, _project(tmp_path / "public"), visibility="public", dry_run=True)


@requires_sshsig
def test_an_unsigned_public_push_is_refused_while_the_store_cant_say_whether_it_was_signed(
    gh: FakeGitHub, tmp_path: Path,
) -> None:
    store_of(gh).old_server = True                    # the store answers no catalog
    with pytest.raises(VerifyError, match="can't be read now") as caught:
        _push(gh, _project(tmp_path), key_path=None)
    assert "monorobot login" in str(caught.value)
    assert ("wizard", "demo_app") not in gh.repos and not any(c.startswith("create_release") for c in gh.calls)

    gh.add_repo("wizard", "demo_app")                 # an app released before: refused before a release too
    with pytest.raises(VerifyError, match="can't be read now"):
        _push(gh, _project(tmp_path / "again"), key_path=None)
    assert gh.releases.get(("wizard", "demo_app"), []) == []

    private = _push(gh, _project(tmp_path / "p", name="private_app"), key_path=None, visibility="private")
    assert private.private is True and private.sig_url is None      # never listed: nothing to tell apart
    explicit = _push(gh, _project(tmp_path / "e", name="explicit_app"), sign=False, catalog=False)
    assert explicit.sig_url is None                                  # --no-sign still publishes unsigned

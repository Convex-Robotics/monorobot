"""``monorobot store remove``: taking listings out of the store."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from monorobot.cli.init import init_project
from monorobot.store.errors import NotFoundError, StoreError, StoreOff, StoreUnavailable
from monorobot.store.push import push
from monorobot.store.remove import ALREADY_REMOVED, remove

from .store_api_fake import FakeStore, listing_store  # noqa: F401
from .store_helpers import FakeGitHub, local_server, make_ed25519_key, requires_sshsig  # noqa: F401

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


def _store(gh: FakeGitHub) -> FakeStore:
    return gh.store  # type: ignore[attr-defined]


def _project(tmp_path: Path, version: str) -> Path:
    project = tmp_path / "src" / "demo_app"
    if not project.exists():
        project = init_project("demo_app", parent=tmp_path / "src")
    py = project / "pyproject.toml"
    py.write_text(re.sub(r'(?m)^version = ".*"$', f'version = "{version}"', py.read_text()), encoding="utf-8")
    return project


def _publish(gh: FakeGitHub, tmp_path: Path, version: str, *, owner: str | None = None) -> None:
    result = push(
        _project(tmp_path, version), gh=gh, owner=owner, key_path=gh.signing_key,  # type: ignore[attr-defined]
        sleep=lambda _s: None, visibility="public",
    )
    assert result.listed_now, result.catalog_note


def _remove(gh: FakeGitHub, ref: str, **kw):
    return remove(ref, gh=gh, sleep=lambda _s: None, **kw)


def test_remove_one_version_recomputes_latest(gh: FakeGitHub, tmp_path: Path) -> None:
    _publish(gh, tmp_path, "0.1.0")
    _publish(gh, tmp_path, "0.2.0")

    result = _remove(gh, "wizard/demo_app@0.2.0")
    assert result.removed_now is True and result.removed_versions == ["0.2.0"]
    last = _store(gh).listing_calls()[-1]
    assert (last.method, last.path) == ("DELETE", "/v1/listings/wizard/demo_app/0.2.0")
    entry = _store(gh).listed().get("wizard/demo_app")
    assert entry is not None and sorted(entry.versions) == ["0.1.0"] and entry.latest == "0.1.0"
    assert result.deleted_releases == []
    assert gh.get_release_by_tag("wizard", "demo_app", "v0.2.0") is not None  # release untouched


def test_remove_whole_app(gh: FakeGitHub, tmp_path: Path) -> None:
    _publish(gh, tmp_path, "0.1.0")
    _publish(gh, tmp_path, "0.2.0")
    result = _remove(gh, "wizard/demo_app")
    assert result.removed_versions == ["0.1.0", "0.2.0"]
    assert _store(gh).listed().get("wizard/demo_app") is None
    assert _store(gh).listing_calls()[-1].path == "/v1/listings/wizard/demo_app"


def test_remove_with_delete_release(gh: FakeGitHub, tmp_path: Path) -> None:
    _publish(gh, tmp_path, "0.1.0")
    _publish(gh, tmp_path, "0.2.0")
    steps: list[str] = []
    result = _remove(gh, "wizard/demo_app", delete_release=True, on_step=steps.append)
    assert steps == ["catalog", "release"]
    assert result.deleted_releases == ["v0.1.0", "v0.2.0"]
    assert gh.releases[("wizard", "demo_app")] == []
    assert not any(gh.server.root.joinpath("wizard", "demo_app").rglob("*.mrbot"))


def test_remove_requires_ownership(gh: FakeGitHub, tmp_path: Path) -> None:
    _publish(gh, tmp_path, "0.1.0")
    with pytest.raises(StoreError, match="only remove listings of your own apps"):
        _remove(gh, "someone-else/demo_app")
    gh.login = "someone-else"   # a collaborator on wizard's personal repo is still not wizard
    with pytest.raises(StoreError, match="only remove listings of your own apps"):
        _remove(gh, "wizard/demo_app")
    gh.login = "wizard"
    result = _remove(gh, "Wizard/demo_app@0.1.0")
    assert result.handle == "wizard"


def test_remove_unknown_listing_or_version(gh: FakeGitHub, tmp_path: Path) -> None:
    with pytest.raises(NotFoundError, match="not listed"):
        _remove(gh, "wizard/ghost")
    _publish(gh, tmp_path, "0.1.0")
    with pytest.raises(NotFoundError, match="no listed version 9.9.9"):
        _remove(gh, "wizard/demo_app@9.9.9")


def test_remove_org_listing_goes_to_the_store_which_decides(gh: FakeGitHub, tmp_path: Path) -> None:
    gh.add_org("acme", members=["wizard", "colleague"])
    _publish(gh, tmp_path, "0.1.0", owner="acme")
    gh.login = "colleague"
    result = _remove(gh, "acme/demo_app")
    assert result.handle == "acme" and result.removed_now is True
    assert _store(gh).listed().get("acme/demo_app") is None


def test_remove_org_listing_the_store_refuses(gh: FakeGitHub, tmp_path: Path) -> None:
    gh.add_org("acme", members=["wizard"])
    _publish(gh, tmp_path, "0.1.0", owner="acme")
    _store(gh).removal = "post_403_owner"
    result = _remove(gh, "acme/demo_app", delete_release=True)
    assert result.removed_now is False and result.unavailable is False and result.refusal is not None
    assert (result.catalog_note or "").startswith("the store refused it: ")
    assert _store(gh).listed().get("acme/demo_app") is not None
    assert result.deleted_releases == []                       # still listed: its release stays
    assert gh.get_release_by_tag("acme", "demo_app", "v0.1.0") is not None


def test_remove_org_listing_by_its_signer_after_the_repository_is_gone(gh: FakeGitHub, tmp_path: Path) -> None:
    gh.add_org("acme", members=["wizard"])
    _publish(gh, tmp_path, "0.1.0", owner="acme")
    del gh.repos[("acme", "demo_app")]          # the org deleted the repository; orgs can't log in
    result = _remove(gh, "acme/demo_app")
    assert result.removed_versions == ["0.1.0"] and _store(gh).listed().get("acme/demo_app") is None


def test_remove_again_says_the_store_lists_it_no_more(gh: FakeGitHub, tmp_path: Path) -> None:
    _publish(gh, tmp_path, "0.1.0")
    _store(gh).removal = "delete_404"      # another remove took it out after this one read the catalog
    result = _remove(gh, "wizard/demo_app@0.1.0", delete_release=True)
    assert result.removed_now is False and result.catalog_note == ALREADY_REMOVED
    assert result.deleted_releases == ["v0.1.0"]               # not listed any more: the release may go


@pytest.mark.parametrize("answer", ["post_503", "post_502"])
def test_remove_the_store_cannot_take_removes_nothing(gh: FakeGitHub, tmp_path: Path, answer: str) -> None:
    _publish(gh, tmp_path, "0.1.0")
    _store(gh).removal = answer
    result = _remove(gh, "wizard/demo_app", delete_release=True)
    assert result.removed_now is False and result.unavailable is True
    assert "nothing was removed" in (result.catalog_note or "") and "again" in (result.catalog_note or "")
    assert result.deleted_releases == []
    assert gh.get_release_by_tag("wizard", "demo_app", "v0.1.0") is not None
    assert _store(gh).listed().get("wizard/demo_app") is not None


def test_remove_when_the_store_cannot_be_read_removes_nothing(gh: FakeGitHub, tmp_path: Path) -> None:
    _publish(gh, tmp_path, "0.1.0")
    _store(gh).stop()
    with pytest.raises(StoreUnavailable, match="nothing was removed"):
        _remove(gh, "wizard/demo_app", delete_release=True)
    assert gh.get_release_by_tag("wizard", "demo_app", "v0.1.0") is not None


def test_remove_with_the_store_off_refuses(gh: FakeGitHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _publish(gh, tmp_path, "0.1.0")
    monkeypatch.setenv("MONOROBOT_STORE_URL", "off")
    with pytest.raises(StoreOff, match="MONOROBOT_STORE_URL=off"):
        _remove(gh, "wizard/demo_app", delete_release=True)
    assert gh.get_release_by_tag("wizard", "demo_app", "v0.1.0") is not None

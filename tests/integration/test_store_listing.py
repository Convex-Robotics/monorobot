"""Push, make public and remove through the hosted store's listing API.

A listing is one call. When the store can't take it, nothing is listed and the result says to run the same
command again; with the store off, nothing that would be listed is published at all.
"""

from __future__ import annotations

import re
import socket
from pathlib import Path

import pytest

from monorobot.cli.init import init_project
from monorobot.store.catalog import load_catalog
from monorobot.store.errors import NotFoundError, OrgRefused, StoreOff, StoreUnavailable
from monorobot.store.publish import publish
from monorobot.store.push import push
from monorobot.store.remove import remove
from monorobot.store.storeapi import HELD_NOTE, LISTED_NOTE, REMOVED_NOTE, STILL_LISTED_NOTE
from tests.unit.store_api_fake import FakeStore
from tests.unit.store_helpers import FakeGitHub, local_server, make_ed25519_key, requires_sshsig  # noqa: F401

pytestmark = [pytest.mark.integration, requires_sshsig]

WRONG_APP = (403, {}, {"error": {"code": "wrong_app", "message": "", "detail": "github: the token was issued to "
                                                                              "another app"}})


@pytest.fixture
def gh(local_server, tmp_path: Path) -> FakeGitHub:  # noqa: F811
    fake = FakeGitHub(local_server, login="wizard")
    (tmp_path / "keys").mkdir()
    key, pub = make_ed25519_key(tmp_path / "keys", "monorobot_ed25519")
    fake.keys["wizard"] = [pub]
    fake.signing_key = key  # type: ignore[attr-defined]
    return fake


@pytest.fixture
def store(switch_env):
    fake = FakeStore().start()
    switch_env(MONOROBOT_TEST_SEAMS="1", MONOROBOT_STORE_URL=fake.url)
    try:
        yield fake
    finally:
        fake.stop()


def _project(tmp_path: Path, version: str = "0.1.0", name: str = "demo_app") -> Path:
    project = tmp_path / "src" / name
    if not project.exists():
        project = init_project(name, parent=tmp_path / "src")
    py = project / "pyproject.toml"
    py.write_text(re.sub(r'(?m)^version = ".*"$', f'version = "{version}"', py.read_text()), encoding="utf-8")
    return project


def _push(gh: FakeGitHub, source: Path, **kw):
    kw.setdefault("visibility", "public")
    kw.setdefault("key_path", gh.signing_key)  # type: ignore[attr-defined]
    return push(source, gh=gh, sleep=lambda _s: None, **kw)


def _closed_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_push_lists_through_the_store_in_one_call(
    gh: FakeGitHub, store: FakeStore, tmp_path: Path,
) -> None:
    steps: list[str] = []
    said: list[str] = []
    result = _push(gh, _project(tmp_path), on_step=steps.append, log=said.append)

    assert (result.listed_now, result.held, result.listed) == (True, False, True)
    assert result.catalog_note == LISTED_NOTE
    assert steps[-1] == "list" and "Listing it in the store" in said
    assert store.calls() == ["POST /v1/auth/github", "POST /v1/listings", "POST /v1/auth/logout"]
    body = store.listing_calls()[0].body
    assert (body["app"], body["version"]) == ("wizard/demo_app", "0.1.0")
    assert body["repo"] == gh.repo_url("wizard", "demo_app")
    assert body["robots"] == ["hf_so101_follower"] and isinstance(body["description"], str)
    entry = body["entry"]
    assert (entry["mrbot_url"], entry["sha256"], entry["size"], entry["sig_url"], entry["signed_by"]) == (
        result.mrbot_url, result.sha256, result.size, result.sig_url, "wizard")
    assert "private" not in entry and entry["published_at"] and "permissions" in entry

    listed = load_catalog(refresh=True).catalog.get("wizard/demo_app")
    assert listed is not None and listed.versions["0.1.0"].sha256 == result.sha256


def test_push_held_for_review(gh: FakeGitHub, store: FakeStore, tmp_path: Path) -> None:
    store.listing = "post_202_held"
    result = _push(gh, _project(tmp_path))
    assert (result.listed_now, result.held, result.listed) == (False, True, True)
    assert result.catalog_note == HELD_NOTE


def test_a_rerun_of_a_listed_version_is_listed_already(gh: FakeGitHub, store: FakeStore, tmp_path: Path) -> None:
    project = _project(tmp_path)
    first = _push(gh, project)
    store.listing = "post_200_already"
    again = _push(gh, project)
    assert again.uploaded is False and again.listed_now is True and again.catalog_note == LISTED_NOTE
    assert store.listing_calls()[-1].body["entry"]["sha256"] == first.sha256


def test_a_429_on_a_rerun_of_a_listed_version_says_it_stays_listed(
    gh: FakeGitHub, store: FakeStore, tmp_path: Path,
) -> None:
    """The store's rate limit on a refresh of a version it lists already, with these bytes, is not a refusal."""
    project = _project(tmp_path)
    first = _push(gh, project)
    assert first.listed_now is True
    store.listing = "post_429"
    again = _push(gh, project)
    assert again.uploaded is False
    assert (again.listed, again.listed_now, again.held) == (True, True, False)
    assert again.catalog_note is not None
    assert again.catalog_note.startswith(f"{STILL_LISTED_NOTE}; the store didn't take this refresh now: ")
    assert "try again in 540 s" in again.catalog_note and "refused" not in again.catalog_note


@pytest.mark.parametrize("case", ["post_429", "post_422"])
def test_a_refused_rerun_of_a_version_the_store_doesnt_list_stays_a_refusal(
    gh: FakeGitHub, store: FakeStore, tmp_path: Path, case: str,
) -> None:
    """A 429 on a re-push of a version the store never listed, or a 422 on one it lists: refused."""
    project = _project(tmp_path)
    store.listing = "post_422" if case == "post_429" else "post_201_listed"
    _push(gh, project)
    store.listing = case
    again = _push(gh, project)
    assert again.uploaded is False and (again.listed, again.listed_now) == (False, False)
    assert again.catalog_note is not None and again.catalog_note.startswith("the store refused it: ")


@pytest.mark.parametrize(("case", "said"), [
    ("post_409_other_bytes", "is listed with other bytes"),
    ("post_422", "signature does not verify"),
    ("post_403_owner", "may list under"),
    ("post_429", "try again in 540 s"),
])
def test_a_refusal_lists_nothing(
    gh: FakeGitHub, store: FakeStore, tmp_path: Path, case: str, said: str,
) -> None:
    store.listing = case
    result = _push(gh, _project(tmp_path))
    assert result.uploaded is True                     # the release is live: only the listing was refused
    assert (result.listed, result.listed_now, result.held) == (False, False, False)
    assert result.catalog_note is not None and result.catalog_note.startswith("the store refused it: ")
    assert said in result.catalog_note
    assert store.calls()[-1] == "POST /v1/auth/logout"


@pytest.mark.parametrize("how", ["old_server", "post_503", "post_502", "wrong_app", "no_answer"])
def test_when_the_store_cant_take_it_nothing_is_listed_and_the_note_says_run_it_again(
    gh: FakeGitHub, store: FakeStore, tmp_path: Path, switch_env, how: str,
) -> None:
    project = _project(tmp_path)
    if how == "old_server":
        store.old_server = True
    elif how == "wrong_app":
        store.exchange = WRONG_APP
    elif how == "no_answer":
        switch_env(MONOROBOT_STORE_URL=f"http://127.0.0.1:{_closed_port()}")
    else:
        store.listing = how
    said: list[str] = []
    result = _push(gh, project, log=said.append)

    assert result.uploaded is True and gh.get_release_by_tag("wizard", "demo_app", "v0.1.0") is not None
    assert (result.listed, result.listed_now, result.held, result.unavailable) == (False, False, False, True)
    assert result.catalog_note is not None
    assert result.catalog_note.startswith("the store couldn't take the listing (")
    assert result.catalog_note.endswith("). Run `monorobot push` again in a few minutes to list it")
    assert any("run the push again to list it" in line for line in said)
    if how == "wrong_app":
        assert "(wrong_app)" in result.catalog_note and store.listing_calls() == []

    # The same push once the store is back: nothing uploaded, listed.
    store.old_server, store.exchange, store.listing = False, FakeStore().exchange, "post_201_listed"
    switch_env(MONOROBOT_STORE_URL=store.url)
    again = _push(gh, project)
    assert again.uploaded is False and again.listed_now is True and again.unavailable is False


def test_the_hosted_store_never_lists_a_private_app(gh: FakeGitHub, store: FakeStore, tmp_path: Path) -> None:
    shared = _push(gh, _project(tmp_path), visibility="private")         # private, not listed
    assert shared.private is True and shared.listed is False and store.listing_calls() == []


def test_with_the_store_off_push_refuses_before_anything_is_made(
    gh: FakeGitHub, store: FakeStore, tmp_path: Path, switch_env,
) -> None:
    switch_env(MONOROBOT_STORE_URL="off")
    with pytest.raises(StoreOff, match="pass --no-list"):
        _push(gh, _project(tmp_path))
    assert ("wizard", "demo_app") not in gh.repos and store.seen == []
    assert _push(gh, _project(tmp_path), catalog=False).listed is False   # --no-list: released, not listed


def test_make_public_lists_through_the_store(gh: FakeGitHub, store: FakeStore, tmp_path: Path) -> None:
    _push(gh, _project(tmp_path), visibility="private")
    assert store.listing_calls() == []
    steps: list[str] = []
    result = publish("wizard/demo_app", gh=gh, make_public=True,
                     sleep=lambda _s: None, on_step=steps.append)
    assert result.made_public is True and gh.repos[("wizard", "demo_app")]["private"] is False
    assert (result.listed_now, result.held, result.listed) == (True, False, True)
    assert result.catalog_note == LISTED_NOTE and steps == ["repo", "catalog"]
    entry = store.listing_calls()[0].body["entry"]
    assert "private" not in entry and entry["signed_by"] == "wizard"


def test_make_public_the_store_cant_take_says_run_it_again(gh: FakeGitHub, store: FakeStore, tmp_path: Path) -> None:
    _push(gh, _project(tmp_path), visibility="private")
    store.exchange = WRONG_APP
    result = publish("wizard/demo_app", gh=gh, make_public=True, sleep=lambda _s: None)
    assert result.made_public is True and result.listed is False and result.unavailable is True
    assert result.catalog_note == ("the store couldn't take the listing (wrong_app). Run `monorobot store publish "
                                   "wizard/demo_app@0.1.0` again in a few minutes to list it")


def test_make_public_refused(gh: FakeGitHub, store: FakeStore, tmp_path: Path) -> None:
    _push(gh, _project(tmp_path), visibility="private")
    store.listing = "post_422"
    result = publish("wizard/demo_app", gh=gh, make_public=True, sleep=lambda _s: None)
    assert result.made_public is True and result.listed is False and result.unavailable is False
    assert "signature does not verify" in (result.catalog_note or "")


def _remove(gh: FakeGitHub, ref: str, **kw):
    return remove(ref, gh=gh, sleep=lambda _s: None, **kw)


def test_remove_reads_the_stores_catalog_and_takes_it_out(gh: FakeGitHub, store: FakeStore, tmp_path: Path) -> None:
    project = _project(tmp_path)
    _push(gh, project)
    _push(gh, _project(tmp_path, "0.2.0"))
    store.removal = (200, {}, {"app": "wizard/demo_app", "removed": ["0.2.0"], "listed": ["0.1.0"]})

    steps: list[str] = []
    result = _remove(gh, "wizard/demo_app@0.2.0", on_step=steps.append)
    assert result.removed_now is True and result.catalog_note == REMOVED_NOTE
    assert result.removed_versions == ["0.2.0"] and steps == ["catalog", "release"]
    assert "DELETE /v1/listings/wizard/demo_app/0.2.0" in store.calls()
    assert gh.get_release_by_tag("wizard", "demo_app", "v0.2.0") is not None   # the release stays
    assert sorted(load_catalog(refresh=True).catalog.get("wizard/demo_app").versions) == ["0.1.0"]


def test_remove_the_whole_app_and_its_releases(gh: FakeGitHub, store: FakeStore, tmp_path: Path) -> None:
    _push(gh, _project(tmp_path))
    store.removal = (200, {}, {"app": "wizard/demo_app", "removed": ["0.1.0"], "listed": []})
    result = _remove(gh, "wizard/demo_app", delete_release=True)
    assert result.removed_now and result.deleted_releases == ["v0.1.0"]
    assert "DELETE /v1/listings/wizard/demo_app" in store.calls()
    assert gh.get_release_by_tag("wizard", "demo_app", "v0.1.0") is None
    assert load_catalog(refresh=True).catalog.get("wizard/demo_app") is None


def test_remove_of_an_app_the_store_doesnt_list(gh: FakeGitHub, store: FakeStore) -> None:
    with pytest.raises(NotFoundError, match="is not listed in the store"):
        _remove(gh, "wizard/nothing")
    assert store.listing_calls() == []


def test_remove_refused_or_gone_already(gh: FakeGitHub, store: FakeStore, tmp_path: Path) -> None:
    _push(gh, _project(tmp_path))
    store.removal = "post_403_owner"
    refused = _remove(gh, "wizard/demo_app")
    assert refused.removed_now is False and refused.catalog_note.startswith("the store refused it: ")
    store.removal = "delete_404"
    gone = _remove(gh, "wizard/demo_app")
    assert gone.removed_now is False and gone.catalog_note == "the store does not list that any more"


def test_remove_the_store_cant_take_removes_nothing(gh: FakeGitHub, store: FakeStore, tmp_path: Path) -> None:
    _push(gh, _project(tmp_path))
    store.removal = "post_503"
    result = _remove(gh, "wizard/demo_app", delete_release=True)
    assert (result.removed_now, result.unavailable, result.deleted_releases) == (False, True, [])
    assert "nothing was removed" in (result.catalog_note or "")
    assert gh.get_release_by_tag("wizard", "demo_app", "v0.1.0") is not None


def test_remove_with_the_stores_catalog_unreadable_removes_nothing(
    gh: FakeGitHub, store: FakeStore, tmp_path: Path,
) -> None:
    _push(gh, _project(tmp_path))
    store.old_server = True
    with pytest.raises(StoreUnavailable, match="nothing was removed"):
        _remove(gh, "wizard/demo_app", delete_release=True)
    assert store.listing_calls()[-1].method == "POST"      # no DELETE was sent
    assert gh.get_release_by_tag("wizard", "demo_app", "v0.1.0") is not None


def test_remove_with_the_store_off_refuses(gh: FakeGitHub, store: FakeStore, tmp_path: Path, switch_env) -> None:
    _push(gh, _project(tmp_path))
    switch_env(MONOROBOT_STORE_URL="off")
    with pytest.raises(StoreOff):
        _remove(gh, "wizard/demo_app", delete_release=True)
    assert gh.get_release_by_tag("wizard", "demo_app", "v0.1.0") is not None


# --- organizations ---


def _org_project(tmp_path: Path, version: str = "0.1.0") -> Path:
    return _project(tmp_path, version)


@pytest.mark.parametrize("case", ["get_200_not_member", "get_200_requested", "get_200_suspended_as_member"])
def test_a_non_member_of_an_active_store_org_is_stopped_before_anything_is_made(
    gh: FakeGitHub, store: FakeStore, tmp_path: Path, case: str,
) -> None:
    gh.add_org("acme-owner", members=["wizard"])
    store.orgs["get"] = case
    with pytest.raises(OrgRefused) as caught:
        _push(gh, _org_project(tmp_path), owner="Acme-Owner")
    assert caught.value.code == ("org_suspended" if "suspended" in case else "not_org_member")
    assert not any(c.startswith(("create_org_repo", "create_release", "add_topic", "upload_asset")) for c in gh.calls)
    assert ("acme-owner", "demo_app") not in gh.repos and store.listing_calls() == []
    assert ("GET", "/v1/orgs/acme-owner") in {(s.method, s.path) for s in store.seen}
    assert store.calls()[-1] == "POST /v1/auth/logout"


def test_a_non_member_is_stopped_on_an_existing_repo_before_the_topic_or_the_release(
    gh: FakeGitHub, store: FakeStore, tmp_path: Path,
) -> None:
    gh.add_org("acme-owner", members=["wizard"])
    gh.add_repo("acme-owner", "demo_app")
    store.orgs["get"] = "get_200_not_member"
    with pytest.raises(OrgRefused, match="Ask to join: monorobot org join acme-owner"):
        _push(gh, _org_project(tmp_path), owner="Acme-Owner")
    assert not any(c.startswith(("create_release", "add_topic", "upload_asset")) for c in gh.calls)


def test_a_dry_run_says_the_same(gh: FakeGitHub, store: FakeStore, tmp_path: Path) -> None:
    gh.add_org("acme-owner", members=["wizard"])
    store.orgs["get"] = "get_200_not_member"
    with pytest.raises(OrgRefused):
        _push(gh, _org_project(tmp_path), owner="Acme-Owner", dry_run=True)


@pytest.mark.parametrize("case", ["get_200_member", "get_200_pending_as_member", None])
def test_a_member_or_an_org_the_store_doesnt_hold_to_its_rule_goes_on_and_lists(
    gh: FakeGitHub, store: FakeStore, tmp_path: Path, case: str | None,
) -> None:
    gh.add_org("acme-owner", members=["wizard"])
    if case is not None:
        store.orgs["get"] = case
    result = _push(gh, _org_project(tmp_path), owner="Acme-Owner")
    assert result.listed_now is True and result.handle == "acme-owner" and result.signed_by == "wizard"
    assert result.warnings == []
    assert store.listing_calls()[0].body["entry"]["signed_by"] == "wizard"


def test_a_store_that_cant_be_asked_warns_and_goes_on(gh: FakeGitHub, store: FakeStore, tmp_path: Path) -> None:
    gh.add_org("acme-owner", members=["wizard"])
    store.orgs["get"] = (502, {}, "<html>bad gateway</html>")
    said: list[str] = []
    result = _push(gh, _org_project(tmp_path), owner="Acme-Owner", log=said.append)
    assert result.uploaded is True and result.listed_now is True
    words = "the store couldn't be asked whether you are a member of @acme-owner; the release may not be listed"
    assert words in result.warnings
    assert any(line.startswith(f"warning: {words}") for line in said)


def test_no_org_question_for_a_private_app_a_personal_app_or_without_listing(
    gh: FakeGitHub, store: FakeStore, tmp_path: Path,
) -> None:
    gh.add_org("acme-owner", members=["wizard"])
    store.orgs["get"] = "get_200_not_member"
    _push(gh, _org_project(tmp_path), owner="Acme-Owner", visibility="private")
    _push(gh, _org_project(tmp_path, "0.2.0"), owner="Acme-Owner", visibility=None, catalog=False)
    _push(gh, _org_project(tmp_path, "0.3.0"))
    assert store.org_calls() == []


def test_check_org_false_skips_the_question(gh: FakeGitHub, store: FakeStore, tmp_path: Path) -> None:
    gh.add_org("acme-owner", members=["wizard"])
    store.orgs["get"] = "get_200_not_member"
    _push(gh, _org_project(tmp_path), owner="Acme-Owner", dry_run=True, check_org=False)
    assert store.org_calls() == []


def test_make_public_for_an_org_asks_the_store_not_github(gh: FakeGitHub, store: FakeStore, tmp_path: Path) -> None:
    """A store admin who neither made the release nor is a public GitHub member: the store decides."""
    gh.add_org("acme-owner", members=["wizard", "colleague"])
    gh.keys["colleague"] = gh.keys["wizard"]
    gh.login = "colleague"
    _push(gh, _org_project(tmp_path), owner="Acme-Owner", visibility="private")
    gh.login = "wizard"
    gh.repos[("acme-owner", "demo_app")]["permissions"]["admin"] = True   # making it public needs admin on GitHub
    store.orgs["get"] = "get_200_admin"
    gh.calls.clear()
    result = publish("acme-owner/demo_app", gh=gh, make_public=True,
                     sleep=lambda _s: None)
    assert result.made_public and result.listed_now and result.signed_by == "colleague"


def test_make_public_for_an_org_by_a_non_member_stops_before_the_flip(
    gh: FakeGitHub, store: FakeStore, tmp_path: Path,
) -> None:
    gh.add_org("acme-owner", members=["wizard"])
    _push(gh, _org_project(tmp_path), owner="Acme-Owner", visibility="private")
    gh.repos[("acme-owner", "demo_app")]["permissions"]["admin"] = True   # making it public needs admin on GitHub
    store.orgs["get"] = "get_200_not_member"
    with pytest.raises(OrgRefused):
        publish("acme-owner/demo_app", gh=gh, make_public=True, sleep=lambda _s: None)
    assert gh.repos[("acme-owner", "demo_app")]["private"] is True


def test_make_public_goes_on_when_the_store_cant_be_asked_about_the_org(
    gh: FakeGitHub, store: FakeStore, tmp_path: Path,
) -> None:
    gh.add_org("acme-owner", members=["wizard"])
    _push(gh, _org_project(tmp_path), owner="Acme-Owner", visibility="private")
    gh.repos[("acme-owner", "demo_app")]["permissions"]["admin"] = True   # making it public needs admin on GitHub
    store.orgs["get"] = (503, {}, None)
    gh.calls.clear()
    result = publish("acme-owner/demo_app", gh=gh, make_public=True, sleep=lambda _s: None)
    # The listing call asks the store again; it decides.
    assert "set_repo_visibility:acme-owner/demo_app:public" in gh.calls and result.listed_now


def test_removing_an_orgs_version_with_the_store_on_lets_the_store_decide(
    gh: FakeGitHub, store: FakeStore, tmp_path: Path,
) -> None:
    """An admin who neither signed it nor has write access on GitHub: the store, which knows the roles, decides."""
    gh.add_org("acme-owner", members=["wizard", "colleague"])
    gh.keys["colleague"] = gh.keys["wizard"]
    gh.login = "colleague"
    _push(gh, _org_project(tmp_path), owner="Acme-Owner")
    gh.login = "wizard"
    gh.repos[("acme-owner", "demo_app")]["permissions"] = {"admin": False, "push": False, "pull": True}
    store.removal = (200, {}, {"app": "acme-owner/demo_app", "removed": ["0.1.0"], "listed": []})
    gh.calls.clear()
    result = _remove(gh, "acme-owner/demo_app@0.1.0")
    assert result.removed_now is True
    assert "DELETE /v1/listings/acme-owner/demo_app/0.1.0" in store.calls()

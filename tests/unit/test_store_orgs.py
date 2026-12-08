"""The store client's organization calls and the membership standing push asks for,
against ``FakeStore`` answering the organization fixtures."""

from __future__ import annotations

import json

import pytest

from monorobot.store.errors import OrgRefused, StoreRefused, StoreUnavailable
from monorobot.store.orgs import (
    NOT_ORG_MEMBER,
    ORG_SUSPENDED,
    not_member_words,
    org_standing,
    require_member,
)
from monorobot.store.storeapi import ORG_ACTS, store_session

from .store_api_fake import ORG_ROUTES, SESSION, FakeStore, org_answers

TOKEN = "gho_" + "T" * 36


@pytest.fixture
def store(switch_env):
    fake = FakeStore().start()
    switch_env(MONOROBOT_TEST_SEAMS="1", MONOROBOT_STORE_URL=fake.url)
    try:
        yield fake
    finally:
        fake.stop()


def test_the_fixture_has_every_shape_of_the_contract() -> None:
    cases = org_answers()
    org = cases["get_200_member"]["body"]
    assert {"handle", "name", "about", "url", "avatar_url", "github_url", "join_mode", "state", "created_at",
            "counts", "apps", "members", "viewer"} <= set(org)
    assert set(org["counts"]) == {"members", "admins", "apps"}
    assert set(org["viewer"]) == {"role", "state", "can_join", "can_admin"}
    assert set(org["members"][0]) == {"login", "avatar_url", "role", "state", "note", "since", "invited_by"}
    mine = cases["me_orgs_200"]["body"]["orgs"][0]
    assert set(mine) == {"handle", "name", "avatar_url", "state", "role", "member_state", "since", "invited_by"}
    for name, case in cases.items():
        if name.startswith("_"):
            continue
        assert case["headers"]["cache-control"] == "no-store", name


# The engine's own cases: states the server's fixture doesn't record.
ENGINE_OWN = {
    "get_200_invited", "get_200_requested", "get_200_closed", "get_200_suspended_as_member", "get_429",
    "me_orgs_200_empty", "invite_201_admin", "invite_201_active", "invite_409_member", "join_409_asked",
    "approve_200_admin", "forbidden_403_admin", "suspended_403", "create_429", "claim_503",
}


def test_the_fixture_is_the_servers_copy_plus_the_engines_own_cases() -> None:
    cases = {name: case for name, case in org_answers().items() if not name.startswith("_")}
    copied = {name for name, case in cases.items() if "golden" in case}
    assert set(cases) - copied == ENGINE_OWN
    assert {"get_200", "events_200", "patch_200", "get_200_member", "create_201", "gone_200"} <= copied
    for name in copied:
        assert {"golden", "request", "status", "headers", "body"} == set(cases[name]), name
        assert set(cases[name]["request"]) == {"method", "path", "body"}, name
    text = json.dumps(cases)
    assert '"Acme"' not in text and "@Acme " not in text
    assert cases["get_200_member"]["body"]["handle"] == "acme-owner"
    for name in ENGINE_OWN:   # the engine's cases live in the server's world
        body = cases[name]["body"]
        if "handle" in body:
            assert body["handle"] == "acme-owner", name


def test_every_org_route_of_the_fake_is_one_the_client_calls() -> None:
    keys = {key for _method, _pattern, key in ORG_ROUTES}
    assert set(ORG_ACTS) <= keys
    assert {"get", "members", "me", "create", "claim"} <= keys


def test_org_reads_the_page_with_the_session_and_logs_out(store: FakeStore) -> None:
    store.orgs["get"] = "get_200_member"
    with store_session(TOKEN) as session:
        org = session.org("acme-owner")
    assert org is not None and org["handle"] == "acme-owner" and org["viewer"]["state"] == "active"
    get = next(s for s in store.seen if s.method == "GET")
    assert get.path == "/v1/orgs/acme-owner" and get.headers["authorization"] == f"Bearer {SESSION}"
    assert store.logged_out == [SESSION]


def test_an_unknown_org_and_an_older_store_are_none(store: FakeStore) -> None:
    with store_session(TOKEN) as session:
        assert session.org("Nobody") is None
    store.old_server = True
    with store_session(TOKEN) as session:
        assert session.org("acme-owner") is None


def test_handles_are_quoted_in_the_path(store: FakeStore) -> None:
    with store_session(TOKEN) as session:
        session.org("a b/c")
    assert any(s.path == "/v1/orgs/a%20b%2Fc" for s in store.seen)


def test_my_orgs_and_members(store: FakeStore) -> None:
    store.orgs.update(me="me_orgs_200", members="members_200_admin")
    with store_session(TOKEN) as session:
        mine = session.my_orgs()
        members = session.org_members("acme-owner")
    assert [row["handle"] for row in mine] == ["acme-owner", "acme-slow"]
    assert [m["state"] for m in members] == ["active", "active", "invited", "requested"]
    assert ("GET", "/v1/me/orgs") in {(s.method, s.path) for s in store.seen}
    assert ("GET", "/v1/orgs/acme-owner/members") in {(s.method, s.path) for s in store.seen}


@pytest.mark.parametrize(("kind", "login", "method", "path"), [
    ("settings", None, "PATCH", "/v1/orgs/acme-owner"),
    ("invite", None, "POST", "/v1/orgs/acme-owner/members"),
    ("member", "oddgripper", "POST", "/v1/orgs/acme-owner/members/oddgripper"),
    ("join", None, "POST", "/v1/orgs/acme-owner/join"),
    ("mine", None, "POST", "/v1/me/orgs/acme-owner"),
])
def test_org_act_goes_to_its_route_with_its_body(
    store: FakeStore, kind: str, login: str | None, method: str, path: str,
) -> None:
    store.orgs[{"settings": "settings", "invite": "invite", "member": "member", "join": "join",
                "mine": "mine"}[kind]] = "approve_200"
    with store_session(TOKEN) as session:
        answer = session.org_act(kind, "acme-owner", {"action": "x"}, login=login)
    assert answer.status == 200 and answer.body["login"] == "oddgripper"
    seen = next(s for s in store.seen if s.path == path)
    assert seen.method == method and seen.body == {"action": "x"}


def test_org_act_member_needs_a_login(store: FakeStore) -> None:
    with store_session(TOKEN) as session, pytest.raises(ValueError, match="login"):
        session.org_act("member", "acme-owner", {"action": "remove"})


def test_a_gone_answer(store: FakeStore) -> None:
    store.orgs["mine"] = "gone_200"
    with store_session(TOKEN) as session:
        assert session.org_act("mine", "acme-owner", {"action": "leave"}).gone


@pytest.mark.parametrize(("case", "status", "code"), [
    ("remove_409_last_admin", 409, "last_admin"),
    ("forbidden_403_admin", 403, "forbidden"),
    ("join_403_closed", 403, "org_closed"),
    ("invite_409_member", 409, "already_member"),
    ("suspended_403", 403, "org_suspended"),
])
def test_org_refusals_carry_the_store_code(store: FakeStore, case: str, status: int, code: str) -> None:
    store.orgs["member"] = case
    with store_session(TOKEN) as session, pytest.raises(StoreRefused) as caught:
        session.org_act("member", "acme-owner", {"action": "remove"}, login="kettlebot")
    assert (caught.value.status, caught.value.code) == (status, code)
    assert caught.value.message == org_answers()[case]["body"]["error"]["message"]


def test_a_5xx_or_a_strange_answer_is_unavailable(store: FakeStore) -> None:
    store.orgs["get"] = (502, {}, "<html>bad gateway</html>")
    with store_session(TOKEN) as session, pytest.raises(StoreUnavailable):
        session.org("acme-owner")
    store.orgs["get"] = (200, {}, ["not", "an", "object"])
    with store_session(TOKEN) as session, pytest.raises(StoreUnavailable):
        session.org("acme-owner")


@pytest.mark.parametrize(("case", "status"), [("create_201", 201), ("create_202", 202)])
def test_create_sends_the_handle_and_the_token_to_the_auth_route_only(
    store: FakeStore, case: str, status: int,
) -> None:
    store.orgs["create"] = case
    with store_session(TOKEN) as session:
        answer = session.org_github("create", "acme-owner", TOKEN)
    assert answer.status == status
    create = next(s for s in store.seen if s.path == "/v1/auth/orgs")
    assert create.method == "POST" and create.body == {"handle": "acme-owner", "github_token": TOKEN}
    carrying = [s.path for s in store.seen if TOKEN in str(s.body)]
    assert carrying == ["/v1/auth/github", "/v1/auth/orgs"]


def test_claim_posts_the_token_to_the_claim_route(store: FakeStore) -> None:
    store.orgs["claim"] = "claim_200"
    with store_session(TOKEN) as session:
        answer = session.org_github("claim", "acme-owner", TOKEN)
    assert answer.status == 200 and answer.body["viewer"]["role"] == "admin"
    claim = next(s for s in store.seen if s.path == "/v1/auth/orgs/acme-owner/claim")
    assert claim.body == {"github_token": TOKEN}


@pytest.mark.parametrize(("case", "code"), [
    ("create_403_not_owner", "not_org_owner"),
    ("create_403_blocked", "org_app_blocked"),
    ("create_409_exists", "org_exists"),
    ("create_422_no_org", "no_github_org"),
    ("create_429", "rate_limited"),
])
def test_create_refusals(store: FakeStore, case: str, code: str) -> None:
    store.orgs["create"] = case
    with store_session(TOKEN) as session, pytest.raises(StoreRefused) as caught:
        session.org_github("create", "acme-owner", TOKEN)
    assert caught.value.code == code


def test_claim_when_github_is_down_is_unavailable(store: FakeStore) -> None:
    store.orgs["claim"] = "claim_503"
    with store_session(TOKEN) as session, pytest.raises(StoreUnavailable) as caught:
        session.org_github("claim", "acme-owner", TOKEN)
    assert caught.value.why == "github_unavailable"


def test_an_unknown_github_action_is_refused_before_any_call(store: FakeStore) -> None:
    with store_session(TOKEN) as session, pytest.raises(ValueError):
        session.org_github("steal", "acme-owner", TOKEN)
    assert not any("/orgs" in s.path for s in store.seen)


# --- standing ---


def test_no_store_org_keeps_the_github_rule(store: FakeStore) -> None:
    standing = org_standing(TOKEN, "acme-owner")
    assert standing.org is None and not standing.unknown and standing.refusal is None


def test_an_active_member_may_publish(store: FakeStore) -> None:
    store.orgs["get"] = "get_200_member"
    standing = require_member(TOKEN, "acme-owner-Owner")
    assert standing.member and standing.role == "member" and standing.shown == "acme-owner"


@pytest.mark.parametrize("case", ["get_200_not_member", "get_200_requested", "get_200_invited", "get_200_closed"])
def test_anyone_but_an_active_member_is_stopped(store: FakeStore, case: str) -> None:
    store.orgs["get"] = case
    with pytest.raises(OrgRefused) as caught:
        require_member(TOKEN, "acme-owner-Owner")
    assert caught.value.code == NOT_ORG_MEMBER and caught.value.org == "acme-owner"
    assert str(caught.value) == not_member_words("acme-owner")
    assert str(caught.value) == (
        "You're not a member of @acme-owner in the store yet, so nothing was released. "
        "Ask to join: monorobot org join acme-owner"
    )


def test_a_suspended_org_stops_even_its_members(store: FakeStore) -> None:
    store.orgs["get"] = "get_200_suspended_as_member"
    with pytest.raises(OrgRefused) as caught:
        require_member(TOKEN, "acme-owner")
    assert caught.value.code == ORG_SUSPENDED


def test_a_pending_org_changes_no_rule(store: FakeStore) -> None:
    store.orgs["get"] = "get_200_pending_as_member"
    assert require_member(TOKEN, "acme-owner").refusal is None


def test_an_unreachable_or_refusing_store_is_unknown_never_a_stop(store: FakeStore, switch_env) -> None:
    store.orgs["get"] = "get_429"
    standing = require_member(TOKEN, "acme-owner")
    assert standing.unknown and standing.refusal is None
    store.exchange = (503, {}, None)
    assert require_member(TOKEN, "acme-owner").unknown
    switch_env(MONOROBOT_STORE_URL="off")
    assert require_member(TOKEN, "acme-owner").unknown == "off"

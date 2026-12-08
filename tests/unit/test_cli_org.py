"""CLI tests for ``monorobot org …`` (Typer CliRunner) against ``FakeStore`` answering the organization fixtures,
and the words ``push --owner`` says when the store stops it."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from monorobot.cli.init import init_project
from monorobot.cli.main import app
from monorobot.store.auth import Credentials
from monorobot.store.errors import AuthError

from .store_api_fake import SESSION, FakeStore, org_answers, org_case
from .store_helpers import FakeGitHub, local_server, make_ed25519_key, requires_sshsig  # noqa: F401

runner = CliRunner()
TOKEN = "gho_" + "O" * 36


def _my_orgs():
    """The server's ``me_orgs_200`` (an active org and a pending one) plus an invitation and a request."""
    rows = org_answers()["me_orgs_200"]["body"]["orgs"]
    base = {k: rows[0][k] for k in ("avatar_url", "state", "since")}
    return org_case("me_orgs_200", orgs=[
        *rows,
        {**base, "handle": "beta-lab", "name": "Beta Lab", "role": "member", "member_state": "invited",
         "invited_by": "betaboss"},
        {**base, "handle": "gamma-works", "name": "Gamma Works", "role": "member", "member_state": "requested",
         "invited_by": None},
    ])


@pytest.fixture
def store(switch_env, monkeypatch: pytest.MonkeyPatch):
    fake = FakeStore().start()
    switch_env(MONOROBOT_TEST_SEAMS="1", MONOROBOT_STORE_URL=fake.url)
    monkeypatch.setattr("monorobot.cli.org._github_token", lambda: TOKEN)
    try:
        yield fake
    finally:
        fake.stop()


def _org(*args: str, input: str | None = None):
    return runner.invoke(app, ["org", *args], input=input)


def _sent(store: FakeStore, path: str) -> list:
    return [s.body for s in store.seen if s.path == path and s.method != "GET"]


def test_org_is_listed_after_store_in_the_help() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert result.output.index(" store ") < result.output.index(" org ") < result.output.index(" serve ")
    commands = runner.invoke(app, ["org", "--help"]).output
    for name in ("list", "show", "create", "claim", "join", "accept", "leave", "invite", "requests", "approve",
                 "decline", "role", "remove"):
        assert f"  {name} " in commands, name


def test_every_command_needs_the_store(switch_env, monkeypatch: pytest.MonkeyPatch) -> None:
    switch_env(MONOROBOT_STORE_URL="off")
    result = _org("list")
    assert result.exit_code == 1 and "The store is off" in result.output


def test_every_command_needs_a_login(store: FakeStore, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_login() -> str:
        raise AuthError("not logged in, run `monorobot login`")

    monkeypatch.setattr("monorobot.cli.org._github_token", no_login)
    result = _org("list")
    assert result.exit_code == 1 and "monorobot login" in result.output and store.seen == []


def test_one_store_session_per_command_logged_out_after(store: FakeStore) -> None:
    store.orgs["me"] = "me_orgs_200"
    assert _org("list").exit_code == 0
    assert [c for c in store.calls() if "auth" in c] == ["POST /v1/auth/github", "POST /v1/auth/logout"]
    assert store.logged_out == [SESSION]


def test_list(store: FakeStore) -> None:
    store.orgs["me"] = _my_orgs()
    result = _org("list")
    assert result.exit_code == 0, result.output
    out = result.output
    assert "@acme-owner" in out and "Admin" in out and "@acme-slow" in out
    assert "@betaboss invited you: monorobot org accept beta-lab" in out
    assert "You asked to join" in out and "Waiting for a check" in out


def test_list_with_none(store: FakeStore) -> None:
    store.orgs["me"] = "me_orgs_200_empty"
    result = _org("list")
    assert result.exit_code == 0 and "You're not in an organization." in result.output
    assert "monorobot org join <org>" in result.output


def test_show(store: FakeStore) -> None:
    store.orgs["get"] = "get_200_member"
    result = _org("show", "Acme-Owner")
    assert result.exit_code == 0, result.output
    out = result.output
    assert "@acme-owner" in out and "Acme Owner" in out and "No apps from @acme-owner yet." in out
    assert "@kettlebot" in out and "Admin" in out and "@lowtorque" in out and "You're a member." in out


def test_show_lists_the_apps(store: FakeStore) -> None:
    store.orgs["get"] = org_case("get_200_member", about="We build robot arms.", apps=[{
        "id": "acme-owner/pick-place", "name": "pick-place", "description": "Pick and place with an SO-101.",
        "latest_version": "0.2.0", "robots": ["hf_so101_follower"],
    }])
    out = _org("show", "acme-owner").output
    assert "We build robot arms." in out and "acme-owner/pick-place" in out and "0.2.0" in out


def test_show_an_org_that_can_be_joined_and_one_that_isnt_there(store: FakeStore) -> None:
    store.orgs["get"] = "get_200_not_member"
    assert "Ask to join with: monorobot org join acme-owner" in _org("show", "acme-owner").output
    del store.orgs["get"]
    result = _org("show", "Nobody")
    assert result.exit_code == 1
    assert "@Nobody isn't an organization in the store yet." in result.output
    assert "monorobot org create Nobody" in result.output


def test_a_bad_name_is_refused_before_any_call(store: FakeStore) -> None:
    result = _org("show", "not a name")
    assert result.exit_code == 2 and store.seen == []


def test_create_201(store: FakeStore) -> None:
    store.orgs["create"] = "create_201"
    result = _org("create", "acme-owner")
    assert result.exit_code == 0, result.output
    assert ("Created @acme-owner. You're its admin. Members publish with: monorobot push --owner acme-owner"
            in result.output)
    assert _sent(store, "/v1/auth/orgs") == [{"handle": "acme-owner", "github_token": TOKEN}]


def test_create_202(store: FakeStore) -> None:
    store.orgs["create"] = "create_202"
    result = _org("create", "acme-slow")
    assert result.exit_code == 0
    assert ("@acme-slow waits for a check by the Robot App Store team. You'll get a notification when it's ready."
            in result.output)


@pytest.mark.parametrize(("case", "words"), [
    ("create_403_not_owner",
     "GitHub doesn't show you as an owner of @acme-owner. Ask an owner to run: monorobot org create acme-owner"),
    ("create_403_blocked",
     '@acme-owner blocks apps it hasn\'t approved. An owner allows "monorobot" at '
     "https://github.com/organizations/acme-owner/settings/oauth_application_policy, then try again."),
    ("create_409_exists", "This organization is already in the store."),
    ("create_422_no_org", "GitHub has no organization with this name."),
])
def test_create_refusals(store: FakeStore, case: str, words: str) -> None:
    store.orgs["create"] = case
    result = _org("create", "acme-owner")
    assert result.exit_code == 1
    assert words in " ".join(result.output.split())


def test_any_other_refusal_says_the_message_then_the_detail(store: FakeStore) -> None:
    store.orgs["create"] = "create_429"
    result = _org("create", "acme-owner")
    lines = result.output.splitlines()
    assert result.exit_code == 1
    assert any(line.endswith("Too many requests. Try again later.") for line in lines)
    assert "org_create: 2 per 86400 s" in lines and "Try again in 3600 s." in lines


def test_claim(store: FakeStore) -> None:
    store.orgs["claim"] = "claim_200"
    result = _org("claim", "acme-owner")
    assert result.exit_code == 0 and "You're an admin of @acme-owner now, as an owner on GitHub." in result.output
    assert _sent(store, "/v1/auth/orgs/acme-owner/claim") == [{"github_token": TOKEN}]


def test_claim_when_github_is_down(store: FakeStore) -> None:
    store.orgs["claim"] = "claim_503"
    result = _org("claim", "acme-owner")
    assert result.exit_code == 1 and "The store can't be reached (github_unavailable)" in result.output


def test_join_with_a_note(store: FakeStore) -> None:
    store.orgs["join"] = "join_201"
    result = _org("join", "acme-owner", "--note", "  I build arms for a lab. ")
    assert result.exit_code == 0 and "You asked to join @acme-owner." in result.output
    assert _sent(store, "/v1/orgs/acme-owner/join") == [{"note": "I build arms for a lab."}]


def test_join_a_closed_org(store: FakeStore) -> None:
    store.orgs["join"] = "join_403_closed"
    result = _org("join", "acme-owner")
    assert result.exit_code == 1 and "Admins add members to this organization." in result.output
    assert _sent(store, "/v1/orgs/acme-owner/join") == [{}]


def test_accept(store: FakeStore) -> None:
    store.orgs["mine"] = "accept_200"
    result = _org("accept", "acme-owner")
    assert result.exit_code == 0 and "You're a member of @acme-owner now." in result.output
    assert _sent(store, "/v1/me/orgs/acme-owner") == [org_answers()["accept_200"]["request"]["body"]]


@pytest.mark.parametrize(("org", "action", "words"), [
    ("beta-lab", "decline", "You declined the invitation to @beta-lab."),
    ("gamma-works", "cancel", "You cancelled your request to join @gamma-works."),
    ("acme-owner", "leave", "You left @acme-owner."),
])
def test_leave_declines_cancels_or_leaves(store: FakeStore, org: str, action: str, words: str) -> None:
    store.orgs.update(me=_my_orgs(), mine="gone_200")
    result = _org("leave", org, "--yes")
    assert result.exit_code == 0, result.output
    assert words in result.output
    assert _sent(store, f"/v1/me/orgs/{org}") == [{"action": action}]


def test_leave_asks_first_and_the_last_admin_cant(store: FakeStore, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("monorobot.cli.ui.interactive", lambda: True)
    store.orgs.update(me=_my_orgs(), mine="remove_409_last_admin")
    result = _org("leave", "acme-owner", input="n\n")
    assert result.exit_code == 1 and "Cancelled" in result.output and _sent(store, "/v1/me/orgs/acme-owner") == []
    result = _org("leave", "acme-owner", "--yes")
    assert result.exit_code == 1
    assert ("@acme-owner needs at least one admin. Make someone else an admin first: "
            "monorobot org role acme-owner <login> admin" in " ".join(result.output.split()))


def test_leave_an_org_you_are_not_in(store: FakeStore) -> None:
    store.orgs["me"] = "me_orgs_200"
    result = _org("leave", "Nobody", "--yes")
    assert result.exit_code == 1 and "You're not in @Nobody" in result.output


@pytest.mark.parametrize(("flags", "role"), [((), "member"), (("--admin",), "admin")])
def test_invite(store: FakeStore, flags: tuple[str, ...], role: str) -> None:
    store.orgs["invite"] = "invite_201_admin" if role == "admin" else "invite_201"
    result = _org("invite", "acme-owner", "@tinkerbench", *flags)
    assert result.exit_code == 0, result.output
    what = "an admin" if role == "admin" else "a member"
    assert f"Invited @tinkerbench to @acme-owner as {what}. They join when they accept." in result.output
    assert _sent(store, "/v1/orgs/acme-owner/members") == [{"login": "tinkerbench", "role": role}]


def test_inviting_someone_who_asked_makes_them_a_member(store: FakeStore) -> None:
    store.orgs["invite"] = "invite_201_active"
    result = _org("invite", "acme-owner", "oddgripper")
    assert "@oddgripper is a member of @acme-owner now: they had asked to join." in result.output


def test_requests(store: FakeStore) -> None:
    store.orgs["members"] = "members_200_admin"
    result = _org("requests", "acme-owner")
    out = result.output
    assert result.exit_code == 0
    assert '@oddgripper' in out and 'asked to join: "I build arms for a lab."' in out
    assert "@tinkerbench" in out and "invited as admin by @kettlebot" in out
    assert "@lowtorque" not in out
    store.orgs["members"] = "members_200_member"
    assert "No one is asking to join" in _org("requests", "acme-owner").output


@pytest.mark.parametrize(("flags", "role"), [((), "member"), (("--admin",), "admin")])
def test_approve(store: FakeStore, flags: tuple[str, ...], role: str) -> None:
    store.orgs["member"] = "approve_200"
    result = _org("approve", "acme-owner", "oddgripper", *flags)
    assert result.exit_code == 0
    assert _sent(store, "/v1/orgs/acme-owner/members/oddgripper") == [{"action": "approve", "role": role}]


@pytest.mark.parametrize(("login", "action", "words"), [
    ("oddgripper", "decline", "Declined the request of @oddgripper."),
    ("tinkerbench", "cancel", "Cancelled the invitation to @tinkerbench."),
])
def test_decline_a_request_or_cancel_an_invitation(store: FakeStore, login: str, action: str, words: str) -> None:
    store.orgs.update(members="members_200_admin", member="gone_200")
    result = _org("decline", "acme-owner", login)
    assert result.exit_code == 0 and words in result.output
    assert _sent(store, f"/v1/orgs/acme-owner/members/{login}") == [{"action": action}]


def test_decline_with_nothing_waiting(store: FakeStore) -> None:
    store.orgs["members"] = "members_200_admin"
    result = _org("decline", "acme-owner", "lowtorque")
    assert result.exit_code == 1 and "@lowtorque has no request or invitation waiting in @acme-owner." in result.output


def test_role(store: FakeStore) -> None:
    store.orgs["member"] = "set_role_200"
    result = _org("role", "acme-owner", "lowtorque", "admin", "--yes")
    assert result.exit_code == 0 and "@lowtorque is an admin of @acme-owner now." in result.output
    assert _sent(store, "/v1/orgs/acme-owner/members/lowtorque") == [{"action": "set_role", "role": "admin"}]
    assert _org("role", "acme-owner", "lowtorque", "owner").exit_code == 2


def test_making_an_admin_asks_first(store: FakeStore, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("monorobot.cli.ui.interactive", lambda: True)
    store.orgs["member"] = "set_role_200"
    result = _org("role", "acme-owner", "lowtorque", "admin", input="n\n")
    assert result.exit_code == 1 and "Admins approve members" in result.output
    assert _sent(store, "/v1/orgs/acme-owner/members/lowtorque") == []


def test_demoting_the_last_admin(store: FakeStore) -> None:
    store.orgs["member"] = "remove_409_last_admin"
    result = _org("role", "acme-owner", "kettlebot", "member")
    assert result.exit_code == 1 and "@acme-owner needs at least one admin." in result.output


def test_remove(store: FakeStore) -> None:
    store.orgs["member"] = "gone_200"
    result = _org("remove", "acme-owner", "lowtorque", "--yes")
    assert result.exit_code == 0 and "Removed @lowtorque from @acme-owner." in result.output
    assert "Versions they published stay listed." in result.output
    assert _sent(store, "/v1/orgs/acme-owner/members/lowtorque") == [{"action": "remove"}]


def test_an_admin_only_command_by_a_member(store: FakeStore) -> None:
    store.orgs["member"] = "forbidden_403_admin"
    result = _org("remove", "acme-owner", "kettlebot", "--yes")
    lines = result.output.splitlines()
    assert result.exit_code == 1 and any(line.endswith("You can't do this.") for line in lines)
    assert "org: only admins of @acme-owner do this" in lines


@pytest.mark.parametrize(("case", "key", "args"), [
    ("create_201", "create", ("create", "acme-owner")),
    ("claim_200", "claim", ("claim", "acme-owner")),
    ("invite_201", "invite", ("invite", "acme-owner", "lowtorque")),
    ("join_201", "join", ("join", "acme-owner", "--note", "I build arms for a lab.")),
    ("approve_200", "member", ("approve", "acme-owner", "oddgripper")),
    ("set_role_200", "member", ("role", "acme-owner", "lowtorque", "admin", "--yes")),
    ("remove_409_last_admin", "member", ("remove", "acme-owner", "kettlebot", "--yes")),
    ("accept_200", "mine", ("accept", "acme-owner")),
    ("gone_200", "mine", ("leave", "acme-owner", "--yes")),
])
def test_each_command_sends_the_request_the_server_recorded(
    store: FakeStore, monkeypatch: pytest.MonkeyPatch, case: str, key: str, args: tuple[str, ...],
) -> None:
    """Replays the server's own fixture: the command sends the method, path and body its golden case recorded."""
    recorded = org_answers()[case]
    assert "golden" in recorded, f"{case} is not a copy of the server's fixture"
    token = (recorded["request"]["body"] or {}).get("github_token", TOKEN)
    monkeypatch.setattr("monorobot.cli.org._github_token", lambda: token)
    store.orgs.update({"me": "me_orgs_200", key: case})
    _org(*args)
    sent = [(s.method, s.path, s.body) for s in store.org_calls() if s.method != "GET"]
    want = recorded["request"]
    assert sent == [(want["method"], want["path"], want["body"])]


@requires_sshsig
def test_push_owner_by_a_non_member_says_so_and_releases_nothing(
    store: FakeStore, local_server, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    gh = FakeGitHub(local_server, login="wizard")
    gh.add_org("acme-owner", members=["wizard"])
    (tmp_path / "keys").mkdir()
    key, pub = make_ed25519_key(tmp_path / "keys", "monorobot_ed25519")
    gh.keys["wizard"] = [pub]
    creds = Credentials(TOKEN, "wizard", "token", signing_key=key)
    monkeypatch.setattr("monorobot.cli.store._client", lambda *, need_token: (gh, creds))
    store.orgs["get"] = "get_200_not_member"
    project = init_project("org_app", parent=tmp_path / "src")
    result = runner.invoke(app, ["push", str(project), "--owner", "Acme-Owner", "--public"])
    assert result.exit_code == 1
    assert ("You're not a member of @acme-owner in the store yet, so nothing was released. "
            "Ask to join: monorobot org join acme-owner") in " ".join(result.output.split())
    assert not any(c.startswith(("create_org_repo", "create_release")) for c in gh.calls)

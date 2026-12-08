"""``monorobot org``: organizations in the Robot App Store, from a terminal.

Each command trades the ``monorobot login`` token for one store session, makes its calls, and logs it out.
A store organization is tied to the GitHub organization of the same name; its members publish with
``monorobot push --owner <org>``.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

import typer

from monorobot.cli import ui
from monorobot.store.auth import require_login
from monorobot.store.catalog import HANDLE_RE
from monorobot.store.errors import StoreError, StoreRefused, StoreUnavailable
from monorobot.store.storeapi import OrgAnswer, StoreSession, store_session, store_url

org_app = typer.Typer(
    name="org",
    help="Organizations in the store: create one, ask to join, and manage its members.",
    no_args_is_help=True,
    rich_markup_mode=None,
)

ADMIN, MEMBER = "admin", "member"
_WAITING = ("invited", "requested")
_STORE_OFF = (
    "The store is off (MONOROBOT_STORE_URL), so there are no organizations to ask. "
    "Organizations live in the hosted store."
)


def _github_token() -> str:
    return require_login().token


def _check_handle(value: str, what: str = "organization") -> str:
    value = value.strip().removeprefix("@")
    if not HANDLE_RE.fullmatch(value):
        raise ui.fail(f"{value!r} is not a GitHub {what} name", code=2)
    return value


def _refusal_words(exc: StoreRefused, org: str) -> str:
    """The engine's words for a refusal, else the store's message and detail on a second line."""
    if exc.code == "not_org_owner":
        return f"GitHub doesn't show you as an owner of @{org}. Ask an owner to run: monorobot org create {org}"
    if exc.code == "org_app_blocked":
        return (
            f'@{org} blocks apps it hasn\'t approved. An owner allows "monorobot" at '
            f"https://github.com/organizations/{org}/settings/oauth_application_policy, then try again."
        )
    if exc.code == "last_admin":
        return (
            f"@{org} needs at least one admin. Make someone else an admin first: "
            f"monorobot org role {org} <login> admin"
        )
    lines = [line for line in (exc.message.strip(), exc.detail.strip()) if line]
    if exc.retry_after is not None:
        lines.append(f"Try again in {int(exc.retry_after)} s.")
    return "\n".join(lines) or f"the store refused it (HTTP {exc.status} {exc.code})"


@contextmanager
def _session(org: str = "") -> Iterator[StoreSession]:
    """One store session for the command; a refusal or no answer ends the command with exit 1."""
    if store_url() is None:
        raise ui.fail(_STORE_OFF)
    try:
        token = _github_token()
        with store_session(token) as session:
            yield session
    except StoreRefused as exc:
        raise ui.fail(_refusal_words(exc, org)) from exc
    except StoreUnavailable as exc:
        raise ui.fail(f"The store can't be reached ({exc.why}). Try again in a moment.") from exc
    except StoreError as exc:
        raise ui.fail(str(exc)) from exc


def _text(row: Mapping[str, Any], key: str) -> str:
    value = row.get(key)
    return ui.clean(str(value)) if isinstance(value, str | int) and not isinstance(value, bool) else ""


def _role(row: Mapping[str, Any]) -> str:
    return "Admin" if row.get("role") == ADMIN else "Member"


def _member_line(row: Mapping[str, Any]) -> tuple[str, str]:
    login = f"@{_text(row, 'login')}"
    state = row.get("state")
    if state == "invited":
        by = _text(row, "invited_by")
        return login, f"invited as {_text(row, 'role') or MEMBER}" + (f" by @{by}" if by else "")
    if state == "requested":
        note = _text(row, "note")
        return login, "asked to join" + (f': "{note}"' if note else "")
    return login, _role(row)


def _find(rows: list[dict[str, Any]], key: str, value: str) -> dict[str, Any] | None:
    return next((row for row in rows if str(row.get(key) or "").lower() == value.lower()), None)


def list_cmd() -> None:
    """Your organizations, invitations and requests."""
    with _session() as session:
        rows = session.my_orgs()
    if not rows:
        ui.say("You're not in an organization.")
        ui.commands("Ask to join one, or create one you own on GitHub", [
            "monorobot org join <org>", "monorobot org create <org>",
        ])
        return
    lines: list[tuple[str, str]] = []
    for row in rows:
        handle = f"@{_text(row, 'handle')}"
        if row.get("state") == "pending":
            what = "Waiting for a check"
        elif row.get("state") == "suspended":
            what = "Suspended in the store"
        elif row.get("member_state") == "invited":
            by = _text(row, "invited_by")
            what = (f"@{by} invited you" if by else "Invited") + f": monorobot org accept {_text(row, 'handle')}"
        elif row.get("member_state") == "requested":
            what = "You asked to join"
        else:
            what = _role(row)
        lines.append((handle, what))
    ui.fields(lines, indent=0)


def show_cmd(org: str = typer.Argument(..., help="The organization, as on GitHub")) -> None:
    """The organization's page: name, apps and members."""
    org = _check_handle(org)
    with _session(org) as session:
        found = session.org(org)
    if found is None:
        ui.say(f"@{org} isn't an organization in the store yet.")
        ui.say(f"An owner of it on GitHub creates it with: monorobot org create {org}")
        raise typer.Exit(1)
    handle = _text(found, "handle") or org
    ui.heading(f"@{handle}" + (f"  {_text(found, 'name')}" if _text(found, "name") else ""))
    if _text(found, "about"):
        ui.say(_text(found, "about"))
    state = found.get("state")
    counts = found.get("counts") if isinstance(found.get("counts"), Mapping) else {}
    ui.fields([
        ("website", _text(found, "url")),
        ("github", _text(found, "github_url")),
        ("state", {"pending": "waiting for a check by the Robot App Store team",
                   "suspended": "suspended in the store"}.get(str(state), "")),
        ("joining", "admins add members" if found.get("join_mode") == "closed" else "anyone can ask to join"),
        ("members", f"{counts.get('members', 0)} ({counts.get('admins', 0)} admin(s))"),
    ])
    apps = [a for a in found.get("apps") or [] if isinstance(a, Mapping)]
    ui.blank()
    ui.heading("Apps")
    if apps:
        ui.fields([(_text(a, "id"), f"{_text(a, 'latest_version')}  {_text(a, 'description')}".strip()) for a in apps])
    else:
        ui.say(f"  No apps from @{handle} yet.")
    members = [m for m in found.get("members") or [] if isinstance(m, Mapping)]
    if members:
        ui.blank()
        ui.heading("Members")
        ui.fields([_member_line(m) for m in members])
    viewer = found.get("viewer") if isinstance(found.get("viewer"), Mapping) else {}
    ui.blank()
    if viewer.get("state") == "active":
        ui.say("You're an admin." if viewer.get("role") == ADMIN else "You're a member.")
    elif viewer.get("state") == "invited":
        ui.say(f"You're invited. Accept with: monorobot org accept {handle}")
    elif viewer.get("state") == "requested":
        ui.say("You asked to join. An admin decides.")
    elif viewer.get("can_join"):
        ui.say(f"Ask to join with: monorobot org join {handle}")
    elif found.get("join_mode") == "closed":
        ui.say(f"Admins add members to @{handle}.")


def _github_act(action: str, org: str) -> OrgAnswer:
    with _session(org) as session:
        return session.org_github(action, org, _github_token())


def create_cmd(org: str = typer.Argument(..., help="A GitHub organization you own")) -> None:
    """Create the store organization tied to a GitHub organization you own.

    GitHub must show you as an owner of it. Members then publish its apps with
    `monorobot push --owner <org>`.
    """
    org = _check_handle(org)
    answer = _github_act("create", org)
    handle = _text(answer.body, "handle") or org
    if answer.status == 202 or answer.body.get("state") == "pending":
        ui.say(f"@{handle} waits for a check by the Robot App Store team. You'll get a notification when it's ready.")
        return
    ui.success(f"Created @{handle}. You're its admin. Members publish with: monorobot push --owner {handle}")


def claim_cmd(org: str = typer.Argument(..., help="A GitHub organization you own")) -> None:
    """Take the admin role in an organization, as an owner of it on GitHub."""
    org = _check_handle(org)
    answer = _github_act("claim", org)
    handle = _text(answer.body, "handle") or org
    ui.success(f"You're an admin of @{handle} now, as an owner on GitHub.")


def join_cmd(
    org: str = typer.Argument(..., help="The organization"),
    note: str = typer.Option("", "--note", help="A few words for its admins (at most 300 characters)"),
) -> None:
    """Ask to join an organization. One of its admins decides."""
    org = _check_handle(org)
    body = {"note": note.strip()} if note.strip() else {}
    with _session(org) as session:
        answer = session.org_act("join", org, body)
    if answer.body.get("state") == "active":
        ui.success(f"You're a member of @{org} now.")
        return
    ui.success(f"You asked to join @{org}. An admin of it decides, and you'll get a notification.")


def accept_cmd(org: str = typer.Argument(..., help="The organization that invited you")) -> None:
    """Accept an invitation to an organization."""
    org = _check_handle(org)
    with _session(org) as session:
        answer = session.org_act("mine", org, {"action": "accept"})
    what = "an admin" if answer.body.get("role") == ADMIN else "a member"
    ui.success(f"You're {what} of @{org} now.")


def leave_cmd(
    org: str = typer.Argument(..., help="The organization"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Don't ask for confirmation"),
) -> None:
    """Leave an organization. Also declines an invitation or cancels a request."""
    org = _check_handle(org)
    with _session(org) as session:
        row = _find(session.my_orgs(), "handle", org)
        if row is None:
            raise ui.fail(f"You're not in @{org}, and have no invitation or request there.")
        state = row.get("member_state")
        if state == "invited":
            action, done = "decline", f"You declined the invitation to @{org}."
        elif state == "requested":
            action, done = "cancel", f"You cancelled your request to join @{org}."
        else:
            question = f"Leave @{org}? You can't publish for it in the store anymore. Your versions stay listed."
            if not ui.confirm(question, default=False, assume_yes=yes):
                raise ui.cancelled()
            action, done = "leave", f"You left @{org}."
        session.org_act("mine", org, {"action": action})
    ui.success(done)


def _role_of(admin: bool) -> str:
    return ADMIN if admin else MEMBER


def invite_cmd(
    org: str = typer.Argument(..., help="The organization"),
    login: str = typer.Argument(..., help="Their store name (their GitHub login)"),
    admin: bool = typer.Option(False, "--admin", help="Invite them as an admin"),
) -> None:
    """Invite someone to an organization you're an admin of. They join when they accept."""
    org, login = _check_handle(org), _check_handle(login, "account")
    role = _role_of(admin)
    with _session(org) as session:
        answer = session.org_act("invite", org, {"login": login, "role": role})
    what = "an admin" if role == ADMIN else "a member"
    if answer.body.get("state") == "active":
        ui.success(f"@{login} is {what} of @{org} now: they had asked to join.")
        return
    ui.success(f"Invited @{login} to @{org} as {what}. They join when they accept.")


def requests_cmd(org: str = typer.Argument(..., help="The organization")) -> None:
    """Invitations and requests waiting in an organization you're an admin of."""
    org = _check_handle(org)
    with _session(org) as session:
        rows = [m for m in session.org_members(org) if m.get("state") in _WAITING]
    if not rows:
        ui.say("No one is asking to join, and no invitation is waiting.")
        return
    ui.fields([_member_line(m) for m in rows], indent=0)
    ui.commands("Decide with", [
        f"monorobot org approve {org} <login> [--admin]", f"monorobot org decline {org} <login>",
    ])


def approve_cmd(
    org: str = typer.Argument(..., help="The organization"),
    login: str = typer.Argument(..., help="Who asked to join"),
    admin: bool = typer.Option(False, "--admin", help="Approve them as an admin"),
) -> None:
    """Approve a request to join, as a member or an admin."""
    org, login = _check_handle(org), _check_handle(login, "account")
    role = _role_of(admin)
    with _session(org) as session:
        session.org_act("member", org, {"action": "approve", "role": role}, login=login)
    ui.success(f"@{login} is {'an admin' if role == ADMIN else 'a member'} of @{org} now.")


def decline_cmd(
    org: str = typer.Argument(..., help="The organization"),
    login: str = typer.Argument(..., help="Who asked to join, or whom you invited"),
) -> None:
    """Decline a request to join, or cancel your invitation to someone."""
    org, login = _check_handle(org), _check_handle(login, "account")
    with _session(org) as session:
        row = _find(session.org_members(org), "login", login)
        if row is None or row.get("state") not in _WAITING:
            raise ui.fail(f"@{login} has no request or invitation waiting in @{org}.")
        invited = row.get("state") == "invited"
        session.org_act("member", org, {"action": "cancel" if invited else "decline"}, login=login)
    ui.success(f"Cancelled the invitation to @{login}." if invited else f"Declined the request of @{login}.")


def role_cmd(
    org: str = typer.Argument(..., help="The organization"),
    login: str = typer.Argument(..., help="A member"),
    role: str = typer.Argument(..., help="admin or member"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Don't ask for confirmation"),
) -> None:
    """Make a member an admin, or an admin a member."""
    org, login = _check_handle(org), _check_handle(login, "account")
    role = role.strip().lower()
    if role not in (ADMIN, MEMBER):
        raise ui.fail("the role is admin or member", code=2)
    if role == ADMIN:
        question = (
            f"Make @{login} an admin of @{org}? Admins approve members, set roles, and can take any version "
            "out of the store."
        )
        if not ui.confirm(question, default=False, assume_yes=yes):
            raise ui.cancelled()
    with _session(org) as session:
        session.org_act("member", org, {"action": "set_role", "role": role}, login=login)
    ui.success(f"@{login} is {'an admin' if role == ADMIN else 'a member'} of @{org} now.")


def remove_cmd(
    org: str = typer.Argument(..., help="The organization"),
    login: str = typer.Argument(..., help="A member"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Don't ask for confirmation"),
) -> None:
    """Remove a member from an organization you're an admin of."""
    org, login = _check_handle(org), _check_handle(login, "account")
    ui.say(
        f"They can't publish for @{org} in the store anymore. Versions they published stay listed. "
        f"If they can still write to @{org}'s repositories on GitHub, remove them there too."
    )
    if not ui.confirm(f"Remove @{login} from @{org}?", default=False, assume_yes=yes):
        raise ui.cancelled()
    with _session(org) as session:
        session.org_act("member", org, {"action": "remove"}, login=login)
    ui.success(f"Removed @{login} from @{org}.")


org_app.command("list")(list_cmd)
org_app.command("show")(show_cmd)
org_app.command("create")(create_cmd)
org_app.command("claim")(claim_cmd)
org_app.command("join")(join_cmd)
org_app.command("accept")(accept_cmd)
org_app.command("leave")(leave_cmd)
org_app.command("invite")(invite_cmd)
org_app.command("requests")(requests_cmd)
org_app.command("approve")(approve_cmd)
org_app.command("decline")(decline_cmd)
org_app.command("role")(role_cmd)
org_app.command("remove")(remove_cmd)


def register(app: typer.Typer) -> None:
    app.add_typer(org_app, name="org")


__all__ = ["org_app", "register"]

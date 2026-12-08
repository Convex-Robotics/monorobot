"""The hosted store's API: list, make public and remove an app with one call, read the store's catalog, and the
organization calls.

The engine trades its GitHub token for a short store session, makes its calls, and logs the session out.
The token goes only to ``/v1/auth/github`` and, for an organization's owner proof, ``/v1/auth/orgs`` on the store's
origin, and no call here follows a redirect.
"""

from __future__ import annotations

import logging
import os
import platform
import threading
import urllib.parse
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Literal

from monorobot import __version__ as MONOROBOT_VERSION
from monorobot import switches
from monorobot.store.errors import NetworkError, StoreError, StoreOff, StoreRefused, StoreUnavailable
from monorobot.store.http import request_json

log = logging.getLogger("monorobot.store")

STORE_URL_ENV = "MONOROBOT_STORE_URL"
DEFAULT_STORE_URL = "https://store-api.convexrobotics.ai"
CATALOG_PATH = "/v1/catalog"
CALL_TIMEOUT_S = 30.0
# A listing waits while the store downloads the package and checks its signature (up to 75 s).
LIST_TIMEOUT_S = 150.0
_OFF = frozenset({"", "0", "off", "false", "no", "none"})
_CLIENT_FIELD_MAX = 32
# Exchange refusals that mean "this store won't take the token here", not "you may not": nothing is done now.
_UNAVAILABLE_CODES = frozenset({"wrong_app", "bad_origin"})
# The listing call's refusals: the store answered, and its answer stands.
_REFUSALS = frozenset({400, 403, 409, 413, 415, 422, 429})
# An organization call's refusals: its answers add 401 (signed out) to the listing call's.
_ORG_REFUSALS = _REFUSALS | {401}
# The organization writes: kind -> (method, path after the base, with {handle} and {login}).
ORG_ACTS: dict[str, tuple[str, str]] = {
    "settings": ("PATCH", "/v1/orgs/{handle}"),
    "invite": ("POST", "/v1/orgs/{handle}/members"),
    "member": ("POST", "/v1/orgs/{handle}/members/{login}"),
    "join": ("POST", "/v1/orgs/{handle}/join"),
    "mine": ("POST", "/v1/me/orgs/{handle}"),
}
ORG_GITHUB_ACTIONS = ("create", "claim")

LISTED, HELD = "listed", "held"

_warned: set[str] = set()
_warned_lock = threading.Lock()


def _warn_once(key: str, message: str, *args: Any) -> None:
    with _warned_lock:
        if key in _warned:
            return
        _warned.add(key)
    log.warning(message, *args)


def _https_url(value: str) -> bool:
    try:
        parts = urllib.parse.urlsplit(value)
        _port = parts.port
    except ValueError:
        return False
    return (
        parts.scheme == "https"
        and bool(parts.hostname)
        and parts.username is None
        and parts.password is None
        and not parts.query
        and not parts.fragment
        and value.isascii()
        and not any(ch.isspace() for ch in value)
    )


def store_url() -> str | None:
    """The hosted store's base URL without a trailing ``/``, or None when it is off.

    ``MONOROBOT_STORE_URL`` is an ``https`` URL, or ``off``. With ``MONOROBOT_TEST_SEAMS=1`` the default is none
    and only a loopback ``http`` URL counts, so a test harness never reaches a real store.
    """
    raw = os.environ.get(STORE_URL_ENV)
    seams = switches.test_seams()
    if raw is None:
        return None if seams else DEFAULT_STORE_URL
    value = raw.strip()
    if value.lower() in _OFF:
        return None
    value = value.rstrip("/")
    if seams:
        if switches.is_loopback_http(value):
            return value
        _warn_once(f"seams:{value}", "ignoring %s: with %s=1 only a loopback test store counts",
                   STORE_URL_ENV, switches.TEST_SEAMS_ENV)
        return None
    if _https_url(value):
        return value
    _warn_once(f"url:{value}", "ignoring %s: it must be an https URL (or off)", STORE_URL_ENV)
    return None


def store_on() -> bool:
    return store_url() is not None


def store_catalog_url(base: str | None = None) -> str | None:
    base = base if base is not None else store_url()
    return f"{base}{CATALOG_PATH}" if base else None


def store_off_words() -> str:
    """Why there is no store, in the words the CLI and serve say."""
    if os.environ.get(STORE_URL_ENV) is None:
        return (
            f"The store is off ({switches.TEST_SEAMS_ENV}=1 and no loopback {STORE_URL_ENV}). "
            f"Point {STORE_URL_ENV} at a test store to use it."
        )
    return f"The store is off ({STORE_URL_ENV}={os.environ[STORE_URL_ENV]}). Unset it to use the Robot App Store."


def require_store() -> str:
    """The store's base URL, or ``StoreOff`` when there is none."""
    base = store_url()
    if base is None:
        raise StoreOff(store_off_words())
    return base


@dataclass(frozen=True)
class Listed:
    """``POST /v1/listings`` answered ``201``, ``200`` or ``202``."""

    app: str
    version: str
    state: Literal["listed", "held"]
    already: bool = False
    reason: str = ""

    @property
    def listed_now(self) -> bool:
        return self.state == LISTED

    @property
    def held(self) -> bool:
        return self.state == HELD


@dataclass(frozen=True)
class Removed:
    """``DELETE /v1/listings/...`` answered ``200``: the versions taken out, and those still listed."""

    app: str
    removed: list[str] = field(default_factory=list)
    listed: list[str] = field(default_factory=list)


class NotListed(StoreError):
    """``DELETE`` answered ``404``: the store lists (or holds) nothing of it now."""


@dataclass(frozen=True)
class OrgAnswer:
    """An organization call the store took: its status and its JSON object (``Org``, ``Member``, ``MyOrg``...)."""

    status: int
    body: dict[str, Any]

    @property
    def gone(self) -> bool:
        return self.body.get("gone") is True


def _quote(part: str) -> str:
    return urllib.parse.quote(part, safe="")


def _error_parts(body: Any) -> tuple[str, str, str]:
    error = body.get("error") if isinstance(body, Mapping) else None
    if not isinstance(error, Mapping):
        return "", "", ""

    def text(key: str) -> str:
        value = error.get(key)
        return value if isinstance(value, str) else ""

    return text("code"), text("message"), text("detail")


def _retry_after(headers: Mapping[str, str] | None) -> float | None:
    value = (headers or {}).get("Retry-After") or (headers or {}).get("retry-after")
    try:
        seconds = float(str(value).strip()) if value is not None else None
    except ValueError:
        return None
    return seconds if seconds is not None and seconds >= 0 else None


def _unavailable(what: str, status: int, code: str) -> StoreUnavailable:
    why = code or f"HTTP {status}"
    return StoreUnavailable(f"the store couldn't {what} (HTTP {status}{', ' + code if code else ''})", why=why)


def _refused(status: int, body: Any, headers: Mapping[str, str] | None) -> StoreRefused:
    code, message, detail = _error_parts(body)
    return StoreRefused(status, code or "refused", message, detail, retry_after=_retry_after(headers))


def _client_part(value: str) -> str:
    return value.strip()[:_CLIENT_FIELD_MAX] or "unknown"


def client_info() -> dict[str, str]:
    return {
        "app": "monorobot",
        "engine": _client_part(MONOROBOT_VERSION),
        "os": _client_part(platform.system().lower()),
        "arch": _client_part(platform.machine().lower()),
    }


def _call(
    method: str, url: str, *, payload: Any = None, session: str | None = None, timeout: float, what: str,
) -> tuple[int, Any, Mapping[str, str]]:
    """One call to the store, never following a redirect. No answer, or a redirect: ``StoreUnavailable``."""
    headers = {"Accept": "application/json"}
    if session is not None:
        headers["Authorization"] = f"Bearer {session}"
    try:
        status, body, answer_headers = request_json(
            method, url, payload=payload, headers=headers, timeout=timeout, follow_redirects=False,
        )
    except NetworkError as exc:
        raise StoreUnavailable(f"the store couldn't {what}: no answer ({exc})", why="no answer") from exc
    except StoreError as exc:
        raise StoreUnavailable(f"the store couldn't {what}: {exc}", why="unreadable answer") from exc
    if 300 <= status < 400:
        raise StoreUnavailable(f"the store couldn't {what}: it answered with a redirect (HTTP {status})",
                               why=f"HTTP {status}")
    return status, body, answer_headers


class StoreSession:
    def __init__(self, base: str, session: str) -> None:
        self.base = base
        self._session = session

    def list_version(self, body: Mapping[str, Any]) -> Listed:
        status, answer, headers = _call(
            "POST", f"{self.base}/v1/listings", payload=dict(body), session=self._session,
            timeout=LIST_TIMEOUT_S, what="list it",
        )
        if status in (200, 201, 202) and isinstance(answer, Mapping):
            state: Any = answer.get("state")
            if state not in (LISTED, HELD):
                state = HELD if status == 202 else LISTED
            reason = answer.get("reason")
            return Listed(
                app=str(answer.get("app") or body.get("app") or ""),
                version=str(answer.get("version") or body.get("version") or ""),
                state=state,
                already=answer.get("already") is True,
                reason=reason if isinstance(reason, str) else "",
            )
        code, _message, _detail = _error_parts(answer)
        if status in _REFUSALS and code:
            raise _refused(status, answer, headers)
        # A 404 (an older server: no listing routes), a 5xx, or an answer that isn't the store's.
        raise _unavailable("list it", status, code)

    def remove(self, handle: str, app: str, version: str | None = None) -> Removed:
        path = "/".join(urllib.parse.quote(part, safe="") for part in (handle, app, *((version,) if version else ())))
        status, answer, headers = _call(
            "DELETE", f"{self.base}/v1/listings/{path}", session=self._session, timeout=CALL_TIMEOUT_S,
            what="take it out",
        )
        if status == 200 and isinstance(answer, Mapping):
            def versions(key: str) -> list[str]:
                value = answer.get(key)
                return [str(v) for v in value] if isinstance(value, list) else []

            return Removed(
                app=str(answer.get("app") or f"{handle}/{app}"), removed=versions("removed"), listed=versions("listed"),
            )
        code, message, detail = _error_parts(answer)
        if status == 404 and code == "not_found":
            raise NotListed(detail or message or f"the store doesn't list {handle}/{app}")
        if status in _REFUSALS and code:
            raise _refused(status, answer, headers)
        raise _unavailable("take it out", status, code)

    def _org_call(
        self, method: str, path: str, *, payload: Any = None, what: str, ok: tuple[int, ...] = (200,),
    ) -> OrgAnswer:
        status, answer, headers = _call(
            method, f"{self.base}{path}", payload=payload, session=self._session, timeout=CALL_TIMEOUT_S, what=what,
        )
        if status in ok and isinstance(answer, Mapping):
            return OrgAnswer(status, dict(answer))
        code, _message, _detail = _error_parts(answer)
        if code and (status in _ORG_REFUSALS or status == 404):
            raise _refused(status, answer, headers)
        raise _unavailable(what, status, code)

    def org(self, handle: str) -> dict[str, Any] | None:
        """``GET /v1/orgs/{handle}``: the ``Org``, or None when the store has no such organization (or an older
        store has no organization routes: both answer ``404 not_found``)."""
        try:
            return self._org_call("GET", f"/v1/orgs/{_quote(handle)}", what=f"read @{handle}").body
        except StoreRefused as exc:
            if exc.status == 404 and exc.code == "not_found":
                return None
            raise

    def my_orgs(self) -> list[dict[str, Any]]:
        """``GET /v1/me/orgs``: every organization row of the signed-in account, in any state."""
        body = self._org_call("GET", "/v1/me/orgs", what="read your organizations").body
        rows = body.get("orgs")
        return [dict(row) for row in rows if isinstance(row, Mapping)] if isinstance(rows, list) else []

    def org_members(self, handle: str) -> list[dict[str, Any]]:
        """``GET /v1/orgs/{handle}/members``: active members; an admin also gets invitations and requests."""
        body = self._org_call("GET", f"/v1/orgs/{_quote(handle)}/members", what=f"read the members of @{handle}").body
        rows = body.get("members")
        return [dict(row) for row in rows if isinstance(row, Mapping)] if isinstance(rows, list) else []

    def org_act(
        self, kind: str, handle: str, body: Mapping[str, Any] | None = None, *, login: str | None = None,
    ) -> OrgAnswer:
        """One organization write, ``kind`` one of ``ORG_ACTS``: ``settings``, ``invite``, ``member``
        (needs ``login``), ``join`` or ``mine``."""
        method, template = ORG_ACTS[kind]
        if "{login}" in template and not login:
            raise ValueError(f"org_act({kind!r}) needs a login")
        path = template.format(handle=_quote(handle), login=_quote(login or ""))
        return self._org_call(method, path, payload=dict(body or {}), what=f"change @{handle}", ok=(200, 201))

    def org_github(self, action: str, handle: str, github_token: str) -> OrgAnswer:
        """``create`` or ``claim``: the store asks GitHub whether the token's account owns ``handle``.

        The token goes in the body to ``/v1/auth/orgs`` only, and is never kept here.
        """
        if action == "create":
            path, payload = "/v1/auth/orgs", {"handle": handle, "github_token": github_token}
        elif action == "claim":
            path, payload = f"/v1/auth/orgs/{_quote(handle)}/claim", {"github_token": github_token}
        else:
            raise ValueError(f"org_github action must be one of {ORG_GITHUB_ACTIONS}, not {action!r}")
        return self._org_call("POST", path, payload=payload, what=f"{action} @{handle}", ok=(200, 201, 202))


def _exchange(base: str, github_token: str) -> str:
    status, answer, headers = _call(
        "POST", f"{base}/v1/auth/github", payload={"github_token": github_token, "client": client_info()},
        timeout=CALL_TIMEOUT_S, what="sign in",
    )
    session = answer.get("session") if isinstance(answer, Mapping) else None
    if status in (200, 201) and isinstance(session, str) and session:
        return session
    code, _message, _detail = _error_parts(answer)
    if status == 403 and code in _UNAVAILABLE_CODES:
        # A token from the GitHub CLI or a pasted one (wrong_app), or a store that only signs in its own window.
        raise StoreUnavailable(f"the store won't take this GitHub sign-in ({code})", why=code)
    if status in (400, 403, 429) and code:
        raise _refused(status, answer, headers)
    # 401 github_rejected, a 404 (no such route), a 5xx, or no session in a 200.
    raise _unavailable("sign in", status, code)


def _logout(base: str, session: str) -> None:
    """Best effort: a session the store keeps runs out on its own."""
    try:
        _call("POST", f"{base}/v1/auth/logout", payload={}, session=session, timeout=CALL_TIMEOUT_S, what="sign out")
    except StoreError as exc:
        log.info("the store session was not logged out: %s", exc)


@contextmanager
def store_session(github_token: str | None, *, base: str | None = None) -> Iterator[StoreSession]:
    """A store session for ``github_token``, logged out when the block ends, however it ends."""
    base = (base if base is not None else store_url()) or None
    if base is None:
        raise StoreOff(store_off_words())
    if not github_token:
        raise StoreUnavailable("no GitHub sign-in to trade for a store session", why="not signed in")
    session = _exchange(base, github_token)
    try:
        yield StoreSession(base, session)
    finally:
        _logout(base, session)


def list_version(github_token: str | None, body: Mapping[str, Any], *, base: str | None = None) -> Listed:
    with store_session(github_token, base=base) as session:
        return session.list_version(body)


def remove_listing(
    github_token: str | None, handle: str, app: str, version: str | None = None, *, base: str | None = None,
) -> Removed:
    with store_session(github_token, base=base) as session:
        return session.remove(handle, app, version)


def listing_body(
    key: str, version: str, entry: Mapping[str, Any], *, description: str, robots: list[str], repo: str,
) -> dict[str, Any]:
    return {
        "app": key,
        "version": version,
        "description": description,
        "robots": list(robots),
        "repo": repo,
        "entry": dict(entry),
    }


LISTED_NOTE = "listed in the store"
HELD_NOTE = "waiting for a quick review before the store shows it"
REMOVED_NOTE = "taken out of the store"
STILL_LISTED_NOTE = "still listed in the store"


def still_listed_note(exc: StoreRefused) -> str:
    return f"{STILL_LISTED_NOTE}; the store didn't take this refresh now: {exc.reason}"


def unavailable_note(exc: StoreUnavailable, again: str) -> str:
    """A listing call the store couldn't take: what happened, and the command that finishes it later."""
    return f"the store couldn't take the listing ({exc.why}). Run `{again}` again in a few minutes to list it"


__all__ = [
    "CALL_TIMEOUT_S",
    "CATALOG_PATH",
    "DEFAULT_STORE_URL",
    "HELD",
    "HELD_NOTE",
    "LISTED",
    "LISTED_NOTE",
    "LIST_TIMEOUT_S",
    "ORG_ACTS",
    "ORG_GITHUB_ACTIONS",
    "REMOVED_NOTE",
    "STILL_LISTED_NOTE",
    "STORE_URL_ENV",
    "Listed",
    "NotListed",
    "OrgAnswer",
    "Removed",
    "StoreSession",
    "client_info",
    "require_store",
    "still_listed_note",
    "store_off_words",
    "unavailable_note",
    "list_version",
    "listing_body",
    "remove_listing",
    "store_catalog_url",
    "store_on",
    "store_session",
    "store_url",
]

"""Signing in and out with GitHub: the steps ``monorobot login``, ``logout`` and serve's account routes share.

``logout`` deletes a signing key only when it is provably the one monorobot made: recorded as managed, inside
this home's key folder, and its ``.pub`` still holds the recorded public key.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from monorobot.paths import tilde
from monorobot.store import keys as store_keys
from monorobot.store.auth import (
    SIGNING_KEY_ENV,
    Credentials,
    CredentialSource,
    clear_credentials,
    save_credentials,
    saved_credentials,
)
from monorobot.store.errors import AuthError, StoreError
from monorobot.store.github import GitHubClient
from monorobot.store.keys import DEDICATED_KEY_NAME, KeySetup, ensure_signing_key, read_local_key

log = logging.getLogger("monorobot.store")

GitHubFactory = Callable[[str], GitHubClient]
KeySetupFn = Callable[[GitHubClient, str], "KeySetup | None"]


def lookup_login(token: str, *, github: GitHubFactory = GitHubClient) -> str:
    user = github(token).get_user()
    login = str(user.get("login") or "").strip() if isinstance(user, dict) else ""
    if not login:
        raise StoreError("GitHub accepted the token but returned no login")
    return login


def setup_signing_key(gh: GitHubClient, login: str) -> KeySetup:
    preferred_raw = os.environ.get(SIGNING_KEY_ENV, "").strip()
    preferred = Path(preferred_raw).expanduser() if preferred_raw else None
    return ensure_signing_key(gh, login, preferred=preferred)


def public_half(line: str) -> str:
    """``<type> <base64>`` of a public key line, without its comment; ``""`` when it isn't one."""
    parts = line.split()
    return f"{parts[0]} {parts[1]}" if len(parts) >= 2 else ""


def key_fields(setup: KeySetup | None) -> dict[str, Any]:
    if setup is None or setup.key is None:
        return {}
    key = setup.key
    return {
        "signing_key": key.private_path,
        "signing_key_registered": setup.registered,
        "signing_key_managed": key.private_path.name == DEDICATED_KEY_NAME,
        "signing_key_public": public_half(key.public_line),
        "signing_key_needs_upload": setup.status == "needs-upload",
    }


def _saved_key_fields(login: str, home: Path | None) -> dict[str, Any]:
    try:
        saved = saved_credentials(home, resolve_gh=False)
    except AuthError:
        return {}
    if saved is None or saved.signing_key is None or saved.login.lower() != login.lower():
        return {}
    return {
        "signing_key": saved.signing_key,
        "signing_key_registered": saved.signing_key_registered,
        "signing_key_managed": saved.signing_key_managed,
        "signing_key_public": saved.signing_key_public,
        "signing_key_needs_upload": saved.signing_key_needs_upload,
    }


def _kept_key_fields(gh: GitHubClient, login: str) -> dict[str, Any]:
    """The key fields for the dedicated key of this home's key folder, when it is on ``login``'s account already."""
    key = read_local_key(store_keys.ssh_dir() / DEDICATED_KEY_NAME)
    if key is None:
        return {}
    try:
        registered = store_keys.key_is_registered(gh, login, key)
    except StoreError as exc:
        log.info("could not check %s on github.com/%s: %s", tilde(key.private_path), login, exc)
        return {}
    if not registered:
        return {}
    return key_fields(KeySetup(key, "matched", f"{tilde(key.private_path)} is already on github.com/{login}"))


def login_with_token(
    token: str,
    *,
    setup_key: bool,
    source: CredentialSource = "token",
    login: str | None = None,
    github: GitHubFactory = GitHubClient,
    key_setup: KeySetupFn | None = None,
    keep_saved_key: bool = True,
    home: Path | None = None,
) -> Credentials:
    token = token.strip()
    if not token:
        raise AuthError("no GitHub token to sign in with")
    gh = github(token)
    if login is None:
        login = lookup_login(token, github=lambda _token: gh)
    if setup_key:
        fields = key_fields((key_setup or setup_signing_key)(gh, login))
    elif keep_saved_key:
        fields = _saved_key_fields(login, home) or _kept_key_fields(gh, login)
    else:
        fields = {}
    creds = Credentials(token, login, source, **fields)
    save_credentials(creds, home)
    return creds


@dataclass(frozen=True)
class LogoutResult:
    signed_out: bool
    key: Path | None = None
    managed: bool = False
    key_removed: bool = False
    kept_because: str = ""
    problems: list[str] = field(default_factory=list)


def _why_kept(creds: Credentials) -> str:
    """Why the recorded key may not be deleted, or ``""`` when it is provably the one monorobot made."""
    key = creds.signing_key
    assert key is not None
    shown = tilde(key)
    if not creds.signing_key_managed:
        return f"{shown} is your own key, not one monorobot made"
    folder = store_keys.ssh_dir()
    try:
        inside = key.parent.resolve() == folder.resolve()
    except (OSError, RuntimeError):
        inside = False
    if not inside:
        return f"{shown} is not in this home's key folder {tilde(folder)}"
    if not creds.signing_key_public:
        return f"the sign-in did not record the public half of {shown}, so it can't be shown to be monorobot's"
    local = read_local_key(key)
    if local is None:
        return f"{shown} or its .pub file is missing or can't be read"
    if public_half(local.public_line) != public_half(creds.signing_key_public):
        return f"{shown}.pub no longer holds the key monorobot made"
    return ""


def logout(
    *, keep_key: bool = False, home: Path | None = None, log_line: Callable[[str], None] | None = None,
) -> LogoutResult:
    """Forget the saved sign-in; delete the signing key monorobot made unless ``keep_key``.

    The key's public half stays on GitHub, so releases it signed keep verifying.
    """
    say = log_line or log.info
    try:
        saved = saved_credentials(home, resolve_gh=False)
    except AuthError:
        # A damaged file is removed below, and no key is deleted on its word.
        saved = None
    signed_out = clear_credentials(home)
    if saved is None or saved.signing_key is None:
        return LogoutResult(signed_out)
    key, managed = saved.signing_key, saved.signing_key_managed
    if keep_key:
        return LogoutResult(signed_out, key, managed, kept_because="you asked to keep it")
    if not os.path.lexists(key) and not os.path.lexists(key.with_name(key.name + ".pub")):
        return LogoutResult(signed_out, key, managed)
    reason = _why_kept(saved)
    if reason:
        say(f"kept the signing key: {reason}")
        return LogoutResult(signed_out, key, managed, kept_because=reason)
    problems: list[str] = []
    for path in (key, key.with_name(key.name + ".pub")):
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        except OSError as exc:
            problems.append(f"could not delete {tilde(path)}: {exc}")
            say(problems[-1])
    removed = not key.exists()
    if removed:
        say(f"deleted the signing key {tilde(key)}")
    return LogoutResult(signed_out, key, managed, key_removed=removed, problems=problems)


__all__ = [
    "LogoutResult",
    "key_fields",
    "login_with_token",
    "logout",
    "lookup_login",
    "public_half",
    "setup_signing_key",
]

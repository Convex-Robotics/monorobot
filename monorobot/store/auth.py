"""Store login state: the GitHub token to use and the SSH key that signs releases.

Nothing is picked up implicitly (no ``GITHUB_TOKEN``, no silent gh reuse): publishing acts under a name
chosen on purpose.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from monorobot.paths import monorobot_home
from monorobot.store import endpoints
from monorobot.store.errors import AuthError, NetworkError
from monorobot.store.http import request_json

TOKEN_ENV = "MONOROBOT_GITHUB_TOKEN"
SIGNING_KEY_ENV = "MONOROBOT_SIGNING_KEY"

# The public client ID of the monorobot OAuth App. The device flow needs no client secret.
# An empty MONOROBOT_GITHUB_CLIENT_ID turns browser login off.
DEFAULT_OAUTH_CLIENT_ID = "Ov23liyQPn5IyskmI9QE"
GITHUB_OAUTH_CLIENT_ID = os.environ.get("MONOROBOT_GITHUB_CLIENT_ID", DEFAULT_OAUTH_CLIENT_ID)
DEVICE_FLOW_SCOPES = "repo admin:ssh_signing_key"
DEVICE_LOGIN_URL = f"{endpoints.DEFAULT_WEB_BASE}/login/device"
_POLL_RETRIES = 5

NOT_LOGGED_IN = "not logged in, run `monorobot login` first"


def credentials_path(home: Path | None = None) -> Path:
    return (home or monorobot_home()) / "credentials.json"


class SavedLoginError(AuthError):
    """The saved login can't be used. ``reason`` is the message without what to do about it."""

    def __init__(self, reason: str, fix: str = "") -> None:
        super().__init__(f"{reason} — {fix}" if fix else reason)
        self.reason = reason


class DeviceFlowExpired(AuthError):
    """The one-time code of a browser login expired before it was approved."""


class DeviceFlowDenied(AuthError):
    """The browser login was declined on GitHub."""


CredentialSource = Literal["", "env", "token", "gh"]


@dataclass(frozen=True)
class Credentials:
    token: str
    login: str = ""
    source: CredentialSource = ""
    signing_key: Path | None = None
    signing_key_registered: bool = False
    signing_key_managed: bool = False
    signing_key_public: str = ""
    signing_key_needs_upload: bool = False


def gh_cli_token() -> str | None:
    gh = shutil.which("gh")
    if gh is None:
        return None
    try:
        proc = subprocess.run([gh, "auth", "token"], capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    token = proc.stdout.strip()
    return token if proc.returncode == 0 and token else None


def _read_saved(path: Path) -> dict | None:
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise SavedLoginError(f"cannot read {path}: {exc}") from exc
    if os.name != "nt":
        try:
            if stat.S_IMODE(os.stat(path).st_mode) & 0o077:
                os.chmod(path, 0o600)
        except OSError:
            pass
    try:
        data = json.loads(raw)
    except ValueError as exc:
        raise SavedLoginError(f"{path} is not valid JSON", "delete it and run `monorobot login`") from exc
    if not isinstance(data, dict):
        raise SavedLoginError(f"{path} has an unexpected shape", "delete it and run `monorobot login`")
    return data


def saved_credentials(home: Path | None = None, *, resolve_gh: bool = True) -> Credentials | None:
    """What ``monorobot login`` stored, with the gh token resolved live. None if never logged in."""
    data = _read_saved(credentials_path(home))
    if data is None:
        return None
    login = str(data.get("login") or "")
    source = str(data.get("source") or "token")
    key_raw = data.get("signing_key")
    public = data.get("signing_key_public")
    key_fields = {
        "signing_key": Path(str(key_raw)).expanduser() if isinstance(key_raw, str) and key_raw else None,
        "signing_key_registered": bool(data.get("signing_key_registered", False)),
        "signing_key_managed": data.get("signing_key_managed") is True,
        "signing_key_public": public.strip() if isinstance(public, str) else "",
        "signing_key_needs_upload": data.get("signing_key_needs_upload") is True,
    }
    if source == "gh":
        token = gh_cli_token() if resolve_gh else ""
        if token is None:
            raise SavedLoginError(
                f"you logged in through the GitHub CLI as {login or 'someone'}, but `gh` is no longer logged in",
                "run `gh auth login` or `monorobot login` again",
            )
        return Credentials(token, login, "gh", **key_fields)
    token = data.get("github_token")
    if not isinstance(token, str) or not token.strip():
        return None
    return Credentials(token.strip(), login, "token", **key_fields)


def resolve_credentials(home: Path | None = None) -> Credentials | None:
    env_token = os.environ.get(TOKEN_ENV, "").strip()
    if env_token:
        key_raw = os.environ.get(SIGNING_KEY_ENV, "").strip()
        key = Path(key_raw).expanduser() if key_raw else None
        return Credentials(env_token, source="env", signing_key=key, signing_key_registered=bool(key))
    creds = saved_credentials(home)
    if creds is None:
        return None
    key_raw = os.environ.get(SIGNING_KEY_ENV, "").strip()
    if key_raw:
        return Credentials(creds.token, creds.login, creds.source, Path(key_raw).expanduser(), True, False)
    return creds


def require_login(home: Path | None = None) -> Credentials:
    creds = resolve_credentials(home)
    if creds is None:
        raise AuthError(NOT_LOGGED_IN)
    return creds


def save_credentials(creds: Credentials, home: Path | None = None) -> Path:
    path = credentials_path(home)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    payload = {
        "login": creds.login,
        "source": creds.source,
        "signing_key": str(creds.signing_key) if creds.signing_key else None,
        "signing_key_registered": creds.signing_key_registered,
        "signing_key_managed": creds.signing_key_managed,
        "signing_key_public": creds.signing_key_public or None,
        "signing_key_needs_upload": creds.signing_key_needs_upload,
        "saved_at": int(time.time()),
    }
    # A gh CLI login's token is read from gh each time and never copied to disk.
    if creds.source != "gh":
        payload["github_token"] = creds.token
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        tmp.unlink()
    except FileNotFoundError:
        pass
    # O_EXCL and O_NOFOLLOW: never write the token through a file or symlink planted at the predictable tmp path.
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(tmp, flags, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2)
            stream.write("\n")
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass
        raise
    return path


def clear_credentials(home: Path | None = None) -> bool:
    path = credentials_path(home)
    try:
        path.unlink()
    except FileNotFoundError:
        return False
    return True


@dataclass(frozen=True)
class DeviceCode:
    device_code: str
    user_code: str
    verification_uri: str
    interval: int
    expires_in: int


def start_device_flow(client_id: str = GITHUB_OAUTH_CLIENT_ID) -> DeviceCode:
    if not client_id:
        raise AuthError(
            "browser login is turned off (MONOROBOT_GITHUB_CLIENT_ID is empty), log in with "
            "`monorobot login --token` or the GitHub CLI"
        )
    web = endpoints.web_base()
    status, body, _ = request_json(
        "POST",
        f"{web}/login/device/code",
        payload={"client_id": client_id, "scope": DEVICE_FLOW_SCOPES},
        headers={"Accept": "application/json"},
    )
    if status != 200 or not isinstance(body, dict) or "device_code" not in body:
        reason = (body.get("error_description") or body.get("error")) if isinstance(body, dict) else None
        raise AuthError(f"GitHub refused to start the browser login: {reason or f'HTTP {status}'}")
    uri = str(body.get("verification_uri") or "")
    try:
        return DeviceCode(
            device_code=str(body["device_code"]),
            user_code=str(body["user_code"]),
            # Only ever send people to github.com (or the test server standing in for it), whatever the reply says.
            verification_uri=uri if uri.startswith(f"{web}/") else f"{web}/login/device",
            interval=int(body.get("interval") or 5),
            expires_in=int(body.get("expires_in") or 900),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise AuthError("GitHub sent an unexpected reply when starting the browser login") from exc


def poll_device_flow(code: DeviceCode, *, client_id: str = GITHUB_OAUTH_CLIENT_ID, sleep=time.sleep) -> str:
    """Block until the user approves in the browser; return the access token.

    A dropped connection or a GitHub 5xx backs off and retries (RFC 8628 section 3.5). A few failures in a row
    raise ``NetworkError``.
    """
    deadline = time.monotonic() + code.expires_in
    interval = max(code.interval, 1)
    failures = 0
    while time.monotonic() < deadline:
        sleep(interval)
        try:
            status, body, _ = request_json(
                "POST",
                f"{endpoints.web_base()}/login/oauth/access_token",
                payload={
                    "client_id": client_id,
                    "device_code": code.device_code,
                    "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
                },
                headers={"Accept": "application/json"},
            )
        except NetworkError as exc:
            status, body, problem = 0, None, str(exc)
        else:
            problem = f"HTTP {status}"
        if status >= 500 or status == 0 or not isinstance(body, dict):
            failures += 1
            if failures >= _POLL_RETRIES:
                raise NetworkError(f"lost contact with GitHub during the browser login ({problem}), try again")
            interval = min(interval * 2, 60)
            continue
        failures = 0
        if "access_token" in body:
            return str(body["access_token"])
        error = body.get("error")
        if error == "authorization_pending":
            continue
        if error == "slow_down":
            interval += 5
            continue
        if error == "access_denied":
            raise DeviceFlowDenied("the login was declined in the browser, nothing changed")
        if error == "expired_token":
            break
        reason = body.get("error_description") or error or body.get("message") or f"HTTP {status}"
        raise AuthError(f"GitHub refused the login: {reason}")
    raise DeviceFlowExpired("the one-time code expired before it was approved, run `monorobot login` again")


__all__ = [
    "DEFAULT_OAUTH_CLIENT_ID",
    "Credentials",
    "DeviceCode",
    "DeviceFlowDenied",
    "DeviceFlowExpired",
    "GITHUB_OAUTH_CLIENT_ID",
    "NOT_LOGGED_IN",
    "SIGNING_KEY_ENV",
    "SavedLoginError",
    "TOKEN_ENV",
    "clear_credentials",
    "credentials_path",
    "gh_cli_token",
    "monorobot_home",
    "poll_device_flow",
    "require_login",
    "resolve_credentials",
    "save_credentials",
    "saved_credentials",
    "start_device_flow",
]

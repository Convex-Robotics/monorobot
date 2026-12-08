"""The GitHub account behind ``/v0/account``: who is signed in, the sign-in job, sign-out, the token for the shell.

The token is never logged and never put in an error.
"""

from __future__ import annotations

import hashlib
import logging
import threading
from datetime import datetime
from typing import TYPE_CHECKING, Any, NamedTuple

from monorobot import redact
from monorobot.cancel import JobCancelled
from monorobot.packaging.install import InstalledApp, installed_apps
from monorobot.packaging.signing import SigningError
from monorobot.paths import tilde
from monorobot.serve.api import ApiError
from monorobot.serve.apps import store_key
from monorobot.serve.events import EventBus
from monorobot.serve.media import forget_private_media
from monorobot.serve.session import Session
from monorobot.serve.topics import ACCOUNT, CATALOG
from monorobot.store import keys as store_keys
from monorobot.store import session as store_session
from monorobot.store.auth import NOT_LOGGED_IN, Credentials, DeviceCode, save_credentials, saved_credentials
from monorobot.store.catalog import Catalog, forget_token_copy
from monorobot.store.errors import AuthError, StoreError
from monorobot.store.github import GitHubClient
from monorobot.store.keys import (
    DEDICATED_KEY_NAME,
    KeySetup,
    ScopeMissing,
    ensure_signing_key,
    key_is_registered,
    read_local_key,
)
from monorobot.store.pull import newest_release
from monorobot.store.push import APP_TOPIC

if TYPE_CHECKING:
    from monorobot.serve.api import CatalogService
    from monorobot.serve.deps import ServeDeps
    from monorobot.serve.jobs import JobContext, JobManager

log = logging.getLogger("monorobot.serve")

ACCOUNT_KEY = "account"
LOGIN_STEPS = ("wait", "save")
KEY_STEPS = ("key",)
PUBLISH_KINDS = ("publish", "publish_check", "publishing_key", "make_public", "store_remove")
USER_TTL_MS = 5 * 60 * 1000
USER_RETRY_MS = 60 * 1000
APPS_TTL_MS = 60 * 1000
OWN_AFFILIATION = "owner,organization_member"
SHARED_AFFILIATION = "collaborator"

AppRow = tuple[str, dict[str, Any]]


class _AppsKey(NamedTuple):
    token_id: str
    shared: bool


class _CachedApps(NamedTuple):
    fetched_ms: int
    rows: list[AppRow]

SIGNED_OUT: dict[str, Any] = {
    "signed_in": False, "login": "", "name": None, "avatar_url": None, "source": "", "expired": False,
    "publishing_key": None,
}


def _token_id(token: str) -> str:
    """Names a token in a cache key without keeping the token itself."""
    return hashlib.sha256(f"monorobot account:{token}".encode()).hexdigest()[:24]


def _text_or_none(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def _iso_ms(value: Any) -> int | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return int(datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp() * 1000)
    except ValueError:
        return None


def _newest_version(gh: GitHubClient, owner: str, name: str) -> str | None:
    try:
        release = newest_release(gh.list_releases(owner, name, limit=100), name)
    except StoreError as exc:
        log.info("could not ask %s/%s for its newest release: %s", owner, name, exc)
        return None
    return str(release["tag_name"])[1:] if release is not None else None


def _account_app(
    repo: dict[str, Any], catalog: Catalog | None, gh: GitHubClient, *, shared: bool,
) -> tuple[str, dict[str, Any]] | None:
    topics = repo.get("topics")
    if not isinstance(topics, list) or APP_TOPIC not in topics:
        return None
    private = repo.get("private") is True
    if shared and not private:
        return None
    owner_obj = repo.get("owner")
    owner = str(owner_obj.get("login") or "") if isinstance(owner_obj, dict) else ""
    name = str(repo.get("name") or "")
    if not owner or not name:
        return None
    entry = catalog.get(f"{owner}/{name}") if catalog is not None else None
    if entry is not None:
        app_id, latest, robots, description = entry.key, entry.latest or None, sorted(entry.robots), entry.description
    else:
        app_id, latest, robots = f"{owner}/{name}", _newest_version(gh, owner, name), []
        description = _text_or_none(repo.get("description")) or ""
    html_url = repo.get("html_url")
    return f"{owner}/{name}".lower(), {
        "id": app_id,
        "owner": owner,
        "repo": html_url if isinstance(html_url, str) and html_url else gh.repo_url(owner, name),
        "private": private,
        "description": description,
        "latest_version": latest,
        "robots": robots,
        "listed": entry is not None,
        "shared_by": owner if shared else None,
        "installed": None,
        "pushed_at": _iso_ms(repo.get("pushed_at")),
    }


def _installed_by_key() -> dict[str, InstalledApp]:
    found: dict[str, InstalledApp] = {}
    for app in installed_apps():
        key = store_key(app.origin, app.name)
        if key is not None:
            found.setdefault(key.lower(), app)
    return found


def _with_install(app: dict[str, Any], copy: InstalledApp | None) -> dict[str, Any]:
    if copy is None:
        return {**app, "installed": None}
    row = {**app, "installed": {"name": copy.name, "version": copy.version}}
    if not app["listed"] and copy.manifest is not None:
        row["robots"] = sorted({str(robot) for robot in copy.manifest.compat.robots})
    return row


class AccountService:
    """The account routes' logic. Thread-safe."""

    def __init__(
        self,
        *,
        bus: EventBus,
        jobs: JobManager,
        session: Session,
        catalog: CatalogService,
        deps: ServeDeps,
    ) -> None:
        self._bus = bus
        self._jobs = jobs
        self._session = session
        self._catalog = catalog
        self._deps = deps
        self._lock = threading.Lock()
        self._lookup = threading.Lock()
        self._user: dict[str, Any] | None = None
        self._user_token_id: str | None = None
        self._user_at: int | None = None
        self._apps: dict[_AppsKey, _CachedApps] = {}

    def describe(self, *, verify: bool = False) -> dict[str, Any]:
        creds = self._session.credentials()
        if creds is None:
            return dict(SIGNED_OUT)
        user = self._user_record(creds)
        expired = self._session.expired
        login = _text_or_none((user or {}).get("login")) or creds.login
        return {
            "signed_in": True,
            "login": login,
            "name": _text_or_none((user or {}).get("name")),
            "avatar_url": _text_or_none((user or {}).get("avatar_url")),
            "source": creds.source,
            "expired": expired,
            "publishing_key": self._publishing_key(creds, login=login, verify=verify and not expired),
        }

    def _user_record(self, creds: Credentials) -> dict[str, Any] | None:
        key = _token_id(creds.token) if creds.token else None
        with self._lookup:
            now = self._deps.clock_ms()
            with self._lock:
                cached, cached_key, cached_at = self._user, self._user_token_id, self._user_at
            if cached_key == key and cached_at is not None:
                ttl = USER_TTL_MS if cached is not None else USER_RETRY_MS
                if 0 <= now - cached_at < ttl or self._session.expired:
                    return cached
            if key is None or self._session.expired:
                return None
            try:
                user = self._deps.github_factory(creds.token).get_user()
            except AuthError:
                log.warning("GitHub refused the saved token; the account reads as expired")
                self._session.mark_expired()
                return None
            except StoreError as exc:
                log.info("could not look up the GitHub account: %s", exc)
                user = None
            if user is not None and not isinstance(user, dict):
                user = None
            with self._lock:
                self._user, self._user_token_id, self._user_at = user, key, now
            return user

    def _publishing_key(self, creds: Credentials, *, login: str, verify: bool) -> dict[str, Any]:
        key = creds.signing_key
        if key is None:
            # No key yet: the path where the first publish makes one.
            return {"state": "missing", "path": tilde(store_keys.ssh_dir() / DEDICATED_KEY_NAME), "managed": False}
        local = read_local_key(key)
        if local is None:
            state = "missing"
        elif creds.signing_key_registered:
            state = "ready"
        elif creds.signing_key_needs_upload:
            state = "needs_upload"
        else:
            state = "unregistered"
        if verify and local is not None and login:
            try:
                registered = key_is_registered(self._deps.github_factory(creds.token), login, local)
            except StoreError as exc:
                log.info("could not check the signing key on GitHub: %s", exc)
            else:
                if registered:
                    state = "ready"
                elif state == "ready":
                    state = "unregistered"
        return {"state": state, "path": tilde(key), "managed": creds.signing_key_managed}

    def forget(self) -> None:
        with self._lock:
            self._user = self._user_token_id = self._user_at = None
            self._apps.clear()

    def forget_apps(self) -> None:
        with self._lock:
            self._apps.clear()

    def _require_token(self) -> tuple[Credentials, str]:
        creds = self._session.credentials()
        token = self._session.token()
        if creds is None or not token:
            raise ApiError(401, "auth_required", "Sign in with GitHub to do this.", "not signed in")
        return creds, token

    def account_apps(self, *, shared: bool) -> dict[str, Any]:
        _creds, token = self._require_token()
        rows = self._app_rows(token, shared=shared)
        installed = _installed_by_key()
        return {"apps": [_with_install(app, installed.get(key)) for key, app in rows]}

    def _app_rows(self, token: str, *, shared: bool) -> list[AppRow]:
        cache_key = _AppsKey(_token_id(token), shared)
        now = self._deps.clock_ms()
        with self._lock:
            cached = self._apps.get(cache_key)
        if cached is not None and 0 <= now - cached.fetched_ms < APPS_TTL_MS:
            return cached.rows
        gh = self._deps.github_factory(token)
        try:
            repos = gh.list_user_repos(SHARED_AFFILIATION if shared else OWN_AFFILIATION)
        except AuthError:
            log.warning("GitHub refused the saved token; the account reads as expired")
            self._session.mark_expired()
            raise
        catalog = self._catalog_or_none()
        rows = [row for repo in repos if (row := _account_app(repo, catalog, gh, shared=shared)) is not None]
        rows.sort(key=lambda row: (-(row[1]["pushed_at"] or 0), row[1]["id"].lower()))
        if catalog is not None:   # without the catalog nothing reads as listed: ask again next time
            with self._lock:
                self._apps[cache_key] = _CachedApps(now, rows)
        return rows

    def _catalog_or_none(self) -> Catalog | None:
        try:
            return self._catalog.load(refresh=False).catalog
        except (ApiError, StoreError) as exc:
            log.info("the account's apps: the catalog can't be read (%s)", getattr(exc, "code", exc))
            return None

    def start_publishing_key(self) -> dict[str, Any]:
        self._require_token()
        job = self._jobs.start(
            "publishing_key", "", self._set_up_key, steps=list(KEY_STEPS), exclusive_key=ACCOUNT_KEY,
        )
        return {"job": job.to_dict()}

    def _set_up_key(self, ctx: JobContext) -> dict[str, Any]:
        ctx.step("key", "Setting up the signing key")
        creds = self._session.credentials()
        token = self._session.token()
        if creds is None or not token:
            raise AuthError(NOT_LOGGED_IN)
        gh = self._deps.github_factory(token)
        login = creds.login or store_session.lookup_login(token, github=lambda _token: gh)
        recorded = creds.signing_key
        preferred = recorded if recorded is not None and read_local_key(recorded) is not None else None
        setup = ensure_signing_key(gh, login, preferred=preferred)
        if setup.key is None:
            raise SigningError(f"no signing key could be set up: {setup.message}")
        ctx.log(setup.message)
        self._record_key(ctx, creds, login, setup)
        self._session.reload()
        self._publish_account()
        if setup.status == "needs-upload":
            raise ScopeMissing(
                f"{setup.message}: this sign-in may not add signing keys to github.com/{login}. "
                "Sign in again to allow publishing"
            )
        return {"state": "ready", "path": tilde(setup.key.private_path)}

    def _record_key(self, ctx: JobContext, creds: Credentials, login: str, setup: KeySetup) -> None:
        assert setup.key is not None
        shown = tilde(setup.key.private_path)
        if creds.source == "env":
            ctx.log(f"signed in with MONOROBOT_GITHUB_TOKEN, so nothing is saved: set MONOROBOT_SIGNING_KEY={shown}")
            return
        try:
            saved = saved_credentials(resolve_gh=False)
        except AuthError:
            saved = None
        if saved is None or (saved.login and saved.login.lower() != login.lower()):
            raise AuthError("the sign-in changed while the signing key was set up; nothing was saved")
        save_credentials(Credentials(saved.token, login, saved.source, **store_session.key_fields(setup)))
        ctx.log(f"recorded the signing key {shown}")

    def start_login(self) -> dict[str, Any]:
        self._jobs.ensure_free(ACCOUNT_KEY)
        flow = self._deps.device_flow
        code = flow.start()
        asked_at = self._deps.clock_ms()
        job = self._jobs.start(
            "login", "", lambda ctx: self._login(ctx, code), steps=list(LOGIN_STEPS), exclusive_key=ACCOUNT_KEY,
        )
        return {
            "job": job.to_dict(),
            "device": {
                "user_code": code.user_code,
                "verification_uri": code.verification_uri,
                "expires_in": code.expires_in,
                "expires_at": asked_at + code.expires_in * 1000,
            },
        }

    def _login(self, ctx: JobContext, code: DeviceCode) -> dict[str, Any]:
        ctx.step("wait", "Waiting for the code to be approved on GitHub")

        def sleep(seconds: float) -> None:
            if ctx.cancelled.wait(max(0.0, seconds)):
                raise JobCancelled(f"job {ctx.id} was cancelled")

        token = self._deps.device_flow.poll(code, sleep=sleep)
        redact.register(token)
        ctx.check()
        ctx.step("save", "Saving the sign-in")
        creds = store_session.login_with_token(token, setup_key=False, github=self._deps.github_factory)
        ctx.log(f"signed in as {creds.login}")
        self._clear_caches()   # before the job ends, so a read after `done` sees the new sign-in
        threading.Thread(
            target=self._announce_sign_in, args=(ctx.thread,), daemon=True, name="serve-account-signed-in",
        ).start()
        return {"login": creds.login}

    def _announce_sign_in(self, job_thread: threading.Thread | None) -> None:
        if job_thread is not None and job_thread is not threading.current_thread():
            job_thread.join(timeout=10.0)
        signed_in = self._publish_account()
        try:
            self._catalog.load(refresh=True)
        # Any failure: the window reads the error itself when it fetches the catalog.
        except Exception as exc:  # noqa: BLE001
            log.info("reading the catalog after the sign-in: %s", getattr(exc, "code", exc))
        self._bus.publish(CATALOG, {"event": "access", "access": "signed_in" if signed_in else "anonymous"})

    def logout(self, *, keep_key: bool) -> dict[str, Any]:
        for job in self._jobs.list_jobs(active=True):
            if job["kind"] in PUBLISH_KINDS:
                raise ApiError(
                    409, "busy", "Still working on the last request. Try again in a moment.",
                    f"job {job['id']} is publishing with this sign-in", info={"job_id": job["id"]},
                )
        return self._sign_out(keep_key=keep_key)

    def _sign_out(self, *, keep_key: bool) -> dict[str, Any]:
        result = store_session.logout(keep_key=keep_key, log_line=lambda line: log.info("sign-out: %s", line))
        if forget_token_copy():
            log.info("sign-out: deleted the catalog copy an older engine read with the token")
        if forget_private_media():
            log.info("sign-out: deleted the store images read from private repos with the token")
        self._clear_caches()
        signed_in = self._publish_account()
        self._bus.publish(CATALOG, {"event": "access", "access": "signed_in" if signed_in else "anonymous"})
        return {"signed_in": signed_in, "key_removed": result.key_removed}

    def _clear_caches(self) -> None:
        self._session.clear()
        self.forget()
        self._catalog.reset()

    def _publish_account(self) -> bool:
        """Returns whether serve is signed in now: ``MONOROBOT_GITHUB_TOKEN`` outlives a sign-out."""
        creds = self._session.credentials()
        self._bus.publish(ACCOUNT, {"event": "changed", "signed_in": creds is not None,
                                    "login": creds.login if creds is not None else ""})
        return creds is not None

    def token_for_shell(self) -> dict[str, Any]:
        creds, token = self._require_token()
        redact.register(token)
        login = creds.login or _text_or_none((self._user_record(creds) or {}).get("login")) or ""
        return {"login": login, "token": token, "source": creds.source}


__all__ = [
    "ACCOUNT_KEY",
    "APPS_TTL_MS",
    "KEY_STEPS",
    "LOGIN_STEPS",
    "PUBLISH_KINDS",
    "SIGNED_OUT",
    "USER_TTL_MS",
    "AccountService",
]

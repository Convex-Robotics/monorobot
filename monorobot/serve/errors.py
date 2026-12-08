"""Engine exceptions as the errors clients see: one table, used by routes and jobs alike.

``detail`` never carries a token. Importing this module puts ``RedactingFilter`` on the ``monorobot.serve`` logger,
so serve's log never carries one either.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from monorobot.detect.access import access_fix, denied_message
from monorobot.detect.serial_open import PortBusy, PortDenied, PortError, PortGone
from monorobot.packaging.envs import EnvBuildFailed, EnvBusy, NoUv, PythonMismatch, uv_path
from monorobot.packaging.install import (
    AppRunningError,
    CompatError,
    NameClashError,
    NoBackupError,
    NotInstalledError,
)
from monorobot.packaging.remix import BadRemixFolder, BadRemixName, RemixError, RemixFolderExists
from monorobot.redact import RedactingFilter, redact
from monorobot.serve.api import ApiError
from monorobot.serve.clips import ClipsUnavailable, unavailable_words
from monorobot.serve.driver_python import DriverMissing
from monorobot.store.auth import DeviceFlowDenied, DeviceFlowExpired
from monorobot.store.errors import (
    AppPrivate,
    AuthError,
    CatalogError,
    DiskFullError,
    ForbiddenError,
    GitHubError,
    HubError,
    IntegrityError,
    NetworkError,
    NotFoundError,
    OrgRefused,
    PushError,
    SignerChangedError,
    StoreError,
    StoreOff,
    UnsignedError,
    VerifyError,
)
from monorobot.store.keys import ScopeMissing

INTERNAL_MESSAGE = "Something went wrong in the engine."
SERVE_LOGGER = "monorobot.serve"

_MAX_CAUSES = 8


def redact_logs(name: str = SERVE_LOGGER) -> None:
    """Puts ``RedactingFilter`` on the logger ``name``. A logger's filters don't see its child loggers' records."""
    logger = logging.getLogger(name)
    if not any(isinstance(f, RedactingFilter) for f in logger.filters):
        logger.addFilter(RedactingFilter())


redact_logs()


@dataclass(frozen=True)
class _Row:
    kind: type[BaseException]
    status: int
    code: str
    message: str
    info: Callable[[Any], dict[str, Any] | None] | None = None
    when: Callable[[Any], bool] | None = None
    wraps: bool = False   # a generic error: when it wraps a more specific one, answer for that one

    def matches(self, exc: BaseException) -> bool:
        return isinstance(exc, self.kind) and (self.when is None or self.when(exc))


def _disk_full_info(exc: DiskFullError) -> dict[str, Any] | None:
    return {"needed_bytes": exc.needed_bytes} if exc.needed_bytes is not None else None


def _name_clash_info(exc: NameClashError) -> dict[str, Any]:
    return {"name": exc.name, "installed_owner": exc.installed.owner, "incoming_owner": exc.incoming.owner}


def _app_running_info(exc: AppRunningError) -> dict[str, Any]:
    return {"name": exc.name}


def _env_busy_info(exc: EnvBusy) -> dict[str, Any]:
    """``busy`` always carries ``job_id``: None here, as no job of this engine holds the app's env."""
    info: dict[str, Any] = {"job_id": None}
    if exc.another_program:
        info["reason"] = "another_program"
    return info


def _clips_unavailable_info(exc: ClipsUnavailable) -> dict[str, Any]:
    return {"reason": exc.reason}


def _env_failed_info(exc: EnvBuildFailed) -> dict[str, Any]:
    info: dict[str, Any] = {"reason": exc.reason}
    if exc.package:
        info["package"] = exc.package
    return info


# The first row that matches wins: most specific first.
_ROWS: tuple[_Row, ...] = (
    # Released apps know store_unavailable, not a code of its own: the message says the store is off.
    _Row(StoreOff, 503, "store_unavailable", "The store is off on this computer."),
    _Row(AppPrivate, 403, "app_private",
         "This app is private. Only people its maker invited on GitHub can install it."),
    _Row(UnsignedError, 422, "not_signed", "This app isn't signed, so the store won't install it."),
    _Row(SignerChangedError, 422, "signer_changed",
         "This maker signed earlier versions, but this one isn't signed. Nothing was installed."),
    _Row(VerifyError, 422, "not_trusted", "We couldn't confirm who made this app, so nothing was installed."),
    _Row(IntegrityError, 502, "damaged_download", "The download was damaged. Try again."),
    _Row(DiskFullError, 507, "disk_full", "There isn't enough disk space.", info=_disk_full_info),
    _Row(NetworkError, 503, "offline", "You're offline. Installed apps still run."),
    _Row(GitHubError, 503, "rate_limited", "GitHub is busy. Try again in a few minutes.",
         when=lambda exc: exc.rate_limited),
    _Row(DeviceFlowExpired, 401, "login_expired", "The code expired. Get a new one."),
    _Row(DeviceFlowDenied, 401, "login_denied", "Sign-in was cancelled on GitHub."),
    _Row(ScopeMissing, 403, "scope_missing", "Sign in again to allow publishing."),
    _Row(AuthError, 401, "auth_required", "Sign in with GitHub to do this."),
    _Row(PushError, 403, "forbidden", "Only the app's owner can do this.", when=lambda exc: exc.reason == "forbidden"),
    _Row(PushError, 409, "store_is_public", "The store is public, so a private app can't be listed in it.",
         when=lambda exc: exc.reason == "store_is_public"),
    _Row(PushError, 409, "weights_private", "Its model is private, so people can't download it.",
         when=lambda exc: exc.reason == "weights_private"),
    _Row(PushError, 409, "already_published", "This version is already published.",
         when=lambda exc: exc.reason == "already_published"),
    _Row(PushError, 409, "visibility_mismatch", "This app's repository on GitHub isn't the visibility asked for.",
         when=lambda exc: exc.reason in ("repo_is_public", "repo_is_private")),
    _Row(PushError, 409, "repo_not_ready", "This app's repository on GitHub isn't ready for a release yet.",
         when=lambda exc: exc.reason in ("repo_empty", "repo_not_ready")),
    _Row(ForbiddenError, 403, "forbidden", "Only the app's owner can do this."),
    # The store knows the organization and won't take a version from this account: the window's `forbidden`, `org`.
    _Row(OrgRefused, 403, "forbidden", "Only members of this organization in the store can do this.",
         info=lambda exc: {"reason": "org", "org": exc.org, "store_code": exc.code}),
    _Row(NotFoundError, 404, "not_found", "This app is no longer in the store."),
    _Row(HubError, 503, "offline", "You're offline. Installed apps still run.",
         when=lambda exc: exc.code == "Offline"),
    _Row(HubError, 502, "weights_unavailable", "Its model couldn't be downloaded. Nothing was installed."),
    _Row(CatalogError, 503, "store_unavailable", "The store can't be reached.", wraps=True),
    _Row(CompatError, 409, "needs_update", "This app needs a newer engine."),
    _Row(NameClashError, 409, "name_clash", "You already have an app with this name.", info=_name_clash_info),
    _Row(AppRunningError, 409, "app_running", "The app is running. Stop it first.", info=_app_running_info),
    _Row(NotInstalledError, 404, "not_installed", "This app is not installed."),
    _Row(NoBackupError, 409, "no_backup", "There is no earlier version to go back to."),
    _Row(EnvBuildFailed, 422, "env_failed", "Setting up the app's Python environment failed.", info=_env_failed_info),
    _Row(PythonMismatch, 409, "python_mismatch", "This app needs a Python version this engine doesn't have."),
    _Row(NoUv, 503, "no_uv", "The engine is missing a part it needs to set up apps."),
    _Row(EnvBusy, 409, "busy", "Still working on the last request. Try again in a moment.", info=_env_busy_info),
    _Row(StoreError, 503, "store_unavailable", "The store can't be reached.", wraps=True),
    _Row(PortGone, 404, "port_gone", "That USB port is gone. Plug the robot in again."),
    _Row(PortDenied, 409, "port_denied", denied_message(), info=lambda exc: access_fix(exc.port).info()),
    _Row(PortBusy, 409, "port_busy", "Another program is using this USB port."),
    # Any other failure to open a port (a wedged driver) is answered as busy: something keeps serve from using it.
    _Row(PortError, 409, "port_busy", "Another program is using this USB port."),
    _Row(DriverMissing, 409, "driver_missing", "Getting this robot's driver ready first.",
         info=lambda exc: {"family": exc.family}),
    _Row(ClipsUnavailable, 503, "clips_unavailable", unavailable_words("off"), info=_clips_unavailable_info,
         when=lambda exc: exc.reason == "off"),
    _Row(ClipsUnavailable, 503, "clips_unavailable", unavailable_words("missing"), info=_clips_unavailable_info,
         when=lambda exc: exc.reason == "missing"),
    _Row(ClipsUnavailable, 503, "clips_unavailable", unavailable_words("failed"), info=_clips_unavailable_info),
    _Row(BadRemixName, 400, "bad_name",
         "The name must start with a letter and use only lowercase letters, numbers, dashes and underscores."),
    _Row(BadRemixFolder, 400, "bad_folder", "Pick a folder in your home folder."),
    _Row(RemixFolderExists, 409, "folder_exists", "That folder already exists. Pick another name."),
    _Row(RemixError, 409, "app_broken", "This app is incomplete. Uninstall it and install it again."),
)


def require_uv() -> None:
    """Raises ``NoUv`` (503 ``no_uv``) when uv is missing, so a request fails before its job starts."""
    uv_path()


def _row_for(exc: BaseException) -> _Row | None:
    return next((row for row in _ROWS if row.matches(exc)), None)


def _causes(exc: BaseException) -> list[BaseException]:
    found: list[BaseException] = []
    cause = exc.__cause__
    while cause is not None and len(found) < _MAX_CAUSES and cause not in found:
        found.append(cause)
        cause = cause.__cause__
    return found


def api_error_for(exc: BaseException) -> ApiError:
    if isinstance(exc, ApiError):
        return exc
    row = _row_for(exc)
    source: BaseException = exc
    if row is None or row.wraps:
        for cause in _causes(exc):
            inner = _row_for(cause)
            if inner is not None and not inner.wraps:
                row, source = inner, cause
                break
    if row is None:
        return ApiError(500, "internal", INTERNAL_MESSAGE, redact(f"{type(exc).__name__}: {exc}"))
    info = row.info(source) if row.info is not None else None
    return ApiError(row.status, row.code, row.message, redact(str(exc)), info)


__all__ = ["INTERNAL_MESSAGE", "SERVE_LOGGER", "RedactingFilter", "api_error_for", "redact", "redact_logs"]

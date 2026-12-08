"""Store exceptions; all derive from ``StoreError`` so the CLI can catch one type and print one line."""

from __future__ import annotations

from typing import Literal


class StoreError(RuntimeError):
    """Base class for everything the store can refuse or fail on."""


class AuthError(StoreError):
    """No usable GitHub token, or the token was rejected."""


class TokenRejected(AuthError):
    """GitHub answered 401 to the saved token: it was revoked or has expired."""


class AppPrivate(AuthError):
    """The catalog's latest listed version of the app says ``"private": true`` and no GitHub token is held."""


class NetworkError(StoreError):
    """Connection-level failure (DNS, timeout, refused)."""


class GitHubError(StoreError):
    """GitHub returned an error status we couldn't interpret as something nicer."""

    def __init__(
        self, status: int, message: str, url: str = "", *, rate_limited: bool = False,
        retry_after: float | None = None,
    ) -> None:
        self.status = status
        self.url = url
        self.rate_limited = rate_limited
        self.retry_after = retry_after
        super().__init__(f"GitHub {status}: {message}" + (f" ({url})" if url else ""))


class SignerKeysUnavailable(GitHubError):
    """GitHub limited or failed a signer's key lookup: a rate limit, a 5xx, or no answer at all."""

    def __init__(
        self, status: int, message: str, url: str = "", *, partial: list[str] | None = None, offline: bool = False,
    ) -> None:
        super().__init__(status, message, url, rate_limited=True)
        self.partial = list(partial or [])
        self.offline = offline


PushReason = Literal[
    "", "forbidden", "store_is_public", "weights_private", "already_published",
    "repo_is_public", "repo_is_private", "repo_empty", "repo_not_ready",
]


class PushError(StoreError):
    """Publishing was refused before anything was published."""

    def __init__(self, message: str, *, reason: PushReason = "") -> None:
        self.reason = reason
        super().__init__(message)


class StoreUnavailable(StoreError):
    """The hosted store couldn't take a call or answer its catalog: no answer, a 5xx, or an answer that isn't the
    store's. Nothing it was asked to do was done."""

    def __init__(self, message: str, *, why: str = "") -> None:
        self.why = why or message
        super().__init__(message)


class StoreOff(StoreUnavailable):
    """There is no store to ask: ``MONOROBOT_STORE_URL`` is ``off`` (or, with test seams, not a loopback store)."""

    def __init__(self, message: str) -> None:
        super().__init__(message, why="off")


STORE_REFUSED = "the store refused it: "


class StoreRefused(StoreError):
    """The hosted store answered and refused the listing call: nothing was listed."""

    def __init__(
        self, status: int, code: str, message: str = "", detail: str = "", *, retry_after: float | None = None,
    ) -> None:
        self.status = status
        self.code = code
        self.message = message
        self.detail = detail
        self.retry_after = retry_after
        super().__init__(self.note)

    @property
    def reason(self) -> str:
        """What the store said, in one line: its ``detail`` when it gave one, else its ``message``."""
        said = self.detail.strip() or self.message.strip() or f"HTTP {self.status} {self.code}".strip()
        said = "; ".join(line.strip() for line in said.splitlines() if line.strip())
        if self.retry_after is not None:
            said += f" (try again in {int(self.retry_after)} s)"
        return said

    @property
    def note(self) -> str:
        return f"{STORE_REFUSED}{self.reason}"


class OrgRefused(StoreRefused):
    """The store knows the organization and won't take a version from this account for it: nothing was released.

    ``code`` is the store's: ``not_org_member`` or ``org_suspended``. Its text is the engine's own words.
    """

    def __init__(self, org: str, code: str, message: str) -> None:
        self.org = org
        super().__init__(403, code, message)

    @property
    def note(self) -> str:
        return self.message


class ForbiddenError(StoreError):
    """This account may not change that app: it is another user's, or the account has no right to it."""


class NotFoundError(StoreError):
    """A ref, release, asset, or catalog entry doesn't exist."""


class NotInstallableRelease(StoreError):
    """A release whose tag or asset URLs this engine refuses to install from."""


class ResponseTooLarge(StoreError):
    """A response body went over the size limit the caller set."""


class CatalogError(StoreError):
    """The catalog couldn't be fetched or doesn't validate."""


class IntegrityError(StoreError):
    """Downloaded bytes don't match the sha256 / size we were promised."""


class VerifyError(StoreError):
    """A signature is present but does not verify, or signing failed."""


class UnsignedError(VerifyError):
    """The package carries no signature and an unsigned one was not acceptable (``--require-signed``)."""


class SignerChangedError(VerifyError):
    """The maker signed earlier releases, but this one is unsigned."""


class DiskFullError(StoreError):
    """The disk ran out of space; the partial download is kept so a re-run resumes."""

    def __init__(self, message: str, *, needed_bytes: int | None = None) -> None:
        self.needed_bytes = needed_bytes
        super().__init__(message)


class HubError(StoreError):
    """The Hugging Face Hub refused or could not serve a referenced weight file."""

    def __init__(self, message: str, *, code: str = "", status: int = 0) -> None:
        self.code = code
        self.status = status
        super().__init__(message)

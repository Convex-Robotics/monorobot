"""Organizations in the hosted store: whether this account may publish for one, and the words the engine says.

A store organization is tied to the GitHub organization of the same name. Only an ``active`` one changes who may
list: its active members. One the store doesn't know, or a ``pending`` one, keeps the GitHub rule. Install checks
don't change (``pull.py``): the member list is enforced when a version is listed, not when it is installed.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from monorobot.store.errors import OrgRefused, StoreRefused, StoreUnavailable
from monorobot.store.storeapi import store_session

ACTIVE, PENDING, SUSPENDED = "active", "pending", "suspended"
NOT_ORG_MEMBER, ORG_SUSPENDED = "not_org_member", "org_suspended"


def not_member_words(org: str) -> str:
    return (
        f"You're not a member of @{org} in the store yet, so nothing was released. "
        f"Ask to join: monorobot org join {org}"
    )


def suspended_words(org: str) -> str:
    return f"@{org} is suspended in the store, so nothing was released."


def unknown_words(org: str) -> str:
    return (
        f"the store couldn't be asked whether you are a member of @{org}; the release may not be listed"
    )


@dataclass(frozen=True)
class Standing:
    """What the store says about this account in ``org``.

    ``org`` is the store's ``Org`` (None: the store has no such organization, so GitHub's rule holds).
    ``unknown`` says why the store couldn't be asked (empty when it answered).
    """

    handle: str
    org: dict[str, Any] | None = None
    unknown: str = ""

    @property
    def state(self) -> str:
        return str((self.org or {}).get("state") or "")

    @property
    def viewer(self) -> Mapping[str, Any]:
        viewer = (self.org or {}).get("viewer")
        return viewer if isinstance(viewer, Mapping) else {}

    @property
    def role(self) -> str:
        return str(self.viewer.get("role") or "")

    @property
    def member(self) -> bool:
        return self.viewer.get("state") == ACTIVE

    @property
    def shown(self) -> str:
        return str((self.org or {}).get("handle") or self.handle)

    @property
    def refusal(self) -> OrgRefused | None:
        """Why the store would not list a version of this account under the organization, or None."""
        if self.org is None:
            return None
        if self.state == SUSPENDED:
            return OrgRefused(self.shown, ORG_SUSPENDED, suspended_words(self.shown))
        if self.state == ACTIVE and not self.member:
            return OrgRefused(self.shown, NOT_ORG_MEMBER, not_member_words(self.shown))
        return None


def org_standing(github_token: str | None, handle: str, *, base: str | None = None) -> Standing:
    """Ask the store about ``handle`` as the token's account. Never raises: an unreachable store is ``unknown``."""
    try:
        with store_session(github_token, base=base) as session:
            return Standing(handle, session.org(handle))
    except StoreUnavailable as exc:
        return Standing(handle, unknown=exc.why)
    except StoreRefused as exc:
        return Standing(handle, unknown=exc.reason)


def require_member(github_token: str | None, handle: str, *, base: str | None = None) -> Standing:
    """Raise ``OrgRefused`` when the store knows ``handle`` and won't take a version from this account."""
    standing = org_standing(github_token, handle, base=base)
    refusal = standing.refusal
    if refusal is not None:
        raise refusal
    return standing


__all__ = [
    "ACTIVE",
    "NOT_ORG_MEMBER",
    "ORG_SUSPENDED",
    "PENDING",
    "SUSPENDED",
    "Standing",
    "not_member_words",
    "org_standing",
    "require_member",
    "suspended_words",
    "unknown_words",
]

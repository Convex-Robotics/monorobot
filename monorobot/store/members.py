"""Who is acting, and whether GitHub lets them act on an organization's app."""

from __future__ import annotations

from typing import Any

from monorobot.store.errors import ForbiddenError, NotFoundError, StoreError
from monorobot.store.github import GitHubClient


def current_login(gh: GitHubClient) -> str:
    user = gh.get_user()
    login = str(user.get("login") or "").strip()
    if not login:
        raise StoreError("GitHub did not return a login for this token")
    return login


def repo_permissions(repo: dict[str, Any]) -> dict[str, bool]:
    perms = repo.get("permissions") or {}
    return {k: bool(perms.get(k)) for k in ("admin", "maintain", "push", "pull")}


def require_organization(gh: GitHubClient, *, login: str, owner: str, name: str, action: str) -> None:
    if login.lower() == owner.lower():
        return
    account = gh.get_account(owner)
    if account is None or str(account.get("type") or "") != "Organization":
        raise ForbiddenError(
            f"you are logged in as {login} and can only {action} your own apps "
            f"({owner}/{name} belongs to {owner})"
        )


def require_write_access(gh: GitHubClient, *, login: str, owner: str, name: str, action: str) -> dict[str, Any]:
    require_organization(gh, login=login, owner=owner, name=name, action=action)
    repo = gh.get_repo(owner, name)
    if repo is None:
        raise NotFoundError(f"{gh.repo_url(owner, name)} does not exist — push the app first")
    if login.lower() == owner.lower():
        return repo
    perms = repo_permissions(repo)
    if not perms["push"]:
        raise ForbiddenError(
            f"you are logged in as {login} and don't have write access to {gh.repo_url(owner, name)} — "
            f"only {owner} members with write access can {action} it"
        )
    return repo


__all__ = ["current_login", "repo_permissions", "require_organization", "require_write_access"]

"""Account routes: who is signed in, sign-in, sign-out, the GitHub token for the shell, the publishing key
and the account's apps."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from monorobot.serve.api import API_VERSION, ApiError
from monorobot.serve.body import body_bool, query_flag
from monorobot.serve.request import Reply, Request, Route

if TYPE_CHECKING:
    from monorobot.serve.server import EngineServer

_ACCOUNT = rf"/{API_VERSION}/account"


def _get_account(server: EngineServer, req: Request) -> Any:
    return server.account.describe(verify=query_flag(req.query, "verify"))


def _login(server: EngineServer, _req: Request) -> Any:
    return Reply(202, server.account.start_login())


def _logout(server: EngineServer, req: Request) -> Any:
    keep_key = bool(body_bool(req.body, "keep_key", required=False, default=True))
    return server.account.logout(keep_key=keep_key)


def _token(server: EngineServer, req: Request) -> Any:
    """A page sends ``Origin`` and the shell never does, so any ``Origin``, even an allowed one, is refused."""
    if req.origin is not None:
        raise ApiError(403, "bad_origin", "Forbidden.", "the token is for the desktop app's shell, never for a page")
    return server.account.token_for_shell()


def _publishing_key(server: EngineServer, _req: Request) -> Any:
    return Reply(202, server.account.start_publishing_key())


def _apps(server: EngineServer, _req: Request) -> Any:
    return server.account.account_apps(shared=False)


def _shared(server: EngineServer, _req: Request) -> Any:
    return server.account.account_apps(shared=True)


ROUTES: list[Route] = [
    Route("GET", _ACCOUNT, _get_account),
    Route("POST", rf"{_ACCOUNT}/login", _login),
    Route("POST", rf"{_ACCOUNT}/logout", _logout),
    Route("POST", rf"{_ACCOUNT}/token", _token, shell_only=True),
    Route("POST", rf"{_ACCOUNT}/publishing-key", _publishing_key),
    Route("GET", rf"{_ACCOUNT}/apps", _apps),
    Route("GET", rf"{_ACCOUNT}/shared", _shared),
]
CAPABILITIES: tuple[str, ...] = ("account",)

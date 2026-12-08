"""Publish routes: the check, the description, the publish, make public and remove.

``folder`` is an absolute path in the user's home, or one starting with ``~/``, never inside ``~/.monorobot``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from monorobot.serve.api import API_VERSION, ApiError
from monorobot.serve.body import body_bool, body_enum, body_path, body_str, refuse
from monorobot.serve.publish import MAX_DESCRIPTION
from monorobot.serve.request import Reply, Request, Route
from monorobot.store.catalog import HANDLE_RE, VERSION_RE
from monorobot.store.push import STORE_IS_PUBLIC

if TYPE_CHECKING:
    from monorobot.serve.server import EngineServer

_PUBLISH = rf"/{API_VERSION}/publish"
_APP = rf"{_PUBLISH}/(?P<handle>[^/]+)/(?P<app>[^/]+)"
VISIBILITIES = ("private", "public")
# GitHub's longest login or organization name.
MAX_LOGIN = 39


def _owner(req: Request) -> str | None:
    owner = body_str(req.body, "owner", max_len=MAX_LOGIN, required=False) or None
    if owner is not None and not HANDLE_RE.fullmatch(owner):
        raise refuse("owner", "expected a GitHub login or organization")
    return owner


def _no_private_listing(req: Request) -> None:
    """``list_private``: accepted for the 0.5.0 desktop app, which always sends false. The store is public, so true
    is refused."""
    if body_bool(req.body, "list_private", required=False, default=False):
        raise ApiError(409, "store_is_public", STORE_IS_PUBLIC, "$.list_private: the store is public")


def _check(server: EngineServer, req: Request) -> Any:
    folder = body_path(req.body, "folder", code="bad_folder")
    assert folder is not None
    visibility = body_enum(req.body, "visibility", VISIBILITIES, required=False)
    online = bool(body_bool(req.body, "online", required=False, default=True))
    _no_private_listing(req)
    owner = _owner(req)
    job = server.publishing.start_check(folder, visibility=visibility, online=online, owner=owner)
    return Reply(202, {"job": job.to_dict()})


def _description(server: EngineServer, req: Request) -> Any:
    folder = body_path(req.body, "folder", code="bad_folder")
    assert folder is not None
    description = body_str(req.body, "description", max_len=MAX_DESCRIPTION)
    assert description is not None
    return server.publishing.save_description(folder, description.strip())


def _publish(server: EngineServer, req: Request) -> Any:
    folder = body_path(req.body, "folder", code="bad_folder")
    assert folder is not None
    visibility = body_enum(req.body, "visibility", VISIBILITIES, required=False)
    owner = _owner(req)
    _no_private_listing(req)
    job = server.publishing.start_publish(folder, visibility=visibility, owner=owner)
    return Reply(202, {"job": job.to_dict()})


def _make_public(server: EngineServer, req: Request) -> Any:
    job = server.publishing.start_make_public(req.params["handle"], req.params["app"])
    return Reply(202, {"job": job.to_dict()})


def _remove(server: EngineServer, req: Request) -> Any:
    version = body_str(req.body, "version", max_len=64, required=False)
    if version is not None and not VERSION_RE.fullmatch(version):
        raise refuse("version", "expected a version like 0.1.0")
    delete_release = bool(body_bool(req.body, "delete_release", required=False, default=False))
    job = server.publishing.start_remove(
        req.params["handle"], req.params["app"], version=version, delete_release=delete_release,
    )
    return Reply(202, {"job": job.to_dict()})


ROUTES: list[Route] = [
    Route("POST", rf"{_PUBLISH}/check", _check),
    Route("POST", rf"{_PUBLISH}/description", _description),
    Route("POST", _PUBLISH, _publish),
    Route("POST", rf"{_APP}/make-public", _make_public),
    Route("POST", rf"{_APP}/remove", _remove),
]
CAPABILITIES: tuple[str, ...] = ("publish", "publish_owner")

"""Clips saved on this computer: the list, one clip, posted or not, delete, and the files' bytes.

The video and the poster are read by the desktop shell, never by a page.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from monorobot.serve.api import API_VERSION, ApiError
from monorobot.serve.body import ID_PATTERN, refuse
from monorobot.serve.ranges import file_reply
from monorobot.serve.request import Request, Route

if TYPE_CHECKING:
    from monorobot.serve.server import EngineServer

# The largest integer a JSON number holds exactly.
MAX_MS = 2**53 - 1
_ID_RE = re.compile(ID_PATTERN)
_CLIP = rf"/{API_VERSION}/clips/(?P<id>{ID_PATTERN})"


def _list(server: EngineServer, _req: Request) -> Any:
    return {"clips": server.clips.list()}


def _get(server: EngineServer, req: Request) -> Any:
    return {"clip": server.clips.get(req.params["id"])}


def posted_field(body: dict[str, Any]) -> dict[str, Any] | None:
    expected = "expected an object or null"
    if "posted" not in body:
        raise refuse("posted", expected)
    value = body["posted"]
    if value is None:
        return None
    if not isinstance(value, dict):
        raise refuse("posted", expected)
    server_clip_id = value.get("server_clip_id")
    if not isinstance(server_clip_id, str) or not _ID_RE.fullmatch(server_clip_id):
        raise refuse("posted.server_clip_id", "expected an id (letters, digits, _ and -, at most 64)")
    at = value.get("at")
    if isinstance(at, bool) or not isinstance(at, int) or not 0 <= at <= MAX_MS:
        raise refuse("posted.at", "expected a time in milliseconds")
    return {"server_clip_id": server_clip_id, "at": at}


def _patch(server: EngineServer, req: Request) -> Any:
    return {"clip": server.clips.set_posted(req.params["id"], posted_field(req.body))}


def _delete(server: EngineServer, req: Request) -> Any:
    return {"removed": server.clips.remove(req.params["id"])}


def _file_gone(clip_id: str, what: str) -> ApiError:
    return ApiError(404, "not_found", f"This clip's {what} is gone.", f"clip {clip_id}'s {what} can't be read")


def _video(server: EngineServer, req: Request) -> Any:
    clip_id = req.params["id"]
    path = server.clips.video_file(clip_id)
    return file_reply(path, "video/mp4", req.range, missing=lambda: _file_gone(clip_id, "video"))


def _poster(server: EngineServer, req: Request) -> Any:
    clip_id = req.params["id"]
    path = server.clips.poster_file(clip_id)
    return file_reply(path, "image/jpeg", req.range, missing=lambda: _file_gone(clip_id, "poster"))


ROUTES: list[Route] = [
    Route("GET", rf"/{API_VERSION}/clips", _list),
    Route("GET", _CLIP, _get),
    Route("PATCH", _CLIP, _patch),
    Route("DELETE", _CLIP, _delete),
    Route("GET", rf"{_CLIP}/video\.mp4", _video),
    Route("GET", rf"{_CLIP}/poster\.jpg", _poster),
]
CAPABILITIES: tuple[str, ...] = ("clips",)

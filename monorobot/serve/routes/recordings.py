"""Run recordings: the list, one recording, its stills and parts, saving from it, delete.

A part's ``Range`` gets its slice of the cached cut, at most 50 MiB an answer.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from monorobot.serve.api import API_VERSION, ApiError
from monorobot.serve.body import ID_PATTERN, body_enum, body_int, refuse
from monorobot.serve.ranges import file_reply
from monorobot.serve.recordings import PART_MOST
from monorobot.serve.request import BinaryReply, Reply, Request, Route

if TYPE_CHECKING:
    from monorobot.serve.server import EngineServer

# Ten digits, as the desktop shell's media scheme passes them.
MAX_MS = 9_999_999_999
_NUMBER_RE = re.compile(r"[0-9]{1,10}")
_RECORDING = rf"/{API_VERSION}/recordings/(?P<run_id>{ID_PATTERN})"


def _number(text: str, what: str) -> int:
    if not _NUMBER_RE.fullmatch(text):
        raise ApiError(400, "bad_request", "Bad request.", f"{what} must be a whole number, not {text[:20]!r}")
    return int(text)


def _list(server: EngineServer, _req: Request) -> Any:
    return {"recordings": server.recordings.list()}


def _get(server: EngineServer, req: Request) -> Any:
    return {"recording": server.recordings.get(req.params["run_id"])}


def _delete(server: EngineServer, req: Request) -> Any:
    return {"removed": server.recordings.remove(req.params["run_id"])}


def _still(server: EngineServer, req: Request) -> Any:
    second = _number(req.params["s"], "the second")
    data = server.recordings.still(req.params["run_id"], second)
    return BinaryReply(200, "image/jpeg", data)


def _part(server: EngineServer, req: Request) -> Any:
    run_id = req.params["run_id"]
    from_ms = _number(req.params["from_ms"], "from_ms")
    to_ms = _number(req.params["to_ms"], "to_ms")
    # No ``bytes=`` range: the part is read whole, as ``ranges.parse_range`` answers it.
    whole = not (req.range or "").strip().lower().startswith("bytes=")

    def gone() -> ApiError:
        return ApiError(404, "not_found", "Not found.", f"recording {run_id}'s part is gone")

    with server.recordings.part(run_id, from_ms, to_ms, whole_most=PART_MOST if whole else None) as path:
        return file_reply(path, "video/mp4", req.range, most=PART_MOST, missing=gone)


def _clip(server: EngineServer, req: Request) -> Any:
    kind = body_enum(req.body, "kind", ("part", "summary"))
    from_ms = to_ms = None
    if kind == "part":
        from_ms = body_int(req.body, "from_ms", min=0, max=MAX_MS)
        to_ms = body_int(req.body, "to_ms", min=0, max=MAX_MS)
        assert from_ms is not None and to_ms is not None
        if to_ms <= from_ms:
            raise refuse("to_ms", "expected a time after from_ms")
    job = server.recordings.start_clip(req.params["run_id"], str(kind), from_ms, to_ms)
    return Reply(202, {"job": job.to_dict()})


ROUTES: list[Route] = [
    Route("GET", rf"/{API_VERSION}/recordings", _list),
    Route("GET", _RECORDING, _get),
    Route("DELETE", _RECORDING, _delete),
    Route("POST", rf"{_RECORDING}/clip", _clip),
    Route("GET", rf"{_RECORDING}/still/(?P<s>[^/]+)\.jpg", _still),
    Route("GET", rf"{_RECORDING}/part/(?P<from_ms>[^/]*)-(?P<to_ms>[^/-]*)\.mp4", _part),
]
CAPABILITIES: tuple[str, ...] = ("recordings",)

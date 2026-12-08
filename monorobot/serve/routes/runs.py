"""Runs: start an app on a robot, and read this serve's runs, their logs and the run history."""

from __future__ import annotations

import unicodedata
from typing import TYPE_CHECKING, Any

from monorobot import redact
from monorobot.serve.api import API_VERSION, ApiError
from monorobot.serve.body import ID_PATTERN, body_dict, body_id, body_int, body_str, query_flag, query_text
from monorobot.serve.clips import BUFFER_S, MAX_SECONDS, MIN_SECONDS
from monorobot.serve.request import Reply, Request, Route
from monorobot.serve.run_streams import TAIL_DEFAULT, TAIL_MAX
from monorobot.serve.runs import HISTORY_DEFAULT, HISTORY_MAX

if TYPE_CHECKING:
    from monorobot.serve.server import EngineServer

MAX_APP = 64
MAX_CAMERA = 64
MAX_INPUT_CHARS = 2000
# The kinds of message the route takes now; "speech" is kept for the window's voice.
INPUT_KINDS_TAKEN = ("text",)


def register_key_values(body: Any) -> None:
    """Blank every ``keys.<slot>.value`` out of every log from now on, whatever else is wrong with the body."""
    keys = body.get("keys") if isinstance(body, dict) else None
    if not isinstance(keys, dict):
        return
    for entry in keys.values():
        value = entry.get("value") if isinstance(entry, dict) else None
        if isinstance(value, str):
            redact.register(value)
            redact.register(value.strip())


def _start(server: EngineServer, req: Request) -> Any:
    register_key_values(req.body)
    app = body_str(req.body, "app", max_len=MAX_APP) or ""
    robot_id = body_id(req.body, "robot_id") or ""
    also = body_dict(req.body, "also", required=False)
    cameras = body_dict(req.body, "cameras", required=False)
    record_camera = body_str(req.body, "record_camera", max_len=MAX_CAMERA, required=False)
    keys = body_dict(req.body, "keys", required=False)
    return {"run": server.runs.start_run(app, robot_id, also, cameras=cameras, record_camera=record_camera,
                                         keys=keys)}


def _list(server: EngineServer, req: Request) -> Any:
    return {"runs": server.runs.list(active=query_flag(req.query, "active"))}


def _count(query: dict[str, str], key: str, *, default: int, most: int) -> int:
    text = query.get(key, "")
    if text == "":
        return default
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value < 1 or len(text) > 9:
        raise ApiError(400, "bad_request", "Bad request.", f"{key} must be a whole number from 1 to {most}")
    return min(value, most)


def _history(server: EngineServer, req: Request) -> Any:
    robot_id = query_text(req.query, "robot_id") or None
    app = query_text(req.query, "app") or None
    limit = _count(req.query, "limit", default=HISTORY_DEFAULT, most=HISTORY_MAX)
    return {"runs": server.runs.history(robot_id=robot_id, app=app, limit=limit)}


def _get(server: EngineServer, req: Request) -> Any:
    return {"run": server.runs.get(req.params["id"])}


def _log(server: EngineServer, req: Request) -> Any:
    tail = _count(req.query, "tail", default=TAIL_DEFAULT, most=TAIL_MAX)
    return server.run_streams.log_tail(req.params["id"], tail)


def _clip(server: EngineServer, req: Request) -> Any:
    seconds = body_int(req.body, "seconds", min=MIN_SECONDS, max=MAX_SECONDS, required=False, default=BUFFER_S)
    camera = body_str(req.body, "camera", max_len=MAX_CAMERA, required=False)
    job = server.clips.start_clip(req.params["id"], seconds=seconds or BUFFER_S, camera=camera)
    return Reply(202, {"job": job.to_dict()})


def input_text(body: Any) -> str:
    """The message's text: trimmed, tabs and newlines made spaces, 1 to 2,000 characters, no other control character."""
    if not isinstance(body, dict):
        raise ApiError(400, "bad_request", "Bad request.", "the body must be a JSON object")
    raw = body.get("text")
    if not isinstance(raw, str):
        raise ApiError(400, "bad_request", "Bad request.", "text must be a string")
    if any(unicodedata.category(ch) == "Cc" and ch not in "\n\t" for ch in raw):
        raise ApiError(400, "bad_request", "Bad request.", "text holds a control character")
    text = raw.replace("\n", " ").replace("\t", " ").strip()
    if not text:
        raise ApiError(400, "bad_request", "Bad request.", "text is empty")
    if len(text) > MAX_INPUT_CHARS:
        raise ApiError(400, "bad_request", "Bad request.", f"text is longer than {MAX_INPUT_CHARS} characters")
    return text


def _input(server: EngineServer, req: Request) -> Any:
    text = input_text(req.body)
    kind = req.body.get("kind", "text")
    if kind not in INPUT_KINDS_TAKEN:
        raise ApiError(400, "bad_request", "Bad request.", 'kind must be "text"')
    return server.runs.send_input(req.params["id"], text, kind)


ROUTES: list[Route] = [
    Route("POST", rf"/{API_VERSION}/runs", _start),
    Route("GET", rf"/{API_VERSION}/runs", _list),
    # Before /runs/{id}, which would match it.
    Route("GET", rf"/{API_VERSION}/runs/history", _history),
    Route("GET", rf"/{API_VERSION}/runs/(?P<id>{ID_PATTERN})", _get),
    Route("GET", rf"/{API_VERSION}/runs/(?P<id>{ID_PATTERN})/log", _log),
    Route("POST", rf"/{API_VERSION}/runs/(?P<id>{ID_PATTERN})/clip", _clip),
    Route("POST", rf"/{API_VERSION}/runs/(?P<id>{ID_PATTERN})/input", _input),
]
CAPABILITIES: tuple[str, ...] = ("runs", "api_keys", "run_input")

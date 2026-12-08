"""Routes for video: the codec's state, both switches, and getting the codec again."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from monorobot.serve.api import API_VERSION
from monorobot.serve.body import body_bool, refuse
from monorobot.serve.request import Reply, Request, Route

if TYPE_CHECKING:
    from monorobot.serve.server import EngineServer


def _get(server: EngineServer, _req: Request) -> Any:
    return server.video.video()


def _patch(server: EngineServer, req: Request) -> Any:
    record_runs = body_bool(req.body, "record_runs", required=False)
    codec_enabled = body_bool(req.body, "codec_enabled", required=False)
    if record_runs is None and codec_enabled is None:
        raise refuse("record_runs", "expected record_runs or codec_enabled, true or false")
    return server.video.patch(record_runs=record_runs, codec_enabled=codec_enabled)


def _codec(server: EngineServer, _req: Request) -> Any:
    return Reply(202, {"job": server.video.start_job().to_dict()})


ROUTES: list[Route] = [
    Route("GET", rf"/{API_VERSION}/video", _get),
    Route("PATCH", rf"/{API_VERSION}/video", _patch),
    Route("POST", rf"/{API_VERSION}/video/codec", _codec),
]
CAPABILITIES: tuple[str, ...] = ("video",)

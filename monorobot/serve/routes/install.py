"""Install routes: the install sheet's preview, and the install and update jobs."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from monorobot.serve.api import API_VERSION
from monorobot.serve.body import body_bool, body_str
from monorobot.serve.install import preview, start_install, start_update
from monorobot.serve.request import Reply, Request, Route

if TYPE_CHECKING:
    from monorobot.serve.server import EngineServer

MAX_DIGEST = 128


def _get_preview(server: EngineServer, req: Request) -> Any:
    return preview(
        server, req.params["handle"], req.params["app"],
        version=req.query.get("version") or None, robot_id=req.query.get("robot_id") or None,
    )


def _install(server: EngineServer, req: Request) -> Any:
    job = start_install(
        server,
        ref=body_str(req.body, "ref", max_len=200) or "",
        version=body_str(req.body, "version", max_len=64, required=False),
        robot_id=body_str(req.body, "robot_id", max_len=200, required=False),
        replace=bool(body_bool(req.body, "replace", required=False, default=False)),
        accepted=body_str(req.body, "accepted", max_len=MAX_DIGEST, required=False),
    )
    return Reply(202, {"job": job.to_dict()})


def _update(server: EngineServer, req: Request) -> Any:
    accepted = body_str(req.body, "accepted", max_len=MAX_DIGEST, required=False)
    return Reply(202, {"job": start_update(server, req.params["name"], accepted=accepted).to_dict()})


ROUTES: list[Route] = [
    Route("GET", rf"/{API_VERSION}/catalog/(?P<handle>[^/]+)/(?P<app>[^/]+)/preview", _get_preview),
    Route("POST", rf"/{API_VERSION}/apps/install", _install),
    Route("POST", rf"/{API_VERSION}/apps/(?P<name>[^/]+)/update", _update),
]
CAPABILITIES: tuple[str, ...] = ("install",)

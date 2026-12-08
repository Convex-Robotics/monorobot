"""Routes that stop runs, shut serve down, and keep a robot holding.

A Stop is never refused for its ``source``: a missing or unknown one still stops, recorded as ``stop_button``.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from monorobot.serve.api import API_VERSION
from monorobot.serve.body import ID_PATTERN, body_id
from monorobot.serve.request import Request, Route
from monorobot.serve.runs import STOPPED_BY

if TYPE_CHECKING:
    from monorobot.serve.server import EngineServer

log = logging.getLogger("monorobot.serve")

DEFAULT_SOURCE = "stop_button"


def stop_source(body: dict[str, Any]) -> str:
    source = body.get("source")
    if isinstance(source, str) and source in STOPPED_BY:
        return source
    if source is not None:
        log.warning("a Stop came with the source %r, which serve doesn't know; recorded as %s",
                    str(source)[:40], DEFAULT_SOURCE)
    return DEFAULT_SOURCE


def _stop_run(server: EngineServer, req: Request) -> Any:
    return {"run": server.stops.stop_run(req.params["id"], stop_source(req.body))}


def _stop(server: EngineServer, req: Request) -> Any:
    robot_id = body_id(req.body, "robot_id", required=False)
    return server.stops.stop(robot_id, stop_source(req.body))


def _shutdown(server: EngineServer, _req: Request) -> Any:
    answer = server.stops.shutdown()
    server.request_exit("POST /v0/shutdown")
    return answer


def _keep_holding(server: EngineServer, req: Request) -> Any:
    return {"robot": server.robots.keep_holding(req.params["id"])}


ROUTES: list[Route] = [
    Route("POST", rf"/{API_VERSION}/runs/(?P<id>{ID_PATTERN})/stop", _stop_run, shell_only=True),
    Route("POST", rf"/{API_VERSION}/stop", _stop, shell_only=True),
    Route("POST", rf"/{API_VERSION}/shutdown", _shutdown, shell_only=True),
    Route("POST", rf"/{API_VERSION}/robots/(?P<id>{ID_PATTERN})/keep-holding", _keep_holding),
]
CAPABILITIES: tuple[str, ...] = ("stop", "shutdown")

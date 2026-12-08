"""Routes for simulated robots: unplug or plug a simulated arm, or cut its motors' power."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from monorobot.serve.api import API_VERSION
from monorobot.serve.body import ID_PATTERN, body_enum
from monorobot.serve.request import Request, Route
from monorobot.serve.sim import EVENTS

if TYPE_CHECKING:
    from monorobot.serve.server import EngineServer


def _simulate(server: EngineServer, req: Request) -> Any:
    event = body_enum(req.body, "event", EVENTS) or ""
    return {"robot": server.sim.simulate(req.params["id"], event)}


ROUTES: list[Route] = [
    Route("POST", rf"/{API_VERSION}/robots/(?P<id>{ID_PATTERN})/simulate", _simulate),
]
CAPABILITIES: tuple[str, ...] = ("sim",)

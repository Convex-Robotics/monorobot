"""Robot drivers: the list, and getting one ready on this computer."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from monorobot.serve.api import API_VERSION
from monorobot.serve.request import Request, Route

if TYPE_CHECKING:
    from monorobot.serve.server import EngineServer


def _list(server: EngineServer, _req: Request) -> Any:
    return server.drivers.list()


def _prepare(server: EngineServer, req: Request) -> Any:
    return server.drivers.prepare(req.params["family"])


ROUTES: list[Route] = [
    Route("GET", rf"/{API_VERSION}/drivers", _list),
    Route("POST", rf"/{API_VERSION}/drivers/(?P<family>[^/]+)/prepare", _prepare),
]
CAPABILITIES: tuple[str, ...] = ("drivers",)

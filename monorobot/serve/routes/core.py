"""Health, the store catalog, its store images and the events stream."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from monorobot.serve.api import API_VERSION, health
from monorobot.serve.body import query_flag, query_text
from monorobot.serve.request import Request, Route

if TYPE_CHECKING:
    from monorobot.serve.server import EngineServer

EVENTS_PATH = f"/{API_VERSION}/events"


def _get_health(server: EngineServer, _req: Request) -> Any:
    return health(boot=server.bus.boot, capabilities=server.live_capabilities(), shell_key=server.shell_key is not None)


def _get_catalog(server: EngineServer, req: Request) -> Any:
    robot = query_text(req.query, "robot") or None
    return server.catalog.search(
        query=query_text(req.query, "q"), robot=robot, refresh=query_flag(req.query, "refresh"),
    )


def _get_catalog_app(server: EngineServer, req: Request) -> Any:
    return server.catalog.app(req.params["handle"], req.params["app"], refresh=query_flag(req.query, "refresh"))


def _get_media(server: EngineServer, req: Request) -> Any:
    version = query_text(req.query, "version", max_len=64) or None
    return server.media.image(req.params["handle"], req.params["app"], req.params["asset"], version=version)


ROUTES: list[Route] = [
    Route("GET", rf"/{API_VERSION}/health", _get_health),
    Route("GET", rf"/{API_VERSION}/catalog", _get_catalog),
    Route("GET", rf"/{API_VERSION}/catalog/(?P<handle>[^/]+)/(?P<app>[^/]+)", _get_catalog_app),
    Route("GET", rf"/{API_VERSION}/catalog/(?P<handle>[^/]+)/(?P<app>[^/]+)/media/(?P<asset>[^/]+)", _get_media),
    Route("GET", EVENTS_PATH, None),
]
CAPABILITIES: tuple[str, ...] = ("catalog",)

"""Installed apps: the list, the updates, the rollback, uninstall and env jobs, and remix."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from monorobot.packaging.remix import remix_app
from monorobot.serve.api import API_VERSION
from monorobot.serve.apps import list_apps, start_env, start_rollback, start_uninstall, updates
from monorobot.serve.body import body_path, body_str, query_flag
from monorobot.serve.request import Reply, Request, Route

if TYPE_CHECKING:
    from monorobot.serve.server import EngineServer


def _get_apps(server: EngineServer, _req: Request) -> Any:
    return list_apps(server)


def _get_updates(server: EngineServer, req: Request) -> Any:
    return updates(server, refresh=query_flag(req.query, "refresh"))


def _rollback(server: EngineServer, req: Request) -> Any:
    return Reply(202, {"job": start_rollback(server, req.params["name"]).to_dict()})


def _uninstall(server: EngineServer, req: Request) -> Any:
    return Reply(202, {"job": start_uninstall(server, req.params["name"]).to_dict()})


def _env(server: EngineServer, req: Request) -> Any:
    return Reply(202, {"job": start_env(server, req.params["name"]).to_dict()})


def _remix(server: EngineServer, req: Request) -> Any:
    """Refused while a job installs, updates, rolls back or removes the app, so the copy is of one version."""
    name = req.params["name"]
    new_name = body_str(req.body, "new_name") or ""
    folder = body_path(req.body, "folder", code="bad_folder")
    server.jobs.ensure_free(f"app:{name}")
    return remix_app(name, folder, new_name).to_dict()


ROUTES: list[Route] = [
    Route("GET", rf"/{API_VERSION}/apps", _get_apps),
    Route("GET", rf"/{API_VERSION}/apps/updates", _get_updates),
    Route("POST", rf"/{API_VERSION}/apps/(?P<name>[^/]+)/rollback", _rollback),
    Route("DELETE", rf"/{API_VERSION}/apps/(?P<name>[^/]+)", _uninstall),
    Route("POST", rf"/{API_VERSION}/apps/(?P<name>[^/]+)/env", _env),
    Route("POST", rf"/{API_VERSION}/apps/(?P<name>[^/]+)/remix", _remix),
]
CAPABILITIES: tuple[str, ...] = ("apps", "envs", "remix")

"""Job routes: list, read (with the log), confirm and cancel."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from monorobot.serve.api import API_VERSION
from monorobot.serve.body import ID_PATTERN, body_bool, body_str, query_flag
from monorobot.serve.request import Request, Route

if TYPE_CHECKING:
    from monorobot.serve.server import EngineServer

_JOB = rf"/{API_VERSION}/jobs/(?P<id>{ID_PATTERN})"


def _list_jobs(server: EngineServer, req: Request) -> Any:
    return {"jobs": server.jobs.list_jobs(active=query_flag(req.query, "active"))}


def _get_job(server: EngineServer, req: Request) -> Any:
    job_id = req.params["id"]
    with_log = query_flag(req.query, "log")
    out: dict[str, Any] = {"job": server.jobs.get(job_id).to_dict()}
    if with_log:
        out["log"] = server.jobs.log_lines(job_id)
    return out


def _confirm_job(server: EngineServer, req: Request) -> Any:
    accept = bool(body_bool(req.body, "accept"))
    confirmation_id = body_str(req.body, "confirmation_id", max_len=32, required=accept)
    return {"job": server.jobs.confirm(req.params["id"], accept=accept, confirmation_id=confirmation_id)}


def _cancel_job(server: EngineServer, req: Request) -> Any:
    return {"job": server.jobs.cancel(req.params["id"])}


ROUTES: list[Route] = [
    Route("GET", rf"/{API_VERSION}/jobs", _list_jobs),
    Route("GET", _JOB, _get_job),
    Route("POST", rf"{_JOB}/confirm", _confirm_job),
    Route("POST", rf"{_JOB}/cancel", _cancel_job),
]
CAPABILITIES: tuple[str, ...] = ("jobs",)

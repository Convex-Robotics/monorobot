"""What a route handler gets and gives back: ``Request`` in, a payload, ``Reply`` or ``BinaryReply`` out.

``read_body`` runs after the Host, Origin and token checks, so nothing from a refused client is ever read.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler
from typing import TYPE_CHECKING, Any

from monorobot.serve.api import ApiError

if TYPE_CHECKING:
    from monorobot.serve.server import EngineServer

MAX_BODY = 64 * 1024
# GET and OPTIONS bodies are never read: the answer goes out and the connection closes.
BODY_METHODS = frozenset({"POST", "PATCH", "PUT", "DELETE"})
METHOD_ORDER = ("GET", "POST", "PUT", "PATCH", "DELETE")

_CONTENT_LENGTH_RE = re.compile(r"[0-9]{1,18}")


@dataclass(frozen=True)
class Request:
    params: dict[str, str]
    query: dict[str, str]       # the first value of each query key
    body: dict[str, Any]
    # The gate already refused an origin that isn't allowed. A route a page must never reach refuses any origin.
    origin: str | None = None
    range: str | None = None


@dataclass(frozen=True)
class Reply:
    status: int
    payload: Any


@dataclass(frozen=True)
class BinaryReply:
    """``body`` as bytes is sent with its ``Content-Length``. An iterator is streamed one chunk at a time.

    The iterator is asked for its first chunk before anything is sent, so an ``ApiError`` raised there is
    still answered as JSON.
    """
    status: int
    content_type: str
    body: bytes | Iterator[bytes]
    headers: tuple[tuple[str, str], ...] = ()
    length: int | None = None


Handler = Callable[["EngineServer", Request], Any]


@dataclass(frozen=True)
class Route:
    """``path`` is a regex matched against the whole path; named groups become ``req.params``.

    ``handler`` None is the events WebSocket. ``shell_only``: only the desktop shell may call it.
    """
    method: str
    path: str
    handler: Handler | None
    shell_only: bool = False
    pattern: re.Pattern[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "pattern", re.compile(self.path))

    def match(self, path: str) -> dict[str, str] | None:
        found = self.pattern.fullmatch(path)
        return None if found is None else found.groupdict()


def methods_of(routes: list[Route]) -> list[str]:
    present = {r.method for r in routes}
    return [m for m in METHOD_ORDER if m in present] + sorted(present - set(METHOD_ORDER))


def _bad(status: int, detail: str, *, code: str = "bad_request", message: str = "Bad request.") -> ApiError:
    return ApiError(status, code, message, detail)


def read_body(handler: BaseHTTPRequestHandler) -> dict[str, Any]:
    """A refusal that leaves body bytes unread closes the connection, so they are never read as the next request."""
    headers = handler.headers
    if headers.get("Transfer-Encoding") is not None:
        handler.close_connection = True
        raise _bad(411, "send the body with Content-Length, not Transfer-Encoding")
    lengths = headers.get_all("Content-Length") or []
    if not lengths:
        return {}
    text = lengths[0].strip()
    if len(lengths) > 1 or not _CONTENT_LENGTH_RE.fullmatch(text):
        handler.close_connection = True
        raise _bad(400, "Content-Length must be one number")
    length = int(text)
    if length == 0:
        return {}
    if length > MAX_BODY:
        handler.close_connection = True
        raise _bad(413, f"the body is over {MAX_BODY} bytes", code="too_large", message="That request is too large.")
    if getattr(handler, "continue_pending", False):
        # The client asked before sending (Expect: 100-continue). Every check passed, so invite the body now.
        handler.continue_pending = False   # type: ignore[attr-defined]
        handler.send_response_only(100)
        handler.end_headers()
    try:
        raw = handler.rfile.read(length)
    except OSError as exc:
        handler.close_connection = True
        raise _bad(400, f"the body did not arrive: {exc}") from exc
    if len(raw) < length:
        handler.close_connection = True
        raise _bad(400, f"the body ended after {len(raw)} of {length} bytes")
    if headers.get_content_type() != "application/json":
        raise _bad(415, "send the body as Content-Type: application/json")
    try:
        decoded = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise _bad(400, f"the body is not UTF-8: {exc.reason} at byte {exc.start}") from exc
    try:
        value = json.loads(decoded)
    except (ValueError, RecursionError) as exc:
        raise _bad(400, f"the body is not JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise _bad(400, f"the body must be a JSON object, not {_json_type(value)}")
    return value


def _json_type(value: Any) -> str:
    if isinstance(value, list):
        return "an array"
    if isinstance(value, str):
        return "a string"
    if isinstance(value, bool):
        return "a boolean"
    if value is None:
        return "null"
    return "a number"


__all__ = [
    "BODY_METHODS",
    "MAX_BODY",
    "METHOD_ORDER",
    "BinaryReply",
    "Handler",
    "Reply",
    "Request",
    "Route",
    "methods_of",
    "read_body",
]

"""A stand-in OpenRouter on 127.0.0.1, so an app tests its model calls with no network and no key.

``StandIn`` answers the calls ``monorobot.sdk.models.ModelClient`` makes, in OpenRouter's shapes:

- ``GET /api/v1/key``: ``{"data": key_info}``.
- ``POST /api/v1/chat/completions``: the answer in ``choices[0].message.content``, ``usage`` with tokens and
  ``cost``. With a ``response_format`` schema, a small answer that fits it. To Moondream's ``/point`` and
  ``/detect``, a point or a box in the middle of the picture.
- ``POST /api/alpha/decisions``: ``{"answers": {name: ...}}``, a ``noul`` as ``{"type": "noul", "noul": p}`` and a
  ``choice`` as ``{"type": "choice", "choice": option, "probabilities": {...}, "confidence": c}`` (OpenRouter's
  shape, measured 2026-11-11).
- ``POST /api/v1/audio/transcriptions``: ``{"text": ..., "usage": {"seconds": ..., "cost": ...}}``.

What it answers comes from ``script`` (replies in order, see ``Reply``: a body, a status, a delay or a dropped
connection), else from ``policy(call) -> Reply | dict | None``, else the defaults above. A model in ``down``
answers 503; one in ``no_schema`` refuses a ``response_format`` as OpenRouter does when no provider takes it.

    with StandIn() as standin:
        standin.script.append(Reply.content('{"say": "hello"}'))
        client = ModelClient("sk-or-v1-test", base_url=standin.url)
        ...
        assert standin.calls[0].path == "/api/v1/chat/completions"

``calls`` records every request; the ``Authorization`` header is blanked, so no key is ever kept here.
"""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

TOKENS_IN, TOKENS_OUT = 1200, 300
DEFAULT_COST = 0.0002
BLANKED = "(blanked)"
NO_SCHEMA_WORDS = "No endpoints found that support the requested parameters: response_format"
DOWN_WORDS = "The model's providers are all down right now"


@dataclass(frozen=True)
class Call:
    """One request the stand-in received."""

    method: str
    path: str
    headers: dict[str, str]          # lowercase names; ``authorization`` blanked
    body: Any
    key_matched: bool | None         # whether the bearer key was the one ``StandIn(key=)`` expects; None if none set
    at: float

    @property
    def model(self) -> str | None:
        return self.body.get("model") if isinstance(self.body, dict) else None


@dataclass
class Reply:
    """One scripted reply.

    ``body``: the JSON (a dict) or bytes to answer with; None answers as the defaults do. ``status``: the HTTP
    status. ``delay_s``: wait this long first. ``drop``: ``"before"`` closes the connection with no answer,
    ``"mid"`` sends the headers and half the body, then closes it. ``drip_s``: send the body 16 bytes at a time,
    this long apart.
    """

    body: Any = None
    status: int = 200
    delay_s: float = 0.0
    drop: str | None = None
    drip_s: float = 0.0
    headers: dict[str, str] = field(default_factory=dict)

    @classmethod
    def content(cls, text: str, *, model: str | None = None, cost: float | None = DEFAULT_COST,
                usage: bool = True, **kw: Any) -> Reply:
        """A chat completion whose answer is ``text``. ``cost=None`` leaves ``usage.cost`` out; ``usage=False``
        leaves ``usage`` out."""
        return cls(body=chat_body(text, model=model or "stand-in/model", cost=cost, usage=usage), **kw)

    @classmethod
    def json(cls, data: Any, **kw: Any) -> Reply:
        """A chat completion whose answer is ``data`` written as JSON."""
        return cls.content(json.dumps(data), **kw)

    @classmethod
    def error(cls, status: int, message: str = "", **kw: Any) -> Reply:
        """An error answer, as OpenRouter writes one."""
        return cls(body={"error": {"code": status, "message": message or f"error {status}"}}, status=status, **kw)

    @classmethod
    def decisions(cls, answers: Mapping[str, Any], *, cost: float | None = None, **kw: Any) -> Reply:
        body: dict[str, Any] = {"answers": dict(answers), "model": "typesafe/jev-1.14"}
        if cost is not None:
            body["usage"] = {"cost": cost}
        return cls(body=body, **kw)

    @classmethod
    def transcript(cls, text: str, *, seconds: float = 2.0, cost: float | None = 0.0004, **kw: Any) -> Reply:
        usage: dict[str, Any] = {"seconds": seconds}
        if cost is not None:
            usage["cost"] = cost
        return cls(body={"text": text, "usage": usage}, **kw)


def chat_body(text: str, *, model: str, cost: float | None = DEFAULT_COST, usage: bool = True) -> dict[str, Any]:
    body: dict[str, Any] = {
        "id": "gen-standin", "object": "chat.completion", "created": int(time.time()), "model": model,
        "provider": "Stand-in",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                     "finish_reason": "stop", "native_finish_reason": "end_turn"}],
    }
    if usage:
        body["usage"] = {"prompt_tokens": TOKENS_IN, "completion_tokens": TOKENS_OUT,
                         "total_tokens": TOKENS_IN + TOKENS_OUT}
        if cost is not None:
            body["usage"]["cost"] = cost
    return body


def example_of(schema: Any) -> Any:
    """A small value that fits a JSON schema: the first of an enum, the lowest number, empty lists, short words."""
    if not isinstance(schema, Mapping):
        return None
    if "enum" in schema and schema["enum"]:
        return schema["enum"][0]
    kind = schema.get("type")
    if isinstance(kind, list):
        kind = next((k for k in kind if k != "null"), kind[0] if kind else None)
    if kind == "object":
        props = schema.get("properties") or {}
        return {name: example_of(props[name]) for name in props}
    if kind == "array":
        return [example_of(schema.get("items"))] * int(schema.get("minItems", 0))
    if kind == "string":
        return "ok"[: schema.get("maxLength", 2)]
    if kind in ("number", "integer"):
        low = schema.get("minimum", 0)
        return low if kind == "number" else int(low)
    if kind == "boolean":
        return False
    return None


def _question_answer(question: Mapping[str, Any]) -> dict[str, Any]:
    if question.get("type") == "choice":
        options = list((question.get("criteria") or {}).keys()) or ["none"]
        share = 1.0 / len(options)
        return {"type": "choice", "choice": options[0], "probabilities": {o: share for o in options},
                "confidence": 0.5}
    return {"type": "noul", "noul": 0.5}


class StandIn:
    """The stand-in server. ``url`` is its base address; ``calls`` lists what it received, in order.

    ``key``: when set, a call whose bearer key is another answers 401. ``key_info``: what ``GET /api/v1/key``
    says. ``cost``: ``usage.cost`` of default answers (None leaves it out).
    """

    def __init__(self, *, key: str | None = None, key_info: Mapping[str, Any] | None = None,
                 cost: float | None = DEFAULT_COST,
                 policy: Callable[[Call], Reply | dict[str, Any] | None] | None = None) -> None:
        self.calls: list[Call] = []
        self.script: deque[Reply] = deque()
        self.policy = policy
        self.key = key
        self.key_info: dict[str, Any] = dict(key_info or {"label": "stand-in", "limit": 5.0, "usage": 0.25,
                                                          "limit_remaining": 4.75, "is_free_tier": False})
        self.cost = cost
        self.down: set[str] = set()
        self.no_schema: set[str] = set()
        self._release = threading.Event()
        self._lock = threading.Lock()
        standin = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args: Any) -> None:
                pass

            def do_GET(self) -> None:  # noqa: N802
                standin._handle(self, None)

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                try:
                    body = json.loads(raw) if raw else None
                except ValueError:
                    body = raw.decode("utf-8", "replace")
                standin._handle(self, body)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.02},
                                       name="standin-openrouter", daemon=True)
        self.thread.start()

    @property
    def url(self) -> str:
        """The base address to give ``ModelClient(base_url=...)``."""
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def calls_to(self, path: str) -> list[Call]:
        return [call for call in self.calls if call.path == path]

    def close(self) -> None:
        self._release.set()
        self.server.shutdown()
        self.server.server_close()

    def __enter__(self) -> StandIn:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # ------------------------------------------------------------------ answering

    def _handle(self, handler: BaseHTTPRequestHandler, body: Any) -> None:
        headers = {k.lower(): v for k, v in handler.headers.items()}
        auth = headers.get("authorization", "")
        matched = None if self.key is None else auth == f"Bearer {self.key}"
        if "authorization" in headers:
            headers["authorization"] = BLANKED
        call = Call(method=handler.command, path=handler.path, headers=headers, body=body, key_matched=matched,
                    at=time.monotonic())
        with self._lock:
            self.calls.append(call)
            reply = self.script.popleft() if self.script else None
        if reply is None and self.policy is not None:
            made = self.policy(call)
            reply = made if isinstance(made, Reply) or made is None else Reply(body=made)
        if reply is not None and reply.delay_s and self._release.wait(reply.delay_s):
            return
        if matched is False:
            return self._send(handler, Reply.error(401, "No auth credentials found"))
        if reply is not None and reply.drop == "before":
            handler.close_connection = True
            return
        if reply is None or reply.body is None:
            status, payload = self._default(call)
            reply = Reply(body=payload, status=status if reply is None or reply.status == 200 else reply.status,
                          drop=reply.drop if reply else None, drip_s=reply.drip_s if reply else 0.0,
                          headers=reply.headers if reply else {})
        self._send(handler, reply)

    def _send(self, handler: BaseHTTPRequestHandler, reply: Reply) -> None:
        raw = reply.body if isinstance(reply.body, bytes) else json.dumps(reply.body).encode("utf-8")
        try:
            handler.send_response(reply.status)
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Content-Length", str(len(raw)))
            for name, value in reply.headers.items():
                handler.send_header(name, value)
            handler.end_headers()
            if reply.drop == "mid":
                handler.wfile.write(raw[: max(1, len(raw) // 2)])
                handler.wfile.flush()
                handler.close_connection = True
                return
            if reply.drip_s:
                for i in range(0, len(raw), 16):
                    if self._release.wait(reply.drip_s):
                        return
                    handler.wfile.write(raw[i:i + 16])
                    handler.wfile.flush()
                return
            handler.wfile.write(raw)
        except OSError:
            handler.close_connection = True

    def _default(self, call: Call) -> tuple[int, Any]:
        body = call.body if isinstance(call.body, dict) else {}
        model = body.get("model")
        if call.method == "GET":
            if call.path == "/api/v1/key":
                return 200, {"data": dict(self.key_info)}
            return 404, {"error": {"code": 404, "message": "Not found"}}
        if model in self.down:
            return 503, {"error": {"code": 503, "message": DOWN_WORDS}}
        if call.path == "/api/v1/chat/completions":
            if "response_format" in body and model in self.no_schema:
                return 404, {"error": {"code": 404, "message": NO_SCHEMA_WORDS}}
            return 200, chat_body(self._chat_text(body), model=model or "stand-in/model", cost=self.cost)
        if call.path == "/api/alpha/decisions":
            questions = body.get("questions") or {}
            answers = {name: _question_answer(q) for name, q in questions.items() if isinstance(q, Mapping)}
            out: dict[str, Any] = {"answers": answers, "model": model}
            if self.cost is not None:
                out["usage"] = {"cost": self.cost}
            return 200, out
        if call.path == "/api/v1/audio/transcriptions":
            usage: dict[str, Any] = {"seconds": 1.0}
            if self.cost is not None:
                usage["cost"] = self.cost
            return 200, {"text": "hello", "usage": usage}
        return 404, {"error": {"code": 404, "message": "Not found"}}

    @staticmethod
    def _chat_text(body: Mapping[str, Any]) -> str:
        fmt = body.get("response_format")
        if isinstance(fmt, Mapping):
            schema = (fmt.get("json_schema") or {}).get("schema")
            return json.dumps(example_of(schema))
        messages = body.get("messages") or []
        user = next((m for m in messages if isinstance(m, Mapping) and m.get("role") == "user"), {})
        content = user.get("content")
        text = content if isinstance(content, str) else next(
            (p.get("text", "") for p in content or [] if isinstance(p, Mapping) and p.get("type") == "text"), "")
        if text.startswith("/point "):
            return json.dumps({"points": [{"x": 0.5, "y": 0.5}]})
        if text.startswith("/detect "):
            return json.dumps({"objects": [{"x_min": 0.4, "y_min": 0.4, "x_max": 0.6, "y_max": 0.6}]})
        return "OK"


__all__ = ["BLANKED", "DEFAULT_COST", "Call", "Reply", "StandIn", "chat_body", "example_of"]

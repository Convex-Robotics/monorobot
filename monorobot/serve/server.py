"""The HTTP server behind ``monorobot serve``: 127.0.0.1 only, one token per launch, strict Host and Origin.

Every request passes the gate (Host, Origin, token) before any routing. No body byte is read before the route
is known.
"""

from __future__ import annotations

import hmac
import json
import logging
import re
import secrets
import select
import socket
import socketserver
import sys
import threading
import time
import urllib.parse
from collections.abc import Callable, Iterable, Iterator
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from monorobot import redact, switches
from monorobot.detect import so101
from monorobot.detect.watcher import UsbWatcher
from monorobot.serve import websocket as ws
from monorobot.serve.account import AccountService
from monorobot.serve.api import API_VERSION, CATALOG_TIMEOUT_S, ApiError, AppsWatcher, CatalogService
from monorobot.serve.app_cameras import AppCamerasService
from monorobot.serve.apps import EnvEvents, ReleaseChecks
from monorobot.serve.calibrate import CalibrationService
from monorobot.serve.cameras import CameraService
from monorobot.serve.clips import ClipService
from monorobot.serve.deps import ServeDeps
from monorobot.serve.drivers import DriversService
from monorobot.serve.errors import api_error_for
from monorobot.serve.events import EventBus, StreamEnded, StreamOverflowed, now_ms
from monorobot.serve.frames import FrameHubs
from monorobot.serve.hold import HoldKeeper
from monorobot.serve.jobs import JobManager
from monorobot.serve.media import MediaService
from monorobot.serve.park import ParkService
from monorobot.serve.publish import PublishService
from monorobot.serve.recordings import RecordingService
from monorobot.serve.request import BODY_METHODS, BinaryReply, Reply, Request, Route, methods_of, read_body
from monorobot.serve.robots import RobotsService
from monorobot.serve.routes import all_capabilities, all_routes
from monorobot.serve.routes.core import EVENTS_PATH
from monorobot.serve.run_streams import RunStreams
from monorobot.serve.runs import RunManager
from monorobot.serve.session import Session
from monorobot.serve.sim import SimService
from monorobot.serve.stop import StopController
from monorobot.serve.topics import parse_filter
from monorobot.serve.video import VideoService

log = logging.getLogger("monorobot.serve")

HOST = "127.0.0.1"
# The origin of a Tauri web view on macOS.
DEFAULT_ORIGINS: tuple[str, ...] = ("tauri://localhost",)
WS_SUBPROTOCOL = f"monorobot.{API_VERSION}"
TOKEN_SUBPROTOCOL_PREFIX = "bearer."
SHELL_KEY_HEADER = "X-Shell-Key"
SHELL_KEY_RE = re.compile(r"[A-Za-z0-9_-]{43}")
MAX_EVENT_STREAMS = 16
MAX_BINARY_STREAMS = 4
MAX_CONNECTIONS = 256
IDLE_TIMEOUT_S = 10
REFUSAL_LOG_WINDOW_S = 60.0
EXIT_DELAY_S = 0.2

_ORIGIN_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://[A-Za-z0-9.-]+(:[0-9]{1,5})?$")
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "tauri.localhost"})


def _printable(text: str | None, limit: int = 120) -> str:
    if text is None:
        return "-"
    clean = "".join(ch if ch.isprintable() else "?" for ch in text[:limit])
    return clean + ("..." if len(text) > limit else "")


def normalize_origin(origin: str) -> str:
    """Wildcards, ``null`` and anything with a path are refused: an allowed origin names one site."""
    text = origin.strip().rstrip("/")
    if not _ORIGIN_RE.fullmatch(text):
        raise ValueError(f"{origin!r} is not an origin (expected scheme://host or scheme://host:port)")
    scheme, _, rest = text.partition("://")
    return f"{scheme.lower()}://{rest.lower()}"


class RefusalLog:
    """Refusals need no token, so anything that reaches the port could otherwise grow the log without bound."""

    def __init__(self, *, window: float = REFUSAL_LOG_WINDOW_S, clock: Callable[[], float] = time.monotonic) -> None:
        self._window = window
        self._clock = clock
        self._lock = threading.Lock()
        self._kinds: dict[str, tuple[float, int]] = {}

    def should_warn(self, kind: str) -> bool:
        now = self._clock()
        with self._lock:
            start, held = self._kinds.get(kind, (None, 0))
            if start is not None and now - start < self._window:
                self._kinds[kind] = (start, held + 1)
                return False
            self._kinds[kind] = (now, 0)
        self._summarize(kind, held)
        return True

    def flush(self) -> None:
        with self._lock:
            held = {kind: count for kind, (_, count) in self._kinds.items()}
            self._kinds.clear()
        for kind in sorted(held):
            self._summarize(kind, held[kind])

    @staticmethod
    def _summarize(kind: str, held: int) -> None:
        if held:
            log.warning("refused %d more (%s) since the last warning", held, kind)


def _close_quietly(chunks: Iterator[bytes]) -> None:
    close = getattr(chunks, "close", None)
    if close is not None:
        try:
            close()
        except Exception:  # noqa: BLE001 — cleanup must not hide the answer's own outcome
            log.exception("closing a stream failed")


def is_local_origin(origin: str) -> bool:
    """``--allow-origin`` takes only these, so a typo can't open the engine to a website."""
    scheme, _, rest = normalize_origin(origin).partition("://")
    host = rest.rsplit(":", 1)[0]
    if scheme == "tauri":
        return host == "localhost"
    return scheme in ("http", "https") and host in _LOCAL_HOSTS


class _Handler(BaseHTTPRequestHandler):
    server: EngineServer
    protocol_version = "HTTP/1.1"
    server_version = "monorobot-serve"
    sys_version = ""
    timeout = IDLE_TIMEOUT_S

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 — BaseHTTPRequestHandler's name
        log.debug("%s " + format, self.address_string(), *args)

    def log_request(self, code: int | str = "-", size: int | str = "-") -> None:
        pass

    continue_pending = False

    def handle_expect_100(self) -> bool:
        """The base class sends ``100 Continue`` at once, before the token is checked. A refused request must
        never be invited to send its body."""
        self.continue_pending = True
        return True

    def _origin(self) -> str | None:
        origin = self.headers.get("Origin")
        if origin is None:
            return None
        try:
            normalized = normalize_origin(origin)
        except ValueError:
            return None
        # The normal form, never the raw header: raw text must not be copied into a response header.
        return normalized if normalized in self.server.origins else None

    def _cors_headers(self) -> None:
        origin = self._origin()
        self.send_header("Vary", "Origin")
        if origin is not None:
            self.send_header("Access-Control-Allow-Origin", origin)

    def _send_json(
        self, status: int, payload: Any, *, cors: bool = True, headers: Iterable[tuple[str, str]] = (),
    ) -> None:
        # ASCII only: text from app makers may hold a lone surrogate (JSON allows "\ud800"),
        # which can't be encoded as UTF-8 but goes out fine as an escape.
        body = json.dumps(payload, ensure_ascii=True, separators=(",", ":")).encode("ascii")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if self.close_connection:
            self.send_header("Connection", "close")
        if cors:
            self._cors_headers()
        for name, value in headers:
            self.send_header(name, value)
        self.end_headers()
        if getattr(self, "command", None) != "HEAD":
            self.wfile.write(body)

    def _send_api_error(self, exc: ApiError, *, cors: bool = True, headers: Iterable[tuple[str, str]] = ()) -> None:
        self._send_json(exc.status, exc.to_dict(), cors=cors, headers=headers)

    def _send_binary(self, reply: BinaryReply) -> int:
        if isinstance(reply.body, (bytes, bytearray, memoryview)):
            data = bytes(reply.body)
            self._binary_head(reply, length=len(data))
            self.wfile.write(data)
            return reply.status
        chunks = iter(reply.body)
        if not self.server.enter_binary_stream():
            _close_quietly(chunks)
            raise ApiError(503, "busy", "Too many streams are open.", f"at most {MAX_BINARY_STREAMS} at once")
        try:
            # The first chunk is read before the status line goes out: an ApiError until then still answers as JSON.
            chunk = next(chunks, None)
            if reply.length is None:
                # With no Content-Length, closing the connection is what ends the body.
                self.close_connection = True
            self._binary_head(reply, length=reply.length)
            self._stream_chunks(chunk, chunks, reply.length)
        finally:
            _close_quietly(chunks)
            self.server.leave_binary_stream()
        return reply.status

    def _binary_head(self, reply: BinaryReply, *, length: int | None) -> None:
        self.send_response(reply.status)
        self.send_header("Content-Type", reply.content_type)
        if length is not None:
            self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if self.close_connection:
            self.send_header("Connection", "close")
        self._cors_headers()
        for name, value in reply.headers:
            self.send_header(name, value)
        self.end_headers()

    def _stream_chunks(self, chunk: bytes | None, chunks: Iterator[bytes], length: int | None) -> None:
        sent = 0
        try:
            while chunk is not None:
                if self.server.closing.is_set():
                    self.close_connection = True
                    return
                if length is not None and sent + len(chunk) > length:
                    self.wfile.write(chunk[:length - sent])
                    log.warning("a stream had more than the %d bytes it announced", length)
                    self.close_connection = True
                    return
                if chunk:
                    self.wfile.write(chunk)
                    self.wfile.flush()
                    sent += len(chunk)
                elif self._client_gone():
                    log.debug("stream to %s ended: the client left", self.address_string())
                    self.close_connection = True
                    return
                chunk = next(chunks, None)
        except OSError as exc:
            log.debug("stream to %s ended: %s", self.address_string(), exc)
            self.close_connection = True
            return
        except Exception:  # noqa: BLE001 — the answer has started; all that is left is to end it
            log.exception("a stream failed after its first byte")
            self.close_connection = True
            return
        if length is not None and sent != length:
            log.warning("a stream sent %d bytes but announced %d", sent, length)
            self.close_connection = True

    def _client_gone(self) -> bool:
        try:
            # Not select(): it can't watch a descriptor numbered over 1023.
            poller = select.poll()
            poller.register(self.connection, select.POLLIN)
            if not poller.poll(0):
                return False
            return bool(self.connection.recv(1, socket.MSG_PEEK) == b"")
        except (OSError, ValueError):
            return True

    def send_error(self, code: int, message: str | None = None, explain: str | None = None) -> None:
        """Requests the base class can't parse (bad request line, huge headers, unknown method) get JSON too."""
        try:
            phrase = HTTPStatus(code).phrase
        except ValueError:
            phrase = "Error"
        self.close_connection = True
        if getattr(self, "request_version", "HTTP/0.9") == "HTTP/0.9":
            # An HTTP/0.9 answer has no status line or headers.
            self.request_version = "HTTP/1.0"
        err = ApiError(code, "bad_request", "Bad request.", message or phrase)
        try:
            self._send_json(code, err.to_dict(), cors=False)
        except OSError:
            pass
        level = logging.WARNING if self.server.refusals.should_warn("malformed") else logging.DEBUG
        log.log(level, "refused a malformed request: %s %s", code, _printable(message or phrase))

    def _check_host_and_origin(self) -> None:
        """A web page that rebinds its own domain to 127.0.0.1 still sends that domain as ``Host``: the exact
        match is what stops DNS rebinding."""
        hosts = self.headers.get_all("Host") or []
        if len(hosts) != 1 or hosts[0].strip().lower() != self.server.host_header:
            raise ApiError(403, "bad_host", "Forbidden.", f"Host must be {self.server.host_header}")
        origins = self.headers.get_all("Origin") or []
        if len(origins) > 1 or (origins and self._origin() is None):
            raise ApiError(403, "bad_origin", "Forbidden.", "this origin may not use the engine")
        if not self.path.startswith("/") or self.path.startswith("//"):
            raise ApiError(400, "bad_request", "Bad request.", "the request target must be a path")

    def _presented_tokens(self, *, allow_subprotocol: bool) -> list[str]:
        """Browsers can't set headers on a WebSocket, so the events route also takes the token as a subprotocol."""
        tokens: list[str] = []
        auths = self.headers.get_all("Authorization") or []
        if len(auths) == 1:
            scheme, _, value = auths[0].strip().partition(" ")
            if scheme.lower() == "bearer" and value.strip():
                tokens.append(value.strip())
        if allow_subprotocol:
            for proto in self._subprotocols():
                if proto.startswith(TOKEN_SUBPROTOCOL_PREFIX):
                    tokens.append(proto[len(TOKEN_SUBPROTOCOL_PREFIX):])
        return tokens

    def _subprotocols(self) -> list[str]:
        raw = ",".join(self.headers.get_all("Sec-WebSocket-Protocol") or [])
        return [p.strip() for p in raw.split(",") if p.strip()]

    def _check_token(self, *, allow_subprotocol: bool) -> None:
        expected = self.server.token.encode("ascii")
        ok = False
        for presented in self._presented_tokens(allow_subprotocol=allow_subprotocol):
            # Every candidate is compared, in constant time, so timing says nothing about which matched.
            ok |= hmac.compare_digest(presented.encode("latin-1", "replace"), expected)
        if not ok:
            raise ApiError(401, "unauthorized", "Missing or wrong engine token.", "send Authorization: Bearer <token>")

    def _check_shell_key(self) -> None:
        expected = self.server.shell_key
        if expected is None:
            return
        presented = self.headers.get_all(SHELL_KEY_HEADER) or []
        ok = len(presented) == 1 and hmac.compare_digest(
            presented[0].strip().encode("latin-1", "replace"), expected.encode("ascii"),
        )
        if not ok:
            raise ApiError(401, "unauthorized", "Missing or wrong shell key.",
                           f"this path is for the desktop shell: send {SHELL_KEY_HEADER}")

    def _dispatch(self) -> None:
        started = time.monotonic()
        status = 500
        has_body = self.headers.get("Transfer-Encoding") is not None or self.headers.get("Content-Length", "0") != "0"
        client_close = self.close_connection
        if has_body:
            # Until the body is read, the connection closes after the answer, so an unread body
            # is never parsed as the next request.
            self.close_connection = True
        try:
            split = urllib.parse.urlsplit(self.path)
        except ValueError:
            split = urllib.parse.SplitResult("", "", "//", "", "")
        shown = _printable(split.path)
        try:
            try:
                if split.netloc or split.scheme:
                    raise ApiError(400, "bad_request", "Bad request.", "the request target must be a path")
                self._check_host_and_origin()
            except ApiError as exc:
                status = exc.status
                level = logging.WARNING if self.server.refusals.should_warn(exc.code) else logging.DEBUG
                log.log(
                    level, "refused %s %s: %s (Host %s, Origin %s)", self.command, shown, exc.code,
                    _printable(self.headers.get("Host")), _printable(self.headers.get("Origin")),
                )
                self.close_connection = True
                self._send_api_error(exc, cors=False)
                return
            try:
                if self.command == "OPTIONS":
                    status = self._preflight()
                    return
                is_events = split.path == EVENTS_PATH
                self._check_token(allow_subprotocol=is_events)
                route, params = self.server.match(self.command, split.path)
                if route.shell_only:
                    self._check_shell_key()
                if is_events:
                    status = self._events(split.query)
                    return
                assert route.handler is not None
                query = self._parse_query(split.query)
                body: dict[str, Any] = {}
                if self.command in BODY_METHODS:
                    self.close_connection = client_close
                    body = read_body(self)
                ranges = self.headers.get_all("Range")
                req = Request(params=params, query=query, body=body, origin=self.headers.get("Origin"),
                              range=", ".join(ranges) if ranges else None)
                result = route.handler(self.server, req)
                if isinstance(result, BinaryReply):
                    status = self._send_binary(result)
                elif isinstance(result, Reply):
                    status = result.status
                    self._send_json(result.status, result.payload)
                else:
                    status = 200
                    self._send_json(200, result)
            except Exception as exc:  # noqa: BLE001 — one failing call must not take the service down
                err = api_error_for(exc)
                status = err.status
                if err.code == "internal" and not isinstance(exc, ApiError):
                    log.exception("%s %s failed", self.command, shown)
                extra = [("WWW-Authenticate", "Bearer")] if err.status == 401 else []
                self._send_api_error(err, headers=extra)
        finally:
            self.continue_pending = False
            log.debug("%s %s %s %.0fms", self.command, shown, status, (time.monotonic() - started) * 1000)

    @staticmethod
    def _parse_query(text: str) -> dict[str, str]:
        try:
            pairs = urllib.parse.parse_qsl(text, keep_blank_values=True, max_num_fields=20)
        except ValueError as exc:
            raise ApiError(400, "bad_request", "Bad request.", f"bad query string: {exc}") from exc
        query: dict[str, str] = {}
        for key, value in pairs:
            query.setdefault(key, value)
        return query

    def _preflight(self) -> int:
        """A preflight needs no token. The real request still does."""
        if self.headers.get("Origin") is None or self.headers.get("Access-Control-Request-Method") is None:
            raise ApiError(400, "bad_request", "Bad request.", "OPTIONS is only for CORS preflight requests")
        self.send_response(204)
        self.send_header("Content-Length", "0")
        self._cors_headers()
        self.send_header("Access-Control-Allow-Methods", ", ".join(self.server.allowed_methods))
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
        self.send_header("Access-Control-Max-Age", "600")
        if self.headers.get("Access-Control-Request-Private-Network", "").lower() == "true":
            self.send_header("Access-Control-Allow-Private-Network", "true")
        self.end_headers()
        return 204

    def do_GET(self) -> None:  # noqa: N802
        self._dispatch()

    def do_POST(self) -> None:  # noqa: N802
        self._dispatch()

    def do_PUT(self) -> None:  # noqa: N802
        self._dispatch()

    def do_PATCH(self) -> None:  # noqa: N802
        self._dispatch()

    def do_DELETE(self) -> None:  # noqa: N802
        self._dispatch()

    def do_OPTIONS(self) -> None:  # noqa: N802
        self._dispatch()

    def _events(self, query_text: str) -> int:
        upgrade = self.headers.get("Upgrade", "").strip().lower()
        connection = {t.strip().lower() for t in self.headers.get("Connection", "").split(",")}
        if upgrade != "websocket" or "upgrade" not in connection:
            raise ApiError(426, "upgrade_required", "Bad request.", "/v0/events is a WebSocket")
        key = self.headers.get("Sec-WebSocket-Key", "").strip()
        if self.headers.get("Sec-WebSocket-Version", "").strip() != "13" or not ws.valid_client_key(key):
            raise ApiError(400, "bad_request", "Bad request.", "needs Sec-WebSocket-Version 13 and a valid key")
        offered = self._subprotocols()
        if offered and WS_SUBPROTOCOL not in offered:
            raise ApiError(400, "bad_request", "Bad request.", f"offer the {WS_SUBPROTOCOL} subprotocol")
        query = self._parse_query(query_text)
        boot = query.get("boot") or None
        since: int | None = None
        if query.get("since", "") != "":
            try:
                since = int(query["since"])
            except ValueError as exc:
                raise ApiError(400, "bad_request", "Bad request.", "since must be an event seq number") from exc
            if since < 0:
                raise ApiError(400, "bad_request", "Bad request.", "since must be an event seq number")
        try:
            topics = parse_filter(query.get("topics"))
        except ValueError as exc:
            raise ApiError(400, "bad_request", "Bad request.", str(exc)) from exc
        if not self.server.enter_stream():
            raise ApiError(503, "busy", "Too many event streams are open.", f"at most {MAX_EVENT_STREAMS}")
        try:
            self.send_response(101)
            self.send_header("Upgrade", "websocket")
            self.send_header("Connection", "Upgrade")
            self.send_header("Sec-WebSocket-Accept", ws.accept_key(key))
            if offered:
                # The protocol name only: the token offered next to it is never echoed.
                self.send_header("Sec-WebSocket-Protocol", WS_SUBPROTOCOL)
            self.end_headers()
            self.wfile.flush()
            self.close_connection = True
            self._stream(boot=boot, since=since, topics=topics)
        finally:
            self.server.leave_stream()
        return 101

    def _stream(self, *, boot: str | None, since: int | None, topics: tuple[str, ...] | None) -> None:
        server = self.server
        conn = ws.Connection(self.connection, self.rfile, idle_timeout=server.ws_idle_timeout)
        sub, start, resync = server.bus.subscribe(boot=boot, since=since, topics=topics)
        try:
            hello = {
                "topic": "system", "seq": start, "ts": now_ms(),
                "data": {"event": "hello", "api": API_VERSION, "boot": server.bus.boot, "resync": resync},
            }
            if not conn.send_text(json.dumps(hello, separators=(",", ":"))):
                return
            next_ping = time.monotonic() + server.ws_ping_interval
            while not conn.closed.is_set():
                try:
                    event = sub.next(timeout=min(0.5, server.ws_ping_interval))
                except StreamEnded:
                    conn.close(ws.CLOSE_GOING_AWAY, "serve is stopping")
                    return
                except StreamOverflowed:
                    conn.close(ws.CLOSE_FELL_BEHIND, "fell behind; reconnect with since")
                    return
                if event is not None and not conn.send_text(event.to_json()):
                    return
                if time.monotonic() >= next_ping:
                    conn.ping()
                    next_ping = time.monotonic() + server.ws_ping_interval
        finally:
            server.bus.unsubscribe(sub)
            conn.abort()


def _forget_other_engines() -> None:
    try:
        from monorobot.packaging.envs import forget_other_engines

        forget_other_engines()
    except Exception:  # noqa: BLE001 - a clean-up never stops serve
        log.exception("could not remove the environments other engines built")


class EngineServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False
    request_queue_size = 64

    def __init__(
        self,
        *,
        port: int = 0,
        token: str | None = None,
        origins: Iterable[str] = DEFAULT_ORIGINS,
        apps_poll_interval: float = 1.0,
        ws_ping_interval: float = 20.0,
        ws_idle_timeout: float = 60.0,
        max_connections: int = MAX_CONNECTIONS,
        catalog_timeout: float = CATALOG_TIMEOUT_S,
        routes: Iterable[Route] | None = None,
        capabilities: Iterable[str] | None = None,
        deps: ServeDeps | None = None,
        shell_key: str | None = None,
        clips_dir: Path | None = None,
    ) -> None:
        self.token = token or secrets.token_urlsafe(32)
        if not re.fullmatch(r"[A-Za-z0-9_-]{32,}", self.token):
            raise ValueError("the token must be at least 32 URL-safe characters")
        redact.register(self.token)
        # The shell key stays in memory only, never in serve.json.
        if shell_key is not None and not SHELL_KEY_RE.fullmatch(shell_key):
            raise ValueError("the shell key must be 43 URL-safe characters")
        self.shell_key = shell_key
        redact.register(shell_key)
        self.origins = frozenset(normalize_origin(o) for o in origins)
        self.deps = deps or ServeDeps()
        self.routes: list[Route] = list(routes) if routes is not None else all_routes()
        self.capabilities: tuple[str, ...] = tuple(capabilities) if capabilities is not None else all_capabilities()
        self.allowed_methods = methods_of(self.routes)
        self.closing = threading.Event()
        self.bus = EventBus()
        self.jobs = JobManager(self.bus, clock_ms=self.deps.clock_ms)
        self.session = Session()
        self.catalog = CatalogService(self.bus, timeout=catalog_timeout)
        self.account = AccountService(
            bus=self.bus, jobs=self.jobs, session=self.session, catalog=self.catalog, deps=self.deps,
        )
        self.publishing = PublishService(
            jobs=self.jobs, session=self.session, catalog=self.catalog, deps=self.deps,
            on_change=self.account.forget_apps,
        )
        self.media = MediaService(catalog=self.catalog, session=self.session, deps=self.deps)
        self.watcher = AppsWatcher(self.bus, interval=apps_poll_interval)
        self.robots = RobotsService(self.bus, deps=self.deps, jobs=self.jobs, runs=lambda: getattr(self, "runs", None))
        self.usb_watcher = UsbWatcher(
            self.robots, self.deps.comports, probe=self._probe_port, clock=self.deps.clock_ms,
        )
        self.robots.watcher = self.usb_watcher
        self.sim = SimService(self.robots, self.deps)
        self.robots.sim = self.sim
        self.drivers = DriversService(self.bus, self.jobs, self.deps, robots=self.robots)
        self.robots.driver_setup = self.drivers.setup_for
        self.calibration = CalibrationService(self.robots, self.jobs, self.deps)
        self.cameras = CameraService(
            self.deps, jobs=self.jobs, robots=self.robots, runs=lambda: getattr(self, "runs", None),
        )
        self.app_cameras = AppCamerasService(self.bus, self.robots, camera_slot=self.cameras.slot_of)
        self.runs = RunManager(self.bus, robots=self.robots, jobs=self.jobs, deps=self.deps,
                               camera_slot=self.cameras.slot_of, camera_answers=self.app_cameras.answers)
        # stop() stops these two even when a test replaces ``runs`` or ``stops``.
        self._run_manager = self.runs
        self.holds = HoldKeeper(self.robots, self.runs, self.bus, clock_ms=self.deps.clock_ms)
        self.robots.set_hold_keeper(self.holds)
        self.runs.held_by_run = self.holds.held_by_run
        self.runs.on_end(self.holds.on_run_end)
        # Built before the other run listeners, so a run report reaches the Stop sockets first.
        self.stops = StopController(self.runs, self.robots, clock_ms=self.deps.clock_ms)
        self._stops = self.stops
        self.parks = ParkService(self.robots, self.jobs, self.deps, runs=lambda: getattr(self, "runs", None),
                                 holds=lambda: getattr(self, "holds", None))
        self.stops.add_robot_hook(self.parks.stop_hook)
        self.stops.add_robot_hook(self.holds.stop_hook)
        self.on_exit_request: Callable[[str], None] | None = None
        self.run_streams = RunStreams(self.bus, self.runs, clock_ms=self.deps.clock_ms)
        self.frames = FrameHubs(self.deps, closing=self.closing)
        self.video = VideoService(self.bus, self.jobs, deps=self.deps)
        self.video.follow(self.runs)
        # Clips, then recordings, hook into the runs before the frames: a run's end lets go of its camera
        # before serve may open that camera again.
        self.clips = ClipService(self.bus, self.jobs, self.frames, self.runs, video=self.video, deps=self.deps,
                                 clips_dir=clips_dir)
        self.clips.follow()
        self.recordings = RecordingService(self.bus, self.jobs, self.frames, self.runs, video=self.video,
                                           clips=self.clips, deps=self.deps)
        self.recordings.follow()
        self.runs.recorded_cameras = self.recordings.cameras_open
        self.frames.follow(self.runs)
        self.env_events = EnvEvents(self.bus)
        self.cameras.watch_bus(self.bus)
        self.release_checks = ReleaseChecks()
        self.ws_ping_interval = ws_ping_interval
        self.ws_idle_timeout = ws_idle_timeout
        self.refusals = RefusalLog()
        self.max_connections = max_connections
        self._connections = 0
        self._connections_lock = threading.Lock()
        self._streams = 0
        self._binary_streams = 0
        self._streams_lock = threading.Lock()
        self._thread: threading.Thread | None = None
        super().__init__((HOST, port), _Handler)
        self.port: int = self.server_address[1]
        self.host_header = f"{HOST}:{self.port}"

    def server_bind(self) -> None:
        # HTTPServer.server_bind looks up the host's FQDN, a reverse DNS call that can stall for seconds.
        socketserver.TCPServer.server_bind(self)
        self.server_name = HOST
        self.server_port = self.server_address[1]

    @property
    def url(self) -> str:
        return f"http://{self.host_header}"

    def _probe_port(self, device: str) -> so101.ProbeResult:
        return so101.probe(device, open_serial=self.deps.open_serial)

    def match(self, method: str, path: str) -> tuple[Route, dict[str, str]]:
        allowed: list[str] = []
        for route in self.routes:
            params = route.match(path)
            if params is None:
                continue
            if route.method == method:
                return route, params
            allowed.append(route.method)
        if allowed:
            raise ApiError(405, "method_not_allowed", "Bad request.", f"{path} takes {', '.join(sorted(allowed))}")
        raise ApiError(404, "not_found", "Not found.", f"no endpoint at {path}")

    def handle_error(self, request: Any, client_address: Any) -> None:
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionError, TimeoutError)):
            log.debug("connection from %s ended: %s", client_address, exc)
        else:
            log.exception("error while answering %s", client_address)

    def process_request(self, request: Any, client_address: Any) -> None:
        """Without a cap, idle connections could use up serve's file descriptors before any token is checked."""
        with self._connections_lock:
            full = self._connections >= self.max_connections
            if not full:
                self._connections += 1
        if full:
            level = logging.WARNING if self.refusals.should_warn("too_many_connections") else logging.DEBUG
            log.log(level, "refused a connection: %d are open already", self.max_connections)
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._connection_ended()
            raise

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._connection_ended()

    def _connection_ended(self) -> None:
        with self._connections_lock:
            self._connections -= 1

    @property
    def open_connections(self) -> int:
        with self._connections_lock:
            return self._connections

    def enter_stream(self) -> bool:
        with self._streams_lock:
            if self._streams >= MAX_EVENT_STREAMS:
                return False
            self._streams += 1
            return True

    def leave_stream(self) -> None:
        with self._streams_lock:
            self._streams -= 1

    @property
    def open_streams(self) -> int:
        with self._streams_lock:
            return self._streams

    def enter_binary_stream(self) -> bool:
        with self._streams_lock:
            if self._binary_streams >= MAX_BINARY_STREAMS:
                return False
            self._binary_streams += 1
            return True

    def leave_binary_stream(self) -> None:
        with self._streams_lock:
            self._binary_streams -= 1

    @property
    def open_binary_streams(self) -> int:
        with self._streams_lock:
            return self._binary_streams

    def live_capabilities(self) -> tuple[str, ...]:
        video = getattr(self, "video", None)
        if video is None:
            return self.capabilities
        ready = video.ready()
        recording = ready and video.record_runs()
        return tuple(word for word in self.capabilities
                     if (word != "clips" or ready) and (word != "recordings" or recording))

    def start(self) -> None:
        self.watcher.start()
        self.env_events.start()
        self.drivers.start()
        self.robots.start()
        self._run_manager.start()
        self.holds.start()
        self._stops.start()
        self.run_streams.start()
        self.clips.start()
        self.video.start()
        self.recordings.start()
        self.cameras.start()
        if switches.usb_watch_enabled():
            self.usb_watcher.start()
        if not switches.sim_only():
            threading.Thread(target=_forget_other_engines, daemon=True, name="serve-old-envs").start()
        self._thread = threading.Thread(
            target=lambda: self.serve_forever(poll_interval=0.1), daemon=True, name="serve-http",
        )
        self._thread.start()

    def request_exit(self, why: str, *, delay: float = EXIT_DELAY_S) -> bool:
        exit_now = self.on_exit_request
        if exit_now is None:
            log.info("asked to exit (%s), but nothing runs serve as a process", why)
            return False
        timer = threading.Timer(delay, exit_now, (why,))
        timer.daemon = True
        timer.start()
        return True

    def stop(self, *, timeout: float = 3.0) -> None:
        """Runs are stopped first, while the bus still carries their ends. A driver that holds an arm keeps it."""
        self.closing.set()
        self._stops.shutdown_and_wait()
        self._stops.close()
        # After the runs ended, so a driver that took over a hold as its run stopped is named too.
        held = self.holds.close()
        self.run_streams.stop()
        self.clips.close()
        self.recordings.close()
        self.video.close()
        self.frames.close()
        self.jobs.shutdown(timeout=2.0)
        self.env_events.stop()
        self.drivers.stop()
        self.cameras.stop()
        self.usb_watcher.stop()
        self.robots.stop()
        self.bus.publish("system", {"event": "stopping", "held_by_process": held} if held else {"event": "stopping"})
        self.bus.close()
        self.watcher.stop()
        deadline = time.monotonic() + timeout
        while (self.open_streams or self.open_binary_streams) and time.monotonic() < deadline:
            time.sleep(0.02)
        if self._thread is not None:
            self.shutdown()
            self._thread.join(timeout=timeout)
        self.server_close()
        self.refusals.flush()


__all__ = [
    "DEFAULT_ORIGINS",
    "HOST",
    "IDLE_TIMEOUT_S",
    "MAX_BINARY_STREAMS",
    "MAX_CONNECTIONS",
    "SHELL_KEY_HEADER",
    "SHELL_KEY_RE",
    "TOKEN_SUBPROTOCOL_PREFIX",
    "WS_SUBPROTOCOL",
    "EngineServer",
    "RefusalLog",
    "is_local_origin",
    "normalize_origin",
]

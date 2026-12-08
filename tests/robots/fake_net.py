"""Fake network robots on 127.0.0.1: a TCP server that answers what it reads, and a small JSON HTTP server."""

from __future__ import annotations

import json
import socket
import threading
from collections.abc import Callable, Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlsplit

from tests.robots.record import Recorder


def _word(data: bytes) -> str:
    return data.decode("utf-8", "backslashreplace").strip()


class Conn:
    """One client of a ``FakeTcpServer``."""

    def __init__(self, sock: socket.socket) -> None:
        self.sock = sock
        self._lock = threading.Lock()

    def send(self, data: bytes) -> None:
        with self._lock:
            self.sock.sendall(data)

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass


class FakeTcpServer:
    """127.0.0.1 on a free port. handler(data, conn) answers each read; with lines=True it gets one line at a time.
    conn.send(bytes). Records every read."""

    def __init__(self, handler: Callable[[bytes, Conn], None], *, lines: bool = False,
                 recorder: Recorder | None = None, channel: str = "tcp") -> None:
        self._handler = handler
        self._lines = lines
        self._recorder = recorder
        self._channel = channel
        self._listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._listener.bind(("127.0.0.1", 0))
        self.port: int = self._listener.getsockname()[1]
        self.conns: list[Conn] = []
        self._threads: list[threading.Thread] = []
        self._halt = threading.Event()

    def start(self) -> FakeTcpServer:
        self._listener.listen(8)
        self._listener.settimeout(0.05)
        thread = threading.Thread(target=self._accept, daemon=True, name="fake-tcp-accept")
        thread.start()
        self._threads.append(thread)
        return self

    def _accept(self) -> None:
        while not self._halt.is_set():
            try:
                sock, _ = self._listener.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            sock.settimeout(0.05)
            conn = Conn(sock)
            self.conns.append(conn)
            thread = threading.Thread(target=self._serve, args=(conn,), daemon=True, name="fake-tcp-conn")
            thread.start()
            self._threads.append(thread)

    def _serve(self, conn: Conn) -> None:
        buffer = b""
        while not self._halt.is_set():
            try:
                data = conn.sock.recv(65536)
            except TimeoutError:
                continue
            except OSError:
                return
            if not data:
                return
            if not self._lines:
                self._take(data, conn)
                continue
            buffer += data
            while b"\n" in buffer:
                line, buffer = buffer.split(b"\n", 1)
                self._take(line + b"\n", conn)

    def _take(self, data: bytes, conn: Conn) -> None:
        if self._recorder is not None:
            self._recorder.add(self._channel, _word(data), (data,))
        self._handler(data, conn)

    def close(self) -> None:
        self._halt.set()
        try:
            self._listener.close()
        except OSError:
            pass
        for conn in self.conns:
            conn.close()
        for thread in self._threads:
            thread.join(timeout=1.0)

    def __enter__(self) -> FakeTcpServer:
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.close()


Route = Callable[[dict, Any], tuple[int, Any]]


class FakeHttpServer:
    """routes[(method, path)](query, body_json) -> (status, json_body). Records every request."""

    def __init__(self, routes: Mapping[tuple[str, str], Route], recorder: Recorder | None = None) -> None:
        self._routes = dict(routes)
        self._recorder = recorder
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def _answer(self) -> None:
                parts = urlsplit(self.path)
                query = {key: values[-1] for key, values in parse_qs(parts.query).items()}
                size = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(size) if size else b""
                try:
                    body = json.loads(raw) if raw else None
                except ValueError:
                    body = raw.decode("utf-8", "replace")
                if server._recorder is not None:
                    server._recorder.add("http", f"{self.command} {parts.path}", (query, body))
                route = server._routes.get((self.command, parts.path))
                status, answer = (404, {"detail": "no such route"}) if route is None else route(query, body)
                out = json.dumps(answer).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

            do_GET = do_POST = do_PUT = do_DELETE = do_PATCH = _answer  # noqa: N815 - http.server's names

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self.port: int = self._server.server_address[1]
        self._thread: threading.Thread | None = None

    def start(self) -> FakeHttpServer:
        self._thread = threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.05},
                                        daemon=True, name="fake-http")
        self._thread.start()
        return self

    def close(self) -> None:
        if self._thread is not None:
            self._server.shutdown()
            self._thread.join(timeout=2.0)
            self._thread = None
        self._server.server_close()

    def __enter__(self) -> FakeHttpServer:
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.close()


__all__ = ["Conn", "FakeHttpServer", "FakeTcpServer"]

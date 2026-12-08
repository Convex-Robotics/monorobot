"""A minimal WebSocket client for serve's ``/v0/events``, written separately from the server's own framing code.

``WSClient(target)`` takes anything with ``port``, ``host_header`` and ``token``: an in-process
``EngineServer`` (``tests/integration/test_serve.py``) or the harness's ``Engine``.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import socket
import struct
import time
from typing import Any

_DEFAULT = object()

OP_TEXT = 0x1
OP_CLOSE = 0x8
OP_PING = 0x9
OP_PONG = 0xA


class WSClient:
    """One connection to ``/v0/events``. ``status`` is 101 once upgraded; otherwise ``body`` is the JSON error."""

    def __init__(
        self,
        server: Any,
        *,
        token: Any = _DEFAULT,
        protocols: list[str] | None = None,
        origin: str | None = None,
        query: str = "",
        version: str = "13",
    ) -> None:
        self.sock = socket.create_connection(("127.0.0.1", server.port), timeout=10)
        key = base64.b64encode(os.urandom(16)).decode()
        lines = [
            f"GET /v0/events{query} HTTP/1.1",
            f"Host: {server.host_header}",
            "Upgrade: websocket",
            "Connection: keep-alive, Upgrade",
            f"Sec-WebSocket-Key: {key}",
            f"Sec-WebSocket-Version: {version}",
        ]
        if token is not None:
            lines.append(f"Authorization: Bearer {server.token if token is _DEFAULT else token}")
        if protocols:
            lines.append("Sec-WebSocket-Protocol: " + ", ".join(protocols))
        if origin:
            lines.append(f"Origin: {origin}")
        self.sock.sendall(("\r\n".join(lines) + "\r\n\r\n").encode())
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                break
            buf += chunk
        head, _, self._rest = buf.partition(b"\r\n\r\n")
        status_line, *header_lines = head.decode("latin-1").split("\r\n")
        self.status = int(status_line.split(" ", 2)[1])
        self.headers = {}
        for line in header_lines:
            name, _, value = line.partition(":")
            self.headers[name.strip().lower()] = value.strip()
        self.body: Any = None
        if self.status == 101:
            expected = base64.b64encode(
                hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode()).digest()
            ).decode()
            assert self.headers["sec-websocket-accept"] == expected
        else:
            size = int(self.headers.get("content-length", "0"))
            data = self._exactly(size)
            self.body = json.loads(data) if data else None
            self.sock.close()

    def _exactly(self, n: int) -> bytes:
        out = self._rest[:n]
        self._rest = self._rest[n:]
        while len(out) < n:
            chunk = self.sock.recv(n - len(out))
            if not chunk:
                raise EOFError
            out += chunk
        return out

    def recv(self) -> tuple[int, bytes]:
        first, second = self._exactly(2)
        assert first & 0x80, "the server sends whole messages"
        assert not second & 0x80, "server frames are never masked"
        size = second & 0x7F
        if size == 126:
            size = struct.unpack("!H", self._exactly(2))[0]
        elif size == 127:
            size = struct.unpack("!Q", self._exactly(8))[0]
        return first & 0x0F, self._exactly(size)

    def recv_json(self) -> dict:
        """The next text message, skipping pings."""
        while True:
            opcode, payload = self.recv()
            if opcode == OP_TEXT:
                return json.loads(payload)
            assert opcode == OP_PING, f"unexpected opcode {opcode:#x}"

    def recv_until(self, topic: str, timeout: float = 5.0) -> dict:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            message = self.recv_json()
            if message["topic"] == topic:
                return message
        raise AssertionError(f"no {topic} event within {timeout}s")

    def send(self, opcode: int, payload: bytes = b"", *, masked: bool = True) -> None:
        head = bytes([0x80 | opcode, (0x80 if masked else 0) | len(payload)])
        if masked:
            mask = os.urandom(4)
            payload = mask + bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        self.sock.sendall(head + payload)

    def close(self) -> None:
        self.sock.close()


__all__ = ["OP_CLOSE", "OP_PING", "OP_PONG", "OP_TEXT", "WSClient"]

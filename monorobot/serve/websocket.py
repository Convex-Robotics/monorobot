"""The server half of RFC 6455 WebSocket, enough for ``/v0/events``: text messages out, ping and close both ways.

Client frames must be masked and small. No extensions are negotiated.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import io
import socket
import struct
import threading
from collections.abc import Callable
from typing import NamedTuple

GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

OP_CONTINUATION = 0x0
OP_TEXT = 0x1
OP_BINARY = 0x2
OP_CLOSE = 0x8
OP_PING = 0x9
OP_PONG = 0xA
_DATA_OPS = frozenset({OP_CONTINUATION, OP_TEXT, OP_BINARY})
_CONTROL_OPS = frozenset({OP_CLOSE, OP_PING, OP_PONG})

CLOSE_NORMAL = 1000
CLOSE_GOING_AWAY = 1001
CLOSE_PROTOCOL_ERROR = 1002
CLOSE_TOO_BIG = 1009
CLOSE_FELL_BEHIND = 4000   # private range: the client read too slowly; reconnect with ?since=

MAX_CLIENT_PAYLOAD = 64 * 1024


class ProtocolError(Exception):
    def __init__(self, message: str, code: int = CLOSE_PROTOCOL_ERROR) -> None:
        super().__init__(message)
        self.code = code


class Frame(NamedTuple):
    fin: bool
    opcode: int
    payload: bytes


def accept_key(client_key: str) -> str:
    digest = hashlib.sha1((client_key + GUID).encode("ascii")).digest()
    return base64.b64encode(digest).decode("ascii")


def valid_client_key(key: str) -> bool:
    """A ``Sec-WebSocket-Key`` must be 16 random bytes, base64-encoded."""
    try:
        return len(base64.b64decode(key.encode("ascii"), validate=True)) == 16
    except (binascii.Error, UnicodeEncodeError, ValueError):
        return False


def encode_frame(opcode: int, payload: bytes = b"") -> bytes:
    """One final, unmasked frame (servers never mask)."""
    head = bytes([0x80 | opcode])
    size = len(payload)
    if size < 126:
        head += bytes([size])
    elif size < 1 << 16:
        head += bytes([126]) + struct.pack("!H", size)
    else:
        head += bytes([127]) + struct.pack("!Q", size)
    return head + payload


def close_payload(code: int, reason: str = "") -> bytes:
    return struct.pack("!H", code) + reason.encode("utf-8")[:120]


def read_frame(read: Callable[[int], bytes], *, max_payload: int = MAX_CLIENT_PAYLOAD) -> Frame:
    def exactly(n: int) -> bytes:
        data = read(n) if n else b""
        if len(data) != n:
            raise EOFError("connection closed mid-frame")
        return data

    first, second = exactly(2)
    fin = bool(first & 0x80)
    if first & 0x70:
        raise ProtocolError("reserved bits set (no extension was negotiated)")
    opcode = first & 0x0F
    if opcode not in _DATA_OPS and opcode not in _CONTROL_OPS:
        raise ProtocolError(f"unknown opcode {opcode:#x}")
    if not second & 0x80:
        raise ProtocolError("client frames must be masked")
    size = second & 0x7F
    if size == 126:
        size = struct.unpack("!H", exactly(2))[0]
    elif size == 127:
        size = struct.unpack("!Q", exactly(8))[0]
    if opcode in _CONTROL_OPS and (size > 125 or not fin):
        raise ProtocolError("control frames must be final and at most 125 bytes")
    if size > max_payload:
        raise ProtocolError(f"frame of {size} bytes is over the {max_payload}-byte limit", CLOSE_TOO_BIG)
    mask = exactly(4)
    data = exactly(size)
    payload = bytes(b ^ mask[i % 4] for i, b in enumerate(data)) if data else b""
    return Frame(fin, opcode, payload)


class Connection:
    def __init__(self, sock: socket.socket, rfile: io.BufferedIOBase, *, idle_timeout: float = 60.0) -> None:
        self._sock = sock
        self._rfile = rfile
        self._send_lock = threading.Lock()
        self._sent_close = False
        self.closed = threading.Event()
        sock.settimeout(idle_timeout)
        self._reader = threading.Thread(target=self._read_loop, daemon=True, name="serve-ws-reader")
        self._reader.start()


    def _send(self, opcode: int, payload: bytes) -> bool:
        with self._send_lock:
            if self._sent_close:
                return False
            if opcode == OP_CLOSE:
                self._sent_close = True
            try:
                self._sock.sendall(encode_frame(opcode, payload))
            except OSError:
                self.closed.set()
                return False
        return True

    def send_text(self, text: str) -> bool:
        return self._send(OP_TEXT, text.encode("utf-8"))

    def ping(self) -> bool:
        return self._send(OP_PING, b"")

    def close(self, code: int = CLOSE_NORMAL, reason: str = "", *, close_timeout: float = 1.0) -> None:
        self._send(OP_CLOSE, close_payload(code, reason))
        self.closed.wait(close_timeout)
        self.closed.set()

    def abort(self) -> None:
        self.closed.set()
        try:
            self._sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self._reader.join(timeout=1.0)


    def _read_loop(self) -> None:
        try:
            while True:
                frame = read_frame(self._rfile.read)
                if frame.opcode == OP_PING:
                    self._send(OP_PONG, frame.payload)
                elif frame.opcode == OP_CLOSE:
                    code = struct.unpack("!H", frame.payload[:2])[0] if len(frame.payload) >= 2 else CLOSE_NORMAL
                    self._send(OP_CLOSE, close_payload(code))
                    return
        except ProtocolError as exc:
            self._send(OP_CLOSE, close_payload(exc.code, str(exc)))
        except (EOFError, OSError, ValueError):
            pass
        finally:
            self.closed.set()


__all__ = [
    "CLOSE_FELL_BEHIND",
    "CLOSE_GOING_AWAY",
    "CLOSE_NORMAL",
    "CLOSE_PROTOCOL_ERROR",
    "CLOSE_TOO_BIG",
    "Connection",
    "Frame",
    "ProtocolError",
    "accept_key",
    "close_payload",
    "encode_frame",
    "read_frame",
    "valid_client_key",
]

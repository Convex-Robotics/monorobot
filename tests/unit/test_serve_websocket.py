"""Unit tests for ``monorobot.serve.websocket``: the handshake key, frame encoding and client frame parsing."""

from __future__ import annotations

import base64
import io
import os
import struct

import pytest

from monorobot.serve import websocket as ws


def _client_frame(opcode: int, payload: bytes = b"", *, fin: bool = True, masked: bool = True, rsv: int = 0) -> bytes:
    first = (0x80 if fin else 0) | rsv | opcode
    size = len(payload)
    mask_bit = 0x80 if masked else 0
    if size < 126:
        head = bytes([first, mask_bit | size])
    elif size < 1 << 16:
        head = bytes([first, mask_bit | 126]) + struct.pack("!H", size)
    else:
        head = bytes([first, mask_bit | 127]) + struct.pack("!Q", size)
    if not masked:
        return head + payload
    key = os.urandom(4)
    return head + key + bytes(b ^ key[i % 4] for i, b in enumerate(payload))


def _read(data: bytes, **kw) -> ws.Frame:
    return ws.read_frame(io.BytesIO(data).read, **kw)


def test_accept_key_matches_the_rfc_example() -> None:
    # RFC 6455 section 1.3.
    assert ws.accept_key("dGhlIHNhbXBsZSBub25jZQ==") == "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="


@pytest.mark.parametrize("key, ok", [
    (base64.b64encode(b"x" * 16).decode(), True),
    (base64.b64encode(b"x" * 15).decode(), False),
    ("not base64!", False),
    ("", False),
    ("dGhlIHNhbXBsZSBub25jZQ==é", False),
])
def test_client_key_must_be_16_bytes_of_base64(key: str, ok: bool) -> None:
    assert ws.valid_client_key(key) is ok


@pytest.mark.parametrize("size", [0, 5, 125, 126, 65535, 65536, 70000])
def test_server_frames_use_the_shortest_length_and_no_mask(size: int) -> None:
    payload = b"a" * size
    frame = ws.encode_frame(ws.OP_TEXT, payload)
    assert frame[0] == 0x81            # final text frame
    assert not frame[1] & 0x80         # servers never mask
    if size < 126:
        assert frame[1] == size and frame[2:] == payload
    elif size < 1 << 16:
        assert frame[1] == 126 and struct.unpack("!H", frame[2:4])[0] == size and frame[4:] == payload
    else:
        assert frame[1] == 127 and struct.unpack("!Q", frame[2:10])[0] == size and frame[10:] == payload


@pytest.mark.parametrize("size", [0, 3, 125, 126, 300, 65536])
def test_reads_and_unmasks_client_frames(size: int) -> None:
    payload = os.urandom(size)
    frame = _read(_client_frame(ws.OP_BINARY, payload), max_payload=1 << 20)
    assert frame == ws.Frame(True, ws.OP_BINARY, payload)


def test_unmasked_client_frames_are_a_protocol_error() -> None:
    with pytest.raises(ws.ProtocolError, match="masked") as info:
        _read(_client_frame(ws.OP_TEXT, b"hi", masked=False))
    assert info.value.code == ws.CLOSE_PROTOCOL_ERROR


def test_reserved_bits_and_unknown_opcodes_are_refused() -> None:
    with pytest.raises(ws.ProtocolError, match="reserved"):
        _read(_client_frame(ws.OP_TEXT, b"hi", rsv=0x40))
    with pytest.raises(ws.ProtocolError, match="opcode"):
        _read(_client_frame(0x3, b"hi"))


def test_control_frames_must_be_small_and_final() -> None:
    with pytest.raises(ws.ProtocolError, match="control"):
        _read(_client_frame(ws.OP_PING, b"x" * 126))
    with pytest.raises(ws.ProtocolError, match="control"):
        _read(_client_frame(ws.OP_PING, b"x", fin=False))


def test_oversized_frames_close_with_too_big_before_reading_the_payload() -> None:
    head = bytes([0x82, 0x80 | 127]) + struct.pack("!Q", 1 << 40)
    with pytest.raises(ws.ProtocolError) as info:
        _read(head, max_payload=1024)   # no payload follows: the size alone is refused
    assert info.value.code == ws.CLOSE_TOO_BIG


def test_truncated_frames_end_the_stream() -> None:
    full = _client_frame(ws.OP_TEXT, b"hello")
    for cut in (0, 1, 3, len(full) - 1):
        with pytest.raises(EOFError):
            _read(full[:cut])


def test_close_payload_carries_the_code_and_a_bounded_reason() -> None:
    payload = ws.close_payload(ws.CLOSE_GOING_AWAY, "x" * 500)
    assert struct.unpack("!H", payload[:2])[0] == 1001
    assert len(payload) <= 125   # fits a control frame

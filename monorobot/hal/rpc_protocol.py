"""Internal RPC wire format between the proxies and their adapter/device subprocesses (msgspec + MessagePack).

Structs use ``array_like=True``, so field order is part of the wire format. Adding a field with a default stays
compatible; removing or renaming one requires bumping ``PROTOCOL_VERSION``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import msgspec
import numpy as np

# Carried in every Request; bump on any backward-incompatible wire change.
PROTOCOL_VERSION = 1

# Stops the robot and latches its driver process: every later call but a read, ``_ping`` and ``disconnect`` is
# answered with ``LATCHED_ERROR`` instead of run. There is no unlatch.
STOP_AND_LATCH_METHOD = "stop_and_latch"
LATCHED_ERROR = "not run: stopped by the user"

# Answered only by a driver that holds an arm after its app ended (``monorobot.hal.hold``).
HOLD_LOWER_METHOD = "hold_lower"
HOLD_RELEASE_METHOD = "hold_release"
HOLD_METHODS: frozenset[str] = frozenset({HOLD_LOWER_METHOD, HOLD_RELEASE_METHOD})


class StoppedByUser(RuntimeError):
    """Raised by a call the latched driver refused: the call never ran. A stop at work, not a failure.

    ``call`` names the refused call (``"SO101FollowerAdapter.move_joints"``).
    """

    def __init__(self, message: str, *, call: str | None = None) -> None:
        super().__init__(message)
        if call is None and message.startswith("[") and "]" in message:
            call = message[1:message.index("]")]
        self.call = call or "a command"

# Methods the adapter process runs as soon as they arrive, next to the call in progress. A request still waiting
# its turn when one of these arrives is not run (reads still are).
IMMEDIATE_METHODS: frozenset[str] = frozenset({"emergency_stop", STOP_AND_LATCH_METHOD})
# Calls a latched driver still runs: each stops or shows something and never moves a joint.
AFTER_LATCH_METHODS: frozenset[str] = frozenset({"stop_speech", "stop_tracking", "stop_watching", "set_eyes"})

# One-way "the app is alive" message from the proxy. The adapter process never runs or answers it.
KEEPALIVE_METHOD = "_alive"

class Request(msgspec.Struct, gc=False, array_like=True):
    """Method call from proxy to subprocess, a 5-element array. The proxy chooses ``id``; the reply echoes it."""

    id: int
    method: str
    args: list
    kwargs: dict
    version: int = PROTOCOL_VERSION

class Response(msgspec.Struct, gc=False, array_like=True):
    """Method result from subprocess to proxy.

    ``error_type`` names the exception class so the proxy can re-raise builtins as the same type.
    """

    id: int
    ok: bool
    result: Any = None
    error: str | None = None
    error_type: str | None = None

class Ping(msgspec.Struct, gc=False, array_like=True):
    """Minimal ping message. Proxy heartbeats send ``Request(method="_ping")`` instead."""

    id: int

def _enc_hook(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if isinstance(obj, tuple):
        return list(obj)
    if isinstance(obj, set):
        return list(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(
        f"RPC cannot serialize {type(obj).__name__}. "
        "Return JSON-native / numpy / pydantic values from adapter methods, "
        "or convert at the adapter boundary."
    )

# msgspec encoders and decoders are thread-safe, so one of each is shared.
_request_encoder = msgspec.msgpack.Encoder(enc_hook=_enc_hook)
_response_encoder = msgspec.msgpack.Encoder(enc_hook=_enc_hook)
_ping_encoder = msgspec.msgpack.Encoder()

_request_decoder = msgspec.msgpack.Decoder(Request)
_response_decoder = msgspec.msgpack.Decoder(Response)
_ping_decoder = msgspec.msgpack.Decoder(Ping)

def encode_request(req: Request) -> bytes:
    return _request_encoder.encode(req)

def decode_request(payload: bytes) -> Request:
    return _request_decoder.decode(payload)

def encode_response(resp: Response) -> bytes:
    return _response_encoder.encode(resp)

def decode_response(payload: bytes) -> Response:
    return _response_decoder.decode(payload)

# Telemetry travels as a plain dict, not a Struct: its shape varies per adapter.
_telemetry_encoder = msgspec.msgpack.Encoder(enc_hook=_enc_hook)
_telemetry_decoder = msgspec.msgpack.Decoder()

def encode_telemetry(frame_dict: dict[str, Any]) -> bytes:
    return _telemetry_encoder.encode(frame_dict)

def decode_telemetry(payload: bytes) -> dict[str, Any]:
    return _telemetry_decoder.decode(payload)

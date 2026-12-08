"""One model client for apps: chat, pointing, finding, decisions and hearing, through OpenRouter.

Standard library HTTP only. Every call goes to one model chosen by its role (``ROLES``), then, when that one fails
in a way another model may not (busy, too slow, unreachable, an answer that can't be read), to the role's fallback.
Every failure raises ``ModelError``, whose text is one line a person can read and never holds the key.

    client = ModelClient(app="tell-it", budget=Budget(0.50))
    client.check_key()                                   # once at start: logs usage and limit
    answer = client.chat("Write the program.", role="writer", system=SYSTEM)
    found = client.point(picture, "the red block")       # fractions of width and height, from the top left

Money: each call reserves its worst cost from the ``Budget`` before it sends, and settles at the answer's own
``usage.cost`` after (at the whole reservation when the answer does not say, or the call was cut short). The budget
is per process; the key's own credit limit is the only cap across runs.

Tests point the client at ``monorobot.sdk.testing.openrouter.StandIn`` with ``base_url=``.
"""

from __future__ import annotations

import base64
import concurrent.futures
import http.client
import io
import json
import logging
import math
import re
import socket
import ssl
import threading
import time
import urllib.parse
import wave
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, TypeAlias

import numpy as np

log = logging.getLogger("monorobot.models")

OPENROUTER_URL = "https://openrouter.ai"
REFERER = "https://convexrobotics.ai"
CHAT_PATH = "/api/v1/chat/completions"
KEY_PATH = "/api/v1/key"
DECISIONS_PATH = "/api/alpha/decisions"
TRANSCRIPTIONS_PATH = "/api/v1/audio/transcriptions"

MAX_ANSWER_BYTES = 2 * 1024 * 1024
MAX_IMAGE_SIDE = 1024
DECIDER_MIN_SIDE = 256
JPEG_QUALITY = 80
MAX_AUDIO_S = 30.0
MAX_WORKERS = 4
MAX_INSTRUCTIONS = 300

CHAT_TIMEOUT_S = 20.0
POINT_TIMEOUT_S = 8.0
DECIDE_TIMEOUT_S = 3.0
TRANSCRIBE_TIMEOUT_S = 10.0

# Reservations: characters per token, tokens per picture, and audio per started 10 s, held at about six
# times the price measured for a transcription.
CHARS_PER_TOKEN = 3
TOKENS_PER_IMAGE = 1600
AUDIO_USD_PER_10_S = 0.0002
POINT_MAX_TOKENS = 300
DECIDE_MAX_TOKENS = 300

# USD per million tokens in and out, from OpenRouter's list of 2026-11-10.
PRICES: dict[str, tuple[float, float]] = {
    "anthropic/claude-haiku-5.5": (0.10, 0.50),
    "anthropic/claude-sonnet-5.5": (2.0, 10.0),
    "moondream/moondream3.1-9b-a2b": (0.30, 2.50),
    "typesafe/jev-1.14": (0.042, 0.0),
    "openai/gpt-6-luna": (0.10, 0.50),
    "google/gemini-3.5-flash-lite": (0.30, 2.50),
}
UNKNOWN_PRICE_PER_M: tuple[float, float] = (60.0, 240.0)

WORDS: dict[str, str] = {
    "key_rejected": "OpenRouter refused the key. Pick another one in Robot App Store, Settings, API keys.",
    "no_credit": "The OpenRouter key has no credit left.",
    "rate_limited": "OpenRouter is busy. Try again in a minute.",
    "timeout": "The model took too long to answer.",
    "unavailable": "OpenRouter can't be reached.",
    "bad_answer": "The model's answer couldn't be read.",
    "budget": "This run has spent its model budget (${max_usd:.2f}).",
    "cancelled": "The model call was cancelled.",
}
NO_LIMIT_WORDS = "This key has no credit limit; set one on OpenRouter."
# These never go to the fallback: another model would meet the same key, the same credit and the same budget.
_NO_FALLBACK = frozenset({"key_rejected", "no_credit", "budget", "cancelled"})
# An error that says no provider takes the schema (Show and Tell's rule).
_SCHEMA_WORDS = re.compile(r"response_format|structured|json_schema|require_parameters|no endpoints found", re.I)
_FENCE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$", re.S | re.I)

Image: TypeAlias = "np.ndarray | bytes"


# --------------------------------------------------------------------------- the types


class ModelError(RuntimeError):
    """A model call that gave nothing usable. ``kind`` is one of ``WORDS``; ``str(error)`` is its one line."""

    def __init__(self, kind: str, *, status: int | None = None, model: str | None = None,
                 words: str | None = None) -> None:
        super().__init__(words if words is not None else WORDS.get(kind, WORDS["unavailable"]))
        self.kind = kind
        self.status = status
        self.model = model


@dataclass(frozen=True)
class Role:
    """The two models of a role: ``models[0]`` first, ``models[1]`` (or None) when it fails.

    ``reasoning`` is sent with the first model and ``fallback_reasoning`` with the fallback (``"none"``,
    ``"low"``, or None to send nothing). ``price_per_m`` (USD per million tokens in and out) prices a model of
    this role that ``PRICES`` does not list.
    """

    models: tuple[str, str | None]
    reasoning: str | None = None
    fallback_reasoning: str | None = None
    price_per_m: tuple[float, float] | None = None


ROLES: dict[str, Role] = {
    "writer": Role(("anthropic/claude-haiku-5.5", "anthropic/claude-sonnet-5.5"), "none", "low"),
    "careful_writer": Role(("anthropic/claude-sonnet-5.5", "anthropic/claude-haiku-5.5"), "low", None),
    "pointer": Role(("moondream/moondream3.1-9b-a2b", "anthropic/claude-sonnet-5.5")),
    "decider": Role(("typesafe/jev-1.14", "anthropic/claude-haiku-5.5")),
    "seer": Role(("anthropic/claude-haiku-5.5", "anthropic/claude-sonnet-5.5")),
    "talker": Role(("anthropic/claude-haiku-5.5", "openai/gpt-6-luna")),
    "hearing": Role(("openai/whisper-large-v3-turbo", None)),
}


@dataclass(frozen=True)
class ChatAnswer:
    text: str
    data: Any            # the parsed JSON when a schema was given, else None
    model: str
    cost_usd: float
    seconds: float


@dataclass(frozen=True)
class Point:
    x: float             # fraction 0 to 1 of the picture's width, from the left
    y: float             # fraction 0 to 1 of its height, from the top


@dataclass(frozen=True)
class PointAnswer:
    points: list[Point]
    model: str
    cost_usd: float
    seconds: float


@dataclass(frozen=True)
class Box:
    left: float
    top: float
    right: float
    bottom: float        # fractions 0 to 1 of the picture's width and height, from the top left


@dataclass(frozen=True)
class BoxAnswer:
    boxes: list[Box]
    model: str
    cost_usd: float
    seconds: float


@dataclass(frozen=True)
class Question:
    """A decision to make: ``noul`` (how likely yes) or ``choice`` (one of ``options``)."""

    kind: str
    instructions: str
    options: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.kind == "box":
            raise ValueError("the box decision is not in this version; use detect()")
        if self.kind not in ("noul", "choice"):
            raise ValueError(f'a question is "noul" or "choice", not {self.kind!r}')
        if not isinstance(self.instructions, str) or not self.instructions.strip():
            raise ValueError("a question needs instructions")
        if len(self.instructions) > MAX_INSTRUCTIONS:
            raise ValueError(f"a question's instructions are at most {MAX_INSTRUCTIONS} characters")
        options = tuple(self.options)
        object.__setattr__(self, "options", options)
        if self.kind == "choice":
            if not 2 <= len(options) <= 8 or len(set(options)) != len(options):
                raise ValueError("a choice has 2 to 8 different options")
            if not all(isinstance(o, str) and o for o in options):
                raise ValueError("a choice's options are words")
        elif options:
            raise ValueError("a noul question has no options")


@dataclass(frozen=True)
class Decision:
    kind: str
    value: float | str | Box | None      # noul: the probability of yes; choice: the option
    probabilities: dict[str, float] | None
    confidence: float | None
    model: str


@dataclass(frozen=True)
class Transcript:
    text: str
    model: str
    cost_usd: float
    seconds: float


class Budget:
    """What a run may spend on models, in USD. Thread safe.

    A call reserves its worst cost before it sends (refused when that would pass ``max_usd``) and settles after.
    """

    def __init__(self, max_usd: float) -> None:
        if not isinstance(max_usd, (int, float)) or isinstance(max_usd, bool) or not math.isfinite(max_usd) \
                or max_usd < 0:
            raise ValueError("a budget is a number of dollars, 0 or more")
        self.max_usd = float(max_usd)
        self._spent = 0.0
        self._reserved = 0.0
        self._lock = threading.Lock()

    @property
    def spent_usd(self) -> float:
        with self._lock:
            return self._spent

    @property
    def left_usd(self) -> float:
        with self._lock:
            return max(0.0, self.max_usd - self._spent - self._reserved)

    def reserve(self, usd: float) -> bool:
        with self._lock:
            if self._spent + self._reserved + usd > self.max_usd + 1e-12:
                return False
            self._reserved += usd
            return True

    def settle(self, reserved_usd: float, spent_usd: float) -> None:
        with self._lock:
            self._reserved = max(0.0, self._reserved - reserved_usd)
            self._spent += max(0.0, spent_usd)

    def __repr__(self) -> str:
        return f"Budget(max_usd={self.max_usd:.2f}, spent_usd={self.spent_usd:.4f})"


class Pending:
    """A call running on one of the client's workers."""

    def __init__(self, future: concurrent.futures.Future[Any], state: _CallState) -> None:
        self._future = future
        self._state = state

    def done(self) -> bool:
        return self._future.done() or self._state.cancelled.is_set()

    def result(self, timeout_s: float | None = None) -> Any:
        """The answer, waiting up to ``timeout_s``; raises ``ModelError`` (``timeout`` when the wait ran out)."""
        if self._state.cancelled.is_set():
            raise ModelError("cancelled")
        try:
            return self._future.result(timeout=timeout_s)
        except concurrent.futures.TimeoutError:
            raise ModelError("timeout") from None
        except concurrent.futures.CancelledError:
            raise ModelError("cancelled") from None

    def cancel(self) -> None:
        """Stop waiting for it: its answer is dropped, and a connection still open is cut."""
        self._state.cancel()
        self._future.cancel()


# --------------------------------------------------------------------------- inside


class _Fail(Exception):
    """One HTTP call that failed: its kind, and whether it may have been billed."""

    def __init__(self, kind: str, *, status: int | None = None, billed: bool = True) -> None:
        super().__init__(kind)
        self.kind = kind
        self.status = status
        self.billed = billed


@dataclass(eq=False)
class _CallState:
    cancelled: threading.Event = field(default_factory=threading.Event)
    socks: set[socket.socket] = field(default_factory=set)
    cost_usd: float = 0.0
    lock: threading.Lock = field(default_factory=threading.Lock)

    def cancel(self) -> None:
        self.cancelled.set()
        with self.lock:
            socks = list(self.socks)
        for sock in socks:
            _shut(sock)


def _shut(sock: socket.socket | None) -> None:
    if sock is None:
        return
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass


def _tls_context() -> ssl.SSLContext:
    """certifi's roots when certifi is installed, else the system's."""
    try:
        import certifi
    except ImportError:
        return ssl.create_default_context()
    return ssl.create_default_context(cafile=certifi.where())


def _check_base(url: str) -> str:
    from monorobot.switches import is_loopback_http

    url = url.rstrip("/")
    parts = urllib.parse.urlsplit(url)
    if parts.scheme == "https" and parts.hostname and not parts.username and not parts.password:
        return url
    if is_loopback_http(url):
        return url
    raise ValueError("base_url is an https address, or a plain http one on this computer for a test")


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _fraction(value: Any) -> bool:
    return _number(value) and 0.0 <= value <= 1.0


def _is_type(name: str, value: Any) -> bool:
    return {
        "object": isinstance(value, dict),
        "array": isinstance(value, list),
        "string": isinstance(value, str),
        "number": _number(value),
        "integer": isinstance(value, int) and not isinstance(value, bool),
        "boolean": isinstance(value, bool),
        "null": value is None,
    }.get(name, True)


def fits_schema(schema: Any, value: Any) -> bool:
    """Whether ``value`` keeps the JSON schema's rules this client checks: types, enums, required and allowed
    properties, items, lengths and number ranges."""
    if not isinstance(schema, Mapping):
        return True
    if "enum" in schema and value not in schema["enum"]:
        return False
    kind = schema.get("type")
    kinds = kind if isinstance(kind, list) else [kind] if isinstance(kind, str) else []
    if kinds and not any(_is_type(k, value) for k in kinds):
        return False
    if isinstance(value, dict):
        props = schema.get("properties") or {}
        if any(name not in value for name in schema.get("required") or ()):
            return False
        if schema.get("additionalProperties") is False and set(value) - set(props):
            return False
        if not all(fits_schema(props[k], v) for k, v in value.items() if k in props):
            return False
    elif isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            return False
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            return False
        if "items" in schema and not all(fits_schema(schema["items"], v) for v in value):
            return False
    elif isinstance(value, str):
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            return False
        if "minLength" in schema and len(value) < schema["minLength"]:
            return False
    elif _number(value):
        if "minimum" in schema and value < schema["minimum"]:
            return False
        if "maximum" in schema and value > schema["maximum"]:
            return False
    return True


# Range and length rules some providers refuse in a strict schema; fits_schema checks every one of them here.
_LOCAL_RULES = frozenset({"minimum", "maximum", "minLength", "maxLength", "minItems", "maxItems"})
_SUBSCHEMA_MAPS = ("properties", "$defs", "definitions")
_SUBSCHEMA_LISTS = ("anyOf", "oneOf", "allOf")


def _wire_schema(schema: Any) -> Any:
    """The schema as a strict ``response_format`` sends it: without the range and length rules some
    providers refuse there. The answer is still checked against the whole schema (``fits_schema``)."""
    if not isinstance(schema, Mapping):
        return schema
    out: dict[str, Any] = {}
    for key, value in schema.items():
        if key in _LOCAL_RULES:
            continue
        if key in _SUBSCHEMA_MAPS and isinstance(value, Mapping):
            out[key] = {name: _wire_schema(sub) for name, sub in value.items()}
        elif key in _SUBSCHEMA_LISTS and isinstance(value, list):
            out[key] = [_wire_schema(sub) for sub in value]
        elif key == "items":
            out[key] = _wire_schema(value)
        else:
            out[key] = value
    return out


def parse_json_answer(text: str) -> Any:
    """The JSON in a model's answer, bare or in a code fence. Raises ``ValueError`` when there is none."""
    if not isinstance(text, str):
        raise ValueError("no text")
    found = _FENCE.match(text)
    return json.loads(found.group(1) if found else text.strip())


def _load_cv2() -> Any:
    try:
        from monorobot.opencv import load_cv2

        return load_cv2()
    except ImportError:
        return None


def encode_image(image: Image, *, min_side: int = 0) -> tuple[bytes, str]:
    """``(bytes, media type)`` as the client sends a picture: a JPEG at most 1,024 px on its long side (quality
    80), padded to at least ``min_side`` px on each side."""
    if isinstance(image, (bytes, bytearray, memoryview)):
        data = bytes(image)
        jpeg, png = data[:3] == b"\xff\xd8\xff", data[:8] == b"\x89PNG\r\n\x1a\n"
        if not (jpeg or png):
            raise ValueError("a picture is an RGB array, or JPEG or PNG bytes")
        cv2 = _load_cv2()
        if cv2 is None:
            if min_side:
                raise ValueError("padding a picture needs OpenCV (the camera extra)")
            return data, "image/jpeg" if jpeg else "image/png"
        bgr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("the picture's bytes could not be read")
    elif isinstance(image, np.ndarray):
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or 0 in image.shape:
            raise ValueError("a picture array is RGB uint8, shaped (height, width, 3)")
        cv2 = _load_cv2()
        if cv2 is None:
            raise ValueError("sending a picture array needs OpenCV (the camera extra)")
        bgr = np.ascontiguousarray(image[:, :, ::-1])
    else:
        raise ValueError("a picture is an RGB array, or JPEG or PNG bytes")
    height, width = bgr.shape[:2]
    if max(height, width) > MAX_IMAGE_SIDE:
        scale = MAX_IMAGE_SIDE / max(height, width)
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        bgr = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)
        height, width = bgr.shape[:2]
    if min_side and (height < min_side or width < min_side):
        pad_y, pad_x = max(0, min_side - height), max(0, min_side - width)
        bgr = cv2.copyMakeBorder(bgr, pad_y // 2, pad_y - pad_y // 2, pad_x // 2, pad_x - pad_x // 2,
                                 cv2.BORDER_CONSTANT, value=(0, 0, 0))
    ok, buffer = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
    if not ok:
        raise ValueError("the picture could not be made a JPEG")
    return buffer.tobytes(), "image/jpeg"


def _data_url(image: Image, *, min_side: int = 0) -> str:
    data, media = encode_image(image, min_side=min_side)
    return f"data:{media};base64,{base64.b64encode(data).decode('ascii')}"


def wav_bytes(samples: np.ndarray, sample_rate: int) -> bytes:
    """``samples`` (floats from -1 to 1, or int16; mono, or channels averaged) as a 16-bit mono WAV file."""
    array = np.asarray(samples)
    if array.ndim == 2:
        array = array.astype(np.float64).mean(axis=1) if array.dtype.kind == "f" else array.mean(axis=1)
    if array.ndim != 1:
        raise ValueError("audio samples are one channel, shaped (n,), or (n, channels)")
    if array.dtype.kind == "f":
        pcm = (np.clip(np.nan_to_num(array.astype(np.float64)), -1.0, 1.0) * 32767.0).round().astype("<i2")
    elif array.dtype.kind in "iu":
        pcm = np.clip(array, -32768, 32767).astype("<i2")
    else:
        raise ValueError("audio samples are numbers")
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(int(sample_rate))
        wav.writeframes(pcm.tobytes())
    return out.getvalue()


def _cost_of(payload: Mapping[str, Any]) -> float | None:
    usage = payload.get("usage")
    cost = usage.get("cost") if isinstance(usage, Mapping) else None
    return float(cost) if _number(cost) and cost >= 0 else None


def _error_words(payload: Any) -> str:
    error = payload.get("error") if isinstance(payload, Mapping) else None
    if isinstance(error, Mapping):
        return str(error.get("message") or "")
    return str(error or "")


POINT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"points": {"type": "array", "items": {
        "type": "object",
        "properties": {"x": {"type": "number", "minimum": 0, "maximum": 1},
                       "y": {"type": "number", "minimum": 0, "maximum": 1}},
        "required": ["x", "y"], "additionalProperties": False,
    }}},
    "required": ["points"], "additionalProperties": False,
}
DETECT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"objects": {"type": "array", "items": {
        "type": "object",
        "properties": {name: {"type": "number", "minimum": 0, "maximum": 1}
                       for name in ("x_min", "y_min", "x_max", "y_max")},
        "required": ["x_min", "y_min", "x_max", "y_max"], "additionalProperties": False,
    }}},
    "required": ["objects"], "additionalProperties": False,
}
_WHERE_WORDS = "fractions of width and height from the top left; an empty list if it is not in the picture"


# --------------------------------------------------------------------------- the client


class ModelClient:
    """Model calls through OpenRouter with the key of ``slot`` (or ``key``).

    ``base_url`` points it elsewhere (a stand-in in a test); else ``MONOROBOT_MODELS_URL`` where the test seams
    allow it; else OpenRouter. ``budget`` caps what this client spends. ``roles`` replaces or adds roles.
    """

    def __init__(self, key: str | None = None, *, slot: str = "model", app: str | None = None,
                 base_url: str | None = None, budget: Budget | None = None,
                 roles: Mapping[str, Role] | None = None) -> None:
        from monorobot import redact
        from monorobot.sdk.api_keys import api_key, protect

        if key is None:
            key = api_key(slot)
            assert key is not None
        else:
            key = key.strip()
            if not key:
                raise ValueError("the key is empty")
            protect(key)
        redact.register(key)
        self._key = key
        self.slot = slot
        self.app = app
        if base_url is None:
            from monorobot import switches

            base_url = switches.models_url() or OPENROUTER_URL
        self.base_url = _check_base(base_url)
        self.budget = budget
        self.roles: dict[str, Role] = {**ROLES, **(roles or {})}
        self._spent = 0.0
        self._lock = threading.Lock()
        self._closed = False
        self._active: set[_CallState] = set()
        self._pool: concurrent.futures.ThreadPoolExecutor | None = None
        self._local = threading.local()
        parts = urllib.parse.urlsplit(self.base_url)
        self._https = parts.scheme == "https"
        self._host = parts.hostname or ""
        self._port = parts.port or (443 if self._https else 80)
        self._prefix = parts.path.rstrip("/")
        self._tls = _tls_context() if self._https else None

    def __repr__(self) -> str:
        return f"ModelClient(base_url={self.base_url!r}, slot={self.slot!r}, app={self.app!r})"

    @property
    def spent_usd(self) -> float:
        """What this client's calls have cost so far, in USD."""
        with self._lock:
            return self._spent

    # ------------------------------------------------------------------ public calls

    def check_key(self, *, timeout_s: float = 5.0) -> dict[str, Any]:
        """``GET /api/v1/key``: the key's ``label``, ``limit`` and ``usage`` (USD). Logs usage and limit, never
        the key, and warns when the key has no credit limit."""
        state = self._state()
        payload = self._send_mapped(state, "GET", KEY_PATH, None, time.monotonic() + timeout_s, model=None)
        data = payload.get("data")
        if not isinstance(data, dict):
            raise ModelError("bad_answer")
        limit, usage = data.get("limit"), data.get("usage")
        log.info("OpenRouter key: usage $%s, limit %s", _usd(usage), "none" if limit is None else f"${_usd(limit)}")
        if limit is None:
            log.warning(NO_LIMIT_WORDS)
        return data

    def chat(self, prompt: str, *, role: str = "writer", system: str | None = None, images: Sequence[Image] = (),
             schema: Mapping[str, Any] | None = None, max_tokens: int = 800,
             timeout_s: float | None = None) -> ChatAnswer:
        """One answer from the role's model. With ``schema``, ``data`` holds the parsed JSON (fenced or bare)."""
        urls = [_data_url(image) for image in images]
        started = time.monotonic()

        def attempt(state: _CallState, model: str, reasoning: str | None, deadline: float) -> ChatAnswer:
            text, data = self._chat_once(state, role, model, reasoning, deadline, prompt=prompt, system=system,
                                         image_urls=urls, schema=schema, max_tokens=max_tokens)
            return ChatAnswer(text=text, data=data, model=model, cost_usd=state.cost_usd,
                              seconds=time.monotonic() - started)

        return self._with_fallback(role, CHAT_TIMEOUT_S if timeout_s is None else timeout_s, attempt)

    def point(self, image: Image, what: str, *, timeout_s: float = POINT_TIMEOUT_S) -> PointAnswer:
        """Where ``what`` is in the picture: its points, as fractions from the top left; empty when not found."""
        url = _data_url(image)
        started = time.monotonic()

        def attempt(state: _CallState, model: str, reasoning: str | None, deadline: float) -> PointAnswer:
            data = self._find(state, model, reasoning, deadline, url, what, "point", POINT_SCHEMA)
            points = [Point(float(p["x"]), float(p["y"])) for p in data["points"]]
            return PointAnswer(points=points, model=model, cost_usd=state.cost_usd,
                               seconds=time.monotonic() - started)

        return self._with_fallback("pointer", timeout_s, attempt)

    def detect(self, image: Image, what: str, *, timeout_s: float = POINT_TIMEOUT_S) -> BoxAnswer:
        """The boxes around each ``what`` in the picture, as fractions from the top left; empty when none."""
        url = _data_url(image)
        started = time.monotonic()

        def attempt(state: _CallState, model: str, reasoning: str | None, deadline: float) -> BoxAnswer:
            data = self._find(state, model, reasoning, deadline, url, what, "detect", DETECT_SCHEMA)
            boxes = [Box(float(o["x_min"]), float(o["y_min"]), float(o["x_max"]), float(o["y_max"]))
                     for o in data["objects"]]
            if any(b.left > b.right or b.top > b.bottom for b in boxes):
                raise _Fail("bad_answer")
            return BoxAnswer(boxes=boxes, model=model, cost_usd=state.cost_usd, seconds=time.monotonic() - started)

        return self._with_fallback("pointer", timeout_s, attempt)

    def decide(self, questions: Mapping[str, Question], *, image: Image | None = None,
               state: Sequence[str] = (), timeout_s: float = DECIDE_TIMEOUT_S) -> dict[str, Decision]:
        """Each question answered, by name: a noul's ``value`` is the probability of yes, a choice's the option."""
        if not questions:
            raise ValueError("decide() needs at least one question")
        for name, question in questions.items():
            if not isinstance(question, Question):
                raise ValueError(f"question {name!r} is not a Question")
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,40}", name):
                raise ValueError(f"a question's name is a short word: {name!r}")
        texts = [str(s) for s in state]
        url = _data_url(image, min_side=DECIDER_MIN_SIDE) if image is not None else None

        def attempt(call: _CallState, model: str, reasoning: str | None, deadline: float) -> dict[str, Decision]:
            if model.startswith("typesafe/"):
                return self._decide_jev(call, model, deadline, questions, texts, url)
            return self._decide_chat(call, model, reasoning, deadline, questions, texts, url)

        return self._with_fallback("decider", timeout_s, attempt)

    def transcribe(self, samples: np.ndarray, sample_rate: int, *, language: str | None = "en",
                   timeout_s: float = TRANSCRIBE_TIMEOUT_S) -> Transcript:
        """The words in ``samples`` (mono, at ``sample_rate``), at most 30 s of them."""
        if not isinstance(sample_rate, int) or isinstance(sample_rate, bool) or sample_rate <= 0:
            raise ValueError("sample_rate is a whole number of samples a second")
        count = int(np.asarray(samples).shape[0]) if np.asarray(samples).ndim else 0
        if count == 0:
            raise ValueError("there is no audio to transcribe")
        seconds_of_audio = count / sample_rate
        if seconds_of_audio > MAX_AUDIO_S:
            raise ValueError(f"at most {MAX_AUDIO_S:g} s of audio a call")
        audio = base64.b64encode(wav_bytes(samples, sample_rate)).decode("ascii")
        reserve = AUDIO_USD_PER_10_S * math.ceil(seconds_of_audio / 10.0)
        started = time.monotonic()

        def attempt(state: _CallState, model: str, reasoning: str | None, deadline: float) -> Transcript:
            body: dict[str, Any] = {"model": model, "input_audio": {"data": audio, "format": "wav"}}
            if language:
                body["language"] = language
            payload = self._paid(state, "hearing", model, TRANSCRIPTIONS_PATH, body, deadline, reserve)
            text = payload.get("text")
            if not isinstance(text, str):
                raise _Fail("bad_answer")
            return Transcript(text=text.strip(), model=model, cost_usd=state.cost_usd,
                              seconds=time.monotonic() - started)

        return self._with_fallback("hearing", timeout_s, attempt)

    def background(self, method: str, /, *args: Any, **kwargs: Any) -> Pending:
        """Run ``method`` (``"chat"``, ``"point"``, ``"detect"``, ``"decide"``, ``"transcribe"``,
        ``"check_key"``) on one of at most four workers; its ``Pending`` holds the answer."""
        if method not in ("chat", "point", "detect", "decide", "transcribe", "check_key"):
            raise ValueError(f"{method!r} is not a model call")
        target: Callable[..., Any] = getattr(self, method)
        state = _CallState()
        with self._lock:
            if self._closed:
                raise ModelError("cancelled")
            if self._pool is None:
                self._pool = concurrent.futures.ThreadPoolExecutor(MAX_WORKERS, thread_name_prefix="model-call")
            pool = self._pool

        def run() -> Any:
            self._local.state = state
            try:
                return target(*args, **kwargs)
            finally:
                self._local.state = None

        return Pending(pool.submit(run), state)

    def close(self) -> None:
        """Cut every call still waiting and drop its answer; later calls raise ``ModelError`` (``cancelled``)."""
        with self._lock:
            self._closed = True
            active = list(self._active)
            pool, self._pool = self._pool, None
        for state in active:
            state.cancel()
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)

    # ------------------------------------------------------------------ how a call runs

    def _state(self) -> _CallState:
        found = getattr(self._local, "state", None)
        state = found if isinstance(found, _CallState) else _CallState()
        with self._lock:
            if self._closed:
                state.cancel()
            self._active.add(state)
        return state

    def _done(self, state: _CallState) -> None:
        with self._lock:
            self._active.discard(state)

    def _role(self, name: str) -> Role:
        role = self.roles.get(name)
        if role is None:
            raise ValueError(f"{name!r} is not a model role; the roles are {', '.join(sorted(self.roles))}")
        return role

    def _with_fallback(self, role_name: str, timeout_s: float, attempt: Callable[..., Any]) -> Any:
        """The first model within one deadline; on a failure another model may not have, the fallback within a
        fresh one. The error raised is the last model's own."""
        role = self._role(role_name)
        first, second = role.models
        state = self._state()
        try:
            try:
                return attempt(state, first, role.reasoning, time.monotonic() + timeout_s)
            except _Fail as failed:
                if failed.kind in _NO_FALLBACK or second is None or state.cancelled.is_set():
                    raise self._error(failed, first) from None
                log.info("model call: role %s, %s failed (%s); trying %s", role_name, first, failed.kind, second)
            try:
                return attempt(state, second, role.fallback_reasoning, time.monotonic() + timeout_s)
            except _Fail as failed:
                raise self._error(failed, second) from None
        finally:
            self._done(state)

    def _error(self, failed: _Fail, model: str) -> ModelError:
        if failed.kind == "budget":
            words = WORDS["budget"].format(max_usd=self.budget.max_usd if self.budget else 0.0)
            return ModelError("budget", model=model, words=words)
        return ModelError(failed.kind, status=failed.status, model=model)

    def _price(self, role_name: str, model: str) -> tuple[float, float]:
        if model in PRICES:
            return PRICES[model]
        role = self.roles.get(role_name)
        if role is not None and role.price_per_m is not None:
            return role.price_per_m
        return UNKNOWN_PRICE_PER_M

    def reservation(self, role_name: str, model: str, text: str, images: int, max_tokens: int) -> float:
        """The worst cost of one text or picture call, in USD, as the budget reserves it."""
        price_in, price_out = self._price(role_name, model)
        tokens_in = len(text) / CHARS_PER_TOKEN + TOKENS_PER_IMAGE * images
        return (tokens_in * price_in + max_tokens * price_out) / 1_000_000

    def _paid(self, state: _CallState, role_name: str, model: str, path: str, body: dict[str, Any],
              deadline: float, reserve: float) -> dict[str, Any]:
        """One POST that reserves ``reserve`` first and settles after: at ``usage.cost`` when the answer has it,
        else at the whole reservation (nothing when the call surely ran nowhere)."""
        if state.cancelled.is_set():
            raise _Fail("cancelled", billed=False)
        if self.budget is not None and not self.budget.reserve(reserve):
            raise _Fail("budget", billed=False)
        started = time.monotonic()
        try:
            payload = self._send_mapped(state, "POST", path, body, deadline, model=model, raw_fail=True)
        except _Fail as failed:
            self._settle(state, reserve, reserve if failed.billed else 0.0)
            log.info("model call: role %s, model %s: %s after %.2f s", role_name, model, failed.kind,
                     time.monotonic() - started)
            raise
        cost = _cost_of(payload)
        if state.cancelled.is_set():
            self._settle(state, reserve, reserve if cost is None else cost)
            raise _Fail("cancelled", billed=False)
        self._settle(state, reserve, reserve if cost is None else cost)
        log.info("model call: role %s, model %s: %.2f s, $%.5f%s", role_name, model, time.monotonic() - started,
                 reserve if cost is None else cost, "" if cost is not None else " (reserved; the answer gave no cost)")
        return payload

    def _settle(self, state: _CallState, reserved: float, spent: float) -> None:
        if self.budget is not None:
            self.budget.settle(reserved, spent)
        with self._lock:
            self._spent += spent
        state.cost_usd += spent

    def _chat_once(self, state: _CallState, role_name: str, model: str, reasoning: str | None, deadline: float, *,
                   prompt: str, system: str | None, image_urls: Sequence[str], schema: Mapping[str, Any] | None,
                   max_tokens: int, parse_json: bool = False) -> tuple[str, Any]:
        """One chat: with a schema, and once more without it (the schema in the system text) when no provider
        takes it, inside the same deadline."""
        try:
            return self._chat_post(state, role_name, model, reasoning, deadline, prompt, system, image_urls,
                                   schema, max_tokens, strict=schema is not None, parse_json=parse_json)
        except _Fail as failed:
            if failed.kind != "unsupported" or schema is None:
                raise
        written = (system + "\n\n" if system else "") + (
            "Answer with JSON only, no other words, matching this JSON schema:\n" + json.dumps(schema))
        try:
            return self._chat_post(state, role_name, model, reasoning, deadline, prompt, written, image_urls,
                                   schema, max_tokens, strict=False, parse_json=True)
        except _Fail as failed:
            if failed.kind == "unsupported":
                raise _Fail("unavailable", status=failed.status, billed=False) from None
            raise

    def _chat_post(self, state: _CallState, role_name: str, model: str, reasoning: str | None, deadline: float,
                   prompt: str, system: str | None, image_urls: Sequence[str], schema: Mapping[str, Any] | None,
                   max_tokens: int, *, strict: bool, parse_json: bool) -> tuple[str, Any]:
        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        if image_urls:
            content: Any = [{"type": "text", "text": prompt},
                            *({"type": "image_url", "image_url": {"url": url}} for url in image_urls)]
        else:
            content = prompt
        messages.append({"role": "user", "content": content})
        body: dict[str, Any] = {"model": model, "messages": messages, "max_tokens": int(max_tokens),
                                "usage": {"include": True}}
        if reasoning is not None:
            body["reasoning"] = {"effort": reasoning}
        if strict and schema is not None:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "answer", "strict": True,
                                                       "schema": _wire_schema(schema)}}
        reserve = self.reservation(role_name, model, prompt + (system or ""), len(image_urls), int(max_tokens))
        payload = self._paid(state, role_name, model, CHAT_PATH, body, deadline, reserve)
        text = _content_of(payload)
        if schema is None and not parse_json:
            return text, None
        try:
            data = parse_json_answer(text)
        except ValueError:
            raise _Fail("bad_answer") from None
        if schema is not None and not fits_schema(schema, data):
            raise _Fail("bad_answer")
        return text, data

    def _find(self, state: _CallState, model: str, reasoning: str | None, deadline: float, url: str, what: str,
              verb: str, schema: Mapping[str, Any]) -> Any:
        """Moondream's ``/point`` or ``/detect``; any other model, a chat with a schema for the same shape."""
        if model.startswith("moondream/"):
            prompt = f"/{verb} " + json.dumps({"object": what})
            _, data = self._chat_once(state, "pointer", model, reasoning, deadline, prompt=prompt, system=None,
                                      image_urls=[url], schema=None, max_tokens=POINT_MAX_TOKENS, parse_json=True)
            if not fits_schema(schema, data):
                raise _Fail("bad_answer")
            return data
        if verb == "point":
            prompt = (f"Point at {json.dumps(what)} in the picture: give the middle of each one as x and y, "
                      f"{_WHERE_WORDS}.")
        else:
            prompt = (f"Find each {json.dumps(what)} in the picture: give its box as x_min, y_min, x_max and y_max, "
                      f"{_WHERE_WORDS}.")
        _, data = self._chat_once(state, "pointer", model, reasoning, deadline, prompt=prompt, system=None,
                                  image_urls=[url], schema=schema, max_tokens=POINT_MAX_TOKENS)
        return data

    def _decide_jev(self, state: _CallState, model: str, deadline: float, questions: Mapping[str, Question],
                    texts: Sequence[str], url: str | None) -> dict[str, Decision]:
        parts: list[dict[str, Any]] = [{"type": "text", "text": text} for text in texts]
        if url is not None:
            parts.append({"type": "image_url", "image_url": {"url": url}})
        asked: dict[str, Any] = {}
        for name, question in questions.items():
            entry: dict[str, Any] = {"type": question.kind, "instructions": question.instructions}
            if question.kind == "choice":
                entry["criteria"] = {option: None for option in question.options}
            asked[name] = entry
        body = {"model": model, "state": parts, "questions": asked}
        words = "".join(texts) + "".join(q.instructions for q in questions.values())
        reserve = self.reservation("decider", model, words, 1 if url else 0, DECIDE_MAX_TOKENS)
        payload = self._paid(state, "decider", model, DECISIONS_PATH, body, deadline, reserve)
        answers = payload.get("answers")
        if not isinstance(answers, dict):
            raise _Fail("bad_answer")
        out: dict[str, Decision] = {}
        for name, question in questions.items():
            answer = answers.get(name)
            if not isinstance(answer, dict):
                raise _Fail("bad_answer")
            # OpenRouter puts the answer under the kind's own name (measured 2026-11-11):
            # {"type": "noul", "noul": 0.97}, {"type": "choice", "choice": "white", "probabilities": .., ..}.
            # "value" is the shape this client was first written against; it is still read.
            value = answer[question.kind] if question.kind in answer else answer.get("value")
            if question.kind == "noul":
                if not _fraction(value):
                    raise _Fail("bad_answer")
                out[name] = Decision("noul", float(value), None, _maybe_fraction(answer.get("confidence")), model)
            else:
                if value not in question.options:
                    raise _Fail("bad_answer")
                probabilities = answer.get("probabilities")
                if probabilities is not None and not (
                        isinstance(probabilities, dict)
                        and all(k in question.options and _fraction(v) for k, v in probabilities.items())):
                    raise _Fail("bad_answer")
                out[name] = Decision("choice", value,
                                     {k: float(v) for k, v in probabilities.items()} if probabilities else None,
                                     _maybe_fraction(answer.get("confidence")), model)
        return out

    def _decide_chat(self, state: _CallState, model: str, reasoning: str | None, deadline: float,
                     questions: Mapping[str, Question], texts: Sequence[str], url: str | None) -> dict[str, Decision]:
        props: dict[str, Any] = {}
        lines = []
        for name, question in questions.items():
            if question.kind == "noul":
                props[name] = {"type": "number", "minimum": 0, "maximum": 1}
                lines.append(f"- {name}: the probability (0 to 1) that this is true: {question.instructions}")
            else:
                props[name] = {"type": "string", "enum": list(question.options)}
                lines.append(f"- {name}: one of {', '.join(question.options)}: {question.instructions}")
        schema = {"type": "object", "properties": props, "required": list(questions), "additionalProperties": False}
        prompt = "\n".join([*texts, "Answer each question:", *lines])
        _, data = self._chat_once(state, "decider", model, reasoning, deadline, prompt=prompt, system=None,
                                  image_urls=[url] if url else [], schema=schema, max_tokens=DECIDE_MAX_TOKENS)
        return {
            name: Decision(question.kind, float(data[name]) if question.kind == "noul" else data[name], None, None,
                           model)
            for name, question in questions.items()
        }

    # ------------------------------------------------------------------ the wire

    def _headers(self, has_body: bool) -> dict[str, str]:
        from monorobot import __version__

        headers = {
            "Authorization": f"Bearer {self._key}",
            "Accept": "application/json",
            "HTTP-Referer": REFERER,
            "User-Agent": f"monorobot/{__version__}",
            "Connection": "close",
        }
        if has_body:
            headers["Content-Type"] = "application/json"
        if self.app:
            headers["X-Title"] = self.app
        return headers

    def _send_mapped(self, state: _CallState, method: str, path: str, body: Any, deadline: float, *,
                     model: str | None, raw_fail: bool = False) -> dict[str, Any]:
        """One request and its answer as a JSON object. Failures raise ``_Fail`` (``raw_fail``) or ``ModelError``."""
        try:
            status, payload = self._exchange(state, method, path, body, deadline)
            _check_status(status, payload, schema_sent=isinstance(body, dict) and "response_format" in body)
            return payload
        except _Fail as failed:
            if raw_fail:
                raise
            raise self._error(failed, model or "") from None
        finally:
            if not raw_fail:
                self._done(state)

    def _exchange(self, state: _CallState, method: str, path: str, body: Any,
                  deadline: float) -> tuple[int, dict[str, Any]]:
        if state.cancelled.is_set():
            raise _Fail("cancelled", billed=False)
        left = deadline - time.monotonic()
        if left <= 0:
            raise _Fail("timeout", billed=False)
        data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
        conn: http.client.HTTPConnection
        if self._https:
            conn = http.client.HTTPSConnection(self._host, self._port, timeout=left, context=self._tls)
        else:
            conn = http.client.HTTPConnection(self._host, self._port, timeout=left)
        sent = False
        timer: threading.Timer | None = None
        sock: socket.socket | None = None
        try:
            _connect_within(conn, state, deadline)
            sock = conn.sock
            with state.lock:
                state.socks.add(sock)
            if state.cancelled.is_set():
                raise _Fail("cancelled", billed=False)
            # The deadline holds whatever the connection does: at it, the socket is shut.
            timer = threading.Timer(max(0.0, deadline - time.monotonic()), _shut, (sock,))
            timer.daemon = True
            timer.start()
            _bound(sock, deadline)
            conn.request(method, self._prefix + path, body=data, headers=self._headers(data is not None))
            sent = True
            _bound(sock, deadline)
            response = conn.getresponse()
            raw = _read_all(response, sock, deadline)
            status = response.status
        except _Fail:
            raise
        except TimeoutError:
            raise _Fail("timeout", billed=sent) from None
        except (OSError, http.client.HTTPException, ValueError):
            if state.cancelled.is_set():
                raise _Fail("cancelled", billed=sent) from None
            if time.monotonic() >= deadline:
                raise _Fail("timeout", billed=sent) from None
            raise _Fail("unavailable", billed=sent) from None
        finally:
            if timer is not None:
                timer.cancel()
            conn.close()
            if sock is not None:
                with state.lock:
                    state.socks.discard(sock)
        if 300 <= status < 400:
            raise _Fail("unavailable", status=status, billed=False)
        try:
            payload = json.loads(raw.decode("utf-8")) if raw else {}
        except (UnicodeDecodeError, ValueError):
            if status == 200:
                raise _Fail("bad_answer", status=status) from None
            payload = {}
        if not isinstance(payload, dict):
            if status == 200:
                raise _Fail("bad_answer", status=status)
            payload = {}
        return status, payload


def _connect_within(conn: http.client.HTTPConnection, state: _CallState, deadline: float) -> None:
    """``conn.connect()`` inside the deadline, and given up at once on ``cancel()``.

    Finding the host's address (``getaddrinfo``) ignores every socket timeout and can block for tens of
    seconds once the network is gone, so the connect runs on its own thread and the call waits for it only
    until the deadline. A connect that ends after the call gave up closes its own socket.
    """
    lock = threading.Lock()
    done = threading.Event()
    outcome: dict[str, Any] = {}

    def connect() -> None:
        try:
            conn.connect()
        except BaseException as exc:  # handed to the caller as it is
            outcome["error"] = exc
        with lock:
            done.set()
            if outcome.get("abandoned"):
                conn.close()

    threading.Thread(target=connect, daemon=True, name="models-connect").start()
    while not done.wait(min(0.05, max(0.0, deadline - time.monotonic()))):
        late = time.monotonic() >= deadline
        if late or state.cancelled.is_set():
            with lock:
                if not done.is_set():
                    outcome["abandoned"] = True
                    raise _Fail("timeout" if late else "cancelled", billed=False)
            break
    error = outcome.get("error")
    if isinstance(error, TimeoutError):
        raise _Fail("timeout", billed=False)
    if isinstance(error, OSError):
        raise _Fail("unavailable", billed=False)
    if error is not None:
        raise error


def _bound(sock: socket.socket | None, deadline: float) -> None:
    left = deadline - time.monotonic()
    if left <= 0:
        raise _Fail("timeout")
    if sock is not None:
        sock.settimeout(left)


def _read_all(response: http.client.HTTPResponse, sock: socket.socket | None, deadline: float) -> bytes:
    """The body as it comes, each wait bounded by the time left, at most ``MAX_ANSWER_BYTES``."""
    chunks: list[bytes] = []
    total = 0
    while not response.isclosed():
        _bound(sock, deadline)
        chunk = response.read1(65536)
        if not chunk:
            break
        total += len(chunk)
        if total > MAX_ANSWER_BYTES:
            raise _Fail("bad_answer")
        chunks.append(chunk)
    if response.length:      # http.client counts down what the answer said it would send
        raise _Fail("unavailable")
    return b"".join(chunks)


def _check_status(status: int, payload: Mapping[str, Any], *, schema_sent: bool) -> None:
    words = _error_words(payload)
    if status == 200 and "error" not in payload:
        return
    if schema_sent and status in (200, 400, 404, 422, 503) and _SCHEMA_WORDS.search(words):
        raise _Fail("unsupported", status=status, billed=False)
    if schema_sent and status == 400:
        # A provider may refuse a rule inside the schema in its own words; the plain retry costs one request.
        raise _Fail("unsupported", status=status, billed=False)
    if status == 200:
        # An error inside a 200: the model failed while answering, and may have been billed.
        raise _Fail("unavailable", status=status)
    if status in (401, 403):
        raise _Fail("key_rejected", status=status, billed=False)
    if status == 402:
        raise _Fail("no_credit", status=status, billed=False)
    if status == 429:
        raise _Fail("rate_limited", status=status, billed=False)
    if status == 408:
        raise _Fail("timeout", status=status)
    if status >= 500:
        raise _Fail("unavailable", status=status)
    raise _Fail("unavailable", status=status, billed=False)


def _content_of(payload: Mapping[str, Any]) -> str:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise _Fail("bad_answer")
    message = choices[0].get("message")
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, list):          # parts: keep the text ones
        content = "".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    if not isinstance(content, str) or not content.strip():
        raise _Fail("bad_answer")
    return content


def _maybe_fraction(value: Any) -> float | None:
    return float(value) if _fraction(value) else None


def _usd(value: Any) -> str:
    return f"{float(value):.2f}" if _number(value) else "?"


__all__ = [
    "CHAT_TIMEOUT_S",
    "DECIDE_TIMEOUT_S",
    "NO_LIMIT_WORDS",
    "OPENROUTER_URL",
    "POINT_TIMEOUT_S",
    "PRICES",
    "ROLES",
    "TRANSCRIBE_TIMEOUT_S",
    "UNKNOWN_PRICE_PER_M",
    "WORDS",
    "Box",
    "BoxAnswer",
    "Budget",
    "ChatAnswer",
    "Decision",
    "Image",
    "ModelClient",
    "ModelError",
    "Pending",
    "Point",
    "PointAnswer",
    "Question",
    "Role",
    "Transcript",
    "encode_image",
    "fits_schema",
    "parse_json_answer",
    "wav_bytes",
]

"""Minimal HTTP helpers on ``urllib``: JSON calls and streamed downloads for the store.

Every redirect followed here stays on http(s), never downgrades https to http, carries no userinfo, and drops
``Authorization`` when it changes origin (urllib's default handler would forward it anywhere).
"""

from __future__ import annotations

import http.client
import json
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping
from typing import Any, NamedTuple

from monorobot import __version__ as MONOROBOT_VERSION
from monorobot.store.errors import NetworkError, ResponseTooLarge, StoreError

USER_AGENT = f"monorobot/{MONOROBOT_VERSION}"
DEFAULT_TIMEOUT = 30.0
DEFAULT_MAX_RESPONSE_BYTES = 16 * 1024**2

# ValueError: http.client refuses header values or URLs with control characters.
_TRANSPORT_ERRORS = (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError, ValueError)
_DEFAULT_PORTS = {"http": 80, "https": 443}


class HTTPResult(NamedTuple):
    status: int
    headers: Mapping[str, str]
    body: bytes


def origin(url: str) -> tuple[str, str, int]:
    """``(scheme, host, port)`` with the default port filled in: the unit credentials are scoped to."""
    parts = urllib.parse.urlsplit(url)
    scheme = parts.scheme.lower()
    try:
        port = parts.port
    except ValueError:
        port = None
    return scheme, (parts.hostname or "").lower(), port or _DEFAULT_PORTS.get(scheme, 0)


def redact(url: str) -> str:
    """``url`` without its query string and fragment: pre-signed URLs carry credentials there."""
    try:
        parts = urllib.parse.urlsplit(url)
    except ValueError:
        return "<invalid url>"
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))


class _SafeRedirect(urllib.request.HTTPRedirectHandler):
    """Follow redirects, but never to a weaker scheme and never with credentials across origins."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        target = urllib.parse.urlsplit(newurl)
        source = urllib.parse.urlsplit(req.full_url)
        if target.scheme not in ("http", "https"):
            raise NetworkError(f"refusing redirect from {redact(req.full_url)} to a {target.scheme or 'relative'} URL")
        if source.scheme == "https" and target.scheme != "https":
            raise NetworkError(f"refusing redirect from {redact(req.full_url)} to plain http")
        if target.username is not None or target.password is not None:
            raise NetworkError(f"refusing redirect from {redact(req.full_url)} to a URL with credentials")
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and origin(newurl) != origin(req.full_url):
            new.remove_header("Authorization")
        return new


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Hand every 3xx back untouched.

    Overriding the status handlers, not ``redirect_request``, keeps urllib from parsing ``Location`` itself,
    so a malformed one reaches the caller as data instead of a ValueError.
    """

    def http_error_302(self, req, fp, code, msg, headers):  # type: ignore[override]
        return None

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


_opener = urllib.request.build_opener(_SafeRedirect)
_no_redirect_opener = urllib.request.build_opener(_NoRedirect)


def _build_request(
    method: str,
    url: str,
    *,
    headers: Mapping[str, str] | None,
    data: Any,
    token: str | None,
    label: str | None = None,
) -> urllib.request.Request:
    try:
        req = urllib.request.Request(url, method=method, data=data)
    except ValueError as exc:
        # A relative or schemeless URL. The error's text quotes the URL, so it is not echoed.
        raise NetworkError(f"{method} {label or redact(url)}: not an absolute http(s) URL") from exc
    req.add_header("User-Agent", USER_AGENT)
    for key, value in (headers or {}).items():
        if key.lower() == "authorization":
            # Sent to this URL only; urllib never copies unredirected headers.
            req.add_unredirected_header(key, value)
        else:
            req.add_header(key, value)
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    return req


def _transport_error(method: str, label: str, exc: BaseException) -> NetworkError:
    # ValueError and InvalidURL from http.client quote the header value or request path, which may be a
    # credential or a signed query. Never echo them.
    hidden = isinstance(exc, ValueError | http.client.InvalidURL)
    detail = "invalid request (bad header or URL)" if hidden else str(exc)
    return NetworkError(f"{method} {label}: {detail}")


def _read_capped(resp: Any, max_bytes: int, url: str) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        block = resp.read(min(1024 * 1024, max_bytes - total + 1))
        if not block:
            break
        total += len(block)
        if total > max_bytes:
            raise ResponseTooLarge(f"response from {redact(url)} exceeds {max_bytes} bytes — refusing to buffer it")
        chunks.append(block)
    return b"".join(chunks)


def request(
    method: str,
    url: str,
    *,
    headers: Mapping[str, str] | None = None,
    data: Any = None,
    token: str | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    max_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
    follow_redirects: bool = True,
) -> HTTPResult:
    """Perform one request and return ``(status, headers, body)``.

    HTTP error statuses are returned, not raised. Only transport failures raise, as ``NetworkError``.
    The body is capped at ``max_bytes``.
    """
    req = _build_request(method, url, headers=headers, data=data, token=token)
    opener = _opener if follow_redirects else _no_redirect_opener
    try:
        with opener.open(req, timeout=timeout) as resp:
            return HTTPResult(resp.status, resp.headers, _read_capped(resp, max_bytes, url))
    except urllib.error.HTTPError as exc:
        try:
            body = _read_capped(exc, max_bytes, url)
        except StoreError:
            raise
        except Exception:  # noqa: BLE001
            body = b""
        return HTTPResult(exc.code, exc.headers, body)
    except _TRANSPORT_ERRORS as exc:
        raise _transport_error(method, redact(url), exc) from exc


def request_json(
    method: str,
    url: str,
    *,
    payload: Any | None = None,
    headers: Mapping[str, str] | None = None,
    token: str | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    follow_redirects: bool = True,
) -> tuple[int, Any, Mapping[str, str]]:
    """JSON in, JSON out. Returns ``(status, parsed_body_or_None, headers)``."""
    data = None
    merged = dict(headers or {})
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        merged["Content-Type"] = "application/json"
    result = request(
        method, url, headers=merged, data=data, token=token, timeout=timeout, follow_redirects=follow_redirects,
    )
    parsed: Any = None
    if result.body:
        try:
            parsed = json.loads(result.body.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            parsed = None
    return result.status, parsed, result.headers


def request_no_redirect(
    method: str,
    url: str,
    *,
    headers: Mapping[str, str] | None = None,
    token: str | None = None,
    timeout: float = DEFAULT_TIMEOUT,
) -> HTTPResult:
    """Like ``request`` but returns a 3xx instead of following it: the caller decides where its credential goes."""
    req = _build_request(method, url, headers=headers, data=None, token=token)
    try:
        with _no_redirect_opener.open(req, timeout=timeout) as resp:
            return HTTPResult(resp.status, resp.headers, _read_capped(resp, 1024**2, url))
    except urllib.error.HTTPError as exc:
        return HTTPResult(exc.code, exc.headers, b"")
    except _TRANSPORT_ERRORS as exc:
        raise _transport_error(method, redact(url), exc) from exc


def open_stream(
    url: str,
    *,
    headers: Mapping[str, str] | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    label: str | None = None,
    follow_redirects: bool = True,
) -> Any:
    """Open a GET and return the live response for streaming reads; the caller closes it.

    HTTP error statuses come back as the response object with ``.status`` set, as in ``request``.
    ``label`` names the download in errors instead of ``url``, which may be a pre-signed link.
    """
    shown = label or redact(url)
    req = _build_request("GET", url, headers=headers, data=None, token=None, label=shown)
    try:
        return (_opener if follow_redirects else _no_redirect_opener).open(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        return exc
    except _TRANSPORT_ERRORS as exc:
        raise _transport_error("GET", shown, exc) from exc


__all__ = [
    "DEFAULT_MAX_RESPONSE_BYTES",
    "DEFAULT_TIMEOUT",
    "USER_AGENT",
    "HTTPResult",
    "open_stream",
    "origin",
    "redact",
    "request",
    "request_json",
    "request_no_redirect",
]

"""``monorobot.store.http``: redirect hygiene and credential hiding.

Two origins on 127.0.0.1 (A and B, on different ports) answer scripted redirects and record the headers they got.
"""

from __future__ import annotations

import threading
import urllib.request
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from monorobot.store import http
from monorobot.store.errors import NetworkError, StoreError

TIMEOUT = 5.0
SECRET = "SECRET"


class _RouteHandler(BaseHTTPRequestHandler):
    server: _Origin  # type: ignore[assignment]

    def log_message(self, *_args: Any) -> None:
        return

    def _answer(self, *, body_allowed: bool) -> None:
        srv = self.server
        length = int(self.headers.get("Content-Length") or 0)
        if length:
            self.rfile.read(length)
        with srv.lock:
            srv.requests.append((self.command, self.path, {k.lower(): v for k, v in self.headers.items()}))
            status, headers, body = srv.routes.get(self.path, (404, {}, b"no such route"))
        self.send_response(status)
        for key, value in headers.items():
            self.send_header(key, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if body_allowed:
            self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        self._answer(body_allowed=True)

    def do_POST(self) -> None:  # noqa: N802
        self._answer(body_allowed=True)

    def do_HEAD(self) -> None:  # noqa: N802
        self._answer(body_allowed=False)


class _Origin(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _RouteHandler)
        self.routes: dict[str, tuple[int, dict[str, str], bytes]] = {}
        self.requests: list[tuple[str, str, dict[str, str]]] = []
        self.lock = threading.Lock()
        self._thread = threading.Thread(target=lambda: self.serve_forever(poll_interval=0.05), daemon=True)
        self._thread.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"

    def redirect(self, path: str, location: str, code: int = 302) -> None:
        self.routes[path] = (code, {"Location": location}, b"")

    def seen(self, path: str) -> list[dict[str, str]]:
        """Headers of every request this origin received for ``path``."""
        with self.lock:
            return [h for _m, p, h in self.requests if p == path]

    def stop(self) -> None:
        self.shutdown()
        self.server_close()


@pytest.fixture
def origins() -> Iterator[tuple[_Origin, _Origin]]:
    a, b = _Origin(), _Origin()
    a.routes["/landing"] = (200, {}, b"from A")
    b.routes["/landing"] = (200, {}, b"from B")
    a.redirect("/to-b", f"{b.url}/landing")
    for code in (301, 302, 303, 307, 308):
        a.redirect(f"/to-b/{code}", f"{b.url}/landing", code)
    a.redirect("/self", f"{a.url}/landing")
    a.redirect("/self-relative", "/landing")
    a.redirect("/self-then-b", f"{a.url}/to-b")
    a.redirect("/to-userinfo", f"http://user:pw@127.0.0.1:{b.server_address[1]}/landing")
    try:
        yield a, b
    finally:
        a.stop()
        b.stop()


def _auth(headers: dict[str, str]) -> str | None:
    return headers.get("authorization")


@pytest.mark.parametrize("method", ["GET", "HEAD"])
@pytest.mark.parametrize("code", [301, 302, 303, 307, 308])
def test_token_never_follows_a_redirect_to_another_origin(origins, code: int, method: str) -> None:
    a, b = origins
    result = http.request(method, f"{a.url}/to-b/{code}", token=SECRET, timeout=TIMEOUT)

    assert result.status == 200
    if method == "GET":
        assert result.body == b"from B"                      # the redirect really was followed
    assert [_auth(h) for h in a.seen(f"/to-b/{code}")] == [f"Bearer {SECRET}"]
    landed = b.seen("/landing")
    assert len(landed) == 1
    assert _auth(landed[0]) is None
    assert all(SECRET not in value for value in landed[0].values())


@pytest.mark.parametrize("path", ["/self", "/self-relative"])
def test_token_survives_a_same_origin_redirect(origins, path: str) -> None:
    a, b = origins
    result = http.request("GET", f"{a.url}{path}", token=SECRET, timeout=TIMEOUT)

    assert (result.status, result.body) == (200, b"from A")
    assert [_auth(h) for h in a.seen(path)] == [f"Bearer {SECRET}"]
    assert [_auth(h) for h in a.seen("/landing")] == [f"Bearer {SECRET}"]
    assert b.requests == []


def test_token_kept_on_the_same_origin_hop_then_dropped_at_the_cross_origin_hop(origins) -> None:
    a, b = origins
    result = http.request("GET", f"{a.url}/self-then-b", token=SECRET, timeout=TIMEOUT)

    assert result.body == b"from B"
    assert [_auth(h) for h in a.seen("/self-then-b")] == [f"Bearer {SECRET}"]
    assert [_auth(h) for h in a.seen("/to-b")] == [f"Bearer {SECRET}"]
    assert [_auth(h) for h in b.seen("/landing")] == [None]


def test_request_json_drops_the_token_across_origins_too(origins) -> None:
    a, b = origins
    b.routes["/data.json"] = (200, {"Content-Type": "application/json"}, b'{"ok": true}')
    a.redirect("/api", f"{b.url}/data.json")

    status, body, _headers = http.request_json("GET", f"{a.url}/api", token=SECRET, timeout=TIMEOUT)

    assert (status, body) == (200, {"ok": True})
    assert [_auth(h) for h in a.seen("/api")] == [f"Bearer {SECRET}"]
    assert [_auth(h) for h in b.seen("/data.json")] == [None]


def test_redirect_to_a_url_with_userinfo_is_refused_end_to_end(origins) -> None:
    a, b = origins
    with pytest.raises(NetworkError, match="URL with credentials") as excinfo:
        http.request("GET", f"{a.url}/to-userinfo", token=SECRET, timeout=TIMEOUT)

    assert "pw" not in str(excinfo.value) and SECRET not in str(excinfo.value)
    assert b.requests == []


def test_open_stream_authorization_header_never_reaches_another_origin(origins) -> None:
    a, b = origins
    headers = {"Authorization": "Bearer X", "Range": "bytes=0-3"}
    with http.open_stream(f"{a.url}/to-b", headers=headers, timeout=TIMEOUT) as resp:
        assert resp.status == 200
        assert resp.read() == b"from B"

    assert [_auth(h) for h in a.seen("/to-b")] == ["Bearer X"]
    landed = b.seen("/landing")
    assert len(landed) == 1 and _auth(landed[0]) is None
    # Only the credential is dropped: ordinary headers (a resume Range) still follow the redirect.
    assert landed[0].get("range") == "bytes=0-3"


def test_open_stream_authorization_header_is_sent_to_the_first_url_only(origins) -> None:
    a, b = origins
    with http.open_stream(f"{a.url}/self", headers={"authorization": "Bearer X"}, timeout=TIMEOUT) as resp:
        assert resp.read() == b"from A"

    assert [_auth(h) for h in a.seen("/self")] == ["Bearer X"]
    assert [_auth(h) for h in a.seen("/landing")] == [None]  # unredirected, even within the origin
    assert b.requests == []


def _redirect(source: str, target: str, code: int = 302) -> urllib.request.Request | None:
    req = urllib.request.Request(source)
    req.add_header("Authorization", f"Bearer {SECRET}")
    req.add_header("Range", "bytes=0-0")
    return http._SafeRedirect().redirect_request(req, None, code, "Found", {}, target)


@pytest.mark.parametrize(
    ("target", "message"),
    [
        ("http://cdn.example/b", "to plain http"),
        ("HTTP://cdn.example/b", "to plain http"),
        ("ftp://cdn.example/b", "to a ftp URL"),
        ("file:///etc/passwd", "to a file URL"),
        ("data:text/plain,hi", "to a data URL"),
        ("javascript:alert(1)", "to a javascript URL"),
        ("//cdn.example/b", "to a relative URL"),
        ("https://user:pw@cdn.example/b", "URL with credentials"),
        ("https://user@cdn.example/b", "URL with credentials"),
        ("https://:pw@cdn.example/b", "URL with credentials"),
    ],
)
def test_safe_redirect_refuses_unsafe_targets(target: str, message: str) -> None:
    with pytest.raises(NetworkError, match=message) as excinfo:
        _redirect("https://hub.example/a?sig=SOURCESIG#frag", target)

    text = str(excinfo.value)
    assert "https://hub.example/a" in text                  # names where the redirect came from ...
    assert "SOURCESIG" not in text and "frag" not in text   # ... without its signed query
    assert "pw" not in text


@pytest.mark.parametrize(
    ("source", "target", "same_origin"),
    [
        ("https://hub.example/a", "https://hub.example/b", True),
        ("https://hub.example/a", "https://hub.example:443/b", True),     # default port filled in
        ("https://hub.example:443/a", "https://HUB.Example/b", True),     # host is case-insensitive
        ("http://127.0.0.1:8000/a", "http://127.0.0.1:8000/b?x=1", True),
        ("https://hub.example/a", "https://cdn.example/b", False),
        ("https://hub.example/a", "https://hub.example:8443/b", False),
        ("https://hub.example/a", "https://evil.hub.example/b", False),
        ("http://hub.example/a", "https://hub.example/b", False),         # an upgrade is another origin
        ("http://hub.example:8443/a", "https://hub.example:8443/b", False),  # ... even on the same port
        ("http://127.0.0.1:8000/a", "http://localhost:8000/b", False),
        ("http://127.0.0.1:8000/a", "http://127.0.0.1:8001/b", False),
    ],
)
def test_safe_redirect_keeps_authorization_only_within_the_origin(source: str, target: str, same_origin: bool) -> None:
    new = _redirect(source, target)

    assert new is not None and new.full_url == target
    assert new.has_header("Authorization") is same_origin
    if same_origin:
        assert new.get_header("Authorization") == f"Bearer {SECRET}"
    assert new.get_header("Range") == "bytes=0-0"             # other headers are untouched


def test_safe_redirect_never_copies_an_unredirected_authorization_header() -> None:
    req = urllib.request.Request("http://hub.example/a")
    req.add_unredirected_header("Authorization", "Bearer X")
    new = http._SafeRedirect().redirect_request(req, None, 302, "Found", {}, "http://hub.example/b")

    assert new is not None and new.full_url == "http://hub.example/b"
    assert not new.has_header("Authorization")


@pytest.mark.parametrize("method", ["GET", "HEAD"])
def test_request_no_redirect_returns_the_redirect_with_its_location(origins, method: str) -> None:
    a, b = origins
    result = http.request_no_redirect(method, f"{a.url}/to-b", token=SECRET, timeout=TIMEOUT)

    assert result.status == 302
    assert result.headers["Location"] == f"{b.url}/landing"
    assert result.body == b""
    assert [_auth(h) for h in a.seen("/to-b")] == [f"Bearer {SECRET}"]
    assert b.requests == []                                  # the caller decides whether to go there


def test_request_no_redirect_passes_through_a_plain_answer(origins) -> None:
    a, _b = origins
    result = http.request_no_redirect("GET", f"{a.url}/landing", token=SECRET, timeout=TIMEOUT)

    assert (result.status, result.body) == (200, b"from A")
    assert [_auth(h) for h in a.seen("/landing")] == [f"Bearer {SECRET}"]


@pytest.mark.parametrize("bad", ["\n", "\r", "\r\n", "\r\nX-Injected: 1\r\n"])
@pytest.mark.parametrize("call", ["request", "request_no_redirect", "open_stream"])
def test_token_with_control_characters_is_refused_without_echoing_it(origins, call: str, bad: str) -> None:
    a, _b = origins
    token = f"hf_LEAKME{bad}TAILSECRET"
    url = f"{a.url}/landing?sig=QUERYSECRET"
    with pytest.raises(NetworkError) as excinfo:
        if call == "request":
            http.request("GET", url, token=token, timeout=TIMEOUT)
        elif call == "request_no_redirect":
            http.request_no_redirect("GET", url, token=token, timeout=TIMEOUT)
        else:
            http.open_stream(url, headers={"Authorization": f"Bearer {token}"}, timeout=TIMEOUT)

    text = str(excinfo.value)
    assert "LEAKME" not in text and "TAILSECRET" not in text
    assert "QUERYSECRET" not in text
    assert f"{a.url}/landing" in text
    assert a.requests == []                                  # nothing (and no injected header) hit the wire


@pytest.mark.parametrize(
    "call",
    ["open_stream_control_char", "open_stream_schemeless", "request_control_char"],
)
def test_malformed_signed_url_is_never_echoed_in_errors(call: str) -> None:
    with pytest.raises(NetworkError) as excinfo:
        if call == "open_stream_control_char":
            http.open_stream("http://127.0.0.1:9/m.bin?X-Sig=SIGSECRET\x01", label="weights/m.bin", timeout=TIMEOUT)
        elif call == "open_stream_schemeless":
            http.open_stream("cdn.example/m.bin?X-Sig=SIGSECRET", label="weights/m.bin", timeout=TIMEOUT)
        else:
            http.request("GET", "http://127.0.0.1:9/m.bin?X-Sig=SIGSECRET\x01", timeout=TIMEOUT)

    assert "SIGSECRET" not in str(excinfo.value)


def test_oversized_body_is_refused_with_a_redacted_url(origins) -> None:
    a, _b = origins
    a.routes["/big?sig=QS"] = (200, {}, b"x" * 101)
    a.routes["/big-error?sig=QS"] = (500, {}, b"x" * 101)

    assert http.request("GET", f"{a.url}/big?sig=QS", max_bytes=101, timeout=TIMEOUT).body == b"x" * 101
    for path in ("/big?sig=QS", "/big-error?sig=QS"):          # an error body is capped too, not swallowed
        with pytest.raises(StoreError, match="exceeds 100 bytes") as excinfo:
            http.request("GET", f"{a.url}{path}", max_bytes=100, timeout=TIMEOUT)
        assert "sig=QS" not in str(excinfo.value)


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://cdn.example/a/b?X-Amz-Signature=abc&Expires=1#frag", "https://cdn.example/a/b"),
        ("http://127.0.0.1:8080/x/y?q=1", "http://127.0.0.1:8080/x/y"),
        ("https://cdn.example/file#token=abc", "https://cdn.example/file"),
        ("https://cdn.example/plain", "https://cdn.example/plain"),
        ("http://[::1/broken?sig=abc", "<invalid url>"),
    ],
)
def test_redact_strips_query_and_fragment(url: str, expected: str) -> None:
    assert http.redact(url) == expected


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://example.com/x", ("https", "example.com", 443)),
        ("http://example.com", ("http", "example.com", 80)),
        ("HTTPS://Example.COM:443/x", ("https", "example.com", 443)),
        ("http://example.com:8080/x", ("http", "example.com", 8080)),
        ("http://[::1]:8000/x", ("http", "::1", 8000)),
        ("http://user:pw@example.com/x", ("http", "example.com", 80)),
    ],
)
def test_origin_fills_default_ports_and_normalises_case(url: str, expected: tuple[str, str, int]) -> None:
    assert http.origin(url) == expected


def test_origin_treats_an_explicit_default_port_as_the_same_origin() -> None:
    assert http.origin("https://hub.example:443/a") == http.origin("https://hub.example/b")
    assert http.origin("http://hub.example:80/a") == http.origin("http://hub.example/b")
    assert http.origin("http://hub.example/a") != http.origin("https://hub.example/a")
    # Same host and explicit port, different scheme: still a different origin.
    assert http.origin("http://hub.example:8443/a") != http.origin("https://hub.example:8443/a")

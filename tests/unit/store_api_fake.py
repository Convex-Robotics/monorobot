"""A fake of the hosted store's listing API, its catalog and its organization routes, on 127.0.0.1.

Its answers are the store server's own fixtures, copied into ``fixtures/``. An answer is a fixture
case's name, such as ``"post_409_other_bytes"`` or ``"get_200_member"`` (``store-org-answers.json``: a copy of the
store server's organization-route fixtures plus the engine's own cases),
``(status, headers, body)``, or ``"live"``: the fake answers as the store does for what it holds (a listing is
listed, or ``already`` for the same bytes, or ``409`` for other bytes; a removal says what it took out, or ``404``).

Every listing it takes is kept and served on ``GET /v1/catalog``. ``listing_store`` starts one with an empty
catalog and points ``MONOROBOT_STORE_URL`` at it.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import threading
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from monorobot.store.catalog import Catalog, pick_latest

FIXTURES = Path(__file__).parent / "fixtures"
CATALOG_FIXTURE = FIXTURES / "store-catalog-v1.json"
ANSWERS_FIXTURE = FIXTURES / "store-answers.json"
POST_FIXTURE = FIXTURES / "store-post-listing.json"
ORG_ANSWERS_FIXTURE = FIXTURES / "store-org-answers.json"
SESSION = "rass_" + "S" * 40

Answer = str | tuple[int, dict[str, str], Any]
LIVE = "live"


def answers() -> dict[str, Any]:
    return json.loads(ANSWERS_FIXTURE.read_text(encoding="utf-8"))


def org_answers() -> dict[str, Any]:
    return json.loads(ORG_ANSWERS_FIXTURE.read_text(encoding="utf-8"))


def org_case(name: str, **changes: Any) -> tuple[int, dict[str, str], Any]:
    """The fixture case ``name`` as an answer, its body's top-level fields replaced by ``changes``: a state the
    server's own cases don't show (an org with apps, a list with an invitation) keeps the server's shape."""
    case = org_answers()[name]
    body = copy.deepcopy(case["body"])
    body.update(changes)
    return case["status"], dict(case["headers"]), body


_H = r"(?P<handle>[^/?]+)"
# The organization routes: (method, path) -> the key of ``FakeStore.orgs`` that answers it.
ORG_ROUTES: tuple[tuple[str, re.Pattern[str], str], ...] = tuple(
    (method, re.compile(pattern), key) for method, pattern, key in (
        ("GET", rf"/v1/orgs/{_H}", "get"),
        ("GET", rf"/v1/orgs/{_H}/members", "members"),
        ("GET", r"/v1/me/orgs", "me"),
        ("POST", r"/v1/auth/orgs", "create"),
        ("POST", rf"/v1/auth/orgs/{_H}/claim", "claim"),
        ("PATCH", rf"/v1/orgs/{_H}", "settings"),
        ("POST", rf"/v1/orgs/{_H}/members", "invite"),
        ("POST", rf"/v1/orgs/{_H}/members/(?P<login>[^/?]+)", "member"),
        ("POST", rf"/v1/orgs/{_H}/join", "join"),
        ("POST", rf"/v1/me/orgs/{_H}", "mine"),
    )
)


def catalog_text() -> str:
    return CATALOG_FIXTURE.read_text(encoding="utf-8")


def etag_of(body: bytes) -> str:
    return f'W/"{hashlib.sha256(body).hexdigest()[:16]}"'


@dataclass
class Seen:
    method: str
    path: str
    headers: dict[str, str]
    body: Any


@dataclass
class FakeStore:
    exchange: Answer = (200, {}, {
        "session": SESSION, "expires_at": 0, "user": {}, "provider": "github", "new_account": False,
    })
    listing: Answer = "post_201_listed"
    removal: Answer = "delete_200"
    old_server: bool = False
    catalog: dict[str, Any] = field(default_factory=lambda: json.loads(catalog_text()))
    seen: list[Seen] = field(default_factory=list)
    live: set[str] = field(default_factory=set)
    logged_out: list[str] = field(default_factory=list)
    # The organization routes' answers by ``ORG_ROUTES`` key; a key left out answers 404 (no such organization).
    orgs: dict[str, Answer] = field(default_factory=dict)
    _server: ThreadingHTTPServer | None = None


    def start(self) -> FakeStore:
        store = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args: Any) -> None:
                return

            def _answer(self, method: str) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                try:
                    body = json.loads(raw) if raw else None
                except ValueError:
                    body = raw
                store.seen.append(Seen(method, self.path, {k.lower(): v for k, v in self.headers.items()}, body))
                status, headers, payload = store.route(method, self.path, self.headers, body)
                data = b"" if payload is None else (
                    payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
                )
                self.send_response(status)
                for name, value in headers.items():
                    self.send_header(name, value)
                if data and not any(name.lower() == "content-type" for name in headers):
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                if data:
                    self.wfile.write(data)

            def do_GET(self) -> None:  # noqa: N802
                self._answer("GET")

            def do_POST(self) -> None:  # noqa: N802
                self._answer("POST")

            def do_DELETE(self) -> None:  # noqa: N802
                self._answer("DELETE")

            def do_PATCH(self) -> None:  # noqa: N802
                self._answer("PATCH")

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
        return self

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()

    @property
    def url(self) -> str:
        assert self._server is not None
        return f"http://127.0.0.1:{self._server.server_address[1]}"


    def calls(self) -> list[str]:
        return [f"{s.method} {s.path}" for s in self.seen]

    def listing_calls(self) -> list[Seen]:
        return [s for s in self.seen if s.path.startswith("/v1/listings")]

    def org_calls(self) -> list[Seen]:
        return [s for s in self.seen if "/orgs" in s.path]


    @staticmethod
    def _resolve(answer: Answer) -> tuple[int, dict[str, str], Any]:
        if isinstance(answer, str):
            known = answers()
            case = known[answer] if answer in known else org_answers()[answer]
            body = case["body"]
            if isinstance(body, dict) and "$file" in body:
                body = catalog_text().encode("utf-8")
            return case["status"], dict(case["headers"]), body
        status, headers, body = answer
        return status, dict(headers), copy.deepcopy(body)

    @staticmethod
    def _error(status: int, code: str, detail: str = "") -> tuple[int, dict[str, str], Any]:
        return status, {}, {"error": {"code": code, "message": "", "detail": detail}}

    def _session(self, headers: Any) -> str | None:
        value = str(headers.get("Authorization") or "")
        token = value.removeprefix("Bearer ").strip()
        return token if value.startswith("Bearer ") and token in self.live else None

    def route(self, method: str, path: str, headers: Any, body: Any) -> tuple[int, dict[str, str], Any]:
        if method == "POST" and path == "/v1/auth/github":
            status, answer_headers, answer = self._resolve(self.exchange)
            if status == 200 and isinstance(answer, dict) and answer.get("session"):
                self.live.add(str(answer["session"]))
            return status, answer_headers, answer
        if method == "POST" and path == "/v1/auth/logout":
            session = self._session(headers)
            if session is None:
                return self._error(401, "unauthorized")
            self.live.discard(session)
            self.logged_out.append(session)
            return 204, {}, None
        if self.old_server:
            return self._error(404, "not_found", "no such route")
        if method == "GET" and path == "/v1/catalog":
            data = self.render().encode("utf-8")
            tag = etag_of(data)
            if headers.get("If-None-Match") == tag:
                return 304, {"ETag": tag, "Cache-Control": "no-cache"}, None
            return 200, {"ETag": tag, "Cache-Control": "no-cache"}, data
        for route_method, pattern, key in ORG_ROUTES:
            if method == route_method and pattern.fullmatch(path.split("?", 1)[0]):
                if self._session(headers) is None:
                    return self._error(401, "unauthorized")
                if key not in self.orgs:
                    return self._error(404, "not_found", "org: no such organization")
                return self._resolve(self.orgs[key])
        if path.startswith("/v1/listings") and method in ("POST", "DELETE"):
            if self._session(headers) is None:
                return self._error(401, "unauthorized")
            if method == "POST" and path == "/v1/listings":
                if self.listing == LIVE:
                    return self._live_listing(body)
                status, answer_headers, answer = self._resolve(self.listing)
                if status in (200, 201) and isinstance(answer, dict) and answer.get("state") == "listed":
                    self._list(body)
                return status, answer_headers, answer
            if method == "DELETE":
                if self.removal == LIVE:
                    return self._live_removal(path.removeprefix("/v1/listings/").split("/"))
                status, answer_headers, answer = self._resolve(self.removal)
                if status == 200:
                    self._remove(path.removeprefix("/v1/listings/").split("/"))
                return status, answer_headers, answer
        return self._error(404, "not_found", "no such route")


    def render(self) -> str:
        return Catalog.from_dict(self.catalog).to_json()

    def listed(self) -> Catalog:
        """What the store lists now."""
        return Catalog.from_dict(self.catalog)

    def _key(self, key: str) -> str | None:
        return next((k for k in self.catalog["apps"] if k.lower() == key.lower()), None)

    def _live_listing(self, body: Any) -> tuple[int, dict[str, str], Any]:
        if not isinstance(body, dict) or not isinstance(body.get("entry"), dict):
            return self._error(400, "bad_request", "$: a listing")
        key, version = str(body["app"]), str(body["version"])
        found = self._key(key)
        before = self.catalog["apps"][found]["versions"].get(version) if found is not None else None
        if before is not None and str(before.get("sha256")) != str(body["entry"].get("sha256")):
            return self._error(409, "conflict", f"version: {version} is listed with other bytes")
        if before is None:   # a version once listed keeps its entry
            self._list(body)
        answer = {"app": found or key, "version": version, "state": "listed", "reason": None,
                  "already": before is not None}
        return (200 if before is not None else 201), {}, answer

    def _live_removal(self, parts: list[str]) -> tuple[int, dict[str, str], Any]:
        handle, name, *rest = parts
        found = self._key(f"{handle}/{name}")
        versions = list(self.catalog["apps"][found]["versions"]) if found is not None else []
        taken = [v for v in (rest or versions) if v in versions]
        if not taken:
            return self._error(404, "not_found", f"listing: {handle}/{name} is not listed")
        self._remove(parts)
        left = list(self.catalog["apps"][found]["versions"]) if found in self.catalog["apps"] else []
        return 200, {}, {"app": found, "removed": taken, "listed": left}

    def _list(self, body: Any) -> None:
        if not isinstance(body, dict):
            return
        key, version = str(body["app"]), str(body["version"])
        apps = self.catalog["apps"]
        found = next((k for k in apps if k.lower() == key.lower()), key)
        app = apps.setdefault(found, {"description": "", "robots": [], "repo": "", "latest": version, "versions": {}})
        app.update(description=body.get("description", ""), robots=body.get("robots", []), repo=body.get("repo", ""))
        app["versions"][version] = body["entry"]
        app["latest"] = pick_latest(app["versions"])

    def _remove(self, parts: list[str]) -> None:
        handle, name, *rest = parts
        apps = self.catalog["apps"]
        key = next((k for k in apps if k.lower() == f"{handle}/{name}".lower()), None)
        if key is None:
            return
        for version in rest or list(apps[key]["versions"]):
            apps[key]["versions"].pop(version, None)
        if not apps[key]["versions"]:
            del apps[key]
        else:
            apps[key]["latest"] = pick_latest(apps[key]["versions"])


def empty_catalog() -> dict[str, Any]:
    return Catalog.empty().to_dict()


@pytest.fixture
def listing_store(switch_env):
    """A live fake store with nothing listed, which ``MONOROBOT_STORE_URL`` points at (with the test seams on)."""
    store = FakeStore(listing=LIVE, removal=LIVE, catalog=empty_catalog()).start()
    switch_env(MONOROBOT_TEST_SEAMS="1", MONOROBOT_STORE_URL=store.url)
    try:
        yield store
    finally:
        store.stop()


__all__ = [
    "ANSWERS_FIXTURE",
    "LIVE",
    "ORG_ANSWERS_FIXTURE",
    "ORG_ROUTES",
    "CATALOG_FIXTURE",
    "POST_FIXTURE",
    "SESSION",
    "FakeStore",
    "Seen",
    "answers",
    "catalog_text",
    "empty_catalog",
    "etag_of",
    "listing_store",
    "org_answers",
]

"""``GitHubClient.list_user_repos`` and ``add_topic`` against a REST server on 127.0.0.1, and push tagging its repo.

Push runs against ``FakeGitHub``.
"""

from __future__ import annotations

import json
import re
import socket
import threading
import urllib.parse
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from monorobot.cli.init import init_project
from monorobot.store.errors import AuthError, GitHubError, NetworkError
from monorobot.store.github import MAX_REPO_PAGES, GitHubClient, next_page_url
from monorobot.store.push import APP_TOPIC, push

from .store_helpers import FakeGitHub, local_server  # noqa: F401 (a fixture)

TOKEN = "gho_" + "R" * 36


@dataclass
class Seen:
    method: str
    path: str
    query: dict[str, str]
    authorization: str | None
    body: Any = None


Answer = tuple[int, dict[str, str], Any]


@dataclass
class Rest:
    """Routes are ``(method, path) -> fn(query, body) -> (status, headers, json)``; every request is recorded."""

    server: ThreadingHTTPServer
    routes: dict[tuple[str, str], Callable[[dict[str, str], Any], Answer]] = field(default_factory=dict)
    seen: list[Seen] = field(default_factory=list)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def client(self, token: str | None = TOKEN) -> GitHubClient:
        return GitHubClient(token, api_base=f"{self.url}/api", web_base=f"{self.url}/web", timeout=5)


def _handler(rest_ref: list[Rest]) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args: Any) -> None:
            return

        def _answer(self, method: str) -> None:
            rest = rest_ref[0]
            split = urllib.parse.urlsplit(self.path)
            query = dict(urllib.parse.parse_qsl(split.query))
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b""
            body = json.loads(raw) if raw else None
            rest.seen.append(Seen(method, split.path, query, self.headers.get("Authorization"), body))
            route = rest.routes.get((method, split.path))
            status, headers, payload = route(query, body) if route else (404, {}, {"message": "Not Found"})
            data = json.dumps(payload).encode()
            self.send_response(status)
            for name, value in headers.items():
                self.send_header(name, value)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802
            self._answer("GET")

        def do_PUT(self) -> None:  # noqa: N802
            self._answer("PUT")

    return Handler


def _serve() -> Rest:
    ref: list[Rest] = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(ref))
    server.daemon_threads = True
    rest = Rest(server)
    ref.append(rest)
    threading.Thread(target=lambda: server.serve_forever(poll_interval=0.05), daemon=True).start()
    return rest


@pytest.fixture
def rest() -> Iterator[Rest]:
    server = _serve()
    try:
        yield server
    finally:
        server.server.shutdown()
        server.server.server_close()


@pytest.fixture
def elsewhere() -> Iterator[Rest]:
    """Another server, which a ``Link`` header may point at: it must never see the token."""
    server = _serve()
    try:
        yield server
    finally:
        server.server.shutdown()
        server.server.server_close()


def _repo(owner: str, name: str, **fields: Any) -> dict[str, Any]:
    return {"name": name, "owner": {"login": owner}, "private": True, "topics": [APP_TOPIC], **fields}


@pytest.mark.parametrize(("header", "expected"), [
    ('<https://api.github.com/user/repos?page=2>; rel="next", <https://api.github.com/user/repos?page=4>; rel="last"',
     "https://api.github.com/user/repos?page=2"),
    ('<https://api.github.com/user/repos?page=1>; rel="prev", <https://api.github.com/user/repos?page=1>; rel="first"',
     None),
    ('<https://api.github.com/user/repos?affiliation=owner%2Ccollaborator&page=3>; rel="next"',
     "https://api.github.com/user/repos?affiliation=owner%2Ccollaborator&page=3"),
    ('<https://api.github.com/x?page=2>; rel="next last"', "https://api.github.com/x?page=2"),
    ("", None),
    (None, None),
])
def test_next_page_url(header: str | None, expected: str | None) -> None:
    assert next_page_url(header) == expected


def test_list_user_repos_follows_every_page(rest: Rest) -> None:
    first = [_repo("wizard", f"app{i}") for i in range(100)]
    second = [_repo("wizard", "last-one")]

    def page(query: dict[str, str], _body: Any) -> Answer:
        if query.get("page") == "2":
            return 200, {}, second
        link = f'<{rest.url}/api/user/repos?affiliation=owner&per_page=100&page=2>; rel="next"'
        return 200, {"Link": link}, first

    rest.routes[("GET", "/api/user/repos")] = page
    repos = rest.client().list_user_repos("owner,organization_member")

    assert [r["name"] for r in repos] == [f"app{i}" for i in range(100)] + ["last-one"]
    assert [s.query.get("page") for s in rest.seen] == [None, "2"]
    assert rest.seen[0].query == {"affiliation": "owner,organization_member", "per_page": "100"}
    assert all(s.authorization == f"Bearer {TOKEN}" for s in rest.seen)


def test_list_user_repos_never_follows_a_link_to_another_host(rest: Rest, elsewhere: Rest) -> None:
    rest.routes[("GET", "/api/user/repos")] = lambda _q, _b: (
        200, {"Link": f'<{elsewhere.url}/api/user/repos?page=2>; rel="next"'}, [_repo("wizard", "one")],
    )
    with pytest.raises(GitHubError, match="next page is not on"):
        rest.client().list_user_repos("owner")
    assert elsewhere.seen == []


def test_list_user_repos_stops_a_page_loop(rest: Rest) -> None:
    rest.routes[("GET", "/api/user/repos")] = lambda _q, _b: (
        200, {"Link": f'<{rest.url}/api/user/repos?page=again>; rel="next"'}, [],
    )
    with pytest.raises(GitHubError, match="pages of repositories"):
        rest.client().list_user_repos("owner")
    assert len(rest.seen) == MAX_REPO_PAGES


def test_list_user_repos_skips_items_that_are_not_repos(rest: Rest) -> None:
    rest.routes[("GET", "/api/user/repos")] = lambda _q, _b: (200, {}, [_repo("wizard", "one"), "junk", 3])
    assert [r["name"] for r in rest.client().list_user_repos("owner")] == ["one"]


def test_list_user_repos_errors(rest: Rest) -> None:
    with pytest.raises(AuthError):
        rest.client(token=None).list_user_repos("owner")
    assert rest.seen == []   # signed out: GitHub is not asked

    rest.routes[("GET", "/api/user/repos")] = lambda _q, _b: (401, {}, {"message": "Bad credentials"})
    with pytest.raises(AuthError):
        rest.client().list_user_repos("owner")

    rest.routes[("GET", "/api/user/repos")] = lambda _q, _b: (403, {}, {"message": "API rate limit exceeded"})
    with pytest.raises(GitHubError) as caught:
        rest.client().list_user_repos("owner")
    assert caught.value.rate_limited

    rest.routes[("GET", "/api/user/repos")] = lambda _q, _b: (200, {}, {"not": "a list"})
    with pytest.raises(GitHubError, match="expected a list"):
        rest.client().list_user_repos("owner")


def test_list_user_repos_offline() -> None:
    with socket.socket() as probe:   # a port nothing listens on once it is closed
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    client = GitHubClient(TOKEN, api_base=f"http://127.0.0.1:{port}/api", timeout=2)
    with pytest.raises(NetworkError):
        client.list_user_repos("owner")


def _topics(rest: Rest, names: list[str]) -> list[str]:
    """Serve a repo's topics; a PUT replaces them all, as GitHub does."""
    held = list(names)

    def get(_query: dict[str, str], _body: Any) -> Answer:
        return 200, {}, {"names": held}

    def put(_query: dict[str, str], body: Any) -> Answer:
        held[:] = body["names"]
        return 200, {}, {"names": held}

    rest.routes[("GET", "/api/repos/wizard/lamp/topics")] = get
    rest.routes[("PUT", "/api/repos/wizard/lamp/topics")] = put
    return held


def test_add_topic_puts_back_the_union(rest: Rest) -> None:
    held = _topics(rest, ["robots", "desk"])
    assert rest.client().add_topic("wizard", "lamp", APP_TOPIC) == ["robots", "desk", APP_TOPIC]
    assert held == ["robots", "desk", APP_TOPIC]
    put = [s for s in rest.seen if s.method == "PUT"]
    assert len(put) == 1 and put[0].body == {"names": ["robots", "desk", APP_TOPIC]}
    assert put[0].authorization == f"Bearer {TOKEN}"


def test_add_topic_writes_nothing_when_it_is_there(rest: Rest) -> None:
    _topics(rest, [APP_TOPIC, "robots"])
    assert rest.client().add_topic("wizard", "lamp", "Monorobot-App") == [APP_TOPIC, "robots"]
    assert [s.method for s in rest.seen] == ["GET"]


def test_add_topic_on_a_repo_with_no_topics(rest: Rest) -> None:
    _topics(rest, [])
    assert rest.client().add_topic("wizard", "lamp", APP_TOPIC) == [APP_TOPIC]


def _project(tmp_path: Path, name: str = "desk_lamp") -> Path:
    project = init_project(name, parent=tmp_path / "src")
    py = project / "pyproject.toml"
    py.write_text(re.sub(r'(?m)^version = ".*"$', 'version = "0.1.0"', py.read_text()), encoding="utf-8")
    return project


def _push(gh: FakeGitHub, project: Path, lines: list[str], **kw: Any):
    return push(project, gh=gh, sign=False, catalog=False, visibility="private", sleep=lambda _s: None,
                log=lines.append, **kw)


def test_push_adds_the_app_topic(local_server, tmp_path: Path) -> None:  # noqa: F811
    gh = FakeGitHub(local_server, login="wizard")
    lines: list[str] = []
    result = _push(gh, _project(tmp_path), lines)
    assert result.uploaded
    assert gh.repos[("wizard", "desk_lamp")]["topics"] == [APP_TOPIC]
    assert "add_topic:wizard/desk_lamp:monorobot-app" in gh.calls
    # After the repo exists and before the release: a failed upload still leaves a tagged repo.
    assert gh.calls.index("add_topic:wizard/desk_lamp:monorobot-app") < next(
        i for i, c in enumerate(gh.calls) if c.startswith("create_release:"))
    assert not any(line.startswith("warning:") for line in lines)


def test_push_keeps_the_topics_a_repo_has(local_server, tmp_path: Path) -> None:  # noqa: F811
    gh = FakeGitHub(local_server, login="wizard")
    gh.add_repo("wizard", "desk_lamp", private=True)["topics"] = ["robots"]
    _push(gh, _project(tmp_path), [])
    assert gh.repos[("wizard", "desk_lamp")]["topics"] == ["robots", APP_TOPIC]


def test_push_dry_run_adds_no_topic(local_server, tmp_path: Path) -> None:  # noqa: F811
    gh = FakeGitHub(local_server, login="wizard")
    gh.add_repo("wizard", "desk_lamp", private=True)
    _push(gh, _project(tmp_path), [], dry_run=True)
    assert not any(c.startswith("add_topic:") for c in gh.calls)
    assert "topics" not in gh.repos[("wizard", "desk_lamp")]


def test_a_topic_failure_is_one_warning_and_the_push_goes_on(local_server, tmp_path: Path) -> None:  # noqa: F811
    gh = FakeGitHub(local_server, login="wizard")
    gh.fail_topics = True
    lines: list[str] = []
    result = _push(gh, _project(tmp_path), lines)
    assert result.uploaded and gh.releases[("wizard", "desk_lamp")]
    warnings = [line for line in lines if line.startswith("warning:")]
    assert len(warnings) == 1 and APP_TOPIC in warnings[0] and "wizard/desk_lamp" in warnings[0]
    assert result.warnings == []   # a log line only: the publish itself is fine

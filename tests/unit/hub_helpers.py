"""A fake Hugging Face Hub for tests.

As huggingface.co does, LFS files redirect to a signed link on a separate CDN origin, and small git
files answer 200 with their git blob sha1 as ETag.
"""

from __future__ import annotations

import hashlib
import threading
import urllib.parse
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from .store_helpers import LocalServer


def git_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\x00" % len(data) + data).hexdigest()


@dataclass
class _File:
    data: bytes
    lfs: bool

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.data).hexdigest()


@dataclass
class _Repo:
    repo_type: str
    repo_id: str
    private: bool = False
    gated: bool = False
    branches: dict[str, str] = field(default_factory=dict)
    commits: dict[str, dict[str, _File]] = field(default_factory=dict)


class _HubHandler(BaseHTTPRequestHandler):
    server: FakeHub  # type: ignore[assignment]

    def log_message(self, *_args: Any) -> None:
        return

    def do_HEAD(self) -> None:  # noqa: N802
        self.server.handle(self, head=True)

    def do_GET(self) -> None:  # noqa: N802
        self.server.handle(self, head=False)


class FakeHub(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, cdn: LocalServer) -> None:
        super().__init__(("127.0.0.1", 0), _HubHandler)
        self.cdn = cdn
        self.repos: dict[tuple[str, str], _Repo] = {}
        self.renamed: dict[tuple[str, str], str] = {}
        self.tokens: set[str] = {"hf_test"}
        self.accepted: set[str] = {"hf_test"}          # tokens whose user accepted gated terms
        self.members: set[str] = {"hf_test"}           # tokens that may read private repos
        self.requests: list[tuple[str, str, dict[str, str]]] = []
        self.inject: list[Any] = []                    # statuses (or (status, headers)) answered before anything
        self.strict_tokens = False                     # an unknown token gets 401 even on public repos
        self.get_direct_200 = False
        self.upstream: FakeHub | None = None           # /resolve/ hops (307, absolute, no metadata) to this hub
        self.prefix = ""                               # served under a path prefix (an HF_ENDPOINT like /hf)
        self.metadata_hop = False                      # 307 via /api/resolve-cache carrying the metadata
        self.head_direct_200 = False
        self.loop = False
        self.weak_etag = False
        self.drop_linked_etag = False
        self.lock = threading.Lock()
        self._counter = 0
        self._next_commit = 1
        self._thread = threading.Thread(target=lambda: self.serve_forever(poll_interval=0.05), daemon=True)
        self._thread.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"

    @property
    def endpoint(self) -> str:
        """What HF_ENDPOINT should be for this hub (includes ``prefix``)."""
        return self.url + self.prefix

    def _commit(self) -> str:
        self._next_commit += 1
        return hashlib.sha1(f"commit-{self._next_commit}".encode()).hexdigest()

    def repo(self, repo_id: str, *, repo_type: str = "model", private: bool = False, gated: bool = False) -> _Repo:
        key = (repo_type, repo_id)
        if key not in self.repos:
            self.repos[key] = _Repo(repo_type, repo_id, private=private, gated=gated)
        repo = self.repos[key]
        repo.private, repo.gated = private or repo.private, gated or repo.gated
        return repo

    def add_file(
        self, repo_id: str, path: str, data: bytes, *, lfs: bool = True, rev: str = "main",
        repo_type: str = "model", private: bool = False, gated: bool = False,
    ) -> tuple[str, str]:
        """Commit ``data`` at ``path`` on ``rev``; return ``(sha256, commit)``."""
        repo = self.repo(repo_id, repo_type=repo_type, private=private, gated=gated)
        tree = dict(repo.commits.get(repo.branches.get(rev, ""), {}))
        tree[path] = _File(data, lfs)
        commit = self._commit()
        repo.commits[commit] = tree
        repo.branches[rev] = commit
        if lfs:
            blob = self.cdn.root / "blobs" / tree[path].sha256
            blob.parent.mkdir(parents=True, exist_ok=True)
            blob.write_bytes(data)
        return tree[path].sha256, commit

    def move_branch(self, repo_id: str, rev: str = "main", *, repo_type: str = "model") -> str:
        repo = self.repos[(repo_type, repo_id)]
        commit = self._commit()
        repo.commits[commit] = dict(repo.commits[repo.branches[rev]])
        repo.branches[rev] = commit
        return commit

    def rename(self, old: str, new: str, *, repo_type: str = "model") -> None:
        repo = self.repos.pop((repo_type, old))
        repo.repo_id = new
        self.repos[(repo_type, new)] = repo
        self.renamed[(repo_type, old)] = new

    def hub_requests(self, *, method: str | None = None) -> list[tuple[str, str, dict[str, str]]]:
        return [r for r in self.requests if method is None or r[0] == method]

    def stop(self) -> None:
        self.shutdown()
        self.server_close()

    def handle(self, h: _HubHandler, *, head: bool) -> None:
        with self.lock:
            self.requests.append(("HEAD" if head else "GET", h.path, dict(h.headers)))
            injected = self.inject.pop(0) if self.inject else None
        if injected is not None:
            status, extra = injected if isinstance(injected, tuple) else (injected, None)
            if extra is None:
                extra = {"RateLimit": '"resolvers";r=0;t=0'} if status == 429 else {}
            return self._reply(h, status, dict(extra), head=head)
        split = urllib.parse.urlsplit(h.path)
        if self.prefix:
            if not split.path.startswith(self.prefix + "/"):
                return self._reply(h, 404, {"X-Error-Code": "EntryNotFound"}, head=head)
            split = split._replace(path=split.path[len(self.prefix):])
        if self.loop:
            return self._reply(h, 302, {"Location": split.path + f"?hop={len(self.requests)}"}, head=head)
        if split.path.startswith("/api/resolve-cache/"):
            return self._resolve_cache(h, split, head=head)
        segs = split.path.lstrip("/").split("/")
        repo_type = "model"
        if segs and segs[0] == "datasets":
            repo_type, segs = "dataset", segs[1:]
        if len(segs) < 5 or segs[2] != "resolve":
            return self._reply(h, 404, {"X-Error-Code": "EntryNotFound"}, head=head)
        repo_id = f"{segs[0]}/{segs[1]}"
        rev = urllib.parse.unquote(segs[3])
        path = "/".join(urllib.parse.unquote(s) for s in segs[4:])
        if self.upstream is not None:
            # A mirror that forwards to the real Hub: absolute 307, no metadata of its own.
            return self._reply(h, 307, {"Location": self.upstream.endpoint + split.path}, head=head)
        if (repo_type, repo_id) in self.renamed:
            new = self.renamed[(repo_type, repo_id)]
            kind = "/datasets" if repo_type == "dataset" else ""
            location = f"{self.prefix}{kind}/{new}/resolve/{segs[3]}/" + "/".join(segs[4:])
            return self._reply(h, 307, {"Location": location}, head=head)

        auth = h.headers.get("Authorization", "")
        token = auth[len("Bearer "):] if auth.startswith("Bearer ") else None
        valid = token in self.tokens
        if token is not None and not valid and self.strict_tokens:
            return self._reply(h, 401, {"X-Error-Message": "Invalid credentials in Authorization header"}, head=head)
        repo = self.repos.get((repo_type, repo_id))
        if repo is None or (repo.private and not (valid and token in self.members)):
            if token is None or not valid:
                return self._reply(h, 401, {"X-Error-Message": "Invalid username or password."}, head=head)
            return self._reply(h, 404, {"X-Error-Code": "RepoNotFound"}, head=head)
        if repo.gated and not (valid and token in self.accepted):
            return self._reply(h, 401 if not valid else 403, {"X-Error-Code": "GatedRepo"}, head=head)

        if rev in repo.commits:
            commit = rev
        elif rev in repo.branches:
            commit = repo.branches[rev]
        elif len(rev) == 40 and all(c in "0123456789abcdef" for c in rev):
            return self._reply(h, 404, {"X-Error-Code": "EntryNotFound", "X-Repo-Commit": rev}, head=head)
        else:
            return self._reply(h, 404, {"X-Error-Code": "RevisionNotFound"}, head=head)
        file = repo.commits[commit].get(path)
        if file is None:
            return self._reply(h, 404, {"X-Error-Code": "EntryNotFound", "X-Repo-Commit": commit}, head=head)

        if not file.lfs:
            headers = {"X-Repo-Commit": commit, "ETag": f'"{git_sha1(file.data)}"'}
            return self._reply(h, 200, headers, body=file.data, head=head)
        meta = {"X-Repo-Commit": commit, "X-Linked-Size": str(len(file.data))}
        if not self.drop_linked_etag:
            meta["X-Linked-Etag"] = (f'W/"{file.sha256}"' if self.weak_etag else f'"{file.sha256}"')
        if self.head_direct_200 and head:
            return self._reply(h, 200, {**meta, "Content-Length-Override": str(len(file.data))}, head=True)
        if self.get_direct_200 and not head:
            return self._serve_bytes(h, file.data, meta)
        if self.metadata_hop:
            location = (f"{self.prefix}/api/resolve-cache/{repo_type}s/{repo_id}/{commit}/{segs[-1]}"
                        f"?etag={file.sha256[:8]}")
            return self._reply(h, 307, {**meta, "Location": location}, head=head)
        return self._reply(h, 302, {**meta, "Location": self._signed(file)}, head=head)

    def _resolve_cache(self, h: _HubHandler, split: urllib.parse.SplitResult, *, head: bool) -> None:
        name = split.path.rsplit("/", 1)[-1]
        for repo in self.repos.values():
            for tree in repo.commits.values():
                for path, file in tree.items():
                    if path.rsplit("/", 1)[-1] == urllib.parse.unquote(name) and file.lfs:
                        return self._reply(h, 302, {"Location": self._signed(file)}, head=head)
        return self._reply(h, 404, {"X-Error-Code": "EntryNotFound"}, head=head)

    @staticmethod
    def _serve_bytes(h: _HubHandler, data: bytes, meta: dict[str, str]) -> None:
        rng = h.headers.get("Range", "")
        if rng.startswith("bytes="):
            first, _, last = rng[len("bytes="):].partition("-")
            start = int(first) if first else max(0, len(data) - int(last))
            end = min(int(last) if (last and first) else len(data) - 1, len(data) - 1)
            chunk = data[start:end + 1]
            h.send_response(206)
            h.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
        else:
            chunk = data
            h.send_response(200)
        for key, value in meta.items():
            h.send_header(key, value)
        h.send_header("Accept-Ranges", "bytes")
        h.send_header("Content-Length", str(len(chunk)))
        h.end_headers()
        h.wfile.write(chunk)

    def _signed(self, file: _File) -> str:
        with self.lock:
            self._counter += 1
            n = self._counter
        return f"{self.cdn.url}/blobs/{file.sha256}?sig={n}&Signature=SECRET{n}"

    @staticmethod
    def _reply(h: _HubHandler, status: int, headers: dict[str, str], *, body: bytes = b"", head: bool) -> None:
        h.send_response(status)
        override = headers.pop("Content-Length-Override", None)
        for key, value in headers.items():
            h.send_header(key, value)
        if status >= 400:
            # The Hub's error responses carry weak etags, never file etags.
            h.send_header("ETag", 'W/"error-etag"')
        h.send_header("Content-Length", override or str(len(body)))
        h.end_headers()
        if not head and body:
            h.wfile.write(body)


@pytest.fixture
def fake_hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    (tmp_path / "cdn").mkdir(exist_ok=True)
    cdn = LocalServer(tmp_path / "cdn")
    hub = FakeHub(cdn)
    monkeypatch.setenv("HF_ENDPOINT", hub.url)
    try:
        yield hub
    finally:
        hub.stop()
        cdn.stop()


def no_sleep(_seconds: float) -> None:
    return None


__all__ = ["FakeHub", "fake_hub", "git_sha1", "no_sleep"]

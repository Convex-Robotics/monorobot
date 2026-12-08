"""Test doubles for the store: a Range-capable local HTTP server and an in-memory ``FakeGitHub``.

The fake serves release assets under the ``<owner>/<repo>/releases/download/<tag>/<asset>`` layout
GitHub uses. The server answers ``GET /v1/catalog`` with its ``catalog.json``, so ``store_at`` makes it the
store's catalog.
"""

from __future__ import annotations

import hashlib
import re
import shutil
import subprocess
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from monorobot import switches
from monorobot.store.errors import AuthError, GitHubError, NetworkError, NotFoundError
from monorobot.store.github import GitHubClient
from monorobot.store.http import request_no_redirect

_RANGE_RE = re.compile(r"bytes=(\d*)-(\d*)")
STORE_CATALOG_PATH = "/v1/catalog"     # served from the server's catalog.json


class _Handler(BaseHTTPRequestHandler):
    server: LocalServer  # type: ignore[assignment]

    def log_message(self, *_args: Any) -> None:
        return

    def do_GET(self) -> None:  # noqa: N802
        srv = self.server
        rng = self.headers.get("Range")
        is_probe = rng == "bytes=0-0"
        with srv.lock:
            srv.requests.append((self.path, dict(self.headers)))
            fail = srv.fail_next > 0 or (not is_probe and srv.fail_chunks_next > 0)
            if srv.fail_next > 0:
                srv.fail_next -= 1
            elif fail:
                srv.fail_chunks_next -= 1
            truncate = (not is_probe) and srv.truncate_next > 0
            if truncate:
                srv.truncate_next -= 1
        if fail:
            self.send_error(503, "injected failure")
            return

        split = urllib.parse.urlsplit(self.path)
        path = urllib.parse.unquote(split.path)
        canned = srv.canned.get(path)
        if canned is None:
            canned = next((fn for prefix, fn in srv.prefix_routes.items() if path.startswith(prefix)), None)
        if canned is not None:
            status, headers, body = canned(self) if callable(canned) else canned
            self.send_response(status)
            for name, value in headers.items():
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        expired = split.query and (
            split.query in srv.forbid_queries
            or (split.query == srv.expire_query and len(srv.requests) > srv.expire_after)
        )
        if expired:
            self.send_error(403, "signature expired")
            return
        rel = urllib.parse.unquote(split.path).lstrip("/")
        if split.path == STORE_CATALOG_PATH:
            rel = "catalog.json"
        file = srv.root / rel
        if not rel or not file.is_file():
            self.send_error(404, "not found")
            return
        data = file.read_bytes()
        etag = '"' + hashlib.sha1(data).hexdigest() + '"'
        if self.headers.get("If-None-Match") == etag:
            self.send_response(304)
            self.send_header("ETag", etag)
            self.end_headers()
            return

        match = _RANGE_RE.match(rng) if rng else None
        if_range = self.headers.get("If-Range")
        if match and srv.support_ranges and (if_range is None or if_range == etag):
            first, last = match.group(1), match.group(2)
            if first == "":
                start = max(0, len(data) - int(last))
                end = len(data) - 1
            else:
                start = int(first)
                end = int(last) if last else len(data) - 1
            end = min(end, len(data) - 1)
            if start >= len(data):
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{len(data)}")
                self.end_headers()
                return
            chunk = data[start : end + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
            self.send_header("Content-Length", str(len(chunk)))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("ETag", etag)
            self.end_headers()
            self.wfile.write(chunk[: len(chunk) // 2] if truncate else chunk)
            return

        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        if srv.support_ranges:
            self.send_header("Accept-Ranges", "bytes")
        self.send_header("ETag", etag)
        self.end_headers()
        self.wfile.write(data[: len(data) // 2] if truncate else data)


class LocalServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, root: Path) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.root = root
        self.requests: list[tuple[str, dict[str, str]]] = []
        self.support_ranges = True
        self.fail_next = 0          # 503 the next N requests of any kind
        self.fail_chunks_next = 0   # 503 the next N non-probe requests
        self.truncate_next = 0      # send half the body then close, next N non-probe requests
        self.forbid_queries: set[str] = set()  # query strings answered with 403 (expired signed URLs)
        self.expire_query: str | None = None   # this query string starts failing with 403 ...
        self.expire_after = 0                  # ... once more than N requests have been seen
        # By path without its query: (status, headers, body), or a callable that takes the handler and returns one.
        self.canned: dict[str, Any] = {}
        self.prefix_routes: dict[str, Any] = {}   # by path prefix: a callable as in ``canned``
        self.lock = threading.Lock()
        self._thread = threading.Thread(target=lambda: self.serve_forever(poll_interval=0.05), daemon=True)
        self._thread.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"

    def requests_for(self, suffix: str) -> list[tuple[str, dict[str, str]]]:
        return [(p, h) for p, h in self.requests if urllib.parse.unquote(p).endswith(suffix)]

    def stop(self) -> None:
        self.shutdown()
        self.server_close()


@pytest.fixture
def local_server(tmp_path: Path):
    root = tmp_path / "www"
    root.mkdir()
    server = LocalServer(root)
    try:
        yield server
    finally:
        server.stop()


def store_at(server: LocalServer, monkeypatch: pytest.MonkeyPatch) -> str:
    """Make ``server`` the store (with the test seams on): its ``catalog.json`` is the store's catalog."""
    monkeypatch.setenv(switches.TEST_SEAMS_ENV, "1")
    monkeypatch.setenv("MONOROBOT_STORE_URL", server.url)
    switches.reset()
    return server.url


def sshsig_available() -> bool:
    exe = shutil.which("ssh-keygen")
    if exe is None:
        return False
    proc = subprocess.run([exe, "-Y", "bogus-op"], capture_output=True, text=True, check=False)
    output = (proc.stderr + proc.stdout).lower()
    # Pre-8.0 OpenSSH rejects the flag itself ("invalid option -- 'y'").
    return "invalid option" not in output and "illegal option" not in output


requires_sshsig = pytest.mark.skipif(not sshsig_available(), reason="ssh-keygen -Y (OpenSSH >= 8.0) not available")


def make_ed25519_key(directory: Path, name: str = "id_ed25519") -> tuple[Path, str]:
    """Generate a passphrase-less ed25519 key; return (private_path, public_line)."""
    key = directory / name
    subprocess.run(
        ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "test", "-f", str(key)],
        check=True, capture_output=True,
    )
    return key, (directory / f"{name}.pub").read_text().strip()


def _sha(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()


class FakeGitHub(GitHubClient):
    """In-memory GitHub. Release assets are written under ``server.root``."""

    def __init__(self, server: LocalServer, *, login: str = "wizard") -> None:
        super().__init__(token="fake-token", web_base=server.url)
        self.server = server
        self.login = login
        self.repos: dict[tuple[str, str], dict[str, Any]] = {}
        self.releases: dict[tuple[str, str], list[dict[str, Any]]] = {}
        self.branches: dict[tuple[str, str], dict[str, str]] = {}
        self.keys: dict[str, list[str]] = {}
        self.orgs: dict[str, dict[str, Any]] = {}   # by login: members, owners, public, can_create, can_create_private
        self.pending_branch_polls = 0      # git/ref answers 409 this many times after create
        self.fail_upload_next = 0          # raise NetworkError on the next N asset uploads
        self.asset_digests = True          # include GitHub's `digest` field on assets
        self.can_add_keys = True           # token has the admin:ssh_signing_key scope
        self.visibility_locked = False     # the org lets only owners change repo visibility (422 on PATCH)
        self.fail_topics = False           # the topics API answers 403 (a token that may not edit the repo)
        # fetch_signer_keys raises this (a SignerKeysUnavailable: GitHub busy) after recording the ask
        self.signer_keys_error: Exception | None = None
        self._signed_counter = 0           # each resolve_asset_download mints a new "pre-signed" URL
        self.real_asset_api = False        # see serve_asset_api()
        self._next_id = 1000
        self.calls: list[str] = []


    def _id(self) -> int:
        self._next_id += 1
        return self._next_id

    def add_repo(
        self,
        owner: str,
        name: str,
        *,
        push: bool = True,
        admin: bool | None = None,
        default_branch: str = "main",
        private: bool = False,
    ) -> dict[str, Any]:
        repo = {
            "name": name,
            "owner": {"login": owner},
            "default_branch": default_branch,
            "permissions": {"admin": push if admin is None else admin, "push": push, "pull": True},
            "archived": False,
            "private": private,
            "html_url": self.repo_url(owner, name),
        }
        self.repos[(owner, name)] = repo
        sha = _sha(f"{owner}/{name}@{default_branch}".encode())
        self.branches.setdefault((owner, name), {})[default_branch] = sha
        return repo

    def add_org(
        self,
        login: str,
        *,
        members: tuple[str, ...] | list[str] = (),
        owners: tuple[str, ...] | list[str] = (),
        public: tuple[str, ...] | list[str] = (),
        can_create: bool = True,
        can_create_private: bool = True,
    ) -> dict[str, Any]:
        """An organization. ``owners`` get admin on repos they create; ``public`` members are visible to all."""
        org = {
            "login": login,
            "members": {m.lower() for m in (*members, *owners)},
            "owners": {o.lower() for o in owners},
            "public": {p.lower() for p in public},
            "can_create": can_create,
            "can_create_private": can_create_private,
        }
        self.orgs[login] = org
        return org

    def _org(self, login: str) -> dict[str, Any] | None:
        return next((o for name, o in self.orgs.items() if name.lower() == login.lower()), None)

    def serve_asset_api(self) -> None:
        """Answer release asset API URLs over HTTP from the local server. Call it before uploading assets.

        As GitHub does, a GET with the token and ``Accept: application/octet-stream`` gets a 302 to a
        short-lived link, which is fetched with no token.
        """
        self.api_base = f"{self.server.url}/api"
        self.real_asset_api = True
        self.server.prefix_routes["/api/repos/"] = self._answer_asset_api

    def _answer_asset_api(self, handler: BaseHTTPRequestHandler) -> tuple[int, dict[str, str], bytes]:
        path = urllib.parse.unquote(urllib.parse.urlsplit(handler.path).path)
        parts = path[len("/api/repos/"):].split("/")
        allowed = (
            handler.headers.get("Authorization") == f"Bearer {self.token}" and self.token is not None
            and handler.headers.get("Accept") == "application/octet-stream"
        )
        if len(parts) != 5 or parts[2:4] != ["releases", "assets"] or not allowed:
            return 404, {}, b'{"message": "Not Found"}'
        owner, repo, _releases, _assets, asset_id = parts
        for release in self._release_list(owner, repo):
            for asset in release["assets"]:
                if str(asset["id"]) == asset_id:
                    self._signed_counter += 1
                    served = self._asset_dir(owner, repo, release) / asset["name"]
                    rel = served.relative_to(self.server.root).as_posix()
                    return 302, {"Location": f"{self.server.url}/{rel}?sig={self._signed_counter}"}, b""
        return 404, {}, b'{"message": "Not Found"}'

    def add_empty_repo(self, owner: str, name: str) -> dict[str, Any]:
        repo = self.add_repo(owner, name)
        self.branches[(owner, name)] = {}
        return repo

    def get_user(self) -> dict[str, Any]:
        self.calls.append("get_user")
        return {"login": self.login}

    def get_account(self, login: str) -> dict[str, Any] | None:
        self.calls.append(f"get_account:{login}")
        org = self._org(login)
        if org is not None:
            return {"login": org["login"], "type": "Organization"}
        known = {self.login.lower(), *(k.lower() for k in self.keys), *(o.lower() for o, _r in self.repos)}
        if login.lower() in known:
            canonical = next((o for o, _r in self.repos if o.lower() == login.lower()), login)
            return {"login": self.login if login.lower() == self.login.lower() else canonical, "type": "User"}
        return None

    def get_repo(self, owner: str, repo: str) -> dict[str, Any] | None:
        self.calls.append(f"get_repo:{owner}/{repo}")
        for (o, r), value in self.repos.items():
            if o.lower() == owner.lower() and r.lower() == repo.lower():
                if value.get("private") and self.token is None:
                    return None  # GitHub hides private repos from strangers
                value["owner"]["type"] = "Organization" if self._org(o) else "User"
                return value
        return None

    def set_repo_visibility(self, owner: str, repo: str, *, private: bool) -> dict[str, Any]:
        self.calls.append(f"set_repo_visibility:{owner}/{repo}:{'private' if private else 'public'}")
        key = self._canonical(owner, repo)
        value = self.repos[key]
        if self.visibility_locked and self._org(owner):
            raise GitHubError(422, "Validation Failed — Visibility is restricted to organization owners")
        if bool(value.get("private")) != private:
            old_root = self._served_root(value)
            value["private"] = private
            new_root = self._served_root(value)
            old_dir = old_root / key[0] / key[1]
            if old_dir.exists():
                (new_root / key[0]).mkdir(parents=True, exist_ok=True)
                shutil.move(str(old_dir), str(new_root / key[0] / key[1]))
        return value

    def _served_root(self, repo: dict[str, Any]) -> Path:
        # Private assets sit on a path the public browser URL never reaches, so an unauthenticated
        # download gets a 404, as on GitHub.
        return self.server.root / "_private" if repo.get("private") else self.server.root

    def _canonical(self, owner: str, repo: str) -> tuple[str, str]:
        for o, r in self.repos:
            if o.lower() == owner.lower() and r.lower() == repo.lower():
                return o, r
        return owner, repo

    def create_repo(self, name: str, *, description: str = "", private: bool = False) -> dict[str, Any]:
        self.calls.append(f"create_repo:{name}{' (private)' if private else ''}")
        if (self.login, name) in self.repos:
            raise GitHubError(422, "name already exists on this account")
        repo = self.add_repo(self.login, name, private=private)
        repo["description"] = description
        if self.pending_branch_polls:
            self.branches[(self.login, name)] = {}
        return repo

    def create_org_repo(self, org: str, name: str, *, description: str = "", private: bool = False) -> dict[str, Any]:
        self.calls.append(f"create_org_repo:{org}/{name}{' (private)' if private else ''}")
        found = self._org(org)
        if found is None or self.login.lower() not in found["members"]:
            raise NotFoundError(f"GitHub: not found ({self.api_base}/orgs/{org}/repos)")
        if not found["can_create"] or (private and not found["can_create_private"]):
            raise GitHubError(403, "Resource not accessible by personal access token", f"/orgs/{org}/repos")
        if (found["login"], name) in self.repos:
            raise GitHubError(422, "name already exists on this account")
        repo = self.add_repo(found["login"], name, private=private, admin=self.login.lower() in found["owners"])
        repo["description"] = description
        if self.pending_branch_polls:
            self.branches[(found["login"], name)] = {}
        return repo

    def list_user_repos(self, affiliation: str) -> list[dict[str, Any]]:
        """A repo dict's ``collaborators`` (logins) makes it shared."""
        self.calls.append(f"list_user_repos:{affiliation}")
        if self.token is None:
            raise AuthError("not logged in, run `monorobot login`")
        wanted = {part.strip() for part in affiliation.split(",")}
        me = self.login.lower()
        found: list[dict[str, Any]] = []
        for (owner, name), repo in self.repos.items():
            org = self._org(owner)
            collaborator = me in {c.lower() for c in repo.get("collaborators", ())}
            if (
                ("owner" in wanted and owner.lower() == me)
                or ("organization_member" in wanted and org is not None and me in org["members"])
                or ("collaborator" in wanted and collaborator)
            ):
                found.append({
                    **repo, "full_name": f"{owner}/{name}", "topics": list(repo.get("topics", [])),
                    "owner": {"login": owner, "type": "Organization" if org else "User"},
                })
        return found

    def get_topics(self, owner: str, repo: str) -> list[str]:
        self.calls.append(f"get_topics:{owner}/{repo}")
        if self.fail_topics:
            raise GitHubError(403, "Resource not accessible by personal access token")
        found = self.repos.get(self._canonical(owner, repo))
        if found is None:
            raise NotFoundError(f"GitHub: not found ({owner}/{repo})")
        return list(found.get("topics", []))

    def add_topic(self, owner: str, repo: str, topic: str) -> list[str]:
        self.calls.append(f"add_topic:{owner}/{repo}:{topic}")
        if self.fail_topics:
            raise GitHubError(403, "Resource not accessible by personal access token")
        found = self.repos.get(self._canonical(owner, repo))
        if found is None:
            raise NotFoundError(f"GitHub: not found ({owner}/{repo})")
        topics = found.setdefault("topics", [])
        if topic not in topics:
            topics.append(topic)
        return list(topics)


    def _release_list(self, owner: str, repo: str) -> list[dict[str, Any]]:
        return self.releases.setdefault(self._canonical(owner, repo), [])

    def get_release_by_tag(self, owner: str, repo: str, tag: str) -> dict[str, Any] | None:
        self.calls.append(f"get_release_by_tag:{owner}/{repo}@{tag}")
        if self.get_repo(owner, repo) is None:
            return None
        return next((r for r in self._release_list(owner, repo) if r["tag_name"] == tag and not r["draft"]), None)

    def list_releases(self, owner: str, repo: str, *, limit: int = 30) -> list[dict[str, Any]]:
        self.calls.append(f"list_releases:{owner}/{repo}")
        return list(reversed(self._release_list(owner, repo)))[:limit]

    def create_release(self, owner, repo, *, tag, name, body, prerelease=False, draft=False):  # type: ignore[override]
        self.calls.append(f"create_release:{owner}/{repo}@{tag}{' (draft)' if draft else ''}")
        if self.get_repo(owner, repo) is None:
            raise NotFoundError(f"GitHub: not found ({owner}/{repo})")
        if not self.branches.get(self._canonical(owner, repo)):
            raise GitHubError(422, "Validation Failed — Published releases must have a valid tag")
        if any(r["tag_name"] == tag and not r["draft"] for r in self._release_list(owner, repo)):
            raise GitHubError(422, "Validation Failed — already_exists")
        release = {
            "id": self._id(),
            "tag_name": tag,
            "name": name,
            "body": body,
            "draft": draft,
            "prerelease": prerelease,
            "assets": [],
            "author": {"login": self.login},   # GitHub records the creating account
            "html_url": f"{self.repo_url(owner, repo)}/releases/tag/{tag}",
        }
        self._release_list(owner, repo).append(release)
        return release

    def _release_by_id(self, owner: str, repo: str, release_id: int) -> dict[str, Any]:
        release = next((r for r in self._release_list(owner, repo) if r["id"] == release_id), None)
        if release is None:
            raise NotFoundError(f"GitHub: not found (release {release_id})")
        return release

    def _asset_dir(self, owner: str, repo: str, release: dict[str, Any]) -> Path:
        # Draft assets live under an `untagged-<hash>` path until publication, like on GitHub.
        segment = release["tag_name"] if not release["draft"] else f"untagged-{release['id']}"
        key = self._canonical(owner, repo)
        return self._served_root(self.repos[key]) / key[0] / key[1] / "releases" / "download" / segment

    def resolve_asset_download(self, asset_api_url: str) -> tuple[str, dict[str, str]]:
        self.calls.append("resolve_asset_download")
        if self.real_asset_api:
            # The real client's request over HTTP. Its rule that the redirect target is https is left
            # out: the local server is http.
            if self.token is None:
                raise AuthError("this app is private — run `monorobot login` as a collaborator to install it")
            result = request_no_redirect(
                "GET", asset_api_url, headers=self._headers("application/octet-stream"), token=self.token,
            )
            if result.status == 302:
                return str(result.headers.get("Location")), {}
            raise NotFoundError("asset not found — or your account has no access to this private app")
        if self.token is None:
            raise AuthError("this app is private — run `monorobot login` as a collaborator to install it")
        prefix = f"{self.api_base}/repos/"
        assert asset_api_url.startswith(prefix), asset_api_url
        owner, repo, _releases, _assets, asset_id = asset_api_url[len(prefix):].split("/")
        for release in self._release_list(owner, repo):
            for asset in release["assets"]:
                if str(asset["id"]) == asset_id:
                    self._signed_counter += 1
                    served = self._asset_dir(owner, repo, release) / asset["name"]
                    rel = served.relative_to(self.server.root).as_posix()
                    return f"{self.server.url}/{rel}?sig={self._signed_counter}", {}
        raise NotFoundError("asset not found — or your account has no access to this private app")

    def publish_release(self, owner, repo, release_id, *, tag=None):  # type: ignore[override]
        self.calls.append(f"publish_release:{owner}/{repo}:{release_id}")
        release = self._release_by_id(owner, repo, release_id)
        if tag and tag != release["tag_name"]:
            raise GitHubError(422, "tag_name mismatch")
        if any(r["tag_name"] == release["tag_name"] and not r["draft"] for r in self._release_list(owner, repo)):
            raise GitHubError(422, "Validation Failed — already_exists")
        old_dir = self._asset_dir(owner, repo, release)
        release["draft"] = False
        new_dir = self._asset_dir(owner, repo, release)
        if old_dir.exists():
            new_dir.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(old_dir), str(new_dir))
        for asset in release["assets"]:
            asset["browser_download_url"] = self.release_asset_url(owner, repo, release["tag_name"], asset["name"])
        return release

    def delete_release(self, owner: str, repo: str, release_id: int) -> None:
        self.calls.append(f"delete_release:{owner}/{repo}:{release_id}")
        release = self._release_by_id(owner, repo, release_id)
        self._release_list(owner, repo).remove(release)
        served_dir = self._asset_dir(owner, repo, release)
        if served_dir.exists():
            shutil.rmtree(served_dir)

    def upload_release_asset(self, owner, repo, release_id, path, *, name=None, content_type=None):  # type: ignore[override]
        asset_name = name or Path(path).name
        self.calls.append(f"upload_asset:{owner}/{repo}:{asset_name}")
        if self.fail_upload_next > 0:
            self.fail_upload_next -= 1
            raise NetworkError("POST uploads.github.com: connection reset")
        release = self._release_by_id(owner, repo, release_id)
        if any(a["name"] == asset_name for a in release["assets"]):
            raise GitHubError(422, "Validation Failed — already_exists")
        dest = self._asset_dir(owner, repo, release) / asset_name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
        asset_id = self._id()
        asset = {
            "id": asset_id,
            "name": asset_name,
            "size": dest.stat().st_size,
            "content_type": content_type,
            "browser_download_url": self.release_asset_url(owner, repo, dest.parent.name, asset_name),
            "url": f"{self.api_base}/repos/{owner}/{repo}/releases/assets/{asset_id}",
        }
        if self.asset_digests:
            asset["digest"] = "sha256:" + hashlib.sha256(dest.read_bytes()).hexdigest()
        release["assets"].append(asset)
        return asset


    def get_branch_sha(self, owner: str, repo: str, branch: str) -> str | None:
        # None while the repo is still empty: GitHub answers 409 there.
        self.calls.append(f"get_branch_sha:{owner}/{repo}@{branch}")
        key = self._canonical(owner, repo)
        if self.pending_branch_polls > 0:
            self.pending_branch_polls -= 1
            if self.pending_branch_polls == 0:
                default = self.repos[key]["default_branch"]
                self.branches.setdefault(key, {})[default] = _sha(f"{owner}/{repo}@init".encode())
            return None
        return self.branches.get(key, {}).get(branch)

    def fetch_ssh_keys(self, handle: str) -> list[str]:
        self.calls.append(f"fetch_ssh_keys:{handle}")
        for known, keys in self.keys.items():
            if known.lower() == handle.lower():
                return list(keys)
        # Like github.com/<name>.keys: 404 for organizations and unknown accounts.
        if self._org(handle) is not None or self.get_account(handle) is None:
            raise NotFoundError(f"no GitHub user or org named {handle!r}")
        return []

    def fetch_signer_keys(self, handle: str) -> list[str]:
        if self.signer_keys_error is not None:
            self.calls.append(f"fetch_ssh_keys:{handle}")
            raise self.signer_keys_error
        return self.fetch_ssh_keys(handle)

    def add_ssh_signing_key(self, *, title: str, key: str) -> dict[str, Any]:
        self.calls.append(f"add_ssh_signing_key:{title}")
        if not self.can_add_keys:
            raise GitHubError(404, "Not Found")
        keys = self.keys.setdefault(self.login, [])
        if key not in keys:
            keys.append(key)
        return {"id": self._id(), "key": key, "title": title}


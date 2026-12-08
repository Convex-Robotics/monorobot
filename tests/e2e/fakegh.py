"""fakegh: a fake GitHub over HTTP for the end-to-end tests. Standard library only.

    python -m tests.e2e.fakegh --state DIR [--port 0]

It prints ``FAKEGH_READY <port>`` once it listens on 127.0.0.1 and exits when its stdin closes. One port serves
``/api``, ``/web``, ``/raw``, ``/uploads``, ``/cdn``, a fake of the hosted store under ``/store`` (its catalog and
listing calls) and the test's ``/_control``; a request for any other host is answered 403 and recorded as an
escape. ``GHState`` writes the state folder, which is read on every request.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import select
import shutil
import signal
import socket
import sys
import tempfile
import threading
import time
import urllib.parse
import zlib
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

READY_PREFIX = "FAKEGH_READY"
AREAS = ("api", "web", "raw", "uploads", "cdn", "store")
DEVICE_USER_CODE = "E2E0-0001"
DEVICE_MODES = ("ok", "deny", "expire", "pending")
CDN_SIGNATURE = "e2e"
GITHUB_WEB = b"https://github.com/"        # in served repo files, rewritten to fakegh's /web base
RATE_LIMIT = 5000
CONTENTS_INLINE_MAX = 1024 * 1024          # the contents API inlines base64 up to 1 MB
DOCS = "https://docs.github.com/rest"
_RAW_ACCEPTS = ("application/vnd.github.raw", "application/vnd.github.v3.raw")
_TOKEN_RE = re.compile(r"(?:gh[opsu]_|github_pat_)[A-Za-z0-9_]+")
_RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")
_STREAM_CHUNK = 64 * 1024
TUNNEL_PORT = 443               # --allow-host tunnels HTTPS only
TUNNEL_IDLE_S = 120.0           # a tunnel with no traffic either way for this long is closed
STORE_CATALOG = "store/catalog.json"     # the fake store's catalog, in the state folder
STORE_SCHEMA = "monorobot-catalog/1.0"
STORE_SESSION_PREFIX = "rass_"
STORE_LISTING_MODES = ("live", "held", "unavailable")
SIGNING_KEY_SCOPE = "admin:ssh_signing_key"
REPO_NAME_RE = re.compile(r"[A-Za-z0-9._-]{1,100}")
TOPIC_RE = re.compile(r"[a-z0-9][a-z0-9-]{0,49}")
MAX_TOPICS = 20
KEY_TYPES = ("ssh-ed25519", "ssh-rsa", "ecdsa-sha2-nistp256", "ecdsa-sha2-nistp384", "ecdsa-sha2-nistp521",
             "sk-ssh-ed25519@openssh.com", "sk-ecdsa-sha2-nistp256@openssh.com")
_KEY_BLOB_RE = re.compile(r"[A-Za-z0-9+/]+=*")
_REF_BAD_RE = re.compile(r"^/|/$|//|\.\.|@\{|[\x00-\x20\x7f~^:?*\[\\]")

Connect = Callable[[str, int], socket.socket]


def _connect(host: str, port: int) -> socket.socket:
    return socket.create_connection((host, port), timeout=30)


def now_ms() -> int:
    return int(time.time() * 1000)


def iso_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def stable_id(text: str) -> int:
    """A positive id that stays the same across runs for the same thing."""
    return zlib.crc32(text.encode("utf-8")) % 2_000_000_000 + 1


def scrub(text: str, tokens: Iterable[str] = ()) -> str:
    """``text`` with every token (known ones and anything token-shaped) replaced by ``[token]``."""
    for token in tokens:
        if token:
            text = text.replace(token, "[token]")
    return _TOKEN_RE.sub("[token]", text)


def _read_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _safe(segment: str) -> str:
    """A path segment that can't leave the state folder."""
    if segment in ("", ".", "..") or "/" in segment or "\\" in segment or "\x00" in segment:
        raise LookupError(segment)
    return segment


def _ref_folder(ref: str) -> str:
    """The folder a branch's files live in: its name, with ``/`` quoted (``publish%2Fx``). Git's rules on names."""
    if ref in ("", ".") or _REF_BAD_RE.search(ref) or ref.endswith((".", ".lock")):
        raise LookupError(ref)
    return urllib.parse.quote(ref, safe="")


def blob_sha(data: bytes) -> str:
    """Git's blob id for ``data`` (what the contents API calls a file's ``sha``)."""
    return hashlib.sha1(b"blob %d\x00" % len(data) + data).hexdigest()


def tree_sha(tree: Mapping[str, bytes]) -> str:
    """A branch's sha: a hash of its files, so the same files always give the same sha."""
    digest = hashlib.sha1(b"tree\x00")
    for path in sorted(tree):
        digest.update(path.encode("utf-8") + b"\x00" + blob_sha(tree[path]).encode("ascii") + b"\n")
    return digest.hexdigest()


def _read_tree(folder: Path) -> dict[str, bytes]:
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


def _write_tree(folder: Path, tree: Mapping[str, bytes]) -> None:
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    for path, data in tree.items():
        target = folder.joinpath(*(_safe(segment) for segment in path.split("/")))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)


def _store_latest(versions: Mapping[str, Any]) -> str:
    """The highest version, a release above its pre-releases (``0.2.0`` > ``0.2.0rc1`` > ``0.1.0``)."""
    def key(version: str) -> tuple[tuple[int, ...], int, str]:
        match = re.match(r"(\d+(?:\.\d+)*)(.*)", version)
        numbers = tuple(int(n) for n in match.group(1).split(".")) if match else ()
        rest = match.group(2) if match else version
        return numbers, 0 if rest else 1, rest

    return max(versions, key=key) if versions else ""


def _etag(data: bytes) -> str:
    return '"' + hashlib.sha1(data).hexdigest() + '"'


def _etag_matches(header: str | None, etag: str) -> bool:
    if not header:
        return False
    wanted = {part.strip().removeprefix("W/") for part in header.split(",")}
    return etag in wanted or "*" in wanted


@dataclass(frozen=True)
class Who:
    """Who a request is from: nobody (no ``Authorization``), a known token's login, or a bad token."""

    login: str | None = None
    scopes: tuple[str, ...] = ()
    bad_token: bool = False
    read_only: bool = False          # never writes, whatever the account may do
    owners: tuple[str, ...] = ()     # a fine-grained token: reads every repo of these owners, no other private one

    @property
    def label(self) -> str | None:
        """What the call log records: never the token itself."""
        if self.bad_token:
            return "invalid"
        return self.login

    @property
    def private_scope(self) -> bool:
        """The token may see private repositories at all (classic ``repo`` scope, or a fine-grained token)."""
        return "repo" in self.scopes or bool(self.owners)


@dataclass
class Repo:
    owner: str          # as spelled on disk
    name: str
    path: Path
    meta: dict[str, Any]

    @property
    def private(self) -> bool:
        return bool(self.meta.get("private", False))

    @property
    def default_branch(self) -> str:
        return str(self.meta.get("default_branch") or "main")

    @property
    def full_name(self) -> str:
        return f"{self.owner}/{self.name}"

    @property
    def parent(self) -> str | None:
        parent = self.meta.get("parent")
        return str(parent) if parent else None

    def collaborators(self) -> dict[str, str]:
        raw = self.meta.get("collaborators") or {}
        if isinstance(raw, list):
            return {str(login).lower(): "read" for login in raw}
        return {str(login).lower(): str(role) for login, role in dict(raw).items()}


@dataclass
class Release:
    repo: Repo
    tag: str
    path: Path
    meta: dict[str, Any]
    assets: list[tuple[str, Path]] = field(default_factory=list)

    @property
    def draft(self) -> bool:
        return bool(self.meta.get("draft", False))

    @property
    def id(self) -> int:
        return int(self.meta.get("id") or stable_id(f"release:{self.repo.owner}/{self.repo.name}/{self.tag}".lower()))

    @property
    def label(self) -> str:
        """The tag in its download URLs: a draft owns no tag yet, so GitHub says ``untagged-<hash>``."""
        if not self.draft:
            return self.tag
        return "untagged-" + hashlib.sha1(str(self.id).encode("ascii")).hexdigest()[:20]

    def asset_id(self, name: str) -> int:
        """An uploaded asset keeps the id it got (also once its draft is published); a fixture's comes from its tag."""
        ids = self.meta.get("asset_ids") or {}
        if name in ids:
            return int(ids[name])
        return stable_id(f"asset:{self.repo.owner}/{self.repo.name}/{self.tag}/{name}".lower())

    def content_type(self, name: str) -> str:
        return str((self.meta.get("content_types") or {}).get(name) or "application/octet-stream")


class State:
    """Reads the state folder. Every lookup goes to disk, so edits show up at once."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def accounts(self) -> dict[str, dict[str, Any]]:
        """``{"users": {login_lower: entry}, "orgs": {login_lower: entry}}``, each entry with its ``login``."""
        raw = _read_json(self.root / "accounts.json", {})
        out: dict[str, dict[str, Any]] = {"users": {}, "orgs": {}}
        for kind in ("users", "orgs"):
            for login, entry in dict(raw.get(kind) or {}).items():
                out[kind][str(login).lower()] = {"login": str(login), **dict(entry or {})}
        return out

    def account(self, login: str) -> tuple[str, dict[str, Any]] | None:
        """``("User" | "Organization", entry)`` for ``login``, case-insensitively."""
        accounts = self.accounts()
        if login.lower() in accounts["users"]:
            return "User", accounts["users"][login.lower()]
        if login.lower() in accounts["orgs"]:
            return "Organization", accounts["orgs"][login.lower()]
        return None

    def account_json(self, login: str) -> dict[str, Any]:
        found = self.account(login)
        kind, entry = found if found else ("User", {"login": login})
        name = str(entry["login"])
        return {"login": name, "id": int(entry.get("id") or stable_id(f"account:{name.lower()}")), "type": kind}

    def tokens(self) -> dict[str, dict[str, Any]]:
        return dict(_read_json(self.root / "tokens.json", {}))

    def who(self, authorization: str | None) -> Who:
        if not authorization:
            return Who()
        scheme, _, token = authorization.strip().partition(" ")
        if scheme.lower() not in ("bearer", "token") or not token.strip():
            return Who(bad_token=True)
        entry = self.tokens().get(token.strip())
        if not isinstance(entry, Mapping) or not entry.get("login"):
            return Who(bad_token=True)
        return Who(login=str(entry["login"]), scopes=tuple(str(s) for s in entry.get("scopes") or ()),
                   read_only=bool(entry.get("read_only", False)),
                   owners=tuple(str(o) for o in entry.get("owners") or ()))

    def org_members(self, org: str, *, public_only: bool = False) -> set[str]:
        entry = self.accounts()["orgs"].get(org.lower())
        if entry is None:
            return set()
        key = "public_members" if public_only else "members"
        return {str(m).lower() for m in entry.get(key) or ()}

    def device(self) -> dict[str, Any]:
        return {"mode": "ok", "polls_before_ok": 1, **dict(_read_json(self.root / "device.json", {}))}

    def _find_dir(self, parent: Path, name: str) -> Path | None:
        """The folder named ``name`` in any case, spelled as on disk (also on a case-insensitive disk)."""
        _safe(name)
        if not parent.is_dir():
            return None
        folded = [entry for entry in parent.iterdir() if entry.is_dir() and entry.name.lower() == name.lower()]
        exact = [entry for entry in folded if entry.name == name]
        return (exact or folded or [None])[0]

    def repo(self, owner: str, name: str) -> Repo | None:
        owner_dir = self._find_dir(self.root / "repos", owner)
        repo_dir = self._find_dir(owner_dir, name) if owner_dir else None
        if repo_dir is None:
            return None
        return Repo(owner_dir.name, repo_dir.name, repo_dir, dict(_read_json(repo_dir / "repo.json", {})))

    def repo_named(self, full_name: str | None) -> Repo | None:
        owner, _, name = str(full_name or "").partition("/")
        return self.repo(owner, name) if owner and name else None

    def all_repos(self) -> list[Repo]:
        root = self.root / "repos"
        found = []
        for owner_dir in sorted(root.iterdir()) if root.is_dir() else []:
            for repo_dir in sorted(owner_dir.iterdir()) if owner_dir.is_dir() else []:
                if (repo_dir / "repo.json").is_file():
                    found.append(Repo(owner_dir.name, repo_dir.name, repo_dir,
                                      dict(_read_json(repo_dir / "repo.json", {}))))
        return found

    @staticmethod
    def save_repo(repo: Repo) -> None:
        _write_json(repo.path / "repo.json", repo.meta)

    def create_repo(self, owner: str, name: str, *, private: bool, description: str = "", auto_init: bool = False,
                    extra: Mapping[str, Any] | None = None) -> Repo:
        """A new repository; ``auto_init`` commits a README to ``main`` as GitHub does."""
        owner_dir = self._find_dir(self.root / "repos", owner) or self.root / "repos" / _safe(owner)
        now = iso_now()
        meta: dict[str, Any] = {"private": private, "default_branch": "main", "collaborators": {}, "topics": [],
                                "description": description, "archived": False, "created_at": now, "pushed_at": now,
                                **dict(extra or {})}
        repo = Repo(owner_dir.name, _safe(name), owner_dir / _safe(name), meta)
        self.save_repo(repo)
        if auto_init:
            readme = f"# {name}\n" + (f"\n{description}\n" if description else "")
            self.set_branch(repo, repo.default_branch, {"README.md": readme.encode("utf-8")})
        return repo

    @staticmethod
    def branch_folder(repo: Repo, ref: str) -> Path:
        return repo.path / "files" / _ref_folder(ref)

    @staticmethod
    def branches(repo: Repo) -> list[str]:
        root = repo.path / "files"
        return sorted(urllib.parse.unquote(p.name) for p in root.iterdir() if p.is_dir()) if root.is_dir() else []

    def tree(self, repo: Repo, ref: str) -> dict[str, bytes] | None:
        """Every file on branch ``ref`` (``path -> bytes``, as stored), or None when there is no such branch."""
        folder = self.branch_folder(repo, ref)
        return _read_tree(folder) if folder.is_dir() else None

    @staticmethod
    def sha_of(tree: Mapping[str, bytes]) -> str:
        return tree_sha(tree)

    def set_branch(self, repo: Repo, ref: str, tree: Mapping[str, bytes], *, base: str | None = None) -> str:
        """Make branch ``ref`` hold ``tree`` (``base``: the sha it now starts from); returns its new sha."""
        _write_tree(self.branch_folder(repo, ref), tree)
        if base is not None:
            refs = self.refs(repo)
            refs[ref] = {"base": base}
            _write_json(repo.path / "refs.json", refs)
        repo.meta["pushed_at"] = iso_now()
        self.save_repo(repo)
        return tree_sha(tree)

    def delete_branch(self, repo: Repo, ref: str) -> None:
        shutil.rmtree(self.branch_folder(repo, ref), ignore_errors=True)
        refs = self.refs(repo)
        if refs.pop(ref, None) is not None:
            _write_json(repo.path / "refs.json", refs)

    @staticmethod
    def refs(repo: Repo) -> dict[str, dict[str, Any]]:
        return dict(_read_json(repo.path / "refs.json", {}))

    def branch_base(self, repo: Repo, ref: str) -> str | None:
        """The sha branch ``ref`` was created from (or last reset to), when fakegh made or moved it."""
        base = (self.refs(repo).get(ref) or {}).get("base")
        return str(base) if base else None

    @staticmethod
    def save_object(repo: Repo, tree: Mapping[str, bytes]) -> str:
        """Keep ``tree`` under its sha, so a branch can later be made from that sha; returns the sha."""
        sha = tree_sha(tree)
        folder = repo.path / "objects" / sha
        if not folder.is_dir():
            _write_tree(folder, tree)
        return sha

    @staticmethod
    def save_commit(repo: Repo, sha: str, parents: list[str]) -> None:
        """Remember the parents of a commit made with the Git Data API (a branch moved to it starts from the first)."""
        commits = dict(_read_json(repo.path / "commits.json", {}))
        commits[sha] = {"parents": list(parents)}
        _write_json(repo.path / "commits.json", commits)

    def commit_parents(self, repo: Repo, sha: str) -> list[str] | None:
        """The parents of a commit the Git Data API made, here or in the repo this forks; None for any other sha."""
        seen: set[str] = set()
        current: Repo | None = repo
        while current is not None and current.full_name.lower() not in seen:
            seen.add(current.full_name.lower())
            entry = dict(_read_json(current.path / "commits.json", {})).get(sha)
            if isinstance(entry, dict):
                return [str(p) for p in entry.get("parents") or []]
            current = self.repo_named(current.parent)
        return None

    @staticmethod
    def save_blob(repo: Repo, data: bytes) -> str:
        sha = blob_sha(data)
        path = repo.path / "blobs" / sha
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        return sha

    @staticmethod
    def load_blob(repo: Repo, sha: str) -> bytes | None:
        path = repo.path / "blobs" / sha
        return path.read_bytes() if re.fullmatch(r"[0-9a-f]{40}", sha) and path.is_file() else None

    def load_object(self, repo: Repo, sha: str) -> dict[str, bytes] | None:
        """The files of ``sha`` in this repo or, as git shares objects with forks, the repo it forks."""
        seen: set[str] = set()
        current: Repo | None = repo
        while current is not None and current.full_name.lower() not in seen:
            seen.add(current.full_name.lower())
            if re.fullmatch(r"[0-9a-f]{40}", sha) and (current.path / "objects" / sha).is_dir():
                return _read_tree(current.path / "objects" / sha)
            current = self.repo_named(current.parent)
        return None

    @staticmethod
    def file_path(repo: Repo, ref: str, path: str) -> Path:
        """Where the repo's file ``path`` on ``ref`` lives in the state folder (it may not exist)."""
        target = repo.path / "files" / _ref_folder(ref)
        for segment in path.split("/"):
            target = target / _safe(segment)
        return target

    def file(self, repo: Repo, ref: str, path: str) -> bytes | None:
        """The file ``path`` on branch ``ref``, or at commit ``ref`` when no branch has that name (as GitHub reads)."""
        target = self.file_path(repo, ref, path)
        if target.is_file():
            return target.read_bytes()
        if not self.branch_folder(repo, ref).is_dir() and re.fullmatch(r"[0-9a-f]{40}", ref):
            return (self.load_object(repo, ref) or {}).get(path)
        return None

    def new_id(self, repo: Repo, kind: str) -> int:
        counters = repo.meta.setdefault("ids", {})
        counters[kind] = int(counters.get(kind) or 0) + 1
        self.save_repo(repo)
        return stable_id(f"{kind}:{repo.owner}/{repo.name}#{counters[kind]}".lower())

    def store_catalog(self) -> dict[str, Any]:
        """The fake store's catalog (``monorobot-catalog/1.0``): empty until something is listed."""
        doc = _read_json(self.root / STORE_CATALOG, None)
        return doc if isinstance(doc, dict) else {"schema": STORE_SCHEMA, "updated": "", "apps": {}}

    def save_store_catalog(self, doc: Mapping[str, Any]) -> bytes:
        data = (json.dumps(doc, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
        target = self.root / STORE_CATALOG
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return data

    def update_user(self, login: str, change: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
        """Change one user's entry in accounts.json (made when missing); returns the entry."""
        path = self.root / "accounts.json"
        data = dict(_read_json(path, {}))
        users = data.setdefault("users", {})
        name = next((k for k in users if k.lower() == login.lower()), login)
        entry = users.setdefault(name, {"id": stable_id(f"account:{login.lower()}"), "name": "", "keys": [],
                                        "signing_keys": []})
        change(entry)
        _write_json(path, data)
        return entry

    def releases(self, repo: Repo) -> list[Release]:
        root = repo.path / "releases"
        if not root.is_dir():
            return []
        out = []
        for entry in sorted(root.iterdir()):
            if entry.is_dir():
                out.append(self._release(repo, entry))
        out.sort(key=lambda r: (str(r.meta.get("created_at") or ""), r.tag), reverse=True)
        return out

    def _release(self, repo: Repo, path: Path) -> Release:
        meta = dict(_read_json(path / "release.json", {}))
        tag = str(meta.get("tag_name") or path.name)
        assets_dir = path / "assets"
        assets = sorted((p.name, p) for p in assets_dir.iterdir() if p.is_file()) if assets_dir.is_dir() else []
        return Release(repo, tag, path, meta, assets)

    def role(self, repo: Repo, who: Who) -> str | None:
        """``admin``, ``write`` (or ``maintain``), ``read`` or None (no access beyond a public repo)."""
        if who.login is None:
            return None
        login = who.login.lower()
        if who.owners:
            # A fine-grained token: the repos of its owners, read only, and nothing else.
            role = "read" if repo.owner.lower() in {o.lower() for o in who.owners} else None
        elif login == repo.owner.lower() or login in self.org_members(repo.owner):
            role = "admin"
        else:
            role = repo.collaborators().get(login)
        return "read" if role and who.read_only else role

    def can_see(self, repo: Repo, who: Who) -> bool:
        if not repo.private:
            return True
        # A token without the `repo` scope sees public repositories only.
        return who.private_scope and self.role(repo, who) is not None

    def permissions(self, repo: Repo, who: Who) -> dict[str, bool] | None:
        if who.login is None:
            return None
        role = self.role(repo, who) if (not repo.private or who.private_scope) else None
        admin = role == "admin"
        push = role in ("admin", "maintain", "write")
        pull = push or role == "read" or not repo.private
        return {"admin": admin, "maintain": admin or role == "maintain", "push": push, "triage": push, "pull": pull}


class GHState:
    """Builds a state folder for fakegh. Output is deterministic (sorted JSON, fixed ids)."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _update(self, name: str, change) -> None:
        path = self.root / name
        data = _read_json(path, {})
        change(data)
        _write_json(path, data)

    def user(self, login: str, *, id: int | None = None, name: str = "",
             keys: Iterable[str] = (), signing_keys: Iterable[str] = ()) -> None:
        entry = {"id": id or stable_id(f"account:{login.lower()}"), "name": name,
                 "keys": list(keys), "signing_keys": list(signing_keys)}
        self._update("accounts.json", lambda d: d.setdefault("users", {}).__setitem__(login, entry))

    def org(self, login: str, *, id: int | None = None, members: Iterable[str] = (),
            public_members: Iterable[str] = ()) -> None:
        entry = {"id": id or stable_id(f"account:{login.lower()}"), "members": list(members),
                 "public_members": list(public_members)}
        self._update("accounts.json", lambda d: d.setdefault("orgs", {}).__setitem__(login, entry))

    def token(self, token: str, login: str, scopes: Iterable[str] = ("repo", "admin:ssh_signing_key"), *,
              read_only: bool = False, owners: Iterable[str] = ()) -> None:
        """A token fakegh accepts. ``read_only`` never writes; ``owners`` makes it a fine-grained token that
        reads every repo of those owners and no other private one."""
        entry: dict[str, Any] = {"login": login, "scopes": list(scopes)}
        if read_only:
            entry["read_only"] = True
        if owners:
            entry["owners"] = list(owners)
        self._update("tokens.json", lambda d: d.__setitem__(token, entry))

    def device(self, *, login: str, mode: str = "ok", polls_before_ok: int = 1, token: str | None = None) -> None:
        data: dict[str, Any] = {"login": login, "mode": mode, "polls_before_ok": polls_before_ok}
        if token:
            data["token"] = token
        _write_json(self.root / "device.json", data)

    def repo(self, owner: str, name: str, *, private: bool = False, default_branch: str = "main",
             collaborators: Mapping[str, str] | Iterable[str] = (), topics: Iterable[str] = (),
             description: str = "", archived: bool = False) -> Path:
        path = self.root / "repos" / _safe(owner) / _safe(name)
        collab = dict(collaborators) if isinstance(collaborators, Mapping) else dict.fromkeys(collaborators, "read")
        _write_json(path / "repo.json", {
            "private": private, "default_branch": default_branch, "collaborators": collab,
            "topics": list(topics), "description": description, "archived": archived,
        })
        return path

    def file(self, owner: str, repo: str, path: str, data: bytes | str, *, ref: str = "main") -> Path:
        target = self.root / "repos" / _safe(owner) / _safe(repo) / "files" / _ref_folder(ref)
        for segment in path.split("/"):
            target = target / _safe(segment)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data.encode("utf-8") if isinstance(data, str) else data)
        return target

    @staticmethod
    def _write_release(path: Path, assets: Mapping[str, bytes | Path], meta: dict[str, Any]) -> None:
        _write_json(path / "release.json", meta)
        (path / "assets").mkdir(parents=True, exist_ok=True)
        for name, content in assets.items():
            data = content.read_bytes() if isinstance(content, Path) else content
            (path / "assets" / _safe(name)).write_bytes(data)

    @staticmethod
    def _release_meta(tag: str, *, author: str, name: str | None, body: str, draft: bool,
                      prerelease: bool, created_at: str) -> dict[str, Any]:
        return {"tag_name": tag, "name": name if name is not None else tag, "body": body, "draft": draft,
                "prerelease": prerelease, "author": author, "created_at": created_at,
                "published_at": None if draft else created_at}

    def release(self, owner: str, repo: str, tag: str, assets: Mapping[str, bytes | Path], *, author: str,
                name: str | None = None, body: str = "", draft: bool = False, prerelease: bool = False,
                created_at: str = "2026-10-20T09:00:00Z") -> Path:
        path = self.root / "repos" / _safe(owner) / _safe(repo) / "releases" / _safe(tag)
        meta = self._release_meta(tag, author=author, name=name, body=body, draft=draft,
                                  prerelease=prerelease, created_at=created_at)
        self._write_release(path, assets, meta)
        return path

    def store_catalog(self, doc: Mapping[str, Any]) -> Path:
        """What the fake store lists: a whole ``monorobot-catalog/1.0`` document."""
        target = self.root / STORE_CATALOG
        _write_json(target, dict(doc))
        return target

    def stage(self, key: str, version: str, *, owner: str, repo: str, assets: Mapping[str, bytes | Path],
              author: str, catalog_app: str | None, catalog_entry: Mapping[str, Any] | None,
              tag: str | None = None, latest: bool = True, body: str = "",
              created_at: str = "2026-10-21T09:00:00Z") -> Path:
        """A version ``POST /_control/publish {"key", "version"}`` releases and lists in the fake store later.

        ``catalog_app`` None stages a release of an app the store doesn't list: publishing it lists nothing.
        """
        tag = tag or f"v{version}"
        path = self.root / "staged" / _safe(f"{key.replace('/', '__')}@{version}")
        stage: dict[str, Any] = {"key": key, "version": version, "owner": owner, "repo": repo, "tag": tag}
        if catalog_app is not None:
            stage["catalog"] = {"app": catalog_app, "entry": dict(catalog_entry or {}), "latest": latest}
        _write_json(path / "stage.json", stage)
        meta = self._release_meta(tag, author=author, name=None, body=body, draft=False,
                                  prerelease=False, created_at=created_at)
        self._write_release(path / "release", assets, meta)
        return path


class Reply:
    """One answer: status, headers and a body (bytes, or a file streamed with Range and throttling)."""

    def __init__(self, status: int, body: bytes = b"", headers: Mapping[str, str] | None = None,
                 *, stream: bytes | None = None) -> None:
        self.status = status
        self.body = body
        self.headers = dict(headers or {})
        self.stream = stream    # CDN bytes: written in chunks so throttle and offline apply mid-transfer


def _json_reply(status: int, data: Any, headers: Mapping[str, str] | None = None) -> Reply:
    body = (json.dumps(data, indent=2) + "\n").encode("utf-8")
    return Reply(status, body, {"Content-Type": "application/json; charset=utf-8", **(headers or {})})


def _not_found(doc: str = "") -> Reply:
    return _json_reply(404, {"message": "Not Found", "documentation_url": f"{DOCS}{doc}", "status": "404"})


def _error(status: int, message: str) -> Reply:
    return _json_reply(status, {"message": message, "documentation_url": DOCS, "status": str(status)})


def _validation_failed(resource: str, code: str, *, field: str | None = None, message: str | None = None) -> Reply:
    """GitHub's 422: ``{"message": "Validation Failed", "errors": [{resource, code, field?, message?}]}``."""
    error: dict[str, Any] = {"resource": resource, "code": code}
    if field:
        error["field"] = field
    if message:
        error["message"] = message
    return _json_reply(422, {"message": "Validation Failed", "errors": [error], "documentation_url": DOCS,
                             "status": "422"})


class _Refused(Exception):
    """A request GitHub would refuse, with its answer."""

    def __init__(self, reply: Reply) -> None:
        super().__init__(reply.status)
        self.reply = reply


class FakeGitHubServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, state_dir: Path, *, host: str = "127.0.0.1", port: int = 0, log=None,
                 allow_hosts: Iterable[str] = (), connect: Connect | None = None) -> None:
        super().__init__((host, port), _Handler)
        self.state = State(Path(state_dir))
        self.state.root.mkdir(parents=True, exist_ok=True)
        self.log = log or (lambda line: print(line, file=sys.stderr, flush=True))
        self.lock = threading.RLock()
        self.calls: list[dict[str, Any]] = []
        self.escapes: list[dict[str, Any]] = []
        self.allow_hosts = frozenset(h.strip().lower() for h in allow_hosts if h.strip())
        self.proxy_allow = True          # POST /_control/proxy {"allow": false} refuses the allowed hosts too
        self.allowed: list[dict[str, Any]] = []
        self.connect = connect or _connect
        self.seq = 0
        self.offline = False
        self.ratelimits: list[list[Any]] = []        # [path prefix, requests left (negative: no end)]
        self.throttle_bps = 0
        self.device_polls: dict[str, int] = {}
        self.device_codes: set[str] = set()
        self.store_sessions: dict[str, str] = {}    # the fake store's sessions: session -> login
        self.store_listing = "live"                   # POST /_control/store {"listing": ...}
        self._snapshot = Path(tempfile.mkdtemp(prefix="fakegh-snapshot-"))
        shutil.copytree(self.state.root, self._snapshot / "state")

    @property
    def port(self) -> int:
        return int(self.server_address[1])

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def base(self, area: str) -> str:
        return f"{self.url}/{area}"

    def served_file(self, data: bytes) -> bytes:
        """A repo file as fakegh serves it: links to github.com point at fakegh's web area."""
        return data.replace(GITHUB_WEB, f"{self.base('web')}/".encode("ascii"))

    def known_tokens(self) -> list[str]:
        try:
            return list(self.state.tokens())
        except (OSError, ValueError):
            return []

    def scrub(self, text: str) -> str:
        """``text`` with every token fakegh knows, and anything token-shaped, replaced by ``[token]``."""
        return scrub(text, self.known_tokens())

    def record_call(self, *, method: str, area: str, path: str, who: Who, status: int, range_: str | None) -> None:
        shown = scrub(path, self.known_tokens())
        with self.lock:
            self.seq += 1
            self.calls.append({"seq": self.seq, "ts": now_ms(), "method": method, "area": area, "path": shown,
                               "auth": who.label, "status": status, "range": range_})
        self.log(f"fakegh {method} {area} {shown} {status} auth={who.label or '-'}")

    def record_escape(self, method: str, target: str) -> None:
        shown = scrub(target, self.known_tokens())
        with self.lock:
            self.escapes.append({"ts": now_ms(), "method": method, "target": shown})
        self.log(f"fakegh ESCAPE {method} {shown} refused")

    def tunnel_allowed(self, host: str, port: int) -> bool:
        """``CONNECT host:port`` may go out: ``--allow-host`` named the host, the port is 443, the proxy allows."""
        with self.lock:
            return self.proxy_allow and port == TUNNEL_PORT and host.lower() in self.allow_hosts

    def record_allowed(self, target: str, status: int) -> None:
        with self.lock:
            self.allowed.append({"ts": now_ms(), "method": "CONNECT", "target": target, "status": status})
        self.log(f"fakegh ALLOWED CONNECT {target} {status}")

    def rate_limited(self, full_path: str) -> bool:
        with self.lock:
            for rule in self.ratelimits:
                prefix, left = rule
                if full_path.startswith(prefix) and left != 0:
                    if left > 0:
                        rule[1] = left - 1
                    return True
        return False

    def reset(self) -> None:
        """Back to the state at start: files, toggles, device polls, the store's sessions and mode and the call log
        (escapes and tunnels are kept)."""
        with self.lock:
            self.store_sessions.clear()
            self.store_listing = "live"
            root = self.state.root
            for entry in list(root.iterdir()):
                if entry.is_dir() and not entry.is_symlink():
                    shutil.rmtree(entry)
                else:
                    entry.unlink()
            shutil.copytree(self._snapshot / "state", root, dirs_exist_ok=True)
            self.calls.clear()
            self.offline = False
            self.proxy_allow = True
            self.ratelimits.clear()
            self.throttle_bps = 0
            self.device_polls.clear()
            self.device_codes.clear()

    def server_close(self) -> None:
        super().server_close()
        shutil.rmtree(self._snapshot, ignore_errors=True)


class _Handler(BaseHTTPRequestHandler):
    server: FakeGitHubServer  # type: ignore[assignment]

    def log_message(self, *_args: Any) -> None:    # one line per call comes from record_call
        return

    def do_GET(self) -> None:  # noqa: N802
        self._handle("GET")

    def do_HEAD(self) -> None:  # noqa: N802
        self._handle("HEAD")

    def do_POST(self) -> None:  # noqa: N802
        self._handle("POST")

    def do_PUT(self) -> None:  # noqa: N802
        self._handle("PUT")

    def do_PATCH(self) -> None:  # noqa: N802
        self._handle("PATCH")

    def do_DELETE(self) -> None:  # noqa: N802
        self._handle("DELETE")

    def do_CONNECT(self) -> None:  # noqa: N802
        # A proxy client asking for a tunnel to the outside: refused and recorded (never opened),
        # unless --allow-host named the host (the real-uv lane's package index).
        host, _, port_text = self.path.rpartition(":")
        port = int(port_text) if port_text.isdigit() else 0
        if host and self.server.tunnel_allowed(host, port):
            self._tunnel(host, port)
            return
        self.server.record_escape("CONNECT", self.path)
        self._write(Reply(403, b"fakegh: outbound connections are refused\n", {"Content-Type": "text/plain"}))
        self.close_connection = True

    def _tunnel(self, host: str, port: int) -> None:
        """Answer 200 and copy bytes both ways between the client and ``host:port`` until either side closes."""
        target = f"{host}:{port}"
        self.close_connection = True
        try:
            upstream = self.server.connect(host, port)
        except OSError as exc:
            self.server.record_allowed(target, 502)
            self._write(Reply(502, f"fakegh: {target} can't be reached: {exc}\n".encode(),
                              {"Content-Type": "text/plain"}))
            return
        self.server.record_allowed(target, 200)
        with upstream:
            self.send_response(200, "Connection established")
            self.end_headers()
            self.wfile.flush()
            client = self.connection
            peers = {client: upstream, upstream: client}
            while True:
                readable, _, _ = select.select(list(peers), [], [], TUNNEL_IDLE_S)
                if not readable:
                    return
                for sock in readable:
                    try:
                        data = sock.recv(_STREAM_CHUNK)
                        if not data:
                            return
                        peers[sock].sendall(data)
                    except OSError:
                        return

    def _body(self) -> bytes:
        """The request body, read once (every answer reads it, so the client never writes into a closed socket)."""
        cached = getattr(self, "_cached_body", None)
        if cached is None:
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = 0
            cached = self.rfile.read(length) if length > 0 else b""
            self._cached_body = cached
        return cached

    def _form(self) -> dict[str, str]:
        raw = self._body()
        if "json" in (self.headers.get("Content-Type") or ""):
            try:
                data = json.loads(raw.decode("utf-8") or "{}")
            except (ValueError, UnicodeDecodeError):
                return {}
            return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}
        return {k: v[-1] for k, v in urllib.parse.parse_qs(raw.decode("utf-8", "replace")).items()}

    def _write(self, reply: Reply, *, head: bool = False) -> None:
        data = reply.stream if reply.stream is not None else reply.body
        self.send_response(reply.status)
        headers = {**reply.headers}
        if reply.status not in (204, 304):
            headers.setdefault("Content-Length", str(len(data)))
        for key, value in headers.items():
            self.send_header(key, value)
        self.end_headers()
        if head or reply.status in (204, 304) or not data:
            return
        if reply.stream is None:
            self.wfile.write(data)
            return
        sent = 0
        while sent < len(data):
            if self.server.offline:
                self.close_connection = True
                return
            bps = self.server.throttle_bps
            step = min(_STREAM_CHUNK, max(1024, bps // 20)) if bps else _STREAM_CHUNK
            chunk = data[sent:sent + step]
            try:
                self.wfile.write(chunk)
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                return
            sent += len(chunk)
            if bps:
                time.sleep(len(chunk) / bps)

    def _handle(self, method: str) -> None:
        srv = self.server
        self._cached_body = None
        if not self.path.startswith("/"):
            target = urllib.parse.urlsplit(self.path)
            if (target.hostname, target.port) in (("127.0.0.1", srv.port), ("localhost", srv.port)):
                self.path = urllib.parse.urlunsplit(("", "", target.path or "/", target.query, ""))
            else:
                self.server.record_escape(method, urllib.parse.urlunsplit(
                    (target.scheme, target.netloc, target.path, "", "")))
                self._write(Reply(403, b"fakegh: outbound requests are refused\n", {"Content-Type": "text/plain"}))
                self.close_connection = True
                return

        split = urllib.parse.urlsplit(self.path)
        try:
            segments = [urllib.parse.unquote(s) for s in split.path.split("/")[1:]]
        except ValueError:
            segments = []
        area = segments[0] if segments else ""
        rest = segments[1:]
        query = {k: v[-1] for k, v in urllib.parse.parse_qs(split.query).items()}

        if area == "_control":
            try:
                reply = self._control(method, rest, query)
            except LookupError:
                reply = _json_reply(404, {"error": "no such repo"})
            except (TypeError, ValueError) as exc:
                reply = _json_reply(400, {"error": str(exc)})
            self._write(reply)
            return

        self._body()
        with srv.lock:      # a reset may be swapping the state folder
            who = srv.state.who(self.headers.get("Authorization"))
            if area == "store":     # the fake store's own sessions, logged as "session:<login>"
                value = str(self.headers.get("Authorization") or "")
                login = srv.store_sessions.get(value.removeprefix("Bearer ").strip()) if value else None
                who = Who(login=f"session:{login}") if login else (Who(bad_token=True) if value else Who())
        sub_path = self.path[len(area) + 1:] if area in AREAS else self.path
        range_header = self.headers.get("Range")
        if srv.offline:
            # Like a dropped network: the connection closes with no answer.
            srv.record_call(method=method, area=area or "-", path=sub_path, who=who, status=0, range_=range_header)
            self.close_connection = True
            return
        if srv.rate_limited(split.path):
            reply = self._rate_limit_reply()
        else:
            try:
                with srv.lock:
                    reply = self._dispatch(method, area, rest, query, who)
            except _Refused as refused:
                reply = refused.reply
            except LookupError:
                reply = _not_found()
            except Exception as exc:  # noqa: BLE001 - a broken state file: say so instead of dropping the line
                reply = _json_reply(500, {"message": f"fakegh: {type(exc).__name__}: {exc}"})
        srv.record_call(method=method, area=area or "-", path=sub_path, who=who, status=reply.status,
                        range_=range_header)
        self._write(reply, head=method == "HEAD")

    def _rate_limit_reply(self) -> Reply:
        reset = int(time.time()) + 60
        return _json_reply(403, {
            "message": "API rate limit exceeded for 127.0.0.1. (But here's the good news: Authenticated "
                       "requests get a higher rate limit.)",
            "documentation_url": f"{DOCS}/overview/resources-in-the-rest-api#rate-limiting",
        }, {"X-RateLimit-Limit": "60", "X-RateLimit-Remaining": "0", "X-RateLimit-Used": "60",
            "X-RateLimit-Reset": str(reset), "X-RateLimit-Resource": "core"})

    def _dispatch(self, method: str, area: str, rest: list[str], query: dict[str, str], who: Who) -> Reply:
        if area == "api":
            reply = self._api(method, rest, query, who)
            reply.headers.setdefault("X-RateLimit-Limit", str(RATE_LIMIT if who.login else 60))
            reply.headers.setdefault("X-RateLimit-Remaining", str((RATE_LIMIT if who.login else 60) - 1))
            reply.headers.setdefault("X-RateLimit-Reset", str(int(time.time()) + 3600))
            reply.headers.setdefault("X-RateLimit-Resource", "core")
            if who.login:
                reply.headers.setdefault("X-OAuth-Scopes", ", ".join(who.scopes))
            return reply
        if area == "web":
            return self._web(method, rest)
        if area == "raw":
            return self._raw(method, rest)
        if area == "cdn":
            return self._cdn(method, rest, query)
        if area == "uploads":
            return self._uploads(method, rest, query, who)
        if area == "store":
            return self._store(method, rest)
        return _not_found()

    def _api(self, method: str, rest: list[str], query: dict[str, str], who: Who) -> Reply:
        state = self.server.state
        if who.bad_token:
            return _json_reply(401, {"message": "Bad credentials", "documentation_url": DOCS, "status": "401"})
        if method not in ("GET", "HEAD"):
            return self._api_write(method, rest, who)
        match rest:
            case ["user", "repos"]:
                self._require_login(who)
                return self._user_repos(query, who)
            case ["repos", owner, name, "topics"]:
                return _json_reply(200, {"names": list(self._readable(owner, name, who).meta.get("topics") or [])})
            case ["repos", owner, name, "git", "ref", "heads", *branch] if branch:
                return self._ref_reply(self._readable(owner, name, who), "/".join(branch))
            case ["repos", owner, name, "git", "commits", sha]:
                return self._commit_reply(self._readable(owner, name, who), sha)
            case ["repos", owner, name, "releases", release_id] if release_id.isdigit():
                repo = self._readable(owner, name, who)
                release = self._release_by_id(repo, release_id, who)
                return _json_reply(200, self._release_json(release))
            case ["user"]:
                if who.login is None:
                    return _json_reply(401, {"message": "Requires authentication", "documentation_url": DOCS,
                                             "status": "401"})
                found = state.account(who.login)
                entry = found[1] if found else {}
                return _json_reply(200, {**state.account_json(who.login), "name": entry.get("name") or None})
            case ["users", login]:
                if state.account(login) is None:
                    return _not_found("/users/users#get-a-user")
                return _json_reply(200, state.account_json(login))
            case ["users", login, "ssh_signing_keys"]:
                found = state.account(login)
                if found is None:
                    return _not_found()
                keys = found[1].get("signing_keys") or []
                return _json_reply(200, [
                    {"id": stable_id(f"signing:{login.lower()}:{i}"), "key": key, "title": f"key {i + 1}",
                     "created_at": "2026-10-01T00:00:00Z"}
                    for i, key in enumerate(keys)
                ])
            case ["orgs", org, "public_members" | "members" as which, login]:
                members = state.org_members(org, public_only=which == "public_members")
                return Reply(204) if login.lower() in members else _not_found()
            case ["repos", owner, name]:
                repo = self._visible_repo(owner, name, who)
                return self._repo_json(repo, who) if repo else _not_found("/repos/repos#get-a-repository")
            case ["repos", owner, name, "contents", *path] if path:
                repo = self._visible_repo(owner, name, who)
                if repo is None:
                    return _not_found("/repos/contents#get-repository-content")
                return self._contents(repo, "/".join(path), query.get("ref") or repo.default_branch)
            case ["repos", owner, name, "releases"]:
                repo = self._visible_repo(owner, name, who)
                if repo is None:
                    return _not_found()
                try:
                    per_page = max(1, min(100, int(query.get("per_page") or 30)))
                except ValueError:
                    per_page = 30
                listed = [r for r in state.releases(repo) if self._may_see_release(r, who)][:per_page]
                return _json_reply(200, [self._release_json(r) for r in listed])
            case ["repos", owner, name, "releases", "tags", tag]:
                repo = self._visible_repo(owner, name, who)
                release = next((r for r in state.releases(repo) if r.tag == tag), None) if repo else None
                if release is None or release.draft:
                    return _not_found("/releases/releases#get-a-release-by-tag-name")
                return _json_reply(200, self._release_json(release))
            case ["repos", owner, name, "releases", "assets", asset_id]:
                repo = self._visible_repo(owner, name, who)
                found = self._asset(repo, asset_id, who) if repo else None
                if found is None:
                    return _not_found("/releases/assets#get-a-release-asset")
                release, asset_name, asset_path = found
                if "application/octet-stream" in (self.headers.get("Accept") or ""):
                    return Reply(302, b"", {"Location": self._cdn_url(release, asset_name)})
                return _json_reply(200, self._asset_json(release, asset_name, asset_path))
        return _not_found()

    def _visible_repo(self, owner: str, name: str, who: Who) -> Repo | None:
        repo = self.server.state.repo(owner, name)
        if repo is None or not self.server.state.can_see(repo, who):
            return None
        return repo

    def _may_see_release(self, release: Release, who: Who) -> bool:
        if not release.draft:
            return True
        perms = self.server.state.permissions(release.repo, who) or {}
        return bool(perms.get("push"))

    def _repo_data(self, repo: Repo, who: Who) -> dict[str, Any]:
        state = self.server.state
        data: dict[str, Any] = {
            "id": int(repo.meta.get("id") or stable_id(f"repo:{repo.owner}/{repo.name}".lower())),
            "name": repo.name,
            "full_name": f"{repo.owner}/{repo.name}",
            "private": repo.private,
            "visibility": "private" if repo.private else "public",
            "owner": state.account_json(repo.owner),
            "html_url": f"{self.server.base('web')}/{repo.owner}/{repo.name}",
            "description": repo.meta.get("description") or None,
            "fork": bool(repo.parent),
            "default_branch": repo.default_branch,
            "archived": bool(repo.meta.get("archived", False)),
            "topics": list(repo.meta.get("topics") or []),
            "created_at": repo.meta.get("created_at") or "2026-10-20T09:00:00Z",
            "pushed_at": repo.meta.get("pushed_at") or repo.meta.get("created_at") or "2026-10-20T09:00:00Z",
        }
        if repo.parent:
            data["parent"] = {"full_name": repo.parent}
        perms = state.permissions(repo, who)
        if perms is not None:
            data["permissions"] = perms
        return data

    def _repo_json(self, repo: Repo, who: Who, *, status: int = 200) -> Reply:
        return _json_reply(status, self._repo_data(repo, who))

    def _content_info(self, repo: Repo, path: str, ref: str, data: bytes) -> dict[str, Any]:
        inline = len(data) <= CONTENTS_INLINE_MAX
        return {
            "type": "file", "name": path.rsplit("/", 1)[-1], "path": path, "sha": blob_sha(data), "size": len(data),
            "encoding": "base64" if inline else "none",
            "content": base64.encodebytes(data).decode("ascii") if inline else "",
            "url": f"{self.server.base('api')}/repos/{repo.owner}/{repo.name}/contents/{path}?ref={ref}",
            "download_url": (None if repo.private else
                             f"{self.server.base('raw')}/{repo.owner}/{repo.name}/{ref}/{path}"),
        }

    def _contents(self, repo: Repo, path: str, ref: str) -> Reply:
        data = self.server.state.file(repo, ref, path)
        if data is None:
            return _not_found("/repos/contents#get-repository-content")
        data = self.server.served_file(data)
        accept = self.headers.get("Accept") or ""
        if any(kind in accept for kind in _RAW_ACCEPTS):
            body, content_type = data, "application/octet-stream"
        else:
            info = self._content_info(repo, path, ref, data)
            body = (json.dumps(info, indent=2) + "\n").encode("utf-8")
            content_type = "application/json; charset=utf-8"
        etag = _etag(body)
        if _etag_matches(self.headers.get("If-None-Match"), etag):
            return Reply(304, b"", {"ETag": etag})
        return Reply(200, body, {"Content-Type": content_type, "ETag": etag})

    def _release_json(self, release: Release) -> dict[str, Any]:
        state = self.server.state
        repo = release.repo
        author = str(release.meta.get("author") or repo.owner)
        return {
            "id": release.id,
            "tag_name": release.tag,
            "name": release.meta.get("name") if release.meta.get("name") is not None else release.tag,
            "body": release.meta.get("body") or "",
            "draft": release.draft,
            "prerelease": bool(release.meta.get("prerelease", False)),
            "created_at": release.meta.get("created_at"),
            "published_at": release.meta.get("published_at"),
            "author": state.account_json(author),
            "html_url": f"{self.server.base('web')}/{repo.owner}/{repo.name}/releases/tag/{release.label}",
            "url": f"{self.server.base('api')}/repos/{repo.owner}/{repo.name}/releases/{release.id}",
            "assets": [self._asset_json(release, name, path) for name, path in release.assets],
        }

    def _asset_json(self, release: Release, name: str, path: Path) -> dict[str, Any]:
        repo = release.repo
        asset_id = release.asset_id(name)
        quoted = urllib.parse.quote(name)
        return {
            "id": asset_id,
            "url": f"{self.server.base('api')}/repos/{repo.owner}/{repo.name}/releases/assets/{asset_id}",
            "name": name,
            "label": "",
            "state": "uploaded",
            "content_type": release.content_type(name),
            "size": path.stat().st_size,
            "digest": "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest(),     # as GitHub lists it since 2025
            "browser_download_url": (
                f"{self.server.base('web')}/{repo.owner}/{repo.name}/releases/download/{release.label}/{quoted}"
            ),
            "uploader": self.server.state.account_json(str(release.meta.get("author") or repo.owner)),
        }

    def _asset(self, repo: Repo, asset_id: str, who: Who) -> tuple[Release, str, Path] | None:
        for release in self.server.state.releases(repo):
            if not self._may_see_release(release, who):
                continue
            for name, path in release.assets:
                if str(release.asset_id(name)) == asset_id:
                    return release, name, path
        return None

    def _cdn_url(self, release: Release, name: str) -> str:
        repo = release.repo
        quoted = "/".join(urllib.parse.quote(part) for part in (repo.owner, repo.name, release.label, name))
        return f"{self.server.base('cdn')}/{quoted}?X-Amz-Signature={CDN_SIGNATURE}"

    # A write needs a login whose token has the `repo` scope (`public_repo` will do for a public
    # repo), and the owner, a member of the owning organization or a collaborator with push
    # (admin to change visibility). Anyone else gets 404 on a private repo and 403 on a public one.

    def _require_login(self, who: Who) -> None:
        if who.login is None:
            raise _Refused(_error(401, "Requires authentication"))

    def _json_body(self) -> dict[str, Any]:
        try:
            data = json.loads(self._body().decode("utf-8") or "{}")
        except (ValueError, UnicodeDecodeError):
            data = None
        if not isinstance(data, dict):
            raise _Refused(_error(400, "Problems parsing JSON"))
        return data

    def _readable(self, owner: str, name: str, who: Who) -> Repo:
        repo = self._visible_repo(owner, name, who)
        if repo is None:
            raise _Refused(_not_found())
        return repo

    def _writable(self, owner: str, name: str, who: Who, *, need: str = "push") -> Repo:
        self._require_login(who)
        state = self.server.state
        repo = state.repo(owner, name)
        if repo is None or not state.can_see(repo, who):
            raise _Refused(_not_found())
        role = state.role(repo, who)
        scoped = "repo" in who.scopes or (not repo.private and "public_repo" in who.scopes)
        allowed = ("admin",) if need == "admin" else ("admin", "maintain", "write")
        if not scoped or role not in allowed:
            raise _Refused(_not_found() if repo.private else _error(403, f"Must have {need} access to repository."))
        if repo.meta.get("archived"):
            raise _Refused(_error(403, "Repository was archived so is read-only."))
        return repo

    def _api_write(self, method: str, rest: list[str], who: Who) -> Reply:
        self._require_login(who)
        state = self.server.state
        match (method, rest):
            case ("POST", ["user", "repos"]):
                found = state.account(who.login or "")
                return self._create_repo(str(found[1]["login"]) if found else str(who.login), who)
            case ("POST", ["orgs", org, "repos"]):
                found = state.account(org)
                member = (who.login or "").lower() in state.org_members(org)
                if found is None or found[0] != "Organization" or not member:
                    return _not_found("/repos/repos#create-an-organization-repository")
                return self._create_repo(str(found[1]["login"]), who)
            case ("PATCH", ["repos", owner, name]):
                repo = self._writable(owner, name, who, need="admin")
                body = self._json_body()
                if "private" in body:
                    repo.meta["private"] = bool(body["private"])
                if "description" in body:
                    repo.meta["description"] = str(body["description"] or "")
                state.save_repo(repo)
                return self._repo_json(repo, who)
            case ("PUT", ["repos", owner, name, "topics"]):
                return self._put_topics(self._writable(owner, name, who))
            case ("POST", ["repos", owner, name, "git", "refs"]):
                return self._create_ref(self._writable(owner, name, who))
            case ("PATCH", ["repos", owner, name, "git", "refs", "heads", *branch]) if branch:
                return self._update_ref(self._writable(owner, name, who), "/".join(branch))
            case ("POST", ["repos", owner, name, "git", "blobs"]):
                return self._create_blob(self._writable(owner, name, who))
            case ("POST", ["repos", owner, name, "git", "trees"]):
                return self._create_tree(self._writable(owner, name, who))
            case ("POST", ["repos", owner, name, "git", "commits"]):
                return self._create_commit(self._writable(owner, name, who))
            case ("PUT", ["repos", owner, name, "contents", *path]) if path:
                return self._put_contents(self._writable(owner, name, who), "/".join(path))
            case ("POST", ["repos", owner, name, "releases"]):
                return self._create_release(self._writable(owner, name, who), who)
            case ("PATCH", ["repos", owner, name, "releases", release_id]) if release_id.isdigit():
                repo = self._writable(owner, name, who)
                return self._edit_release(self._release_by_id(repo, release_id, who))
            case ("DELETE", ["repos", owner, name, "releases", "assets", asset_id]) if asset_id.isdigit():
                repo = self._writable(owner, name, who)
                found = self._asset(repo, asset_id, who)
                if found is None:
                    return _not_found("/releases/assets#delete-a-release-asset")
                self._remove_asset(*found)
                return Reply(204)
            case ("DELETE", ["repos", owner, name, "releases", release_id]) if release_id.isdigit():
                repo = self._writable(owner, name, who)
                shutil.rmtree(self._release_by_id(repo, release_id, who).path)
                return Reply(204)
            case ("POST", ["user", "ssh_signing_keys"]):
                return self._add_signing_key(who)
        return _not_found()

    def _create_repo(self, owner: str, who: Who) -> Reply:
        state = self.server.state
        body = self._json_body()
        name = str(body.get("name") or "")
        private = bool(body.get("private", False))
        if who.read_only or ("repo" not in who.scopes and (private or "public_repo" not in who.scopes)):
            return _not_found()
        if not REPO_NAME_RE.fullmatch(name) or name in (".", ".."):
            return _validation_failed("Repository", "custom", field="name", message="name is invalid")
        if state.repo(owner, name) is not None:
            return _json_reply(422, {"message": "Repository creation failed.", "documentation_url": DOCS,
                                     "errors": [{"resource": "Repository", "code": "custom", "field": "name",
                                                 "message": "name already exists on this account"}],
                                     "status": "422"})
        repo = state.create_repo(owner, name, private=private, description=str(body.get("description") or ""),
                                 auto_init=bool(body.get("auto_init", False)))
        return self._repo_json(repo, who, status=201)

    def _put_topics(self, repo: Repo) -> Reply:
        names = self._json_body().get("names")
        if (not isinstance(names, list) or len(names) > MAX_TOPICS
                or not all(isinstance(n, str) and TOPIC_RE.fullmatch(n) for n in names)):
            return _validation_failed("Repository", "invalid", field="names", message=(
                "Topics must start with a lowercase letter or number, consist of 50 characters or less, "
                "and can include hyphens."))
        repo.meta["topics"] = list(dict.fromkeys(names))
        self.server.state.save_repo(repo)
        return _json_reply(200, {"names": repo.meta["topics"]})

    def _ref_data(self, repo: Repo, branch: str, sha: str) -> dict[str, Any]:
        api = f"{self.server.base('api')}/repos/{repo.owner}/{repo.name}"
        return {"ref": f"refs/heads/{branch}", "url": f"{api}/git/refs/heads/{branch}",
                "object": {"sha": sha, "type": "commit", "url": f"{api}/git/commits/{sha}"}}

    def _ref_reply(self, repo: Repo, branch: str, *, status: int = 200) -> Reply:
        state = self.server.state
        tree = state.tree(repo, branch)
        if tree is None:
            if not state.branches(repo):
                return _error(409, "Git Repository is empty.")
            return _not_found("/git/refs#get-a-reference")
        return _json_reply(status, self._ref_data(repo, branch, state.save_object(repo, tree)))

    def _create_ref(self, repo: Repo) -> Reply:
        state = self.server.state
        body = self._json_body()
        ref, sha = str(body.get("ref") or ""), str(body.get("sha") or "")
        branch = ref.removeprefix("refs/heads/")
        try:
            if branch == ref:
                raise LookupError(ref)
            exists = state.tree(repo, branch) is not None
        except LookupError:
            return _error(422, "Reference name is invalid")
        if exists:
            return _error(422, "Reference already exists")
        tree = state.load_object(repo, sha)
        if tree is None:
            return _error(422, "Object does not exist")
        state.set_branch(repo, branch, tree, base=self._start_of(repo, sha))
        return self._ref_reply(repo, branch, status=201)

    def _start_of(self, repo: Repo, sha: str) -> str:
        """The sha a branch moved to ``sha`` starts from: a Git Data commit's first parent, else ``sha`` itself."""
        parents = self.server.state.commit_parents(repo, sha)
        return parents[0] if parents else sha

    def _commit_reply(self, repo: Repo, sha: str) -> Reply:
        state = self.server.state
        tree = state.load_object(repo, sha)
        if tree is None:
            return _not_found("/git/commits#get-a-commit-object")
        api = f"{self.server.base('api')}/repos/{repo.owner}/{repo.name}"
        parents = state.commit_parents(repo, sha) or []
        return _json_reply(200, {"sha": sha, "url": f"{api}/git/commits/{sha}",
                                 "tree": {"sha": tree_sha(tree), "url": f"{api}/git/trees/{tree_sha(tree)}"},
                                 "parents": [{"sha": p, "url": f"{api}/git/commits/{p}"} for p in parents]})

    def _create_blob(self, repo: Repo) -> Reply:
        body = self._json_body()
        try:
            if body.get("encoding") == "base64":
                data = base64.b64decode(str(body.get("content") or ""), validate=True)
            else:
                data = str(body.get("content") or "").encode("utf-8")
        except ValueError:
            return _validation_failed("Blob", "invalid", field="content")
        sha = self.server.state.save_blob(repo, data)
        api = f"{self.server.base('api')}/repos/{repo.owner}/{repo.name}"
        return _json_reply(201, {"sha": sha, "url": f"{api}/git/blobs/{sha}"})

    def _create_tree(self, repo: Repo) -> Reply:
        """``base_tree`` (a sha here or upstream) with each entry put in, or taken out (``sha: null``)."""
        state = self.server.state
        body = self._json_body()
        files: dict[str, bytes] = {}
        if body.get("base_tree"):
            loaded = state.load_object(repo, str(body["base_tree"]))
            if loaded is None:
                return _validation_failed("Tree", "invalid", field="base_tree", message="base_tree is not a valid tree")
            files = dict(loaded)
        for entry in body.get("tree") or []:
            if not isinstance(entry, dict) or entry.get("type", "blob") != "blob":
                return _validation_failed("Tree", "invalid", field="tree")
            path = str(entry.get("path") or "")
            try:
                for segment in path.split("/"):
                    _safe(segment)
            except LookupError:
                return _validation_failed("Tree", "invalid", field="path")
            if "content" in entry:
                files[path] = str(entry["content"]).encode("utf-8")
            elif entry.get("sha") is None:
                files.pop(path, None)
            else:
                data = state.load_blob(repo, str(entry["sha"]))
                if data is None:
                    return _validation_failed("Tree", "invalid", field="sha", message="blob not found")
                files[path] = data
        sha = state.save_object(repo, files)
        api = f"{self.server.base('api')}/repos/{repo.owner}/{repo.name}"
        return _json_reply(201, {"sha": sha, "url": f"{api}/git/trees/{sha}",
                                 "tree": [{"path": p, "mode": "100644", "type": "blob", "sha": blob_sha(d)}
                                          for p, d in sorted(files.items())]})

    def _create_commit(self, repo: Repo) -> Reply:
        """A commit of ``tree`` on ``parents``. Its sha is its files' (``tree_sha``), as every sha here is."""
        state = self.server.state
        body = self._json_body()
        tree = state.load_object(repo, str(body.get("tree") or ""))
        if tree is None:
            return _validation_failed("Commit", "invalid", field="tree", message="tree is not a valid tree")
        parents = [str(p) for p in body.get("parents") or []]
        if any(state.load_object(repo, p) is None for p in parents):
            return _validation_failed("Commit", "invalid", field="parents", message="parent is not a valid commit")
        if not body.get("message"):
            return _validation_failed("Commit", "missing_field", field="message")
        sha = state.save_object(repo, tree)
        state.save_commit(repo, sha, parents)
        api = f"{self.server.base('api')}/repos/{repo.owner}/{repo.name}"
        return _json_reply(201, {"sha": sha, "url": f"{api}/git/commits/{sha}", "message": str(body["message"]),
                                 "tree": {"sha": sha, "url": f"{api}/git/trees/{sha}"},
                                 "parents": [{"sha": p, "url": f"{api}/git/commits/{p}"} for p in parents]})

    def _update_ref(self, repo: Repo, branch: str) -> Reply:
        state = self.server.state
        body = self._json_body()
        sha = str(body.get("sha") or "")
        current = state.tree(repo, branch)
        if current is None:
            return _error(422, "Reference does not exist")
        tree = state.load_object(repo, sha)
        if tree is None:
            return _error(422, "Object does not exist")
        if not body.get("force") and state.branch_base(repo, branch) not in (None, tree_sha(current)):
            return _error(422, "Update is not a fast forward")
        state.set_branch(repo, branch, tree, base=self._start_of(repo, sha))
        return self._ref_reply(repo, branch)

    def _put_contents(self, repo: Repo, path: str) -> Reply:
        """Create or update one file on a branch; updating needs the file's current ``sha`` (409 when stale)."""
        state = self.server.state
        body = self._json_body()
        try:
            for segment in path.split("/"):
                _safe(segment)
            content = base64.b64decode(str(body.get("content") or ""), validate=True)
        except (LookupError, ValueError):
            return _validation_failed("Content", "invalid", message="path or content is invalid")
        if not body.get("message"):
            return _validation_failed("Content", "missing_field", field="message")
        branch = str(body.get("branch") or repo.default_branch)
        tree = state.tree(repo, branch)
        if tree is None:
            if state.branches(repo) or branch != repo.default_branch:
                return _error(404, f"Branch {branch} not found")
            tree = {}
        existing = tree.get(path)
        if existing is not None:
            given = str(body.get("sha") or "")
            if not given:
                return _error(422, 'Invalid request.\n\n"sha" wasn\'t supplied.')
            if given != blob_sha(self.server.served_file(existing)):
                return _error(409, f"{path} does not match {given}")
        tree[path] = content
        sha = state.set_branch(repo, branch, tree)
        return _json_reply(201 if existing is None else 200, {
            "content": self._content_info(repo, path, branch, self.server.served_file(content)),
            "commit": {"sha": sha, "message": str(body["message"])},
        })

    def _release_by_id(self, repo: Repo, release_id: str, who: Who) -> Release:
        for release in self.server.state.releases(repo):
            if str(release.id) == release_id and self._may_see_release(release, who):
                return release
        raise _Refused(_not_found("/releases/releases#get-a-release"))

    def _published(self, repo: Repo, tag: str) -> Release | None:
        return next((r for r in self.server.state.releases(repo) if r.tag == tag and not r.draft), None)

    def _create_release(self, repo: Repo, who: Who) -> Reply:
        """A release, kept in ``releases/<id>/`` (a draft owns no tag, and two drafts may name the same one)."""
        state = self.server.state
        body = self._json_body()
        tag = str(body.get("tag_name") or "")
        draft = bool(body.get("draft", False))
        try:
            _safe(tag)
        except LookupError:
            return _validation_failed("Release", "missing_field", field="tag_name")
        if not draft and self._published(repo, tag) is not None:
            return _validation_failed("Release", "already_exists", field="tag_name")
        if not draft and not state.branches(repo):
            return _error(422, "Repository is empty.")
        release_id = state.new_id(repo, "release")
        now = iso_now()
        meta = {"id": release_id, "tag_name": tag, "name": str(body.get("name") or tag),
                "body": str(body.get("body") or ""), "draft": draft, "prerelease": bool(body.get("prerelease", False)),
                "author": who.login, "created_at": now, "published_at": None if draft else now}
        path = repo.path / "releases" / str(release_id)
        _write_json(path / "release.json", meta)
        (path / "assets").mkdir(parents=True, exist_ok=True)
        return _json_reply(201, self._release_json(state._release(repo, path)))

    def _edit_release(self, release: Release) -> Reply:
        """Change a release; ``draft: false`` publishes it, which creates its tag."""
        state = self.server.state
        body = self._json_body()
        meta = dict(release.meta)
        for key in ("name", "body"):
            if key in body:
                meta[key] = str(body[key] or "")
        if "prerelease" in body:
            meta["prerelease"] = bool(body["prerelease"])
        tag = str(body.get("tag_name") or release.tag)
        try:
            _safe(tag)
        except LookupError:
            return _validation_failed("Release", "invalid", field="tag_name")
        draft = bool(body["draft"]) if "draft" in body else release.draft
        meta["tag_name"] = tag
        if not draft:
            other = self._published(release.repo, tag)
            if other is not None and other.id != release.id:
                return _validation_failed("Release", "already_exists", field="tag_name")
            if release.draft:
                meta["published_at"] = iso_now()
            meta["draft"] = False
        _write_json(release.path / "release.json", meta)
        return _json_reply(200, self._release_json(state._release(release.repo, release.path)))

    @staticmethod
    def _remove_asset(release: Release, name: str, path: Path) -> None:
        path.unlink()
        for key in ("asset_ids", "content_types"):
            (release.meta.get(key) or {}).pop(name, None)
        _write_json(release.path / "release.json", release.meta)

    def _uploads(self, method: str, rest: list[str], query: dict[str, str], who: Who) -> Reply:
        if who.bad_token:
            return _error(401, "Bad credentials")
        match (method, rest):
            case ("POST", ["repos", owner, name, "releases", release_id, "assets"]) if release_id.isdigit():
                return self._upload_asset(owner, name, release_id, query, who)
        return _not_found()

    def _upload_asset(self, owner: str, name: str, release_id: str, query: dict[str, str], who: Who) -> Reply:
        """``POST /repos/{o}/{r}/releases/{id}/assets?name=``: the raw body, with ``Content-Length``."""
        if self.headers.get("Content-Length") is None:
            self.close_connection = True
            return _error(411, "Length Required")
        repo = self._writable(owner, name, who)
        release = self._release_by_id(repo, release_id, who)
        asset_name = query.get("name") or ""
        try:
            _safe(asset_name)
        except LookupError:
            return _validation_failed("ReleaseAsset", "missing_field", field="name")
        if asset_name in dict(release.assets):
            return _validation_failed("ReleaseAsset", "already_exists", field="name")
        target = release.path / "assets" / asset_name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(self._body())
        meta = dict(release.meta)
        meta.setdefault("asset_ids", {})[asset_name] = stable_id(f"asset:{repo.full_name}/{release.id}/{asset_name}")
        meta.setdefault("content_types", {})[asset_name] = (self.headers.get("Content-Type")
                                                           or "application/octet-stream")
        _write_json(release.path / "release.json", meta)
        updated = self.server.state._release(repo, release.path)
        return _json_reply(201, self._asset_json(updated, asset_name, target))

    def _add_signing_key(self, who: Who) -> Reply:
        """Register an SSH signing key; a token without ``admin:ssh_signing_key`` gets GitHub's 404."""
        if SIGNING_KEY_SCOPE not in who.scopes or who.read_only:
            return _not_found("/users/ssh-signing-keys#create-a-ssh-signing-key-for-the-authenticated-user")
        body = self._json_body()
        parts = str(body.get("key") or "").split()
        if len(parts) < 2 or parts[0] not in KEY_TYPES or not _KEY_BLOB_RE.fullmatch(parts[1]):
            return _validation_failed("SshSigningKey", "custom", field="key", message=(
                "key is invalid. You must supply a key in OpenSSH public key format"))
        line = f"{parts[0]} {parts[1]}"
        state = self.server.state
        found = state.account(str(who.login))
        if any(len(k.split()) > 1 and k.split()[1] == parts[1] for k in (found[1] if found else {}).get(
                "signing_keys") or []):
            return _validation_failed("SshSigningKey", "custom", field="key", message="key is already in use")

        def add(entry: dict[str, Any]) -> None:
            entry.setdefault("signing_keys", []).append(line)
            # Unlike github.com, a registered signing key is listed on <login>.keys too; every reader merges both.
            if not any(len(k.split()) > 1 and k.split()[1] == parts[1] for k in entry.setdefault("keys", [])):
                entry["keys"].append(line)

        entry = state.update_user(str(who.login), add)
        index = len(entry["signing_keys"]) - 1
        return _json_reply(201, {"id": stable_id(f"signing:{str(who.login).lower()}:{index}"), "key": line,
                                 "title": str(body.get("title") or ""), "created_at": iso_now()})

    def _user_repos(self, query: Mapping[str, str], who: Who) -> Reply:
        """``GET /user/repos?affiliation=&visibility=&per_page=&page=``, sorted by name, with a ``Link`` header."""
        state = self.server.state
        login = str(who.login).lower()
        wanted = {a.strip() for a in (query.get("affiliation") or "owner,collaborator,organization_member").split(",")}
        visibility = query.get("visibility") or "all"
        try:
            per_page = max(1, min(100, int(query.get("per_page") or 30)))
            page = max(1, int(query.get("page") or 1))
        except ValueError:
            return _error(400, "per_page and page must be numbers")
        found = []
        for repo in state.all_repos():
            if not state.can_see(repo, who):
                continue
            if visibility != "all" and (visibility == "private") != repo.private:
                continue
            ways = set()
            if repo.owner.lower() == login:
                ways.add("owner")
            if login in state.org_members(repo.owner):
                ways.add("organization_member")
            if login in repo.collaborators():
                ways.add("collaborator")
            if ways & wanted:
                found.append(repo)
        found.sort(key=lambda r: r.full_name.lower())
        last = max(1, -(-len(found) // per_page))
        links = []
        for rel, number in (("next", page + 1), ("last", last), ("first", 1), ("prev", page - 1)):
            if (rel in ("next", "last") and page < last) or (rel in ("first", "prev") and page > 1):
                params = urllib.parse.urlencode({**query, "page": str(number)}, safe=",")
                links.append(f'<{self.server.base("api")}/user/repos?{params}>; rel="{rel}"')
        chunk = found[(page - 1) * per_page: page * per_page]
        return _json_reply(200, [self._repo_data(r, who) for r in chunk], {"Link": ", ".join(links)} if links else {})

    def _web(self, method: str, rest: list[str]) -> Reply:
        state = self.server.state
        match (method, rest):
            case ("GET" | "HEAD", [keys_file]) if keys_file.endswith(".keys"):
                found = state.account(keys_file[: -len(".keys")])
                if found is None:
                    return Reply(404, b"Not Found\n", {"Content-Type": "text/plain"})
                keys = found[1].get("keys") or []
                text = "".join(f"{key}\n" for key in keys)
                return Reply(200, text.encode("utf-8"), {"Content-Type": "text/plain; charset=utf-8"})
            case ("GET" | "HEAD", [owner, name, "releases", "download", tag, asset_name]):
                repo = state.repo(owner, name)
                if repo is None or repo.private:
                    # github.com never serves a private release to a download link, token or not.
                    return Reply(404, b"Not Found\n", {"Content-Type": "text/plain"})
                release = next((r for r in state.releases(repo) if r.tag == tag and not r.draft), None)
                if release is None or asset_name not in dict(release.assets):
                    return Reply(404, b"Not Found\n", {"Content-Type": "text/plain"})
                return Reply(302, b"", {"Location": self._cdn_url(release, asset_name)})
            case ("GET" | "HEAD", ["login", "device"]):
                page = b"<!doctype html><title>fakegh</title><p>Enter the code E2E0-0001.</p>\n"
                return Reply(200, page, {"Content-Type": "text/html; charset=utf-8"})
            case ("POST", ["login", "device", "code"]):
                return self._device_code()
            case ("POST", ["login", "oauth", "access_token"]):
                return self._device_poll()
        return Reply(404, b"Not Found\n", {"Content-Type": "text/plain"})

    def _oauth_reply(self, data: dict[str, Any]) -> Reply:
        if "json" in (self.headers.get("Accept") or ""):
            return _json_reply(200, data)
        body = urllib.parse.urlencode({k: v for k, v in data.items() if v is not None}).encode("ascii")
        return Reply(200, body, {"Content-Type": "application/x-www-form-urlencoded"})

    def _device_code(self) -> Reply:
        form = self._form()
        if not form.get("client_id"):
            return self._oauth_reply({"error": "unauthorized_client",
                                      "error_description": "The client_id is missing."})
        srv = self.server
        code = f"e2e-device-{len(srv.device_codes) + 1:04d}"
        srv.device_codes.add(code)
        return self._oauth_reply({
            "device_code": code, "user_code": DEVICE_USER_CODE,
            "verification_uri": f"{srv.base('web')}/login/device", "expires_in": 900, "interval": 1,
        })

    def _device_poll(self) -> Reply:
        form = self._form()
        srv = self.server
        code = form.get("device_code", "")
        if code not in srv.device_codes:
            return self._oauth_reply({"error": "incorrect_device_code",
                                      "error_description": "The device_code provided is not valid."})
        device = srv.state.device()
        mode = str(device.get("mode") or "ok")
        if mode == "deny":
            return self._oauth_reply({"error": "access_denied",
                                      "error_description": "The authorization request was denied."})
        if mode == "expire":
            return self._oauth_reply({"error": "expired_token", "error_description": "The device code has expired."})
        polls = srv.device_polls.get(code, 0) + 1
        srv.device_polls[code] = polls
        if mode == "pending" or polls <= int(device.get("polls_before_ok") or 0):
            return self._oauth_reply({"error": "authorization_pending",
                                      "error_description": "The authorization request is still pending."})
        token = device.get("token")
        tokens = srv.state.tokens()
        if not token:
            login = str(device.get("login") or "").lower()
            token = next((t for t, entry in tokens.items() if str(entry.get("login", "")).lower() == login), None)
        if not token or token not in tokens:
            return self._oauth_reply({"error": "access_denied",
                                      "error_description": "fakegh: device.json names no known token."})
        scopes = ",".join(tokens[token].get("scopes") or [])
        return self._oauth_reply({"access_token": token, "token_type": "bearer", "scope": scopes})

    def _raw(self, method: str, rest: list[str]) -> Reply:
        if method not in ("GET", "HEAD") or len(rest) < 4:
            return Reply(404, b"404: Not Found", {"Content-Type": "text/plain"})
        owner, name, ref, *path = rest
        repo = self.server.state.repo(owner, name)
        data = self.server.state.file(repo, ref, "/".join(path)) if repo and not repo.private else None
        if data is None:
            return Reply(404, b"404: Not Found", {"Content-Type": "text/plain"})
        data = self.server.served_file(data)
        etag = _etag(data)
        if _etag_matches(self.headers.get("If-None-Match"), etag):
            return Reply(304, b"", {"ETag": etag})
        return Reply(200, data, {"Content-Type": "text/plain; charset=utf-8", "ETag": etag,
                                 "Cache-Control": "max-age=300"})

    def _cdn(self, method: str, rest: list[str], query: dict[str, str]) -> Reply:
        if self.headers.get("Authorization"):
            # The storage behind the redirect takes the signature in the URL and refuses a second credential.
            body = (b"<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<Error><Code>InvalidArgument</Code>"
                    b"<Message>Only one auth mechanism allowed</Message></Error>\n")
            return Reply(400, body, {"Content-Type": "application/xml"})
        if query.get("X-Amz-Signature") != CDN_SIGNATURE:
            return Reply(403, b"<Error><Code>AccessDenied</Code></Error>\n", {"Content-Type": "application/xml"})
        if method not in ("GET", "HEAD") or len(rest) != 4:
            return Reply(404, b"<Error><Code>NoSuchKey</Code></Error>\n", {"Content-Type": "application/xml"})
        owner, name, tag, asset_name = rest
        repo = self.server.state.repo(owner, name)
        release = next((r for r in self.server.state.releases(repo) if r.label == tag), None) if repo else None
        path = dict(release.assets).get(asset_name) if release else None
        if path is None:
            return Reply(404, b"<Error><Code>NoSuchKey</Code></Error>\n", {"Content-Type": "application/xml"})
        data = path.read_bytes()
        etag = _etag(data)
        headers = {"Content-Type": "application/octet-stream", "ETag": etag, "Accept-Ranges": "bytes"}
        match = _RANGE_RE.match(self.headers.get("Range") or "")
        if_range = self.headers.get("If-Range")
        if match and (match.group(1) or match.group(2)) and (if_range is None or if_range == etag):
            first, last = match.group(1), match.group(2)
            if first == "":
                start, end = max(0, len(data) - int(last)), len(data) - 1
            else:
                start = int(first)
                end = min(int(last), len(data) - 1) if last else len(data) - 1
            if start >= len(data) or end < start:
                return Reply(416, b"", {**headers, "Content-Range": f"bytes */{len(data)}"})
            return Reply(206, headers={**headers, "Content-Range": f"bytes {start}-{end}/{len(data)}"},
                         stream=data[start:end + 1])
        return Reply(200, headers=headers, stream=data)

    # --- the fake store: /store/v1/... as the hosted store answers it, for the listings the engine sends

    @staticmethod
    def _store_error(status: int, code: str, detail: str = "") -> Reply:
        return _json_reply(status, {"error": {"code": code, "message": "", "detail": detail}})

    def _store_login(self) -> str | None:
        value = str(self.headers.get("Authorization") or "")
        return self.server.store_sessions.get(value.removeprefix("Bearer ").strip()) if value.startswith(
            "Bearer ") else None

    def _store(self, method: str, rest: list[str]) -> Reply:
        """``GET /v1/catalog``, the GitHub sign-in, ``POST`` and ``DELETE /v1/listings``. No organizations: an
        organization call answers ``404 not_found``, as the store does for one it doesn't know."""
        srv = self.server
        state = srv.state
        match (method, rest):
            case ("GET", ["v1", "catalog"]):
                data = srv.served_file((json.dumps(state.store_catalog(), indent=2, ensure_ascii=False, sort_keys=True)
                                        + "\n").encode("utf-8"))
                etag = _etag(data)
                headers = {"ETag": etag, "Cache-Control": "no-cache"}
                if _etag_matches(self.headers.get("If-None-Match"), etag):
                    return Reply(304, headers=headers)
                return Reply(200, data, {"Content-Type": "application/json; charset=utf-8", **headers})
            case ("POST", ["v1", "auth", "github"]):
                try:
                    body = self._json_body()
                except _Refused:
                    return self._store_error(400, "bad_request", "$: a JSON object")
                who = state.who(f"Bearer {body.get('github_token') or ''}")
                if who.login is None:
                    return self._store_error(401, "github_rejected", "github: the token was refused")
                session = STORE_SESSION_PREFIX + hashlib.sha256(
                    f"{who.login}:{len(srv.store_sessions)}:{now_ms()}".encode()).hexdigest()[:40]
                srv.store_sessions[session] = str(who.login)
                return _json_reply(200, {"session": session, "expires_at": now_ms() + 3_600_000,
                                         "user": {"login": who.login}, "provider": "github", "new_account": False})
            case ("POST", ["v1", "auth", "logout"]):
                session = str(self.headers.get("Authorization") or "").removeprefix("Bearer ").strip()
                if srv.store_sessions.pop(session, None) is None:
                    return self._store_error(401, "unauthorized")
                return Reply(204)
        login = self._store_login()
        if login is None:
            return self._store_error(401, "unauthorized")
        match (method, rest):
            case ("POST", ["v1", "listings"]):
                return self._store_list(login)
            case ("DELETE", ["v1", "listings", handle, name, *version]) if len(version) <= 1:
                return self._store_remove(login, handle, name, version[0] if version else None)
            case (_, ["v1", "orgs", *_]) | (_, ["v1", "me", "orgs", *_]) | (_, ["v1", "auth", "orgs", *_]):
                return self._store_error(404, "not_found", "org: no such organization")
        return self._store_error(404, "not_found", "no such route")

    def _store_may_list(self, login: str, handle: str) -> bool:
        """The store's rule for an owner it knows no organization of: the account itself, or a member of the
        GitHub organization."""
        state = self.server.state
        return login.lower() == handle.lower() or login.lower() in state.org_members(handle)

    def _store_list(self, login: str) -> Reply:
        srv = self.server
        try:
            body = self._json_body()
        except _Refused:
            return self._store_error(400, "bad_request", "$: a JSON object")
        key, version, entry = str(body.get("app") or ""), str(body.get("version") or ""), body.get("entry")
        handle, _, name = key.partition("/")
        if not handle or not name or not version or not isinstance(entry, dict):
            return self._store_error(400, "bad_request", "$: app, version and entry")
        if srv.store_listing == "unavailable":
            return self._store_error(503, "unavailable", "the check took too long, try again")
        if not self._store_may_list(login, handle):
            return self._store_error(403, "forbidden", f"owner: only @{handle} may list under {handle}/")
        if not entry.get("sig_url"):
            return self._store_error(422, "listing_refused", f"{key}@{version}: the store lists signed versions only")
        doc = srv.state.store_catalog()
        apps = doc.setdefault("apps", {})
        found = next((k for k in apps if k.lower() == key.lower()), None)
        before = (apps[found].get("versions") or {}).get(version) if found is not None else None
        if before is not None and before.get("sha256") != entry.get("sha256"):
            return self._store_error(409, "conflict", f"version: {version} is listed with other bytes; "
                                                      "published versions can't change")
        if srv.store_listing == "held":
            return _json_reply(202, {"app": found or key, "version": version, "state": "held",
                                     "reason": "new_account", "already": False})
        app = apps.setdefault(found or key, {"description": "", "robots": [], "repo": "", "versions": {}})
        app.update(description=str(body.get("description") or ""), robots=list(body.get("robots") or []),
                   repo=str(body.get("repo") or ""))
        versions = app.setdefault("versions", {})
        if before is None:
            versions[version] = entry
        app["latest"] = _store_latest(versions)
        srv.state.save_store_catalog(doc)
        return _json_reply(200 if before is not None else 201, {
            "app": found or key, "version": version, "state": "listed", "reason": None, "already": before is not None,
        })

    def _store_remove(self, login: str, handle: str, name: str, version: str | None) -> Reply:
        srv = self.server
        if srv.store_listing == "unavailable":
            return self._store_error(503, "unavailable", "try again")
        doc = srv.state.store_catalog()
        apps = doc.setdefault("apps", {})
        found = next((k for k in apps if k.lower() == f"{handle}/{name}".lower()), None)
        versions = (apps[found].get("versions") or {}) if found is not None else {}
        taken = [v for v in ([version] if version else list(versions)) if v in versions]
        if not taken:
            return self._store_error(404, "not_found", f"listing: {handle}/{name} is not listed")
        signers = {str(versions[v].get("signed_by") or "").lower() for v in taken}
        if not (self._store_may_list(login, handle) or signers == {login.lower()}):
            return self._store_error(403, "forbidden", f"owner: only @{handle} may take {handle}/{name} out")
        for v in taken:
            versions.pop(v)
        assert found is not None
        if versions:
            apps[found]["latest"] = _store_latest(versions)
        else:
            del apps[found]
        srv.state.save_store_catalog(doc)
        return _json_reply(200, {"app": found, "removed": taken, "listed": sorted(versions)})

    def _control(self, method: str, rest: list[str], query: dict[str, str]) -> Reply:
        srv = self.server
        body: dict[str, Any] = {}
        if method == "POST":
            raw = self._body()
            try:
                parsed = json.loads(raw.decode("utf-8") or "{}")
            except (ValueError, UnicodeDecodeError):
                return _json_reply(400, {"error": "the body must be JSON"})
            if not isinstance(parsed, dict):
                return _json_reply(400, {"error": "the body must be a JSON object"})
            body = parsed
        route = (method, "/".join(rest))
        with srv.lock:
            match route:
                case ("GET", "store"):
                    return _json_reply(200, {"listing": srv.store_listing, "catalog": srv.state.store_catalog()})
                case ("POST", "store"):
                    mode = str(body.get("listing") or "live")
                    if mode not in STORE_LISTING_MODES:
                        return _json_reply(400, {"error": f"listing must be one of {', '.join(STORE_LISTING_MODES)}"})
                    srv.store_listing = mode
                    return _json_reply(200, {"listing": mode})
                case ("GET", "info"):
                    return _json_reply(200, {"url": srv.url, **{area: srv.base(area) for area in AREAS}})
                case ("GET", "calls"):
                    try:
                        since = int(query.get("since") or 0)
                    except ValueError:
                        return _json_reply(400, {"error": "since must be milliseconds"})
                    return _json_reply(200, {"calls": [c for c in srv.calls if c["ts"] >= since], "now": now_ms()})
                case ("POST", "calls/reset"):
                    srv.calls.clear()
                    return _json_reply(200, {"ok": True})
                case ("POST", "reset"):
                    srv.reset()
                    return _json_reply(200, {"ok": True})
                case ("GET", "escapes"):
                    return _json_reply(200, {"escapes": list(srv.escapes)})
                case ("GET", "proxy"):
                    return _json_reply(200, self._proxy_state())
                case ("POST", "proxy"):
                    srv.proxy_allow = bool(body.get("allow", True))
                    return _json_reply(200, self._proxy_state())
                case ("POST", "offline"):
                    srv.offline = bool(body.get("on", True))
                    return _json_reply(200, {"offline": srv.offline})
                case ("POST", "ratelimit"):
                    prefix = str(body.get("prefix") or "/api/")
                    count = int(body.get("count", 1))
                    srv.ratelimits = [rule for rule in srv.ratelimits if rule[0] != prefix]
                    if count != 0:
                        srv.ratelimits.append([prefix, count])
                    return _json_reply(200, {"ratelimits": srv.ratelimits})
                case ("POST", "throttle"):
                    srv.throttle_bps = max(0, int(body.get("bytes_per_s") or 0))
                    return _json_reply(200, {"bytes_per_s": srv.throttle_bps})
                case ("POST", "device"):
                    return self._control_device(body)
                case ("POST", "publish"):
                    return self._control_publish(body)
                case ("POST", "catalog-patch"):
                    return self._control_catalog_patch(body)
                case ("POST", "make-public"):
                    return self._control_make_public(body)
                case ("POST", "repo"):
                    repo = srv.state.repo(str(body.get("owner") or ""), str(body.get("repo") or ""))
                    if repo is None:
                        return _json_reply(404, {"error": "no such repo"})
                    repo.meta["private"] = bool(body.get("private"))
                    _write_json(repo.path / "repo.json", repo.meta)
                    return _json_reply(200, {"full_name": f"{repo.owner}/{repo.name}", "private": repo.private})
        return _json_reply(404, {"error": f"no control route {method} /_control/{'/'.join(rest)}"})

    def _proxy_state(self) -> dict[str, Any]:
        srv = self.server
        return {"allow": srv.proxy_allow, "hosts": sorted(srv.allow_hosts), "allowed": list(srv.allowed)}

    def _control_device(self, body: dict[str, Any]) -> Reply:
        srv = self.server
        device = srv.state.device()
        for key in ("mode", "login", "polls_before_ok", "token"):
            if key in body:
                device[key] = body[key]
        if device.get("mode") not in DEVICE_MODES:
            return _json_reply(400, {"error": f"mode must be one of {', '.join(DEVICE_MODES)}"})
        _write_json(srv.state.root / "device.json", device)
        srv.device_polls.clear()
        return _json_reply(200, {k: v for k, v in device.items() if k != "token"})

    def _control_publish(self, body: dict[str, Any]) -> Reply:
        """Move a staged version into its repo's releases and, for a listed app, the fake store's catalog (a new
        ETag)."""
        srv = self.server
        key, version = str(body.get("key") or ""), str(body.get("version") or "")
        staged_root = srv.state.root / "staged"
        for entry in sorted(staged_root.iterdir()) if staged_root.is_dir() else []:
            stage = _read_json(entry / "stage.json", {})
            if stage.get("key") == key and stage.get("version") == version:
                break
        else:
            return _json_reply(404, {"error": f"nothing staged for {key} {version}"})
        repo = srv.state.repo(str(stage["owner"]), str(stage["repo"]))
        if repo is None:
            return _json_reply(409, {"error": f"repo {stage['owner']}/{stage['repo']} does not exist"})
        tag = str(stage.get("tag") or f"v{version}")
        shutil.copytree(entry / "release", repo.path / "releases" / _safe(tag), dirs_exist_ok=True)
        catalog = stage.get("catalog")
        if catalog:
            doc = srv.state.store_catalog()
            app = doc.setdefault("apps", {}).setdefault(str(catalog["app"]), {"versions": {}})
            app.setdefault("versions", {})[version] = catalog["entry"]
            if catalog.get("latest", True):
                app["latest"] = version
            srv.state.save_store_catalog(doc)
        shutil.rmtree(entry)
        return _json_reply(200, {"published": {"key": key, "version": version, "tag": tag,
                                               "repo": f"{repo.owner}/{repo.name}"}})

    def _control_make_public(self, body: dict[str, Any]) -> Reply:
        """``{"key": "<owner>/<app>", "repo"?}``: what the app's Make public leaves.

        Its repo turns public, and ``"private"`` goes from each of its versions in the fake store's catalog (a new
        ETag follows) and from each version of it staged to be listed later, so publishing one lists it public.
        """
        srv = self.server
        key = str(body.get("key") or "")
        owner, _, name = key.partition("/")
        repo = srv.state.repo(owner, name)
        if repo is None:
            return _json_reply(404, {"error": f"no repo {key}"})
        repo.meta["private"] = False
        _write_json(repo.path / "repo.json", repo.meta)
        listed: list[str] = []
        doc = srv.state.store_catalog()
        apps = doc.get("apps")
        found = next((k for k in apps if k.lower() == key.lower()), None) if isinstance(apps, dict) else None
        if found is not None and isinstance(apps[found], dict):
            for version, entry in (apps[found].get("versions") or {}).items():
                if isinstance(entry, dict) and entry.pop("private", None) is not None:
                    listed.append(version)
            srv.state.save_store_catalog(doc)
        staged: list[str] = []
        staged_root = srv.state.root / "staged"
        for folder in sorted(staged_root.iterdir()) if staged_root.is_dir() else []:
            stage = _read_json(folder / "stage.json", {})
            entry = (stage.get("catalog") or {}).get("entry")
            if str(stage.get("key") or "").lower() == key.lower() and isinstance(entry, dict) \
                    and entry.pop("private", None) is not None:
                _write_json(folder / "stage.json", stage)
                staged.append(str(stage.get("version")))
        return _json_reply(200, {"made_public": {"key": key, "repo": f"{repo.owner}/{repo.name}",
                                                 "versions": listed, "staged": staged}})

    def _control_catalog_patch(self, body: dict[str, Any]) -> Reply:
        """Merge ``set`` into one app entry of the fake store's catalog (null removes that field); a new ETag follows.

        Only the app's own fields change, never its versions: what a moderator's edit does (the starter pick).
        """
        srv = self.server
        key, changes = str(body.get("key") or ""), body.get("set")
        if not key or not isinstance(changes, dict) or not changes:
            return _json_reply(400, {"error": 'expected {"key": "<handle>/<app>", "set": {...}}'})
        if "versions" in changes:
            return _json_reply(400, {"error": "catalog-patch changes an app's own fields, not its versions"})
        doc = srv.state.store_catalog()
        apps = doc.get("apps")
        found = next((k for k in apps if k.lower() == key.lower()), None) if isinstance(apps, dict) else None
        if found is None or not isinstance(apps[found], dict):
            return _json_reply(404, {"error": f"the catalog lists no app {key}"})
        app = apps[found]
        for field_name, value in changes.items():
            if value is None:
                app.pop(str(field_name), None)
            else:
                app[str(field_name)] = value
        data = srv.state.save_store_catalog(doc)
        return _json_reply(200, {"patched": {"key": found, "app": app, "etag": _etag(srv.served_file(data))}})


class FakeGH:
    """fakegh in this process, on a background thread (unit tests; the harness runs the module instead)."""

    def __init__(self, state_dir: Path, *, port: int = 0, log=None, allow_hosts: Iterable[str] = (),
                 connect: Connect | None = None) -> None:
        self.server = FakeGitHubServer(Path(state_dir), port=port, log=log or (lambda _line: None),
                                       allow_hosts=allow_hosts, connect=connect)
        self._thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05},
                                        daemon=True)

    def start(self) -> FakeGH:
        self._thread.start()
        return self

    @property
    def url(self) -> str:
        return self.server.url

    def base(self, area: str) -> str:
        return self.server.base(area)

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def __enter__(self) -> FakeGH:
        return self.start()

    def __exit__(self, *_exc: object) -> None:
        self.stop()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tests.e2e.fakegh", description=__doc__.split("\n\n")[0])
    parser.add_argument("--state", type=Path, required=True, help="state folder (see the module docstring)")
    parser.add_argument("--port", type=int, default=0, help="port on 127.0.0.1 (0: any free port)")
    parser.add_argument("--allow-host", default="", metavar="HOSTS",
                        help="comma list of hosts the proxy tunnels to on port 443 (the real-uv lane's package index)")
    args = parser.parse_args(argv)

    server = FakeGitHubServer(args.state, port=args.port, allow_hosts=args.allow_host.split(","))
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    print(f"{READY_PREFIX} {server.port}", flush=True)

    def wait_for_stdin_eof() -> None:
        try:
            while sys.stdin.buffer.read(4096):
                pass
        except (OSError, ValueError):
            pass
        stop.set()

    threading.Thread(target=wait_for_stdin_eof, daemon=True).start()
    try:
        stop.wait()
    except KeyboardInterrupt:
        pass
    server.shutdown()
    server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

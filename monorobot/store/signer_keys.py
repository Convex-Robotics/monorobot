"""A signer's public keys for install's ``verify``: fresh from GitHub first, a recent copy only when GitHub is busy.

The copy is used only when GitHub answers a rate limit, a 5xx or nothing, and only while it is under 24 hours old.
While GitHub is busy, a package that fails the check is never ``not_trusted``: newer keys may exist.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from monorobot.fileio import write_private_atomic
from monorobot.paths import ensure_private_dir
from monorobot.store.catalog import HANDLE_RE
from monorobot.store.errors import SignerKeysUnavailable
from monorobot.store.github import GitHubClient

log = logging.getLogger(__name__)

CACHE_DIRNAME = "signer-keys"
SCHEMA = "monorobot-signer-keys/1"
MAX_AGE_MS = 24 * 60 * 60 * 1000
MAX_COPY_BYTES = 1024 ** 2
Clock = Callable[[], int]


def now_ms() -> int:
    return int(time.time() * 1000)


def cache_path(cache_dir: Path, login: str) -> Path | None:
    if not HANDLE_RE.fullmatch(login):
        return None
    return cache_dir / CACHE_DIRNAME / f"{login.lower()}.json"


def remember(cache_dir: Path, login: str, keys: list[str], *, clock: Clock = now_ms) -> Path | None:
    """Keep the merged keys of a good fetch as ``login``'s copy. Never raises: it is a fallback."""
    path = cache_path(cache_dir, login)
    if path is None:
        return None
    record = {"schema": SCHEMA, "login": login, "fetched_at": clock(), "keys": list(keys)}
    try:
        ensure_private_dir(path.parent)
        write_private_atomic(path, json.dumps(record, indent=2) + "\n")
    except OSError as exc:
        log.info("could not keep %s's signing keys for when GitHub is busy: %s", login, exc)
        return None
    return path


@dataclass(frozen=True)
class Copy:
    keys: list[str]
    # The good fetch the copy was made from, in Unix ms.
    fetched_at_ms: int


def read_copy(cache_dir: Path, login: str, *, clock: Clock = now_ms) -> Copy | None:
    """``login``'s copy while it is under 24 hours old, else None."""
    path = cache_path(cache_dir, login)
    if path is None:
        return None
    try:
        with path.open("rb") as stream:
            raw = stream.read(MAX_COPY_BYTES + 1)
        data: Any = json.loads(raw.decode("utf-8")) if len(raw) <= MAX_COPY_BYTES else None
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        return None
    named, fetched_at, keys = data.get("login"), data.get("fetched_at"), data.get("keys")
    if not isinstance(named, str) or named.lower() != login.lower():
        return None
    if not isinstance(fetched_at, int) or isinstance(fetched_at, bool) or not 0 <= clock() - fetched_at < MAX_AGE_MS:
        return None
    if not isinstance(keys, list) or not all(isinstance(k, str) for k in keys):
        return None
    return Copy([k.strip() for k in keys if k.strip()], fetched_at)


@dataclass(frozen=True)
class SignerKeys:
    """The keys to check a signature against, and how they were found.

    ``busy`` is None when GitHub answered. Otherwise ``keys`` are what it did answer plus the recent copy,
    and a failed check means "try again", never "not trusted".
    """

    login: str
    keys: list[str]
    busy: SignerKeysUnavailable | None = None
    copy_at: int | None = None


def lookup(gh: GitHubClient, login: str, *, cache_dir: Path, clock: Clock = now_ms) -> SignerKeys:
    """``login``'s keys, asking GitHub first; a busy answer falls back on the recent copy."""
    try:
        keys = gh.fetch_signer_keys(login)
    except SignerKeysUnavailable as busy:
        copy = read_copy(cache_dir, login, clock=clock)
        merged = list(busy.partial)
        if copy is not None:
            merged += [key for key in copy.keys if key not in merged]
        log.info("GitHub is busy, so %s's keys are %s: %s", login,
                 "its answer and a copy from the last 24 hours" if copy else "only what it answered", busy)
        return SignerKeys(login, merged, busy, copy.fetched_at_ms if copy is not None else None)
    remember(cache_dir, login, keys, clock=clock)
    return SignerKeys(login, keys)


__all__ = [
    "CACHE_DIRNAME", "MAX_AGE_MS", "SCHEMA", "Copy", "SignerKeys", "cache_path", "lookup", "now_ms", "read_copy",
    "remember",
]

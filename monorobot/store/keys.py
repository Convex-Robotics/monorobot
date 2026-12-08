"""Signing-key onboarding: ``monorobot login`` finds or creates an ed25519 key and registers it on GitHub.

An engine home other than the default keeps its keys in ``$MONOROBOT_HOME/keys``, so a sandboxed engine
never sees ``~/.ssh``.
"""

from __future__ import annotations

import os
import socket
import subprocess
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from monorobot.packaging.signing import ALLOWED_KEY_TYPES, SigningError, filter_public_keys, ssh_keygen
from monorobot.paths import ensure_private_dir, monorobot_home, signing_key_dir
from monorobot.store.endpoints import DEFAULT_WEB_BASE
from monorobot.store.errors import GitHubError, StoreError
from monorobot.store.github import GitHubClient

DEDICATED_KEY_NAME = "monorobot_ed25519"
# A page people open, so always GitHub's own.
GITHUB_NEW_KEY_URL = f"{DEFAULT_WEB_BASE}/settings/ssh/new"
GH_SCOPE_FIX = "gh auth refresh -h github.com -s admin:ssh_signing_key"

Log = Callable[[str], None]


class ScopeMissing(StoreError):
    """The GitHub sign-in may not add signing keys to the account (classic tokens need ``admin:ssh_signing_key``)."""


@dataclass(frozen=True)
class LocalKey:
    private_path: Path
    public_line: str

    @property
    def blob(self) -> str:
        return self.public_line.split()[1]

    @property
    def public_path(self) -> Path:
        return self.private_path.with_name(self.private_path.name + ".pub")


@dataclass(frozen=True)
class KeySetup:
    key: LocalKey | None
    status: Literal["matched", "registered", "needs-upload", "unavailable"]
    message: str
    created: bool = False

    @property
    def registered(self) -> bool:
        return self.status in ("matched", "registered")


def ssh_dir() -> Path:
    return signing_key_dir()


def read_local_key(private_path: Path) -> LocalKey | None:
    private_path = private_path.expanduser()
    public_path = private_path.with_name(private_path.name + ".pub")
    if not private_path.is_file() or not public_path.is_file():
        return None
    try:
        line = public_path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    parts = line.split()
    if len(parts) < 2 or parts[0] not in ALLOWED_KEY_TYPES:
        return None
    return LocalKey(private_path=private_path, public_line=line)


def local_ed25519_keys(directory: Path | None = None) -> list[LocalKey]:
    directory = directory or ssh_dir()
    if not directory.is_dir():
        return []
    keys: list[LocalKey] = []
    for public_path in sorted(directory.glob("*.pub")):
        key = read_local_key(public_path.with_name(public_path.name[: -len(".pub")]))
        if key is not None:
            keys.append(key)
    return keys


def key_blobs(public_keys: Iterable[str]) -> set[str]:
    return {blob for _type, blob in filter_public_keys(public_keys)}


def match_key_on_github(candidates: Iterable[LocalKey], github_keys: Iterable[str]) -> LocalKey | None:
    blobs = key_blobs(github_keys)
    return next((key for key in candidates if key.blob in blobs), None)


def generate_dedicated_key(directory: Path | None = None, *, comment: str, name: str = DEDICATED_KEY_NAME) -> LocalKey:
    directory = directory or ssh_dir()
    ensure_private_dir(directory)
    engine_home = monorobot_home()
    if os.name != "nt" and (directory == engine_home or engine_home in directory.parents):
        os.chmod(directory, 0o700)
    private_path = directory / name
    existing = read_local_key(private_path)
    if existing is not None:
        return existing
    if private_path.exists():
        raise StoreError(f"{private_path} exists but has no usable {private_path.name}.pub beside it")
    try:
        proc = subprocess.run(
            [ssh_keygen(), "-q", "-t", "ed25519", "-N", "", "-C", comment, "-f", str(private_path)],
            capture_output=True, text=True, check=False, timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise StoreError(f"could not run ssh-keygen to create a signing key: {exc}") from exc
    if proc.returncode != 0:
        raise StoreError(f"ssh-keygen failed to create {private_path}: {(proc.stderr or proc.stdout).strip()}")
    if os.name != "nt":
        os.chmod(private_path, 0o600)
    key = read_local_key(private_path)
    if key is None:
        raise StoreError(f"ssh-keygen did not produce {private_path}.pub")
    return key


def upload_instructions(key: LocalKey, handle: str, *, via_gh_cli: bool) -> str:
    lines = [
        "Your GitHub token isn't allowed to add SSH keys, so the signing key wasn't registered "
        f"on github.com/{handle}.",
        "Either:",
    ]
    if via_gh_cli:
        lines.append(f"  - grant the scope and log in again:   {GH_SCOPE_FIX} && monorobot login")
    lines += [
        f"  - or add this key yourself at {GITHUB_NEW_KEY_URL} (key type: Signing Key), then run `monorobot login`:",
        f"      {key.public_line}",
    ]
    return "\n".join(lines)


def register_key(gh: GitHubClient, handle: str, key: LocalKey, *, created: bool) -> KeySetup:
    title = f"monorobot ({socket.gethostname()})"
    try:
        gh.add_ssh_signing_key(title=title, key=key.public_line)
    except GitHubError as exc:
        if exc.status in (401, 403, 404):
            message = f"{key.private_path} is not on github.com/{handle} yet"
            return KeySetup(key, "needs-upload", message, created=created)
        raise
    return KeySetup(key, "registered", f"added {key.private_path} to github.com/{handle}", created=created)


def ensure_signing_key(
    gh: GitHubClient,
    handle: str,
    *,
    preferred: Path | None = None,
    ssh_directory: Path | None = None,
    comment: str | None = None,
) -> KeySetup:
    try:
        ssh_keygen()
    except SigningError as exc:
        return KeySetup(None, "unavailable", str(exc))

    github_keys = gh.fetch_ssh_keys(handle)

    if preferred is not None:
        key = read_local_key(preferred)
        if key is None:
            raise StoreError(f"signing key {preferred} not found (need both the private key and its .pub)")
        if key.blob in key_blobs(github_keys):
            return KeySetup(key, "matched", f"{key.private_path} is already on github.com/{handle}")
        return register_key(gh, handle, key, created=False)

    matched = match_key_on_github(local_ed25519_keys(ssh_directory), github_keys)
    if matched is not None:
        return KeySetup(matched, "matched", f"{matched.private_path} is already on github.com/{handle}")

    created = generate_dedicated_key(ssh_directory, comment=comment or f"monorobot {handle}")
    if created.blob in key_blobs(github_keys):
        return KeySetup(created, "matched", f"{created.private_path} is already on github.com/{handle}")
    return register_key(gh, handle, created, created=True)


def key_is_registered(gh: GitHubClient, handle: str, key: LocalKey) -> bool:
    return key.blob in key_blobs(gh.fetch_ssh_keys(handle))


__all__ = [
    "DEDICATED_KEY_NAME",
    "GH_SCOPE_FIX",
    "GITHUB_NEW_KEY_URL",
    "KeySetup",
    "LocalKey",
    "ScopeMissing",
    "ensure_signing_key",
    "generate_dedicated_key",
    "key_is_registered",
    "local_ed25519_keys",
    "match_key_on_github",
    "read_local_key",
    "register_key",
    "ssh_dir",
    "upload_instructions",
]

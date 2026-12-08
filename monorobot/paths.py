"""Where monorobot keeps per-user state (installed apps, caches, credentials)."""

from __future__ import annotations

import os
from pathlib import Path


def monorobot_home() -> Path:
    """``$MONOROBOT_HOME`` if set, else ``~/.monorobot``."""
    override = os.environ.get("MONOROBOT_HOME")
    return Path(override).expanduser() if override else Path.home() / ".monorobot"


def signing_key_dir() -> Path:
    """The folder of the publishing key and of the keys looked for on this account.

    ``~/.ssh`` for the default home; ``$MONOROBOT_HOME/keys`` for any other, so an engine with a
    sandboxed home never reads, makes or deletes a key in the real ``~/.ssh``.
    """
    if os.environ.get("MONOROBOT_HOME"):
        home = monorobot_home()
        try:
            default = home.resolve() == (Path.home() / ".monorobot").resolve()
        except (OSError, RuntimeError):
            default = False
        if not default:
            return home / "keys"
    return Path.home() / ".ssh"


def apps_root() -> Path:
    return monorobot_home() / "apps"


def cache_root() -> Path:
    return monorobot_home() / "cache"


def app_data_dir(name: str) -> Path:
    """``~/.monorobot/data/<name>/``: what the installed app ``name`` saves; uninstall keeps it."""
    return monorobot_home() / "data" / name


def envs_root() -> Path:
    """``~/.monorobot/envs/``: one folder of Python environments per installed app."""
    return monorobot_home() / "envs"


def ensure_private_dir(path: Path) -> Path:
    """``mkdir -p`` where every directory created is 0700.

    When ``path`` is inside the monorobot home, an existing home open to group or other is
    tightened to 0700 too. ``Path.mkdir(mode=...)`` only applies to the leaf, hence the walk.
    """
    path = path.expanduser()
    missing: list[Path] = []
    cursor = path
    while not cursor.exists():
        missing.append(cursor)
        if cursor.parent == cursor:
            break
        cursor = cursor.parent
    for directory in reversed(missing):
        try:
            directory.mkdir(mode=0o700)
        except FileExistsError:
            pass
    if os.name != "nt":
        home = monorobot_home()
        try:
            if path == home or home in path.parents:
                mode = os.stat(home).st_mode & 0o777
                if mode & 0o077:
                    os.chmod(home, 0o700)
        except OSError:
            pass
    return path


def is_within(path: Path, folder: Path) -> bool:
    """True when ``path`` is ``folder`` or inside it. Both should be resolved already.

    Judged by name, then by device and inode: a Mac's disk is not case-sensitive, so
    ``~/.MONOROBOT`` names the same folder as ``~/.monorobot``.
    """
    if path == folder or folder in path.parents:
        return True
    try:
        wanted = os.stat(folder)
    except OSError:
        return False
    for candidate in (path, *path.parents):
        try:
            found = os.stat(candidate)
        except OSError:
            continue
        if (found.st_dev, found.st_ino) == (wanted.st_dev, wanted.st_ino):
            return True
    return False


def tilde(path: Path | str) -> str:
    """A path as people read it, with ``~`` for the home directory."""
    text = str(path)
    home = str(Path.home())
    if text == home or text.startswith(home + os.sep):
        return "~" + text[len(home):]
    return text


__all__ = [
    "app_data_dir", "apps_root", "cache_root", "ensure_private_dir", "envs_root", "is_within", "monorobot_home",
    "signing_key_dir", "tilde",
]

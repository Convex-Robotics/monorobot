"""The environment of every process a test starts: ``HOME`` and ``MONOROBOT_HOME`` in the test's temp folder.

A child process must never see the real home and its ``~/.ssh``::

    subprocess.Popen(argv, env=sandboxed_env(child_home))
"""

from __future__ import annotations

import os
import pwd
import signal
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


def real_home() -> Path:
    """The user's real home from the password database, whatever ``HOME`` says."""
    return Path(pwd.getpwuid(os.getuid()).pw_dir)


def real_ssh_listing() -> dict[str, tuple[int, int]]:
    """Each regular file's or link's size and mtime in the real ``~/.ssh``, by name, without opening any.

    ``known_hosts`` files are left out: any ssh connection on this computer rewrites them.
    """
    folder = real_home() / ".ssh"
    listing: dict[str, tuple[int, int]] = {}
    try:
        entries = list(folder.iterdir())
    except OSError:
        return listing
    for entry in entries:
        if entry.name.startswith("known_hosts"):
            continue
        try:
            info = entry.lstat()
        except OSError:
            continue
        if stat.S_ISREG(info.st_mode) or stat.S_ISLNK(info.st_mode):
            listing[entry.name] = (info.st_size, info.st_mtime_ns)
    return listing


def sandboxed_env(child_home: Path, **extra: str) -> dict[str, str]:
    """This process's environment with ``HOME=<child_home>`` and ``MONOROBOT_HOME=<child_home>/.monorobot``.

    Refuses the real home itself, so a mistake can't hand a child the real ``~/.ssh``.
    """
    home = child_home.resolve()
    if home == real_home().resolve():
        raise RuntimeError(f"refusing to start a child with HOME={home}: that is the real home")
    env = dict(os.environ)
    env.update(HOME=str(home), MONOROBOT_HOME=str(home / ".monorobot"))
    env.update(extra)
    return env


__all__ = ["real_home", "real_ssh_listing", "sandboxed_env"]


@contextmanager
def signals_blocked(*signals: int) -> Iterator[None]:
    """Block ``signals`` in this thread while the block runs: a process started meanwhile inherits that mask.

    On Linux the desktop shell blocks SIGTERM, SIGINT and SIGHUP this way, and its children inherit the block.
    """
    old = signal.pthread_sigmask(signal.SIG_BLOCK, set(signals))
    try:
        yield
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, old)

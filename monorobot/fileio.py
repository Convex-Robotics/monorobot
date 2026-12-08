"""Writing files that other programs read, so a reader never sees half a file."""

from __future__ import annotations

import os
import secrets
from pathlib import Path


def write_private_atomic(path: Path | str, data: bytes | str, mode: int = 0o600) -> Path:
    """Replace ``path`` with ``data`` in one step, readable by this user only (``mode``).

    The temp file is created with ``O_EXCL`` and ``O_NOFOLLOW``, so a file or symlink planted at
    its name is never written through. The folder must exist. Strings are written as UTF-8.
    """
    path = Path(path)
    payload = data.encode("utf-8") if isinstance(data, str) else data
    # Unique per call: two threads writing the same file never share a temp file.
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), mode)
    try:
        try:
            view = memoryview(payload)
            while view:
                written = os.write(fd, view)
                view = view[written:]
            os.fchmod(fd, mode)   # the umask may have narrowed it at creation
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass
        raise
    return path


__all__ = ["write_private_atomic"]

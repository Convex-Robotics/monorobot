"""Streaming sha256 shared by build, install, and the store downloader."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


def sha256_file(path: Path, *, chunk: int = 1024 * 1024) -> tuple[str, int]:
    hasher = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        while True:
            block = stream.read(chunk)
            if not block:
                break
            hasher.update(block)
            size += len(block)
    return hasher.hexdigest(), size


__all__ = ["sha256_file"]

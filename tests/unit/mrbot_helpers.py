"""Helpers for tests that make, repack and install ``.mrbot`` files."""

from __future__ import annotations

import tarfile
from collections.abc import Callable, Iterable, Mapping
from io import BytesIO
from pathlib import Path

import pytest

from monorobot.packaging.manifest import MANIFEST_FILENAME, Manifest


@pytest.fixture(autouse=True)
def a_set_port(monkeypatch: pytest.MonkeyPatch) -> None:
    """A new app's placeholder port is refused at start, so every project made here has a set port."""
    monkeypatch.setattr("monorobot.cli.init.placeholder_port", lambda platform=None: "/dev/tty.usbmodemTEST1")


def repack(
    original: Path,
    out: Path,
    *,
    mutate: Callable[[Manifest], None] | None = None,
    extra: Mapping[str, bytes] | None = None,
    links: Iterable[tuple[str, bytes, str]] = (),
) -> Path:
    """Copy the files of ``original`` into a new ``.mrbot`` at ``out``.

    ``mutate`` changes the manifest, ``extra`` adds or replaces files, and each ``(name, type, target)`` in
    ``links`` is added as a link member after the files.
    """
    with tarfile.open(original, "r:gz") as src:
        files = {m.name: src.extractfile(m).read() for m in src.getmembers() if m.isfile()}  # type: ignore[union-attr]
    if mutate is not None:
        manifest = Manifest.from_json(files[MANIFEST_FILENAME].decode())
        mutate(manifest)
        files[MANIFEST_FILENAME] = (manifest.to_json() + "\n").encode()
    files.update(extra or {})
    with tarfile.open(out, "w:gz") as dst:
        for name, data in files.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            dst.addfile(info, BytesIO(data))
        for name, kind, target in links:
            link = tarfile.TarInfo(name=name)
            link.type = kind
            link.linkname = target
            dst.addfile(link)
    return out

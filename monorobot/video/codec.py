"""The video codec's library: its pins, its files, its download and its switch.

OpenH264's prebuilt library is downloaded, never bundled, and checked against two pinned SHA-256 values: the
``.bz2``'s before decompressing, the library's before loading. The host's ``.signed.sha256.txt`` is unsigned.
The store's modules are imported inside the steps that use them, so an encode child starts light.
"""

from __future__ import annotations

import bz2
import errno
import hashlib
import http.client
import json
import logging
import os
import platform
import secrets
import shutil
import stat
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from monorobot import switches
from monorobot.fileio import write_private_atomic
from monorobot.paths import ensure_private_dir, monorobot_home

log = logging.getLogger("monorobot.video")

NAME = "OpenH264"
VERSION = "2.7.0"
NOTICE = "OpenH264 Video Codec provided by Cisco Systems, Inc."
HOST = "https://ciscobinary.openh264.org/"
SETTINGS_SCHEMA = "monorobot-codecs/1"
SETTINGS_FILE = "openh264.json"
DOWNLOAD_TIMEOUT_S = 60.0       # the longest wait for a byte
DOWNLOAD_DEADLINE_S = 300.0     # the longest download (the file is about 0.5 MB)
READ_BLOCK = 64 * 1024


@dataclass(frozen=True)
class Pin:
    archive: str
    archive_size: int
    archive_sha256: str
    library: str
    library_size: int
    library_sha256: str


# Keyed by (sys.platform, machine). A platform with no pin gets no download.
PINS: dict[tuple[str, str], Pin] = {
    ("darwin", "arm64"): Pin(
        archive="libopenh264-2.7.0-mac-arm64.dylib.bz2", archive_size=467_536,
        archive_sha256="c9f2338359093a3e0628e01717be373c6948994a6070a706d303f052013e2b5f",
        library="libopenh264-2.7.0-mac-arm64.dylib", library_size=1_208_304,
        library_sha256="2e1ae3cd10c08328ca03a1f304fd2a1a2a7e5658c6d5a8582101a963f7995ef0",
    ),
    ("linux", "x86_64"): Pin(
        archive="libopenh264-2.7.0-linux64.8.so.bz2", archive_size=628_667,
        archive_sha256="44ad0dd2c5af2bac84d26f89f2eb4e268708b8739323d15d33837f7221ce4980",
        library="libopenh264-2.7.0-linux64.8.so", library_size=1_701_040,
        library_sha256="1522f873a482923c5ec018a4415e1866898197528828c50f90fd300c94620df3",
    ),
}
_MACHINES = {"amd64": "x86_64", "x64": "x86_64", "aarch64": "arm64"}


def platform_key(system: str | None = None, machine: str | None = None) -> tuple[str, str]:
    found = (machine if machine is not None else platform.machine()).lower()
    return (system if system is not None else sys.platform), _MACHINES.get(found, found)


def platform_pin(system: str | None = None, machine: str | None = None) -> Pin | None:
    return PINS.get(platform_key(system, machine))


def codecs_dir() -> Path:
    return monorobot_home() / "codecs"


def library_dir(version: str = VERSION) -> Path:
    return codecs_dir() / f"openh264-{version}"


def settings_path() -> Path:
    return codecs_dir() / SETTINGS_FILE


def read_enabled() -> bool:
    try:
        data = json.loads(settings_path().read_text(encoding="utf-8"))
    except FileNotFoundError:
        return True
    except (OSError, ValueError) as exc:
        log.warning("the codec's settings can't be read, so it stays on: %s", exc)
        return True
    return not (isinstance(data, dict) and data.get("enabled") is False)


def write_settings(enabled: bool, sha256: str | None = None) -> None:
    ensure_private_dir(codecs_dir())
    text = json.dumps({"schema": SETTINGS_SCHEMA, "enabled": enabled, "version": VERSION, "sha256": sha256},
                      indent=1) + "\n"
    write_private_atomic(settings_path(), text)


def sha256_of(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with open(path, "rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
            size += len(block)
    return digest.hexdigest(), size


def matches(path: Path, size: int, sha256: str, *, follow_links: bool = False) -> bool:
    try:
        info = os.stat(path) if follow_links else os.lstat(path)
        if not stat.S_ISREG(info.st_mode) or info.st_size != size:
            return False
        return sha256_of(path) == (sha256, size)
    except OSError:
        return False


def installed(pin: Pin) -> Path | None:
    path = library_dir() / pin.library
    return path if matches(path, pin.library_size, pin.library_sha256) else None


def remove() -> None:
    folder = library_dir()
    try:
        if folder.is_symlink():
            folder.unlink()
        else:
            shutil.rmtree(folder)
    except FileNotFoundError:
        pass
    except OSError as exc:
        log.warning("the codec's folder %s can't be deleted: %s", folder, exc)


@dataclass(frozen=True)
class Choice:
    """The fake, or a library by absolute path with the hash it must have."""

    fake: bool = False
    library: str | None = None
    sha256: str | None = None
    version: str = VERSION

    def job(self) -> dict[str, Any]:
        return {"fake": self.fake, "library": self.library, "sha256": self.sha256}

    @classmethod
    def from_job(cls, data: Any) -> Choice:
        if not isinstance(data, dict):
            raise ValueError("no codec named")
        library = data.get("library")
        sha256 = data.get("sha256")
        fake = data.get("fake") is True
        if not fake and not (isinstance(library, str) and os.path.isabs(library) and isinstance(sha256, str)):
            raise ValueError("a codec library needs an absolute path and its hash")
        return cls(fake=fake, library=library if not fake else None, sha256=sha256 if not fake else None)


FAKE = Choice(fake=True, version="fake")


def env_choice(pin: Pin | None) -> tuple[Choice | None, str | None]:
    """``(choice, None)``, ``(None, why it can't be used)``, or ``(None, None)`` when neither variable is set."""
    if switches.fake_encoder():
        return FAKE, None
    named = switches.openh264_library()
    if named is None:
        return None, None
    if pin is None:
        return None, "this platform has no pinned codec library"
    if not matches(Path(named), pin.library_size, pin.library_sha256, follow_links=True):
        log.warning("MONOROBOT_OPENH264 names %s, which isn't this platform's pinned codec library", named)
        return None, "the library MONOROBOT_OPENH264 names isn't the pinned one"
    return Choice(library=named, sha256=pin.library_sha256), None


def download_base() -> str | None:
    """None under the sim-only interlock without a test seam: no test reaches the codec's host."""
    seam = switches.openh264_url()
    if seam is not None:
        return seam
    if switches.sim_only():
        return None
    return HOST


def _disk_full(exc: OSError) -> bool:
    return exc.errno in (errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC))


def _open_new(path: Path) -> Any:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        os.fchmod(fd, 0o600)
    except OSError:
        pass
    return os.fdopen(fd, "wb")


def _own_name(folder: Path, name: str, suffix: str = "") -> Path:
    """Two serves on one home never write each other's files."""
    return folder / f".{name}.{os.getpid()}.{secrets.token_hex(4)}{suffix}"


def _unlink(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        pass


def fetch(
    base_url: str, pin: Pin, *, progress: Callable[[int, int | None], None] | None = None,
    timeout: float = DOWNLOAD_TIMEOUT_S, deadline_s: float = DOWNLOAD_DEADLINE_S,
) -> Path:
    """Download ``<base_url><archive>`` into a file of this call's own, capped at its pinned size; return its path.

    ``progress(done, total)`` may raise to cancel; a failure leaves no file. ``deadline_s`` bounds the whole
    download, so a host that trickles cannot hold the job. No redirect is followed from a loopback test seam.
    """
    from monorobot.store.errors import DiskFullError, IntegrityError, NetworkError
    from monorobot.store.http import open_stream

    folder = ensure_private_dir(library_dir())
    archive = _own_name(folder, pin.archive)
    url = base_url.rstrip("/") + "/" + pin.archive
    label = f"the video codec ({pin.archive})"
    deadline = time.monotonic() + deadline_s
    try:
        response = open_stream(url, timeout=timeout, label=label,              # NetworkError when nothing answers
                               follow_redirects=not switches.is_loopback_http(url))
        with response:
            status = getattr(response, "status", None) or response.getcode()
            if status != 200:
                raise NetworkError(f"the codec's host answered {status} for {pin.archive}")
            declared = (response.headers.get("Content-Length") or "").strip()
            if declared.isdigit() and int(declared) != pin.archive_size:
                raise IntegrityError(f"{pin.archive} is {declared} bytes on the host, not {pin.archive_size}")
            done = 0
            read = getattr(response, "read1", None) or response.read     # what has come, not a whole block
            with _open_new(archive) as out:
                while True:
                    if time.monotonic() > deadline:
                        raise NetworkError(f"the download of {pin.archive} took longer than {deadline_s:.0f} s")
                    try:
                        block = read(READ_BLOCK)
                    except (OSError, http.client.HTTPException) as exc:
                        raise NetworkError(f"the download of {pin.archive} stopped: {exc}") from exc
                    if not block:
                        break
                    done += len(block)
                    if done > pin.archive_size:
                        raise IntegrityError(f"{pin.archive} is over its pinned {pin.archive_size} bytes")
                    out.write(block)
                    if progress is not None:
                        progress(done, pin.archive_size)
                out.flush()
                os.fsync(out.fileno())
        if done != pin.archive_size:
            raise NetworkError(f"the download of {pin.archive} stopped at {done} of {pin.archive_size} bytes")
    except OSError as exc:                     # writing the file: a full disk, or a folder that can't be written
        _unlink(archive)
        if _disk_full(exc):
            raise DiskFullError(f"the disk is full: {exc.strerror or exc}") from exc
        raise
    except BaseException:
        _unlink(archive)
        raise
    return archive


def unpack(archive: Path, pin: Pin) -> Path:
    """Check the ``.bz2``, decompress the library beside it, check it, and delete the ``.bz2``.

    Raises ``IntegrityError``. A failure deletes only what this call placed: a library another serve put there stays.
    """
    from monorobot.store.errors import DiskFullError, IntegrityError

    folder = archive.parent
    library = folder / pin.library
    tmp = _own_name(folder, pin.library, ".tmp")
    try:
        if not matches(archive, pin.archive_size, pin.archive_sha256):
            raise IntegrityError(f"{pin.archive} isn't the pinned file")
        digest = hashlib.sha256()
        size = 0
        with open(archive, "rb") as source, bz2.BZ2File(source) as unpacked, _open_new(tmp) as out:
            while True:
                try:
                    block = unpacked.read(READ_BLOCK)
                except (OSError, EOFError, ValueError) as exc:
                    raise IntegrityError(f"{pin.archive} doesn't decompress: {exc}") from exc
                if not block:
                    break
                size += len(block)
                if size > pin.library_size:
                    raise IntegrityError(f"{pin.library} is over its pinned {pin.library_size} bytes")
                digest.update(block)
                out.write(block)
            out.flush()
            os.fsync(out.fileno())
        if (digest.hexdigest(), size) != (pin.library_sha256, pin.library_size):
            raise IntegrityError(f"{pin.library} isn't the pinned library")
        os.chmod(tmp, 0o600)
        os.replace(tmp, library)
    except OSError as exc:
        _unlink(tmp)
        if _disk_full(exc):
            raise DiskFullError(f"the disk is full: {exc.strerror or exc}") from exc
        raise
    except BaseException:
        _unlink(tmp)
        raise
    finally:
        _unlink(archive)
    return library


__all__ = [
    "FAKE",
    "HOST",
    "NAME",
    "NOTICE",
    "PINS",
    "SETTINGS_SCHEMA",
    "VERSION",
    "Choice",
    "Pin",
    "codecs_dir",
    "download_base",
    "env_choice",
    "fetch",
    "installed",
    "library_dir",
    "matches",
    "platform_key",
    "platform_pin",
    "read_enabled",
    "remove",
    "settings_path",
    "sha256_of",
    "unpack",
    "write_settings",
]

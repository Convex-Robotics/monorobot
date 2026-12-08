"""Resumable, optionally parallel file downloads with sha256 verification (stdlib only).

A sidecar ``<dest>.part.json`` records what the partial file is, so a resume never trusts bytes from another
download. The file is hashed once at the end and only then renamed into place: an existing ``dest`` is verified.
"""

from __future__ import annotations

import errno
import http.client
import json
import math
import os
import re
import threading
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Literal

from monorobot.packaging.hashing import sha256_file
from monorobot.paths import ensure_private_dir
from monorobot.store.errors import DiskFullError, IntegrityError, NetworkError, NotFoundError, StoreError
from monorobot.store.http import open_stream

PARALLEL_THRESHOLD = 64 * 1024**2
CHUNK_BYTES = 16 * 1024**2
DEFAULT_WORKERS = 4
READ_BLOCK = 1024 * 1024
RETRIES = 3
DOWNLOAD_TIMEOUT = 60.0
# The ceiling install.py applies to the unpacked bundle: a hostile server can't make us preallocate more.
MAX_DOWNLOAD_BYTES = 8 * 1024**3

Progress = Callable[[int, int | None], None]

_CONTENT_RANGE_RE = re.compile(r"bytes ([0-9]+)-([0-9]+)/([0-9]+|\*)")


@dataclass(frozen=True)
class DownloadResult:
    path: Path
    size: int
    sha256: str
    cached: bool = False
    resumed: bool = False
    parallel: bool = False


class _ServerChanged(StoreError):
    """The server no longer serves the bytes we started with."""


class _Cancelled(StoreError):
    """Another worker failed; stop quietly."""


def _part_path(dest: Path) -> Path:
    return dest.with_name(dest.name + ".part")


def _state_path(dest: Path) -> Path:
    return dest.with_name(dest.name + ".part.json")


def _lock_path(dest: Path) -> Path:
    return dest.with_name(dest.name + ".lock")


def _discard(*paths: Path) -> None:
    for path in paths:
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        except OSError:
            # Windows refuses to unlink a file another thread still holds; the next run's sidecar check resets it.
            pass


def _ascii_int(text: str) -> int | None:
    text = text.strip()
    return int(text) if text.isascii() and text.isdecimal() else None


def _open_private(path: Path, mode: str) -> BinaryIO:
    """Open ``path`` for writing with 0600 permissions regardless of umask."""
    flags = os.O_WRONLY | os.O_CREAT | (os.O_TRUNC if "w" in mode else 0) | (os.O_APPEND if "a" in mode else 0)
    if "+" in mode:
        flags = (flags & ~os.O_WRONLY) | os.O_RDWR
    fd = os.open(path, flags, 0o600)
    try:
        if os.name != "nt" and (os.fstat(fd).st_mode & 0o077):
            os.fchmod(fd, 0o600)
    except OSError:
        pass
    return os.fdopen(fd, mode if "b" in mode else mode + "b")


_DISK_FULL_ERRNOS = frozenset({errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC)})


def _disk_full(exc: BaseException, label: str) -> DiskFullError | None:
    if isinstance(exc, OSError) and exc.errno in _DISK_FULL_ERRNOS:
        return DiskFullError(
            f"the disk filled up while downloading {label} — free some space and run the same command again "
            "(the download picks up where it stopped)"
        )
    return None


def _save_state(state: _State, path: Path, label: str) -> None:
    try:
        state.save(path)
    except OSError as exc:
        full = _disk_full(exc, label)
        if full is not None:
            raise full from exc
        raise


def _http_failure(status: int, url: str) -> StoreError:
    if status == 404:
        return NotFoundError(f"not found: {url}")
    if status in (401, 403):
        return StoreError(f"access denied (HTTP {status}) fetching {url}")
    return StoreError(f"HTTP {status} fetching {url}")


class _Source:
    """The URL to fetch, plus a way to mint a fresh one when it expires.

    Private GitHub assets are served from pre-signed CDN URLs that live a few minutes; a long download outlives
    them. ``label`` is what error messages show, never the signed URL itself.
    """

    def __init__(self, url: str, refresh: Callable[[], str] | None, label: str | None = None) -> None:
        self._url = url
        self._refresh = refresh
        self.label = label or url
        self._lock = threading.Lock()
        self._refreshed_at = 0.0

    @property
    def url(self) -> str:
        with self._lock:
            return self._url

    def refresh(self) -> bool:
        if self._refresh is None:
            return False
        with self._lock:
            if time.monotonic() - self._refreshed_at < 2.0:
                return True
            self._url = self._refresh()
            self._refreshed_at = time.monotonic()
            return True


class _Expired(NetworkError):
    """The download URL stopped working but a fresh one was obtained: retry."""


@dataclass
class _State:
    url: str
    size: int
    etag: str
    mode: Literal["parallel", "sequential"]
    chunk: int = 0
    done: set[int] = field(default_factory=set)

    def save(self, path: Path) -> None:
        payload = {
            "url": self.url, "size": self.size, "etag": self.etag,
            "mode": self.mode, "chunk": self.chunk, "done": sorted(self.done),
        }
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        try:
            tmp.write_text(json.dumps(payload), encoding="utf-8")
            os.replace(tmp, path)
        except BaseException:
            _discard(tmp)
            raise

    @classmethod
    def load(cls, path: Path) -> _State | None:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict):
            return None
        url, size, etag = data.get("url"), data.get("size"), data.get("etag", "")
        mode, chunk, done = data.get("mode"), data.get("chunk", 0), data.get("done", [])
        if not isinstance(url, str) or not isinstance(size, int) or isinstance(size, bool):
            return None
        if not isinstance(etag, str) or mode not in ("parallel", "sequential"):
            return None
        if not isinstance(chunk, int) or isinstance(chunk, bool):
            return None
        if not isinstance(done, list) or not all(isinstance(i, int) and not isinstance(i, bool) for i in done):
            return None
        return cls(url=url, size=size, etag=etag, mode=mode, chunk=chunk, done=set(done))

    def matches(
        self, *, url: str, size: int, etag: str, mode: str, chunk: int | None = None, strict_etag: bool = True,
    ) -> bool:
        if self.url != url or self.size != size or self.mode != mode:
            return False
        # Once the server identifies the content, the sidecar must agree with it. Not for content-addressed
        # downloads: CDNs may rotate ETags, and the final sha256 check catches any mix-up.
        if strict_etag and etag and self.etag != etag:
            return False
        return chunk is None or self.chunk == chunk


class _Lock:
    """Exclusive advisory lock so two processes never share one ``.part``.

    With ``wait`` it polls a non-blocking lock, so Ctrl-C still works while another process holds it.
    """

    POLL_S = 0.5

    def __init__(
        self, path: Path, *, label: str | None = None, wait: bool = False,
        on_wait: Callable[[str], None] | None = None,
    ) -> None:
        self.path = path
        self.label = label or path.name[: -len(".lock")]
        self.wait = wait
        self.on_wait = on_wait
        self._handle: BinaryIO | None = None

    @staticmethod
    def _try(handle: BinaryIO) -> None:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    _BUSY = frozenset({errno.EWOULDBLOCK, errno.EAGAIN, errno.EACCES, getattr(errno, "EDEADLOCK", errno.EAGAIN)})

    def __enter__(self) -> _Lock:
        handle = self.path.open("a+b")
        announced = False
        while True:
            try:
                self._try(handle)
                break
            except OSError as exc:
                if exc.errno not in self._BUSY:
                    # Not contention (e.g. ENOLCK on an NFS home): waiting would never end.
                    handle.close()
                    raise StoreError(f"can't lock {self.path}: {exc.strerror or exc}") from exc
                if not self.wait:
                    handle.close()
                    raise StoreError(
                        f"another monorobot process is already downloading {self.label} — wait for it to finish"
                    ) from exc
                if not announced and self.on_wait is not None:
                    self.on_wait(f"waiting for another monorobot process that is downloading {self.label}")
                announced = True
                try:
                    time.sleep(self.POLL_S)
                except BaseException:
                    handle.close()
                    raise
        self._handle = handle
        return self

    def __exit__(self, *_exc: object) -> None:
        handle, self._handle = self._handle, None
        if handle is None:
            return
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()


def _probe(source: _Source, headers: Mapping[str, str], timeout: float) -> tuple[int | None, bool, str]:
    """Return ``(total_size_or_None, server_supports_ranges, etag)`` with one tiny GET."""
    probe_headers = dict(headers)
    probe_headers["Range"] = "bytes=0-0"
    for attempt in range(2):
        url = source.url
        resp = open_stream(url, headers=probe_headers, timeout=timeout, label=source.label)
        with resp:
            status = resp.status
            etag = str(resp.headers.get("ETag") or "")
            if status == 206:
                total = resp.headers.get("Content-Range", "").rpartition("/")[2]
                return _ascii_int(total), True, etag
            if status == 200:
                return _ascii_int(resp.headers.get("Content-Length") or ""), False, etag
            if status == 416:
                return 0, True, etag
            if status in (401, 403) and attempt == 0 and source.refresh():
                continue
            raise _http_failure(status, source.label)
    raise _http_failure(403, source.label)


def _check_content_range(header: str, *, start: int, size: int, url: str) -> None:
    match = _CONTENT_RANGE_RE.match(header or "")
    if match is None or int(match.group(1)) != start or (match.group(3) != "*" and int(match.group(3)) != size):
        raise _ServerChanged(f"unexpected Content-Range {header!r} from {url} — the file changed on the server")


def _read_range_into(
    source: _Source,
    headers: Mapping[str, str],
    *,
    start: int,
    end: int,
    size: int,
    etag: str,
    handle: BinaryIO,
    timeout: float,
    on_bytes: Callable[[int], None],
    cancel: threading.Event | None,
    if_range: bool = True,
) -> None:
    range_headers = dict(headers)
    range_headers["Range"] = f"bytes={start}-{end}"
    if etag and if_range:
        range_headers["If-Range"] = etag
    url = source.url
    resp = open_stream(url, headers=range_headers, timeout=timeout, label=source.label)
    with resp:
        if resp.status == 200:
            raise _ServerChanged(f"{source.label} changed on the server during download")
        if resp.status in (401, 403) and source.refresh():
            raise _Expired("download link expired — refreshed")
        if resp.status != 206:
            raise _http_failure(resp.status, source.label)
        _check_content_range(resp.headers.get("Content-Range", ""), start=start, size=size, url=source.label)
        remaining = end - start + 1
        handle.seek(start)
        try:
            while remaining > 0:
                if cancel is not None and cancel.is_set():
                    raise _Cancelled("cancelled")
                block = resp.read(min(READ_BLOCK, remaining))
                if not block:
                    raise NetworkError("connection closed before the chunk completed")
                handle.write(block)
                remaining -= len(block)
                on_bytes(len(block))
            handle.flush()
            os.fsync(handle.fileno())
        except (http.client.HTTPException, OSError) as exc:
            full = _disk_full(exc, source.label)
            if full is not None:
                raise full from exc
            raise NetworkError(f"read failed: {exc}") from exc


def _download_parallel(
    source: _Source,
    part: Path,
    state_path: Path,
    *,
    key: str,
    size: int,
    etag: str,
    headers: Mapping[str, str],
    timeout: float,
    workers: int,
    chunk_bytes: int,
    progress: Progress | None,
    content_addressed: bool = False,
) -> bool:
    """Fill ``part`` with ranged chunks. Returns True if some chunks were reused."""
    n_chunks = math.ceil(size / chunk_bytes)
    previous = _State.load(state_path) if part.exists() else None
    reusable = (
        previous is not None
        and previous.matches(
            url=key, size=size, etag=etag, mode="parallel", chunk=chunk_bytes, strict_etag=not content_addressed,
        )
        and part.stat().st_size == size
        and all(0 <= i < n_chunks for i in previous.done)
    )
    if reusable:
        assert previous is not None
        done = set(previous.done)
    else:
        _discard(state_path)
        try:
            with _open_private(part, "wb") as handle:
                handle.truncate(size)
        except OSError as exc:
            full = _disk_full(exc, source.label)
            if full is not None:
                raise full from exc
            raise
        done = set()
    state = _State(url=key, size=size, etag=etag, mode="parallel", chunk=chunk_bytes, done=done)
    _save_state(state, state_path, source.label)
    resumed = bool(done)
    todo = [i for i in range(n_chunks) if i not in done]

    lock = threading.Lock()
    cancel = threading.Event()
    received = [sum(min(chunk_bytes, size - i * chunk_bytes) for i in done)]

    def on_bytes(n: int) -> None:
        with lock:
            received[0] += n
            if progress is not None:
                progress(received[0], size)

    def fetch(index: int) -> None:
        start = index * chunk_bytes
        end = min(size, start + chunk_bytes) - 1
        last: Exception | None = None
        for attempt in range(RETRIES):
            if cancel.is_set():
                return
            written = [0]

            def count(n: int) -> None:
                written[0] += n
                on_bytes(n)

            try:
                # One handle per worker (seek + write): portable, unlike os.pwrite.
                with part.open("r+b") as handle:
                    _read_range_into(
                        source, headers, start=start, end=end, size=size, etag=etag,
                        handle=handle, timeout=timeout, on_bytes=count, cancel=cancel,
                        if_range=not content_addressed,
                    )
                with lock:
                    done.add(index)
                    state.save(state_path)
                return
            except _Cancelled:
                on_bytes(-written[0])
                return
            except (_ServerChanged, DiskFullError):
                on_bytes(-written[0])
                raise
            except (NetworkError, StoreError, OSError) as exc:
                on_bytes(-written[0])
                full = _disk_full(exc, source.label)
                if full is not None:
                    raise full from exc
                last = exc
                if attempt < RETRIES - 1 and not cancel.is_set():
                    time.sleep(0.5 * (2**attempt))
        raise NetworkError(f"chunk {index + 1}/{n_chunks} failed after {RETRIES} attempts: {last}")

    if todo:
        pool = ThreadPoolExecutor(max_workers=max(1, workers))
        futures = [pool.submit(fetch, i) for i in todo]
        try:
            for fut in as_completed(futures):
                fut.result()
        except BaseException:
            cancel.set()
            pool.shutdown(wait=False, cancel_futures=True)
            raise
        pool.shutdown(wait=True)
    # The sidecar stays until download() has hashed and renamed the part, so an interrupt during the hash resumes.
    return resumed


def _download_sequential(
    source: _Source,
    part: Path,
    state_path: Path,
    *,
    key: str,
    size: int | None,
    ranges: bool,
    etag: str,
    headers: Mapping[str, str],
    timeout: float,
    cap: int,
    progress: Progress | None,
    content_addressed: bool = False,
) -> bool:
    """Stream to ``part``, resuming from its current length when the sidecar vouches for it."""
    previous = _State.load(state_path) if part.exists() else None
    existing = part.stat().st_size if part.exists() else 0
    can_reuse = (
        ranges and size is not None and previous is not None
        and previous.matches(url=key, size=size, etag=etag, mode="sequential", strict_etag=not content_addressed)
        and 0 < existing <= size
    )
    if not can_reuse:
        _discard(part, state_path)
        existing = 0
    if size is not None:
        _save_state(_State(url=key, size=size, etag=etag, mode="sequential"), state_path, source.label)
    if can_reuse and existing == size:
        return True

    resumed = False
    last: Exception | None = None
    for attempt in range(RETRIES):
        req_headers = dict(headers)
        resuming = ranges and size is not None and 0 < existing < size
        if resuming:
            req_headers["Range"] = f"bytes={existing}-"
            if etag and not content_addressed:
                req_headers["If-Range"] = etag
        url = source.url
        try:
            resp = open_stream(url, headers=req_headers, timeout=timeout, label=source.label)
            with resp:
                if resp.status == 206 and resuming:
                    assert size is not None
                    _check_content_range(
                        resp.headers.get("Content-Range", ""), start=existing, size=size, url=source.label,
                    )
                    mode, resumed = "ab", True
                elif resp.status in (200, 206):
                    mode, existing, resumed = "wb", 0, False
                elif resp.status in (401, 403) and source.refresh():
                    raise _Expired("download link expired — refreshed")
                else:
                    raise _http_failure(resp.status, source.label)
                with _open_private(part, mode) as handle:
                    while True:
                        block = resp.read(READ_BLOCK)
                        if not block:
                            break
                        handle.write(block)
                        existing += len(block)
                        if existing > cap:
                            raise IntegrityError(f"download exceeded the {cap}-byte limit ({source.label})")
                        if progress is not None:
                            progress(existing, size)
                    handle.flush()
                    os.fsync(handle.fileno())
                # http.client hands back b"" (not an error) when the peer closes a Content-Length body early.
                if size is not None and existing < size:
                    raise NetworkError(f"connection closed after {existing} of {size} bytes")
            return resumed
        except (http.client.HTTPException, OSError) as exc:
            full = _disk_full(exc, source.label)
            if full is not None:
                raise full from exc
            last = NetworkError(f"download interrupted: {exc}")
        except NetworkError as exc:
            last = exc
        existing = part.stat().st_size if (ranges and part.exists()) else 0
        if attempt < RETRIES - 1:
            time.sleep(0.5 * (2**attempt))
    raise last if last is not None else NetworkError(f"download failed: {source.label}")


def download(
    url: str,
    dest: Path,
    *,
    expected_sha256: str | None = None,
    expected_size: int | None = None,
    headers: Mapping[str, str] | None = None,
    timeout: float = DOWNLOAD_TIMEOUT,
    workers: int = DEFAULT_WORKERS,
    parallel_threshold: int = PARALLEL_THRESHOLD,
    chunk_bytes: int = CHUNK_BYTES,
    max_bytes: int | None = None,
    progress: Progress | None = None,
    resume_key: str | None = None,
    refresh_url: Callable[[], str] | None = None,
    label: str | None = None,
    content_addressed: bool = False,
    wait_for_lock: bool = False,
    log: Callable[[str], None] | None = None,
) -> DownloadResult:
    """Fetch ``url`` into ``dest`` and verify it; any mismatch deletes the bytes and raises ``IntegrityError``.

    A ``dest`` that already matches ``expected_sha256`` is returned without touching the network.
    ``resume_key`` names the download in the resume sidecar when ``url`` is transient (a pre-signed link).
    ``label`` names it in messages; the URL is never shown, since it may carry a signature.
    ``content_addressed`` needs ``expected_sha256`` and makes resuming ignore the server's ETag.
    """
    headers = dict(headers or {})
    key = resume_key or url
    shown = label or key
    source = _Source(url, refresh_url, label=shown)
    if content_addressed and not expected_sha256:
        raise ValueError("content_addressed downloads need expected_sha256")
    # Cached packages may be private apps: every directory made here is 0700 and every file 0600.
    ensure_private_dir(dest.parent)
    cap = MAX_DOWNLOAD_BYTES if max_bytes is None else max_bytes
    if expected_size is not None and expected_size > cap:
        raise StoreError(f"{shown} is declared as {expected_size} bytes, above the {cap}-byte limit")

    def cached() -> DownloadResult | None:
        if not dest.is_file():
            return None
        if content_addressed and expected_size is not None and dest.stat().st_size != expected_size:
            # The name vouches for the bytes: a wrong declared size is never a reason to delete the blob.
            return None
        if expected_sha256:
            digest, cached_size = sha256_file(dest)
            if digest == expected_sha256.lower() and (expected_size is None or cached_size == expected_size):
                return DownloadResult(dest, cached_size, digest, cached=True)
        dest.unlink()
        return None

    hit = cached()
    if hit is not None:
        return hit

    part = _part_path(dest)
    state = _state_path(dest)
    with _Lock(_lock_path(dest), label=shown, wait=wait_for_lock, on_wait=log):
        # Another process may have finished this very file while we waited.
        hit = cached()
        if hit is not None:
            return hit
        size, ranges, etag = _probe(source, headers, timeout)
        if expected_size is not None and size is not None and size != expected_size:
            raise IntegrityError(f"server reports {size} bytes but {expected_size} were expected for {shown}")
        if size is not None and size > cap:
            raise StoreError(f"{shown} is {size} bytes, above the {cap}-byte limit")

        parallel = bool(ranges and size is not None and size >= parallel_threshold and workers > 1)
        try:
            if parallel:
                assert size is not None
                resumed = _download_parallel(
                    source, part, state, key=key, size=size, etag=etag, headers=headers, timeout=timeout,
                    workers=workers, chunk_bytes=chunk_bytes, progress=progress,
                    content_addressed=content_addressed,
                )
            else:
                resumed = _download_sequential(
                    source, part, state, key=key, size=size, ranges=ranges, etag=etag, headers=headers,
                    timeout=timeout, cap=cap, progress=progress, content_addressed=content_addressed,
                )

            if log is not None and size is not None and size >= 256 * 1024**2:
                log(f"  verifying {shown}")
            digest, actual_size = sha256_file(part)
            if expected_size is not None and actual_size != expected_size:
                raise IntegrityError(f"downloaded {actual_size} bytes, expected {expected_size} ({shown})")
            if size is not None and actual_size != size:
                raise IntegrityError(f"downloaded {actual_size} bytes, server announced {size} ({shown})")
            if expected_sha256 and digest != expected_sha256.lower():
                raise IntegrityError(
                    f"sha256 mismatch for {shown}\n  expected {expected_sha256.lower()}\n  got      {digest}"
                )
        except _ServerChanged as exc:
            _discard(part, state)
            raise IntegrityError(f"{exc} — run the command again") from exc
        except IntegrityError:
            _discard(part, state)
            raise

        os.replace(part, dest)
        _discard(state)
    return DownloadResult(dest, actual_size, digest, resumed=resumed, parallel=parallel)


__all__ = [
    "CHUNK_BYTES",
    "DEFAULT_WORKERS",
    "MAX_DOWNLOAD_BYTES",
    "PARALLEL_THRESHOLD",
    "DownloadResult",
    "download",
]

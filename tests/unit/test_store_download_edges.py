"""Edge cases for ``monorobot.store.download`` against the local Range server: disk full, Ctrl-C, the lock."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from monorobot.store import download as download_module
from monorobot.store.download import _Lock, download
from monorobot.store.errors import DiskFullError, IntegrityError, StoreError

from .hub_helpers import no_sleep
from .store_helpers import local_server  # noqa: F401 — fixture

KiB = 1024
MiB = 1024 * KiB
CHUNK = 64 * KiB

posix_only = pytest.mark.skipif(os.name == "nt", reason="flock / POSIX file locking")


def _serve(server, name: str, size: int, *, seed: int = 11) -> tuple[str, bytes, str]:
    data = bytes((i * seed + 5) % 251 for i in range(size))
    (server.root / name).write_bytes(data)
    return f"{server.url}/{name}", data, hashlib.sha256(data).hexdigest()


def _chunk_starts(server) -> list[int]:
    """Start offsets of every ranged body request (the 1-byte probe excluded)."""
    with server.lock:
        requests = list(server.requests)
    starts = []
    for _path, headers in requests:
        rng = headers.get("Range")
        if rng and rng != "bytes=0-0":
            starts.append(int(rng.split("=")[1].split("-")[0]))
    return sorted(starts)


def _clear(server) -> None:
    with server.lock:
        server.requests.clear()


def _sidecar(dest: Path) -> dict:
    return json.loads(dest.with_name(dest.name + ".part.json").read_text(encoding="utf-8"))


@pytest.fixture
def pools(monkeypatch) -> list[ThreadPoolExecutor]:
    """Record the worker pools: a failed chunk shuts its pool down with ``wait=False``, so tests join them."""
    created: list[ThreadPoolExecutor] = []

    class RecordingPool(ThreadPoolExecutor):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            created.append(self)

    monkeypatch.setattr(download_module, "ThreadPoolExecutor", RecordingPool)
    yield created
    for pool in created:
        pool.shutdown(wait=True)


def _join_pools(created: list[ThreadPoolExecutor]) -> None:
    for pool in created:
        pool.shutdown(wait=True)


def test_disk_full_in_parallel_mode_stops_at_once_and_resumes(
    local_server, tmp_path: Path, monkeypatch, pools,  # noqa: F811
) -> None:
    url, data, sha = _serve(local_server, "blob.bin", 4 * CHUNK)
    dest = tmp_path / "blob"
    key = f"sha256:{sha}"
    kwargs = dict(
        expected_sha256=sha, expected_size=len(data), resume_key=key, content_addressed=True,
        parallel_threshold=CHUNK, chunk_bytes=CHUNK, workers=2, label="weights/big",
    )
    real_fsync = os.fsync
    calls = [0]
    calls_lock = threading.Lock()

    def fsync(fd: int) -> None:
        with calls_lock:
            calls[0] += 1
            n = calls[0]
        if n == 2:
            raise OSError(errno.ENOSPC, "No space left on device")
        real_fsync(fd)

    monkeypatch.setattr(download_module.os, "fsync", fsync)
    with pytest.raises(DiskFullError, match="disk filled up while downloading weights/big"):
        download(url, dest, **kwargs)
    _join_pools(pools)   # let the other worker finish its in-flight chunk before we look

    # One failing fsync, at most one more from the chunk the other worker had in flight;
    # a retried chunk (3 attempts) would push this past 3.
    assert 2 <= calls[0] <= 3
    part = dest.with_name("blob.part")
    assert part.exists() and dest.with_name("blob.part.json").exists()
    assert not dest.exists()
    state = _sidecar(dest)
    assert state["url"] == key and state["mode"] == "parallel" and state["chunk"] == CHUNK
    done = set(state["done"])
    assert 1 <= len(done) <= 2          # the first fsync's chunk is recorded; the failed one is not
    for index in done:                  # and what is recorded as done really is on disk
        assert part.read_bytes()[index * CHUNK : (index + 1) * CHUNK] == data[index * CHUNK : (index + 1) * CHUNK]

    monkeypatch.setattr(download_module.os, "fsync", real_fsync)
    _clear(local_server)
    result = download(url, dest, **kwargs)
    assert result.resumed is True and result.parallel is True and result.cached is False
    assert dest.read_bytes() == data
    starts = _chunk_starts(local_server)
    assert not {i * CHUNK for i in done} & set(starts)            # completed chunks not fetched again
    assert starts == sorted(i * CHUNK for i in range(4) if i not in done)
    assert not part.exists() and not dest.with_name("blob.part.json").exists()


@pytest.mark.parametrize(
    ("mode", "content_addressed"),
    [("parallel", True), ("parallel", False), ("sequential", True)],
)
def test_ctrl_c_during_final_hash_keeps_resume_state(
    local_server, tmp_path: Path, monkeypatch, mode: str, content_addressed: bool,  # noqa: F811
) -> None:
    url, data, sha = _serve(local_server, "blob.bin", 4 * CHUNK)
    dest = tmp_path / "blob"
    kwargs: dict = dict(expected_sha256=sha, expected_size=len(data), chunk_bytes=CHUNK, workers=2)
    kwargs["parallel_threshold"] = CHUNK if mode == "parallel" else 8 * len(data)
    if content_addressed:
        kwargs.update(resume_key=f"sha256:{sha}", content_addressed=True)
    real_sha256_file = download_module.sha256_file
    hashed: list[Path] = []

    def interrupted(path: Path, **kw):
        hashed.append(path)
        raise KeyboardInterrupt

    monkeypatch.setattr(download_module, "sha256_file", interrupted)
    with pytest.raises(KeyboardInterrupt):
        download(url, dest, **kwargs)
    assert hashed == [dest.with_name("blob.part")]          # interrupted in the final hash, not earlier
    part = dest.with_name("blob.part")
    assert part.stat().st_size == len(data) and not dest.exists()
    state = _sidecar(dest)
    assert state["mode"] == mode
    if mode == "parallel":
        assert sorted(state["done"]) == [0, 1, 2, 3]

    monkeypatch.setattr(download_module, "sha256_file", real_sha256_file)
    _clear(local_server)
    result = download(url, dest, **kwargs)
    assert result.resumed is True and result.parallel is (mode == "parallel")
    assert dest.read_bytes() == data and result.sha256 == sha
    assert _chunk_starts(local_server) == []                 # no body byte fetched again
    with local_server.lock:
        assert [h.get("Range") for _p, h in local_server.requests] == ["bytes=0-0"]   # just the probe
    assert not part.exists() and not dest.with_name("blob.part.json").exists()


def test_small_download_logs_no_verifying_line(local_server, tmp_path: Path) -> None:  # noqa: F811
    url, data, sha = _serve(local_server, "small.bin", 10 * KiB)
    lines: list[str] = []
    result = download(url, tmp_path / "small.bin", expected_sha256=sha, label="weights/small", log=lines.append)
    assert result.sha256 == sha
    assert not [line for line in lines if "verifying" in line]


class _StopAfterLog(Exception):
    pass


@pytest.mark.parametrize(("size", "expect_line"), [(256 * MiB - 1, False), (256 * MiB, True)])
def test_verifying_line_threshold_is_256_mib(
    tmp_path: Path, monkeypatch, size: int, expect_line: bool,
) -> None:
    # Pretend the server announced ``size`` bytes and the chunks are already in;
    # stop in the final hash, right after the line would have been logged.
    monkeypatch.setattr(download_module, "_probe", lambda *_a, **_k: (size, True, '"e"'))
    monkeypatch.setattr(download_module, "_download_parallel", lambda *_a, **_k: False)
    monkeypatch.setattr(download_module, "_download_sequential", lambda *_a, **_k: False)

    def stop(*_a, **_k):
        raise _StopAfterLog

    monkeypatch.setattr(download_module, "sha256_file", stop)
    lines: list[str] = []
    with pytest.raises(_StopAfterLog):
        download("http://127.0.0.1:9/x", tmp_path / "x", label="weights/huge", log=lines.append)
    verifying = [line for line in lines if "verifying" in line]
    assert verifying == (["  verifying weights/huge"] if expect_line else [])


def test_lock_enolck_fails_immediately_without_spinning(tmp_path: Path, monkeypatch) -> None:
    attempts: list = []

    def no_locks(handle) -> None:
        attempts.append(handle)
        if len(attempts) > 5:   # a regression would spin forever; bail out so the test fails instead of hanging
            raise AssertionError("_Lock kept retrying a non-contention error")
        raise OSError(errno.ENOLCK, "No locks available")

    monkeypatch.setattr(_Lock, "_try", staticmethod(no_locks))
    monkeypatch.setattr(_Lock, "POLL_S", 0.01)
    messages: list[str] = []
    started = time.monotonic()
    with pytest.raises(StoreError, match="can't lock") as excinfo:
        with _Lock(tmp_path / "blob.lock", wait=True, on_wait=messages.append):
            pytest.fail("the lock must not be granted")
    assert time.monotonic() - started < 0.5
    assert len(attempts) == 1           # no polling loop
    assert messages == []               # never claimed another process holds it
    assert "No locks available" in str(excinfo.value)
    assert attempts[0].closed           # the lock file handle is not leaked


def test_lock_contention_waits_and_announces_once(tmp_path: Path, monkeypatch) -> None:
    release = threading.Event()
    announced = threading.Event()
    entered = threading.Event()
    attempts = [0]

    def busy_until_released(_handle) -> None:
        attempts[0] += 1
        if not release.is_set():
            raise OSError(errno.EWOULDBLOCK, "Resource temporarily unavailable")

    monkeypatch.setattr(_Lock, "_try", staticmethod(busy_until_released))
    monkeypatch.setattr(_Lock, "POLL_S", 0.01)
    messages: list[str] = []
    errors: list[BaseException] = []

    def on_wait(message: str) -> None:
        messages.append(message)
        announced.set()

    def waiter() -> None:
        try:
            with _Lock(tmp_path / "blob.lock", label="weights/x", wait=True, on_wait=on_wait):
                entered.set()
        except BaseException as exc:  # noqa: BLE001 — surfaced by the assertions below
            errors.append(exc)

    thread = threading.Thread(target=waiter, daemon=True)
    thread.start()
    try:
        assert announced.wait(2), errors
        deadline = time.monotonic() + 2
        while attempts[0] < 5 and time.monotonic() < deadline:
            threading.Event().wait(0.01)
        assert attempts[0] >= 5                 # it keeps polling ...
        assert not entered.is_set()             # ... without being granted the lock
    finally:
        release.set()
    assert entered.wait(2), errors
    thread.join(2)
    assert errors == []
    assert len(messages) == 1                   # announced once, not once per poll
    assert "weights/x" in messages[0] and "waiting for another monorobot process" in messages[0]


@posix_only
def test_ctrl_c_while_waiting_for_the_lock_closes_the_handle(tmp_path: Path, monkeypatch) -> None:
    lock_path = tmp_path / "blob.lock"
    holder = _Lock(lock_path)
    holder.__enter__()
    handles: list = []
    real_try = _Lock._try

    def recording_try(handle) -> None:
        handles.append(handle)
        real_try(handle)

    def interrupted_sleep(_seconds: float) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(_Lock, "_try", staticmethod(recording_try))
    monkeypatch.setattr(download_module, "time", types.SimpleNamespace(sleep=interrupted_sleep,
                                                                         monotonic=time.monotonic))
    messages: list[str] = []
    try:
        with pytest.raises(KeyboardInterrupt):
            with _Lock(lock_path, wait=True, on_wait=messages.append):
                pytest.fail("the lock must not be granted while held")
    finally:
        holder.__exit__(None, None, None)
    assert len(messages) == 1                   # it really was waiting on contention
    assert handles and handles[-1].closed       # Ctrl-C does not leak the lock file handle


_HOLD_LOCK = (
    "import fcntl, sys\n"
    "handle = open(sys.argv[1], 'a+b')\n"
    "fcntl.flock(handle.fileno(), fcntl.LOCK_EX)\n"
    "print('locked', flush=True)\n"
    "sys.stdin.readline()\n"
)


@posix_only
def test_wait_for_lock_held_by_another_process_reuses_its_result(
    local_server, tmp_path: Path, monkeypatch,  # noqa: F811
) -> None:
    url, data, sha = _serve(local_server, "blob.bin", 10 * KiB)
    dest = tmp_path / "cache" / "blob"
    dest.parent.mkdir(parents=True)
    monkeypatch.setattr(_Lock, "POLL_S", 0.02)
    child = subprocess.Popen(
        [sys.executable, "-c", _HOLD_LOCK, str(dest.with_name("blob.lock"))],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    )
    lines: list[str] = []
    waiting = threading.Event()
    results: list = []
    errors: list[BaseException] = []

    def log(line: str) -> None:
        lines.append(line)
        if "waiting for" in line:
            waiting.set()

    def run() -> None:
        try:
            results.append(download(
                url, dest, expected_sha256=sha, expected_size=len(data), resume_key=f"sha256:{sha}",
                content_addressed=True, wait_for_lock=True, label="weights/x", log=log,
            ))
        except BaseException as exc:  # noqa: BLE001 — surfaced by the assertions below
            errors.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    try:
        assert child.stdout is not None and child.stdin is not None
        assert child.stdout.readline().strip() == "locked"
        thread.start()
        assert waiting.wait(5), (lines, errors)
        assert results == [] and errors == []          # still blocked behind the other process
        dest.write_bytes(data)                         # the other process finishes the blob ...
        child.stdin.write("\n")                        # ... and releases its lock
        child.stdin.flush()
        assert child.wait(5) == 0
        thread.join(5)
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(5)
    assert errors == []
    assert results and results[0].cached is True and results[0].sha256 == sha
    assert [line for line in lines if "waiting for" in line] == [
        "waiting for another monorobot process that is downloading weights/x",
    ]
    assert local_server.requests == []                 # never touched the network
    assert dest.read_bytes() == data


def test_content_addressed_blob_survives_a_wrong_declared_size(local_server, tmp_path: Path) -> None:  # noqa: F811
    url, data, sha = _serve(local_server, "blob.bin", 10 * KiB)
    dest = tmp_path / "blob"
    dest.write_bytes(data)
    with pytest.raises(IntegrityError, match=f"server reports {len(data)} bytes but {len(data) + 1} were expected"):
        download(
            url, dest, expected_sha256=sha, expected_size=len(data) + 1,
            resume_key=f"sha256:{sha}", content_addressed=True,
        )
    assert dest.read_bytes() == data                   # the shared blob is not evicted
    with local_server.lock:
        assert [h.get("Range") for _p, h in local_server.requests] == ["bytes=0-0"]   # only the probe
    assert not dest.with_name("blob.part").exists()

    _clear(local_server)
    hit = download(url, dest, expected_sha256=sha, expected_size=len(data), content_addressed=True)
    assert hit.cached is True and local_server.requests == []


def test_content_addressed_short_blob_is_replaced_not_trusted(local_server, tmp_path: Path) -> None:  # noqa: F811
    url, data, sha = _serve(local_server, "blob.bin", 10 * KiB)
    dest = tmp_path / "blob"
    dest.write_bytes(data[:100])                       # truncated by something outside our control
    result = download(
        url, dest, expected_sha256=sha, expected_size=len(data), resume_key=f"sha256:{sha}", content_addressed=True,
    )
    assert result.cached is False and dest.read_bytes() == data


def test_empty_file_downloads_through_the_416_probe(local_server, tmp_path: Path) -> None:  # noqa: F811
    url, _data, sha = _serve(local_server, "empty.bin", 0)
    dest = tmp_path / "empty.bin"
    result = download(url, dest, expected_sha256=sha, expected_size=0)
    assert result.size == 0 and result.sha256 == hashlib.sha256(b"").hexdigest()
    assert dest.is_file() and dest.stat().st_size == 0
    assert not dest.with_name("empty.bin.part.json").exists()


def test_parallel_sidecar_with_out_of_range_chunk_is_not_trusted(local_server, tmp_path: Path) -> None:  # noqa: F811
    url, data, _sha = _serve(local_server, "big.bin", 4 * CHUNK)
    dest = tmp_path / "big.bin"
    dest.with_name("big.bin.part").write_bytes(b"\x00" * len(data))
    etag = '"' + hashlib.sha1(data).hexdigest() + '"'
    dest.with_name("big.bin.part.json").write_text(json.dumps({
        "url": url, "size": len(data), "etag": etag, "mode": "parallel", "chunk": CHUNK, "done": [0, 4],
    }), encoding="utf-8")
    result = download(url, dest, parallel_threshold=CHUNK, chunk_bytes=CHUNK, workers=2)   # no sha to save us
    assert result.resumed is False and dest.read_bytes() == data
    assert _chunk_starts(local_server) == [0, CHUNK, 2 * CHUNK, 3 * CHUNK]


def test_disk_full_while_saving_the_parallel_sidecar_stops_at_once(
    local_server, tmp_path: Path, monkeypatch, pools,  # noqa: F811
) -> None:
    url, data, sha = _serve(local_server, "blob.bin", 4 * CHUNK)
    dest = tmp_path / "blob"
    real_save = download_module._State.save
    saves = [0]

    def save(self, path: Path) -> None:
        saves[0] += 1
        if saves[0] > 1:                 # the initial sidecar fits; the disk is full from then on
            raise OSError(errno.ENOSPC, "No space left on device")
        real_save(self, path)

    monkeypatch.setattr(download_module._State, "save", save)
    monkeypatch.setattr(download_module, "time", types.SimpleNamespace(sleep=no_sleep, monotonic=time.monotonic))
    try:
        with pytest.raises(DiskFullError, match="disk filled up"):
            download(
                url, dest, expected_sha256=sha, resume_key=f"sha256:{sha}", content_addressed=True,
                parallel_threshold=CHUNK, chunk_bytes=CHUNK, workers=2, label="weights/big",
            )
    finally:
        _join_pools(pools)
    starts = _chunk_starts(local_server)
    assert len(starts) == len(set(starts))     # no chunk re-downloaded by a retry loop


def test_disk_full_while_saving_the_sequential_sidecar_is_a_disk_full_error(
    local_server, tmp_path: Path, monkeypatch,  # noqa: F811
) -> None:
    url, _data, sha = _serve(local_server, "blob.bin", 10 * KiB)

    def save(self, path: Path) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(download_module._State, "save", save)
    with pytest.raises(DiskFullError, match="disk filled up while downloading weights/small"):
        download(url, tmp_path / "blob", expected_sha256=sha, label="weights/small")

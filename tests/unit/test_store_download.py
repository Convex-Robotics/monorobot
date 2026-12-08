"""Unit tests for ``monorobot.store.download`` against a local Range-capable server."""

from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path

import pytest

from monorobot.store.download import _Lock, download
from monorobot.store.errors import IntegrityError, NotFoundError, StoreError

from .store_helpers import local_server  # noqa: F401 — fixture

KiB = 1024


def _serve(server, name: str, size: int, *, seed: int = 7) -> tuple[str, bytes, str]:
    data = bytes((i * seed + 13) % 251 for i in range(size))
    (server.root / name).write_bytes(data)
    return f"{server.url}/{name}", data, hashlib.sha256(data).hexdigest()


def _etag(data: bytes) -> str:
    return '"' + hashlib.sha1(data).hexdigest() + '"'


def _write_state(dest: Path, *, url: str, size: int, mode: str, etag: str = "", chunk: int = 0, done=()) -> None:
    dest.with_name(dest.name + ".part.json").write_text(
        json.dumps({"url": url, "size": size, "etag": etag, "mode": mode, "chunk": chunk, "done": list(done)}),
        encoding="utf-8",
    )


def _chunk_starts(server) -> list[int]:
    starts = []
    for _path, headers in server.requests:
        rng = headers.get("Range")
        if rng and rng != "bytes=0-0":
            starts.append(int(rng.split("=")[1].split("-")[0]))
    return sorted(starts)


def test_sequential_download_verifies_sha(local_server, tmp_path: Path) -> None:  # noqa: F811
    url, data, sha = _serve(local_server, "small.bin", 200 * KiB)
    dest = tmp_path / "out" / "small.bin"
    result = download(url, dest, expected_sha256=sha, expected_size=len(data))
    assert dest.read_bytes() == data
    assert (result.size, result.sha256) == (len(data), sha)
    assert (result.cached, result.resumed, result.parallel) == (False, False, False)
    assert not dest.with_name("small.bin.part").exists()
    assert not dest.with_name("small.bin.part.json").exists()


def test_existing_matching_file_is_a_cache_hit(local_server, tmp_path: Path) -> None:  # noqa: F811
    url, data, sha = _serve(local_server, "small.bin", 10 * KiB)
    dest = tmp_path / "small.bin"
    dest.write_bytes(data)
    result = download(url, dest, expected_sha256=sha)
    assert result.cached is True
    assert local_server.requests == []


def test_existing_mismatching_file_is_replaced(local_server, tmp_path: Path) -> None:  # noqa: F811
    url, data, sha = _serve(local_server, "small.bin", 10 * KiB)
    dest = tmp_path / "small.bin"
    dest.write_bytes(b"garbage")
    result = download(url, dest, expected_sha256=sha)
    assert result.cached is False
    assert dest.read_bytes() == data


def test_download_without_expectations_still_returns_hash(local_server, tmp_path: Path) -> None:  # noqa: F811
    url, data, sha = _serve(local_server, "small.bin", 3 * KiB)
    result = download(url, tmp_path / "small.bin")
    assert result.sha256 == sha
    assert result.size == len(data)
    assert os.path.getsize(result.path) == len(data)


def test_sequential_resume_from_partial_with_sidecar(local_server, tmp_path: Path) -> None:  # noqa: F811
    url, data, sha = _serve(local_server, "medium.bin", 300 * KiB)
    dest = tmp_path / "medium.bin"
    half = len(data) // 2
    dest.with_name("medium.bin.part").write_bytes(data[:half])
    _write_state(dest, url=url, size=len(data), mode="sequential", etag=_etag(data))

    result = download(url, dest, expected_sha256=sha)
    assert result.resumed is True
    assert dest.read_bytes() == data
    resume_requests = [h for _p, h in local_server.requests if h.get("Range") == f"bytes={half}-"]
    assert resume_requests and resume_requests[0].get("If-Range") == _etag(data)


def test_sidecar_without_etag_is_not_trusted_once_server_sends_one(local_server, tmp_path: Path) -> None:  # noqa: F811
    url, data, sha = _serve(local_server, "medium.bin", 100 * KiB)
    dest = tmp_path / "medium.bin"
    dest.with_name("medium.bin.part").write_bytes(b"\x00" * len(data))   # planted, "complete"
    _write_state(dest, url=url, size=len(data), mode="sequential", etag="")  # no etag recorded

    result = download(url, dest)  # no sha (GitHub-direct path)
    assert result.resumed is False
    assert result.sha256 == sha
    assert dest.read_bytes() == data


def test_partial_without_sidecar_is_not_trusted(local_server, tmp_path: Path) -> None:  # noqa: F811
    url, data, sha = _serve(local_server, "medium.bin", 100 * KiB)
    dest = tmp_path / "medium.bin"
    dest.with_name("medium.bin.part").write_bytes(b"\x00" * len(data))  # right size, wrong bytes

    result = download(url, dest)  # no sha available (GitHub-direct path)
    assert result.resumed is False
    assert result.sha256 == sha
    assert dest.read_bytes() == data


def test_resume_restarts_when_server_content_changed(local_server, tmp_path: Path) -> None:  # noqa: F811
    url, old, _ = _serve(local_server, "medium.bin", 100 * KiB, seed=3)
    url, new, sha = _serve(local_server, "medium.bin", 100 * KiB, seed=5)
    dest = tmp_path / "medium.bin"
    dest.with_name("medium.bin.part").write_bytes(old[: len(old) // 2])
    _write_state(dest, url=url, size=len(old), mode="sequential", etag=_etag(old))

    result = download(url, dest, expected_sha256=sha)
    assert result.resumed is False  # If-Range mismatched, so the server sent 200 and it restarted
    assert dest.read_bytes() == new


def test_resume_falls_back_to_full_download_without_range_support(local_server, tmp_path: Path) -> None:  # noqa: F811
    local_server.support_ranges = False
    url, data, sha = _serve(local_server, "medium.bin", 100 * KiB)
    dest = tmp_path / "medium.bin"
    dest.with_name("medium.bin.part").write_bytes(data[:1000])
    _write_state(dest, url=url, size=len(data), mode="sequential")

    result = download(url, dest, expected_sha256=sha)
    assert (result.resumed, result.parallel) == (False, False)
    assert dest.read_bytes() == data


def test_sequential_retries_after_a_dropped_connection(local_server, tmp_path: Path) -> None:  # noqa: F811
    url, data, sha = _serve(local_server, "medium.bin", 200 * KiB)
    local_server.truncate_next = 1  # first body is cut in half mid-stream

    result = download(url, tmp_path / "medium.bin", expected_sha256=sha)
    assert (tmp_path / "medium.bin").read_bytes() == data
    assert result.resumed is True  # second attempt resumed from the bytes that did arrive
    assert any(h.get("Range", "").startswith("bytes=") and h["Range"] != "bytes=0-0" for _p, h in local_server.requests)


def test_stale_parallel_part_is_discarded_in_sequential_mode(local_server, tmp_path: Path) -> None:  # noqa: F811
    url, data, sha = _serve(local_server, "medium.bin", 100 * KiB)
    dest = tmp_path / "medium.bin"
    dest.with_name("medium.bin.part").write_bytes(b"\x00" * len(data))  # preallocated by a parallel run
    _write_state(dest, url=url, size=len(data), mode="parallel", chunk=16 * KiB, done=[0, 1])

    result = download(url, dest)  # below threshold: sequential, and no sha to save us
    assert result.sha256 == sha
    assert dest.read_bytes() == data


def test_parallel_download_uses_ranged_chunks(local_server, tmp_path: Path) -> None:  # noqa: F811
    chunk = 64 * KiB
    url, data, sha = _serve(local_server, "big.bin", 5 * chunk + 777)
    dest = tmp_path / "big.bin"
    seen: list[tuple[int, int | None]] = []

    result = download(
        url, dest, expected_sha256=sha, expected_size=len(data),
        parallel_threshold=chunk, chunk_bytes=chunk, workers=3,
        progress=lambda done, total: seen.append((done, total)),
    )
    assert result.parallel is True
    assert dest.read_bytes() == data
    assert _chunk_starts(local_server) == [i * chunk for i in range(6)]
    assert not dest.with_name("big.bin.part.json").exists()
    assert seen and seen[-1] == (len(data), len(data))
    assert all(done <= len(data) for done, _ in seen)
    chunk_headers = [h for _p, h in local_server.requests if h.get("Range", "") not in ("", "bytes=0-0")]
    assert chunk_headers and all(h.get("If-Range") == _etag(data) for h in chunk_headers)


def test_parallel_download_resumes_completed_chunks(local_server, tmp_path: Path) -> None:  # noqa: F811
    chunk = 64 * KiB
    url, data, sha = _serve(local_server, "big.bin", 4 * chunk)
    dest = tmp_path / "big.bin"
    buf = bytearray(len(data))
    buf[0:chunk] = data[0:chunk]
    buf[2 * chunk : 3 * chunk] = data[2 * chunk : 3 * chunk]
    dest.with_name("big.bin.part").write_bytes(bytes(buf))
    _write_state(dest, url=url, size=len(data), mode="parallel", etag=_etag(data), chunk=chunk, done=[0, 2])

    result = download(url, dest, expected_sha256=sha, parallel_threshold=chunk, chunk_bytes=chunk, workers=2)
    assert result.parallel is True and result.resumed is True
    assert dest.read_bytes() == data
    assert _chunk_starts(local_server) == [chunk, 3 * chunk]


def test_parallel_state_with_different_chunk_size_is_ignored(local_server, tmp_path: Path) -> None:  # noqa: F811
    chunk = 64 * KiB
    url, data, sha = _serve(local_server, "big.bin", 4 * chunk)
    dest = tmp_path / "big.bin"
    dest.with_name("big.bin.part").write_bytes(b"\x00" * len(data))
    # Chunks "0 and 1 done" under a 32 KiB scheme would alias different byte ranges now.
    _write_state(dest, url=url, size=len(data), mode="parallel", chunk=32 * KiB, done=[0, 1])

    result = download(url, dest, parallel_threshold=chunk, chunk_bytes=chunk, workers=2)  # no sha
    assert result.resumed is False
    assert result.sha256 == sha
    assert _chunk_starts(local_server) == [0, chunk, 2 * chunk, 3 * chunk]


def test_corrupt_state_file_is_ignored(local_server, tmp_path: Path) -> None:  # noqa: F811
    chunk = 64 * KiB
    url, data, sha = _serve(local_server, "big.bin", 2 * chunk)
    dest = tmp_path / "big.bin"
    dest.with_name("big.bin.part").write_bytes(b"\x00" * len(data))
    dest.with_name("big.bin.part.json").write_text("{not json", encoding="utf-8")

    result = download(url, dest, expected_sha256=sha, parallel_threshold=chunk, chunk_bytes=chunk, workers=2)
    assert result.resumed is False
    assert dest.read_bytes() == data


def test_parallel_download_retries_transient_chunk_failures(local_server, tmp_path: Path) -> None:  # noqa: F811
    chunk = 64 * KiB
    url, data, sha = _serve(local_server, "big.bin", 3 * chunk)
    local_server.fail_chunks_next = 2
    seen: list[int] = []

    result = download(
        url, tmp_path / "big.bin", expected_sha256=sha,
        parallel_threshold=chunk, chunk_bytes=chunk, workers=2,
        progress=lambda done, _total: seen.append(done),
    )
    assert result.parallel is True
    assert (tmp_path / "big.bin").read_bytes() == data
    assert len(_chunk_starts(local_server)) == 5  # 3 chunks + 2 retried
    assert max(seen) <= len(data)


def test_single_worker_forces_sequential_even_for_big_files(local_server, tmp_path: Path) -> None:  # noqa: F811
    chunk = 64 * KiB
    url, data, sha = _serve(local_server, "big.bin", 3 * chunk)
    result = download(
        url, tmp_path / "big.bin", expected_sha256=sha, parallel_threshold=chunk, chunk_bytes=chunk, workers=1,
    )
    assert result.parallel is False
    assert (tmp_path / "big.bin").read_bytes() == data


def test_sha_mismatch_removes_partial_and_raises(local_server, tmp_path: Path) -> None:  # noqa: F811
    url, _data, _sha = _serve(local_server, "small.bin", 10 * KiB)
    dest = tmp_path / "small.bin"
    with pytest.raises(IntegrityError, match="sha256 mismatch"):
        download(url, dest, expected_sha256="0" * 64)
    assert not dest.exists()
    assert not dest.with_name("small.bin.part").exists()
    assert not dest.with_name("small.bin.part.json").exists()


def test_size_mismatch_detected_before_download(local_server, tmp_path: Path) -> None:  # noqa: F811
    url, data, sha = _serve(local_server, "small.bin", 10 * KiB)
    with pytest.raises(IntegrityError, match="but 10241 were expected"):
        download(url, tmp_path / "x.bin", expected_sha256=sha, expected_size=len(data) + 1)
    assert len(local_server.requests) == 1  # just the probe


def test_server_size_above_cap_is_refused_before_any_write(local_server, tmp_path: Path) -> None:  # noqa: F811
    url, _data, _sha = _serve(local_server, "small.bin", 10 * KiB)
    with pytest.raises(StoreError, match="above the"):
        download(url, tmp_path / "x.bin", max_bytes=1 * KiB)
    assert not (tmp_path / "x.bin.part").exists()


def test_declared_size_above_cap_is_refused_without_network(local_server, tmp_path: Path) -> None:  # noqa: F811
    url, _data, _sha = _serve(local_server, "small.bin", 10 * KiB)
    with pytest.raises(StoreError, match="above the"):
        download(url, tmp_path / "x.bin", expected_size=2 * KiB, max_bytes=1 * KiB)
    assert local_server.requests == []


def test_streaming_past_cap_is_cut_off(local_server, tmp_path: Path) -> None:  # noqa: F811
    local_server.support_ranges = False
    url, data, _sha = _serve(local_server, "small.bin", 10 * KiB)
    # A cap below the file size with no declared size or sha: the sequential loop's own guard must trip.
    with pytest.raises(StoreError, match="above the|exceeded"):
        download(url, tmp_path / "x.bin", max_bytes=len(data) - 1)


def test_missing_file_is_not_found(local_server, tmp_path: Path) -> None:  # noqa: F811
    with pytest.raises(NotFoundError):
        download(f"{local_server.url}/nope.bin", tmp_path / "nope.bin")


def test_concurrent_download_of_same_destination_is_refused(local_server, tmp_path: Path) -> None:  # noqa: F811
    url, _data, _sha = _serve(local_server, "small.bin", 10 * KiB)
    dest = tmp_path / "small.bin"
    dest.parent.mkdir(parents=True, exist_ok=True)
    holder = _Lock(dest.with_name("small.bin.lock"))
    holder.__enter__()
    try:
        errors: list[Exception] = []

        def other() -> None:
            try:
                with _Lock(dest.with_name("small.bin.lock")):
                    pass
            except StoreError as exc:
                errors.append(exc)

        thread = threading.Thread(target=other)
        thread.start()
        thread.join(5)
        if os.name == "nt":
            assert errors and "already downloading" in str(errors[0])
        else:
            # flock() is per open file description, so a second handle in the same process contends like a
            # second `monorobot pull` would.
            assert errors and "already downloading" in str(errors[0])
    finally:
        holder.__exit__(None, None, None)
    download(url, dest)
    assert dest.is_file()


def test_refresh_url_recovers_when_the_link_is_already_dead(local_server, tmp_path: Path) -> None:  # noqa: F811
    chunk = 64 * KiB
    url, data, sha = _serve(local_server, "big.bin", 3 * chunk)
    local_server.forbid_queries = {"sig=1"}
    fresh = iter([f"{url}?sig=2", f"{url}?sig=3"])

    result = download(
        f"{url}?sig=1", tmp_path / "big.bin", expected_sha256=sha,
        parallel_threshold=chunk, chunk_bytes=chunk, workers=2,
        resume_key=url, refresh_url=lambda: next(fresh),
    )
    assert result.parallel is True
    assert (tmp_path / "big.bin").read_bytes() == data
    assert any(p.endswith("?sig=2") for p, _h in local_server.requests)


def test_refresh_url_recovers_when_the_link_expires_mid_download(local_server, tmp_path: Path) -> None:  # noqa: F811
    chunk = 64 * KiB
    url, data, sha = _serve(local_server, "big.bin", 4 * chunk)
    local_server.expire_query, local_server.expire_after = "sig=1", 2   # probe + first chunk succeed, then 403
    fresh = iter([f"{url}?sig=2"])

    download(
        f"{url}?sig=1", tmp_path / "big.bin", expected_sha256=sha,
        parallel_threshold=chunk, chunk_bytes=chunk, workers=2,
        resume_key=url, refresh_url=lambda: next(fresh),
    )
    assert (tmp_path / "big.bin").read_bytes() == data
    assert any(p.endswith("?sig=2") for p, _h in local_server.requests)


def test_expired_link_without_a_refresher_fails_cleanly(local_server, tmp_path: Path) -> None:  # noqa: F811
    url, _data, _sha = _serve(local_server, "small.bin", 10 * KiB)
    local_server.forbid_queries = {"sig=1"}
    with pytest.raises(StoreError, match="access denied"):
        download(f"{url}?sig=1", tmp_path / "small.bin")


def test_resume_key_survives_rotating_links(local_server, tmp_path: Path) -> None:  # noqa: F811
    url, data, sha = _serve(local_server, "medium.bin", 300 * KiB)
    dest = tmp_path / "medium.bin"
    half = len(data) // 2
    dest.with_name("medium.bin.part").write_bytes(data[:half])
    _write_state(dest, url=url, size=len(data), mode="sequential", etag=_etag(data))  # keyed by the stable URL

    result = download(f"{url}?sig=42", dest, expected_sha256=sha, resume_key=url)
    assert result.resumed is True
    assert dest.read_bytes() == data


def test_content_addressed_resume_ignores_a_rotating_etag(local_server, tmp_path: Path) -> None:  # noqa: F811
    # CDNs in front of content-addressed storage may rotate the ETag between
    # signed links; the key already names the bytes, so the part is reused.
    url, data, sha = _serve(local_server, "blob.bin", 300 * KiB)
    dest = tmp_path / "blob"
    dest.with_name("blob.part").write_bytes(data[: len(data) // 2])
    _write_state(dest, url=f"sha256:{sha}", size=len(data), mode="sequential", etag='"some-older-etag"')

    result = download(
        url, dest, expected_sha256=sha, expected_size=len(data), resume_key=f"sha256:{sha}", content_addressed=True,
    )
    assert result.resumed is True and dest.read_bytes() == data
    assert all("If-Range" not in headers for _path, headers in local_server.requests)


def test_content_addressed_parallel_resume_ignores_etag(local_server, tmp_path: Path) -> None:  # noqa: F811
    chunk = 64 * KiB
    url, data, sha = _serve(local_server, "blob.bin", 4 * chunk)
    dest = tmp_path / "blob"
    part = bytearray(len(data))
    part[:chunk] = data[:chunk]
    dest.with_name("blob.part").write_bytes(bytes(part))
    _write_state(
        dest, url=f"sha256:{sha}", size=len(data), mode="parallel", etag='"rotated"', chunk=chunk, done=[0],
    )
    result = download(
        url, dest, expected_sha256=sha, resume_key=f"sha256:{sha}", content_addressed=True,
        parallel_threshold=chunk, chunk_bytes=chunk, workers=2,
    )
    assert result.resumed is True and result.parallel is True and dest.read_bytes() == data
    assert 0 not in _chunk_starts(local_server)


def test_content_addressed_requires_a_hash(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="expected_sha256"):
        download("http://127.0.0.1:9/x", tmp_path / "x", content_addressed=True)


def test_wait_for_lock_reuses_what_the_other_process_downloaded(local_server, tmp_path: Path) -> None:  # noqa: F811
    url, data, sha = _serve(local_server, "blob.bin", 10 * KiB)
    dest = tmp_path / "blob"
    dest.parent.mkdir(parents=True, exist_ok=True)
    holder = _Lock(dest.with_name("blob.lock"))
    holder.__enter__()
    messages: list[str] = []
    results: list = []

    def other() -> None:
        results.append(
            download(url, dest, expected_sha256=sha, wait_for_lock=True, label="weights/x", log=messages.append),
        )

    thread = threading.Thread(target=other)
    thread.start()
    try:
        deadline = 50
        while not messages and deadline:
            threading.Event().wait(0.05)
            deadline -= 1
        assert messages and "weights/x" in messages[0]
        dest.write_bytes(data)              # the "other process" finishes the file
    finally:
        holder.__exit__(None, None, None)
    thread.join(5)
    assert results and results[0].cached is True
    assert local_server.requests == []   # never touched the network


def test_disk_full_stops_at_once_and_keeps_the_part(local_server, tmp_path: Path, monkeypatch) -> None:  # noqa: F811
    import errno

    from monorobot.store import download as download_module
    from monorobot.store.errors import DiskFullError

    url, data, sha = _serve(local_server, "blob.bin", 300 * KiB)
    dest = tmp_path / "blob"
    real_fsync = os.fsync
    calls = [0]

    def fsync(fd: int) -> None:
        calls[0] += 1
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(download_module.os, "fsync", fsync)
    with pytest.raises(DiskFullError, match="disk filled up while downloading weights/big"):
        download(url, dest, expected_sha256=sha, label="weights/big")
    assert calls[0] == 1                                  # no retries
    assert dest.with_name("blob.part").exists()           # kept for the re-run
    monkeypatch.setattr(download_module.os, "fsync", real_fsync)


def test_errors_never_show_a_signed_url(local_server, tmp_path: Path) -> None:  # noqa: F811
    signed = "http://127.0.0.1:9/blob?Signature=SECRET&Expires=1"   # closed port: a transport error
    with pytest.raises(StoreError) as excinfo:
        download(signed, tmp_path / "blob", label="weights/policy.pt")
    assert "SECRET" not in str(excinfo.value) and "weights/policy.pt" in str(excinfo.value)

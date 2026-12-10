"""Comparing a project with an unlisted release by building it again at the released build time."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from monorobot.packaging.manifest import Manifest
from monorobot.store import push as push_mod
from monorobot.store.peek import PeekError

ASSET: dict[str, Any] = {
    "name": "desk-lamp-0.1.0.mrbot",
    "browser_download_url": "https://example.invalid/desk-lamp-0.1.0.mrbot",
    "digest": "sha256:" + "a" * 64,
}


class _Released:
    def __init__(self, created: str) -> None:
        self.created = created


def _peek(created: str):
    return lambda _url: _Released(created)


def test_a_release_that_cant_be_read_says_why(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A network fault must leave a reason in the log, not only the 'raise the version' refusal."""

    def boom(_url: str) -> Manifest:
        raise PeekError("cannot reach https://example.invalid/desk-lamp-0.1.0.mrbot: timed out")

    monkeypatch.setattr(push_mod, "manifest_from_prefix", boom)
    lines: list[str] = []
    assert push_mod._sha_rebuilt_as_released(tmp_path, ASSET, publisher="wizard", log=lines.append) is None
    assert len(lines) == 1 and "timed out" in lines[0], lines


@pytest.mark.parametrize("created", ["not a time", "9999-12-31T23:59:59+00:00"])
def test_a_build_time_that_cant_be_used_says_why(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, created: str,
) -> None:
    monkeypatch.setattr(push_mod, "manifest_from_prefix", _peek(created))
    built: list[Path] = []
    monkeypatch.setattr(push_mod, "build_mrbot", lambda *a, **k: built.append(a[0]))
    lines: list[str] = []
    assert push_mod._sha_rebuilt_as_released(tmp_path, ASSET, publisher="wizard", log=lines.append) is None
    assert built == []
    assert lines and "compared" in lines[-1], lines


def test_a_rebuild_that_hits_a_disk_error_falls_back_to_the_refusal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """A full temp volume is an OSError: it ends in the refusal, with the reason, instead of escaping push."""
    monkeypatch.setattr(push_mod, "manifest_from_prefix", _peek("2026-12-01T10:00:00+00:00"))

    def full(*_a: Any, **_k: Any) -> Path:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(push_mod, "build_mrbot", full)
    lines: list[str] = []
    assert push_mod._sha_rebuilt_as_released(tmp_path, ASSET, publisher="wizard", log=lines.append) is None
    assert "No space left on device" in lines[-1], lines


def test_the_rebuild_gets_the_released_build_time(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(push_mod, "manifest_from_prefix", _peek("2026-12-01T10:00:00+00:00"))
    seen: dict[str, Any] = {}

    def build(source: Path, *, out_dir: Path, author_handle: str, build_time: int) -> Path:
        seen.update(source=source, author=author_handle, stamp=build_time)
        out = out_dir / "x.mrbot"
        out.write_bytes(b"same")
        return out

    monkeypatch.setattr(push_mod, "build_mrbot", build)
    sha = push_mod._sha_rebuilt_as_released(tmp_path, ASSET, publisher="wizard", log=lambda _m: None)
    assert sha is not None and len(sha) == 64
    stamp = int(datetime(2026, 12, 1, 10, tzinfo=UTC).timestamp())
    assert seen == {"source": tmp_path, "author": "wizard", "stamp": stamp}


@pytest.mark.parametrize("digest", [None, "", "md5:abc"])
def test_no_sha256_digest_to_compare_with_skips_the_rebuild(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, digest: str | None,
) -> None:
    calls: list[Any] = []
    monkeypatch.setattr(push_mod, "_sha_rebuilt_as_released", lambda *a, **k: calls.append(a) or "a" * 64)
    asset = {**ASSET, "digest": digest}
    assert push_mod._rebuilt_matches(asset, tmp_path, publisher="wizard", log=lambda _m: None) is False
    assert calls == []


def test_no_folder_skips_the_rebuild(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[Any] = []
    monkeypatch.setattr(push_mod, "_sha_rebuilt_as_released", lambda *a, **k: calls.append(a) or "a" * 64)
    assert push_mod._rebuilt_matches(ASSET, None, publisher="wizard", log=lambda _m: None) is False
    assert calls == []


def test_a_rebuild_with_the_released_bytes_matches(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(push_mod, "_sha_rebuilt_as_released", lambda *a, **k: "A" * 64)
    assert push_mod._rebuilt_matches(ASSET, tmp_path, publisher="wizard", log=lambda _m: None) is True
    monkeypatch.setattr(push_mod, "_sha_rebuilt_as_released", lambda *a, **k: "b" * 64)
    assert push_mod._rebuilt_matches(ASSET, tmp_path, publisher="wizard", log=lambda _m: None) is False

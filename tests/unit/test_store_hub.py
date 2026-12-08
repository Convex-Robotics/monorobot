"""Unit tests for ``monorobot.store.hub`` against a two-origin fake Hub."""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from monorobot.packaging.manifest import WeightEntry
from monorobot.packaging.remote import HFRef, parse_reference
from monorobot.store import hub
from monorobot.store.errors import HubError, IntegrityError

from .hub_helpers import fake_hub, git_sha1, no_sleep  # noqa: F401 — fixture

DATA = bytes(range(256)) * 400          # 100 KiB "model"


def _ref(text: str) -> HFRef:
    return parse_reference(text)


def _entry(fake, repo: str = "acme/pick", path: str = "model.safetensors", data: bytes = DATA, **kw) -> WeightEntry:
    sha, commit = fake.add_file(repo, path, data, **kw)
    ref = HFRef("model", repo, commit, path)
    return WeightEntry(path=f"weights/{path}", size=len(data), sha256=sha, url=ref.url)


def _token(value: str = "hf_test") -> hub.Token:
    return hub.Token(value, "HF_TOKEN")


def test_endpoint_defaults_and_validation(monkeypatch) -> None:
    monkeypatch.delenv("HF_ENDPOINT")
    assert hub.endpoint() == "https://huggingface.co"
    monkeypatch.setenv("HF_ENDPOINT", "https://hf-mirror.example/")
    assert hub.endpoint() == "https://hf-mirror.example"
    for bad in ("file:///etc", "ftp://x", "https://user@host", "https://host/?q=1", "not a url"):
        monkeypatch.setenv("HF_ENDPOINT", bad)
        with pytest.raises(HubError, match="HF_ENDPOINT must be"):
            hub.endpoint()


def test_token_lookup_order(monkeypatch, tmp_path: Path) -> None:
    assert hub.find_token() is None
    token_file = tmp_path / ".hf" / "token"
    token_file.parent.mkdir(parents=True, exist_ok=True)
    token_file.write_text("hf_fromfile\n")
    assert hub.find_token().value == "hf_fromfile"
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "hf_legacy")
    assert hub.find_token().value == "hf_legacy"
    monkeypatch.setenv("HF_TOKEN", "hf_env")
    found = hub.find_token()
    assert (found.value, found.source) == ("hf_env", "HF_TOKEN")
    assert "hf_env" not in repr(found)
    monkeypatch.delenv("HF_TOKEN")
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN")
    monkeypatch.setenv("HF_TOKEN_PATH", str(tmp_path / "elsewhere"))
    assert hub.find_token() is None                 # HF_TOKEN_PATH wins over HF_HOME


def test_xdg_cache_home_is_honoured(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("HF_HOME")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    (tmp_path / "xdg" / "huggingface").mkdir(parents=True)
    (tmp_path / "xdg" / "huggingface" / "token").write_text("hf_xdg")
    assert hub.find_token().value == "hf_xdg"


def test_malformed_token_is_refused_without_echoing_it(monkeypatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_SECRET\nX-Injected: 1")
    with pytest.raises(HubError) as excinfo:
        hub.find_token()
    assert "malformed" in str(excinfo.value) and "SECRET" not in str(excinfo.value)


@pytest.mark.parametrize("value", ["1", "true", "YES"])
def test_offline_flag(monkeypatch, value: str) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", value)
    assert hub.offline() is True


def test_resolve_pins_the_commit_and_reads_the_sha256(fake_hub) -> None:  # noqa: F811
    sha, commit = fake_hub.add_file("acme/pick", "sub dir/model+v1.safetensors", DATA)
    res = hub.resolve(_ref("hf://acme/pick/sub dir/model+v1.safetensors"), sleep=no_sleep)
    assert (res.commit, res.sha256, res.size) == (commit, sha, len(DATA))
    assert res.ref == HFRef("model", "acme/pick", commit, "sub dir/model+v1.safetensors")
    assert res.download_url.startswith(fake_hub.cdn.url) and not res.direct
    method, path, _headers = fake_hub.requests[0]
    assert (method, path) == ("HEAD", "/acme/pick/resolve/main/sub%20dir/model%2Bv1.safetensors")


def test_resolve_quotes_a_slashed_revision_as_one_segment(fake_hub) -> None:  # noqa: F811
    _sha, commit = fake_hub.add_file("acme/pick", "m.pt", DATA, rev="refs/pr/3")
    res = hub.resolve(_ref("hf://acme/pick@refs/pr/3/m.pt"), sleep=no_sleep)
    assert res.commit == commit
    assert fake_hub.requests[0][1] == "/acme/pick/resolve/refs%2Fpr%2F3/m.pt"


def test_resolve_datasets(fake_hub) -> None:  # noqa: F811
    sha, _commit = fake_hub.add_file("acme/demos", "x.bin", DATA, repo_type="dataset")
    res = hub.resolve(_ref("hf://datasets/acme/demos/x.bin"), sleep=no_sleep)
    assert res.sha256 == sha and res.ref.repo_type == "dataset"


def test_weak_and_quoted_linked_etags_are_normalized(fake_hub) -> None:  # noqa: F811
    fake_hub.weak_etag = True
    sha, _ = fake_hub.add_file("acme/pick", "m.pt", DATA)
    assert hub.resolve(_ref("hf://acme/pick/m.pt"), sleep=no_sleep).sha256 == sha


def test_no_linked_etag_on_a_redirect_means_no_sha256(fake_hub) -> None:  # noqa: F811
    fake_hub.drop_linked_etag = True
    fake_hub.add_file("acme/pick", "m.pt", DATA)
    res = hub.resolve(_ref("hf://acme/pick/m.pt"), sleep=no_sleep)
    assert res.sha256 is None and res.git_sha1 is None and res.size == len(DATA)   # never the redirect's own length


def test_small_git_files_report_their_git_sha1(fake_hub) -> None:  # noqa: F811
    small = b'{"hidden": 512}'
    fake_hub.add_file("acme/pick", "config.json", small, lfs=False)
    res = hub.resolve(_ref("hf://acme/pick/config.json"), sleep=no_sleep)
    assert res.sha256 is None and res.git_sha1 == git_sha1(small) and res.direct is True


def test_renamed_repo_is_followed_and_pinned_under_its_new_name(fake_hub) -> None:  # noqa: F811
    sha, commit = fake_hub.add_file("acme/old-name", "m.pt", DATA)
    fake_hub.rename("acme/old-name", "acme/new-name")
    res = hub.resolve(_ref("hf://acme/old-name/m.pt"), sleep=no_sleep)
    assert res.sha256 == sha and res.renamed_from == "acme/old-name"
    assert res.ref.url.startswith("https://huggingface.co/acme/new-name/resolve/" + commit)


def test_metadata_on_an_intermediate_same_origin_hop(fake_hub) -> None:  # noqa: F811
    fake_hub.metadata_hop = True
    sha, commit = fake_hub.add_file("acme/pick", "m.pt", DATA)
    res = hub.resolve(_ref("hf://acme/pick/m.pt"), sleep=no_sleep)
    assert (res.sha256, res.commit) == (sha, commit)
    assert res.download_url.startswith(fake_hub.cdn.url)


def test_mirror_answering_head_directly(fake_hub) -> None:  # noqa: F811
    fake_hub.head_direct_200 = True
    sha, _ = fake_hub.add_file("acme/pick", "m.pt", DATA)
    res = hub.resolve(_ref("hf://acme/pick/m.pt"), sleep=no_sleep)
    assert res.direct is True and res.sha256 == sha and res.download_url.startswith(fake_hub.url)


def test_redirect_loops_are_bounded(fake_hub) -> None:  # noqa: F811
    fake_hub.loop = True
    with pytest.raises(HubError, match="too many redirects"):
        hub.resolve(_ref("hf://acme/pick/m.pt"), sleep=no_sleep)
    assert len(fake_hub.requests) == hub.MAX_HOPS + 1


def test_rate_limits_and_server_errors_are_retried(fake_hub) -> None:  # noqa: F811
    sha, _ = fake_hub.add_file("acme/pick", "m.pt", DATA)
    fake_hub.inject = [429, 503]
    waits: list[float] = []
    assert hub.resolve(_ref("hf://acme/pick/m.pt"), sleep=waits.append).sha256 == sha
    assert len(waits) == 2
    fake_hub.inject = [503, 503, 503]
    with pytest.raises(HubError, match="having trouble") as excinfo:
        hub.resolve(_ref("hf://acme/pick/m.pt"), sleep=no_sleep)
    assert excinfo.value.code == "Unavailable"


def test_unreachable_hub(monkeypatch) -> None:
    with pytest.raises(HubError, match="can't reach Hugging Face") as excinfo:
        hub.resolve(_ref("hf://acme/pick/m.pt"), sleep=no_sleep)        # conftest points HF_ENDPOINT at a closed port
    assert excinfo.value.code == "Offline"


def test_private_repo_anonymous_vs_with_token(fake_hub) -> None:  # noqa: F811
    sha, _ = fake_hub.add_file("acme/secret", "m.pt", DATA, private=True)
    with pytest.raises(HubError, match="no public model repo acme/secret.*hf auth login") as excinfo:
        hub.resolve(_ref("hf://acme/secret/m.pt"), sleep=no_sleep)
    assert excinfo.value.code == "RepoNotFound"
    assert hub.resolve(_ref("hf://acme/secret/m.pt"), token=_token(), sleep=no_sleep).sha256 == sha
    with pytest.raises(HubError, match="rejected the token from HF_TOKEN") as excinfo:
        hub.resolve(_ref("hf://acme/secret/m.pt"), token=_token("hf_stale"), sleep=no_sleep)
    assert excinfo.value.code == "TokenRejected"


def test_a_stale_token_does_not_break_public_files(fake_hub) -> None:  # noqa: F811
    sha, _ = fake_hub.add_file("acme/pick", "m.pt", DATA)
    assert hub.resolve(_ref("hf://acme/pick/m.pt"), token=_token("hf_stale"), sleep=no_sleep).sha256 == sha


def test_gated_missing_file_and_missing_revision(fake_hub) -> None:  # noqa: F811
    fake_hub.add_file("acme/gated", "m.pt", DATA, gated=True)
    fake_hub.add_file("acme/pick", "m.pt", DATA)
    cases = [
        ("hf://acme/gated/m.pt", "is gated on Hugging Face", "GatedRepo"),
        ("hf://acme/pick/nope.pt", "has no file nope.pt at main", "EntryNotFound"),
        ("hf://acme/pick@v9/m.pt", "no branch, tag or commit named v9", "RevisionNotFound"),
        ("hf://acme/missing/m.pt", "no public model repo acme/missing.*hf://datasets/", "RepoNotFound"),
        (f"hf://acme/pick@{'0' * 40}/m.pt", "has no file m.pt at 0000000", "EntryNotFound"),
    ]
    for text, message, code in cases:
        with pytest.raises(HubError, match=message) as excinfo:
            hub.resolve(_ref(text), sleep=no_sleep)
        assert excinfo.value.code == code, text


def test_token_is_only_sent_to_the_hub_origin(fake_hub) -> None:  # noqa: F811
    entry = _entry(fake_hub, private=True)
    fake_hub.metadata_hop = True
    hub.fetch_weight(entry, fake_hub.cdn.root.parent / "cache", token=_token(), sleep=no_sleep)
    assert all(h.get("Authorization") == "Bearer hf_test" for _m, _p, h in fake_hub.requests)
    assert fake_hub.cdn.requests and all("Authorization" not in h for _p, h in fake_hub.cdn.requests)


def test_anonymous_resolution_never_sends_the_token(fake_hub) -> None:  # noqa: F811
    fake_hub.add_file("acme/pick", "m.pt", DATA)
    hub.resolve(_ref("hf://acme/pick/m.pt"), token=_token(), anonymous=True, sleep=no_sleep)
    assert all("Authorization" not in h for _m, _p, h in fake_hub.requests)


def test_fetch_weight_downloads_into_the_content_addressed_cache(fake_hub, tmp_path: Path) -> None:  # noqa: F811
    entry = _entry(fake_hub)
    result = hub.fetch_weight(entry, tmp_path / "cache", sleep=no_sleep)
    blob = tmp_path / "cache" / "weights" / entry.sha256
    assert result.path == blob and blob.read_bytes() == DATA and result.sha256 == entry.sha256
    if os.name != "nt":
        assert stat.S_IMODE(blob.stat().st_mode) == 0o444
    assert hub.cached_blob(entry, tmp_path / "cache") == blob


def test_fetch_weight_fails_fast_when_the_hub_serves_other_bytes(fake_hub, tmp_path: Path) -> None:  # noqa: F811
    entry = _entry(fake_hub)
    lying = WeightEntry(path=entry.path, size=entry.size, sha256="f" * 64, url=entry.url)
    with pytest.raises(IntegrityError, match="different file for weights/model.safetensors"):
        hub.fetch_weight(lying, tmp_path / "cache", sleep=no_sleep)
    assert fake_hub.cdn.requests == []            # refused before a single byte


def test_fetch_weight_survives_an_expiring_signed_link(fake_hub, tmp_path: Path) -> None:  # noqa: F811
    entry = _entry(fake_hub)
    # The first signed link answers the size probe, then expires (403) before the body.
    fake_hub.cdn.expire_query, fake_hub.cdn.expire_after = "sig=1&Signature=SECRET1", 1
    hub.fetch_weight(entry, tmp_path / "cache", sleep=no_sleep)
    assert (tmp_path / "cache" / "weights" / entry.sha256).read_bytes() == DATA
    assert any("sig=2" in path for path, _h in fake_hub.cdn.requests)       # re-resolved a fresh link
    assert len(fake_hub.hub_requests(method="HEAD")) == 2


def test_corrupt_cached_blob_is_discarded(fake_hub, tmp_path: Path) -> None:  # noqa: F811
    entry = _entry(fake_hub)
    blob = hub.blob_path(tmp_path / "cache", entry.sha256)
    blob.parent.mkdir(parents=True)
    blob.write_bytes(b"x" * entry.size)                    # right size, wrong bytes
    assert hub.cached_blob(entry, tmp_path / "cache") is None and not blob.exists()


def test_a_manifest_with_a_wrong_size_cannot_evict_a_good_blob(fake_hub, tmp_path: Path) -> None:  # noqa: F811
    entry = _entry(fake_hub)
    hub.fetch_weight(entry, tmp_path / "cache", sleep=no_sleep)
    blob = hub.blob_path(tmp_path / "cache", entry.sha256)
    hostile = WeightEntry(path="weights/x.pt", size=1, sha256=entry.sha256, url=entry.url)
    assert hub.cached_blob(hostile, tmp_path / "cache") is None
    assert blob.read_bytes() == DATA                        # still there for everyone else
    with pytest.raises(IntegrityError):
        hub.fetch_weight(hostile, tmp_path / "cache", sleep=no_sleep)
    assert blob.read_bytes() == DATA


def test_blob_names_must_be_hashes(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        hub.blob_path(tmp_path, "../../etc/passwd")


def test_check_public_classifies_each_reference(fake_hub) -> None:  # noqa: F811
    public = _entry(fake_hub, "acme/pick", "a.pt")
    private = _entry(fake_hub, "acme/secret", "b.pt", private=True)
    gated = _entry(fake_hub, "acme/gated", "c.pt", gated=True)
    good = _entry(fake_hub, "acme/other", "d.pt")
    mismatched = WeightEntry(path="weights/d2.pt", size=good.size, sha256="e" * 64, url=good.url)
    bundled = WeightEntry(path="weights/cfg.json", size=1, sha256="a" * 64)
    results = hub.check_public([public, private, gated, mismatched, bundled], sleep=no_sleep)
    assert [r.problem for r in results] == ["", "private", "gated", "mismatch"]
    assert all("Authorization" not in h for _m, _p, h in fake_hub.requests)


def test_check_public_fails_closed_when_the_hub_is_unreachable() -> None:
    entry = WeightEntry(
        path="weights/m.pt", size=1, sha256="a" * 64,
        url=HFRef("model", "acme/pick", "a" * 40, "m.pt").url,
    )
    with pytest.raises(HubError, match="can't reach"):
        hub.check_public([entry], sleep=no_sleep)

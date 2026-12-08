"""Edge cases of ``monorobot.store.hub``: stale logins, where the token may travel, mirrors, retries, redirects."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

import pytest

from monorobot.packaging.manifest import WeightEntry
from monorobot.packaging.remote import CANONICAL_ENDPOINT, HFRef, parse_reference
from monorobot.store import hub
from monorobot.store.errors import HubError
from monorobot.store.http import HTTPResult

from .hub_helpers import FakeHub, fake_hub, git_sha1, no_sleep  # noqa: F401 — fixture
from .store_helpers import FakeGitHub, LocalServer, local_server, make_ed25519_key, requires_sshsig  # noqa: F401

DATA = bytes(range(256)) * 64          # 16 KiB "model"
RESOLVE_PATH = "/acme/pick/resolve/main/m.pt"


def _ref(text: str = "hf://acme/pick/m.pt") -> HFRef:
    return parse_reference(text)


def _token(value: str = "hf_test") -> hub.Token:
    return hub.Token(value, "HF_TOKEN")


def _record_heads(
    monkeypatch: pytest.MonkeyPatch, answer: Callable[[int, str], HTTPResult],
) -> list[tuple[str, str | None]]:
    """Replace the Hub's HEAD transport; return the ``(url, token)`` of every request it makes."""
    calls: list[tuple[str, str | None]] = []

    def fake(method: str, url: str, *, token: str | None = None, timeout: float = 0.0,
             headers: object = None) -> HTTPResult:
        assert method == "HEAD"
        calls.append((url, token))
        return answer(len(calls) - 1, url)

    monkeypatch.setattr(hub, "request_no_redirect", fake)
    return calls


def _always(result: HTTPResult) -> Callable[[int, str], HTTPResult]:
    return lambda _index, _url: result


@pytest.mark.parametrize("metadata_hop", [False, True])
def test_stale_token_on_a_public_file_is_retried_anonymously(fake_hub, metadata_hop: bool) -> None:  # noqa: F811
    fake_hub.strict_tokens = True
    fake_hub.metadata_hop = metadata_hop
    sha, commit = fake_hub.add_file("acme/pick", "m.pt", DATA)
    res = hub.resolve(_ref(), token=_token("hf_stale"), sleep=no_sleep)
    assert (res.sha256, res.commit, res.size) == (sha, commit, len(DATA))
    heads = fake_hub.hub_requests(method="HEAD")
    assert len(heads) == (3 if metadata_hop else 2)
    assert heads[0][2].get("Authorization") == "Bearer hf_stale"     # refused with 401 by the strict Hub ...
    assert heads[1][1] == heads[0][1] == RESOLVE_PATH                 # ... and the same URL asked again
    # The anonymous retry, and every hop after it, carries no credential at all.
    assert all("Authorization" not in h for _m, _p, h in heads[1:])


def test_stale_token_on_a_private_file_is_reported_as_rejected(fake_hub) -> None:  # noqa: F811
    fake_hub.strict_tokens = True
    fake_hub.add_file("acme/secret", "m.pt", DATA, private=True)
    with pytest.raises(HubError) as excinfo:
        hub.resolve(_ref("hf://acme/secret/m.pt"), token=_token("hf_stale"), sleep=no_sleep)
    assert excinfo.value.code == "TokenRejected" and excinfo.value.status == 401
    assert "HF_TOKEN" in str(excinfo.value) and "hf_stale" not in str(excinfo.value)   # names the source, not the value
    assert [h.get("Authorization") for _m, _p, h in fake_hub.requests] == ["Bearer hf_stale", None]


@pytest.mark.parametrize(("text", "code"), [
    ("hf://acme/pick/nope.pt", "EntryNotFound"),
    ("hf://acme/pick@v9/m.pt", "RevisionNotFound"),
    ("hf://acme/gated/m.pt", "GatedRepo"),
])
def test_stale_token_reports_the_real_problem_not_the_token(fake_hub, text: str, code: str) -> None:  # noqa: F811
    fake_hub.strict_tokens = True
    fake_hub.add_file("acme/pick", "m.pt", DATA)
    fake_hub.add_file("acme/gated", "m.pt", DATA, gated=True)
    with pytest.raises(HubError) as excinfo:
        hub.resolve(_ref(text), token=_token("hf_stale"), sleep=no_sleep)
    assert excinfo.value.code == code
    assert len(fake_hub.requests) == 2                                # with the token, then without


@pytest.mark.parametrize("base", [
    "http://mirror.example",
    "HTTP://mirror.example",
    "http://localhost.example.com",          # looks like loopback, isn't
    "http://127.0.0.1.nip.io:8080",
])
def test_token_is_never_sent_in_cleartext_to_another_machine(monkeypatch, base: str) -> None:
    calls = _record_heads(monkeypatch, _always(HTTPResult(401, {}, b"")))
    with pytest.raises(HubError):
        hub.resolve(_ref(), token=_token("hf_secret"), base=base, sleep=no_sleep)
    assert calls and calls[0][0] == base + RESOLVE_PATH
    assert all(token is None for _url, token in calls)


@pytest.mark.parametrize("base", [
    "https://mirror.example",
    "https://mirror.example/hf",
    "http://127.0.0.1:8080",
    "http://localhost:8080",
    "http://[::1]:8080",
])
def test_token_goes_to_https_and_loopback_endpoints(monkeypatch, base: str) -> None:
    calls = _record_heads(monkeypatch, _always(HTTPResult(401, {}, b"")))
    with pytest.raises(HubError) as excinfo:
        hub.resolve(_ref(), token=_token("hf_secret"), base=base, sleep=no_sleep)
    # Sent, refused with a bare 401, asked again anonymously, refused again: the login is the problem.
    assert [token for _url, token in calls] == ["hf_secret", None]
    assert calls[0][0] == base + RESOLVE_PATH
    assert excinfo.value.code == "TokenRejected"


@pytest.mark.parametrize(("location", "second"), [
    ("https://MIRROR.example:443/acme/pick/resolve/main/m.pt?x=1", "hf_secret"),     # same origin, spelled differently
    ("/acme/pick/resolve/main/m.pt?x=1", "hf_secret"),                               # relative: same origin
    ("https://mirror.example:8443/acme/pick/resolve/main/m.pt", None),               # another port
    ("https://mirror.example.evil.test/acme/pick/resolve/main/m.pt", None),          # another host
])
def test_token_follows_a_redirect_only_within_the_endpoint_origin(
    monkeypatch, location: str, second: str | None,
) -> None:
    def answer(index: int, _url: str) -> HTTPResult:
        if index == 0:
            return HTTPResult(307, {"Location": location}, b"")
        return HTTPResult(404, {"X-Error-Code": "EntryNotFound"}, b"")

    calls = _record_heads(monkeypatch, answer)
    with pytest.raises(HubError) as excinfo:
        hub.resolve(_ref(), token=_token("hf_secret"), base="https://mirror.example", sleep=no_sleep)
    assert excinfo.value.code == "EntryNotFound"
    assert [token for _url, token in calls] == ["hf_secret", second]


def test_https_endpoint_redirecting_to_plain_http_is_refused(monkeypatch) -> None:
    calls = _record_heads(
        monkeypatch, _always(HTTPResult(302, {"Location": "http://mirror.example" + RESOLVE_PATH}, b"")),
    )
    with pytest.raises(HubError, match="plain http") as excinfo:
        hub.resolve(_ref(), token=_token("hf_secret"), base="https://mirror.example", sleep=no_sleep)
    assert excinfo.value.code == "Protocol"
    assert len(calls) == 1                                            # the http URL is never requested


@pytest.fixture
def upstream(fake_hub):  # noqa: F811
    """A second hub (another port = another origin) that ``fake_hub`` forwards every /resolve/ to."""
    other = FakeHub(fake_hub.cdn)
    fake_hub.upstream = other
    try:
        yield other
    finally:
        other.stop()


def _entry_on(server: FakeHub, repo: str = "acme/pick", path: str = "m.pt", **kw) -> WeightEntry:
    sha, commit = server.add_file(repo, path, DATA, **kw)
    return WeightEntry(path=f"weights/{path}", size=len(DATA), sha256=sha, url=HFRef("model", repo, commit, path).url)


def test_mirror_hop_keeps_the_token_at_the_endpoint(fake_hub, upstream: FakeHub, tmp_path: Path) -> None:  # noqa: F811
    entry = _entry_on(upstream)
    res = hub.resolve(_ref(), token=_token(), sleep=no_sleep)
    assert (res.sha256, res.size, res.direct) == (entry.sha256, len(DATA), False)
    assert res.download_url.startswith(fake_hub.cdn.url)

    result = hub.fetch_weight(entry, tmp_path / "cache", token=_token(), sleep=no_sleep)
    assert result.path.read_bytes() == DATA
    assert fake_hub.requests and all(h.get("Authorization") == "Bearer hf_test" for _m, _p, h in fake_hub.requests)
    assert upstream.requests and all("Authorization" not in h for _m, _p, h in upstream.requests)
    assert fake_hub.cdn.requests and all("Authorization" not in h for _p, h in fake_hub.cdn.requests)


def test_mirror_hop_never_lends_the_token_to_an_upstream_that_wants_one(fake_hub, upstream: FakeHub) -> None:  # noqa: F811
    upstream.add_file("acme/secret", "m.pt", DATA, private=True)
    with pytest.raises(HubError) as excinfo:
        hub.resolve(_ref("hf://acme/secret/m.pt"), token=_token(), sleep=no_sleep)
    assert excinfo.value.code == "RepoNotFound"
    assert upstream.requests and all("Authorization" not in h for _m, _p, h in upstream.requests)


def test_direct_serving_upstream_gets_no_token_on_the_download(
    fake_hub, upstream: FakeHub, tmp_path: Path,  # noqa: F811
) -> None:
    upstream.head_direct_200 = upstream.get_direct_200 = True
    entry = _entry_on(upstream)
    result = hub.fetch_weight(entry, tmp_path / "cache", token=_token(), sleep=no_sleep)
    assert result.path.read_bytes() == DATA
    gets = upstream.hub_requests(method="GET")
    assert gets and all("Authorization" not in h for _m, _p, h in gets)
    assert all("Authorization" not in h for _m, _p, h in upstream.requests)
    assert fake_hub.hub_requests(method="GET") == []                  # bytes came from the upstream itself


@pytest.mark.parametrize("repo_type", ["model", "dataset"])
def test_prefixed_endpoint_follows_a_rename(fake_hub, monkeypatch, repo_type: str) -> None:  # noqa: F811
    fake_hub.prefix = "/hf"
    monkeypatch.setenv("HF_ENDPOINT", fake_hub.endpoint)
    sha, commit = fake_hub.add_file("acme/old-name", "m.pt", DATA, repo_type=repo_type)
    fake_hub.rename("acme/old-name", "acme/new-name", repo_type=repo_type)
    kind = "datasets/" if repo_type == "dataset" else ""
    res = hub.resolve(_ref(f"hf://{kind}acme/old-name/m.pt"), sleep=no_sleep)
    assert (res.sha256, res.commit) == (sha, commit)
    assert res.renamed_from == "acme/old-name"
    assert (res.ref.repo_type, res.ref.repo_id) == (repo_type, "acme/new-name")
    # The pinned URL is canonical: neither the mirror nor its prefix leaks into the manifest.
    assert res.ref.url == f"{CANONICAL_ENDPOINT}/{kind}acme/new-name/resolve/{commit}/m.pt"
    paths = [p for _m, p, _h in fake_hub.requests]
    assert len(paths) == 2 and all(p.startswith("/hf/") for p in paths)
    assert paths[1].startswith(f"/hf/{kind}acme/new-name/resolve/")


@pytest.mark.parametrize(("injected", "waits"), [
    ([(429, {"RateLimit": '"resolvers";r=0;t=7'}), (429, {"Retry-After": "3"})], [7.0, 3.0]),
    ([(503, {"Retry-After": "2"})], [2.0]),
    ([(429, {}), (503, {})], [0.5, 1.0]),                                         # no hint: exponential backoff
    ([(429, {"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"})], [0.5]),           # a date is not seconds
    ([(429, {"RateLimit": '"resolvers";r=0;at=9'})], [0.5]),                      # only a whole t= parameter
])
def test_retry_waits_follow_the_hubs_hints(fake_hub, injected: list, waits: list[float]) -> None:  # noqa: F811
    sha, _ = fake_hub.add_file("acme/pick", "m.pt", DATA)
    fake_hub.inject = list(injected)
    seen: list[float] = []
    assert hub.resolve(_ref(), sleep=seen.append).sha256 == sha
    assert seen == waits


@pytest.mark.parametrize("hint", [{"RateLimit": '"resolvers";r=0;t=120'}, {"Retry-After": "86400"}])
def test_long_retry_hints_are_capped(fake_hub, hint: dict[str, str]) -> None:  # noqa: F811
    sha, _ = fake_hub.add_file("acme/pick", "m.pt", DATA)
    fake_hub.inject = [(429, hint)]
    seen: list[float] = []
    assert hub.resolve(_ref(), sleep=seen.append).sha256 == sha
    assert hub.MAX_RETRY_WAIT_S < 120 and seen == [hub.MAX_RETRY_WAIT_S]


def test_a_rate_limit_that_never_lifts_is_reported_as_such(fake_hub) -> None:  # noqa: F811
    fake_hub.add_file("acme/pick", "m.pt", DATA)
    fake_hub.inject = [429] * hub.RETRIES
    seen: list[float] = []
    with pytest.raises(HubError, match="rate limit") as excinfo:
        hub.resolve(_ref(), sleep=seen.append)
    assert (excinfo.value.code, excinfo.value.status) == ("RateLimited", 429)
    assert len(seen) == hub.RETRIES - 1 and len(fake_hub.requests) == hub.RETRIES


@pytest.mark.parametrize("location", [
    None,                                       # a redirect without a Location
    "https://cdn.example:99999/m.pt",           # port out of range
    "ftp://files.example/m.pt",
    "javascript:alert(1)",
    "https://user:pw@cdn.example/m.pt",
    "https://cdn.exa mple/m.pt",
    "https://cdn.exämple/m.pt",
    "https://cdn.example/m.pt\x01",
])
def test_malformed_redirects_are_protocol_errors(fake_hub, location: str | None) -> None:  # noqa: F811
    fake_hub.add_file("acme/pick", "m.pt", DATA)
    fake_hub.inject = [(302, {} if location is None else {"Location": location})]
    with pytest.raises(HubError) as excinfo:
        hub.resolve(_ref(), sleep=no_sleep)
    assert excinfo.value.code == "Protocol"
    assert len(fake_hub.requests) == 1                                # not retried, not followed


def test_an_unparseable_location_is_a_protocol_error_not_a_network_failure(fake_hub) -> None:  # noqa: F811
    fake_hub.add_file("acme/pick", "m.pt", DATA)
    fake_hub.inject = [(302, {"Location": "https://[bad/x"})] * hub.RETRIES
    with pytest.raises(HubError) as excinfo:
        hub.resolve(_ref(), sleep=no_sleep)
    assert excinfo.value.code == "Protocol"
    assert len(fake_hub.requests) == 1


@pytest.mark.parametrize(("var", "value", "relative"), [
    ("HF_HOME", "$SOMEVAR/hfh", "hfh/token"),
    ("HF_HOME", "${SOMEVAR}/hfh", "hfh/token"),
    ("HF_TOKEN_PATH", "$SOMEVAR/elsewhere/tok", "elsewhere/tok"),
    ("XDG_CACHE_HOME", "$SOMEVAR/xdg", "xdg/huggingface/token"),
])
def test_token_location_expands_variables(monkeypatch, tmp_path: Path, var: str, value: str, relative: str) -> None:
    base = tmp_path / "expanded"
    monkeypatch.setenv("SOMEVAR", str(base))
    if var == "XDG_CACHE_HOME":
        monkeypatch.delenv("HF_HOME")
    monkeypatch.setenv(var, value)
    token_file = base / relative
    token_file.parent.mkdir(parents=True)
    token_file.write_text("hf_fromvar\n")
    assert hub.token_path() == token_file
    found = hub.find_token()
    assert found is not None and found.value == "hf_fromvar"


@pytest.mark.skipif(os.name == "nt", reason="~ expands from $HOME on POSIX only")
def test_token_path_expands_home_and_shows_it_as_tilde(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("SOMEVAR", "tok")
    monkeypatch.setenv("HF_TOKEN_PATH", "~/${SOMEVAR}/file")
    token_file = tmp_path / "home" / "tok" / "file"
    token_file.parent.mkdir(parents=True)
    token_file.write_text("hf_home")
    found = hub.find_token()
    assert found is not None and (found.value, found.source) == ("hf_home", "~/tok/file")


@pytest.mark.parametrize(("configured", "asked"), [
    ("https://mirror.example", CANONICAL_ENDPOINT),
    ("http://mirror.example/hf", CANONICAL_ENDPOINT),
    ("http://localhost.example.com:8080", CANONICAL_ENDPOINT),
    ("", CANONICAL_ENDPOINT),
    ("http://127.0.0.1:8080", "http://127.0.0.1:8080"),
    ("http://localhost:8080/hf/", "http://localhost:8080/hf"),
    ("http://[::1]:8080", "http://[::1]:8080"),
])
def test_check_public_asks_huggingface_unless_the_endpoint_is_local(monkeypatch, configured: str, asked: str) -> None:
    monkeypatch.setenv("HF_ENDPOINT", configured)
    entry = WeightEntry(path="weights/m.pt", size=10, sha256="a" * 64,
                        url=HFRef("model", "acme/pick", "b" * 40, "m.pt").url)
    seen: list[dict[str, object]] = []

    def fake_resolve(ref: HFRef, *, token: hub.Token | None = None, anonymous: bool = False,
                     base: str | None = None, sleep: object = None, timeout: float = 0.0) -> hub.Resolution:
        seen.append({"base": base, "anonymous": anonymous, "token": token})
        return hub.Resolution(ref, ref.revision, entry.size, entry.sha256, None, "https://cdn.example/x", False)

    monkeypatch.setattr(hub, "resolve", fake_resolve)
    results = hub.check_public([entry], sleep=no_sleep)
    assert [r.problem for r in results] == [""]
    assert seen == [{"base": asked, "anonymous": True, "token": None}]

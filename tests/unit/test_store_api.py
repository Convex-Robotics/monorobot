"""``monorobot.store.storeapi`` against ``FakeStore`` on 127.0.0.1, which answers the server's own fixtures."""

from __future__ import annotations

import json
import socket
from pathlib import Path

import pytest

from monorobot import __version__
from monorobot.packaging.manifest import Compat, Devices, Manifest
from monorobot.store import storeapi
from monorobot.store.catalog import Catalog, catalog_url, load_catalog, read_store_catalog
from monorobot.store.errors import StoreOff, StoreRefused, StoreUnavailable
from monorobot.store.push import store_listing_body
from monorobot.store.storeapi import (
    DEFAULT_STORE_URL,
    Listed,
    NotListed,
    Removed,
    list_version,
    remove_listing,
    store_session,
    store_url,
)

from .store_api_fake import POST_FIXTURE, SESSION, FakeStore, catalog_text, etag_of

TOKEN = "gho_" + "T" * 36


def _post_body() -> dict:
    return json.loads(POST_FIXTURE.read_text(encoding="utf-8"))


@pytest.fixture
def store(switch_env):
    fake = FakeStore().start()
    switch_env(MONOROBOT_TEST_SEAMS="1", MONOROBOT_STORE_URL=fake.url)
    try:
        yield fake
    finally:
        fake.stop()


def _closed_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_the_hosted_store_is_the_default(switch_env) -> None:
    switch_env(MONOROBOT_STORE_URL=None)
    assert store_url() == DEFAULT_STORE_URL == "https://store-api.convexrobotics.ai"
    assert catalog_url() == "https://store-api.convexrobotics.ai/v1/catalog"


def test_under_the_test_seams_there_is_no_store_by_default(switch_env) -> None:
    switch_env(MONOROBOT_STORE_URL=None, MONOROBOT_TEST_SEAMS="1")
    assert store_url() is None
    with pytest.raises(StoreOff, match="no loopback MONOROBOT_STORE_URL"):
        catalog_url()


def test_every_test_runs_with_the_store_off() -> None:
    """tests/conftest.py turns the store off for every test."""
    assert store_url() is None


@pytest.mark.parametrize("value", ["off", "OFF", "0", "", "  ", "false", "no", "none"])
def test_off_means_no_store_and_no_catalog(switch_env, value: str) -> None:
    switch_env(MONOROBOT_STORE_URL=value)
    assert store_url() is None
    with pytest.raises(StoreOff, match="The store is off .*Unset it to use the Robot App Store"):
        catalog_url()
    with pytest.raises(StoreOff):
        load_catalog()
    with pytest.raises(StoreOff):
        read_store_catalog()


@pytest.mark.parametrize(("value", "expected"), [
    ("https://store.example.test", "https://store.example.test"),
    ("https://store.example.test/", "https://store.example.test"),
    ("  https://store.example.test:8443/base/ ", "https://store.example.test:8443/base"),
    ("http://store.example.test", None),             # never plain http to another machine
    ("http://127.0.0.1:5000", None),                 # loopback only with the test seams
    ("https://user:secret@store.example.test", None),
    ("https://store.example.test/?a=1", None),
    ("https://store.example.test/#f", None),
    ("ftp://store.example.test", None),
    ("store.example.test", None),
])
def test_without_the_test_seams_only_https_counts(switch_env, value: str, expected: str | None) -> None:
    switch_env(MONOROBOT_STORE_URL=value)
    assert store_url() == expected


@pytest.mark.parametrize(("value", "expected"), [
    ("http://127.0.0.1:5000", "http://127.0.0.1:5000"),
    ("http://localhost:5000/", "http://localhost:5000"),
    ("https://store-api.convexrobotics.ai", None),  # a test never reaches a real store
    ("http://127.0.0.1", None),                      # no port
    ("http://10.0.0.1:80", None),
])
def test_with_the_test_seams_only_a_loopback_store_counts(switch_env, value: str, expected: str | None) -> None:
    switch_env(MONOROBOT_STORE_URL=value, MONOROBOT_TEST_SEAMS="1")
    assert store_url() == expected


def test_the_old_catalog_url_variable_is_not_read(switch_env, monkeypatch: pytest.MonkeyPatch) -> None:
    switch_env(MONOROBOT_STORE_URL="https://store.example.test")
    monkeypatch.setenv("MONOROBOT_CATALOG_URL", "https://elsewhere.test/c.json")
    assert catalog_url() == "https://store.example.test/v1/catalog"


def test_a_listing_trades_the_token_lists_once_and_logs_out(store: FakeStore) -> None:
    answer = list_version(TOKEN, _post_body())

    assert answer == Listed(app="tinkerbench/desk-lamp", version="0.2.0", state="listed", already=False, reason="")
    assert answer.listed_now and not answer.held
    assert store.calls() == ["POST /v1/auth/github", "POST /v1/listings", "POST /v1/auth/logout"]
    exchange, listing, logout = store.seen
    assert exchange.body == {"github_token": TOKEN, "client": storeapi.client_info()}
    assert exchange.body["client"]["app"] == "monorobot" and exchange.body["client"]["engine"] == __version__
    assert all(len(part) <= 32 for part in exchange.body["client"].values())
    assert "existing_only" not in exchange.body
    assert listing.body == _post_body()
    assert listing.headers["authorization"] == logout.headers["authorization"] == f"Bearer {SESSION}"
    assert logout.body == {}
    assert store.live == set() and store.logged_out == [SESSION]


def test_the_github_token_goes_only_to_the_exchange_and_nothing_sends_an_origin(store: FakeStore) -> None:
    list_version(TOKEN, _post_body())
    remove_listing(TOKEN, "tinkerbench", "desk-lamp", "0.2.0")
    for seen in store.seen:
        carries = TOKEN in json.dumps(seen.body) or any(TOKEN in value for value in seen.headers.values())
        assert carries == (seen.path == "/v1/auth/github"), seen
        assert "origin" not in seen.headers
        assert "authorization" not in seen.headers if seen.path == "/v1/auth/github" else True


def test_a_redirect_is_never_followed(store: FakeStore) -> None:
    """The token (in the exchange's body) and the session never go anywhere but the store's own origin."""
    elsewhere = FakeStore().start()
    try:
        store.exchange = (307, {"Location": f"{elsewhere.url}/v1/auth/github"}, None)
        with pytest.raises(StoreUnavailable, match="redirect"):
            list_version(TOKEN, _post_body())
        assert elsewhere.seen == []

        store.exchange = FakeStore().exchange
        store.listing = (302, {"Location": f"{elsewhere.url}/v1/listings"}, None)
        with pytest.raises(StoreUnavailable, match="redirect"):
            list_version(TOKEN, _post_body())
        assert elsewhere.seen == []
        assert store.calls()[-1] == "POST /v1/auth/logout"
    finally:
        elsewhere.stop()


def test_the_session_is_logged_out_whatever_happens(store: FakeStore, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(self, body):
        raise RuntimeError("something broke after the exchange")

    monkeypatch.setattr(storeapi.StoreSession, "list_version", boom)
    with pytest.raises(RuntimeError):
        list_version(TOKEN, _post_body())
    assert store.logged_out == [SESSION] and store.live == set()


def test_a_logout_that_fails_changes_nothing(store: FakeStore, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    real = storeapi._call

    def call(method, url, **kw):
        if url.endswith("/v1/auth/logout"):
            calls.append(url)
            raise StoreUnavailable("no answer", why="no answer")
        return real(method, url, **kw)

    monkeypatch.setattr(storeapi, "_call", call)
    assert list_version(TOKEN, _post_body()).listed_now
    assert len(calls) == 1


def test_the_store_off_or_no_token_is_unavailable_before_any_call(store: FakeStore, switch_env) -> None:
    with pytest.raises(StoreUnavailable) as no_token:
        list_version(None, _post_body())
    assert no_token.value.why == "not signed in"
    switch_env(MONOROBOT_STORE_URL="off")
    with pytest.raises(StoreUnavailable) as off:
        with store_session(TOKEN):
            pass
    assert off.value.why == "off"
    assert store.seen == []


@pytest.mark.parametrize("code", ["wrong_app", "bad_origin"])
def test_a_token_the_store_wont_take_is_unavailable(store: FakeStore, code: str) -> None:
    """A token from the GitHub CLI or a pasted one (wrong_app): the caller opens the pull request instead."""
    store.exchange = (403, {}, {"error": {"code": code, "message": "", "detail": "github: another app"}})
    with pytest.raises(StoreUnavailable) as caught:
        list_version(TOKEN, _post_body())
    assert caught.value.why == code
    assert store.calls() == ["POST /v1/auth/github"]   # no listing call, and no session to log out


@pytest.mark.parametrize(("status", "code", "refused"), [
    (403, "banned", True),
    (429, "rate_limited", True),
    (401, "github_rejected", False),
    (502, "github_unavailable", False),
    (404, "not_found", False),
])
def test_the_exchanges_other_answers(store: FakeStore, status: int, code: str, refused: bool) -> None:
    store.exchange = (status, {}, {"error": {"code": code, "message": "No.", "detail": f"{code} detail"}})
    with pytest.raises(StoreRefused if refused else StoreUnavailable):
        list_version(TOKEN, _post_body())
    assert store.listing_calls() == []


def test_no_answer_is_unavailable(switch_env) -> None:
    switch_env(MONOROBOT_TEST_SEAMS="1", MONOROBOT_STORE_URL=f"http://127.0.0.1:{_closed_port()}")
    with pytest.raises(StoreUnavailable) as caught:
        list_version(TOKEN, _post_body())
    assert caught.value.why == "no answer"


@pytest.mark.parametrize(("case", "state", "already", "reason"), [
    ("post_201_listed", "listed", False, ""),
    ("post_200_already", "listed", True, ""),
    ("post_202_held", "held", False, "new_account"),
])
def test_listed_held_and_already(store: FakeStore, case: str, state: str, already: bool, reason: str) -> None:
    store.listing = case
    answer = list_version(TOKEN, _post_body())
    assert (answer.state, answer.already, answer.reason) == (state, already, reason)
    assert answer.listed_now == (state == "listed") and answer.held == (state == "held")
    assert store.calls()[-1] == "POST /v1/auth/logout"


@pytest.mark.parametrize(("case", "status", "code", "said"), [
    ("post_400", 400, "bad_request", "the store refused it: $.entry.sha256: 64 lowercase hex"),
    ("post_403_google_only", 403, "forbidden", "github: publishing needs a GitHub account"),
    ("post_403_owner", 403, "forbidden", "owner: only @tinkerbench may list under tinkerbench/"),
    ("post_409_other_bytes", 409, "conflict", "is listed with other bytes; published versions can't change"),
    ("post_409_hidden", 409, "conflict", "version: 0.2.0 is hidden by a moderator"),
    ("post_413", 413, "too_large", "body: at most 65536 bytes"),
    ("post_422", 422, "listing_refused", "signature does not verify for @tinkerbench"),
    ("post_429", 429, "rate_limited", "listing: 10 per 600 s (try again in 540 s)"),
])
def test_refusals_say_why_and_still_log_out(store: FakeStore, case: str, status: int, code: str, said: str) -> None:
    store.listing = case
    with pytest.raises(StoreRefused) as caught:
        list_version(TOKEN, _post_body())
    assert (caught.value.status, caught.value.code) == (status, code)
    assert said in caught.value.note and "\n" not in caught.value.note
    assert store.calls()[-1] == "POST /v1/auth/logout" and store.live == set()


def test_a_refusal_of_several_lines_is_one_note() -> None:
    refused = StoreRefused(422, "listing_refused", "The store can't list this version.", "a@1: unsigned\na@1: private")
    assert refused.note == "the store refused it: a@1: unsigned; a@1: private"


@pytest.mark.parametrize("case", ["post_502", "post_503", "post_401"])
def test_a_5xx_or_a_401_is_unavailable(store: FakeStore, case: str) -> None:
    store.listing = case
    with pytest.raises(StoreUnavailable):
        list_version(TOKEN, _post_body())
    assert store.calls()[-1] == "POST /v1/auth/logout"


def test_an_older_store_without_listing_routes_is_unavailable(store: FakeStore) -> None:
    store.old_server = True
    with pytest.raises(StoreUnavailable) as caught:
        list_version(TOKEN, _post_body())
    assert caught.value.why == "not_found"
    assert store.calls()[-1] == "POST /v1/auth/logout"


def test_remove_one_version_or_the_whole_app(store: FakeStore) -> None:
    removed = remove_listing(TOKEN, "tinkerbench", "desk-lamp", "0.2.0")
    assert removed == Removed(app="tinkerbench/desk-lamp", removed=["0.2.0"], listed=[])
    assert store.calls() == ["POST /v1/auth/github", "DELETE /v1/listings/tinkerbench/desk-lamp/0.2.0",
                             "POST /v1/auth/logout"]
    remove_listing(TOKEN, "Convex-Robotics", "teleop")
    assert "DELETE /v1/listings/Convex-Robotics/teleop" in store.calls()
    assert store.listing_calls()[-1].headers["authorization"] == f"Bearer {SESSION}"


def test_remove_of_something_not_listed(store: FakeStore) -> None:
    store.removal = "delete_404"
    with pytest.raises(NotListed, match="is not listed"):
        remove_listing(TOKEN, "tinkerbench", "desk-lamp", "0.3.0")
    assert store.calls()[-1] == "POST /v1/auth/logout"


@pytest.mark.parametrize(("case", "error"), [
    ("post_403_owner", StoreRefused), ("post_429", StoreRefused), ("post_503", StoreUnavailable),
])
def test_remove_refused_or_unavailable(store: FakeStore, case: str, error: type) -> None:
    store.removal = case
    with pytest.raises(error):
        remove_listing(TOKEN, "tinkerbench", "desk-lamp")


def test_load_catalog_reads_the_stores_catalog_signed_out_with_its_etag(store: FakeStore, tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    loaded = load_catalog(cache_dir=cache, refresh=True)

    assert loaded.source == "network"
    assert loaded.catalog.to_json() == catalog_text()   # the server's fixture, exactly
    teleop, lamp = loaded.catalog.get("convex-robotics/teleop"), loaded.catalog.get("tinkerbench/desk-lamp")
    assert teleop is not None and teleop.pick == "starter" and teleop.latest == "0.1.0"
    assert lamp is not None and lamp.versions["0.2.0"].remix_of == "Convex-Robotics/teleop@0.1.0"
    assert lamp.versions["0.2.0"].media is not None and lamp.versions["0.2.0"].signed
    get = store.seen[-1]
    assert (get.method, get.path) == ("GET", "/v1/catalog")
    assert "authorization" not in get.headers and "if-none-match" not in get.headers

    again = load_catalog(cache_dir=cache, refresh=True)
    assert again.source == "cache" and again.catalog == loaded.catalog
    assert store.seen[-1].headers["if-none-match"] == etag_of(catalog_text().encode("utf-8"))

    assert load_catalog(cache_dir=cache).catalog == loaded.catalog


def test_a_copy_an_older_engine_read_with_a_token_is_dropped_once(store: FakeStore, tmp_path: Path) -> None:
    """Older engines cached the private GitHub catalog, read with the token. That copy goes at the first load."""
    from monorobot.store.catalog import CATALOG_FILENAME, META_FILENAME, cached_catalog

    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / CATALOG_FILENAME).write_text(catalog_text(), encoding="utf-8")
    (cache / META_FILENAME).write_text(json.dumps({
        "url": f"{store.url}/v1/catalog", "fetched_at": 9e12, "fetched_with_token": True, "token_id": "x",
    }), encoding="utf-8")
    assert cached_catalog(cache_dir=cache) is None
    assert not (cache / CATALOG_FILENAME).exists() and not (cache / META_FILENAME).exists()

    (cache / CATALOG_FILENAME).write_text(catalog_text(), encoding="utf-8")
    (cache / META_FILENAME).write_text(json.dumps({"url": "https://raw.example/c.json", "fetched_with_token": True}),
                                       encoding="utf-8")
    store.seen.clear()
    loaded = load_catalog(cache_dir=cache)
    assert loaded.source == "network" and store.calls() == ["GET /v1/catalog"]
    assert "fetched_with_token" not in json.loads((cache / META_FILENAME).read_text(encoding="utf-8"))


def test_read_store_catalog_is_fresh_or_unavailable(store: FakeStore, tmp_path: Path, switch_env) -> None:
    cache = tmp_path / "cache"
    assert isinstance(read_store_catalog(cache_dir=cache), Catalog)
    store.old_server = True
    with pytest.raises(StoreUnavailable) as old:
        read_store_catalog(cache_dir=cache)
    assert old.value.why == "HTTP 404"
    switch_env(MONOROBOT_STORE_URL=f"http://127.0.0.1:{_closed_port()}")
    with pytest.raises(StoreUnavailable):   # no answer: an old copy is not what a removal acts on
        read_store_catalog(cache_dir=cache)
    switch_env(MONOROBOT_STORE_URL="off")
    with pytest.raises(StoreUnavailable):
        read_store_catalog(cache_dir=cache)


def test_push_builds_exactly_the_body_the_server_expects() -> None:
    fixture = _post_body()
    entry = fixture["entry"]
    manifest = Manifest(
        name="desk-lamp", version="0.2.0", description=fixture["description"],
        compat=Compat(robots=["hf_so101_follower"], monorobot=">=0.2.0"),
        devices=Devices(required=[], optional=["camera"]),
        remix_of="Convex-Robotics/teleop@0.1.0", whats_new="Needs a lamp clipped to the gripper.",
    )
    body = store_listing_body(
        manifest, handle="tinkerbench", repo_url=fixture["repo"], mrbot_url=entry["mrbot_url"],
        sig_url=entry["sig_url"], sha256=entry["sha256"], size=entry["size"], signed_by="tinkerbench",
        published_at=entry["published_at"], media=entry["media"],
    )
    assert body == fixture
    assert "private" not in body["entry"]


def test_a_token_copy_that_cant_be_deleted_is_left_and_never_answered(
    store: FakeStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    from monorobot.store.catalog import CATALOG_FILENAME, META_FILENAME, cached_catalog, forget_token_copy

    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / CATALOG_FILENAME).write_text(catalog_text(), encoding="utf-8")
    (cache / META_FILENAME).write_text(json.dumps({
        "url": f"{store.url}/v1/catalog", "fetched_at": 9e12, "fetched_with_token": True,
    }), encoding="utf-8")

    def refuse(self: Path, missing_ok: bool = False) -> None:
        raise PermissionError(13, "Permission denied", str(self))

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", refuse)
        assert forget_token_copy(cache_dir=cache) is False
        assert cached_catalog(cache_dir=cache) is None      # a read never raises, and never answers that copy
    assert "could not delete the catalog copy" in caplog.text

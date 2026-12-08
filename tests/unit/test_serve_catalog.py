"""``CatalogService``: answering from disk, sharing one network load, backing off after a failure."""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from monorobot.serve.api import ApiError, CatalogService, app_detail, app_summary
from monorobot.serve.events import EventBus
from monorobot.serve.session import CREDENTIALS_TTL_S, Session
from monorobot.store.auth import Credentials
from monorobot.store.catalog import CATALOG_SCHEMA, Catalog, LoadedCatalog
from monorobot.store.errors import (
    AuthError,
    CatalogError,
    NetworkError,
    StoreError,
    StoreOff,
    StoreUnavailable,
)

HOUR = 3600.0


def _catalog(n: int = 1) -> Catalog:
    apps = {
        f"acme/app{i}": {
            "description": "", "robots": ["hf_so101_follower"], "repo": f"https://github.com/acme/app{i}",
            "latest": "0.1.0",
            "versions": {"0.1.0": {
                "mrbot_url": f"https://github.com/acme/app{i}/releases/download/v0.1.0/app{i}-0.1.0.mrbot",
                "sha256": "b" * 64, "size": 1, "sig_url": None, "monorobot": ">=0.1.0",
                "published_at": "2026-10-01T00:00:00+00:00",
            }},
        }
        for i in range(n)
    }
    return Catalog.from_dict({"schema": CATALOG_SCHEMA, "updated": "", "apps": apps})


def _loaded(source: str, age: float, n: int = 1) -> LoadedCatalog:
    return LoadedCatalog(_catalog(n), source, Path("catalog.json"), time.time() - age)


class FakeStore:
    """The network side: each load blocks until released, and is counted."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.release = threading.Event()
        self.release.set()
        self.answer: Any = _loaded("network", 0)
        self.disk: LoadedCatalog | None = None
        self.reads: list[dict[str, Any]] = []

    def load(self, **kwargs: Any) -> LoadedCatalog:
        self.calls.append(kwargs)
        assert self.release.wait(10)
        if isinstance(self.answer, BaseException):
            raise self.answer
        return self.answer

    def read(self, **kwargs: Any) -> LoadedCatalog | None:
        self.reads.append(kwargs)
        return self.disk


@pytest.fixture
def store() -> FakeStore:
    return FakeStore()


def _service(store: FakeStore, bus: EventBus | None = None, **kw: Any) -> CatalogService:
    return CatalogService(bus or EventBus(), loader=store.load, reader=store.read, **kw)


def _together(fn, n: int) -> list[Any]:
    """Call ``fn`` from ``n`` threads at once; each result, or the exception it raised."""
    results: list[Any] = [None] * n

    def run(i: int) -> None:
        try:
            results[i] = fn()
        except Exception as exc:  # noqa: BLE001
            results[i] = exc

    threads = [threading.Thread(target=run, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    return results


def test_a_fresh_copy_on_disk_is_answered_without_the_network(store: FakeStore) -> None:
    store.disk = _loaded("cache", 60)
    loaded = _service(store).load(refresh=False)
    assert loaded.source == "cache"
    assert store.calls == []


def test_an_old_copy_is_answered_at_once_and_refreshed_in_the_background(store: FakeStore) -> None:
    store.disk = _loaded("cache", 2 * HOUR)
    store.release.clear()   # the store hangs
    service = _service(store)
    started = time.monotonic()
    results = _together(lambda: service.load(refresh=False), 3)
    assert time.monotonic() - started < 2
    assert {r.source for r in results} == {"stale-cache"}
    assert all(r.fetched_at == store.disk.fetched_at for r in results)
    assert len(store.calls) == 1
    store.release.set()


def test_requests_that_need_the_network_share_one_load(store: FakeStore) -> None:
    store.release.clear()
    service = _service(store)
    waiting = threading.Timer(0.3, store.release.set)
    waiting.start()
    results = _together(lambda: service.load(refresh=True), 4)
    waiting.join()
    assert len(store.calls) == 1
    assert [r.source for r in results] == ["network"] * 4
    assert store.calls[0]["refresh"] is True
    assert store.calls[0]["timeout"] == 5.0


def test_with_nothing_on_disk_a_failure_is_shared_then_remembered(store: FakeStore) -> None:
    offline = CatalogError("cannot reach the catalog")
    offline.__cause__ = NetworkError("timed out")
    store.answer = offline
    service = _service(store)
    results = _together(lambda: service.load(refresh=False), 3)
    assert len(store.calls) == 1
    assert all(isinstance(r, ApiError) and r.code == "offline" and r.status == 503 for r in results)
    assert len({id(r) for r in results}) == 3   # each request raises its own copy

    with pytest.raises(ApiError) as again:
        service.load(refresh=False)   # within the retry window: no new attempt
    assert again.value.code == "offline"
    assert len(store.calls) == 1

    store.answer = _loaded("network", 0)
    assert service.load(refresh=True).source == "network"   # refresh always tries
    assert len(store.calls) == 2


def test_a_request_held_back_until_the_load_failed_gets_the_failure(
    store: FakeStore, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Held back just before it joins, until another request's load has failed: it gets that failure."""
    store.answer = NetworkError("timed out")
    service = _service(store)
    join = service._join
    holding = threading.Event()

    def held_back(**kwargs: Any) -> Any:
        if threading.current_thread().name == "held back":
            holding.set()
            _wait_for(lambda: len(store.calls) == 1 and service._flight is None, timeout=10)
        return join(**kwargs)

    monkeypatch.setattr(service, "_join", held_back)
    answers: list[Any] = []

    def request() -> None:
        try:
            answers.append(service.load(refresh=False))
        except Exception as exc:  # noqa: BLE001
            answers.append(exc)

    held = threading.Thread(target=request, name="held back")
    held.start()
    assert holding.wait(10)
    with pytest.raises(ApiError) as first:
        service.load(refresh=False)   # starts the one load, which fails
    held.join(10)
    assert len(store.calls) == 1
    assert first.value.code == "offline"
    assert len(answers) == 1 and isinstance(answers[0], ApiError) and answers[0].code == "offline"


def test_soon_after_a_failure_a_request_shares_a_refresh_in_flight(
    store: FakeStore, monkeypatch: pytest.MonkeyPatch,
) -> None:
    store.answer = NetworkError("timed out")
    service = _service(store)
    with pytest.raises(ApiError):
        service.load(refresh=False)

    store.answer = _loaded("network", 0)
    store.release.clear()   # the refresh hangs until the request has joined it
    refresh = threading.Thread(target=service.load, kwargs={"refresh": True})
    refresh.start()
    _wait_for(lambda: len(store.calls) == 2)
    join = service._join

    def join_then_release(**kwargs: Any) -> Any:
        flight = join(**kwargs)
        store.release.set()
        return flight

    monkeypatch.setattr(service, "_join", join_then_release)
    try:
        assert service.load(refresh=False).source == "network"
    finally:
        store.release.set()
        refresh.join(10)
    assert len(store.calls) == 2


def test_no_background_retry_soon_after_a_failed_refresh(store: FakeStore) -> None:
    store.disk = _loaded("cache", 2 * HOUR)
    store.answer = _loaded("stale-cache", 2 * HOUR)   # the network failed; load_catalog fell back
    service = _service(store, retry_after=0.3)
    service.load(refresh=False)
    _wait_for(lambda: len(store.calls) == 1 and service._flight is None)
    service.load(refresh=False)
    assert len(store.calls) == 1
    time.sleep(0.35)
    service.load(refresh=False)
    _wait_for(lambda: len(store.calls) == 2)


@pytest.mark.parametrize("error, code", [
    (StoreError("response exceeds 16777216 bytes"), "store_unavailable"),
    (CatalogError("no catalog at https://example.invalid (HTTP 404)"), "store_unavailable"),
    (NetworkError("connection refused"), "offline"),
])
def test_store_errors_are_503s(store: FakeStore, error: Exception, code: str) -> None:
    store.answer = error
    with pytest.raises(ApiError) as caught:
        _service(store).load(refresh=True)
    assert (caught.value.status, caught.value.code) == (503, code)


def test_a_bug_in_the_loader_is_a_500_and_no_request_hangs(store: FakeStore) -> None:
    store.answer = RuntimeError("boom")
    service = _service(store)
    results = _together(lambda: service.load(refresh=True), 2)
    assert all(isinstance(r, ApiError) and r.status == 500 and r.code == "internal" for r in results)


def test_a_bug_in_the_loader_logs_its_traceback_without_the_token(
    store: FakeStore, caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger="monorobot.serve")
    token = "gho_" + "B" * 36
    store.answer = RuntimeError(f"sent Authorization: token {token}")
    with pytest.raises(ApiError) as caught:
        _service(store).load(refresh=True)
    assert token not in caught.value.detail
    assert "loading the catalog failed" in caplog.text and "Traceback" in caplog.text
    assert token not in caplog.text and "token [token]" in caplog.text


def test_events_go_out_when_the_ui_should_fetch_again(store: FakeStore) -> None:
    bus = EventBus()
    sub, _, _ = bus.subscribe()
    service = _service(store, bus)

    store.disk = _loaded("cache", 2 * HOUR)
    store.answer = _loaded("cache", 0)   # a 304: the old copy was still right
    assert service.load(refresh=False).source == "stale-cache"
    event = sub.next(timeout=5)
    assert event is not None and event.topic == "catalog"
    assert event.data["event"] == "updated"
    assert event.data["source"] == "cache"   # nothing changed, but it is no longer stale

    store.answer = _loaded("network", 0, n=3)
    service.load(refresh=True)
    event = sub.next(timeout=5)
    assert event is not None and (event.data["source"], event.data["count"]) == ("network", 3)

    service.load(refresh=True)   # the same catalog again: nothing to tell
    assert sub.next(timeout=0.2) is None


def _wait_for(condition, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("condition not met in time")
        time.sleep(0.01)


def test_versions_carry_what_the_app_declares_or_null() -> None:
    data = _catalog(2).to_dict()
    data["apps"]["acme/app0"]["versions"]["0.1.0"].update(
        permissions={"network": True, "filesystem_write": ["~/datasets"], "gpu": "optional"},
        devices={"required": ["camera"], "optional": []},
        weights_download={"files": 1, "size": 3_000},
    )
    data["apps"]["acme/app1"]["versions"]["0.1.0"]["permissions"] = "everything"
    catalog = Catalog.from_dict(data)

    declared = app_summary(catalog.get("acme/app0"))["latest"]   # type: ignore[arg-type]
    assert declared["permissions"] == {"network": True, "filesystem_write": ["~/datasets"], "gpu": "optional"}
    assert declared["devices"] == {"required": ["camera"], "optional": []}
    assert declared["weights_download"] == {"files": 1, "size": 3_000}

    unknown = app_summary(catalog.get("acme/app1"))["latest"]   # type: ignore[arg-type]
    assert (unknown["permissions"], unknown["devices"], unknown["weights_download"]) == (None, None, None)


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _session(token: str | None = "gho_" + "x" * 36, clock: FakeClock | None = None) -> Session:
    creds = Credentials(token, "wizard", "token") if token else None
    return Session(resolve=lambda: creds, clock=clock or FakeClock())


def test_the_catalog_is_read_without_a_token(store: FakeStore) -> None:
    service = _service(store)
    service.load(refresh=False)
    assert store.reads == [{}] and store.calls[-1] == {"refresh": True, "timeout": 5.0}


def test_search_says_the_catalog_is_public(store: FakeStore) -> None:
    """``access`` and ``private`` are constants now, kept for the 0.5.0 desktop app."""
    answer = _service(store).search(query="", robot=None, refresh=True)
    assert list(answer) == ["source", "fetched_at", "count", "access", "private", "apps"]
    assert (answer["access"], answer["private"]) == ("anonymous", False)


@pytest.mark.parametrize("error, status, code", [
    (StoreOff("The store is off (MONOROBOT_STORE_URL=off). Unset it to use the Robot App Store."), 503,
     "store_unavailable"),
    (StoreUnavailable("no catalog at http://127.0.0.1:9/v1/catalog (HTTP 404)", why="HTTP 404"), 503,
     "store_unavailable"),
])
def test_no_store_and_a_store_without_a_catalog_have_their_codes(
    store: FakeStore, error: Exception, status: int, code: str,
) -> None:
    store.answer = error
    with pytest.raises(ApiError) as caught:
        _service(store).load(refresh=True)
    assert (caught.value.status, caught.value.code) == (status, code)


def _with_versions(**fields: Any) -> Catalog:
    data = _catalog(3).to_dict()
    for i, extra in fields.items():
        data["apps"][f"acme/{i}"]["versions"]["0.1.0"].update(extra)
    return Catalog.from_dict(data)


def test_versions_carry_the_new_listing_fields() -> None:
    catalog = _with_versions(
        app0={
            "also_uses": [{"name": "leader", "type": "hf_so101_leader", "required": True}],
            "notes": "First version.", "remix_of": "acme/wave@0.1.0", "private": True,
            "media": {"icon": "icon.png", "screenshots": ["screenshot-1.png"]},
        },
        app1={"also_uses": []},
        app2={"also_uses": [{"name": "leader"}], "notes": 7, "private": "yes", "media": {"screenshots": "x"}},
    )
    full = app_summary(catalog.get("acme/app0"))   # type: ignore[arg-type]
    assert full["pick"] is None
    assert list(full) == ["id", "handle", "name", "description", "robots", "repo", "pick", "latest"]
    latest = full["latest"]
    assert latest["also_uses"] == [{"name": "leader", "type": "hf_so101_leader", "required": True}]
    assert (latest["notes"], latest["remix_of"], latest["private"]) == ("First version.", "acme/wave@0.1.0", True)
    assert latest["media"] == {"icon": "icon.png", "screenshots": ["screenshot-1.png"]}
    assert list(latest)[-7:] == ["also_uses", "notes", "remix_of", "private", "media", "cameras", "api_keys"]
    assert latest["api_keys"] is None       # a listing from before API keys: it doesn't say

    none = app_summary(catalog.get("acme/app1"))["latest"]   # type: ignore[arg-type]
    assert none["also_uses"] == []          # listed: the app uses no second robot
    unreadable = app_summary(catalog.get("acme/app2"))["latest"]   # type: ignore[arg-type]
    assert unreadable["also_uses"] is None and unreadable["notes"] == "" and unreadable["private"] is False
    assert unreadable["media"] is None

    older = app_detail(_catalog(1).get("acme/app0"))["versions"][0]   # type: ignore[arg-type]
    assert (older["also_uses"], older["notes"], older["remix_of"], older["private"], older["media"]) == (
        None, "", "", False, None,
    )


def test_the_starter_pick_is_read_and_anything_else_is_null() -> None:
    data = _catalog(4).to_dict()
    data["apps"]["acme/app0"]["pick"] = "starter"
    data["apps"]["acme/app1"]["pick"] = "featured"    # a value this engine doesn't know
    data["apps"]["acme/app2"]["pick"] = ["starter"]   # the right word, the wrong type
    catalog = Catalog.from_dict(data)

    def pick(key: str) -> object:
        return app_summary(catalog.get(key))["pick"]   # type: ignore[arg-type]

    assert pick("acme/app0") == "starter"
    assert (pick("acme/app1"), pick("acme/app2"), pick("acme/app3")) == (None, None, None)
    assert app_detail(catalog.get("acme/app0"))["pick"] == "starter"   # type: ignore[arg-type]


def test_listing_fields_the_catalog_rules_refuse_read_as_not_there() -> None:
    # Serve reads these with the catalog's own parsers, so a value the validator refuses never reaches a client.
    catalog = _with_versions(app0={
        "also_uses": [{"name": "leader", "type": "Not A Slug", "required": True}],
        "remix_of": "not a ref", "notes": "x" * 5000,
        "media": {"icon": "../../secret.png", "screenshots": []},
    })
    latest = app_summary(catalog.get("acme/app0"))["latest"]   # type: ignore[arg-type]
    assert (latest["also_uses"], latest["notes"], latest["remix_of"], latest["media"]) == (None, "", "", None)


def test_a_simulated_robot_finds_the_apps_of_the_robot_it_stands_in_for(store: FakeStore) -> None:
    data = _catalog(2).to_dict()
    data["apps"]["acme/app1"]["robots"] = ["lynxmotion_al5d"]
    store.answer = LoadedCatalog(Catalog.from_dict(data), "network", Path("catalog.json"), time.time())
    service = _service(store)

    def ids(robot: str) -> list[str]:
        return [a["id"] for a in service.search(query="", robot=robot, refresh=True)["apps"]]

    assert ids("sim_so101_follower") == ["acme/app0"]
    assert ids("hf_so101_follower") == ["acme/app0"]
    assert ids("sim_so101_leader") == []
    assert ids("lynxmotion_al5d") == ["acme/app1"]
    assert ids("no_such_robot") == []


def test_the_session_reads_credentials_once_a_minute() -> None:
    clock = FakeClock()
    reads: list[int] = []
    token = ["gho_first"]

    def resolve() -> Credentials:
        reads.append(1)
        return Credentials(token[0], "wizard", "token")

    session = Session(resolve=resolve, clock=clock)
    assert session.token() == "gho_first" and session.token() == "gho_first"
    assert len(reads) == 1
    token[0] = "gho_second"
    clock.now += CREDENTIALS_TTL_S - 1
    assert session.token() == "gho_first"
    clock.now += 2
    assert session.token() == "gho_second" and len(reads) == 2


def test_login_and_clear_forget_the_cache_and_the_refusal() -> None:
    clock = FakeClock()
    creds: list[Credentials | None] = [Credentials("gho_old", "wizard", "token")]
    session = Session(resolve=lambda: creds[0], clock=clock)
    assert session.token() == "gho_old"
    session.mark_expired()
    assert session.token() is None and session.expired is True
    creds[0] = Credentials("gho_new", "wizard", "token")
    session.reload()
    assert session.expired is False and session.token() == "gho_new"
    creds[0] = None
    session.clear()
    assert session.token() is None and session.credentials() is None


def test_a_broken_login_reads_as_signed_out() -> None:
    def resolve() -> Credentials:
        raise AuthError("you logged in through the GitHub CLI, but gh is no longer logged in")

    assert Session(resolve=resolve, clock=FakeClock()).token() is None

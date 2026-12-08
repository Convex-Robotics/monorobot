"""Health, request bodies, errors, jobs, events and the store's catalog, against a real serve."""

from __future__ import annotations

import json
from typing import Any

import pytest

from tests.e2e.harness import Engine, FakeGHProcess, Harness, now_ms

NO_JOB = "/v0/jobs/j_000000000000/cancel"


def _app(catalog: dict[str, Any], key: str) -> dict[str, Any]:
    found = [app for app in catalog["apps"] if app["id"] == key]
    assert len(found) == 1, f"{key} not in {[app['id'] for app in catalog['apps']]}"
    return found[0]


def _status(response: bytes) -> int:
    return int(response.split(b" ", 2)[1])


def _body(response: bytes) -> dict[str, Any]:
    return json.loads(response.partition(b"\r\n\r\n")[2])


def _post_head(engine: Engine, path: str, headers: dict[str, str]) -> bytes:
    lines = [f"POST {path} HTTP/1.1", f"Host: {engine.host_header}", f"Authorization: Bearer {engine.token}"]
    lines += [f"{name}: {value}" for name, value in headers.items()]
    return ("\r\n".join(lines) + "\r\n\r\n").encode("ascii")


def test_health_names_the_engine_its_system_uv_and_capabilities(engine, e2e: Harness) -> None:
    eng = engine()
    health = eng.health()
    assert health["engine"] == "monorobot" and health["api"] == "v0"
    assert health["home"] == str(eng.home)
    assert health["engine_id"] is None or isinstance(health["engine_id"], str)
    assert health["os"]["machine"] and health["os"]["system"]
    if not e2e.options.real_uv:
        assert health["uv"] == {"path": eng.uv_path, "version": "0.13.0"}
    missing = e2e.required - set(health["capabilities"])
    assert not missing, f"required capabilities missing from health: {sorted(missing)}"


@pytest.mark.requires("jobs")
def test_request_bodies_are_checked_before_the_route_runs(engine) -> None:
    eng = engine()

    chunked = eng.raw(_post_head(eng, NO_JOB, {"Content-Type": "application/json", "Transfer-Encoding": "chunked"})
                      + b"2\r\n{}\r\n0\r\n\r\n")
    assert _status(chunked) == 411 and _body(chunked)["error"]["code"] == "bad_request"

    too_big = eng.raw(_post_head(eng, NO_JOB, {"Content-Type": "application/json", "Content-Length": "65537"}))
    assert _status(too_big) == 413 and _body(too_big)["error"]["code"] == "too_large"

    text = eng.request("POST", NO_JOB, body=b"{}", headers={"Content-Type": "text/plain"})
    assert text.status == 415 and text.error["code"] == "bad_request"

    array = eng.post(NO_JOB, [])
    assert array.status == 400 and array.error["code"] == "bad_request"
    assert "object" in array.error["detail"] and "array" in array.error["detail"]

    empty = eng.post(NO_JOB, {})
    assert empty.status == 404 and empty.error["code"] == "not_found"


def test_errors_have_one_shape(engine) -> None:
    eng = engine()
    for answer, status, code in (
        (eng.get("/v0/nothing"), 404, "not_found"),
        (eng.request("GET", "/v0/health", token=None), 401, "unauthorized"),
        (eng.request("GET", "/v0/health", token="not-the-token"), 401, "unauthorized"),
        (eng.request("DELETE", "/v0/health"), 405, "method_not_allowed"),
    ):
        assert answer.status == status, answer
        assert set(answer.body) == {"error"}
        assert set(answer.error) == {"code", "message", "detail"}
        assert answer.error["code"] == code and answer.error["message"]
        assert answer.headers["content-type"].startswith("application/json")


@pytest.mark.requires("jobs")
def test_jobs_start_empty_and_unknown_ids_are_not_found(engine) -> None:
    eng = engine()
    assert eng.get("/v0/jobs").body == {"jobs": []}
    assert eng.get("/v0/jobs?active=1").body == {"jobs": []}
    confirm = eng.post("/v0/jobs/j_unknown00000/confirm", {"accept": True, "confirmation_id": "1"})
    for answer in (eng.get("/v0/jobs/j_unknown00000"), confirm):
        assert answer.status == 404 and answer.error["code"] == "not_found"


@pytest.mark.requires("jobs")
def test_events_say_hello_first_and_refuse_a_bad_topic(engine) -> None:
    eng = engine()
    stream = eng.events(["jobs"])
    assert stream.status == 101
    hello = stream.wait("system")
    assert stream.messages[0] is hello
    assert hello["data"]["event"] == "hello" and hello["data"]["api"] == "v0"
    assert hello["data"]["boot"] == eng.health()["boot"]

    refused = eng.events(query="topics=BAD!")
    assert refused.status == 400 and refused.body["error"]["code"] == "bad_request"


def _calls_since(fakegh: FakeGHProcess, since: int) -> list[dict[str, Any]]:
    return fakegh.calls(since)


@pytest.mark.requires("catalog")
def test_signed_out_the_catalog_comes_from_the_store_without_a_token(engine, fakegh: FakeGHProcess) -> None:
    eng = engine()
    since = now_ms()
    answer = eng.get("/v0/catalog")
    assert answer.status == 200, answer
    assert (answer.body["access"], answer.body["private"], answer.body["source"]) == ("anonymous", False, "network")
    calls = _calls_since(fakegh, since)
    assert calls and {(c["area"], c["path"]) for c in calls} == {("store", "/v1/catalog")}
    assert all(c["auth"] is None for c in calls)


@pytest.mark.requires("catalog")
def test_signed_in_the_catalog_still_comes_from_the_store_without_the_token(engine, fakegh: FakeGHProcess) -> None:
    eng = engine(signed_in="e2e-maker")
    since = now_ms()
    answer = eng.get("/v0/catalog")
    assert answer.status == 200, answer
    catalog = answer.body
    assert catalog["access"] == "anonymous" and catalog["private"] is False and catalog["source"] == "network"

    teleop = _app(catalog, "convex-robotics/teleop")
    assert teleop["latest"]["also_uses"] == [{"name": "leader", "type": "hf_so101_leader", "required": True}]
    assert sorted(_app(catalog, "convex-robotics/replay")["robots"]) == ["hf_so101_follower", "lynxmotion_al5d"]
    wave = _app(catalog, "convex-robotics/wave-hello")
    assert wave["latest"]["notes"] == "First version." and wave["latest"]["private"] is True
    assert wave["latest"]["mrbot_url"].startswith(f"{fakegh.base('web')}/convex-robotics/wave-hello/")
    assert _app(catalog, "convex-robotics/legacy")["latest"]["also_uses"] is None
    assert "other-maker/secret-arm" not in {app["id"] for app in catalog["apps"]}

    calls = [c for c in _calls_since(fakegh, since) if c["path"] == "/v1/catalog"]
    assert calls and all(c["area"] == "store" and c["auth"] is None for c in calls)
    assert not [c for c in _calls_since(fakegh, since) if c["area"] in ("raw", "cdn")]


@pytest.mark.requires("catalog")
def test_a_copy_an_older_engine_read_with_the_token_is_dropped(engine) -> None:
    eng = engine(signed_in="e2e-maker")
    assert eng.get("/v0/catalog").status == 200
    meta_path = eng.home / "cache" / "catalog.meta.json"
    meta = json.loads(meta_path.read_text())
    assert "fetched_with_token" not in meta

    eng.stop()
    meta_path.write_text(json.dumps({**meta, "fetched_with_token": True, "token_id": "x"}))
    eng.restart(signed_in=None)
    answer = eng.get("/v0/catalog")
    assert answer.status == 200 and answer.body["source"] == "network", answer
    assert "fetched_with_token" not in json.loads(meta_path.read_text())


@pytest.mark.requires("catalog")
def test_a_busy_store_with_no_copy_is_its_own_refusal(engine, fakegh: FakeGHProcess) -> None:
    eng = engine(signed_in="e2e-maker")
    fakegh.control("ratelimit", {"prefix": "/store/", "count": -1})
    try:
        answer = eng.get("/v0/catalog")
    finally:
        fakegh.control("ratelimit", {"prefix": "/store/", "count": 0})
    assert answer.status == 503 and answer.error["code"] == "store_unavailable"


@pytest.mark.requires("catalog")
def test_offline_with_a_copy_answers_the_copy(engine, fakegh: FakeGHProcess) -> None:
    eng = engine(signed_in="e2e-maker")
    first = eng.get("/v0/catalog")
    assert first.status == 200 and first.body["source"] == "network"
    fakegh.control("offline", {"on": True})
    try:
        answer = eng.get("/v0/catalog?refresh=1")
    finally:
        fakegh.control("offline", {"on": False})
    assert answer.status == 200 and answer.body["source"] == "stale-cache"
    assert answer.body["count"] == first.body["count"] and answer.body["access"] == "anonymous"

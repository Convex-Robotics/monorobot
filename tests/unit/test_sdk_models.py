"""``monorobot.sdk.models``: the one model client, every call against the stand-in OpenRouter on 127.0.0.1."""

from __future__ import annotations

import base64
import io
import json
import logging
import threading
import time
import wave
from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest

from monorobot import proc, switches
from monorobot.sdk import models
from monorobot.sdk.models import (
    PRICES,
    ROLES,
    Box,
    Budget,
    Decision,
    ModelClient,
    ModelError,
    Question,
    Role,
    fits_schema,
    parse_json_answer,
    wav_bytes,
)
from monorobot.sdk.testing.openrouter import BLANKED, Call, Reply, StandIn, example_of

pytestmark = pytest.mark.timeout(60)

KEY = "sk-or-v1-" + "5e4d3c2b1a09f8e7" * 4          # made up, in OpenRouter's shape
HAIKU, SONNET = "anthropic/claude-haiku-5.5", "anthropic/claude-sonnet-5.5"
MOONDREAM, JEV, WHISPER = "moondream/moondream3.1-9b-a2b", "typesafe/jev-1.14", "openai/whisper-large-v3-turbo"
SAY = {"type": "object", "properties": {"say": {"type": "string", "maxLength": 20}}, "required": ["say"],
       "additionalProperties": False}
SAY_SENT = {"type": "object", "properties": {"say": {"type": "string"}}, "required": ["say"],
            "additionalProperties": False}
CHAT = "/api/v1/chat/completions"


@pytest.fixture
def standin() -> Iterator[StandIn]:
    with StandIn(key=KEY) as server:
        yield server


def _client(standin: StandIn, **kw: Any) -> ModelClient:
    return ModelClient(KEY, base_url=standin.url, app="tell-it", **kw)


def _picture(height: int = 480, width: int = 640) -> np.ndarray:
    picture = np.zeros((height, width, 3), np.uint8)
    picture[:, : width // 2] = (200, 30, 30)
    return picture


def _image_bytes(url: str) -> bytes:
    head, data = url.split(",", 1)
    assert head == "data:image/jpeg;base64"
    return base64.b64decode(data)


def _models_called(standin: StandIn, path: str = CHAT) -> list[str | None]:
    return [call.model for call in standin.calls_to(path)]


# --------------------------------------------------------------------------- chat: what goes on the wire


def test_a_chat_sends_the_roles_model_with_system_text_pictures_and_usage(standin: StandIn) -> None:
    answer = _client(standin).chat("pick the red block", system="You write programs.", images=[_picture(900, 2048)],
                                   max_tokens=500)
    assert (answer.text, answer.data, answer.model) == ("OK", None, HAIKU)
    call = standin.calls_to(CHAT)[0]
    assert call.key_matched is True
    assert call.headers["authorization"] == BLANKED
    assert call.headers["http-referer"] == "https://convexrobotics.ai"
    assert call.headers["x-title"] == "tell-it"
    body = call.body
    assert body["model"] == HAIKU and body["max_tokens"] == 500
    assert body["usage"] == {"include": True} and body["reasoning"] == {"effort": "none"}
    assert "response_format" not in body
    system, user = body["messages"]
    assert system == {"role": "system", "content": "You write programs."}
    assert user["role"] == "user"
    assert user["content"][0] == {"type": "text", "text": "pick the red block"}
    import cv2

    sent = cv2.imdecode(np.frombuffer(_image_bytes(user["content"][1]["image_url"]["url"]), np.uint8), 1)
    assert sent.shape[1] == 1024 and sent.shape[0] == 450                      # at most 1,024 px on its long side


def test_a_chat_without_pictures_sends_plain_text_and_no_x_title_without_an_app(standin: StandIn) -> None:
    ModelClient(KEY, base_url=standin.url).chat("hello", role="seer")
    call = standin.calls_to(CHAT)[0]
    assert call.body["messages"] == [{"role": "user", "content": "hello"}]
    assert "x-title" not in call.headers and "reasoning" not in call.body


def test_a_schema_is_sent_strict_and_its_answer_parsed_bare_or_fenced(standin: StandIn) -> None:
    client = _client(standin)
    standin.script.append(Reply.content('{"say": "hi"}'))
    standin.script.append(Reply.content('```json\n{"say": "fenced"}\n```'))
    assert client.chat("x", schema=SAY).data == {"say": "hi"}
    assert client.chat("x", schema=SAY).data == {"say": "fenced"}
    assert standin.calls_to(CHAT)[0].body["response_format"] == {
        "type": "json_schema", "json_schema": {"name": "answer", "strict": True, "schema": SAY_SENT}}


def test_range_and_length_rules_are_checked_here_not_sent(standin: StandIn) -> None:
    # Some providers refuse minimum, maximum and the length rules in a strict schema.
    schema = {"type": "object", "additionalProperties": False, "required": ["p", "say", "steps"],
              "properties": {"p": {"type": "number", "minimum": 0, "maximum": 1},
                             "say": {"type": "string", "maxLength": 5, "minLength": 1},
                             "steps": {"type": "array", "maxItems": 2, "minItems": 1,
                                       "items": {"type": "object", "properties": {
                                           "maximum": {"type": "integer", "maximum": 3}}}}}}
    standin.script.append(Reply.content('{"p": 0.5, "say": "hi", "steps": [{"maximum": 2}]}'))
    assert _client(standin).chat("x", schema=schema).data["say"] == "hi"
    sent = standin.calls_to(CHAT)[0].body["response_format"]["json_schema"]["schema"]
    assert sent == {"type": "object", "additionalProperties": False, "required": ["p", "say", "steps"],
                    "properties": {"p": {"type": "number"}, "say": {"type": "string"},
                                   "steps": {"type": "array", "items": {"type": "object", "properties": {
                                       "maximum": {"type": "integer"}}}}}}
    assert schema["properties"]["p"]["maximum"] == 1              # the caller's schema is left as it was
    for over in ('{"p": 1.5, "say": "hi", "steps": [{"maximum": 2}]}',
                 '{"p": 0.5, "say": "too long", "steps": [{"maximum": 2}]}',
                 '{"p": 0.5, "say": "hi", "steps": [{"maximum": 4}]}',
                 '{"p": 0.5, "say": "hi", "steps": []}'):
        standin.script.extend([Reply.content(over), Reply.content(over)])
        with pytest.raises(ModelError) as caught:
            _client(standin).chat("x", schema=schema)
        assert caught.value.kind == "bad_answer", over


def test_a_400_in_other_words_with_a_schema_asks_once_more_without_it(standin: StandIn) -> None:
    standin.script.append(Reply.error(400, "Invalid parameter: 'maxLength' is not permitted."))
    standin.script.append(Reply.content('{"say": "plain"}'))
    answer = _client(standin).chat("x", schema=SAY)
    assert answer.data == {"say": "plain"} and answer.model == HAIKU
    first, second = standin.calls_to(CHAT)
    assert "response_format" in first.body and "response_format" not in second.body


def test_a_400_without_a_schema_is_not_asked_again(standin: StandIn) -> None:
    standin.script.extend([Reply.error(400, "Bad request"), Reply.error(400, "Bad request")])
    with pytest.raises(ModelError) as caught:
        _client(standin).chat("x")
    assert caught.value.kind == "unavailable"
    assert _models_called(standin) == [HAIKU, SONNET]


def test_the_parser_and_the_schema_check() -> None:
    assert parse_json_answer(' {"a": 1} ') == {"a": 1}
    assert parse_json_answer("```\n[1, 2]\n```") == [1, 2]
    with pytest.raises(ValueError):
        parse_json_answer("Sure! Here it is: {}")
    assert fits_schema(SAY, {"say": "ok"})
    assert not fits_schema(SAY, {"say": "x" * 21})
    assert not fits_schema(SAY, {"say": "ok", "more": 1})
    assert not fits_schema(SAY, {})
    assert not fits_schema({"type": "number", "minimum": 0, "maximum": 1}, 1.5)
    assert not fits_schema({"type": "number"}, True)
    assert fits_schema({"type": ["string", "null"]}, None)
    assert example_of(SAY) == {"say": "ok"}


def test_without_a_provider_for_the_schema_it_asks_once_more_without_it_in_the_same_deadline(
    standin: StandIn,
) -> None:
    standin.no_schema.add(HAIKU)
    standin.script.append(Reply(delay_s=0.3))         # the first try takes most of the deadline
    standin.script.append(Reply.content('{"say": "plain"}'))
    started = time.monotonic()
    answer = _client(standin).chat("x", system="Be brief.", schema=SAY, timeout_s=1.0)
    assert answer.data == {"say": "plain"} and answer.model == HAIKU
    first, second = standin.calls_to(CHAT)
    assert "response_format" in first.body and "response_format" not in second.body
    assert second.model == HAIKU
    assert second.body["messages"][0]["content"].startswith("Be brief.\n\nAnswer with JSON only")
    assert json.dumps(SAY) in second.body["messages"][0]["content"]
    assert time.monotonic() - started < 1.0


def test_the_retry_without_the_schema_counts_against_the_first_deadline(standin: StandIn) -> None:
    standin.no_schema.add(HAIKU)
    standin.script.append(Reply(delay_s=0.25))        # the schema refusal, late
    standin.script.append(Reply(delay_s=5.0))         # the retry hangs: the deadline cuts it
    started = time.monotonic()
    answer = _client(standin).chat("x", schema=SAY, timeout_s=0.5)
    took = time.monotonic() - started
    assert answer.model == SONNET                       # then the fallback, with a fresh deadline
    assert 0.45 < took < 1.0, took


# --------------------------------------------------------------------------- the failure table


@pytest.mark.parametrize(("first", "kind"), [
    (Reply.error(429, "Rate limit exceeded"), "rate_limited"),
    (Reply.error(503, "Overloaded"), "unavailable"),
    (Reply.error(500, "Internal"), "unavailable"),
    (Reply(drop="mid"), "unavailable"),
    (Reply(drop="before"), "unavailable"),
    (Reply.content("not json at all"), "bad_answer"),
    (Reply.content('{"say": 3}'), "bad_answer"),
    (Reply(status=307, body={}, headers={"Location": "/elsewhere"}), "unavailable"),
    (Reply(body={"error": {"code": 502, "message": "provider failed"}}), "unavailable"),
])
def test_a_failure_another_model_may_not_have_goes_to_the_fallback(
    standin: StandIn, first: Reply, kind: str, caplog: pytest.LogCaptureFixture,
) -> None:
    standin.script.append(first)
    with caplog.at_level(logging.INFO, logger="monorobot.models"):
        answer = _client(standin).chat("x", schema=SAY)
    assert answer.model == SONNET and answer.data == {"say": "ok"}
    assert _models_called(standin) == [HAIKU, SONNET]
    assert not standin.calls_to("/elsewhere")                  # a redirect is never followed
    assert f"failed ({kind})" in caplog.text


def test_a_timeout_goes_to_the_fallback(standin: StandIn) -> None:
    standin.script.append(Reply(delay_s=5.0))
    started = time.monotonic()
    answer = _client(standin).chat("x", timeout_s=0.3)
    assert answer.model == SONNET
    assert time.monotonic() - started < 0.8


@pytest.mark.parametrize(("reply", "kind", "words"), [
    (Reply.error(401, "No auth"), "key_rejected",
     "OpenRouter refused the key. Pick another one in Robot App Store, Settings, API keys."),
    (Reply.error(403, "Key disabled"), "key_rejected",
     "OpenRouter refused the key. Pick another one in Robot App Store, Settings, API keys."),
    (Reply.error(402, "Insufficient credits"), "no_credit", "The OpenRouter key has no credit left."),
])
def test_the_key_and_the_credit_never_go_to_the_fallback(
    standin: StandIn, reply: Reply, kind: str, words: str,
) -> None:
    standin.script.append(reply)
    with pytest.raises(ModelError) as caught:
        _client(standin).chat("x")
    assert (caught.value.kind, str(caught.value), caught.value.status) == (kind, words, reply.status)
    assert _models_called(standin) == [HAIKU]


def test_a_wrong_key_is_refused_by_the_stand_in_too(standin: StandIn) -> None:
    with pytest.raises(ModelError) as caught:
        ModelClient("sk-or-v1-" + "0" * 64, base_url=standin.url).chat("x")
    assert caught.value.kind == "key_rejected"


def test_when_the_fallback_fails_too_its_own_kind_is_raised(standin: StandIn) -> None:
    standin.script.extend([Reply.error(429, "busy"), Reply.content("not json")])
    with pytest.raises(ModelError) as caught:
        _client(standin).chat("x", schema=SAY)
    assert (caught.value.kind, caught.value.model) == ("bad_answer", SONNET)
    assert str(caught.value) == "The model's answer couldn't be read."


def test_a_role_without_a_fallback_raises_the_first_failure(standin: StandIn) -> None:
    standin.script.append(Reply.error(503, "down"))
    with pytest.raises(ModelError) as caught:
        _client(standin).transcribe(np.zeros(1600, np.float32), 16000)
    assert (caught.value.kind, str(caught.value)) == ("unavailable", "OpenRouter can't be reached.")
    assert len(standin.calls) == 1


@pytest.mark.parametrize("slow", [Reply(delay_s=5.0), Reply(drip_s=0.1)])
def test_a_call_never_takes_more_than_twice_its_deadline(standin: StandIn, slow: Reply) -> None:
    standin.no_schema.update({HAIKU, SONNET})
    standin.script.extend([slow, Reply(delay_s=5.0), slow, Reply(delay_s=5.0)])
    started = time.monotonic()
    with pytest.raises(ModelError) as caught:
        _client(standin).chat("x", schema=SAY, timeout_s=0.4)
    took = time.monotonic() - started
    assert caught.value.kind == "timeout" and str(caught.value) == "The model took too long to answer."
    assert took < 2 * 0.4 + 0.25, took


@pytest.fixture
def slow_lookup(monkeypatch: pytest.MonkeyPatch) -> Iterator[threading.Event]:
    """Looking up a host name blocks until the test lets it go: like a lookup with the network gone, which
    ignores every socket timeout."""
    import socket

    real = socket.getaddrinfo
    let_go = threading.Event()

    def lookup(*args: Any, **kwargs: Any) -> Any:
        let_go.wait(5.0)
        return real(*args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", lookup)
    yield let_go
    let_go.set()


def test_the_deadline_holds_while_the_host_name_is_looked_up(
    standin: StandIn, slow_lookup: threading.Event,
) -> None:
    started = time.monotonic()
    with pytest.raises(ModelError) as caught:
        _client(standin).transcribe(np.zeros(1600, np.float32), 16000, timeout_s=0.3)
    took = time.monotonic() - started
    assert caught.value.kind == "timeout"
    assert took < 0.6, took
    assert standin.calls == []


def test_cancel_frees_the_worker_of_a_call_still_looking_up_the_host(
    standin: StandIn, slow_lookup: threading.Event,
) -> None:
    client = _client(standin)
    pending = client.background("chat", "x", timeout_s=10.0)
    time.sleep(0.1)
    started = time.monotonic()
    pending.cancel()
    pending._future.exception(timeout=2.0)          # the worker is free again, long before the lookup ends
    assert time.monotonic() - started < 0.5
    assert standin.calls == []
    client.close()


def test_an_answer_over_two_megabytes_is_not_read(standin: StandIn) -> None:
    standin.script.append(Reply.content("x" * (2 * 1024 * 1024 + 10)))
    standin.script.append(Reply.content("y" * (2 * 1024 * 1024 + 10)))
    with pytest.raises(ModelError) as caught:
        _client(standin).chat("x")
    assert caught.value.kind == "bad_answer"


def test_nothing_answering_is_unavailable() -> None:
    closed = StandIn()
    url = closed.url
    closed.close()
    with pytest.raises(ModelError) as caught:
        ModelClient(KEY, base_url=url).chat("x", timeout_s=1.0)
    assert caught.value.kind == "unavailable"


# --------------------------------------------------------------------------- pointing and finding


def test_moondream_points_with_its_own_words_and_one_picture(standin: StandIn) -> None:
    standin.script.append(Reply.json({"points": [{"x": 0.25, "y": 0.75}, {"x": 0.5, "y": 0.5}]}))
    answer = _client(standin).point(_picture(), "the red block")
    assert [(p.x, p.y) for p in answer.points] == [(0.25, 0.75), (0.5, 0.5)]
    assert answer.model == MOONDREAM
    body = standin.calls_to(CHAT)[0].body
    assert body["model"] == MOONDREAM and "response_format" not in body
    (user,) = body["messages"]
    text, image = user["content"]
    assert text == {"type": "text", "text": '/point {"object": "the red block"}'}
    assert image["type"] == "image_url" and _image_bytes(image["image_url"]["url"])[:3] == b"\xff\xd8\xff"


def test_moondream_finds_boxes(standin: StandIn) -> None:
    standin.script.append(Reply.json({"objects": [{"x_min": 0.1, "y_min": 0.2, "x_max": 0.3, "y_max": 0.4}]}))
    answer = _client(standin).detect(_picture(), "block")
    assert answer.boxes == [Box(0.1, 0.2, 0.3, 0.4)]
    assert standin.calls_to(CHAT)[0].body["messages"][0]["content"][0]["text"] == '/detect {"object": "block"}'


def test_nothing_found_is_an_empty_list(standin: StandIn) -> None:
    standin.script.append(Reply.json({"points": []}))
    assert _client(standin).point(_picture(), "a unicorn").points == []


@pytest.mark.parametrize("bad", [{"points": [{"x": 1.5, "y": 0.5}]}, {"points": "here"}, {"dots": []}])
def test_a_point_outside_the_picture_is_a_bad_answer_and_goes_to_the_fallback(standin: StandIn, bad: Any) -> None:
    standin.script.append(Reply.json(bad))
    answer = _client(standin).point(_picture(), "cup")
    assert answer.model == SONNET


def test_the_pointing_fallback_is_a_chat_with_a_schema_for_the_same_shape(standin: StandIn) -> None:
    standin.down.add(MOONDREAM)
    standin.script.extend([Reply(), Reply.json({"points": [{"x": 0.1, "y": 0.9}]})])
    answer = _client(standin).point(_picture(), "the bowl")
    assert answer.model == SONNET and [(p.x, p.y) for p in answer.points] == [(0.1, 0.9)]
    body = standin.calls_to(CHAT)[1].body
    assert body["model"] == SONNET
    point = {"type": "number"}                      # 0 to 1 is checked here, not sent
    assert body["response_format"]["json_schema"]["schema"] == {
        **models.POINT_SCHEMA,
        "properties": {"points": {**models.POINT_SCHEMA["properties"]["points"], "items": {
            **models.POINT_SCHEMA["properties"]["points"]["items"], "properties": {"x": point, "y": point}}}}}
    text = body["messages"][0]["content"][0]["text"]
    assert "fractions of width and height from the top left; an empty list if it is not in the picture" in text
    standin.script.extend([Reply(), Reply.json({"objects": [{"x_min": 0, "y_min": 0, "x_max": 1, "y_max": 1}]})])
    assert _client(standin).detect(_picture(), "the bowl").boxes == [Box(0, 0, 1, 1)]


def test_a_box_turned_inside_out_is_a_bad_answer(standin: StandIn) -> None:
    standin.script.extend([Reply.json({"objects": [{"x_min": 0.9, "y_min": 0, "x_max": 0.1, "y_max": 1}]})] * 2)
    with pytest.raises(ModelError) as caught:
        _client(standin).detect(_picture(), "x")
    assert caught.value.kind == "bad_answer"


# --------------------------------------------------------------------------- decisions


QUESTIONS = {
    "way_clear": Question("noul", "the floor ahead is free for one metre"),
    "where": Question("choice", "where the cup is", ("left", "centre", "right", "none")),
}


def test_jev_gets_the_state_then_the_picture_and_the_questions(standin: StandIn) -> None:
    standin.script.append(Reply.decisions({
        "way_clear": {"type": "noul", "noul": 0.83},
        "where": {"type": "choice", "choice": "right", "probabilities": {"left": 0.1, "centre": 0.2, "right": 0.7},
                  "confidence": 0.7},
    }, cost=0.00004))
    answers = _client(standin).decide(QUESTIONS, image=_picture(100, 120), state=["moving forward", "at 1.2 m"])
    assert answers["way_clear"].kind == "noul" and answers["way_clear"].value == pytest.approx(0.83)
    where = answers["where"]
    assert (where.kind, where.value, where.confidence, where.model) == ("choice", "right", 0.7, JEV)
    assert where.probabilities == {"left": 0.1, "centre": 0.2, "right": 0.7}
    (call,) = standin.calls_to("/api/alpha/decisions")
    assert call.body["model"] == JEV
    texts, picture = call.body["state"][:2], call.body["state"][2]
    assert texts == [{"type": "text", "text": "moving forward"}, {"type": "text", "text": "at 1.2 m"}]
    import cv2

    small = cv2.imdecode(np.frombuffer(_image_bytes(picture["image_url"]["url"]), np.uint8), 1)
    assert min(small.shape[:2]) >= 256                                      # padded for the decider
    assert call.body["questions"] == {
        "way_clear": {"type": "noul", "instructions": "the floor ahead is free for one metre"},
        "where": {"type": "choice", "instructions": "where the cup is",
                  "criteria": {"left": None, "centre": None, "right": None, "none": None}},
    }


def test_the_decisions_fallback_is_a_chat_with_one_field_per_question(standin: StandIn) -> None:
    standin.down.add(JEV)
    standin.script.extend([Reply(), Reply.json({"way_clear": 0.2, "where": "left"})])
    answers = _client(standin).decide(QUESTIONS, state=["stopped"])
    assert (answers["way_clear"].value, answers["where"].value) == (0.2, "left")
    assert answers["where"].model == HAIKU and answers["where"].probabilities is None
    schema = standin.calls_to(CHAT)[0].body["response_format"]["json_schema"]["schema"]
    assert schema["properties"]["way_clear"] == {"type": "number"}      # 0 to 1 is checked here
    assert schema["properties"]["where"] == {"type": "string", "enum": ["left", "centre", "right", "none"]}


@pytest.mark.parametrize("answer", [{"way_clear": {"type": "noul", "noul": 2}},
                                    {"way_clear": {"type": "noul", "noul": 0.5},
                                     "where": {"type": "choice", "choice": "up"}},
                                    {"way_clear": {"type": "noul"}, "where": {"type": "choice", "choice": "left"}}])
def test_a_decision_outside_its_question_is_a_bad_answer(standin: StandIn, answer: dict[str, Any]) -> None:
    standin.script.append(Reply.decisions(answer))
    answers = _client(standin).decide(QUESTIONS)
    assert answers["where"].model == HAIKU


# OpenRouter's answer to a real call of 2026-11-11 (typesafe/jev-1.14, a photo of an SO-101), as it came,
# with the generation id shortened.
REAL_DECISIONS_ANSWER = {
    "model": "typesafe/jev-1.14-20261014",
    "answers": {
        "arm": {"type": "noul", "noul": 0.97},
        "tip": {"type": "choice", "choice": "white", "probabilities": {"white": 0.75, "black": 0.25, "red": 0},
                "confidence": 0.62},
    },
    "usage": {"input_tokens": 1203, "output_tokens": 54, "cost": 5.0526e-05, "is_byok": False,
              "cost_details": {"upstream_inference_cost": 5.0526e-05, "upstream_inference_prompt_cost": 5.0526e-05,
                               "upstream_inference_completions_cost": 0}},
    "id": "gen-dec-...",
    "provider": "TypeSafe",
}


def test_the_real_decisions_answer_is_read_without_the_fallback(standin: StandIn) -> None:
    standin.script.append(Reply(body=REAL_DECISIONS_ANSWER))
    budget = Budget(0.50)
    answers = _client(standin, budget=budget).decide({
        "arm": Question("noul", "Is there a robot arm in the picture?"),
        "tip": Question("choice", "What colour is the tip of the gripper?", ("white", "black", "red")),
    }, image=_picture(100, 120))
    assert answers["arm"] == Decision("noul", 0.97, None, None, JEV)
    assert answers["tip"] == Decision("choice", "white", {"white": 0.75, "black": 0.25, "red": 0.0}, 0.62, JEV)
    assert standin.calls_to(CHAT) == []                                    # no fallback
    assert budget.spent_usd == pytest.approx(5.0526e-05)                    # settled at usage.cost


def test_the_first_decisions_shape_is_still_read(standin: StandIn) -> None:
    standin.script.append(Reply.decisions({"way_clear": {"type": "noul", "value": 0.4}}))
    answers = _client(standin).decide({"way_clear": QUESTIONS["way_clear"]})
    assert answers["way_clear"].value == pytest.approx(0.4) and answers["way_clear"].model == JEV


def test_the_questions_rules() -> None:
    with pytest.raises(ValueError, match="box"):
        Question("box", "where is it")
    with pytest.raises(ValueError):
        Question("choice", "pick", ("only",))
    with pytest.raises(ValueError):
        Question("choice", "pick", tuple(str(i) for i in range(9)))
    with pytest.raises(ValueError):
        Question("noul", "x" * 301)
    with pytest.raises(ValueError):
        Question("noul", "yes?", ("a", "b"))
    assert Question("choice", "pick", ["a", "b"]).options == ("a", "b")


# --------------------------------------------------------------------------- hearing


def test_wav_is_16_bit_mono() -> None:
    tone = np.sin(np.linspace(0, 200 * np.pi, 16000)).astype(np.float32)
    with wave.open(io.BytesIO(wav_bytes(tone, 16000))) as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes()) == (1, 2, 16000, 16000)
        frames = np.frombuffer(wav.readframes(16000), "<i2")
    assert frames.max() > 32000 and frames.min() < -32000
    stereo = np.stack([tone, tone], axis=1)
    assert wav_bytes(stereo, 16000) == wav_bytes(tone, 16000)


def test_transcribe_sends_a_wav_and_reads_the_text(standin: StandIn) -> None:
    standin.script.append(Reply.transcript(" where is the lab? ", cost=0.0003))
    answer = _client(standin).transcribe(np.zeros(32000, np.float32), 16000, language="en")
    assert (answer.text, answer.model, answer.cost_usd) == ("where is the lab?", WHISPER, 0.0003)
    (call,) = standin.calls_to("/api/v1/audio/transcriptions")
    assert call.body["model"] == WHISPER and call.body["language"] == "en"
    assert call.body["input_audio"]["format"] == "wav"
    with wave.open(io.BytesIO(base64.b64decode(call.body["input_audio"]["data"]))) as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getnframes()) == (1, 2, 32000)


def test_at_most_thirty_seconds_of_audio() -> None:
    client = ModelClient(KEY, base_url="http://127.0.0.1:9")
    with pytest.raises(ValueError, match="30"):
        client.transcribe(np.zeros(16000 * 31, np.float32), 16000)
    with pytest.raises(ValueError):
        client.transcribe(np.zeros(0, np.float32), 16000)


# --------------------------------------------------------------------------- money


def test_the_reservation_formula() -> None:
    client = ModelClient(KEY, base_url="http://127.0.0.1:9", roles={"odd": Role(("someone/new", None),
                                                                                price_per_m=(1.0, 2.0))})
    assert client.reservation("writer", HAIKU, "x" * 300, 1, 800) == pytest.approx(
        ((100 + 1600) * 0.10 + 800 * 0.50) / 1e6)
    assert client.reservation("writer", "someone/else", "x" * 30, 0, 100) == pytest.approx((10 * 60 + 100 * 240) / 1e6)
    assert client.reservation("odd", "someone/new", "", 0, 1000) == pytest.approx(1000 * 2.0 / 1e6)
    assert PRICES[JEV] == (0.042, 0.0) and PRICES[SONNET] == (2.0, 10.0)


def test_a_call_settles_at_its_usage_cost(standin: StandIn) -> None:
    budget = Budget(0.50)
    standin.script.append(Reply.content("hi", cost=0.00123))
    answer = _client(standin, budget=budget).chat("x")
    assert answer.cost_usd == pytest.approx(0.00123)
    assert budget.spent_usd == pytest.approx(0.00123) and budget.left_usd == pytest.approx(0.50 - 0.00123)


@pytest.mark.parametrize("reply", [Reply.content("hi", cost=None), Reply.content("hi", usage=False)])
def test_without_usage_a_call_settles_at_its_whole_reservation(standin: StandIn, reply: Reply) -> None:
    budget = Budget(0.50)
    client = _client(standin, budget=budget)
    standin.script.append(reply)
    client.chat("x" * 30, max_tokens=100)
    assert budget.spent_usd == pytest.approx(client.reservation("writer", HAIKU, "x" * 30, 0, 100))


def test_decisions_and_transcriptions_without_usage_settle_at_the_reservation(standin: StandIn) -> None:
    budget = Budget(0.50)
    client = _client(standin, budget=budget)
    standin.script.append(Reply.transcript("hi", cost=None))
    client.transcribe(np.zeros(16000 * 12, np.float32), 16000)               # 12 s: two started 10 s
    assert budget.spent_usd == pytest.approx(0.0004)
    standin.script.append(Reply.decisions({"way_clear": {"type": "noul", "value": 0.9}}))
    client.decide({"way_clear": QUESTIONS["way_clear"]})
    assert budget.spent_usd > 0.0004


@pytest.mark.parametrize(("seconds", "held"), [(3, 0.0002), (10, 0.0002), (10.5, 0.0004), (30, 0.0006)])
def test_a_transcription_holds_two_hundredths_of_a_cent_per_started_ten_seconds(
    standin: StandIn, seconds: float, held: float,
) -> None:
    assert models.AUDIO_USD_PER_10_S == 0.0002
    samples = np.zeros(int(16000 * seconds), np.float32)
    with pytest.raises(ModelError) as caught:
        _client(standin, budget=Budget(held - 0.00001)).transcribe(samples, 16000)
    assert caught.value.kind == "budget" and standin.calls == []
    budget = Budget(held)
    standin.script.append(Reply.transcript("hi", cost=0.00001))
    answer = _client(standin, budget=budget).transcribe(samples, 16000)
    assert answer.cost_usd == pytest.approx(0.00001)
    assert budget.spent_usd == pytest.approx(0.00001)


def test_the_fallback_is_charged_as_well(standin: StandIn) -> None:
    budget = Budget(0.50)
    client = _client(standin, budget=budget)
    standin.script.extend([Reply.error(503, "down"), Reply.content("hi", cost=0.001)])
    answer = client.chat("x", max_tokens=100)
    first = client.reservation("writer", HAIKU, "x", 0, 100)                  # a 5xx may have been billed
    assert budget.spent_usd == pytest.approx(first + 0.001)
    assert answer.cost_usd == pytest.approx(first + 0.001)
    assert client.spent_usd == pytest.approx(first + 0.001)


def test_a_call_past_the_budget_is_never_sent(standin: StandIn) -> None:
    budget = Budget(0.0001)
    with pytest.raises(ModelError) as caught:
        _client(standin, budget=budget).chat("x", max_tokens=800)
    assert caught.value.kind == "budget"
    assert str(caught.value) == "This run has spent its model budget ($0.00)."
    assert standin.calls == []
    with pytest.raises(ModelError) as caught:
        _client(standin, budget=Budget(0.0)).chat("x")
    assert str(caught.value) == "This run has spent its model budget ($0.00)."
    standin_budget = Budget(0.50)
    assert "$0.50" in models.WORDS["budget"].format(max_usd=standin_budget.max_usd)


def test_the_budget_holds_under_threads() -> None:
    budget = Budget(0.50)
    taken: list[bool] = []
    barrier = threading.Barrier(100)

    def take() -> None:
        barrier.wait()
        taken.append(budget.reserve(0.01))

    threads = [threading.Thread(target=take) for _ in range(100)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert taken.count(True) == 50 and budget.left_usd == pytest.approx(0.0)
    for _ in range(50):
        budget.settle(0.01, 0.002)
    assert budget.spent_usd == pytest.approx(0.1) and budget.left_usd == pytest.approx(0.4)


def test_calls_from_many_threads_never_pass_the_budget(standin: StandIn) -> None:
    client = _client(standin, budget=Budget(0.0025))
    worst = client.reservation("writer", HAIKU, "x", 0, 800)               # 0.00040: six fit at once
    standin.cost = None                                                      # each settles at its reservation
    results: list[str] = []

    def call() -> None:
        try:
            client.chat("x")
            results.append("ok")
        except ModelError as exc:
            results.append(exc.kind)

    threads = [threading.Thread(target=call) for _ in range(12)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert results.count("ok") == int(0.0025 // worst) and set(results) <= {"ok", "budget"}
    assert client.budget is not None and client.budget.spent_usd <= 0.0025 + 1e-12


# --------------------------------------------------------------------------- the key stays hidden


def test_the_key_is_nowhere_but_the_header(standin: StandIn, caplog: pytest.LogCaptureFixture) -> None:
    client = _client(standin, budget=Budget(1.0))
    with caplog.at_level(logging.DEBUG):
        client.check_key()
        client.chat("x")
        standin.script.extend([Reply.error(401, f"bad key {KEY}")])
        with pytest.raises(ModelError) as caught:
            client.chat("x")
        standin.script.extend([Reply(delay_s=2.0), Reply(delay_s=2.0)])
        with pytest.raises(ModelError) as timed_out:
            client.chat("x", timeout_s=0.2)
    assert KEY not in repr(client) and KEY not in str(client.__dict__.get("base_url"))
    for error in (caught.value, timed_out.value):
        assert KEY not in str(error) and KEY not in repr(error)
    assert KEY not in caplog.text
    for call in standin.calls:
        assert KEY not in json.dumps(call.body) and KEY not in json.dumps(call.headers)
        assert call.headers["authorization"] == BLANKED


def test_check_key_reads_label_limit_and_usage_and_warns_without_a_limit(
    standin: StandIn, caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.INFO, logger="monorobot.models"):
        info = _client(standin).check_key()
    assert (info["label"], info["limit"], info["usage"]) == ("stand-in", 5.0, 0.25)
    assert "usage $0.25, limit $5.00" in caplog.text and models.NO_LIMIT_WORDS not in caplog.text
    standin.key_info["limit"] = None
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="monorobot.models"):
        _client(standin).check_key()
    assert "This key has no credit limit; set one on OpenRouter." in caplog.text
    assert standin.calls[-1].path == "/api/v1/key" and standin.calls[-1].method == "GET"


def test_the_key_comes_from_the_slot_unless_given(standin: StandIn, monkeypatch: pytest.MonkeyPatch) -> None:
    from monorobot.sdk.api_keys import MissingApiKey

    monkeypatch.setenv("MONOROBOT_API_KEYS", json.dumps({"model": {"provider": "openrouter",
                                                                   "env": "OPENROUTER_API_KEY"}}))
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    ModelClient(base_url=standin.url).chat("x")
    assert standin.calls[-1].key_matched is True
    monkeypatch.delenv("OPENROUTER_API_KEY")
    with pytest.raises(MissingApiKey):
        ModelClient(base_url=standin.url)


@pytest.mark.parametrize("url", ["http://example.com:8080", "http://10.0.0.5:80", "ftp://127.0.0.1:21",
                                 "https://user:pw@openrouter.ai"])
def test_a_base_url_that_could_send_the_key_away_in_the_clear_is_refused(url: str) -> None:
    with pytest.raises(ValueError):
        ModelClient(KEY, base_url=url)


# --------------------------------------------------------------------------- the test address variable


def test_the_models_url_counts_with_the_test_seams_on_loopback(standin: StandIn, switch_env: Any) -> None:
    switch_env(MONOROBOT_TEST_SEAMS="1", MONOROBOT_MODELS_URL=standin.url + "/")
    client = ModelClient(KEY)
    assert client.base_url == standin.url
    client.chat("x")
    assert len(standin.calls) == 1


@pytest.mark.parametrize(("seams", "url", "words"), [
    (None, "http://127.0.0.1:5000", "it counts only with MONOROBOT_TEST_SEAMS=1"),
    ("1", "http://example.com:5000", "only a loopback test server is allowed"),
    ("1", "https://openrouter.evil.example", "only a loopback test server is allowed"),
])
def test_the_models_url_is_ignored_with_a_warning_otherwise(
    switch_env: Any, caplog: pytest.LogCaptureFixture, seams: str | None, url: str, words: str,
) -> None:
    switch_env(MONOROBOT_TEST_SEAMS=seams, MONOROBOT_MODELS_URL=url)
    with caplog.at_level(logging.WARNING, logger="monorobot.switches"):
        client = ModelClient(KEY)
    assert client.base_url == "https://openrouter.ai"
    assert f"ignoring MONOROBOT_MODELS_URL: {words}" in caplog.text


def test_serve_never_passes_the_models_url_to_an_app() -> None:
    assert "MONOROBOT_MODELS_URL" in proc.REFUSED
    env = proc.child_env(environ={"MONOROBOT_MODELS_URL": "http://127.0.0.1:5000", "MONOROBOT_HOME": "/h"})
    assert "MONOROBOT_MODELS_URL" not in env and env["MONOROBOT_HOME"] == "/h"
    assert switches.MODELS_URL_ENV in switches.ALL_VARS


# --------------------------------------------------------------------------- roles, background, close


def test_the_roles_and_their_two_models() -> None:
    assert ROLES["writer"] == Role((HAIKU, SONNET), "none", "low")
    assert ROLES["careful_writer"].models == (SONNET, HAIKU) and ROLES["careful_writer"].reasoning == "low"
    assert ROLES["pointer"].models == (MOONDREAM, SONNET)
    assert ROLES["decider"].models == (JEV, HAIKU)
    assert ROLES["seer"].models == (HAIKU, SONNET)
    assert ROLES["talker"].models == (HAIKU, "openai/gpt-6-luna")
    assert ROLES["hearing"].models == (WHISPER, None)


def test_the_fallback_sends_its_own_reasoning(standin: StandIn) -> None:
    standin.down.add(HAIKU)
    _client(standin).chat("x")
    assert [c.body.get("reasoning") for c in standin.calls_to(CHAT)] == [{"effort": "none"}, {"effort": "low"}]


def test_an_app_may_pass_its_own_roles(standin: StandIn) -> None:
    client = _client(standin, roles={"writer": Role(("someone/else", None))})
    assert client.chat("x").model == "someone/else"
    with pytest.raises(ValueError, match="not a model role"):
        client.chat("x", role="poet")


def test_background_runs_a_call_on_a_worker(standin: StandIn) -> None:
    client = _client(standin)
    pending = client.background("point", _picture(), "cup")
    answer = pending.result(5.0)
    assert pending.done() and answer.points[0].x == 0.5
    with pytest.raises(ValueError):
        client.background("exec", "x")


def test_at_most_four_calls_run_at_once(standin: StandIn) -> None:
    client = _client(standin)
    standin.policy = lambda call: Reply(delay_s=0.3)
    started = time.monotonic()
    pendings = [client.background("chat", f"x{i}", timeout_s=5.0) for i in range(8)]
    for pending in pendings:
        pending.result(5.0)
    took = time.monotonic() - started
    assert 0.55 < took < 1.5, took                      # two rounds of four


def test_a_cancelled_call_drops_its_answer_and_settles_at_its_reservation(standin: StandIn) -> None:
    budget = Budget(0.50)
    client = _client(standin, budget=budget)
    standin.script.append(Reply(delay_s=5.0))
    pending = client.background("chat", "x", max_tokens=100, timeout_s=10.0)
    deadline = time.monotonic() + 2
    while not standin.calls and time.monotonic() < deadline:
        time.sleep(0.01)
    pending.cancel()
    assert pending.done()
    with pytest.raises(ModelError) as caught:
        pending.result(1.0)
    assert caught.value.kind == "cancelled"
    end = time.monotonic() + 2
    while budget.spent_usd == 0 and time.monotonic() < end:
        time.sleep(0.01)
    assert budget.spent_usd == pytest.approx(client.reservation("writer", HAIKU, "x", 0, 100))
    assert len(standin.calls_to(CHAT)) == 1                 # the fallback is not tried


def test_close_cuts_what_is_waiting_and_refuses_what_comes_after(standin: StandIn) -> None:
    client = _client(standin)
    standin.policy = lambda call: Reply(delay_s=5.0)
    pending = client.background("chat", "x", timeout_s=10.0)
    deadline = time.monotonic() + 2
    while not standin.calls and time.monotonic() < deadline:
        time.sleep(0.01)
    started = time.monotonic()
    client.close()
    with pytest.raises(ModelError) as caught:
        pending.result(2.0)
    assert caught.value.kind == "cancelled" and time.monotonic() - started < 1.0
    with pytest.raises(ModelError):
        client.background("chat", "x")
    with pytest.raises(ModelError) as later:
        client.chat("x")
    assert later.value.kind == "cancelled"


def test_each_call_logs_one_line_without_the_prompt_or_the_answer(
    standin: StandIn, caplog: pytest.LogCaptureFixture,
) -> None:
    standin.script.append(Reply.content("the secret answer", cost=0.0005))
    with caplog.at_level(logging.INFO, logger="monorobot.models"):
        _client(standin).chat("the private prompt", role="seer")
    lines = [r.getMessage() for r in caplog.records if r.name == "monorobot.models"]
    assert len(lines) == 1
    assert lines[0].startswith(f"model call: role seer, model {HAIKU}: ") and lines[0].endswith("$0.00050")
    assert "private" not in caplog.text and "secret" not in caplog.text


def test_the_stand_in_records_calls_and_answers_as_scripted() -> None:
    seen: list[Call] = []

    def policy(call: Call) -> dict[str, Any]:
        seen.append(call)
        return {"data": {"label": "from policy", "limit": None, "usage": 0}}

    with StandIn(policy=policy) as server:
        assert ModelClient(KEY, base_url=server.url).check_key()["label"] == "from policy"
    assert seen[0].key_matched is None and seen[0].path == "/api/v1/key"

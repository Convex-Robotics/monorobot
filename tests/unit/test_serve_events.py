from __future__ import annotations

import json
import threading

import pytest

from monorobot.serve import topics
from monorobot.serve.events import Event, EventBus, StreamEnded, StreamOverflowed


def _drain(sub) -> list[int]:
    seqs = []
    while True:
        event = sub.next(timeout=0)
        if event is None:
            return seqs
        seqs.append(event.seq)


def test_events_are_numbered_and_reach_every_subscriber() -> None:
    bus = EventBus()
    a, last_a, _ = bus.subscribe()
    b, _, _ = bus.subscribe()
    assert last_a == 0
    first = bus.publish("apps", {"event": "changed"})
    bus.publish("catalog", {"event": "updated"})
    assert first.seq == 1 and bus.last_seq == 2
    assert _drain(a) == [1, 2]
    assert _drain(b) == [1, 2]
    message = json.loads(first.to_json())
    assert set(message) == {"topic", "seq", "ts", "data"}
    assert message["topic"] == "apps" and isinstance(message["ts"], int)


def test_reconnecting_with_since_replays_what_was_missed() -> None:
    bus = EventBus()
    for i in range(5):
        bus.publish("apps", {"i": i})
    sub, start, resync = bus.subscribe(boot=bus.boot, since=2)
    assert (start, resync) == (2, False)
    assert _drain(sub) == [3, 4, 5]
    bus.publish("apps", {})
    assert _drain(sub) == [6]


def test_a_stream_that_cannot_replay_starts_at_the_current_seq() -> None:
    bus = EventBus()
    for _ in range(4):
        bus.publish("apps", {})
    sub, start, resync = bus.subscribe(boot="another-launch", since=1)
    assert (start, resync) == (4, True)
    bus.publish("apps", {})
    assert _drain(sub) == [5]


def test_events_are_ascii_json_even_with_a_lone_surrogate() -> None:
    # JSON allows "\ud800"; Python decodes it to a str that UTF-8 can't encode.
    text = json.loads('"bad \\ud800 text"')
    event = EventBus().publish("apps", {"name": text})
    wire = event.to_json()
    assert wire.isascii()
    assert json.loads(wire)["data"]["name"] == text


def test_since_is_honoured_only_for_the_same_launch() -> None:
    bus = EventBus()
    bus.publish("apps", {})
    sub, _, resync = bus.subscribe(boot="another-launch", since=0)
    assert resync is True
    assert _drain(sub) == []
    _, _, resync = bus.subscribe(since=0)   # no boot at all
    assert resync is True


def test_since_too_old_or_from_the_future_asks_for_a_resync() -> None:
    bus = EventBus(history=3)
    for _ in range(10):
        bus.publish("apps", {})
    _, _, resync_old = bus.subscribe(boot=bus.boot, since=5)     # 6 and 7 are gone
    _, _, resync_new = bus.subscribe(boot=bus.boot, since=11)
    sub, _, resync_edge = bus.subscribe(boot=bus.boot, since=7)  # 8, 9, 10 are all still here
    assert (resync_old, resync_new, resync_edge) == (True, True, False)
    assert _drain(sub) == [8, 9, 10]


def test_a_slow_client_overflows_after_its_queued_events() -> None:
    bus = EventBus(queue_limit=2)
    sub, _, _ = bus.subscribe()
    for _ in range(3):
        bus.publish("apps", {})
    assert sub.next(timeout=0).seq == 1
    assert sub.next(timeout=0).seq == 2
    with pytest.raises(StreamOverflowed):
        sub.next(timeout=0)


def test_close_delivers_queued_events_then_ends_every_stream() -> None:
    bus = EventBus()
    sub, _, _ = bus.subscribe()
    bus.publish("system", {"event": "stopping"})
    bus.close()
    assert sub.next(timeout=0).data == {"event": "stopping"}
    with pytest.raises(StreamEnded):
        sub.next(timeout=0)
    late, _, _ = bus.subscribe()
    with pytest.raises(StreamEnded):
        late.next(timeout=0)


def test_next_wakes_up_when_an_event_arrives() -> None:
    bus = EventBus()
    sub, _, _ = bus.subscribe()
    timer = threading.Timer(0.05, lambda: bus.publish("apps", {}))
    timer.start()
    try:
        event = sub.next(timeout=5)
    finally:
        timer.cancel()
    assert event is not None and event.seq == 1


def test_unsubscribed_clients_get_nothing_more() -> None:
    bus = EventBus()
    sub, _, _ = bus.subscribe()
    bus.unsubscribe(sub)
    bus.publish("apps", {})
    with pytest.raises(StreamEnded):
        sub.next(timeout=0)


def _drain_events(sub) -> list[Event]:
    events = []
    while True:
        event = sub.next(timeout=0)
        if event is None:
            return events
        events.append(event)


@pytest.mark.parametrize(("text", "expected"), [
    (None, None),
    ("", None),
    ("*", ("*",)),
    ("run/r_1/*", ("run/r_1/*",)),
    ("jobs", ("jobs",)),
    ("jobs,runs,jobs", ("jobs", "runs")),
    ("run/*/log,robots", ("run/*/log", "robots")),
])
def test_topic_filters_that_parse(text, expected) -> None:
    assert topics.parse_filter(text) == expected


@pytest.mark.parametrize(("text", "says"), [
    ("Jobs", "a-z"),                       # upper case
    ("jobs?", "a-z"),                      # a character fnmatch would read as a pattern
    ("jobs,", "a-z"),                      # an empty item
    ("jo bs", "a-z"),
    ("a" * 65, "64"),
    (",".join(f"t{i}" for i in range(33)), "at most 32"),
])
def test_topic_filters_that_are_refused(text, says) -> None:
    with pytest.raises(ValueError, match=says):
        topics.parse_filter(text)


def test_the_longest_filter_allowed_parses() -> None:
    assert topics.parse_filter("a" * 64) == ("a" * 64,)
    assert len(topics.parse_filter(",".join(f"t{i}" for i in range(32)))) == 32


@pytest.mark.parametrize(("patterns", "topic", "delivered"), [
    (None, "apps", True),
    (None, "jobs", True),
    (None, "run/r_1/health", False),       # no filter: everything but run/*
    (None, "run/r_1/telemetry", False),
    (("*",), "run/r_1/telemetry", True),
    (("*",), "apps", True),
    (("run/r_1/*",), "run/r_1/log", True),
    (("run/r_1/*",), "run/r_2/log", False),
    (("run/r_1/*",), "apps", False),
    (("jobs",), "jobs", True),
    (("jobs",), "jobs/extra", False),
    (("jobs",), "system", True),           # system always
    (("run/*/log",), "run/r_9/log", True),
])
def test_which_topics_a_filter_delivers(patterns, topic, delivered) -> None:
    assert topics.wanted(topic, patterns) is delivered


def test_volatile_topics_are_decided_by_the_topic_itself() -> None:
    assert topics.is_volatile(topics.run_log("r_3f9a1c7be2d4"))
    assert topics.is_volatile(topics.run_telemetry("r_1"))
    assert topics.is_volatile(topics.run_health("r_3f9a1c7be2d4"))
    for topic in (topics.RUNS, topics.JOBS, topics.SYSTEM, "run/r_1", "run/r_1/state"):
        assert not topics.is_volatile(topic), topic


def test_run_health_is_volatile_like_logs_and_telemetry() -> None:
    topic = "run/r_3f9a1c7be2d4/health"
    bus = EventBus(queue_limit=4)
    sub, _, _ = bus.subscribe(topics=("runs", "run/*"))
    bus.publish("runs", {"event": "state"})
    health = bus.publish(topic, {"state": "running"})
    assert health.seq is None and json.loads(health.to_json())["seq"] is None
    assert bus.last_seq == 1
    for _ in range(4):
        bus.publish(topic, {"state": "running"})   # the queue is over half full after two of them
    events = _drain_events(sub)                    # no StreamOverflowed: still connected
    assert [(e.topic, e.seq) for e in events] == [("runs", 1), (topic, None), (topic, None)]
    assert sub.dropped == 3
    replay, _, resync = bus.subscribe(boot=bus.boot, since=0, topics=("*",))
    assert resync is False
    assert [e.topic for e in _drain_events(replay)] == ["runs"]   # never replayed


def test_volatile_events_carry_no_seq_and_are_never_replayed() -> None:
    bus = EventBus()
    sub, _, _ = bus.subscribe(topics=("*",))
    bus.publish("apps", {"n": 1})
    tel = bus.publish("run/r_1/telemetry", {"joints": []})
    bus.publish("run/r_1/log", {"lines": []})
    bus.publish("apps", {"n": 2})
    assert tel.seq is None
    assert json.loads(tel.to_json())["seq"] is None
    assert bus.last_seq == 2                 # volatile events are not counted
    assert [(e.topic, e.seq) for e in _drain_events(sub)] == [
        ("apps", 1), ("run/r_1/telemetry", None), ("run/r_1/log", None), ("apps", 2),
    ]
    replay, start, resync = bus.subscribe(boot=bus.boot, since=0, topics=("*",))
    assert (start, resync) == (0, False)
    assert [e.seq for e in _drain_events(replay)] == [1, 2]


def test_a_stalled_client_keeps_its_status_events_while_telemetry_floods(caplog) -> None:
    bus = EventBus(queue_limit=10)
    sub, _, _ = bus.subscribe(topics=("runs", "run/*"))
    with caplog.at_level("WARNING", logger="monorobot.serve"):
        for i in range(1000):
            bus.publish("run/r_1/telemetry", {"i": i})
            if i % 200 == 0:
                bus.publish("runs", {"event": "state", "i": i})
    events = _drain_events(sub)     # no StreamOverflowed: the client is still connected
    runs = [e.data["i"] for e in events if e.topic == "runs"]
    assert runs == [0, 200, 400, 600, 800]
    telemetry = [e for e in events if e.topic == "run/r_1/telemetry"]
    assert 0 < len(telemetry) <= 6          # only while the queue was at most half full
    assert sub.dropped == 1000 - len(telemetry)
    warnings = [r for r in caplog.records if "reads too slowly" in r.getMessage()]
    assert len(warnings) == 1               # logged once, not once per drop


def test_dropped_volatile_events_are_logged_at_most_once_a_minute(caplog) -> None:
    now = [100.0]
    bus = EventBus(queue_limit=2, clock=lambda: now[0])
    sub, _, _ = bus.subscribe(topics=("*",))
    with caplog.at_level("WARNING", logger="monorobot.serve"):
        for _ in range(5):
            bus.publish("run/r_1/log", {})      # two are queued, three dropped
        now[0] += 59
        bus.publish("run/r_1/log", {})
        now[0] += 2
        bus.publish("run/r_1/log", {})
    messages = [r.getMessage() for r in caplog.records if "reads too slowly" in r.getMessage()]
    assert len(messages) == 2
    assert "missed 1 log" in messages[0]
    assert "missed 4 log" in messages[1] and "(5 in all)" in messages[1]
    assert sub.dropped == 5


def test_a_stalled_client_still_overflows_on_status_events() -> None:
    bus = EventBus(queue_limit=4)
    sub, _, _ = bus.subscribe(topics=("*",))
    for _ in range(4):
        bus.publish("run/r_1/telemetry", {})    # queued while the queue is at most half full: three
    assert sub.dropped == 1
    for _ in range(2):
        bus.publish("runs", {})                  # one fits, the next overflows
    events = _drain_events_until_overflow(sub)
    assert [e.topic for e in events] == ["run/r_1/telemetry"] * 3 + ["runs"]


def _drain_events_until_overflow(sub) -> list[Event]:
    events = []
    with pytest.raises(StreamOverflowed):
        while True:
            event = sub.next(timeout=0)
            assert event is not None, "the stream should have overflowed"
            events.append(event)
    return events


def test_a_filter_keeps_other_topics_out_of_the_queue() -> None:
    bus = EventBus(queue_limit=2)
    sub, _, _ = bus.subscribe(topics=("jobs",))
    for _ in range(10):
        bus.publish("apps", {})     # not wanted: never queued, so no overflow
    bus.publish("jobs", {"n": 1})
    bus.publish("system", {"event": "stopping"})
    assert [(e.topic, e.data) for e in _drain_events(sub)] == [
        ("jobs", {"n": 1}), ("system", {"event": "stopping"}),
    ]


def test_no_filter_gets_everything_but_the_run_streams() -> None:
    bus = EventBus()
    sub, _, _ = bus.subscribe()
    for topic in ("apps", "run/r_1/health", "run/r_1/log", "jobs", "runs", "system"):
        bus.publish(topic, {})
    assert [e.topic for e in _drain_events(sub)] == ["apps", "jobs", "runs", "system"]


def test_a_replay_sends_only_the_topics_asked_for() -> None:
    bus = EventBus()
    bus.publish("apps", {})
    bus.publish("jobs", {"n": 1})
    bus.publish("robots", {})
    bus.publish("jobs", {"n": 2})
    bus.publish("system", {"event": "x"})
    sub, start, resync = bus.subscribe(boot=bus.boot, since=1, topics=("jobs",))
    assert (start, resync) == (1, False)
    assert [(e.topic, e.seq) for e in _drain_events(sub)] == [("jobs", 2), ("jobs", 4), ("system", 5)]
    robots, _, _ = bus.subscribe(boot=bus.boot, since=0, topics=("robots",))
    assert [(e.topic, e.seq) for e in _drain_events(robots)] == [("robots", 3), ("system", 5)]

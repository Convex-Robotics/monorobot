"""Unit tests for sdk/module.py: the Module and StreamingModule base classes."""

from __future__ import annotations

import time
from typing import Any

import pytest

from monorobot.sdk.module import Module, StreamingModule
from tests.waiting import until


class _CountingModule(Module):
    def __init__(self, *, name: str | None = None) -> None:
        super().__init__(name=name)
        self.setup_calls = 0
        self.teardown_calls = 0
        self.process_calls = 0
        self.setup_raises = False

    def setup(self) -> None:
        self.setup_calls += 1
        if self.setup_raises:
            raise RuntimeError("setup boom")

    def process(self, inputs: Any) -> Any:
        self.process_calls += 1
        return {"input": inputs, "call": self.process_calls}

    def teardown(self) -> None:
        self.teardown_calls += 1

class _FakeSource:
    def __init__(self) -> None:
        self._data: Any = None
        self._seq = 0

    def push(self, data: Any) -> None:
        self._seq += 1
        self._data = data

    def latest_frame(self) -> tuple[Any, int]:
        return self._data, self._seq

class _CountingStreamingModule(StreamingModule):
    def __init__(self, *, source: Any, rate_hz: float = 100.0) -> None:
        super().__init__(source=source, rate_hz=rate_hz)
        self.setup_calls = 0
        self.teardown_calls = 0
        self.process_calls = 0

    def on_setup(self) -> None:
        self.setup_calls += 1

    def on_teardown(self) -> None:
        self.teardown_calls += 1

    def process(self, data: Any) -> Any:
        self.process_calls += 1
        return f"processed_{data}"

def test_module_default_name_is_class_name():
    m = _CountingModule()
    assert m.name == "_CountingModule"

def test_module_custom_name():
    m = _CountingModule(name="my_mod")
    assert m.name == "my_mod"

def test_module_setup_teardown_idempotent():
    m = _CountingModule()
    m._framework_setup()
    m._framework_setup()
    assert m.setup_calls == 1

    m._framework_teardown()
    m._framework_teardown()
    assert m.teardown_calls == 1

def test_module_teardown_before_setup_is_noop():
    m = _CountingModule()
    m._framework_teardown()
    assert m.teardown_calls == 0
    assert not m.is_setup()

def test_module_is_setup_tracking():
    m = _CountingModule()
    assert not m.is_setup()
    m._framework_setup()
    assert m.is_setup()
    m._framework_teardown()
    assert not m.is_setup()

def test_module_process_returns_result():
    m = _CountingModule()
    m._framework_setup()
    out = m.process("hello")
    assert out == {"input": "hello", "call": 1}

def test_module_metadata_has_expected_fields():
    m = _CountingModule(name="stats")
    md = m.get_metadata()
    assert md["name"] == "stats"
    assert md["class"] == "_CountingModule"
    assert md["is_setup"] is False
    assert md["is_streaming"] is False
    m._framework_setup()
    assert m.get_metadata()["is_setup"] is True

def test_module_teardown_swallows_exceptions():
    class _BadTeardown(_CountingModule):
        def teardown(self) -> None:
            super().teardown()
            raise RuntimeError("teardown boom")
    m = _BadTeardown()
    m._framework_setup()
    m._framework_teardown()
    assert m.teardown_calls == 1

def test_streaming_module_requires_source_or_read_fn():
    with pytest.raises(ValueError, match="read_fn"):
        _CountingStreamingModule(source=None)

def test_streaming_module_accepts_source():
    src = _FakeSource()
    m = _CountingStreamingModule(source=src)
    latest, seq = m.latest_output()
    assert latest is None
    assert seq == 0

def test_streaming_module_pumps_new_frames():
    src = _FakeSource()
    m = _CountingStreamingModule(source=src, rate_hz=100)
    m._framework_setup()
    try:
        src.push("hello")
        for _ in range(50):
            latest, seq = m.latest_output()
            if latest is not None:
                break
            time.sleep(0.01)
        assert latest == "processed_hello"
        assert seq == 1
    finally:
        m._framework_teardown()

def test_streaming_module_skips_when_source_seq_unchanged():
    src = _FakeSource()
    m = _CountingStreamingModule(source=src, rate_hz=200)
    m._framework_setup()
    try:
        src.push("a")
        until(lambda: m.process_calls >= 1, "the first process call")
        first_calls = m.process_calls
        time.sleep(0.2)
        assert m.process_calls == first_calls
    finally:
        m._framework_teardown()

def test_streaming_module_latest_wins_semantics():
    src = _FakeSource()
    m = _CountingStreamingModule(source=src, rate_hz=200)
    m._framework_setup()
    try:
        for i in range(20):
            src.push(f"v{i}")
        latest, seq = until(lambda: (got := m.latest_output())[0] == "processed_v19" and got, "the last value out")
        assert seq == 20
        assert latest == "processed_v19"
    finally:
        m._framework_teardown()

def test_streaming_module_teardown_joins_thread():
    src = _FakeSource()
    m = _CountingStreamingModule(source=src)
    m._framework_setup()
    assert m._thread is not None
    assert m._thread.is_alive()
    m._framework_teardown()
    assert m._thread is None

def test_streaming_module_subscribe_fires_callbacks():
    src = _FakeSource()
    m = _CountingStreamingModule(source=src, rate_hz=100)
    m._framework_setup()
    received = []
    m.subscribe(lambda out, seq: received.append((out, seq)))
    try:
        src.push("boop")
        until(lambda: len(received) >= 1, "a subscriber call")
        assert received[0][0] == "processed_boop"
    finally:
        m._framework_teardown()

def test_streaming_module_unsubscribe():
    src = _FakeSource()
    m = _CountingStreamingModule(source=src, rate_hz=100)
    m._framework_setup()
    received = []
    cb = lambda out, seq: received.append(out)  # noqa: E731
    m.subscribe(cb)
    m.unsubscribe(cb)
    try:
        src.push("hi")
        time.sleep(0.05)
        assert received == []
    finally:
        m._framework_teardown()

def test_streaming_module_survives_process_exception():
    src = _FakeSource()

    class _RaisesOnce(StreamingModule):
        def __init__(self, source, rate_hz=100):
            super().__init__(source=source, rate_hz=rate_hz)
            self.calls = 0

        def process(self, data):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("first-call boom")
            return f"ok:{data}"

    m = _RaisesOnce(source=src)
    m._framework_setup()
    try:
        src.push("a")
        until(lambda: m.calls >= 1, "the first, raising, call")
        src.push("b")
        # An input whose process() raised is read again on the next tick ("ok:a" may come first): wait for b's.
        latest, seq = until(lambda: (got := m.latest_output())[1] >= 2 and got, "the output of the second input")
        assert latest == "ok:b"
        assert seq == 2
    finally:
        m._framework_teardown()

def test_streaming_module_uses_custom_read_fn():
    counter = {"n": 0}

    def _read():
        counter["n"] += 1
        return f"tick_{counter['n']}", counter["n"]

    m = _CountingStreamingModule.__new__(_CountingStreamingModule)
    StreamingModule.__init__(m, source=None, read_fn=_read, rate_hz=100)
    m.setup_calls = m.teardown_calls = m.process_calls = 0
    m._framework_setup()
    try:
        latest, seq = until(lambda: (got := m.latest_output())[1] > 0 and got, "a first output")
        assert latest is not None
    finally:
        m._framework_teardown()

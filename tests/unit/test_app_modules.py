"""Unit tests for App.attach_module / detach_module / modules lifecycle."""

from __future__ import annotations

import pytest
import yaml

from monorobot.sdk.app import App
from monorobot.sdk.app_config import AppConfig
from monorobot.sdk.module import Module


class _StubModule(Module):
    def __init__(self, *, name: str | None = None) -> None:
        super().__init__(name=name)
        self.setup_calls = 0
        self.teardown_calls = 0

    def setup(self) -> None:
        self.setup_calls += 1

    def process(self, x):
        return x

    def teardown(self) -> None:
        self.teardown_calls += 1

class _NoopApp(App):
    default_rate_hz = 30

    def loop(self) -> None:
        pass

@pytest.fixture
def app(tmp_path):
    yaml_path = tmp_path / "robot.yaml"
    yaml_path.write_text(yaml.safe_dump({
        "rate_hz": 30,
        "robot": {"type": "unitree_go2", "isolate": False, "kwargs": {}},
    }))
    return _NoopApp(AppConfig.load(yaml_path))

def test_modules_view_starts_empty(app):
    assert dict(app.modules) == {}

def test_attach_module_registers_and_calls_setup(app):
    m = _StubModule()
    app.attach_module("m1", m)
    assert "m1" in app.modules
    assert m.setup_calls == 1

def test_attach_module_returns_the_module(app):
    m = _StubModule()
    result = app.attach_module("m", m)
    assert result is m

def test_attach_module_rejects_empty_name(app):
    with pytest.raises(ValueError, match="non-empty"):
        app.attach_module("", _StubModule())

def test_attach_module_rejects_duplicate_name(app):
    app.attach_module("m", _StubModule())
    with pytest.raises(ValueError, match="already attached"):
        app.attach_module("m", _StubModule())

def test_modules_view_is_read_only(app):
    app.attach_module("m", _StubModule())
    with pytest.raises(TypeError):
        app.modules["evil"] = _StubModule()  # type: ignore[index]

def test_attach_rolls_back_when_setup_raises(app):
    class _BadSetup(_StubModule):
        def setup(self):
            raise RuntimeError("boom")
    with pytest.raises(RuntimeError, match="boom"):
        app.attach_module("bad", _BadSetup())
    assert "bad" not in app.modules

def test_attach_modules_kwargs_form(app):
    a, b = _StubModule(name="a"), _StubModule(name="b")
    app.attach_modules(mod_a=a, mod_b=b)
    assert set(app.modules) == {"mod_a", "mod_b"}

def test_attach_modules_dict_form(app):
    a, b = _StubModule(name="a"), _StubModule(name="b")
    app.attach_modules({"mod_a": a, "mod_b": b})
    assert set(app.modules) == {"mod_a", "mod_b"}

def test_attach_modules_mixed_dict_and_kwargs(app):
    app.attach_modules({"a": _StubModule()}, b=_StubModule())
    assert set(app.modules) == {"a", "b"}

def test_detach_calls_teardown_and_removes(app):
    m = _StubModule()
    app.attach_module("m", m)
    returned = app.detach_module("m")
    assert returned is m
    assert m.teardown_calls == 1
    assert "m" not in app.modules

def test_detach_unknown_raises(app):
    with pytest.raises(KeyError):
        app.detach_module("nope")

def test_teardown_all_reverses_insertion_order(app):
    order = []
    class _Recording(_StubModule):
        def __init__(self, tag):
            super().__init__(name=tag)
            self.tag = tag
        def teardown(self):
            super().teardown()
            order.append(self.tag)

    for tag in ("a", "b", "c"):
        app.attach_module(tag, _Recording(tag))
    app._teardown_all_modules()
    assert order == ["c", "b", "a"]

def test_teardown_swallows_module_exceptions(app):
    class _Boomer(_StubModule):
        def teardown(self):
            super().teardown()
            raise RuntimeError("crash")

    boom = _Boomer()
    good = _StubModule()
    app.attach_module("boom", boom)
    app.attach_module("good", good)
    app._teardown_all_modules()
    assert good.teardown_calls == 1
    assert boom.teardown_calls == 1
    assert dict(app.modules) == {}

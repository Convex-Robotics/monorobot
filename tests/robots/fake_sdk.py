"""Stand-ins for a robot's Python SDK: an object that records every call, and fake modules put in place for a test.

Built from what ``tests/fake_qi.py`` does for Pepper's ``qi``.
"""

from __future__ import annotations

import os
import sys
import types
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest

from tests.robots.record import Recorder


class Recorded:
    """Every method call on it is recorded, then answered: answers[name](*args, **kwargs) when given, else
    default(name, args, kwargs). before[name]() runs first."""

    def __init__(self, channel: str, recorder: Recorder, *, answers: Mapping[str, Callable[..., Any]] | None = None,
                 before: Mapping[str, Callable[[], None]] | None = None,
                 default: Callable[[str, tuple, dict], Any] = lambda *_: None) -> None:
        self._channel = channel
        self._recorder = recorder
        self._answers = dict(answers or {})
        self._before = dict(before or {})
        self._default = default

    def __getattr__(self, name: str) -> Callable[..., Any]:
        if name.startswith("_"):
            raise AttributeError(name)

        def call(*args: Any, **kwargs: Any) -> Any:
            if name in self._before:
                self._before[name]()
            self._recorder.add(self._channel, name, args, kwargs)
            if name in self._answers:
                return self._answers[name](*args, **kwargs)
            return self._default(name, args, kwargs)

        call.__name__ = name
        return call


def fake_module(name: str, **attrs: Any) -> types.ModuleType:
    """A module called ``name`` holding ``attrs``."""
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


def install_modules(monkeypatch: pytest.MonkeyPatch, modules: Mapping[str, types.ModuleType]) -> None:
    """Put each dotted name and its parents in sys.modules for the test; the monkeypatch takes them out after."""
    for dotted, module in modules.items():
        parts = dotted.split(".")
        for i in range(1, len(parts)):
            parent = ".".join(parts[:i])
            if parent in modules or parent in sys.modules:
                continue
            package = fake_module(parent)
            package.__path__ = []  # type: ignore[attr-defined]
            monkeypatch.setitem(sys.modules, parent, package)
        monkeypatch.setitem(sys.modules, dotted, module)
    for dotted in modules:
        parts = dotted.split(".")
        if len(parts) > 1:
            parent = sys.modules[".".join(parts[:-1])]
            monkeypatch.setattr(parent, parts[-1], sys.modules[dotted], raising=False)


def fake_package_dir(tmp_path: Path, files: Mapping[str, str]) -> Path:
    """Write a package tree ({"xarm/__init__.py": "..."}) under ``tmp_path`` and return its root, for a driver
    process to import from."""
    root = tmp_path / "fake_packages"
    for relative, text in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


def put_on_child_path(monkeypatch: pytest.MonkeyPatch, folder: Path) -> None:
    """Put ``folder`` first on PYTHONPATH, so a driver process started by the test imports from it."""
    current = os.environ.get("PYTHONPATH")
    value = str(folder) if not current else os.pathsep.join((str(folder), current))
    monkeypatch.setenv("PYTHONPATH", value)


__all__ = ["Recorded", "fake_module", "fake_package_dir", "install_modules", "put_on_child_path"]

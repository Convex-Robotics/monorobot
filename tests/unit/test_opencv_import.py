"""OpenCV (``cv2``) is imported under one lock, whichever thread asks first (``monorobot/opencv.py``).

``cv2``'s ``__init__`` takes itself out of ``sys.modules``, imports its native module as ``cv2``, then adds its
Python parts, so a thread importing it while another is still inside can be handed a module that isn't whole.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import ModuleType

import pytest

from tests.sandbox import sandboxed_env

REPO_ROOT = Path(__file__).resolve().parents[2]

_CHILD = r"""
import json, sys, threading
import numpy as np
from monorobot.devices import scan
from monorobot.serve import frames, mjpeg

assert "cv2" not in sys.modules
THREADS = 12
barrier = threading.Barrier(THREADS)
errors = []

def one(i):
    barrier.wait()
    try:
        if i % 3 == 0:
            mjpeg.require_encoder()
        elif i % 3 == 1:
            frames.encode_jpeg(np.zeros((8, 8, 3), np.uint8))
        else:
            scan._import("cv2", "OpenCV", "camera")
    except BaseException as exc:
        errors.append(f"{type(exc).__name__}: {exc}")

threads = [threading.Thread(target=one, args=(i,)) for i in range(THREADS)]
for t in threads:
    t.start()
for t in threads:
    t.join()
print(json.dumps(errors))
"""


def test_cv2_from_many_threads_at_once_in_a_fresh_process(child_home: Path) -> None:
    pytest.importorskip("cv2")
    for _ in range(3):
        done = subprocess.run(
            [sys.executable, "-c", _CHILD], cwd=REPO_ROOT, env=sandboxed_env(child_home),
            capture_output=True, text=True, timeout=120,
        )
        assert done.returncode == 0, done.stderr
        assert json.loads(done.stdout.strip().splitlines()[-1]) == [], done.stdout


def test_load_cv2_imports_under_one_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    from monorobot import opencv

    module = ModuleType("cv2")
    inside, most, calls = [0], [0], []
    count = threading.Lock()

    def slow_import(name: str) -> ModuleType:
        with count:
            calls.append(name)
            inside[0] += 1
            most[0] = max(most[0], inside[0])
        if not hasattr(module, "ready"):
            time.sleep(0.05)
            module.ready = True
        with count:
            inside[0] -= 1
        return module

    monkeypatch.setattr(opencv, "_import", slow_import)
    barrier = threading.Barrier(8)
    got: list[ModuleType] = []

    def ask() -> None:
        barrier.wait()
        got.append(opencv.load_cv2())

    threads = [threading.Thread(target=ask) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert calls == ["cv2"] * 8 and most[0] == 1
    assert len(got) == 8 and all(m is module and m.ready for m in got)


def test_a_failed_import_is_raised_every_time(monkeypatch: pytest.MonkeyPatch) -> None:
    from monorobot import opencv

    tries: list[str] = []

    def missing(name: str) -> ModuleType:
        tries.append(name)
        raise ImportError("No module named 'cv2'")

    monkeypatch.setattr(opencv, "_import", missing)
    for _ in range(2):
        with pytest.raises(ImportError, match="cv2"):
            opencv.load_cv2()
    assert tries == ["cv2", "cv2"]


def test_what_sys_modules_holds_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    from monorobot import opencv

    fake = ModuleType("cv2")
    monkeypatch.setitem(sys.modules, "cv2", fake)
    assert opencv.load_cv2() is fake


def _bare_cv2_imports(source: str) -> list[int]:
    """The lines of ``source`` that import cv2 other than through ``load_cv2()``."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import) and any(alias.name.split(".")[0] == "cv2" for alias in node.names):
            found.append(node.lineno)
        elif isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "cv2" and not node.level:
            found.append(node.lineno)
        elif isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant):
            name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
            if name in ("__import__", "import_module") and str(node.args[0].value).split(".")[0] == "cv2":
                found.append(node.lineno)
    return sorted(found)


@pytest.mark.parametrize(("source", "lines"), [
    ("import cv2\n", [1]),
    ("import numpy as np, cv2 as cv\n", [1]),
    ("from cv2 import imencode\n", [1]),
    ("from cv2.data import haarcascades\n", [1]),
    ("x = __import__('cv2')\n", [1]),
    ("import importlib\ncv = importlib.import_module('cv2')\n", [2]),
    ("def f():\n    import cv2\n    return cv2\n", [2]),
    ("# import cv2\n", []),
    ('"""Docs say: import cv2, or from cv2 import x."""\n', []),
    ("from monorobot.opencv import load_cv2\ncv2 = load_cv2()\n", []),
    ("from .cv2 import thing\n", []),
])
def test_the_scan_sees_every_form_of_a_bare_cv2_import(source: str, lines: list[int]) -> None:
    assert _bare_cv2_imports(source) == lines


def test_no_engine_module_imports_cv2_by_itself() -> None:
    found = []
    for path in sorted((REPO_ROOT / "monorobot").rglob("*.py")):
        if path.name == "opencv.py":
            continue
        source = path.read_text(encoding="utf-8")
        lines = source.splitlines()
        found += [f"{path.relative_to(REPO_ROOT)}:{n}: {lines[n - 1].strip()}" for n in _bare_cv2_imports(source)]
    assert found == []

"""Unit tests for the process side of ``monorobot serve``: stdin, the open-file limit, quiet refusal logs."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from monorobot.serve.runtime import ShellKeyError, _watch_stdin, connection_budget, preload, read_shell_key
from monorobot.serve.server import MAX_CONNECTIONS, RefusalLog
from tests.sandbox import sandboxed_env

# serve's run() in a child so its imports start clean. A meta_path finder records the first import of numpy and
# cv2 (or refuses cv2 with "broken"); closing stdin's pipe after the ready line stops serve.
_RUN_SERVE = """
import io, json, logging, os, sys
order = []
broken = sys.argv[1] == "broken"

class Recorder:
    def find_spec(self, name, path=None, target=None):
        if name in ("numpy", "cv2") and ("import", name) not in order:
            order.append(("import", name))
            if broken and name == "cv2":
                raise ImportError("dlopen(cv2.abi3.so): Library not loaded")
        return None

sys.meta_path.insert(0, Recorder())
logging.basicConfig(level=logging.WARNING, stream=sys.stderr, format="LOG %(message)s")
from monorobot.serve import runtime

r, w = os.pipe()

class Out(io.StringIO):
    def write(self, text):
        if text.startswith(runtime.READY_PREFIX):
            order.append(("ready", ""))
            os.close(w)
        return super().write(text)

code = runtime.run(port=0, stdout=Out(), stdin_fd=r, watch_stdin=True)
print(json.dumps({"code": code, "order": order}))
"""


def _run_serve(child_home: Path, mode: str) -> tuple[dict, str]:
    env = sandboxed_env(child_home, MONOROBOT_SIM_ONLY="1", MONOROBOT_USB_WATCH="0", PYTHONDONTWRITEBYTECODE="1")
    done = subprocess.run([sys.executable, "-c", _RUN_SERVE, mode], env=env, capture_output=True, text=True,
                          timeout=110, check=False, stdin=subprocess.DEVNULL)
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout.strip().splitlines()[-1]), done.stderr


def test_serve_loads_numpy_and_opencv_before_its_ready_line(child_home: Path) -> None:
    """A first camera preview must never stall serve while a Stop may come."""
    result, _ = _run_serve(child_home, "ok")
    order = [tuple(step) for step in result["order"]]
    assert result["code"] == 0
    assert ("import", "cv2") in order and ("import", "numpy") in order
    assert order.index(("import", "cv2")) < order.index(("ready", ""))
    assert order.index(("import", "numpy")) < order.index(("ready", ""))


def test_a_broken_opencv_is_logged_once_and_serve_still_gets_ready(child_home: Path) -> None:
    result, stderr = _run_serve(child_home, "broken")
    assert result["code"] == 0
    assert [tuple(step) for step in result["order"]][-1] == ("ready", "")
    said = [line for line in stderr.splitlines() if line.startswith("LOG ") and "could not be loaded" in line]
    assert len(said) == 1, stderr
    assert "OpenCV" in said[0] and "Library not loaded" in said[0]


# Serve in a child, with every signal handler wrapped so an Event.set() inside one is noted. SIGTERM comes 0.2 s
# after the ready line.
_SIGNALLED_SERVE = """
import io, json, os, signal, sys, threading
from monorobot.serve import runtime

in_handler = [False]
set_in_handler = []

class Watched(threading.Event):
    def set(self):
        if in_handler[0]:
            set_in_handler.append(True)
        super().set()

threading.Event = Watched
real_signal = signal.signal

def wrapping(sig, handler):
    if not callable(handler):
        return real_signal(sig, handler)
    def wrapped(signum, frame):
        in_handler[0] = True
        try:
            handler(signum, frame)
        finally:
            in_handler[0] = False
    return real_signal(sig, wrapped)

signal.signal = wrapping

class Out(io.StringIO):
    def write(self, text):
        if text.startswith(runtime.READY_PREFIX):
            threading.Timer(0.2, os.kill, (os.getpid(), signal.SIGTERM)).start()
        return super().write(text)

code = runtime.run(port=0, stdout=Out(), stdin_fd=None, watch_stdin=False)
print(json.dumps({"code": code, "set_in_handler": bool(set_in_handler)}))
"""


def test_serves_signal_handler_only_notes_the_signal_and_its_main_loop_stops_it(child_home: Path) -> None:
    """A handler that sets an Event can deadlock: the signal may land while the main thread holds that Event's lock
    inside its own timed wait."""
    env = sandboxed_env(child_home, MONOROBOT_SIM_ONLY="1", MONOROBOT_USB_WATCH="0", PYTHONDONTWRITEBYTECODE="1")
    done = subprocess.run([sys.executable, "-c", _SIGNALLED_SERVE], env=env, capture_output=True, text=True,
                          timeout=110, check=False, stdin=subprocess.DEVNULL)
    assert done.returncode == 0, done.stderr[-2000:]
    result = json.loads(done.stdout.strip().splitlines()[-1])
    assert result == {"code": 0, "set_in_handler": False}


def test_preload_swallows_any_error_and_says_what_loaded(caplog: pytest.LogCaptureFixture) -> None:
    asked: list[str] = []

    def fake_import(name: str) -> object:
        asked.append(name)
        if name == "cv2":
            raise RuntimeError("cv2 is half installed")
        return object()

    with caplog.at_level(logging.WARNING, logger="monorobot.serve"):
        assert preload(fake_import) == ["numpy"]
    assert asked == ["numpy", "cv2"]
    assert [r.getMessage() for r in caplog.records] == [
        "OpenCV could not be loaded (RuntimeError: cv2 is half installed); serve goes on without it",
    ]


def test_a_non_blocking_stdin_pipe_is_watched_until_it_really_closes() -> None:
    # A parent may hand over a pipe with O_NONBLOCK set: "nothing to read yet" is not the end.
    r, w = os.pipe()
    os.set_blocking(r, False)
    ended = threading.Event()
    watcher = threading.Thread(target=_watch_stdin, args=(r, lambda _why: ended.set()), daemon=True)
    watcher.start()
    try:
        assert not ended.wait(0.5)
        os.write(w, b"anything the parent writes is ignored\n")
        assert not ended.wait(0.3)
        os.close(w)
        w = -1
        assert ended.wait(5)
    finally:
        if w >= 0:
            os.close(w)
        watcher.join(timeout=5)
        os.close(r)


def test_a_blocking_stdin_pipe_ends_when_the_parent_closes_it() -> None:
    r, w = os.pipe()
    ended = threading.Event()
    watcher = threading.Thread(target=_watch_stdin, args=(r, lambda _why: ended.set()), daemon=True)
    watcher.start()
    try:
        assert not ended.wait(0.3)
        os.close(w)
        assert ended.wait(5)
    finally:
        watcher.join(timeout=5)
        os.close(r)


def test_the_open_file_limit_is_raised_from_a_finder_launch() -> None:
    # Run in a child so this test process keeps its own limit.
    script = (
        "import resource\n"
        "from monorobot.serve.runtime import raise_fd_limit\n"
        "soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)\n"
        "resource.setrlimit(resource.RLIMIT_NOFILE, (min(256, hard), hard))\n"
        "got = raise_fd_limit()\n"
        "print(got, resource.getrlimit(resource.RLIMIT_NOFILE)[0], hard == resource.RLIM_INFINITY, hard)\n"
    )
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True, timeout=60)
    got, now, unlimited, hard = out.stdout.split()
    expected = 4096 if unlimited == "True" else min(4096, int(hard))
    assert int(got) == int(now) == expected


@pytest.mark.parametrize("limit, budget", [
    (None, MAX_CONNECTIONS),
    (4096, MAX_CONNECTIONS),
    (2**63 - 1, MAX_CONNECTIONS),   # RLIM_INFINITY
    (256, 64),
    (20, 16),
])
def test_the_connection_budget_stays_well_inside_the_open_file_limit(limit: int | None, budget: int) -> None:
    assert connection_budget(limit) == budget


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]


def test_refusals_warn_once_per_kind_per_window_then_say_how_many_were_held_back(caplog) -> None:
    caplog.set_level(logging.DEBUG, logger="monorobot.serve")
    clock = _Clock()
    refusals = RefusalLog(window=60, clock=clock)
    assert refusals.should_warn("bad_origin") is True
    assert [refusals.should_warn("bad_origin") for _ in range(500)] == [False] * 500
    assert refusals.should_warn("bad_host") is True   # each kind has its own window
    assert _warnings(caplog) == []

    clock.now += 61
    assert refusals.should_warn("bad_origin") is True
    assert _warnings(caplog) == ["refused 500 more (bad_origin) since the last warning"]

    refusals.should_warn("bad_origin")
    refusals.flush()   # serve is stopping
    assert _warnings(caplog)[-1] == "refused 1 more (bad_origin) since the last warning"
    assert len(_warnings(caplog)) == 2   # bad_host held nothing back


KEY = "Ab3dEf9hJk2L" + "x" * 31   # 43 URL-safe characters


def test_the_shell_key_is_the_first_line_and_the_rest_stays_in_the_pipe() -> None:
    r, w = os.pipe()
    try:
        os.write(w, KEY.encode() + b"\r\nwhat follows\n")
        assert read_shell_key(r, timeout=2) == KEY
        assert os.read(r, 100) == b"what follows\n"   # left for the stdin watcher
    finally:
        os.close(r)
        os.close(w)


def test_the_shell_key_waits_on_a_non_blocking_pipe() -> None:
    r, w = os.pipe()
    os.set_blocking(r, False)
    writer = threading.Timer(0.2, lambda: os.write(w, KEY.encode() + b"\n"))
    writer.start()
    try:
        assert read_shell_key(r, timeout=5) == KEY
    finally:
        writer.join()
        os.close(r)
        os.close(w)


@pytest.mark.parametrize(("data", "says"), [
    (b"", "stdin closed before the shell key line"),
    (b"too-short\n", "43 URL-safe characters"),
    (KEY.encode() + b"!\n", "43 URL-safe characters"),
    (b"k" * 200 + b"\n", "too long"),
])
def test_a_bad_shell_key_line_is_refused_without_echoing_it(data: bytes, says: str) -> None:
    r, w = os.pipe()
    os.write(w, data)
    os.close(w)
    try:
        with pytest.raises(ShellKeyError, match=says) as caught:
            read_shell_key(r, timeout=2)
        assert data.strip().decode() not in str(caught.value) or not data.strip()
    finally:
        os.close(r)


def test_no_shell_key_in_time_is_refused() -> None:
    r, w = os.pipe()
    try:
        with pytest.raises(ShellKeyError, match="within 0.2 s"):
            read_shell_key(r, timeout=0.2)
    finally:
        os.close(r)
        os.close(w)

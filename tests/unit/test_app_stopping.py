"""``App.stopping`` and ``App.wait_stopping``: True once the run ends, for every reason a run ends."""

from __future__ import annotations

import os
import signal
import threading
import time
from typing import Any

import pytest

from monorobot.hal.rpc_protocol import StoppedByUser
from monorobot.sdk import app as app_module
from monorobot.sdk.app import App, on_stdin_closed
from monorobot.sdk.app_config import AppConfig

pytestmark = pytest.mark.timeout(30)


class _Robot:
    """An isolated robot's proxy, faked: it records calls; once latched it refuses moves."""

    HOLDS_WHEN_LATCHED = False

    def __init__(self) -> None:
        self.latched = False
        self.died_callbacks: list[Any] = []
        self.exit_effect = None

    def stop_and_latch(self, timeout_s: float | None = None) -> None:
        self.latched = True

    def emergency_stop(self) -> None:
        pass

    def move_joints(self, joints: list[float]) -> bool:
        if self.latched:
            raise StoppedByUser("[_Robot.move_joints] stopped")
        return True

    def on_died(self, callback: Any) -> None:
        self.died_callbacks.append(callback)

    def close(self) -> None:
        pass


@pytest.fixture(autouse=True)
def fresh_stdin(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(App, "stdin_closed", threading.Event())
    monkeypatch.setattr(App, "stdin_latched", threading.Event())
    monkeypatch.setattr(App, "stdin_watched", threading.Event())
    monkeypatch.setattr(app_module, "_signal_self", lambda signum: None)

    def arm_deadline() -> threading.Timer:
        timer = threading.Timer(60.0, lambda: None)
        timer.daemon = True
        return timer

    monkeypatch.setattr(app_module, "_arm_deadline", arm_deadline)


class _Watched(App):
    """Runs at 100 Hz; ``act(app)`` runs once at tick 2; a thread notes when ``stopping`` turned True."""

    def __init__(self, act: Any) -> None:
        super().__init__(AppConfig.from_dict({"rate_hz": 100, "robot": {"type": "sim_so101_follower"}}))
        self.act = act
        self.fake = _Robot()
        self.seen_at: float | None = None
        self.acted_at: float | None = None
        self.stopping_in_loop: list[bool] = []

    def build_robot(self) -> Any:
        return self.fake

    def setup(self) -> None:
        def watch() -> None:
            if self.wait_stopping(20.0):
                self.seen_at = time.monotonic()

        self.watcher = threading.Thread(target=watch, daemon=True)
        self.watcher.start()

    def loop(self) -> None:
        self.stopping_in_loop.append(self.stopping)
        if self.tick == 2:
            self.acted_at = time.monotonic()
            self.act(self)
        if self.tick > 400:
            raise AssertionError("the run never ended")


def _run(act: Any) -> _Watched:
    app = _Watched(act)
    assert not app.stopping
    app.run()
    app.watcher.join(timeout=5)
    assert app.stopping
    assert app.seen_at is not None and app.acted_at is not None
    assert app.seen_at - app.acted_at < 0.5
    assert not any(app.stopping_in_loop[:2])
    return app


def test_finish_sets_it() -> None:
    app = _run(lambda app: app.finish())
    assert app.error is None


def test_ctrl_c_sets_it() -> None:
    app = _run(lambda app: os.kill(os.getpid(), signal.SIGINT))
    assert app._user_asked


def test_sigterm_sets_it() -> None:
    _run(lambda app: os.kill(os.getpid(), signal.SIGTERM))


def test_the_end_of_stdin_sets_it() -> None:
    app = _run(lambda app: threading.Thread(target=on_stdin_closed).start())
    assert app.fake.latched


def test_a_stop_that_refuses_a_command_sets_it() -> None:
    def stop(app: _Watched) -> None:
        app.fake.latched = True                        # serve's Stop latched the driver
        app.robot.move_joints([0.0] * 5)

    app = _run(stop)
    assert isinstance(app.stopped, StoppedByUser) and app.error is None


def test_a_component_death_sets_it() -> None:
    def die(app: _Watched) -> None:
        for callback in app.fake.died_callbacks:
            callback(RuntimeError("the driver's process ended"))

    app = _run(die)
    assert app.died is not None


def test_a_failure_in_loop_sets_it() -> None:
    def fail(app: _Watched) -> None:
        raise ValueError("a bug")

    app = _run(fail)
    assert isinstance(app.error, ValueError)


def test_a_failure_in_setup_sets_it() -> None:
    class _Fails(App):
        def build_robot(self) -> Any:
            return _Robot()

        def setup(self) -> None:
            raise ValueError("no")

    app = _Fails(AppConfig.from_dict({"rate_hz": 100, "robot": {"type": "sim_so101_follower"}}))
    assert app.run() == 1
    assert app.stopping and app.wait_stopping(0.0)


def test_it_never_goes_back_and_wait_times_out_before() -> None:
    app = App(AppConfig.from_dict({"robot": {"type": "sim_so101_follower"}}))
    t0 = time.monotonic()
    assert app.wait_stopping(0.15) is False
    assert 0.12 < time.monotonic() - t0 < 0.6
    app._request_stop = True
    app._request_stop = False
    assert app.stopping and app.wait_stopping(0.0)


def test_a_stdin_close_before_the_app_runs_reads_as_stopping() -> None:
    app = App(AppConfig.from_dict({"robot": {"type": "sim_so101_follower"}}))
    App.stdin_closed.set()
    assert app.stopping


def test_the_inbox_is_made_once_and_wakes_on_stopping(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "in.jsonl"
    path.write_bytes(b"")
    monkeypatch.setenv("MONOROBOT_RUN_INPUT", str(path))
    app = App(AppConfig.from_dict({"robot": {"type": "sim_so101_follower"}}))
    assert app.inbox is app.inbox and app.inbox.source == "run"
    threading.Timer(0.1, app.finish).start()
    t0 = time.monotonic()
    assert app.inbox.wait(10.0) == []
    assert time.monotonic() - t0 < 0.6


def test_an_app_with_its_own_stopping_done_and_inbox_names_still_runs() -> None:
    """Apps built before these properties existed use the plain names for their own things.

    One shipped app has a method ``_stopping()`` and calls it from its loop; the engine's own private
    fields must not hide it, or every call raises "'Event' object is not callable".
    """

    class _OwnNames(App):
        def __init__(self) -> None:
            super().__init__(AppConfig.from_dict({"rate_hz": 100, "robot": {"type": "sim_so101_follower"}}))
            self._done = "the app's own"
            self._inbox = ["the app's own"]
            self._inbox_lock = "the app's own"
            self._stop_asked = "the app's own"
            self.calls = 0

        def _stopping(self) -> bool:
            self.calls += 1
            return self.tick >= 3

        def build_robot(self) -> Any:
            return _Robot()

        def loop(self) -> None:
            if self._stopping():
                self.finish()
            if self.tick > 400:
                raise AssertionError("the run never ended")

    app = _OwnNames()
    assert not app.stopping
    assert app.run() == 0
    assert app.error is None and app.calls >= 3
    assert app.stopping and app._stopping() is True
    assert app._done == "the app's own" and app._inbox == ["the app's own"]


def test_the_sdk_package_still_imports_no_new_module() -> None:
    import subprocess
    import sys

    code = ("import sys, monorobot.sdk; "
            "print(sorted(m for m in ('monorobot.sdk.inbox', 'monorobot.sdk.models', 'monorobot.sdk.motion') "
            "if m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[]"

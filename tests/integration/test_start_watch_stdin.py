"""``monorobot start --watch-stdin``: the end of stdin is a Stop.

On the close the SDK first latches every robot (``stop_and_latch``), so nothing the app sends afterwards moves it,
not even ``on_shutdown()``. The first tests drive ``on_stdin_closed`` in this process with fake robots.
"""

from __future__ import annotations

import json
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from examples.custom_robot.fake_arm import FakeArm  # importing it registers "fake_arm"
from monorobot.hal.adapters.hf_so101.follower import REST_POSE_DEG
from monorobot.hal.proxy import RpcTimeoutError, StoppedByUser
from monorobot.hal.rpc_protocol import LATCHED_ERROR
from monorobot.sdk import app as app_module
from monorobot.sdk.app import STDIN_CLOSED_EXIT_CODE, App, on_stdin_closed
from monorobot.sdk.app_config import AppConfig
from tests.sandbox import sandboxed_env, signals_blocked

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX pipes and driver processes")

REPO_ROOT = Path(__file__).resolve().parents[2]
APPS = REPO_ROOT / "tests" / "fixtures" / "apps"
ROBOT_ID = "sim-follower-1"
WORK_DEG = [0.0, -40.0, 20.0, 20.0, 0.0]            # the far_shutdown app's work pose
REST_DEG = [0.0, REST_POSE_DEG["shoulder_lift"], REST_POSE_DEG["elbow_flex"], REST_POSE_DEG["wrist_flex"], 0.0]


class _Proxy:
    """An isolated robot's proxy that records every call; once latched it refuses moves with ``StoppedByUser``.

    ``refusing`` is the driver's side, latched by this app or by serve. ``latched`` is ``AdapterProxy.latched``, set
    only by this app's own ``stop_and_latch``. ``HOLDS_WHEN_LATCHED`` is False: its close may still move.
    """

    HOLDS_WHEN_LATCHED = False

    def __init__(self, calls: list[str], name: str, effect: str | None = None) -> None:
        self.calls, self.name, self.latched, self.refusing = calls, name, False, False
        self.effect, self.exit_effect = effect, None       # what close() reports, as AdapterProxy.exit_effect

    def stop_and_latch(self, timeout_s: float | None = None) -> None:
        self.latched = self.refusing = True
        self.calls.append(f"{self.name}.stop_and_latch")

    def emergency_stop(self) -> None:
        self.calls.append(f"{self.name}.emergency_stop")

    def move_joints(self, joints: list[float]) -> bool:
        if self.refusing:
            self.calls.append(f"{self.name}.move_joints refused")
            raise StoppedByUser(f"[_Proxy.move_joints] {LATCHED_ERROR}")
        self.calls.append(f"{self.name}.move_joints")
        return True

    def close(self) -> None:
        self.calls.append(f"{self.name}.close")
        self.exit_effect = self.effect


class _InProcess:
    """A robot in the app's own process: no ``close`` and no latch."""

    def __init__(self, calls: list[str]) -> None:
        self.calls = calls

    def emergency_stop(self) -> None:
        self.calls.append("here.emergency_stop")

    def connect(self) -> bool:
        return True

    def disconnect(self) -> None:
        self.calls.append("here.disconnect")


class _Ended(Exception):
    """Raised by the patched process exit: the process would have ended here."""


@pytest.fixture
def hooks(monkeypatch: pytest.MonkeyPatch):
    """A fresh ``App.stdin_closed``; the process exit and SIGTERM recorded instead of done; no deadline left armed."""
    calls: list[str] = []
    timers: list[threading.Timer] = []
    monkeypatch.setattr(App, "stdin_closed", threading.Event())
    monkeypatch.setattr(App, "stdin_latched", threading.Event())
    monkeypatch.setattr(App, "stdin_watched", threading.Event())

    def exit_process(code: int) -> None:
        calls.append(f"exit {code}")
        raise _Ended

    def arm_deadline() -> threading.Timer:
        timer = threading.Timer(60.0, lambda: None)
        timer.start()
        timers.append(timer)
        return timer

    monkeypatch.setattr(app_module, "_exit_process", exit_process)
    monkeypatch.setattr(app_module, "_signal_self", lambda signum: calls.append(f"signal {signum}"))
    monkeypatch.setattr(app_module, "_arm_deadline", arm_deadline)
    yield calls
    for timer in timers:
        timer.cancel()


def _config(*, peer: bool = False) -> AppConfig:
    data: dict[str, Any] = {"rate_hz": 100, "robot": {"type": "sim_so101_follower"}}
    if peer:
        data["also_uses"] = [{"name": "leader", "type": "sim_so101_leader"}]
    return AppConfig.from_dict(data)


class _Fakes(App):
    """Builds fake robots; ``on_shutdown()`` moves the robot, as the far_shutdown app does."""

    def __init__(self, config: AppConfig, calls: list[str], *, here: bool = False, close_after: int = 0) -> None:
        super().__init__(config)
        self.calls, self.here, self.close_after = calls, here, close_after

    def build_robot(self) -> Any:
        return _InProcess(self.calls) if self.here else _Proxy(self.calls, "robot")

    def build_peers(self) -> dict[str, Any]:
        self.calls.append("build_peers")
        peers = {"leader": _Proxy(self.calls, "leader")} if self.config.also_uses else {}
        for peer in peers.values():
            self._guard(peer)
        return peers

    def setup(self) -> None:
        self.calls.append("setup")

    def loop(self) -> None:
        if self.close_after and self.tick == self.close_after:
            threading.Thread(target=on_stdin_closed).start()      # as the stdin thread does
        if self.tick > 500:
            self.finish()

    def on_shutdown(self) -> None:
        self.calls.append("on_shutdown")
        self.robot.move_joints([1.0] * 5)


def test_the_close_latches_every_robot_before_the_app_can_move_one_again(hooks: list[str]) -> None:
    app = _Fakes(_config(peer=True), hooks, close_after=3)
    assert app.run() == 0
    latched = hooks.index("robot.stop_and_latch"), hooks.index("leader.stop_and_latch")
    assert hooks.index("on_shutdown") > max(latched)            # only once every latch returned
    assert "robot.move_joints refused" in hooks                 # on_shutdown()'s move
    assert "robot.move_joints" not in hooks
    assert hooks[-2:] == ["leader.close", "robot.close"]
    assert app.tick < 100                                       # the loop ended at the close
    assert not any(call.startswith("signal") for call in hooks)  # it ended the loop as SIGTERM would


class _SlowClose(_Proxy):
    """A proxy whose close takes ``CLOSE_S``, as a driver's does, noting when it began and ended.

    ``HOLDS_WHEN_LATCHED`` as ``AdapterProxy`` has it: True when a latched close moves nothing (the SO-101 followers),
    False when it may still move (a leader whose latch only cut its torque, Pepper's ``rest()``).
    """

    CLOSE_S = 0.3

    def __init__(
        self, calls: list[str], name: str, times: dict[str, float], *, holds: bool, latch_fails: bool = False,
    ) -> None:
        super().__init__(calls, name, "hold" if holds else None)
        self.times, self.HOLDS_WHEN_LATCHED, self.latch_fails = times, holds, latch_fails

    def stop_and_latch(self, timeout_s: float | None = None) -> None:
        if self.latch_fails:            # as AdapterProxy: the RPC raises (a timeout, an error, a dead driver)
            self.calls.append(f"{self.name}.stop_and_latch failed")
            raise RpcTimeoutError(f"[{self.name}.stop_and_latch] no reply")
        super().stop_and_latch(timeout_s)

    def close(self) -> None:
        self.times[f"{self.name} began"] = time.monotonic()
        time.sleep(self.CLOSE_S)
        super().close()
        self.times[f"{self.name} ended"] = time.monotonic()


class _SlowFakes(_Fakes):
    def __init__(
        self, config: AppConfig, calls: list[str], *, robot_holds: bool, close_after: int = 0,
        latch_fails: bool = False,
    ) -> None:
        super().__init__(config, calls, close_after=close_after)
        self.robot_holds, self.latch_fails, self.times = robot_holds, latch_fails, {}

    def build_robot(self) -> Any:
        return _SlowClose(self.calls, "robot", self.times, holds=self.robot_holds, latch_fails=self.latch_fails)

    def build_peers(self) -> dict[str, Any]:
        self.calls.append("build_peers")
        peers = {"leader": _SlowClose(self.calls, "leader", self.times, holds=False)}
        for peer in peers.values():
            self._guard(peer)
        return peers

    def on_shutdown(self) -> None:
        self.times["on_shutdown"] = time.monotonic()
        super().on_shutdown()


def test_a_latched_robot_that_holds_closes_beside_its_peers(hooks: list[str]) -> None:
    """After the latch the follower's close moves nothing, so it begins beside the leader's instead of after it."""
    app = _SlowFakes(_config(peer=True), hooks, robot_holds=True, close_after=3)
    assert app.run() == 0
    times = app.times
    assert times["leader began"] - times["on_shutdown"] < 0.1       # the leader's close begins at once
    assert times["robot began"] < times["leader ended"]             # the follower's begins beside it
    assert times["robot ended"] - times["leader began"] < 2 * _SlowClose.CLOSE_S - 0.1
    assert {"leader.close", "robot.close"} == set(hooks[-2:])
    assert hooks.index("on_shutdown") < hooks.index("leader.close")


def test_a_robot_that_holds_still_closes_when_no_thread_can_start(
    hooks: list[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """At the process's thread limit the follower's close can't start beside the leader's, so it closes after it."""
    real_start = threading.Thread.start

    def start(self: threading.Thread) -> None:
        if self.name == "app-close-robot":
            raise RuntimeError("can't start new thread")
        real_start(self)

    monkeypatch.setattr(threading.Thread, "start", start)
    app = _SlowFakes(_config(peer=True), hooks, robot_holds=True, close_after=3)
    assert app.run() == 0
    assert hooks[-2:] == ["leader.close", "robot.close"]
    assert app.times["robot began"] >= app.times["leader ended"]


@pytest.mark.parametrize("why", ["not latched", "its latch didn't come back", "latched, but its close may move"])
def test_a_robot_whose_close_may_move_closes_after_its_peers(hooks: list[str], why: str) -> None:
    """Without the latch (an app that finished), with a latch that raised, or with an adapter that may
    still move as it closes, the order stays: the peers first, then the main robot, one after the other."""
    if why == "not latched":
        app = _SlowFakes(_config(peer=True), hooks, robot_holds=True)     # loop() finishes it after 500 ticks
    elif why == "its latch didn't come back":
        app = _SlowFakes(_config(peer=True), hooks, robot_holds=True, close_after=3, latch_fails=True)
    else:
        app = _SlowFakes(_config(peer=True), hooks, robot_holds=False, close_after=3)
    assert app.run() == 0
    assert ("robot.stop_and_latch failed" in hooks) is (why == "its latch didn't come back")
    assert hooks[-2:] == ["leader.close", "robot.close"]
    assert app.times["robot began"] >= app.times["leader ended"]


class _SlowLoop(_Fakes):
    """At 1 Hz: the stdin closes while the loop waits for its next tick."""

    def loop(self) -> None:
        if self.tick == 1:
            def close() -> None:
                time.sleep(0.1)
                self.closed_at = time.monotonic()
                on_stdin_closed()

            threading.Thread(target=close).start()       # as the stdin thread does
        if self.tick > 5:
            self.finish()

    def on_shutdown(self) -> None:
        self.shutdown_at = time.monotonic()
        super().on_shutdown()


def test_the_loop_ends_as_stdin_closes_not_at_its_next_tick(hooks: list[str]) -> None:
    app = _SlowLoop(AppConfig.from_dict({"rate_hz": 1, "robot": {"type": "sim_so101_follower"}}), hooks)
    assert app.run() == 0
    assert app.tick == 2
    assert app.shutdown_at - app.closed_at < 0.3, f"on_shutdown() came {app.shutdown_at - app.closed_at:.2f} s later"
    assert hooks.index("robot.stop_and_latch") < hooks.index("on_shutdown")


class _StoppedInATerminal(_Fakes):
    """At 1 Hz: Ctrl+C or SIGTERM in a terminal (the handler sets ``_request_stop``) while the loop waits its tick."""

    def loop(self) -> None:
        if self.tick == 1:
            def stop() -> None:
                time.sleep(0.1)
                self.asked_at = time.monotonic()
                self._request_stop = True                 # what the App's handler does for SIGINT and SIGTERM

            threading.Thread(target=stop).start()
        if self.tick > 5:
            self.finish()

    def on_shutdown(self) -> None:
        self.shutdown_at = time.monotonic()


def test_the_wait_for_the_next_tick_also_ends_on_a_stop_from_a_terminal(hooks: list[str]) -> None:
    """The SIGTERM and Ctrl+C handler only sets ``_request_stop``; the sliced wait still ends within a slice."""
    app = _StoppedInATerminal(AppConfig.from_dict({"rate_hz": 1, "robot": {"type": "sim_so101_follower"}}), hooks)
    assert app.run() == 0
    assert app.tick == 2
    assert app.shutdown_at - app.asked_at < 0.3, f"on_shutdown() came {app.shutdown_at - app.asked_at:.2f} s later"


class _NoTimedWait(threading.Event):
    """An Event whose ``wait`` must not be used: on Linux it would time a lock on the wall clock."""

    def wait(self, timeout: float | None = None) -> bool:
        raise AssertionError("the wait for the next tick timed a lock")


def test_the_wait_for_the_next_tick_runs_on_the_monotonic_clock(hooks: list[str]) -> None:
    """A Python built without sem_clockwait times a lock's or an Event's wait on the wall clock, so a clock set back
    would stretch a tick. The wait between ticks sleeps on the monotonic clock in short slices instead."""
    app = _SlowLoop(AppConfig.from_dict({"rate_hz": 1, "robot": {"type": "sim_so101_follower"}}), hooks)
    app._tick_wake = _NoTimedWait()
    assert app.run() == 0
    assert app.shutdown_at - app.closed_at < 0.3


def test_a_robot_that_connects_after_the_close_is_latched_and_setup_never_runs(hooks: list[str]) -> None:
    App.stdin_closed.set()
    app = _Fakes(_config(peer=True), hooks)
    assert app.run() == 0
    assert hooks[0] == "robot.stop_and_latch"
    assert "build_peers" not in hooks                           # no other robot starts
    assert "setup" not in hooks
    assert app.tick == 0


class _CameraStoppedWhileStarting:
    """A required camera that fails to start, with a Stop (stdin closing) while it starts."""

    def __init__(self, **_kwargs: Any) -> None:
        on_stdin_closed()                         # as the stdin thread does, while the robot's devices start
        raise RuntimeError("the camera didn't start")


@pytest.mark.parametrize("stopped_before", [False, True])
def test_a_stop_while_the_devices_start_leaves_the_robot_latched_when_one_fails(
    hooks: list[str], monkeypatch: pytest.MonkeyPatch, stopped_before: bool,
) -> None:
    """The robot is up, its required camera fails after a Stop: it is closed latched (it holds), never folded."""
    robot = _Proxy(hooks, "robot", "hold")
    monkeypatch.setattr("monorobot.hal.registry.load_adapter", lambda *_args, **_kwargs: robot)
    monkeypatch.setattr("monorobot.devices.registry.device_class", lambda _type: _CameraStoppedWhileStarting)
    if stopped_before:
        App.stdin_closed.set()                    # the Stop came before the robot was even up
    config = AppConfig.from_dict({
        "rate_hz": 100, "robot": {"type": "sim_so101_follower", "isolate": True},
        "devices": [{"name": "wrist", "type": "camera", "required": True}],
    })
    with pytest.raises(RuntimeError, match="the camera didn't start"):
        App(config).run()
    assert hooks == ["robot.stop_and_latch", "robot.close"]       # latched first, then closed: it holds


def test_a_robot_in_the_apps_process_is_stopped_and_the_process_ends(hooks: list[str]) -> None:
    app = _Fakes(_config(), hooks, here=True)
    App._running.add(app)
    app._guard(_InProcess(hooks))
    try:
        with pytest.raises(_Ended):
            on_stdin_closed()
    finally:
        App._running.discard(app)
    assert hooks == ["here.emergency_stop", f"exit {STDIN_CLOSED_EXIT_CODE}"]      # no SIGTERM, no on_exit

    App.stdin_closed.clear()
    hooks.clear()
    App.stdin_closed.set()
    with pytest.raises(_Ended):
        _Fakes(_config(), hooks, here=True).run()            # connects after the close
    assert hooks == ["here.emergency_stop", f"exit {STDIN_CLOSED_EXIT_CODE}"]


def test_a_robot_in_the_apps_process_is_latched_not_only_stopped(tmp_path: Path) -> None:
    """The stdin close latches a robot in the app's process with the adapter's own ``_stop_and_latch``, so a command
    sent between the freeze and the process's end is refused."""
    import math

    from monorobot.hal.adapters.sim_so101 import SimSO101FollowerAdapter

    robot = SimSO101FollowerAdapter(ROBOT_ID, state_dir=tmp_path, time_scale=20.0)
    assert robot.connect()
    try:
        here = robot.get_joint_positions()
        assert app_module._latch([robot]) is True              # one runs in this process: the process ends next
        far = [value + math.radians(40) for value in here]
        assert robot.send_teleop_action(far, 0.5) is False     # the loop's next goal, sent before the process ends
        assert robot._latched is True
    finally:
        robot.disconnect()
    state = json.loads((tmp_path / f"{ROBOT_ID}.json").read_text())
    assert (state["held"], state["torque"]) == (True, "on")        # it holds where it stopped, no fold


class _FailsInLoop(_Fakes):
    """Raises in ``loop()`` (a ``SafetyViolation`` ends it the same way); ``on_shutdown()`` still moves."""

    def loop(self) -> None:
        if self.tick == 2:
            raise RuntimeError("the app fails on purpose")


def test_a_failed_app_under_watch_stdin_latches_every_robot_before_on_shutdown(
    hooks: list[str], caplog: pytest.LogCaptureFixture,
) -> None:
    App.stdin_watched.set()                                        # what watch_stdin() sets
    app = _FailsInLoop(_config(peer=True), hooks)
    with caplog.at_level(logging.INFO):
        assert app.run() == 1
    # The app's own hold refuses on_shutdown()'s move; the failure stays the reason.
    assert isinstance(app.error, RuntimeError) and str(app.error) == "the app fails on purpose"
    assert app.stopped is None
    text = "\n".join(r.getMessage() for r in _app_records(caplog))
    assert "App: on_shutdown()'s _Proxy.move_joints was not run: every robot holds after the failure" in text
    assert "stopped by the user" not in text and "driver was stopped" not in text
    latched = hooks.index("robot.stop_and_latch"), hooks.index("leader.stop_and_latch")
    assert hooks.index("on_shutdown") > max(latched)              # the latch before on_shutdown()
    assert "robot.move_joints refused" in hooks and "robot.move_joints" not in hooks
    assert hooks[-2:] == ["leader.close", "robot.close"]         # each then holds (the latch), no fold
    assert not App.stdin_closed.is_set()

    # A robot in the app's own process can only be stopped: the process ends at once, exit code 1.
    hooks.clear()
    with pytest.raises(_Ended):
        _FailsInLoop(_config(), hooks, here=True).run()
    assert hooks == ["build_peers", "setup", "here.emergency_stop", "exit 1"]


def test_a_failed_app_from_a_terminal_still_does_its_on_exit(hooks: list[str]) -> None:
    """Without --watch-stdin nothing changes: on_shutdown(), then each robot's on_exit."""
    app = _FailsInLoop(_config(peer=True), hooks)
    assert app.run() == 1
    assert not any(call.endswith("stop_and_latch") for call in hooks)
    assert "robot.move_joints" in hooks


class _StoppedByServe(_Fakes):
    """Serve's own latch reaches the robot before the app's stdin closes, so the app's next command is refused."""

    def __init__(self, config: AppConfig, calls: list[str], *, where: str) -> None:
        super().__init__(config, calls)
        self.where = where

    def _stopped_by_serve(self) -> None:
        self.robot.refusing = True                     # serve's stop_and_latch, on its own socket: not this app's
        self.calls.append("serve latched robot")
        self.robot.move_joints([0.5] * 5)

    def setup(self) -> None:
        self.calls.append("setup")
        if self.where == "setup":
            self._stopped_by_serve()

    def loop(self) -> None:
        if self.where == "loop" and self.tick == 2:
            self._stopped_by_serve()
        if self.tick > 500:
            self.finish()


def _app_records(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [record for record in caplog.records if record.name.startswith("monorobot")]


@pytest.mark.parametrize("where", ["setup", "loop"])
def test_a_command_the_users_stop_cut_short_ends_the_app_as_a_stop_not_an_error(
    hooks: list[str], caplog: pytest.LogCaptureFixture, where: str,
) -> None:
    """A Stop is never logged as an error: no ERROR line, no traceback, no "raised", and exit code 0.

    Under Robot App Store every robot is still latched before ``on_shutdown()``, as after a failure: serve's
    latch may not have reached the leader yet, and ``on_shutdown()``'s own move is refused as a stop too.
    """
    App.stdin_watched.set()                                        # what watch_stdin() sets
    app = _StoppedByServe(_config(peer=True), hooks, where=where)
    with caplog.at_level(logging.INFO):
        assert app.run() == 0
    assert app.error is None and app.died is None
    assert hooks.count("robot.move_joints refused") == 2          # the app's command, then on_shutdown()'s
    assert "robot.move_joints" not in hooks
    latched = hooks.index("robot.stop_and_latch"), hooks.index("leader.stop_and_latch")
    assert hooks.index("serve latched robot") < min(latched)
    assert hooks.index("on_shutdown") > max(latched)              # the latch before on_shutdown()
    assert hooks[-2:] == ["leader.close", "robot.close"]          # each then holds, no fold
    if where == "loop":
        assert app.tick == 2                                       # the loop ended at the refused command
    else:
        assert app.tick == 0                                       # the loop never ran

    records = _app_records(caplog)
    assert not [r for r in records if r.levelno >= logging.ERROR or r.exc_info or r.exc_text]
    text = "\n".join(r.getMessage() for r in records)
    assert "error" not in text.lower() and "raised" not in text and "failed" not in text
    # Serve's latch could be the person's Stop, an unplug or serve shutting down; the app can't tell, so it says a
    # robot's driver was stopped, never "stopped by the user".
    assert f"App: a robot's driver was stopped, so {where}() ended: _Proxy.move_joints was not run" in text
    assert "App: a robot's driver was stopped, so on_shutdown() ended: _Proxy.move_joints was not run" in text
    assert "App: a robot's driver was stopped, so every robot holds where it is" in text
    assert "stopped by the user" not in text


class _CtrlC(_Fakes):
    """The person presses Ctrl+C in this app; its robot's driver was latched too, so on_shutdown()'s move is refused."""

    def loop(self) -> None:
        if self.tick == 2:
            self.robot.refusing = True                             # its driver was latched (serve's own socket)
            os.kill(os.getpid(), signal.SIGINT)                    # the App's handler: a stop the person asked for
        if self.tick > 500:
            self.finish()


def test_only_the_persons_own_ctrl_c_is_logged_as_stopped_by_the_user(
    hooks: list[str], caplog: pytest.LogCaptureFixture,
) -> None:
    app = _CtrlC(_config(), hooks)
    with caplog.at_level(logging.INFO):
        assert app.run() == 0
    assert app.error is None and app.stopped is not None
    assert hooks.count("robot.move_joints refused") == 1
    text = "\n".join(r.getMessage() for r in _app_records(caplog))
    assert f"App: stopped by the user during on_shutdown(): [_Proxy.move_joints] {LATCHED_ERROR}" in text
    assert "driver was stopped" not in text


def test_telling_a_refusal_from_an_error_imports_nothing() -> None:
    """``_is_user_stop`` runs inside the app's ``except`` handlers, where a failed import would replace the app's own
    exception and skip the failure hold."""
    import builtins

    from monorobot.hal import proxy, rpc_protocol

    assert StoppedByUser is proxy.StoppedByUser is rpc_protocol.StoppedByUser is app_module.StoppedByUser

    def no_import(name: str, *_args: Any, **_kwargs: Any) -> Any:
        raise ImportError(f"no import here: {name}")

    real, builtins.__import__ = builtins.__import__, no_import
    try:
        refused, failed = app_module._is_user_stop(StoppedByUser("[X.y] not run")), app_module._is_user_stop(
            RuntimeError("boom"))
    finally:
        builtins.__import__ = real
    assert (refused, failed) == (True, False)


def test_a_command_the_users_stop_cut_short_from_a_terminal_ends_the_app_as_a_stop(
    hooks: list[str], caplog: pytest.LogCaptureFixture,
) -> None:
    """Without --watch-stdin (no Robot App Store) the app ends as after Ctrl+C: on_shutdown(), then each on_exit."""
    app = _StoppedByServe(_config(peer=True), hooks, where="loop")
    with caplog.at_level(logging.INFO):
        assert app.run() == 0
    assert app.error is None
    assert not any(call.endswith(".stop_and_latch") for call in hooks)
    assert hooks[-2:] == ["leader.close", "robot.close"]
    assert not [r for r in _app_records(caplog) if r.levelno >= logging.ERROR or r.exc_info or r.exc_text]


class _EndsAtOnce(App):
    """A robot whose close says it folded to rest, and a leader whose close says nothing; reads its end file.

    ``peer_fails``: its ``build_peers()`` raises, ``"after_its_start"`` once the leader's start began (it connected),
    ``"before_any_start"`` before.
    """

    def __init__(self, config: AppConfig, calls: list[str], end: Path, *, peer_fails: str | None = None) -> None:
        super().__init__(config)
        self.calls, self.end, self.peer_fails = calls, end, peer_fails
        self.seen: list[dict[str, Any]] = []

    def build_robot(self) -> Any:
        self.seen.append(json.loads(self.end.read_text()))
        return _Proxy(self.calls, "robot", "rest")

    def build_peers(self) -> dict[str, Any]:
        if self.peer_fails == "after_its_start":
            assert FakeArm(name="leader").connect()
        if self.peer_fails:
            raise RuntimeError("the leader didn't start")
        return {"leader": _Proxy(self.calls, "leader")}

    def setup(self) -> None:
        self.seen.append(json.loads(self.end.read_text()))
        self.finish()


def test_the_run_end_file_says_what_each_robot_did(
    hooks: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under serve (``MONOROBOT_SERVE_REPORT``) the SDK writes ``runs/<id>.end.json`` as robots come up and close."""
    monkeypatch.setenv(app_module.SERVE_REPORT_ENV, str(tmp_path / "runs" / "r_0123456789ab.report.json"))
    end = tmp_path / "runs" / "r_0123456789ab.end.json"
    app = _EndsAtOnce(_config(peer=True), hooks, end)
    assert app.run() == 0
    schema = {"schema": "monorobot-run-end/1"}
    assert app.seen == [
        {**schema, "robots": {"main": "starting", "leader": "starting"}},      # before anything came up
        {**schema, "robots": {"main": "up", "leader": "up"}},                  # up: a crash now leaves them so
    ]
    assert json.loads(end.read_text()) == {**schema, "robots": {"main": "rest", "leader": "up"}}
    assert oct(end.stat().st_mode & 0o777) == oct(0o600)

    # A start that fails: the robot already up is closed and says so. A peer whose start began in the app's own
    # build_peers() and raised may have come up (it connected, then something failed): it stays starting, which
    # serve reads as may hold.
    failed = _EndsAtOnce(_config(peer=True), hooks, end, peer_fails="after_its_start")
    with pytest.raises(RuntimeError, match="the leader didn't start"):
        failed.run()
    assert json.loads(end.read_text()) == {**schema, "robots": {"main": "rest", "leader": "starting"}}

    # One that raised before any start began (no load_adapter(), no connect()) never came up: it is left out.
    failed = _EndsAtOnce(_config(peer=True), hooks, end, peer_fails="before_any_start")
    with pytest.raises(RuntimeError, match="the leader didn't start"):
        failed.run()
    assert json.loads(end.read_text()) == {**schema, "robots": {"main": "rest"}}


def _start_failure(code: int) -> Exception:
    from monorobot.hal.supervisor import SubprocessStartFailure

    return SubprocessStartFailure(f"exited (code={code}) before signalling ready", exit_code=code)


def _ready_timeout() -> Exception:
    from monorobot.hal.supervisor import SubprocessReadyTimeout

    return SubprocessReadyTimeout("did not signal ready within 30.0s")


@pytest.mark.parametrize(("failure", "never_up"), [
    (lambda: _start_failure(3), True),       # the driver could not build the adapter: nothing was opened
    (lambda: _start_failure(5), True),       # its connect() returned False: the robot never connected
    (lambda: _start_failure(4), False),      # its connect() raised: it may have turned torque on first
    (lambda: _start_failure(1), False),      # it died after connecting (a bind failed, say)
    (_ready_timeout, False),                 # killed while it started: it may have connected
    (lambda: ValueError("Unknown robot"), True),     # nothing was ever started
])
def test_a_robot_whose_start_failed_is_left_out_only_when_it_never_connected(
    hooks: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: Any, never_up: bool,
) -> None:
    """The run's end file drops a robot still ``starting`` only when its driver is known never to have connected
    it; otherwise it stays ``starting``, which serve reads as may hold (its driver may hold it, torque on)."""
    monkeypatch.setenv(app_module.SERVE_REPORT_ENV, str(tmp_path / "runs" / "r_0123456789ab.report.json"))
    end = tmp_path / "runs" / "r_0123456789ab.end.json"
    schema = {"schema": "monorobot-run-end/1"}

    def load_adapter(*_args: Any, **_kwargs: Any) -> Any:
        raise failure()

    monkeypatch.setattr("monorobot.hal.registry.load_adapter", load_adapter)
    config = AppConfig.from_dict({"rate_hz": 100, "robot": {"type": "sim_so101_follower", "isolate": True}})
    with pytest.raises(Exception):  # noqa: B017 - whatever the start raised
        App(config).run()
    assert json.loads(end.read_text()) == {**schema, "robots": {} if never_up else {"main": "starting"}}

    # The same for a peer the SDK starts: an optional one that didn't start is left out of the run either way.
    robot = _Proxy(hooks, "robot", "rest")
    monkeypatch.setattr(
        "monorobot.hal.registry.load_adapter",
        lambda slug, **_kwargs: robot if slug == "sim_so101_follower" else load_adapter(),
    )
    config = AppConfig.from_dict({
        "rate_hz": 100, "robot": {"type": "sim_so101_follower", "isolate": True},
        "also_uses": [{"name": "leader", "type": "sim_so101_leader", "required": False}],
    })
    app = App(config)
    app.finish()
    assert app.run() == 0
    assert app.peers == {}
    leader = {} if never_up else {"leader": "starting"}
    assert json.loads(end.read_text()) == {**schema, "robots": {"main": "rest", **leader}}


class _OwnBuild(App):
    """Builds its robot itself, as ``build_robot()``'s docstring invites, then fails before it returns it.

    ``began``: how far its robot's start got before the raise: ``None`` (it raised first), ``"load_adapter"`` (an
    in-process adapter built, which opens nothing) or ``"connect"`` (an adapter it built and connected itself).
    """

    def __init__(self, config: AppConfig, began: str | None) -> None:
        super().__init__(config)
        self.began = began

    def build_robot(self) -> Any:
        from monorobot.hal.registry import load_adapter

        if self.began == "load_adapter":
            load_adapter("fake_arm")
        elif self.began == "connect":
            assert FakeArm().connect()
        raise RuntimeError("my force sensor is missing")


@pytest.mark.parametrize(("began", "main"), [
    (None, {}),                                  # it raised before any start: the robot never came up
    ("load_adapter", {"main": "starting"}),      # its start began: it may be up
    ("connect", {"main": "starting"}),
])
def test_a_start_the_app_built_itself_that_raised_may_have_come_up_once_it_began(
    hooks: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, began: str | None, main: dict[str, str],
) -> None:
    """Under serve, an error in the app's own ``build_robot()`` before any ``load_adapter()`` or ``connect()`` ends the
    run with the robot left out of its end file (it never came up, so serve gives back what was stored before), not
    ``starting`` (may hold). Its leader never began either way."""
    monkeypatch.setenv(app_module.SERVE_REPORT_ENV, str(tmp_path / "runs" / "r_0123456789ab.report.json"))
    end = tmp_path / "runs" / "r_0123456789ab.end.json"
    with pytest.raises(RuntimeError, match="force sensor"):
        _OwnBuild(_config(peer=True), began).run()
    assert json.loads(end.read_text()) == {"schema": "monorobot-run-end/1", "robots": main}


def test_no_run_end_file_from_a_terminal(hooks: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(app_module.SERVE_REPORT_ENV, raising=False)
    monkeypatch.chdir(tmp_path)
    app = _Fakes(_config(), hooks)
    app.finish()
    assert app.run() == 0
    assert list(tmp_path.rglob("*.end.json")) == []


def test_the_close_counts_once_and_arms_the_deadline(hooks: list[str]) -> None:
    timer = on_stdin_closed()
    assert timer is not None and timer.is_alive()
    assert hooks == [f"signal {signal.SIGTERM}"]               # no app running yet: SIGTERM ends the process
    assert App.stdin_latched.is_set()
    assert on_stdin_closed() is None
    assert hooks == [f"signal {signal.SIGTERM}"]


def test_the_deadline_ends_the_process_with_its_own_code(monkeypatch: pytest.MonkeyPatch) -> None:
    ended: list[int] = []
    monkeypatch.setattr(app_module, "_exit_process", ended.append)
    monkeypatch.setattr(app_module, "STDIN_EXIT_DEADLINE_S", 0.05)
    timer = app_module._arm_deadline()
    timer.join(timeout=5)
    assert ended == [STDIN_CLOSED_EXIT_CODE]


def test_the_watcher_thread_reads_until_the_end(hooks: list[str]) -> None:
    read_end, write_end = os.pipe()
    try:
        watcher = app_module.watch_stdin(read_end)
        os.write(write_end, b"anything is ignored\n")
        time.sleep(0.2)
        assert App.stdin_watched.is_set()                       # the app now runs under Robot App Store
        assert not App.stdin_closed.is_set()
        os.close(write_end)
        watcher.join(timeout=5)
        assert App.stdin_closed.is_set()
    finally:
        os.close(read_end)


class _Run:
    """``monorobot start <app> --binding <file> --watch-stdin`` started as serve starts it; its output read live.

    ``blocked``: signals blocked in this thread while it starts, so the app inherits the block, as serve's apps do
    under the Linux desktop shell.
    """

    def __init__(self, child_home: Path, app: str, *, isolate: bool = True, blocked: tuple[int, ...] = ()) -> None:
        self.state = child_home / ".monorobot" / "sim" / f"{ROBOT_ID}.json"
        binding = child_home / "run.binding.yaml"
        binding.write_text(
            f"run:\n  isolate: {'true' if isolate else 'false'}\n"
            "robots:\n  sim_so101_follower:\n    kwargs:\n"
            f"      robot_id: {ROBOT_ID}\n      connect_mode: configure\n      on_exit: rest\n"
            "devices: {}\n"
        )
        env = sandboxed_env(
            child_home, MONOROBOT_SIM_ONLY="1", MONOROBOT_HEARTBEAT_INTERVAL_S="0.5",
            MONOROBOT_FORWARD_CHILD_LOGS="1", MONOROBOT_DRIVER_READY_TIMEOUT_S="30", PYTHONUNBUFFERED="1",
        )
        self.lines: list[str] = []
        with signals_blocked(*blocked):
            self.proc = subprocess.Popen(
                [sys.executable, "-m", "monorobot", "start", str(APPS / app), "--binding", str(binding),
                 "--watch-stdin"],
                cwd=REPO_ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, start_new_session=True,
            )
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    def _read(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            self.lines.append(line.rstrip("\n"))

    @property
    def output(self) -> str:
        return "\n".join(self.lines)

    def wait_for(self, text: str, timeout: float = 60.0) -> None:
        deadline = time.monotonic() + timeout
        while not any(text in line for line in self.lines):
            assert self.proc.poll() is None, f"the app ended before {text!r}:\n{self.output}"
            assert time.monotonic() < deadline, f"no {text!r} in time:\n{self.output}"
            time.sleep(0.02)

    def close_stdin(self) -> float:
        assert self.proc.stdin is not None
        self.proc.stdin.close()
        return time.monotonic()

    def joints(self) -> list[float]:
        return json.loads(self.state.read_text())["joints_deg"]

    def finish(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait(timeout=10)
        self._reader.join(timeout=5)


def _near(a: list[float], b: list[float], tol: float) -> bool:
    return max(abs(x - y) for x, y in zip(a, b, strict=True)) <= tol


@pytest.mark.timeout(120)
def test_closing_stdin_ends_the_run_with_the_arm_holding_where_it_was(child_home: Path) -> None:
    """The far_shutdown app: on_shutdown() swings the arm 90 degrees, which the latch refuses."""
    run = _Run(child_home, "far_shutdown")
    try:
        run.wait_for("at the work pose")
        deadline = time.monotonic() + 5
        while not _near(run.joints(), WORK_DEG, 0.5):       # the state file is written once a second
            assert time.monotonic() < deadline, run.joints()
            time.sleep(0.05)
        at_close = run.joints()

        closed_at = run.close_stdin()
        watched: list[list[float]] = []
        while time.monotonic() - closed_at < 3.0:          # 3 s from the close, ended or not
            watched.append(run.joints())
            time.sleep(0.05)
        run.proc.wait(timeout=max(0.1, closed_at + 6.0 - time.monotonic()))
        ended_in = time.monotonic() - closed_at
    finally:
        run.finish()

    output = run.output
    assert ended_in < 6.0, output
    assert all(_near(pose, at_close, 0.5) for pose in watched), (at_close, watched)
    state = json.loads(run.state.read_text())
    assert (state["held"], state["torque"]) == (True, "on"), state
    assert _near(state["joints_deg"], at_close, 0.5), state
    assert not _near(state["joints_deg"], REST_DEG, 10.0)            # never folded to rest
    assert "on_shutdown: moving far" in output
    # The refused move, in the log: stdin closed (serve's Stop, an unplug, serve gone), so not "by the user".
    refused = ("App: a robot's driver was stopped, so on_shutdown() ended: "
               "SimSO101FollowerAdapter.move_joints was not run")
    assert refused in output
    assert "App: stopped by the user" not in output
    assert "on_shutdown() raised" not in output and "Traceback" not in output   # a stop, not an error
    assert "on_shutdown: moved far" not in output
    assert "App: stdin closed, so every robot was stopped where it is" in output
    # The driver's own lines reach the app's output (MONOROBOT_FORWARD_CHILD_LOGS=1).
    assert "Simulated SO-101 follower connected" in output


@pytest.mark.timeout(120)
def test_a_robot_built_after_the_close_is_latched_as_it_connects(child_home: Path) -> None:
    """The slow_build app sleeps 2 s before building its robot; stdin closes during the sleep."""
    run = _Run(child_home, "slow_build")
    try:
        run.wait_for("before building the robot")
        time.sleep(1.5)
        run.close_stdin()
        run.proc.wait(timeout=30)
    finally:
        run.finish()

    output = run.output
    assert "App: stdin closed before this robot connected; it was stopped where it is" in output
    assert "App: stdin closed before setup(); skipping setup() and loop()" in output
    assert "setup() called" not in output
    assert "App: calling setup()" not in output
    state = json.loads(run.state.read_text())
    assert (state["held"], state["torque"]) == (True, "on"), state       # latched: on_exit: rest never ran
    assert "at rest; turning torque off" not in output


@pytest.mark.timeout(120)
def test_a_robot_in_the_apps_own_process_stops_and_the_process_ends_at_once(child_home: Path) -> None:
    """``run.isolate: false``: no driver to latch, so the arm is stopped and the app ends with no on_exit."""
    run = _Run(child_home, "far_shutdown", isolate=False)
    try:
        run.wait_for("at the work pose")
        closed_at = run.close_stdin()
        code = run.proc.wait(timeout=10)
        ended_in = time.monotonic() - closed_at
    finally:
        run.finish()

    output = run.output
    assert code == STDIN_CLOSED_EXIT_CODE, output
    assert ended_in < 3.0, output
    assert "emergency stop: frozen at current pose" in output
    assert "on_shutdown" not in output
    assert "at rest; turning torque off" not in output
    assert not _near(run.joints(), REST_DEG, 10.0)


@pytest.mark.timeout(120)
def test_an_app_whose_parent_blocked_sigterm_still_takes_it(child_home: Path) -> None:
    """The Linux desktop shell blocks SIGTERM and serve's apps inherit the block; the app still takes SIGTERM."""
    run = _Run(child_home, "idle", blocked=(signal.SIGTERM, signal.SIGINT, signal.SIGHUP))
    try:
        run.wait_for("idling until stopped")
        run.proc.send_signal(signal.SIGTERM)
        assert run.proc.wait(timeout=20) == 0, run.output
        run._reader.join(timeout=5)
        assert "App: signal 15 received, requesting stop" in run.output
        assert "App: closing the robot" in run.output
    finally:
        run.finish()

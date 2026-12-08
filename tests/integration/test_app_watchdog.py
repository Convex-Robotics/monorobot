"""Integration tests: a driver process stops the robot and exits when its app is gone.

The app is a real process (``watchdog_helpers.main``) that the tests kill or freeze; the driver logs
each event with its time to a file the tests read.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

import pytest
import yaml

from monorobot.hal.registry import load_adapter
from monorobot.hal.subprocess_entry import EXIT_APP_GONE
from monorobot.sdk.app import App
from monorobot.sdk.app_config import AppConfig
from tests.sandbox import sandboxed_env

from .watchdog_helpers import read_events

pytestmark = [
    pytest.mark.timeout(60),
    pytest.mark.skipif(sys.platform == "win32", reason="kills the app with POSIX signals"),
]

REPO_ROOT = Path(__file__).resolve().parents[2]


def _wait_for(condition: Callable[[], bool], timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return condition()


def _exited(pid: int) -> bool:
    """True once ``pid`` has exited: gone, or a zombie its frozen parent has not reaped yet."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout
    return state.strip().startswith("Z") or not state.strip()


def _times(log: Path, event: str) -> list[float]:
    return [ts for name, ts in read_events(log) if name == event]


class _App:
    """The helper app, in a process group of its own: the system discards Ctrl+Z sent to an orphaned group."""

    def __init__(self, log: Path, child_home: Path, *args: str) -> None:
        self.proc = subprocess.Popen(
            [sys.executable, "-c", "from tests.integration.watchdog_helpers import main; main()",
             str(log), *args],
            cwd=REPO_ROOT, stdout=subprocess.PIPE, text=True, process_group=0, env=sandboxed_env(child_home),
        )
        line = self.proc.stdout.readline()
        assert line.startswith("READY "), f"the app did not start: {line!r}"
        self.pids: dict[str, int] = json.loads(line[len("READY "):])

    def kill(self, sig: int = signal.SIGKILL) -> float:
        """Send ``sig`` to the app; return when, as a Unix time."""
        sent = time.time()
        self.proc.send_signal(sig)
        return sent

    def end(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait(timeout=10)
        for pid in self.pids.values():
            if not _exited(pid):
                with contextlib.suppress(ProcessLookupError):  # it may exit between the check and the kill
                    os.kill(pid, signal.SIGKILL)


@pytest.fixture
def run_app(tmp_path, child_home):
    apps: list[_App] = []

    def start(*args: str) -> tuple[_App, Path]:
        log = tmp_path / f"events-{len(apps)}.log"
        app = _App(log, child_home, *args)
        apps.append(app)
        assert _wait_for(lambda: _times(log, "drive")), "the robot never started driving"
        return app, log

    yield start
    for app in apps:
        app.end()


def test_killing_the_app_mid_move_stops_the_robot_within_half_a_second(run_app):
    app, log = run_app()

    killed_at = app.kill(signal.SIGKILL)

    assert _wait_for(lambda: _times(log, "emergency_stop"), timeout=5.0), "the robot was never stopped"
    stopped_after = _times(log, "emergency_stop")[0] - killed_at
    assert stopped_after < 0.5, f"the robot stopped {stopped_after:.3f} s after the app died"
    assert _wait_for(lambda: _exited(app.pids["driver"]), timeout=5.0), "the driver is still running"
    events = [name for name, _ in read_events(log)]
    assert events.index("emergency_stop") < events.index("disconnect")


def test_device_processes_exit_when_their_app_dies(run_app):
    app, log = run_app("--device")

    app.kill(signal.SIGKILL)

    assert _wait_for(lambda: _exited(app.pids["device"]), timeout=5.0), "the device process is still running"
    assert _times(log, "device_disconnect"), "the device was not disconnected"
    assert _wait_for(lambda: _exited(app.pids["driver"]), timeout=5.0)


def _assert_stopped_within(log: Path, since: float, low: float, high: float) -> None:
    assert _wait_for(lambda: _times(log, "emergency_stop"), timeout=5.0), "the robot was never stopped"
    stopped_after = _times(log, "emergency_stop")[0] - since
    assert low < stopped_after < high, f"the robot stopped {stopped_after:.3f} s after"


def test_a_frozen_app_stops_the_robot_once_its_keepalives_stop(run_app):
    """A stopped (SIGSTOP) app still holds its end of the pipe; the missing keepalives give it away."""
    app, log = run_app("--heartbeat-interval-s", "0.2")  # the driver gives up after 0.6 s of silence

    frozen_at = app.kill(signal.SIGSTOP)
    try:
        # The last keepalive left up to 0.2 s before the freeze; the driver looks every 0.2 s.
        _assert_stopped_within(log, frozen_at, 0.3, 1.5)
        assert _wait_for(lambda: _exited(app.pids["driver"]), timeout=5.0)
    finally:
        app.kill(signal.SIGCONT)


def test_an_app_that_disconnected_and_connected_again_is_still_watched(run_app):
    app, log = run_app("--heartbeat-interval-s", "0.2", "--reconnect")

    frozen_at = app.kill(signal.SIGSTOP)
    try:
        _assert_stopped_within(log, frozen_at, 0.3, 1.5)
    finally:
        app.kill(signal.SIGCONT)


def test_a_child_the_app_forked_does_not_hide_its_death(run_app):
    """A child forked without exec inherits the app's end of the pipe unless it lets go of it."""
    app, log = run_app("--fork")

    killed_at = app.kill(signal.SIGKILL)

    _assert_stopped_within(log, killed_at, 0.0, 0.5)
    assert not _exited(app.pids["child"])


def test_a_command_that_lands_after_the_stop_is_stopped_again(run_app):
    """A call running when the app dies can send its command after the watchdog's stop."""
    app, log = run_app("--drive-after-s", "0.5")
    assert _wait_for(lambda: _times(log, "drive_after"))

    app.kill(signal.SIGKILL)  # while drive_after() waits

    assert _wait_for(lambda: _exited(app.pids["driver"]), timeout=5.0), "the driver is still running"
    events = [name for name, _ in read_events(log)]
    late_drive = len(events) - 1 - events[::-1].index("drive")
    assert events.index("emergency_stop") < late_drive  # the late command did go out after the stop
    assert events[-2:] == ["emergency_stop", "disconnect"]


def _suspended(pid: int) -> bool:
    state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout
    return state.strip().startswith("T")


def test_ctrl_z_on_an_app_stops_the_robot_before_it_is_suspended(run_app):
    """Ctrl+Z reaches the app alone (its driver has a session of its own), and leaves its pipe open."""
    app, log = run_app("--app")

    suspended_at = app.kill(signal.SIGTSTP)
    try:
        _assert_stopped_within(log, suspended_at, 0.0, 0.5)
        assert _wait_for(lambda: _suspended(app.proc.pid)), "the app was not suspended"
    finally:
        app.kill(signal.SIGCONT)

    resumed_at = time.time()
    assert _wait_for(lambda: [t for t in _times(log, "drive") if t > resumed_at])
    app.kill(signal.SIGTERM)
    assert app.proc.wait(timeout=10) == 0


def test_a_slow_app_does_not_trip_the_watchdog(tmp_path):
    """A call five times longer than the silence limit, then an idle spell: the robot keeps going."""
    log = tmp_path / "events.log"
    arm = load_adapter(
        "logged_fake_arm", isolate=True, log_path=str(log), heartbeat_interval_s=0.2,
    )
    try:
        assert arm.drive(0.3) is True
        assert arm.hold_for(3.0) is True  # the keepalives go on meanwhile
        time.sleep(1.5)  # no calls at all: the keepalives alone keep the driver going
        assert arm._supervisor.is_alive()
        assert arm.get_speed() == 0.3
        assert _times(log, "emergency_stop") == []
    finally:
        arm.close()
    assert _times(log, "emergency_stop") == []
    assert arm._supervisor.poll() == 0


def test_a_slow_close_is_not_taken_for_a_frozen_app(tmp_path):
    """A disconnect() that outlasts the silence limit, as an SO-101 folding to rest does, runs to the end."""
    log = tmp_path / "events.log"
    arm = load_adapter(
        "logged_fake_arm", isolate=True, log_path=str(log), heartbeat_interval_s=0.2, disconnect_s=1.5,
    )
    arm.drive(0.3)

    arm.close()

    events = [name for name, _ in read_events(log)]
    closing = events[events.index("disconnect_begin"):]
    assert closing[:2] == ["disconnect_begin", "disconnect"]
    assert "emergency_stop" not in events
    assert arm._supervisor.poll() == 0


class _OneTickApp(App):
    def loop(self) -> None:
        self._request_stop = True


def test_the_fake_arms_slow_close_counts_a_stop_that_lands_as_it_begins(tmp_path, monkeypatch):
    """A stop that lands right after ``disconnect_begin`` is logged, before the close waits, still cuts it short."""
    from tests.integration import watchdog_helpers

    arm = watchdog_helpers.LoggedArm(log_path=str(tmp_path / "events.log"), disconnect_s=5.0)
    assert arm.connect()
    real_log = watchdog_helpers.log_event

    def log_then_stop(path: str, event: str) -> None:
        real_log(path, event)
        if event == "disconnect_begin":
            arm.emergency_stop()                  # the Ctrl+C's stop, before the close starts waiting

    monkeypatch.setattr(watchdog_helpers, "log_event", log_then_stop)
    started = time.monotonic()
    arm.disconnect()
    assert time.monotonic() - started < 1.0
    assert "disconnect_cut_short" in [event for event, _ in watchdog_helpers.read_events(tmp_path / "events.log")]


def test_the_fake_arms_log_says_the_stop_before_the_cut_it_causes(tmp_path, monkeypatch):
    """The stop runs on another thread and counts only once its line is written, so it is logged before the cut."""
    from tests.integration import watchdog_helpers

    log = tmp_path / "events.log"
    arm = watchdog_helpers.LoggedArm(log_path=str(log), disconnect_s=5.0)
    assert arm.connect()
    real_log = watchdog_helpers.log_event

    def stop_line_late(path: str, event: str) -> None:
        if event == "emergency_stop":
            time.sleep(0.05)
        real_log(path, event)

    monkeypatch.setattr(watchdog_helpers, "log_event", stop_line_late)

    def stop_once_closing() -> None:
        if _wait_for(lambda: _times(log, "disconnect_begin"), timeout=10.0):
            arm.emergency_stop()

    threading.Thread(target=stop_once_closing, daemon=True).start()
    arm.disconnect()
    events = [event for event, _ in read_events(log)]
    closing = events[events.index("disconnect_begin"):]
    assert closing[:4] == ["disconnect_begin", "emergency_stop", "disconnect_cut_short", "disconnect"]


@pytest.mark.parametrize("isolate", [True, False])
def test_ctrl_c_while_the_app_closes_the_robot_stops_it_where_it_is(tmp_path, isolate):
    """Closing can take seconds (an SO-101 folds to rest first). Ctrl+C then stops the robot there."""
    log = tmp_path / "events.log"
    config = tmp_path / "robot.yaml"
    config.write_text(yaml.safe_dump({
        "robot": {
            "type": "logged_fake_arm", "isolate": isolate,
            "kwargs": {"log_path": str(log), "disconnect_s": 5.0},
        },
    }))
    app = _OneTickApp(AppConfig.load(config))

    def press_ctrl_c_once_closing() -> None:
        if _wait_for(lambda: _times(log, "disconnect_begin"), timeout=20.0):
            os.kill(os.getpid(), signal.SIGINT)

    handler_before = signal.getsignal(signal.SIGINT)
    threading.Thread(target=press_ctrl_c_once_closing, daemon=True).start()
    started = time.monotonic()
    app.run()

    assert time.monotonic() - started < 4.0  # not the whole 5 s
    events = [name for name, _ in read_events(log)]
    closing = events[events.index("disconnect_begin"):]
    assert closing[:4] == ["disconnect_begin", "emergency_stop", "disconnect_cut_short", "disconnect"]
    assert signal.getsignal(signal.SIGINT) is handler_before


def test_the_driver_says_why_it_stopped_and_exits_with_its_own_code(tmp_path):
    """Closing the app's end of the pipe is what the OS does when the app dies."""
    log = tmp_path / "events.log"
    arm = load_adapter("logged_fake_arm", isolate=True, log_path=str(log))
    try:
        arm.drive(0.3)

        arm._supervisor.proc.stdin.close()

        assert _wait_for(lambda: arm._supervisor.poll() is not None, timeout=5.0)
        assert arm._supervisor.poll() == EXIT_APP_GONE
        assert _wait_for(lambda: any(
            "the app that started this process has ended, so the robot was stopped and this driver is exiting"
            in line for line in arm._supervisor.stderr_tail()
        ), timeout=2.0), arm._supervisor.stderr_tail()
        events = [name for name, _ in read_events(log)]
        assert events[-2:] == ["emergency_stop", "disconnect"]
    finally:
        arm.close()

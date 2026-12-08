"""A driver that has begun handing over to a hold finishes it, whatever else says the app is gone meanwhile."""

from __future__ import annotations

import threading
from typing import Any

import pytest

from monorobot.hal import subprocess_entry
from monorobot.hal.rpc_protocol import HOLD_RELEASE_METHOD
from tests.robots.fake_process_hold import ProcessHoldArm
from tests.unit import test_subprocess_entry_hold as hold_tests
from tests.unit.test_subprocess_entry_hold import Driver, FakeTimer, _record

pytestmark = pytest.mark.timeout(30)

ctx = hold_tests.ctx
home = hold_tests.home
moved = hold_tests.moved

WAIT_S = 10.0


class GatedArm(ProcessHoldArm):
    """The fake arm, whose disconnect after a Stop says it began, then waits for ``go`` before it says "hold"."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.began = threading.Event()
        self.go = threading.Event()

    def _do_disconnect(self) -> None:
        if self.motors_on and self.latched and not self.closed:
            self.began.set()
            assert self.go.wait(WAIT_S), "the test never let the hand-over finish"
        super()._do_disconnect()


class Gone:
    """Every call of ``stop_because_app_is_gone``, and those of the serving loop (the heartbeat) counted apart."""

    def __init__(self, driver: Driver) -> None:
        self.driver = driver
        self.loop_calls = 0
        self.heard_twice = threading.Event()
        self.loop_returned = threading.Event()
        self._real = driver.server.stop_because_app_is_gone
        self._lock = threading.Lock()
        driver.server.stop_because_app_is_gone = self  # type: ignore[method-assign]

    def __call__(self, reason: str) -> None:
        self._real(reason)
        if threading.current_thread() is self.driver.thread:
            self.loop_returned.set()
            with self._lock:
                self.loop_calls += 1
                if self.loop_calls >= 2:
                    self.heard_twice.set()

    def from_stdin(self) -> threading.Thread:
        thread = threading.Thread(target=self, args=("the app that started this process has ended",),
                                  daemon=True, name="app-watchdog")
        thread.start()
        return thread


@pytest.fixture
def timers(monkeypatch: pytest.MonkeyPatch) -> list[FakeTimer]:
    made: list[FakeTimer] = []

    def exit_after(_seconds: float, _label: str) -> FakeTimer:
        made.append(FakeTimer())
        return made[-1]

    monkeypatch.setattr(subprocess_entry, "_exit_after", exit_after)
    return made


@pytest.fixture
def gated(ctx, home, moved, timers):
    made: list[Driver] = []

    def build(**kwargs: Any) -> tuple[Driver, GatedArm, Gone]:
        arm = GatedArm(lower_s=0.2)
        driver = Driver(ctx, arm, exit_deadline_s=7.0)
        made.append(driver)
        assert driver.call("move_joints", [0.2] * 5).result is True
        assert driver.call("emergency_stop").ok
        return driver, arm, Gone(driver)

    yield build
    for driver in made:
        driver.arm.go.set()
        driver.close()


def _holds(driver: Driver, arm: GatedArm, timers: list[FakeTimer]) -> None:
    assert driver.server.holding and not driver.server.hold_over
    assert driver.server._phase == subprocess_entry.HOLDING
    assert driver.thread.is_alive()
    assert _record() is not None
    assert len(timers) == 1 and timers[0].cancelled
    assert arm.motors_on and not arm.closed
    assert driver.call("_ping").result["holding"] is True


def test_the_heartbeat_timing_out_during_a_hand_over_leaves_it_to_finish_holding(gated, timers) -> None:
    driver, arm, gone = gated()
    watcher = gone.from_stdin()
    assert arm.began.wait(WAIT_S)
    driver.server.heartbeat_timeout_s = 0.05
    assert gone.heard_twice.wait(WAIT_S)
    assert driver.thread.is_alive() and driver.server._running
    assert driver.server._phase == subprocess_entry.HANDING_OVER
    assert driver.server.app_gone == "the app that started this process has ended"
    arm.go.set()
    watcher.join(WAIT_S)
    assert not watcher.is_alive()
    _holds(driver, arm, timers)


def test_a_heartbeat_hand_over_is_not_ended_by_stdin_closing_after_it(gated, timers) -> None:
    driver, arm, gone = gated()
    driver.server.heartbeat_timeout_s = 0.05
    assert arm.began.wait(WAIT_S)
    assert gone.loop_calls == 0
    watcher = gone.from_stdin()
    watcher.join(WAIT_S)
    assert not watcher.is_alive()
    assert driver.server.app_gone.startswith("no message from the app")
    assert driver.server._phase == subprocess_entry.HANDING_OVER and driver.thread.is_alive()
    arm.go.set()
    assert gone.loop_returned.wait(WAIT_S)
    _holds(driver, arm, timers)


def test_a_stop_during_a_hand_over_is_answered_and_the_hand_over_still_holds(gated, timers) -> None:
    driver, arm, gone = gated()
    watcher = gone.from_stdin()
    assert arm.began.wait(WAIT_S)
    other = driver.socket()
    try:
        assert driver.reply(driver.send("emergency_stop", sock=other), sock=other).ok
    finally:
        other.close(linger=0)
    assert driver.thread.is_alive() and driver.server._phase == subprocess_entry.HANDING_OVER
    arm.go.set()
    watcher.join(WAIT_S)
    _holds(driver, arm, timers)


def test_once_held_only_a_release_ends_it(gated, timers) -> None:
    driver, arm, gone = gated()
    watcher = gone.from_stdin()
    assert arm.began.wait(WAIT_S)
    arm.go.set()
    watcher.join(WAIT_S)
    _holds(driver, arm, timers)
    for reason in ("the app that started this process has ended", "no message from the app for 1.5 s"):
        driver.server.stop_because_app_is_gone(reason)
    assert not driver.server._end_serving(subprocess_entry._APP_GONE)
    assert not driver.server._end_serving(subprocess_entry._NO_HOLD)
    _holds(driver, arm, timers)
    assert driver.call(HOLD_RELEASE_METHOD).ok
    assert driver.ended()
    assert arm.closed and not arm.motors_on
    assert _record()["ended"] == "released"


def test_a_signal_during_a_hand_over_ends_it_with_the_motors_released_and_no_record(gated, timers) -> None:
    driver, arm, gone = gated()
    watcher = gone.from_stdin()
    assert arm.began.wait(WAIT_S)
    driver.server.shutdown()
    arm.go.set()
    assert driver.ended()
    watcher.join(WAIT_S)
    assert driver.server.holding and _record() is None
    assert driver.server.release_if_still_holding() is True
    assert arm.closed and not arm.motors_on


def test_the_phases_allow_only_their_own_end(gated) -> None:
    driver, arm, _gone = gated()
    server = driver.server
    end = server._end_serving
    assert server._phase == subprocess_entry.SERVING
    assert not end(subprocess_entry._NO_HOLD) and not end(subprocess_entry._HOLD_ENDED)
    with server._hold_lock:
        server._phase = subprocess_entry.HANDING_OVER
    assert not end(subprocess_entry._APP_GONE) and not end(subprocess_entry._HOLD_ENDED)
    assert server._running
    with server._hold_lock:
        server._phase = subprocess_entry.HOLDING
    assert not end(subprocess_entry._APP_GONE) and not end(subprocess_entry._NO_HOLD)
    assert server._running and driver.thread.is_alive()
    assert end(subprocess_entry._HOLD_ENDED)
    assert server._phase == subprocess_entry.ENDING
    assert driver.ended()


def test_the_hand_over_waits_past_the_exit_timer(gated, timers) -> None:
    # The exit timer bounds a hand-over that never answers; the wait itself never gives up before it.
    driver, arm, gone = gated()
    waits: list[float] = []
    real = driver.server._internal_replies

    class Spy:
        def get(self, timeout: float) -> bytes:
            waits.append(timeout)
            return real.get(timeout=timeout)

        def put(self, item: bytes) -> None:
            real.put(item)

    driver.server._internal_replies = Spy()  # type: ignore[assignment]
    watcher = gone.from_stdin()
    assert arm.began.wait(WAIT_S)
    arm.go.set()
    watcher.join(WAIT_S)
    assert waits and waits[0] > 7.0
    _holds(driver, arm, timers)


def test_no_hold_from_the_hand_over_ends_the_driver(gated, timers) -> None:
    driver, arm, gone = gated()
    arm.motors_on = False
    gone.from_stdin().join(WAIT_S)
    assert driver.ended()
    assert not driver.server.holding and driver.server._phase == subprocess_entry.ENDING
    assert len(timers) == 1 and not timers[0].cancelled
    assert _record() is None

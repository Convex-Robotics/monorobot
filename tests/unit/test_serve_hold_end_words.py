"""The end words of a held robot's run never depend on whether its driver handed over before serve saw the app end,
and only a robot whose hold needs its driver is ever waited for, from a thread the run's end never waits on."""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest

from monorobot.hal.hold import HOLD_WORDS, pid_alive
from monorobot.serve import runs as runs_mod
from monorobot.serve.runs import RunManager, driver_running

SLUG = "fake_process_hold"
RUN_ID = "r_0123456789ab"
WAITING = runs_mod._HAND_OVER_WORDS["waiting"]
EXITED = runs_mod._HAND_OVER_WORDS["exited"]
SILENT = runs_mod._HAND_OVER_WORDS["silent"]


@pytest.fixture
def driver() -> Iterator[subprocess.Popen[bytes]]:
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    yield proc
    proc.kill()
    proc.wait(timeout=5)


def _run(pid: int | None, *, needs_the_process: bool = True) -> Any:
    entry: dict[str, Any] = {"role": "main", "type": SLUG, "pid": pid, "cmd": None, "tel": None}
    if needs_the_process:
        entry["hold_needs_the_process"] = True
    return SimpleNamespace(id=RUN_ID, report={"robot": entry}, plan=SimpleNamespace(robot=SimpleNamespace(type=SLUG)))


class Manager:
    def __init__(self, held_by_run: Any) -> None:
        self.held_by_run = held_by_run
        self.lines: list[tuple[str, str]] = []
        self.wrote = threading.Event()
        self.not_held: list[Any] = []

    def _serve_line(self, run: Any, level: str, text: str) -> None:
        self.lines.append((level, text))
        self.wrote.set()

    def _not_held_after_all(self, run: Any) -> None:
        self.not_held.append(run)

    def _hand_over_line(self, run: Any, driver: int, level: str) -> None:
        RunManager._hand_over_line(self, run, driver, level)  # type: ignore[arg-type]

    def end(self, run: Any, after: str = "holding") -> tuple[str | None, int | None]:
        then, driver = RunManager._held_words(self, run, after)  # type: ignore[arg-type]
        if driver is not None:
            RunManager._follow_hand_over(self, run, driver, "STOP")  # type: ignore[arg-type]
        return then, driver


class Records:
    def __init__(self) -> None:
        self.written = threading.Event()
        self.reads = 0

    def held_by_run(self, run_id: str, slug: str) -> bool:
        self.reads += 1
        return self.written.is_set() and (run_id, slug) == (RUN_ID, SLUG)


def test_a_driver_that_hands_over_after_the_app_ended_gets_the_driver_words_on_a_second_line(
    driver: subprocess.Popen[bytes],
) -> None:
    records = Records()
    manager = Manager(records.held_by_run)
    threading.Timer(0.5, records.written.set).start()
    began = time.monotonic()
    assert manager.end(_run(driver.pid)) == (WAITING, driver.pid)
    assert time.monotonic() - began < 0.4
    assert manager.wrote.wait(10.0)
    assert manager.lines == [("STOP", HOLD_WORDS["run_end"])]
    assert time.monotonic() - began >= 0.5
    assert manager.not_held == []


def test_a_driver_that_exits_without_a_record_says_so_on_the_second_line(driver: subprocess.Popen[bytes]) -> None:
    records = Records()
    manager = Manager(records.held_by_run)

    def end() -> None:
        driver.kill()
        driver.wait(timeout=5)

    threading.Timer(0.3, end).start()
    run = _run(driver.pid)
    assert manager.end(run) == (WAITING, driver.pid)
    assert manager.wrote.wait(10.0)
    assert manager.lines == [("STOP", EXITED)]
    assert manager.not_held == [run]


def test_a_record_already_written_answers_at_once(driver: subprocess.Popen[bytes]) -> None:
    records = Records()
    records.written.set()
    manager = Manager(records.held_by_run)
    assert manager.end(_run(driver.pid)) == (HOLD_WORDS["run_end"], None)
    assert records.reads == 1
    assert not manager.wrote.wait(0.3)


@pytest.mark.parametrize("needs_the_process", [False, True])
def test_with_no_driver_process_or_no_hold_nothing_waits(needs_the_process: bool) -> None:
    records = Records()
    manager = Manager(records.held_by_run)
    gone = EXITED if needs_the_process else None
    assert manager.end(_run(None, needs_the_process=needs_the_process)) == (gone, None)
    assert records.reads == 1
    assert manager.end(_run(None, needs_the_process=needs_the_process), after="rest") == (None, None)
    assert Manager(None).end(_run(None, needs_the_process=needs_the_process)) == (None, None)
    assert records.reads == 1
    assert not manager.wrote.wait(0.2)


def test_an_so101_run_end_reads_the_records_once_and_never_waits(driver: subprocess.Popen[bytes]) -> None:
    records = Records()
    manager = Manager(records.held_by_run)
    began = time.monotonic()
    assert manager.end(_run(driver.pid, needs_the_process=False)) == (None, None)
    assert time.monotonic() - began < 0.05
    assert records.reads == 1
    assert not manager.wrote.wait(0.5)
    assert records.reads == 1


def test_a_driver_that_neither_holds_nor_exits_is_waited_for_a_bounded_time(
    driver: subprocess.Popen[bytes], monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runs_mod, "HAND_OVER_WAIT_S", 0.3)
    records = Records()
    manager = Manager(records.held_by_run)
    began = time.monotonic()
    assert manager.end(_run(driver.pid)) == (WAITING, driver.pid)
    assert manager.wrote.wait(5.0)
    assert manager.lines == [("STOP", SILENT)]
    assert 0.3 <= time.monotonic() - began < 5.0


def test_a_zombie_driver_counts_as_exited() -> None:
    # A child that exited and was not reaped: signal 0 still finds it, but it runs no more.
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    try:
        deadline = time.monotonic() + 10.0
        while driver_running(proc.pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert pid_alive(proc.pid)
        assert not driver_running(proc.pid)
        records = Records()
        manager = Manager(records.held_by_run)
        assert manager.end(_run(proc.pid)) == (EXITED, None)
    finally:
        proc.wait(timeout=5)


def test_a_running_process_is_running(driver: subprocess.Popen[bytes]) -> None:
    assert driver_running(driver.pid)


class Stored:
    def __init__(self, state: str, since: int) -> None:
        self.state = state
        self.state_since = since


class Ended:
    def __init__(self, state: str, since: int) -> None:
        self._lock = threading.Lock()
        self._runs: dict[str, Any] = {}
        self.stored = Stored(state, since)
        self._robots = SimpleNamespace(store=SimpleNamespace(get=lambda _robot_id: self.stored),
                                       claims=threading.RLock())
        self.changed: list[Any] = []
        self.refreshed: list[Any] = []

    def _changed(self, run: Any) -> None:
        self.changed.append(run.after)

    def _store_one(self, robot_id: str, state: str) -> None:
        self.stored = Stored(state, 2_000)

    def _refresh(self, run: Any) -> None:
        self.refreshed.append(run)


def _ended_run() -> Any:
    run = _run(None)
    run.after = "holding"
    run.ended_at = 1_000
    run.plan.robot.robot_id = "addr-fake-arm-1"
    return run


def test_a_driver_gone_with_no_record_leaves_the_run_released_and_the_robot_at_rest() -> None:
    manager = Ended("holding", 900)
    run = _ended_run()
    RunManager._not_held_after_all(manager, run)  # type: ignore[arg-type]
    assert run.after == "released" and manager.changed == ["released"]
    assert manager.stored.state == "rest"
    assert manager.refreshed == [run]


def test_a_newer_store_state_is_left_alone() -> None:
    # 1_500 is after this run's end at 1_000, so the stored "holding" is newer.
    manager = Ended("holding", 1_500)
    run = _ended_run()
    RunManager._not_held_after_all(manager, run)  # type: ignore[arg-type]
    assert run.after == "released"
    assert manager.stored.state == "holding" and manager.stored.state_since == 1_500


ARM = "addr-fake-arm-1"


def _other_run(robot_id: str = ARM, *, active: bool, started_its_app: bool) -> Any:
    return SimpleNamespace(robot_ids=(robot_id,), active=active, process=object() if started_its_app else None)


@pytest.mark.parametrize(("active", "started_its_app", "stored"), [
    (True, True, "holding"),
    (True, False, "holding"),
    (False, True, "holding"),
    (False, False, "rest"),
])
def test_a_later_run_on_the_robot_keeps_it_from_being_stored_at_rest(
    active: bool, started_its_app: bool, stored: str,
) -> None:
    """A later run on a robot stored holding leaves ``state_since`` at 900, before this run's end at 1000."""
    manager = Ended("holding", 900)
    run = _ended_run()
    manager._runs = {run.id: run, "r_later": _other_run(active=active, started_its_app=started_its_app)}
    RunManager._not_held_after_all(manager, run)  # type: ignore[arg-type]
    assert run.after == "released" and manager.changed == ["released"]
    assert manager.stored.state == stored
    assert manager.refreshed == [run]


def test_only_a_run_on_this_robot_that_started_later_counts() -> None:
    manager = Ended("holding", 900)
    run = _ended_run()
    manager._runs = {
        "r_earlier": _other_run(active=False, started_its_app=True),
        run.id: run,
        "r_elsewhere": _other_run("addr-other-arm", active=True, started_its_app=True),
    }
    RunManager._not_held_after_all(manager, run)  # type: ignore[arg-type]
    assert manager.stored.state == "rest"


def test_a_run_no_longer_kept_is_older_than_every_run_that_is() -> None:
    run = _ended_run()
    kept = {"r_later": _other_run(active=False, started_its_app=True)}
    assert runs_mod._taken_since(kept, run, ARM) is True
    assert runs_mod._taken_since({}, run, ARM) is False
    assert runs_mod._taken_since({run.id: run}, run, ARM) is False

"""A driver whose hold needs its process outlives its app after a Stop, and the terminal lowers or releases it."""


from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from monorobot.hal.hold import HOLD_WORDS, hold_log_path, hold_record_path, read_hold_records
from monorobot.hal.registry import load_adapter, register_adapter
from tests.integration.stop_helpers import alive, wait_gone
from tests.robots.fake_process_hold import ProcessHoldArm, read_trace

REPO_ROOT = Path(__file__).resolve().parents[2]
SLUG = "fake_process_hold"

pytestmark = [
    pytest.mark.integration,
    pytest.mark.timeout(90),
    pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals and process sessions"),
]


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("MONOROBOT_HOME", str(tmp_path / ".monorobot"))
    monkeypatch.setenv("MONOROBOT_LOG_LEVEL", "INFO")
    monkeypatch.delenv("MONOROBOT_SERVE_REPORT", raising=False)
    register_adapter(SLUG, ProcessHoldArm, cmd_port=5797, tel_port=5798, override=True)
    pids: list[int] = []
    yield tmp_path
    for record in read_hold_records():
        pids.append(record.pid)
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def _cli(*args: str, timeout: float = 30.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "monorobot", "robot", *args], capture_output=True, text=True, timeout=timeout,
        cwd=REPO_ROOT, env=dict(os.environ), check=False,
    )


def _held_by_an_app_that_ended(tmp_path: Path, name: str = "trace", **kwargs: Any) -> tuple[int, Path, Any]:
    trace = tmp_path / f"{name}.txt"
    arm = load_adapter(SLUG, isolate=True, trace_path=str(trace), **kwargs)
    pid = arm.process_info()["pid"]
    assert arm.move_joints([0.2] * 5) is True
    arm.stop_and_latch()
    arm.close()
    assert arm.exit_effect == "hold"
    assert arm._supervisor.left_holding is True
    return pid, trace, arm


def _wait_record(pid: int, timeout: float = 10.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while True:
        try:
            return json.loads(hold_record_path(pid).read_text(encoding="utf-8"))
        except FileNotFoundError:
            assert time.monotonic() < deadline, f"process {pid} never wrote its hold record"
            time.sleep(0.05)


def test_the_driver_outlives_the_app_and_the_terminal_lowers_it(home: Path) -> None:
    pid, trace, arm = _held_by_an_app_that_ended(home)
    time.sleep(1.0)
    assert alive(pid)
    record = _wait_record(pid)
    assert record["robot"] == SLUG and record["run_id"] is None
    log = hold_log_path(pid).read_text(encoding="utf-8")
    assert HOLD_WORDS["driver"].format(slug=SLUG) in log
    assert read_trace(trace)[-2:] == ["stop", "hold"]

    lowered = _cli("lower", SLUG)
    assert lowered.returncode == 0, lowered.stdout + lowered.stderr
    assert "At rest, motors off." in lowered.stdout
    wait_gone(pid, 10.0)
    assert arm._supervisor.proc.wait(timeout=5) == 0
    assert read_trace(trace)[-1] == "lowered"
    assert _wait_record(pid)["ended"] == "lowered"
    assert read_hold_records() == []

    nothing = _cli("lower", SLUG)
    assert nothing.returncode == 1
    assert f"No {SLUG} driver holds an arm on this computer." in nothing.stdout + nothing.stderr


def test_the_terminal_releases_it_after_asking(home: Path) -> None:
    pid, trace, arm = _held_by_an_app_that_ended(home)
    _wait_record(pid)
    refused = subprocess.run(
        [sys.executable, "-m", "monorobot", "robot", "release", SLUG], capture_output=True, text=True, timeout=30,
        cwd=REPO_ROOT, env=dict(os.environ), stdin=subprocess.DEVNULL, check=False,
    )
    assert refused.returncode == 1
    assert alive(pid)
    released = _cli("release", SLUG, "--yes")
    assert released.returncode == 0, released.stdout + released.stderr
    assert "Released: motors off." in released.stdout
    wait_gone(pid, 10.0)
    assert arm._supervisor.proc.wait(timeout=5) == 0
    assert read_trace(trace)[-1] == "released"


def test_a_signal_while_holding_turns_the_motors_off(home: Path) -> None:
    pid, trace, arm = _held_by_an_app_that_ended(home)
    _wait_record(pid)
    os.kill(pid, signal.SIGTERM)
    assert arm._supervisor.proc.wait(timeout=10) == 0
    assert read_trace(trace)[-1] == "released"
    assert not hold_record_path(pid).exists()
    assert HOLD_WORDS["signal_release"].format(slug=SLUG) in hold_log_path(pid).read_text(encoding="utf-8")


def test_a_driver_that_dies_mid_lower_is_not_said_to_hold(home: Path) -> None:
    pid, trace, arm = _held_by_an_app_that_ended(home, lower_s=20.0)
    _wait_record(pid)
    lower = subprocess.Popen([sys.executable, "-m", "monorobot", "robot", "lower", SLUG], stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, cwd=REPO_ROOT, env=dict(os.environ))
    try:
        deadline = time.monotonic() + 20
        while "lowering" not in read_trace(trace):
            assert time.monotonic() < deadline, read_trace(trace)
            time.sleep(0.05)
        os.kill(pid, signal.SIGKILL)
        arm._supervisor.proc.wait(timeout=5)
        out, _ = lower.communicate(timeout=15)
    finally:
        if lower.poll() is None:
            lower.kill()
    assert lower.returncode == 1, out
    assert HOLD_WORDS["lost"].format(robot=SLUG) in " ".join(out.split())
    assert "holds where it is" not in out


def test_two_holding_drivers_need_a_pid(home: Path) -> None:
    first, first_trace, _ = _held_by_an_app_that_ended(home, "first")
    second, second_trace, _ = _held_by_an_app_that_ended(home, "second")
    _wait_record(first)
    _wait_record(second)
    which = _cli("lower", SLUG)
    assert which.returncode == 2, which.stdout + which.stderr
    assert str(first) in which.stdout + which.stderr and str(second) in which.stdout + which.stderr
    lowered = _cli("lower", SLUG, "--pid", str(second))
    assert lowered.returncode == 0, lowered.stdout + lowered.stderr
    wait_gone(second, 10.0)
    assert alive(first)
    assert read_trace(second_trace)[-1] == "lowered"
    assert read_trace(first_trace)[-1] == "hold"
    released = _cli("release", SLUG, "--yes")
    assert released.returncode == 0, released.stdout + released.stderr
    wait_gone(first, 10.0)


APP = textwrap.dedent("""
    import json, sys, time
    from monorobot.hal.registry import load_adapter, register_adapter
    from tests.robots.fake_process_hold import ProcessHoldArm

    register_adapter("fake_process_hold", ProcessHoldArm, cmd_port=5797, tel_port=5798, override=True)
    arm = load_adapter("fake_process_hold", isolate=True, trace_path=sys.argv[1], move_s=30.0)
    print(json.dumps(arm.process_info()), flush=True)
    arm.move_joints([0.2] * 5)
    time.sleep(60)
""")


def test_an_app_killed_mid_move_leaves_the_driver_holding(home: Path) -> None:
    script = home / "app.py"
    script.write_text(APP, encoding="utf-8")
    trace = home / "killed.txt"
    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT))
    app = subprocess.Popen([sys.executable, str(script), str(trace)], stdout=subprocess.PIPE, text=True, env=env,
                           cwd=REPO_ROOT)
    try:
        assert app.stdout is not None
        pid = json.loads(app.stdout.readline())["pid"]
        deadline = time.monotonic() + 20
        while "move" not in read_trace(trace):
            assert time.monotonic() < deadline, read_trace(trace)
            time.sleep(0.05)
        app.kill()
        app.wait(timeout=10)
    finally:
        if app.poll() is None:
            app.kill()
    record = _wait_record(pid)
    assert record["robot"] == SLUG
    time.sleep(1.0)
    assert alive(pid)
    assert read_trace(trace)[-2:] == ["stop", "hold"]
    released = _cli("release", SLUG, "--yes")
    assert released.returncode == 0, released.stdout + released.stderr
    wait_gone(pid, 10.0)
    assert read_trace(trace)[-1] == "released"

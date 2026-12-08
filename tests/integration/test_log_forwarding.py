"""Driver and device lines reach the app's stderr with ``MONOROBOT_FORWARD_CHILD_LOGS=1``, and never hold up a stop.

The copy goes through one bounded queue (``ChildLogForwarder``): when nobody reads the app's stderr, lines
are dropped and counted, and the threads reading the drivers' pipes never wait.
"""

from __future__ import annotations

import io
import json
import logging
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from monorobot.hal import supervisor
from monorobot.hal.supervisor import ChildLogForwarder, child_log_forwarder, format_child_line
from tests.sandbox import sandboxed_env

REPO_ROOT = Path(__file__).resolve().parents[2]
TS = 1791800000.25    # any time will do


class _Stream(io.StringIO):
    """A stderr that can be stalled, as a pipe nobody reads is."""

    def __init__(self) -> None:
        super().__init__()
        self.open_ = threading.Event()
        self.open_.set()
        self.waiting = threading.Event()

    def write(self, text: str) -> int:
        if not self.open_.is_set():
            self.waiting.set()
            self.open_.wait()
        return super().write(text)


def _wait(condition, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "condition not met in time"
        time.sleep(0.01)


def test_a_line_the_childs_logging_wrote_is_copied_as_it_is() -> None:
    line = "2026-10-08 07:27:22,069 WARNING monorobot.hal.adapters.sim_so101.follower: frozen at current pose"
    assert format_child_line(TS, "driver.sim_so101_follower", "INFO", line) == line


def test_any_other_line_is_a_log_line_of_the_child_that_printed_it() -> None:
    text = format_child_line(TS, "driver.sim_so101_follower", "WARNING", "Traceback (most recent call last):")
    stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(TS))
    assert text == f"{stamp},250 WARNING driver.sim_so101_follower: Traceback (most recent call last):"


def test_lines_go_to_the_stream_in_order() -> None:
    stream = _Stream()
    forwarder = ChildLogForwarder(stream)
    for i in range(5):
        assert forwarder.put("device.wrist", f"line {i}")
    _wait(lambda: stream.getvalue().count("\n") == 5)
    lines = stream.getvalue().splitlines()
    assert [line.split(": ", 1)[1] for line in lines] == [f"line {i}" for i in range(5)]
    assert all(" INFO device.wrist: " in line for line in lines)
    assert forwarder.dropped == 0


def test_a_stalled_stream_drops_lines_and_never_makes_put_wait(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING, logger="monorobot.hal.supervisor")
    stream = _Stream()
    stream.open_.clear()
    forwarder = ChildLogForwarder(stream, max_lines=3)
    forwarder.put("driver.x", "first")              # the writer takes it, then waits on the stream
    assert stream.waiting.wait(timeout=5)
    began = time.monotonic()
    accepted = [forwarder.put("driver.x", f"line {i}") for i in range(10)]
    assert time.monotonic() - began < 0.5
    assert accepted == [True] * 3 + [False] * 7
    assert forwarder.dropped == 7

    stream.open_.set()
    _wait(lambda: stream.getvalue().count("\n") == 4)
    _wait(lambda: "dropped 7 driver log lines" in caplog.text)


def test_drops_are_reported_at_most_once_a_minute(caplog: pytest.LogCaptureFixture) -> None:
    now = [100.0]
    forwarder = ChildLogForwarder(_Stream(), max_lines=1, report_every_s=60.0, clock=lambda: now[0])
    forwarder._writer = threading.current_thread()       # no writer: the queue stays full
    with caplog.at_level(logging.WARNING, logger="monorobot.hal.supervisor"):
        forwarder.put("driver.x", "kept")
        for _ in range(4):
            forwarder.put("driver.x", "dropped")
        assert forwarder.report_drops() == 4
        forwarder.put("driver.x", "dropped")
        now[0] += 59.0
        assert forwarder.report_drops() == 0           # too soon
        now[0] += 1.0
        forwarder.put("driver.x", "dropped")
        assert forwarder.report_drops() == 2
        assert forwarder.report_drops() == 0           # nothing new
    assert caplog.text.count("dropped 4 driver log lines") == 1
    assert caplog.text.count("dropped 2 driver log lines") == 1
    assert forwarder.dropped == 6


def test_one_forwarder_per_process_and_only_under_robot_app_store(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(supervisor, "_FORWARDER", None)
    monkeypatch.delenv(supervisor.FORWARD_LOGS_ENV, raising=False)
    assert child_log_forwarder() is None
    monkeypatch.setenv(supervisor.FORWARD_LOGS_ENV, "0")
    assert child_log_forwarder() is None
    monkeypatch.setenv(supervisor.FORWARD_LOGS_ENV, "1")
    first = child_log_forwarder()
    assert first is not None and child_log_forwarder() is first


_SHOW_DRIVER = """
import logging, sys
logging.basicConfig(level=logging.INFO, stream=open(sys.argv[1], "w"),
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
from monorobot.hal.registry import load_adapter
arm = load_adapter("sim_so101_follower", isolate=True, robot_id="sim-follower-1")
arm.close()
"""


@pytest.mark.timeout(120)
@pytest.mark.parametrize("forward", [True, False])
def test_driver_lines_reach_the_apps_stderr_only_under_robot_app_store(
    child_home: Path, tmp_path: Path, forward: bool,
) -> None:
    extra = {"MONOROBOT_SIM_ONLY": "1"}
    if forward:
        extra["MONOROBOT_FORWARD_CHILD_LOGS"] = "1"
    env = sandboxed_env(child_home, **extra)
    if not forward:
        env.pop("MONOROBOT_FORWARD_CHILD_LOGS", None)
    done = subprocess.run(
        [sys.executable, "-c", _SHOW_DRIVER, str(tmp_path / "app.log")], cwd=REPO_ROOT, env=env,
        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=90,
    )
    assert done.returncode == 0, done.stderr
    app_log = (tmp_path / "app.log").read_text()
    assert "AdapterSupervisor: spawning sim_so101_follower" in app_log
    driver_line = "INFO monorobot.hal.adapters.sim_so101.follower: Simulated SO-101 follower connected"
    assert (driver_line in done.stderr) is forward, done.stderr
    assert "HALSERVER_READY" not in done.stderr


@pytest.mark.timeout(120)
def test_a_stalled_stderr_never_holds_up_a_drivers_stop(child_home: Path, tmp_path: Path) -> None:
    """Nobody reads the app's stderr for 10 s while its simulated driver logs 1 MB: the stop still answers at once."""
    result = tmp_path / "result.json"
    began = time.monotonic()
    proc = subprocess.Popen(
        [sys.executable, "-c", "from tests.integration.log_flood_helpers import main; main()",
         str(result), str(tmp_path / "app.log")],
        cwd=REPO_ROOT, env=sandboxed_env(child_home, MONOROBOT_SIM_ONLY="1", MONOROBOT_FORWARD_CHILD_LOGS="1"),
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        assert proc.stdout is not None
        done = proc.stdout.readline()                 # stderr is not read meanwhile
        assert done.strip() == "DONE", (done, (tmp_path / "app.log").read_text())
        time.sleep(max(0.0, began + 10.0 - time.monotonic()))
        stdout, stderr = proc.communicate("\n", timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)

    assert proc.returncode == 0, stderr[-2000:]
    found = json.loads(result.read_text())
    assert max(found["estop_s"]) < 0.3, found
    assert found["dropped"] > 0, found
    assert "INFO tests.integration.log_flood_helpers: chatter 0 " in stderr
    assert os.path.getsize(tmp_path / "app.log") > 0

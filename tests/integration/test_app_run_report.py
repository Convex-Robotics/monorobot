"""Integration test: the run report of an app on the simulated SO-101 pair."""

from __future__ import annotations

import json
import os
import signal
import socket
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest
import zmq

from monorobot.hal.adapters.sim_so101._state import state_path, update_state
from monorobot.hal.rpc_protocol import decode_telemetry
from monorobot.hal.shm_transport import SharedFrameBuffer, SharedFrameBufferSpec
from monorobot.sdk.app import RUN_REPORT_SCHEMA, SERVE_REPORT_ENV
from tests.sandbox import sandboxed_env

pytestmark = [
    pytest.mark.timeout(120),
    pytest.mark.skipif(sys.platform == "win32", reason="POSIX driver processes"),
]

REPO_ROOT = Path(__file__).resolve().parents[2]
APP = REPO_ROOT / "tests" / "fixtures" / "teleop_sim"
CAMERA_APP = REPO_ROOT / "tests" / "fixtures" / "report_sim"


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _answers(endpoint: str) -> bool:
    if endpoint.startswith("ipc://"):
        return stat.S_ISSOCK(os.stat(endpoint[len("ipc://"):]).st_mode)
    assert endpoint.startswith("tcp://"), endpoint
    host, port = endpoint[len("tcp://"):].rsplit(":", 1)
    with socket.create_connection((host, int(port)), timeout=2.0):
        return True


def test_a_run_report_names_the_live_processes_of_the_robot_and_its_peer(child_home: Path) -> None:
    report = child_home / ".monorobot" / "runs" / "r_0123456789ab.report.json"
    log = child_home / "start.log"
    with open(log, "w") as out:     # a file, not a pipe: nothing here waits on the child's output
        child = subprocess.Popen(
            [sys.executable, "-m", "monorobot", "start", str(APP)],
            cwd=REPO_ROOT, env=sandboxed_env(child_home, MONOROBOT_SIM_ONLY="1", **{SERVE_REPORT_ENV: str(report)}),
            stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
        )
    try:
        deadline = time.monotonic() + 60
        while not report.exists():
            assert child.poll() is None, log.read_text()
            assert time.monotonic() < deadline, "no run report"
            time.sleep(0.05)
        found = json.loads(report.read_text())
        # Read while the app still runs: it copies the leader for 2 s once set up.
        assert child.poll() is None
        assert stat.S_IMODE(report.stat().st_mode) == 0o600
        assert found["schema"] == RUN_REPORT_SCHEMA
        assert found["app_pid"] == child.pid
        robot, leader = found["robot"], found["peers"]["leader"]
        assert (robot["role"], robot["type"], leader["type"]) == ("main", "sim_so101_follower", "sim_so101_leader")
        assert found["devices"] == {}
        pids = [found["app_pid"], robot["pid"], leader["pid"]]
        assert len(set(pids)) == 3 and all(_alive(pid) for pid in pids), pids
        for endpoint in (robot["cmd"], robot["tel"], leader["cmd"], leader["tel"]):
            assert _answers(endpoint), endpoint
        child.wait(timeout=90)
    finally:
        if child.poll() is None:
            child.terminate()
            child.wait(timeout=30)
    output = log.read_text()
    assert child.returncode == 0, output
    assert "run report written to" in output


def _telemetry_frame(endpoint: str) -> dict:
    ctx = zmq.Context()
    sub = ctx.socket(zmq.SUB)
    try:
        sub.setsockopt(zmq.LINGER, 0)
        sub.setsockopt(zmq.CONFLATE, 1)
        sub.setsockopt(zmq.SUBSCRIBE, b"")
        sub.setsockopt(zmq.RCVTIMEO, 10_000)
        sub.connect(endpoint)
        return decode_telemetry(sub.recv())
    finally:
        sub.close()
        ctx.term()


def test_a_run_report_gives_serve_the_camera_ring_and_leaves_out_what_did_not_start(child_home: Path) -> None:
    """The optional leader is unplugged and the optional ``top`` camera is absent, so neither is in the report."""
    monorobot_home = child_home / ".monorobot"
    update_state(state_path("sim-leader-1", monorobot_home / "sim"), {"connected": False})
    report = monorobot_home / "runs" / "r_0123456789ab.report.json"
    log = child_home / "start.log"
    env = sandboxed_env(
        child_home, MONOROBOT_SIM_ONLY="1", MONOROBOT_FAKE_CAMERAS="1", **{SERVE_REPORT_ENV: str(report)},
    )
    with open(log, "w") as out:
        child = subprocess.Popen(
            [sys.executable, "-m", "monorobot", "start", str(CAMERA_APP)],
            cwd=REPO_ROOT, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
        )
    try:
        deadline = time.monotonic() + 60
        while not report.exists():
            assert child.poll() is None, log.read_text()
            assert time.monotonic() < deadline, "no run report"
            time.sleep(0.05)
        found = json.loads(report.read_text())
        assert stat.S_IMODE(report.stat().st_mode) == 0o600
        assert set(found) == {"schema", "app_pid", "robot", "peers", "devices"}
        assert found["schema"] == RUN_REPORT_SCHEMA and found["app_pid"] == child.pid
        assert found["peers"] == {}
        assert set(found["devices"]) == {"wrist"}
        robot, wrist = found["robot"], found["devices"]["wrist"]
        assert set(robot) == {"role", "type", "pid", "cmd", "tel"} and robot["type"] == "sim_so101_follower"
        pids = [found["app_pid"], robot["pid"], wrist["pid"]]
        assert len(set(pids)) == 3 and all(_alive(pid) for pid in pids), pids

        assert set(wrist) == {"pid", "shm"}
        assert set(wrist["shm"]) == {"shm_name", "slot_shape", "slot_dtype", "num_slots"}
        ring = SharedFrameBuffer.attach(SharedFrameBufferSpec.from_dict(wrist["shm"]))
        try:
            frame, seq = ring.wait_next(0, timeout_s=10)
            assert frame is not None and list(frame.shape) == wrist["shm"]["slot_shape"]
            assert str(frame.dtype) == wrist["shm"]["slot_dtype"]
            _, later = ring.wait_next(seq, timeout_s=5)
            assert later > seq
        finally:
            ring.close()

        telemetry = _telemetry_frame(robot["tel"])
        assert telemetry["robot"] and len(telemetry["joints"]) >= 5
        assert _answers(robot["cmd"])
        assert child.poll() is None

        child.send_signal(signal.SIGTERM)                # ends the loop: the app exits 0
        child.wait(timeout=60)
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=30)
    output = log.read_text()
    assert child.returncode == 0, output
    assert output.count("run report written to") == 1
    assert "leader not found, running without it" in output
    assert "camera top not found, running without it" in output


def test_without_the_variable_a_run_writes_no_report(child_home: Path) -> None:
    env = sandboxed_env(child_home, MONOROBOT_SIM_ONLY="1")
    env.pop(SERVE_REPORT_ENV, None)
    done = subprocess.run(
        [sys.executable, "-m", "monorobot", "start", str(APP)],
        cwd=REPO_ROOT, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=90,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert "run report" not in done.stdout + done.stderr
    assert not (child_home / ".monorobot" / "runs").exists()

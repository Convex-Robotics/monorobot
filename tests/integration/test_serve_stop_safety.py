"""The Stop's safety cases on simulated arms (see ``stop_helpers.py``).

Nothing moves the arm after a Stop, a Stop during the environment step means the app never starts, and serve's own
socket to a driver never keeps it alive.
"""

from __future__ import annotations

import contextlib
import json
import os
import select
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from monorobot.packaging import envs
from monorobot.serve.run_plan import runs_dir
from tests.integration.stop_helpers import (
    Telemetry,
    add_sim,
    alive,
    ended,
    gap_deg,
    get_run,
    install,
    joints_deg,
    ok,
    run_log,
    running,
    serving,
    sim_state,
    start,
    stays_still,
    timed,
    until,
    use_fake_uv,
    use_home,
    wait_for_line,
    wait_gone,
    wait_held,
    wait_pose,
)
from tests.unit.fake_uv import FakeUv
from tests.waiting import until as poll_until

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups, pipes and signals"),
]

WORK_DEG = [0.0, -40.0, 20.0, 20.0, 0.0]       # where far_late and far_shutdown hold before their far move
STOP_MS = 300


@pytest.fixture
def fake_uv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, switch_env) -> FakeUv:
    return use_fake_uv(tmp_path, monkeypatch, switch_env)


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, child_home: Path, fake_uv: FakeUv) -> Path:
    return use_home(tmp_path, monkeypatch, child_home)


def _refused_far_move(log: str) -> bool:
    refused = "SimSO101FollowerAdapter.move_joints was not run"
    return "on_shutdown: moving far" in log and refused in log and "on_shutdown: moved far" not in log


def _a_stop_not_an_error(log: str) -> bool:
    """The app can't tell serve's Stop from an unplug, so its line says a robot's driver was stopped."""
    said = "App: a robot's driver was stopped, so on_shutdown() ended: SimSO101FollowerAdapter.move_joints was not run"
    wrong = ("error:", "on_shutdown() raised", "stopped on an error", "Traceback", "the app failed",
             "App: stopped by the user")
    return said in log and not any(word in log for word in wrong)


@pytest.mark.timeout(150)
def test_a_stop_while_running_or_connecting_refuses_the_far_move_of_on_shutdown(tmp_path: Path, home: Path) -> None:
    install(tmp_path, "far_late")
    with serving() as server:
        follower = add_sim(server)[0]

        run = start(server, "far_late", follower)
        wait_for_line(run["id"], "at the work pose", timeout=45)
        assert get_run(server, run["id"])["state"] == "running"
        wait_pose(follower, WORK_DEG)
        took, _ = timed(server, "POST", f"/v0/runs/{run['id']}/stop", {"source": "stop_button"})
        assert took < STOP_MS
        worst = stays_still(follower, WORK_DEG, seconds=3.0)
        done = ended(server, run["id"])
        log = run_log(run["id"])
        assert (done["state"], done["after"]) == ("stopped", "holding"), log
        assert _refused_far_move(log), log
        assert _a_stop_not_an_error(log), log
        print(f"\nrunning: the arm stayed within {worst:.3f} degrees")

        # While connecting: the arm holds from the run before, the report is 2 s late.
        late = start(server, "far_late", follower)
        assert late["connect_mode"] == "attach"
        wait_for_line(late["id"], "waiting 2.0 s before the run report", timeout=45)
        now = get_run(server, late["id"])
        assert (now["state"], now["starting_step"]) == ("starting", "connecting")
        took, answer = timed(server, "POST", f"/v0/runs/{late['id']}/stop", {"source": "esc"})
        assert took < STOP_MS
        assert answer["run"]["state"] == "stopping"
        worst = stays_still(follower, WORK_DEG, seconds=3.0)
        done = ended(server, late["id"])
        log = run_log(late["id"])
        assert (done["state"], done["after"]) == ("stopped", "holding"), log
        assert _refused_far_move(log), log
        assert _a_stop_not_an_error(log), log
        assert "moving to the work pose" not in log                 # setup() never ran
        assert sim_state(follower)["held"] is True
        print(f"connecting: the arm stayed within {worst:.3f} degrees")


@contextlib.contextmanager
def _serve_process(child_home: Path) -> Iterator[tuple[subprocess.Popen, tuple[int, str]]]:
    env = dict(os.environ, HOME=str(child_home))
    assert env["MONOROBOT_SIM_ONLY"] == "1"
    with open(child_home / "serve.err", "wb") as err:
        serve = subprocess.Popen([sys.executable, "-m", "monorobot", "serve"], env=env, stdin=subprocess.PIPE,
                                 stdout=subprocess.PIPE, stderr=err)
    try:
        assert serve.stdout is not None
        line = b""
        deadline = time.monotonic() + 60
        while not line.endswith(b"\n"):
            assert time.monotonic() < deadline, "serve never printed its ready line"
            if select.select([serve.stdout], [], [], 0.5)[0]:
                chunk = os.read(serve.stdout.fileno(), 1)
                assert chunk, (child_home / "serve.err").read_text()
                line += chunk
        _, port, token = line.decode().split()
        server = (int(port), token)
        assert ok(server, "GET", "/v0/health")["sim_only"] is True
        yield serve, server
    finally:
        if serve.poll() is None:
            serve.kill()
        serve.wait(timeout=20)


@pytest.mark.timeout(150)
def test_serve_gone_stops_the_run_and_on_shutdown_moves_nothing(tmp_path: Path, home: Path, child_home: Path) -> None:
    install(tmp_path, "far_shutdown")
    with _serve_process(child_home) as (serve, server):
        follower = add_sim(server)[0]
        run = start(server, "far_shutdown", follower)
        live = running(server, run["id"])
        assert live["state"] == "running", run_log(run["id"])
        wait_for_line(run["id"], "at the work pose")
        wait_pose(follower, WORK_DEG)
        assert serve.stdin is not None
        serve.stdin.close()                                          # the desktop app is gone
        worst = stays_still(follower, WORK_DEG, seconds=3.0)
        assert serve.wait(timeout=20) == 0
    log = run_log(run["id"])
    assert _refused_far_move(log), log
    assert not alive(live["pid"])
    line = json.loads((runs_dir() / "index.jsonl").read_text().splitlines()[-1])
    assert (line["id"], line["stopped_by"]) == (run["id"], "shutdown")
    assert sim_state(follower)["held"] is True
    print(f"\nserve gone: the arm stayed within {worst:.3f} degrees")


@pytest.mark.timeout(120)
def test_a_stop_during_the_environment_step_means_the_app_never_starts(
    tmp_path: Path, home: Path, fake_uv: FakeUv,
) -> None:
    app_path = install(tmp_path, "idle")
    stamp_file = envs.env_dir("idle", envs.read_pointer("idle").active) / envs.STAMP_FILE
    stamp = json.loads(stamp_file.read_text())
    stamp["engine_version"] = "0.0.1"                                # another engine built it: stale
    stamp_file.write_text(json.dumps(stamp))
    assert envs.env_status("idle").state == "stale"
    assert app_path.is_dir()
    with serving() as server:
        follower = add_sim(server)[0]
        before = sim_state(follower)
        fake_uv.configure(sleep=3)
        fake_uv.forget()
        run = start(server, "idle", follower)
        until(server, run["id"], lambda r: r["starting_step"] == "environment")
        deadline = time.monotonic() + 10
        while fake_uv.pid() is None:
            assert time.monotonic() < deadline, "uv never started"
            time.sleep(0.05)
        took, answer = timed(server, "POST", "/v0/stop", {"source": "esc"})
        assert took < STOP_MS
        assert (answer["runs"], answer["robots"]) == ([run["id"]], [follower])
        done = ended(server, run["id"], timeout=15)
        assert (done["state"], done["stopped_by"], done["pid"], done["after"]) == ("stopped", "esc", None, "resting")
        assert not (runs_dir() / f"{run['id']}.report.json").exists()
        time.sleep(3)
        assert not any(call["argv"][:3] == ["-m", "monorobot", "start"] for call in fake_uv.python_calls())
        assert not alive(fake_uv.pid() or 0)
        assert sim_state(follower) == before                          # nothing ever touched the arm


@pytest.mark.timeout(120)
def test_serves_own_socket_never_keeps_a_frozen_apps_driver_alive(tmp_path: Path, home: Path) -> None:
    install(tmp_path, "idle")
    with serving() as server:
        follower = add_sim(server)[0]
        run = start(server, "idle", follower)
        live = running(server, run["id"])
        assert live["state"] == "running", run_log(run["id"])
        time.sleep(0.5)                                              # serve's socket is connected by now
        driver = live["driver_pids"][0]
        os.kill(live["pid"], signal.SIGSTOP)
        try:
            gone = wait_gone(driver, timeout=4.0)
            state = wait_held(follower)
        finally:
            os.kill(live["pid"], signal.SIGCONT)
        print(f"\nthe frozen app's driver stopped the arm and exited after {gone:.2f} s")
        assert gone < 2.0                                            # heartbeat 0.5 s times 3, plus 0.5 s
        assert (state["held"], state["torque"]) == (True, "on")
        ok(server, "POST", f"/v0/runs/{run['id']}/stop", {"source": "esc"})
        assert ended(server, run["id"])["state"] in ("stopped", "failed")


@pytest.mark.timeout(180)
def test_a_driver_the_app_brought_back_is_reported_and_reached_by_serves_stop(tmp_path: Path, home: Path) -> None:
    """The restarts app brings its follower back when the driver dies (on_component_died's restart): its report is
    written again, serve follows the new driver (driver_pids, its Stop socket), and with the app frozen a Stop still
    freezes the arm at once, through serve's own latch to the new driver."""
    install(tmp_path, "restarts")
    with serving() as server:
        follower = add_sim(server)[0]
        run = start(server, "restarts", follower)
        live = running(server, run["id"])
        assert live["state"] == "running", run_log(run["id"])
        wait_for_line(run["id"], "sweep 1 ")
        old_driver = live["driver_pids"][0]
        os.kill(old_driver, signal.SIGKILL)                     # a crash of the driver, not an unplug
        wait_for_line(run["id"], "brought back, driver pid")
        deadline = time.monotonic() + 10
        while (now := get_run(server, run["id"]))["driver_pids"] in ([old_driver], []):
            assert time.monotonic() < deadline, ("serve never learned of the new driver", now)
            time.sleep(0.05)
        new_driver = now["driver_pids"][0]
        report = json.loads((runs_dir() / f"{run['id']}.report.json").read_text())
        assert report["robot"]["pid"] == new_driver != old_driver
        wait_for_line(run["id"], "sweep 6 ")
        telemetry = Telemetry(run["id"])
        try:
            telemetry.wait_moving()                             # the new driver's telemetry, read by serve
            os.kill(live["pid"], signal.SIGSTOP)                # an app that hangs
            try:
                time.sleep(0.25)
                began = time.monotonic()
                took, _answer = timed(server, "POST", "/v0/stop", {"robot_id": follower, "source": "esc"})
                time.sleep(0.4)
                late = telemetry.since(began + 0.1)
                confirmed = server.stops.confirmations(run["id"])
            finally:
                os.kill(live["pid"], signal.SIGCONT)
        finally:
            telemetry.close()
        done = ended(server, run["id"])
        log = run_log(run["id"])
    assert follower in confirmed, log                           # serve's own latch reached the new driver
    assert len(late) >= 5
    assert all(gap_deg(joints, late[0]) < 0.2 for joints in late)    # frozen from 100 ms after the Stop
    assert done["state"] == "stopped"
    assert took < STOP_MS


@pytest.mark.timeout(120)
def test_a_stop_freezes_the_arm_at_once_even_when_the_app_is_frozen(tmp_path: Path, home: Path) -> None:
    """The direct path: serve's own ``stop_and_latch`` reaches the driver, which a hung app can't hold up."""
    install(tmp_path, "sweeps")
    with serving() as server:
        follower = add_sim(server)[0]
        run = start(server, "sweeps", follower)
        live = running(server, run["id"])
        assert live["state"] == "running", run_log(run["id"])
        wait_for_line(run["id"], "sweep 1 ")
        telemetry = Telemetry(run["id"])
        try:
            telemetry.wait_moving()
            os.kill(live["pid"], signal.SIGSTOP)
            try:
                frozen_at = time.monotonic()
                # The driver goes on with the move alone: 2 degrees of it seen soon after the freeze (about 0.2 s
                # on a quiet computer), and in time for the Stop to come long before the watchdog's 1 s.
                poll_until(lambda: len(moving := telemetry.since(frozen_at + 0.05)) >= 2
                           and gap_deg(moving[0], moving[-1]) > 2.0, "the driver to go on with the move", timeout=0.6)
                began = time.monotonic()
                took, answer = timed(server, "POST", "/v0/stop", {"robot_id": follower, "source": "esc"})
                time.sleep(0.4)
                at_stop = telemetry.last_before(began)
                late = telemetry.since(began + 0.1)
                confirmed = server.stops.confirmations(run["id"])
            finally:
                os.kill(live["pid"], signal.SIGCONT)
        finally:
            telemetry.close()
        print(f"\nwith the app frozen: Stop answered in {took:.0f} ms, the driver confirmed in {confirmed} ms")
        assert took < STOP_MS
        assert answer["runs"] == [run["id"]]
        assert began + 0.1 < frozen_at + 1.0                         # long before the watchdog could act
        assert len(late) >= 5
        assert all(gap_deg(joints, late[0]) < 0.2 for joints in late)       # frozen from 100 ms after the Stop
        assert gap_deg(late[0], at_stop) < 36 * 0.1 + 0.7
        assert follower in confirmed                                  # serve's own latch did it
        done = ended(server, run["id"])
        assert (done["state"], done["after"]) == ("stopped", "holding"), run_log(run["id"])
        state = sim_state(follower)
        assert (state["held"], state["torque"]) == (True, "on")
        assert gap_deg(joints_deg(follower), late[-1]) < 0.5

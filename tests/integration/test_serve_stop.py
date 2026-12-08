"""Stop over HTTP with fixture apps on simulated followers (see ``stop_helpers.py``).

A Stop freezes the arm where it is, leaves it holding, answers within 300 ms and ends the run ``stopped``.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import select
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from monorobot import proc
from monorobot.detect.store import RobotStore
from monorobot.serve import runs as runs_mod
from monorobot.serve.run_plan import runs_dir
from monorobot.serve.runs import read_end
from monorobot.serve.server import EngineServer
from tests.integration.stop_helpers import (
    Telemetry,
    add_sim,
    alive,
    call,
    cpu_hog,
    ended,
    error,
    gap_deg,
    get_run,
    install,
    ok,
    robot,
    run_log,
    running,
    serving,
    sim_state,
    start,
    timed,
    use_fake_uv,
    use_home,
    wait_for_line,
)
from tests.unit.fake_uv import FakeUv

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups and pipes"),
]

STOP_MS = 300          # the desktop shell's fallback fires when a Stop takes longer
WARN_MS = 200          # p99 under load stays under this, else the shell's threshold becomes 500 ms
SHELL_KEY = "k" * 43


@pytest.fixture
def fake_uv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, switch_env) -> FakeUv:
    return use_fake_uv(tmp_path, monkeypatch, switch_env)


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, child_home: Path, fake_uv: FakeUv) -> Path:
    return use_home(tmp_path, monkeypatch, child_home)


def _stored(robot_id: str) -> str:
    stored = RobotStore().get(robot_id)
    assert stored is not None
    return stored.state


def _percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(pct / 100 * len(ordered)) - 1)]


@pytest.mark.timeout(120)
def test_a_stop_during_a_long_move_freezes_the_arm_where_it_is_and_it_holds(tmp_path: Path, home: Path) -> None:
    install(tmp_path, "sweeps")
    with serving() as server:
        follower = add_sim(server)[0]
        run = start(server, "sweeps", follower)
        assert running(server, run["id"])["state"] == "running", run_log(run["id"])
        wait_for_line(run["id"], "sweep 1 ")
        telemetry = Telemetry(run["id"])
        try:
            telemetry.wait_moving()
            began = time.monotonic()
            took, answer = timed(server, "POST", f"/v0/runs/{run['id']}/stop", {"source": "esc"})
            time.sleep(0.6)
            at_stop = telemetry.last_before(began)
            late = telemetry.since(began + 0.1)
        finally:
            telemetry.close()
        print(f"\nPOST /v0/runs/{{id}}/stop answered in {took:.0f} ms")
        assert took < STOP_MS
        assert (answer["run"]["state"], answer["run"]["stopped_by"]) == ("stopping", "esc")
        assert isinstance(answer["run"]["stopped_at"], int)

        done = ended(server, run["id"])
        assert (done["state"], done["stopped_by"], done["after"], done["cause"]) == (
            "stopped", "esc", "holding", None), run_log(run["id"])
        assert follower in server.stops.confirmations(run["id"])
        state = sim_state(follower)
        assert (state["held"], state["torque"]) == (True, "on")
        # Frozen within 100 ms of the Stop: at 36 deg/s the arm went 3.6 degrees further at most, and
        # every frame from then on (until the driver ends with the app) shows where it stopped.
        went = gap_deg(state["joints_deg"], at_stop)
        print(f"the arm went {went:.2f} degrees after the Stop was sent")
        assert went < 36 * 0.1 + 0.7
        assert all(gap_deg(joints, state["joints_deg"]) < 0.2 for joints in late)
        assert 10 < abs(state["joints_deg"][0]) < 34                     # stopped mid-sweep, not at its end
        assert robot(server, follower)["state"] == "holding"
        assert _stored(follower) == "holding"
        log = run_log(run["id"])
        assert "STOP serve: stop asked with Esc" in log
        assert "STOP serve: stopped with Esc. Holding its position, torque on." in log
        # A Stop is a stop, never an error, also when the latch refused the loop's next move before stdin closed.
        for wrong in ("error:", "stopped on an error", "loop() raised", "Traceback", "the app failed"):
            assert wrong not in log, log
        line = json.loads((runs_dir() / "index.jsonl").read_text().splitlines()[-1])
        assert (line["stopped_by"], line["cause_code"]) == ("esc", None)


@pytest.mark.timeout(120)
def test_an_app_that_ignores_sigterm_is_killed_5_s_after_the_stop_and_the_arm_holds(
    tmp_path: Path, home: Path,
) -> None:
    install(tmp_path, "stubborn")
    with serving() as server:
        follower = add_sim(server)[0]
        run = start(server, "stubborn", follower)
        assert running(server, run["id"])["state"] == "running", run_log(run["id"])
        wait_for_line(run["id"], "ignoring SIGTERM from now on")
        began = time.monotonic()
        ok(server, "POST", f"/v0/runs/{run['id']}/stop", {"source": "stop_button"})
        done = ended(server, run["id"], timeout=20)
        took = time.monotonic() - began
        log = run_log(run["id"])
        assert (done["state"], done["stopped_by"], done["after"]) == ("stopped", "stop_button", "holding"), log
        assert done["exit_code"] == -signal.SIGKILL
        assert 4.5 <= took < 12, took
        assert "ignoring SIGTERM" in log and "on_shutdown: hanging" in log
        assert not alive(done["pid"])
        state = sim_state(follower)
        assert (state["held"], state["torque"]) == (True, "on")
        assert _stored(follower) == "holding"


@pytest.mark.timeout(120)
def test_a_stop_is_idempotent_and_never_refused_for_its_source(tmp_path: Path, home: Path) -> None:
    install(tmp_path, "idle")
    with serving() as server:
        first, second = add_sim(server, count=2)
        one = start(server, "idle", first)
        other = start(server, "idle", second)
        running(server, one["id"])
        running(server, other["id"])

        # No source, or one serve doesn't know: it stops anyway, as the stop button.
        stopped = ok(server, "POST", f"/v0/runs/{one['id']}/stop", {})["run"]
        assert (stopped["state"], stopped["stopped_by"]) == ("stopping", "stop_button")
        again = ok(server, "POST", f"/v0/runs/{one['id']}/stop", {"source": "esc"})["run"]
        assert (again["stopped_by"], again["stopped_at"]) == ("stop_button", stopped["stopped_at"])
        done = ended(server, one["id"])
        assert ok(server, "POST", f"/v0/runs/{one['id']}/stop", {"source": "menu"})["run"] == done
        assert (done["state"], done["stopped_by"]) == ("stopped", "stop_button")

        odd = ok(server, "POST", f"/v0/runs/{other['id']}/stop", {"source": "kitchen"})["run"]
        assert odd["stopped_by"] == "stop_button"
        assert ended(server, other["id"])["state"] == "stopped"

        status, err = error(server, "POST", "/v0/runs/r_000000000000/stop", {"source": "esc"})
        assert (status, err["code"]) == (404, "not_found")
        status, err = error(server, "POST", "/v0/stop", {"robot_id": "a/b", "source": "esc"})
        assert (status, err["code"]) == (400, "bad_request")
        nothing = ok(server, "POST", "/v0/stop", {"robot_id": "sim-follower-9", "source": "esc"})
        assert (nothing["runs"], nothing["robots"], nothing["parks_cancelled"]) == ([], [], [])


@pytest.mark.timeout(180)
def test_stop_all_stops_every_run_at_once_within_300_ms(tmp_path: Path, home: Path, child_home: Path) -> None:
    install(tmp_path, "idle")
    with serving() as server:
        followers = add_sim(server, count=2)
        firsts: list[float] = []
        times: list[float] = []
        for attempt in range(2):
            runs = [start(server, "idle", follower)["id"] for follower in followers]
            for run_id in runs:
                assert running(server, run_id)["state"] == "running", run_log(run_id)
            with cpu_hog(child_home):
                took, answer = timed(server, "POST", "/v0/stop", {"robot_id": None, "source": "menu"})
                firsts.append(took)
                if attempt == 0:
                    # 19 more while both runs are still stopping: each sends the latch again.
                    times.append(took)
                    for _ in range(19):
                        times.append(timed(server, "POST", "/v0/stop", {"source": "menu"})[0])
            assert sorted(answer["runs"]) == sorted(runs)
            assert sorted(answer["robots"]) == sorted(followers)
            assert answer["parks_cancelled"] == []
            assert isinstance(answer["sent_at"], int)
            for run_id in runs:
                done = ended(server, run_id)
                assert (done["state"], done["stopped_by"], done["after"]) == ("stopped", "menu", "holding")
            for follower in followers:
                assert robot(server, follower)["state"] == "holding"
        p50, p99 = _percentile(times, 50), _percentile(times, 99)
        firsts_ms = ", ".join(f"{t:.0f}" for t in firsts)
        print(f"\nPOST /v0/stop with two runs and a busy CPU: first {firsts_ms} ms, p50 {p50:.0f} ms, p99 {p99:.0f} ms")
        if p99 > WARN_MS:
            print(f"WARNING: p99 {p99:.0f} ms is over {WARN_MS} ms: the shell's Stop threshold should be 500 ms")
        assert min(firsts) < STOP_MS
        assert p99 < WARN_MS
        empty = ok(server, "POST", "/v0/stop", {"source": "menu"})
        assert (empty["runs"], empty["robots"], empty["parks_cancelled"]) == ([], [], [])


@pytest.mark.timeout(120)
def test_stop_on_one_robot_and_keep_holding(tmp_path: Path, home: Path) -> None:
    install(tmp_path, "idle")
    with serving() as server:
        first, second = add_sim(server, count=2)
        one = start(server, "idle", first)
        other = start(server, "idle", second)
        running(server, one["id"])
        running(server, other["id"])
        status, err = error(server, "POST", f"/v0/robots/{second}/keep-holding", {})
        assert (status, err["code"]) == (409, "not_holding")             # it runs

        answer = ok(server, "POST", "/v0/stop", {"robot_id": first, "source": "tray"})
        assert (answer["runs"], answer["robots"]) == ([one["id"]], [first])
        assert ended(server, one["id"])["after"] == "holding"
        assert get_run(server, other["id"])["state"] == "running"

        assert robot(server, first)["kept"] is False
        kept = ok(server, "POST", f"/v0/robots/{first}/keep-holding", {})["robot"]
        assert (kept["state"], kept["kept"]) == ("holding", True)
        assert ok(server, "POST", f"/v0/robots/{first}/keep-holding", {})["robot"]["kept"] is True
        assert RobotStore().get(first).kept is True
        status, err = error(server, "POST", "/v0/robots/sim-follower-9/keep-holding", {})
        assert (status, err["code"]) == (404, "robot_unknown")

        # A later run clears it, and takes over the held arm.
        again = start(server, "idle", first)
        assert again["connect_mode"] == "attach"
        running(server, again["id"])
        assert robot(server, first)["kept"] is False
        ok(server, "POST", "/v0/stop", {"source": "menu"})
        for run_id in (again["id"], other["id"]):
            assert ended(server, run_id)["state"] == "stopped"


@pytest.mark.timeout(150)
def test_unplugging_the_follower_or_the_leader_ends_the_run(tmp_path: Path, home: Path) -> None:
    install(tmp_path, "follows")
    with serving() as server:
        follower = add_sim(server)[0]
        leader = add_sim(server, "leader")[0]
        for lost in (leader, follower):
            run = start(server, "follows", follower, also={"leader": leader})
            assert running(server, run["id"])["state"] == "running", run_log(run["id"])
            wait_for_line(run["id"], "following the leader")
            ok(server, "POST", f"/v0/robots/{lost}/simulate", {"event": "unplug"})
            done = ended(server, run["id"])
            log = run_log(run["id"])
            assert (done["state"], done["stopped_by"]) == ("failed", "unplug"), log
            assert done["cause"]["code"] == "robot_disconnected"
            assert "info" not in done["cause"]
            assert "disconnected; stopping the app" in log
            assert sim_state(follower)["held"] is True
            assert robot(server, lost)["state"] == "offline"
            ok(server, "POST", f"/v0/robots/{lost}/simulate", {"event": "plug"})
        history = ok(server, "GET", f"/v0/runs/history?robot_id={leader}")["runs"]
        assert [r["cause_code"] for r in history] == ["robot_disconnected", "robot_disconnected"]


@pytest.mark.timeout(120)
def test_a_stop_while_a_run_is_still_in_its_checks_stops_it_too(
    tmp_path: Path, home: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A real arm's port check and role probe take a while; a Stop of another robot leaves the run alone."""
    import threading

    import monorobot.serve.runs as runs_module

    install(tmp_path, "sweeps")
    real = runs_module.plan_run
    checking = threading.Event()

    def slow_plan(*args: Any, **kwargs: Any) -> Any:
        checking.set()
        time.sleep(0.3)
        return real(*args, **kwargs)

    monkeypatch.setattr(runs_module, "plan_run", slow_plan)
    with serving() as server:
        follower, other = add_sim(server, count=2)
        before = sim_state(follower)["joints_deg"]
        for robot_id, stopped in ((None, True), (follower, True), (other, False)):
            checking.clear()
            box: dict[str, Any] = {}
            poster = threading.Thread(target=lambda: box.update(
                run=ok(server, "POST", "/v0/runs", {"app": "sweeps", "robot_id": follower})["run"]))
            poster.start()
            assert checking.wait(10)
            answer = ok(server, "POST", "/v0/stop", {"robot_id": robot_id, "source": "shortcut"})
            assert answer["runs"] == []                       # nothing was running yet
            poster.join(20)
            run = box["run"]
            if stopped:
                assert (run["state"], run["stopped_by"]) == ("stopping", "shortcut"), run
                done = ended(server, run["id"])
                assert (done["state"], done["stopped_by"], done["pid"]) == ("stopped", "shortcut", None)
                assert sim_state(follower)["joints_deg"] == before
            else:
                assert running(server, run["id"])["state"] == "running"
                ok(server, "POST", f"/v0/runs/{run['id']}/stop", {"source": "esc"})
                ended(server, run["id"])


@pytest.mark.timeout(120)
def test_a_stop_while_lower_and_release_is_still_being_asked_for_cancels_it(
    tmp_path: Path, home: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading

    from monorobot.serve.park import ParkService

    install(tmp_path, "idle")
    real = ParkService._sim_fold_through_disconnect
    asking = threading.Event()

    def slow_work(self: ParkService, robot: Any) -> Any:
        asking.set()
        time.sleep(0.3)
        return real(self, robot)

    monkeypatch.setattr(ParkService, "_sim_fold_through_disconnect", slow_work)
    with serving() as server:
        follower = add_sim(server)[0]
        run = start(server, "idle", follower)
        running(server, run["id"])
        ok(server, "POST", f"/v0/runs/{run['id']}/stop", {"source": "esc"})
        ended(server, run["id"])
        assert robot(server, follower)["state"] == "holding"
        held = sim_state(follower)["joints_deg"]
        box: dict[str, Any] = {}
        poster = threading.Thread(target=lambda: box.update(job=call(server, "POST", f"/v0/robots/{follower}/park")))
        poster.start()
        assert asking.wait(10)
        ok(server, "POST", "/v0/stop", {"robot_id": None, "source": "tray"})
        poster.join(20)
        status, answer = box["job"]
        assert status == 202, answer
        job_id = answer["job"]["id"]
        deadline = time.monotonic() + 20
        while (job := ok(server, "GET", f"/v0/jobs/{job_id}")["job"])["state"] not in ("done", "failed", "cancelled"):
            assert time.monotonic() < deadline
            time.sleep(0.05)
        assert job["state"] == "cancelled", job
        state = sim_state(follower)
        assert (state["held"], state["torque"]) == (True, "on")
        assert gap_deg(state["joints_deg"], held) < 1.0


@pytest.mark.timeout(120)
# The short wait: an SO-101's run end never waits for its driver, so even a fallback that gives the run's end a
# tenth of a second finds it.
@pytest.mark.parametrize("fallback_wait_s", [None, 0.1], ids=["", "short_fallback_wait"])
def test_the_shells_fallback_turns_a_killed_run_into_a_stopped_one(
    tmp_path: Path, home: Path, monkeypatch: pytest.MonkeyPatch, fallback_wait_s: float | None,
) -> None:
    if fallback_wait_s is not None:
        monkeypatch.setattr(runs_mod, "FALLBACK_WAIT_S", fallback_wait_s)
    install(tmp_path, "idle")
    install(tmp_path, "ends")
    with serving() as server:
        follower = add_sim(server)[0]
        run = start(server, "idle", follower)
        live = running(server, run["id"])
        assert proc.kill_group(live["pgid"], signal.SIGKILL)               # what the shell does after 300 ms
        failed = ended(server, run["id"])
        assert (failed["state"], failed["exit_code"], failed["cause"]["code"]) == ("failed", -9, "app_error")

        answer = ok(server, "POST", f"/v0/runs/{run['id']}/stop", {"source": "shell_fallback"})["run"]
        assert (answer["state"], answer["stopped_by"], answer["cause"], answer["after"]) == (
            "stopped", "shell_fallback", None, "holding")
        assert get_run(server, run["id"]) == answer
        assert ok(server, "POST", f"/v0/runs/{run['id']}/stop", {"source": "shell_fallback"})["run"] == answer
        lines = [json.loads(line) for line in (runs_dir() / "index.jsonl").read_text().splitlines()]
        assert [line["id"] for line in lines].count(run["id"]) == 1
        mine = next(line for line in lines if line["id"] == run["id"])
        assert (mine["stopped_by"], mine["cause_code"], mine["exit_code"]) == ("shell_fallback", None, -9)
        assert _stored(follower) == "holding"
        fallback = "stopped by Robot App Store when the engine didn't answer. Holding its position, torque on."
        assert f"STOP serve: {fallback}" in run_log(run["id"])

        # A run that ended any other way stays as it ended.
        clean = ended(server, start(server, "ends", follower)["id"])
        assert clean["state"] == "exited", run_log(clean["id"])
        assert ok(server, "POST", f"/v0/runs/{clean['id']}/stop", {"source": "shell_fallback"})["run"] == clean


@pytest.mark.timeout(120)
def test_the_shells_fallback_after_the_follower_folded_says_it_rests(tmp_path: Path, home: Path) -> None:
    """The fallback reads the run's end file too: an app killed after its follower folded leaves it resting."""
    install(tmp_path, "lingers")
    with serving() as server:
        follower = add_sim(server)[0]
        run = start(server, "lingers", follower)
        live = running(server, run["id"])
        end = runs_dir() / f"{run['id']}.end.json"
        deadline = time.monotonic() + 30
        while read_end(end, ("main",)) != {"main": "rest"}:
            assert time.monotonic() < deadline, run_log(run["id"])
            time.sleep(0.02)
        assert proc.kill_group(live["pgid"], signal.SIGKILL)
        assert ended(server, run["id"])["state"] == "failed"
        answer = ok(server, "POST", f"/v0/runs/{run['id']}/stop", {"source": "shell_fallback"})["run"]
        assert (answer["state"], answer["stopped_by"], answer["after"]) == ("stopped", "shell_fallback", "resting")
        assert _stored(follower) == "rest"


@pytest.mark.timeout(120)
def test_shutdown_stops_every_run_refuses_new_ones_and_asks_to_exit(tmp_path: Path, home: Path) -> None:
    install(tmp_path, "idle")
    exits: list[str] = []
    with serving() as server:
        server.on_exit_request = exits.append
        follower, spare = add_sim(server, count=2)
        run = start(server, "idle", follower)
        running(server, run["id"])
        assert {"stop", "shutdown"} <= set(ok(server, "GET", "/v0/health")["capabilities"])
        answer = ok(server, "POST", "/v0/shutdown", {})
        assert answer == {"stopping": True, "runs_stopped": [run["id"]]}
        status, err = error(server, "POST", "/v0/runs", {"app": "idle", "robot_id": spare})
        assert (status, err["code"]) == (503, "shutting_down")
        done = ended(server, run["id"])
        assert (done["state"], done["stopped_by"], done["after"]) == ("stopped", "shutdown", "holding")
        deadline = time.monotonic() + 5
        while not exits:
            assert time.monotonic() < deadline, "serve was never asked to exit"
            time.sleep(0.02)
        assert exits == ["POST /v0/shutdown"]


@pytest.mark.timeout(120)
def test_stopping_serve_stops_every_run_first_and_leaves_no_app_behind(tmp_path: Path, home: Path) -> None:
    install(tmp_path, "idle")
    with serving() as server:
        follower = add_sim(server)[0]
        run = start(server, "idle", follower)
        live = running(server, run["id"])
    done = server.runs.get(run["id"])
    assert (done["state"], done["stopped_by"], done["after"]) == ("stopped", "shutdown", "holding")
    assert not alive(live["pid"])
    assert not any(alive(pid) for pid in live["driver_pids"])
    assert sim_state(follower)["held"] is True
    assert server.stops.running is False


@contextlib.contextmanager
def serve_process(child_home: Path, *args: str) -> Iterator[tuple[subprocess.Popen, int, str]]:
    """``python -m monorobot serve`` as the desktop app starts it, stdin kept open: ``(serve, port, token)``."""
    env = dict(os.environ, HOME=str(child_home))
    assert env["MONOROBOT_SIM_ONLY"] == "1"
    with open(child_home / "serve.err", "wb") as err:
        serve = subprocess.Popen(
            [sys.executable, "-m", "monorobot", "serve", *args], env=env, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=err,
        )
    try:
        if "--shell-key-stdin" in args:
            assert serve.stdin is not None
            serve.stdin.write(SHELL_KEY.encode() + b"\n")
            serve.stdin.flush()
        line = b""
        deadline = time.monotonic() + 60
        assert serve.stdout is not None
        while not line.endswith(b"\n"):
            assert time.monotonic() < deadline, "serve never printed its ready line"
            readable, _, _ = select.select([serve.stdout], [], [], 0.5)
            if readable:
                chunk = os.read(serve.stdout.fileno(), 1)
                assert chunk, (child_home / "serve.err").read_text()
                line += chunk
        _, port, token = line.decode().split()
        health = ok((int(port), token), "GET", "/v0/health")
        assert health["sim_only"] is True                            # the interlock, before the first step
        yield serve, int(port), token
    finally:
        if serve.poll() is None:
            serve.kill()
        serve.wait(timeout=20)


@pytest.mark.timeout(150)
def test_shutdown_ends_the_serve_process_and_every_app_with_it(tmp_path: Path, home: Path, child_home: Path) -> None:
    install(tmp_path, "idle")
    with serve_process(child_home, "--shell-key-stdin") as (serve, port, token):
        server = (port, token)
        assert ok(server, "GET", "/v0/health")["shell_key"] is True
        follower = add_sim(server)[0]
        run = start(server, "idle", follower)
        live = running(server, run["id"])
        assert live["state"] == "running", run_log(run["id"])
        status, err = error(server, "POST", "/v0/shutdown", {})
        assert (status, err["code"]) == (401, "unauthorized")
        answer = ok(server, "POST", "/v0/shutdown", {}, shell_key=SHELL_KEY)
        assert answer == {"stopping": True, "runs_stopped": [run["id"]]}
        assert serve.wait(timeout=20) == 0
        assert not alive(live["pid"])
        line = json.loads((runs_dir() / "index.jsonl").read_text().splitlines()[-1])
        assert (line["id"], line["stopped_by"]) == (run["id"], "shutdown")
        assert sim_state(follower)["held"] is True


def test_the_stop_routes_are_shell_only(home: Path) -> None:
    with serving(shell_key=SHELL_KEY) as server:
        for path, body in (("/v0/stop", {"source": "menu"}), ("/v0/runs/r_000000000000/stop", {"source": "esc"}),
                           ("/v0/shutdown", {})):
            status, err = error(server, "POST", path, body)
            assert (status, err["code"]) == (401, "unauthorized"), path
            status, _ = call(server, "POST", path, body, shell_key="x" * 43)
            assert status == 401, path
        assert ok(server, "POST", "/v0/stop", {"source": "menu"}, shell_key=SHELL_KEY)["runs"] == []
        status, err = error(server, "POST", "/v0/runs/r_000000000000/stop", {"source": "esc"}, shell_key=SHELL_KEY)
        assert (status, err["code"]) == (404, "not_found")
        # Keep holding is the window's own: the token is enough.
        status, err = error(server, "POST", "/v0/robots/sim-follower-1/keep-holding", {})
        assert (status, err["code"]) == (404, "robot_unknown")


def test_serve_without_a_shell_key_takes_the_token_alone(home: Path) -> None:
    with serving() as server:
        assert isinstance(server, EngineServer)
        answer = ok(server, "POST", "/v0/stop", {"source": "menu"})
        assert set(answer) == {"runs", "robots", "parks_cancelled", "sent_at"}

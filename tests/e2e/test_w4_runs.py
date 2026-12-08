"""Runs, Stop, Keep holding, Lower and release, logs, history, refused runs and shutdown, on the simulated
SO-101 pair, against a real serve.

Every serve runs with ``MONOROBOT_SIM_ONLY=1``: the only robots that move are simulated arms, no serial
port is opened and no real camera. The Stop times are printed in the session's summary ("e2e notes").
"""

from __future__ import annotations

import json
import math
import os
import shutil
import socket
import statistics
import subprocess
import threading
import time
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from monorobot.hal.adapters.hf_so101.follower import ARM_MOTOR_NAMES, REST_POSE_DEG
from monorobot.hal.adapters.sim_so101 import _state as sim_files
from tests.e2e.harness import FINISHED, RUN_ENDED, Engine, EventStream, Harness, Response, note

FOLLOWER = "sim_so101_follower"
LEADER = "sim_so101_leader"
WAVE = "convex-robotics/wave-hello"
TELEOP = "convex-robotics/teleop"
JOINTS = list(ARM_MOTOR_NAMES)
SIM_ONLY = "sim only"
RUN_KEYS = [
    "id", "app", "key", "version", "robot_id", "robot_type", "peers", "cameras", "camera_rule", "cameras_left_out",
    "record_camera", "api_keys", "state", "starting_step",
    "connect_mode", "pid", "pgid", "driver_pids", "started_at", "running_at", "ended_at", "exit_code", "cause",
    "stopped_by", "stopped_at", "after",
]
SUMMARY_KEYS = [
    "id", "app", "version", "robot_id", "started_at", "running_at", "ended_at", "exit_code", "cause_code",
    "stopped_by",
]
STOP_MS = 300.0               # a Stop answers within this, or the shell's fallback fires
FALLBACK_WARN_MS = 200.0      # p99 under load over this: the shell's fallback threshold becomes 500 ms
RUNNING_S = 10.0              # Wave hello reaches running within this
STILL_DEG = 0.5               # two reads of a held arm differ by less than this
# Where a person left the arm, motors off, before the first run: up and away from rest, so that
# "Lower and release" has a few seconds of folding to do (at 30 degrees a second).
WORK_POSE = [5.0, -30.0, 30.0, 30.0, 0.0]
SWAY_DEG = 10.0               # the Sway fixture's swing of shoulder_pan, each way
STOP_ROUNDS = 20
PREVIEWS = 4                  # camera previews open at once (serve's most), two per camera
SAMPLE_USB = "E2E0000004"


@pytest.fixture(autouse=True)
def _warm(e2e: Harness) -> None:
    """Python's byte-code caches for the simulated arm's driver, so a first run times like any other."""
    e2e.warm_sim()


def _install(eng: Engine, *names: str) -> None:
    for name in names:
        job = eng.install(f"convex-robotics/{name}")
        assert job["state"] == "done", job


def _add_sim(eng: Engine, type_slug: str) -> str:
    answer = eng.post("/v0/robots", {"via": "sim", "type": type_slug})
    assert answer.status == 200, answer
    return str(answer.body["robot"]["id"])


def _robot(eng: Engine, robot_id: str) -> dict[str, Any]:
    answer = eng.get(f"/v0/robots/{robot_id}")
    assert answer.status == 200, answer
    return dict(answer.body["robot"])


def _refused(answer: Response, status: int, code: str) -> dict[str, Any]:
    assert (answer.status, answer.error.get("code")) == (status, code), answer
    return answer.error


def _place(eng: Engine, robot_id: str, pose: list[float]) -> None:
    """A person moves the simulated arm, motors off, and leaves it in ``pose`` (degrees). Not while it runs."""
    path = eng.home / "sim" / f"{robot_id}.json"
    sim_files.update_state(path, {"joints_deg": [float(v) for v in pose], "torque": "off", "held": False})


def _joints(eng: Engine, robot_id: str) -> list[float]:
    """The simulated arm's joints, in degrees, as its state file says (written once a second, and at once on a stop)."""
    return [float(v) for v in eng.sim_state(robot_id)["joints_deg"]]


def _gap(a: list[float], b: list[float]) -> float:
    return max(abs(x - y) for x, y in zip(a, b, strict=True))


def _rest_of(pose: list[float]) -> list[float]:
    """Where the follower folds to from ``pose`` with no calibrated rest pose: shoulder_pan and wrist_roll stay."""
    return [REST_POSE_DEG.get(name, value) for name, value in zip(JOINTS, pose, strict=True)]


def _timed(eng: Engine, path: str, body: dict[str, Any]) -> tuple[float, Response]:
    """``POST path`` and how long its answer took, in milliseconds."""
    began = time.perf_counter()
    answer = eng.post(path, body)
    return (time.perf_counter() - began) * 1000.0, answer


def _running(eng: Engine, run_id: str, timeout: float = 45.0) -> dict[str, Any]:
    run = eng.wait_run(run_id, states={"running"}, timeout=timeout)
    assert run["state"] == "running", (run, eng.run_log(run_id))
    return run


def _stopped(eng: Engine, run_id: str, source: str) -> dict[str, Any]:
    run = eng.wait_run(run_id)
    assert (run["state"], run["stopped_by"], run["cause"]) == ("stopped", source, None), (run, eng.run_log(run_id))
    return run


def _run_states(stream: EventStream, run_id: str) -> list[str]:
    seen: list[str] = []
    for message in list(stream.messages):
        if message.get("topic") != "runs" or message["data"]["run"]["id"] != run_id:
            continue
        state = message["data"]["run"]["state"]
        if not seen or seen[-1] != state:
            seen.append(state)
    return seen


def _of_run(stream: EventStream, topic: str) -> list[dict[str, Any]]:
    return [m for m in list(stream.messages) if m.get("topic") == topic]


def _held_by_sway(eng: Engine, robot_id: str) -> list[float]:
    run = eng.start_run("sway", robot_id)
    _running(eng, run["id"])
    answer = eng.post(f"/v0/runs/{run['id']}/stop", {"source": "space"})
    assert answer.status == 200, answer
    ended = _stopped(eng, run["id"], "space")
    assert ended["after"] == "holding", ended
    state = eng.sim_state(robot_id)
    assert (state["held"], state["torque"]) == (True, "on"), state
    return [float(v) for v in state["joints_deg"]]


def _alive(pid: int) -> bool:
    """Whether ``pid`` runs: not gone and not a zombie waiting for its parent."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    stat = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True, check=False)
    return bool(stat.stdout.strip()) and not stat.stdout.strip().startswith("Z")


def _wait_gone(pid: int, timeout: float) -> float:
    began = time.monotonic()
    while _alive(pid):
        assert time.monotonic() - began < timeout, f"process {pid} still runs after {timeout:g} s"
        time.sleep(0.02)
    return time.monotonic() - began


def _processes_naming(text: str) -> list[str]:
    out = subprocess.run(["ps", "-A", "-o", "pid=,command="], capture_output=True, text=True, check=False).stdout
    return [line.strip() for line in out.splitlines() if text in line and "ps -A" not in line]


def _percentile(values: list[float], fraction: float) -> float:
    """Nearest rank: the smallest value with at least ``fraction`` of the values at or below it."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]


def _wait_for(probe: Callable[[], Any], *, timeout: float = 10.0, what: str = "the condition") -> Any:
    deadline = time.monotonic() + timeout
    while True:
        value = probe()
        if value:
            return value
        if time.monotonic() >= deadline:
            raise AssertionError(f"{what} did not happen within {timeout}s")
        time.sleep(0.05)


def _pip_started(eng: Engine, since: int) -> bool:
    return any(call["argv"][:2] == ["pip", "install"] for call in eng.fake_uv_calls()[since:])


@pytest.mark.requires("runs", "sim")
def test_wave_hello_runs_to_its_end_and_the_arm_rests(engine) -> None:
    eng = engine(signed_in="e2e-maker")
    _install(eng, "wave-hello")
    follower = _add_sim(eng, FOLLOWER)
    stream = eng.events(["runs", "run/*/log"])

    run = eng.start_run("wave-hello", follower)
    assert list(run) == RUN_KEYS
    assert (run["state"], run["app"], run["key"], run["version"]) == ("starting", "wave-hello", WAVE, "0.1.0"), run
    assert (run["robot_id"], run["robot_type"], run["peers"]) == (follower, FOLLOWER, {}), run
    assert run["cameras"] == []                 # its camera is optional and the arm has none: left out
    assert (run["connect_mode"], run["ended_at"], run["after"], run["stopped_by"]) == ("configure", None, None, None)
    began = time.monotonic()
    message = stream.wait("runs", lambda m: m["data"]["run"]["id"] == run["id"]
                          and m["data"]["run"]["state"] in ("running", *RUN_ENDED), timeout=RUNNING_S)
    took = time.monotonic() - began
    running = message["data"]["run"]
    assert running["state"] == "running", (running, eng.run_log(run["id"]))
    assert isinstance(message["seq"], int)
    assert isinstance(running["pid"], int) and isinstance(running["pgid"], int) and running["driver_pids"], running
    assert running["running_at"] >= running["started_at"], running
    assert _robot(eng, follower)["state"] == "running"

    ended = eng.wait_run(run["id"])
    assert (ended["state"], ended["exit_code"], ended["after"]) == ("exited", 0, "resting"), (ended,
                                                                                             eng.run_log(run["id"]))
    assert (ended["cause"], ended["stopped_by"], ended["stopped_at"]) == (None, None, None), ended
    assert _run_states(stream, run["id"]) == ["starting", "running", "exited"]
    robot = _robot(eng, follower)
    assert (robot["state"], robot["run_id"]) == ("ready", None), robot
    state = eng.sim_state(follower)
    assert (state["torque"], state["held"]) == ("off", False), state

    # Its log came on its own volatile topic: the app's lines and serve's own, the end included.
    topic = f"run/{run['id']}/log"
    stream.wait(topic, lambda m: any(line["logger"] == "serve" and "ended" in line["text"]
                                     for line in m["data"]["lines"]), timeout=5.0)
    logs = _of_run(stream, topic)
    assert logs and all(m["seq"] is None for m in logs), logs
    lines = [line for m in logs for line in m["data"]["lines"]]
    assert all(set(line) == {"ts", "level", "logger", "text"} for line in lines), lines[:3]
    assert any(line["logger"] == "serve" and line["level"] == "OK" for line in lines), lines
    assert any(line["logger"] == "wave-hello" and line["text"] == "Waving hello." for line in lines), lines
    note(f"Wave hello reached running {took:.1f} s after POST /v0/runs")


def _check_telemetry(stream: EventStream, run_id: str, robot_id: str) -> None:
    """At least 10 frames in the first second, never more than 16 in a second; joints in degrees; the supply volts."""
    topic = f"run/{run_id}/telemetry"
    first = stream.wait(topic, timeout=10.0)
    start = first["ts"]
    stream.wait(topic, lambda m: m["ts"] >= start + 2000, timeout=10.0)
    messages = _of_run(stream, topic)
    stamps = [m["ts"] for m in messages]
    in_first = sum(1 for ts in stamps if ts < start + 1000)
    assert in_first >= 10, f"{in_first} telemetry messages in the first second"
    busiest = max(sum(1 for other in stamps if ts <= other < ts + 1000) for ts in stamps)
    assert busiest <= 16, f"{busiest} telemetry messages in one second"
    for message in messages:
        data = message["data"]
        assert message["seq"] is None
        assert (data["run_id"], data["robot_id"], data["role"]) == (run_id, robot_id, "main"), data
        assert [j["name"] for j in data["joints"]] == JOINTS, data
        assert all(isinstance(j["deg"], float | int) for j in data["joints"]), data
        assert 0.0 <= data["gripper_open_pct"] <= 100.0, data
    assert any((m["data"]["extra"] or {}).get("supply_v") == 12.0 for m in messages), [m["data"] for m in messages]


def _check_health(stream: EventStream, run: dict[str, Any]) -> None:
    """A ``run/<id>/health`` message with the app and the arm's driver alive, its telemetry under 500 ms old."""
    def healthy(message: dict[str, Any]) -> bool:
        roles = {p["role"]: p for p in message["data"]["processes"]}
        main = roles.get("main") or {}
        age = main.get("telemetry_age_ms")
        return bool((roles.get("app") or {}).get("alive")) and main.get("alive") is True and \
            isinstance(age, int) and age < 500

    message = stream.wait(f"run/{run['id']}/health", healthy, timeout=10.0)
    assert message["seq"] is None and message["data"]["run_id"] == run["id"], message
    roles = {p["role"]: p for p in message["data"]["processes"]}
    assert roles["app"]["pid"] == run["pid"], (roles, run)
    assert roles["main"]["pid"] in run["driver_pids"], (roles, run)


@pytest.mark.requires("runs", "stop", "sim")
def test_sway_streams_telemetry_and_a_stop_holds_the_arm_at_once(engine) -> None:
    eng = engine(signed_in="e2e-maker")
    _install(eng, "sway")
    follower = _add_sim(eng, FOLLOWER)
    _place(eng, follower, WORK_POSE)
    stream = eng.events(["runs", "run/*/telemetry", "run/*/health"])

    times: list[float] = []
    ids: list[str] = []
    for n in range(3):
        run = eng.start_run("sway", follower)
        ids.append(run["id"])
        running = _running(eng, run["id"])
        assert running["connect_mode"] == ("configure" if n == 0 else "attach"), running
        if n == 0:
            _check_telemetry(stream, run["id"], follower)
            _check_health(stream, running)
            assert _robot(eng, follower)["state"] == "running"
        else:
            stream.wait(f"run/{run['id']}/telemetry", timeout=10.0)
        ms, answer = _timed(eng, f"/v0/runs/{run['id']}/stop", {"source": "esc"})
        assert answer.status == 200, answer
        times.append(ms)
        stopping = answer.body["run"]
        assert (stopping["id"], stopping["state"], stopping["stopped_by"]) == (run["id"], "stopping", "esc"), stopping
        assert isinstance(stopping["stopped_at"], int)
        ended = _stopped(eng, run["id"], "esc")
        assert ended["after"] == "holding", ended
        assert _run_states(stream, run["id"])[-3:] == ["running", "stopping", "stopped"], _run_states(stream, run["id"])
        robot = _robot(eng, follower)
        assert (robot["state"], robot["run_id"]) == ("holding", None), robot
        assert eng.sim_state(follower)["held"] is True

    median = statistics.median(times)
    note("Stop, POST /v0/runs/{id}/stop on Sway: " + ", ".join(f"{t:.1f}" for t in times)
         + f" ms, median {median:.1f} ms")
    assert median < STOP_MS, times

    first = _joints(eng, follower)
    time.sleep(1.0)
    assert _gap(first, _joints(eng, follower)) < STILL_DEG

    tail = eng.get(f"/v0/runs/{ids[-1]}/log?tail=5")
    assert tail.status == 200, tail
    assert len(tail.body["lines"]) == 5 and tail.body["total"] > 5 and tail.body["truncated"] is True, tail.body
    assert all(set(line) == {"ts", "level", "logger", "text"} for line in tail.body["lines"])
    history = eng.get(f"/v0/runs/history?robot_id={follower}")
    assert history.status == 200, history
    entries = history.body["runs"]
    assert [e["id"] for e in entries] == ids[::-1], entries          # newest first
    for entry in entries:
        assert list(entry) == SUMMARY_KEYS, entry
        assert (entry["app"], entry["robot_id"], entry["cause_code"], entry["stopped_by"]) == (
            "sway", follower, None, "esc"), entry
        assert isinstance(entry["running_at"], int) and entry["ended_at"] >= entry["running_at"], entry
    index = eng.home / "runs" / "index.jsonl"
    assert [json.loads(line)["id"] for line in index.read_text(encoding="utf-8").splitlines()] == ids


@pytest.mark.requires("runs", "stop", "park", "sim")
def test_keep_holding_is_kept_and_lower_and_release_folds_the_arm_to_rest(engine) -> None:
    eng = engine(signed_in="e2e-maker")
    _install(eng, "sway")
    follower = _add_sim(eng, FOLLOWER)
    _place(eng, follower, WORK_POSE)
    held = _held_by_sway(eng, follower)

    kept = eng.post(f"/v0/robots/{follower}/keep-holding", {})
    assert kept.status == 200, kept
    assert (kept.body["robot"]["state"], kept.body["robot"]["kept"]) == ("holding", True), kept.body
    (entry,) = json.loads((eng.home / "robots.json").read_text(encoding="utf-8"))["robots"]
    assert (entry["state"], entry["kept"]) == ("holding", True), entry
    eng.restart()
    robot = _robot(eng, follower)
    assert (robot["state"], robot["kept"]) == ("holding", True), robot

    stream = eng.events(["jobs", "robots"])
    target = _rest_of(held)
    began = time.monotonic()
    job = eng.start_job("POST", f"/v0/robots/{follower}/park")
    assert (job["kind"], job["target"], job["steps"]) == ("park", follower, ["connect", "lower", "release"]), job
    assert _robot(eng, follower)["state"] == "lowering"
    done = eng.wait_job(job["id"], states=FINISHED, timeout=30.0)
    took = time.monotonic() - began
    assert done["state"] == "done", done
    assert done["result"] == {"robot_id": follower}, done
    assert 3.0 <= took <= 15.0, f"the park took {took:.1f} s"
    steps: list[str] = []
    for message in list(stream.messages):
        data = message["data"]
        if message.get("topic") == "jobs" and data.get("id") == job["id"] and data["step"] \
                and (not steps or steps[-1] != data["step"]):
            steps.append(data["step"])
    assert steps == ["connect", "lower", "release"], steps

    robot = _robot(eng, follower)
    assert (robot["state"], robot["kept"], robot["job_id"]) == ("ready", False, None), robot
    state = eng.sim_state(follower)
    assert (state["torque"], state["held"]) == ("off", False), state
    assert _gap(_joints(eng, follower), target) <= 2.0, (_joints(eng, follower), target)
    (entry,) = json.loads((eng.home / "robots.json").read_text(encoding="utf-8"))["robots"]
    assert (entry["state"], entry["kept"]) == ("rest", False), entry
    note(f"Lower and release from a work pose took {took:.1f} s")


@pytest.mark.requires("runs", "stop", "sim")
def test_a_held_arm_is_taken_over_where_it_holds(engine) -> None:
    """The next run attaches: the arm starts from the pose it holds, never from rest or a reset.

    The joints Sway never drives read the held pose within 1 degree in the first telemetry
    message. Sway starts swinging shoulder_pan from where it holds as soon as its loop runs,
    so that joint is checked to sway around the held pose instead (within its 10 degrees).
    """
    eng = engine(signed_in="e2e-maker")
    _install(eng, "sway")
    follower = _add_sim(eng, FOLLOWER)
    _place(eng, follower, WORK_POSE)
    held = _held_by_sway(eng, follower)
    assert _gap(held, _rest_of(held)) > 20.0, held        # far from rest: a fold would show
    stream = eng.events(["runs", "run/*/telemetry"])

    run = eng.start_run("sway", follower)
    assert run["connect_mode"] == "attach", run
    _running(eng, run["id"])
    topic = f"run/{run['id']}/telemetry"
    first = stream.wait(topic, timeout=10.0)
    joints = [j["deg"] for j in first["data"]["joints"]]
    for name, got, want in zip(JOINTS, joints, held, strict=True):
        if name != "shoulder_pan":
            assert abs(got - want) <= 1.0, (name, joints, held)
    stream.wait(topic, lambda m: m["ts"] >= first["ts"] + 1000, timeout=10.0)
    pans = [m["data"]["joints"][0]["deg"] for m in _of_run(stream, topic)]
    assert all(abs(pan - held[0]) <= SWAY_DEG + 1.0 for pan in pans), (pans, held)
    assert eng.post(f"/v0/runs/{run['id']}/stop", {"source": "esc"}).status == 200
    _stopped(eng, run["id"], "esc")


@pytest.mark.requires("runs", "stop", "sim")
def test_stop_all_stops_sway_on_two_arms_at_once(engine) -> None:
    eng = engine(signed_in="e2e-maker")
    _install(eng, "sway")
    arms = [_add_sim(eng, FOLLOWER), _add_sim(eng, FOLLOWER)]
    runs = [eng.start_run("sway", arm) for arm in arms]
    for run in runs:
        _running(eng, run["id"])

    ms, answer = _timed(eng, "/v0/stop", {})
    assert answer.status == 200, answer
    assert sorted(answer.body) == ["parks_cancelled", "robots", "runs", "sent_at"], answer.body
    assert sorted(answer.body["runs"]) == sorted(r["id"] for r in runs), answer.body
    assert sorted(answer.body["robots"]) == sorted(arms) and answer.body["parks_cancelled"] == [], answer.body
    assert isinstance(answer.body["sent_at"], int)
    note(f"Stop, POST /v0/stop for Sway on two arms: {ms:.1f} ms")
    assert ms < STOP_MS, ms
    for run, arm in zip(runs, arms, strict=True):
        ended = _stopped(eng, run["id"], "stop_button")       # no source: recorded as the Stop button
        assert ended["after"] == "holding", ended
        assert _robot(eng, arm)["state"] == "holding"
        assert eng.sim_state(arm)["held"] is True


def _usb_follower(eng: Engine) -> dict[str, Any]:
    """An SO-101 follower saved on a USB board, as a Mac that had one would have it in ``robots.json``.

    Its port is a path under the test's temp root that doesn't exist: under the interlock serve
    never looks at it, and nothing here could reach a real serial device.
    """
    at = 1_791_800_000_000
    return {
        "id": f"usb-{SAMPLE_USB}", "type": "hf_so101_follower", "name": "Lefty", "via": "usb",
        "usb": {"serial_number": SAMPLE_USB, "vid": "1a86", "pid": "55d3", "location": "20-1.4"},
        "port": str(eng.harness.root / "no-such-port" / f"cu.usbmodem{SAMPLE_USB}1"), "host": None,
        "net_port": None, "calibration_id": f"usb-{SAMPLE_USB}", "rest_pose_deg": None, "cameras": [],
        "role_source": "probe", "detection": None, "state": "holding", "state_since": at, "kept": False,
        "added_at": at, "last_seen_at": at,
    }


@pytest.mark.requires("runs", "park", "sim")
def test_a_run_that_cant_start_is_refused_with_its_reason(engine) -> None:
    eng = engine(signed_in="e2e-maker")
    _install(eng, "wave-hello")
    follower = _add_sim(eng, FOLLOWER)
    leader = _add_sim(eng, LEADER)

    _refused(eng.post("/v0/runs", {"app": "no-such-app", "robot_id": follower}), 404, "not_installed")
    error = _refused(eng.post("/v0/runs", {"app": "wave-hello", "robot_id": leader}), 409, "wrong_robot")
    assert "hf_so101_follower" in error["info"]["robots"], error
    _refused(eng.post("/v0/runs", {"app": "wave-hello", "robot_id": "sim-follower-9"}), 404, "robot_unknown")
    assert eng.post(f"/v0/robots/{follower}/simulate", {"event": "unplug"}).status == 200
    error = _refused(eng.post("/v0/runs", {"app": "wave-hello", "robot_id": follower}), 409, "robot_offline")
    assert error["info"]["robot_id"] == follower, error
    assert eng.post(f"/v0/robots/{follower}/simulate", {"event": "plug"}).status == 200

    # The interlock: a real follower saved before serve started is refused before anything else
    # is judged about it, for a run and for a park, and nothing starts.
    eng.stop()
    path = eng.home / "robots.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    usb = _usb_follower(eng)
    saved["robots"].append(usb)
    path.write_text(json.dumps(saved), encoding="utf-8")
    eng.start()
    for answer in (eng.post("/v0/runs", {"app": "wave-hello", "robot_id": usb["id"]}),
                   eng.post(f"/v0/robots/{usb['id']}/park", {})):
        error = _refused(answer, 409, "robot_not_runnable")
        assert error["detail"] == SIM_ONLY, error
    assert eng.get("/v0/runs").body == {"runs": []}
    assert eng.get("/v0/jobs?active=1").body == {"jobs": []}
    assert not Path(usb["port"]).parent.exists()

    shutil.rmtree(eng.home / "envs" / "wave-hello")
    error = _refused(eng.post("/v0/runs", {"app": "wave-hello", "robot_id": follower}), 409, "env_missing")
    assert error["info"] == {"name": "wave-hello", "state": "missing"}, error
    assert eng.get("/v0/runs").body == {"runs": []}


@pytest.mark.requires("runs", "shutdown", "sim")
def test_shutdown_stops_the_run_and_serve_exits(engine) -> None:
    eng = engine(signed_in="e2e-maker")
    _install(eng, "sway")
    follower = _add_sim(eng, FOLLOWER)
    run = eng.start_run("sway", follower)
    running = _running(eng, run["id"])

    answer = eng.post("/v0/shutdown", {})
    assert answer.status == 200, answer
    assert answer.body == {"stopping": True, "runs_stopped": [run["id"]]}, answer.body
    assert eng.proc is not None
    began = time.monotonic()
    try:
        eng.proc.wait(5.0)
    except subprocess.TimeoutExpired:
        pytest.fail("serve still runs 5 s after POST /v0/shutdown")
    took = time.monotonic() - began
    _wait_gone(running["pid"], 1.0)
    for pid in running["driver_pids"]:
        _wait_gone(pid, 5.0)
    last = json.loads((eng.home / "runs" / "index.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert (last["id"], last["stopped_by"], last["cause_code"]) == (run["id"], "shutdown", None), last
    assert eng.sim_state(follower)["held"] is True
    note(f"serve exited {took:.1f} s after POST /v0/shutdown")


@pytest.mark.requires("runs", "stop", "park", "sim")
def test_a_stop_while_the_arm_is_lowered_holds_it_where_it_is(engine) -> None:
    eng = engine(signed_in="e2e-maker")
    _install(eng, "sway")
    follower = _add_sim(eng, FOLLOWER)
    _place(eng, follower, WORK_POSE)
    held = _held_by_sway(eng, follower)
    target = _rest_of(held)

    job = eng.start_job("POST", f"/v0/robots/{follower}/park")
    lowering = eng.wait_job(job["id"], states={"running", *FINISHED},
                            where=lambda j: j["step"] == "lower" or j["state"] in FINISHED, timeout=20.0)
    assert (lowering["state"], lowering["step"]) == ("running", "lower"), lowering
    time.sleep(1.0)
    ms, answer = _timed(eng, "/v0/stop", {})
    assert answer.status == 200, answer
    note(f"Stop, POST /v0/stop during Lower and release: {ms:.1f} ms")
    assert ms < STOP_MS, ms
    assert (answer.body["runs"], answer.body["robots"], answer.body["parks_cancelled"]) == (
        [], [follower], [job["id"]]), answer.body

    time.sleep(0.2)
    stopped_at = _joints(eng, follower)
    time.sleep(0.5)
    assert _gap(stopped_at, _joints(eng, follower)) < STILL_DEG
    assert _gap(stopped_at, held) > 2.0 and _gap(stopped_at, target) > 2.0, (held, stopped_at, target)  # mid-fold

    ended = eng.wait_job(job["id"], states=FINISHED, timeout=10.0)
    assert ended["state"] == "cancelled", ended
    robot = _robot(eng, follower)
    assert (robot["state"], robot["job_id"]) == ("holding", None), robot
    state = eng.sim_state(follower)
    assert (state["held"], state["torque"]) == (True, "on"), state
    assert _gap(_joints(eng, follower), stopped_at) < STILL_DEG


@pytest.mark.requires("runs", "stop", "envs", "sim")
def test_a_stop_while_the_environment_is_set_up_again_starts_nothing(engine, e2e: Harness) -> None:
    eng = engine(signed_in="e2e-maker")
    _install(eng, "wave-hello")
    follower = _add_sim(eng, FOLLOWER)
    # Another path to the same Python gives the env another key: it reads stale and the run
    # sets it up again first, slowly (the fake uv sleeps in pip).
    other_python = e2e.root / "bin" / f"python-{eng.n}"
    other_python.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(os.path.realpath(e2e.env_python()), other_python)
    eng.restart(env={"MONOROBOT_PYTHON": str(other_python), "FAKE_UV_DELAY_S": "5"})
    assert eng.apps()["wave-hello"]["env"]["state"] == "stale"
    arm = eng.sim_state(follower)
    calls = len(eng.fake_uv_calls())

    run = eng.start_run("wave-hello", follower)
    assert (run["state"], run["starting_step"]) == ("starting", "environment"), run
    rebuilding = eng.wait_run(run["id"], states={"starting", *RUN_ENDED},
                              where=lambda r: r["starting_step"] == "environment" or r["state"] in RUN_ENDED)
    assert (rebuilding["state"], rebuilding["starting_step"], rebuilding["pid"]) == ("starting", "environment",
                                                                                     None), rebuilding
    _wait_for(lambda: _pip_started(eng, calls), what="the fake uv's pip install")

    ms, answer = _timed(eng, "/v0/stop", {})
    assert answer.status == 200, answer
    note(f"Stop, POST /v0/stop during the environment step: {ms:.1f} ms")
    assert ms < STOP_MS, ms
    assert (answer.body["runs"], answer.body["robots"]) == ([run["id"]], [follower]), answer.body
    ended = eng.wait_run(run["id"], timeout=10.0)
    assert (ended["state"], ended["stopped_by"], ended["pid"], ended["cause"]) == (
        "stopped", "stop_button", None, None), ended
    assert ended["running_at"] is None, ended
    runs = eng.home / "runs"
    assert not (runs / f"{run['id']}.report.json").exists()
    assert not (runs / f"{run['id']}.binding.yaml").exists()

    time.sleep(3.0)
    assert _processes_naming(run["id"]) == []                  # no `monorobot start` of this run, ever
    assert eng.sim_state(follower) == arm
    assert _robot(eng, follower)["state"] == "ready"


class _Preview:
    """One camera preview (``GET /v0/cameras/<index>.mjpeg``) read on a thread, as the desktop app reads it."""

    def __init__(self, eng: Engine, index: int) -> None:
        self.sock = socket.create_connection(("127.0.0.1", eng.port), timeout=30)
        head = (f"GET /v0/cameras/{index}.mjpeg HTTP/1.1\r\nHost: {eng.host_header}\r\n"
                f"Authorization: Bearer {eng.token}\r\n\r\n")
        self.sock.sendall(head.encode("ascii"))
        reader = self.sock.makefile("rb")
        status = reader.readline().decode("latin-1")
        assert status.split(" ")[1] == "200", status
        while reader.readline() not in (b"\r\n", b""):
            pass
        self.parts = 0
        self.sock.settimeout(None)
        self._reader = reader
        self._thread = threading.Thread(target=self._read, daemon=True, name="e2e-preview")
        self._thread.start()

    def _read(self) -> None:
        try:
            while chunk := self._reader.read1(65536):
                self.parts += chunk.count(b"--mrframe")
        except (OSError, ValueError):
            return

    def close(self) -> None:
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.sock.close()
        self._thread.join(2.0)


@pytest.mark.requires("runs", "stop", "envs", "cameras", "sim")
def test_stop_answers_in_time_under_load(engine) -> None:
    """Teleop on the simulated pair, 20 times, each stopped and followed by a new run.

    Meanwhile another app's environment is set up (the fake uv sleeps in pip), four previews of
    two synthetic cameras stream, and an events client reads every run's log, telemetry and
    health. Half the Stops land while Teleop's two drivers start, half while it runs.
    """
    eng = engine(signed_in="e2e-maker")
    _install(eng, "teleop", "wave-hello")
    follower = _add_sim(eng, FOLLOWER)
    leader = _add_sim(eng, LEADER)
    eng.restart(env={"FAKE_UV_DELAY_S": "600", "MONOROBOT_FAKE_CAMERAS": "2"})
    shutil.rmtree(eng.home / "envs" / "wave-hello")
    calls = len(eng.fake_uv_calls())
    env_job = eng.start_job("POST", "/v0/apps/wave-hello/env")
    _wait_for(lambda: _pip_started(eng, calls), what="the other app's environment build")
    previews = [_Preview(eng, n % 2) for n in range(PREVIEWS)]
    stream = eng.events(["runs", "robots", "jobs", "run/*/log", "run/*/telemetry", "run/*/health"])

    times: dict[str, list[float]] = {"starting": [], "running": []}
    try:
        for n in range(STOP_ROUNDS):
            run = eng.start_run("teleop", follower)
            assert run["peers"] == {"leader": {"robot_id": leader, "type": LEADER}}, run
            if n % 2:
                # As soon as the app is spawned: its two drivers are starting.
                now = eng.wait_run(run["id"], states={"starting", "running", *RUN_ENDED},
                                   where=lambda r: r["starting_step"] == "connecting" or r["state"] != "starting")
                assert now["state"] in ("starting", "running"), (now, eng.run_log(run["id"]))
                when = now["state"]
            else:
                _running(eng, run["id"])
                stream.wait(f"run/{run['id']}/telemetry", timeout=10.0)
                when = "running"
            assert eng.job(env_job["id"])["state"] == "running"
            ms, answer = _timed(eng, "/v0/stop", {"source": "esc"})
            assert answer.status == 200, answer
            assert answer.body["runs"] == [run["id"]], answer.body
            times[when].append(ms)
            _stopped(eng, run["id"], "esc")
        assert all(preview.parts > 0 for preview in previews), [p.parts for p in previews]
        assert eng.job(env_job["id"])["state"] == "running"
    finally:
        for preview in previews:
            preview.close()
        eng.post(f"/v0/jobs/{env_job['id']}/cancel", {})

    every = times["starting"] + times["running"]
    p50, p99 = _percentile(every, 0.50), _percentile(every, 0.99)
    parts = [f"{len(ms)} while {when}, p99 {_percentile(ms, 0.99):.1f} ms" for when, ms in times.items() if ms]
    note(f"Stop under load, POST /v0/stop ({len(every)} Stops): p50 {p50:.1f} ms, p99 {p99:.1f} ms; "
         + "; ".join(parts))
    if p99 > FALLBACK_WARN_MS:
        text = (f"Stop p99 under load is {p99:.0f} ms, over {FALLBACK_WARN_MS:.0f} ms: "
                "the shell's fallback threshold should be 500 ms")
        note(f"WARNING: {text}")
        warnings.warn(text, stacklevel=1)
    assert p99 <= STOP_MS, sorted(every)

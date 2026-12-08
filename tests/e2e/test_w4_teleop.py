"""Teleop, a busy arm, unplugs during a run, Replay, a missing camera, a crash and a killed serve, against a real serve.

Every serve runs with ``MONOROBOT_SIM_ONLY=1``: the arms are the simulated pair and no serial port or camera is
ever opened.
"""

from __future__ import annotations

import os
import subprocess
import time
from typing import Any

import pytest

from tests.e2e.harness import FINISHED, Engine, EventStream, Harness, Response

FOLLOWER = "sim_so101_follower"
LEADER = "sim_so101_leader"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
FOLLOW_DEG = 10.0            # the follower is within this of the leader once Teleop has run 3 s
UNPLUG_S = 2.0               # a run on an arm that is unplugged ends within this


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


def _running(eng: Engine, run_id: str) -> dict[str, Any]:
    run = eng.wait_run(run_id, states={"running"}, timeout=45.0)
    assert run["state"] == "running", (run, eng.run_log(run_id))
    return run


def _ended(eng: Engine, run_id: str, state: str, timeout: float = 60.0) -> dict[str, Any]:
    run = eng.wait_run(run_id, timeout=timeout)
    assert run["state"] == state, (run, eng.run_log(run_id))
    return run


def _of_topic(stream: EventStream, topic: str) -> list[dict[str, Any]]:
    return [m for m in list(stream.messages) if m.get("topic") == topic]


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


def _wait_held(eng: Engine, robot_id: str, timeout: float) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while True:
        state = eng.sim_state(robot_id)
        if state.get("held") is True:
            return state
        assert time.monotonic() < deadline, f"{robot_id} never held: {state}"
        time.sleep(0.02)


def _joints(message: dict[str, Any]) -> list[float]:
    return [float(j["deg"]) for j in message["data"]["joints"]]


def _unplugged_ends_the_run(eng: Engine, run_id: str, robot_id: str) -> dict[str, Any]:
    answer = eng.post(f"/v0/robots/{robot_id}/simulate", {"event": "unplug"})
    assert answer.status == 200, answer
    began = time.monotonic()
    run = eng.wait_run(run_id, timeout=10.0)
    took = time.monotonic() - began
    assert run["state"] == "failed", (run, eng.run_log(run_id))
    assert (run["cause"]["code"], run["stopped_by"]) == ("robot_disconnected", "unplug"), run
    assert took <= UNPLUG_S, f"the run ended {took:.2f} s after the unplug"
    return run


@pytest.mark.requires("runs", "stop", "sim")
def test_teleop_copies_the_leader_and_a_stop_holds_the_follower_and_frees_the_leader(engine) -> None:
    eng = engine(signed_in="e2e-maker")
    _install(eng, "teleop")
    follower = _add_sim(eng, FOLLOWER)
    leader = _add_sim(eng, LEADER)
    stream = eng.events(["runs", "run/*/telemetry"])

    run = eng.start_run("teleop", follower)                    # no `also`: the one leader is found
    assert run["peers"] == {"leader": {"robot_id": leader, "type": LEADER}}, run
    running = _running(eng, run["id"])
    assert len(running["driver_pids"]) == 2, running           # the follower's driver and the leader's
    assert _robot(eng, leader)["state"] == "guiding"
    assert _robot(eng, follower)["state"] == "running"

    topic = f"run/{run['id']}/telemetry"
    first = stream.wait(topic, timeout=10.0)
    stream.wait(topic, lambda m: m["data"]["role"] == "leader" and m["ts"] >= first["ts"] + 3000, timeout=15.0)
    messages = _of_topic(stream, topic)
    assert {m["data"]["role"] for m in messages} == {"main", "leader"}
    by_role = {role: [m for m in messages if m["data"]["role"] == role] for role in ("main", "leader")}
    assert {m["data"]["robot_id"] for m in by_role["main"]} == {follower}
    assert {m["data"]["robot_id"] for m in by_role["leader"]} == {leader}
    assert all([j["name"] for j in m["data"]["joints"]] == JOINTS for m in messages)
    # After 3 s the follower copies the leader: compare the leader's last frame with the follower's nearest one.
    late = by_role["leader"][-1]
    nearest = min(by_role["main"], key=lambda m: abs(m["data"]["ts"] - late["data"]["ts"]))
    assert abs(nearest["data"]["ts"] - late["data"]["ts"]) <= 150, (nearest["data"], late["data"])
    gap = max(abs(a - b) for a, b in zip(_joints(nearest), _joints(late), strict=True))
    assert gap <= FOLLOW_DEG, (_joints(nearest), _joints(late))

    answer = eng.post(f"/v0/runs/{run['id']}/stop", {"source": "esc"})
    assert answer.status == 200, answer
    ended = _ended(eng, run["id"], "stopped")
    assert (ended["stopped_by"], ended["after"]) == ("esc", "holding"), ended
    robot = _robot(eng, follower)
    assert robot["state"] == "holding", robot
    assert eng.sim_state(follower)["held"] is True
    robot = _robot(eng, leader)
    assert robot["state"] == "ready", robot
    state = eng.sim_state(leader)
    assert (state["torque"], state["held"]) == ("off", False), state

    assert eng.delete(f"/v0/robots/{leader}", {}).status == 200
    error = _refused(eng.post("/v0/runs", {"app": "teleop", "robot_id": follower}), 409, "needs_robot")
    assert error["info"] == {"role": "leader", "type": "hf_so101_leader", "candidates": [], "reason": "none"}, error
    assert eng.get("/v0/runs?active=1").body == {"runs": []}


@pytest.mark.requires("runs", "sim")
def test_a_busy_arm_refuses_a_second_app_and_another_arm_goes_ahead(engine) -> None:
    eng = engine(signed_in="e2e-maker")
    _install(eng, "sway", "teleop")
    first = _add_sim(eng, FOLLOWER)
    second = _add_sim(eng, FOLLOWER)
    _add_sim(eng, LEADER)
    sway = eng.start_run("sway", first)
    _running(eng, sway["id"])

    error = _refused(eng.post("/v0/runs", {"app": "teleop", "robot_id": first}), 409, "robot_busy")
    assert error["info"] == {"robot_id": first, "run_id": sway["id"], "app": "sway"}, error
    other = eng.start_run("sway", second)
    _running(eng, other["id"])
    assert eng.run(sway["id"])["state"] == "running"
    assert sorted(r["id"] for r in eng.get("/v0/runs?active=1").body["runs"]) == sorted([sway["id"], other["id"]])


@pytest.mark.requires("runs", "sim")
def test_an_arm_unplugged_during_a_run_ends_it(engine) -> None:
    eng = engine(signed_in="e2e-maker")
    _install(eng, "sway", "teleop")
    follower = _add_sim(eng, FOLLOWER)
    leader = _add_sim(eng, LEADER)

    sway = eng.start_run("sway", follower)
    _running(eng, sway["id"])
    failed = _unplugged_ends_the_run(eng, sway["id"], follower)
    assert "disconnected" in failed["cause"]["message"], failed
    assert (_robot(eng, follower)["state"], _robot(eng, follower)["connected"]) == ("offline", False)
    assert eng.post(f"/v0/robots/{follower}/simulate", {"event": "plug"}).status == 200

    teleop = eng.start_run("teleop", follower)
    _running(eng, teleop["id"])
    failed = _unplugged_ends_the_run(eng, teleop["id"], leader)
    assert failed["peers"]["leader"]["robot_id"] == leader, failed
    assert _robot(eng, leader)["state"] == "offline"
    history = eng.get("/v0/runs/history").body["runs"]
    assert [(e["id"], e["cause_code"], e["stopped_by"]) for e in history] == [
        (teleop["id"], "robot_disconnected", "unplug"), (sway["id"], "robot_disconnected", "unplug")], history


@pytest.mark.requires("runs", "install", "sim")
def test_replay_runs_with_or_without_its_leader_and_its_data_outlives_it(engine) -> None:
    eng = engine(signed_in="e2e-maker")
    _install(eng, "replay")
    follower = _add_sim(eng, FOLLOWER)
    leader = _add_sim(eng, LEADER)
    saved = eng.home / "data" / "replay" / "e2e.txt"

    run = eng.start_run("replay", follower)
    assert run["peers"] == {"leader": {"robot_id": leader, "type": LEADER}}, run
    ended = _ended(eng, run["id"], "exited")
    assert (ended["exit_code"], ended["after"]) == (0, "resting"), ended
    assert saved.read_text(encoding="utf-8") == f"ran on {FOLLOWER}\n"
    assert any("Leader arm found." in line for line in eng.run_log(run["id"], tail=200)), eng.run_log(run["id"])

    assert eng.delete(f"/v0/robots/{leader}", {}).status == 200
    saved.unlink()
    run = eng.start_run("replay", follower)
    assert run["peers"] == {}, run
    ended = _ended(eng, run["id"], "exited")
    assert ended["exit_code"] == 0, ended
    assert saved.is_file()
    assert any("Leader arm not used." in line for line in eng.run_log(run["id"], tail=200)), eng.run_log(run["id"])

    job = eng.start_job("DELETE", "/v0/apps/replay", {})
    done = eng.wait_job(job["id"], states=FINISHED)
    assert done["state"] == "done" and done["result"]["data_kept"] is True, done
    assert not (eng.home / "apps" / "replay").exists()
    assert saved.read_text(encoding="utf-8") == f"ran on {FOLLOWER}\n"


@pytest.mark.requires("runs", "sim")
def test_an_app_that_needs_a_camera_the_arm_lacks_is_refused(engine) -> None:
    eng = engine(signed_in="e2e-maker")
    _install(eng, "wave-when-seen")
    follower = _add_sim(eng, FOLLOWER)
    _refused(eng.post("/v0/runs", {"app": "wave-when-seen", "robot_id": follower}), 409, "no_camera")
    assert eng.get("/v0/runs").body == {"runs": []}


@pytest.mark.requires("runs", "sim")
def test_an_app_that_crashes_fails_with_its_traceback_in_the_log(engine) -> None:
    eng = engine(signed_in="e2e-maker")
    _install(eng, "oops")
    follower = _add_sim(eng, FOLLOWER)
    run = eng.start_run("oops", follower)
    ended = _ended(eng, run["id"], "failed")
    assert ended["running_at"] is not None, ended              # it ran, then crashed
    cause = ended["cause"]
    assert cause["code"] == "app_error", ended
    assert isinstance(cause["info"]["exit_code"], int) and cause["info"]["exit_code"] != 0, cause
    assert ended["exit_code"] == cause["info"]["exit_code"] and ended["stopped_by"] is None, ended
    lines = eng.run_log(run["id"], tail=200)
    assert any("Traceback (most recent call last)" in line for line in lines), lines
    assert any("RuntimeError: e2e crash" in line for line in lines), lines
    (entry,) = eng.get(f"/v0/runs/history?robot_id={follower}").body["runs"]
    assert (entry["id"], entry["cause_code"]) == (run["id"], "app_error"), entry


@pytest.mark.requires("runs", "sim")
def test_serve_killed_during_a_run_ends_the_app_and_the_arm_holds(engine) -> None:
    eng = engine(signed_in="e2e-maker")
    _install(eng, "sway")
    follower = _add_sim(eng, FOLLOWER)
    run = eng.start_run("sway", follower)
    running = _running(eng, run["id"])

    eng.kill()                                   # its end of the app's stdin closes with it
    took = _wait_gone(running["pid"], 3.0)
    state = _wait_held(eng, follower, 3.0)
    assert state["torque"] == "on", state
    for pid in running["driver_pids"]:
        _wait_gone(pid, 10.0)                    # the driver saw its app go, stopped and ended

    eng.start()
    robot = _robot(eng, follower)
    assert robot["state"] == "holding", robot
    assert eng.get("/v0/runs?active=1").body == {"runs": []}
    assert eng.sim_state(follower)["held"] is True
    assert took <= 3.0

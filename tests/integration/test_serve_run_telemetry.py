"""A run's log, telemetry and health over a real serve, with the ``teleop`` fixture app on the simulated pair.

The leader moves by itself and the follower copies it.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from monorobot.packaging import envs
from monorobot.serve.run_plan import runs_dir
from monorobot.serve.server import EngineServer
from tests.integration.test_serve_runs import _add_followers, _call, _ended, _install, _ok, _serve, _start, _until
from tests.unit.fake_uv import FakeUv, write_fake_uv

pytestmark = [
    pytest.mark.integration,
    pytest.mark.timeout(120),
    pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups and pipes"),
]

SO101_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, child_home: Path, switch_env) -> Iterator[Path]:
    for var in (envs.ENGINE_WHEEL_ENV, envs.ENGINE_SOURCE_ENV, envs.ENGINE_ID_ENV, envs.PYTHON_ENV, "UV_CACHE_DIR"):
        monkeypatch.delenv(var, raising=False)
    switch_env(MONOROBOT_ENV_NO_ROBOT_EXTRAS="1")
    fake: FakeUv = write_fake_uv(tmp_path / "fake-uv")
    monkeypatch.setenv(envs.UV_ENV, str(fake.path))
    monkeypatch.setenv("HOME", str(child_home))
    monkeypatch.setenv("HF_LEROBOT_CALIBRATION", str(tmp_path / "calibration"))
    envs.reset_marks()
    yield child_home
    envs.reset_marks()


class Stream:
    def __init__(self, server: EngineServer) -> None:
        self.sub, _, _ = server.bus.subscribe(topics=("run/*",))
        self.seen: list[tuple[str, int | None, dict[str, Any]]] = []

    def take(self) -> list[tuple[str, int | None, dict[str, Any]]]:
        while (event := self.sub.next(timeout=0.05)) is not None:
            self.seen.append((event.topic, event.seq, event.data))
        return self.seen

    def data(self, topic: str) -> list[dict[str, Any]]:
        return [data for name, _, data in self.take() if name == topic]


def _wait_for(check: Any, what: str, timeout: float = 20.0) -> Any:
    deadline = time.monotonic() + timeout
    while not (found := check()):
        assert time.monotonic() < deadline, what
        time.sleep(0.05)
    return found


def test_a_teleop_run_streams_its_log_telemetry_and_health(tmp_path: Path, home: Path) -> None:
    _install(tmp_path, "teleop")
    for server in _serve():
        follower = _add_followers(server, 1)[0]
        leader = _ok(server, "POST", "/v0/robots", {"via": "sim", "type": "sim_so101_leader"})["robot"]["id"]
        stream = Stream(server)
        run = _start(server, "teleop", follower)                 # the leader is filled in: the only one
        run_id = run["id"]
        assert run["peers"] == {"leader": {"robot_id": leader, "type": "sim_so101_leader"}}
        running = _until(server, run_id, lambda r: r["state"] == "running")
        telemetry, log, health = (f"run/{run_id}/{kind}" for kind in ("telemetry", "log", "health"))

        _wait_for(lambda: {d["role"] for d in stream.data(telemetry)} >= {"main", "leader"}, "telemetry for both")
        started = time.monotonic()
        time.sleep(2.0)
        window = time.monotonic() - started
        frames = stream.data(telemetry)
        assert all(seq is None for name, seq, _ in stream.seen if name.startswith(f"run/{run_id}/"))   # volatile
        by_role = {role: [d for d in frames if d["role"] == role] for role in ("main", "leader")}
        assert by_role["main"][0]["robot_id"] == follower and by_role["leader"][0]["robot_id"] == leader
        for role, got in by_role.items():
            first = got[0]
            assert list(first) == [
                "run_id", "robot_id", "role", "ts", "joints", "gripper_open_pct", "is_moving", "pose",
                "base_velocity", "imu", "battery_pct", "extra",
            ]
            assert first["run_id"] == run_id
            assert [j["name"] for j in first["joints"]] == SO101_JOINTS
            assert all(isinstance(j["deg"], float) for j in first["joints"])
            assert 0.0 <= first["gripper_open_pct"] <= 100.0
            assert any(d["extra"] for d in got), role                # sent about once a second, then kept
            recent = [d for d in got if d["ts"] >= got[-1]["ts"] - 1000]
            assert len(recent) <= 16, (role, len(recent))            # at most 15 a second
        main_extra = next(d["extra"] for d in by_role["main"] if d["extra"])
        assert main_extra["supply_v"] == 12.0
        assert len(by_role["leader"]) >= 10 * window * 0.6, len(by_role["leader"])
        # The scripted hand moves the leader, and the follower copies it.
        pans = [d["joints"][0]["deg"] for d in by_role["leader"]]
        assert max(pans) - min(pans) > 1.0, pans
        pans = [d["joints"][0]["deg"] for d in by_role["main"]]
        assert max(pans) - min(pans) > 1.0, pans

        reports = stream.data(health)
        assert reports, "no health"
        last = reports[-1]
        assert last["run_id"] == run_id
        roles = {p["role"]: p for p in last["processes"]}
        assert set(roles) >= {"app", "main", "leader"}
        assert roles["app"]["pid"] == running["pid"]
        assert {roles["main"]["pid"], roles["leader"]["pid"]} == set(running["driver_pids"])
        assert all(p["alive"] for p in last["processes"])
        assert all(0 <= roles[role]["telemetry_age_ms"] < 1000 for role in ("main", "leader"))

        lines = [line for batch in stream.data(log) for line in batch["lines"]]
        assert {"ts", "level", "logger", "text"} == set(lines[0])
        assert any(
            (line["level"], line["logger"], line["text"]) == ("OK", "serve", "starting teleop 0.1.0 on SO-101 follower")
            for line in lines
        ), lines[:5]
        assert any(line["logger"] == "teleop" and line["text"] == "following the leader" for line in lines)
        assert any(line["logger"] == "teleop" and line["level"] == "INFO" for line in lines)

        tail = _ok(server, "GET", f"/v0/runs/{run_id}/log?tail=5")
        assert len(tail["lines"]) == 5 and tail["total"] >= len(lines) and tail["truncated"] is True
        whole = _ok(server, "GET", f"/v0/runs/{run_id}/log")
        assert len(whole["lines"]) == min(whole["total"], 500)
        if whole["total"] <= 500:
            assert whole["lines"][0] == lines[0]
        for bad in ("0", "-3", "x"):
            status, answer = _call(server, "GET", f"/v0/runs/{run_id}/log?tail={bad}")
            assert (status, answer["error"]["code"]) == (400, "bad_request"), bad
        status, answer = _call(server, "GET", "/v0/runs/r_000000000000/log")
        assert (status, answer["error"]["code"]) == (404, "not_found")

        server.runs.request_stop(run_id, "stop_button")
        done = _ended(server, run_id)
        assert done["state"] == "stopped"
        _wait_for(lambda: any(
            line["level"] == "STOP" and line["text"].startswith("stopped with the Stop button.")
            for batch in stream.data(log) for line in batch["lines"]
        ), "the last line")
        _wait_for(lambda: not any(reader.alive for reader in server.run_streams.readers()), "the readers stop", 5)
        quiet = len(stream.data(health))
        time.sleep(0.5)
        assert len(stream.data(health)) == quiet                   # no health once the run ended
        kept = _ok(server, "GET", f"/v0/runs/{run_id}/log?tail=2000")

    # After a restart the log is read back from its file.
    for server in _serve():
        again = _ok(server, "GET", f"/v0/runs/{run_id}/log?tail=2000")
        file_lines = (runs_dir() / f"{run_id}.log").read_text(encoding="utf-8").splitlines()
        assert again["total"] == len(file_lines) == kept["total"]
        assert [(x["level"], x["logger"], x["text"]) for x in again["lines"]] == [
            (x["level"], x["logger"], x["text"]) for x in kept["lines"]]
        assert again["lines"][0]["ts"] <= again["lines"][-1]["ts"]
        assert abs(again["lines"][-1]["ts"] - done["ended_at"]) < 2000

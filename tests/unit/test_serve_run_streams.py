"""Unit tests for ``monorobot.serve.run_streams``: a run's log, telemetry and health."""

from __future__ import annotations

import math
import os
import subprocess
import sys
import time
import types
from pathlib import Path
from typing import Any

import pytest
import zmq

from monorobot.hal.rpc_protocol import encode_telemetry
from monorobot.serve.api import ApiError
from monorobot.serve.events import EventBus
from monorobot.serve.request import Request
from monorobot.serve.routes import runs as runs_routes
from monorobot.serve.run_plan import MAIN, RunPlan, RunRobot, runs_dir
from monorobot.serve.run_streams import (
    RunStreams,
    TelemetryReader,
    Throttle,
    clean_extra,
    local_endpoint,
    log_line,
    parse_line,
    process_alive,
    read_log_file,
    robot_shape,
    stamp_ms,
    telemetry,
)
from monorobot.serve.runs import Run

RUN_ID = "r_0123456789ab"
STAMP = "2026-10-17 09:00:00,123"
TELEMETRY_FIELDS = [
    "run_id", "robot_id", "role", "ts", "joints", "gripper_open_pct", "is_moving", "pose", "base_velocity",
    "imu", "battery_pct", "extra",
]
SO101_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]


def _robot(role: str, robot_id: str, type_: str) -> RunRobot:
    return RunRobot(
        role=role, robot_id=robot_id, name=robot_id, type=type_, app_type=type_, via="sim", port=None,
        kwargs={}, connect_mode="configure", stop_effect="holds",
    )


def _run(run_id: str = RUN_ID, *, leader: bool = False) -> Run:
    peers = {"leader": _robot("leader", "sim-leader-1", "sim_so101_leader")} if leader else {}
    plan = RunPlan(
        run_id=run_id, app="teleop", key=None, version="0.1.0", app_dir=Path("/nowhere"), env_state="ready",
        python=None, data_dir=Path("/nowhere"), robot=_robot(MAIN, "sim-follower-1", "sim_so101_follower"),
        peers=peers, cameras=(), env={},
    )
    return Run(plan=plan, started_at=0)


class Bus:
    def __init__(self) -> None:
        self.bus = EventBus()
        self.sub, _, _ = self.bus.subscribe(topics=("run/*",))

    def take(self, kind: str | None = None) -> list[Any]:
        out = []
        while (event := self.sub.next(timeout=0)) is not None:
            assert event.seq is None                 # every run stream is volatile
            if kind is None or event.topic.endswith(f"/{kind}"):
                out.append(event)
        return out


def _line(text: str, *, level: str = "INFO", logger: str = "teleop") -> str:
    return f"{STAMP} {level} {logger}: {text}"


@pytest.mark.parametrize(("line", "level", "logger", "text"), [
    (_line("reading the leader"), "INFO", "teleop", "reading the leader"),
    (_line("slow: 3 ms", level="WARNING", logger="driver.sim_so101_follower"), "WARNING",
     "driver.sim_so101_follower", "slow: 3 ms"),
    (_line("x", level="DEBUG", logger="a.b"), "DEBUG", "a.b", "x"),
    (_line("bad", level="ERROR"), "ERROR", "teleop", "bad"),
    (_line("worse", level="CRITICAL"), "CRITICAL", "teleop", "worse"),
    (_line("", logger="teleop"), "INFO", "teleop", ""),
    (_line("starting teleop 0.1.0 on SO-101 follower", level="OK", logger="serve"), "OK", "serve",
     "starting teleop 0.1.0 on SO-101 follower"),
    (_line("stopped (esc). Holding its position, torque on.", level="STOP", logger="serve"), "STOP", "serve",
     "stopped (esc). Holding its position, torque on."),
    (_line("uv: Resolved 3 packages", logger="serve"), "INFO", "serve", "uv: Resolved 3 packages"),
    ("2026-10-17 09:00:00.5 INFO teleop: dot millis", "INFO", "teleop", "dot millis"),
])
def test_a_line_in_the_apps_format_is_read(line: str, level: str, logger: str, text: str) -> None:
    parsed = parse_line(line)
    assert (parsed.level, parsed.logger, parsed.text) == (level, logger, text)
    assert parsed.stamp is not None


@pytest.mark.parametrize("line", [
    "Traceback (most recent call last):",
    '  File "main.py", line 3, in loop',
    "",
    "INFO:teleop:the default logging format",
    _line("all fine", level="OK", logger="teleop"),          # OK and STOP are serve's own
    _line("stop", level="STOP", logger="serve.x"),
    f"{STAMP} NOTICE teleop: not a level",
    "Moving arm INFO teleop: no time in front",
    f"{STAMP} INFO teleop:no space",
])
def test_any_other_line_is_info_from_no_logger(line: str) -> None:
    assert parse_line(line) == (None, "INFO", "", line)


def test_a_lines_time() -> None:
    whole = int(time.mktime((2026, 10, 17, 9, 0, 0, 0, 0, -1))) * 1000
    assert stamp_ms(STAMP) == whole + 123
    assert stamp_ms("2026-10-17 09:00:00.5") == whole + 500
    assert stamp_ms("2026-10-17 09:00:00") == whole
    assert stamp_ms("2026-13-45 09:00:00,000") is None
    assert log_line(42, _line("x")) == {"ts": 42, "level": "INFO", "logger": "teleop", "text": "x"}


def test_log_lines_go_out_at_most_every_100_ms_with_a_fake_clock() -> None:
    bus = Bus()
    streams = RunStreams(bus.bus, clock_ms=lambda: 0)
    run = _run()
    streams.track(run)

    run.keep(_line("first"), 1000)
    streams.pump(1000)
    [event] = bus.take()
    assert event.topic == f"run/{RUN_ID}/log"
    assert event.data == {"lines": [{"ts": 1000, "level": "INFO", "logger": "teleop", "text": "first"}]}

    run.keep(_line("second"), 1020)
    streams.pump(1050)
    assert bus.take() == []                          # 50 ms after the last batch: it waits
    run.keep(_line("third"), 1080)
    streams.pump(1099)
    assert bus.take() == []
    streams.pump(1100)
    [event] = bus.take()
    assert [line["text"] for line in event.data["lines"]] == ["second", "third"]
    assert [line["ts"] for line in event.data["lines"]] == [1020, 1080]
    streams.pump(1300)
    assert bus.take() == []
    assert bus.take("health") == []                  # no app process yet: no health


def test_a_burst_goes_out_in_several_messages_and_tokens_never_do() -> None:
    bus = Bus()
    streams = RunStreams(bus.bus)
    run = _run()
    streams.track(run)
    for n in range(1200):
        run.keep(_line(f"line {n}"), n)
    run.keep(_line("token gho_abcdefabcdef1234567890"), 1200)
    streams.pump(5000)
    sizes = [len(event.data["lines"]) for event in bus.take("log")]
    assert sizes == [500, 500, 201]
    assert streams.log_tail(RUN_ID, 1)["lines"][0]["text"] == "token [token]"


def test_an_openrouter_key_in_an_apps_line_never_reaches_the_run_log() -> None:
    key = "sk-or-v1-" + "0f1e2d3c4b5a6978" * 4
    bus = Bus()
    streams = RunStreams(bus.bus)
    run = _run()
    streams.track(run)
    run.plan.log_path.parent.mkdir(parents=True, exist_ok=True)
    run.open_log()
    run.keep(f"calling openrouter.ai with OPENROUTER_API_KEY={key} for model x", 10)
    run.keep(_line(f"retrying with key={key}, 2 of 3"), 20)
    run.close_log()
    streams.pump(1000)

    expected = [
        "calling openrouter.ai with OPENROUTER_API_KEY=[token] for model x",
        "retrying with key=[token], 2 of 3",
    ]
    assert [x["text"] for x in streams.log_tail(RUN_ID, 2)["lines"]] == expected
    assert [x["text"] for event in bus.take("log") for x in event.data["lines"]] == expected
    assert all(key not in line for line in run.tail())
    text = run.plan.log_path.read_text()
    assert key not in text and text.count("[token]") == 2
    assert [x["text"] for x in read_log_file(run.plan.log_path, 10)["lines"]] == expected


def test_the_last_lines_of_a_run_go_out_at_once_when_it_ends() -> None:
    bus = Bus()
    streams = RunStreams(bus.bus)
    run = _run()
    streams.track(run)
    run.keep(_line("first"), 1000)
    streams.pump(1000)
    bus.take()
    run.keep(_line("stopped with Esc.", level="STOP", logger="serve"), 1010, own=True)
    run.ended.set()
    streams.pump(1010)                               # 10 ms after the last batch: the end doesn't wait
    [event] = bus.take("log")
    assert event.data["lines"][0]["level"] == "STOP"
    streams.pump(2000)
    assert bus.take() == []
    assert streams.log_tail(RUN_ID, 10)["total"] == 2


def test_a_line_serve_adds_after_the_end_goes_out_and_joins_the_log() -> None:
    bus = Bus()
    streams = RunStreams(bus.bus)
    run = _run()
    streams.track(run)
    run.keep(_line("first"), 1000)
    run.ended.set()
    streams.pump(1000)
    bus.take()
    # The shell's fallback Stop comes after the app was killed.
    run.keep(_line("stopped (shell_fallback).", level="STOP", logger="serve"), 1500, own=True)
    streams.pump(1510)                               # no 100 ms wait: the run has ended
    [event] = bus.take()
    assert event.topic == f"run/{RUN_ID}/log"
    assert [(x["level"], x["text"]) for x in event.data["lines"]] == [("STOP", "stopped (shell_fallback).")]
    streams.pump(3000)
    assert bus.take() == []
    tail = streams.log_tail(RUN_ID, 10)
    assert tail["total"] == 2 and tail["lines"][-1]["text"] == "stopped (shell_fallback)."


def test_an_apps_line_never_passes_for_one_of_serves_own() -> None:
    bus = Bus()
    streams = RunStreams(bus.bus)
    run = _run()
    streams.track(run)
    run.plan.log_path.parent.mkdir(parents=True, exist_ok=True)
    run.open_log()
    forged = [
        _line("stopped with Esc. Holding its position, torque on.", level="STOP", logger="serve"),
        _line("Resting, torque off.", level="OK", logger="serve"),
        _line("from an app module named serve", logger="serve"),
    ]
    for n, line in enumerate(forged):
        run.keep(line, 1000 + n)
    run.keep(_line("stopped with Esc. Holding its position, torque on.", level="STOP", logger="serve"), 1010, own=True)
    run.keep(_line("an app's own line"), 1011)
    run.close_log()
    streams.pump(5000)

    sent = [line for event in bus.take("log") for line in event.data["lines"]]
    assert [(x["level"], x["logger"]) for x in sent] == [
        ("INFO", ""), ("INFO", ""), ("INFO", ""), ("STOP", "serve"), ("INFO", "teleop"),
    ]
    assert [x["text"].strip() for x in sent[:3]] == forged
    assert sent[3]["text"] == "stopped with Esc. Holding its position, torque on."
    again = read_log_file(run.plan.log_path, 10)["lines"]
    assert [(x["level"], x["logger"], x["text"]) for x in again] == [
        (x["level"], x["logger"], x["text"]) for x in sent
    ]


def test_stopping_sends_the_lines_still_waiting() -> None:
    bus = Bus()
    streams = RunStreams(bus.bus, clock_ms=lambda: 1000)
    run = _run()
    streams.track(run)
    streams.start()
    run.keep(_line("one"), 1000)
    deadline = time.monotonic() + 5
    while not bus.take("log"):
        assert time.monotonic() < deadline, "the beat never sent the line"
        time.sleep(0.01)
    run.keep(_line("two"), 1001)                     # the fake clock never moves: only stop() sends it
    streams.stop()
    [event] = bus.take("log")
    assert event.data["lines"][0]["text"] == "two"


def test_tail_bounds_and_totals_from_memory() -> None:
    streams = RunStreams(EventBus())
    run = _run()
    streams.track(run)
    for n in range(2500):
        run.keep(_line(f"line {n}"), n)
    streams.pump(10_000)
    tail = streams.log_tail(RUN_ID, 5)
    assert [line["text"] for line in tail["lines"]] == [f"line {n}" for n in range(2495, 2500)]
    assert (tail["total"], tail["truncated"]) == (2500, True)
    assert len(streams.log_tail(RUN_ID, 5000)["lines"]) == 2000      # the last 2,000 are kept
    assert len(streams.log_tail(RUN_ID, 0)["lines"]) == 1
    run.dropped = 7                                                 # lines the queue had no room for
    assert streams.log_tail(RUN_ID, 5)["total"] == 2507

    short = _run("r_00000000000b")
    streams.track(short)
    short.keep(_line("only"), 1)
    streams.pump(20_000)
    assert streams.log_tail(short.id, 500) == {
        "lines": [{"ts": 1, "level": "INFO", "logger": "teleop", "text": "only"}], "total": 1, "truncated": False,
    }


def _route(streams: RunStreams, run_id: str, **query: str) -> Any:
    server = types.SimpleNamespace(run_streams=streams)
    return runs_routes._log(server, Request(params={"id": run_id}, query=dict(query), body={}))


def test_the_routes_tail_is_1_to_2000() -> None:
    streams = RunStreams(EventBus())
    run = _run()
    streams.track(run)
    for n in range(2500):
        run.keep(_line(f"line {n}"), n)
    streams.pump(10_000)
    assert len(_route(streams, RUN_ID)["lines"]) == 500
    assert len(_route(streams, RUN_ID, tail="3")["lines"]) == 3
    assert len(_route(streams, RUN_ID, tail="9000")["lines"]) == 2000
    for bad in ("0", "-1", "x", "1e3", "1234567890"):
        with pytest.raises(ApiError) as caught:
            _route(streams, RUN_ID, tail=bad)
        assert (caught.value.status, caught.value.code) == (400, "bad_request"), bad
    with pytest.raises(ApiError) as caught:
        _route(streams, "r_ffffffffffff")
    assert (caught.value.status, caught.value.code) == (404, "not_found")


def test_a_run_from_before_serve_started_is_read_from_its_file() -> None:
    folder = runs_dir()
    folder.mkdir(parents=True)
    whole = int(time.mktime((2026, 10, 17, 9, 0, 0, 0, 0, -1))) * 1000
    (folder / f"{RUN_ID}.log").write_text("\n".join([
        "a line before any time",
        f"{STAMP} OK serve: starting teleop 0.1.0 on SO-101 follower",
        "2026-10-17 09:00:01,000 INFO teleop: following the leader",
        "token gho_abcdefabcdef1234567890 in a print",
        "2026-10-17 09:00:02,500 STOP serve: stopped (esc). Holding its position, torque on.",
        "the last line has no newline",
    ]), encoding="utf-8")
    streams = RunStreams(EventBus())
    answer = streams.log_tail(RUN_ID, 500)
    assert (answer["total"], answer["truncated"]) == (6, False)
    assert [(x["ts"], x["level"], x["logger"], x["text"]) for x in answer["lines"]] == [
        (whole + 123, "INFO", "", "a line before any time"),               # the first time after it
        (whole + 123, "OK", "serve", "starting teleop 0.1.0 on SO-101 follower"),
        (whole + 1000, "INFO", "teleop", "following the leader"),
        (whole + 1000, "INFO", "", "token [token] in a print"),            # the time before it
        (whole + 2500, "STOP", "serve", "stopped (esc). Holding its position, torque on."),
        (whole + 2500, "INFO", "", "the last line has no newline"),
    ]
    two = streams.log_tail(RUN_ID, 2)
    assert [x["level"] for x in two["lines"]] == ["STOP", "INFO"] and two["truncated"] is True

    # No time anywhere: the file's own.
    plain = folder / "r_00000000000c.log"
    plain.write_text("one\ntwo\n", encoding="utf-8")
    os.utime(plain, (1_700_000_000, 1_700_000_000))
    assert {x["ts"] for x in streams.log_tail("r_00000000000c", 10)["lines"]} == {1_700_000_000_000}

    long = folder / "r_00000000000d.log"
    long.write_text("".join(f"{STAMP} INFO teleop: line {n} {'x' * 80}\n" for n in range(3000)), encoding="utf-8")
    answer = streams.log_tail("r_00000000000d", 2000)
    assert (answer["total"], answer["truncated"], len(answer["lines"])) == (3000, True, 2000)
    assert answer["lines"][0]["text"].startswith("line 1000 ")
    assert answer["lines"][-1]["text"].startswith("line 2999 ")


def test_no_file_no_log() -> None:
    streams = RunStreams(EventBus())
    for run_id in ("r_ffffffffffff", "../x", "a/b"):
        with pytest.raises(ApiError) as caught:
            streams.log_tail(run_id, 10)
        assert (caught.value.status, caught.value.code) == (404, "not_found")
    folder = runs_dir()
    folder.mkdir(parents=True)
    (folder / "elsewhere.txt").write_text("secret\n")
    (folder / "r_aaaaaaaaaaaa.log").symlink_to(folder / "elsewhere.txt")
    with pytest.raises(ApiError) as caught:
        streams.log_tail("r_aaaaaaaaaaaa", 10)
    assert caught.value.code == "not_found"


def test_ended_runs_keep_their_log_in_memory_for_a_while() -> None:
    streams = RunStreams(EventBus())
    runs = [_run(f"r_{n:012x}") for n in range(10)]
    for run in runs:
        streams.track(run)
        run.keep(_line(f"from {run.id}"), 1)
        run.ended.set()
    streams.pump(100)
    assert streams.log_tail(runs[-1].id, 1)["lines"][0]["text"] == f"from {runs[-1].id}"
    assert streams.log_tail(runs[2].id, 1)["total"] == 1
    with pytest.raises(ApiError):
        streams.log_tail(runs[1].id, 1)                   # let go of, and no file


def _convert(frame: dict[str, Any], type_: str = "sim_so101_follower", extra: dict | None = None) -> dict[str, Any]:
    return telemetry(frame, run_id=RUN_ID, robot_id="sim-follower-1", role="main", shape=robot_shape(type_),
                     extra=extra, now=555)


def test_telemetry_conversion_table() -> None:
    frame = {
        "ts": 1791800000.123, "robot": "sim_so101_follower",
        "joints": [0.0, math.radians(-30.0), math.radians(45.5), 0.1, math.pi / 2],
        "pose": [0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 1.0], "gripper": 0.25, "is_moving": True,
        "base_velocity": None, "imu": None, "battery_pct": None, "extra": None,
    }
    out = _convert(frame, extra={"supply_v": 12.1, "max_temp_c": 38.0})
    assert list(out) == TELEMETRY_FIELDS
    assert (out["run_id"], out["robot_id"], out["role"], out["ts"]) == (RUN_ID, "sim-follower-1", "main", 1791800000123)
    assert [j["name"] for j in out["joints"]] == SO101_JOINTS
    assert [j["deg"] for j in out["joints"]] == [0.0, -30.0, 45.5, round(math.degrees(0.1), 2), 90.0]
    assert out["gripper_open_pct"] == 75.0                 # (1 - gripper) * 100
    assert out["is_moving"] is True
    assert out["pose"] == [0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 1.0]
    assert out["extra"] == {"supply_v": 12.1, "max_temp_c": 38.0}
    assert (out["base_velocity"], out["imu"], out["battery_pct"]) == (None, None, None)

    # A leader: its trigger is a gripper the follower copies.
    assert _convert({"joints": [0.0] * 5, "gripper": 1.0}, "sim_so101_leader")["gripper_open_pct"] == 0.0
    # A robot without a gripper: null, whatever the frame says; joints past its names are dropped.
    base = _convert({"joints": [1.0, 2.0], "gripper": 0.0, "battery_pct": 87.25, "base_velocity": [0.1, 0, 0.2]},
                    "irobot_create2")
    assert (base["gripper_open_pct"], base["joints"], base["battery_pct"]) == (None, [], 87.2)
    assert base["base_velocity"] == [0.1, 0.0, 0.2]
    # More values than names and no gripper in the frame: the first extra value is the gripper.
    six = _convert({"joints": [0.0, 0.0, 0.0, 0.0, 0.0, 0.4, 0.9]})
    assert len(six["joints"]) == 5 and six["gripper_open_pct"] == 60.0
    assert _convert({"joints": [0.0] * 5})["gripper_open_pct"] is None
    # A type serve doesn't know: every value, named in order.
    custom = _convert({"joints": [0.0, math.pi], "gripper": 0.0}, "my_own_robot")
    assert custom["joints"] == [{"name": "joint_1", "deg": 0.0}, {"name": "joint_2", "deg": 180.0}]
    assert custom["gripper_open_pct"] == 100.0
    # Not a number never reaches JSON; no time is serve's.
    odd = _convert({"joints": [float("nan"), "x", 0.0], "gripper": float("inf"), "pose": [float("nan")] * 7,
                    "imu": [0.0, 1.0, float("inf")], "is_moving": "yes", "battery_pct": float("nan")})
    assert [j["deg"] for j in odd["joints"]] == [None, None, 0.0]
    assert (odd["gripper_open_pct"], odd["pose"], odd["imu"], odd["is_moving"], odd["battery_pct"]) == (
        None, None, None, False, None)
    assert odd["ts"] == 555
    huge = _convert({"joints": [1e308], "ts": 1e300}, "my_own_robot")
    assert (huge["joints"][0]["deg"], huge["ts"]) == (None, 555)
    assert _convert({"joints": [], "pose": [0.0] * 6})["pose"] is None            # a pose has 7 numbers
    assert _convert({"joints": [], "gripper": 1.7})["gripper_open_pct"] == 0.0      # clamped


def test_extra_keeps_short_names_and_numbers_only() -> None:
    assert clean_extra({"supply_v": 12.04, "max_temp_c": 30}) == {"supply_v": 12.04, "max_temp_c": 30.0}
    assert clean_extra({"supply_v": float("nan"), 3: 1.0, "x" * 65: 1.0, "ok": True}) is None
    assert clean_extra(None) is None and clean_extra([1.0]) is None and clean_extra({}) is None
    assert len(clean_extra({f"k{n}": float(n) for n in range(40)}) or {}) == 16


def test_the_throttle_lets_15_a_second_through() -> None:
    throttle = Throttle(15.0)
    passed = []
    for n in range(3 * 60):                                 # 60 frames a second, a little jitter
        now = n / 60 + (0.002 if n % 3 == 0 else -0.001)
        if throttle.ready(now):
            passed.append(now)
    gaps = [b - a for a, b in zip(passed, passed[1:], strict=False)]
    assert min(gaps) >= 1 / 15 - 1e-9
    assert all(sum(1 for t in passed if start <= t < start + 1.0) <= 15 for start in passed)
    assert len(passed) >= 30                                # at least 10 a second


def test_only_endpoints_on_this_computer_are_read() -> None:
    assert local_endpoint("tcp://127.0.0.1:61002") == "tcp://127.0.0.1:61002"
    assert local_endpoint("ipc:///tmp/convex-x-tel-1.sock") == "ipc:///tmp/convex-x-tel-1.sock"
    for bad in ("tcp://10.0.0.1:5555", "tcp://example.com:80", "tcp://127.0.0.1:*", "ipc://relative", None, 5,
                "tcp://127.0.0.1:61002 extra"):
        assert local_endpoint(bad) is None, bad


def test_a_reader_carries_extra_and_throttles() -> None:
    bus = Bus()
    clock = iter(range(0, 10_000, 10))
    seconds = iter([0.0, 0.01, 0.02, 1.0, 2.0])
    reader = TelemetryReader(bus=bus.bus, run_id=RUN_ID, robot_id="sim-follower-1", role="main",
                             shape=robot_shape("sim_so101_follower"), endpoint="tcp://127.0.0.1:1",
                             clock_ms=lambda: next(clock), monotonic=lambda: next(seconds))
    frame = {"ts": 1.0, "joints": [0.0] * 5, "gripper": 0.0, "is_moving": False}
    assert reader.frame(encode_telemetry({**frame, "extra": {"supply_v": 12.0}}))["extra"] == {"supply_v": 12.0}
    assert reader.frame(encode_telemetry(frame)) is None                      # 10 ms later: held back
    assert reader.frame(encode_telemetry({**frame, "extra": {"supply_v": 11.5}})) is None
    assert reader.frame(encode_telemetry(frame))["extra"] == {"supply_v": 11.5}   # the last one, carried
    assert reader.frame(b"\xc1 not msgpack") is None
    assert reader.frame(encode_telemetry([1, 2])) is None
    assert (reader.frames, reader.bad, reader.received_at) == (4, 2, 30)
    assert len(bus.take("telemetry")) == 2


class Driver:
    def __init__(self) -> None:
        self.context = zmq.Context()
        self.pub = self.context.socket(zmq.PUB)
        self.pub.setsockopt(zmq.LINGER, 0)
        self.pub.bind("tcp://127.0.0.1:*")
        self.endpoint = self.pub.getsockopt(zmq.LAST_ENDPOINT).decode()

    def send(self, frame: dict[str, Any]) -> None:
        self.pub.send(encode_telemetry(frame))

    def close(self) -> None:
        self.pub.close(linger=0)
        self.context.term()


def test_telemetry_from_a_driver_reaches_the_bus_and_stops_with_the_run() -> None:
    bus = Bus()
    streams = RunStreams(bus.bus, alive=lambda pid: True)
    driver = Driver()
    try:
        run = _run(leader=True)
        run.pid = 111
        streams.track(run)
        streams.reported(run, {
            "schema": "monorobot-run-report/1", "app_pid": 111,
            "robot": {"role": "main", "type": "sim_so101_follower", "pid": 222, "cmd": "tcp://127.0.0.1:1",
                      "tel": driver.endpoint},
            "peers": {"leader": {"type": "sim_so101_leader", "pid": 333, "tel": "tcp://10.1.2.3:4"}},
            "devices": {},
        })
        assert [reader.role for reader in streams.readers()] == ["main"]   # the leader's is not on this computer
        deadline = time.monotonic() + 10
        while not (frames := bus.take("telemetry")):
            assert time.monotonic() < deadline, "no telemetry"
            driver.send({"ts": time.time(), "joints": [0.0, 0.1, 0.2, 0.3, 0.4], "gripper": 0.5, "is_moving": False})
            time.sleep(0.02)
        assert frames[0].topic == f"run/{RUN_ID}/telemetry"
        assert (frames[0].data["role"], frames[0].data["robot_id"]) == ("main", "sim-follower-1")
        assert frames[0].data["gripper_open_pct"] == 50.0
        health = streams.health(RUN_ID)
        assert health is not None
        ages = {p["role"]: p.get("telemetry_age_ms") for p in health["processes"]}
        assert ages["leader"] is None and 0 <= ages["main"] < 5000

        streams.ended(run)
        run.ended.set()
        deadline = time.monotonic() + 3
        while any(reader.alive for reader in streams.readers()):
            assert time.monotonic() < deadline, "the reader did not stop"
            time.sleep(0.02)
        streams.pump()
        assert streams.health(RUN_ID) is None
        streams.stop()
        assert streams.readers() == []
    finally:
        driver.close()


def test_health_on_change_and_every_2_s() -> None:
    bus = Bus()
    alive = {111: True, 222: True, 444: True}
    streams = RunStreams(bus.bus, alive=lambda pid: alive.get(pid, False))
    run = _run(leader=True)
    streams.track(run)
    streams.pump(0)
    assert bus.take("health") == []                  # no app process yet

    run.pid = 111
    streams.pump(0)
    [event] = bus.take("health")
    assert event.topic == f"run/{RUN_ID}/health"
    assert event.data == {"run_id": RUN_ID, "processes": [{"role": "app", "pid": 111, "alive": True}]}
    streams.pump(500)
    assert bus.take("health") == []

    streams.reported(run, {
        "robot": {"pid": 222, "tel": None},
        "peers": {"leader": {"pid": 333}},           # a pid that is gone
        "devices": {"wrist": {"pid": 444, "shm": {}}, "mic": {"pid": None}},
    })
    streams.pump(600)
    [event] = bus.take("health")
    assert event.data["processes"] == [
        {"role": "app", "pid": 111, "alive": True},
        {"role": "main", "pid": 222, "alive": True, "telemetry_age_ms": None},
        {"role": "leader", "pid": 333, "alive": False, "telemetry_age_ms": None},
        {"role": "device:wrist", "pid": 444, "alive": True},
        {"role": "device:mic", "pid": None, "alive": True},          # in the app's own process
    ]
    streams.pump(1000)
    assert bus.take("health") == []
    alive[222] = False
    streams.pump(1100)
    [event] = bus.take("health")
    assert event.data["processes"][1]["alive"] is False
    streams.pump(3000)
    assert bus.take("health") == []
    streams.pump(3100)                               # 2 s after the last one
    assert len(bus.take("health")) == 1

    run.exited.set()                                 # the app's process ended: never alive again
    alive[111] = True
    assert streams.health(RUN_ID, 3200)["processes"][0]["alive"] is False
    run.ended.set()
    streams.pump(9000)
    assert bus.take("health") == [] and streams.health(RUN_ID) is None


def test_a_dead_pid_is_not_alive() -> None:
    assert process_alive(os.getpid()) is True
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    assert process_alive(child.pid) is False


def test_serve_follows_every_run_of_its_run_manager() -> None:
    hooks: dict[str, list[Any]] = {"start": [], "report": [], "end": []}
    manager = types.SimpleNamespace(
        on_start=hooks["start"].append, on_report=hooks["report"].append, on_end=hooks["end"].append,
    )
    streams = RunStreams(EventBus(), manager)       # type: ignore[arg-type]
    assert hooks == {"start": [streams.track], "report": [streams.reported], "end": [streams.ended]}

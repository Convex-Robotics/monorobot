"""``StopController`` against fake drivers (ROUTER sockets in the test).

Serve's socket to a driver sends ``stop_and_latch`` and nothing else: a ping would keep a frozen app's driver from
stopping its robot.
"""

from __future__ import annotations

import logging
import time
import types
from typing import Any

import msgspec
import pytest
import zmq

from monorobot.hal.rpc_protocol import STOP_AND_LATCH_METHOD, Response, decode_request, encode_response
from monorobot.serve.stop import StopController, Stopped, driver_links, is_driver_endpoint
from tests.waiting import until

pytestmark = pytest.mark.unit

RUN_ID = "r_00000000000a"


class FakeDriver:
    def __init__(self, ctx: zmq.Context) -> None:
        self.socket = ctx.socket(zmq.ROUTER)
        self.socket.setsockopt(zmq.LINGER, 0)
        port = self.socket.bind_to_random_port("tcp://127.0.0.1")
        self.endpoint = f"tcp://127.0.0.1:{port}"

    def recv(self, timeout: float) -> tuple[bytes, Any] | None:
        if not self.socket.poll(int(timeout * 1000)):
            return None
        identity, payload = self.socket.recv_multipart()
        return identity, decode_request(payload)

    def answer(self, identity: bytes, req_id: int, *, ok: bool = True) -> None:
        reply = Response(id=req_id, ok=ok, result=None, error=None if ok else "boom", error_type=None)
        self.socket.send_multipart([identity, encode_response(reply)])


class FakeRuns:
    def __init__(self) -> None:
        self.report_listeners: list[Any] = []
        self.end_listeners: list[Any] = []
        self.latch: Any = None
        self.notes: list[tuple[str, str, str]] = []
        self.active: dict[str, dict[str, Any]] = {}
        self.stops: list[tuple[list[str], str]] = []
        self.runs: dict[str, Any] = {}

    def on_report(self, fn: Any) -> None:
        self.report_listeners.append(fn)

    def on_end(self, fn: Any) -> None:
        self.end_listeners.append(fn)

    def latch_with(self, fn: Any) -> None:
        self.latch = fn

    def robot_lost(self, robot_id: str) -> list[str]:
        return []

    def run(self, run_id: str) -> Any:
        return self.runs[run_id]

    def note(self, run: Any, level: str, text: str) -> None:
        self.notes.append((run.id, level, text))

    def runs_on(self, robot_id: str | None = None) -> list[str]:
        return [run_id for run_id, run in self.active.items()
                if robot_id is None or robot_id in (run["robot_id"], *(p["robot_id"] for p in run["peers"].values()))]

    def stop_runs(self, run_ids: list[str], source: str) -> list[dict[str, Any]]:
        self.stops.append((list(run_ids), source))
        return [dict(self.active[run_id], state="stopping") for run_id in run_ids]

    def stop_robots(self, robot_id: str | None, source: str) -> list[dict[str, Any]]:
        return self.stop_runs(self.runs_on(robot_id), source)

    def request_stop(self, run_id: str, source: str) -> dict[str, Any]:
        return self.stop_runs([run_id], source)[0]


def _run(run_id: str = RUN_ID, *, leader: bool = False) -> Any:
    robot = types.SimpleNamespace(robot_id="sim-follower-1", name="SO-101 follower")
    peers = {"leader": types.SimpleNamespace(robot_id="sim-leader-1", name="SO-101 leader")} if leader else {}
    return types.SimpleNamespace(id=run_id, plan=types.SimpleNamespace(robot=robot, peers=peers))


def _report(main: str | None, leader: str | None = None) -> dict[str, Any]:
    main_robot = {"role": "main", "type": "sim_so101_follower", "pid": 2, "cmd": main, "tel": None}
    report: dict[str, Any] = {"schema": "monorobot-run-report/1", "app_pid": 1, "robot": main_robot,
                              "peers": {}, "devices": {}}
    if leader is not None:
        report["peers"]["leader"] = {"type": "sim_so101_leader", "pid": 3, "cmd": leader, "tel": None}
    return report


@pytest.fixture
def ctx() -> Any:
    context = zmq.Context()
    yield context
    context.destroy(linger=0)


@pytest.fixture
def runs() -> FakeRuns:
    return FakeRuns()


@pytest.fixture
def controller(runs: FakeRuns) -> Any:
    stops = StopController(runs, reply_wait_s=0.15)   # type: ignore[arg-type]
    stops.start()
    yield stops
    stops.close()


def _connected(controller: StopController, runs: FakeRuns, run: Any, report: dict[str, Any]) -> None:
    runs.runs[run.id] = run
    for fn in runs.report_listeners:
        fn(run, report)
    time.sleep(0.1)                     # the socket thread connects


def test_driver_endpoints_are_on_this_computer_only() -> None:
    assert is_driver_endpoint("tcp://127.0.0.1:61001")
    assert is_driver_endpoint("tcp://localhost:5571")
    assert is_driver_endpoint("ipc:///tmp/monorobot/driver.sock")
    for bad in ("tcp://10.0.0.2:61001", "tcp://example.com:80", "tcp://127.0.0.1:*", "udp://127.0.0.1:1",
                "tcp://127.0.0.1:61001\n", "", None, 61001):
        assert not is_driver_endpoint(bad), bad


def test_the_links_come_from_the_run_report(caplog: pytest.LogCaptureFixture) -> None:
    run = _run(leader=True)
    assert driver_links(run, _report("tcp://127.0.0.1:1", "tcp://127.0.0.1:2")) == [
        ("sim-follower-1", "SO-101 follower", "tcp://127.0.0.1:1"),
        ("sim-leader-1", "SO-101 leader", "tcp://127.0.0.1:2"),
    ]
    assert driver_links(run, _report(None, "tcp://127.0.0.1:2")) == [   # a robot in the app's own process
        ("sim-leader-1", "SO-101 leader", "tcp://127.0.0.1:2"),
    ]
    with caplog.at_level(logging.WARNING, logger="monorobot.serve"):
        assert driver_links(run, _report("tcp://192.168.1.4:1")) == []
    assert "not on this computer" in caplog.text
    assert driver_links(_run(leader=True), {"robot": {"cmd": "tcp://127.0.0.1:1"}, "peers": None}) == [
        ("sim-follower-1", "SO-101 follower", "tcp://127.0.0.1:1"),
    ]


def test_serves_socket_sends_nothing_but_the_latch(ctx: Any, runs: FakeRuns, controller: StopController) -> None:
    driver = FakeDriver(ctx)
    run = _run()
    _connected(controller, runs, run, _report(driver.endpoint))
    assert driver.recv(0.8) is None                      # connected, and silent: no ping, no keepalive

    began = time.perf_counter()
    assert runs.latch([run]) == ["sim-follower-1"]
    assert time.perf_counter() - began < 0.1
    got = driver.recv(1.0)
    assert got is not None
    identity, request = got
    assert (request.method, request.args, request.kwargs) == (STOP_AND_LATCH_METHOD, [], {})
    driver.answer(identity, request.id)
    deadline = time.monotonic() + 2
    while "sim-follower-1" not in controller.confirmations(RUN_ID):
        assert time.monotonic() < deadline, "the reply was never read"
        time.sleep(0.01)
    assert driver.recv(0.5) is None
    assert runs.notes == []

    assert runs.latch([run]) == ["sim-follower-1"]
    again = driver.recv(1.0)
    assert again is not None and again[1].method == STOP_AND_LATCH_METHOD and again[1].id != request.id


def test_every_robot_of_every_run_gets_the_latch_in_one_go(ctx: Any, runs: FakeRuns,
                                                           controller: StopController) -> None:
    follower, leader, other = FakeDriver(ctx), FakeDriver(ctx), FakeDriver(ctx)
    teleop = _run(leader=True)
    lone = _run("r_00000000000b")
    _connected(controller, runs, teleop, _report(follower.endpoint, leader.endpoint))
    _connected(controller, runs, lone, _report(other.endpoint))
    assert sorted(runs.latch([teleop, lone])) == ["sim-follower-1", "sim-follower-1", "sim-leader-1"]
    for driver in (follower, leader, other):
        got = driver.recv(1.0)
        assert got is not None and got[1].method == STOP_AND_LATCH_METHOD


def test_a_driver_that_does_not_confirm_is_a_warning_in_the_runs_log(
    ctx: Any, runs: FakeRuns, controller: StopController, caplog: pytest.LogCaptureFixture,
) -> None:
    driver = FakeDriver(ctx)
    run = _run()
    _connected(controller, runs, run, _report(driver.endpoint))
    with caplog.at_level(logging.WARNING, logger="monorobot.serve"):
        assert runs.latch([run]) == ["sim-follower-1"]
        assert driver.recv(1.0) is not None              # read, never answered
        until(lambda: runs.notes, "the run's log note")
        time.sleep(0.2)                                  # and nothing more after it
    assert runs.notes == [(RUN_ID, "WARNING", "SO-101 follower did not confirm the stop within 150 ms")]
    assert "did not confirm the stop within 150 ms" in caplog.text
    assert controller.confirmations(RUN_ID) == {}


def test_an_error_reply_is_logged(ctx: Any, runs: FakeRuns, controller: StopController,
                                  caplog: pytest.LogCaptureFixture) -> None:
    driver = FakeDriver(ctx)
    run = _run()
    _connected(controller, runs, run, _report(driver.endpoint))
    with caplog.at_level(logging.WARNING, logger="monorobot.serve"):
        runs.latch([run])
        got = driver.recv(1.0)
        assert got is not None
        driver.answer(got[0], got[1].id, ok=False)
        driver.socket.send_multipart([got[0], msgspec.msgpack.encode("not a reply")])
        time.sleep(0.4)                                  # past the 150 ms a missing reply is noted after
        until(lambda: "answered the stop with an error: boom" in caplog.text and "unreadable reply" in caplog.text,
              "both warnings")
    assert runs.notes == []                              # it answered, so it is no missing reply


def test_a_run_that_ended_has_no_socket_any_more(ctx: Any, runs: FakeRuns, controller: StopController) -> None:
    driver = FakeDriver(ctx)
    run = _run()
    _connected(controller, runs, run, _report(driver.endpoint))
    for fn in runs.end_listeners:
        fn(run)
    time.sleep(0.1)
    assert runs.latch([run]) == []
    assert driver.recv(0.3) is None


def test_before_start_and_after_close_a_latch_sends_nothing_and_waits_for_nothing(ctx: Any) -> None:
    runs = FakeRuns()
    stops = StopController(runs)   # type: ignore[arg-type]
    driver = FakeDriver(ctx)
    run = _run()
    for fn in runs.report_listeners:
        fn(run, _report(driver.endpoint))
    began = time.perf_counter()
    assert runs.latch([run]) == []
    stops.start()
    stops.close()
    assert runs.latch([run]) == []
    assert time.perf_counter() - began < 0.5
    assert stops.running is False
    stops.close()                                        # twice is fine


def test_stop_all_gathers_the_runs_and_what_the_hooks_stopped(runs: FakeRuns, controller: StopController) -> None:
    runs.active = {
        "r_1": {"id": "r_1", "robot_id": "sim-follower-1", "peers": {"leader": {"robot_id": "sim-leader-1"}}},
        "r_2": {"id": "r_2", "robot_id": "sim-follower-2", "peers": {}},
    }
    seen: list[tuple[frozenset[str] | None, str]] = []

    def park(robot_ids: frozenset[str] | None, source: str) -> list[Stopped]:
        seen.append((robot_ids, source))
        return [Stopped("sim-follower-3", "j_park"), Stopped("sim-follower-1")]

    def broken(robot_ids: frozenset[str] | None, source: str) -> list[Stopped]:
        raise RuntimeError("a broken hook")

    controller.add_robot_hook(broken)
    controller.add_robot_hook(park)
    answer = controller.stop(None, "menu")
    assert answer["runs"] == ["r_1", "r_2"]
    assert answer["robots"] == ["sim-follower-1", "sim-leader-1", "sim-follower-2", "sim-follower-3"]
    assert answer["parks_cancelled"] == ["j_park"]
    assert isinstance(answer["sent_at"], int)
    assert seen == [(None, "menu")]

    answer = controller.stop("sim-leader-1", "esc")
    assert answer["runs"] == ["r_1"]
    assert seen[-1] == (frozenset({"sim-leader-1"}), "esc")

    one = controller.stop_run("r_2", "space")
    assert (one["id"], one["state"]) == ("r_2", "stopping")
    assert seen[-1] == (frozenset({"sim-follower-2"}), "space")
    assert runs.stops[-1] == (["r_2"], "space")


def test_an_unplug_reaches_the_run_manager() -> None:
    runs = FakeRuns()
    heard: list[Any] = []
    robots = types.SimpleNamespace(on_lost=heard.append)
    StopController(runs, robots)   # type: ignore[arg-type]
    assert heard == [runs.robot_lost]

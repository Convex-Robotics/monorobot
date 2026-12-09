"""A driver whose hold needs its process (``HOLD_NEEDS_THE_PROCESS``) stays, holding, when its app ends after a Stop."""

from __future__ import annotations

import itertools
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import pytest
import zmq

from monorobot.hal import subprocess_entry
from monorobot.hal.adapters.sim_so101.follower import SimSO101FollowerAdapter
from monorobot.hal.hold import (
    HOLD_SCHEMA,
    PING_TIMEOUT_S,
    hold_dir,
    hold_log_path,
    hold_record_path,
    read_hold_records,
)
from monorobot.hal.rpc_protocol import (
    HOLD_LOWER_METHOD,
    HOLD_RELEASE_METHOD,
    STOP_AND_LATCH_METHOD,
    Request,
    Response,
    decode_response,
    encode_request,
)
from tests.robots.fake_process_hold import ProcessHoldArm
from tests.waiting import until

pytestmark = pytest.mark.timeout(30)


class FakeTimer:
    def __init__(self) -> None:
        self.cancelled = False

    def cancel(self) -> None:
        self.cancelled = True


class Driver:
    def __init__(self, ctx: zmq.Context, adapter: Any, *, robot_name: str = "fake_process_hold",
                 exit_deadline_s: float | None = None) -> None:
        self.arm = adapter
        self.server = subprocess_entry.RpcServer(
            adapter=adapter, robot_name=robot_name, cmd_port=None, tel_port=None, tel_hz=20.0,
            heartbeat_timeout_s=0.0, exit_deadline_s=exit_deadline_s,
        )
        self.thread = threading.Thread(target=self.server.run, daemon=True, name="hold-test-server")
        self.thread.start()
        self.ctx = ctx
        self.client = self.socket()
        self._ids = itertools.count(1)
        self._replies: dict[int, Response] = {}

    def socket(self) -> zmq.Socket:
        sock = self.ctx.socket(zmq.DEALER)
        sock.setsockopt(zmq.LINGER, 0)
        sock.connect(self.server.cmd_endpoint)
        return sock

    def send(self, method: str, *args: Any, sock: zmq.Socket | None = None) -> int:
        req_id = next(self._ids)
        (sock or self.client).send(encode_request(Request(id=req_id, method=method, args=list(args), kwargs={})))
        return req_id

    def reply(self, req_id: int, timeout_s: float = 5.0, sock: zmq.Socket | None = None) -> Response:
        sock = sock or self.client
        deadline = time.monotonic() + timeout_s
        while req_id not in self._replies:
            remaining = deadline - time.monotonic()
            assert remaining > 0, f"no reply to request {req_id}"
            if sock.poll(int(remaining * 1000)):
                response = decode_response(sock.recv())
                self._replies[response.id] = response
        return self._replies.pop(req_id)

    def call(self, method: str, *args: Any) -> Response:
        return self.reply(self.send(method, *args))

    def ended(self, timeout_s: float = 5.0) -> bool:
        self.thread.join(timeout=timeout_s)
        return not self.thread.is_alive()

    def close(self) -> None:
        self.client.close(linger=0)
        self.server.shutdown()
        self.thread.join(timeout=5)


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("MONOROBOT_HOME", str(tmp_path / ".monorobot"))
    monkeypatch.setenv("MONOROBOT_SERVE_REPORT", "runs/r_0123456789ab.report.json")
    return tmp_path


@pytest.fixture
def moved(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    paths: list[Path] = []
    monkeypatch.setattr(subprocess_entry, "_move_output", paths.append)
    return paths


@pytest.fixture
def timers(monkeypatch: pytest.MonkeyPatch) -> list[FakeTimer]:
    made: list[FakeTimer] = []

    def exit_after(_seconds: float, _label: str) -> FakeTimer:
        made.append(FakeTimer())
        return made[-1]

    monkeypatch.setattr(subprocess_entry, "_exit_after", exit_after)
    return made


@pytest.fixture
def ctx(monkeypatch: pytest.MonkeyPatch):
    # Each server terminates its context when it ends: one of its own each, and another for the test's sockets.
    monkeypatch.setattr(subprocess_entry.zmq.Context, "instance", lambda *args, **kwargs: zmq.Context())
    context = zmq.Context()
    yield context
    context.term()


@pytest.fixture
def make(ctx, home, moved, timers):
    made: list[Driver] = []

    def build(adapter: Any = None, **kwargs: Any) -> Driver:
        driver = Driver(ctx, adapter if adapter is not None else ProcessHoldArm(lower_s=0.6), **kwargs)
        made.append(driver)
        return driver

    yield build
    for driver in made:
        driver.close()


def _record(pid: int | None = None) -> dict[str, Any] | None:
    path = hold_record_path(os.getpid() if pid is None else pid)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def _holding_after_a_stop(driver: Driver) -> None:
    assert driver.call("move_joints", [0.2] * 5).result is True
    assert driver.call(STOP_AND_LATCH_METHOD).ok
    answer = driver.call("disconnect")
    assert answer.ok and answer.result == "hold"
    assert driver.server.holding


def _wait(check: Any, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not check():
        assert time.monotonic() < deadline, "never happened"
        time.sleep(0.01)


def test_disconnect_after_a_stop_hands_over_and_writes_the_record(make, moved: list[Path]) -> None:
    driver = make()
    _holding_after_a_stop(driver)
    assert driver.arm.motors_on and not driver.arm.closed
    record = _record()
    assert record is not None
    assert record["schema"] == HOLD_SCHEMA
    assert record["pid"] == os.getpid() and record["robot"] == "fake_process_hold"
    assert record["cmd"] == driver.server.cmd_endpoint and record["tel"] == driver.server.tel_endpoint
    assert record["run_id"] == "r_0123456789ab"
    assert moved == [hold_log_path(os.getpid())]
    assert oct(hold_dir().stat().st_mode & 0o777) == "0o700"
    assert oct(hold_record_path(os.getpid()).stat().st_mode & 0o777) == "0o600"


def test_once_holding_the_app_going_away_changes_nothing(make) -> None:
    driver = make()
    _holding_after_a_stop(driver)
    assert driver.server.heartbeat_timeout_s == 0
    driver.server.stop_because_app_is_gone("the app that started this process has ended")
    assert driver.server.app_gone is None
    time.sleep(0.3)
    assert driver.thread.is_alive()
    ping = driver.call("_ping").result
    assert ping["holding"] is True and ping["pid"] == os.getpid() and ping["robot"] == "fake_process_hold"
    keepalives = driver.call("get_keepalives").result
    until(lambda: driver.call("get_keepalives").result > keepalives, "the keep-alive to go on")


def test_a_killed_app_leaves_the_driver_holding_and_its_exit_timer_cancelled(make, timers) -> None:
    driver = make(exit_deadline_s=7.0)
    assert driver.call("move_joints", [0.2] * 5).result is True
    gone = threading.Thread(target=driver.server.stop_because_app_is_gone, args=("the app ended",))
    gone.start()
    gone.join(timeout=10)
    assert driver.server.holding
    assert len(timers) == 1 and timers[0].cancelled
    assert _record() is not None
    assert driver.arm.motors_on
    assert driver.call("_ping").result["holding"] is True
    assert driver.thread.is_alive()


def test_a_killed_app_before_any_move_ends_the_driver_as_today(make, timers) -> None:
    driver = make(exit_deadline_s=7.0)
    driver.server.stop_because_app_is_gone("the app ended")
    assert not driver.server.holding
    assert driver.ended()
    assert len(timers) == 1 and not timers[0].cancelled
    assert _record() is None


def test_while_holding_only_reads_stops_and_the_hold_calls_run(make) -> None:
    driver = make()
    _holding_after_a_stop(driver)
    for method, args in (("move_joints", ([0.1] * 5,)), ("gripper_open", ()), ("lower_to_rest", ()),
                         ("release", ()), ("_private", ())):
        answer = driver.call(method, *args)
        assert not answer.ok and answer.error_type == "PermissionError", method
        assert answer.error.startswith(subprocess_entry.HOLDING_REFUSAL), method
    assert driver.call("get_joint_positions").ok
    assert driver.call("is_motors_on").result is True
    assert driver.call("disconnect").result == "hold"
    assert driver.call("emergency_stop").ok
    assert driver.server.holding and driver.arm.motors_on


def test_hold_lower_lowers_then_ends_serving_with_its_record_marked_lowered(make) -> None:
    driver = make()
    _holding_after_a_stop(driver)
    answer = driver.call(HOLD_LOWER_METHOD)
    assert answer.ok and answer.result is True
    assert driver.ended()
    assert driver.server.hold_over
    assert _record()["ended"] == "lowered"
    assert read_hold_records() == []
    assert not driver.arm.motors_on and driver.arm.joints == [0.0] * 5
    assert driver.server.release_if_still_holding() is False


def test_a_stop_during_hold_lower_ends_it_and_the_arm_still_holds(make) -> None:
    driver = make(ProcessHoldArm(lower_s=3.0))
    _holding_after_a_stop(driver)
    lower = driver.send(HOLD_LOWER_METHOD)
    _wait(lambda: driver.arm.joints != [0.2] * 5)
    other = driver.socket()
    try:
        second = driver.reply(driver.send(HOLD_LOWER_METHOD, sock=other), sock=other)
        assert not second.ok and second.error == "already lowering"
        assert driver.reply(driver.send("emergency_stop", sock=other), sock=other).ok
    finally:
        other.close(linger=0)
    answer = driver.reply(lower)
    assert answer.ok and answer.result is False
    assert driver.server.holding and not driver.server.hold_over
    assert driver.arm.motors_on
    assert _record() is not None
    assert driver.thread.is_alive()


def test_a_ping_during_a_slow_lower_is_answered_at_once(make) -> None:
    driver = make(ProcessHoldArm(lower_s=4.0))
    _holding_after_a_stop(driver)
    lower = driver.send(HOLD_LOWER_METHOD)
    _wait(lambda: driver.arm.joints != [0.2] * 5)
    other = driver.socket()
    try:
        for _ in range(3):
            began = time.monotonic()
            ping = driver.reply(driver.send("_ping", sock=other), timeout_s=PING_TIMEOUT_S, sock=other)
            assert time.monotonic() - began < PING_TIMEOUT_S
            assert ping.ok and ping.result["holding"] is True and ping.result["pid"] == os.getpid()
            time.sleep(0.3)
        assert driver.reply(driver.send("emergency_stop", sock=other), sock=other).ok
    finally:
        other.close(linger=0)
    assert driver.reply(lower).result is False


def test_a_release_during_a_lower_is_refused_and_never_runs_later(make) -> None:
    driver = make(ProcessHoldArm(lower_s=1.5, lower_fails=True))
    _holding_after_a_stop(driver)
    lower = driver.send(HOLD_LOWER_METHOD)
    _wait(lambda: driver.arm.joints != [0.2] * 5)
    other = driver.socket()
    try:
        release = driver.reply(driver.send(HOLD_RELEASE_METHOD, sock=other), timeout_s=PING_TIMEOUT_S, sock=other)
    finally:
        other.close(linger=0)
    assert not release.ok and release.error_type == "PermissionError"
    assert release.error == subprocess_entry.LOWERING_REFUSAL
    assert driver.reply(lower).result is False
    time.sleep(0.5)
    assert driver.arm.motors_on and not driver.arm.closed
    assert driver.server.holding and not driver.server.hold_over and driver.thread.is_alive()
    assert driver.call(HOLD_RELEASE_METHOD).ok
    assert driver.ended()


def test_a_failed_lower_leaves_it_holding(make) -> None:
    driver = make(ProcessHoldArm(lower_s=0.05, lower_fails=True))
    _holding_after_a_stop(driver)
    assert driver.call(HOLD_LOWER_METHOD).result is False
    assert driver.server.holding and _record() is not None and driver.thread.is_alive()
    driver.arm.lower_fails = False
    assert driver.call(HOLD_LOWER_METHOD).result is True
    assert driver.ended()


def test_hold_release_turns_the_motors_off_and_ends(make) -> None:
    driver = make()
    _holding_after_a_stop(driver)
    answer = driver.call(HOLD_RELEASE_METHOD)
    assert answer.ok and answer.result is None
    assert driver.ended()
    assert not driver.arm.motors_on and driver.arm.closed
    assert _record()["ended"] == "released"
    assert read_hold_records() == []


def test_ending_on_a_signal_while_holding_releases(make) -> None:
    driver = make()
    _holding_after_a_stop(driver)
    driver.server.shutdown()
    assert driver.ended()
    assert driver.server.release_if_still_holding() is True
    assert not driver.arm.motors_on and driver.arm.closed
    assert _record() is None
    assert driver.server.release_if_still_holding() is False


@pytest.mark.parametrize("method", [HOLD_LOWER_METHOD, HOLD_RELEASE_METHOD])
def test_not_holding_the_hold_calls_are_refused(make, method: str, tmp_path: Path) -> None:
    fake = make()
    sim = make(SimSO101FollowerAdapter("hold-sim-1", state_dir=tmp_path / "sim", time_scale=50.0),
               robot_name="sim_so101_follower")
    for driver in (fake, sim):
        answer = driver.call(method)
        assert not answer.ok and answer.error_type == "PermissionError", answer
    assert fake.call("move_joints", [0.2] * 5).result is True
    for method_name in ("lower_to_rest", "release"):
        answer = fake.call(method_name)
        assert not answer.ok and answer.error_type == "PermissionError"
        assert "not callable over RPC" in answer.error
    assert not fake.arm.closed and fake.arm.motors_on


def test_a_robot_whose_hold_needs_no_process_ends_as_before(make, timers, moved, tmp_path: Path) -> None:
    arm = SimSO101FollowerAdapter("hold-sim-2", state_dir=tmp_path / "sim", time_scale=50.0, on_exit="hold")
    assert arm.connect()
    driver = make(arm, robot_name="sim_so101_follower", exit_deadline_s=7.0)
    try:
        ping = driver.call("_ping").result
        assert sorted(ping) == ["robot", "uptime_s"]
        assert driver.call(STOP_AND_LATCH_METHOD).ok
        driver.server.stop_because_app_is_gone("the app that started this process has ended")
        assert driver.ended()
        assert not driver.server.holding and driver.server.app_gone is not None
        assert len(timers) == 1 and not timers[0].cancelled
        assert moved == []
        assert list(hold_dir().glob("*.json")) == []
    finally:
        arm.disconnect()

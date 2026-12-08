"""The App's peers: the robots ``also_uses`` names, built at run time as ``self.peers``.

The robots are fakes handed out by a patched ``load_adapter``, so nothing here starts a process.
"""

from __future__ import annotations

import logging
import os
import signal
import time
from collections.abc import Callable
from typing import Any

import pytest

from monorobot.hal.supervisor import AdapterProcessDied
from monorobot.sdk.app import App
from monorobot.sdk.app_config import AppConfig

pytestmark = pytest.mark.timeout(30)

MAIN, LEADER = "main_arm", "lead_arm"


class _Isolated:
    def __init__(self, robot_type: str, events: list[tuple[str, str]], kwargs: dict[str, Any]) -> None:
        self.type = robot_type
        self.events = events
        self.kwargs = kwargs
        self.died_callbacks: list[Callable[[Exception], None]] = []
        self.on_close: Callable[[], None] | None = None
        events.append(("build", robot_type))

    def close(self) -> None:
        self.events.append(("close", self.type))
        if self.on_close is not None:
            self.on_close()

    def on_died(self, callback: Callable[[Exception], None]) -> None:
        self.died_callbacks.append(callback)

    def emergency_stop(self) -> None:
        self.events.append(("emergency_stop", self.type))

    def is_connected(self) -> bool:
        return True


class _InProcess:
    connects = True

    def __init__(self, robot_type: str, events: list[tuple[str, str]], kwargs: dict[str, Any]) -> None:
        self.type = robot_type
        self.events = events
        events.append(("build", robot_type))

    def connect(self) -> bool:
        self.events.append(("connect", self.type))
        return self.connects

    def disconnect(self) -> None:
        self.events.append(("disconnect", self.type))

    def emergency_stop(self) -> None:
        self.events.append(("emergency_stop", self.type))


@pytest.fixture
def robots(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {"events": [], "built": {}, "failing": set(), "in_process": set(), "calls": []}

    def load_adapter(robot_name: str, *, isolate: bool = False, **kwargs: Any) -> Any:
        state["calls"].append((robot_name, isolate, kwargs))
        if robot_name in state["failing"]:
            raise RuntimeError(f"no {robot_name} on its port\nTraceback (most recent call last): ...")
        cls = _InProcess if robot_name in state["in_process"] else _Isolated
        robot = cls(robot_name, state["events"], kwargs)
        state["built"][robot_name] = robot
        return robot

    monkeypatch.setattr("monorobot.hal.registry.load_adapter", load_adapter)
    return state


def _config(*, required: bool = True, isolate: bool = True) -> AppConfig:
    return AppConfig.from_dict({
        "rate_hz": 200,
        "robot": {"type": MAIN, "kwargs": {"port": "main-port"}},
        "also_uses": [{
            "name": "leader", "type": LEADER, "required": required, "isolate": isolate,
            "kwargs": {"use_default_calibration": True},
        }],
    })


class _Recorder(App):
    def setup(self) -> None:
        self.seen = dict(self.peers)
        self.shutdowns = 0

    def loop(self) -> None:
        if self.tick >= 2:
            self.finish()

    def on_shutdown(self) -> None:
        self.shutdowns += 1


def test_peers_are_built_after_the_robot_and_torn_down_before_it(robots: dict[str, Any]) -> None:
    app = _Recorder(_config())
    assert app.peers == {}
    assert app.run() == 0

    assert app.seen == {"leader": robots["built"][LEADER]} and app.peers == app.seen
    assert robots["events"] == [("build", MAIN), ("build", LEADER), ("close", LEADER), ("close", MAIN)]
    assert robots["calls"] == [
        (MAIN, True, {"port": "main-port"}),
        (LEADER, True, {"use_default_calibration": True}),
    ]


def test_an_app_without_also_uses_has_no_peers(robots: dict[str, Any]) -> None:
    app = _Recorder(AppConfig.from_dict({"rate_hz": 200, "robot": {"type": MAIN}}))
    assert app.run() == 0
    assert app.seen == {} and robots["events"] == [("build", MAIN), ("close", MAIN)]


def test_an_optional_peer_that_fails_to_start_is_logged_and_left_out(
    robots: dict[str, Any], caplog: pytest.LogCaptureFixture,
) -> None:
    robots["failing"].add(LEADER)
    app = _Recorder(_config(required=False))
    with caplog.at_level(logging.WARNING, logger="monorobot.sdk.app"):
        assert app.run() == 0
    assert app.seen == {} and app.shutdowns == 1
    assert "leader not found, running without it (no lead_arm on its port)" in caplog.messages
    assert robots["events"] == [("build", MAIN), ("close", MAIN)]


def test_a_required_peer_that_fails_to_start_fails_the_start_and_stops_the_robot(robots: dict[str, Any]) -> None:
    robots["failing"].add(LEADER)
    app = _Recorder(_config(required=True))
    with pytest.raises(RuntimeError, match="no lead_arm on its port"):
        app.run()
    assert not hasattr(app, "seen")   # setup() never ran
    assert robots["events"] == [("build", MAIN), ("close", MAIN)]


def test_an_in_process_peer_is_connected_by_the_app(robots: dict[str, Any]) -> None:
    robots["in_process"].add(LEADER)
    app = _Recorder(_config(isolate=False))
    assert app.run() == 0
    assert robots["calls"][1] == (LEADER, False, {"use_default_calibration": True})
    assert robots["events"] == [
        ("build", MAIN), ("build", LEADER), ("connect", LEADER), ("disconnect", LEADER), ("close", MAIN),
    ]


@pytest.mark.parametrize("required", [True, False])
def test_an_in_process_peer_that_does_not_connect(robots: dict[str, Any], required: bool) -> None:
    robots["in_process"].add(LEADER)
    _InProcess.connects = False
    try:
        app = _Recorder(_config(required=required, isolate=False))
        if required:
            with pytest.raises(RuntimeError, match="lead_arm adapter.connect.. returned False"):
                app.run()
        else:
            assert app.run() == 0
            assert app.seen == {}
    finally:
        _InProcess.connects = True
    assert robots["events"][-1] == ("close", MAIN)


def _wait_for(condition: Callable[[], bool], timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return condition()


class _CtrlCAgainWhileEnding(App):
    def loop(self) -> None:
        self.finish()

    def on_shutdown(self) -> None:
        os.kill(os.getpid(), signal.SIGINT)


def test_a_second_ctrl_c_stops_the_peers_too(robots: dict[str, Any]) -> None:
    app = _CtrlCAgainWhileEnding(_config())
    assert app.run() == 0
    stops = lambda: {t for name, t in robots["events"] if name == "emergency_stop"}  # noqa: E731
    assert _wait_for(lambda: stops() == {MAIN, LEADER}), robots["events"]


class _CtrlCAgainWhileTheRobotCloses(App):
    def setup(self) -> None:
        self.robot.on_close = lambda: os.kill(os.getpid(), signal.SIGINT)   # type: ignore[attr-defined]

    def loop(self) -> None:
        self.finish()


def test_a_peer_already_closed_is_not_stopped_again(robots: dict[str, Any]) -> None:
    app = _CtrlCAgainWhileTheRobotCloses(_config())
    assert app.run() == 0
    assert _wait_for(lambda: ("emergency_stop", MAIN) in robots["events"]), robots["events"]
    time.sleep(0.1)
    assert ("emergency_stop", LEADER) not in robots["events"]


class _PeerDiesMidRun(App):
    def setup(self) -> None:
        self.reported: list[tuple[str, Exception]] = []

    def loop(self) -> None:
        if self.tick == 1:
            for callback in self.peers["leader"].died_callbacks:   # type: ignore[attr-defined]
                callback(AdapterProcessDied(robot_name="lead_arm", exit_code=-9, stderr_tail=[]))
        elif self.tick > 100:
            raise AssertionError("the death was never acted on")

    def on_component_died(self, name: str, exc: Exception) -> None:
        self.reported.append((name, exc))
        super().on_component_died(name, exc)


def test_a_peer_whose_process_dies_ends_the_run_with_code_1(robots: dict[str, Any]) -> None:
    app = _PeerDiesMidRun(_config())
    assert app.run() == 1
    assert [name for name, _ in app.reported] == ["leader"]
    assert isinstance(app.died, AdapterProcessDied) and app.error is None
    assert len(robots["built"][MAIN].died_callbacks) == 1
    assert robots["events"][-2:] == [("close", LEADER), ("close", MAIN)]


class _Latching(_Isolated):
    """An isolated robot whose driver latches as the real one does: every later move is refused."""

    latched = False

    def stop_and_latch(self, timeout_s: float | None = None) -> None:
        self.events.append(("stop_and_latch", self.type))
        self.latched = True

    def move_joints(self, joints: list[float], speed: float = 0.5) -> bool:
        if self.latched:
            from monorobot.hal.rpc_protocol import LATCHED_ERROR, StoppedByUser

            call = f"{self.type}.move_joints"
            raise StoppedByUser(f"[{call}] {LATCHED_ERROR}", call=call)
        self.events.append(("move_joints", self.type))
        return True


class _InProcessLatching(_InProcess):
    def __init__(self, *args: Any) -> None:
        super().__init__(*args)
        self._latched = False

    def _stop_and_latch(self) -> None:
        self._latched = True
        self.emergency_stop()

    def move_joints(self, joints: list[float], speed: float = 0.5) -> bool:
        if self._latched:
            return False
        self.events.append(("move_joints", self.type))
        return True


class _GoesBackAfterASecondCtrlC(App):
    """An app whose on_shutdown() sends a go-back move after the user pressed Ctrl+C again."""

    def loop(self) -> None:
        self.finish()

    def on_shutdown(self) -> None:
        os.kill(os.getpid(), signal.SIGINT)
        self.went_back = self.robot.move_joints([0.0] * 6)


@pytest.fixture
def latching(robots: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    def load_adapter(robot_name: str, *, isolate: bool = False, **kwargs: Any) -> Any:
        cls = _InProcessLatching if robot_name in robots["in_process"] else _Latching
        robot = cls(robot_name, robots["events"], kwargs)
        robots["built"][robot_name] = robot
        return robot

    monkeypatch.setattr("monorobot.hal.registry.load_adapter", load_adapter)
    return robots


def test_a_second_ctrl_c_latches_every_robot_so_on_shutdown_cannot_move_it(latching: dict[str, Any]) -> None:
    app = _GoesBackAfterASecondCtrlC(_config())
    assert app.run() == 0
    events = latching["events"]
    assert ("stop_and_latch", MAIN) in events and ("stop_and_latch", LEADER) in events, events
    # The latch landed before the handler returned, so the go-back move was refused, not run.
    assert ("move_joints", MAIN) not in events
    assert not hasattr(app, "went_back")
    assert app.stopped is not None and app.error is None


def test_a_second_ctrl_c_latches_an_in_process_robot_too(latching: dict[str, Any]) -> None:
    app = _GoesBackAfterASecondCtrlC(AppConfig.from_dict({"rate_hz": 200, "robot": {"type": MAIN, "isolate": False}}))
    latching["in_process"].add(MAIN)
    assert app.run() == 0
    events = latching["events"]
    assert ("emergency_stop", MAIN) in events and ("move_joints", MAIN) not in events, events
    assert app.went_back is False


class _FailingLatch(_Latching):
    def stop_and_latch(self, timeout_s: float | None = None) -> None:
        raise RuntimeError("the proxy is closed")


def test_a_robot_whose_latch_fails_is_still_sent_its_stop(robots: dict[str, Any],
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    def load_adapter(robot_name: str, *, isolate: bool = False, **kwargs: Any) -> Any:
        return _FailingLatch(robot_name, robots["events"], kwargs)

    monkeypatch.setattr("monorobot.hal.registry.load_adapter", load_adapter)
    app = _CtrlCAgainWhileEnding(AppConfig.from_dict({"rate_hz": 200, "robot": {"type": MAIN}}))
    assert app.run() == 0
    assert ("emergency_stop", MAIN) in robots["events"]


def test_a_second_ctrl_c_says_which_robot_was_only_stopped(robots: dict[str, Any], caplog: pytest.LogCaptureFixture,
                                                           monkeypatch: pytest.MonkeyPatch) -> None:
    # The main robot latches; the leader has no latch, so it is only stopped, and the log says so.
    def load_adapter(robot_name: str, *, isolate: bool = False, **kwargs: Any) -> Any:
        cls = _Latching if robot_name == MAIN else _Isolated
        return cls(robot_name, robots["events"], kwargs)

    monkeypatch.setattr("monorobot.hal.registry.load_adapter", load_adapter)
    with caplog.at_level(logging.WARNING, logger="monorobot.sdk.app"):
        assert _CtrlCAgainWhileEnding(_config()).run() == 0
    said = [m for m in caplog.messages if m.startswith("App: stop requested again")]
    assert said == [f"App: stop requested again; {MAIN} latched; {LEADER} stopped"], caplog.messages


def test_a_second_ctrl_c_ends_the_process_when_a_robot_in_it_cannot_latch(
        robots: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    # An in-process robot with no latch of its own: only ending the process keeps on_shutdown() from moving it.
    exits: list[int] = []
    monkeypatch.setattr("monorobot.sdk.app._exit_process", exits.append)
    robots["in_process"].add(MAIN)
    app = _CtrlCAgainWhileEnding(AppConfig.from_dict({"rate_hz": 200, "robot": {"type": MAIN, "isolate": False}}))
    assert app.run() == 0
    assert exits == [130] and ("emergency_stop", MAIN) in robots["events"]


def test_a_second_ctrl_c_with_every_robot_latched_does_not_end_the_process(
        latching: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    exits: list[int] = []
    monkeypatch.setattr("monorobot.sdk.app._exit_process", exits.append)
    latching["in_process"].add(MAIN)
    app = _GoesBackAfterASecondCtrlC(AppConfig.from_dict({"rate_hz": 200, "robot": {"type": MAIN, "isolate": False}}))
    assert app.run() == 0
    assert exits == []


class _CtrlCAgainWhileAnInProcessRobotCloses(App):
    def loop(self) -> None:
        self.finish()

    def setup(self) -> None:
        robot = self.robot
        disconnect = robot.disconnect

        def ctrl_c_then_disconnect() -> None:
            os.kill(os.getpid(), signal.SIGINT)
            disconnect()

        robot.disconnect = ctrl_c_then_disconnect   # type: ignore[method-assign]


def test_a_second_ctrl_c_while_an_in_process_robot_closes_only_stops_it(
        robots: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    # on_shutdown() has returned, so nothing can move it: the stop cuts its close short and the close ends normally.
    exits: list[int] = []
    monkeypatch.setattr("monorobot.sdk.app._exit_process", exits.append)
    robots["in_process"].add(MAIN)
    app = _CtrlCAgainWhileAnInProcessRobotCloses(
        AppConfig.from_dict({"rate_hz": 200, "robot": {"type": MAIN, "isolate": False}}))
    assert app.run() == 0
    assert exits == []
    assert robots["events"][-2:] == [("emergency_stop", MAIN), ("disconnect", MAIN)], robots["events"]

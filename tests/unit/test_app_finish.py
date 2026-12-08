"""``App.finish()`` and the app's exit code.

The robot is the simulated SO-101 follower, in process, 20 times faster than real time.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from monorobot.cli.main import app as cli_app
from monorobot.hal.adapters.hf_so101.follower import REST_POSE_DEG
from monorobot.hal.supervisor import AdapterProcessDied
from monorobot.sdk.app import App
from monorobot.sdk.app_config import AppConfig

pytestmark = pytest.mark.timeout(60)

ROBOT_ID = "sim-follower-1"
# The sim folds the joints REST_POSE_DEG names; the pan and the wrist roll start at 0 and stay there.
REST_DEG = [0.0, REST_POSE_DEG["shoulder_lift"], REST_POSE_DEG["elbow_flex"], REST_POSE_DEG["wrist_flex"], 0.0]
WORK_DEG = [0.0, REST_DEG[1] + 10.0, REST_DEG[2] - 10.0, REST_DEG[3], 0.0]


def _robot_yaml(folder: Path, sim_dir: Path) -> Path:
    path = folder / "robot.yaml"
    path.write_text(yaml.safe_dump({
        "rate_hz": 100,
        "robot": {
            "type": "sim_so101_follower", "isolate": False,
            "kwargs": {"robot_id": ROBOT_ID, "state_dir": str(sim_dir), "time_scale": 20.0},
        },
        "devices": [],
    }))
    return path


def _sim_state(sim_dir: Path) -> dict[str, Any]:
    return json.loads((sim_dir / f"{ROBOT_ID}.json").read_text())


class _Counting(App):
    def setup(self) -> None:
        self.calls: list[str] = ["setup"]

    def on_shutdown(self) -> None:
        self.calls.append("on_shutdown")
        self.connected_at_shutdown = self.robot.is_connected()


class _WorkThenFinish(_Counting):
    def loop(self) -> None:
        self.calls.append("loop")
        if self.tick == 0:
            self.robot.move_joints([math.radians(d) for d in WORK_DEG])
        elif np.allclose(np.degrees(self.robot.get_joint_positions()), WORK_DEG, atol=0.05):
            self.at_work_pose = True
            self.finish()
        elif self.tick > 500:
            raise AssertionError("the sim never reached the work pose")


def test_finish_from_loop_ends_with_code_0_and_the_arm_at_rest(tmp_path: Path) -> None:
    app = _WorkThenFinish(AppConfig.load(_robot_yaml(tmp_path, tmp_path / "sim")))
    assert app.run() == 0
    assert app.error is None and app.at_work_pose
    assert app.calls[-2:] == ["loop", "on_shutdown"] and app.calls.count("on_shutdown") == 1
    assert app.connected_at_shutdown
    state = _sim_state(tmp_path / "sim")
    assert (state["torque"], state["held"]) == ("off", False)
    assert np.allclose(state["joints_deg"], REST_DEG, atol=0.5)


class _FinishInSetup(_Counting):
    def setup(self) -> None:
        super().setup()
        self.finish()

    def loop(self) -> None:
        self.calls.append("loop")


def test_finish_from_setup_skips_the_loop(tmp_path: Path) -> None:
    app = _FinishInSetup(AppConfig.load(_robot_yaml(tmp_path, tmp_path / "sim")))
    assert app.run() == 0
    assert app.calls == ["setup", "on_shutdown"] and app.tick == 0
    assert _sim_state(tmp_path / "sim")["torque"] == "off"


class _AskedToStopWhileComingUp(App):
    def __init__(self, config: AppConfig) -> None:
        super().__init__(config)
        self.calls: list[str] = []

    def build_robot(self) -> Any:
        robot = super().build_robot()
        self._request_stop = True          # what the App's signal handler sets
        return robot

    def setup(self) -> None:
        self.calls.append("setup")

    def loop(self) -> None:
        self.calls.append("loop")

    def on_shutdown(self) -> None:
        self.calls.append("on_shutdown")


def test_a_stop_asked_while_the_robot_comes_up_skips_setup_and_the_loop(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    app = _AskedToStopWhileComingUp(AppConfig.load(_robot_yaml(tmp_path, tmp_path / "sim")))
    with caplog.at_level(logging.WARNING, logger="monorobot.sdk.app"):
        assert app.run() == 0
    assert app.calls == ["on_shutdown"]
    assert "asked to stop before setup(); skipping setup() and loop()" in caplog.text
    assert _sim_state(tmp_path / "sim")["torque"] == "off"


class _RaisesInLoop(_WorkThenFinish):
    def loop(self) -> None:
        if self.tick == 1:
            raise RuntimeError("oops in loop")
        super().loop()


class _RaisesInSetup(_Counting):
    def setup(self) -> None:
        super().setup()
        raise ValueError("oops in setup")

    def loop(self) -> None:
        self.calls.append("loop")


@pytest.mark.parametrize(("cls", "hook", "error"), [
    (_RaisesInLoop, "loop", RuntimeError),
    (_RaisesInSetup, "setup", ValueError),
])
def test_a_raising_hook_exits_1_after_on_shutdown_and_on_exit(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, cls: type[App], hook: str, error: type[Exception],
) -> None:
    app = cls(AppConfig.load(_robot_yaml(tmp_path, tmp_path / "sim")))
    with caplog.at_level(logging.ERROR, logger="monorobot.sdk.app"):
        assert app.run() == 1
    assert isinstance(app.error, error)
    assert app.calls.count("on_shutdown") == 1 and app.calls[-1] == "on_shutdown"
    if hook == "setup":
        assert "loop" not in app.calls
    assert f"App: {hook}() raised" in caplog.text and "Traceback" in caplog.text
    state = _sim_state(tmp_path / "sim")
    assert (state["torque"], state["held"]) == ("off", False)
    assert np.allclose(state["joints_deg"], REST_DEG, atol=0.5)


def test_finish_never_stops_the_robot_where_it_is(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    class Robot:
        def emergency_stop(self) -> None:
            calls.append("emergency_stop")

        def close(self) -> None:
            calls.append("close")

    monkeypatch.setattr("monorobot.hal.registry.load_adapter", lambda *a, **kw: Robot())

    class Done(App):
        def loop(self) -> None:
            self.finish()
            self.finish()

    app = Done(AppConfig.from_dict({"rate_hz": 100, "robot": {"type": "hf_so101_follower"}}))
    assert app.run() == 0
    assert app.tick == 1
    assert calls == ["close"]


class _DyingRobot:
    """``die()`` does what an isolated robot's heartbeat thread does on a crash."""

    def __init__(self) -> None:
        self.callbacks: list[Any] = []
        self.calls: list[str] = []

    def on_died(self, callback: Any) -> None:
        self.callbacks.append(callback)

    def die(self) -> None:
        exc = AdapterProcessDied(robot_name="sim_so101_follower", exit_code=-9, stderr_tail=["driver gone"])
        for callback in self.callbacks:
            callback(exc)

    def emergency_stop(self) -> None:
        self.calls.append("emergency_stop")

    def close(self) -> None:
        self.calls.append("close")


@pytest.fixture
def dying_robot(monkeypatch: pytest.MonkeyPatch) -> _DyingRobot:
    robot = _DyingRobot()
    monkeypatch.setattr("monorobot.hal.registry.load_adapter", lambda *a, **kw: robot)
    return robot


class _IdleWhileTheRobotDies(App):
    def setup(self) -> None:
        self.shutdowns = 0

    def loop(self) -> None:
        if self.tick == 2:
            self.robot.die()   # type: ignore[attr-defined]
        elif self.tick > 50:
            self.finish()

    def on_shutdown(self) -> None:
        self.shutdowns += 1


class _AlertsOnly(_IdleWhileTheRobotDies):
    def on_component_died(self, name: str, exc: Exception) -> None:
        self.alerted = name
        self._request_stop = True


class _BringsItBack(_IdleWhileTheRobotDies):
    """Clearing ``died`` says the robot is back."""

    def on_component_died(self, name: str, exc: Exception) -> None:
        self.died = None


_DYING_CONFIG = {"rate_hz": 200, "robot": {"type": "sim_so101_follower"}}


@pytest.mark.parametrize("cls", [_IdleWhileTheRobotDies, _AlertsOnly])
def test_a_robot_whose_process_dies_ends_the_app_with_code_1(
    dying_robot: _DyingRobot, caplog: pytest.LogCaptureFixture, cls: type[_IdleWhileTheRobotDies],
) -> None:
    app = cls(AppConfig.from_dict(_DYING_CONFIG))
    with caplog.at_level(logging.ERROR, logger="monorobot.sdk.app"):
        assert app.run() == 1
    assert isinstance(app.died, AdapterProcessDied) and app.died.exit_code == -9
    assert app.error is None
    assert app.tick == 3 and app.shutdowns == 1
    assert dying_robot.calls == ["close"]
    if cls is _AlertsOnly:
        assert app.alerted == "robot"
    else:
        assert "App: component 'robot' died" in caplog.text


def test_an_app_that_brings_the_robot_back_can_still_finish(dying_robot: _DyingRobot) -> None:
    app = _BringsItBack(AppConfig.from_dict(_DYING_CONFIG))
    assert app.run() == 0
    assert app.died is None and app.tick == 52


_DYING_MAIN = '''
from monorobot.sdk.app import App

class Idle(App):
    def loop(self):
        if self.tick == 2:
            self.robot.die()
        elif self.tick > 50:
            self.finish()
'''


def test_start_exits_1_and_names_the_cause_when_the_robot_dies(tmp_path: Path, dying_robot: _DyingRobot) -> None:
    project = tmp_path / "app"
    project.mkdir()
    (project / "main.py").write_text(_DYING_MAIN)
    (project / "robot.yaml").write_text(yaml.safe_dump(_DYING_CONFIG))
    result = CliRunner().invoke(cli_app, ["start", str(project)])
    assert result.exit_code == 1, result.output
    assert "Adapter subprocess for 'sim_so101_follower' has died (exit_code=-9)" in result.output
    assert "driver gone" in result.output
    assert "the app failed" not in result.output
    assert dying_robot.calls == ["close"]


_FINISHING_MAIN = '''
import math
from monorobot.sdk.app import App

class Wave(App):
    def loop(self):
        if self.tick == 0:
            self.robot.move_joints([math.radians(d) for d in {work}])
        elif self.tick >= 20:
            self.finish()
'''

_RAISING_MAIN = '''
from monorobot.sdk.app import App

class Oops(App):
    def loop(self):
        if self.tick >= 3:
            raise RuntimeError("e2e crash")
'''


_STOPPED_MAIN = '''
from monorobot.hal.proxy import StoppedByUser
from monorobot.sdk.app import App

class Teleop(App):
    def loop(self):
        if self.tick >= 3:
            # What the follower's proxy raises once a Stop (Space) latched its driver.
            raise StoppedByUser("[SO101FollowerAdapter.send_teleop_action] not run: stopped by the user")
'''


def _project(tmp_path: Path, main: str) -> Path:
    project = tmp_path / "app"
    project.mkdir()
    (project / "main.py").write_text(main)
    _robot_yaml(project, tmp_path / "sim")
    return project


def test_start_exits_0_when_the_app_finishes(tmp_path: Path) -> None:
    project = _project(tmp_path, _FINISHING_MAIN.format(work=WORK_DEG))
    result = CliRunner().invoke(cli_app, ["start", str(project)])
    assert result.exit_code == 0, result.output
    assert _sim_state(tmp_path / "sim")["torque"] == "off"


def test_start_says_a_stop_by_the_user_is_a_stop_never_an_error(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    """The app cannot tell a Stop's latch from an unplug's, so its line says a robot's driver was stopped."""
    project = _project(tmp_path, _STOPPED_MAIN)
    with caplog.at_level(logging.INFO):
        result = CliRunner().invoke(cli_app, ["start", str(project)])
    assert result.exit_code == 0, result.output
    assert "error" not in result.output.lower(), result.output
    assert ("App: a robot's driver was stopped, so loop() ended: SO101FollowerAdapter.send_teleop_action was not run"
            in caplog.text)
    assert "App: stopped by the user" not in caplog.text
    app_records = [r for r in caplog.records if r.name.startswith("monorobot")]
    assert not [r for r in app_records if r.levelno >= logging.ERROR or r.exc_info or r.exc_text]
    assert "raised" not in caplog.text


def test_start_exits_1_when_loop_raises(tmp_path: Path) -> None:
    project = _project(tmp_path, _RAISING_MAIN)
    result = CliRunner().invoke(cli_app, ["start", str(project)])
    assert result.exit_code == 1, result.output
    assert "the app stopped on an error: RuntimeError: e2e crash" in result.output
    assert isinstance(result.exception, SystemExit)
    state = _sim_state(tmp_path / "sim")
    assert (state["torque"], state["held"]) == ("off", False)

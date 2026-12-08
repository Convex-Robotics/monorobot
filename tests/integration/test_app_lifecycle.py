"""Integration tests for ``App.run()`` against ``FakeArm``, isolated and in-process."""

from __future__ import annotations

import json
import logging
import math
import os
import signal
import threading
import time
from pathlib import Path

import pytest
import yaml

from examples.custom_robot.fake_arm import FakeArm  # noqa: F401 — registers slug
from monorobot.hal.adapters.hf_so101.follower import REST_POSE_DEG
from monorobot.hal.supervisor import AdapterProcessDied, SupervisorError
from monorobot.sdk.app import App
from monorobot.sdk.app_config import AppConfig

pytestmark = pytest.mark.timeout(30)

class _TinyApp(App):
    default_rate_hz = 30

    def setup(self) -> None:
        self.setup_called = True
        self.loop_calls = 0
        self.shutdown_called = False

    def loop(self) -> None:
        self.loop_calls += 1
        assert self.robot.get_joint_positions() == [0.0] * 5
        if self.loop_calls >= 3:
            self._request_stop = True

    def on_shutdown(self) -> None:
        self.shutdown_called = True

def _write_yaml(tmp_path: Path, robot_type: str = "fake_arm", isolate: bool = True) -> Path:
    p = tmp_path / "robot.yaml"
    p.write_text(yaml.safe_dump({
        "rate_hz": 30,
        "robot": {"type": robot_type, "isolate": isolate, "kwargs": {}},
        "devices": [],
    }))
    return p

def test_app_lifecycle_isolated(tmp_path: Path):
    yaml_path = _write_yaml(tmp_path, isolate=True)
    app = _TinyApp(AppConfig.load(yaml_path))
    app.run()
    assert app.setup_called
    assert app.loop_calls >= 3
    assert app.shutdown_called

def test_app_lifecycle_in_process(tmp_path: Path):
    yaml_path = _write_yaml(tmp_path, isolate=False)
    app = _TinyApp(AppConfig.load(yaml_path))
    app.run()
    assert app.setup_called
    assert app.loop_calls >= 3
    assert app.shutdown_called

class _CrashingApp(App):
    default_rate_hz = 30

    def setup(self) -> None:
        self.shutdown_called = False

    def loop(self) -> None:
        raise ValueError("simulated app crash")

    def on_shutdown(self) -> None:
        self.shutdown_called = True

def test_app_shutdown_fires_when_loop_raises(tmp_path: Path):
    yaml_path = _write_yaml(tmp_path, isolate=False)
    app = _CrashingApp(AppConfig.load(yaml_path))
    assert app.run() == 1
    assert app.shutdown_called
    assert isinstance(app.error, ValueError)

class _IdleWhileTheDriverDies(App):
    """Makes no robot call in ``loop()``, so only the heartbeat can see the driver die; kills it 0.3 s in."""

    default_rate_hz = 50

    def setup(self) -> None:
        self.shutdowns = 0
        pid = self.robot._supervisor.proc.pid   # type: ignore[attr-defined]
        self.killer = threading.Timer(0.3, os.kill, (pid, signal.SIGKILL))
        self.killer.start()

    def loop(self) -> None:
        if self.tick > 500:   # 10 s: the death was never noticed
            self.finish()

    def on_shutdown(self) -> None:
        self.shutdowns += 1

def test_a_driver_that_dies_mid_run_ends_the_app_with_code_1(tmp_path: Path):
    """A dead driver never ran the robot's on_exit, so the app must not exit 0."""
    app = _IdleWhileTheDriverDies(AppConfig.load(_write_yaml(tmp_path, isolate=True)))
    try:
        assert app.run() == 1
    finally:
        app.killer.cancel()
    assert isinstance(app.died, AdapterProcessDied) and app.died.exit_code == -signal.SIGKILL
    assert app.error is None
    assert app.shutdowns == 1 and app.tick <= 500

class _RateCheckerApp(App):
    default_rate_hz = 20

    def setup(self) -> None:
        self.t0 = None
        self.t_last = None
        self.stops_at_tick = 20

    def loop(self) -> None:
        now = time.monotonic()
        if self.t0 is None:
            self.t0 = now
        self.t_last = now
        if self.tick >= self.stops_at_tick:
            self._request_stop = True

def test_loop_rate_is_close_to_requested(tmp_path: Path):
    """From the first tick to the 21st takes 20 periods at the app's rate (the yaml's 30 Hz: about 0.67 s)."""
    yaml_path = _write_yaml(tmp_path, isolate=False)
    app = _RateCheckerApp(AppConfig.load(yaml_path))
    app.run()
    assert app.tick == 21
    expected = 20 / app.rate_hz
    took = app.t_last - app.t0
    # Never faster than asked (each tick is scheduled from the first); loose above to absorb machine load.
    assert expected - 0.02 < took < 2 * expected, f"expected ~{expected:.2f} s, got {took:.2f} s"

class _MoveThenFinish(App):
    default_rate_hz = 50

    def setup(self) -> None:
        self.shutdowns = 0

    def loop(self) -> None:
        here = [math.degrees(q) for q in self.robot.get_joint_positions()]
        if self.tick == 0:
            self.target = [here[0], here[1] + 10.0, here[2] - 10.0, here[3], here[4]]
            self.robot.move_joints([math.radians(d) for d in self.target])
        elif all(abs(a - b) < 0.1 for a, b in zip(here, self.target, strict=True)) or self.tick > 250:
            self.finish()

    def on_shutdown(self) -> None:
        self.shutdowns += 1


def test_finish_rests_an_isolated_simulated_follower(tmp_path: Path):
    """Under serve every robot is isolated: finish() closes the driver process, whose on_exit rests."""
    p = tmp_path / "robot.yaml"
    p.write_text(yaml.safe_dump({"rate_hz": 50, "robot": {
        "type": "sim_so101_follower", "isolate": True,
        "kwargs": {"robot_id": "sim-follower-1", "state_dir": str(tmp_path / "sim"), "time_scale": 20.0},
    }}))
    app = _MoveThenFinish(AppConfig.load(p))
    assert app.run() == 0
    assert app.shutdowns == 1 and app.tick <= 250
    state = json.loads((tmp_path / "sim" / "sim-follower-1.json").read_text())
    assert (state["torque"], state["held"]) == ("off", False)
    rest = [REST_POSE_DEG["shoulder_lift"], REST_POSE_DEG["elbow_flex"], REST_POSE_DEG["wrist_flex"]]
    assert all(abs(a - b) < 0.5 for a, b in zip(state["joints_deg"][1:4], rest, strict=True)), state


class _DevicesApp(App):
    default_rate_hz = 50

    def setup(self) -> None:
        self.devices_seen = sorted(self.robot.devices)

    def loop(self) -> None:
        self.finish()


def _isolated_yaml(tmp_path: Path, required: bool) -> Path:
    p = tmp_path / "robot.yaml"
    p.write_text(yaml.safe_dump({"rate_hz": 50, "robot": {"type": "fake_arm", "isolate": True}, "devices": [
        {"name": "wrist", "type": "tests.unit.app_device_helpers.FailingCamera", "required": required},
        {"name": "room", "type": "tests.unit.app_device_helpers.CountingCamera"},
    ]}))
    return p


def test_an_isolated_optional_camera_that_does_not_open_is_left_out(tmp_path: Path, caplog):
    app = _DevicesApp(AppConfig.load(_isolated_yaml(tmp_path, required=False)))
    with caplog.at_level(logging.WARNING, logger="monorobot.sdk.app"):
        assert app.run() == 0
    assert app.devices_seen == ["room"]
    assert "camera wrist not found, running without it" in caplog.text


def test_an_isolated_required_camera_that_does_not_open_fails_the_start(tmp_path: Path):
    app = _DevicesApp(AppConfig.load(_isolated_yaml(tmp_path, required=True)))
    with pytest.raises(SupervisorError, match="wrist"):
        app.run()
    assert not hasattr(app, "devices_seen")

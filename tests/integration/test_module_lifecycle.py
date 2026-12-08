"""Integration test: an App with attached modules through a real ``.run()``."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

# Registers the "fake_arm" adapter slug.
from examples.custom_robot.fake_arm import FakeArm  # noqa: F401
from examples.modules import (
    FrameStatsModule,
    MotionDetectorModule,
    SceneAnalyzerModule,
)
from monorobot.sdk.app import App
from monorobot.sdk.app_config import AppConfig

pytestmark = pytest.mark.timeout(30)

class _ModuleUsingApp(App):
    default_rate_hz = 20

    def setup(self) -> None:
        cam = self.robot.devices["wrist_cam"]
        self.attach_module("stats", FrameStatsModule())
        self.attach_module("motion", MotionDetectorModule(source=cam, rate_hz=10))
        self.attach_module("scene", SceneAnalyzerModule(camera=cam, rate_hz=10))

        self.stats_seen: list[dict] = []
        self.motion_seen: list[dict] = []
        self.scene_seen: list[dict] = []

    def loop(self) -> None:
        cam = self.robot.devices["wrist_cam"]
        # isolate=false serves the raw Device (get_frame()); a DeviceProxy has latest_frame().
        frame = cam.get_frame() if hasattr(cam, "get_frame") else cam.latest_frame()[0]
        if frame is None:
            return

        s = self.modules["stats"].process(frame)
        self.stats_seen.append(s)

        m, _ = self.modules["motion"].latest_output()
        if m is not None:
            self.motion_seen.append(m)

        sc, _ = self.modules["scene"].latest_output()
        if sc is not None:
            self.scene_seen.append(sc)

        if self.tick >= 40:
            self._request_stop = True

@pytest.fixture
def yaml_with_camera(tmp_path: Path) -> Path:
    yaml_path = tmp_path / "robot.yaml"
    yaml_path.write_text(yaml.safe_dump({
        "rate_hz": 20,
        "robot": {"type": "fake_arm", "isolate": False, "kwargs": {}},
        "devices": [
            {
                "name": "wrist_cam",
                "type": "examples.custom_robot.fake_arm.MockCamera",
                "kwargs": {"resolution": [128, 96], "fps": 30},
            },
        ],
    }))
    return yaml_path

def test_app_with_modules_runs_end_to_end(yaml_with_camera):
    app = _ModuleUsingApp(AppConfig.load(yaml_with_camera))
    app.run()

    assert len(app.stats_seen) >= 5
    assert "brightness" in app.stats_seen[0]

    assert len(app.motion_seen) >= 1
    assert "motion_score" in app.motion_seen[-1]

    assert len(app.scene_seen) >= 1
    assert "stats" in app.scene_seen[-1]
    assert "motion" in app.scene_seen[-1]

def test_modules_tear_down_after_app_run(yaml_with_camera):
    app = _ModuleUsingApp(AppConfig.load(yaml_with_camera))
    app.run()
    assert dict(app.modules) == {}

def test_streaming_module_pump_stops_at_teardown(yaml_with_camera):
    import threading
    before = threading.active_count()
    app = _ModuleUsingApp(AppConfig.load(yaml_with_camera))
    app.run()
    # Give the pump threads a beat to exit their sleeps.
    import time

    time.sleep(0.3)
    after = threading.active_count()
    # Slack for pytest and logging threads.
    assert after - before < 3, (
        f"leaked threads: before={before} after={after}"
    )

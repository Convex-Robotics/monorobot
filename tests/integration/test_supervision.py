"""Integration tests for get_health() and on_died callbacks with real subprocesses."""

from __future__ import annotations

import threading
import time

import pytest

from examples.custom_robot.fake_arm import FakeArm, MockCamera  # noqa: F401 — registers "fake_arm"
from monorobot.hal.health import SystemHealth
from monorobot.hal.registry import load_adapter
from monorobot.hal.supervisor import AdapterProcessDied
from tests.waiting import until

pytestmark = pytest.mark.timeout(30)

def test_get_health_when_all_alive_returns_healthy():
    arm = load_adapter("fake_arm", isolate=True)
    try:
        arm.attach_device("cam", MockCamera(name="cam"))
        time.sleep(0.2)
        h = arm.get_health()
        assert isinstance(h, SystemHealth)
        assert h.overall_healthy is True
        assert h.robot.alive is True
        assert h.robot.uptime_s > 0
        assert h.robot.exit_code is None
        assert "cam" in h.devices
        assert h.devices["cam"].alive is True
    finally:
        arm.close()

def test_get_health_reports_no_devices_when_none_attached():
    arm = load_adapter("fake_arm", isolate=True)
    try:
        h = arm.get_health()
        assert h.devices == {}
        assert h.overall_healthy is True
    finally:
        arm.close()

def test_get_health_dict_serialization_works():
    arm = load_adapter("fake_arm", isolate=True)
    try:
        arm.attach_device("cam", MockCamera(name="cam"))
        time.sleep(0.15)
        d = arm.get_health().to_dict()
        assert "robot" in d and "devices" in d
        assert d["overall_healthy"] is True
        assert d["robot"]["uptime_s"] > 0
        assert d["devices"]["cam"]["alive"] is True
    finally:
        arm.close()

def test_get_health_reports_dead_robot_after_close():
    arm = load_adapter("fake_arm", isolate=True)
    arm.close()
    h = until(lambda: (got := arm.get_health()).robot.alive is False and got, "the robot process to be gone")
    assert h.robot.alive is False
    assert h.overall_healthy is False
    assert h.robot.death_reason in ("clean_exit", "killed_by_signal", "crashed_nonzero")

def test_device_get_health_after_detach():
    arm = load_adapter("fake_arm", isolate=True)
    try:
        arm.attach_device("cam", MockCamera(name="cam"))
        time.sleep(0.1)
        dev = arm.devices["cam"]
        arm.detach_device("cam")
        until(lambda: dev.get_health().alive is False, "the detached device's process to be gone")
    finally:
        arm.close()

def test_on_died_fires_when_process_actually_dies():
    import os
    import signal as _signal

    arm = load_adapter("fake_arm", isolate=True)
    fired = threading.Event()
    captured: list[AdapterProcessDied] = []

    def _handler(exc: AdapterProcessDied) -> None:
        captured.append(exc)
        fired.set()

    try:
        arm.on_died(_handler)

        # SIGKILL bypasses the child's clean shutdown path.
        proc = arm._supervisor.proc
        assert proc is not None
        os.kill(proc.pid, _signal.SIGKILL)

        # Heartbeats run every 2 s; allow a few cycles.
        assert fired.wait(timeout=8.0), "on_died callback did not fire within 8s"
        assert len(captured) == 1
        assert isinstance(captured[0], AdapterProcessDied)
        assert captured[0].exit_code is not None
    finally:
        arm.close()

    assert not arm._cmd_thread.is_alive()
    assert not arm._tel_thread.is_alive()
    assert arm._ctx.closed

def test_on_died_callback_can_close_proxy_from_heartbeat_thread():
    """Callback cleanup must wait for receivers without trying to join itself."""
    import os
    import signal as _signal

    arm = load_adapter("fake_arm", isolate=True)
    closed = threading.Event()
    errors: list[Exception] = []

    def close_on_death(_exc: AdapterProcessDied) -> None:
        try:
            arm.close()
        except Exception as exc:
            errors.append(exc)
        finally:
            closed.set()

    try:
        arm.on_died(close_on_death)
        proc = arm._supervisor.proc
        assert proc is not None
        os.kill(proc.pid, _signal.SIGKILL)
        assert closed.wait(timeout=8.0), "death callback did not finish proxy cleanup"
        assert not errors
        assert not arm._cmd_thread.is_alive()
        assert not arm._tel_thread.is_alive()
        assert arm._ctx.closed
    finally:
        arm.close()

def test_crash_after_a_long_call_reaches_on_component_died():
    """A call longer than a few ping timeouts must not stop crash detection for good."""
    import os
    import signal as _signal

    from monorobot.hal.proxy import build_proxy
    from monorobot.hal.supervisor import AdapterSupervisor
    from monorobot.sdk.app import App
    from monorobot.sdk.app_config import AppConfig, RobotConfig

    died = threading.Event()
    names: list[str] = []

    class _WatchApp(App):
        def on_component_died(self, name: str, exc: Exception) -> None:
            names.append(name)
            died.set()

    supervisor = AdapterSupervisor(
        robot_name="fake_arm",
        adapter_module="examples.custom_robot.fake_arm",
        adapter_class="FakeArm",
    )
    # Pings every 0.1 s, each timing out after 0.2 s, so the 2 s move below outlasts ~6 of them.
    arm = build_proxy(
        FakeArm, supervisor=supervisor, endpoints=supervisor.start(),
        heartbeat_interval_s=0.1,
    )
    app = _WatchApp(AppConfig(robot=RobotConfig(type="fake_arm")))
    app.robot = arm
    try:
        app.register_death_callbacks()
        # FakeArm sleeps 2 s (its cap) for this slow, wide move.
        assert arm.move_joints([3.0] * 5, speed=0.01) is True
        assert arm._heartbeat_thread.is_alive()
        assert arm.get_health().robot.missed_heartbeats == 0

        proc = supervisor.proc
        assert proc is not None
        os.kill(proc.pid, _signal.SIGKILL)
        assert died.wait(timeout=5.0), "on_component_died did not fire after the long call"
        assert names == ["robot"]
    finally:
        arm.close()

def test_on_died_registered_after_death_fires_immediately():
    arm = load_adapter("fake_arm", isolate=True)
    arm.close()
    until(lambda: not arm._supervisor.is_alive(), "the robot process to be gone")

    # The process is dead, so a newly registered callback fires right away, within on_died itself.
    called: list[AdapterProcessDied] = []
    arm.on_died(lambda exc: called.append(exc))
    assert len(called) == 1

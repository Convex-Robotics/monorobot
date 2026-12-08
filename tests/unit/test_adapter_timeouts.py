"""Unit tests for how ``load_adapter`` picks start and stop timeouts, without spawning a process."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from examples.custom_robot.fake_arm import FakeArm  # importing it registers "fake_arm"
from monorobot.hal.adapters.softbank_pepper import PepperAdapter
from monorobot.hal.registry import load_adapter
from monorobot.hal.supervisor import AdapterSupervisor, SubprocessEndpoints


class _Started(Exception):
    """Raised by the patched ``AdapterSupervisor.start`` so no process is spawned."""

@pytest.fixture
def seen_timeouts(monkeypatch) -> dict[str, float]:
    seen: dict[str, float] = {}

    def fake_start(self: AdapterSupervisor) -> SubprocessEndpoints:
        seen["ready_timeout_s"] = self.ready_timeout_s
        seen["tel_hz"] = self.tel_hz
        raise _Started

    monkeypatch.setattr(AdapterSupervisor, "start", fake_start)
    return seen

@pytest.mark.unit
def test_ready_timeout_defaults_to_thirty_seconds(seen_timeouts, monkeypatch):
    """A first start loads the engine's native files for the first time and can take over 10 s."""
    monkeypatch.delenv("MONOROBOT_DRIVER_READY_TIMEOUT_S", raising=False)
    with pytest.raises(_Started):
        load_adapter("fake_arm", isolate=True)
    assert seen_timeouts["ready_timeout_s"] == 30.0
    with pytest.raises(_Started):
        load_adapter("sim_so101_follower", isolate=True, robot_id="sim-follower-1")
    assert seen_timeouts["ready_timeout_s"] == 30.0

@pytest.mark.unit
def test_serve_gives_each_driver_at_least_its_own_default_wait(monkeypatch):
    import monorobot.hal.supervisor as supervisor_module
    from monorobot.hal.base import RobotBase
    from monorobot.serve.runs import START_MARGIN_S, start_timeout_s

    plan = SimpleNamespace(robots=[SimpleNamespace(type="sim_so101_follower")], cameras=[0])
    assert start_timeout_s(plan) == 30.0 + 30.0 + START_MARGIN_S
    monkeypatch.setattr(RobotBase, "READY_TIMEOUT_S", 45.0)
    monkeypatch.setattr(supervisor_module, "DEFAULT_READY_TIMEOUT_S", 45.0)
    assert start_timeout_s(plan) == 45.0 + 45.0 + START_MARGIN_S

@pytest.fixture
def pepper_allowed(switch_env) -> None:
    """Pepper is not simulated, so it loads only with the sim-only interlock off."""
    switch_env(MONOROBOT_SIM_ONLY=None)

@pytest.mark.unit
def test_ready_timeout_comes_from_the_adapter_class(seen_timeouts, pepper_allowed):
    with pytest.raises(_Started):
        load_adapter("softbank_pepper", isolate=True, ip="192.0.2.1")
    assert seen_timeouts["ready_timeout_s"] == PepperAdapter.READY_TIMEOUT_S

@pytest.mark.unit
def test_explicit_ready_timeout_wins(seen_timeouts, pepper_allowed):
    with pytest.raises(_Started):
        load_adapter("softbank_pepper", isolate=True, ready_timeout_s=3.0, ip="192.0.2.1")
    assert seen_timeouts["ready_timeout_s"] == 3.0

@pytest.mark.unit
def test_explicit_disconnect_timeout_reaches_the_proxy(monkeypatch):
    import monorobot.hal.proxy as proxy_module

    seen: dict[str, Any] = {}
    monkeypatch.setattr(
        AdapterSupervisor, "start",
        lambda self: SubprocessEndpoints(cmd="tcp://127.0.0.1:1", tel="tcp://127.0.0.1:2"),
    )
    monkeypatch.setattr(proxy_module, "build_proxy", lambda cls, **kw: seen.update(kw))
    load_adapter("fake_arm", isolate=True, disconnect_timeout_s=4.0)
    assert seen["disconnect_timeout_s"] == 4.0

@pytest.mark.unit
def test_disconnect_timeout_comes_from_the_adapter_class(monkeypatch, pepper_allowed):
    import monorobot.hal.proxy as proxy_module

    seen: dict[str, Any] = {}

    class _Capture:
        def __init__(self, **kwargs: Any) -> None:
            seen.update(kwargs)

    monkeypatch.setattr(
        AdapterSupervisor, "start",
        lambda self: SubprocessEndpoints(cmd="tcp://127.0.0.1:1", tel="tcp://127.0.0.1:2"),
    )
    monkeypatch.setattr(proxy_module, "build_proxy_class", lambda cls: _Capture)
    load_adapter("softbank_pepper", isolate=True, ip="192.0.2.1")
    assert seen["disconnect_timeout_s"] == PepperAdapter.DISCONNECT_TIMEOUT_S

@pytest.mark.unit
def test_in_process_adapter_ignores_the_timeouts():
    arm = load_adapter("fake_arm", isolate=False, ready_timeout_s=1.0, disconnect_timeout_s=1.0)
    assert isinstance(arm, FakeArm)
    assert arm.is_connected() is False


@pytest.mark.unit
def test_telemetry_is_read_60_times_a_second_by_default(seen_timeouts):
    with pytest.raises(_Started):
        load_adapter("fake_arm", isolate=True)
    assert seen_timeouts["tel_hz"] == 60.0


@pytest.mark.unit
def test_the_telemetry_rate_comes_from_the_adapter_class(seen_timeouts, pepper_allowed):
    """Pepper's reading is four NAOqi calls over Wi-Fi: its driver reads it 10 times a second."""
    with pytest.raises(_Started):
        load_adapter("softbank_pepper", isolate=True, ip="192.0.2.1")
    assert seen_timeouts["tel_hz"] == PepperAdapter.TELEMETRY_HZ == 10.0


@pytest.mark.unit
def test_an_explicit_telemetry_rate_wins(seen_timeouts, pepper_allowed):
    with pytest.raises(_Started):
        load_adapter("softbank_pepper", isolate=True, tel_hz=5.0, ip="192.0.2.1")
    assert seen_timeouts["tel_hz"] == 5.0


@pytest.mark.unit
@pytest.mark.parametrize("rate", [0.0, -1.0, float("nan"), float("inf")])
def test_a_telemetry_rate_that_isnt_a_positive_number_starts_nothing(seen_timeouts, rate):
    """With ``inf`` the driver's telemetry loop would wait 0 s between readings."""
    with pytest.raises(ValueError, match="tel_hz must be a positive number"):
        load_adapter("fake_arm", isolate=True, tel_hz=rate)
    assert seen_timeouts == {}

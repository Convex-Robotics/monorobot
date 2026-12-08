"""Unit tests for hal.health: ComponentHealth and SystemHealth."""

from __future__ import annotations

from monorobot.hal.health import (
    ComponentHealth,
    SystemHealth,
    classify_death,
)


def test_component_defaults():
    h = ComponentHealth(alive=True)
    assert h.alive is True
    assert h.started_at == 0.0
    assert h.uptime_s == 0.0
    assert h.exit_code is None
    assert h.death_reason is None
    assert h.last_stderr == []
    assert h.missed_heartbeats == 0

def test_component_to_dict_shape():
    h = ComponentHealth(
        alive=False, exit_code=-15,
        death_reason="killed_by_signal",
        last_stderr=["boom", "oh no"],
        missed_heartbeats=2,
    )
    d = h.to_dict()
    assert d["alive"] is False
    assert d["exit_code"] == -15
    assert d["death_reason"] == "killed_by_signal"
    assert d["last_stderr"] == ["boom", "oh no"]
    assert d["missed_heartbeats"] == 2

def test_classify_none_returns_none():
    assert classify_death(None) is None

def test_classify_zero_is_clean_exit():
    assert classify_death(0) == "clean_exit"

def test_classify_negative_is_killed_by_signal():
    assert classify_death(-15) == "killed_by_signal"
    assert classify_death(-9) == "killed_by_signal"

def test_classify_positive_is_crashed_nonzero():
    assert classify_death(1) == "crashed_nonzero"
    assert classify_death(42) == "crashed_nonzero"

def test_system_overall_healthy_when_all_alive():
    s = SystemHealth(
        robot=ComponentHealth(alive=True),
        devices={
            "cam": ComponentHealth(alive=True),
            "mic": ComponentHealth(alive=True),
        },
    )
    assert s.overall_healthy is True

def test_system_overall_unhealthy_when_robot_dead():
    s = SystemHealth(
        robot=ComponentHealth(alive=False, exit_code=1),
        devices={"cam": ComponentHealth(alive=True)},
    )
    assert s.overall_healthy is False

def test_system_overall_unhealthy_when_any_device_dead():
    s = SystemHealth(
        robot=ComponentHealth(alive=True),
        devices={
            "cam": ComponentHealth(alive=True),
            "mic": ComponentHealth(alive=False, exit_code=-15),
        },
    )
    assert s.overall_healthy is False

def test_system_to_dict_shape():
    s = SystemHealth(
        robot=ComponentHealth(alive=True, uptime_s=1.5),
        devices={"cam": ComponentHealth(alive=True, uptime_s=1.0)},
    )
    d = s.to_dict()
    assert d["robot"]["alive"] is True
    assert d["devices"]["cam"]["alive"] is True
    assert d["overall_healthy"] is True

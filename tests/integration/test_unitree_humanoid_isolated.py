"""A G1 EDU 29-DoF in its own driver process, against a fake robot on loopback DDS (domain 77, never 0, the robots'
domain) built from the engine's SDK copy on cyclonedds 11.0.1. Only a real robot can show that this cyclonedds
talks to the robot's own DDS."""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

pytest.importorskip("cyclonedds")

from monorobot.hal.registry import load_adapter  # noqa: E402
from monorobot.hal.rpc_protocol import LATCHED_ERROR  # noqa: E402
from tests.robots.fake_unitree_humanoid import TEST_DOMAIN, child, read_requests, wait_ready  # noqa: E402

pytestmark = [pytest.mark.integration, pytest.mark.timeout(120)]


def _start(tmp_path: Path, mode_machine: int = 5, more: str = ""):
    log = tmp_path / "robot.jsonl"
    robot = child(f"serve_fake_humanoid({TEST_DOMAIN}, '127.0.0.1', 90.0, {str(log)!r}, {mode_machine}{more})",
                  wait=False)
    wait_ready(log)
    return robot, log


@pytest.fixture
def g1(tmp_path: Path, switch_env) -> Iterator[tuple[object, Path]]:
    # A real robot type loads only with the sim-only switch off; its robot here is the fake on loopback.
    switch_env(MONOROBOT_SIM_ONLY=None)
    robot, log = _start(tmp_path)
    proxy = None
    try:
        proxy = load_adapter("unitree_g1_29dof", isolate=True, host="127.0.0.1", dds_domain=TEST_DOMAIN)
        yield proxy, log
    finally:
        if proxy is not None:
            proxy.close()
        robot.kill()
        robot.communicate()


def _calls(log: Path) -> list[tuple[str, str, object]]:
    out = []
    for row in read_requests(log):
        parameter = json.loads(row["parameter"]) if row["parameter"] else {}
        out.append((row["service"], row["call"], parameter.get("velocity", parameter.get("data"))))
    return out


def _wait_for(log: Path, test, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if any(test(call) for call in _calls(log)):
            return
        time.sleep(0.05)
    raise AssertionError(f"the robot was never sent that: {_calls(log)}")


def test_connect_reads_the_state_walks_plays_and_a_stop_is_the_last_word(g1) -> None:
    proxy, log = g1
    assert proxy.is_connected() is True
    frame = proxy.get_telemetry()
    assert frame["robot"] == "unitree_g1_29dof" and len(frame["joints"]) == 14
    assert frame["joints"][:2] == pytest.approx([0.15, 0.16])
    assert frame["extra"]["mode_machine"] == 5.0 and frame["extra"]["fsm_id"] == 500.0
    assert proxy.get_state() == {"fsm_id": 500, "fsm_mode": 0, "walking_allowed": True, "battery_pct": None}
    assert proxy.get_left_arm()["joint_positions"] == pytest.approx([0.01 * i for i in range(15, 22)])
    proxy.move_base(0.2, 0.0, 0.0)
    _wait_for(log, lambda call: call[1] == "SetVelocity")
    assert proxy.gesture("wave") is True
    proxy.emergency_stop()
    _wait_for(log, lambda call: call[1] == "SetVelocity" and call[2] == [0.0, 0.0, 0.0])
    proxy.close()

    calls = _calls(log)
    names = [name for _, name, _ in calls]
    assert names[:2] == ["GetFsmId", "GetFsmMode"]
    assert ("sport", "SetVelocity", [0.2, 0.0, 0.0]) in calls
    assert ("sport", "SetTaskId", 0) in calls
    walks = [velocity for _, name, velocity in calls if name == "SetVelocity"]
    assert walks[-1] == [0.0, 0.0, 0.0]                  # the close stopped walking too
    assert not {"SetFsmId", "SwitchToUserCtrl", "SwitchToInternalCtrl", "SetStandHeight"} & set(names)
    durations = [json.loads(row["parameter"])["duration"] for row in read_requests(log)
                 if row["call"] == "SetVelocity"]
    assert max(durations) <= 1.0


def test_an_arm_gesture_is_released_through_the_arm_service(g1) -> None:
    proxy, log = g1
    assert proxy.gesture("clap") is True
    assert [(service, data) for service, name, data in _calls(log) if name == "ExecuteAction"] == [
        ("arm", 17), ("arm", 99)]


def test_a_stop_from_the_window_latches_the_driver(g1) -> None:
    proxy, log = g1
    proxy.stop_and_latch()
    with pytest.raises(RuntimeError, match=LATCHED_ERROR):
        proxy.move_base(0.2, 0.0, 0.0)
    proxy.close()
    walks = [velocity for _, name, velocity in _calls(log) if name == "SetVelocity"]
    assert walks and all(velocity == [0.0, 0.0, 0.0] for velocity in walks)


def test_the_other_g1_build_is_refused_across_the_process_line(tmp_path: Path, switch_env) -> None:
    switch_env(MONOROBOT_SIM_ONLY=None)
    robot, log = _start(tmp_path, mode_machine=4)
    try:
        with pytest.raises(Exception, match="connect"):
            load_adapter("unitree_g1_29dof", isolate=True, host="127.0.0.1", dds_domain=TEST_DOMAIN).close()
        assert [name for _, name, _ in _calls(log) if name not in ("GetFsmId", "GetFsmMode")] == []
    finally:
        robot.kill()
        robot.communicate()


@pytest.fixture
def taught_g1(tmp_path: Path, switch_env) -> Iterator[tuple[object, Path]]:
    switch_env(MONOROBOT_SIM_ONLY=None)
    robot, log = _start(tmp_path, more=", taught=('bow', 'wave hello'), taught_s=20.0")
    proxy = None
    try:
        proxy = load_adapter("unitree_g1_29dof", isolate=True, host="127.0.0.1", dds_domain=TEST_DOMAIN)
        yield proxy, log
    finally:
        if proxy is not None:
            proxy.close()
        robot.kill()
        robot.communicate()


def test_a_taught_motion_is_listed_played_and_stopped_through_the_sdk_copy(taught_g1) -> None:
    import threading

    proxy, log = taught_g1
    assert proxy.gestures()[-2:] == ["taught/bow", "taught/wave hello"]
    out: dict[str, object] = {}
    thread = threading.Thread(target=lambda: out.setdefault("ok", proxy.gesture("taught/wave hello")), daemon=True)
    thread.start()
    _wait_for(log, lambda call: call[1] == "ExecuteCustomAction")
    time.sleep(1.5)            # past the driver's TAUGHT_SEEN_S: still playing, so the arm state came and named it
    assert thread.is_alive()
    proxy.emergency_stop()
    thread.join(5.0)
    assert out == {"ok": False}
    _wait_for(log, lambda call: call[1] == "SetVelocity" and call[2] == [0.0, 0.0, 0.0])
    rows = [(row["service"], row["call"], row["parameter"]) for row in read_requests(log)]
    names = [name for _, name, _ in rows]
    assert ("arm", "GetActionList", "{}") in rows
    assert ("arm", "ExecuteCustomAction", '{"action_name": "wave hello"}') in rows
    stop = names.index("StopCustomAction")
    assert names.index("ExecuteCustomAction") < stop < len(names) - 1 - names[::-1].index("SetVelocity")

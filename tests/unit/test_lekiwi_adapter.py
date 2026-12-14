"""LeKiwi, its arm and three wheels on one bus, on the stand-in for LeRobot 0.7.1's Feetech bus.

The wheel speeds are checked against LeRobot 0.7.1's own ``LeKiwi._body_to_wheel_raw``, written out again below.
"""

from __future__ import annotations

import json
import logging
import math
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from monorobot.detect import so101
from monorobot.hal.adapters.hf_so101 import LeKiwiAdapter
from monorobot.hal.adapters.hf_so101.follower import JOINT_LIMITS_RAD
from monorobot.hal.adapters.hf_so101.lekiwi import (
    MAX_BASE_SPEED_M_S,
    MAX_VYAW_RAD_S,
    WHEELS,
    lekiwi_capabilities,
    wheel_steps,
)
from monorobot.hal.safety import SafetyViolation, check_calls
from tests.robots import fake_lerobot
from tests.robots.record import Recorder

from .feetech_fakes import FakeFeetechPort, FakeServo, follower

pytestmark = pytest.mark.unit

NEAR = [0.02, -0.02, 0.03, 0.01, -0.01]
ARM = fake_lerobot.KIWI_ARM


@pytest.fixture
def kit(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> types.SimpleNamespace:
    recorder = Recorder(fake_lerobot.moves)
    kiwi = fake_lerobot.new_kiwi(recorder)
    fake_lerobot.install(monkeypatch, fake_lerobot.new_arm(recorder), kiwi=kiwi)
    for name in ("HF_LEROBOT_HOME", "HF_HOME", "XDG_CACHE_HOME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HF_LEROBOT_CALIBRATION", str(tmp_path / "calibration"))
    folder = tmp_path / "calibration" / "robots" / "lekiwi"
    folder.mkdir(parents=True)
    (folder / "kiwi.json").write_text(json.dumps(fake_lerobot.kiwi_calibration()), encoding="utf-8")
    built: list[LeKiwiAdapter] = []

    def robot(**settings: Any) -> LeKiwiAdapter:
        made = LeKiwiAdapter(**{"port": "/dev/fake-lekiwi", "robot_id": "kiwi", "on_exit": "hold", **settings})
        built.append(made)
        return made

    yield types.SimpleNamespace(recorder=recorder, kiwi=kiwi, robot=robot, folder=folder)
    for made in built:
        made.disconnect()


def _connected(robot: LeKiwiAdapter) -> LeKiwiAdapter:
    assert robot.connect() is True
    return robot


def _whats(sent: list[Any]) -> list[str]:
    return [s.what for s in sent]


def _turned_off(sent: list[Any]) -> list[Any]:
    return [s for s in sent if s.what == "disable_torque" or (s.what == "disconnect" and s.kwargs["disable_torque"])]


def test_a_fresh_lekiwi_is_set_up_as_lerobot_does_and_holds_where_it_is(kit: types.SimpleNamespace) -> None:
    kit.kiwi.modes.update(dict.fromkeys(fake_lerobot.KIWI_MOTORS, 0))
    kit.kiwi.present["arm_elbow_flex"] = 40.0
    _connected(kit.robot())
    assert all(kit.kiwi.torque.values())
    assert [kit.kiwi.modes[m] for m in ARM] == [0] * 6 and [kit.kiwi.modes[w] for w in WHEELS] == [1] * 3
    assert all(kit.kiwi.registers[(m, "P_Coefficient")] == 16 for m in ARM)
    assert all(kit.kiwi.registers[(m, "D_Coefficient")] == 32 for m in ARM)
    assert kit.kiwi.present["arm_elbow_flex"] == pytest.approx(40.0, abs=0.1), "the arm moved at connect"
    assert kit.kiwi.speed == dict.fromkeys(WHEELS, 0)
    assert not _turned_off(kit.recorder.sent)


def test_connect_never_turns_torque_off_on_a_holding_arm(kit: types.SimpleNamespace) -> None:
    kit.kiwi.torque.update({**dict.fromkeys(ARM, True), "arm_gripper": False})
    kit.kiwi.present["arm_shoulder_lift"] = -30.0
    robot = _connected(kit.robot())
    sent = kit.recorder.sent
    assert not _turned_off(sent)
    assert not [s for s in sent if s.what in ("write Operating_Mode", "write P_Coefficient", "write Lock",
                                              "write_calibration")], "a setting was written to a holding arm"
    assert all(kit.kiwi.torque.values())
    assert kit.kiwi.present["arm_shoulder_lift"] == pytest.approx(-30.0, abs=0.1)
    assert robot.get_joint_positions()[1] == pytest.approx(math.radians(-30.0), abs=1e-3)


def test_a_holding_arm_with_a_wheel_in_another_mode_is_refused_by_name(
        kit: types.SimpleNamespace, caplog: pytest.LogCaptureFixture) -> None:
    kit.kiwi.torque.update(dict.fromkeys(ARM, True))
    kit.kiwi.modes["base_back_wheel"] = 0
    with caplog.at_level(logging.ERROR):
        assert kit.robot().connect() is False
    assert "base_back_wheel's Operating_Mode reads 0, not 1 (velocity)" in caplog.text
    assert not _turned_off(kit.recorder.sent)
    assert not [s for s in kit.recorder.sent if s.what.startswith("write ") or s.moves]
    assert all(kit.kiwi.torque[m] for m in ARM)
    assert kit.kiwi.open is False


def test_a_refused_holding_lekiwi_still_stops_its_turning_wheels(
        kit: types.SimpleNamespace, caplog: pytest.LogCaptureFixture) -> None:
    # A driver that died left the base running; the arm holds, one wheel reads another mode.
    kit.kiwi.torque.update(dict.fromkeys(fake_lerobot.KIWI_MOTORS, True))
    kit.kiwi.speed.update({"base_left_wheel": 400, "base_right_wheel": -400})
    kit.kiwi.modes["base_back_wheel"] = 0
    with caplog.at_level(logging.ERROR):
        assert kit.robot().connect() is False
    assert "base_back_wheel's Operating_Mode" in caplog.text
    stops = [s for s in kit.recorder.sent if s.what == "sync_write Goal_Velocity"]
    assert stops and set(stops[0].args[0]) == {"base_left_wheel", "base_right_wheel"}
    assert set(stops[0].args[0].values()) == {0}
    assert kit.kiwi.speed["base_left_wheel"] == kit.kiwi.speed["base_right_wheel"] == 0
    assert not _turned_off(kit.recorder.sent)
    assert not [s for s in kit.recorder.sent if s.what.startswith("write ")], "a setting was written"


def test_a_fresh_lekiwi_lets_go_only_of_a_wheel_holding_in_another_mode(kit: types.SimpleNamespace) -> None:
    kit.kiwi.modes.update(dict.fromkeys(fake_lerobot.KIWI_MOTORS, 0))
    kit.kiwi.modes.update({"base_left_wheel": 1, "base_right_wheel": 1})
    kit.kiwi.torque.update({"base_back_wheel": True, "base_left_wheel": True})
    _connected(kit.robot())
    offs = [s for s in kit.recorder.sent if s.what == "disable_torque"]
    assert [tuple(s.args[0]) for s in offs] == [("base_back_wheel",)]
    assert not [s for s in kit.recorder.sent if s.what == "disconnect"]
    assert kit.kiwi.modes["base_back_wheel"] == 1 and all(kit.kiwi.torque.values())


def test_a_fresh_lekiwi_caps_the_grippers_torque_as_the_so101_follower_does(kit: types.SimpleNamespace) -> None:
    kit.kiwi.modes.update(dict.fromkeys(fake_lerobot.KIWI_MOTORS, 0))
    _connected(kit.robot())
    caps = {"Max_Torque_Limit": 500, "Protection_Current": 250, "Overload_Torque": 25}
    assert {r: kit.kiwi.registers[("arm_gripper", r)] for r in caps} == caps
    assert not [key for key in kit.kiwi.registers if key[1] in caps and key[0] != "arm_gripper"]


def test_a_holding_lekiwi_writes_no_gripper_cap(kit: types.SimpleNamespace) -> None:
    kit.kiwi.torque.update(dict.fromkeys(ARM, True))
    _connected(kit.robot())
    assert not [s for s in kit.recorder.sent if s.what in ("write Max_Torque_Limit", "write Protection_Current",
                                                           "write Overload_Torque")]
    assert "no setting is written" in (LeKiwiAdapter.gripper_close.__doc__ or "")


def test_connect_refuses_without_the_lekiwis_own_calibration(
        kit: types.SimpleNamespace, caplog: pytest.LogCaptureFixture) -> None:
    (kit.folder / "kiwi.json").unlink()
    with caplog.at_level(logging.ERROR):
        assert kit.robot().connect() is False
    assert ("lerobot-calibrate --robot.type=lekiwi --robot.port=/dev/fake-lekiwi --robot.id=kiwi "
            "--robot.cameras='{}'") in caplog.text
    assert "turns torque off on every motor first, so support the arm" in caplog.text
    assert kit.recorder.sent == []


def test_an_so101_calibration_is_not_a_lekiwi_calibration(
        kit: types.SimpleNamespace, caplog: pytest.LogCaptureFixture) -> None:
    entries = fake_lerobot.kiwi_calibration()
    del entries["base_right_wheel"]
    (kit.folder / "kiwi.json").write_text(json.dumps(entries), encoding="utf-8")
    with caplog.at_level(logging.ERROR):
        assert kit.robot().connect() is False
    assert "no entry for base_right_wheel" in caplog.text


def test_lerobots_lekiwi_class_is_never_used(kit: types.SimpleNamespace) -> None:
    _connected(kit.robot())
    assert "lerobot.robots.lekiwi" not in sys.modules


def _lerobot_body_to_wheel_raw(x: float, y: float, theta: float, wheel_radius: float = 0.05,
                               base_radius: float = 0.125, max_raw: int = 3000) -> dict[str, int]:
    """LeRobot 0.7.1's ``LeKiwi._body_to_wheel_raw``, with ``theta`` in degrees a second, as there."""
    theta_rad = theta * (np.pi / 180.0)
    velocity_vector = np.array([x, y, theta_rad])
    angles = np.radians(np.array([240, 0, 120]) - 90)
    m = np.array([[np.cos(a), np.sin(a), base_radius] for a in angles])
    wheel_degps = (m.dot(velocity_vector) / wheel_radius) * (180.0 / np.pi)
    steps_per_deg = 4096.0 / 360.0
    max_raw_computed = max(abs(degps) * steps_per_deg for degps in wheel_degps)
    if max_raw_computed > max_raw:
        wheel_degps = wheel_degps * (max_raw / max_raw_computed)
    raw = [max(-0x8000, min(0x7FFF, int(round(d * steps_per_deg)))) for d in wheel_degps]
    return {"base_left_wheel": raw[0], "base_back_wheel": raw[1], "base_right_wheel": raw[2]}


@pytest.mark.parametrize(("vx", "vy", "vyaw"), [
    (0.1, 0.0, 0.0), (0.0, 0.1, 0.0), (0.0, 0.0, 0.5), (-0.05, 0.08, -0.3), (0.2, 0.0, 1.0), (0.0, 0.0, -1.0),
])
def test_a_base_speed_gives_lerobots_wheel_speeds(vx: float, vy: float, vyaw: float) -> None:
    assert wheel_steps(vx, vy, vyaw) == _lerobot_body_to_wheel_raw(vx, vy, math.degrees(vyaw))


def test_forward_at_a_tenth_of_a_metre_a_second(kit: types.SimpleNamespace) -> None:
    robot = check_calls(_connected(kit.robot()))
    robot.move_base(0.1, 0.0, 0.0)
    assert kit.kiwi.speed == _lerobot_body_to_wheel_raw(0.1, 0.0, 0.0)
    assert kit.kiwi.speed["base_back_wheel"] == 0
    assert kit.kiwi.speed["base_left_wheel"] == -kit.kiwi.speed["base_right_wheel"] != 0
    robot.stop_base()
    assert kit.kiwi.speed == dict.fromkeys(WHEELS, 0)


def test_the_base_caps_are_our_numbers_and_refuse_before_the_bus(kit: types.SimpleNamespace) -> None:
    assert (MAX_BASE_SPEED_M_S, MAX_VYAW_RAD_S) == (0.2, 1.0)
    robot = check_calls(_connected(kit.robot()))
    mark = kit.recorder.mark()
    for args in ((0.21, 0.0, 0.0), (0.15, 0.15, 0.0), (0.0, 0.0, 1.01)):
        with pytest.raises(SafetyViolation):
            robot.move_base(*args)
    assert kit.recorder.since(mark) == []


def test_the_tick_stops_the_wheels_half_a_second_after_the_last_call(kit: types.SimpleNamespace) -> None:
    robot = _connected(kit.robot())
    robot.move_base(0.1, 0.0, 0.0)
    started = time.monotonic()
    while any(kit.kiwi.speed.values()):
        assert time.monotonic() - started < 2.0, "the wheels still turn"
        time.sleep(0.02)
    assert 0.4 <= time.monotonic() - started <= 1.0


def test_the_arm_moves_as_one_so101_on_the_shared_bus(kit: types.SimpleNamespace) -> None:
    robot = _connected(kit.robot())
    assert robot.move_joints(NEAR) is True
    assert [kit.kiwi.present[m] for m in ARM[:-1]] == pytest.approx([math.degrees(v) for v in NEAR])
    assert robot.gripper_close() is True
    assert robot.gripper_get_width() == 0.0
    assert len(robot.get_telemetry().joints) == 5


def test_the_arms_limits_are_the_so101_followers() -> None:
    caps = lekiwi_capabilities()
    assert caps["joint_limits_lo"] == [lo for lo, _ in JOINT_LIMITS_RAD]
    assert caps["joint_limits_hi"] == [hi for _, hi in JOINT_LIMITS_RAD]


def test_a_stop_zeroes_the_wheels_before_it_freezes_the_arm(kit: types.SimpleNamespace) -> None:
    robot = _connected(kit.robot())
    robot.move_base(0.1, 0.0, 0.0)
    out: dict[str, Any] = {}
    thread = threading.Thread(target=lambda: out.setdefault("moved", robot.move_joints([0.3, 0, 0, 0, 0], 0.05)))
    thread.start()
    time.sleep(0.3)
    connected = 0
    mark = kit.recorder.mark()
    robot.emergency_stop()
    thread.join(3.0)
    assert out == {"moved": False}
    whats = _whats(kit.recorder.since(mark))
    wheels = whats.index("sync_write Goal_Velocity")
    freeze = whats.index("sync_write Goal_Position")
    assert wheels < freeze
    assert kit.kiwi.speed == dict.fromkeys(WHEELS, 0)
    assert not _turned_off(kit.recorder.since(connected))
    assert all(kit.kiwi.torque.values())


def test_after_a_stop_the_end_of_the_app_holds_the_arm_and_the_wheels(kit: types.SimpleNamespace) -> None:
    robot = _connected(kit.robot(on_exit="rest"))
    robot.emergency_stop()
    mark = kit.recorder.mark()
    robot.disconnect()
    assert not _turned_off(kit.recorder.since(mark))
    assert not kit.recorder.motion_since(mark)
    assert all(kit.kiwi.torque.values())
    assert robot.exit_effect == "hold"


def test_the_latch_holds_the_arm_and_the_base(kit: types.SimpleNamespace) -> None:
    robot = _connected(kit.robot(on_exit="rest"))
    robot._stop_and_latch()
    mark = kit.recorder.mark()
    assert robot.move_joints(NEAR) is False
    robot.move_base(0.1, 0.0, 0.0)
    assert robot.navigate_to(0.3, 0.0) is False
    robot.disconnect()
    assert not kit.recorder.motion_since(mark)
    assert not _turned_off(kit.recorder.since(mark))


def test_a_stop_between_the_robots_read_and_the_arms_ends_the_move(kit: types.SimpleNamespace) -> None:
    robot = _connected(kit.robot())
    count = robot._stops
    robot.emergency_stop()
    mark = kit.recorder.mark()
    assert robot._arm.since(count, robot._arm.move_joints, [0.3, 0, 0, 0, 0], 0.05) is False
    assert not kit.recorder.motion_since(mark)


def test_at_the_end_the_wheels_stop_then_the_arm_folds_and_only_the_arm_lets_go(kit: types.SimpleNamespace) -> None:
    robot = _connected(kit.robot(on_exit="rest"))
    robot.move_base(0.1, 0.0, 0.0)
    mark = kit.recorder.mark()
    robot.disconnect()
    sent = kit.recorder.since(mark)
    whats = _whats(sent)
    assert whats[0] == "sync_write Goal_Velocity" and not any(sent[0].args[0].values())
    first_fold = whats.index("sync_write Goal_Position")
    off = [s for s in sent if s.what == "disable_torque"]
    assert len(off) == 1 and set(off[0].args[0]) == set(ARM), "a wheel's torque went off"
    assert first_fold < whats.index("disable_torque")
    assert [s.kwargs for s in sent if s.what == "disconnect"] == [{"disable_torque": False}]
    assert all(kit.kiwi.torque[w] for w in WHEELS) and not any(kit.kiwi.torque[m] for m in ARM)
    assert kit.kiwi.present["arm_elbow_flex"] == pytest.approx(94.0, abs=0.5)
    assert robot.exit_effect == "rest"


def _probe(servos: dict[int, FakeServo], **kwargs: Any) -> so101.ProbeResult:
    port = FakeFeetechPort(servos)
    result = so101.probe("/dev/cu.usbmodem-lekiwi", open_serial=lambda *_: port, **kwargs)
    assert all(r.instruction in (1, 2) for r in port.requests), "the probe wrote to a motor"
    return result


def _lekiwi_servos() -> dict[int, FakeServo]:
    return {**follower(), **{i: FakeServo() for i in so101.WHEEL_IDS}}


def test_a_lekiwi_bus_is_not_offered_as_an_so101_arm() -> None:
    result = _probe(_lekiwi_servos())
    assert (result.ok, result.reason, result.type, result.wheels) == (False, "not_so101", None, (7, 8, 9))
    assert result.to_dict()["wheels"] == [7, 8, 9]
    assert _probe(_lekiwi_servos(), type="hf_so101_follower").ok is False


def test_a_lekiwi_bus_answers_as_a_lekiwi_when_asked_for_one() -> None:
    result = _probe(_lekiwi_servos(), type="lerobot_lekiwi")
    assert (result.ok, result.role, result.type) == (True, "follower", "lerobot_lekiwi")


def test_a_lekiwi_without_its_wheels_answering_is_incomplete() -> None:
    result = _probe(follower(), type="lerobot_lekiwi")
    assert (result.ok, result.reason, result.missing) == (False, "incomplete", (7, 8, 9))


def test_an_so101_arm_alone_is_still_offered() -> None:
    result = _probe(follower())
    assert (result.ok, result.type, result.wheels) == (True, "hf_so101_follower", ())


def test_a_port_another_program_holds_is_refused_before_the_bus_opens(
        kit: types.SimpleNamespace, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    """lerobot 0.7's bus sets TIOCEXCL at its open, which would lock the other program out: it is never opened."""
    from monorobot.detect.holders import Holder
    from monorobot.hal.adapters.hf_so101 import follower as follower_module

    monkeypatch.setattr(follower_module, "port_holders", lambda port: [Holder(4242, "screen")])
    with caplog.at_level(logging.ERROR):
        assert kit.robot().connect() is False
    assert "Another program is using /dev/fake-lekiwi: screen (pid 4242)" in caplog.text
    assert "connect" not in _whats(kit.recorder.sent) and kit.kiwi.open is False


def test_the_port_closes_even_when_a_servo_keeps_its_torque_and_the_lekiwi_reconnects(
        kit: types.SimpleNamespace) -> None:
    """As lerobot 0.7.1's own disconnect: every arm servo is told to let go, and the port closes whatever happens."""
    robot = _connected(kit.robot(on_exit="release"))
    kit.kiwi.torque_off_refused = {"arm_wrist_roll"}
    robot.disconnect()
    assert kit.kiwi.open is False
    assert kit.kiwi.torque["arm_wrist_roll"] is True
    assert not any(kit.kiwi.torque[m] for m in ARM if m != "arm_wrist_roll")
    kit.kiwi.torque_off_refused = set()
    _connected(kit.robot())

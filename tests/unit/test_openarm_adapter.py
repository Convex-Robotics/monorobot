"""The OpenArm drivers against ``FakeDamiaoArm``."""

from __future__ import annotations

import logging
import math
import os
import re
import threading
import time
from collections.abc import Iterator
from typing import Any

import pytest

from monorobot.hal.adapters.enactic_openarm import adapter as openarm
from monorobot.hal.adapters.enactic_openarm.adapter import (
    OpenArmAdapter,
    OpenArmBimanualAdapter,
    OpenArmBimanualLeaderAdapter,
    OpenArmLeaderAdapter,
    OpenArmV1BimanualAdapter,
)
from monorobot.hal.base import TorqueMode, UnsupportedTorqueModeError
from monorobot.hal.hold import HoldsAtStop
from monorobot.hal.registry import load_adapter
from monorobot.hal.rpc_protocol import Response, decode_response, encode_response
from monorobot.hal.safety import SafetyViolation
from monorobot.sdk.app_config import RobotConfig
from tests.robots.fake_damiao import GRIPPER, FakeDamiaoArm, decode_mit, fake_can_for, limp_since, mit_bytes
from tests.robots.fake_sdk import install_modules

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

# The maker's Cell config, right arm (openarm_driver configs/openarm_cell.yaml, joint_offsets.right_arm).
CELL_RIGHT = [0.0, -0.506145, 1.570796, -1.745329, 0.0, 0.331612, -1.570796, 0.0]
TARGET = [0.2, 0.3, 0.2, 0.5, 0.2, 0.2, 0.2]


class Bench:
    def __init__(self, monkeypatch: pytest.MonkeyPatch, **arms: FakeDamiaoArm) -> None:
        self.arms = arms or {"can0": FakeDamiaoArm()}
        self.module, self.recorder = fake_can_for(self.arms)
        install_modules(monkeypatch, {"can": self.module})
        self.built: list[Any] = []

    def make(self, cls: type = OpenArmAdapter, **settings: Any) -> Any:
        if cls in (OpenArmBimanualAdapter, OpenArmBimanualLeaderAdapter):
            settings = {"right_channel": "can0", "left_channel": "can1", **settings}
        else:
            settings = {"channel": "can0", **settings}
        adapter = cls(**settings)
        self.built.append(adapter)
        return adapter

    def connected(self, cls: type = OpenArmAdapter, **settings: Any) -> Any:
        adapter = self.make(cls, **settings)
        assert adapter.connect() is True
        return adapter

    def close(self) -> None:
        for adapter in self.built:
            (getattr(adapter, "release", None) or adapter.disconnect)()


@pytest.fixture
def bench(monkeypatch: pytest.MonkeyPatch) -> Iterator[Bench]:
    found = Bench(monkeypatch)
    yield found
    found.close()


@pytest.fixture
def pair(monkeypatch: pytest.MonkeyPatch) -> Iterator[Bench]:
    found = Bench(monkeypatch, can0=FakeDamiaoArm(), can1=FakeDamiaoArm())
    yield found
    found.close()


def _wait(test: Any, seconds: float = 2.0) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if test():
            return True
        time.sleep(0.01)
    return test()


def test_connect_turns_nothing_on_and_reads_every_motor(bench: Bench) -> None:
    arm = bench.arms["can0"]
    adapter = bench.connected()
    time.sleep(0.1)
    bench.recorder.assert_still_since(0)
    assert not any(arm.enabled())
    reads = {(index, rid) for _, index, rid in arm.seen("read")}
    assert reads == {(i, rid) for i in range(8) for rid in (14, 9, 10, 35)}
    assert not arm.seen("enable") and not arm.seen("write") and not arm.seen("mit")
    info = adapter.get_motor_registers()
    assert info[0] == {"motor": "joint1", "firmware": 0x507, "mode": "MIT", "timeout_ms": 1000.0,
                       "bit_rate": "1000000/5000000 bit/s"}
    assert adapter.get_motor_status() == ["disabled"] * 8


def test_the_bus_is_opened_as_can_fd_and_each_frame_sent_as_fd(bench: Bench) -> None:
    adapter = bench.connected()
    bus = adapter._arm._bus
    assert (bus.interface, bus.channel, bus.fd) == ("socketcan", "can0", True)
    message = adapter._arm._message((0x7FF, bytes(8)))
    assert message.is_fd is True and message.bitrate_switch is True
    classic = bench.make(fd=False)
    assert classic.connect() is True
    assert classic._arm._bus.fd is False


def test_a_motor_with_a_fault_refuses_connect(bench: Bench, caplog: pytest.LogCaptureFixture) -> None:
    bench.arms["can0"].fault(3, 0xC)
    adapter = bench.make()
    with caplog.at_level(logging.ERROR):
        assert adapter.connect() is False
    assert "joint4 reports coil hot" in caplog.text
    assert adapter.is_connected() is False


def test_a_motor_that_does_not_answer_refuses_connect(bench: Bench, caplog: pytest.LogCaptureFixture) -> None:
    bench.arms["can0"].silent = {GRIPPER}
    adapter = bench.make()
    with caplog.at_level(logging.ERROR):
        assert adapter.connect() is False
    assert "gripper (motor id 0x08) did not answer" in caplog.text


@pytest.mark.parametrize(("past", "connects"), [(0.15, False), (0.05, True)])
def test_a_joint_outside_its_range_refuses_connect(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
                                                   past: float, connects: bool) -> None:
    lo, hi = openarm.LIMITS_RAD["right"][2]
    start = [0.0] * 8
    start[2] = hi + past
    bench = Bench(monkeypatch, can0=FakeDamiaoArm(start=start))
    try:
        adapter = bench.make()
        with caplog.at_level(logging.ERROR):
            assert adapter.connect() is connects
        if not connects:
            assert re.search(r"joint 3 reads 1\.63\d rad, outside its range: the arm's zero does not match\. Run "
                             r"the maker's zero calibration, or set this arm's offsets\.", caplog.text)
    finally:
        bench.close()


def test_the_offsets_apply_both_ways(monkeypatch: pytest.MonkeyPatch) -> None:
    # The arm hangs at the URDF's zero, so each motor reads its offset.
    bench = Bench(monkeypatch, can0=FakeDamiaoArm(start=CELL_RIGHT))
    try:
        adapter = bench.connected(offsets=CELL_RIGHT)
        assert adapter.get_joint_positions() == pytest.approx([0.0] * 7, abs=1e-3)
        assert adapter.move_joints(TARGET, 1.0) is True
        arm = bench.arms["can0"]
        sent = {index: q for _, index, q, _, _ in arm.seen("mit")[-7:]}
        for index in range(7):
            assert sent[index] == pytest.approx(TARGET[index] + CELL_RIGHT[index], abs=1e-3)
        # The measured joints: move_joints promises them within REACHED_RAD, not exactly.
        assert adapter.get_joint_positions() == pytest.approx(TARGET, abs=openarm.REACHED_RAD)
    finally:
        bench.close()


def test_the_same_arm_without_its_offsets_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    bench = Bench(monkeypatch, can0=FakeDamiaoArm(start=CELL_RIGHT))
    try:
        assert bench.make().connect() is False         # joint 3 reads 1.57 rad and joint 4 -1.75 rad
    finally:
        bench.close()


def test_the_first_move_enables_each_motor_held_where_it_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    start = [0.1, 0.2, -0.1, 0.4, 0.0, 0.1, -0.2, -0.3]
    bench = Bench(monkeypatch, can0=FakeDamiaoArm(start=start))
    try:
        adapter = bench.connected()
        arm = bench.arms["can0"]
        before = len(arm.decoded)
        assert adapter.move_joints(TARGET, 1.0) is True
        after = arm.decoded[before:]
        writes = [d for d in after if d[0] == "write"]
        assert writes == [("write", 7, 10, 4)], "only the gripper's mode differed: it is set to position-force"
        for index in range(8):
            enable = after.index(("enable", index))
            command = next(d for d in after[enable + 1:] if d[0] in ("mit", "posforce") and d[1] == index)
            assert command[2] == pytest.approx(start[index], abs=1e-3), f"motor {index + 1} was not held in place"
            if index < 7:
                assert command[3:] == pytest.approx((openarm.KP[index], openarm.KD[index]), abs=0.2)
        assert all(arm.enabled())
    finally:
        bench.close()


def test_a_move_follows_a_line_at_the_capped_speed(bench: Bench) -> None:
    adapter = bench.connected()
    began = time.monotonic()
    assert adapter.move_joints([0.5, 0, 0, 0, 0, 0, 0], 1.0) is True
    took = time.monotonic() - began
    # joint 1: 2.0 rad/s times the preview cap 0.25 = 0.5 rad/s, so 1 s.
    assert 0.9 < took < 1.6
    targets = [q for _, index, q, _, _ in bench.arms["can0"].seen("mit") if index == 0]
    steps = [b - a for a, b in zip(targets, targets[1:], strict=False)]
    assert max(steps) <= 0.5 * openarm.TICK_S * 1.6


def test_a_stop_holds_and_never_turns_a_motor_off(bench: Bench) -> None:
    adapter = bench.connected()
    out: dict[str, Any] = {}
    mover = threading.Thread(target=lambda: out.setdefault("moved", adapter.move_joints([1.0] + [0.0] * 6, 1.0)))
    mover.start()
    time.sleep(0.4)
    adapter.emergency_stop()
    mover.join(2.0)
    assert out["moved"] is False
    mark = bench.recorder.mark()
    time.sleep(0.3)
    bench.recorder.assert_still_since(mark)
    assert limp_since(bench.recorder, 0) == []
    assert all(bench.arms["can0"].enabled())
    assert adapter.move_joints(TARGET, 1.0) is False, "latched"
    adapter.disconnect()
    assert adapter.exit_effect == "hold"
    time.sleep(0.1)
    assert all(bench.arms["can0"].enabled()), "the keep-alive goes on after the app's end"
    assert limp_since(bench.recorder, 0) == []


def test_a_stop_before_the_first_move_turns_nothing_on(bench: Bench) -> None:
    adapter = bench.connected()
    adapter.emergency_stop()
    adapter.disconnect()
    assert adapter.exit_effect is None
    assert not bench.arms["can0"].seen("enable")
    bench.recorder.assert_still_since(0)


def test_under_a_gravity_load_the_stop_holds_the_last_target_not_the_reading(monkeypatch: pytest.MonkeyPatch) -> None:
    arm = FakeDamiaoArm()
    arm.load_nm[1] = 3.5            # joint 2 sags 3.5 / 70 = 0.05 rad below its target
    bench = Bench(monkeypatch, can0=arm)
    try:
        adapter = bench.connected()
        out: dict[str, Any] = {}
        target = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        mover = threading.Thread(target=lambda: out.setdefault("moved", adapter.move_joints(target, 1.0)))
        mover.start()
        time.sleep(0.8)
        adapter.emergency_stop()
        mover.join(2.0)
        at_stop = adapter.get_joint_positions()[1]
        time.sleep(0.4)
        assert abs(adapter.get_joint_positions()[1] - at_stop) <= 0.01
        held = [q for _, index, q, _, _ in arm.seen("mit") if index == 1][-1]
        assert held - at_stop == pytest.approx(0.05, abs=0.005), "it holds where the spring balances, sag and all"
    finally:
        bench.close()


def test_the_keep_alive_feeds_the_motors_while_the_app_stalls(monkeypatch: pytest.MonkeyPatch) -> None:
    arm = FakeDamiaoArm(timeout_s=0.5)
    bench = Bench(monkeypatch, can0=arm)
    try:
        adapter = bench.connected()
        assert adapter.move_joints(TARGET, 1.0) is True
        time.sleep(1.0)
        assert all(arm.enabled())
        assert adapter.get_motor_status() == ["enabled"] * 8
        adapter._pause_keep_alive(1.0)
        assert _wait(lambda: not any(arm.enabled()), 1.0), "with no keep-alive the motors' timeout turns them off"
    finally:
        bench.close()


def test_a_can_error_latches_and_says_the_arm_may_fall(bench: Bench, caplog: pytest.LogCaptureFixture) -> None:
    adapter = bench.connected()
    assert adapter.move_joints(TARGET, 1.0) is True
    with caplog.at_level(logging.ERROR):
        bench.arms["can0"].fail_with = bench.module.CanError
        assert _wait(lambda: "the arm may fall" in caplog.text)
    assert ("the CAN bus failed: the arm may fall after the motors' timeout. Support it.") in caplog.text
    bench.arms["can0"].fail_with = None
    assert adapter.move_joints([0.0] * 7, 1.0) is False
    adapter.disconnect()
    assert adapter.exit_effect == "hold"


def test_a_motor_fault_during_a_run_latches_and_the_hold_goes_on(bench: Bench,
                                                             caplog: pytest.LogCaptureFixture) -> None:
    adapter = bench.connected()
    assert adapter.move_joints(TARGET, 1.0) is True
    arm = bench.arms["can0"]
    with caplog.at_level(logging.ERROR):
        arm.fault(4, 0xB)
        assert _wait(lambda: "joint5 reports transistor hot" in caplog.text)
    count = len(arm.seen("mit"))
    assert _wait(lambda: len(arm.seen("mit")) > count, 10.0), "the hold goes on after the fault"
    assert limp_since(bench.recorder, 0) == []
    assert adapter.move_joints([0.0] * 7, 1.0) is False


def test_the_app_s_end_moves_to_rest_then_turns_the_motors_off(bench: Bench) -> None:
    adapter = bench.connected()
    assert adapter.move_joints(TARGET, 1.0) is True
    arm = bench.arms["can0"]
    adapter.disconnect()
    assert adapter.exit_effect == "rest"
    disables = [i for i, d in enumerate(arm.decoded) if d[0] == "disable"]
    assert sorted(arm.decoded[i][1] for i in disables) == list(range(8))
    last_targets = {}
    for d in arm.decoded[:disables[0]]:
        if d[0] == "mit":
            last_targets[d[1]] = d[2]
    assert [last_targets[i] for i in range(7)] == pytest.approx(list(openarm.REST_RAD), abs=1e-3)
    assert last_targets[3] == pytest.approx(0.05, abs=1e-3)
    assert not any(arm.enabled())
    assert adapter.is_connected() is False


def test_lower_to_rest_runs_past_the_stop_and_a_stop_ends_it(bench: Bench) -> None:
    adapter = bench.connected()
    assert adapter.move_joints([1.0, 0.5, 0, 0.5, 0, 0, 0], 1.0) is True
    adapter.emergency_stop()
    adapter.disconnect()
    assert adapter.exit_effect == "hold"
    out: dict[str, Any] = {}
    lower = threading.Thread(target=lambda: out.setdefault("lowered", adapter.lower_to_rest()))
    lower.start()
    time.sleep(0.5)
    adapter.emergency_stop()
    lower.join(3.0)
    assert out["lowered"] is False
    assert all(bench.arms["can0"].enabled()) and limp_since(bench.recorder, 0) == []
    assert adapter.lower_to_rest() is True
    assert not any(bench.arms["can0"].enabled())
    assert adapter.exit_effect == "rest"


def test_release_turns_every_motor_off_and_is_safe_to_repeat(bench: Bench) -> None:
    adapter = bench.connected()
    assert adapter.move_joints(TARGET, 1.0) is True
    adapter.emergency_stop()
    adapter.release()
    adapter.release()
    assert not any(bench.arms["can0"].enabled())
    assert sorted(limp_since(bench.recorder, 0)) == sorted(f"0x{i}" for i in range(1, 9))


def _stop_once_inside_ready(adapter: Any) -> None:
    """A Stop from another thread that lands after the latch was read, while the call checks the connection."""
    ready = adapter._ready
    fired: list[bool] = []

    def stop_then_ready() -> None:
        if not fired:
            fired.append(True)
            adapter.emergency_stop()
        ready()

    adapter._ready = stop_then_ready


def test_a_stop_while_a_move_starts_is_never_lost(bench: Bench) -> None:
    adapter = bench.connected()
    _stop_once_inside_ready(adapter)
    assert adapter.move_joints(TARGET, 1.0) is False
    assert not bench.arms["can0"].seen("enable")
    assert not any(bench.arms["can0"].enabled())
    bench.recorder.assert_still_since(0)


def test_a_stop_while_the_gripper_starts_is_never_lost(bench: Bench) -> None:
    adapter = bench.connected()
    _stop_once_inside_ready(adapter)
    assert adapter.gripper_open() is False
    assert not bench.arms["can0"].seen("enable")
    bench.recorder.assert_still_since(0)


def test_a_stop_while_lower_starts_keeps_the_hold(bench: Bench) -> None:
    adapter = bench.connected()
    assert adapter.move_joints([1.0, 0.5, 0, 0.5, 0, 0, 0], 1.0) is True
    adapter.emergency_stop()
    adapter.disconnect()
    assert adapter.exit_effect == "hold"
    _stop_once_inside_ready(adapter)
    assert adapter.lower_to_rest() is False
    assert all(bench.arms["can0"].enabled()) and limp_since(bench.recorder, 0) == []
    assert adapter.exit_effect == "hold"


def test_a_release_during_lower_ends_it_at_once_and_claims_no_hold(bench: Bench,
                                                                   caplog: pytest.LogCaptureFixture) -> None:
    adapter = bench.connected()
    assert adapter.move_joints([1.0, 0.5, 0, 0.5, 0, 0, 0], 1.0) is True
    adapter.emergency_stop()
    adapter.disconnect()
    caplog.clear()
    out: dict[str, Any] = {}
    began = time.monotonic()
    lower = threading.Thread(target=lambda: out.setdefault("lowered", adapter.lower_to_rest()))
    with caplog.at_level(logging.WARNING):
        lower.start()
        time.sleep(0.3)
        adapter.release()
        lower.join(5.0)
    assert out["lowered"] is False
    assert time.monotonic() - began < 3.0, "the lowering waited on a released arm"
    assert not any(bench.arms["can0"].enabled())
    assert adapter.exit_effect == "release"
    assert "holds where it is" not in caplog.text and "holds there" not in caplog.text
    assert "its motors were turned off" in caplog.text


def test_the_gripper_closes_with_its_current_cap(bench: Bench) -> None:
    adapter = bench.connected()
    arm = bench.arms["can0"]
    assert adapter.gripper_open() is True
    assert adapter.gripper_get_width() == pytest.approx(1.0, abs=0.01)
    arm.gripper_block = -0.3                    # a soft object
    assert adapter.gripper_close(5.0) is True
    posforce = arm.seen("posforce")
    assert {(speed, current) for *_, speed, current in posforce} == {(5000, 2222)}
    assert adapter.gripper_get_width() == pytest.approx(0.3 / 0.7854, abs=0.01)
    with pytest.raises(ValueError, match="opens fully only"):
        adapter.gripper_open(0.03)


def test_move_to_pose_reaches_a_pose_of_the_urdf(bench: Bench) -> None:
    adapter = bench.connected()
    chain, base = openarm.kinematics("right")
    goal = [0.3, 0.4, 0.1, 0.8, 0.1, 0.2, 0.0]
    tip = chain.fk(goal)[:3, 3] - base
    assert adapter.move_to_pose(tuple(tip), None, 0.2) is True
    position, _ = adapter.get_end_effector_pose()
    assert position == pytest.approx(tip, abs=openarm.POSE_TOLERANCE_M + 0.02)
    with pytest.raises(ValueError, match="past its reach"):
        adapter.move_to_pose((0.6, 0.0, 0.0))


def test_a_left_arm_is_checked_against_the_left_limits_through_load_adapter(monkeypatch: pytest.MonkeyPatch,
                                                                         switch_env: Any) -> None:
    switch_env(MONOROBOT_SIM_ONLY=None)
    bench = Bench(monkeypatch)
    try:
        left = load_adapter("enactic_openarm", channel="can0", side="left")
        bench.built.append(left)
        assert left.connect() is True
        with pytest.raises(SafetyViolation, match="Joint 1 "):
            left.move_joints([0.0, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0])        # right-only: joint 2 above 0.157 rad
        assert left.move_joints([0.0, -0.3, 0.0, 0.0, 0.0, 0.0, 0.0], 1.0) is True
        right = load_adapter("enactic_openarm", channel="can0")
        with pytest.raises(SafetyViolation, match="Joint 1 "):
            right.move_joints([0.0, -0.3, 0.0, 0.0, 0.0, 0.0, 0.0])
    finally:
        bench.close()


def test_the_pair_moves_both_arms_and_one_stop_holds_both(pair: Bench) -> None:
    adapter = pair.connected(OpenArmBimanualAdapter)
    left_target = [0.2, -0.3, 0.2, 0.5, 0.2, 0.2, 0.2]
    assert adapter.move_joints(left_target + TARGET, 1.0) is True
    assert adapter.get_joint_positions() == pytest.approx(left_target + TARGET, abs=openarm.REACHED_RAD)
    assert pair.arms["can1"].positions()[1] == pytest.approx(-0.3, abs=openarm.REACHED_RAD), "the left arm is on can1"
    with pytest.raises(ValueError, match="use get_left_arm"):
        adapter.move_to_pose((0.1, 0.0, -0.3))
    out: dict[str, Any] = {}
    view = adapter.get_right_arm()
    mover = threading.Thread(target=lambda: out.setdefault("moved", view.move_joints([1.0] + [0.0] * 6, 1.0)))
    mover.start()
    time.sleep(0.3)
    adapter.emergency_stop()
    mover.join(2.0)
    assert out["moved"] is False
    assert adapter.get_left_arm().move_joints(left_target, 1.0) is False
    adapter.disconnect()
    assert adapter.exit_effect == "hold"
    assert all(pair.arms["can0"].enabled()) and all(pair.arms["can1"].enabled())
    assert limp_since(pair.recorder, 0) == []
    assert adapter.lower_to_rest() is True
    assert not any(pair.arms["can0"].enabled()) and not any(pair.arms["can1"].enabled())


def test_the_pair_s_end_moves_both_to_rest(pair: Bench) -> None:
    adapter = pair.connected(OpenArmBimanualAdapter)
    assert adapter.get_left_arm().move_joints([0.2, -0.3, 0.2, 0.5, 0.2, 0.2, 0.2], 1.0) is True
    adapter.disconnect()
    assert adapter.exit_effect == "rest"
    assert not any(pair.arms["can1"].enabled())
    assert not pair.arms["can0"].seen("enable"), "the right arm was never on, so it is only closed"
    assert pair.arms["can1"].positions()[:7] == pytest.approx(list(openarm.REST_RAD), abs=openarm.REACHED_RAD)


def test_the_pair_needs_two_channels(pair: Bench) -> None:
    with pytest.raises(ValueError, match="must differ"):
        OpenArmBimanualAdapter(right_channel="can0", left_channel="can0")
    with pytest.raises(ValueError, match="eight numbers"):
        OpenArmBimanualAdapter(right_channel="can0", left_channel="can1", left_offsets=[0.0] * 7)


def test_an_arm_view_crosses_the_process_line_as_its_joints(pair: Bench) -> None:
    adapter = pair.connected(OpenArmBimanualAdapter)
    dumped = adapter.get_left_arm().model_dump()
    assert dumped["side"] == "left" and dumped["joint_positions"] == pytest.approx([0.0] * 7, abs=1e-3)


POSE_WORDS = ("move_to_pose moves one arm: use get_left_arm() or get_right_arm(), in the driver's own process only "
              "(with isolate: true, the default, those two give an app each arm's side and joint positions, so it has "
              "no call for one arm alone)")


@pytest.mark.parametrize("cls", [OpenArmBimanualAdapter, OpenArmV1BimanualAdapter])
def test_the_pairs_own_move_to_pose_names_one_arm_and_says_where_its_calls_work(pair: Bench, cls: type) -> None:
    adapter = cls(right_channel="can0", left_channel="can1")
    pair.built.append(adapter)
    assert adapter.connect() is True
    mark = pair.recorder.mark()
    with pytest.raises(ValueError) as refused:
        adapter.move_to_pose((0.1, 0.0, -0.3))
    assert str(refused.value) == POSE_WORDS
    pair.recorder.assert_still_since(mark)


@pytest.mark.parametrize("slug", ["enactic_openarm_bimanual", "enactic_openarm_v1_bimanual"])
def test_what_the_pose_words_say_of_an_isolated_app_holds(pair: Bench, slug: str) -> None:
    assert RobotConfig(type=slug).isolate is True
    adapter = openarm.ADAPTERS[slug](right_channel="can0", left_channel="can1")
    pair.built.append(adapter)
    assert adapter.connect() is True
    for side, view in (("left", adapter.get_left_arm()), ("right", adapter.get_right_arm())):
        answer = decode_response(encode_response(Response(id=1, ok=True, result=view))).result
        assert answer == {"side": side, "joint_positions": pytest.approx(view.get_joint_positions())}
        assert not hasattr(answer, "move_to_pose")


def test_the_followers_carry_the_hold_that_needs_the_process() -> None:
    for cls in (OpenArmAdapter, OpenArmBimanualAdapter):
        assert issubclass(cls, HoldsAtStop) and cls.HOLD_NEEDS_THE_PROCESS is True
        assert callable(cls.lower_to_rest) and callable(cls.release)
    for cls in (OpenArmLeaderAdapter, OpenArmBimanualLeaderAdapter):
        assert not issubclass(cls, HoldsAtStop)


def test_a_leader_reads_and_never_turns_a_motor_on(bench: Bench) -> None:
    leader = bench.connected(OpenArmLeaderAdapter, offsets=[0.1] + [0.0] * 7)
    assert leader.get_joint_positions() == pytest.approx([-0.1] + [0.0] * 6, abs=1e-3)
    assert leader.torque_mode is TorqueMode.OFF
    for call in (lambda: leader.move_joints(TARGET), leader.move_to_home, leader.gripper_open,
                 leader.gripper_close, lambda: leader.move_to_pose((0.1, 0.0, -0.3))):
        with pytest.raises(UnsupportedTorqueModeError):
            call()
    with pytest.raises(UnsupportedTorqueModeError):
        leader.set_torque_mode(TorqueMode.HOLD)
    leader.emergency_stop()
    leader.disconnect()
    arm = bench.arms["can0"]
    assert not arm.seen("enable") and not arm.seen("disable") and not arm.seen("mit") and not arm.seen("write")
    bench.recorder.assert_still_since(0)


@pytest.mark.parametrize("cls", [OpenArmLeaderAdapter, OpenArmBimanualLeaderAdapter])
def test_a_leader_with_a_motor_on_is_refused(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
                                            cls: type) -> None:
    arms = {"can0": FakeDamiaoArm(), "can1": FakeDamiaoArm()}
    arms["can0"].motors[2].enabled = True
    bench = Bench(monkeypatch, **arms)
    try:
        leader = bench.make(cls)
        with caplog.at_level(logging.ERROR):
            assert leader.connect() is False
        assert "a motor of this leader is on. Support the arm, then switch its power off and on." in caplog.text
        assert not any(arm.seen("disable") for arm in arms.values()), "a disable would drop the arm"
    finally:
        bench.close()


@pytest.mark.parametrize("cls", [OpenArmAdapter, OpenArmBimanualAdapter])
def test_a_follower_with_a_motor_already_on_is_refused(monkeypatch: pytest.MonkeyPatch,
                                                      caplog: pytest.LogCaptureFixture, cls: type) -> None:
    # Another driver may still hold this arm: a second one must not fight it on the same bus.
    arms = {"can0": FakeDamiaoArm(), "can1": FakeDamiaoArm()}
    for motor in arms["can0"].motors:
        motor.enabled = True
    bench = Bench(monkeypatch, **arms)
    try:
        adapter = bench.make(cls)
        with caplog.at_level(logging.ERROR):
            assert adapter.connect() is False
        assert openarm.FOLLOWER_ON_WORDS in caplog.text
        with pytest.raises(RuntimeError, match="not connected"):
            adapter.move_joints([0.0] * (7 if cls is OpenArmAdapter else 14), 1.0)
        time.sleep(0.1)
        for arm in arms.values():
            assert not arm.seen("enable") and not arm.seen("mit") and not arm.seen("disable") and not arm.seen("write")
    finally:
        bench.close()


def test_a_follower_held_by_another_driver_names_it(bench: Bench, caplog: pytest.LogCaptureFixture) -> None:
    from monorobot.hal.hold import HoldRecord, write_hold_record

    holder = os.getppid()       # a live process that is not this one
    write_hold_record(HoldRecord(pid=holder, robot="enactic_openarm", cmd="tcp://127.0.0.1:5999", tel=None,
                                 run_id=None, since_ms=1_791_800_000_000))
    for motor in bench.arms["can0"].motors:
        motor.enabled = True
    adapter = bench.make()
    with caplog.at_level(logging.ERROR):
        assert adapter.connect() is False
    assert (f"enactic_openarm is still held by its driver (process {holder}): lower it or release it first "
            f"(monorobot robot lower enactic_openarm)") in caplog.text
    arm = bench.arms["can0"]
    assert not arm.seen("enable") and not arm.seen("mit") and not arm.seen("disable")


def test_a_reconnect_after_this_driver_turned_the_motors_on_holds_them(bench: Bench) -> None:
    adapter = bench.connected()
    assert adapter.move_joints(TARGET, 1.0) is True
    adapter._close_arms()                       # the bus dropped; the motors stay on
    assert adapter.connect() is True
    assert adapter.move_joints([0.0] * 7, 1.0) is True


def test_the_pair_of_leaders_reads_left_then_right(pair: Bench) -> None:
    pair.arms["can1"].motors[0].position = 0.4
    leader = pair.connected(OpenArmBimanualLeaderAdapter)
    joints = leader.get_joint_positions()
    assert len(joints) == 14 and joints[0] == pytest.approx(0.4, abs=1e-3) and joints[7] == pytest.approx(0.0, abs=1e-3)
    assert len(leader.get_gripper_positions()) == 2


def test_an_mit_frame_the_driver_sends_is_the_maker_s_layout(bench: Bench) -> None:
    adapter = bench.connected()
    assert adapter.move_joints(TARGET, 1.0) is True
    sent = [s for s in bench.recorder.sent if s.what == "0x1"]
    data = bytes(sent[-1].args[0])
    assert data == mit_bytes(0, decode_mit(0, data)[0], openarm.KP[0], openarm.KD[0])
    assert decode_mit(0, data)[0] == pytest.approx(TARGET[0], abs=1e-3)
    assert math.isclose(decode_mit(0, data)[2], 70.0, abs_tol=0.2)

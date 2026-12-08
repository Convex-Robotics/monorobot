"""The G1 EDU (29 and 23 joints) and R1 EDU drivers on the fake Unitree SDK."""

from __future__ import annotations

import ast
import json
import logging
import math
import platform
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from monorobot.hal.adapters.unitree_humanoid import G1Adapter, G1Adapter23, R1Adapter
from monorobot.hal.adapters.unitree_humanoid import adapter as humanoid
from monorobot.hal.adapters.unitree_humanoid.adapter import UnitreeHumanoid
from monorobot.hal.base import LeggedHumanoidRobot
from monorobot.hal.safety import SafetyMonitor, SafetyViolation
from monorobot.hal.supervisor import serialize_adapter_kwargs
from tests.robots.fake_unitree_humanoid import RELEASED, FakeUnitreeHumanoid, limp, quick
from tests.robots.limits import ONE_DEGREE, assert_limits_equal_urdf

pytestmark = pytest.mark.unit

DESCRIPTION = Path(humanoid.__file__).parent / "description"
SDK_COPY = Path(humanoid.__file__).parents[1] / "unitree_sdk" / "unitree_sdk2py"
ALL = [G1Adapter, G1Adapter23, R1Adapter]
# What each class's fake plays by default: (robot, mode_machine, FSM id).
PLAYS = {G1Adapter: ("g1", 5, 500), G1Adapter23: ("g1", 4, 500), R1Adapter: ("r1", 0, 811)}
ACTION_GESTURES = sorted(name for name, (kind, _) in humanoid.G1_GESTURES.items() if kind == "action")


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    found = _Clock()
    monkeypatch.setattr(humanoid, "_monotonic", found)
    return found


def _fake(monkeypatch: pytest.MonkeyPatch, cls: type[UnitreeHumanoid] = G1Adapter, **plays: int) -> FakeUnitreeHumanoid:
    robot, mode_machine, fsm_id = PLAYS[cls]
    found = FakeUnitreeHumanoid(robot=robot, **{"mode_machine": mode_machine, "fsm_id": fsm_id, **plays})
    found.install(monkeypatch)
    quick(monkeypatch)
    return found


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeUnitreeHumanoid]:
    found = _fake(monkeypatch)
    yield found
    found.release()


def _connected(cls: type[UnitreeHumanoid] = G1Adapter, **settings: object) -> UnitreeHumanoid:
    adapter = cls(**{"host": "127.0.0.1", **settings})
    assert adapter.connect() is True
    return adapter


@pytest.fixture
def g1(fake: FakeUnitreeHumanoid) -> Iterator[UnitreeHumanoid]:
    adapter = _connected()
    yield adapter
    adapter.disconnect()


def _wait_for(test, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if test():
            return
        time.sleep(0.005)
    raise AssertionError("it did not happen in time")


def _velocities(fake: FakeUnitreeHumanoid, channel: str = "sdk:loco") -> list[tuple]:
    return [args for what, args in fake.calls(channel) if what == "SetVelocity"]


@pytest.mark.parametrize("cls", ALL)
def test_a_host_is_needed(cls: type) -> None:
    with pytest.raises(TypeError):
        cls()
    assert cls(host="192.168.123.164").host == "192.168.123.164"


@pytest.mark.parametrize("settings", [
    {"host": ""}, {"host": " "}, {"host": None}, {"host": 5}, {"host": "h", "interface": ""},
    {"host": "h", "dds_domain": -1}, {"host": "h", "dds_domain": 233}, {"host": "h", "dds_domain": True},
])
def test_bad_settings_are_refused(settings: dict) -> None:
    with pytest.raises(ValueError):
        G1Adapter(**settings)


def test_the_defaults_cross_the_process_line() -> None:
    serialize_adapter_kwargs({"host": "192.168.123.164", "interface": None, "dds_domain": 0})


def test_with_a_host_dds_starts_on_this_computer_s_address_toward_it(fake: FakeUnitreeHumanoid) -> None:
    adapter = _connected()
    assert fake.inits == [{"id": 0, "interface": None, "address": "127.0.0.1"}]
    adapter.disconnect()


def test_an_interface_is_used_instead_when_given(fake: FakeUnitreeHumanoid) -> None:
    adapter = _connected(interface="en7", dds_domain=77)
    assert fake.inits == [{"id": 77, "interface": "en7", "address": None}]
    adapter.disconnect()


def test_the_module_imports_without_cyclonedds() -> None:
    tree = ast.parse(Path(humanoid.__file__).read_text(encoding="utf-8"))
    top = [node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))]
    assert not [n for n in top if "unitree_sdk" in (getattr(n, "module", "") or "") or "cyclonedds" in ast.dump(n)]


@pytest.mark.parametrize("cls", ALL)
def test_each_is_a_walking_humanoid_with_no_arm_move(cls: type) -> None:
    assert issubclass(cls, LeggedHumanoidRobot)
    for name in ("move_joints", "move_to_pose", "send_low_cmd", "damp", "sit", "stand"):
        assert not hasattr(cls, name), name
    assert "main_arm" not in cls.CAPABILITIES


@pytest.mark.parametrize("cls", ALL)
def test_connect_moves_nothing_and_reads_the_state(monkeypatch: pytest.MonkeyPatch, cls: type,
                                                   caplog: pytest.LogCaptureFixture) -> None:
    fake = _fake(monkeypatch, cls)
    with caplog.at_level(logging.INFO, logger=humanoid.__name__):
        adapter = _connected(cls)
    fake.recorder.assert_still_since(0)
    assert fake.forbidden == []
    assert f"mode_machine {PLAYS[cls][1]}" in caplog.text and f"FSM {PLAYS[cls][2]}" in caplog.text
    assert adapter.get_state()["walking_allowed"] is True
    adapter.disconnect()
    fake.release()


def test_connect_opens_a_walking_client_an_arm_client_and_a_quick_stop_client(fake: FakeUnitreeHumanoid,
                                                                               g1: UnitreeHumanoid) -> None:
    # The walking stop, the taught motion client, then the arm stop; the others keep the SDK's own 1.0 s.
    assert fake.timeouts == [humanoid.STOP_TIMEOUT_S, humanoid.TAUGHT_CALL_S, humanoid.STOP_TIMEOUT_S]
    channels = {s.channel for s in fake.recorder.sent if s.what == "Init"}
    assert channels == {"sdk:loco", "sdk:stop", "sdk:arm", "sdk:arm-stop"}


def test_the_r1_has_no_arm_client_and_reads_its_fsm_through_api_7001(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _fake(monkeypatch, R1Adapter)
    adapter = _connected(R1Adapter)
    assert "sdk:arm" not in {s.channel for s in fake.recorder.sent}
    assert ("_Call", (7001, "{}")) in fake.calls("sdk:loco")
    assert "GetFsmId" not in fake.names("sdk:loco")
    assert adapter.get_state() == {"fsm_id": 811, "fsm_mode": None, "walking_allowed": True, "battery_pct": None}
    adapter.disconnect()
    fake.release()


def test_the_g1_reads_its_fsm_mode_through_api_7002(fake: FakeUnitreeHumanoid, g1: UnitreeHumanoid) -> None:
    assert ("_Call", (7002, "{}")) in fake.calls("sdk:loco")
    assert "GetFsmId" in fake.names("sdk:loco")
    assert g1.get_state()["fsm_mode"] == 0


@pytest.mark.parametrize(("cls", "mode"), [
    *[(G1Adapter, mode) for mode in sorted(humanoid.G1_29_MODES)],
    *[(G1Adapter23, mode) for mode in sorted(humanoid.G1_23_MODES)],
])
def test_connect_takes_each_build_of_its_slug(monkeypatch: pytest.MonkeyPatch, cls: type, mode: int) -> None:
    fake = _fake(monkeypatch, cls, mode_machine=mode)
    _connected(cls).disconnect()
    fake.release()


@pytest.mark.parametrize(("cls", "mode", "words"), [
    *[(G1Adapter, mode, "this is a G1 with 23 joints: use the type G1 EDU 23-DoF")
      for mode in sorted(humanoid.G1_23_MODES)],
    *[(G1Adapter23, mode, "this is a G1 with 29 joints: use the type G1 EDU 29-DoF")
      for mode in sorted(humanoid.G1_29_MODES)],
    (G1Adapter, 23, "is a G1+, which this driver does not drive"),
    (G1Adapter23, 23, "is a G1+, which this driver does not drive"),
    (G1Adapter, 9, "is not a G1 build this driver knows"),
    (G1Adapter, 2, "is not a G1 build this driver knows"),
    (G1Adapter23, 1, "is not a G1 build this driver knows"),
])
def test_connect_refuses_another_build_in_words(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
                                                cls: type, mode: int, words: str) -> None:
    fake = _fake(monkeypatch, cls, mode_machine=mode)
    adapter = cls(host="127.0.0.1")
    with caplog.at_level(logging.ERROR):
        assert adapter.connect() is False
    assert words in caplog.text and f"mode_machine {mode}" in caplog.text
    assert adapter.is_connected() is False
    fake.recorder.assert_still_since(0)
    fake.release()


def test_the_build_sets_are_the_maker_s_table() -> None:
    # robots/g1_description/README.md:11-28 of the maker's unitree_ros at 725b59b (the up-to-date rows).
    assert humanoid.G1_29_MODES == {5, 6, 11, 12, 13, 14, 15, 16, 18}
    assert humanoid.G1_23_MODES == {4, 10}
    assert humanoid.G1_PLUS_MODE == 23


def test_the_r1_logs_its_mode_machine_and_refuses_none(monkeypatch: pytest.MonkeyPatch,
                                                       caplog: pytest.LogCaptureFixture) -> None:
    fake = _fake(monkeypatch, R1Adapter, mode_machine=42)
    with caplog.at_level(logging.INFO, logger=humanoid.__name__):
        _connected(R1Adapter).disconnect()
    assert "mode_machine 42" in caplog.text
    fake.release()


def test_connect_fails_when_nothing_comes(fake: FakeUnitreeHumanoid, monkeypatch: pytest.MonkeyPatch,
                                          caplog: pytest.LogCaptureFixture) -> None:
    fake.silent = True
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    adapter = G1Adapter(host="127.0.0.1")
    with caplog.at_level(logging.ERROR):
        assert adapter.connect() is False
    assert adapter.is_connected() is False
    assert "System Settings, Privacy and Security, Local Network" in caplog.text


def test_connect_fails_when_dds_does_not_start(fake: FakeUnitreeHumanoid) -> None:
    fake.init_ok = False
    assert G1Adapter(host="127.0.0.1").connect() is False


def test_connect_fails_when_the_walking_service_does_not_answer(fake: FakeUnitreeHumanoid,
                                                               caplog: pytest.LogCaptureFixture) -> None:
    fake.fsm_code = 3104
    with caplog.at_level(logging.ERROR):
        assert G1Adapter(host="127.0.0.1").connect() is False
    assert "no answer in time (code 3104)" in caplog.text
    assert fake.names("sdk:loco").count("GetFsmId") == humanoid.FSM_ASKS


def test_connect_without_the_sdk_says_which_extra(monkeypatch: pytest.MonkeyPatch,
                                                  caplog: pytest.LogCaptureFixture) -> None:
    def missing(robot: str) -> None:
        raise ImportError("No module named 'cyclonedds'")

    monkeypatch.setattr(humanoid, "_import_sdk", missing)
    with caplog.at_level(logging.ERROR):
        assert G1Adapter(host="127.0.0.1").connect() is False
    assert "unitree_humanoid extra" in caplog.text and "Python 3.12 and 3.13" in caplog.text


def test_move_base_sends_one_set_velocity_of_one_tick(fake: FakeUnitreeHumanoid, g1: UnitreeHumanoid) -> None:
    g1.move_base(0.2, -0.1, 0.3)
    assert _velocities(fake) == [(0.2, -0.1, 0.3, 1.0)]


def test_no_tick_is_longer_than_one_second(fake: FakeUnitreeHumanoid, g1: UnitreeHumanoid) -> None:
    g1.move_base(0.2, 0.0, 0.0)
    assert g1.navigate_to(0.1, 0.0) is True
    g1._do_walk(0.1, 0.0, 0.0, 864000.0)        # even a driver call asking for more
    durations = [args[3] for args in _velocities(fake)] + [args[3] for args in _velocities(fake, "sdk:stop")]
    assert durations and max(durations) <= 1.0


def test_navigate_to_walks_straight_and_ends_with_a_stop(fake: FakeUnitreeHumanoid, g1: UnitreeHumanoid) -> None:
    assert g1.navigate_to(0.15, 0.0, 1.0) is True              # theta ignored
    speed = 0.6 * 0.5
    walks = _velocities(fake)
    assert walks and all(args[:3] == pytest.approx((speed, 0.0, 0.0)) for args in walks)
    fake.wait_stop()
    assert _velocities(fake, "sdk:stop")[-1] == (0.0, 0.0, 0.0, 1.0)


@pytest.mark.parametrize(("cls", "fsm_id", "fsm_mode"), [
    (G1Adapter, 1, 0), (G1Adapter, 0, 0), (G1Adapter, 3, 0), (G1Adapter, 702, 0), (G1Adapter, 802, 0),
    (G1Adapter, 801, 1), (G1Adapter, 801, 2), (G1Adapter23, 4, 0), (R1Adapter, 500, 0), (R1Adapter, 4, 0),
])
def test_walking_and_gestures_are_refused_outside_the_fsm_set(monkeypatch: pytest.MonkeyPatch,
                                                              caplog: pytest.LogCaptureFixture,
                                                              cls: type, fsm_id: int, fsm_mode: int) -> None:
    fake = _fake(monkeypatch, cls, fsm_id=fsm_id, fsm_mode=fsm_mode)
    adapter = _connected(cls)
    mark = fake.recorder.mark()
    with caplog.at_level(logging.WARNING):
        with pytest.raises(RuntimeError, match="not in a state"):
            adapter.move_base(0.1, 0.0, 0.0)
        with pytest.raises(RuntimeError, match="not in a state"):
            adapter.navigate_to(0.5, 0.0)
        with pytest.raises(RuntimeError, match="not in a state"):
            adapter.gesture("wave")
    fake.recorder.assert_still_since(mark)
    assert f"FSM {fsm_id}" in caplog.text
    assert adapter.get_state()["walking_allowed"] is False
    adapter.disconnect()
    fake.release()


@pytest.mark.parametrize(("cls", "fsm_id", "fsm_mode"), [
    (G1Adapter, 500, 7), (G1Adapter, 501, 1), (G1Adapter, 801, 0), (G1Adapter, 801, 3), (G1Adapter23, 501, 0),
    (R1Adapter, 811, 0),
])
def test_walking_is_taken_in_the_fsm_set(monkeypatch: pytest.MonkeyPatch, cls: type, fsm_id: int,
                                         fsm_mode: int) -> None:
    fake = _fake(monkeypatch, cls, fsm_id=fsm_id, fsm_mode=fsm_mode)
    adapter = _connected(cls)
    adapter.move_base(0.1, 0.0, 0.0)
    assert _velocities(fake) == [(0.1, 0.0, 0.0, 1.0)]
    adapter.disconnect()
    fake.release()


def test_the_fsm_is_read_again_once_a_second_old(fake: FakeUnitreeHumanoid, clock: _Clock) -> None:
    adapter = _connected()
    reads = fake.names("sdk:loco").count("GetFsmId")
    adapter.move_base(0.1, 0.0, 0.0)
    assert fake.names("sdk:loco").count("GetFsmId") == reads
    fake.fsm_id = 1                                                 # damped with the remote
    clock.now += humanoid.FSM_FRESH_S + 0.1
    with pytest.raises(RuntimeError, match="not in a state"):
        adapter.move_base(0.1, 0.0, 0.0)
    assert fake.names("sdk:loco").count("GetFsmId") == reads + 1
    assert len(_velocities(fake)) == 1
    adapter.disconnect()


def test_an_fsm_that_cannot_be_read_sends_nothing(fake: FakeUnitreeHumanoid, clock: _Clock) -> None:
    adapter = _connected()
    fake.fsm_code = 3104
    clock.now += humanoid.FSM_FRESH_S + 0.1
    with pytest.raises(RuntimeError, match="not in a state"):
        adapter.move_base(0.1, 0.0, 0.0)
    assert _velocities(fake) == []
    adapter.disconnect()


@pytest.mark.parametrize(("code", "words"), [
    (3102, "could not send"), (3104, "no answer in time"), (7301, "walking state not available"),
    (7302, "the robot is not in a state that walks"),
])
def test_a_refused_walk_raises_with_the_code_in_words(fake: FakeUnitreeHumanoid, g1: UnitreeHumanoid, code: int,
                                                     words: str) -> None:
    fake.codes["SetVelocity"] = code
    with pytest.raises(RuntimeError, match=f"{words} \\(code {code}\\)"):
        g1.move_base(0.1, 0.0, 0.0)


def test_a_walk_with_no_answer_in_time_during_a_stop_is_followed_by_another_stop(
        fake: FakeUnitreeHumanoid, g1: UnitreeHumanoid) -> None:
    # A walk whose answer did not come in time may still reach the robot after the stop thread's zero, which goes
    # out through another client: the walk call must end with one more stop even though it raised.
    real = fake.answer_call

    def stop_while_walking(channel: str, name: str, args: tuple) -> object:
        if channel == "sdk:loco" and name == "SetVelocity" and any(args[:3]):
            g1.emergency_stop()
            fake.wait_stop()
            return 3104
        return real(channel, name, args)

    fake.answer_call = stop_while_walking
    with pytest.raises(RuntimeError, match="no answer in time"):
        g1.move_base(0.1, 0.0, 0.0)
    fake.wait_stop(2)
    assert _velocities(fake, "sdk:stop") == [(0.0, 0.0, 0.0, 1.0)] * 2


@pytest.mark.parametrize(("code", "words"), [
    (0, "done"), (3102, "could not send"), (3104, "no answer in time"), (7301, "walking state not available"),
    (7302, "the robot is not in a state that walks"), (7303, "unknown task"),
    (7400, "another program drives the arms"),
    (7401, "the arms are holding a gesture: lower them with the maker's remote, or run the owner's checklist with "
           "--release"),
    (7402, "unknown gesture"), (7404, "the robot is not in a state that plays gestures"), (1234, "code 1234"),
    (None, "raised instead of answering"),
])
def test_each_code_in_words(code: int | None, words: str) -> None:
    assert words in humanoid.code_words(code)


def test_the_walk_pairs_are_the_preview_numbers() -> None:
    assert G1Adapter.CAPABILITIES["walk"] == G1Adapter23.CAPABILITIES["walk"] == {
        "vx": [-0.3, 0.5], "vy": [-0.3, 0.3], "vyaw": [-0.6, 0.6], "navigate_m": [0.05, 3.0]}
    assert R1Adapter.CAPABILITIES["walk"] == {
        "vx": [-0.2, 0.3], "vy": [-0.2, 0.2], "vyaw": [-0.5, 0.5], "navigate_m": [0.05, 2.0]}
    assert (G1Adapter.CAPABILITIES["max_base_speed_m_s"], G1Adapter.CAPABILITIES["max_vyaw_rad_s"]) == (0.5, 0.6)
    assert (R1Adapter.CAPABILITIES["max_base_speed_m_s"], R1Adapter.CAPABILITIES["max_vyaw_rad_s"]) == (0.3, 0.5)


def test_past_a_walk_pair_nothing_is_sent(fake: FakeUnitreeHumanoid, g1: UnitreeHumanoid) -> None:
    mark = fake.recorder.mark()
    for args in ((0.51, 0.0, 0.0), (0.0, -0.31, 0.0), (0.0, 0.0, 0.61)):
        with pytest.raises(SafetyViolation):
            g1.move_base(*args)
    with pytest.raises(SafetyViolation):
        g1.navigate_to(3.1, 0.0)
    fake.recorder.assert_still_since(mark)


def test_the_fake_raises_on_every_sdk_helper(fake: FakeUnitreeHumanoid, g1: UnitreeHumanoid) -> None:
    for name in ("Damp", "Start", "Sit", "StopMove", "HighStand", "Move", "WaveHand"):
        with pytest.raises(AssertionError, match="helper"):
            getattr(g1._loco, name)()
    assert fake.forbidden == ["Damp", "Start", "Sit", "StopMove", "HighStand", "Move", "WaveHand"]


@pytest.mark.parametrize("cls", ALL)
def test_a_whole_session_calls_no_helper_and_nothing_limp(monkeypatch: pytest.MonkeyPatch, cls: type) -> None:
    fake = _fake(monkeypatch, cls)
    adapter = _connected(cls)
    adapter.move_base(0.1, 0.0, 0.1)
    adapter.stop_base()
    assert adapter.navigate_to(0.1, 0.0) is True
    for name in adapter.CAPABILITIES["extras"]["gestures"]:
        assert adapter.gesture(name) is True
    adapter.emergency_stop()
    fake.wait_stop(2)
    adapter._stop_and_latch()
    adapter.disconnect()
    assert fake.forbidden == []
    assert not [s for s in fake.recorder.sent if limp(s.channel, s.what, s.args, s.kwargs)]
    sent = {s.what for s in fake.recorder.sent}
    assert sent <= {"Init", "SetTimeout", "GetFsmId", "_Call", "SetVelocity", "SetTaskId", "ExecuteAction"}
    fake.release()


def test_the_driver_names_no_sdk_helper_and_no_mode_change() -> None:
    text = Path(humanoid.__file__).read_text(encoding="utf-8")
    tree = ast.parse(text)
    called = {node.args[1].value for node in ast.walk(tree)
              if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "_call"
              and len(node.args) > 1 and isinstance(node.args[1], ast.Constant)}
    assert called == {"SetVelocity", "SetTaskId", "ExecuteAction"}
    attributes = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    for name in ("Damp", "ZeroTorque", "SetFsmId", "SetStandHeight", "SwitchToUserCtrl", "SwitchToInternalCtrl",
                 "StopMove", "Move", "WaveHand", "ShakeHand", "HighStand", "Start", "Sit"):
        assert name not in attributes, name
    for topic in ("rt/arm_sdk", "rt/lowcmd", "rt/dex3", "rt/hand_sdk", "ChannelPublisher"):
        assert topic not in text, topic


def test_a_stop_sends_a_zero_velocity_on_the_stop_client(fake: FakeUnitreeHumanoid, g1: UnitreeHumanoid) -> None:
    g1.move_base(0.2, 0.0, 0.0)
    mark = fake.recorder.mark()
    g1.emergency_stop()
    fake.wait_stop()
    assert [(s.what, s.args) for s in fake.recorder.since(mark)] == [("SetVelocity", (0.0, 0.0, 0.0, 1.0))]
    assert fake.recorder.since(mark)[0].channel == "sdk:stop"
    fake.recorder.assert_still_since(mark)


def test_the_stop_returns_within_50_ms_when_the_robot_never_answers(fake: FakeUnitreeHumanoid, g1: UnitreeHumanoid,
                                                                     caplog: pytest.LogCaptureFixture) -> None:
    fake.stop_hangs = True
    with caplog.at_level(logging.ERROR):
        start = time.monotonic()
        g1.emergency_stop()
        assert time.monotonic() - start < 0.05
        fake.release()                       # the robot's answer: none in time, twice
        _wait_for(lambda: "use the maker's remote now" in caplog.text)
    assert len(_velocities(fake, "sdk:stop")) == 2


def test_a_stop_that_fails_once_is_sent_again(fake: FakeUnitreeHumanoid, g1: UnitreeHumanoid,
                                              caplog: pytest.LogCaptureFixture) -> None:
    fake.stop_codes = [3104]
    with caplog.at_level(logging.WARNING):
        g1.emergency_stop()
        fake.wait_stop(2)
        _wait_for(lambda: "stays standing" in caplog.text)
    assert "use the maker's remote" not in caplog.text


def test_two_stops_in_a_row_each_end_with_a_zero_velocity(fake: FakeUnitreeHumanoid, g1: UnitreeHumanoid) -> None:
    g1.emergency_stop()
    fake.wait_stop()
    g1.move_base(0.1, 0.0, 0.0)
    g1.emergency_stop()
    fake.wait_stop(2)
    last = [s for s in fake.recorder.sent if s.what == "SetVelocity"][-1]
    assert (last.channel, last.args) == ("sdk:stop", (0.0, 0.0, 0.0, 1.0))
    assert len(_velocities(fake, "sdk:stop")) == 2


def test_a_stop_ends_a_walk_to_a_point(fake: FakeUnitreeHumanoid, g1: UnitreeHumanoid) -> None:
    out: dict[str, object] = {}
    thread = threading.Thread(target=lambda: out.setdefault("ok", g1.navigate_to(2.0, 0.0)), daemon=True)
    thread.start()
    _wait_for(lambda: _velocities(fake))
    g1.emergency_stop()
    thread.join(2.0)
    assert out == {"ok": False}
    fake.wait_stop()


def test_a_stop_before_connect_and_after_disconnect_sends_nothing(fake: FakeUnitreeHumanoid) -> None:
    adapter = G1Adapter(host="127.0.0.1")
    adapter.emergency_stop()
    assert adapter.connect() is True
    adapter.disconnect()
    mark = fake.recorder.mark()
    adapter.emergency_stop()
    time.sleep(0.05)
    assert fake.recorder.since(mark) == []


def test_once_latched_nothing_moves_and_connect_is_refused(fake: FakeUnitreeHumanoid, g1: UnitreeHumanoid) -> None:
    g1._stop_and_latch()
    fake.wait_stop()
    mark = fake.recorder.mark()
    g1.move_base(0.1, 0.0, 0.0)
    assert g1.navigate_to(0.5, 0.0) is False
    assert g1.gesture("wave") is False
    fake.recorder.assert_still_since(mark)
    g1.disconnect()
    assert g1.connect() is False


def test_disconnect_stops_walking_and_sends_nothing_else(fake: FakeUnitreeHumanoid) -> None:
    adapter = _connected()
    adapter.move_base(0.1, 0.0, 0.0)
    mark = fake.recorder.mark()
    adapter.disconnect()
    assert [(s.channel, s.what, s.args) for s in fake.recorder.since(mark)] == [
        ("sdk:stop", "SetVelocity", (0.0, 0.0, 0.0, 1.0))]
    assert adapter.is_connected() is False


def test_disconnect_during_a_walk_to_a_point_ends_it_and_sends_the_last_word(fake: FakeUnitreeHumanoid) -> None:
    adapter = _connected()
    out: dict[str, object] = {}
    walked_again = threading.Event()
    first_zero: list[int] = []
    real = fake.answer_call

    def watch(channel: str, name: str, args: tuple) -> object:
        if name == "SetVelocity" and channel == "sdk:loco" and any(args[:3]) and first_zero:
            walked_again.set()
        if name == "SetVelocity" and channel == "sdk:stop" and not first_zero:
            first_zero.append(len(fake.recorder.sent))
            walked_again.wait(1.0)        # time for the walk's next tick, if it is still going
        return real(channel, name, args)

    fake.answer_call = watch
    thread = threading.Thread(target=lambda: out.setdefault("ok", adapter.navigate_to(2.0, 0.0)), daemon=True)
    thread.start()
    _wait_for(lambda: _velocities(fake))
    adapter.disconnect()
    thread.join(3.0)
    assert out == {"ok": False}
    assert not walked_again.is_set()
    walks = [s for s in fake.recorder.sent if s.what == "SetVelocity" and any(s.args[:3])]
    zeros = [s for s in fake.recorder.sent if s.what == "SetVelocity" and not any(s.args[:3])]
    assert zeros and fake.recorder.sent.index(walks[-1]) < fake.recorder.sent.index(zeros[0])
    last = [s for s in fake.recorder.sent if s.what == "SetVelocity"][-1]
    assert (last.channel, last.args) == ("sdk:stop", (0.0, 0.0, 0.0, 1.0))
    assert adapter.is_connected() is False


def test_the_r1_plays_only_wave() -> None:
    assert R1Adapter.CAPABILITIES["extras"]["gestures"] == ["wave"]
    assert R1Adapter.GESTURES == {"wave": ("task", 0)}


def test_the_g1_gestures_are_the_maker_s_actions_and_never_wave_and_turn() -> None:
    tree = ast.parse((SDK_COPY / "g1" / "arm" / "g1_arm_action_client.py").read_text(encoding="utf-8"))
    (table,) = [node.value for node in tree.body if isinstance(node, ast.Assign)
                and getattr(node.targets[0], "id", "") == "action_map"]
    maker = {key.value.replace(" ", "_").replace("-", "_"): value.value
             for key, value in zip(table.keys, table.values, strict=True)}
    assert maker.pop("release_arm") == humanoid.RELEASE_ARMS
    ours = {name: number for name, (kind, number) in humanoid.G1_GESTURES.items() if kind == "action"}
    assert ours == maker
    assert humanoid.G1_GESTURES["wave"] == ("task", 0)
    assert ("task", 1) not in humanoid.G1_GESTURES.values()
    assert G1Adapter.CAPABILITIES["extras"]["gestures"] == G1Adapter23.CAPABILITIES["extras"]["gestures"] \
        == list(humanoid.G1_GESTURES)


def test_wave_is_task_zero_with_no_release(fake: FakeUnitreeHumanoid, g1: UnitreeHumanoid) -> None:
    mark = fake.recorder.mark()
    assert g1.gesture("wave") is True
    assert fake.calls("sdk:loco")[-1] == ("SetTaskId", (0,))
    assert [s for s in fake.recorder.since(mark) if s.channel.startswith("sdk:arm")] == []


@pytest.mark.parametrize("name", ACTION_GESTURES)
def test_the_release_follows_each_arm_gesture(fake: FakeUnitreeHumanoid, g1: UnitreeHumanoid, name: str) -> None:
    assert g1.gesture(name) is True
    number = humanoid.G1_GESTURES[name][1]
    assert [args for what, args in fake.calls("sdk:arm") if what == "ExecuteAction"] == [(number,), (99,)]
    assert g1._held is None


def test_a_stop_during_a_gesture_sends_no_release_and_says_the_arms_hold_it(
        fake: FakeUnitreeHumanoid, g1: UnitreeHumanoid, monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture) -> None:
    monkeypatch.setattr(humanoid, "GESTURE_S", 5.0)
    out: dict[str, object] = {}
    with caplog.at_level(logging.WARNING):
        thread = threading.Thread(target=lambda: out.setdefault("ok", g1.gesture("hands_up")), daemon=True)
        thread.start()
        _wait_for(lambda: fake.names("sdk:arm"))
        g1.emergency_stop()
        thread.join(2.0)
        assert out == {"ok": False}
        assert "the arms are still holding hands_up" in caplog.text
        caplog.clear()
        g1.disconnect()
        assert "hands_up still" in caplog.text and "--release" in caplog.text
    assert [args for what, args in fake.calls("sdk:arm") if what == "ExecuteAction"] == [(15,)]


def test_a_held_gesture_is_said_at_each_stop(fake: FakeUnitreeHumanoid, g1: UnitreeHumanoid,
                                             caplog: pytest.LogCaptureFixture) -> None:
    g1._held = "clap"
    with caplog.at_level(logging.WARNING):
        g1.emergency_stop()
        _wait_for(lambda: "the arms are still holding clap" in caplog.text)


def test_code_7401_is_said_in_words(fake: FakeUnitreeHumanoid, g1: UnitreeHumanoid) -> None:
    fake.codes["ExecuteAction"] = 7401
    with pytest.raises(RuntimeError, match="the arms are holding a gesture: lower them with the maker's remote, or "
                                           "run the owner's checklist with --release"):
        g1.gesture("clap")
    fake.codes["SetTaskId"] = 7401
    with pytest.raises(RuntimeError, match="the arms are holding a gesture"):
        g1.gesture("wave")


def test_a_failed_release_says_the_arms_still_hold_it(fake: FakeUnitreeHumanoid, g1: UnitreeHumanoid,
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    real = fake.answer_call

    def release_fails(channel: str, name: str, args: tuple) -> object:
        return 3104 if name == "ExecuteAction" and args == (99,) else real(channel, name, args)

    monkeypatch.setattr(fake, "answer_call", release_fails)
    with pytest.raises(RuntimeError, match="still holding heart"):
        g1.gesture("heart")
    assert g1._held == "heart"


def test_an_unknown_gesture_is_refused_and_sends_nothing(fake: FakeUnitreeHumanoid, g1: UnitreeHumanoid) -> None:
    mark = fake.recorder.mark()
    with pytest.raises(ValueError, match="Unknown gesture"):
        g1.gesture("wave_and_turn")
    fake.recorder.assert_still_since(mark)


TAUGHT_LIST = ["bow", {"name": "dance", "id": 100}, {"name": "clap", "id": 17}, "hands up", "", 5, "x" * 65, "bow",
               {"name": "two\nlines"}, {"id": 100}]


def _taught(monkeypatch: pytest.MonkeyPatch, action_list: object = None, **plays: int) -> FakeUnitreeHumanoid:
    fake = _fake(monkeypatch, **plays)
    fake.action_list = ["bow", "say \"hi\" \\ now"] if action_list is None else action_list
    return fake


def _custom(fake: FakeUnitreeHumanoid, api: int, channel: str = "sdk:arm") -> list[str]:
    return [args[1] for what, args in fake.calls(channel) if what == "_Call" and args[0] == api]


def _sent_since(fake: FakeUnitreeHumanoid, mark: int) -> list[tuple[str, str, tuple]]:
    return [(s.channel, s.what, s.args) for s in fake.recorder.since(mark)]


def _playing(adapter: UnitreeHumanoid, name: str) -> tuple[threading.Thread, dict[str, object]]:
    out: dict[str, object] = {}
    thread = threading.Thread(target=lambda: out.setdefault("ok", adapter.gesture(name)), daemon=True)
    thread.start()
    return thread, out


def test_taught_names_come_only_from_the_robot_s_list(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _taught(monkeypatch, TAUGHT_LIST)
    adapter = _connected()
    assert adapter.gestures() == list(humanoid.G1_GESTURES) + ["taught/bow", "taught/dance"]
    assert ("_Call", (7107, "{}")) in fake.calls("sdk:arm")
    fake.recorder.assert_still_since(0)
    adapter.disconnect()
    assert adapter.gestures() == list(humanoid.G1_GESTURES)
    fake.release()


def test_taught_names_are_this_robot_s_and_never_the_type_s(monkeypatch: pytest.MonkeyPatch) -> None:
    from monorobot import robot_types

    before = (robot_types.export_text(), [dict(c.CAPABILITIES) for c in ALL])
    fake = _taught(monkeypatch)
    adapter = _connected()
    other = G1Adapter(host="127.0.0.1")
    assert "taught/bow" in adapter.gestures() and "taught/bow" not in other.gestures()
    assert G1Adapter.CAPABILITIES["extras"]["gestures"] == list(humanoid.G1_GESTURES)
    assert (robot_types.export_text(), [dict(c.CAPABILITIES) for c in ALL]) == before
    adapter.disconnect()
    fake.release()


@pytest.mark.parametrize(("answer", "names"), [
    (["a", "b"], ["a", "b"]),
    ({"data": ["a"]}, ["a"]),
    ({"data": '[{"name": "a", "id": 100}, {"name": "hug", "id": 19}]'}, ["a"]),
    ('[" a ", "a", "release arm", "shake_hand"]', ["a"]),
    ([{"name": "a", "id": True}], ["a"]),
    ([], []),
    ("", None),
    ("not json", None),
    ({"actions": ["a"]}, None),
    (None, None),
    (7, None),
])
def test_the_list_is_read_in_the_shapes_it_may_come_in(answer: object, names: list[str] | None) -> None:
    assert humanoid.taught_names(answer) == names


def test_at_most_so_many_taught_names_are_kept() -> None:
    many = [f"m{i}" for i in range(humanoid.TAUGHT_MAX + 5)]
    assert humanoid.taught_names(many) == many[:humanoid.TAUGHT_MAX]


@pytest.mark.parametrize(("code", "action_list"), [(3104, ["bow"]), (0, {"other": ["bow"]})])
def test_a_list_that_fails_or_is_not_read_offers_no_taught_motion(monkeypatch: pytest.MonkeyPatch,
                                                                  caplog: pytest.LogCaptureFixture, code: int,
                                                                  action_list: object) -> None:
    fake = _taught(monkeypatch, action_list)
    fake.codes["GetActionList"] = code
    with caplog.at_level(logging.WARNING):
        adapter = _connected()
    assert adapter.gestures() == list(humanoid.G1_GESTURES)
    assert "none are offered" in caplog.text or "no taught motion is offered" in caplog.text
    adapter.disconnect()
    fake.release()


def test_a_taught_motion_is_played_by_its_name_and_ends_with_the_arm_state(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _taught(monkeypatch)
    fake.taught_s = 0.3
    adapter = _connected()
    started = time.monotonic()
    assert adapter.gesture("taught/bow") is True
    assert time.monotonic() - started >= 0.25          # it waited for the arm state to name another action
    assert _custom(fake, 7108) == ['{"action_name": "bow"}']
    assert adapter._taught_playing is None
    assert not [s for s in fake.recorder.sent if s.channel == "sdk:arm" and s.what == "ExecuteAction"]
    adapter.disconnect()
    assert _custom(fake, 7113, "sdk:arm-stop") == []
    fake.release()


def test_the_body_is_valid_json_for_a_name_with_a_quote(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _taught(monkeypatch)
    adapter = _connected()
    name = 'say "hi" \\ now'
    assert adapter.gesture(f"taught/{name}") is True
    (body,) = _custom(fake, 7108)
    assert json.loads(body) == {"action_name": name}
    adapter.disconnect()
    fake.release()


def test_an_unknown_taught_name_is_refused_and_sends_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _taught(monkeypatch)
    adapter = _connected()
    mark = fake.recorder.mark()
    for name in ("taught/nope", "taught/", "taught/clap", "bow", "taught/BOW"):
        with pytest.raises(ValueError, match="taught/bow"):
            adapter.gesture(name)
    assert fake.recorder.since(mark) == []
    adapter.disconnect()
    fake.release()


@pytest.mark.parametrize(("fsm_id", "fsm_mode"), [(1, 0), (3, 0), (801, 1), (802, 0)])
def test_a_taught_motion_has_the_gestures_state_gate(monkeypatch: pytest.MonkeyPatch, fsm_id: int,
                                                     fsm_mode: int) -> None:
    fake = _taught(monkeypatch, fsm_id=fsm_id, fsm_mode=fsm_mode)
    adapter = _connected()
    mark = fake.recorder.mark()
    with pytest.raises(RuntimeError, match="not in a state"):
        adapter.gesture("taught/bow")
    assert _custom(fake, 7108) == []
    fake.recorder.assert_still_since(mark)
    adapter.disconnect()
    fake.release()


@pytest.mark.parametrize(("fsm_id", "fsm_mode"), [(500, 0), (501, 2), (801, 0), (801, 3)])
def test_a_taught_motion_is_taken_where_gestures_are(monkeypatch: pytest.MonkeyPatch, fsm_id: int,
                                                     fsm_mode: int) -> None:
    fake = _taught(monkeypatch, fsm_id=fsm_id, fsm_mode=fsm_mode)
    adapter = _connected()
    assert adapter.gesture("taught/bow") is True
    adapter.disconnect()
    fake.release()


def test_the_robot_s_own_state_refusal_is_said_in_words(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _taught(monkeypatch)
    fake.codes["ExecuteCustomAction"] = 7404
    adapter = _connected()
    with pytest.raises(RuntimeError, match=r"refused: the robot is not in a state that plays gestures \(code 7404\)"):
        adapter.gesture("taught/bow")
    assert adapter._taught_playing is None
    mark = fake.recorder.mark()
    adapter.emergency_stop()
    fake.wait_stop()
    assert [what for _, what, _ in _sent_since(fake, mark)] == ["SetVelocity"]
    adapter.disconnect()
    fake.release()


def test_no_answer_in_time_sends_a_stop_since_the_motion_may_have_started(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _taught(monkeypatch)
    fake.codes["ExecuteCustomAction"] = 3104
    adapter = _connected()
    with pytest.raises(RuntimeError, match="it may have started, so a stop was sent"):
        adapter.gesture("taught/bow")
    fake.wait_stop()
    assert _custom(fake, 7113, "sdk:arm-stop") == [""]
    adapter.disconnect()
    fake.release()


def test_a_stop_sends_stop_custom_action_then_the_walking_stop(monkeypatch: pytest.MonkeyPatch,
                                                              caplog: pytest.LogCaptureFixture) -> None:
    fake = _taught(monkeypatch)
    fake.taught_s = None                                # it plays until stopped
    adapter = _connected()
    thread, out = _playing(adapter, "taught/bow")
    _wait_for(lambda: _custom(fake, 7108))
    mark = fake.recorder.mark()
    with caplog.at_level(logging.WARNING):
        adapter.emergency_stop()
        thread.join(2.0)
        fake.wait_stop()
    assert out == {"ok": False}
    assert _sent_since(fake, mark) == [("sdk:arm-stop", "_Call", (7113, "")),
                                       ("sdk:stop", "SetVelocity", (0.0, 0.0, 0.0, 1.0))]
    assert "the arms may move back to their resting pose" in caplog.text
    assert adapter._taught_playing is None
    mark = fake.recorder.mark()
    adapter.emergency_stop()                            # nothing plays now: only the walking stop
    fake.wait_stop(2)
    assert [what for _, what, _ in _sent_since(fake, mark)] == ["SetVelocity"]
    adapter.disconnect()
    fake.release()


def test_a_stop_custom_action_that_fails_is_sent_again_and_the_walking_stop_still_goes(
        monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    fake = _taught(monkeypatch)
    fake.taught_s = None
    fake.codes["StopCustomAction"] = 3104
    adapter = _connected()
    thread, _ = _playing(adapter, "taught/bow")
    _wait_for(lambda: _custom(fake, 7108))
    with caplog.at_level(logging.ERROR):
        adapter.emergency_stop()
        fake.wait_stop()
        thread.join(2.0)
    assert _custom(fake, 7113, "sdk:arm-stop") == ["", ""]
    assert "use the maker's remote now" in caplog.text
    adapter.disconnect()
    fake.release()


def test_disconnect_during_a_taught_motion_stops_it_then_stops_walking(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _taught(monkeypatch)
    fake.taught_s = None
    adapter = _connected()
    thread, out = _playing(adapter, "taught/bow")
    _wait_for(lambda: _custom(fake, 7108))
    mark = fake.recorder.mark()
    adapter.disconnect()
    thread.join(2.0)
    assert out == {"ok": False}
    assert _sent_since(fake, mark) == [("sdk:arm-stop", "_Call", (7113, "")),
                                       ("sdk:stop", "SetVelocity", (0.0, 0.0, 0.0, 1.0))]
    fake.release()


def test_a_taught_motion_the_arm_state_never_names_counts_as_done_when_answered(
        monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    fake = _taught(monkeypatch)
    fake.arm_state_silent = True
    monkeypatch.setattr(humanoid, "TAUGHT_SEEN_S", 0.1)
    adapter = _connected()
    with caplog.at_level(logging.INFO):
        assert adapter.gesture("taught/bow") is True
    assert "never named taught motion 'bow'" in caplog.text
    adapter.disconnect()
    fake.release()


def test_a_taught_motion_still_named_at_its_time_stays_marked_for_the_next_stop(
        monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _taught(monkeypatch)
    fake.taught_s = None
    monkeypatch.setattr(humanoid, "TAUGHT_S", 0.2)
    adapter = _connected()
    assert adapter.gesture("taught/bow") is True
    assert adapter._taught_playing == "bow"
    adapter.emergency_stop()
    fake.wait_stop()
    assert _custom(fake, 7113, "sdk:arm-stop") == [""]
    adapter.disconnect()
    fake.release()


def _slow_taught_call(fake: FakeUnitreeHumanoid, seconds: float) -> None:
    """The taught motion's call answers ``seconds`` late; the motion starts only as it answers."""
    answer = fake.answer_call

    def late(channel: str, name: str, args: tuple) -> object:
        if name == "ExecuteCustomAction":
            time.sleep(seconds)
        return answer(channel, name, args)

    fake.answer_call = late  # type: ignore[method-assign]


@pytest.mark.parametrize("stop", ["emergency_stop", "stop_base"])
def test_a_stop_while_the_taught_call_waits_stops_the_motion_again_once_it_starts(
        monkeypatch: pytest.MonkeyPatch, stop: str) -> None:
    fake = _taught(monkeypatch)
    fake.taught_s = None
    _slow_taught_call(fake, 0.4)
    adapter = _connected()
    thread, out = _playing(adapter, "taught/bow")
    _wait_for(lambda: _custom(fake, 7108))
    time.sleep(0.05)
    getattr(adapter, stop)()
    _wait_for(lambda: len(_custom(fake, 7113, "sdk:arm-stop")) == 1)   # the robot may take it before the motion
    thread.join(3.0)
    _wait_for(lambda: len(_custom(fake, 7113, "sdk:arm-stop")) == 2)   # and once more after the motion started
    assert out == {"ok": False}
    assert fake.arm_state == RELEASED
    assert adapter._taught_playing is None
    adapter.disconnect()
    fake.release()


def test_disconnect_waits_for_a_taught_call_longer_than_a_move_and_then_stops_the_motion(
        monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _taught(monkeypatch)
    fake.taught_s = None
    monkeypatch.setattr(humanoid, "MOVE_END_S", 0.2)
    _slow_taught_call(fake, 0.6)
    adapter = _connected()
    thread, out = _playing(adapter, "taught/bow")
    _wait_for(lambda: _custom(fake, 7108))
    mark = fake.recorder.mark()
    adapter.disconnect()
    thread.join(3.0)
    assert out == {"ok": False}
    assert not adapter.is_connected()
    assert fake.arm_state == RELEASED
    sent = [channel for channel, _, _ in _sent_since(fake, mark)]
    last_stop = max(i for i, channel in enumerate(sent) if channel == "sdk:arm-stop")
    assert "sdk:stop" in sent[last_stop:]
    fake.release()


def test_a_stop_after_a_taught_motion_the_arm_state_never_named_still_stops_it(
        monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _taught(monkeypatch)
    fake.taught_s = None
    fake.arm_state_silent = True
    monkeypatch.setattr(humanoid, "TAUGHT_SEEN_S", 0.1)
    adapter = _connected()
    assert adapter.gesture("taught/bow") is True
    adapter.stop_base()
    fake.wait_stop()
    assert _custom(fake, 7113, "sdk:arm-stop") == [""]
    assert fake.arm_state == RELEASED
    adapter.disconnect()
    fake.release()


def test_an_unnamed_taught_motion_is_no_longer_stopped_once_its_time_is_up(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _taught(monkeypatch)
    fake.arm_state_silent = True
    monkeypatch.setattr(humanoid, "TAUGHT_SEEN_S", 0.05)
    monkeypatch.setattr(humanoid, "TAUGHT_S", 0.2)
    adapter = _connected()
    assert adapter.gesture("taught/bow") is True
    time.sleep(0.25)
    adapter.emergency_stop()
    fake.wait_stop()
    assert _custom(fake, 7113, "sdk:arm-stop") == []
    assert adapter._taught_playing is None
    adapter.disconnect()
    fake.release()


def test_the_driver_registers_7108_and_7113_itself_and_the_sdk_copy_has_neither() -> None:
    text = (SDK_COPY / "g1" / "arm" / "g1_arm_action_api.py").read_text(encoding="utf-8")
    assert "7108" not in text and "7113" not in text
    assert (humanoid.API_EXECUTE_CUSTOM_ACTION, humanoid.API_STOP_CUSTOM_ACTION) == (7108, 7113)


def test_the_r1_has_no_taught_motions(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _fake(monkeypatch, R1Adapter)
    fake.action_list = ["bow"]
    adapter = _connected(R1Adapter)
    assert adapter.gestures() == ["wave"]
    with pytest.raises(ValueError, match="Unknown gesture"):
        adapter.gesture("taught/bow")
    assert not {s.channel for s in fake.recorder.sent} & {"sdk:arm", "sdk:arm-stop"}
    adapter.disconnect()
    fake.release()


def test_the_held_words_say_the_robot_lowers_the_arms_by_itself() -> None:
    assert "the robot lowers them by itself within 20 seconds, so the arms may move with no app running" \
        in humanoid.HELD_WORDS


@pytest.mark.parametrize(("cls", "left", "right"), [
    (G1Adapter, range(15, 22), range(22, 29)),
    (G1Adapter23, range(15, 20), range(22, 27)),
    (R1Adapter, range(15, 20), range(22, 27)),
])
def test_telemetry_reads_each_arm_from_its_slots(monkeypatch: pytest.MonkeyPatch, cls: type, left: range,
                                                 right: range) -> None:
    fake = _fake(monkeypatch, cls)
    adapter = _connected(cls)
    frame = adapter.get_telemetry()
    assert frame.joints == pytest.approx([0.001 * i for i in [*left, *right]])
    assert adapter.get_left_arm().get_joint_positions() == pytest.approx([0.001 * i for i in left])
    assert adapter.get_right_arm().get_joint_positions() == pytest.approx([0.001 * i for i in right])
    assert frame.imu == pytest.approx([0.01, -0.02, 0.3])
    assert frame.robot == cls.SLUG and frame.base_velocity is None and frame.battery_pct is None
    assert frame.extra["fsm_id"] == PLAYS[cls][2] and frame.extra["mode_machine"] == PLAYS[cls][1]
    adapter.disconnect()
    fake.release()


def test_joints_read_zero_before_the_first_state() -> None:
    assert G1Adapter(host="127.0.0.1").get_joint_positions() == [0.0] * 14
    assert R1Adapter(host="127.0.0.1").get_state() == {"fsm_id": None, "fsm_mode": None, "walking_allowed": False,
                                                        "battery_pct": None}


URDFS = {G1Adapter: "g1_29dof_joints.urdf", G1Adapter23: "g1_23dof_joints.urdf", R1Adapter: "r1_joints.urdf"}


def _arm_names(cls: type, side: str) -> list[str]:
    joints = humanoid.G1_ARM_JOINTS if cls is G1Adapter else humanoid.FIVE_ARM_JOINTS
    return [f"{name}_joint" for name in joints if name.startswith(side)]


@pytest.mark.parametrize("cls", ALL)
@pytest.mark.parametrize("side", ["left", "right"])
def test_each_arm_s_limits_equal_the_maker_s_urdf(cls: type, side: str) -> None:
    assert cls.URDF == URDFS[cls]
    assert_limits_equal_urdf(cls.CAPABILITIES["arms"][side], DESCRIPTION / URDFS[cls], _arm_names(cls, side))


@pytest.mark.parametrize("cls", ALL)
def test_the_robot_limits_are_the_left_arm_then_the_right(cls: type) -> None:
    arms = cls.CAPABILITIES["arms"]
    for key in ("joint_limits_lo", "joint_limits_hi"):
        assert cls.CAPABILITIES[key] == arms["left"][key] + arms["right"][key]


def test_the_left_arm_limits_are_the_maker_s_numbers() -> None:
    # As written in the maker's URDFs at 725b59b (robots/g1_description/g1_29dof_rev_1_0.urdf,
    # g1_23dof_rev_1_0.urdf and robots/r1_description/R1.urdf), the left arm; the right mirrors the shoulder roll.
    g1 = [(-3.0892, 2.6704), (-1.5882, 2.2515), (-2.618, 2.618), (-1.0472, 2.0944), (-1.972222054, 1.972222054)]
    wrists = [(-1.614429558, 1.614429558)] * 2
    r1 = [(-3.1416, 2.0944), (-0.22689, 2.4784), (-1.9199, 1.9199), (-0.97564, 2.1852), (-1.9199, 1.9199)]
    for cls, limits in ((G1Adapter, g1 + wrists), (G1Adapter23, g1), (R1Adapter, r1)):
        left = cls.CAPABILITIES["arms"]["left"]
        assert list(zip(left["joint_limits_lo"], left["joint_limits_hi"], strict=True)) == limits, cls.SLUG
    assert G1Adapter.CAPABILITIES["arms"]["right"]["joint_limits_lo"][1] == -2.2515
    assert R1Adapter.CAPABILITIES["arms"]["right"]["joint_limits_hi"][1] == 0.2268


@pytest.mark.parametrize(("cls", "upstream"), [
    (G1Adapter, "robots/g1_description/g1_29dof_rev_1_0.urdf"),
    (G1Adapter23, "robots/g1_description/g1_23dof_rev_1_0.urdf"),
    (R1Adapter, "robots/r1_description/R1.urdf"),
])
def test_each_row_is_a_preview_that_names_its_limits_source(cls: type, upstream: str) -> None:
    from monorobot.detect.types import ROBOT_TYPES

    row = ROBOT_TYPES[cls.SLUG]
    assert row.preview is True and row.tested_against and row.kind == "humanoid"
    assert "725b59b6de39a26c425632120c89f23c49a36f1e" in row.limits_source and upstream in row.limits_source
    assert upstream in (DESCRIPTION / "SOURCE.txt").read_text(encoding="utf-8")
    assert list(row.joints) == [name for name in (humanoid.G1_ARM_JOINTS if cls is G1Adapter
                                                  else humanoid.FIVE_ARM_JOINTS)]
    assert row.stop_effect == "stops" and row.extra == "unitree_humanoid"


@pytest.mark.parametrize("cls", ALL)
@pytest.mark.parametrize("side", ["left", "right"])
def test_one_degree_past_each_arm_bound_is_refused_by_that_arm_s_monitor(cls: type, side: str) -> None:
    monitor = SafetyMonitor.for_adapter(cls).for_arm(side)
    arm = cls.CAPABILITIES["arms"][side]
    lo, hi = arm["joint_limits_lo"], arm["joint_limits_hi"]
    middle = [(a + b) / 2 for a, b in zip(lo, hi, strict=True)]
    monitor.validate("move_joints", {"joints": middle})
    for i in range(len(middle)):
        for past in (lo[i] - ONE_DEGREE, hi[i] + ONE_DEGREE):
            target = list(middle)
            target[i] = past
            with pytest.raises(SafetyViolation, match=f"Joint {i}"):
                monitor.validate("move_joints", {"joints": target})


def test_the_description_keeps_the_maker_s_licence_and_no_meshes() -> None:
    assert (DESCRIPTION / "LICENSE").read_text(encoding="utf-8").startswith("BSD 3-Clause License")
    source = (DESCRIPTION / "SOURCE.txt").read_text(encoding="utf-8")
    assert "725b59b6de39a26c425632120c89f23c49a36f1e" in source
    for urdf in URDFS.values():
        text = (DESCRIPTION / urdf).read_text(encoding="utf-8")
        assert urdf in source and "<mesh" not in text and "<inertial" not in text


def test_every_limit_is_finite_and_inside_pi() -> None:
    for cls in ALL:
        for value in cls.CAPABILITIES["joint_limits_lo"] + cls.CAPABILITIES["joint_limits_hi"]:
            assert math.isfinite(value) and abs(value) <= math.pi + 1e-4


@pytest.mark.parametrize(("cls", "fsm_id", "words"), [
    (G1Adapter, 702, "FSM 702 (lie to stand)"), (G1Adapter, 706, "FSM 706 (squat and stand)"),
    (G1Adapter, 500, "FSM 500 (started)"), (G1Adapter, 3, "FSM 3 (sitting)"), (G1Adapter23, 1, "FSM 1 (damped)"),
    (R1Adapter, 701, "FSM 701 (lie to stand)"), (R1Adapter, 702, "FSM 702 (stand to lie)"),
    (R1Adapter, 811, "FSM 811 (started)"), (R1Adapter, 4, "FSM 4 (stance)"),
    (G1Adapter, 4, "FSM 4"), (R1Adapter, 3, "FSM 3"),
])
def test_each_robot_names_its_fsm_ids_as_its_maker_does(cls: type, fsm_id: int, words: str) -> None:
    assert cls(host="127.0.0.1").fsm_words(fsm_id) == words


@pytest.mark.parametrize(("robot", "table"), [("g1", humanoid.G1_FSM_WORDS), ("r1", humanoid.R1_FSM_WORDS)])
def test_the_fsm_tables_hold_each_id_the_maker_s_helpers_set(robot: str, table: dict[int, str]) -> None:
    source = (SDK_COPY / robot / "loco" / f"{robot}_loco_client.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    named = {node.args[0].value for node in ast.walk(tree) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Attribute) and node.func.attr == "SetFsmId"
             and node.args and isinstance(node.args[0], ast.Constant)}
    assert named == set(table)


def test_the_g1_row_says_the_stop_in_the_fixed_words() -> None:
    words = ("Hold the maker's remote during every run. The app's Stop stops walking and keeps the robot standing. "
             "To make it go limp, use the remote's damping (L2+B): a standing robot falls when damped.")
    robots = Path(__file__).resolve().parents[2] / "docs" / "robots.md"
    row = next(line for line in robots.read_text(encoding="utf-8").splitlines() if "`unitree_g1_29dof`" in line)
    assert words in row
    assert words in " ".join((humanoid.__doc__ or "").split())

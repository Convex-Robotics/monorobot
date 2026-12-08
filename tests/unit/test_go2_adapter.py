"""The Go2 EDU and Go2-W drivers on the fake Unitree SDK of ``tests/robots/fake_unitree.py`` (no SDK or robot)."""

from __future__ import annotations

import logging
import platform
import threading
import time
import xml.etree.ElementTree as ElementTree
from collections.abc import Iterator
from pathlib import Path

import pytest

from monorobot.hal.adapters.unitree_go2 import adapter as go2
from monorobot.hal.adapters.unitree_go2.adapter import Go2Adapter, Go2WAdapter
from monorobot.hal.protocol import TelemetryFrame
from monorobot.hal.safety import RobotCapabilities, SafetyMonitor, SafetyViolation
from monorobot.hal.supervisor import serialize_adapter_kwargs
from tests.robots.fake_unitree import FakeUnitree, quick_connect
from tests.robots.limits import assert_each_limit_is_refused, assert_limits_equal_urdf

pytestmark = pytest.mark.unit

DESCRIPTION = Path(go2.__file__).parent / "description"
URDF_JOINTS = [f"{leg}_{part}_joint" for leg in ("FR", "FL", "RR", "RL") for part in ("hip", "thigh", "calf")]
MIDDLE = [(lo + hi) / 2 for lo, hi in go2.GO2_LIMITS]


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeUnitree]:
    found = FakeUnitree().install(monkeypatch)
    quick_connect(monkeypatch)
    yield found
    found.release()


@pytest.fixture
def no_wait(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """The stop's 0.5 s wait, recorded and skipped."""
    waits: list[float] = []
    monkeypatch.setattr(go2, "_wait", lambda event, seconds: waits.append(seconds))
    return waits


def _connected(cls: type[Go2Adapter] = Go2Adapter, **settings: object) -> Go2Adapter:
    adapter = cls(**{"host": "127.0.0.1", "connect_retries": 1, "connect_retry_delay": 0.0, **settings})
    assert adapter.connect() is True
    return adapter


@pytest.fixture
def dog(fake: FakeUnitree) -> Iterator[Go2Adapter]:
    adapter = _connected()
    yield adapter
    adapter.disconnect()


def _finish_stop(adapter: Go2Adapter) -> None:
    thread = adapter._stop_thread
    assert thread is not None
    thread.join(5.0)
    assert not thread.is_alive()


def test_a_host_or_an_interface_is_needed() -> None:
    with pytest.raises(ValueError, match="give the robot's host"):
        Go2Adapter()
    assert Go2Adapter(host="192.168.123.161").host == "192.168.123.161"
    assert Go2Adapter(interface="eth0").interface == "eth0"


@pytest.mark.parametrize("settings", [
    {"host": ""}, {"host": " "}, {"interface": ""}, {"host": 5}, {"host": "h", "connect_retries": 0},
    {"host": "h", "connect_retry_delay": -1.0}, {"host": "h", "dds_domain": -1}, {"host": "h", "dds_domain": 233},
    {"host": "h", "dds_domain": True},
])
def test_bad_settings_are_refused(settings: dict) -> None:
    with pytest.raises(ValueError):
        Go2Adapter(**settings)


def test_the_defaults_cross_the_process_line() -> None:
    serialize_adapter_kwargs({"host": None, "interface": None, "connect_retries": 3, "connect_retry_delay": 2.0,
                              "dds_domain": 0})


def test_with_a_host_dds_starts_on_this_computer_s_address_toward_it(fake: FakeUnitree) -> None:
    adapter = _connected()
    assert fake.inits == [{"id": 0, "interface": None, "address": "127.0.0.1"}]
    adapter.disconnect()


def test_an_interface_wins_over_the_host(fake: FakeUnitree) -> None:
    adapter = _connected(interface="en7", dds_domain=77)
    assert fake.inits == [{"id": 77, "interface": "en7", "address": None}]
    adapter.disconnect()


def test_the_local_address_comes_from_the_route_to_the_host() -> None:
    assert go2.local_address_for("127.0.0.1") == "127.0.0.1"


def _interface(xml: str) -> dict[str, str]:
    root = ElementTree.fromstring(xml)
    assert root.find(".//Tracing") is None, "the config turns tracing on"
    (element,) = root.iter("NetworkInterface")
    return dict(element.attrib)


def test_the_dds_config_names_the_address_or_the_interface_and_traces_nothing() -> None:
    from monorobot.hal.adapters.unitree_sdk.unitree_sdk2py.core import channel_config

    by_address = channel_config.ChannelConfigHasAddress.replace("$__IF_ADDRESS__$", "192.168.123.18")
    assert _interface(by_address) == {"address": "192.168.123.18", "priority": "default", "multicast": "default"}
    by_name = channel_config.ChannelConfigHasInterface.replace("$__IF_NAME__$", "enp2s0")
    assert _interface(by_name) == {"name": "enp2s0", "priority": "default", "multicast": "default"}
    assert "autodetermine" in _interface(channel_config.ChannelConfigAutoDetermine)


def test_connect_opens_a_motion_client_and_a_quick_stop_client(fake: FakeUnitree, dog: Go2Adapter) -> None:
    assert dog.is_connected() is True
    assert fake.timeouts[:2] == [go2.MOTION_TIMEOUT_S, go2.STOP_TIMEOUT_S]
    fake.recorder.assert_still_since(0)


def test_connect_fails_when_nothing_comes(fake: FakeUnitree, monkeypatch: pytest.MonkeyPatch,
                                          caplog: pytest.LogCaptureFixture) -> None:
    fake.silent = True
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    adapter = Go2Adapter(host="127.0.0.1", connect_retries=2, connect_retry_delay=0.0)
    with caplog.at_level(logging.ERROR):
        assert adapter.connect() is False
    assert adapter.is_connected() is False
    assert go2.NOTHING_CAME in caplog.text
    assert "System Settings, Privacy and Security, Local Network" in go2.NOTHING_CAME


def test_connect_fails_when_dds_does_not_start(fake: FakeUnitree) -> None:
    fake.init_ok = False
    assert Go2Adapter(host="127.0.0.1").connect() is False


def test_connect_without_the_sdk_says_which_extra(monkeypatch: pytest.MonkeyPatch,
                                                  caplog: pytest.LogCaptureFixture) -> None:
    def missing() -> None:
        raise ImportError("No module named 'cyclonedds'")

    monkeypatch.setattr(go2, "_import_sdk", missing)
    with caplog.at_level(logging.ERROR):
        assert Go2Adapter(host="127.0.0.1").connect() is False
    assert "unitree_go2 extra" in caplog.text and "Python 3.12 and 3.13" in caplog.text


def test_the_module_imports_without_cyclonedds() -> None:
    import ast

    tree = ast.parse(Path(go2.__file__).read_text(encoding="utf-8"))
    top = [node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))]
    assert not [n for n in top if "unitree_sdk" in (getattr(n, "module", "") or "") or "cyclonedds" in ast.dump(n)]


@pytest.mark.parametrize("cls", [Go2Adapter, Go2WAdapter])
def test_there_is_no_low_level_leg_mode(cls: type) -> None:
    for name in ("send_low_cmd", "activate_low_level", "deactivate_low_level", "_low_cmd_pub", "_crc"):
        assert not hasattr(cls, name), name
    source = Path(go2.__file__).read_text(encoding="utf-8")
    for word in ("rt/lowcmd", "LowCmd", "ReleaseMode", "SelectMode", "POS_STOP_F", "VEL_STOP_F", "crc"):
        assert word not in source, word


@pytest.mark.parametrize("cls", [Go2Adapter, Go2WAdapter])
def test_no_flip_or_jump_is_offered(cls: type) -> None:
    extras = cls.CAPABILITIES["extras"]
    names = [*extras["tricks"], *extras["toggle_tricks"]]
    for word in ("flip", "jump", "pounce", "handstand", "upright", "bound", "cross_step"):
        assert not [n for n in names if word in n], word
    methods = [*cls.TRICKS.values(), *cls.TOGGLE_TRICKS.values()]
    for word in ("Flip", "Jump", "Pounce", "HandStand", "WalkUpright", "FreeBound", "CrossStep"):
        assert not [m for m in methods if word in m], word


def test_the_go2_keeps_its_gentle_tricks_and_toggles() -> None:
    assert sorted(Go2Adapter.TRICKS) == ["dance1", "dance2", "heart", "hello", "scrape", "sit", "stretch"]
    assert sorted(Go2Adapter.TOGGLE_TRICKS) == ["classic_walk", "free_avoid", "pose"]
    assert Go2Adapter.GAITS == {"walk": "StaticWalk", "trot": "TrotRun", "free": "FreeWalk"}
    assert Go2Adapter.CAPABILITIES["extras"] == {
        "gaits": ["free"], "tricks": sorted(Go2Adapter.TRICKS), "toggle_tricks": sorted(Go2Adapter.TOGGLE_TRICKS),
        "sensors": ["front_camera"],
    }


@pytest.mark.parametrize(("cls", "urdf"), [(Go2Adapter, "go2_joints.urdf"), (Go2WAdapter, "go2w_joints.urdf")])
def test_the_limits_equal_the_maker_s_urdf(cls: type, urdf: str) -> None:
    assert_limits_equal_urdf(cls.CAPABILITIES, DESCRIPTION / urdf, URDF_JOINTS)


@pytest.mark.parametrize("cls", [Go2Adapter, Go2WAdapter])
def test_one_degree_past_each_limit_is_refused(cls: type) -> None:
    assert_each_limit_is_refused(cls, MIDDLE)


def test_the_thighs_have_the_signs_of_the_urdf() -> None:
    lo, hi = Go2Adapter.CAPABILITIES["joint_limits_lo"], Go2Adapter.CAPABILITIES["joint_limits_hi"]
    assert (lo[1], hi[1]) == (-1.5708, 3.4907) and (lo[7], hi[7]) == (-0.5236, 4.5379)


def test_the_go2w_wheels_have_no_limits_and_are_not_joints() -> None:
    root = ElementTree.parse(DESCRIPTION / "go2w_joints.urdf").getroot()
    wheels = [j.get("name") for j in root.findall("joint") if j.get("type") == "continuous"]
    assert wheels == ["FL_foot_joint", "FR_foot_joint", "RL_foot_joint", "RR_foot_joint"]
    assert Go2WAdapter.CAPABILITIES["dof"] == 12 and len(Go2WAdapter.CAPABILITIES["joint_limits_lo"]) == 12


def test_the_description_keeps_the_maker_s_licence() -> None:
    assert (DESCRIPTION / "LICENSE").read_text(encoding="utf-8").startswith("BSD 3-Clause License")
    source = (DESCRIPTION / "SOURCE.txt").read_text(encoding="utf-8")
    assert "725b59b6de39a26c425632120c89f23c49a36f1e" in source
    for urdf in ("go2_joints.urdf", "go2w_joints.urdf"):
        assert "<mesh" not in (DESCRIPTION / urdf).read_text(encoding="utf-8")


def test_the_base_speed_cap_holds() -> None:
    monitor = SafetyMonitor(RobotCapabilities.from_dict(Go2Adapter.CAPABILITIES))
    monitor.validate("move_base", {"vx": 1.0, "vy": 0.0, "vyaw": 1.0})
    with pytest.raises(SafetyViolation, match="Base speed"):
        monitor.validate("move_base", {"vx": 3.0, "vy": 3.0, "vyaw": 0.0})


def test_a_stop_sends_stop_move_and_no_damp_when_the_dog_stops(fake: FakeUnitree, dog: Go2Adapter,
                                                              no_wait: list[float]) -> None:
    fake.set_speed(0.4)
    mark = fake.recorder.mark()
    dog.emergency_stop()
    _finish_stop(dog)
    assert [s.what for s in fake.recorder.since(mark)] == ["StopMove"]
    assert no_wait == [go2.STOP_CHECK_S]


@pytest.mark.parametrize("code", [3104, 3102, 3203])
def test_a_stop_damps_when_stop_move_fails(fake: FakeUnitree, dog: Go2Adapter, no_wait: list[float],
                                           code: int) -> None:
    fake.codes["StopMove"] = code
    mark = fake.recorder.mark()
    dog.emergency_stop()
    _finish_stop(dog)
    assert [s.what for s in fake.recorder.since(mark)] == ["StopMove", "Damp"]


def test_a_stop_damps_when_the_dog_still_moves_half_a_second_later(fake: FakeUnitree, dog: Go2Adapter,
                                                                  no_wait: list[float]) -> None:
    fake.coasts = True
    fake.set_speed(0.2)
    mark = fake.recorder.mark()
    dog.emergency_stop()
    _finish_stop(dog)
    assert [s.what for s in fake.recorder.since(mark)] == ["StopMove", "Damp"]
    assert no_wait == [0.5]


def test_a_dog_slower_than_the_bound_is_not_damped(fake: FakeUnitree, dog: Go2Adapter, no_wait: list[float]) -> None:
    fake.coasts = True
    fake.set_speed(0.04)
    mark = fake.recorder.mark()
    dog.emergency_stop()
    _finish_stop(dog)
    assert [s.what for s in fake.recorder.since(mark)] == ["StopMove"]


def test_a_failed_damp_says_to_use_the_remote(fake: FakeUnitree, dog: Go2Adapter, no_wait: list[float],
                                              caplog: pytest.LogCaptureFixture) -> None:
    fake.codes.update(StopMove=3104, Damp=3104)
    with caplog.at_level(logging.ERROR):
        dog._stop_and_latch()
        _finish_stop(dog)
    assert "the dog did not answer the stop: use the maker's remote now" in caplog.text
    assert dog._latched is True
    assert dog.stand() is False


def test_the_stop_returns_at_once_when_the_robot_never_answers(fake: FakeUnitree, dog: Go2Adapter) -> None:
    fake.hang = {"StopMove", "Damp"}
    start = time.monotonic()
    dog.emergency_stop()
    assert time.monotonic() - start < 0.05
    fake.release()
    _finish_stop(dog)


def test_a_command_after_a_plain_stop_is_not_damped(fake: FakeUnitree, dog: Go2Adapter,
                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    def wait(event: threading.Event, seconds: float) -> None:
        dog.move_base(0.3, 0.0, 0.0)            # the app walks again during the stop's check

    monkeypatch.setattr(go2, "_wait", wait)
    fake.coasts = True
    mark = fake.recorder.mark()
    dog.emergency_stop()
    _finish_stop(dog)
    assert [s.what for s in fake.recorder.since(mark)] == ["StopMove", "Move"]


def test_a_move_in_flight_at_the_stop_is_followed_by_another_stop_move(fake: FakeUnitree, dog: Go2Adapter,
                                                                      no_wait: list[float]) -> None:
    fake.hang = {"Move"}
    walker = threading.Thread(target=dog.move_base, args=(0.3, 0.0, 0.0), daemon=True)
    walker.start()
    fake.recorder.wait_for(lambda s: s.what == "Move")
    mark = fake.recorder.mark()
    dog.emergency_stop()
    fake.recorder.wait_for(lambda s: s.what == "StopMove")
    fake.release()
    walker.join(5.0)
    _finish_stop(dog)
    assert [s.what for s in fake.recorder.since(mark)] == ["StopMove", "StopMove"]


def test_two_stops_in_a_row_each_send_stop_move(fake: FakeUnitree, dog: Go2Adapter, no_wait: list[float]) -> None:
    fake.hang = {"StopMove"}
    dog.emergency_stop()
    fake.recorder.wait_for(lambda s: s.what == "StopMove")
    dog.emergency_stop()
    fake.release()
    _finish_stop(dog)
    assert fake.sent().count("StopMove") == 2


def _walk_again_then_stop(dog: Go2Adapter, monkeypatch: pytest.MonkeyPatch, stop) -> None:
    waits: list[float] = []

    def wait(event: threading.Event, seconds: float) -> None:
        waits.append(seconds)
        if len(waits) == 1:
            dog.move_base(0.5, 0.0, 0.0)
            stop()

    monkeypatch.setattr(go2, "_wait", wait)


@pytest.mark.parametrize("latch", [True, False])
def test_a_stop_during_an_earlier_stop_s_check_stops_the_walk_that_came_between(
        fake: FakeUnitree, dog: Go2Adapter, monkeypatch: pytest.MonkeyPatch, latch: bool) -> None:
    _walk_again_then_stop(dog, monkeypatch, dog._stop_and_latch if latch else dog.emergency_stop)
    mark = fake.recorder.mark()
    dog.emergency_stop()
    _finish_stop(dog)
    assert [s.what for s in fake.recorder.since(mark)] == ["StopMove", "Move", "StopMove"]
    assert fake.sport_state.velocity[0] == 0.0
    assert dog._latched is latch


def test_a_second_stop_ends_the_first_stop_s_check_at_once(fake: FakeUnitree, dog: Go2Adapter) -> None:
    dog.emergency_stop()
    fake.recorder.wait_for(lambda s: s.what == "StopMove")
    dog.move_base(0.5, 0.0, 0.0)
    mark = fake.recorder.mark()
    start = time.monotonic()
    dog._stop_and_latch()
    while not fake.recorder.since(mark) and time.monotonic() - start < 2.0:
        time.sleep(0.005)
    assert time.monotonic() - start < go2.STOP_CHECK_S / 2
    assert [s.what for s in fake.recorder.since(mark)] == ["StopMove"]
    _finish_stop(dog)


def test_a_stop_as_the_stop_thread_ends_starts_a_new_one(fake: FakeUnitree, dog: Go2Adapter,
                                                       no_wait: list[float]) -> None:
    dog.emergency_stop()
    _finish_stop(dog)
    dog.move_base(0.5, 0.0, 0.0)
    mark = fake.recorder.mark()
    dog.emergency_stop()
    _finish_stop(dog)
    assert [s.what for s in fake.recorder.since(mark)] == ["StopMove"]


def test_a_stop_ends_a_walk(fake: FakeUnitree, dog: Go2Adapter, no_wait: list[float]) -> None:
    out: dict[str, object] = {}
    walker = threading.Thread(target=lambda: out.setdefault("ok", dog.navigate_to(2.0, 0.0)), daemon=True)
    walker.start()
    fake.recorder.wait_for(lambda s: s.what == "Move")
    dog.emergency_stop()
    walker.join(2.0)
    assert out == {"ok": False}
    _finish_stop(dog)
    mark = fake.recorder.mark()
    time.sleep(0.2)
    fake.recorder.assert_still_since(mark)


def test_after_a_plain_stop_the_dog_can_stand_again(fake: FakeUnitree, dog: Go2Adapter, no_wait: list[float]) -> None:
    dog.emergency_stop()
    _finish_stop(dog)
    assert dog.stand() is True


def test_once_latched_nothing_moves_the_dog_and_connect_is_refused(fake: FakeUnitree, dog: Go2Adapter,
                                                                   no_wait: list[float]) -> None:
    dog._stop_and_latch()
    _finish_stop(dog)
    mark = fake.recorder.mark()
    dog.move_base(0.2, 0.0, 0.0)
    assert dog.navigate_to(1.0, 0.0) is False
    assert dog.stand() is False and dog.sit() is False and dog.recover() is False
    assert dog.set_gait("trot") is False and dog.body_pose(0.0, 0.1, 0.0) is False
    assert dog.trick("hello") is False and dog.toggle_trick("pose", True) is False
    fake.recorder.assert_still_since(mark)
    dog.disconnect()
    assert [s.what for s in fake.recorder.since(mark)] == ["Damp"]
    assert dog.connect() is False


def test_a_stop_before_connect_and_after_disconnect_sends_nothing(fake: FakeUnitree) -> None:
    adapter = Go2Adapter(host="127.0.0.1")
    adapter.emergency_stop()
    assert fake.recorder.sent == []
    assert adapter.connect() is True
    adapter.disconnect()
    mark = fake.recorder.mark()
    adapter.emergency_stop()
    assert fake.recorder.since(mark) == []


def test_disconnect_damps(fake: FakeUnitree, dog: Go2Adapter) -> None:
    mark = fake.recorder.mark()
    dog.disconnect()
    assert [s.what for s in fake.recorder.since(mark)] == ["Damp"]
    assert dog.is_connected() is False


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    found = _Clock()
    monkeypatch.setattr(go2, "_monotonic", found)
    return found


def test_one_move_and_then_nothing_gives_one_stop_move_after_half_a_second(fake: FakeUnitree, clock: _Clock) -> None:
    dog = _connected()
    dog.move_base(0.3, 0.0, 0.0)
    clock.now += 0.49
    assert dog._watchdog_check() is False
    clock.now += 0.01
    dog._watchdog_check()
    clock.now += 2.0
    dog._watchdog_check()
    time.sleep(2 * go2.WATCHDOG_TICK_S)
    assert fake.sent() == ["Move", "StopMove"]
    dog.disconnect()


def test_moves_every_tenth_of_a_second_give_no_stop_move(fake: FakeUnitree, clock: _Clock) -> None:
    dog = _connected()
    for _ in range(20):
        dog.move_base(0.3, 0.0, 0.1)
        clock.now += 0.1
        assert dog._watchdog_check() is False
    assert "StopMove" not in fake.sent()
    dog.disconnect()


def test_a_zero_move_arms_nothing(fake: FakeUnitree, clock: _Clock) -> None:
    dog = _connected()
    dog.move_base(0.0, 0.0, 0.0)
    clock.now += 5.0
    assert dog._watchdog_check() is False
    time.sleep(2 * go2.WATCHDOG_TICK_S)
    assert fake.sent() == ["Move"]
    dog.disconnect()


def test_the_watchdog_runs_on_its_own(fake: FakeUnitree, dog: Go2Adapter) -> None:
    dog.move_base(0.3, 0.0, 0.0)
    fake.recorder.wait_for(lambda s: s.what == "StopMove", timeout=2.0)
    assert fake.sent() == ["Move", "StopMove"]


def test_a_walk_feeds_the_watchdog(fake: FakeUnitree, dog: Go2Adapter) -> None:
    assert dog.navigate_to(0.3, 0.0) is True
    time.sleep(0.7)
    sent = fake.sent()
    assert sent.count("StopMove") == 1 and sent[-1] == "StopMove" and set(sent[:-1]) == {"Move"}


def test_move_base_sends_one_move(fake: FakeUnitree, dog: Go2Adapter) -> None:
    dog.move_base(0.5, 0.1, 0.3)
    (sent,) = [s for s in fake.recorder.sent if s.what == "Move"]
    assert sent.args == (0.5, 0.1, 0.3)


def test_navigate_to_walks_open_loop_at_most_0_3_m_s_and_ignores_theta(fake: FakeUnitree, dog: Go2Adapter) -> None:
    assert dog.navigate_to(0.6, 0.0, theta=1.0) is True
    moves = [s.args for s in fake.recorder.sent if s.what == "Move"]
    assert moves and all(args == pytest.approx((0.3, 0.0, 0.0)) for args in moves)
    assert fake.sent()[-1] == "StopMove"


def test_navigate_to_a_point_already_reached_sends_nothing(fake: FakeUnitree, dog: Go2Adapter) -> None:
    assert dog.navigate_to(0.01, 0.02) is True
    assert fake.sent() == []


def test_stop_base_sends_stop_move(fake: FakeUnitree, dog: Go2Adapter) -> None:
    dog.stop_base()
    assert fake.sent() == ["StopMove"]


@pytest.mark.parametrize(("call", "sent"), [
    (lambda d: d.stand(), "RecoveryStand"), (lambda d: d.recover(), "RecoveryStand"), (lambda d: d.sit(), "StandDown"),
    (lambda d: d.set_gait("walk"), "StaticWalk"), (lambda d: d.set_gait("trot"), "TrotRun"),
    (lambda d: d.set_gait("free"), "FreeWalk"), (lambda d: d.body_pose(0.1, 0.0, 0.0), "Euler"),
    (lambda d: d.trick("hello"), "Hello"), (lambda d: d.trick("dance1"), "Dance1"),
    (lambda d: d.toggle_trick("classic_walk", True), "ClassicWalk"),
])
def test_each_call_sends_its_sport_call(fake: FakeUnitree, dog: Go2Adapter, call, sent: str) -> None:
    assert call(dog) is True
    assert fake.sent() == [sent]


@pytest.mark.parametrize(("code", "ok"), [(0, True), (3104, True), (3203, False), (3102, False)])
def test_a_long_action_that_does_not_answer_in_time_counts_as_accepted(fake: FakeUnitree, dog: Go2Adapter,
                                                                      code: int, ok: bool) -> None:
    fake.codes["Dance2"] = code
    assert dog.trick("dance2") is ok


def test_a_toggle_sends_its_flag(fake: FakeUnitree, dog: Go2Adapter) -> None:
    assert dog.toggle_trick("pose", False) is True
    (sent,) = [s for s in fake.recorder.sent if s.what == "Pose"]
    assert sent.args == (False,)


def test_unknown_names_are_refused(fake: FakeUnitree, dog: Go2Adapter) -> None:
    for call in (lambda: dog.set_gait("gallop"), lambda: dog.trick("front_flip"),
                 lambda: dog.toggle_trick("handstand", True)):
        with pytest.raises(ValueError):
            call()
    assert fake.sent() == []


def test_the_go2w_has_two_gaits_and_no_tricks(fake: FakeUnitree) -> None:
    dog = _connected(Go2WAdapter)
    assert dog.set_gait("trot") is True
    for call in (lambda: dog.set_gait("free"), lambda: dog.trick("hello"), lambda: dog.toggle_trick("pose", True)):
        with pytest.raises(ValueError):
            call()
    assert fake.sent() == ["TrotRun"]
    dog.disconnect()


def test_calls_before_connect_raise() -> None:
    adapter = Go2Adapter(host="127.0.0.1")
    with pytest.raises(RuntimeError, match="not connected"):
        adapter.move_base(0.1, 0.0, 0.0)
    with pytest.raises(RuntimeError, match="not connected"):
        adapter.stand()


def test_wait_for_action_ends_with_false_on_a_stop(fake: FakeUnitree, dog: Go2Adapter, no_wait: list[float]) -> None:
    out: dict[str, object] = {}
    waiter = threading.Thread(target=lambda: out.setdefault("ok", dog.wait_for_action(timeout=5.0)), daemon=True)
    waiter.start()
    time.sleep(0.6)
    dog.emergency_stop()
    waiter.join(2.0)
    assert out == {"ok": False}


def test_wait_for_action_sees_the_progress_return_to_zero(fake: FakeUnitree, dog: Go2Adapter) -> None:
    fake.sport_state.progress = 0.5

    def finish() -> None:
        time.sleep(0.8)
        fake.sport_state.progress = 0.0

    threading.Thread(target=finish, daemon=True).start()
    assert dog.wait_for_action(timeout=5.0) is True


def test_telemetry_has_its_shape(fake: FakeUnitree, dog: Go2Adapter) -> None:
    fake.set_joints(MIDDLE)
    fake.set_speed(0.2, 0.1, 0.3)
    frame = dog.get_telemetry()
    assert isinstance(frame, TelemetryFrame) and frame.robot == "unitree_go2"
    assert frame.joints == pytest.approx(MIDDLE) and len(frame.joints) == 12
    assert frame.base_velocity == pytest.approx([0.2, 0.1, 0.3]) and frame.is_moving is True
    assert frame.imu == pytest.approx([0.01, -0.02, 0.3])
    assert frame.battery_pct == 87.0 and frame.pose == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    assert frame.extra is None


def test_joints_read_zero_before_the_first_state() -> None:
    assert Go2Adapter(host="127.0.0.1").get_joint_positions() == [0.0] * 12


def test_the_go2w_sends_its_wheel_speeds_as_extras(fake: FakeUnitree) -> None:
    for i, speed in enumerate((1.0, 2.0, 3.0, 4.0)):
        fake.low_state.motor_state[12 + i].dq = speed
    dog = _connected(Go2WAdapter)
    frame = dog.get_telemetry()
    assert frame.robot == "unitree_go2w" and len(frame.joints) == 12
    assert frame.extra == {"wheel_fr": 1.0, "wheel_fl": 2.0, "wheel_rr": 3.0, "wheel_rl": 4.0}
    dog.disconnect()


def test_capture_image_is_none_when_the_camera_answers_an_error(fake: FakeUnitree, dog: Go2Adapter) -> None:
    fake.image = (3203, None)
    assert dog.capture_image() is None
    assert dog.save_image("/nonexistent/frame.jpg") is False

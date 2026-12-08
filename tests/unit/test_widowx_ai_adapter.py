"""The WidowX AI driver on the trossen-arm stand-in, and its limits against the maker's files."""

from __future__ import annotations

import hashlib
import math
import threading
import time
import xml.etree.ElementTree as ElementTree
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from monorobot.detect.types import ROBOT_TYPES
from monorobot.hal.adapters.trossen_arm import adapter as widowx
from monorobot.hal.base import TorqueMode, UnsupportedTorqueModeError
from monorobot.hal.capabilities import normalize_capabilities
from monorobot.hal.hold import HoldsAtStop
from tests.robots import fake_trossen
from tests.robots.fake_trossen import Mode
from tests.robots.limits import assert_each_limit_is_refused, read_urdf_limits
from tests.robots.record import Recorder

pytestmark = pytest.mark.unit

FOLDER = Path(widowx.__file__).parent / "description"
REPO = Path(__file__).resolve().parents[2]
NEAR = [0.15, 0.65, 0.55, 0.15, 0.15, 0.15]
EFFORT_CALLS = {"set_all_efforts", "set_arm_efforts", "set_gripper_effort", "set_joint_effort"}


@pytest.fixture
def controller(monkeypatch: pytest.MonkeyPatch) -> fake_trossen.FakeController:
    found = fake_trossen.new_controller(Recorder(fake_trossen.moves))
    fake_trossen.install(monkeypatch, found)
    yield found
    fake_trossen.assert_nothing_forbidden(found)


def _calls(controller: fake_trossen.FakeController, mark: int = 0) -> list[tuple[str, tuple]]:
    return [(sent.what, sent.args) for sent in controller.recorder.since(mark)]


def _names(controller: fake_trossen.FakeController, mark: int = 0) -> list[str]:
    return [what for what, _ in _calls(controller, mark)]


def _follower(**settings: object) -> widowx.WidowXAIAdapter:
    arm = widowx.WidowXAIAdapter(**{"host": "192.168.1.2", **settings})
    assert arm.connect() is True
    return arm


def test_connect_configures_the_follower_and_moves_nothing(controller) -> None:
    arm = _follower()
    calls = _calls(controller)
    configure = next(args for what, args in calls if what == "configure")
    assert configure[:4] == (fake_trossen.Model.wxai_v0, "wxai_v0_follower", "192.168.1.2", False)
    assert not controller.recorder.motion_since(0)
    assert arm.get_controller_version() == "1.11.1"
    assert controller.modes == [Mode.idle] * 7
    arm.disconnect()
    assert controller.cleanups == [False]


def test_connect_sets_the_gripper_force_limit_and_keeps_the_others(controller) -> None:
    _follower(gripper_force_n=12.5)
    limits = controller.limits
    assert limits[6].effort_max == 12.5
    assert limits[6].effort_tolerance == fake_trossen.DEFAULT_LIMITS[6][4]
    assert [(lim.position_min, lim.position_max, lim.velocity_max, lim.effort_max) for lim in limits[:6]] == \
        [row[:4] for row in fake_trossen.DEFAULT_LIMITS[:6]]


@pytest.mark.parametrize("force", [0.0, -1.0, 40.01, 100.0, float("nan"), True, "20"])
def test_the_gripper_force_is_above_0_and_at_most_40(force: object) -> None:
    with pytest.raises(ValueError, match="gripper_force_n"):
        widowx.WidowXAIAdapter(host="192.168.1.2", gripper_force_n=force)


def test_the_host_is_never_guessed() -> None:
    with pytest.raises(ValueError, match="192.168.1.2"):
        widowx.WidowXAIAdapter(host="")


def test_a_firmware_the_library_refuses_is_named_in_words(controller, caplog) -> None:
    controller.version = "1.10.2"
    arm = widowx.WidowXAIAdapter(host="192.168.1.2")
    assert arm.connect() is False
    assert "This driver needs the arm's controller on firmware 1.11. Update it with the maker's firmware tool." \
        in caplog.text
    assert fake_trossen.MISMATCH in caplog.text
    assert not controller.recorder.motion_since(0)
    assert True not in controller.cleanups


def test_a_firmware_of_another_minor_is_refused_by_the_driver_too(controller, caplog) -> None:
    controller.version = "1.12.0"
    controller.configure_checks_version = False
    arm = widowx.WidowXAIAdapter(host="192.168.1.2")
    assert arm.connect() is False
    assert "firmware 1.11 (it says 1.12.0)" in caplog.text
    assert controller.cleanups == [False]          # closed, never with a reboot
    assert not controller.recorder.motion_since(0)
    assert arm.is_connected() is False


def test_another_library_than_the_pin_is_refused_before_configure(controller, caplog) -> None:
    controller.library = "1.12.0"
    controller.version = "1.12.0"
    arm = widowx.WidowXAIAdapter(host="192.168.1.2")
    assert arm.connect() is False
    assert "the installed trossen-arm is 1.12.0; this driver is written for 1.11.0" in caplog.text
    assert "configure" not in _names(controller)


@pytest.mark.parametrize("version, ok", [("1.11.0", True), ("1.11.1", True), ("v1.11.7", True), ("1.1.11", False),
                                         ("2.11.0", False), ("", False)])
def test_the_firmware_check_reads_major_and_minor(version: str, ok: bool) -> None:
    assert (widowx.firmware_of(version) == widowx.FIRMWARE) is ok


def test_an_error_state_refuses_connect_and_is_not_cleared(controller, caplog) -> None:
    controller.error = "joint_overheated"
    arm = widowx.WidowXAIAdapter(host="192.168.1.2")
    assert arm.connect() is False
    assert "Joint overheated" in caplog.text
    assert "does not clear it" in caplog.text
    assert controller.error == "joint_overheated"
    configure = [args for what, args in _calls(controller) if what == "configure"]
    assert configure and all(args[3] is False for args in configure)
    assert not {"clear_error", "reboot_controller"} & set(_names(controller))
    assert not controller.recorder.motion_since(0)


def test_no_answer_is_a_failed_connect(controller, caplog) -> None:
    controller.refuse = True
    arm = widowx.WidowXAIAdapter(host="192.168.1.2")
    assert arm.connect() is False
    assert "could not be set up" in caplog.text
    with pytest.raises(RuntimeError, match="not connected"):
        arm.get_joint_positions()


def test_without_the_library_connect_says_which_extra(monkeypatch, caplog) -> None:
    import sys

    monkeypatch.setitem(sys.modules, "trossen_arm", None)
    arm = widowx.WidowXAIAdapter(host="192.168.1.2")
    assert arm.connect() is False
    assert "trossen_arm extra" in caplog.text


def test_move_joints_sends_one_goal_in_position_mode(controller) -> None:
    arm = _follower()
    mark = controller.recorder.mark()
    assert arm.move_joints(NEAR, 1.0) is True
    motion = controller.recorder.motion_since(mark)
    assert [(s.what, s.args[0]) for s in motion] == [("set_all_modes", Mode.position), ("set_arm_positions", NEAR)]
    assert motion[1].args[2] is False                                   # never blocking
    assert arm.get_joint_positions() == pytest.approx(NEAR, abs=widowx.JOINT_TOLERANCE_RAD)


@pytest.mark.parametrize("speed", [1.0, 0.5, 0.1])
def test_a_goal_time_is_never_shorter_than_the_caps_allow(controller, speed: float) -> None:
    arm = _follower()
    start = arm.get_joint_positions()
    goal = [0.4, 0.9, 0.3, -0.3, 0.6, -0.5]
    mark = controller.recorder.mark()
    assert arm.move_joints(goal, speed) is True
    sent = next(s for s in controller.recorder.since(mark) if s.what == "set_arm_positions")
    seconds = sent.args[1]
    assert seconds >= widowx.SHORTEST_MOVE_S
    for a, b, cap in zip(start, goal, fake_trossen.DEFAULT_LIMITS, strict=False):
        assert abs(b - a) / seconds <= speed * cap[2] * 0.5 + 1e-9      # half the controller's cap at most
    worst = max(abs(b - a) / (speed * cap[2] * 0.5) for a, b, cap in zip(start, goal, fake_trossen.DEFAULT_LIMITS,
                                                                           strict=False))
    assert seconds == pytest.approx(max(widowx.SHORTEST_MOVE_S, worst))


def test_a_lower_cap_from_the_controller_wins(controller) -> None:
    controller.limits[0].velocity_max = 1.0
    arm = _follower()
    start = arm.get_joint_positions()
    mark = controller.recorder.mark()
    assert arm.move_joints([start[0] + 0.5, *start[1:]], 1.0) is True
    sent = next(s for s in controller.recorder.since(mark) if s.what == "set_arm_positions")
    assert sent.args[1] == pytest.approx(0.5 / (1.0 * 0.5))


def test_a_target_past_a_limit_is_refused_before_anything_is_sent(controller) -> None:
    arm = _follower()
    mark = controller.recorder.mark()
    for i, (lo, hi) in enumerate(widowx.LIMITS_RAD):
        for past in (lo - 0.001, hi + 0.001):
            target = list(NEAR)
            target[i] = past
            with pytest.raises(ValueError, match=f"joint {i}"):
                arm.move_joints(target)
    assert not controller.recorder.motion_since(mark)


def test_a_move_longer_than_a_minute_is_refused(controller) -> None:
    arm = _follower()
    with pytest.raises(ValueError, match="more than 60 s"):
        arm.move_joints([2.9, 2.9, 2.2, 1.4, -1.4, 3.0], 0.01)
    assert not controller.recorder.motion_since(0)


def test_move_to_pose_streams_checked_points_at_50_hz(controller) -> None:
    arm = _follower()
    here, _ = arm.get_end_effector_pose()
    goal = (float(here[0]) + 0.02, float(here[1]), float(here[2]) + 0.01)
    mark = controller.recorder.mark()
    assert arm.move_to_pose(goal, None, 0.1) is True
    sent = [s for s in controller.recorder.since(mark) if s.what == "set_arm_positions"]
    assert len(sent) >= 2
    assert {s.args[1] for s in sent} == {widowx.STEP_S}
    for s in sent:
        for value, (lo, hi) in zip(s.args[0], widowx.LIMITS_RAD, strict=True):
            assert lo <= value <= hi
    reached, _ = arm.get_end_effector_pose()
    assert np.linalg.norm(reached - np.array(goal)) < 0.005
    distance = math.dist(here, goal)
    assert len(sent) * widowx.STEP_S >= distance / 0.1 - widowx.STEP_S       # the tip speed asked, no faster


def test_the_tip_speed_is_capped(controller) -> None:
    arm = _follower()
    here, _ = arm.get_end_effector_pose()
    plan = arm.plan_pose((float(here[0]) + 0.05, float(here[1]), float(here[2])), None, widowx.TOP_TIP_SPEED_M_S,
                         arm.get_joint_positions())
    assert (len(plan) - 1) * widowx.STEP_S >= 0.05 / widowx.TOP_TIP_SPEED_M_S - 1e-9
    mark = controller.recorder.mark()
    assert arm.move_to_pose((float(here[0]) + 0.05, float(here[1]), float(here[2])), None, 5.0) is True
    sent = [s for s in controller.recorder.since(mark) if s.what == "set_arm_positions"]
    assert len(sent) == len(plan)


def test_a_pose_out_of_reach_is_refused_before_anything_is_sent(controller) -> None:
    arm = _follower()
    with pytest.raises(ValueError, match="out of reach|outside"):
        arm.move_to_pose((0.7, 0.3, 0.4), None, 0.25)
    assert not controller.recorder.motion_since(0)


def test_a_tip_path_from_the_sleep_pose_is_refused_in_words_and_a_joint_move_takes_it_off(controller) -> None:
    controller.rest_at([*widowx.SLEEP_RAD, 0.02])
    arm = _follower()
    here, _ = arm.get_end_effector_pose()
    goal = (float(here[0]), float(here[1]), float(here[2]) + 0.1)
    with pytest.raises(ValueError, match="past the driver's margin .*move_joints or move_to_home"):
        arm.move_to_pose(goal, None, 0.25)
    assert not controller.recorder.motion_since(0)
    assert arm.move_to_home() is True
    here, _ = arm.get_end_effector_pose()
    assert arm.move_to_pose((float(here[0]) + 0.02, float(here[1]), float(here[2]) + 0.02), None, 0.25) is True


def test_the_gripper_maps_width_to_the_controller_s_metres(controller) -> None:
    arm = _follower()
    assert arm.gripper_open(0.03) is True
    sent = [s for s in controller.recorder.motion_since(0) if s.what == "set_gripper_position"]
    assert sent[-1].args[0] == pytest.approx(0.015)
    assert arm.gripper_get_width() == pytest.approx(0.015 / widowx.GRIPPER_M[1], abs=0.03)
    assert arm.gripper_open() is True
    assert arm.gripper_get_width() == pytest.approx(1.0, abs=0.03)
    with pytest.raises(ValueError, match="width"):
        arm.gripper_open(0.09)


def test_a_closing_gripper_stops_on_what_it_holds(controller) -> None:
    controller.object_at = 0.012
    arm = _follower()
    assert arm.gripper_close(10.0) is True
    assert controller.positions()[6] == pytest.approx(0.012)


def _stop_during(arm: widowx._WidowXAIBase, move) -> dict:
    out: dict = {}
    thread = threading.Thread(target=lambda: out.setdefault("result", move()), daemon=True)
    thread.start()
    time.sleep(0.3)
    arm.emergency_stop()
    thread.join(3.0)
    assert not thread.is_alive()
    return out


def test_a_stop_sends_the_present_positions_and_no_effort(controller) -> None:
    arm = _follower()
    out = _stop_during(arm, lambda: arm.move_joints([2.5, 2.0, 2.0, 1.0, -1.0, 2.5], 0.05))
    assert out["result"] is False
    names = _names(controller)
    holds = [s for s in controller.recorder.sent if s.what == "set_arm_positions"]
    assert holds[-1].args[1] == widowx.HOLD_GOAL_S and holds[-1].args[2] is False
    still = controller.positions()[:6]
    assert holds[-1].args[0] == pytest.approx(still, abs=0.02)
    assert not EFFORT_CALLS & set(names)
    assert ("set_all_modes", (Mode.idle,)) not in _calls(controller)
    assert controller.modes == [Mode.position] * 7
    mark = controller.recorder.mark()
    time.sleep(widowx.HOLD_GOAL_S + 0.05)
    held = controller.positions()[:6]
    time.sleep(0.2)
    assert not controller.recorder.motion_since(mark)
    assert controller.positions()[:6] == pytest.approx(held, abs=1e-9)


def test_a_stop_during_a_path_ends_the_stream(controller) -> None:
    arm = _follower()
    here, _ = arm.get_end_effector_pose()
    out = _stop_during(arm, lambda: arm.move_to_pose((float(here[0]) + 0.06, float(here[1]), float(here[2])), None,
                                                     0.05))
    assert out["result"] is False
    mark = controller.recorder.mark()
    time.sleep(0.2)
    assert not controller.recorder.motion_since(mark)


def test_a_stop_before_any_move_sends_nothing(controller) -> None:
    arm = _follower()
    arm.emergency_stop()
    assert not controller.recorder.motion_since(0)


def test_a_stop_that_comes_while_the_connection_closes_still_holds_the_arm(controller) -> None:
    """Until the clean-up the controller goes on with the move's goal, so a Stop after the close must still hold."""
    arm = _follower()
    out: dict = {}
    mover = threading.Thread(target=lambda: out.setdefault("move", arm.move_joints([2.5, 2.0, 2.0, 1.0, -1.0, 2.5],
                                                                                    0.05)), daemon=True)
    mover.start()
    controller.recorder.wait_for(lambda sent: sent.what == "set_arm_positions", timeout=10.0)
    reader_in, let_go = threading.Event(), threading.Event()
    reader = threading.Thread(target=arm.get_joint_positions, daemon=True)

    def slow(what: str, args: tuple) -> None:
        if threading.current_thread() is reader and what == "get_all_positions":
            reader_in.set()
            let_go.wait(10.0)

    controller.during_call = slow
    closer = threading.Thread(target=arm.disconnect, daemon=True)
    try:
        reader.start()
        assert reader_in.wait(5.0)
        closer.start()
        _wait_until(lambda: not arm.is_connected(), "the close taking the connection away")
        mark = controller.recorder.mark()
        arm.emergency_stop()
        assert closer.is_alive() and "cleanup" not in _names(controller, mark)
        assert _names(controller, mark).count("set_arm_positions") == 1, "the stop sent the arm no hold"
        assert controller.goals()[:6] == pytest.approx(controller.positions()[:6], abs=1e-3)
    finally:
        let_go.set()
        controller.during_call = None
    for thread in (reader, closer, mover):
        thread.join(10.0)
        assert not thread.is_alive()
    assert _names(controller, mark).count("set_arm_positions") == 1
    assert _names(controller, mark)[-1] == "cleanup"
    assert arm.connect() is True
    mark = controller.recorder.mark()
    arm.emergency_stop()
    assert _names(controller, mark) == []      # nothing moved since the connect: the controller holds in idle


@pytest.mark.parametrize("cleanup_s", [0.2, 1.0])
def test_a_stop_that_comes_while_the_close_cleans_up_calls_nothing(controller, cleanup_s: float) -> None:
    """The library makes no promise for a call during or after its clean-up, and the controller's idle holds the arm."""
    arm = _follower()
    out: dict = {}
    mover = threading.Thread(target=lambda: out.setdefault("move", arm.move_joints([2.5, 2.0, 2.0, 1.0, -1.0, 2.5],
                                                                                    0.05)), daemon=True)
    mover.start()
    controller.recorder.wait_for(lambda sent: sent.what == "set_arm_positions", timeout=10.0)
    cleaning = threading.Event()

    def slow(what: str, args: tuple) -> None:
        if what == "cleanup":
            cleaning.set()
            time.sleep(cleanup_s)

    controller.during_call = slow
    closer = threading.Thread(target=arm.disconnect, daemon=True)
    try:
        closer.start()
        assert cleaning.wait(10.0)
        mark = controller.recorder.mark()
        stopper = threading.Thread(target=arm.emergency_stop, daemon=True)
        stopper.start()
        for thread in (stopper, closer, mover):
            thread.join(10.0)
            assert not thread.is_alive()
    finally:
        controller.during_call = None
    assert _names(controller, mark) == [], "the stop called the library during or after its clean-up"


def _wait_until(test: Callable[[], bool], what: str, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not test():
        assert time.monotonic() < deadline, f"{what} did not happen within {timeout} s"
        time.sleep(0.005)


@pytest.fixture
def slow_gripper(monkeypatch: pytest.MonkeyPatch) -> None:
    """A 2 s stroke, so a Stop lands inside it on a busy machine. Not slower: between two reads the fingers must move
    more than the driver takes for standing still."""
    monkeypatch.setattr(widowx, "GRIPPER_SPEED_M_S", 0.02)


def _stop_in_a_gripper_move(controller: fake_trossen.FakeController, arm: widowx.WidowXAIAdapter,
                            command: Callable[[], bool], when: Callable[[], bool]) -> SimpleNamespace:
    """Land a Stop in gripper ``command`` once its goal is sent and ``when()`` holds; the Stop's read of the arm waits
    until the command has returned."""
    found = SimpleNamespace(result=None, mark=None, fingers=None, command_returned_first=None)
    returned, goal_sent = threading.Event(), threading.Event()

    def run() -> None:
        try:
            found.result = command()
        finally:
            returned.set()

    gripper = threading.Thread(target=run, daemon=True)
    stopper = threading.Thread(target=arm.emergency_stop, daemon=True)

    def slow(what: str, args: tuple) -> None:
        me = threading.current_thread()
        if me is gripper and what == "set_gripper_position":
            goal_sent.set()
        elif me is gripper and what == "get_all_positions" and goal_sent.is_set() and stopper.ident is None and when():
            stops = arm._stops
            found.mark, found.fingers = controller.recorder.mark(), controller.positions()[6]
            stopper.start()
            _wait_until(lambda: arm._stops != stops, "the stop's count")
        elif me is stopper and what == "get_arm_positions":
            found.command_returned_first = returned.wait(10.0)

    controller.during_call = slow
    try:
        gripper.start()
        gripper.join(20.0)
        assert not gripper.is_alive(), "the gripper command did not return"
        assert stopper.ident is not None, "the gripper command ended before the Stop began"
        stopper.join(20.0)
        assert not stopper.is_alive(), "the stop did not return"
    finally:
        controller.during_call = None
    assert found.command_returned_first is True, "the stop read the arm before the gripper command had returned"
    return found


@pytest.mark.parametrize(("command", "start_m", "goal_m"), [
    ("gripper_close", widowx.GRIPPER_M[1], widowx.GRIPPER_M[0]),
    ("gripper_open", widowx.GRIPPER_M[0], widowx.GRIPPER_M[1]),
])
def test_a_stop_during_a_gripper_move_holds_the_gripper_however_long_the_stop_s_own_read_takes(
        controller, slow_gripper, command: str, start_m: float, goal_m: float) -> None:
    controller.rest_at([*fake_trossen.START[:6], start_m])
    arm = _follower()
    found = _stop_in_a_gripper_move(controller, arm, getattr(arm, command),
                                    when=lambda: abs(controller.positions()[6] - start_m) > 0.0005)
    assert found.result is False
    sent = [(what, args) for what, args in _calls(controller, found.mark) if what.startswith("set_")]
    assert [what for what, _ in sent] == ["set_arm_positions", "set_gripper_position"]
    hold = sent[1][1]
    assert hold[1:] == (widowx.HOLD_GOAL_S, False)
    low, high = sorted((start_m, goal_m))
    assert low <= hold[0] <= high and abs(hold[0] - found.fingers) < abs(hold[0] - goal_m)
    assert controller.goals()[6] == pytest.approx(hold[0])
    assert controller.modes == [Mode.position] * 7


def test_a_stop_while_the_gripper_squeezes_something_keeps_its_closing_goal(controller, slow_gripper) -> None:
    controller.rest_at([*fake_trossen.START[:6], widowx.GRIPPER_M[1]])
    controller.object_at = 0.036                # touched 0.2 s into a 2 s close
    arm = _follower()
    found = _stop_in_a_gripper_move(controller, arm, arm.gripper_close, when=lambda: arm._squeezing)
    assert found.result is False
    assert found.fingers == pytest.approx(0.036)
    names = _names(controller, found.mark)
    assert "set_arm_positions" in names
    assert "set_gripper_position" not in names
    grips = [s for s in controller.recorder.sent if s.what == "set_gripper_position"]
    assert grips[-1].args[0] == widowx.GRIPPER_M[0]
    assert controller.goals()[6] == widowx.GRIPPER_M[0] and controller.positions()[6] == pytest.approx(0.036)


def _a_stop_comes_and_returns_during(controller: fake_trossen.FakeController, arm: widowx._WidowXAIBase,
                                     is_the_call: Callable[[str, tuple], bool]) -> SimpleNamespace:
    """Make the first call ``is_the_call`` picks outlast a whole Stop, so the controller takes the stop's hold first and
    the call's own command after it."""
    found = SimpleNamespace(mark=None, stop_returned=None, held_at=None)
    stopper = threading.Thread(target=arm.emergency_stop, daemon=True)

    def slow(what: str, args: tuple) -> None:
        if stopper.ident is None and is_the_call(what, args):
            found.mark = controller.recorder.mark()
            stopper.start()
            stopper.join(10.0)
            found.stop_returned = not stopper.is_alive()
            found.held_at = controller.positions()

    controller.during_call = slow
    return found


@pytest.fixture
def short_stop_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stop waits 0.05 s, not 0.5 s, for the call under way, so a test that outlasts it stays short."""
    monkeypatch.setattr(widowx, "STOP_LOCK_S", 0.05)


def test_a_goal_whose_call_outlasts_a_stop_s_wait_is_followed_by_the_hold_again(controller, short_stop_wait) -> None:
    arm = _follower()
    far = [1.4, 0.6, 0.5, 0.1, 0.1, 0.1]
    found = _a_stop_comes_and_returns_during(
        controller, arm, lambda what, args: what == "set_arm_positions" and args[1] != widowx.HOLD_GOAL_S)
    assert arm.move_joints(far, 0.05) is False
    assert found.stop_returned is True, "the stop waited for the library call under way"
    holds = [args for what, args in _calls(controller, found.mark) if what == "set_arm_positions"]
    assert [args[1] for args in holds] == [widowx.HOLD_GOAL_S] * 2
    assert controller.goals()[:6] == pytest.approx(holds[-1][0]), "the arm is headed for the goal, not the hold"
    assert controller.goals()[:6] == pytest.approx(found.held_at[:6], abs=0.1)
    assert abs(controller.goals()[0] - far[0]) > 1.0
    assert controller.modes == [Mode.position] * 7


def test_a_gripper_goal_whose_call_outlasts_a_stop_s_wait_is_followed_by_the_gripper_s_hold(
        controller, short_stop_wait, slow_gripper) -> None:
    controller.rest_at([*fake_trossen.START[:6], widowx.GRIPPER_M[1]])
    arm = _follower()
    found = _a_stop_comes_and_returns_during(
        controller, arm, lambda what, args: what == "set_gripper_position" and args[1] != widowx.HOLD_GOAL_S)
    assert arm.gripper_close() is False
    assert found.stop_returned is True, "the stop waited for the library call under way"
    grips = [args for what, args in _calls(controller, found.mark) if what == "set_gripper_position"]
    assert grips and grips[-1][1] == widowx.HOLD_GOAL_S
    assert controller.goals()[6] == pytest.approx(grips[-1][0])
    assert controller.goals()[6] == pytest.approx(found.held_at[6], abs=0.01)
    assert controller.goals()[6] > widowx.GRIPPER_M[1] - 0.01


def test_a_stop_before_a_gripper_move_s_goal_is_sent_leaves_a_squeeze_as_it_is(controller, short_stop_wait) -> None:
    """A hold of a squeezing gripper at its present reading would loosen it."""
    controller.object_at = 0.012
    arm = _follower()
    assert arm.gripper_close() is True
    assert controller.positions()[6] == pytest.approx(0.012) and controller.goals()[6] == widowx.GRIPPER_M[0]
    found = _a_stop_comes_and_returns_during(controller, arm, lambda what, args: what == "get_all_positions")
    assert arm.gripper_open() is False
    assert found.stop_returned is True
    names = _names(controller, found.mark)
    assert "set_arm_positions" in names
    assert "set_gripper_position" not in names
    assert controller.positions()[6] == pytest.approx(0.012) and controller.goals()[6] == widowx.GRIPPER_M[0]


def test_the_stand_in_keeps_the_arm_s_goal_and_the_gripper_s_apart(controller) -> None:
    """Each joint has its own goal on the controller, so a hold of the arm alone does not stop the fingers."""
    module = fake_trossen.modules(controller)["trossen_arm"]
    library = module.TrossenArmDriver()
    library.configure(module.Model.wxai_v0, module.StandardEndEffector.wxai_v0_follower, "192.168.1.2", False)
    library.set_all_modes(Mode.position)
    far = [0.5, 1.0, 1.0, 0.5, 0.5, 0.5]
    library.set_gripper_position(0.0, 8.0, False)
    library.set_arm_positions(controller.positions()[:6], 0.1, False)
    assert controller.goals()[6] == 0.0, "the arm's hold took the gripper's goal away"
    library.set_arm_positions(far, 8.0, False)
    library.set_gripper_position(controller.positions()[6], 0.1, False)
    assert controller.goals()[:6] == far, "the gripper's hold took the arm's goal away"


def test_a_latched_driver_sends_no_motion_and_refuses_connect(controller) -> None:
    arm = _follower()
    arm._stop_and_latch()
    mark = controller.recorder.mark()
    assert arm.move_joints(NEAR) is False
    assert arm.gripper_open() is False
    arm.disconnect()
    assert not controller.recorder.motion_since(mark)
    assert arm.connect() is False


def test_the_app_end_moves_to_sleep_then_closes(controller) -> None:
    arm = _follower()
    assert arm.move_joints(NEAR, 1.0) is True
    mark = controller.recorder.mark()
    arm.disconnect()
    calls = _calls(controller, mark)
    sleep = [i for i, (what, args) in enumerate(calls) if what == "set_arm_positions" and list(args[0]) == [0.0] * 6]
    close = [i for i, (what, _) in enumerate(calls) if what == "cleanup"]
    assert sleep and close and sleep[0] < close[0]
    assert controller.cleanups == [False]
    assert controller.positions()[:6] == pytest.approx([0.0] * 6, abs=widowx.JOINT_TOLERANCE_RAD)
    assert controller.modes == [Mode.idle] * 7          # the controller holds it idle once the link is closed
    assert not EFFORT_CALLS & set(_names(controller))


def test_after_a_stop_the_app_end_only_closes(controller) -> None:
    arm = _follower()
    assert arm.move_joints(NEAR, 1.0) is True
    arm.emergency_stop()
    mark = controller.recorder.mark()
    arm.disconnect()
    assert not controller.recorder.motion_since(mark)
    assert _names(controller, mark) == ["cleanup"]
    assert controller.cleanups == [False]


def test_an_arm_the_driver_never_moved_is_left_where_it_is(controller) -> None:
    arm = _follower()
    arm.get_telemetry()
    mark = controller.recorder.mark()
    arm.disconnect()
    assert _names(controller, mark) == ["cleanup"]


def test_the_driver_holds_without_its_process() -> None:
    for cls in (widowx.WidowXAIAdapter, widowx.WidowXAILeaderAdapter):
        assert issubclass(cls, HoldsAtStop) and cls.HOLD_NEEDS_THE_PROCESS is False


# The straight way down from here dips the gripper below 2 cm; by the maker's staged pose it stays clear.
NEEDS_THE_STAGED_POSE = [0.0, 0.72, 0.5, -1.5, 0.0, 0.0]
# Neither way keeps the gripper 2 cm clear.
BLOCKED = [0.0, 1.5, 0.3, -1.5, 0.0, 0.0]
# Far enough from the sleep pose that a Lower at its own speed takes about 2.4 s.
FAR_FROM_SLEEP = [1.5, 0.6, 0.5, 0.1, 0.1, 0.1]
MODE_CALLS = {"set_all_modes", "set_arm_modes", "set_gripper_mode", "set_joint_modes"}


@pytest.fixture
def quick(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(widowx, "LOWER_SPEED", 1.0)


def _goals(controller: fake_trossen.FakeController, mark: int = 0) -> list[list[float]]:
    return [list(args[0]) for what, args in _calls(controller, mark) if what == "set_arm_positions"]


def _starting_at(controller: fake_trossen.FakeController, joints: list[float]) -> None:
    controller.rest_at([*joints, 0.02])


def test_every_widowx_ai_row_has_a_lower_that_holds() -> None:
    for slug, cls in (("trossen_wxai", widowx.WidowXAIAdapter), ("trossen_wxai_leader", widowx.WidowXAILeaderAdapter)):
        assert ROBOT_TYPES[slug].lower == "hold" and cls.LOWER == "hold", slug
        assert cls.HOLD_NEEDS_THE_PROCESS is False and cls.LOWER_CLEARANCE_M == 0.02


def test_the_staged_pose_is_the_maker_s_and_inside_the_margined_limits() -> None:
    assert widowx.STAGED_RAD == (0.0, math.pi / 3, math.pi / 6, math.pi / 5, 0.0, 0.0)
    assert all(lo <= v <= hi for v, (lo, hi) in zip(widowx.STAGED_RAD, widowx.LIMITS_RAD, strict=True))


def test_the_checked_frames_are_on_the_vendored_urdf() -> None:
    heights = widowx.kinematics(widowx.TIP_FRAME).frame_heights(list(widowx.SLEEP_RAD), widowx.LOWER_FRAMES)
    assert widowx.LOWER_FRAMES == ("link_3", "link_4", "link_5", "link_6", "ee_gripper_link")
    assert (heights > 0.02).all()


# A way from the maker's home pose to a pose where the fifth joint's point is 1 cm above the table and every other
# checked point at least 4 cm: only that point comes too close.
FIFTH_JOINT_LOW = [-2.94, 2.28, 0.89, -1.46, 1.55, -0.76]


def test_a_way_on_which_only_the_fifth_joint_s_point_comes_too_close_to_the_table_is_refused() -> None:
    """No Lower start found (of some 150,000 searched) has a way down that only this point blocks, so the check runs
    on a way to another pose."""
    from monorobot.hal.rest_path import RestPathBlocked, plan_rest_path

    kin = widowx.kinematics(widowx.TIP_FRAME)
    heights = dict(zip(widowx.LOWER_FRAMES, kin.frame_heights(FIFTH_JOINT_LOW, widowx.LOWER_FRAMES), strict=True))
    assert heights["link_5"] < 0.015 and min(v for k, v in heights.items() if k != "link_5") > 0.04

    def plan(frames: tuple[str, ...]) -> list:
        return plan_rest_path(kin, list(widowx.HOME_RAD), FIFTH_JOINT_LOW, frames=frames, limits=widowx.LIMITS_RAD,
                              goal_limits=widowx.SOURCE_RAD, clearance_m=widowx.WidowXAIAdapter.LOWER_CLEARANCE_M)

    others = tuple(frame for frame in widowx.LOWER_FRAMES if frame != "link_5")
    assert plan(others)
    with pytest.raises(RestPathBlocked, match="link_5"):
        plan(widowx.LOWER_FRAMES)


def test_a_lower_connects_moving_nothing_then_goes_straight_to_sleep_and_closes(controller, quick) -> None:
    arm = _follower()
    assert not controller.recorder.motion_since(0)
    assert arm.lower_to_rest() is True
    assert arm.lower_words is None
    assert _goals(controller) == [[0.0] * 6]
    assert controller.positions()[:6] == pytest.approx([0.0] * 6, abs=1e-9)
    names = _names(controller)
    assert names[-1] == "cleanup" and controller.cleanups == [False]
    assert controller.modes == [Mode.idle] * 7          # closed: the controller holds it in its idle mode
    assert arm.is_connected() is False
    mark = controller.recorder.mark()
    arm.disconnect()
    assert not controller.recorder.motion_since(mark)


def test_a_lower_switches_the_arm_joints_only_and_never_the_gripper(controller, quick) -> None:
    arm = _follower()
    gripper = controller.positions()[6]
    assert arm.lower_to_rest() is True
    modes = [(what, args) for what, args in _calls(controller) if what in MODE_CALLS]
    assert modes == [("set_arm_modes", (Mode.position,))]
    assert "set_gripper_position" not in _names(controller)
    assert controller.positions()[6] == gripper


def test_a_lower_goes_by_the_staged_pose_when_the_straight_way_is_blocked(controller, quick) -> None:
    _starting_at(controller, NEEDS_THE_STAGED_POSE)
    arm = _follower()
    assert arm.lower_to_rest() is True
    assert _goals(controller) == [pytest.approx(list(widowx.STAGED_RAD)), [0.0] * 6]


def test_a_blocked_lower_moves_nothing_and_says_why(controller, quick) -> None:
    _starting_at(controller, BLOCKED)
    arm = _follower()
    assert arm.lower_to_rest() is False
    assert arm.lower_words == "Its way to the rest pose would come too close to the surface it stands on."
    assert not controller.recorder.motion_since(0)
    assert controller.cleanups == [False] and arm.is_connected() is False


def test_an_arm_already_at_sleep_passes_with_the_maker_s_limits(controller, quick) -> None:
    _starting_at(controller, [0.0] * 6)
    arm = _follower()
    assert arm.plan_lower([0.0] * 6) == [(0.0,) * 6]
    assert arm.lower_to_rest() is True


def test_a_waypoint_past_the_margin_is_refused(controller, quick, monkeypatch) -> None:
    # Joint 3 of the staged pose moved onto the maker's end, past the margin, where only the sleep pose may sit.
    monkeypatch.setattr(widowx, "STAGED_RAD", (0.0, math.pi / 3, math.pi / 6, math.pi / 2, 0.0, 0.0))
    _starting_at(controller, NEEDS_THE_STAGED_POSE)
    arm = _follower()
    assert arm.lower_to_rest() is False
    assert arm.lower_words == "Its way to the rest pose would leave its joint limits."
    assert not controller.recorder.motion_since(0)


def test_a_stop_mid_lower_holds_where_it_is_and_never_idles_a_joint(controller) -> None:
    _starting_at(controller, FAR_FROM_SLEEP)
    arm = _follower()
    out = _stop_during(arm, arm.lower_to_rest)
    assert out["result"] is False and arm.lower_words == widowx.WORDS_STOPPED
    hold = _goals(controller)[-1]
    assert [s.args[1] for s in controller.recorder.sent if s.what == "set_arm_positions"][-1] == widowx.HOLD_GOAL_S
    assert hold != [0.0] * 6 and hold[0] > 0.3
    assert [args for what, args in _calls(controller) if what in MODE_CALLS] == [(Mode.position,)]
    assert not EFFORT_CALLS & set(_names(controller))
    assert controller.cleanups == [False]
    mark = controller.recorder.mark()
    arm.disconnect()
    assert not controller.recorder.motion_since(mark)


def test_a_joint_that_moves_at_the_switch_is_held_and_the_lower_ends(controller, quick) -> None:
    controller.switch_jump = [0.0, 0.05, 0.0, 0.0, 0.0, 0.0]
    arm = _follower()
    assert arm.lower_to_rest() is False
    assert arm.lower_words == "It moved when it was taken over, so it holds where it is."
    assert arm.moved_at_switch_rad == pytest.approx([0.0, 0.05, 0.0, 0.0, 0.0, 0.0])
    goals = [args for what, args in _calls(controller) if what == "set_arm_positions"]
    assert len(goals) == 1 and goals[0][1] == widowx.HOLD_GOAL_S
    assert goals[0][0] == pytest.approx([0.1, 0.65, 0.5, 0.1, 0.1, 0.1])


def test_a_small_jump_at_the_switch_is_within_the_tolerance(controller, quick) -> None:
    controller.switch_jump = [0.0, 0.01, 0.0, 0.0, 0.0, 0.0]
    arm = _follower()
    assert arm.lower_to_rest() is True
    assert max(arm.moved_at_switch_rad) == pytest.approx(0.01)


def test_another_driver_on_the_controller_gives_its_words(controller) -> None:
    controller.another_driver()
    arm = widowx.WidowXAIAdapter(host="192.168.1.2")
    assert arm.connect() is False
    assert arm.lower_words == ("The arm's controller closed the connection: another program may be connected to it, "
                               "or its network dropped. Close any other program, then try again.")
    assert not controller.recorder.motion_since(0)


def test_only_the_maker_s_error_descriptions_give_the_error_words() -> None:
    assert widowx.take_over_words("Joint overheated") == widowx.WORDS_ERROR_STATE
    assert widowx.take_over_words("Arm controller in error state: joint_overheated") is None
    assert widowx.take_over_words("TCP connection closed unexpectedly") == widowx.WORDS_CLOSED_BY_THE_CONTROLLER


def test_an_error_state_gives_its_words(controller) -> None:
    controller.error = "joint_overheated"
    arm = widowx.WidowXAIAdapter(host="192.168.1.2")
    assert arm.connect() is False
    assert arm.lower_words == "It reports an error. Support the arm, then switch it off."


def test_another_refused_connect_gives_the_drivers_words_and_logs_the_librarys(controller, caplog) -> None:
    controller.refuse = True
    arm = widowx.WidowXAIAdapter(host="192.168.1.2")
    assert arm.connect() is False
    assert arm.lower_words == widowx.WORDS_NOT_SET_UP == (
        "The Arm Controller could not be set up. If it reports an error, this driver does not clear it: fix the "
        "cause, support the arm, restart the Arm Controller, then connect again.")
    assert "Failed to connect to 192.168.1.2:50001" in caplog.text
    assert widowx.take_over_words("Failed to connect to 192.168.1.2:50001") is None


LIBRARY_SAYS = "Libtrossen_arm: read failed at /Users/someone/.cache/trossen/state.bin (errno 5)"


@pytest.mark.parametrize(("call", "words"), [
    ("TrossenArmDriver", None),
    ("get_driver_version", None),
    ("configure", widowx.WORDS_NOT_SET_UP),
    ("get_controller_version", None),
    ("get_modes", None),
    ("get_joint_limits", None),
    ("set_joint_limits", None),
    ("get_all_positions", None),
])
def test_what_the_library_says_at_connect_never_reaches_lower_words(controller, caplog, call, words) -> None:
    def breaks(what: str, args: tuple) -> None:
        if what == call:
            raise RuntimeError(LIBRARY_SAYS)

    controller.during_call = breaks
    arm = widowx.WidowXAIAdapter(host="192.168.1.2")
    assert arm.connect() is False
    assert arm.lower_words == words
    assert LIBRARY_SAYS in caplog.text
    assert not controller.recorder.motion_since(0)


def test_the_drivers_own_refusals_at_connect_name_nothing_the_library_or_controller_said(controller) -> None:
    firmware = "This driver needs the arm's controller on firmware 1.11. Update it with the maker's firmware tool."
    controller.version = "1.10.2"                       # the library refuses it at configure
    arm = widowx.WidowXAIAdapter(host="192.168.1.2")
    assert arm.connect() is False and arm.lower_words == firmware
    controller.version, controller.configure_checks_version = "1.12.0", False      # the driver refuses it
    assert arm.connect() is False and arm.lower_words == firmware
    controller.library = "1.12.0"
    assert arm.connect() is False and arm.lower_words == widowx.WORDS_LIBRARY == (
        "The installed trossen-arm package is not 1.11.0, the one this driver is written for. Install the "
        "trossen_arm extra again.")


def test_the_leader_lowers_the_same_way_and_its_app_end_still_leaves_it(controller, quick) -> None:
    leader = _leader()
    assert leader.lower_to_rest() is True
    assert _goals(controller) == [[0.0] * 6]
    configure = next(args for what, args in _calls(controller) if what == "configure")
    assert configure[1] == "wxai_v0_leader"
    _starting_at(controller, list(NEAR))
    again = _leader()
    assert again.move_joints(list(NEAR), 1.0) is True
    mark = controller.recorder.mark()
    again.disconnect()
    assert _names(controller, mark) == ["cleanup"]


def test_the_lower_bound_covers_its_worst_case() -> None:
    caps = widowx.CONTROLLER_VELOCITY_RAD_S
    worst = max((hi - lo) / (widowx.LOWER_SPEED * cap * widowx.PREVIEW_SPEED_CAP)
                for (lo, hi), cap in zip(widowx.SOURCE_RAD, caps, strict=True))
    two_moves = 2 * (widowx.WAIT_FACTOR * worst + widowx.WAIT_EXTRA_S) + widowx.LOWER_SETUP_S
    for cls in (widowx.WidowXAIAdapter, widowx.WidowXAILeaderAdapter):
        assert two_moves <= cls.LOWER_MOST_S, (two_moves, cls.LOWER_MOST_S)
    assert worst < widowx.MAX_MOVE_S
    far = [hi for _, hi in widowx.LIMITS_RAD[:6]]
    assert widowx.lower_worst_s(far, [widowx.STAGED_RAD, widowx.SLEEP_RAD]) <= two_moves + 1e-9


def test_the_rig_s_slowest_start_plans_the_longest_lower_there_is(monkeypatch, tmp_path) -> None:
    """The conformance suite checks LOWER_MOST_S against a Lower from the rig's slowest start, so no start may plan
    longer."""
    from tests.robots.rigs.trossen_arm import RIGS, SLOWEST_START

    def seconds(start, goal) -> float:
        return widowx.goal_time(start, goal, widowx.LOWER_SPEED)

    speeds = [widowx.LOWER_SPEED * cap * widowx.PREVIEW_SPEED_CAP for cap in widowx.CONTROLLER_VELOCITY_RAD_S]

    def farthest(pose) -> float:
        return max(max(abs(lo - at), abs(hi - at)) / speed
                   for (lo, hi), at, speed in zip(widowx.SOURCE_RAD, pose, speeds, strict=True))

    longest = max(farthest(widowx.STAGED_RAD) + seconds(widowx.STAGED_RAD, widowx.SLEEP_RAD),
                  farthest(widowx.SLEEP_RAD))
    for slug, cls in widowx.ADAPTERS.items():
        rig = RIGS[slug](monkeypatch, tmp_path)
        assert rig.slowest_start == SLOWEST_START
        plan = cls(**rig.settings).plan_lower(rig.slowest_start)
        assert [list(goal) for goal in plan] == [pytest.approx(list(widowx.STAGED_RAD)), list(widowx.SLEEP_RAD)]
        planned = seconds(rig.slowest_start, plan[0]) + seconds(plan[0], plan[1])
        assert planned == pytest.approx(longest) and 6.0 < planned < 7.0
        assert widowx.lower_worst_s(rig.slowest_start, plan) <= cls.LOWER_MOST_S
        rig.hold_at(rig.slowest_start)
        arm = rig.build()
        assert arm.connect() is True and rig.planned_wait_s() == 0.0
        arm._driver.set_all_modes(Mode.position)
        for goal, time_s in ((plan[0], 4.0), (plan[1], 1.5)):
            arm._driver.set_arm_positions(list(goal), time_s, False)
        assert rig.planned_wait_s() == 5.5
        arm.emergency_stop()
        arm.disconnect()
        rig.close()


def test_controller_speed_limits_too_low_for_the_bound_send_nothing(controller) -> None:
    for limit in controller.limits[:6]:
        limit.velocity_max = limit.velocity_max / 8
    _starting_at(controller, [3.0, 0.6, 0.5, 0.1, 0.1, 0.1])
    arm = _follower()
    assert widowx.lower_worst_s(arm.get_joint_positions(), arm.plan_lower(arm.get_joint_positions()),
                                arm._caps) > arm.LOWER_MOST_S
    assert arm.lower_to_rest() is False
    assert arm.lower_words == "Its controller's speed limits are too low to lower it in time."
    assert not controller.recorder.motion_since(0)
    assert not MODE_CALLS & set(_names(controller))
    assert controller.cleanups == [False]


def test_a_stop_mid_lower_holds_when_the_arm_was_found_in_position_and_the_gripper_idle(controller) -> None:
    _starting_at(controller, FAR_FROM_SLEEP)
    controller.modes = [Mode.position] * 6 + [Mode.idle]
    arm = _follower()
    out = _stop_during(arm, arm.lower_to_rest)
    assert out["result"] is False and arm.lower_words == widowx.WORDS_STOPPED
    holds = [s.args for s in controller.recorder.sent if s.what == "set_arm_positions"]
    assert len(holds) == 2 and holds[-1][1] == widowx.HOLD_GOAL_S
    assert holds[-1][0] != [0.0] * 6 and holds[-1][0][0] > 0.3
    assert not MODE_CALLS & set(_names(controller))                       # the gripper's mode is left as found


LOWER_CLASSES = (widowx.WidowXAIAdapter, widowx.WidowXAILeaderAdapter)
AS_IT_BEGINS, IN_ITS_FIRST_STEP = "as it begins", "while it reads the stop count"
AT_ITS_FIRST_READ = "at its first read"
# The controller's idle mode holds a joint, and so does position mode.
ALL_IDLE, ARM_IN_POSITION = "every joint idle", "the arm joints in position mode, the gripper idle"
FOUND = {ALL_IDLE: [Mode.idle] * 7, ARM_IN_POSITION: [Mode.position] * 6 + [Mode.idle]}
# A Stop as lower_to_rest() begins is a stop outside a Lower, which changes the modes of an arm found in two modes,
# so it runs on an idle arm only.
AFTER_ITS_FIRST_STEP = (IN_ITS_FIRST_STEP, AT_ITS_FIRST_READ)
INSIDE_THE_LOWER = [(ALL_IDLE, AS_IT_BEGINS), *((found, where) for found in FOUND for where in AFTER_ITS_FIRST_STEP)]
SENDS = fake_trossen.MOTION


def _connected(cls: type) -> widowx._WidowXAIBase:
    arm = cls(host="192.168.1.2")
    assert arm.connect() is True
    return arm


def _found(controller: fake_trossen.FakeController, found: str) -> None:
    controller.modes = list(FOUND[found])


def _stop_on_another_thread(arm: widowx._WidowXAIBase) -> None:
    stopper = threading.Thread(target=arm.emergency_stop, daemon=True)
    stopper.start()
    stopper.join(5.0)
    assert not stopper.is_alive(), "the stop did not return"


class _StopWhileHeld:
    """Stands in for the stop count's lock: its first taker starts a Stop that waits for it, then runs to its end."""

    def __init__(self, arm: object, name: str) -> None:
        self._lock = getattr(arm, name)
        self._stopper = threading.Thread(target=arm.emergency_stop, daemon=True)  # type: ignore[attr-defined]
        self._at_the_lock = threading.Event()
        self._held_by_the_lower = False
        self.landed = False
        setattr(arm, name, self)

    def __enter__(self) -> None:
        if threading.current_thread() is self._stopper:
            self._at_the_lock.set()
            self._lock.acquire()
            return
        self._lock.acquire()
        if self._stopper.ident is None:
            self._held_by_the_lower = True
            self._stopper.start()
            assert self._at_the_lock.wait(5.0), "the stop never came for the lock"

    def __exit__(self, *exc: object) -> None:
        first, self._held_by_the_lower = self._held_by_the_lower, False      # read while the lock is still held
        self._lock.release()
        if first:
            self._stopper.join(5.0)
            assert not self._stopper.is_alive(), "the stop did not return"
            self.landed = True


def _reads_the_flag_through(cls: type) -> type:
    """``cls`` with its stop flag behind a property, so a test acts at the read; the value is the one from before."""

    class Watched(cls):  # type: ignore[misc, valid-type]
        at_the_read: Callable[[], None] | None = None

        @property
        def _stopped(self) -> bool:
            value = self.__dict__.get("_stopped_value", False)
            if self.at_the_read is not None:
                self.at_the_read()
            return value

        @_stopped.setter
        def _stopped(self, value: bool) -> None:
            self.__dict__["_stopped_value"] = value

    Watched.__name__ = cls.__name__
    return Watched


class _StopAtTheFlag:
    """Starts a Stop when the Lower reads its stop flag, and stands in for the stop count's lock to see who holds it.

    Read outside the lock, the Stop runs between the flag and the count, and the Lower would move the arm."""

    def __init__(self, arm: object, name: str) -> None:
        self._lock = getattr(arm, name)
        self._stopper = threading.Thread(target=arm.emergency_stop, daemon=True)  # type: ignore[attr-defined]
        self._at_the_lock = threading.Event()
        self._holder: int | None = None
        self.armed = False
        self.kept_waiting: bool | None = None
        setattr(arm, name, self)

    def __enter__(self) -> None:
        if threading.current_thread() is self._stopper:
            self._at_the_lock.set()
        self._lock.acquire()
        self._holder = threading.get_ident()

    def __exit__(self, *exc: object) -> None:
        mine = threading.current_thread() is self._stopper
        self._holder = None
        self._lock.release()
        if self.kept_waiting and not mine:
            self._stopper.join(5.0)
            assert not self._stopper.is_alive(), "the stop did not return"

    def at_the_read(self) -> None:
        if not self.armed or self._stopper.ident is not None:
            return
        self._stopper.start()
        if self._holder == threading.get_ident():
            assert self._at_the_lock.wait(5.0), "the stop never came for the lock"
            self.kept_waiting = True
        else:
            self._stopper.join(5.0)
            assert not self._stopper.is_alive(), "the stop did not return"
            self.kept_waiting = False


def _stop_lands(arm: widowx._WidowXAIBase, where: str, monkeypatch: pytest.MonkeyPatch) -> _StopWhileHeld | None:
    if where == IN_ITS_FIRST_STEP:
        return _StopWhileHeld(arm, "_count_lock")
    name = "_lower" if where == AS_IT_BEGINS else "get_joint_positions"
    real = getattr(arm, name)
    calls: list[int] = []

    def stopped_first() -> object:
        calls.append(1)
        if len(calls) == 1:
            _stop_on_another_thread(arm)
        return real()

    monkeypatch.setattr(arm, name, stopped_first)
    return None


@pytest.mark.parametrize("cls", LOWER_CLASSES)
def test_a_stop_between_connect_and_the_lower_stops_it_before_it_begins(controller, quick, cls: type) -> None:
    _starting_at(controller, FAR_FROM_SLEEP)
    arm = _connected(cls)
    arm.emergency_stop()
    mark = controller.recorder.mark()
    assert arm.lower_to_rest() is False
    assert arm.lower_words == widowx.WORDS_STOPPED == "It was stopped, so it holds where it is."
    assert _names(controller, mark) == ["cleanup"] and controller.cleanups == [False]
    assert all(controller.holds())
    assert controller.positions()[:6] == pytest.approx(FAR_FROM_SLEEP, abs=1e-9)
    assert arm.is_connected() is False
    arm.disconnect()
    assert _names(controller, mark) == ["cleanup"]


@pytest.mark.parametrize(("found", "where"), INSIDE_THE_LOWER)
@pytest.mark.parametrize("cls", LOWER_CLASSES)
def test_a_stop_that_lands_inside_the_lower_before_its_first_send_stops_it(controller, quick, monkeypatch,
                                                                           cls: type, found: str, where: str) -> None:
    """The park helper's gap: its Stop comes after its last look, when lower_to_rest() is already called."""
    _starting_at(controller, FAR_FROM_SLEEP)
    _found(controller, found)
    arm = _connected(cls)
    spy = _stop_lands(arm, where, monkeypatch)
    mark = controller.recorder.mark()
    assert arm.lower_to_rest() is False
    assert spy is None or spy.landed, "the Lower never took the lock a stop counts itself under"
    assert arm.lower_words == widowx.WORDS_STOPPED
    assert not SENDS & set(_names(controller, mark)), _names(controller, mark)
    assert _names(controller, mark)[-1] == "cleanup" and controller.cleanups == [False]
    assert all(controller.holds())
    assert controller.positions()[:6] == pytest.approx(FAR_FROM_SLEEP, abs=1e-9)
    arm.disconnect()
    assert not controller.recorder.motion_since(mark)


@pytest.mark.parametrize("found", list(FOUND))
@pytest.mark.parametrize("cls", LOWER_CLASSES)
def test_a_stop_that_starts_as_the_lower_reads_whether_one_came_is_kept_waiting_and_stops_it(
        controller, quick, cls: type, found: str) -> None:
    """The stop flag and the stop count are read as one step, so a Stop at the flag's read cannot get between them."""
    _starting_at(controller, FAR_FROM_SLEEP)
    _found(controller, found)
    arm = _reads_the_flag_through(cls)(host="192.168.1.2")
    assert arm.connect() is True
    spy = _StopAtTheFlag(arm, "_count_lock")
    arm.at_the_read = spy.at_the_read
    mark = controller.recorder.mark()
    spy.armed = True
    assert arm.lower_to_rest() is False
    assert spy.kept_waiting is True, "the Lower read whether a Stop came outside the lock a stop counts itself under"
    assert arm.lower_words == widowx.WORDS_STOPPED
    assert not SENDS & set(_names(controller, mark)), _names(controller, mark)
    assert _names(controller, mark)[-1] == "cleanup" and controller.cleanups == [False]
    assert all(controller.holds())
    assert controller.positions()[:6] == pytest.approx(FAR_FROM_SLEEP, abs=1e-9)


@pytest.mark.parametrize("cls", LOWER_CLASSES)
def test_a_new_connect_clears_the_stop_and_a_lower_then_works(controller, quick, cls: type) -> None:
    _starting_at(controller, FAR_FROM_SLEEP)
    arm = _connected(cls)
    arm.emergency_stop()
    assert arm.lower_to_rest() is False
    assert not controller.recorder.motion_since(0)
    assert arm.connect() is True
    assert arm.lower_to_rest() is True and arm.lower_words is None
    assert controller.positions()[:6] == pytest.approx([0.0] * 6, abs=1e-9)
    assert controller.modes == [Mode.idle] * 7


@pytest.mark.parametrize("cls", LOWER_CLASSES)
def test_a_stop_refuses_only_the_lower_and_an_app_s_next_move_is_still_sent(controller, cls: type) -> None:
    arm = _connected(cls)
    arm.emergency_stop()
    mark = controller.recorder.mark()
    assert arm.move_joints(NEAR, 1.0) is True
    assert "set_arm_positions" in _names(controller, mark)


def _leader() -> widowx.WidowXAILeaderAdapter:
    leader = widowx.WidowXAILeaderAdapter(host="192.168.1.3")
    assert leader.connect() is True
    return leader


def test_the_leader_configures_its_own_end_effector_and_holds(controller) -> None:
    leader = _leader()
    configure = next(args for what, args in _calls(controller) if what == "configure")
    assert configure[1] == "wxai_v0_leader"
    assert leader.torque_mode is TorqueMode.HOLD
    assert leader.SUPPORTED_TORQUE_MODES == {TorqueMode.HOLD, TorqueMode.GRAVITY_COMP}
    assert "set_joint_limits" not in _names(controller)
    assert not controller.recorder.motion_since(0)
    with pytest.raises(UnsupportedTorqueModeError):
        leader.set_torque_mode(TorqueMode.OFF)


def test_the_weightless_mode_is_one_command_and_nothing_more(controller) -> None:
    leader = _leader()
    mark = controller.recorder.mark()
    assert leader.set_torque_mode(TorqueMode.GRAVITY_COMP) is True
    time.sleep(0.3)
    motion = controller.recorder.motion_since(mark)
    assert [(s.what, s.args) for s in motion] == [
        ("set_all_modes", (Mode.external_effort,)), ("set_all_external_efforts", ([0.0] * 7, 0.0, False))]
    assert controller.modes == [Mode.external_effort] * 7
    with pytest.raises(UnsupportedTorqueModeError):
        leader.move_joints(NEAR)
    assert len(leader.get_joint_positions()) == 6


def test_a_stop_puts_the_leader_back_in_hold(controller) -> None:
    leader = _leader()
    assert leader.set_torque_mode(TorqueMode.GRAVITY_COMP) is True
    mark = controller.recorder.mark()
    leader.emergency_stop()
    calls = [(s.what, s.args) for s in controller.recorder.motion_since(mark)]
    assert calls[0] == ("set_all_modes", (Mode.position,))
    assert calls[1][0] == "set_all_positions" and calls[1][1][1:] == (widowx.HOLD_GOAL_S, False)
    assert leader.torque_mode is TorqueMode.HOLD
    assert controller.modes == [Mode.position] * 7


def test_the_leader_in_its_weightless_mode_is_left_where_it_is_at_the_end(controller) -> None:
    leader = _leader()
    assert leader.set_torque_mode(TorqueMode.HOLD) is True
    assert leader.move_joints(NEAR, 1.0) is True
    assert leader.set_torque_mode(TorqueMode.GRAVITY_COMP) is True
    mark = controller.recorder.mark()
    leader.disconnect()
    assert _names(controller, mark) == ["cleanup"]


def test_a_leader_the_driver_moved_in_hold_is_left_where_it_is_at_the_end(controller) -> None:
    leader = _leader()
    assert leader.move_joints(NEAR, 1.0) is True
    mark = controller.recorder.mark()
    leader.disconnect()
    assert _names(controller, mark) == ["cleanup"]
    assert controller.cleanups == [False]
    assert controller.positions()[:6] == pytest.approx(NEAR, abs=widowx.JOINT_TOLERANCE_RAD)


def test_a_stop_during_the_switch_to_weightless_leaves_the_leader_in_hold(controller, monkeypatch) -> None:
    leader = _leader()
    sent = fake_trossen.TrossenArmDriver.set_all_external_efforts

    def stop_meanwhile(self, *args):
        sent(self, *args)
        stopper = threading.Thread(target=leader.emergency_stop, daemon=True)
        stopper.start()
        stopper.join(3.0)

    monkeypatch.setattr(fake_trossen.TrossenArmDriver, "set_all_external_efforts", stop_meanwhile)
    assert leader.set_torque_mode(TorqueMode.GRAVITY_COMP) is False
    assert leader.torque_mode is TorqueMode.HOLD
    assert controller.modes == [Mode.position] * 7
    assert leader.move_joints(NEAR, 1.0) is True


def test_the_leader_takes_joint_moves_in_hold_only(controller) -> None:
    leader = _leader()
    assert leader.move_joints(NEAR, 1.0) is True
    assert leader.move_to_pose((0.3, 0.0, 0.2)) is False
    assert leader.gripper_open() is False and leader.gripper_close() is False


def test_the_rows_run_on_apple_silicon_and_linux_only() -> None:
    for slug in ("trossen_wxai", "trossen_wxai_leader"):
        row = ROBOT_TYPES[slug]
        assert row.works_on("Darwin", "arm64") and not row.works_on("Darwin", "x86_64")
        assert row.works_on("Linux", "x86_64") and row.works_on("Linux", "aarch64")
        assert row.preview and row.stop_effect == "holds" and row.address_kwargs == ("host",)
        assert row.joints == widowx.JOINT_NAMES


def test_the_extra_has_wheels_where_the_row_works() -> None:
    import tomllib

    extras = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]["optional-dependencies"]
    assert extras["trossen_arm"] == [
        "trossen-arm==1.11.0; sys_platform == 'linux' or (sys_platform == 'darwin' and platform_machine == 'arm64')"]


def _urdf() -> list[tuple[float, float]]:
    found = read_urdf_limits(FOLDER / "wxai_follower.urdf")
    return [found[name] for name in widowx.JOINT_NAMES]


def _controller_defaults() -> list[dict]:
    return yaml.safe_load((FOLDER / "default_configurations_wxai_v0.yaml").read_text(encoding="utf-8"))["joint_limits"]


def test_each_source_is_what_the_driver_copied() -> None:
    assert list(widowx.URDF_RAD) == _urdf()
    defaults = _controller_defaults()
    assert list(widowx.CONTROLLER_RAD) == [(d["position_min"], d["position_max"]) for d in defaults[:6]]
    assert list(widowx.CONTROLLER_VELOCITY_RAD_S) == [d["velocity_max"] for d in defaults[:6]]
    assert widowx.CONTROLLER_GRIPPER_M == (defaults[6]["position_min"], defaults[6]["position_max"])
    assert widowx.URDF_GRIPPER_M == read_urdf_limits(FOLDER / "wxai_follower.urdf")["left_carriage_joint"]
    assert [(lo, hi, v, e, t) for lo, hi, v, e, t in fake_trossen.DEFAULT_LIMITS] == [
        (d["position_min"], d["position_max"], d["velocity_max"], d["effort_max"], d["effort_tolerance"])
        for d in defaults]


def test_the_limits_are_the_tighter_of_the_two_less_the_margin() -> None:
    pairs = zip(_urdf(), [(d["position_min"], d["position_max"]) for d in _controller_defaults()[:6]], strict=True)
    expected = [(max(a[0], b[0]) + 0.02, min(a[1], b[1]) - 0.02) for a, b in pairs]
    assert list(widowx.LIMITS_RAD) == expected
    caps = normalize_capabilities(widowx.WidowXAIAdapter.CAPABILITIES)
    assert caps["joint_limits_lo"] == [lo for lo, _ in expected]
    assert caps["joint_limits_hi"] == [hi for _, hi in expected]
    assert widowx.LIMITS_RAD[0] == pytest.approx((-3.0543 + 0.02, 3.0543 - 0.02), abs=1e-4)
    assert widowx.GRIPPER_M == pytest.approx((0.0, 0.04))


def test_each_limit_is_refused_by_the_safety_check() -> None:
    middle = [(lo + hi) / 2 for lo, hi in widowx.LIMITS_RAD]
    assert_each_limit_is_refused(widowx.WidowXAIAdapter, middle)
    assert_each_limit_is_refused(widowx.WidowXAILeaderAdapter, middle)


def test_the_sleep_and_home_poses_are_inside_the_maker_s_limits() -> None:
    for pose in (widowx.SLEEP_RAD, widowx.HOME_RAD):
        for value, (lo, hi) in zip(pose, widowx.SOURCE_RAD, strict=True):
            assert lo <= value <= hi
    for value, (lo, hi) in zip(widowx.HOME_RAD, widowx.LIMITS_RAD, strict=True):
        assert lo <= value <= hi


def test_the_vendored_urdf_is_the_maker_s_without_its_shapes() -> None:
    root = ElementTree.parse(FOLDER / "wxai_follower.urdf").getroot()
    assert not [e.tag for e in root.iter() if e.tag in ("visual", "collision", "mesh", "material", "texture")]
    movable = [j.get("name") for j in root.iter("joint") if j.get("type") == "revolute"]
    assert tuple(movable) == widowx.JOINT_NAMES
    ee = next(j for j in root.iter("joint") if j.get("name") == "ee_gripper")
    assert ee.find("origin").get("xyz") == "0.156062 0 0"


def test_the_source_notes_name_each_file_and_its_hash() -> None:
    notes = (FOLDER / "SOURCE.txt").read_text(encoding="utf-8")
    for name in ("wxai_follower.urdf", "default_configurations_wxai_v0.yaml", "LICENSE"):
        digest = hashlib.sha256((FOLDER / name).read_bytes()).hexdigest()
        assert digest in notes, name
    assert "65c1532e1be3102a8d1c0862a96c7df2b8b1ac49" in notes and "1f36d47d104ad9370eb9a30ac255f682c42449c5" in notes
    notice = (REPO / "NOTICE").read_text(encoding="utf-8")
    assert "monorobot/hal/adapters/trossen_arm/description/" in notice
    assert "trossen-arm 1.11.0" in notice


def _checklist_module():
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location("check_widowx_ai", REPO / "scripts" / "check_widowx_ai.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_widowx_ai"] = module
    spec.loader.exec_module(module)
    return module


check_widowx_ai = _checklist_module()


def _answers(*words: str):
    queue = list(words)
    asked: list[str] = []

    def ask(question: str) -> str:
        asked.append(question)
        return queue.pop(0) if queue else "no"

    return ask, asked


def test_the_checklist_sends_nothing_before_its_first_yes(controller) -> None:
    ask, _ = _answers("yes", "no")
    checklist = check_widowx_ai.Checklist(False, {"host": "192.168.1.2"}, ask=ask, say=lambda _: None)
    assert checklist.run() == 0
    assert controller.recorder.sent == []
    assert [(s.name, s.result) for s in checklist.steps] == [("ready", "PASS"), ("connect", "SKIP")]


def test_the_checklist_records_what_a_refused_connect_said(controller) -> None:
    controller.version = "1.10.0"
    ask, _ = _answers("yes", "yes")
    checklist = check_widowx_ai.Checklist(False, {"host": "192.168.1.2"}, ask=ask, say=lambda _: None)
    assert checklist.run() == 1
    assert fake_trossen.MISMATCH in checklist.report()["arm"]["connect refused"]
    assert not controller.recorder.motion_since(0)


def test_the_follower_checklist_runs_every_step_on_the_stand_in(controller) -> None:
    controller.object_at = 0.01
    ask, asked = _answers("yes", "yes", "yes", "yes", "yes", "yes", "79", "yes", "yes", "yes")
    checklist = check_widowx_ai.Checklist(False, {"host": "192.168.1.2"}, ask=ask, say=lambda _: None)
    assert checklist.run() == 0, [vars(s) for s in checklist.steps]
    assert [s.name for s in checklist.steps] == ["ready", "connect", "joints", "nudge", "stop", "gripper",
                                                 "end after a stop", "app end", "lower"]
    report = checklist.report()
    assert report["arm"]["controller firmware"] == "1.11.1" and report["arm"]["library"] == "1.11.0"
    assert "79 mm" in next(s for s in checklist.steps if s.name == "gripper").saw
    assert controller.cleanups and True not in controller.cleanups
    assert controller.positions()[:6] == pytest.approx([0.0] * 6, abs=0.03)


def test_the_leader_checklist_holds_then_floats_once(controller) -> None:
    ask, _ = _answers("yes", "yes", "yes", "yes", "yes", "yes", "yes", "yes", "no")
    checklist = check_widowx_ai.Checklist(True, {"host": "192.168.1.3"}, ask=ask, say=lambda _: None,
                                          weightless_s=0.2)
    assert checklist.run() == 0, [vars(s) for s in checklist.steps]
    assert ("leader weightless", "PASS") in [(s.name, s.result) for s in checklist.steps]
    efforts = [s for s in controller.recorder.sent if s.what == "set_all_external_efforts"]
    assert len(efforts) == 1 and efforts[0].args == ([0.0] * 7, 0.0, False)


def test_the_leader_checklist_end_leaves_it_where_it_is(controller) -> None:
    ask, asked = _answers("yes", "yes", "yes", "yes", "yes", "yes", "yes", "yes", "yes", "yes")
    checklist = check_widowx_ai.Checklist(True, {"host": "192.168.1.3"}, ask=ask, say=lambda _: None,
                                          weightless_s=0.2)
    assert checklist.run() == 0, [vars(s) for s in checklist.steps]
    assert ("app end", "PASS") in [(s.name, s.result) for s in checklist.steps]
    end = next(question for question in asked if question.startswith("Last: connect again"))
    assert "sleep pose" not in end and "left where it is" in end
    assert controller.positions()[:6] != pytest.approx([0.0] * 6, abs=0.03)


def test_the_checklist_s_lower_step_asks_first_then_lowers_and_records_the_wrist(controller, monkeypatch) -> None:
    monkeypatch.setattr(widowx, "LOWER_SPEED", 1.0)
    # Ready, connect; no nudge, stop or gripper; it stayed; no app end; the Lower, seen, the power cut, the wrist.
    ask, asked = _answers("yes", "yes", "no", "no", "no", "yes", "no", "yes", "yes", "yes", "it dropped 2 cm")
    checklist = check_widowx_ai.Checklist(False, {"host": "192.168.1.2"}, ask=ask, say=lambda _: None)
    checklist.run()
    steps = {s.name: s for s in checklist.steps}
    assert steps["lower"].result == "PASS", steps["lower"].saw
    assert "at the switch to position mode" in steps["lower"].saw
    assert "it may rise first" in next(q for q in asked if q.startswith("Lower:"))
    assert checklist.report()["arm"]["wrist when the power was cut at sleep"] == "it dropped 2 cm"
    assert controller.positions()[:6] == pytest.approx([0.0] * 6, abs=1e-6)


def test_the_checklist_s_lower_step_sends_nothing_when_not_asked(controller) -> None:
    ask, _ = _answers("yes", "yes", "no", "no", "no", "yes", "no", "no")
    checklist = check_widowx_ai.Checklist(False, {"host": "192.168.1.2"}, ask=ask, say=lambda _: None)
    checklist.run()
    assert ("lower", "SKIP") in [(s.name, s.result) for s in checklist.steps]
    assert not controller.recorder.motion_since(0)

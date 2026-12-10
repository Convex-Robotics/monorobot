"""Unit tests for the simulated SO-101 pair (``monorobot.hal.adapters.sim_so101``), in process."""

from __future__ import annotations

import inspect
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from monorobot.hal.adapters.hf_so101 import SO101FollowerAdapter, SO101LeaderAdapter
from monorobot.hal.adapters.hf_so101.follower import ARM_MOTOR_NAMES, REST_POSE_DEG
from monorobot.hal.adapters.sim_so101 import SimSO101FollowerAdapter, SimSO101LeaderAdapter, _state
from monorobot.hal.adapters.sim_so101._arm import MAX_SPEED_DEG_S, SimArm
from monorobot.hal.base import TorqueMode, UnsupportedTorqueModeError
from monorobot.hal.registry import get_adapter_class, get_ports, list_robots, load_adapter
from tests.waiting import until

pytestmark = pytest.mark.timeout(60)

REPO_ROOT = Path(__file__).resolve().parents[2]
CONTRACT_KEYS = [
    "schema", "type", "joints_deg", "gripper", "torque", "held", "connected", "calibrated_at", "updated_at",
]
REST_DEG = np.array(
    [0.0, REST_POSE_DEG["shoulder_lift"], REST_POSE_DEG["elbow_flex"], REST_POSE_DEG["wrist_flex"], 0.0],
)


@pytest.fixture
def make(tmp_path):
    """Build a simulated arm on ``tmp_path``; every one built is disconnected at the end."""
    made = []

    def build(cls=SimSO101FollowerAdapter, robot_id: str = "sim-follower-1", **kwargs):
        kwargs.setdefault("time_scale", 20.0)
        adapter = cls(robot_id, state_dir=tmp_path, **kwargs)
        made.append(adapter)
        return adapter

    yield build
    for adapter in made:
        adapter.disconnect()


def _file(tmp_path: Path, robot_id: str = "sim-follower-1") -> dict:
    return json.loads((tmp_path / f"{robot_id}.json").read_text())


def _deg(adapter) -> np.ndarray:
    return np.degrees(adapter.get_joint_positions())


def _wait(condition, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "condition not met in time"
        time.sleep(0.01)


def _public(cls) -> dict[str, object]:
    return {name: getattr(cls, name) for name in dir(cls) if not name.startswith("_") and not name.isupper()}


@pytest.mark.parametrize(("sim", "real", "slug"), [
    (SimSO101FollowerAdapter, SO101FollowerAdapter, "hf_so101_follower"),
    (SimSO101LeaderAdapter, SO101LeaderAdapter, "hf_so101_leader"),
])
def test_the_simulated_pair_looks_like_the_real_one(sim, real, slug) -> None:
    assert sim.__bases__ == real.__bases__
    assert getattr(sim, "CAPABILITIES", None) == getattr(real, "CAPABILITIES", None)
    assert sim.DISCONNECT_TIMEOUT_S == real.DISCONNECT_TIMEOUT_S
    sim_public, real_public = _public(sim), _public(real)
    assert set(sim_public) == set(real_public)
    for name, member in real_public.items():
        if callable(member):
            assert list(inspect.signature(sim_public[name]).parameters) == list(
                inspect.signature(member).parameters
            ), name
    assert sim.SIMULATED is True
    assert sim.STANDS_IN_FOR == slug


def test_the_leader_supports_the_real_leaders_torque_modes() -> None:
    assert SimSO101LeaderAdapter.SUPPORTED_TORQUE_MODES == SO101LeaderAdapter.SUPPORTED_TORQUE_MODES


def test_the_pair_is_registered() -> None:
    assert {"sim_so101_follower", "sim_so101_leader"} <= set(list_robots())
    assert get_adapter_class("sim_so101_follower") is SimSO101FollowerAdapter
    assert get_adapter_class("sim_so101_leader") is SimSO101LeaderAdapter
    cmd, tel = get_ports("sim_so101_follower")
    assert cmd != tel


def test_load_adapter_builds_one(tmp_path) -> None:
    arm = load_adapter("sim_so101_follower", robot_id="sim-follower-9", state_dir=str(tmp_path), time_scale=20.0)
    try:
        assert arm.connect()
        assert len(arm.get_joint_positions()) == len(ARM_MOTOR_NAMES)
    finally:
        arm.disconnect()
    assert _file(tmp_path, "sim-follower-9")["type"] == "sim_so101_follower"


def test_importing_and_running_it_loads_no_lerobot_and_no_serial(tmp_path) -> None:
    code = (
        "import sys\n"
        "from monorobot.hal.adapters.sim_so101 import SimSO101FollowerAdapter, SimSO101LeaderAdapter\n"
        "assert 'lerobot' not in sys.modules and 'serial' not in sys.modules\n"
        f"arm = SimSO101FollowerAdapter('sim-follower-1', state_dir={str(tmp_path)!r}, time_scale=20)\n"
        "assert arm.connect()\n"
        "arm.get_telemetry(); arm.move_to_pose((0.25, 0.0, 0.15)); arm.disconnect()\n"
        "print(sorted(m for m in ('lerobot', 'serial', 'placo') if m in sys.modules))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO_ROOT, timeout=60)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "[]"


def test_every_joint_moves_at_most_at_the_speed_cap_and_they_arrive_together(tmp_path) -> None:
    arm = SimArm(slug="sim_so101_follower", label="test", robot_id="a", state_dir=tmp_path, time_scale=1.0,
                 start_pose_deg=np.zeros(5))
    arm.torque_on = True
    arm.set_goal([90.0, -45.0, 0.0, 30.0, 0.0])
    arm.step(0.1)
    assert np.allclose(arm.q, [18.0, -9.0, 0.0, 6.0, 0.0])      # the farthest joint at 180 deg/s
    for _ in range(3):
        arm.step(0.1)
    assert arm.q[0] == pytest.approx(72.0) and arm.moving
    arm.step(0.1)
    assert np.allclose(arm.q, [90.0, -45.0, 0.0, 30.0, 0.0]) and arm.reached()
    arm.torque_on = False
    arm.set_goal([0.0] * 5)
    arm.step(1.0)
    assert arm.q[0] == 90.0 and not arm.moving                    # no torque, no motion


def test_goals_past_a_joint_limit_stop_at_it(tmp_path) -> None:
    arm = SimArm(slug="sim_so101_follower", label="test", robot_id="a", state_dir=tmp_path, time_scale=1.0,
                 start_pose_deg=np.zeros(5))
    arm.set_goal([500.0, -500.0, 0.0, 0.0, 0.0])
    assert arm.goal[0] == pytest.approx(110.0, abs=0.01) and arm.goal[1] == pytest.approx(-100.0, abs=0.01)


def test_a_live_move_takes_as_long_as_the_cap_says(make) -> None:
    arm = make(time_scale=2.0)
    assert arm.connect()
    start = _deg(arm)
    goal = start.copy()
    goal[0] += 90.0
    began = time.monotonic()
    assert arm.move_joints(list(np.radians(goal)))
    _wait(lambda: np.allclose(_deg(arm), goal, atol=1e-6))
    took = time.monotonic() - began
    assert took >= 90.0 / MAX_SPEED_DEG_S / 2.0 * 0.9


def _to_work_pose(arm) -> None:
    work = np.radians([0.0, -40.0, 20.0, 20.0, 0.0])
    arm.move_joints(list(work))
    _wait(lambda: np.allclose(arm.get_joint_positions(), work))


def test_move_to_pose_reaches_the_target(make) -> None:
    arm = make()
    assert arm.connect()
    _to_work_pose(arm)
    assert arm.move_to_pose((0.25, 0.05, 0.15), speed=0.2)
    position, _ = arm.get_end_effector_pose()
    assert np.allclose(position, [0.25, 0.05, 0.15], atol=0.002)


def test_a_pose_out_of_reach_leaves_the_arm_where_it_was(make) -> None:
    arm = make()
    assert arm.connect()
    _to_work_pose(arm)
    before = _deg(arm)
    assert arm.move_to_pose((0.8, 0.0, 0.1)) is False
    time.sleep(0.05)
    assert np.allclose(_deg(arm), before)


def test_the_gripper_and_the_teleop_path(make) -> None:
    arm = make()
    assert arm.connect()
    assert arm.gripper_close()
    _wait(lambda: arm.gripper_get_width() == 0.0)
    target = np.radians([10.0, -40.0, 50.0, 20.0, 5.0])     # far from rest: streamed, as teleop does
    _wait(lambda: arm.send_teleop_action(list(target), 0.4) and np.allclose(arm.get_joint_positions(), target)
          and arm.gripper_get_width() == pytest.approx(0.4))
    assert arm.get_telemetry().gripper == pytest.approx(0.6)       # telemetry: 0 open, 1 closed
    with pytest.raises(ValueError):
        arm.send_teleop_action(list(target), 1.5)
    with pytest.raises(ValueError):
        arm.move_joints([0.0] * 4)


def test_telemetry_has_extra_about_once_a_second(make) -> None:
    follower = make()
    leader = make(SimSO101LeaderAdapter, "sim-leader-1")
    assert follower.connect() and leader.connect()
    first = follower.get_telemetry()
    assert first.extra == {"supply_v": 12.0, "max_temp_c": 30.0}
    assert first.robot == "sim_so101_follower" and len(first.joints) == 5 and len(first.pose) == 7
    assert follower.get_telemetry().extra is None
    assert leader.get_telemetry().extra == {"supply_v": 5.0, "max_temp_c": 28.0}
    time.sleep(1.05)
    assert follower.get_telemetry().extra is not None
    assert "extra" in first.model_dump()


def test_a_stop_freezes_the_arm_and_disconnect_keeps_it_holding(make, tmp_path) -> None:
    arm = make(time_scale=1.0)
    assert arm.connect()
    goal = _deg(arm)
    goal[0] += 100.0
    # A teleop stream that starts 100 degrees away is cut to 10 from the arm call after call; each call returns at once.
    _wait(lambda: arm.send_teleop_action(list(np.radians(goal)), 1.0) and _deg(arm)[0] > 15.0)
    arm.emergency_stop()
    frozen = _deg(arm)
    time.sleep(0.1)
    assert np.allclose(_deg(arm), frozen)
    assert 0.0 < frozen[0] < 100.0
    arm.disconnect()
    state = _file(tmp_path)
    assert (state["torque"], state["held"]) == ("on", True)
    assert np.allclose(state["joints_deg"], frozen, atol=0.01)


def test_a_command_before_the_stop_is_not_sent_after_it(make) -> None:
    arm = make()
    assert arm.connect()
    arm._stop_count += 1                    # as if a stop came while the command waited
    assert arm._send(np.zeros(5), None, arm._stop_count - 1) is False


def test_on_exit_rest_folds_to_the_rest_pose_and_turns_torque_off(make, tmp_path) -> None:
    arm = make(on_exit="rest")
    assert arm.connect()
    target = np.radians([30.0, -20.0, 30.0, 10.0, 15.0])
    arm.move_joints(list(target))
    _wait(lambda: np.allclose(arm.get_joint_positions(), target))
    arm.disconnect()
    state = _file(tmp_path)
    assert (state["torque"], state["held"]) == ("off", False)
    # REST_POSE_DEG names three joints; the pan and the wrist roll stay where they were.
    assert np.allclose(state["joints_deg"], [30.0, -98.0, 94.0, -94.0, 15.0], atol=0.01)


def test_a_command_after_a_stop_lets_on_exit_rest_fold_again(make, tmp_path) -> None:
    arm = make(rest_pose_deg=[0.0, -90.0, 90.0, -90.0, 0.0])
    assert arm.connect()
    arm.emergency_stop()
    arm.move_joints([0.0, 0.0, 0.0, 0.0, 0.0])
    _wait(lambda: np.allclose(arm.get_joint_positions(), 0.0))
    arm.disconnect()
    state = _file(tmp_path)
    assert state["torque"] == "off"
    assert np.allclose(state["joints_deg"], [0.0, -90.0, 90.0, -90.0, 0.0], atol=0.01)


def test_a_stop_during_the_fold_holds_where_it_stopped(make, tmp_path) -> None:
    arm = make(time_scale=1.0)
    assert arm.connect()
    arm.move_joints([0.0, 0.0, 0.0, 0.0, 0.0])
    _wait(lambda: np.allclose(arm.get_joint_positions(), 0.0), timeout=5.0)
    folding = threading.Thread(target=arm.disconnect)
    folding.start()                         # 98 degrees at 30 deg/s: over 3 s
    time.sleep(0.4)
    arm.emergency_stop()
    folding.join(timeout=5.0)
    assert not folding.is_alive()
    state = _file(tmp_path)
    assert (state["torque"], state["held"]) == ("on", True)
    assert -60.0 < state["joints_deg"][1] < -1.0    # on its way, not at rest


def test_a_stop_that_has_begun_when_the_app_ends_keeps_the_arm_holding(make, tmp_path) -> None:
    """A stop counts itself first, then freezes the arm: a disconnect in between must not fold the arm."""
    arm = make()
    assert arm.connect()
    arm.move_joints([0.0, 0.0, 0.0, 0.0, 0.0])
    _wait(lambda: np.allclose(arm.get_joint_positions(), 0.0))
    arm._stop_count += 1                    # what emergency_stop() does first, before it takes the arm's lock
    arm.disconnect()
    state = _file(tmp_path)
    assert (state["torque"], state["held"]) == ("on", True)
    assert np.allclose(state["joints_deg"], 0.0, atol=0.01)          # never moved toward rest
    assert arm.exit_effect == "hold"


@pytest.mark.parametrize("how", ["_stop_and_latch", "emergency_stop"])
def test_a_stop_between_the_folds_two_checks_still_holds(make, tmp_path, how: str) -> None:
    """A stop's freeze sets the goal where the arm is, so a stop that lands between the fold's ``stopped()`` and
    ``reached()`` checks makes ``reached()`` true whether or not the arm got there: it must still hold, torque on."""
    arm = make(time_scale=1.0)
    assert arm.connect()
    arm.move_joints([0.0, 0.0, 0.0, 0.0, 0.0])
    _wait(lambda: np.allclose(arm.get_joint_positions(), 0.0), timeout=5.0)
    sim = arm._arm
    real_reached = sim.reached
    frozen: list[np.ndarray] = []

    def reached() -> bool:
        if not frozen:                                     # the wait's first look, after its stopped() check
            stopper = threading.Thread(target=getattr(arm, how))
            stopper.start()
            stopper.join()
            with sim.lock:
                frozen.append(sim.q.copy())
        return real_reached()

    sim.reached = reached                                  # what wait_until_reached calls
    arm.disconnect()                                       # on_exit="rest": the fold
    state = _file(tmp_path)
    assert frozen, "the fold never waited for the arm"
    assert frozen[0][1] < -80.0                            # the stream was sent: the arm was near rest (-98)
    np.testing.assert_allclose(state["joints_deg"], frozen[0], atol=0.01)     # held where the stop froze it
    assert (state["torque"], state["held"]) == ("on", True)
    assert arm.exit_effect == "hold"


@pytest.mark.parametrize("how", ["_stop_and_latch", "emergency_stop"])
def test_a_stop_after_the_fold_reached_rest_still_keeps_torque_on(make, tmp_path, how: str) -> None:
    """A stop that lands after the fold's last check, before torque goes off: the arm holds at rest, torque on,
    and says so, as serve's Stop says it does."""
    arm = make()
    assert arm.connect()
    real_move = arm._move_to_rest

    def move_then_stop(stop_count: int) -> bool:
        done = real_move(stop_count)
        getattr(arm, how)()                                # right after the fold's own last check
        return done

    arm._move_to_rest = move_then_stop
    arm.disconnect()
    state = _file(tmp_path)
    assert np.allclose(state["joints_deg"], REST_DEG, atol=0.5)
    assert (state["torque"], state["held"]) == ("on", True)
    assert arm.exit_effect == "hold"


@pytest.mark.parametrize("on_exit", ["rest", "release"])
def test_a_latched_arm_sends_no_goal_and_holds_at_its_end(make, tmp_path, on_exit: str) -> None:
    """The driver's stop_and_latch reaches the adapter: a call that read its stop count after the stop goes nowhere."""
    arm = make(on_exit=on_exit)
    assert arm.connect()
    arm.move_joints([0.0, 0.0, 0.0, 0.0, 0.0])
    _wait(lambda: np.allclose(arm.get_joint_positions(), 0.0))
    arm._stop_and_latch()
    assert arm.move_joints([0.3, 0.0, 0.0, 0.0, 0.0]) is False      # began after the stop: refused all the same
    assert arm.send_teleop_action([0.3, 0.0, 0.0, 0.0, 0.0], 0.5) is False
    time.sleep(0.1)
    assert np.allclose(arm.get_joint_positions(), 0.0)
    arm.disconnect()
    state = _file(tmp_path)
    assert (state["torque"], state["held"]) == ("on", True)          # it holds whatever on_exit says
    assert arm.exit_effect == "hold"


@pytest.mark.parametrize(("on_exit", "torque", "held"), [("hold", "on", True), ("release", "off", False)])
def test_on_exit_hold_and_release(make, tmp_path, on_exit: str, torque: str, held: bool) -> None:
    arm = make(on_exit=on_exit)
    assert arm.connect()
    target = np.radians([20.0, -30.0, 40.0, 0.0, 0.0])
    arm.move_joints(list(target))
    _wait(lambda: np.allclose(arm.get_joint_positions(), target))
    arm.disconnect()
    state = _file(tmp_path)
    assert (state["torque"], state["held"]) == (torque, held)
    assert np.allclose(state["joints_deg"], np.degrees(target), atol=0.01)


def _held_file(tmp_path: Path, joints: list[float]) -> None:
    _state.update_state(tmp_path / "sim-follower-1.json", {
        "type": "sim_so101_follower", "joints_deg": joints, "gripper": 0.3, "torque": "on", "held": True,
    })


def test_attach_starts_from_the_saved_pose_without_a_change(make, tmp_path, caplog) -> None:
    _held_file(tmp_path, [12.0, -20.0, 30.0, 5.0, -7.0])
    arm = make(connect_mode="attach")
    with caplog.at_level("WARNING"):
        assert arm.connect()
    assert np.allclose(_deg(arm), [12.0, -20.0, 30.0, 5.0, -7.0])
    assert arm.gripper_get_width() == pytest.approx(0.3)
    time.sleep(0.1)
    assert np.allclose(_deg(arm), [12.0, -20.0, 30.0, 5.0, -7.0])
    assert not [r for r in caplog.records if "sag" in r.getMessage()]
    assert _file(tmp_path)["torque"] == "on"


def test_configure_on_a_holding_arm_takes_over_without_letting_go(make, tmp_path, caplog) -> None:
    _held_file(tmp_path, [12.0, -20.0, 30.0, 5.0, -7.0])
    arm = make(connect_mode="configure")
    torque_written: list[str] = []
    write = arm._arm.write

    def recording_write():
        state = write()
        torque_written.append(state["torque"])
        return state

    arm._arm.write = recording_write
    with caplog.at_level("INFO"):
        assert arm.connect()
    lines = [r for r in caplog.records if "found the arm holding; taking over without letting go" in r.getMessage()]
    assert [r.levelname for r in lines] == ["INFO"]
    assert not [r for r in caplog.records if "sag" in r.getMessage()]
    assert torque_written and set(torque_written) == {"on"}   # never off, not even for a moment
    time.sleep(0.1)
    assert np.allclose(_deg(arm), [12.0, -20.0, 30.0, 5.0, -7.0])
    assert _file(tmp_path)["torque"] == "on"


def test_a_new_arm_configures_without_the_holding_line(make, caplog) -> None:
    arm = make(connect_mode="configure")
    with caplog.at_level("INFO"):
        assert arm.connect()
    assert "found the arm holding" not in caplog.text


CUT_LINE = ("sim: a goal {0} degrees from where the arm is was cut to {1} degrees from it; the arm lags its goals "
            "(blocked, overloaded, or sent a far goal) and catches up {1} degrees a goal")


def test_the_first_far_teleop_goal_is_cut_to_10_degrees_from_the_arm_never_a_big_goal(make, caplog) -> None:
    """As on the real follower: the first teleop goal after connect() starts a stream, so it gets the 10 degree cut."""
    arm = make()
    assert arm.connect()
    assert arm.big_goals == arm.cut_goals == 0
    here = _deg(arm)
    goal = here + [60.0, 89.0, 0.0, 4.0, 0.0]
    with caplog.at_level("WARNING"):
        assert arm.send_teleop_action(list(np.radians(goal)), 1.0)    # unpaced: one goal
    np.testing.assert_allclose(arm._arm.goal, here + [10.0, 10.0, 0.0, 4.0, 0.0], atol=1e-6)
    assert (arm.big_goals, arm.cut_goals) == (0, 1)
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert warnings == [CUT_LINE.format(89, 10)]
    assert "single goal" not in caplog.text


def test_a_teleop_goal_that_jumps_more_than_10_degrees_is_cut_to_10_degrees_from_the_arm(make, caplog) -> None:
    arm = make()
    assert arm.connect()
    here = _deg(arm)
    assert arm.send_teleop_action(list(np.radians(here)), 1.0)     # a stream starts at the arm
    goal = here + [0.0, 150.0, 0.0, 4.0, 0.0]               # then jumps: shoulder_lift -98 to 52
    with caplog.at_level("WARNING"):
        assert arm.send_teleop_action(list(np.radians(goal)), 1.0)
    np.testing.assert_allclose(arm._arm.goal, here + [0.0, 10.0, 0.0, 4.0, 0.0], atol=1e-6)
    assert (arm.big_goals, arm.cut_goals) == (0, 1)
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert warnings == [CUT_LINE.format(150, 10)]


def test_a_small_goal_is_neither_logged_nor_counted(make, caplog) -> None:
    arm = make()
    assert arm.connect()
    goal = _deg(arm)
    goal[0] += 2.0
    with caplog.at_level("WARNING"):
        assert arm.move_joints(list(np.radians(goal)))
        assert arm.send_teleop_action(list(np.radians(goal)), 0.5)
        assert arm.gripper_open()
    assert arm.big_goals == 0
    assert "single goal" not in caplog.text


def test_a_far_teleop_stream_is_approached_10_degrees_a_goal_never_a_big_goal(make) -> None:
    """A far leader copied as it is read: 10 degrees a goal from the arm until the arm is near, then the stream is
    steady and the rest goes out whole, the first whole goal within 20 degrees of the arm."""
    arm = make(time_scale=1.0, on_exit="hold")                # no fold at the end, in real time
    assert arm.connect()
    goal = _deg(arm)
    goal[1] += 135.4                                        # shoulder_lift -98 to 37.4
    leads = []
    for _ in range(300):
        with arm._arm.lock:                   # the arm as the goal was measured from: no step between
            assert arm.send_teleop_action(list(np.radians(goal)), 0.0)
            leads.append(float(np.max(np.abs(arm._arm.goal - arm._arm.q))))
        if np.allclose(_deg(arm), goal, atol=1e-6):
            break
        time.sleep(0.01)
    assert np.allclose(_deg(arm), goal, atol=1e-6)
    assert leads[0] == pytest.approx(10.0) and max(leads) <= 20.0 + 1e-9
    assert arm.big_goals == 0 and arm.cut_goals >= 3


def test_folding_to_rest_on_exit_is_not_a_big_goal(make) -> None:
    arm = make()
    assert arm.connect()
    goal = _deg(arm)
    for _ in range(3):   # small steps far from rest
        goal[1] += 15.0
        assert arm.move_joints(list(np.radians(goal)))
        _wait(lambda: np.allclose(_deg(arm), goal, atol=0.5))
    assert arm.big_goals == 0
    arm.disconnect()   # rest: a slow capped move, not a single goal
    assert arm.big_goals == 0


def test_a_new_arm_starts_folded_at_rest(make, tmp_path) -> None:
    arm = make()
    assert arm.connect()
    assert np.allclose(_deg(arm), REST_DEG)
    state = _file(tmp_path)
    assert list(state) == CONTRACT_KEYS
    assert state["schema"] == "monorobot-sim/1" and state["type"] == "sim_so101_follower"
    assert (state["connected"], state["calibrated_at"], state["torque"], state["held"]) == (True, None, "on", False)
    assert isinstance(state["updated_at"], int)
    assert (tmp_path / "sim-follower-1.json").stat().st_mode & 0o777 == 0o600


def test_the_default_state_dir_is_under_the_monorobot_home(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("MONOROBOT_HOME", str(tmp_path / "home"))
    assert _state.state_path("sim-leader-2") == tmp_path / "home" / "sim" / "sim-leader-2.json"


def test_unplugging_makes_every_call_fail_like_a_real_unplug(make, tmp_path) -> None:
    arm = make()
    assert arm.connect()
    path = tmp_path / "sim-follower-1.json"
    _state.update_state(path, {"connected": False})          # serve: POST /simulate unplug
    _wait(lambda: not arm.is_connected(), timeout=2.0)
    for call in (arm.get_joint_positions, arm.get_telemetry, arm.gripper_get_width, arm.move_to_home):
        with pytest.raises(RuntimeError, match="not connected"):
            call()
    arm.emergency_stop()        # always safe
    arm.disconnect()
    assert _file(tmp_path)["connected"] is False
    again = make()
    assert again.connect() is False                          # still unplugged
    _state.update_state(path, {"connected": True})
    assert again.connect() is True


def test_two_writers_never_lose_each_others_fields(tmp_path) -> None:
    path = tmp_path / "sim-follower-1.json"
    rounds = 150
    errors: list[BaseException] = []

    def adapter() -> None:
        try:
            for i in range(rounds):
                _state.update_state(path, {"type": "sim_so101_follower", "joints_deg": [float(i)] * 5,
                                           "gripper": 0.5, "torque": "on", "held": False})
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def serve() -> None:
        try:
            for i in range(rounds):
                _state.update_state(path, {"connected": i % 2 == 1, "calibrated_at": i})
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=adapter), threading.Thread(target=serve)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    state = json.loads(path.read_text())
    assert state["connected"] is True and state["calibrated_at"] == rounds - 1
    assert state["joints_deg"] == [float(rounds - 1)] * 5
    assert not list(tmp_path.glob("*.tmp")) and not list(tmp_path.glob(".*.tmp"))


def test_serve_writing_connected_survives_a_live_adapter(make, tmp_path) -> None:
    arm = make()
    assert arm.connect()
    path = tmp_path / "sim-follower-1.json"
    stop = threading.Event()

    def adapter_writes() -> None:
        while not stop.is_set():
            arm._arm.write()

    writer = threading.Thread(target=adapter_writes)
    writer.start()
    try:
        for i in range(50):
            _state.update_state(path, {"calibrated_at": i})
    finally:
        stop.set()
        writer.join()
    assert _file(tmp_path)["calibrated_at"] == 49
    assert arm.is_connected()


@pytest.mark.parametrize("kwargs", [
    {"on_exit": "fold"},
    {"connect_mode": "takeover"},
    {"rest_pose_deg": [0.0, -98.0, 94.0]},
    {"rest_pose_deg": [0.0, -150.0, 94.0, -94.0, 0.0]},
    {"rest_pose_deg": [0.0, float("nan"), 94.0, -94.0, 0.0]},
    {"time_scale": 0},
    {"time_scale": True},
])
def test_bad_settings_are_refused(tmp_path, kwargs) -> None:
    with pytest.raises(ValueError):
        SimSO101FollowerAdapter("sim-follower-1", state_dir=tmp_path, **kwargs)


@pytest.mark.parametrize("robot_id", ["", "../escape", "a/b", "x" * 65, 7])
def test_a_robot_id_that_is_not_an_id_is_refused(tmp_path, robot_id) -> None:
    with pytest.raises(ValueError, match="robot_id"):
        SimSO101FollowerAdapter(robot_id, state_dir=tmp_path)


def test_the_real_arms_settings_are_accepted_and_ignored(make) -> None:
    follower = make(port="/dev/cu.not-opened", use_default_calibration=True, calibration_path="/nowhere.json",
                    require_calibration=False, max_relative_target=10, calibrate_on_connect=False)
    leader = make(SimSO101LeaderAdapter, "sim-leader-1", port="/dev/cu.not-opened", initial_torque_mode="hold")
    assert follower.connect() and leader.connect()
    assert leader.torque_mode == TorqueMode.OFF


def test_the_leader_has_torque_off_and_a_hand_moves_it(make, tmp_path) -> None:
    leader = make(SimSO101LeaderAdapter, "sim-leader-1")
    assert leader.connect()
    assert leader.torque_mode == TorqueMode.OFF
    first = _deg(leader)
    until(lambda: not np.allclose(_deg(leader), first, atol=1.0), "the hand to move the leader")   # 0.2 s: 4 sim s
    state = _file(tmp_path, "sim-leader-1")
    assert (state["type"], state["torque"], state["held"]) == ("sim_so101_leader", "off", False)
    with pytest.raises(UnsupportedTorqueModeError):
        leader.move_joints([0.0] * 5)


def test_a_still_leader_stays_put(make) -> None:
    leader = make(SimSO101LeaderAdapter, "sim-leader-1", motion="still")
    assert leader.connect()
    first = _deg(leader)
    time.sleep(0.2)
    assert np.allclose(_deg(leader), first)


def test_the_leader_holds_and_follows_goals_then_a_stop_turns_torque_off(make, tmp_path) -> None:
    leader = make(SimSO101LeaderAdapter, "sim-leader-1", on_exit="hold")
    assert leader.connect()
    assert leader.set_torque_mode("hold")
    target = np.radians([10.0, -30.0, 30.0, 10.0, 0.0])
    assert leader.move_joints(list(target))
    _wait(lambda: np.allclose(leader.get_joint_positions(), target))
    leader.emergency_stop()
    assert leader.torque_mode == TorqueMode.OFF
    with pytest.raises(UnsupportedTorqueModeError):
        leader.move_joints(list(target))
    leader.disconnect()                    # in OFF, on_exit does nothing: torque stays off
    assert _file(tmp_path, "sim-leader-1")["torque"] == "off"
    with pytest.raises(UnsupportedTorqueModeError):
        SimSO101LeaderAdapter("sim-leader-1", state_dir=tmp_path).set_torque_mode("gravity_comp")


def test_a_holding_leader_with_on_exit_hold_keeps_torque_on(make, tmp_path) -> None:
    leader = make(SimSO101LeaderAdapter, "sim-leader-1", on_exit="hold", motion="still")
    assert leader.connect()
    leader.set_torque_mode(TorqueMode.TRACK)
    leader.disconnect()
    state = _file(tmp_path, "sim-leader-1")
    assert (state["torque"], state["held"]) == ("on", True)
    again = make(SimSO101LeaderAdapter, "sim-leader-1", motion="still")
    assert again.connect()
    assert _file(tmp_path, "sim-leader-1")["torque"] == "off"     # a leader's torque is off after connect


@pytest.mark.parametrize(("mode", "on_exit", "effect", "torque"), [
    (TorqueMode.OFF, "rest", "release", "off"),
    (TorqueMode.HOLD, "rest", "rest", "off"),
    (TorqueMode.TRACK, "hold", "hold", "on"),
    (TorqueMode.HOLD, "release", "release", "off"),
])
def test_the_leader_says_what_its_end_left_it_doing(make, tmp_path, mode, on_exit, effect, torque) -> None:
    """As the real leader does (``exit_effect``), so serve reads a leader that holds, torque on, as holding."""
    leader = make(SimSO101LeaderAdapter, "sim-leader-1", on_exit=on_exit, motion="still")
    assert leader.connect()
    leader.set_torque_mode(mode)
    leader.disconnect()
    assert leader.exit_effect == effect
    assert _file(tmp_path, "sim-leader-1")["torque"] == torque


def test_the_ikpy_chain_solves_what_it_computes() -> None:
    from monorobot.hal.adapters.sim_so101.follower import sim_kinematics

    kin = sim_kinematics()
    assert kin.joint_names == list(ARM_MOTOR_NAMES)
    # All zeros: the arm straight out in front, as the URDF puts it.
    assert np.allclose(kin.fk(np.zeros(5))[:3, 3], [0.391, 0.0, 0.226], atol=0.001)
    q = np.radians([10.0, -40.0, 50.0, 20.0, 0.0])
    target = kin.fk(q)
    solved, iterations, error = kin.ik_converge(target, np.radians([0.0, -30.0, 40.0, 10.0, 0.0]),
                                                orientation_weight=0.0, pos_tol_m=5e-4)
    assert error < 5e-4 and iterations == 1
    assert np.allclose(kin.fk(solved)[:3, 3], target[:3, 3], atol=5e-4)
    far = np.eye(4)
    far[:3, 3] = [0.8, 0.0, 0.1]
    _, iterations, error = kin.ik_converge(far, q, orientation_weight=0.0, max_iters=50)
    assert error > 0.1 and iterations == 50
    with pytest.raises(ValueError):
        kin.fk(np.zeros(4))


def test_the_ikpy_chain_checks_the_urdf() -> None:
    from monorobot.hal.adapters.hf_so101.follower import _URDF_PATH
    from monorobot.hal.kinematics import URDFChainKinematics

    with pytest.raises(ValueError, match="no link"):
        URDFChainKinematics(_URDF_PATH, ARM_MOTOR_NAMES, target_frame="nowhere")
    with pytest.raises(ValueError, match="moves"):
        URDFChainKinematics(_URDF_PATH, ARM_MOTOR_NAMES[:4])
    with pytest.raises(FileNotFoundError):
        URDFChainKinematics(_URDF_PATH.with_name("missing.urdf"), ARM_MOTOR_NAMES)

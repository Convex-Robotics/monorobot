"""The SO-101 leader caps every goal it sends at 10 degrees from where the arm is (``pacing.MAX_LEAD_DEG``).

An STS3215 goes to a far goal at full speed. Every goal, on the real leader and the simulated one, is measured from
where the arm is in the same bus step and cut to 10 degrees from it; a move the arm can't follow gives up and holds.
"""

from __future__ import annotations

import json
import logging
import math
import time
from types import SimpleNamespace
from unittest.mock import call

import numpy as np
import pytest

from monorobot.hal import pacing
from monorobot.hal.adapters.hf_so101 import follower as follower_module
from monorobot.hal.adapters.hf_so101.follower import ARM_MOTOR_NAMES, GRIPPER_MOTOR_NAME, SO101FollowerAdapter
from monorobot.hal.adapters.hf_so101.leader import SO101LeaderAdapter
from monorobot.hal.adapters.sim_so101 import SimSO101LeaderAdapter
from monorobot.hal.adapters.sim_so101._arm import MAX_SPEED_DEG_S
from monorobot.hal.base import TorqueMode, UnsupportedTorqueModeError
from monorobot.hal.pacing import CATCH_UP_S, MAX_LEAD_DEG

from .test_so101_fold_at_rest import REST_DEG, TOL, _Servos, _start
from .test_so101_follower_adapter import instant_moves, no_hf_cache_variables  # noqa: F401 — fixtures
from .test_so101_leader_adapter import fake_leader  # noqa: F401 — fixture

MOTORS = (*ARM_MOTOR_NAMES, GRIPPER_MOTOR_NAME)
PAN = 0
WORK_DEG = np.array([60.0, 40.0, -30.0, 60.0, 30.0])     # 138, 124 and 154 degrees from rest on three joints
LEADER_CALIBRATION = json.loads(
    (follower_module._PACKAGED_DEFAULT_CALIBRATION.parent / "leader_default.json").read_text()
)


def _units_a_degree(name: str) -> float:
    """lerobot's -100..100 units in one degree of ``name``, with the packaged leader calibration's range."""
    entry = LEADER_CALIBRATION[name]
    return 200.0 * 4095 / (360.0 * (entry["range_max"] - entry["range_min"]))


def _rad(degrees) -> list[float]:
    return [math.radians(v) for v in degrees]


@pytest.fixture
def clock(request):
    return request.getfixturevalue("instant_moves")


@pytest.fixture
def leader(request, clock):
    """``make(start, mode=HOLD, **kwargs)``: a connected leader in ``mode`` on ``_Servos`` at ``start`` (lerobot
    units), and its events (torque off, the port closing). ``servos.leads``: each goal's distance from the arm."""
    _, device = request.getfixturevalue("fake_leader")

    def make(start, mode=TorqueMode.HOLD, **kwargs):
        events: list = []
        per_degree = None
        if not kwargs.get("use_degrees", True):
            per_degree = [_units_a_degree(name) for name in ARM_MOTOR_NAMES]
            device.bus.calibration = {
                name: SimpleNamespace(range_min=entry["range_min"], range_max=entry["range_max"])
                for name, entry in LEADER_CALIBRATION.items()
            }
        servos = _Servos(clock, start, per_degree)
        device.get_action.return_value = None
        device.get_action.side_effect = servos.read
        device.registers["present"] = servos.present
        device.send_feedback.side_effect = servos.write
        device.disable_torque.side_effect = lambda: events.append("torque off")

        def disconnect():
            events.append("disconnect")       # SOLeader.disconnect() turns torque off, then closes the port
            device.is_connected = False

        device.disconnect.side_effect = disconnect
        device.bus.disconnect.side_effect = lambda **kw: events.append(("bus.disconnect", kw))
        arm = SO101LeaderAdapter(port="/dev/null", calibrate_on_connect=False, initial_torque_mode=mode, **kwargs)
        assert arm.connect() is True
        events.clear()
        return arm, servos, events

    return make


def _goal_writes(device) -> list:
    """Every goal written to the bus register by register (the torque-on step's)."""
    return [c for c in device.bus.write.call_args_list if c.args[:1] == ("Goal_Position",)]


@pytest.mark.parametrize("speed", [0.0, 2.0, 5.0, 10.0, 20.0, 45.0, 180.0])
def test_the_leaders_fold_never_sends_a_goal_more_than_10_degrees_from_the_arm(leader, speed):
    """The fold runs at 30 degrees a second; a leader slower than that (a hand on it, a stall) holds."""
    arm, servos, events = leader(_start(60.0))
    servos.speed = speed

    arm.disconnect()

    assert len(servos.leads) > 10                                  # a stream of goals
    assert max(servos.leads) <= MAX_LEAD_DEG + 1e-9
    if arm.exit_effect == "rest":
        assert events[-2:] == ["torque off", "disconnect"]
        assert servos.from_rest_deg(REST_DEG) <= TOL
    else:
        assert arm.exit_effect == "hold"
        assert events == [("bus.disconnect", {"disable_torque": False})]   # torque stays on
        np.testing.assert_allclose(servos.goal, servos.pos)                # held where it is
    if speed <= 10.0:
        assert arm.exit_effect == "hold"                            # it can't follow the fold


def test_a_fold_the_leader_cannot_follow_gives_up_after_catch_up_s(leader, clock, caplog):
    """As on the follower: the last goal sent again for ``CATCH_UP_S``, still cut short, and the arm holds."""
    arm, servos, events = leader(_start(60.0))
    servos.speed = 0.0
    began = clock.now

    with caplog.at_level(logging.WARNING):
        arm.disconnect()

    assert "move to rest: after 2 s the arm still trails its target" in caplog.text
    assert "is it blocked? Move abandoned" in caplog.text
    assert clock.now - began >= CATCH_UP_S
    assert arm.exit_effect == "hold"
    assert servos.from_rest_deg(REST_DEG) == pytest.approx(60.0)   # never moved
    assert max(servos.leads) == pytest.approx(MAX_LEAD_DEG)


def test_the_leaders_fold_budget_holds_the_catch_up_like_the_followers():
    """The fold may send its last goal again for ``CATCH_UP_S``: the leader's disconnect waits as long as the
    follower's, whose budget counts it."""
    assert SO101LeaderAdapter.DISCONNECT_TIMEOUT_S >= SO101FollowerAdapter.DISCONNECT_TIMEOUT_S
    assert SimSO101LeaderAdapter.DISCONNECT_TIMEOUT_S == SO101LeaderAdapter.DISCONNECT_TIMEOUT_S


def test_a_far_move_joints_is_paced_and_never_a_goal_far_from_the_arm(leader, clock):
    """One goal 90 degrees away would be a full-speed jump on an STS3215."""
    arm, servos, _ = leader([0.0] * 5)
    began = clock.now

    assert arm.move_joints(_rad([90.0, 0.0, 0.0, 0.0, 0.0])) is True

    assert len(servos.leads) > 50                                   # a ramp of goals, not one
    assert max(servos.leads) <= MAX_LEAD_DEG + 1e-9
    assert clock.now - began >= pacing.duration_s(90.0, 0.5) - 1e-6   # at most 90 degrees a second
    np.testing.assert_allclose(servos.goal, [90.0, 0.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(np.degrees(arm.get_joint_positions()), servos.goal, atol=1e-9)
    assert servos.gripper == pytest.approx(40.0)                     # where it was


def test_move_to_home_is_paced_too(leader):
    arm, servos, _ = leader([30.0, -40.0, 20.0, 10.0, 0.0])
    assert arm.move_to_home() is True
    assert len(servos.leads) > 10 and max(servos.leads) <= MAX_LEAD_DEG + 1e-9
    np.testing.assert_allclose(np.degrees(arm.get_joint_positions()), np.zeros(5), atol=1e-9)


def test_a_far_move_on_a_lagging_leader_catches_up_10_degrees_at_most_a_goal(leader):
    arm, servos, _ = leader([0.0] * 5)
    servos.speed = 60.0                                              # a third of the move's top speed

    assert arm.move_joints(_rad([60.0, 0.0, 0.0, 0.0, 0.0]), speed=1.0) is True

    assert max(servos.leads) <= MAX_LEAD_DEG + 1e-9
    assert arm.cut_goals > 0
    np.testing.assert_allclose(servos.goal, [60.0, 0.0, 0.0, 0.0, 0.0])   # the target went out whole


def test_a_far_move_on_a_blocked_leader_gives_up_after_catch_up_s(leader, caplog):
    arm, servos, _ = leader([0.0] * 5)
    servos.speed = 0.0

    with caplog.at_level(logging.WARNING):
        assert arm.move_joints(_rad([40.0, 0.0, 0.0, 0.0, 0.0])) is False

    assert max(servos.leads) == pytest.approx(MAX_LEAD_DEG)
    assert "move_joints: after 2 s the arm still trails its target" in caplog.text
    assert "SO-101 leader: a goal" in caplog.text and "was cut to 10 degrees from it" in caplog.text
    # The next move starts where the arm is, not from the target it gave up on.
    servos.speed = 180.0
    servos.leads.clear()
    assert arm.move_joints(_rad([2.0, 0.0, 0.0, 0.0, 0.0])) is True
    assert len(servos.leads) == 1


def test_a_small_step_is_one_goal_sent_at_once(leader, clock):
    arm, servos, _ = leader([0.0] * 5)
    began = clock.now
    assert arm.move_joints(_rad([2.0, -1.0, 0.5, 0.0, 2.5])) is True
    assert len(servos.leads) == 1 and clock.now == began
    np.testing.assert_allclose(servos.goal, [2.0, -1.0, 0.5, 0.0, 2.5])


def test_a_hand_holding_the_leader_in_track_never_holds_up_the_stream(leader, clock):
    """DAgger (``TeleopBridge.dagger_intervention``): a policy streams small steps onto the leader in TRACK, and a
    hand takes over and holds it. Each goal goes at most 10 degrees past where the hand holds it, and no step waits
    for an arm the hand holds back, so the loop keeps its rate. Let go, it catches up 10 degrees a goal at most."""
    arm, servos, _ = leader([0.0] * 5, TorqueMode.TRACK)
    servos.speed = 0.0                                               # the hand holds it
    for k in range(1, 41):                                           # the policy walks shoulder_pan 2 degrees a step
        began = clock.now
        assert arm.move_joints(_rad([2.0 * k, 0.0, 0.0, 0.0, 0.0])) is True
        assert clock.now == began                                    # sent once, at once
        clock.sleep(1 / 30)
    assert max(servos.leads) == pytest.approx(MAX_LEAD_DEG)
    assert arm.cut_goals == 35                                       # every step past 10 degrees

    servos.speed = 180.0                                             # the hand lets go
    for _ in range(30):
        assert arm.move_joints(_rad([80.0, 0.0, 0.0, 0.0, 0.0])) is True
        clock.sleep(1 / 30)
    assert max(servos.leads) <= MAX_LEAD_DEG + 1e-9
    np.testing.assert_allclose(servos.pos, [80.0, 0.0, 0.0, 0.0, 0.0])


def test_a_track_stream_on_a_lagging_leader_never_sends_a_goal_far_from_it(leader, clock):
    """The policy moves 3 degrees a tick (90 degrees a second); the leader manages 30."""
    arm, servos, _ = leader([0.0] * 5, TorqueMode.TRACK)
    servos.speed = 30.0
    for k in range(1, 31):
        assert arm.move_joints(_rad([0.0, 0.0, 0.0, 3.0 * k, 0.0])) is True
        clock.sleep(1 / 30)
    for _ in range(200):
        assert arm.move_joints(_rad([0.0, 0.0, 0.0, 90.0, 0.0])) is True
        clock.sleep(1 / 30)
    assert max(servos.leads) <= MAX_LEAD_DEG + 1e-9
    assert arm.cut_goals > 0
    np.testing.assert_allclose(servos.pos, [0.0, 0.0, 0.0, 90.0, 0.0])


def test_the_gripper_calls_keep_the_arm_where_it_is(leader, clock):
    arm, servos, _ = leader([10.0, -20.0, 30.0, 0.0, 0.0])
    servos.goal = np.array([50.0, -20.0, 30.0, 0.0, 0.0])           # moving toward an old goal
    servos.speed = 10.0
    clock.sleep(0.5)
    assert arm.gripper_open() is True
    assert servos.leads[-1] == pytest.approx(0.0)
    assert servos.gripper == pytest.approx(100.0)


def test_with_use_degrees_false_the_cut_is_10_degrees_in_each_joints_units(leader):
    """lerobot's -100..100 spans each joint's calibrated range: 10 degrees is 10 degrees' worth of that joint's
    units, as on the follower."""
    arm, servos, _ = leader([0.0] * 5, use_degrees=False)
    servos.speed = 0.0
    signs = np.array([1.0, -1.0, 1.0, -1.0, 1.0])

    assert arm.move_joints(list(50.0 * signs)) is False

    per_degree = np.array([_units_a_degree(name) for name in ARM_MOTOR_NAMES])
    np.testing.assert_allclose(servos.goal, signs * MAX_LEAD_DEG * per_degree)
    assert max(servos.leads) == pytest.approx(MAX_LEAD_DEG)


def test_torque_on_holds_the_leader_where_it_is_not_at_an_old_goal(fake_leader):  # noqa: F811
    """Moved by hand with torque off, the leader's servos still hold the goal they were last given: torque coming on
    would take the arm there at full speed. HOLD and TRACK first set each limp motor's goal where it is."""
    _, device = fake_leader
    device.registers["Present_Position"] = {name: 2000 + i for i, name in enumerate(MOTORS)}
    arm = SO101LeaderAdapter(port="/dev/null", calibrate_on_connect=False)
    assert arm.connect() is True
    before = len(device.bus.mock_calls)

    assert arm.set_torque_mode(TorqueMode.HOLD) is True

    calls = [c for c in device.bus.mock_calls[before:] if c[0] in ("write", "enable_torque")]
    assert calls == [
        *(call.write("Goal_Position", name, 2000 + i, normalize=False, num_retry=2) for i, name in enumerate(MOTORS)),
        call.enable_torque(list(MOTORS)),
    ]
    device.send_feedback.assert_not_called()


def test_torque_on_leaves_a_motor_that_holds_already_alone(fake_leader):  # noqa: F811
    _, device = fake_leader
    device.registers["Torque_Enable"] = {name: 1 for name in ARM_MOTOR_NAMES} | {GRIPPER_MOTOR_NAME: 0}
    device.registers["Present_Position"] = {name: 2000 + i for i, name in enumerate(MOTORS)}
    arm = SO101LeaderAdapter(port="/dev/null", calibrate_on_connect=False, connect_mode="attach")
    assert arm.connect() is True
    before = len(device.bus.mock_calls)

    assert arm.set_torque_mode(TorqueMode.TRACK) is True

    calls = [c for c in device.bus.mock_calls[before:] if c[0] in ("write", "enable_torque")]
    assert calls == [
        call.write("Goal_Position", GRIPPER_MOTOR_NAME, 2005, normalize=False, num_retry=2),
        call.enable_torque([GRIPPER_MOTOR_NAME]),
    ]


def test_a_leader_with_torque_off_sends_nothing(leader, request):
    arm, servos, events = leader(_start(60.0), TorqueMode.OFF)
    _, device = request.getfixturevalue("fake_leader")

    for command in (lambda: arm.move_joints(_rad([0.0] * 5)), arm.move_to_home, arm.gripper_open, arm.gripper_close,
                    lambda: arm.move_to_pose((0.2, 0.0, 0.1))):
        with pytest.raises(UnsupportedTorqueModeError):
            command()
    arm.disconnect()

    assert servos.leads == []                                        # not one goal
    device.send_feedback.assert_not_called()
    assert _goal_writes(device) == []
    assert arm.exit_effect == "release" and events == ["disconnect"]


def test_a_stopped_leader_sends_nothing_more(leader):
    """The stop turns torque off: no step of a stream, no part of a move, goes out after it."""
    arm, servos, _ = leader([0.0] * 5, TorqueMode.TRACK)
    real_write = servos.write

    def write_then_stop(action):
        real_write(action)
        if len(servos.leads) == 5:
            arm.emergency_stop()

    arm._leader.send_feedback.side_effect = write_then_stop
    assert arm.move_joints(_rad([90.0, 0.0, 0.0, 0.0, 0.0])) is False
    assert len(servos.leads) == 5
    with pytest.raises(UnsupportedTorqueModeError):
        arm.move_joints(_rad([0.0] * 5))
    assert len(servos.leads) == 5


def test_both_leaders_give_a_paced_move_the_followers_reply_time():
    assert SO101LeaderAdapter.RPC_TIMEOUT_S == SO101FollowerAdapter.RPC_TIMEOUT_S
    assert SimSO101LeaderAdapter.RPC_TIMEOUT_S == SO101FollowerAdapter.RPC_TIMEOUT_S


def _recording(leader) -> None:
    """Record, in ``leader.leads``, how far each goal the arm is set is from where it is (degrees)."""
    arm = leader._arm
    leader.leads = []
    set_goal = arm.set_goal

    def recording(joints_deg, gripper=None, **kwargs):
        set_goal(joints_deg, gripper, **kwargs)
        leader.leads.append(float(np.max(np.abs(arm.goal - arm.q))))
    arm.set_goal = recording


@pytest.fixture
def sim_leader(tmp_path):
    """``make(on_exit="hold", mode=HOLD)``: a connected, still simulated leader (time_scale 10) in ``mode``, its goals
    recorded (``_recording``); ``leader.slow(factor)`` makes its arm move ``factor`` x as fast."""
    made = []

    def make(on_exit: str = "hold", mode: TorqueMode = TorqueMode.HOLD):
        leader = SimSO101LeaderAdapter("lead-1", state_dir=tmp_path, time_scale=10.0, motion="still", on_exit=on_exit)
        arm = leader._arm
        step = arm.step
        speed = {"factor": 1.0}
        arm.step = lambda sim_dt: step(sim_dt * speed["factor"])
        leader.slow = lambda factor: speed.update(factor=factor)
        assert leader.connect()
        assert leader.set_torque_mode(mode)
        _recording(leader)
        made.append(leader)
        return leader

    yield make
    for leader in made:
        leader.disconnect()


def _deg(adapter) -> np.ndarray:
    return np.degrees(adapter.get_joint_positions())


def _state(tmp_path) -> dict:
    return json.loads((tmp_path / "lead-1.json").read_text())


def test_a_far_move_on_the_simulated_leader_is_paced_each_goal_within_10_degrees(sim_leader):
    leader = sim_leader()
    assert leader.move_joints(_rad(WORK_DEG), speed=1.0) is True
    assert len(leader.leads) > 20
    assert max(leader.leads) <= MAX_LEAD_DEG + 1e-9
    np.testing.assert_allclose(_deg(leader), WORK_DEG, atol=1e-6)


def test_a_paced_move_on_a_slowed_simulated_leader_catches_up_and_arrives(sim_leader):
    leader = sim_leader()
    leader.slow(1 / 6)                                               # 30 degrees a second against a 90 degree plan
    target = _deg(leader) + np.array([0.0, 60.0, -50.0, 70.0, 0.0])
    assert leader.move_joints(_rad(target)) is True
    np.testing.assert_allclose(_deg(leader), target, atol=1e-6)
    assert max(leader.leads) <= MAX_LEAD_DEG + 1e-9
    assert leader.cut_goals > 0


def test_a_paced_move_on_a_blocked_simulated_leader_gives_up_after_catch_up_s(sim_leader, caplog):
    leader = sim_leader()
    leader.slow(0.0)
    start = _deg(leader)
    with caplog.at_level(logging.WARNING):
        assert leader.move_joints(_rad(start + np.array([0.0, 40.0, 0.0, 0.0, 0.0]))) is False
    assert f"after {CATCH_UP_S:g} s the arm still trails its target" in caplog.text
    assert max(leader.leads) <= MAX_LEAD_DEG + 1e-9
    np.testing.assert_allclose(_deg(leader), start)


def _folding(sim_leader, factor: float, mode: TorqueMode = TorqueMode.HOLD):
    """A simulated leader at ``WORK_DEG`` in ``mode``, ``on_exit="rest"``, slowed to ``factor``, its goals recorded
    from here on."""
    leader = sim_leader(on_exit="rest", mode=mode)
    assert leader.move_joints(_rad(WORK_DEG), speed=1.0) is True
    leader.slow(factor)
    leader.leads.clear()
    return leader


@pytest.mark.parametrize("mode", [TorqueMode.HOLD, TorqueMode.TRACK])
def test_the_simulated_leaders_fold_streams_goals_each_within_10_degrees(sim_leader, tmp_path, mode):
    """The real leader folds as a stream of goals, each cut to 10 degrees from it, and so does the simulated one."""
    from monorobot.hal.adapters.hf_so101.follower import rest_target

    leader = _folding(sim_leader, 1.0, mode)
    leader.disconnect()

    assert len(leader.leads) > 100                                   # a stream, not one goal
    assert max(leader.leads) <= MAX_LEAD_DEG + 1e-9
    assert leader.exit_effect == "rest"
    state = _state(tmp_path)
    assert state["torque"] == "off"
    np.testing.assert_allclose(state["joints_deg"], rest_target(WORK_DEG, None), atol=0.01)


@pytest.mark.parametrize("factor", [0.0, 1 / 18], ids=["blocked", "10-deg-s"])
def test_a_fold_the_simulated_leader_cannot_follow_holds_with_torque_on(sim_leader, tmp_path, factor):
    leader = _folding(sim_leader, factor)
    leader.disconnect()

    assert leader.exit_effect == "hold"
    assert max(leader.leads) <= MAX_LEAD_DEG + 1e-9
    state = _state(tmp_path)
    assert (state["torque"], state["held"]) == ("on", True)
    assert state["joints_deg"][3] > -60.0                            # far from rest (-94): it never got there


@pytest.fixture
def held_sim_leader(tmp_path):
    """``make(speed_deg_s)``: a connected simulated leader in TRACK whose arm moves only when ``step()`` is called,
    at ``speed_deg_s`` (0: a hand holds it), its goals recorded."""
    made = []

    def make(speed_deg_s: float = 0.0):
        leader = SimSO101LeaderAdapter("lead-1", state_dir=tmp_path, time_scale=1.0, motion="still", on_exit="hold")
        assert leader.connect()
        assert leader.set_torque_mode(TorqueMode.TRACK)
        arm = leader._arm
        arm._halt.set()                                              # stop its motion thread: the test turns the clock
        arm._thread.join(2.0)
        arm.advance = lambda: None                                   # measured where the last step left it
        leader.step = lambda: arm.step((1 / 60) * speed_deg_s / MAX_SPEED_DEG_S)
        _recording(leader)
        made.append(leader)
        return leader

    yield make
    for leader in made:
        leader.disconnect()


def test_a_hand_holding_the_simulated_leader_never_holds_up_the_stream(held_sim_leader):
    leader = held_sim_leader(0.0)
    start = _deg(leader)
    for k in range(1, 41):
        target = start.copy()
        target[PAN] += 2.0 * k
        began = time.monotonic()
        assert leader.move_joints(_rad(target)) is True
        assert time.monotonic() - began < 0.5                        # sent once, at once
    assert max(leader.leads) == pytest.approx(MAX_LEAD_DEG)
    assert leader.cut_goals == 35
    np.testing.assert_allclose(_deg(leader), start)


def test_a_track_stream_on_a_lagging_simulated_leader_never_sends_a_goal_far_from_it(held_sim_leader):
    leader = held_sim_leader(30.0)
    start = _deg(leader)
    target = start.copy()
    for k in range(1, 61):
        target = start.copy()
        target[3] = start[3] + 1.5 * k
        assert leader.move_joints(_rad(target)) is True
        leader.step()
    for _ in range(400):
        assert leader.move_joints(_rad(target)) is True
        leader.step()
    assert max(leader.leads) <= MAX_LEAD_DEG + 1e-9
    assert leader.cut_goals > 0
    np.testing.assert_allclose(_deg(leader), target, atol=1e-6)


def test_a_simulated_leader_with_torque_off_sends_nothing(tmp_path):
    leader = SimSO101LeaderAdapter("lead-1", state_dir=tmp_path, time_scale=10.0, motion="still")
    assert leader.connect()
    _recording(leader)
    for command in (lambda: leader.move_joints(_rad([0.0] * 5)), leader.move_to_home, leader.gripper_open,
                    lambda: leader.move_to_pose((0.2, 0.0, 0.1))):
        with pytest.raises(UnsupportedTorqueModeError):
            command()
    leader.disconnect()
    assert leader.leads == []
    assert leader.exit_effect == "release"
    assert _state(tmp_path)["torque"] == "off"

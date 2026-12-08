"""Relative YAM acceptance with independent fake feedback; no SDK or hardware."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from scripts import yam_teleop_validator as validation

LEADER_START = [0.094, 0.002, 0.005, 1.633, 0.183, -0.153]
FOLLOWER_START = [-0.035, 0.002, 0.012, 0.101, -0.003, -0.022]

class FakeArm:
    CAPABILITIES = {
        "joint_limits_lo": [-2.617, 0, 0, -1.57, -1.57, -2.09],
        "joint_limits_hi": [3.13, 3.65, 3.13, 1.57, 1.57, 2.09],
    }

    def __init__(self, joints, *, leader=False):
        self.joints = list(joints)
        self.live = True
        self.stopped = False
        self.width = 0.4
        self.leader = leader
        self.commands = []
        self.result = True
        self.follow = True

    def is_connected(self):
        return self.live

    def is_stopped(self):
        return self.stopped

    def get_joint_positions(self):
        return list(self.joints)

    def gripper_get_width(self):
        assert not self.leader, "Teaching-handle opening must never reach this trial"
        return self.width

    def send_teleop_action(self, joints, gripper):
        self.commands.append((list(joints), gripper))
        if self.result is True and self.follow:
            self.joints = list(joints)
        return self.result

@pytest.fixture
def make_trial(monkeypatch):
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(validation.time, "monotonic", lambda: clock.now)

    def make(joint=1, follower_start=None):
        baseline = list(FOLLOWER_START if follower_start is None else follower_start)
        leader = FakeArm(LEADER_START, leader=True)
        follower = FakeArm(baseline)
        session = validation.SmallTeleopSession(
            leader, follower, list(LEADER_START), baseline, follower.width, joint,
        )

        def step(delta=0.0, dt=1 / 30):
            clock.now += dt
            leader.joints[joint - 1] = LEADER_START[joint - 1] + delta
            target = session.leader_proxy.get_joint_positions()
            grip = session.leader_proxy.gripper_get_width()
            session.follower_proxy.send_teleop_action(target, grip)
            session.on_step(target, follower.get_joint_positions())
            return follower.commands[-1]

        return SimpleNamespace(
            leader=leader, follower=follower, session=session, step=step,
            clock=clock, baseline=baseline,
        )

    return make

def test_absolute_offset_and_out_of_nominal_passive_leader_are_allowed(make_trial):
    trial = make_trial()
    command, grip = trial.step(delta=0.004)
    assert command == FOLLOWER_START  # First command never applies the leader offset.
    assert grip == 0.4
    assert trial.session.follower_proxy.is_connected()
    assert trial.leader.joints[3] > FakeArm.CAPABILITIES["joint_limits_hi"][3]

def test_slew_uses_elapsed_time_and_independent_per_step_cap(make_trial):
    trial = make_trial()
    first, _ = trial.step(delta=0.009)
    second, _ = trial.step(delta=0.009, dt=1 / 30)
    third, _ = trial.step(delta=0.009, dt=0.19)
    assert second[0] - first[0] == pytest.approx(0.005 / 30)
    assert third[0] - second[0] == pytest.approx(0.0005)
    assert first[1:] == second[1:] == third[1:] == FOLLOWER_START[1:]

@pytest.mark.parametrize("joint", [1, 6])
def test_all_leader_excursions_are_checked_even_for_unselected_joints(make_trial, joint):
    trial = make_trial()
    trial.leader.joints[joint - 1] += 0.01001
    with pytest.raises(RuntimeError, match="Leader.*excursion"):
        trial.session.leader_proxy.get_joint_positions()
    assert trial.follower.commands == []

def test_invalid_desired_target_is_rejected_instead_of_slew_clipped(make_trial):
    baseline = list(FOLLOWER_START)
    baseline[0] = 3.128
    trial = make_trial(follower_start=baseline)
    with pytest.raises(RuntimeError, match="outside nominal"):
        trial.step(delta=0.004)
    assert trial.follower.commands == []

@pytest.mark.parametrize("role", ["leader", "follower"])
@pytest.mark.parametrize("values", [[0] * 5, [float("nan")] * 6, [float("inf")] * 6])
def test_invalid_feedback_never_sends_a_command(make_trial, role, values):
    trial = make_trial()
    getattr(trial, role).joints = values
    with pytest.raises(RuntimeError, match="six finite"):
        target = trial.session.leader_proxy.get_joint_positions()
        trial.session.follower_proxy.send_teleop_action(target, 0.4)
    assert trial.follower.commands == []

@pytest.mark.parametrize("role", ["leader", "follower"])
@pytest.mark.parametrize("state", ["disconnected", "stopped"])
def test_each_role_must_remain_live_and_unstopped(make_trial, role, state):
    trial = make_trial()
    arm = getattr(trial, role)
    if state == "disconnected":
        arm.live = False
    else:
        arm.stopped = True
    with pytest.raises(RuntimeError, match=state):
        trial.step()
    assert trial.follower.commands == []

@pytest.mark.parametrize("index,change,error", [
    (0, 0.01001, "excursion"),
    (5, -0.01001, "excursion"),
    (0, 0.00301, "tracking error"),
    (1, -0.0022, "outside nominal"),
])
def test_measured_follower_limits_are_checked_before_sending(make_trial, index, change, error):
    trial = make_trial()
    trial.follower.joints[index] += change
    with pytest.raises(RuntimeError, match=error):
        trial.step()
    assert trial.follower.commands == []

@pytest.mark.parametrize("width,error", [
    (0.42001, "gripper drift"), (float("nan"), "normalized"), (1.01, "normalized"),
])
def test_follower_gripper_feedback_is_guarded(make_trial, width, error):
    trial = make_trial()
    trial.follower.width = width
    with pytest.raises(RuntimeError, match=error):
        trial.step()
    assert trial.follower.commands == []

@pytest.mark.parametrize("tamper", ["target", "gripper", "no_leader_sample"])
def test_only_fresh_mapped_targets_and_fixed_gripper_are_allowed(make_trial, tamper):
    trial = make_trial()
    target = list(FOLLOWER_START)
    if tamper != "no_leader_sample":
        target = trial.session.leader_proxy.get_joint_positions()
    if tamper == "target":
        target[3] += 0.0001
    grip = 0.5 if tamper == "gripper" else 0.4
    with pytest.raises(RuntimeError):
        trial.session.follower_proxy.send_teleop_action(target, grip)
    assert trial.follower.commands == []

def test_send_gap_aborts_and_latches_session_failure(make_trial):
    trial = make_trial()
    trial.step()
    with pytest.raises(RuntimeError, match="send gap"):
        trial.step(dt=0.20001)
    with pytest.raises(RuntimeError, match="session has failed"):
        trial.step()
    assert len(trial.follower.commands) == 1

@pytest.mark.parametrize("result", [False, None])
def test_rejected_commands_cannot_produce_acceptance_evidence(make_trial, result):
    trial = make_trial()
    trial.follower.result = result
    with pytest.raises(RuntimeError, match="rejected"):
        trial.step(delta=0.004)
    with pytest.raises(RuntimeError, match="session has failed"):
        trial.session.finish()

def test_duplicate_observation_cannot_manufacture_a_sustained_window(make_trial):
    trial = make_trial()
    trial.step()
    trial.clock.now += 0.5
    with pytest.raises(RuntimeError, match="one new successful command"):
        trial.session.on_step(list(FOLLOWER_START), trial.follower.get_joint_positions())

def test_callback_rechecks_follower_feedback_after_command(make_trial):
    trial = make_trial()
    target = trial.session.leader_proxy.get_joint_positions()
    trial.session.follower_proxy.send_teleop_action(target, 0.4)
    trial.follower.joints[5] += 0.004
    with pytest.raises(RuntimeError, match="tracking error"):
        trial.session.on_step(target, trial.follower.get_joint_positions())

@pytest.mark.parametrize("joint,delta", [(1, 0.004), (6, -0.004)])
def test_pass_requires_sustained_measured_outward_tracking_then_return(
    make_trial, capsys, joint, delta,
):
    trial = make_trial(joint=joint)
    for _ in range(70):
        trial.step(delta)
    for _ in range(80):
        trial.step(0.0)
    trial.session.finish()
    output = capsys.readouterr().out
    assert f"PASS: relative J{joint}" in output
    assert "does not validate absolute-pose or gripper teleoperation" in output
    statuses = [line for line in output.splitlines() if line.startswith("Relative J")]
    assert len(statuses) <= int(trial.clock.now * 2) + 1
    assert all(grip == 0.4 for _, grip in trial.follower.commands)

@pytest.mark.parametrize("scenario", ["no_motion", "no_tracking", "no_return", "short_return"])
def test_incomplete_physical_evidence_never_passes(make_trial, capsys, scenario):
    trial = make_trial()
    if scenario == "no_tracking":
        trial.follower.follow = False
    delta = 0.0 if scenario == "no_motion" else 0.003
    for _ in range(70):
        trial.step(delta)
    if scenario != "no_return":
        for _ in range(2 if scenario == "short_return" else 80):
            trial.step(0.0)
    with pytest.raises(RuntimeError):
        trial.session.finish()
    assert "PASS:" not in capsys.readouterr().out

@pytest.mark.parametrize("role", ["leader", "follower"])
def test_finish_rechecks_that_each_arm_is_still_returned(make_trial, role):
    trial = make_trial()
    for _ in range(70):
        trial.step(0.004)
    for _ in range(80):
        trial.step(0.0)
    getattr(trial, role).joints[0] += 0.002
    with pytest.raises(RuntimeError, match=f"{role.title()} has not remained"):
        trial.session.finish()

@pytest.mark.parametrize("failure,error", [
    ("disconnect", "Follower disconnected"), ("delay", "send gap"),
])
def test_final_readback_cannot_hide_disconnect_or_excessive_gap(
    make_trial, monkeypatch, capsys, failure, error,
):
    trial = make_trial()
    for _ in range(70):
        trial.step(0.004)
    for _ in range(80):
        trial.step(0.0)
    original_read = trial.follower.get_joint_positions

    def final_read():
        pose = original_read()
        if failure == "disconnect":
            trial.follower.live = False
        else:
            trial.clock.now += 0.21
        return pose

    monkeypatch.setattr(trial.follower, "get_joint_positions", final_read)
    with pytest.raises(RuntimeError, match=error):
        trial.session.finish()
    assert "PASS:" not in capsys.readouterr().out

@pytest.mark.parametrize("follows", [True, False])
def test_existing_teleop_bridge_requires_real_feedback_progress(
    make_trial, monkeypatch, capsys, follows,
):
    from monorobot.sdk.teleop import TeleopBridge

    trial = make_trial()
    trial.follower.follow = follows

    def raw_leader():
        pose = list(LEADER_START)
        if 0.3 <= trial.clock.now < 2.3:
            pose[0] += 0.004
        return pose

    def sleep(seconds):
        trial.clock.now += seconds

    monkeypatch.setattr(trial.leader, "get_joint_positions", raw_leader)
    monkeypatch.setattr(validation.time, "time", lambda: trial.clock.now)
    monkeypatch.setattr(validation.time, "sleep", sleep)
    bridge = TeleopBridge(trial.session.leader_proxy, trial.session.follower_proxy)
    if follows:
        bridge.mirror(rate_hz=30, duration_s=5.0, on_step=trial.session.on_step)
        trial.session.finish()
        assert "PASS: relative J1" in capsys.readouterr().out
    else:
        with pytest.raises(RuntimeError, match="tracking error"):
            bridge.mirror(rate_hz=30, duration_s=5.0, on_step=trial.session.on_step)
        with pytest.raises(RuntimeError, match="session has failed"):
            trial.session.finish()
        assert "PASS:" not in capsys.readouterr().out
    assert trial.follower.commands[0][0] == FOLLOWER_START
    previous = list(FOLLOWER_START)
    for command, grip in trial.follower.commands:
        assert command[1:] == FOLLOWER_START[1:]
        assert abs(command[0] - FOLLOWER_START[0]) <= 0.01
        assert abs(command[0] - previous[0]) <= min(0.0005, 0.005 / 30) + 1e-12
        assert grip == 0.4
        previous = command

@pytest.mark.parametrize("change", ["joint", "baseline", "limits", "gripper"])
def test_invalid_capture_is_rejected_without_hardware_calls(change):
    leader = FakeArm(LEADER_START, leader=True)
    follower = FakeArm(FOLLOWER_START)
    baseline = list(FOLLOWER_START)
    if change == "baseline":
        baseline[1] = -0.00019
    elif change == "limits":
        follower.CAPABILITIES = {"joint_limits_lo": [0] * 6, "joint_limits_hi": [0] * 6}
    with pytest.raises(RuntimeError):
        validation.SmallTeleopSession(
            leader, follower, list(LEADER_START), baseline,
            float("nan") if change == "gripper" else 0.4,
            joint=0 if change == "joint" else 1,
        )
    assert follower.commands == []

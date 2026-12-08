"""YAM Pro demo lifecycle tests with fake adapters; no SDK or hardware connection."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from scripts import demo_yam_pro as demo

# Every --connect names both arms' CAN interfaces: the demo guesses none.
CHANNELS = ["--leader-channel", "can1", "--follower-channel", "can0"]


@pytest.fixture(autouse=True)
def own_time(monkeypatch):
    """The demo gets its own copy of the time module, so a fake clock here never moves another thread's sleep."""
    import time
    copy = {k: getattr(time, k) for k in dir(time) if not k.startswith("__")}
    monkeypatch.setattr(demo, "time", SimpleNamespace(**copy))


def test_the_fake_clock_leaves_the_real_time_module_alone(fake_clock):
    import time
    assert demo.time is not time and time.sleep is not demo.time.sleep


@pytest.fixture
def fake_clock(monkeypatch):
    clock = SimpleNamespace(now=0.0, sleeps=[])

    def sleep(seconds):
        assert seconds >= 0
        clock.sleeps.append(seconds)
        clock.now += seconds

    monkeypatch.setattr(demo.time, "monotonic", lambda: clock.now)
    monkeypatch.setattr(demo.time, "sleep", sleep)
    return clock

@pytest.fixture
def pair(monkeypatch, fake_clock):
    events = []
    arms = {}
    monkeypatch.setattr(demo.sys, "stdin", SimpleNamespace(
        isatty=lambda: True, readline=lambda: "disconnect\n",
    ))

    class FakeArm:
        def __init__(self, role, **kwargs):
            self.role = role
            self.kwargs = kwargs
            self.live = False
            self.joints = [0.0] * 6
            self.connect_result = True
            self.connect_error = None
            self.send_result = True
            self.stop_error = None
            self.stopped = False
            self.CAPABILITIES = {
                "joint_limits_lo": [-2.617, 0, 0, -1.57, -1.57, -2.09],
                "joint_limits_hi": [3.13, 3.65, 3.13, 1.57, 1.57, 2.09],
            }
            arms[role] = self
            events.append((role, "construct"))

        def connect(self):
            events.append((self.role, "connect"))
            self.live = True
            if self.connect_error:
                raise self.connect_error
            return self.connect_result

        def is_connected(self):
            return self.live

        def get_joint_positions(self):
            events.append((self.role, "read"))
            return self.joints

        def gripper_get_width(self):
            return 0.5

        def send_teleop_action(self, joints, gripper):
            events.append((self.role, "send"))
            return self.send_result

        def is_stopped(self):
            return self.stopped

        def move_joints(self, joints, *, speed, duration_s):
            events.append((self.role, "move", list(joints), speed, duration_s))
            self.joints = list(joints)
            return True

        def emergency_stop(self):
            events.append((self.role, "hold"))
            if self.stop_error:
                raise self.stop_error

        def disconnect(self):
            events.append((self.role, "disconnect"))
            self.live = False

    class FakeBridge:
        def __init__(self, leader, follower):
            self.leader, self.follower = leader, follower

        def mirror(self, *, rate_hz, duration_s, on_step):
            events.append(("bridge", "mirror"))
            self.follower.send_teleop_action(
                self.leader.get_joint_positions(), self.leader.gripper_get_width(),
            )
            on_step(self.leader.get_joint_positions(), self.follower.get_joint_positions())

    def leader(**kwargs):
        return FakeArm("leader", **kwargs)

    def follower(**kwargs):
        return FakeArm("follower", **kwargs)

    monkeypatch.setattr(demo, "_load_runtime", lambda: (leader, follower, FakeBridge))
    return events, arms, FakeArm, FakeBridge

def test_nonterminal_refuses_before_loading_or_constructing_adapters(pair, monkeypatch, capsys):
    events, _, _, _ = pair
    monkeypatch.setattr(demo.sys.stdin, "isatty", lambda: False)

    def forbidden():
        pytest.fail("No SDK import without a shutdown input channel")

    monkeypatch.setattr(demo, "_load_runtime", forbidden)
    assert demo.main([*CHANNELS, "--connect", "--allow-gripper-calibration"]) == 1
    assert "No adapters were constructed" in capsys.readouterr().err
    assert events == []

def test_explicit_noninteractive_runs_without_input_and_disconnects(pair, monkeypatch):
    events, _, _, _ = pair
    monkeypatch.setattr(demo.sys.stdin, "isatty", lambda: False)
    monkeypatch.setattr(demo.sys.stdin, "readline", lambda: pytest.fail("Unexpected input"))
    assert demo.main([
        *CHANNELS, "--connect", "--mirror", "--allow-gripper-calibration", "--non-interactive",
    ]) == 0
    assert events[-4:] == [
        ("follower", "hold"), ("leader", "hold"),
        ("follower", "disconnect"), ("leader", "disconnect"),
    ]

@pytest.mark.parametrize("refuse_alignment", [False, True])
def test_handoff_preserves_both_controllers_until_explicit_disconnect(
    pair, monkeypatch, refuse_alignment,
):
    events, arms, _, _ = pair
    if refuse_alignment:
        _alignment_runtime(pair, monkeypatch, target=[0, 0, 0, 1.648547, 0, 0])
    replies = iter([
        "\n", "yes\n", KeyboardInterrupt(), "", OSError("input lost"), "disconnect\n",
    ])

    def reply():
        assert all(arm.live for arm in arms.values())
        assert ("leader", "hold") in events and ("follower", "hold") in events
        assert not any(event[1] == "disconnect" for event in events)
        if refuse_alignment:
            assert not any(event[1] in {"move", "mirror", "send"} for event in events)
        item = next(replies)
        if isinstance(item, BaseException):
            raise item
        return item

    monkeypatch.setattr(demo.sys.stdin, "readline", reply)
    assert _run_alignment() == int(refuse_alignment)
    assert events[-2:] == [("follower", "disconnect"), ("leader", "disconnect")]
    assert not any(arm.live for arm in arms.values())

@pytest.mark.parametrize("hold_error", [RuntimeError("CAN unavailable"), KeyboardInterrupt()])
def test_hold_failure_is_reported_before_handoff_and_other_arm_still_gets_hold(
    pair, monkeypatch, capsys, hold_error,
):
    events, arms, fake_arm, _ = pair
    original = fake_arm.emergency_stop

    def hold(self):
        original(self)
        if self.role == "follower":
            raise hold_error

    def reply():
        assert "follower powered hold failed" in capsys.readouterr().err
        assert events[-2:] == [("follower", "hold"), ("leader", "hold")]
        assert all(arm.live for arm in arms.values())
        return "disconnect"

    monkeypatch.setattr(fake_arm, "emergency_stop", hold)
    monkeypatch.setattr(demo.sys.stdin, "readline", reply)
    assert demo.main([*CHANNELS, "--connect", "--mirror", "--allow-gripper-calibration"]) == 1
    assert events[-2:] == [("follower", "disconnect"), ("leader", "disconnect")]

def test_cleanup_signals_do_not_skip_holds_or_handoff_and_handlers_are_restored(pair, monkeypatch):
    events, arms, fake_arm, _ = pair
    prior_int = demo.signal.getsignal(demo.signal.SIGINT)
    prior_term = demo.signal.getsignal(demo.signal.SIGTERM)
    original = fake_arm.emergency_stop
    for_sig = (demo.signal.SIGINT, demo.signal.SIGTERM)

    def hold(self):
        for sig in for_sig:
            demo.signal.getsignal(sig)(sig, None)
        original(self)

    def reply():
        for sig in for_sig:
            demo.signal.getsignal(sig)(sig, None)
        assert all(arm.live for arm in arms.values())
        assert events[-2:] == [("follower", "hold"), ("leader", "hold")]
        return "disconnect"

    monkeypatch.setattr(fake_arm, "emergency_stop", hold)
    monkeypatch.setattr(demo.sys.stdin, "readline", reply)
    assert demo.main([*CHANNELS, "--connect", "--mirror", "--allow-gripper-calibration"]) == 0
    assert demo.signal.getsignal(demo.signal.SIGINT) == prior_int
    assert demo.signal.getsignal(demo.signal.SIGTERM) == prior_term

def test_broken_logging_and_terminal_output_cannot_bypass_handoff(pair, monkeypatch):
    events, arms, fake_arm, _ = pair
    leader, follower = fake_arm("leader"), fake_arm("follower")
    leader.connect()
    follower.connect()
    follower.stop_error = RuntimeError("hold unavailable")
    replies = iter(["", "disconnect\n"])

    class BrokenOutput:
        def write(self, text):
            raise BrokenPipeError("tee exited")

        def flush(self):
            raise BrokenPipeError("tee exited")

    def no_terminal(*args, **kwargs):
        raise OSError("terminal output lost")

    def reply():
        # Even the signal notice must be harmless with both log streams broken.
        demo._cleanup_interrupt(demo.signal.SIGINT, None)
        assert all(arm.live for arm in arms.values())
        assert events[-2:] == [("follower", "hold"), ("leader", "hold")]
        return next(replies)

    with monkeypatch.context() as patch:
        patch.setattr(demo.sys, "stdout", BrokenOutput())
        patch.setattr(demo.sys, "stderr", BrokenOutput())
        patch.setattr("builtins.open", no_terminal)
        patch.setattr(demo.sys.stdin, "readline", reply)
        errors = demo._cleanup_pair(
            [("leader", leader), ("follower", follower)], [leader, follower],
        )
    assert errors == ["follower powered hold failed: hold unavailable"]
    assert events[-2:] == [("follower", "disconnect"), ("leader", "disconnect")]

def test_no_connected_controller_does_not_wait_for_disconnect(pair, monkeypatch):
    _, _, fake_arm, bridge = pair

    def leader(**kwargs):
        arm = fake_arm("leader", **kwargs)
        arm.connect = lambda: False
        return arm

    monkeypatch.setattr(demo, "_load_runtime", lambda: (
        leader, lambda **kw: fake_arm("follower", **kw), bridge,
    ))
    monkeypatch.setattr(
        demo.sys.stdin, "readline", lambda: pytest.fail("Nothing live to hand over"),
    )
    assert demo.main([*CHANNELS, "--connect", "--allow-gripper-calibration"]) == 1

@pytest.mark.parametrize("align", [False, True])
@pytest.mark.parametrize("drift", [1.628138058, 0.011])
def test_leader_drift_during_follower_connection_never_commands_follower(
    pair, monkeypatch, capsys, align, drift,
):
    events, arms, fake_arm, _ = pair
    original = fake_arm.connect

    def connect(self):
        result = original(self)
        if self.role == "follower":
            arms["leader"].joints[3] += drift
        return result

    monkeypatch.setattr(fake_arm, "connect", connect)
    assert demo.main([
        *CHANNELS, "--connect", "--mirror", "--allow-gripper-calibration",
        *(["--align-before-mirror"] if align else []),
    ]) == 1
    assert "Leader J4 moved" in capsys.readouterr().err
    assert not any(event[1] in {"move", "mirror", "send"} for event in events)

def test_transient_leader_drift_during_observation_never_commands_alignment(pair, monkeypatch):
    events, arms, fake_arm, _ = pair
    original = fake_arm.get_joint_positions
    reads = 0

    def read(self):
        nonlocal reads
        if self.role == "follower":
            reads += 1
            arms["leader"].joints[3] = 0.02 if reads == 3 else 0.0
        return original(self)

    monkeypatch.setattr(fake_arm, "get_joint_positions", read)
    assert _run_alignment() == 1
    assert reads == 3
    assert not any(event[1] in {"move", "mirror", "send"} for event in events)

def test_readback_reports_joint_gaps_and_gripper_openings_without_commands(pair, capsys):
    events, _, fake_arm, _ = pair
    leader, follower = fake_arm("leader"), fake_arm("follower")
    leader.gripper_get_width = lambda: 0.25
    follower.gripper_get_width = lambda: 0.75
    show = demo._status_printer(leader=leader, follower=follower)
    show([0, 0, 0, 1.652, 0, 0], [0, 0, 0, 0.101, 0, 0])
    output = capsys.readouterr().out
    assert "leader-minus-follower rad: [0, 0, 0, 1.551, 0, 0]" in output
    assert "leader=0.2500, follower=0.7500" in output
    assert not any(event[1] in {"connect", "send", "move"} for event in events)

@pytest.mark.parametrize("argv", [
    ["--align-before-mirror"],
    [*CHANNELS, "--connect", "--align-before-mirror"],
    [*CHANNELS, "--connect", "--small-motion", "--align-before-mirror"],
])
def test_alignment_flag_requires_normal_mirror(argv):
    with pytest.raises(SystemExit):
        demo.parse_args([*argv, "--allow-gripper-calibration"])

def _alignment_runtime(pair, monkeypatch, *, target=None, opening=0.5):
    _, _, fake_arm, bridge = pair

    def leader(**kwargs):
        arm = fake_arm("leader", **kwargs)
        arm.joints = list([0.2] * 6 if target is None else target)
        arm.gripper_get_width = lambda: opening
        return arm

    monkeypatch.setattr(demo, "_load_runtime", lambda: (
        leader, lambda **kwargs: fake_arm("follower", **kwargs), bridge,
    ))

def _run_alignment():
    return demo.main([
        *CHANNELS, "--connect", "--mirror", "--align-before-mirror", "--allow-gripper-calibration",
    ])

def test_optional_alignment_moves_to_captured_pose_slowly_before_full_mirror(
    pair, monkeypatch, capsys,
):
    events, _, _, _ = pair
    _alignment_runtime(pair, monkeypatch)
    assert _run_alignment() == 0
    moves = [event for event in events if event[1] == "move"]
    assert len(moves) == 1
    assert moves[0][2] == [0.2] * 6
    assert moves[0][3] == pytest.approx(0.04)  # Adapter ceiling: 0.5 * speed = 0.02 rad/s.
    assert moves[0][4] == pytest.approx(10.5)
    assert events.index(moves[0]) < events.index(("bridge", "mirror"))
    assert "Alignment readback accepted" in capsys.readouterr().out

@pytest.mark.parametrize("target,opening", [
    ([0, 0, 0, 1.652, 0, 0], 0.5),  # Leader J4 outside nominal limits.
    ([3.0, 0, 0, 0, 0, 0], 0.5),  # Would exceed the bounded alignment duration.
    ([0.2] * 6, 0.8),
    ([0.2] * 6, float("nan")),
    ([0.2] * 6, -0.1),
])
def test_alignment_invalid_target_duration_or_gripper_never_moves(
    pair, monkeypatch, target, opening,
):
    events, _, _, _ = pair
    _alignment_runtime(pair, monkeypatch, target=target, opening=opening)
    assert _run_alignment() == 1
    assert not any(event[1] in {"move", "send", "mirror"} for event in events)

@pytest.mark.parametrize("failure", [
    "false", "exception", "interrupt", "stopped", "disconnected", "leader_moved",
    "no_progress", "non_nominal", "gripper_drift",
])
def test_alignment_failure_cannot_start_mirroring_or_send_recovery(
    pair, monkeypatch, failure,
):
    events, arms, fake_arm, _ = pair
    _alignment_runtime(pair, monkeypatch)
    original_move = fake_arm.move_joints

    def move(self, target, **kwargs):
        original_move(self, target, **kwargs)
        if failure == "false":
            return False
        if failure == "exception":
            raise RuntimeError("alignment communication failed")
        if failure == "interrupt":
            raise KeyboardInterrupt
        if failure == "stopped":
            self.stopped = True
        elif failure == "disconnected":
            self.live = False
        elif failure == "leader_moved":
            arms["leader"].joints[0] += 0.011
        elif failure == "no_progress":
            self.joints = [0.0] * 6
        elif failure == "non_nominal":
            self.joints[1] = -0.001
        elif failure == "gripper_drift":
            self.gripper_get_width = lambda: 0.521
        return True

    monkeypatch.setattr(fake_arm, "move_joints", move)
    assert _run_alignment() == (130 if failure == "interrupt" else 1)
    assert len([event for event in events if event[1] == "move"]) == 1
    assert not any(event[1] in {"mirror", "send"} for event in events)
    assert events[-4:] == [
        ("follower", "hold"), ("leader", "hold"),
        ("follower", "disconnect"), ("leader", "disconnect"),
    ]

def test_alignment_failure_identifies_the_actual_joint_and_both_angles(pair):
    events, _, fake_arm, _ = pair
    leader, follower = fake_arm("leader"), fake_arm("follower")
    leader.joints[3], follower.joints[3] = 1.652, 0.096
    with pytest.raises(RuntimeError, match=r"J4, leader=1.652000 rad, follower=0.096000 rad"):
        demo.require_initial_alignment(leader, follower, 0.1)
    assert not any(event[1] in {"connect", "send", "move"} for event in events)

def test_default_only_previews_without_loading_runtime(monkeypatch, capsys):
    def forbidden_runtime():
        pytest.fail("default preview must not import adapters or the SDK")

    monkeypatch.setattr(demo, "_load_runtime", forbidden_runtime)
    monkeypatch.setattr(demo, "_load_small_teleop_session", forbidden_runtime, raising=False)
    assert demo.main([]) == 0
    output = capsys.readouterr().out
    assert "Leader:   (set --leader-channel)" in output and "Follower: (set --follower-channel)" in output
    assert "can0" not in output and "can1" not in output
    assert "POWERED startup" in output
    assert "not a physical power stop" in output
    assert "Configuration preview only" in output
    assert demo.main(CHANNELS) == 0
    output = capsys.readouterr().out
    assert "Leader:   can1" in output and "Follower: can0" in output


@pytest.mark.parametrize("given", [[], ["--leader-channel", "can1"], ["--follower-channel", "can0"]])
def test_connect_needs_both_channels_and_guesses_none(given, pair, capsys):
    events, *_ = pair
    with pytest.raises(SystemExit) as exc:
        demo.main([*given, "--connect", "--allow-gripper-calibration"])
    assert exc.value.code == 2
    assert "--connect needs --leader-channel and --follower-channel: no CAN channel is guessed" in (
        capsys.readouterr().err)
    assert events == []

@pytest.mark.parametrize("argv", [
    [*CHANNELS, "--connect", "--leader-channel", "can0", "--follower-channel", "can0"],
    [*CHANNELS, "--connect", "--leader-channel", " can0 ", "--follower-channel", "can0"],
    [*CHANNELS, "--connect", "--leader-channel", " "],
    ["--mirror"],
    ["--small-motion"],
    ["--small-teleop"],
    [*CHANNELS, "--connect", "--mirror", "--small-motion"],
    [*CHANNELS, "--connect", "--mirror", "--small-teleop"],
    [*CHANNELS, "--connect", "--small-motion", "--small-teleop"],
    [*CHANNELS, "--connect", "--small-teleop", "--duration", "4.999"],
    [*CHANNELS, "--connect", "--small-teleop", "--duration", "30.0001"],
    [*CHANNELS, "--connect", "--small-teleop", "--rate-hz", "29.999"],
    [*CHANNELS, "--connect", "--small-teleop", "--rate-hz", "60"],
    [*CHANNELS, "--connect", "--small-teleop", "--joint", "0"],
    [*CHANNELS, "--connect", "--small-teleop", "--joint", "7"],
    [*CHANNELS, "--connect", "--small-motion", "--joint", "0"],
    [*CHANNELS, "--connect", "--small-motion", "--joint", "7"],
    [*CHANNELS, "--connect", "--small-motion", "--delta-rad", "0"],
    [*CHANNELS, "--connect", "--small-motion", "--delta-rad", "0.010001"],
    [*CHANNELS, "--connect", "--small-motion", "--delta-rad=-0.010001"],
    [*CHANNELS, "--connect", "--small-motion", "--delta-rad", "nan"],
    [*CHANNELS, "--connect", "--small-motion", "--delta-rad", "inf"],
    [*CHANNELS, "--connect", "--small-motion", "--delta-rad", "invalid"],
    [*CHANNELS, "--connect", "--small-motion", "--move-duration", "1.999"],
    [*CHANNELS, "--connect", "--small-motion", "--move-duration", "nan"],
    [*CHANNELS, "--connect", "--small-motion", "--move-duration", "inf"],
    [*CHANNELS, "--connect", "--duration", "0"],
    [*CHANNELS, "--connect", "--duration", "-1"],
    [*CHANNELS, "--connect", "--duration", "nan"],
    [*CHANNELS, "--connect", "--rate-hz", "inf"],
    [*CHANNELS, "--connect", "--rate-hz", "0"],
    [*CHANNELS, "--connect", "--max-relative-target", "nan"],
    [*CHANNELS, "--connect", "--max-relative-target", "-0.1"],
    [*CHANNELS, "--connect", "--leader-gripper", "linear_3507"],
    [*CHANNELS, "--connect", "--follower-gripper", "yam_teaching_handle"],
    [*CHANNELS, "--connect", "--follower-gripper", "unknown"],
])
def test_invalid_config_never_constructs_arms(argv, pair):
    events, _, _, _ = pair
    with pytest.raises(SystemExit) as exc:
        demo.main([*argv, "--allow-gripper-calibration"])
    assert exc.value.code == 2
    assert events == []

@pytest.mark.parametrize("gripper", ["linear_3507", "linear_4310"])
@pytest.mark.parametrize("mirror", [[], ["--mirror"], ["--small-motion"], ["--small-teleop"]])
def test_linear_calibration_requires_opt_in_before_runtime_import(
    monkeypatch, capsys, gripper, mirror,
):
    def forbidden_runtime():
        pytest.fail("calibration preflight must happen before any adapter runtime import")

    monkeypatch.setattr(demo, "_load_runtime", forbidden_runtime)
    with pytest.raises(SystemExit) as exc:
        demo.main([*CHANNELS, "--connect", "--follower-gripper", gripper, *mirror])
    assert exc.value.code == 2
    assert "--allow-gripper-calibration" in capsys.readouterr().err

def test_connected_sampling_reads_and_holds_both_before_disconnect(pair, monkeypatch):
    events, arms, _, _ = pair
    now = [0.0]
    monkeypatch.setattr(demo.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(demo.time, "sleep", lambda seconds: now.__setitem__(0, now[0] + seconds))
    assert demo.main([*CHANNELS, "--connect", "--duration", "0.1", "--allow-gripper-calibration"]) == 0
    assert ("leader", "read") in events and ("follower", "read") in events
    assert not any(event[1] == "send" for event in events)
    assert events[-4:] == [
        ("follower", "hold"), ("leader", "hold"),
        ("follower", "disconnect"), ("leader", "disconnect"),
    ]
    assert arms["leader"].kwargs["channel"] == "can1"
    assert arms["follower"].kwargs["channel"] == "can0"
    assert arms["leader"].kwargs["allow_gripper_calibration"] is True

def test_crank_follower_does_not_require_linear_calibration_opt_in(pair, monkeypatch):
    events, arms, _, _ = pair
    monkeypatch.setattr(demo, "sample_pair", lambda *args: None)
    assert demo.main([*CHANNELS, "--connect", "--follower-gripper", "crank_4310"]) == 0
    assert ("follower", "connect") in events
    assert arms["follower"].kwargs["gripper_type"] == "crank_4310"
    assert arms["follower"].kwargs["allow_gripper_calibration"] is False

def test_aligned_mirror_uses_bridge_and_forwards_explicit_calibration(pair):
    events, arms, _, _ = pair
    assert demo.main([*CHANNELS, "--connect", "--mirror", "--allow-gripper-calibration"]) == 0
    assert ("bridge", "mirror") in events
    assert ("follower", "send") in events
    for arm in arms.values():
        assert arm.kwargs["allow_gripper_calibration"] is True
        assert arm.kwargs["max_relative_target"] == 0.1

@pytest.mark.parametrize("joints", [[0.2] * 6, [float("nan")] * 6, [0.0] * 5])
def test_unaligned_or_invalid_positions_never_send_targets(pair, monkeypatch, joints):
    events, _, fake_arm, bridge = pair

    def follower(**kwargs):
        arm = fake_arm("follower", **kwargs)
        arm.joints = joints
        return arm

    monkeypatch.setattr(demo, "_load_runtime", lambda: (
        lambda **kw: fake_arm("leader", **kw), follower, bridge,
    ))
    assert demo.main([*CHANNELS, "--connect", "--mirror", "--allow-gripper-calibration"]) == 1
    assert not any(event[1] in {"mirror", "send"} for event in events)
    assert events[-4:] == [
        ("follower", "hold"), ("leader", "hold"),
        ("follower", "disconnect"), ("leader", "disconnect"),
    ]

@pytest.mark.parametrize("failure", ["false", "exception", "interrupt"])
def test_partial_follower_startup_cleans_up_both_arms(pair, monkeypatch, failure):
    events, _, fake_arm, bridge = pair

    def follower(**kwargs):
        arm = fake_arm("follower", **kwargs)
        if failure == "false":
            arm.connect_result = False
        elif failure == "exception":
            arm.connect_error = RuntimeError("startup failed after motor connection")
        else:
            arm.connect_error = KeyboardInterrupt()
        return arm

    monkeypatch.setattr(demo, "_load_runtime", lambda: (
        lambda **kw: fake_arm("leader", **kw), follower, bridge,
    ))
    assert demo.main([*CHANNELS, "--connect", "--allow-gripper-calibration"]) == (
        130 if failure == "interrupt" else 1
    )
    assert events[-4:] == [
        ("follower", "hold"), ("leader", "hold"),
        ("follower", "disconnect"), ("leader", "disconnect"),
    ]

def test_rejected_teleop_command_stops_the_session(pair, monkeypatch):
    events, _, fake_arm, bridge = pair

    def follower(**kwargs):
        arm = fake_arm("follower", **kwargs)
        arm.send_result = False
        return arm

    monkeypatch.setattr(demo, "_load_runtime", lambda: (
        lambda **kw: fake_arm("leader", **kw), follower, bridge,
    ))
    assert demo.main([*CHANNELS, "--connect", "--mirror", "--allow-gripper-calibration"]) == 1
    assert events[-4:] == [
        ("follower", "hold"), ("leader", "hold"),
        ("follower", "disconnect"), ("leader", "disconnect"),
    ]

def test_hold_failure_does_not_skip_other_hold_or_disconnects(pair, monkeypatch):
    events, _, fake_arm, bridge = pair

    def follower(**kwargs):
        arm = fake_arm("follower", **kwargs)
        arm.stop_error = RuntimeError("CAN unavailable")
        return arm

    monkeypatch.setattr(demo, "_load_runtime", lambda: (
        lambda **kw: fake_arm("leader", **kw), follower, bridge,
    ))
    assert demo.main([*CHANNELS, "--connect", "--mirror", "--allow-gripper-calibration"]) == 1
    assert events[-4:] == [
        ("follower", "hold"), ("leader", "hold"),
        ("follower", "disconnect"), ("leader", "disconnect"),
    ]

@pytest.mark.parametrize("joint,delta,duration", [(1, 0.005, 3.0), (6, -0.01, 2.0)])
def test_small_motion_changes_one_joint_and_returns_slowly(
    pair, monkeypatch, capsys, joint, delta, duration,
):
    events, arms, fake_arm, bridge = pair
    initial = [0.2, 0.3, 0.4, 0.5, -0.3, 0.2]

    def follower(**kwargs):
        arm = fake_arm("follower", **kwargs)
        arm.joints = initial.copy()
        return arm

    monkeypatch.setattr(demo, "_load_runtime", lambda: (
        lambda **kw: fake_arm("leader", **kw), follower, bridge,
    ))
    assert demo.main([
        *CHANNELS, "--connect", "--small-motion", "--allow-gripper-calibration",
        "--joint", str(joint), "--delta-rad", str(delta),
        "--move-duration", str(duration), "--duration", "0.001",
    ]) == 0
    moves = [event for event in events if event[1] == "move"]
    target = initial.copy()
    target[joint - 1] += delta
    assert moves == [
        ("follower", "move", target, 0.05, duration),
        ("follower", "move", initial, 0.05, duration),
    ]
    assert arms["follower"].joints == initial
    assert not any(event[1] in {"mirror", "send"} for event in events)
    output = capsys.readouterr().out
    assert f"follower J{joint}" in output
    assert "positive direction" in output and "negative direction" in output
    assert "Small outward motion" in output and "Slow return to captured pose" in output
    assert "deg" in output and f"over {duration:g}s" in output
    assert events[-4:] == [
        ("follower", "hold"), ("leader", "hold"),
        ("follower", "disconnect"), ("leader", "disconnect"),
    ]

@pytest.mark.parametrize("joints", [
    [0, 0, 0, 1.712, 0, 0],  # A real J4 readback: inside the SDK buffer, outside nominal.
    [3.129, 0, 0, 0, 0, 0],  # Initial pose fits; the +0.005 target does not.
    [float("nan"), 0, 0, 0, 0, 0],
    [0] * 5,
])
def test_small_motion_rejects_invalid_initial_or_target_before_moving(pair, monkeypatch, joints):
    events, _, fake_arm, bridge = pair

    def follower(**kwargs):
        arm = fake_arm("follower", **kwargs)
        arm.joints = joints
        return arm

    monkeypatch.setattr(demo, "_load_runtime", lambda: (
        lambda **kw: fake_arm("leader", **kw), follower, bridge,
    ))
    assert demo.main([*CHANNELS, "--connect", "--small-motion", "--allow-gripper-calibration"]) == 1
    assert not any(event[1] == "move" for event in events)
    assert ("follower", "hold") in events and ("leader", "hold") in events

@pytest.mark.parametrize("limits", [{}, {
    "joint_limits_lo": [0] * 5, "joint_limits_hi": [1] * 6,
}, {
    "joint_limits_lo": [0] * 6, "joint_limits_hi": [float("inf")] * 6,
}, {
    "joint_limits_lo": [1] * 6, "joint_limits_hi": [0] * 6,
}])
def test_small_motion_requires_valid_nominal_limits(pair, monkeypatch, limits):
    events, _, fake_arm, bridge = pair

    def follower(**kwargs):
        arm = fake_arm("follower", **kwargs)
        arm.CAPABILITIES = limits
        return arm

    monkeypatch.setattr(demo, "_load_runtime", lambda: (
        lambda **kw: fake_arm("leader", **kw), follower, bridge,
    ))
    assert demo.main([*CHANNELS, "--connect", "--small-motion", "--allow-gripper-calibration"]) == 1
    assert not any(event[1] == "move" for event in events)

@pytest.mark.parametrize("failure", [
    "false", "exception", "interrupt", "stopped", "drift", "overshoot",
])
def test_small_motion_failure_never_sends_a_return_target(pair, monkeypatch, failure):
    events, _, fake_arm, _ = pair
    original_move = fake_arm.move_joints

    def failed_move(self, joints, **kwargs):
        original_move(self, joints, **kwargs)
        if failure == "exception":
            raise RuntimeError("motor communication failed")
        if failure == "interrupt":
            raise KeyboardInterrupt
        if failure == "false":
            return False
        if failure == "stopped":
            self.stopped = True
        elif failure == "drift":
            self.joints[3] += 0.02
        elif failure == "overshoot":
            self.joints[0] += 0.02
        return True

    monkeypatch.setattr(fake_arm, "move_joints", failed_move)
    assert demo.main([*CHANNELS, "--connect", "--small-motion", "--allow-gripper-calibration"]) == (
        130 if failure == "interrupt" else 1
    )
    assert len([event for event in events if event[1] == "move"]) == 1
    assert events[-4:] == [
        ("follower", "hold"), ("leader", "hold"),
        ("follower", "disconnect"), ("leader", "disconnect"),
    ]

@pytest.mark.parametrize("leg,joint,delta,readback,error", [
    (1, 1, 0.005, 0.0, "target tracking error"),  # No outward progress.
    (1, 1, 0.005, 0.0039, "target tracking error"),
    (1, 1, 0.0004, 0.00019, "target tracking error"),  # Half-offset tolerance.
    (1, 6, -0.005, 0.005, "target tracking error"),  # Wrong direction.
    (1, 1, 0.01, 0.010000000002, "displacement from the captured pose"),
    (2, 1, 0.005, 0.005, "target tracking error"),  # Never returned.
    (2, 1, 0.005, 0.0011, "target tracking error"),
    (2, 1, 0.0004, 0.00021, "target tracking error"),
    (2, 6, -0.005, -0.02, "displacement from the captured pose"),
    (2, 1, 0.005, 0.02, "displacement from the captured pose"),
])
def test_small_motion_rejects_selected_joint_readback_without_retry(
    pair, monkeypatch, capsys, leg, joint, delta, readback, error,
):
    events, _, fake_arm, _ = pair
    original_move = fake_arm.move_joints
    calls = 0

    def inaccurate_move(self, joints, **kwargs):
        nonlocal calls
        calls += 1
        original_move(self, joints, **kwargs)
        if calls == leg:
            self.joints[joint - 1] = readback
        return True

    monkeypatch.setattr(fake_arm, "move_joints", inaccurate_move)
    assert demo.main([
        *CHANNELS, "--connect", "--small-motion", "--allow-gripper-calibration",
        "--joint", str(joint), "--delta-rad", str(delta),
    ]) == 1
    assert calls == leg
    assert error in capsys.readouterr().err
    assert events[-4:] == [
        ("follower", "hold"), ("leader", "hold"),
        ("follower", "disconnect"), ("leader", "disconnect"),
    ]

@pytest.mark.parametrize("delta,outward,returned", [
    (0.005, 0.0042, 0.0008),
    (0.0004, 0.00025, -0.00015),
    (-0.005, -0.0042, -0.0008),
    (0.01, 0.0100000000005, 0.0),  # Floating-point allowance at displacement cap.
    (-0.01, -0.0100000000005, 0.0),
])
def test_small_motion_accepts_both_readbacks_within_observation_guards(
    pair, monkeypatch, capsys, delta, outward, returned,
):
    events, _, fake_arm, _ = pair
    original_move = fake_arm.move_joints
    readbacks = iter([outward, returned])

    def measured_move(self, joints, **kwargs):
        original_move(self, joints, **kwargs)
        self.joints[0] = next(readbacks)
        return True

    monkeypatch.setattr(fake_arm, "move_joints", measured_move)
    assert demo.main([
        *CHANNELS, "--connect", "--small-motion", "--allow-gripper-calibration", "--delta-rad", str(delta),
    ]) == 0
    assert len([event for event in events if event[1] == "move"]) == 2
    output = capsys.readouterr().out
    assert "Software observation guards after each leg" in output
    assert "do not establish hardware accuracy" in output

def test_small_motion_rejects_offset_below_captured_pose_resolution(pair):
    events, _, fake_arm, _ = pair
    follower = fake_arm("follower")
    follower.live = True
    follower.joints[0] = 0.2
    with pytest.raises(RuntimeError, match="below the resolution of the captured pose"):
        demo.small_follower_motion(follower, joint=1, delta_rad=1e-300, duration_s=3.0)
    assert not any(event[1] == "move" for event in events)

@pytest.fixture
def settling_follower(pair):
    _, _, fake_arm, _ = pair
    follower = fake_arm("follower")
    follower.live = True
    follower.joints = [0.2, 0.002, 0.4, 0.5, -0.3, 0.2]
    return follower

def observe_startup(follower):
    return demo._settled_follower_pose(
        follower,
        follower.CAPABILITIES["joint_limits_lo"],
        follower.CAPABILITIES["joint_limits_hi"],
    )

def test_startup_observes_full_window_then_returns_actual_last_positive_pose(
    pair, settling_follower, fake_clock, monkeypatch,
):
    samples = []

    def read():
        pose = settling_follower.joints.copy()
        pose[1] = -0.000190737 if fake_clock.now < 0.4 else 0.002 + fake_clock.now * 0.0001
        samples.append((fake_clock.now, pose.copy()))
        return pose

    monkeypatch.setattr(settling_follower, "get_joint_positions", read)
    actual = observe_startup(settling_follower)
    assert fake_clock.now == pytest.approx(2.0)
    assert samples[0][1][1] == -0.000190737
    assert len(samples) >= 60, "one favourable sample must not bypass the 30 Hz observation"
    assert actual == samples[-1][1]
    assert actual[1] == pytest.approx(0.0022), (
        "return measured feedback, without averaging or clipping"
    )
    assert not any(event[1] in {"move", "send", "hold"} for event in pair[0])

@pytest.mark.parametrize("oscillates", [False, True], ids=["always-negative", "crosses-boundary"])
def test_startup_rejects_negative_or_boundary_oscillating_tail(
    pair, settling_follower, fake_clock, monkeypatch, oscillates,
):
    samples = []

    def read():
        pose = settling_follower.joints.copy()
        positive = oscillates and (len(samples) % 2 or fake_clock.now >= 2.0)
        pose[1] = 0.0002 if positive else -0.000190737
        samples.append(pose)
        return pose

    monkeypatch.setattr(settling_follower, "get_joint_positions", read)
    with pytest.raises(RuntimeError, match="outside nominal"):
        observe_startup(settling_follower)
    assert fake_clock.now == pytest.approx(2.0)
    if oscillates:
        assert samples[-1][1] > 0, "a lucky final positive sample must not permit movement"
    assert not any(event[1] in {"move", "send", "hold"} for event in pair[0])

def test_startup_rejects_unstable_tail_even_when_every_sample_fits_limits(
    pair, settling_follower, fake_clock, monkeypatch,
):
    count = 0

    def read():
        nonlocal count
        count += 1
        pose = settling_follower.joints.copy()
        pose[1] = 0.002 if count % 2 else 0.004
        return pose

    monkeypatch.setattr(settling_follower, "get_joint_positions", read)
    with pytest.raises(RuntimeError, match="not stable"):
        observe_startup(settling_follower)
    assert fake_clock.now == pytest.approx(2.0)
    assert not any(event[1] in {"move", "send", "hold"} for event in pair[0])

def test_startup_rejects_early_displacement_even_if_later_samples_would_settle(
    pair, settling_follower, fake_clock, monkeypatch,
):
    def read():
        pose = settling_follower.joints.copy()
        if 0.1 <= fake_clock.now < 0.3:
            pose[3] += 0.010001
        return pose

    monkeypatch.setattr(settling_follower, "get_joint_positions", read)
    with pytest.raises(RuntimeError, match="displacement"):
        observe_startup(settling_follower)
    assert 0.1 <= fake_clock.now < 2.0
    assert not any(event[1] in {"move", "send", "hold"} for event in pair[0])

@pytest.mark.parametrize("bad_pose", [
    None,
    [0.0] * 5,
    [float("nan"), 0.002, 0.4, 0.5, -0.3, 0.2],
    [0.2, float("inf"), 0.4, 0.5, -0.3, 0.2],
    [0.2, "bad", 0.4, 0.5, -0.3, 0.2],
])
def test_startup_rejects_each_bad_sample_before_tail_validation(
    pair, settling_follower, fake_clock, monkeypatch, bad_pose,
):
    def read():
        return bad_pose if fake_clock.now >= 0.2 else settling_follower.joints.copy()

    monkeypatch.setattr(settling_follower, "get_joint_positions", read)
    with pytest.raises(RuntimeError, match="[Ss]tartup observation"):
        observe_startup(settling_follower)
    assert 0.2 <= fake_clock.now < 2.0
    assert not any(event[1] in {"move", "send", "hold"} for event in pair[0])

def test_startup_rejects_observation_gap_instead_of_accepting_one_late_sample(
    pair, settling_follower, fake_clock, monkeypatch,
):
    def stalled_sleep(seconds):
        fake_clock.now += 2.0 + seconds

    monkeypatch.setattr(demo.time, "sleep", stalled_sleep)
    with pytest.raises(RuntimeError, match="[Ss]tartup observation"):
        observe_startup(settling_follower)
    assert not any(event[1] in {"move", "send", "hold"} for event in pair[0])

def test_startup_checks_preceding_sample_to_cover_the_entire_stable_window(
    pair, settling_follower, fake_clock, monkeypatch,
):
    first_sleep = True

    def shifted_sleep(seconds):
        nonlocal first_sleep
        fake_clock.now += 0.04 if first_sleep else seconds
        first_sleep = False

    def read():
        pose = settling_follower.joints.copy()
        pose[1] = -0.000190737 if 1.45 < fake_clock.now < 1.5 else 0.0002
        return pose

    monkeypatch.setattr(demo.time, "sleep", shifted_sleep)
    monkeypatch.setattr(settling_follower, "get_joint_positions", read)
    with pytest.raises(RuntimeError, match="outside nominal"):
        observe_startup(settling_follower)
    assert fake_clock.now == pytest.approx(2.0)
    assert not any(event[1] in {"move", "send", "hold"} for event in pair[0])

@pytest.mark.parametrize("failure", ["stopped", "disconnected", "interrupt"])
def test_startup_observation_failure_cleans_up_pair_without_motion(
    pair, fake_clock, monkeypatch, failure,
):
    events, _, fake_arm, _ = pair
    original_read = fake_arm.get_joint_positions

    def interrupted_read(self):
        if self.role == "follower" and fake_clock.now >= 0.2:
            if failure == "interrupt":
                raise KeyboardInterrupt
            if failure == "stopped":
                self.stopped = True
            else:
                self.live = False
        return original_read(self)

    monkeypatch.setattr(fake_arm, "get_joint_positions", interrupted_read)
    assert demo.main([*CHANNELS, "--connect", "--small-motion", "--allow-gripper-calibration"]) == (
        130 if failure == "interrupt" else 1
    )
    assert not any(event[1] in {"move", "send"} for event in events)
    assert events[-4:] == [
        ("follower", "hold"), ("leader", "hold"),
        ("follower", "disconnect"), ("leader", "disconnect"),
    ]

@pytest.mark.parametrize("failure", ["stopped", "disconnected"])
def test_startup_rechecks_health_when_final_read_changes_connection_state(
    pair, settling_follower, fake_clock, monkeypatch, failure,
):
    def final_read():
        if fake_clock.now >= 2.0:
            if failure == "stopped":
                settling_follower.stopped = True
            else:
                settling_follower.live = False
        return settling_follower.joints.copy()

    monkeypatch.setattr(settling_follower, "get_joint_positions", final_read)
    with pytest.raises(RuntimeError, match=failure):
        observe_startup(settling_follower)
    assert fake_clock.now == pytest.approx(2.0)
    assert not any(event[1] in {"move", "send", "hold"} for event in pair[0])

def test_tiny_motion_captures_settled_pose_without_clipping_early_negative_j2(
    pair, fake_clock, monkeypatch,
):
    events, _, fake_arm, _ = pair
    original_read = fake_arm.get_joint_positions
    first_move_times = []
    original_move = fake_arm.move_joints

    def startup_read(self):
        if self.role == "follower" and not first_move_times:
            pose = self.joints.copy()
            pose[1] = -0.000190737 if fake_clock.now < 0.4 else 0.002
            return pose
        return original_read(self)

    def move(self, *args, **kwargs):
        first_move_times.append(fake_clock.now)
        return original_move(self, *args, **kwargs)

    monkeypatch.setattr(fake_arm, "get_joint_positions", startup_read)
    monkeypatch.setattr(fake_arm, "move_joints", move)
    assert demo.main([*CHANNELS, "--connect", "--small-motion", "--allow-gripper-calibration"]) == 0
    moves = [event for event in events if event[1] == "move"]
    assert len(moves) == 2
    assert first_move_times[0] >= 2.0
    assert moves[0][2][1] == moves[1][2][1] == 0.002

@pytest.fixture
def small_teleop(pair, monkeypatch):
    events, _, fake_arm, fake_bridge = pair
    state = SimpleNamespace(
        sessions=[], bridges=[], finish_error=None, step_error=None,
        leader_start=[0.2, 0.3, 0.4, -0.5, -0.3, 0.2],
        follower_start=[0.2, 0.3, 0.4, 1.0, -0.3, 0.2],
    )

    class Proxy:
        def __init__(self, arm):
            self.arm = arm

        def __getattr__(self, name):
            return getattr(self.arm, name)

    class Session:
        def __init__(self, leader, follower, leader_start, follower_start, gripper_start, *, joint):
            self.leader, self.follower = leader, follower
            self.leader_start = list(leader_start)
            self.follower_start = list(follower_start)
            self.gripper_start, self.joint = gripper_start, joint
            self.leader_proxy, self.follower_proxy = Proxy(leader), Proxy(follower)
            self.steps = []
            state.sessions.append(self)
            events.append(("session", "construct"))

        def on_step(self, leader_joints, follower_joints):
            self.steps.append((leader_joints, follower_joints))
            events.append(("session", "step"))
            if state.step_error is not None:
                raise state.step_error

        def finish(self):
            events.append(("session", "finish"))
            if state.finish_error is not None:
                raise state.finish_error

    class Bridge(fake_bridge):
        def __init__(self, leader, follower):
            super().__init__(leader, follower)
            state.bridges.append(self)

        def mirror(self, *, rate_hz, duration_s, on_step):
            self.parameters = (rate_hz, duration_s, on_step)
            super().mirror(rate_hz=rate_hz, duration_s=duration_s, on_step=on_step)

    def leader(**kwargs):
        arm = fake_arm("leader", **kwargs)
        arm.joints = state.leader_start.copy()
        return arm

    def follower(**kwargs):
        arm = fake_arm("follower", **kwargs)
        arm.joints = state.follower_start.copy()
        return arm

    monkeypatch.setattr(demo, "_load_runtime", lambda: (leader, follower, Bridge))
    monkeypatch.setattr(demo, "_load_small_teleop_session", lambda: Session, raising=False)
    return state

@pytest.mark.parametrize("joint,duration", [(1, 5), (4, 10), (6, 30)])
def test_small_teleop_uses_session_proxies_after_settling_without_absolute_alignment(
    pair, small_teleop, fake_clock, monkeypatch, joint, duration,
):
    events, arms, _, _ = pair

    def forbidden_alignment(*args, **kwargs):
        pytest.fail("relative teleop must not require matching absolute arm positions")

    monkeypatch.setattr(demo, "require_initial_alignment", forbidden_alignment)
    assert demo.main([
        *CHANNELS, "--connect", "--small-teleop", "--allow-gripper-calibration",
        "--joint", str(joint), "--duration", str(duration),
    ]) == 0
    assert len(small_teleop.sessions) == len(small_teleop.bridges) == 1
    session, bridge = small_teleop.sessions[0], small_teleop.bridges[0]
    assert session.leader is arms["leader"] and session.follower is arms["follower"]
    assert session.leader_start == small_teleop.leader_start
    assert session.follower_start == small_teleop.follower_start
    assert session.gripper_start == 0.5 and session.joint == joint
    assert bridge.leader is session.leader_proxy
    assert bridge.follower is session.follower_proxy
    assert bridge.parameters == (30, duration, session.on_step)
    assert fake_clock.now >= 2.0, "the follower must settle before session construction"
    assert session.steps
    assert events.index(("session", "step")) < events.index(("session", "finish"))
    assert not any(event[1] == "move" for event in events), "no automatic alignment or return"
    assert events[-4:] == [
        ("follower", "hold"), ("leader", "hold"),
        ("follower", "disconnect"), ("leader", "disconnect"),
    ]

def test_small_teleop_default_duration_is_ten_seconds(pair, small_teleop):
    assert demo.main([*CHANNELS, "--connect", "--small-teleop", "--allow-gripper-calibration"]) == 0
    rate, duration, _ = small_teleop.bridges[0].parameters
    assert rate == 30 and duration == 10

@pytest.mark.parametrize("condition", ["leader did not move", "follower did not track"])
def test_small_teleop_failed_completion_reports_failure_and_cleans_both_arms(
    pair, small_teleop, capsys, condition,
):
    events, _, _, _ = pair
    small_teleop.finish_error = RuntimeError(condition)
    assert demo.main([*CHANNELS, "--connect", "--small-teleop", "--allow-gripper-calibration"]) == 1
    assert condition in capsys.readouterr().err
    assert ("session", "finish") in events
    assert not any(event[1] == "move" for event in events)
    assert events[-4:] == [
        ("follower", "hold"), ("leader", "hold"),
        ("follower", "disconnect"), ("leader", "disconnect"),
    ]

@pytest.mark.parametrize("interrupted", [False, True])
def test_small_teleop_step_failure_cleans_up_without_finish_or_recovery_motion(
    pair, small_teleop, interrupted,
):
    events, _, _, _ = pair
    small_teleop.step_error = KeyboardInterrupt() if interrupted else RuntimeError("unsafe step")
    assert demo.main([*CHANNELS, "--connect", "--small-teleop", "--allow-gripper-calibration"]) == (
        130 if interrupted else 1
    )
    assert ("session", "finish") not in events
    assert not any(event[1] == "move" for event in events)
    assert events[-4:] == [
        ("follower", "hold"), ("leader", "hold"),
        ("follower", "disconnect"), ("leader", "disconnect"),
    ]

@pytest.mark.parametrize("leader_start", [[0.0] * 5, [float("nan")] * 6])
def test_small_teleop_invalid_leader_baseline_never_starts_session(
    pair, small_teleop, leader_start,
):
    events, _, _, _ = pair
    small_teleop.leader_start = leader_start
    assert demo.main([*CHANNELS, "--connect", "--small-teleop", "--allow-gripper-calibration"]) == 1
    assert small_teleop.sessions == small_teleop.bridges == []
    assert not any(event[1] in {"move", "send"} for event in events)
    assert events[-4:] == [
        ("follower", "hold"), ("leader", "hold"),
        ("follower", "disconnect"), ("leader", "disconnect"),
    ]

def test_small_teleop_unsettled_follower_never_starts_session(pair, small_teleop, monkeypatch):
    events, _, _, _ = pair

    def reject_settling(*args):
        raise RuntimeError("follower did not settle")

    monkeypatch.setattr(demo, "_settled_follower_pose", reject_settling)
    assert demo.main([*CHANNELS, "--connect", "--small-teleop", "--allow-gripper-calibration"]) == 1
    assert small_teleop.sessions == small_teleop.bridges == []
    assert not any(event[1] in {"move", "send"} for event in events)
    assert events[-4:] == [
        ("follower", "hold"), ("leader", "hold"),
        ("follower", "disconnect"), ("leader", "disconnect"),
    ]

@pytest.mark.parametrize("signal_name", ["SIGINT", "SIGTERM"])
def test_small_teleop_remembers_interrupt_swallowed_by_bridge_and_restores_handlers(
    pair, small_teleop, monkeypatch, signal_name,
):
    events, _, _, fake_bridge = pair
    signals = (demo.signal.SIGINT, demo.signal.SIGTERM)
    original_handlers = {signum: demo.signal.getsignal(signum) for signum in signals}
    signum = getattr(demo.signal, signal_name)

    def swallowing_mirror(self, **kwargs):
        events.append(("bridge", "mirror"))
        # Invoke the installed callable directly; never deliver an OS signal.
        handler = demo.signal.getsignal(signum)
        assert callable(handler)
        try:
            handler(signum, None)
        except KeyboardInterrupt:
            events.append(("bridge", "swallowed interrupt"))

    monkeypatch.setattr(fake_bridge, "mirror", swallowing_mirror)
    try:
        assert demo.main([
            *CHANNELS, "--connect", "--small-teleop", "--allow-gripper-calibration",
        ]) == 130
        assert ("bridge", "swallowed interrupt") in events
        assert ("session", "finish") not in events
        assert not any(event[1] in {"move", "send"} for event in events)
        assert events[-4:] == [
            ("follower", "hold"), ("leader", "hold"),
            ("follower", "disconnect"), ("leader", "disconnect"),
        ]
        for tested_signal, handler in original_handlers.items():
            assert demo.signal.getsignal(tested_signal) is handler
    finally:
        # Preserve the test process even if a regression breaks restoration.
        for tested_signal, handler in original_handlers.items():
            demo.signal.signal(tested_signal, handler)

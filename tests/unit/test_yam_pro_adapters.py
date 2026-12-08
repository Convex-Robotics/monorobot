"""YAM Pro pair acceptance tests: fake I2RT only, never open a CAN interface."""

from __future__ import annotations

import builtins
import sys
import threading
import time
import types
from enum import Enum
from types import SimpleNamespace

import numpy as np
import pytest

from monorobot.hal.base import TorqueMode, UnsupportedTorqueModeError

pytestmark = pytest.mark.unit

ARM_POSITION = np.array([0.2, 1.0, 1.0, 0.2, 0.0, 0.0])
# Command limits of the pinned cbe48976 factory: nominal limits plus its 0.15 rad buffer.
SDK_JOINT_LIMITS = np.array([
    [-2.617, 3.13], [0.0, 3.65], [0.0, 3.13],
    [-1.57, 1.57], [-1.57, 1.57], [-2.09, 2.09],
]) + np.array([-0.15, 0.15])

class FakeGripperType(Enum):
    CRANK_4310 = "crank_4310"
    LINEAR_4310 = "linear_4310"
    LINEAR_3507 = "linear_3507"
    YAM_TEACHING_HANDLE = "yam_teaching_handle"

    @classmethod
    def from_string_name(cls, name):
        return cls(name)

    def get_gripper_needs_calibration(self):
        return self in (self.LINEAR_4310, self.LINEAR_3507)

class FakeRobot:
    """An SDK double whose measured positions differ from the commanded ones.

    This catches guards that bound successive targets instead of their distance from the physical arm.
    """

    def __init__(self, *, leader=False, modern_handle=True):
        self.position = ARM_POSITION.copy() if leader else np.r_[ARM_POSITION, 0.6]
        self.commands = []
        self.position_command_attempts = []
        self.state_commands = []
        self.closed = 0
        self.read_error = None
        self.command_error = None
        self._kp = np.ones(len(self.position)) * 10.0
        self._kd = np.ones(len(self.position))
        self._joint_limits = SDK_JOINT_LIMITS.copy()
        self.use_gravity_comp = True
        self.xml_path = None
        self.handle = SimpleNamespace(position=0.25, io_inputs=[False, False])
        self.motor_chain = SimpleNamespace(running=True)
        if modern_handle:
            self.motor_chain.get_same_bus_device_states = lambda: [self.handle]
        else:
            self.motor_chain.same_bus_device_states = [self.handle]

    def get_joint_pos(self):
        if self.read_error:
            raise self.read_error
        return self.position.copy()

    def get_observations(self):
        return {
            "joint_pos": self.get_joint_pos(),
            "joint_vel": np.zeros(len(self.position)),
            "joint_eff": np.zeros(len(self.position)),
        }

    def command_joint_pos(self, position):
        # The real SDK clips the supplied NumPy array in place. Record entry
        # separately so invalid limit metadata cannot hide a forbidden PD call.
        self.position_command_attempts.append(np.asarray(position).copy())
        if self.command_error:
            raise self.command_error
        position = np.asarray(position, dtype=float)
        position[:6] = np.clip(position[:6], self._joint_limits[:, 0], self._joint_limits[:, 1])
        self.commands.append(position.copy())

    def command_joint_state(self, state):
        self.state_commands.append({key: np.asarray(value).copy() for key, value in state.items()})

    def update_kp_kd(self, kp, kd):
        self._kp = np.asarray(kp).copy()
        self._kd = np.asarray(kd).copy()

    def zero_torque_mode(self):
        pytest.fail("I2RT zero_torque_mode must not implement the adapter's hold stop")

    def close(self):
        self.closed += 1
        self.motor_chain.running = False

@pytest.fixture
def fake_sdk(monkeypatch):
    """Install only explicit fake modules; retain real factory signatures."""
    # Installing the real SDK must not change these unit tests' FK behavior.
    # Dedicated FK tests replace this sentinel with their own MuJoCo double.
    monkeypatch.setitem(sys.modules, "mujoco", None)
    sdk = SimpleNamespace(robot=FakeRobot(), calls=[], factory_error=None)

    def create(channel, gripper_type, zero_gravity_mode, arm_type=None):
        sdk.calls.append({
            "channel": channel,
            "gripper_type": gripper_type,
            "zero_gravity_mode": zero_gravity_mode,
            "arm_type": arm_type,
        })
        if sdk.factory_error:
            raise sdk.factory_error
        return sdk.robot

    def old_factory(channel="can0", gripper_type=FakeGripperType.CRANK_4310,
                    zero_gravity_mode=True):
        return create(channel, gripper_type, zero_gravity_mode)

    def new_factory(channel="can0", gripper_type=FakeGripperType.CRANK_4310,
                    zero_gravity_mode=True, arm_type="yam"):
        return create(channel, gripper_type, zero_gravity_mode, arm_type)

    modules = {}
    for name in ("i2rt", "i2rt.robots", "i2rt.robots.get_robot",
                 "i2rt.robots.utils", "i2rt.robots.motor_chain_robot"):
        module = types.ModuleType(name)
        module.__path__ = []
        modules[name] = module
        monkeypatch.setitem(sys.modules, name, module)
    for name in ("i2rt.robots.utils", "i2rt.robots.motor_chain_robot"):
        modules[name].GripperType = FakeGripperType
    modules["i2rt.robots.get_robot"].get_yam_robot = old_factory
    sdk.use_new_factory = lambda: setattr(
        modules["i2rt.robots.get_robot"], "get_yam_robot", new_factory
    )
    yield sdk

@pytest.fixture
def follower(fake_sdk):
    from monorobot.hal.adapters.i2rt_yam_pro import YAMProFollowerAdapter

    arm = YAMProFollowerAdapter(channel="can0", allow_gripper_calibration=True)
    assert arm.connect() is True
    fake_sdk.robot.commands.clear()
    yield arm
    arm.disconnect()

@pytest.fixture
def leader(fake_sdk):
    from monorobot.hal.adapters.i2rt_yam_pro import YAMProLeaderAdapter

    fake_sdk.robot = FakeRobot(leader=True)
    arm = YAMProLeaderAdapter(channel="can1")
    assert arm.connect() is True
    fake_sdk.robot.commands.clear()
    yield arm
    arm.disconnect()

def test_construction_and_disconnected_cleanup_do_not_import_i2rt(monkeypatch):
    real_import = builtins.__import__

    def reject_i2rt(name, *args, **kwargs):
        if name == "i2rt" or name.startswith("i2rt."):
            pytest.fail("Constructing an adapter must not import the hardware SDK")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", reject_i2rt)
    from monorobot.hal.adapters.i2rt_yam_pro import YAMProFollowerAdapter, YAMProLeaderAdapter

    for arm in (YAMProFollowerAdapter(channel="can0"), YAMProLeaderAdapter(channel="can1")):
        assert arm.is_connected() is False
        arm.emergency_stop()
        arm.disconnect()

@pytest.mark.parametrize(("role", "flag"), [
    ("leader", "allow_gripper_calibration"),
    ("follower", "allow_gripper_calibration"),
    ("follower", "zero_gravity_mode"),
])
@pytest.mark.parametrize("value", ["false", "true", "0", "1", 0, 1, None])
def test_startup_flags_reject_non_booleans_before_sdk_import(monkeypatch, role, flag, value):
    from monorobot.hal.adapters.i2rt_yam_pro import YAMProFollowerAdapter, YAMProLeaderAdapter

    real_import = builtins.__import__

    def reject_i2rt(name, *args, **kwargs):
        if name == "i2rt" or name.startswith("i2rt."):
            pytest.fail("Invalid startup flags must fail before importing the hardware SDK")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", reject_i2rt)
    adapter = YAMProLeaderAdapter if role == "leader" else YAMProFollowerAdapter
    with pytest.raises(ValueError, match=f"{flag} must be a bool"):
        adapter(channel="can0", **{flag: value})

@pytest.mark.parametrize("role", ["leader", "follower"])
@pytest.mark.parametrize("value", [True, False])
def test_startup_flags_accept_actual_booleans_without_connecting(fake_sdk, role, value):
    from monorobot.hal.adapters.i2rt_yam_pro import YAMProFollowerAdapter, YAMProLeaderAdapter

    if role == "leader":
        arm = YAMProLeaderAdapter(channel="can1", allow_gripper_calibration=value)
    else:
        arm = YAMProFollowerAdapter(channel="can0", allow_gripper_calibration=value, zero_gravity_mode=value)
    assert not arm.is_connected()
    assert fake_sdk.calls == []

def test_leader_refuses_zero_gravity_mode_it_would_ignore():
    """The leader's startup mode is initial_torque_mode; a zero_gravity_mode would silently do nothing."""
    from monorobot.hal.adapters.i2rt_yam_pro import YAMProLeaderAdapter

    with pytest.raises(TypeError, match="zero_gravity_mode"):
        YAMProLeaderAdapter(channel="can1", zero_gravity_mode=False)

@pytest.mark.parametrize("role", ["leader", "follower"])
def test_the_can_channel_has_no_default_and_is_never_guessed(monkeypatch, role):
    """can0 may be the other arm of a pair, which would get this arm's commands."""
    import inspect

    from monorobot.hal.adapters.i2rt_yam_pro import YAMProFollowerAdapter, YAMProLeaderAdapter

    real_import = builtins.__import__

    def reject_i2rt(name, *args, **kwargs):
        if name == "i2rt" or name.startswith("i2rt."):
            pytest.fail("A missing channel must fail before importing the hardware SDK")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", reject_i2rt)
    adapter = YAMProLeaderAdapter if role == "leader" else YAMProFollowerAdapter
    assert inspect.signature(adapter).parameters["channel"].default is inspect.Parameter.empty
    with pytest.raises(TypeError, match="channel"):
        adapter()
    for channel in ("", "   ", None, 0):
        with pytest.raises(ValueError, match="channel must be a non-empty CAN interface name"):
            adapter(channel=channel)

@pytest.mark.parametrize("gripper", ["linear_3507", "linear_4310"])
def test_linear_gripper_requires_explicit_startup_calibration_opt_in(fake_sdk, gripper):
    from monorobot.hal.adapters.i2rt_yam_pro import YAMProFollowerAdapter

    arm = YAMProFollowerAdapter(channel="can0", gripper_type=gripper)
    assert arm.connect() is False
    assert not arm.is_connected()
    assert fake_sdk.calls == [], "Refuse before the factory can move/calibrate motors"

def test_installed_sdk_follower_starts_holding_current_pose(fake_sdk):
    from monorobot.hal.adapters.i2rt_yam_pro import YAMProFollowerAdapter

    arm = YAMProFollowerAdapter(channel="can0", allow_gripper_calibration=True)
    try:
        assert arm.connect() is True
        assert len(fake_sdk.calls) == 1
        call = fake_sdk.calls[0]
        assert call["channel"] == "can0"
        assert call["gripper_type"] is FakeGripperType.LINEAR_3507
        assert call["zero_gravity_mode"] is True
        assert len(fake_sdk.robot.commands) == 1
        np.testing.assert_array_equal(fake_sdk.robot.commands[0], fake_sdk.robot.position)
    finally:
        arm.disconnect()
    assert fake_sdk.robot.closed == 1

def test_follower_can_hold_inside_sdk_buffer_without_clamping_nominal_limits(fake_sdk):
    from monorobot.hal.adapters.i2rt_yam_pro import YAMProFollowerAdapter

    fake_sdk.robot.position[3] = 1.65  # Above nominal 1.57, below effective 1.72.
    measured = fake_sdk.robot.position.copy()
    arm = YAMProFollowerAdapter(channel="can0", allow_gripper_calibration=True)
    try:
        assert arm.connect()
        assert fake_sdk.calls[0]["zero_gravity_mode"] is True
        assert len(fake_sdk.robot.commands) == 1
        np.testing.assert_array_equal(fake_sdk.robot.commands[0], measured)
        np.testing.assert_array_equal(fake_sdk.robot.position, measured)
    finally:
        arm.disconnect()

def test_follower_refuses_observed_j4_outside_command_limits_before_any_pd(fake_sdk, monkeypatch):
    from monorobot.hal.adapters.i2rt_yam_pro import YAMProFollowerAdapter

    # 1.7596 (a real readback) is below the SDK's 1.82 fault threshold, but
    # commanding it would silently clamp to 1.72 and move an otherwise idle arm.
    fake_sdk.robot.position[3] = 1.7596
    measured = fake_sdk.robot.position.copy()
    monkeypatch.setattr(fake_sdk.robot, "get_joint_pos", lambda: fake_sdk.robot.position)
    arm = YAMProFollowerAdapter(channel="can0", allow_gripper_calibration=True)
    assert arm.connect() is False
    assert fake_sdk.calls[0]["zero_gravity_mode"] is True
    assert fake_sdk.robot.position_command_attempts == []
    np.testing.assert_array_equal(fake_sdk.robot.position, measured)
    assert fake_sdk.robot.closed == 1

@pytest.mark.parametrize("invalid_limits", ["missing", "none", "shape", "nonfinite", "reversed"])
def test_follower_never_guesses_missing_or_invalid_sdk_hold_limits(fake_sdk, invalid_limits):
    from monorobot.hal.adapters.i2rt_yam_pro import YAMProFollowerAdapter

    if invalid_limits == "missing":
        del fake_sdk.robot._joint_limits
    elif invalid_limits == "none":
        fake_sdk.robot._joint_limits = None
    elif invalid_limits == "shape":
        fake_sdk.robot._joint_limits = SDK_JOINT_LIMITS[:5].copy()
    elif invalid_limits == "nonfinite":
        fake_sdk.robot._joint_limits[0, 1] = np.inf
    else:
        fake_sdk.robot._joint_limits[0] = [1.0, -1.0]
    arm = YAMProFollowerAdapter(channel="can0", allow_gripper_calibration=True)
    assert arm.connect() is False
    assert fake_sdk.robot.position_command_attempts == []
    assert fake_sdk.robot.closed == 1

@pytest.mark.parametrize("opening", [-0.01, 1.01])
def test_startup_hold_refuses_out_of_range_measured_gripper(fake_sdk, opening):
    from monorobot.hal.adapters.i2rt_yam_pro import YAMProFollowerAdapter

    fake_sdk.robot.position[6] = opening
    arm = YAMProFollowerAdapter(channel="can0", allow_gripper_calibration=True)
    assert arm.connect() is False
    assert fake_sdk.robot.position_command_attempts == []
    assert fake_sdk.robot.closed == 1

@pytest.mark.parametrize("arm_type", [None, "yam_pro"])
def test_unverified_modern_sdk_never_opens_the_arm(fake_sdk, arm_type):
    from monorobot.hal.adapters.i2rt_yam_pro import YAMProFollowerAdapter

    fake_sdk.use_new_factory()
    arm = YAMProFollowerAdapter(
        channel="can0", allow_gripper_calibration=True, arm_type=arm_type
    )
    assert arm.connect() is False
    assert fake_sdk.calls == []
    assert not arm.is_connected()

def test_legacy_sim_request_cannot_fall_back_to_opening_real_hardware(fake_sdk):
    from monorobot.hal.adapters.i2rt_yam_pro import YAMProFollowerAdapter

    arm = YAMProFollowerAdapter(channel="can0", sim=True)
    assert arm.connect() is False
    assert fake_sdk.calls == []
    assert not arm.is_connected()

def test_package_exposes_only_explicit_leader_and_follower_roles():
    from monorobot.hal.adapters import i2rt_yam_pro

    assert set(i2rt_yam_pro.__all__) == {"YAMProFollowerAdapter", "YAMProLeaderAdapter"}
    assert not hasattr(i2rt_yam_pro, "YAMYAdapter")

@pytest.mark.parametrize("role", ["leader", "follower"])
def test_hardware_role_selection_alone_cannot_authorize_powered_startup(role):
    from tests.hardware.test_yam_pro import _hardware_config

    with pytest.raises(pytest.skip.Exception, match="YAM_PRO_HARDWARE=1"):
        _hardware_config(f"i2rt_yam_pro_{role}", {})

def test_follower_hardware_startup_requires_separate_calibration_opt_in():
    from tests.hardware.test_yam_pro import _hardware_config

    with pytest.raises(pytest.skip.Exception, match="YAM_PRO_ALLOW_GRIPPER_CALIBRATION=1"):
        _hardware_config("i2rt_yam_pro_follower", {"YAM_PRO_HARDWARE": "1"})

def test_hardware_diagnostics_reject_the_unqualified_role_even_with_opt_in():
    from tests.hardware.test_yam_pro import _hardware_config

    with pytest.raises(pytest.skip.Exception, match="Select --robot"):
        _hardware_config("i2rt_yam_pro", {
            "YAM_PRO_HARDWARE": "1", "YAM_PRO_ALLOW_GRIPPER_CALIBRATION": "1",
        })

@pytest.mark.parametrize("role,channel,gripper", [
    ("leader", "can_leader", "yam_teaching_handle"),
    ("follower", "can_follower", "linear_3507"),
])
def test_hardware_diagnostics_configure_only_the_selected_role(role, channel, gripper):
    from tests.hardware.test_yam_pro import _hardware_config

    config = _hardware_config(f"i2rt_yam_pro_{role}", {
        "YAM_PRO_HARDWARE": "1", "YAM_PRO_ALLOW_GRIPPER_CALIBRATION": "1",
        "YAM_PRO_LEADER_CHANNEL": "can_leader", "YAM_PRO_FOLLOWER_CHANNEL": "can_follower",
    })
    assert config["channel"] == channel
    assert config["gripper_type"] == gripper
    if role == "follower":
        assert config["allow_gripper_calibration"] is True

@pytest.mark.parametrize("role,variable", [
    ("leader", "YAM_PRO_LEADER_CHANNEL"), ("follower", "YAM_PRO_FOLLOWER_CHANNEL"),
])
@pytest.mark.parametrize("given", [None, "", "  "])
def test_hardware_diagnostics_skip_without_the_arms_channel(role, variable, given):
    """No can0 / can1 default: swapped interfaces would send one arm's commands to the other."""
    from tests.hardware.test_yam_pro import _hardware_config

    environ = {"YAM_PRO_HARDWARE": "1", "YAM_PRO_ALLOW_GRIPPER_CALIBRATION": "1"}
    if given is not None:
        environ[variable] = given
    with pytest.raises(pytest.skip.Exception, match=f"Set {variable} to this arm's CAN interface"):
        _hardware_config(f"i2rt_yam_pro_{role}", environ)

def test_factory_failure_leaves_adapter_disconnected(fake_sdk):
    from monorobot.hal.adapters.i2rt_yam_pro import YAMProFollowerAdapter

    fake_sdk.factory_error = RuntimeError("CAN interface unavailable")
    arm = YAMProFollowerAdapter(channel="can0", allow_gripper_calibration=True)
    assert arm.connect() is False
    assert not arm.is_connected()
    arm.disconnect()

@pytest.mark.parametrize("bad_state", ["read-error", "short-vector", "nonfinite"])
def test_failed_initial_state_read_closes_created_backend(fake_sdk, bad_state):
    from monorobot.hal.adapters.i2rt_yam_pro import YAMProFollowerAdapter

    if bad_state == "read-error":
        fake_sdk.robot.read_error = RuntimeError("feedback unavailable")
    elif bad_state == "short-vector":
        fake_sdk.robot.position = ARM_POSITION.copy()
    else:
        fake_sdk.robot.position[1] = np.nan
    arm = YAMProFollowerAdapter(channel="can0", allow_gripper_calibration=True)
    assert arm.connect() is False
    assert not arm.is_connected()
    assert fake_sdk.robot.closed == 1
    assert fake_sdk.robot.commands == []
    arm.disconnect()
    assert fake_sdk.robot.closed == 1

def test_follower_state_separates_arm_and_normalized_gripper(fake_sdk, follower):
    np.testing.assert_allclose(follower.get_joint_positions(), ARM_POSITION)
    assert follower.gripper_get_width() == pytest.approx(0.6)
    telemetry = follower.get_telemetry()
    np.testing.assert_allclose(telemetry.joints, ARM_POSITION)
    assert telemetry.gripper == pytest.approx(0.4)

def test_follower_teleop_sends_one_combined_command_in_radians(fake_sdk, follower):
    target = ARM_POSITION + 0.03
    assert follower.send_teleop_action(target.tolist(), 0.35) is True
    assert len(fake_sdk.robot.commands) == 1
    np.testing.assert_allclose(fake_sdk.robot.commands[0], np.r_[target, 0.35])
    np.testing.assert_allclose(fake_sdk.robot.position, np.r_[ARM_POSITION, 0.6])

@pytest.mark.parametrize("joints,width", [
    (ARM_POSITION[:5].tolist(), 0.5),
    (np.r_[ARM_POSITION, 0.5].tolist(), 0.5),
    ([np.nan, 1.0, 1.0, 0.2, 0.0, 0.0], 0.5),
    ([np.inf, 1.0, 1.0, 0.2, 0.0, 0.0], 0.5),
    ([4.0, 1.0, 1.0, 0.2, 0.0, 0.0], 0.5),
    (ARM_POSITION.tolist(), -0.01),
    (ARM_POSITION.tolist(), 1.01),
    (ARM_POSITION.tolist(), np.nan),
    (ARM_POSITION.tolist(), np.inf),
])
def test_invalid_teleop_targets_never_reach_motors(fake_sdk, follower, joints, width):
    with pytest.raises(ValueError):
        follower.send_teleop_action(joints, width)
    assert fake_sdk.robot.commands == []

def test_relative_target_guard_uses_measured_state_each_time(fake_sdk, follower):
    first = ARM_POSITION.copy()
    first[0] += 0.08
    assert follower.send_teleop_action(first.tolist(), 0.6) is True
    second = first.copy()
    second[0] += 0.08
    with pytest.raises(ValueError):
        follower.send_teleop_action(second.tolist(), 0.6)
    assert len(fake_sdk.robot.commands) == 1

def test_relative_target_guard_is_configurable(fake_sdk):
    from monorobot.hal.adapters.i2rt_yam_pro import YAMProFollowerAdapter

    arm = YAMProFollowerAdapter(
        channel="can0", allow_gripper_calibration=True, max_relative_target=0.2
    )
    try:
        assert arm.connect()
        fake_sdk.robot.commands.clear()
        target = ARM_POSITION.copy()
        target[0] += 0.15
        assert arm.send_teleop_action(target.tolist(), 0.6) is True
        np.testing.assert_allclose(fake_sdk.robot.commands[-1][:6], target)
    finally:
        arm.disconnect()

@pytest.mark.parametrize("limit", [0.0, -0.1, np.nan, np.inf])
def test_relative_target_limit_must_be_positive_and_finite(limit):
    from monorobot.hal.adapters.i2rt_yam_pro import YAMProFollowerAdapter

    with pytest.raises(ValueError):
        YAMProFollowerAdapter(channel="can0", max_relative_target=limit)

def test_leader_defaults_to_gravity_compensation_and_six_motor_coordinates(fake_sdk, leader):
    assert fake_sdk.calls[0]["channel"] == "can1"
    assert fake_sdk.calls[0]["gripper_type"] is FakeGripperType.YAM_TEACHING_HANDLE
    assert fake_sdk.calls[0]["zero_gravity_mode"] is True
    assert leader.torque_mode is TorqueMode.GRAVITY_COMP
    np.testing.assert_allclose(leader.get_joint_positions(), ARM_POSITION)
    assert leader.gripper_get_width() == pytest.approx(0.75)
    assert fake_sdk.robot.commands == []

@pytest.mark.parametrize("modern_handle", [False, True], ids=["old-property", "new-method"])
@pytest.mark.parametrize("encoder,opening", [(0.0, 1.0), (0.25, 0.75), (1.0, 0.0)])
def test_leader_trigger_supports_both_sdk_state_interfaces(
    fake_sdk, modern_handle, encoder, opening
):
    from monorobot.hal.adapters.i2rt_yam_pro import YAMProLeaderAdapter

    fake_sdk.robot = FakeRobot(leader=True, modern_handle=modern_handle)
    fake_sdk.robot.handle.position = encoder
    arm = YAMProLeaderAdapter(channel="can1")
    try:
        assert arm.connect()
        assert arm.gripper_get_width() == pytest.approx(opening)
        assert arm.get_telemetry().gripper == pytest.approx(1.0 - opening)
    finally:
        arm.disconnect()

def test_leader_rejects_position_commands_in_gravity_compensation(fake_sdk, leader):
    with pytest.raises(UnsupportedTorqueModeError):
        leader.move_joints(ARM_POSITION.tolist())
    assert fake_sdk.robot.commands == []

@pytest.mark.parametrize("mode", [TorqueMode.HOLD, "hold", TorqueMode.TRACK, "track"])
def test_leader_accepts_enum_or_string_position_modes_and_never_appends_trigger(
    fake_sdk, leader, mode
):
    assert leader.set_torque_mode(mode) is True
    assert leader.torque_mode is TorqueMode(mode)
    assert fake_sdk.robot.commands
    for command in fake_sdk.robot.commands:
        assert command.shape == (6,), "The teaching handle is not a seventh motor"
        np.testing.assert_allclose(command, ARM_POSITION)
    assert leader.set_torque_mode("gravity_comp") is True
    assert leader.torque_mode is TorqueMode.GRAVITY_COMP

@pytest.mark.parametrize("mode", [TorqueMode.OFF, "off", TorqueMode.FORCE_FEEDBACK])
def test_leader_does_not_claim_unsupported_torque_modes(fake_sdk, leader, mode):
    with pytest.raises(UnsupportedTorqueModeError):
        leader.set_torque_mode(mode)
    assert leader.torque_mode is TorqueMode.GRAVITY_COMP
    assert fake_sdk.robot.commands == []

@pytest.mark.parametrize("mode", [TorqueMode.HOLD, TorqueMode.TRACK])
@pytest.mark.parametrize("j4", [1.65, 1.7596])
def test_leader_position_modes_use_actual_sdk_command_limits(fake_sdk, leader, mode, j4):
    fake_sdk.robot.position[3] = j4
    measured = fake_sdk.robot.position.copy()
    if j4 == 1.65:
        assert leader.set_torque_mode(mode)
        assert leader.torque_mode is mode
        np.testing.assert_array_equal(fake_sdk.robot.commands[-1], measured)
    else:
        with pytest.raises(RuntimeError, match="HOLD unavailable"):
            leader.set_torque_mode(mode)
        assert fake_sdk.robot.position_command_attempts == []
        assert leader.torque_mode is TorqueMode.GRAVITY_COMP
    np.testing.assert_array_equal(fake_sdk.robot.position, measured)

@pytest.mark.parametrize("role", ["follower", "leader"])
def test_stop_and_reset_allow_unchanged_hold_inside_real_sdk_buffer(fake_sdk, request, role):
    arm = request.getfixturevalue(role)
    fake_sdk.robot.position[3] = 1.65
    measured = fake_sdk.robot.position.copy()
    arm.emergency_stop()
    assert arm.is_stopped()
    np.testing.assert_array_equal(fake_sdk.robot.commands[-1], measured)
    assert arm.reset_emergency_stop()
    assert not arm.is_stopped()
    np.testing.assert_array_equal(fake_sdk.robot.commands[-1], measured)

@pytest.mark.parametrize("role", ["follower", "leader"])
@pytest.mark.parametrize("unsafe_hold", ["outside-command-bounds", "missing-sdk-limits"])
def test_unsafe_stop_cancels_pd_into_gravity_idle_and_cannot_be_reset(
    fake_sdk, request, role, unsafe_hold, monkeypatch
):
    arm = request.getfixturevalue(role)
    if role == "leader":
        assert arm.set_torque_mode(TorqueMode.TRACK)
    fake_sdk.robot.commands.clear()
    fake_sdk.robot.position_command_attempts.clear()
    fake_sdk.robot.state_commands.clear()
    if unsafe_hold == "outside-command-bounds":
        fake_sdk.robot.position[3] = 1.7596
    else:
        del fake_sdk.robot._joint_limits
    measured = fake_sdk.robot.position.copy()
    kp, kd = fake_sdk.robot._kp.copy(), fake_sdk.robot._kd.copy()
    monkeypatch.setattr(fake_sdk.robot, "get_joint_pos", lambda: fake_sdk.robot.position)

    with pytest.raises(RuntimeError, match="HOLD unavailable"):
        arm.emergency_stop()
    assert arm.is_stopped()
    assert fake_sdk.robot.position_command_attempts == []
    assert len(fake_sdk.robot.state_commands) == 1
    fallback = fake_sdk.robot.state_commands[0]
    for key in ("kp", "kd", "pos", "vel"):
        np.testing.assert_array_equal(fallback[key], np.zeros(len(measured)))
    np.testing.assert_array_equal(fake_sdk.robot._kp, kp)
    np.testing.assert_array_equal(fake_sdk.robot._kd, kd)
    np.testing.assert_array_equal(fake_sdk.robot.position, measured)
    if role == "leader":
        assert arm.torque_mode is TorqueMode.GRAVITY_COMP

    with pytest.raises(RuntimeError, match="HOLD unavailable"):
        arm.reset_emergency_stop()
    assert arm.is_stopped()
    assert fake_sdk.robot.position_command_attempts == []
    if role == "leader":
        assert arm.torque_mode is TorqueMode.GRAVITY_COMP

def test_stop_refuses_invalid_gripper_hold_and_remains_latched(fake_sdk, follower):
    fake_sdk.robot.position[6] = 1.01
    fake_sdk.robot.position_command_attempts.clear()
    with pytest.raises(RuntimeError, match="HOLD unavailable"):
        follower.emergency_stop()
    assert follower.is_stopped()
    assert fake_sdk.robot.position_command_attempts == []
    np.testing.assert_array_equal(fake_sdk.robot.state_commands[-1]["kp"], np.zeros(7))
    with pytest.raises(RuntimeError, match="HOLD unavailable"):
        follower.reset_emergency_stop()
    assert follower.is_stopped()

@pytest.mark.parametrize("role", ["follower", "leader"])
def test_emergency_stop_holds_measured_pose_and_latches_until_explicit_reset(fake_sdk, role):
    from monorobot.hal.adapters.i2rt_yam_pro import YAMProFollowerAdapter, YAMProLeaderAdapter

    if role == "leader":
        fake_sdk.robot = FakeRobot(leader=True)
        arm = YAMProLeaderAdapter(channel="can1", initial_torque_mode="track")
    else:
        arm = YAMProFollowerAdapter(channel="can0", allow_gripper_calibration=True)
    try:
        assert arm.connect()
        fake_sdk.robot.commands.clear()
        arm.emergency_stop()
        assert len(fake_sdk.robot.commands) == 1
        np.testing.assert_allclose(fake_sdk.robot.commands[0], fake_sdk.robot.position)
        if role == "leader":
            assert arm.torque_mode is TorqueMode.HOLD
        with pytest.raises(RuntimeError):
            arm.move_joints(ARM_POSITION.tolist())
        if role == "follower":
            with pytest.raises(RuntimeError):
                arm.send_teleop_action(ARM_POSITION.tolist(), 0.5)
            with pytest.raises(RuntimeError):
                arm.gripper_close()
        assert len(fake_sdk.robot.commands) == 1
        arm.reset_emergency_stop()
        np.testing.assert_allclose(fake_sdk.robot.commands[-1], fake_sdk.robot.position)
        if role == "follower":
            assert arm.send_teleop_action(ARM_POSITION.tolist(), 0.5) is True
    finally:
        arm.disconnect()

def test_failed_stop_feedback_still_blocks_future_commands(fake_sdk, follower):
    fake_sdk.robot.read_error = RuntimeError("feedback interrupted")
    with pytest.raises(RuntimeError, match="feedback interrupted"):
        follower.emergency_stop()
    fake_sdk.robot.read_error = None
    with pytest.raises(RuntimeError):
        follower.send_teleop_action(ARM_POSITION.tolist(), 0.5)
    assert fake_sdk.robot.commands == []

def test_stop_during_joint_motion_prevents_later_waypoints(fake_sdk, follower, monkeypatch):
    original_command = fake_sdk.robot.command_joint_pos
    interrupted = False

    def stop_after_first_waypoint(position):
        nonlocal interrupted
        original_command(position)
        if not interrupted:
            interrupted = True
            follower.emergency_stop()

    monkeypatch.setattr(fake_sdk.robot, "command_joint_pos", stop_after_first_waypoint)
    target = ARM_POSITION.copy()
    target[0] += 0.03
    assert follower.move_joints(target.tolist()) is False
    assert len(fake_sdk.robot.commands) == 2  # First waypoint, then measured-pose hold.
    np.testing.assert_allclose(fake_sdk.robot.commands[-1], fake_sdk.robot.position)

def test_stop_begun_while_a_waypoint_waits_for_the_lock_returns_false(
    fake_sdk, follower, monkeypatch,
):
    """emergency_stop() latches before it waits for the lock: a waypoint that gets it first ends quietly."""
    original_command = fake_sdk.robot.command_joint_pos
    first_sent = threading.Event()

    def command(position):
        original_command(position)
        first_sent.set()

    monkeypatch.setattr(fake_sdk.robot, "command_joint_pos", command)
    target = ARM_POSITION.copy()
    target[0] += 0.03
    outcome = {}

    def move():
        try:
            outcome["result"] = follower.move_joints(target.tolist(), duration_s=2.0)
        except Exception as exc:  # noqa: BLE001
            outcome["error"] = exc

    mover = threading.Thread(target=move)
    mover.start()
    assert first_sent.wait(1)
    with follower._lock:  # held as get_telemetry() holds it, so the next waypoint waits
        time.sleep(0.1)
        follower._stopped.set()  # emergency_stop()'s first step, before it waits for the lock
    mover.join(2)
    assert not mover.is_alive()
    assert outcome == {"result": False}

def test_stop_then_rearm_does_not_resume_the_previous_trajectory(fake_sdk, follower, monkeypatch):
    original_wait = follower._stopped.wait
    interrupted = False

    def stop_and_rearm_between_waypoints(timeout):
        nonlocal interrupted
        if not interrupted:
            interrupted = True
            follower.emergency_stop()
            follower.reset_emergency_stop()
            return False  # The stop event has already been cleared by rearm.
        return original_wait(timeout)

    monkeypatch.setattr(follower._stopped, "wait", stop_and_rearm_between_waypoints)
    target = ARM_POSITION.copy()
    target[0] += 0.03
    assert follower.move_joints(target.tolist()) is False
    assert len(fake_sdk.robot.commands) == 3  # Waypoint, stop hold, rearm hold.
    np.testing.assert_allclose(fake_sdk.robot.commands[-1], fake_sdk.robot.position)
    assert not follower.is_stopped()
    assert follower.send_teleop_action(ARM_POSITION.tolist(), 0.5) is True

def test_disconnect_closes_once_and_rejects_later_commands(fake_sdk, follower):
    follower.disconnect()
    follower.disconnect()
    assert fake_sdk.robot.closed == 1
    assert not follower.is_connected()
    with pytest.raises(RuntimeError):
        follower.send_teleop_action(ARM_POSITION.tolist(), 0.5)

def test_stopped_vendor_bus_is_not_reported_as_a_live_connection(fake_sdk, follower):
    fake_sdk.robot.motor_chain.running = False
    assert not follower.is_connected()
    with pytest.raises(RuntimeError):
        follower.send_teleop_action(ARM_POSITION.tolist(), 0.5)
    assert fake_sdk.robot.commands == []

def test_dead_sdk_control_thread_rejects_cached_state_and_motion(fake_sdk, follower):
    # In the pinned SDK, exceptions can kill this thread without clearing the
    # separate CAN driver's running flag or its last cached joint sample.
    fake_sdk.robot._server_thread = SimpleNamespace(is_alive=lambda: False)
    assert fake_sdk.robot.motor_chain.running is True
    assert not follower.is_connected()
    with pytest.raises(RuntimeError):
        follower.get_joint_positions()
    with pytest.raises(RuntimeError):
        follower.send_teleop_action(ARM_POSITION.tolist(), 0.5)
    assert fake_sdk.robot.commands == []

@pytest.fixture
def fake_kinematics(monkeypatch, follower):
    solver = SimpleNamespace(success=False, solution=ARM_POSITION.copy(), requests=[])

    def ik(target, *, site_name, init_q):
        solver.requests.append((target.copy(), site_name, init_q.copy()))
        return solver.success, solver.solution.copy()

    solver.fk = lambda q: np.eye(4)
    solver.ik = ik
    monkeypatch.setattr(follower, "_get_kinematics", lambda: solver)
    follower._site_name = "grasp_site"
    return solver

def test_unreachable_cartesian_target_never_sends_partial_joint_motion(
    fake_sdk, follower, fake_kinematics
):
    assert follower.move_to_pose((0.3, 0.1, 0.2)) is False
    assert len(fake_kinematics.requests) == 1
    target, site, initial = fake_kinematics.requests[0]
    direction = np.array([0.3, 0.1, 0.2])
    np.testing.assert_allclose(
        target[:3, 3] / np.linalg.norm(target[:3, 3]), direction / np.linalg.norm(direction),
    )
    assert 0 < np.linalg.norm(target[:3, 3]) <= 0.005
    np.testing.assert_allclose(initial, ARM_POSITION)
    assert site == "grasp_site"
    assert fake_sdk.robot.commands == []

@pytest.mark.parametrize("orientation", [
    [0.0, 0.0, 1.0],
    [0.0, 0.0, 0.0, 0.0],
    [np.nan, 0.0, 0.0, 1.0],
    [0.0, 0.0, 0.0, np.inf],
])
def test_invalid_orientation_never_reaches_solver_or_motors(
    fake_sdk, follower, fake_kinematics, orientation
):
    with pytest.raises(ValueError):
        follower.move_to_pose((0.3, 0.1, 0.2), orientation=orientation)
    assert fake_kinematics.requests == []
    assert fake_sdk.robot.commands == []

@pytest.mark.parametrize("solution", [
    ARM_POSITION[:5],
    np.array([np.nan, 1.0, 1.0, 0.2, 0.0, 0.0]),
    np.array([4.0, 1.0, 1.0, 0.2, 0.0, 0.0]),
])
def test_solver_success_cannot_bypass_joint_validation(
    fake_sdk, follower, fake_kinematics, solution
):
    fake_kinematics.success = True
    fake_kinematics.solution = solution
    with pytest.raises(ValueError):
        follower.move_to_pose((0.3, 0.1, 0.2))
    assert fake_sdk.robot.commands == []

def test_later_cartesian_ik_failure_sends_no_partial_trajectory(
    fake_sdk, follower, fake_kinematics
):
    def solve(target, *, site_name, init_q):
        fake_kinematics.requests.append(target.copy())
        return len(fake_kinematics.requests) < 3, init_q.copy()

    fake_kinematics.ik = solve
    assert follower.move_to_pose((0.014, 0.0, 0.0)) is False
    assert len(fake_kinematics.requests) == 3
    assert fake_sdk.robot.commands == []

def test_cartesian_ik_branch_jump_is_rejected_before_any_command(
    fake_sdk, follower, fake_kinematics
):
    fake_kinematics.success = True
    fake_kinematics.solution[0] += 0.101
    with pytest.raises(ValueError, match="waypoint exceeds max_relative_target"):
        follower.move_to_pose((0.003, 0.0, 0.0))
    assert fake_sdk.robot.commands == []

@pytest.mark.parametrize("speed", [0.0, -0.01, np.nan, np.inf])
def test_invalid_cartesian_speed_is_rejected_before_planning(
    fake_sdk, follower, fake_kinematics, speed
):
    with pytest.raises(ValueError, match="Cartesian speed"):
        follower.move_to_pose((0.003, 0.0, 0.0), speed=speed)
    assert fake_kinematics.requests == []
    assert fake_sdk.robot.commands == []

@pytest.mark.parametrize("rotate", [False, True])
def test_cartesian_plan_precomputes_smooth_waypoints_and_bounds_joint_stream(
    fake_sdk, follower, fake_kinematics, monkeypatch, rotate
):
    from scipy.spatial.transform import Rotation

    def solve(target, *, site_name, init_q):
        assert fake_sdk.robot.commands == [], "all IK must finish before the first command"
        fake_kinematics.requests.append((target.copy(), init_q.copy()))
        solution = ARM_POSITION.copy()
        solution[0] += target[0, 3] * 10
        return True, solution

    fake_kinematics.ik = solve
    waits = []
    monkeypatch.setattr(follower._stopped, "wait", lambda timeout: waits.append(timeout) or False)
    orientation = Rotation.from_rotvec([0, 0, 0.12]).as_quat() if rotate else None
    assert follower.move_to_pose((0.011, 0, 0), orientation, speed=0.2)
    positions = [np.zeros(3)] + [request[0][:3, 3] for request in fake_kinematics.requests]
    assert len(positions) >= 4
    assert np.all(np.linalg.norm(np.diff(positions, axis=0), axis=1) <= 0.005)
    previous_q = ARM_POSITION.copy()
    for target, seed in fake_kinematics.requests:
        np.testing.assert_allclose(seed, previous_q)
        expected_angle = 0.12 * target[0, 3] / 0.011 if rotate else 0
        actual_angle = Rotation.from_matrix(target[:3, :3]).magnitude()
        assert actual_angle == pytest.approx(expected_angle)
        previous_q = ARM_POSITION.copy()
        previous_q[0] += target[0, 3] * 10
    commands = np.asarray(fake_sdk.robot.commands)
    assert len(commands) > len(fake_kinematics.requests), "joint speed must slow the path"
    increments = np.diff(np.vstack([ARM_POSITION, commands[:, :6]]), axis=0)
    assert np.max(np.abs(increments)) <= 0.5 / 50 + 1e-12
    np.testing.assert_allclose(commands[:, 6], 0.6)
    assert len(waits) == len(commands)
    assert all(0 < timeout <= 0.02 + 1e-9 for timeout in waits)

@pytest.mark.parametrize("role", ["follower", "leader"])
def test_interrupting_blocked_cartesian_planning_cancels_captured_trajectory(
    fake_sdk, request, monkeypatch, role
):
    arm = request.getfixturevalue(role)
    if role == "leader":
        arm.set_torque_mode("track")
        fake_sdk.robot.commands.clear()
    entered, release = threading.Event(), threading.Event()
    outcome, errors = [], []

    def solve(target, *, site_name, init_q):
        entered.set()
        assert release.wait(2), "test must release the offline solver"
        return True, init_q.copy()

    solver = SimpleNamespace(fk=lambda q: np.eye(4), ik=solve)
    monkeypatch.setattr(arm, "_get_kinematics", lambda: solver)
    arm._site_name = "tcp_site" if role == "leader" else "grasp_site"

    def plan():
        try:
            outcome.append(arm.move_to_pose((0.003, 0, 0)))
        except BaseException as exc:
            errors.append(exc)

    worker = threading.Thread(target=plan)
    worker.start()
    try:
        assert entered.wait(1)
        with pytest.raises(RuntimeError, match="trajectory is already in progress"):
            arm.move_joints(ARM_POSITION.tolist())
        if role == "follower":
            with pytest.raises(RuntimeError, match="trajectory is already in progress"):
                arm.gripper_close()
            with pytest.raises(RuntimeError, match="trajectory is already in progress"):
                arm.send_teleop_action(ARM_POSITION.tolist(), 0.6)
            assert fake_sdk.robot.commands == []
        if role == "leader":
            arm.set_torque_mode("gravity_comp")
            arm.set_torque_mode("hold")
        else:
            arm.emergency_stop()
            arm.reset_emergency_stop()
        interrupted_commands = len(fake_sdk.robot.commands)
    finally:
        release.set()
        worker.join(2)
    assert not worker.is_alive()
    assert errors == [] and outcome == [False]
    assert len(fake_sdk.robot.commands) == interrupted_commands
    assert not arm.is_stopped()

def test_leader_mode_change_and_restore_cannot_resume_joint_trajectory(
    fake_sdk, leader, monkeypatch
):
    leader.set_torque_mode("track")
    fake_sdk.robot.commands.clear()

    def change_mode(_timeout):
        leader.set_torque_mode("gravity_comp")
        leader.set_torque_mode("hold")
        return False

    monkeypatch.setattr(leader._stopped, "wait", change_mode)
    target = ARM_POSITION.copy()
    target[0] += 0.03
    assert leader.move_joints(target.tolist()) is False
    assert len(fake_sdk.robot.commands) == 2  # First waypoint, then the new HOLD.
    assert leader.torque_mode is TorqueMode.HOLD

@pytest.mark.parametrize("operation", ["gripper", "joints"])
def test_gravity_follower_cannot_command_a_start_pose_that_sdk_would_clip(fake_sdk, operation):
    from monorobot.hal.adapters.i2rt_yam_pro import YAMProFollowerAdapter

    fake_sdk.robot.position[3] = 1.7596
    arm = YAMProFollowerAdapter(channel="can0", allow_gripper_calibration=True, zero_gravity_mode=True)
    try:
        assert arm.connect()
        with pytest.raises(RuntimeError, match="outside SDK command limits"):
            if operation == "gripper":
                arm.gripper_close()
            else:
                arm.move_joints(ARM_POSITION.tolist())
        assert fake_sdk.robot.position_command_attempts == []
    finally:
        arm.disconnect()

@pytest.mark.parametrize("target", [
    np.zeros(6), np.r_[ARM_POSITION, np.nan],
    np.array([0.2, 1.0, 1.0, 1.8, 0.0, 0.0, 0.5]), np.r_[ARM_POSITION, 1.1],
])
def test_final_position_sink_rejects_targets_the_sdk_would_clip(fake_sdk, follower, target):
    fake_sdk.robot.position_command_attempts.clear()
    with pytest.raises(RuntimeError):
        follower._send_direct_target(target)
    assert fake_sdk.robot.position_command_attempts == []

def test_invalid_sdk_destination_is_rejected_before_joint_interpolation(fake_sdk, follower):
    fake_sdk.robot.position_command_attempts.clear()
    fake_sdk.robot._joint_limits[0, 1] = ARM_POSITION[0] + 0.01
    target = ARM_POSITION.copy()
    target[0] += 0.02
    with pytest.raises(RuntimeError, match="outside SDK command limits"):
        follower.move_joints(target.tolist())
    assert fake_sdk.robot.position_command_attempts == []

@pytest.mark.parametrize("phase", ["factory", "after_connect"])
def test_interrupted_startup_cleans_owned_robot_and_propagates_interrupt(
    fake_sdk, monkeypatch, phase
):
    from monorobot.hal.adapters.i2rt_yam_pro import YAMProFollowerAdapter

    arm = YAMProFollowerAdapter(channel="can0", allow_gripper_calibration=True)
    if phase == "factory":
        fake_sdk.factory_error = KeyboardInterrupt()
    else:
        def interrupted():
            raise KeyboardInterrupt

        monkeypatch.setattr(arm, "_after_connect", interrupted)
    with pytest.raises(KeyboardInterrupt):
        arm.connect()
    assert not arm.is_connected()
    assert fake_sdk.robot.closed == (1 if phase == "after_connect" else 0)
    assert fake_sdk.robot.position_command_attempts == []

@pytest.fixture
def fake_mujoco(monkeypatch):
    """Tiny MuJoCo surface for FK contract checks, without the IK/mink SDK."""
    model = SimpleNamespace(nq=6, site_id=0)
    result = SimpleNamespace(model=model, paths=[], site_names=[], forward_positions=[])
    module = types.ModuleType("mujoco")

    def load_model(path):
        result.paths.append(path)
        return model

    def find_site(model, kind, name):
        result.site_names.append(name)
        return model.site_id

    def forward(model, data):
        result.forward_positions.append(data.qpos.copy())
        data.site_xpos[0] = data.qpos[:3]
        data.site_xmat[0] = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]).reshape(9)

    module.MjModel = SimpleNamespace(from_xml_path=load_model)
    module.MjData = lambda model: SimpleNamespace(
        qpos=np.zeros(model.nq), site_xpos=np.zeros((1, 3)), site_xmat=np.zeros((1, 9))
    )
    module.mjtObj = SimpleNamespace(mjOBJ_SITE=6)
    module.mj_name2id = find_site
    module.mj_forward = forward
    monkeypatch.setitem(sys.modules, "mujoco", module)
    return result

@pytest.mark.parametrize("role", ["follower", "leader"])
def test_fk_uses_six_arm_joints_and_xyzw_without_importing_ik(
    fake_sdk, fake_mujoco, monkeypatch, role
):
    from monorobot.hal.adapters.i2rt_yam_pro import YAMProFollowerAdapter, YAMProLeaderAdapter

    fake_sdk.robot = FakeRobot(leader=role == "leader")
    fake_sdk.robot.xml_path = "yam-model.xml"
    arm = (
        YAMProLeaderAdapter(channel="can1") if role == "leader"
        else YAMProFollowerAdapter(channel="can0", allow_gripper_calibration=True)
    )
    real_import = builtins.__import__

    def reject_ik(name, *args, **kwargs):
        if name == "mink" or name == "i2rt.robots.kinematics":
            pytest.fail("FK must not import the optional IK solver")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", reject_ik)
    try:
        assert arm.connect()
        fake_sdk.robot.commands.clear()  # Ignore the explicit follower startup hold.
        position, quaternion = arm.get_end_effector_pose()
        np.testing.assert_allclose(position, ARM_POSITION[:3])
        np.testing.assert_allclose(quaternion, [0, 0, np.sqrt(0.5), np.sqrt(0.5)])
        assert fake_mujoco.paths == ["yam-model.xml"]
        assert fake_mujoco.site_names == ["tcp_site" if role == "leader" else "grasp_site"]
        np.testing.assert_allclose(fake_mujoco.forward_positions[0], ARM_POSITION)
        assert fake_sdk.robot.commands == []
    finally:
        arm.disconnect()

@pytest.mark.parametrize("failure", ["wrong-joint-count", "missing-site"])
def test_unknown_fk_geometry_has_no_plausible_telemetry_pose(
    fake_sdk, follower, fake_mujoco, failure
):
    if failure == "wrong-joint-count":
        fake_mujoco.model.nq = 7
    else:
        fake_mujoco.model.site_id = -1
    with pytest.raises(RuntimeError):
        follower.get_end_effector_pose()
    assert follower.get_telemetry().pose == []
    assert fake_mujoco.forward_positions == []
    assert fake_sdk.robot.commands == []

def test_failed_hold_command_does_not_clear_stop_latch(fake_sdk, follower):
    follower.emergency_stop()
    fake_sdk.robot.command_error = RuntimeError("motor command rejected")
    with pytest.raises(RuntimeError, match="motor command rejected"):
        follower.reset_emergency_stop()
    assert follower.is_stopped()
    fake_sdk.robot.command_error = None
    with pytest.raises(RuntimeError):
        follower.send_teleop_action(ARM_POSITION.tolist(), 0.5)

def test_stop_arriving_during_rearm_keeps_the_latch_set(fake_sdk, follower, monkeypatch):
    follower.emergency_stop()
    original_command = fake_sdk.robot.command_joint_pos
    original_set = follower._stopped.set
    reset_in_command = threading.Event()
    stop_requested = threading.Event()
    release_reset = threading.Event()
    errors = []
    block_first_command = True

    def blocking_command(position):
        nonlocal block_first_command
        if block_first_command:
            block_first_command = False
            reset_in_command.set()
            if not release_reset.wait(2):
                raise RuntimeError("test failed to release the rearm command")
        original_command(position)

    def observe_stop_request():
        original_set()
        stop_requested.set()

    def run(operation):
        try:
            operation()
        except Exception as exc:
            errors.append(exc)

    monkeypatch.setattr(fake_sdk.robot, "command_joint_pos", blocking_command)
    monkeypatch.setattr(follower._stopped, "set", observe_stop_request)
    reset = threading.Thread(target=run, args=(follower.reset_emergency_stop,))
    stop = threading.Thread(target=run, args=(follower.emergency_stop,))
    reset.start()
    try:
        assert reset_in_command.wait(1), "rearm did not reach its hold command"
        stop.start()
        assert stop_requested.wait(1), "stop did not request the latch"
    finally:
        release_reset.set()
        reset.join(2)
        if stop.ident is not None:
            stop.join(2)
    assert not reset.is_alive() and not stop.is_alive()
    assert errors == []
    assert follower.is_stopped(), "a new stop must win over an in-flight rearm"
    with pytest.raises(RuntimeError):
        follower.send_teleop_action(ARM_POSITION.tolist(), 0.5)

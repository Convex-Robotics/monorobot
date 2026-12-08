from __future__ import annotations

import math

import pytest

from monorobot.hal.safety import RobotCapabilities, SafetyMonitor, SafetyViolation


@pytest.fixture
def arm_caps() -> RobotCapabilities:
    return RobotCapabilities(
        max_reach_m=0.75,
        min_z_m=-0.05,
        joint_limits_lo=[-3.14, -1.57, -1.57, -3.14, -1.57, -3.14],
        joint_limits_hi=[3.14, 1.57, 1.57, 3.14, 1.57, 3.14],
        max_gripper_force_n=20.0,
    )

@pytest.fixture
def monitor(arm_caps) -> SafetyMonitor:
    return SafetyMonitor(arm_caps)

@pytest.mark.unit
def test_move_to_pose_within_reach(monitor):
    monitor.validate("move_to_pose", {"position": [0.3, 0.0, 0.2]})

@pytest.mark.unit
def test_move_to_pose_exceeds_reach(monitor):
    with pytest.raises(SafetyViolation, match="exceeds max reach"):
        monitor.validate("move_to_pose", {"position": [1.0, 1.0, 1.0]})

@pytest.mark.unit
def test_move_to_pose_below_floor(monitor):
    with pytest.raises(SafetyViolation, match="below floor"):
        monitor.validate("move_to_pose", {"position": [0.3, 0.0, -0.1]})

@pytest.mark.unit
def test_move_joints_within_limits(monitor):
    monitor.validate("move_joints", {"joints": [0.0, 0.5, -0.5, 0.0, 0.0, 0.0]})

@pytest.mark.unit
def test_move_joints_exceeds_upper(monitor):
    with pytest.raises(SafetyViolation, match="above upper limit"):
        monitor.validate("move_joints", {"joints": [0.0, 2.0, 0.0, 0.0, 0.0, 0.0]})

@pytest.mark.unit
def test_move_joints_exceeds_lower(monitor):
    with pytest.raises(SafetyViolation, match="below lower limit"):
        monitor.validate("move_joints", {"joints": [0.0, -2.0, 0.0, 0.0, 0.0, 0.0]})

@pytest.mark.unit
def test_gripper_force_ok(monitor):
    monitor.validate("gripper_close", {"force": 10.0})

@pytest.mark.unit
def test_gripper_force_exceeds(monitor):
    with pytest.raises(SafetyViolation, match="Gripper force"):
        monitor.validate("gripper_close", {"force": 50.0})

@pytest.mark.unit
def test_gripper_omitted_force_preserves_legacy_default(monitor):
    monitor.validate("gripper_close", {})
    monitor.caps.max_gripper_force_n = 5.0
    with pytest.raises(SafetyViolation, match="10.0N exceeds limit 5.0N"):
        monitor.validate("gripper_close", {})

@pytest.mark.unit
def test_gripper_omitted_force_checks_declared_adapter_default(monitor):
    monitor.caps.extras["default_gripper_force_n"] = 50.0
    with pytest.raises(SafetyViolation, match="50.0N exceeds limit 20.0N"):
        monitor.validate("gripper_close", {})
    monitor.caps.max_gripper_force_n = 50.0
    monitor.validate("gripper_close", {})

@pytest.mark.unit
def test_gripper_explicit_force_is_checked_independently_of_default(monitor):
    monitor.caps.extras["default_gripper_force_n"] = 50.0
    monitor.validate("gripper_close", {"force": 15.0})
    with pytest.raises(SafetyViolation, match="25.0N exceeds limit 20.0N"):
        monitor.validate("gripper_close", {"force": 25.0})

@pytest.mark.unit
def test_move_base_on_mobile_robot():
    caps = RobotCapabilities(max_base_speed_m_s=1.5, max_vyaw_rad_s=2.0)
    mon = SafetyMonitor(caps)
    mon.validate("move_base", {"vx": 1.0, "vy": 0.0, "vyaw": 1.0})

@pytest.mark.unit
def test_move_base_exceeds_speed():
    caps = RobotCapabilities(max_base_speed_m_s=1.5, max_vyaw_rad_s=2.0)
    mon = SafetyMonitor(caps)
    with pytest.raises(SafetyViolation, match="Base speed"):
        mon.validate("move_base", {"vx": 1.5, "vy": 1.5, "vyaw": 0.0})

@pytest.mark.unit
def test_unknown_method_passes(monitor):
    monitor.validate("some_future_method", {"foo": "bar"})

@pytest.mark.unit
def test_from_dict():
    caps = RobotCapabilities.from_dict({"max_reach_m": 0.5, "min_z_m": 0.0})
    assert caps.max_reach_m == 0.5
    assert caps.min_z_m == 0.0
    assert caps.joint_limits_lo == []

@pytest.mark.unit
def test_from_dict_defaults():
    caps = RobotCapabilities.from_dict({})
    assert caps.max_reach_m == 1.0


@pytest.mark.unit
def test_limits_come_from_a_capabilities_dataclass_too():
    from examples.custom_robot.fake_arm import FakeArm

    caps = RobotCapabilities.of(FakeArm)
    assert caps.max_reach_m == 0.45
    assert len(caps.joint_limits_lo) == 5
    # Fields the spec sheet leaves as None keep the defaults.
    assert caps.max_base_speed_m_s == 0.0
    assert caps.max_gripper_force_n == 50.0

@pytest.mark.unit
def test_yaw_limit_is_read_under_its_spec_sheet_name():
    from monorobot.hal.capabilities import RobotCapabilities as SpecSheet

    class Base:
        CAPABILITIES = SpecSheet(max_base_speed_m_s=1.0, max_yaw_rate_rad_s=2.0)

    mon = SafetyMonitor.for_adapter(Base)
    with pytest.raises(SafetyViolation, match="Yaw rate 3.00 rad/s exceeds limit 2.0"):
        mon.validate("move_base", {"vx": 0.0, "vy": 0.0, "vyaw": 3.0})

@pytest.mark.unit
def test_unreadable_capabilities_fall_back_to_the_defaults():
    class Odd:
        CAPABILITIES = "fast"

    assert RobotCapabilities.of(Odd) == RobotCapabilities()

@pytest.mark.unit
def test_gripper_force_none_means_the_default(monitor):
    monitor.validate("gripper_close", {"force": None})

@pytest.mark.unit
def test_validate_call_checks_positional_and_keyword_arguments_alike(monitor):
    too_far = [0.0, 2.0, 0.0, 0.0, 0.0, 0.0]
    for args, kwargs in (((too_far,), {}), ((), {"joints": too_far}), ((too_far, 0.2), {})):
        with pytest.raises(SafetyViolation, match="Joint 1 angle 2.000 rad above upper limit"):
            monitor.validate_call("move_joints", args, kwargs)
    monitor.validate_call("move_joints", ([0.0] * 6,), {})

@pytest.mark.unit
def test_validate_call_reads_positional_arguments_as_the_mixins_name_them():
    """An adapter's own parameter names (``q`` for ``joints``) don't let a positional call through."""
    from monorobot.hal.safety import check_calls

    class _Arm:
        CAPABILITIES = {
            "joint_limits_lo": [-1.0], "joint_limits_hi": [1.0], "max_reach_m": 0.5,
            "max_gripper_force_n": 20.0, "max_base_speed_m_s": 1.0,
        }
        sent: list = []

        def move_joints(self, q, speed=0.5):
            self.sent.append(q)
            return True

        def move_to_pose(self, target, quat=None, speed=0.1):
            self.sent.append(target)
            return True

        def gripper_close(self, newtons=10.0):
            self.sent.append(newtons)
            return True

        def move_base(self, forward, sideways, turn):
            self.sent.append(forward)

    arm = check_calls(_Arm())
    for call, limit in (
        (lambda: arm.move_joints([4.0]), "above upper limit"),
        (lambda: arm.move_to_pose([2.0, 0.0, 0.1]), "exceeds max reach"),
        (lambda: arm.gripper_close(80.0), "exceeds limit 20.0N"),
        (lambda: arm.move_base(3.0, 0.0, 0.0), "exceeds limit 1.0 m/s"),
    ):
        with pytest.raises(SafetyViolation, match=limit):
            call()
    assert _Arm.sent == []

@pytest.mark.unit
def test_a_value_passed_under_the_adapters_own_keyword_is_refused_not_let_through():
    from monorobot.hal.safety import check_calls

    class _Arm:
        CAPABILITIES = {
            "joint_limits_lo": [-1.0], "joint_limits_hi": [1.0], "max_gripper_force_n": 20.0,
            "max_base_speed_m_s": 1.0,
        }
        sent: list = []

        def move_joints(self, q, speed=0.5):
            self.sent.append(q)
            return True

        def gripper_close(self, newtons=10.0):
            self.sent.append(newtons)
            return True

        def move_base(self, forward, sideways=0.0, turn=0.0):
            self.sent.append(forward)

    arm = check_calls(_Arm())
    for call, message in (
        (lambda: arm.move_joints(q=[4.0]), r"move_joints\(q=\.\.\.\) can't be checked .*: pass joints by position"),
        (lambda: arm.gripper_close(newtons=80.0), r"pass force by position or by that name"),
        (lambda: arm.move_base(forward=3.0), r"pass vx and vy and vyaw by position"),
    ):
        with pytest.raises(SafetyViolation, match=message):
            call()
    assert _Arm.sent == []

@pytest.mark.unit
def test_extra_keywords_of_an_adapter_that_takes_the_checked_values_still_pass():
    from monorobot.hal.safety import check_calls

    class _Arm:
        CAPABILITIES = {"joint_limits_lo": [-1.0], "joint_limits_hi": [1.0], "max_gripper_force_n": 20.0}

        def move_joints(self, joints, speed=0.5, blocking=True):
            return True

        def gripper_close(self, force=10.0, blocking=True):
            return True

    arm = check_calls(_Arm())
    assert arm.move_joints(joints=[0.5], blocking=False) is True
    assert arm.gripper_close(blocking=False) is True  # force left to the default, checked as 10 N
    with pytest.raises(SafetyViolation, match="above upper limit"):
        arm.move_joints([4.0], blocking=False)


# ---------------------------------------------------------------------------------------------- robots with two arms

_LEFT = ([0.0, -1.0], [1.0, 0.0])
_RIGHT = ([-1.0, 0.0], [0.0, 1.0])


class _TwoArms:
    """A robot whose own arm methods drive its left arm, with a view of each arm."""

    CAPABILITIES = {
        "dof": 4,
        "joint_limits_lo": _LEFT[0] + _RIGHT[0],
        "joint_limits_hi": _LEFT[1] + _RIGHT[1],
        "arms": {
            "left": {"joint_limits_lo": _LEFT[0], "joint_limits_hi": _LEFT[1]},
            "right": {"joint_limits_lo": _RIGHT[0], "joint_limits_hi": _RIGHT[1]},
        },
        "main_arm": "left",
        "max_reach_m": 0.5,
        "min_z_m": 0.0,
    }

    def __init__(self) -> None:
        self.sent: list[tuple[str, list[float]]] = []
        self.views: dict[str, _TwoArms._View] = {}

    class _View:
        def __init__(self, parent: _TwoArms, side: str) -> None:
            self.parent, self.side = parent, side

        def move_joints(self, joints, speed=None):
            self.parent.sent.append((self.side, list(joints)))
            return True

        def move_to_pose(self, position, orientation=None, speed=None):
            self.parent.sent.append((self.side, list(position)))
            return True

    def move_joints(self, joints, speed=None):
        self.sent.append(("own", list(joints)))
        return True

    def get_left_arm(self):
        return _TwoArms._View(self, "left")

    def get_right_arm(self):
        return _TwoArms._View(self, "right")


@pytest.mark.unit
def test_each_arm_is_read_from_the_declaration():
    caps = RobotCapabilities.from_dict(_TwoArms.CAPABILITIES)
    assert caps.arms == {"left": _LEFT, "right": _RIGHT}
    assert caps.main_arm == "left"
    assert RobotCapabilities.from_dict({}).arms == {}


@pytest.mark.unit
@pytest.mark.parametrize("bad", [
    {"arms": {"left": {"joint_limits_lo": [0.0]}}},
    {"arms": {"left": {"joint_limits_lo": [0.0], "joint_limits_hi": [1.0, 2.0]}}},
    {"arms": {"left": {"joint_limits_lo": [], "joint_limits_hi": []}}},
    {"arms": [[0.0], [1.0]]},
    {"arms": {"left": {"joint_limits_lo": [0.0], "joint_limits_hi": [1.0]}}, "main_arm": "right"},
])
def test_an_arm_the_check_cannot_read_is_refused_at_once(bad):
    with pytest.raises(ValueError, match="CAPABILITIES"):
        RobotCapabilities.from_dict(bad)


@pytest.mark.unit
def test_the_robots_own_moves_are_checked_against_its_main_arm():
    monitor = SafetyMonitor.for_adapter(_TwoArms)
    monitor.validate("move_joints", {"joints": [0.5, -0.5]})
    with pytest.raises(SafetyViolation, match="Left arm: Joint 1 angle 0.100 rad above upper limit 0.000"):
        monitor.validate("move_joints", {"joints": [0.5, 0.1]})
    with pytest.raises(SafetyViolation, match="4 joint values for an arm of 2 joints"):
        monitor.validate("move_joints", {"joints": [0.5, -0.5, -0.5, 0.5]})


@pytest.mark.unit
def test_an_arm_monitor_reads_that_arms_limits():
    right = SafetyMonitor.for_adapter(_TwoArms).for_arm("right")
    right.validate("move_joints", {"joints": [-0.5, 0.5]})
    with pytest.raises(SafetyViolation, match="Right arm: Joint 0 angle 0.500 rad above upper limit 0.000"):
        right.validate("move_joints", {"joints": [0.5, 0.5]})
    with pytest.raises(SafetyViolation, match="exceeds max reach"):
        right.validate("move_to_pose", {"position": [0.6, 0.0, 0.1]})
    with pytest.raises(ValueError, match="no middle arm"):
        SafetyMonitor.for_adapter(_TwoArms).for_arm("middle")


@pytest.mark.unit
def test_check_calls_checks_each_arm_view_against_its_own_limits():
    from monorobot.hal.safety import check_calls

    robot = check_calls(_TwoArms())
    one_degree = math.radians(1.0)
    right, left = robot.get_right_arm(), robot.get_left_arm()
    with pytest.raises(SafetyViolation, match="Right arm: Joint 1 .* above upper limit"):
        right.move_joints([-0.5, 1.0 + one_degree])
    with pytest.raises(SafetyViolation, match="Right arm: Joint 0 .* below lower limit"):
        right.move_joints([-1.0 - one_degree, 0.5])
    with pytest.raises(SafetyViolation, match="Left arm: Joint 1 .* above upper limit"):
        left.move_joints([0.5, one_degree])
    with pytest.raises(SafetyViolation, match="exceeds max reach"):
        right.move_to_pose([0.6, 0.0, 0.1])
    with pytest.raises(SafetyViolation, match="not a finite number"):
        right.move_joints([float("nan"), 0.5])
    assert robot.sent == []
    assert right.move_joints([-0.5, 1.0]) is True
    assert left.move_joints([0.5, -0.5]) is True
    assert robot.move_joints([0.5, -0.5]) is True
    assert robot.sent == [("right", [-0.5, 1.0]), ("left", [0.5, -0.5]), ("own", [0.5, -0.5])]


@pytest.mark.unit
def test_a_view_handed_out_again_is_checked_once():
    from monorobot.hal.safety import check_calls

    class _Cached(_TwoArms):
        def get_right_arm(self):
            return self.views.setdefault("right", _TwoArms._View(self, "right"))

    robot = check_calls(_Cached())
    first = robot.get_right_arm()
    checked = first.move_joints
    assert robot.get_right_arm() is first and first.move_joints is checked
    with pytest.raises(SafetyViolation, match="Right arm"):
        first.move_joints([0.5, 0.5])

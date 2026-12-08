"""Integration tests: an app's motion commands are checked against the robot's limits in both isolate modes.

``FakeArm`` has joint limits of +-pi and a reach of 0.45 m.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from examples.custom_robot.fake_arm import FakeArm  # noqa: F401 — registers "fake_arm"
from monorobot.hal.registry import RegistrationError, load_adapter, register_adapter
from monorobot.hal.safety import SafetyViolation
from monorobot.sdk.app import App
from monorobot.sdk.app_config import AppConfig

pytestmark = pytest.mark.timeout(30)

GOOD = [0.1, 0.2, 0.3, 0.4, 0.5]
BEYOND_LIMIT = [4.0, 0.0, 0.0, 0.0, 0.0]  # joint 0 past +pi

class OwnNamesArm(FakeArm):
    """FakeArm whose move_joints calls its targets ``q``, not ``joints`` as the mixin does."""

    def move_joints(self, q: list[float], speed: float = 0.5) -> bool:  # type: ignore[override]
        return super().move_joints(q, speed)

try:
    register_adapter("own_names_fake_arm", OwnNamesArm, cmd_port=6031, tel_port=6032)
except RegistrationError:
    pass  # imported twice in one interpreter (the driver process imports this module too)

class _ReachingApp(App):
    default_rate_hz = 30

    def setup(self) -> None:
        self.outcomes: dict[str, object] = {}

    def loop(self) -> None:
        for name, command in (
            ("joints_positional", lambda: self.robot.move_joints(BEYOND_LIMIT)),
            ("joints_keyword", lambda: self.robot.move_joints(joints=BEYOND_LIMIT, speed=1.0)),
            ("pose_out_of_reach", lambda: self.robot.move_to_pose((1.0, 0.0, 0.2))),
            ("pose_below_floor", lambda: self.robot.move_to_pose((0.2, 0.0, -0.2))),
            ("gripper_force", lambda: self.robot.gripper_close(force=80.0)),
        ):
            try:
                self.outcomes[name] = command()
            except Exception as exc:  # noqa: BLE001
                self.outcomes[name] = exc
        self.outcomes["joints_after_refusals"] = self.robot.get_joint_positions()
        self.outcomes["good"] = self.robot.move_joints(GOOD, speed=1.0)
        self.outcomes["joints_after_good"] = self.robot.get_joint_positions()
        self._request_stop = True

def _run(tmp_path: Path, isolate: bool) -> dict[str, object]:
    path = tmp_path / "robot.yaml"
    path.write_text(yaml.safe_dump({
        "rate_hz": 30,
        "robot": {"type": "fake_arm", "isolate": isolate, "kwargs": {}},
        "devices": [],
    }))
    app = _ReachingApp(AppConfig.load(path))
    app.run()
    return app.outcomes

@pytest.mark.parametrize("isolate", [True, False], ids=["isolated", "in_process"])
def test_app_commands_past_the_limits_are_refused_before_they_reach_the_robot(tmp_path, isolate):
    outcomes = _run(tmp_path, isolate)

    expected = {
        "joints_positional": "Joint 0 angle 4.000 rad above upper limit 3.142 rad",
        "joints_keyword": "Joint 0 angle 4.000 rad above upper limit 3.142 rad",
        "pose_out_of_reach": "exceeds max reach 0.45m",
        "pose_below_floor": "below floor limit -0.05m",
        "gripper_force": "Gripper force 80.0N exceeds limit 50.0N",
    }
    for name, message in expected.items():
        assert isinstance(outcomes[name], SafetyViolation), (name, outcomes[name])
        assert isinstance(outcomes[name], RuntimeError)
        assert message in str(outcomes[name]), (name, str(outcomes[name]))
    # Nothing refused reached the arm; a command within the limits still does.
    assert outcomes["joints_after_refusals"] == [0.0] * 5
    assert outcomes["good"] is True
    assert outcomes["joints_after_good"] == pytest.approx(GOOD)

def test_only_the_apps_own_calls_are_checked_in_both_modes():
    """A command the adapter builds on another one (FakeArm's move_to_pose calls move_joints) is checked once."""
    for isolate in (True, False):
        arm = load_adapter("fake_arm", isolate=isolate)
        try:
            if not isolate:
                arm.connect()
            with pytest.raises(SafetyViolation, match="Joint 0 angle 4.000 rad above upper limit"):
                arm.move_joints(BEYOND_LIMIT)
            arm.move_joints([3.1] * 5, speed=1.0)
            # 0.44 m away, within reach. FakeArm's fake IK then moves every joint to about 3.25 rad,
            # past the limit, through its own move_joints call.
            assert arm.move_to_pose((0.3, 0.25, 0.2), speed=1.0) is True
            assert min(arm.get_joint_positions()) > 3.2
        finally:
            arm.close() if isolate else arm.disconnect()

@pytest.mark.parametrize("isolate", [True, False], ids=["isolated", "in_process"])
def test_a_target_under_the_adapters_own_name_is_refused_in_both_modes(isolate):
    """The check reads ``joints``; ``move_joints(q=...)`` can't be read, so it is refused, not let through."""
    arm = load_adapter("own_names_fake_arm", isolate=isolate)
    try:
        if not isolate:
            arm.connect()
        with pytest.raises(SafetyViolation, match="pass joints by position or by that name"):
            arm.move_joints(q=BEYOND_LIMIT)
        with pytest.raises(SafetyViolation, match="Joint 0 angle 4.000 rad above upper limit"):
            arm.move_joints(BEYOND_LIMIT)
        assert arm.get_joint_positions() == [0.0] * 5  # neither reached the arm
        assert arm.move_joints(GOOD, speed=1.0) is True
        assert arm.get_joint_positions() == pytest.approx(GOOD)
    finally:
        arm.close() if isolate else arm.disconnect()

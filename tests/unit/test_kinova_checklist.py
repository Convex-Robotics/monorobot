"""The Kinova Gen3 owner's checklist, scripts/check_kinova.py, run against the local stand-in."""

from __future__ import annotations

import importlib.util
import math
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

pytest.importorskip("google.protobuf")

from monorobot.hal.adapters.kinova_gen3 import adapter as kinova  # noqa: E402
from monorobot.hal.adapters.kinova_gen3 import link  # noqa: E402
from tests.robots import fake_kortex  # noqa: E402
from tests.robots.record import Recorder  # noqa: E402

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[2]


def _script():
    spec = importlib.util.spec_from_file_location("check_kinova", REPO / "scripts" / "check_kinova.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_kinova"] = module
    spec.loader.exec_module(module)
    return module


check = _script()


@pytest.fixture
def make_arm(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., fake_kortex.FakeKortex]]:
    made: list[fake_kortex.FakeKortex] = []

    def make(**kwargs) -> fake_kortex.FakeKortex:
        kwargs.setdefault("speedup", 40.0)
        found = fake_kortex.FakeKortex(Recorder(fake_kortex.moves), allow_clear_faults=True, **kwargs)
        monkeypatch.setattr(link, "API_PORT", found.port)
        made.append(found)
        return found

    monkeypatch.setattr(check, "STOP_AFTER_S", 0.05)
    try:
        yield make
    finally:
        for found in made:
            found.stop()
        for found in made:
            found.assert_clean()


@pytest.fixture
def arm(make_arm: Callable[..., fake_kortex.FakeKortex]) -> fake_kortex.FakeKortex:
    return make_arm()


class _Speeds(kinova.KinovaGen3Adapter):
    asked: list[float] = []

    def move_joints(self, joints: list[float], speed: float = 0.5) -> bool:
        _Speeds.asked.append(speed)
        return super().move_joints(joints, speed)


def _checklist(arm: fake_kortex.FakeKortex, answers: list[str],
               make_adapter: type = kinova.KinovaGen3Adapter) -> tuple[object, list[str], list[str]]:
    asked: list[str] = []
    said: list[str] = []

    def ask(question: str) -> str:
        asked.append(question)
        return answers.pop(0) if answers else "no"

    made = check.Checklist("kinova_gen3_7dof", {"host": "127.0.0.1"}, ask=ask, say=said.append,
                           make_adapter=make_adapter, link_port=arm.port)
    return made, asked, said


def test_no_at_the_start_does_nothing(arm: fake_kortex.FakeKortex) -> None:
    made, asked, _ = _checklist(arm, ["no"])
    assert made.run() is False
    assert len(asked) == 1 and arm.recorder.sent == []


def test_the_reads_print_the_model_firmware_mode_state_and_brake_type(arm: fake_kortex.FakeKortex) -> None:
    made, asked, said = _checklist(arm, ["yes"])
    made.run()
    step = made.steps[1]
    assert step.name == "read" and step.result == "PASS"
    for words in ("MODEL_ID_L53", "joints 7", "firmware 2.8.0", "SINGLE_LEVEL_SERVOING", "ARMSTATE_SERVOING_READY",
                  "BRAKE_TYPE_NOT_INSTALLED"):
        assert words in step.saw
    arm.recorder.assert_still_since(0)
    assert all("[yes/no]" in q for q in asked)


def test_a_fault_is_cleared_only_when_asked(arm: fake_kortex.FakeKortex) -> None:
    arm.arm_state = "ARMSTATE_IN_FAULT"
    made, _, _ = _checklist(arm, ["yes", "no"])
    made.run()
    assert "ClearFaults" not in [s.what for s in arm.recorder.sent]
    assert [s.name for s in made.steps] == ["ready", "read", "faults"]
    made, _, _ = _checklist(arm, ["yes", "yes"])
    made.run()
    assert [s.what for s in arm.recorder.sent].count("ClearFaults") == 1
    assert next(s for s in made.steps if s.name == "faults").result == "PASS"


def test_the_last_joint_turns_five_degrees_and_back(arm: fake_kortex.FakeKortex) -> None:
    made, _, _ = _checklist(arm, ["yes", "yes"])
    made.run()
    step = next(s for s in made.steps if s.name == "turn the last joint")
    assert step.result == "PASS", step.saw
    assert [s.what for s in arm.recorder.sent].count("ExecuteAction") == 2


def test_a_joint_that_goes_the_long_way_round_across_0_fails(make_arm: Callable[..., fake_kortex.FakeKortex]) -> None:
    # This stand-in turns each joint the plain way between readings of 0 to 360, so 3 to 357 degrees is the long way:
    # the driver stops it a few degrees in.
    arm = make_arm(continuous_way="plain", speedup=1.0)
    made, _, _ = _checklist(arm, ["yes", "no", "yes"])
    made.run()
    step = next(s for s in made.steps if s.name == "across 0, joint 1")
    assert step.result == "FAIL" and "the long way round" in step.saw and "the driver stopped it" in step.saw


def test_a_joint_that_goes_the_short_way_across_0_passes(arm: fake_kortex.FakeKortex) -> None:
    made, _, _ = _checklist(arm, ["yes", "no", "yes"])
    made.run()
    step = next(s for s in made.steps if s.name == "across 0, joint 1")
    assert step.result == "PASS" and "the short way" in step.saw, step.saw


def test_the_turn_across_0_says_how_far_and_goes_slowly(arm: fake_kortex.FakeKortex) -> None:
    _Speeds.asked = []
    made, asked, _ = _checklist(arm, ["yes", "no", "yes"], make_adapter=_Speeds)
    made.run()
    question = next(q for q in asked if q.startswith("joint 1 turns without end"))
    assert "reads +0.0 degrees" in question and "(3.0 degrees from here)" in question
    assert "back to +0.0 (3.0 degrees)" in question
    # Three moves for joint 1 (to +3, across 0, back), each at the slow speed.
    assert _Speeds.asked == [check.TURN_SPEED] * 3


def test_a_joint_far_from_0_is_skipped_and_never_moved(make_arm: Callable[..., fake_kortex.FakeKortex]) -> None:
    # Joint 1 reads 150 degrees: turning it to +3 would swing the base 147 degrees.
    arm = make_arm(start_deg=[150.0, 15.0, 0.0, 130.0, 0.0, 35.0, 0.0])
    made, asked, _ = _checklist(arm, ["yes", "no", "yes"])
    made.run()
    step = next(s for s in made.steps if s.name == "across 0, joint 1")
    assert step.result == "SKIP" and "+150.0 degrees" in step.saw
    assert not any(q.startswith("joint 1 turns without end") for q in asked)
    # The yes went to joint 3, which reads 0, so joint 1 stays at 150 degrees in every move sent.
    actions = [arm.decoded(s) for s in arm.recorder.sent if s.what == "ExecuteAction"]
    assert len(actions) == 3
    for action in actions:
        first = action.reach_joint_angles.joint_angles.joint_angles[0]
        assert math.isclose(first.value, 150.0, abs_tol=1e-3)


def test_the_turn_back_after_the_stop_is_asked_first(arm: fake_kortex.FakeKortex) -> None:
    made, asked, _ = _checklist(arm, ["yes", "no", "no", "no", "no", "no", "yes", "no"])
    made.run()
    assert any("back to where it started" in q for q in asked)
    names = [s.what for s in arm.recorder.sent]
    stop = names.index("Stop")
    assert "ExecuteAction" not in names[stop:]


def test_the_stop_ends_a_slow_turn_and_the_arm_is_still(arm: fake_kortex.FakeKortex) -> None:
    made, _, _ = _checklist(arm, ["yes", "no", "no", "no", "no", "no", "yes"])
    made.run()
    step = next(s for s in made.steps if s.name == "stop")
    assert step.result == "PASS", step.saw
    assert "Stop" in [s.what for s in arm.recorder.sent]


def test_the_gripper_opens_closes_and_opens(arm: fake_kortex.FakeKortex) -> None:
    made, _, _ = _checklist(arm, ["yes", "no", "no", "no", "no", "no", "no", "yes"])
    made.run()
    step = next(s for s in made.steps if s.name == "gripper")
    assert step.result == "PASS", step.saw
    report = made.report()
    assert report["robot_type"] == "kinova_gen3_7dof" and report["arm"]["brake type"] == "BRAKE_TYPE_NOT_INSTALLED"


def test_a_stop_halts_the_gripper_partway(make_arm: Callable[..., fake_kortex.FakeKortex]) -> None:
    # At speedup 1 the stroke takes a second, so the stop comes partway through the close.
    arm = make_arm(speedup=1.0)
    made, _, _ = _checklist(arm, ["yes", "no", "no", "no", "no", "no", "no", "yes", "yes"])
    made.run()
    step = next(s for s in made.steps if s.name == "gripper stop")
    assert step.result == "PASS", step.saw
    names = [s.what for s in arm.recorder.sent]
    assert names[names.index("Stop") + 1] == "SendGripperCommand"


def test_the_lower_step_asks_first_then_lowers_to_retract_and_says_which_way(arm: fake_kortex.FakeKortex) -> None:
    # Ready, no to every step but the Lower, seen, then the web app try and what the owner saw.
    made, asked, _ = _checklist(arm, ["yes", "no", "no", "no", "no", "no", "no", "no", "yes", "yes", "yes",
                                      "a session message"])
    made.run()
    step = next(s for s in made.steps if s.name == "lower")
    assert step.result == "PASS", step.saw
    assert "joint 3 turned +179.9 degrees, the short way" in step.saw
    assert any(q.startswith("Lower: move the arm slowly") for q in asked)
    assert [s.what for s in arm.recorder.sent].count("ExecuteAction") == 2
    assert "the owner saw: a session message" in made.info["lower with the web app in control"]


def test_the_lower_step_sends_nothing_when_not_asked(arm: fake_kortex.FakeKortex) -> None:
    made, _, _ = _checklist(arm, ["yes", "no", "no", "no", "no", "no", "no", "no", "no"])
    made.run()
    assert ("lower", "SKIP") in [(s.name, s.result) for s in made.steps]
    arm.recorder.assert_still_since(0)


def test_the_lower_step_keeps_what_the_arm_answered_with_the_web_app_in_control(
        arm: fake_kortex.FakeKortex, monkeypatch: pytest.MonkeyPatch) -> None:
    made, _, _ = _checklist(arm, ["yes", "no", "no", "no", "no", "no", "no", "no", "yes", "yes", "yes", ""])
    real = check.Checklist.step8

    def refuse_on_the_second(self) -> None:
        original = kinova.KinovaGen3Adapter.lower_to_rest
        calls = {"n": 0}

        def lower(adapter) -> bool:
            calls["n"] += 1
            if calls["n"] == 2:
                arm.refuse_actions_with = "SESSION_NOT_IN_CONTROL"
            return original(adapter)

        monkeypatch.setattr(kinova.KinovaGen3Adapter, "lower_to_rest", lower)
        real(self)

    monkeypatch.setattr(check.Checklist, "step8", refuse_on_the_second)
    made.run()
    assert made.info["lower with the web app in control"].startswith("Another program controls the arm")

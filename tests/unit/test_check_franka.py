"""The FR3 first owner's checklist against the stand-in for franky-control 2.0.0: nothing moves before a yes, and the
report says what each step saw."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

import pytest

from monorobot.hal.adapters.franka import adapter as franka
from tests.robots import fake_franky
from tests.robots.fake_franky import FakeFranka
from tests.robots.fake_sdk import install_modules
from tests.robots.record import Recorder

pytestmark = [pytest.mark.unit, pytest.mark.timeout(90)]

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_franka.py"
SETTINGS = {"host": "172.16.0.2", "realtime": "ignore", "dynamics": 0.3}


def _load():
    spec = importlib.util.spec_from_file_location("check_franka", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_franka"] = module
    spec.loader.exec_module(module)
    return module


check_franka = _load()


@pytest.fixture
def arm(monkeypatch: pytest.MonkeyPatch) -> FakeFranka:
    found = FakeFranka(Recorder(fake_franky.moves), speedup=3.0)
    install_modules(monkeypatch, fake_franky.modules(found))
    monkeypatch.setattr(franka, "_system", lambda: "Linux")
    monkeypatch.setattr(franka, "_machine", lambda: "x86_64")
    return found


def _answers(*words: str):
    queue = list(words)
    asked: list[str] = []

    def ask(question: str) -> str:
        asked.append(question)
        return queue.pop(0) if queue else "no"

    return ask, asked


def _checklist(ask: Any) -> Any:
    return check_franka.Checklist(dict(SETTINGS), ask=ask, say=lambda _: None)


def test_no_to_the_first_question_does_nothing(arm: FakeFranka) -> None:
    ask, asked = _answers("no")
    checklist = _checklist(ask)
    assert checklist.run() == 1
    assert arm.recorder.sent == []
    assert "FCI active" in asked[0]
    assert [s.result for s in checklist.steps] == ["FAIL"]


def test_reads_only_until_each_move_is_asked_for(arm: FakeFranka) -> None:
    ask, asked = _answers("yes")                  # then "no" to every move
    checklist = _checklist(ask)
    checklist.run()
    arm.recorder.assert_still_since(0)
    results = {(s.number, s.name): s.result for s in checklist.steps}
    assert results[(1, "connect")] == "PASS" and results[(2, "joints")] == "PASS"
    assert results[(3, "errors")] == "SKIP"
    assert all(results[(4, f"nudge joint {i}")] == "SKIP" for i in range(1, 8))
    assert results[(5, "stop")] == "SKIP" and results[(6, "gripper")] == "SKIP"


def test_a_full_run_on_the_stand_in_passes_and_writes_its_report(arm: FakeFranka) -> None:
    ask, _ = _answers(*["yes"] * 12)
    checklist = _checklist(ask)
    assert checklist.run() == 0, [(s.name, s.result, s.saw) for s in checklist.steps]
    report = checklist.report()
    assert report["robot"] == "franka_fr3" and report["arm"]["hand"] == "yes"
    assert "host" not in report["settings"]
    results = {s["check"]: s["result"] for s in report["steps"]}
    assert results["stop"] == "PASS" and results["gripper"] == "PASS" and results["end"] == "PASS"
    moves = [s for s in arm.recorder.sent if s.what == "move"]
    assert len(moves) == 15                                         # seven nudges there and back, one slow
    json.dumps(report)


def test_an_arm_in_error_is_offered_a_recovery_first(arm: FakeFranka) -> None:
    arm.errors = True
    ask, asked = _answers("yes", "no")
    checklist = _checklist(ask)
    checklist.run()
    assert "reports an error" in asked[1]
    arm.recorder.assert_still_since(0)
    assert {s.name: s.result for s in checklist.steps}["errors"] == "SKIP"


def test_off_linux_the_connect_step_fails_and_nothing_is_sent(arm: FakeFranka,
                                                              monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(franka, "_system", lambda: "Darwin")
    ask, _ = _answers("yes")
    checklist = _checklist(ask)
    assert checklist.run() == 1
    assert [(s.name, s.result) for s in checklist.steps] == [("ready", "PASS"), ("connect", "FAIL")]
    assert arm.recorder.sent == []


def _stop_step_only() -> tuple[Any, list[str]]:
    # Ready; no to the seven nudges; yes to the stop; no to the hand; then the end question.
    return _answers("yes", *["no"] * 7, "yes", "no", "yes")


def test_the_stop_step_turns_joint_7_at_its_set_speed(arm: FakeFranka) -> None:
    ask, _ = _stop_step_only()
    checklist = _checklist(ask)
    checklist.run()
    stop = next(s for s in checklist.steps if s.name == "stop")
    assert stop.result == "PASS", stop.saw
    [move] = [s for s in arm.recorder.sent if s.what == "move"]
    # 6 degrees a second of joint 7's 3.0 rad/s, at dynamics 0.3.
    expected = math.radians(check_franka.STOP_TURN_DEG_S) / (SETTINGS["dynamics"] * franka.JOINT_SPEEDS_RAD_S[6])
    assert move.kwargs["relative_dynamics_factor"] == pytest.approx(expected)


def test_the_stop_step_fails_when_the_arm_goes_on_turning(arm: FakeFranka, monkeypatch: pytest.MonkeyPatch) -> None:
    # An arm whose stop does nothing: the motion runs on to its goal. The driver's move still returns False, since
    # it counted the stop, so only what the joint did can tell.
    monkeypatch.setattr(arm, "stop", lambda: arm.record("stop"))
    ask, _ = _stop_step_only()
    checklist = _checklist(ask)
    assert checklist.run() == 1
    stop = next(s for s in checklist.steps if s.name == "stop")
    assert stop.result == "FAIL"
    assert "went on turning after the stop" in stop.saw


def test_the_stop_step_fails_when_the_arm_never_turned(arm: FakeFranka) -> None:
    arm.speedup = 1e-6                                   # an arm that hardly moves: the stop proves nothing
    ask, _ = _stop_step_only()
    checklist = _checklist(ask)
    assert checklist.run() == 1
    stop = next(s for s in checklist.steps if s.name == "stop")
    assert stop.result == "FAIL" and "the stop was not tested" in stop.saw

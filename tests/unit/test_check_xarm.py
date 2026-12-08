"""The UFACTORY first owner's checklist on the xarm-python-sdk stand-in: nothing is sent before a yes, nothing moves
before each move's yes, and the report says what each step saw."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from tests.robots import fake_xarm

pytestmark = [pytest.mark.unit, pytest.mark.timeout(90)]

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_xarm.py"


def _load():
    spec = importlib.util.spec_from_file_location("check_xarm", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_xarm"] = module
    spec.loader.exec_module(module)
    return module


check_xarm = _load()


def _answers(*words: str):
    queue = list(words)
    asked: list[str] = []

    def ask(question: str) -> str:
        asked.append(question)
        return queue.pop(0) if queue else "no"

    return ask, asked


def _arm(monkeypatch: pytest.MonkeyPatch, slug: str = "ufactory_xarm6") -> fake_xarm.FakeXArm:
    arm = fake_xarm.new_arm(slug)
    fake_xarm.install(monkeypatch, arm)
    return arm


def test_no_to_the_first_question_sends_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    arm = _arm(monkeypatch)
    ask, _ = _answers("no")
    checklist = check_xarm.Checklist("ufactory_xarm6", {"host": "127.0.0.1"}, ask=ask, say=lambda _: None)
    assert checklist.run() == 1
    assert arm.recorder.sent == []
    assert [s.result for s in checklist.steps] == ["FAIL"]


def test_it_asks_before_it_connects_and_sends_nothing_on_a_no(monkeypatch: pytest.MonkeyPatch) -> None:
    arm = _arm(monkeypatch)
    ask, asked = _answers("yes", "no")
    checklist = check_xarm.Checklist("ufactory_xarm6", {"host": "127.0.0.1"}, ask=ask, say=lambda _: None)
    checklist.run()
    assert "turns the arm's motors on" in asked[1] and "refuses an arm that reports an error" in asked[1]
    assert arm.recorder.sent == []
    assert [(s.name, s.result) for s in checklist.steps] == [("ready", "PASS"), ("connect", "SKIP")]


def test_an_error_on_the_arm_is_cleared_only_after_a_yes(monkeypatch: pytest.MonkeyPatch) -> None:
    arm = _arm(monkeypatch)
    arm.error, arm.warn = 31, 11
    ask, asked = _answers("yes", "yes", "no")
    checklist = check_xarm.Checklist("ufactory_xarm6", {"host": "127.0.0.1"}, ask=ask, say=lambda _: None)
    assert checklist.run() == 1
    assert "reports error 31 and warning 11" in asked[2]
    names = {s.what for s in arm.recorder.sent}
    assert not {"clean_error", "clean_warn", "motion_enable", "set_state", "set_mode"} & names
    assert (arm.error, arm.warn) == (31, 11)
    assert [(s.name, s.result) for s in checklist.steps] == [("ready", "PASS"), ("connect", "FAIL")]


def test_a_yes_clears_the_error_then_connects(monkeypatch: pytest.MonkeyPatch) -> None:
    arm = _arm(monkeypatch)
    arm.error, arm.warn = 31, 11
    ask, _ = _answers("yes", "yes", "yes")           # then "no" to every move
    checklist = check_xarm.Checklist("ufactory_xarm6", {"host": "127.0.0.1"}, ask=ask, say=lambda _: None)
    checklist.run()
    names = [s.what for s in arm.recorder.sent]
    assert names.index("clean_error") < names.index("motion_enable")
    results = {(s.number, s.name): s.result for s in checklist.steps}
    assert results[(1, "connect")] == "PASS" and checklist.info["error and warning"] == "0 and 0"


def test_reads_only_until_each_move_is_asked_for(monkeypatch: pytest.MonkeyPatch) -> None:
    arm = _arm(monkeypatch)
    ask, asked = _answers("yes", "yes")             # then "no" to every move
    checklist = check_xarm.Checklist("ufactory_xarm6", {"host": "127.0.0.1"}, ask=ask, say=lambda _: None)
    checklist.run()
    # Connecting enables the motors; nothing else of the moving kind is sent.
    assert [s.what for s in arm.recorder.sent if s.moves] == ["motion_enable"]
    results = {(s.number, s.name): s.result for s in checklist.steps}
    assert results[(1, "connect")] == "PASS" and results[(2, "joints")] == "PASS"
    assert all(results[(3, f"nudge joint {n}")] == "SKIP" for n in range(1, 7))
    assert results[(4, "stop")] == "SKIP" and results[(5, "gripper")] == "SKIP"


def test_a_full_run_on_the_stand_in_passes_and_writes_its_report(monkeypatch: pytest.MonkeyPatch) -> None:
    arm = _arm(monkeypatch)
    ask, _ = _answers(*["yes"] * 12)
    settings = {"host": "127.0.0.1", "gripper": "xarm_gripper"}
    checklist = check_xarm.Checklist("ufactory_xarm6", settings, ask=ask, say=lambda _: None)
    assert checklist.run() == 0, [(s.name, s.result, s.saw) for s in checklist.steps]
    report = checklist.report()
    assert report["robot"] == "ufactory_xarm6"
    assert report["arm"]["serial"] == arm.sn and report["arm"]["firmware"] == "v2.4.0"
    results = {s["check"]: s["result"] for s in report["steps"]}
    assert results["stop"] == "PASS" and results["gripper"] == "PASS" and results["end"] == "PASS"
    moves = [s for s in arm.recorder.sent if s.what == "set_servo_angle"]
    assert len(moves) == 13                                               # six nudges there and back, one slow
    json.dumps(report)


def test_the_stop_step_fails_when_the_arm_does_not_stop(monkeypatch: pytest.MonkeyPatch) -> None:
    arm = _arm(monkeypatch, "ufactory_lite6")
    ask, asked = _answers("yes", "yes", *["no"] * 6, "yes")             # only the stop step
    checklist = check_xarm.Checklist("ufactory_lite6", {"host": "127.0.0.1"}, ask=ask, say=lambda _: None)
    real = arm._set_state

    def stop_ignored(state: int = 0) -> int:
        return 0 if state == 4 else real(state)

    # The stand-in takes its answers when the driver opens it, so this goes in before the run.
    monkeypatch.setattr(arm, "_set_state", stop_ignored)
    assert checklist.run() == 1
    assert "stop it after" in asked[8]
    step = next(s for s in checklist.steps if s.name == "stop")
    assert step.result == "FAIL", step.saw


def test_a_driver_error_is_a_fail_in_the_report_not_a_traceback(monkeypatch: pytest.MonkeyPatch) -> None:
    arm = _arm(monkeypatch)
    ask, _ = _answers("yes", "yes")                   # then "no" to every nudge
    checklist = check_xarm.Checklist("ufactory_xarm6", {"host": "127.0.0.1"}, ask=ask, say=lambda _: None)

    def lost() -> None:
        raise RuntimeError("the link went down")

    monkeypatch.setattr(checklist, "step4", lost)
    assert checklist.run() == 1
    last = checklist.steps[-1]
    assert (last.name, last.result) == ("stop", "FAIL") and "RuntimeError: the link went down" in last.saw
    assert not any(s.name == "gripper" for s in checklist.steps)       # the run ended there
    assert arm.connected is False                                     # and still let go of the arm


def test_the_report_is_written_even_when_the_run_breaks(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def broken(self) -> int:
        self.record(0, "ready", "PASS", "the emergency stop is in reach")
        raise KeyboardInterrupt

    monkeypatch.setattr(check_xarm.Checklist, "run", broken)
    report = tmp_path / "report.json"
    with pytest.raises(KeyboardInterrupt):
        check_xarm.main(["--type", "ufactory_xarm6", "--host", "127.0.0.1", "--report", str(report)])
    assert json.loads(report.read_text())["steps"][0]["check"] == "ready"


def test_a_nudge_that_would_cross_a_limit_is_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    from monorobot.hal.adapters.ufactory_xarm.adapter import XArm6Adapter

    arm = _arm(monkeypatch)

    class Narrow(XArm6Adapter):
        # Joint 1 may turn 1 degree either way here: 2 degrees up or down crosses a limit.
        CAPABILITIES = {**XArm6Adapter.CAPABILITIES,
                        "joint_limits_lo": [-0.0175, *XArm6Adapter.CAPABILITIES["joint_limits_lo"][1:]],
                        "joint_limits_hi": [0.0175, *XArm6Adapter.CAPABILITIES["joint_limits_hi"][1:]]}

    ask, _ = _answers("yes", "yes", "yes")             # the first nudge only
    checklist = check_xarm.Checklist("ufactory_xarm6", {"host": "127.0.0.1"}, ask=ask, say=lambda _: None,
                                     make_adapter=Narrow)
    checklist.run()
    step = next(s for s in checklist.steps if s.name == "nudge joint 1")
    assert step.result == "SKIP" and "would cross a limit" in step.saw
    assert not [s for s in arm.recorder.sent if s.what == "set_servo_angle"]

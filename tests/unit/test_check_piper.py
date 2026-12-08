"""The AgileX first owner's checklist against ``FakePiper``: nothing moves before a yes, and the report says what each
step saw."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

from tests.robots.fake_piper import FakePiper, fake_can_for, is_stop
from tests.robots.fake_sdk import install_modules

pytestmark = [pytest.mark.unit, pytest.mark.timeout(90)]

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_piper.py"
SETTINGS = {"channel": "can0", "interface": "socketcan"}


def _load():
    spec = importlib.util.spec_from_file_location("check_piper", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_piper"] = module
    spec.loader.exec_module(module)
    return module


check_piper = _load()


def _answers(*words: str):
    queue = list(words)
    asked: list[str] = []

    def ask(question: str) -> str:
        asked.append(question)
        return queue.pop(0) if queue else "no"

    return ask, asked


def _bench(monkeypatch: pytest.MonkeyPatch, arm: FakePiper):
    module, recorder = fake_can_for(arm)
    install_modules(monkeypatch, {"can": module})
    return recorder


def test_no_to_the_first_question_does_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = _bench(monkeypatch, FakePiper())
    ask, asked = _answers("no")
    checklist = check_piper.Checklist("agilex_piper", SETTINGS, ask=ask, say=lambda _: None)
    assert checklist.run() == 1
    assert recorder.sent == []
    assert [s.result for s in checklist.steps] == ["FAIL"]
    assert "something soft" in asked[0]


def test_reads_only_until_each_move_is_asked_for(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = _bench(monkeypatch, FakePiper())
    ask, asked = _answers("yes")                  # then "no" to every move
    checklist = check_piper.Checklist("agilex_piper", SETTINGS, ask=ask, say=lambda _: None)
    assert checklist.run() == 0
    recorder.assert_still_since(0)
    results = {(s.number, s.name): s.result for s in checklist.steps}
    assert results[(1, "connect")] == "PASS" and results[(2, "joints")] == "PASS"
    assert results[(3, "limits")] == "PASS"
    assert all(results[(4, f"nudge joint {n}")] == "SKIP" for n in range(1, 7))
    assert results[(5, "gripper")] == "SKIP" and results[(6, "stop")] == "SKIP"
    assert results[(8, "end")] == "PASS"
    assert "stiffens" in asked[1]


def test_a_full_run_on_the_stand_in_passes_and_writes_its_report(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = _bench(monkeypatch, FakePiper())
    ask, asked = _answers(*["yes"] * 18)
    checklist = check_piper.Checklist("agilex_piper", SETTINGS, ask=ask, say=lambda _: None)
    assert checklist.run() == 0, [(s.name, s.result, s.saw) for s in checklist.steps]
    report = checklist.report()
    assert report["robot"] == "agilex_piper"
    assert report["arm"]["firmware"] == "S-V1.8-8" and report["arm"]["profile"] == "v188"
    results = {s["check"]: s["result"] for s in report["steps"]}
    assert results["stop"] == "PASS" and results["reset"] == "PASS" and results["gripper"] == "PASS"
    sent = [(s.what, s.args[0]) for s in recorder.sent]
    assert sum(what == "0x157" for what, _ in sent) == 13                  # six nudges there and back, one slow
    assert sum(is_stop(what, data) for what, data in sent) == 1
    assert ("0x150", bytes.fromhex("0200000000000000")) in sent            # the reset, asked for
    json.dumps(report)
    directions = [q for q in asked if "the maker's drawing shows" in q]
    assert len(directions) == 6 and "Did joint 1 turn the positive way" in directions[0]


def test_a_joint_that_turned_the_wrong_way_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    _bench(monkeypatch, FakePiper())
    # Ready, then joint 1: nudge it, and no, it did not turn the way the drawing shows. No to everything after.
    ask, asked = _answers("yes", "yes", "no")
    checklist = check_piper.Checklist("agilex_piper", SETTINGS, ask=ask, say=lambda _: None)
    assert checklist.run() == 1
    step = next(s for s in checklist.steps if s.name == "nudge joint 1")
    assert step.result == "FAIL" and "the maker's drawing shows: False" in step.saw
    assert "Did joint 1 turn the positive way" in asked[2]


def test_an_arm_resting_a_little_past_a_limit_passes_and_nudges(monkeypatch: pytest.MonkeyPatch) -> None:
    # Folded at rest, joint 2 reads -0.05 degrees and joint 3 +0.05: just past the limits at 0.
    start = [0.0, math.radians(-0.05), math.radians(0.05), 0.0, 0.0, 0.0]
    _bench(monkeypatch, FakePiper(start=start))
    # Ready, nudge joint 1, it turned the right way; no to the other joints, the gripper and the stop; close the
    # app's way, and it went home and settled.
    ask, _ = _answers("yes", "yes", "yes", *["no"] * 7, "yes", "yes")
    checklist = check_piper.Checklist("agilex_piper", SETTINGS, ask=ask, say=lambda _: None)
    assert checklist.run() == 0, [(s.name, s.result, s.saw) for s in checklist.steps]
    joints = next(s for s in checklist.steps if s.name == "joints")
    assert joints.result == "PASS" and "joints [2, 3] read a little past a limit" in joints.saw
    assert next(s for s in checklist.steps if s.name == "nudge joint 1").result == "PASS"


def test_an_arm_well_past_a_limit_fails_before_anything_moves(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = _bench(monkeypatch, FakePiper(start=[0.0, math.radians(-3.0), 0.0, 0.0, 0.0, 0.0]))
    ask, _ = _answers("yes")
    checklist = check_piper.Checklist("agilex_piper", SETTINGS, ask=ask, say=lambda _: None)
    assert checklist.run() == 1
    assert next(s for s in checklist.steps if s.name == "joints").result == "FAIL"
    recorder.assert_still_since(0)


def test_a_report_without_limits_fails_that_step(monkeypatch: pytest.MonkeyPatch) -> None:
    arm = FakePiper()
    arm.answers_limits = False
    _bench(monkeypatch, arm)
    ask, _ = _answers("yes")
    checklist = check_piper.Checklist("agilex_piper", SETTINGS, ask=ask, say=lambda _: None)
    assert checklist.run() == 1
    step = next(s for s in checklist.steps if s.name == "limits")
    assert step.result == "FAIL" and "did not report" in step.saw


def test_a_nero_asks_about_its_seventh_joint_before_anything_moves(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = _bench(monkeypatch, FakePiper(joints=7, firmware="1.21", has_gripper=False))
    ask, asked = _answers("yes", "no")
    checklist = check_piper.Checklist("agilex_nero", SETTINGS, ask=ask, say=lambda _: None)
    assert checklist.run() == 1
    assert "Joint 7 reads" in asked[1]
    assert len(asked) == 2                                                  # nothing more is offered
    recorder.assert_still_since(0)


def test_a_nero_s_first_move_question_warns_of_its_unconfirmed_enable(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = _bench(monkeypatch, FakePiper(joints=7, firmware="1.21", has_gripper=False))
    ask, asked = _answers("yes", "yes", "no")
    checklist = check_piper.Checklist("agilex_nero", SETTINGS, ask=ask, say=lambda _: None)
    checklist.run()
    assert "no protocol table confirms" in asked[2] and "stiffens" in asked[2]
    recorder.assert_still_since(0)


def test_the_end_asks_then_moves_home_then_sends_the_damped_stop(monkeypatch: pytest.MonkeyPatch) -> None:
    arm = FakePiper()
    recorder = _bench(monkeypatch, arm)
    # Ready, nudge joint 1 (it turned the right way), no to the rest; yes to the close, yes it went home.
    ask, asked = _answers("yes", "yes", "yes", *["no"] * 7, "yes", "yes")
    checklist = check_piper.Checklist("agilex_piper", SETTINGS, ask=ask, say=lambda _: None)
    arm.q = [0.0, 0.02, -0.02, 0.0, 0.0, 0.0]          # a little off home, so the move home has somewhere to go
    assert checklist.run() == 0, [(s.name, s.result, s.saw) for s in checklist.steps]
    assert "home pose" in asked[-2] and "Did the arm move slowly to its home pose" in asked[-1]
    assert [s.what for s in recorder.sent[-5:]] == ["0x151", "0x155", "0x156", "0x157", "0x150"]
    assert is_stop(recorder.sent[-1].what, recorder.sent[-1].args[0])
    assert next(s for s in checklist.steps if s.name == "end").result == "PASS"


def test_a_no_at_the_end_sends_the_damped_stop_where_the_arm_is(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = _bench(monkeypatch, FakePiper())
    ask, _ = _answers("yes", "yes", "yes", *["no"] * 7, "no")
    checklist = check_piper.Checklist("agilex_piper", SETTINGS, ask=ask, say=lambda _: None)
    assert checklist.run() == 0, [(s.name, s.result, s.saw) for s in checklist.steps]
    nudge_back = max(i for i, s in enumerate(recorder.sent) if s.what == "0x157")
    after = recorder.sent[nudge_back + 1:]
    assert [s.what for s in after] == ["0x150"] and is_stop(after[0].what, after[0].args[0])
    assert next(s for s in checklist.steps if s.name == "end").result == "SKIP"


def test_old_piper_firmware_is_moved_with_fresh_start(monkeypatch: pytest.MonkeyPatch) -> None:
    _bench(monkeypatch, FakePiper(firmware="S-V1.8-4"))
    ask, _ = _answers("yes", "yes", "yes", *["no"] * 7, "yes", "yes")
    checklist = check_piper.Checklist("agilex_piper", {**SETTINGS, "fresh_start": True}, ask=ask, say=lambda _: None)
    assert checklist.run() == 0, [(s.name, s.result, s.saw) for s in checklist.steps]


def test_the_command_line_names_the_types_and_needs_a_channel() -> None:
    with pytest.raises(SystemExit):
        check_piper.main(["--type", "agilex_piper"])
    with pytest.raises(SystemExit):
        check_piper.main(["--type", "agilex_piper_z", "--channel", "can0"])


def test_every_command_that_runs_it_names_the_extra() -> None:
    root = SCRIPT.parents[1]
    texts = {path: path.read_text(encoding="utf-8") for path in [
        SCRIPT, root / "README.md", *sorted((root / "docs").glob("*.md")), *sorted((root / "tests").rglob("*.py"))]
        if path != Path(__file__).resolve()}
    runs = [(path.name, line) for path, text in texts.items() for line in text.splitlines()
            if "uv run" in line and "check_piper.py" in line]
    assert runs
    assert all("uv run --extra agilex_piper python scripts/check_piper.py" in line for _, line in runs), runs

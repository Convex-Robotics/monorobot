"""The OpenArm first owner's checklist against ``FakeDamiaoArm``."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from tests.robots.fake_damiao import FakeDamiaoArm, fake_can_for, limp_since
from tests.robots.fake_sdk import install_modules

pytestmark = [pytest.mark.unit, pytest.mark.timeout(120)]

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_openarm.py"
ONE = {"channel": "can0", "side": "right", "fd": True}


def _load():
    spec = importlib.util.spec_from_file_location("check_openarm", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_openarm"] = module
    spec.loader.exec_module(module)
    return module


check_openarm = _load()


def _answers(*words: str):
    queue = list(words)
    asked: list[str] = []

    def ask(question: str) -> str:
        asked.append(question)
        return queue.pop(0) if queue else "no"

    return ask, asked


def _bench(monkeypatch: pytest.MonkeyPatch, **arms: FakeDamiaoArm):
    module, recorder = fake_can_for(arms or {"can0": FakeDamiaoArm()})
    install_modules(monkeypatch, {"can": module})
    return recorder


def test_no_to_the_first_question_does_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = _bench(monkeypatch)
    ask, asked = _answers("no")
    checklist = check_openarm.Checklist("enactic_openarm", ONE, ask=ask, say=lambda _: None)
    assert checklist.run() == 1
    assert recorder.sent == []
    assert "hang straight down" in asked[0]


def test_a_timeout_of_0_stops_it_before_anything_turns_on(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = _bench(monkeypatch, can0=FakeDamiaoArm(registers={9: 0}))
    said: list[str] = []
    ask, _ = _answers("yes", "yes", "yes")
    checklist = check_openarm.Checklist("enactic_openarm", ONE, ask=ask, say=said.append)
    assert checklist.run() == 1
    assert [(s.number, s.result) for s in checklist.steps] == [(0, "PASS"), (1, "FAIL")]
    assert "read the maker's motor setup page" in checklist.steps[-1].saw
    assert any("timeout 0.0 ms" in line for line in said)
    recorder.assert_still_since(0)


def test_an_unread_timeout_stops_it_too(monkeypatch: pytest.MonkeyPatch) -> None:
    arm = FakeDamiaoArm()
    arm.unanswered_registers = {9}
    _bench(monkeypatch, can0=arm)
    ask, _ = _answers("yes", "yes")
    checklist = check_openarm.Checklist("enactic_openarm", ONE, ask=ask, say=lambda _: None)
    assert checklist.run() == 1
    assert checklist.steps[-1].name == "motors" and "0 or unread" in checklist.steps[-1].saw


def test_it_reads_only_until_the_motors_are_asked_for(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = _bench(monkeypatch)
    ask, asked = _answers("yes", "yes", "no")
    checklist = check_openarm.Checklist("enactic_openarm", ONE, ask=ask, say=lambda _: None)
    assert checklist.run() == 0
    recorder.assert_still_since(0)
    assert [(s.number, s.result) for s in checklist.steps] == [(0, "PASS"), (1, "PASS"), (2, "PASS"), (3, "SKIP")]
    assert "its zero is not set: stop here and run the maker's zero calibration" in asked[1]
    assert asked[2].startswith("The motors will turn on and hold where the arm is. Keep a hand near it. Go?")


def test_a_joint_far_from_0_while_hanging_is_a_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    start = [0.0] * 8
    start[2] = 0.3
    recorder = _bench(monkeypatch, can0=FakeDamiaoArm(start=start))
    said: list[str] = []
    ask, _ = _answers("yes", "yes", "yes")
    checklist = check_openarm.Checklist("enactic_openarm", ONE, ask=ask, say=said.append)
    assert checklist.run() == 1
    assert checklist.steps[-1].name == "zero" and "joint 3" in checklist.steps[-1].saw
    recorder.assert_still_since(0)


def test_a_full_run_on_the_stand_in_passes_and_writes_its_report(monkeypatch: pytest.MonkeyPatch,
                                                                   tmp_path: Path) -> None:
    arm = FakeDamiaoArm(registers={9: 5000}, timeout_s=0.25)        # 5000 x 50 us = 250 ms
    arm.load_nm[1] = 0.7                                           # joint 2 sags 0.01 rad
    arm.gripper_block = -0.3
    recorder = _bench(monkeypatch, can0=arm)
    ask, asked = _answers(*["yes"] * 20)
    said: list[str] = []
    checklist = check_openarm.Checklist("enactic_openarm", ONE, ask=ask, say=said.append)
    assert checklist.run() == 0, [(s.name, s.result, s.saw) for s in checklist.steps]
    results = {s.name: s.result for s in checklist.steps}
    assert set(results.values()) == {"PASS"}
    assert list(results) == ["ready", "motors", "zero", "motors on", "nudge joint 7", "nudge joint 1", "sag",
                             "gripper", "stop", "end of an app", "release", "timeout"]
    saw = {s.name: s.saw for s in checklist.steps}
    assert "sits 0.6 degrees below its target" in saw["sag"]
    assert "in the 1 s after the Stop" in saw["stop"]
    assert "if the computer or the driver stops, the arm falls" in saw["timeout"]
    assert any("Support the arm now" in q for q in asked)
    assert limp_since(recorder, 0), "the end, the release and the checklist's close turn the motors off"
    assert not any(arm.enabled())
    report = checklist.report()
    assert report["robot"] == "enactic_openarm" and report["motors"][0]["timeout_ms"] == 250.0
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report), encoding="utf-8")


def test_a_motor_that_keeps_its_target_with_no_command_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    _bench(monkeypatch, can0=FakeDamiaoArm(registers={9: 5000}))           # the stand-in never times out
    answers = ["yes", "yes", "yes"] + ["no"] * 7 + ["yes"]
    ask, _ = _answers(*answers)
    checklist = check_openarm.Checklist("enactic_openarm", ONE, ask=ask, say=lambda _: None)
    assert checklist.run() == 1
    assert checklist.steps[-1].name == "timeout" and checklist.steps[-1].result == "FAIL"
    assert "keep their last target" in checklist.steps[-1].saw


def test_a_leader_runs_the_reading_steps_only(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = _bench(monkeypatch, can0=FakeDamiaoArm(), can1=FakeDamiaoArm())
    ask, _ = _answers(*["yes"] * 5)
    settings = {"right_channel": "can0", "left_channel": "can1", "fd": True}
    checklist = check_openarm.Checklist("enactic_openarm_bimanual_leader", settings, ask=ask, say=lambda _: None)
    assert checklist.run() == 0
    assert [s.number for s in checklist.steps] == [0, 1, 2]
    recorder.assert_still_since(0)


def test_main_needs_the_channels(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        check_openarm.main(["--slug", "enactic_openarm"])
    with pytest.raises(SystemExit):
        check_openarm.main(["--slug", "enactic_openarm_bimanual", "--right-channel", "can0"])
    assert "--left-channel" in capsys.readouterr().err

"""The first owner's checklist against ``FakeUrController``: nothing moves before a yes, and the report says what
each step saw."""

from __future__ import annotations

import importlib.util
import json
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.robots.fake_ur import SECONDARY, FakeUrController

pytestmark = [pytest.mark.unit, pytest.mark.timeout(90)]

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_ur.py"


def _load():
    spec = importlib.util.spec_from_file_location("check_ur", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_ur"] = module
    spec.loader.exec_module(module)
    return module


check_ur = _load()


@pytest.fixture
def fake() -> Iterator[FakeUrController]:
    controller = FakeUrController().start()
    yield controller
    controller.close()


def _answers(*words: str):
    queue = list(words)
    asked: list[str] = []

    def ask(question: str) -> str:
        asked.append(question)
        return queue.pop(0) if queue else "no"

    return ask, asked


def test_no_to_the_first_question_does_nothing(fake: FakeUrController) -> None:
    ask, asked = _answers("no")
    checklist = check_ur.Checklist("universal_robots_ur5e", fake.settings, ask=ask, say=lambda _: None)
    assert checklist.run() == 1
    assert fake.recorder.sent == []
    assert [s.result for s in checklist.steps] == ["FAIL"]


def test_reads_only_until_each_move_is_asked_for(fake: FakeUrController) -> None:
    ask, asked = _answers("yes")                  # then "no" to every move
    checklist = check_ur.Checklist("universal_robots_ur5e", fake.settings, ask=ask, say=lambda _: None)
    checklist.run()
    fake.recorder.assert_still_since(0)
    results = {(s.number, s.name): s.result for s in checklist.steps}
    assert results[(1, "connect")] == "PASS" and results[(2, "joints")] == "PASS"
    assert results[(3, "power on")] == "SKIP"
    assert all(results[(4, f"nudge {n}")] == "SKIP" for n in ("shoulder pan", "elbow", "wrist 3"))
    assert results[(5, "stop")] == "SKIP" and results[(6, "lost link")] == "SKIP"
    assert results[(7, "gripper")] == "SKIP"


def test_a_full_run_on_the_stand_in_passes_and_writes_its_report(fake: FakeUrController, tmp_path: Path,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    ask, _ = _answers(*["yes"] * 10)
    checklist = check_ur.Checklist("universal_robots_ur5e", fake.settings, ask=ask, say=lambda _: None)
    assert checklist.run() == 0, [(s.name, s.result, s.saw) for s in checklist.steps]
    report = checklist.report()
    assert report["robot"] == "universal_robots_ur5e"
    assert report["controller"]["software"] == "5.15.0.12345"
    results = {s["check"]: s["result"] for s in report["steps"]}
    assert results["stop"] == "PASS" and results["lost link"] == "PASS"
    assert fake.watchdog_trips == 1                                          # the lost-link step's stop
    programs = [s.what for s in fake.recorder.sent if s.channel == SECONDARY]
    assert sum("movej(" in p for p in programs) == 14                       # six nudges there and back, two slow
    json.dumps(report)


def test_a_powered_off_arm_is_offered_power_and_brakes_first(fake: FakeUrController) -> None:
    fake.robot_mode = 3
    ask, asked = _answers("yes", "no")
    checklist = check_ur.Checklist("universal_robots_ur5e", fake.settings, ask=ask, say=lambda _: None)
    checklist.run()
    assert "release its brakes" in asked[1]
    fake.recorder.assert_still_since(0)


def test_the_lost_link_step_fails_when_nothing_stops_the_arm(fake: FakeUrController,
                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fake, "_watch", lambda now: None)                  # a controller with no watchdog
    ask, asked = _answers("yes", *["no"] * 7, "yes")                        # only the lost-link step
    checklist = check_ur.Checklist("universal_robots_ur5e", fake.settings, ask=ask, say=lambda _: None)
    assert checklist.run() == 1
    assert "heartbeat" in asked[8]
    step = next(s for s in checklist.steps if s.name == "lost link")
    assert step.result == "FAIL", step.saw

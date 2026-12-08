"""The Reachy Mini first owner's checklist against ``FakeReachyDaemon``: nothing moves before a yes, the report says
what each step saw, and nothing asks for the camera or the microphones."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.robots.fake_reachy import FakeReachyDaemon

pytestmark = [pytest.mark.unit, pytest.mark.timeout(90)]

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_reachy_mini.py"


def _load():
    spec = importlib.util.spec_from_file_location("check_reachy_mini", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_reachy_mini"] = module
    spec.loader.exec_module(module)
    return module


check_reachy_mini = _load()


@pytest.fixture
def fake() -> Iterator[FakeReachyDaemon]:
    daemon = FakeReachyDaemon().start()
    yield daemon
    daemon.close()


def _answers(*words: str):
    queue = list(words)
    asked: list[str] = []

    def ask(question: str) -> str:
        asked.append(question)
        return queue.pop(0) if queue else "no"

    return ask, asked


def _checklist(fake: FakeReachyDaemon, ask) -> object:
    return check_reachy_mini.Checklist(fake.settings, ask=ask, say=lambda _: None)


def test_no_to_the_first_question_does_nothing(fake: FakeReachyDaemon) -> None:
    ask, _ = _answers("no")
    checklist = _checklist(fake, ask)
    assert checklist.run() == 1
    assert fake.recorder.sent == []
    assert [s.result for s in checklist.steps] == ["FAIL"]


def test_reads_only_until_each_move_is_asked_for(fake: FakeReachyDaemon) -> None:
    ask, asked = _answers("yes")                  # then "no" to every move
    checklist = _checklist(fake, ask)
    checklist.run()
    fake.recorder.assert_still_since(0)
    results = {(s.number, s.name): s.result for s in checklist.steps}
    assert results[(1, "connect")] == "PASS" and results[(2, "pose")] == "PASS"
    assert results[(3, "wake up")] == "SKIP"
    assert all(results[(4, f"nudge {name}")] == "SKIP" for name, _, _ in check_reachy_mini.NUDGES)
    assert results[(5, "stop")] == "SKIP" and results[(6, "look at")] == "SKIP"
    assert results[(7, "sleep")] == "SKIP"
    assert len(asked) == 1 + len(check_reachy_mini.NUDGES) + 3 + 1
    assert fake.media_requests() == []


def test_a_full_run_on_the_stand_in_passes_and_writes_its_report(fake: FakeReachyDaemon, tmp_path: Path,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(check_reachy_mini, "MOVE_S", 0.2)
    ask, asked = _answers(*["yes"] * 30)
    checklist = _checklist(fake, ask)
    assert checklist.run() == 0, [(s.name, s.result, s.saw) for s in checklist.steps]
    # Each nudge and the look asks which way it went once it has moved.
    assert len(asked) == 1 + 2 * len(check_reachy_mini.NUDGES) + 1 + 2 + 1 + 1
    assert any("turn to the robot's left" in question for question in asked)
    report = checklist.report()
    assert report["robot"] == "pollen_reachy_mini" and report["daemon"]["version"] == "1.14.0"
    results = {s["check"]: s["result"] for s in report["steps"]}
    assert results["stop"] == "PASS" and results["look at"] == "PASS" and results["sleep"] == "PASS"
    assert all(results[f"nudge {name}"] == "PASS" for name, _, _ in check_reachy_mini.NUDGES)
    gotos = [s for s in fake.recorder.sent if s.what == "POST /api/move/goto"]
    assert len(gotos) == 2 * len(check_reachy_mini.NUDGES) + 2           # nudges there and back, slow, look at
    assert fake.motors == "disabled"                                      # the sleep step's end
    assert fake.media_requests() == []
    json.dumps(report)


@pytest.mark.parametrize(("answers", "step"), [
    (("yes", "yes", "no"), "nudge head roll"),                                          # it went the other way
    (("yes", *["no"] * len(check_reachy_mini.NUDGES), "no", "yes", "no"), "look at"),   # it did not face the point
])
def test_a_no_to_which_way_it_went_fails_the_step(fake: FakeReachyDaemon, monkeypatch: pytest.MonkeyPatch,
                                                  answers: tuple[str, ...], step: str) -> None:
    # The driver's own readings agree with what it sent, so only the person can see a turn the wrong way.
    monkeypatch.setattr(check_reachy_mini, "MOVE_S", 0.2)
    ask, _ = _answers(*answers)
    checklist = _checklist(fake, ask)
    assert checklist.run() == 1
    result = next(s for s in checklist.steps if s.name == step)
    assert result.result == "FAIL" and "no" in result.saw, result.saw


def test_a_sleeping_robot_is_offered_a_wake_up_first(fake: FakeReachyDaemon) -> None:
    fake.motors = "disabled"
    ask, asked = _answers("yes", "no")
    checklist = _checklist(fake, ask)
    checklist.run()
    assert "Wake it up" in asked[1]
    fake.recorder.assert_still_since(0)
    assert [s.name for s in checklist.steps] == ["ready", "connect", "pose", "wake up", "end"]


def test_the_stop_step_fails_when_the_stop_does_not_stop_the_head(fake: FakeReachyDaemon,
                                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fake, "_stop", lambda query, body: (200, {"message": "ignored"}))   # a daemon that ignores it
    ask, asked = _answers("yes", *["no"] * len(check_reachy_mini.NUDGES), "yes")          # only the stop step
    checklist = _checklist(fake, ask)
    fake.server._routes[("POST", "/api/move/stop")] = fake._stop
    assert checklist.run() == 1
    assert "stop it after" in asked[1 + len(check_reachy_mini.NUDGES)]
    step = next(s for s in checklist.steps if s.name == "stop")
    assert step.result == "FAIL", step.saw


def test_main_writes_the_report_even_when_the_daemon_is_not_there(fake: FakeReachyDaemon, tmp_path: Path,
                                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    fake.refuse_connections()
    monkeypatch.setattr(sys, "stdin", io.StringIO("yes\n" * 5))
    report = tmp_path / "report.json"
    code = check_reachy_mini.main(["--host", "127.0.0.1", "--port", str(fake.server.port), "--report", str(report)])
    assert code == 1
    saved = json.loads(report.read_text(encoding="utf-8"))
    assert [s["check"] for s in saved["steps"]] == ["ready", "connect"]

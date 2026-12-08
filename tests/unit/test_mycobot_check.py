"""The Elephant Robotics owner's checklist, scripts/check_mycobot.py, against ``FakeMyCobot``."""

from __future__ import annotations

import functools
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from monorobot.hal.adapters.elephant_mycobot import adapter as elephant
from tests.robots.fake_mycobot import FakeMyCobot, patch_mycobot_serial
from tests.robots.record import Recorder
from tests.robots.rigs import short_sleeps

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_mycobot.py"
SETTINGS = {"port": "/dev/fake-mycobot"}


def _load():
    spec = importlib.util.spec_from_file_location("check_mycobot", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_mycobot"] = module
    spec.loader.exec_module(module)
    return module


check_mycobot = _load()


def _answers(*words: str):
    queue = list(words)
    asked: list[str] = []

    def ask(question: str) -> str:
        asked.append(question)
        return queue.pop(0) if queue else "no"

    return ask, asked


@pytest.fixture
def arm(monkeypatch: pytest.MonkeyPatch) -> tuple[FakeMyCobot, Recorder]:
    short_sleeps(monkeypatch, elephant, 0.02)
    fake = FakeMyCobot(angles=[0.0, -20.0, -40.0, 0.0, 30.0, 0.0])
    recorder = Recorder.still()
    patch_mycobot_serial(monkeypatch, fake, recorder)
    return fake, recorder


def test_no_to_the_first_question_opens_nothing(arm) -> None:
    fake, recorder = arm
    ask, asked = _answers("no")
    checklist = check_mycobot.Checklist("elephant_mycobot_280", SETTINGS, ask=ask, say=lambda _: None)
    assert checklist.run() == 1
    assert recorder.sent == [] and fake.received == []
    assert "holding the arm" in asked[0]


def test_an_arm_that_went_limp_at_open_ends_the_run_with_nothing_moved(arm) -> None:
    fake, recorder = arm
    ask, _ = _answers("yes", "yes")
    checklist = check_mycobot.Checklist("elephant_mycobot_280", SETTINGS, ask=ask, say=lambda _: None)
    assert checklist.run() == 1
    assert [s.name for s in checklist.steps] == ["ready", "port open", "connect"]
    assert checklist.steps[1].result == "FAIL"
    assert recorder.motion_since(0) == [] and fake.forbidden == []


def test_reads_only_when_every_move_is_declined(arm) -> None:
    fake, recorder = arm
    ask, asked = _answers("yes", "no")
    checklist = check_mycobot.Checklist("elephant_mycobot_280", SETTINGS, ask=ask, say=lambda _: None)
    assert checklist.run() == 0
    assert recorder.motion_since(0) == []
    assert [s.result for s in checklist.steps] == ["PASS", "PASS", "PASS", "PASS", "SKIP", "SKIP", "SKIP", "PASS"]
    assert any("speed number 50" in question for question in asked)
    assert checklist.info["system version"] == 3.5


@pytest.mark.parametrize("slug", sorted(elephant.ADAPTERS))
def test_every_step_with_every_yes(arm, slug: str, tmp_path: Path) -> None:
    fake, _ = arm
    fake.top_deg_s = elephant.MODELS[slug].top_deg_s
    lines: list[str] = []
    # ready, limp at open (no), nudge, its way, timed turn, stop, held
    ask, _ = _answers("yes", "no", "yes", "yes", "yes", "yes", "yes")
    checklist = check_mycobot.Checklist(slug, SETTINGS, ask=ask, say=lines.append)
    assert checklist.run() == 0, "\n".join(lines)
    results = {s.name: s.result for s in checklist.steps}
    assert results == {"ready": "PASS", "port open": "PASS", "connect": "PASS", "joints": "PASS",
                       "nudge joint 6": "PASS", "timed turn": "PASS", "stop": "PASS", "end": "PASS"}
    assert fake.stops == 3 and fake.forbidden == []
    timed = checklist.info["timed turn"]
    assert timed["speed number"] == 50 and timed["map deg/s"] == fake.top_deg_s / 2
    assert isinstance(timed["measured deg/s"], float) and timed["measured deg/s"] > 0
    assert any("Support it before you switch it off" in line for line in lines)
    report = checklist.report()
    json.dumps(report)
    assert report["robot"] == slug and len(report["steps"]) == 8


def test_main_writes_the_report(arm, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(check_mycobot, "Checklist", functools.partial(check_mycobot.Checklist, ask=lambda _q: "no",
                                                                      say=lambda _: None))
    out = tmp_path / "report.json"
    assert check_mycobot.main(["--slug", "elephant_mycobot_320", "--port", "/dev/fake", "--report", str(out)]) == 1
    assert json.loads(out.read_text(encoding="utf-8"))["robot"] == "elephant_mycobot_320"


def test_a_timed_turn_stopped_at_its_time_limit_measures_no_speed(arm, monkeypatch: pytest.MonkeyPatch) -> None:
    fake, _ = arm
    monkeypatch.setattr(elephant, "TIME_SLACK_S", 0.2)
    # 10 deg/s at speed number 50, an eighth of the map's 80.
    fake.top_deg_s = 20.0
    # ready, limp at open (no), nudge (no), timed turn, stop (no)
    ask, _ = _answers("yes", "no", "no", "yes", "no")
    checklist = check_mycobot.Checklist("elephant_mycobot_280", SETTINGS, ask=ask, say=lambda _: None)
    checklist.run()
    results = {s.name: s.result for s in checklist.steps}
    assert results["timed turn"] == "FAIL"
    timed = checklist.info["timed turn"]
    assert isinstance(timed["measured deg/s"], str) and timed["measured deg/s"].startswith("not measured")
    [step] = [s for s in checklist.steps if s.name == "timed turn"]
    assert "no speed was measured" in step.saw

"""The NAO 6 first owner's checklist on the fake ``qi``: nothing moves before a yes, nothing is ever killed or made
limp, NAO crouches at the end, and the report says what each step saw."""

from __future__ import annotations

import importlib.util
import json
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from monorobot.hal.adapters.aldebaran_nao import adapter as nao
from tests.robots.fake_nao import FakeNao, limp, quick

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_nao.py"


def _load():
    spec = importlib.util.spec_from_file_location("check_nao", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_nao"] = module
    spec.loader.exec_module(module)
    return module


check = _load()


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeNao]:
    found = FakeNao().install(monkeypatch)
    quick(monkeypatch)
    yield found
    found.release()


def _checklist(answer: str | dict[str, str] = "yes") -> tuple[object, list[str]]:
    asked: list[str] = []

    def ask(question: str) -> str:
        asked.append(question)
        if isinstance(answer, dict):
            return next((value for words, value in answer.items() if words in question), "yes")
        return answer

    return check.Checklist({"ip": "127.0.0.1", "port": 9559}, ask=ask, say=lambda line: None,
                           sleep=lambda seconds: None), asked


def test_a_full_run_walks_stops_plays_each_gesture_and_crouches(fake: FakeNao) -> None:
    checklist, _ = _checklist()
    assert checklist.run() == 0
    assert [s.result for s in checklist.steps] == ["PASS"] * 6
    names = fake.methods()
    assert names.count("moveTo") == 2 and "stopMove" in names
    assert [args[0] for args in fake.calls("run")] == list(nao.GESTURES.values())
    assert names[-1] == "rest" and fake.family == "Crouching"
    assert [s.what for s in fake.recorder.sent if limp(s.channel, s.what, s.args, s.kwargs)] == []
    assert fake.forbidden == []
    report = checklist.report()
    assert report["nao"]["robot type"] == "Nao" and report["nao"]["NAOqi"] == "2.8.7.4"
    assert report["nao"]["battery (%)"] == 80 and report["nao"]["posture"] == "Crouching"
    json.dumps(report)


def test_no_to_the_wake_up_moves_nothing(fake: FakeNao) -> None:
    checklist, _ = _checklist({"wake up": "no"})
    assert checklist.run() == 0
    assert fake.recorder.motion_since(0) == [] and "rest" not in fake.methods()
    assert checklist.steps[-1].result == "SKIP"


def test_a_standing_nao_is_sent_nothing(fake: FakeNao) -> None:
    fake.family = "Standing"
    checklist, asked = _checklist()
    assert checklist.run() == 1
    assert checklist.steps[-1].name == "what NAO says" and "Sit or crouch NAO" in checklist.steps[-1].saw
    assert fake.recorder.motion_since(0) == [] and asked == []


def test_the_legs_that_moved_are_reported(fake: FakeNao) -> None:
    checklist, _ = _checklist({"legs move during 'hello'": "yes", "legs move": "no"})
    assert checklist.run() == 0
    assert checklist.report()["nao"]["gestures that moved the legs"] == ["hello"]


def test_an_unreachable_nao_fails_in_words(fake: FakeNao) -> None:
    fake.unreachable = True
    checklist, _ = _checklist()
    assert checklist.run() == 1
    assert "could not reach NAOqi" in checklist.steps[-1].saw

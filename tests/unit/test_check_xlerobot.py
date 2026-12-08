"""``scripts/check_xlerobot.py`` on the LeRobot stand-in: nothing moves before an answer or before the wheels are
off the ground."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from monorobot.hal.adapters.hf_so101 import XLeRobotAdapter
from tests.robots import fake_lerobot
from tests.robots.record import Recorder

from .feetech_fakes import FakeFeetechPort, FakeServo, follower

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "check_xlerobot.py"
PORTS = {"left_port": "/dev/fake-xlerobot-left", "right_port": "/dev/fake-xlerobot-right"}


def _load() -> Any:
    spec = importlib.util.spec_from_file_location("check_xlerobot", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module          # its dataclasses look their module up there
    spec.loader.exec_module(module)
    return module


check = _load()


class _Person:
    """Presses Enter once the wheels are up, and answers every other question with ``answer`` (Enter goes, y says
    yes), or each step's prompt with the next of ``go`` when given (Enter goes, s skips; the last one answers every
    later step). Notes where the record was when the wheels went up and at each step's prompt."""

    def __init__(self, recorder: Recorder, answer: str = "y", go: tuple[str, ...] = ()) -> None:
        self.recorder = recorder
        self.answer = answer
        self.go = go
        self.asked: list[str] = []
        self.lifted_at: int | None = None
        self.prompts: list[int] = []

    @property
    def first_go_at(self) -> int | None:
        return self.prompts[0] if self.prompts else None

    def __call__(self, question: str) -> str:
        self.asked.append(question)
        if check.OFF_THE_GROUND in question:
            if self.lifted_at is None:
                self.lifted_at = self.recorder.mark()
            return ""
        if question.startswith("\n>>>") and "[Enter to go" in question:
            self.prompts.append(self.recorder.mark())
            if self.go:
                return self.go[min(len(self.prompts), len(self.go)) - 1]
        if "Which side" in question:
            return "the head's side"
        return self.answer


@pytest.fixture
def stand_in(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    recorder = Recorder(fake_lerobot.moves)
    buses = fake_lerobot.new_xlerobot(recorder)
    fake_lerobot.install(monkeypatch, fake_lerobot.new_arm(recorder),
                         buses={PORTS["left_port"]: buses["left"], PORTS["right_port"]: buses["right"]})
    for name in ("HF_LEROBOT_HOME", "HF_HOME", "XDG_CACHE_HOME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HF_LEROBOT_CALIBRATION", str(tmp_path / "calibration"))
    folder = tmp_path / "calibration" / "robots" / "xlerobot"
    folder.mkdir(parents=True)
    (folder / "xlerobot_omni.json").write_text(json.dumps(fake_lerobot.xlerobot_calibration()), encoding="utf-8")

    def make(settings: dict[str, Any]) -> XLeRobotAdapter:
        return XLeRobotAdapter(**{**settings, "on_exit": "hold"})

    return recorder, make


def _board(beside: tuple[int, ...]) -> Any:
    """A board's probe: the arm's six servos and ``beside`` them."""
    from monorobot.detect import so101

    def probe(port: str) -> so101.ProbeResult:
        return so101.probe(port, open_serial=lambda *_: FakeFeetechPort({**follower(), **{i: FakeServo() for i in
                                                                                           beside}}))
    return probe


def _probe(by_port: dict[str, tuple[int, ...]]) -> Any:
    return lambda port: _board(by_port[port])(port)


def test_the_checklist_passes_on_the_stand_in_and_moves_only_once_the_wheels_are_up(stand_in: Any) -> None:
    recorder, make = stand_in
    person = _Person(recorder)
    probe = _probe({PORTS["left_port"]: (7, 8), PORTS["right_port"]: (7, 8, 9)})
    report = check.Checklist(dict(PORTS), make, probe=probe, ask=person, say=lambda line: None).run()
    names = [step["name"] for step in report["steps"]]
    assert names == ["ready", "read boards", "connect", "forward", "stop the wheels", "wrist roll left",
                     "wrist roll right", "stop both arms", "head held", "app end"]
    assert report["verdict"] == "passed", report["steps"]
    steps = {step["name"]: step for step in report["steps"]}
    assert steps["forward"]["saw"] == "forward is the side with: the head's side"
    assert person.lifted_at is not None and person.first_go_at is not None
    assert person.lifted_at <= person.first_go_at
    assert not [s for s in recorder.sent[:person.first_go_at] if s.moves], "something moved before the first answer"
    assert not recorder.sent[:person.lifted_at], "a board was opened before the wheels were off the ground"


def test_swapped_cables_fail_the_board_step_and_say_so(stand_in: Any) -> None:
    recorder, make = stand_in
    person = _Person(recorder)
    probe = _probe({PORTS["left_port"]: (7, 8, 9), PORTS["right_port"]: (7, 8)})
    report = check.Checklist(dict(PORTS), make, probe=probe, ask=person, say=lambda line: None).run()
    step = next(step for step in report["steps"] if step["name"] == "read boards")
    assert step["result"] == "FAIL" and "the cables are swapped" in step["saw"]
    assert report["verdict"] == "failed"


@pytest.mark.parametrize(("go", "skipped"), [
    (("s",), ["connect"]),
    (("", "s"), ["forward", "stop the wheels", "wrist roll left", "wrist roll right", "stop both arms", "app end"]),
])
def test_a_skipped_step_moves_nothing_and_the_run_is_incomplete(
        stand_in: Any, go: tuple[str, ...], skipped: list[str]) -> None:
    recorder, make = stand_in
    person = _Person(recorder, go=go)          # y to each yes/no question, Enter once the wheels are up
    probe = _probe({PORTS["left_port"]: (7, 8), PORTS["right_port"]: (7, 8, 9)})
    report = check.Checklist(dict(PORTS), make, probe=probe, ask=person, say=lambda line: None).run()
    results = {step["name"]: step["result"] for step in report["steps"]}
    assert report["verdict"] == "incomplete", report["steps"]
    assert [name for name, result in results.items() if result == "SKIP"] == skipped
    assert "FAIL" not in results.values()
    first_skip = person.prompts[len(go) - 1]           # the last of go is the first step skipped
    assert recorder.motion_since(first_skip) == [], "a skipped step moved"
    if skipped == ["connect"]:
        assert recorder.sent == [], "a board was opened, though the connect was skipped"


def test_the_checklist_says_the_wheels_keep_their_last_speed_and_the_arms_need_the_power_station(
        stand_in: Any) -> None:
    recorder, make = stand_in
    said: list[str] = []
    check.Checklist(dict(PORTS), make, ask=_Person(recorder, answer="n"), say=said.append).run()
    assert any("Preview: not yet run on a real robot." in line for line in said)
    assert any("the wheels keep their last speed" in line and check.POWER_WORDS in line for line in said)


def test_no_port_is_guessed(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        check.main(["--left-port", "/dev/a"])
    with pytest.raises(SystemExit):
        check.main([])
    assert "no port is ever guessed" in capsys.readouterr().err

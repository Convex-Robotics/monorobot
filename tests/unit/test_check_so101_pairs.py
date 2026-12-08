"""``scripts/check_so101_pairs.py`` on the LeRobot stand-in: nothing moves before the person has answered."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from monorobot.hal.adapters.hf_so101 import LeKiwiAdapter, SO101BimanualAdapter, SO101BimanualLeaderAdapter
from tests.robots import fake_lerobot
from tests.robots.record import Recorder

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "check_so101_pairs.py"
PORTS = {"left_port": "/dev/fake-so-left", "right_port": "/dev/fake-so-right"}
LEADER_PORTS = {"left_port": "/dev/fake-leader-left", "right_port": "/dev/fake-leader-right"}


def _load() -> Any:
    spec = importlib.util.spec_from_file_location("check_so101_pairs", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module          # its dataclasses look their module up there
    spec.loader.exec_module(module)
    return module


check = _load()


class _Person:
    """Answers every question with ``answer`` (Enter goes, y says yes), and notes when the first one came."""

    def __init__(self, recorder: Recorder, answer: str = "y") -> None:
        self.recorder = recorder
        self.answer = answer
        self.asked: list[str] = []
        self.first_go_at: int | None = None

    def __call__(self, question: str) -> str:
        self.asked.append(question)
        if question.startswith("\n>>>") and self.first_go_at is None:
            self.first_go_at = self.recorder.mark()
        if "Which side" in question:
            return "the front camera's side"
        return self.answer


@pytest.fixture
def stand_in(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    recorder = Recorder(fake_lerobot.moves)
    ports = [*PORTS.values(), *LEADER_PORTS.values()]
    arms = {port: fake_lerobot.new_arm(recorder) for port in ports}
    kiwi = fake_lerobot.new_kiwi(recorder)
    fake_lerobot.install(monkeypatch, arms[ports[0]], by_port=arms, kiwi=kiwi)
    for name in ("HF_LEROBOT_HOME", "HF_HOME", "XDG_CACHE_HOME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HF_LEROBOT_CALIBRATION", str(tmp_path / "calibration"))
    folder = tmp_path / "calibration" / "robots" / "lekiwi"
    folder.mkdir(parents=True)
    (folder / "lerobot_lekiwi.json").write_text(json.dumps(fake_lerobot.kiwi_calibration()), encoding="utf-8")
    calibration = tmp_path / "arm.json"
    calibration.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(check, "TELEOP_S", 0.3)

    def make(slug: str, settings: dict[str, Any]) -> Any:
        if slug == "lerobot_lekiwi":
            return LeKiwiAdapter(**settings, on_exit="hold")
        cls = SO101BimanualAdapter if slug == "hf_so101_bimanual" else SO101BimanualLeaderAdapter
        return cls(**settings, on_exit="hold", left_calibration_path=str(calibration),
                   right_calibration_path=str(calibration))

    return recorder, make


def test_the_pair_checklist_passes_on_the_stand_in_and_moves_only_once_asked(stand_in: Any) -> None:
    recorder, make = stand_in
    person = _Person(recorder)
    report = check.Checklist("hf_so101_bimanual", dict(PORTS), make, leader_settings=dict(LEADER_PORTS),
                             ask=person, say=lambda line: None).run()
    names = [step["name"] for step in report["steps"]]
    assert names == ["ready", "read motors", "connect", "wrist roll left", "wrist roll right", "stop both", "teleop",
                     "app end"]
    assert [s["result"] for s in report["steps"]] == ["PASS", "SKIP", *["PASS"] * 6]
    assert report["verdict"] == "incomplete"           # no probe was given, so the motors were not read
    assert person.first_go_at is not None
    assert not [s for s in recorder.sent[:person.first_go_at] if s.moves], "something moved before the first answer"


def test_a_skipped_step_moves_nothing_and_the_run_is_incomplete(stand_in: Any) -> None:
    recorder, make = stand_in
    person = _Person(recorder, answer="s")
    report = check.Checklist("hf_so101_bimanual", dict(PORTS), make, ask=person, say=lambda line: None).run()
    assert report["verdict"] in ("failed", "incomplete")
    assert not [s for s in recorder.sent if s.moves]


def test_the_lekiwi_checklist_records_which_side_is_forward(stand_in: Any) -> None:
    recorder, make = stand_in
    person = _Person(recorder)
    report = check.Checklist("lerobot_lekiwi", {"port": "/dev/fake-lekiwi"}, make, ask=person,
                             say=lambda line: None).run()
    steps = {step["name"]: step for step in report["steps"]}
    assert steps["forward"]["saw"] == "forward is the side with: the front camera's side"
    assert all(steps[name]["result"] == "PASS" for name in ("connect", "forward", "stop the wheels",
                                                            "wrist roll arm", "stop the arm", "app end"))
    assert any("wheels are off the ground" in question for question in person.asked)


def test_no_port_is_guessed(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        check.main(["--slug", "hf_so101_bimanual", "--left-port", "/dev/a"])
    with pytest.raises(SystemExit):
        check.main(["--slug", "lerobot_lekiwi"])
    assert "no port is ever guessed" in capsys.readouterr().err

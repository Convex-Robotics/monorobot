"""The Panda's first owner's checklist (``check_franka.py --model panda``) against the stand-in for panda-python
1.1.1: nothing moves before a yes, the error recovery is never run unasked, and the report says what each step
saw."""

from __future__ import annotations

import importlib.util
import io
import json
import math
import sys
from pathlib import Path
from typing import Any

import pytest

from monorobot.hal.adapters.franka import panda
from tests.robots import fake_panda
from tests.robots.fake_panda import FakePanda
from tests.robots.fake_sdk import install_modules
from tests.robots.record import Recorder

pytestmark = [pytest.mark.unit, pytest.mark.timeout(90)]

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_franka.py"
SETTINGS = {"host": "172.16.0.2", "realtime": "ignore", "dynamics": 0.3}


def _load():
    spec = importlib.util.spec_from_file_location("check_franka_panda_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_franka_panda_script"] = module
    spec.loader.exec_module(module)
    return module


check_franka = _load()


@pytest.fixture
def arm(monkeypatch: pytest.MonkeyPatch) -> FakePanda:
    found = FakePanda(Recorder(fake_panda.moves), speedup=3.0)
    install_modules(monkeypatch, fake_panda.modules(found))
    monkeypatch.setattr(panda, "_system", lambda: "Linux")
    monkeypatch.setattr(panda, "_machine", lambda: "x86_64")
    return found


def _answers(*words: str):
    queue = list(words)
    asked: list[str] = []

    def ask(question: str) -> str:
        asked.append(question)
        return queue.pop(0) if queue else "no"

    return ask, asked


def _checklist(ask: Any, said: list[str] | None = None) -> Any:
    return check_franka.PandaChecklist(dict(SETTINGS), ask=ask, say=(said.append if said is not None else
                                                                     lambda _: None),
                                       realtime=lambda: (True, "yes (PREEMPT_RT)"))


def test_no_to_the_first_question_does_nothing(arm: FakePanda) -> None:
    ask, asked = _answers("no")
    checklist = _checklist(ask)
    assert checklist.run() == 1
    assert arm.recorder.sent == []
    assert "Activate FCI" in asked[0] and "press Enter" in asked[0]
    assert [s.result for s in checklist.steps] == ["FAIL"]


def test_enter_goes_on_and_only_reads_until_a_move_is_asked_for(arm: FakePanda) -> None:
    said: list[str] = []
    ask, _asked = _answers("")                       # Enter, then "no" to every move
    checklist = _checklist(ask, said)
    checklist.run()
    arm.recorder.assert_still_since(0)
    assert any("Real-time kernel: yes" in line for line in said)
    results = {(s.number, s.name): s.result for s in checklist.steps}
    assert results[(1, "connect")] == "PASS" and results[(2, "joints")] == "PASS"
    assert results[(3, "errors")] == "SKIP" and results[(4, "turn joint 7")] == "SKIP"
    assert results[(5, "stop")] == "SKIP" and results[(6, "gripper")] == "SKIP"
    assert checklist.info["robot server version"] == "5" and checklist.info["robot mode"] == "Idle"


def test_a_full_run_on_the_stand_in_passes_and_writes_its_report(arm: FakePanda, tmp_path: Path) -> None:
    ask, _asked = _answers("", "yes", "yes", "yes", "yes")
    checklist = _checklist(ask)
    assert checklist.run() == 0, [(s.name, s.result, s.saw) for s in checklist.steps]
    turns = [s for s in arm.recorder.sent if s.what == "move_to_joint_position"]
    first = turns[0]
    assert first.kwargs["speed_factor"] == pytest.approx(0.1 * SETTINGS["dynamics"])
    assert abs(first.args[0][6] - fake_panda.START_Q[6]) == pytest.approx(math.radians(5.0))
    report = checklist.report()
    assert report["robot"] == "franka_panda"
    assert "host" not in report["settings"]
    json.dumps(report)


def test_a_robot_system_of_another_version_fails_the_connect_step(arm: FakePanda) -> None:
    arm.server_version = 4
    ask, _asked = _answers("")
    checklist = _checklist(ask)
    assert checklist.run() == 1
    arm.recorder.assert_still_since(0)
    assert [(s.number, s.result) for s in checklist.steps] == [(0, "PASS"), (1, "FAIL")]


@pytest.mark.parametrize("mode", ["Reflex", "Other", "UserStopped"])
def test_an_arm_not_idle_is_offered_a_recovery_and_never_given_one_unasked(arm: FakePanda, mode: str) -> None:
    arm.mode = mode
    ask, asked = _answers("", "no")
    checklist = _checklist(ask)
    checklist.run()
    assert [s for s in arm.recorder.sent if s.what == "automatic_error_recovery"] == []
    arm.recorder.assert_still_since(0)
    assert any("error recovery" in question for question in asked)
    results = {(s.number, s.name): s.result for s in checklist.steps}
    assert results[(3, "errors")] == "SKIP" and (4, "turn joint 7") not in results


def test_a_recovery_asked_for_is_run_once(arm: FakePanda) -> None:
    arm.mode, arm.errors = "Reflex", ["cartesian_reflex"]
    ask, _asked = _answers("", "yes")
    checklist = _checklist(ask)
    checklist.run()
    assert len([s for s in arm.recorder.sent if s.what == "automatic_error_recovery"]) == 1
    assert {(s.number, s.name): s.result for s in checklist.steps}[(3, "errors")] == "PASS"


def test_the_kernel_check_reads_the_kernel(tmp_path: Path) -> None:
    flag = tmp_path / "realtime"
    flag.write_text("1\n", encoding="utf-8")
    assert check_franka.realtime_kernel(flag, "#1 SMP")[0] is True
    assert check_franka.realtime_kernel(tmp_path / "missing", "#1 SMP PREEMPT_RT")[0] is True
    found, words = check_franka.realtime_kernel(tmp_path / "missing", "#1 SMP PREEMPT_DYNAMIC")
    assert found is False and "not real-time" in words


def test_the_model_switch_picks_the_panda(arm: FakePanda, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "stdin", io.StringIO("no\n"))
    report = tmp_path / "report.json"
    assert check_franka.main(["--model", "panda", "--host", "172.16.0.2", "--report", str(report)]) == 1
    assert json.loads(report.read_text(encoding="utf-8"))["robot"] == "franka_panda"
    arm.recorder.assert_still_since(0)

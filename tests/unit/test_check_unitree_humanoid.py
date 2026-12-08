"""The Unitree G1 and R1 first owner's checklist on the fake SDK: nothing moves before a yes, nothing is ever damped
or changes the robot's state machine, and the report says what each step saw."""

from __future__ import annotations

import importlib.util
import json
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.robots.fake_unitree_humanoid import FakeUnitreeHumanoid, limp, quick

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_unitree_humanoid.py"


def _load():
    spec = importlib.util.spec_from_file_location("check_unitree_humanoid", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_unitree_humanoid"] = module
    spec.loader.exec_module(module)
    return module


check = _load()


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def _fake(monkeypatch: pytest.MonkeyPatch, robot: str = "g1", mode_machine: int = 5,
          fsm_id: int = 500) -> FakeUnitreeHumanoid:
    found = FakeUnitreeHumanoid(robot=robot, mode_machine=mode_machine, fsm_id=fsm_id).install(monkeypatch)
    quick(monkeypatch)
    return found


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeUnitreeHumanoid]:
    found = _fake(monkeypatch)
    yield found
    found.release()


def _checklist(*words: str, slug: str = "unitree_g1_29dof", release: bool = False, clock: _Clock | None = None):
    queue = list(words)
    asked: list[str] = []
    said: list[str] = []
    clock = clock or _Clock()

    def ask(question: str) -> str:
        asked.append(question)
        answer = queue.pop(0) if queue else "no"
        if question.startswith("Press Enter"):
            clock.now += 3.5
        return answer

    found = check.Checklist(slug, {"host": "127.0.0.1"}, release=release, ask=ask, say=said.append,
                            sleep=clock.sleep, clock=clock, state_wait=0.2)
    return found, asked, said


def _nothing_limp(fake: FakeUnitreeHumanoid) -> None:
    assert fake.forbidden == []
    assert not [s for s in fake.recorder.sent if limp(s.channel, s.what, s.args, s.kwargs)]


def test_with_every_answer_no_nothing_moves(fake: FakeUnitreeHumanoid) -> None:
    checklist, asked, said = _checklist()
    assert checklist.run() == 0
    fake.recorder.assert_still_since(0)
    _nothing_limp(fake)
    assert asked[0].startswith("The robot will walk 0.1 m/s forward for 1 s. It must be on its gantry or have 2 m "
                               "clear, and someone must hold the maker's remote. Go?")
    assert check.REMOTE in said
    assert "mode_machine 5, FSM 500 (started)" in checklist.report()["steps"][2]["saw"]


def test_the_walk_is_one_tick_then_the_driver_s_stop(fake: FakeUnitreeHumanoid) -> None:
    checklist, _, _ = _checklist("yes", "yes")
    assert checklist.run() == 0
    loco = [args for what, args in fake.calls("sdk:loco") if what == "SetVelocity"]
    assert loco == [(0.1, 0.0, 0.0, 1.0)]
    assert ("SetVelocity", (0.0, 0.0, 0.0, 1.0)) in fake.calls("sdk:stop")
    assert checklist.report()["humanoid"]["walked at (m/s)"] == 0.1
    _nothing_limp(fake)


def test_when_nothing_moved_it_offers_a_faster_walk(fake: FakeUnitreeHumanoid) -> None:
    checklist, asked, _ = _checklist("yes", "no", "yes", "yes")
    assert checklist.run() == 0
    loco = [args[0] for what, args in fake.calls("sdk:loco") if what == "SetVelocity"]
    assert loco == [0.1, 0.2]
    assert "walks only from about 0.2 m/s" in asked[2]


def test_the_gestures_are_asked_one_by_one_timed_and_released(fake: FakeUnitreeHumanoid) -> None:
    checklist, asked, _ = _checklist("no", "yes", "", "yes", "", "")
    assert checklist.run() == 0
    assert ("SetTaskId", (0,)) in fake.calls("sdk:loco")
    assert [args for what, args in fake.calls("sdk:arm") if what == "ExecuteAction"] == [(15,), (99,)]
    assert checklist.times == {"wave": 3.5, "hands_up": 3.5, "release": 3.5}
    assert checklist.report()["humanoid"]["gesture times (s)"] == {"wave": 3.5, "hands_up": 3.5, "release": 3.5}
    assert "The robot will raise both hands, then lower them. Go?" in asked[3]
    _nothing_limp(fake)


def test_hands_up_is_checked_on_the_arm_action_state(fake: FakeUnitreeHumanoid) -> None:
    checklist, _, said = _checklist("no", "no", "yes", "", "")
    assert checklist.run() == 0
    humanoid = checklist.report()["humanoid"]
    assert humanoid["arm action state during hands_up"]["id"] == 15
    assert "request forms" not in humanoid
    assert any("showed hands_up (id 15): the arms moved" in line for line in said)


@pytest.mark.parametrize("silent", [False, True])
def test_arms_that_did_not_move_are_said_with_both_request_forms(fake: FakeUnitreeHumanoid, silent: bool) -> None:
    fake.arm_takes_ids = False
    fake.arm_state_silent = silent
    checklist, _, said = _checklist("no", "no", "yes", "", "")
    assert checklist.run() == 1
    report = checklist.report()
    assert report["humanoid"]["request forms"] == {"python sdk (sent)": '{"data": 15}', "c++ sdk": '{"action_id": 15}'}
    (step,) = [step for step in report["steps"] if step["step"] == 4]
    assert step["result"] == "FAIL"
    line = next(line for line in said if line.startswith("The arms did not move for hands_up"))
    assert '{"data": 15}' in line and '{"action_id": 15}' in line
    assert ("nothing came on rt/arm/action/state" in line) is silent
    assert [args for what, args in fake.calls("sdk:arm") if what == "ExecuteAction"] == [(15,), (99,)]
    _nothing_limp(fake)


def test_the_taught_motions_are_listed_and_one_is_played_after_a_yes(fake: FakeUnitreeHumanoid) -> None:
    fake.action_list = ["bow", "dance"]
    checklist, asked, _ = _checklist("no", "no", "no", "yes", "yes")
    assert checklist.run() == 0
    report = checklist.report()
    assert report["humanoid"]["taught motions"] == ["bow", "dance"]
    assert "It will play 'bow', which you taught it" in asked[3]
    (step,) = [step for step in report["steps"] if step["step"] == 5]
    assert step["result"] == "PASS"
    sent = [args for what, args in fake.calls("sdk:arm") if what == "_Call" and args[0] == 7108]
    assert sent == [(7108, '{"action_name": "bow"}')]
    _nothing_limp(fake)


def test_without_a_yes_no_taught_motion_is_played(fake: FakeUnitreeHumanoid) -> None:
    fake.action_list = ["bow"]
    checklist, _, _ = _checklist()
    assert checklist.run() == 0
    fake.recorder.assert_still_since(0)
    (step,) = [step for step in checklist.report()["steps"] if step["step"] == 5]
    assert step["result"] == "SKIP"


def test_the_23_joint_g1_prints_the_slots_that_moved(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _fake(monkeypatch, mode_machine=4)
    real = fake.answer_call

    def hands_up(channel: str, name: str, args: tuple) -> object:
        if name == "ExecuteAction" and args == (15,):
            fake.low_state.motor_state[16].q = 1.2
        return real(channel, name, args)

    monkeypatch.setattr(fake, "answer_call", hands_up)
    checklist, _, said = _checklist("no", "no", "yes", "", "", slug="unitree_g1_23dof")
    assert checklist.run() == 0
    assert checklist.report()["humanoid"]["slots that moved during hands_up"] == [16]
    assert any("say which joints moved" in line for line in said)
    fake.release()


def test_the_r1_plays_only_the_wave(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _fake(monkeypatch, robot="r1", mode_machine=0, fsm_id=811)
    checklist, asked, _ = _checklist("no", "yes", "", slug="unitree_r1")
    assert checklist.run() == 0
    assert not any("raise both hands" in question for question in asked)
    assert "sdk:arm" not in {s.channel for s in fake.recorder.sent}
    fake.release()


def test_release_asks_then_lowers_the_arms_and_stops_there(fake: FakeUnitreeHumanoid) -> None:
    checklist, asked, _ = _checklist("yes", release=True)
    assert checklist.run() == 0
    assert asked == ["The arms will move down from the gesture they hold. Clear the space around them. Go? [yes/no] "]
    assert [args for what, args in fake.calls("sdk:arm") if what == "ExecuteAction"] == [(99,)]
    assert [args for what, args in fake.calls("sdk:loco") if what == "SetVelocity"] == []
    assert checklist.report()["steps"][3]["saw"] == "the release done"


def test_release_without_a_yes_sends_nothing(fake: FakeUnitreeHumanoid) -> None:
    checklist, _, _ = _checklist(release=True)
    assert checklist.run() == 0
    fake.recorder.assert_still_since(0)


def test_release_is_for_the_g1_only(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _fake(monkeypatch, robot="r1", mode_machine=0, fsm_id=811)
    checklist, asked, _ = _checklist("yes", slug="unitree_r1", release=True)
    assert checklist.run() == 1
    assert asked == []
    fake.recorder.assert_still_since(0)
    fake.release()


def test_the_wrong_slug_is_refused_before_anything_is_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _fake(monkeypatch, mode_machine=4)
    checklist, asked, _ = _checklist("yes", "yes")
    assert checklist.run() == 1
    assert asked == []
    saw = checklist.report()["steps"][2]["saw"]
    assert "this is a G1 with 23 joints: use the type G1 EDU 23-DoF" in saw
    fake.recorder.assert_still_since(0)
    fake.release()


def test_nothing_from_the_robot_says_so(fake: FakeUnitreeHumanoid, monkeypatch: pytest.MonkeyPatch) -> None:
    fake.silent = True
    monkeypatch.setattr(check.platform, "system", lambda: "Darwin")
    checklist, asked, _ = _checklist("yes")
    assert checklist.run() == 1
    assert asked == []
    assert "Local Network" in checklist.report()["steps"][2]["saw"]


def test_a_robot_that_does_not_walk_there_fails_the_walk_and_sends_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _fake(monkeypatch, fsm_id=1)
    checklist, _, _ = _checklist("yes")
    assert checklist.run() == 1
    assert "start its walking control with the maker's remote" in checklist.report()["steps"][2]["saw"]
    fake.recorder.assert_still_since(0)
    fake.release()


def test_no_gesture_is_played_where_the_driver_plays_none(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _fake(monkeypatch, fsm_id=3)
    checklist, asked, _ = _checklist("no", "yes", "", "yes", "", "")
    assert checklist.run() == 0
    fake.recorder.assert_still_since(0)
    assert not any("wave one hand" in question or "raise both hands" in question for question in asked)
    (step,) = [step for step in checklist.report()["steps"] if step["step"] == 4]
    assert step["result"] == "SKIP"
    assert "FSM 3 (sitting)" in step["saw"] and "nothing was sent" in step["saw"]
    fake.release()


def test_the_r1_s_state_is_said_in_its_own_words(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _fake(monkeypatch, robot="r1", mode_machine=0, fsm_id=702)
    checklist, _, _ = _checklist(slug="unitree_r1")
    assert checklist.run() == 0
    assert "FSM 702 (stand to lie)" in checklist.report()["steps"][2]["saw"]
    fake.release()


def test_main_writes_the_report(fake: FakeUnitreeHumanoid, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr("builtins.input", lambda question: "no")
    monkeypatch.setattr(check, "STATE_WAIT_S", 0.2)
    report = tmp_path / "report.json"
    assert check.main(["--slug", "unitree_g1_29dof", "--host", "127.0.0.1", "--report", str(report)]) == 0
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["robot"] == "unitree_g1_29dof" and data["steps"][0]["check"] == "versions"
    fake.recorder.assert_still_since(0)

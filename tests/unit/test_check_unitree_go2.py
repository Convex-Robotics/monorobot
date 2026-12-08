"""The Unitree Go2 first owner's checklist on the fake SDK: nothing moves before a yes, no trick is ever sent, and the
report says what each step saw."""

from __future__ import annotations

import importlib.util
import json
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.robots.fake_unitree import FakeUnitree, quick_connect

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_unitree_go2.py"
TRICKS = {"Hello", "Stretch", "Heart", "Dance1", "Dance2", "Sit", "Scrape", "Pose", "ClassicWalk", "FreeAvoid",
          "FrontFlip", "BackFlip", "LeftFlip", "FrontJump", "FrontPounce", "HandStand", "WalkUpright"}


def _load():
    spec = importlib.util.spec_from_file_location("check_unitree_go2", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_unitree_go2"] = module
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


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeUnitree]:
    from monorobot.hal.adapters.unitree_go2 import adapter

    found = FakeUnitree().install(monkeypatch)
    quick_connect(monkeypatch)
    monkeypatch.setattr(adapter, "_sleep", lambda seconds: None)
    yield found
    found.release()


def _answers(*words: str):
    queue = list(words)
    asked: list[str] = []

    def ask(question: str) -> str:
        asked.append(question)
        return queue.pop(0) if queue else "no"

    return ask, asked


def _checklist(*words: str, slug: str = "unitree_go2"):
    ask, asked = _answers(*words)
    clock = _Clock()
    said: list[str] = []
    found = check.Checklist(slug, {"host": "127.0.0.1", "connect_retries": 1}, ask=ask, say=said.append,
                            sleep=clock.sleep, clock=clock)
    return found, asked, said


def test_with_every_answer_no_nothing_moves(fake: FakeUnitree) -> None:
    checklist, asked, _ = _checklist()
    assert checklist.run() == 0
    fake.recorder.assert_still_since(0)
    assert "Damp" not in fake.sent()
    assert [s.result for s in checklist.steps] == ["PASS", "PASS", "PASS", "SKIP", "SKIP", "SKIP", "SKIP"]
    assert len(asked) == 4
    assert "Clear 2 m around it, hold the maker's remote. Go?" in asked[0]


def test_the_first_steps_say_the_versions_the_route_and_the_state(fake: FakeUnitree) -> None:
    fake.set_joints([0.1] * 12)
    checklist, _, _ = _checklist()
    checklist.run()
    report = checklist.report()
    assert report["dog"]["sdk commit"] == "814556d15970dd2ecf1c9984e845ca02ab07e206"
    assert report["dog"]["this computer"] == "127.0.0.1"
    assert report["dog"]["battery"] == 87.0 and report["dog"]["joints"] == [5.7] * 12
    assert "mode 1" in report["dog"]["state"]


def test_nothing_from_the_robot_on_a_mac_says_to_allow_local_network(fake: FakeUnitree,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    import platform

    fake.silent = True
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    checklist, asked, _ = _checklist("yes", "yes", "yes")
    assert checklist.run() == 1
    (last,) = [s for s in checklist.steps if s.number == 2]
    assert last.result == "FAIL"
    assert "System Settings, Privacy and Security, Local Network" in last.saw
    assert asked == []
    fake.recorder.assert_still_since(0)


def test_one_move_then_nothing_is_timed_and_followed_by_stop_move(fake: FakeUnitree) -> None:
    checklist, _, _ = _checklist("yes")
    checklist.run()
    sent = fake.sent()
    assert sent[:3] == ["RecoveryStand", "Move", "StopMove"]
    (step,) = [s for s in checklist.steps if s.number == 3]
    # The fake keeps walking after one Move, so the checklist waits its limit, then stops it.
    assert step.result == "PASS" and "still walked 3 s after the one Move" in step.saw


def test_the_checklist_s_clients_have_the_driver_s_timeouts(fake: FakeUnitree) -> None:
    from monorobot.hal.adapters.unitree_go2 import adapter

    checklist, _, _ = _checklist()
    checklist.run()
    # The checklist's two clients come after the driver's: the stand waits as long as the driver's would.
    assert fake.timeouts[-2:] == [adapter.MOTION_TIMEOUT_S, adapter.STOP_TIMEOUT_S]


def test_a_stand_that_does_not_answer_in_time_still_counts(fake: FakeUnitree) -> None:
    fake.codes["RecoveryStand"] = 3104
    checklist, _, _ = _checklist("yes")
    checklist.run()
    (step,) = [s for s in checklist.steps if s.number == 3]
    assert step.result == "PASS"
    assert fake.sent()[:3] == ["RecoveryStand", "Move", "StopMove"]


def test_a_refused_stand_sends_no_move(fake: FakeUnitree) -> None:
    fake.codes["RecoveryStand"] = 3203
    checklist, _, _ = _checklist("yes")
    checklist.run()
    (step,) = [s for s in checklist.steps if s.number == 3]
    assert step.result == "FAIL" and "RecoveryStand returned 3203, so no Move was sent" in step.saw
    assert "Move" not in fake.sent()


def test_a_dog_that_stops_on_its_own_is_timed(fake: FakeUnitree) -> None:
    checklist, _, _ = _checklist("yes")
    real = fake.answer

    def answer(name: str, args: tuple):
        code = real(name, args)
        if name == "Move":
            fake.set_speed(0.0)          # this dog stops at once when the Moves stop
        return code

    fake.answer = answer
    checklist.run()
    (step,) = [s for s in checklist.steps if s.number == 3]
    assert "reported zero speed 0.30 s after the one Move" in step.saw
    assert checklist.report()["dog"]["stops on its own after one Move (s)"] == pytest.approx(0.3)


def test_the_driver_stop_says_whether_it_damped(fake: FakeUnitree) -> None:
    checklist, _, _ = _checklist("no", "yes")
    checklist.run()
    (step,) = [s for s in checklist.steps if s.number == 4]
    assert step.result == "PASS" and "it did not damp" in step.saw
    fake.codes["StopMove"] = 3104
    again, _, _ = _checklist("no", "yes", "no", "yes")
    again.run()
    (step,) = [s for s in again.steps if s.number == 4]
    assert "it damped" in step.saw
    (end,) = [s for s in again.steps if s.number == 6]
    assert end.result == "PASS"


def test_the_damp_is_asked_and_the_end_then_closes(fake: FakeUnitree) -> None:
    checklist, _, _ = _checklist("no", "no", "yes")
    assert checklist.run() == 0
    assert fake.sent() == ["Damp", "Damp"]          # step 5, then the close
    assert [s.result for s in checklist.steps][-2:] == ["PASS", "PASS"]


def test_no_trick_is_ever_sent(fake: FakeUnitree) -> None:
    checklist, _, _ = _checklist("yes", "yes", "yes")
    checklist.run()
    assert not set(fake.sent()) & TRICKS


def test_main_writes_a_report(fake: FakeUnitree, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import io

    monkeypatch.setattr(sys, "stdin", io.StringIO("no\n" * 10))
    report = tmp_path / "check.json"
    assert check.main(["--slug", "unitree_go2w", "--host", "127.0.0.1", "--report", str(report)]) == 0
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["robot"] == "unitree_go2w" and [s["step"] for s in data["steps"]] == [0, 1, 2, 3, 4, 5, 6]

"""``scripts/check_so100.py``, the first owner's checklist, run on the LeRobot stand-in with scripted answers.

What it must never do: move the arm before the person has answered, or move it at all once the readings say the
arm's zero is not the driver's.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from monorobot.hal.adapters.hf_so101.follower import ARM_MOTOR_NAMES
from monorobot.hal.adapters.hf_so101.so100 import JOINT_LIMITS_DEG, SO100FollowerAdapter, SO100LeaderAdapter
from tests.robots import fake_lerobot
from tests.robots.urdf_chain import UrdfChain

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "check_so100.py"
DERIVED = REPO / "monorobot" / "hal" / "adapters" / "hf_so101" / "urdf" / "so100_middle_zero.urdf"


def _load() -> Any:
    spec = importlib.util.spec_from_file_location("check_so100", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module          # its dataclasses look their module up there
    spec.loader.exec_module(module)
    return module


check = _load()


class _Person:
    """Answers each question; every question asked is kept, with how many motions came before it."""

    def __init__(self, arm: fake_lerobot.FakeArm, go: str = "", yes: str = "y", first: str = "y",
                 connect: str | None = None) -> None:
        self.arm, self.go, self.yes, self.first, self.connect = arm, go, yes, first, connect
        self.asked: list[tuple[str, int]] = []

    def motions(self) -> int:
        return len([s for s in self.arm.recorder.sent if s.moves])  # type: ignore[attr-defined]

    def __call__(self, question: str) -> str:
        self.asked.append((question, self.motions()))
        if len(self.asked) == 1:
            return self.first
        if self.connect is not None and "Step 1:" in question:
            return self.connect
        return self.go if "[Enter to go" in question else self.yes


@pytest.fixture
def arm(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[fake_lerobot.FakeArm]:
    found = fake_lerobot.new_arm()
    fake_lerobot.install(monkeypatch, found, kinematics=False)
    for name in ("HF_LEROBOT_HOME", "HF_HOME", "XDG_CACHE_HOME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HF_LEROBOT_CALIBRATION", str(tmp_path / "calibration"))
    _calibration(tmp_path / "arm.json", WIDE)
    yield found


# Each arm joint's recorded stops at +/-125 degrees (wrist_roll a full turn): past every limit and the rest pose.
WIDE = {"shoulder_pan": (625, 3469), "shoulder_lift": (625, 3469), "elbow_flex": (625, 3469),
        "wrist_flex": (625, 3469), "wrist_roll": (0, 4095), "gripper": (2028, 3512)}


def _calibration(path: Path, ranges: dict[str, tuple[int, int]]) -> None:
    """A LeRobot calibration file with these recorded ranges, in encoder steps."""
    path.write_text(json.dumps({
        name: {"id": i + 1, "drive_mode": 0, "homing_offset": 0, "range_min": lo, "range_max": hi}
        for i, (name, (lo, hi)) in enumerate(ranges.items())
    }), encoding="utf-8")


class _Probe:
    """The read-only probe's answer; keeps the type it was asked as."""

    def __init__(self, ok: bool | None, type: str | None, role: str | None = None) -> None:  # noqa: A002
        self.ok, self.type, self.role = ok, type, role
        self.asked: list[str] = []

    def __call__(self, port: str, slug: str) -> _Probe:
        self.asked.append(slug)
        return self

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "type": self.type, "role": self.role, "reason": None if self.ok else "no_answer"}


def _checklist(arm, tmp_path: Path, person: _Person, *, leader: bool = False) -> Any:
    cls = SO100LeaderAdapter if leader else SO100FollowerAdapter
    settings = {"port": "/dev/fake", "robot_id": "first_owner", "calibration_path": str(tmp_path / "arm.json"),
                "on_exit": "hold"}
    chain = UrdfChain(DERIVED)

    def tip(joints):
        return chain.position("gripper_frame_link", dict(zip(ARM_MOTOR_NAMES, joints, strict=True)))

    return check.Checklist(leader=leader, settings=settings, ask=person, say=lambda line: None,
                           make_adapter=lambda: cls(**settings), probe=None, tip=tip)


def _results(checklist) -> dict[str, str]:
    return {f"{s.number} {s.name}": s.result for s in checklist.steps}


def test_a_no_at_the_start_opens_nothing(arm, tmp_path: Path) -> None:
    person = _Person(arm, first="n")
    checklist = _checklist(arm, tmp_path, person)
    checklist.run(JOINT_LIMITS_DEG, ARM_MOTOR_NAMES)
    assert _results(checklist) == {"0 ready": "FAIL"}
    assert arm.recorder.sent == []  # type: ignore[attr-defined]


def test_skipping_every_step_moves_nothing(arm, tmp_path: Path) -> None:
    person = _Person(arm, go="s")
    checklist = _checklist(arm, tmp_path, person)
    checklist.run(JOINT_LIMITS_DEG, ARM_MOTOR_NAMES)
    assert person.motions() == 0 and checklist.adapter is None
    assert _results(checklist) == {"0 ready": "PASS", "1 connect": "SKIP"}
    report = checklist.report()
    assert report["passed"] is False and report["result"] == "incomplete"
    assert report["not_done"] == ["1 connect", "step 2", "step 3", "step 4", "step 5", "step 6"]


def test_reads_with_every_move_skipped_are_incomplete_not_passed(arm, tmp_path: Path) -> None:
    answers = iter(["y", ""])                       # ready, connect; then every step is skipped

    def ask(question: str) -> str:
        return next(answers, "s" if "[Enter to go" in question else "y")

    checklist = _checklist(arm, tmp_path, _Person(arm))
    checklist.ask = ask
    checklist.run(JOINT_LIMITS_DEG, ARM_MOTOR_NAMES)
    assert "FAIL" not in _results(checklist).values()
    report = checklist.report()
    assert report["passed"] is False and report["result"] == "incomplete"
    assert "4 a stop ends a move" in report["not_done"] and "5 gripper" in report["not_done"]
    assert "3 shoulder_pan turns as the driver says" in report["not_done"]


def test_the_reads_move_nothing_and_every_move_comes_after_its_question(arm, tmp_path: Path) -> None:
    person = _Person(arm)
    checklist = _checklist(arm, tmp_path, person)
    checklist.run(JOINT_LIMITS_DEG, ARM_MOTOR_NAMES)
    results = _results(checklist)
    assert all(result == "PASS" for result in results.values()), results
    first_move = next(i for i, (question, _) in enumerate(person.asked) if "Step 3, shoulder_pan" in question)
    assert all(motions == 0 for _, motions in person.asked[: first_move + 1])
    # Each "go" question of a moving step is answered before its motion: the count only rises after one.
    goes = [motions for question, motions in person.asked if "[Enter to go" in question]
    assert goes == sorted(goes)
    report = checklist.report()
    assert report["robot"] == "hf_so100_follower" and report["passed"] is True and report["result"] == "passed"
    assert report["stops_deg"]["shoulder_pan"] == pytest.approx([-125.0, 125.0], abs=0.1)
    assert {"number", "name", "result", "saw"} == set(report["steps"][0])
    json.dumps(report)


def test_stops_inside_a_limit_fail_the_end_stop_check(arm, tmp_path: Path) -> None:
    # shoulder_pan's recorded stops at +/-100 degrees: the driver's 110-degree limit goes past them.
    _calibration(tmp_path / "arm.json", {**WIDE, "shoulder_pan": (909, 3185)})
    checklist = _checklist(arm, tmp_path, _Person(arm, go="s", connect=""))
    checklist.run(JOINT_LIMITS_DEG, ARM_MOTOR_NAMES)
    step = next(s for s in checklist.steps if s.name == "end stops")
    assert step.result == "FAIL" and "shoulder_pan's limit" in step.saw
    assert checklist.report()["result"] == "failed"


def test_a_rest_pose_at_a_stop_fails_the_end_stop_check(arm, tmp_path: Path) -> None:
    # shoulder_lift's recorded stops at +/-99 degrees: the fold's -98 is not 2 degrees inside them.
    _calibration(tmp_path / "arm.json", {**WIDE, "shoulder_lift": (921, 3173)})
    checklist = _checklist(arm, tmp_path, _Person(arm, go="s", connect=""))
    checklist.run(JOINT_LIMITS_DEG, ARM_MOTOR_NAMES)
    step = next(s for s in checklist.steps if s.name == "end stops")
    assert step.result == "FAIL" and "shoulder_lift's rest pose" in step.saw


@pytest.mark.parametrize("answer", [_Probe(True, "hf_so100_leader", "leader"), _Probe(False, None),
                                    _Probe(None, None, "unsure")])
def test_a_probe_that_does_not_answer_as_a_follower_connects_nothing(arm, tmp_path: Path, answer) -> None:
    person = _Person(arm)
    asked = iter(["y", "", "n"])                   # ready, connect, not sure it is a follower

    def ask(question: str) -> str:
        person.asked.append((question, person.motions()))
        return next(asked, "s")

    checklist = _checklist(arm, tmp_path, person)
    checklist.probe, checklist.ask = answer, ask
    checklist.run(JOINT_LIMITS_DEG, ARM_MOTOR_NAMES)
    assert answer.asked == ["hf_so100_follower"]
    assert _results(checklist) == {"0 ready": "PASS", "1 connect": "FAIL"}
    assert checklist.adapter is None and arm.recorder.sent == []  # type: ignore[attr-defined]
    assert "Are you sure this is an SO-100 follower" in person.asked[-1][0]


def test_the_person_who_is_sure_can_connect_past_the_probe(arm, tmp_path: Path) -> None:
    answer = _Probe(None, None, "unsure")
    checklist = _checklist(arm, tmp_path, _Person(arm, go="s"))
    asked = iter(["y", "", "y"])

    checklist.probe, checklist.ask = answer, lambda question: next(asked, "s")
    checklist.run(JOINT_LIMITS_DEG, ARM_MOTOR_NAMES)
    assert _results(checklist)["1 connect"] == "PASS"


def test_the_leader_is_probed_as_a_leader(arm, tmp_path: Path) -> None:
    answer = _Probe(True, "hf_so100_leader", "leader")
    checklist = _checklist(arm, tmp_path, _Person(arm, go="s", connect=""), leader=True)
    checklist.probe = answer
    checklist.run(JOINT_LIMITS_DEG, ARM_MOTOR_NAMES)
    assert answer.asked == ["hf_so100_leader"]
    assert _results(checklist)["1 connect"] == "PASS"


def test_a_joint_far_past_its_limit_stops_every_move(arm, tmp_path: Path) -> None:
    arm.present["elbow_flex"] = 120.0          # 30 degrees past the SO-100's elbow limit
    person = _Person(arm)
    checklist = _checklist(arm, tmp_path, person)
    checklist.run(JOINT_LIMITS_DEG, ARM_MOTOR_NAMES)
    assert _results(checklist)["2 inside the limits"] == "FAIL"
    assert person.motions() == 0
    assert not [q for q, _ in person.asked if "Step 3" in q or "Step 4" in q or "Step 5" in q]


def test_a_no_about_the_tip_fails_that_check(arm, tmp_path: Path) -> None:
    person = _Person(arm, go="s")
    person.first = "y"
    answers = iter(["y", "", "n"])                 # ready, connect, the tip is not where the driver says

    def ask(question: str) -> str:
        person.asked.append((question, person.motions()))
        return next(answers, "s")

    checklist = _checklist(arm, tmp_path, person)
    checklist.ask = ask
    checklist.run(JOINT_LIMITS_DEG, ARM_MOTOR_NAMES)
    assert _results(checklist)["2 tip where the driver says"] == "FAIL"
    assert person.motions() == 0


def test_the_leader_is_only_read(arm, tmp_path: Path) -> None:
    person = _Person(arm)
    checklist = _checklist(arm, tmp_path, person, leader=True)
    original = person.__call__

    def move_by_hand(question: str) -> str:
        answer = original(question)
        if "move shoulder_pan by hand" in question:
            arm.present["shoulder_pan"] += 5.0 if "should go right" in question else -5.0
        return answer

    checklist.ask = move_by_hand
    checklist.run(JOINT_LIMITS_DEG, ARM_MOTOR_NAMES)
    assert person.motions() == 0
    results = _results(checklist)
    assert results["3 shoulder_pan turns as the driver says"] == "PASS"
    assert results["6 disconnect"] == "PASS"
    assert not [q for q, _ in person.asked if "Step 4" in q]


def test_the_script_names_a_port_it_never_guesses() -> None:
    done = subprocess.run([sys.executable, str(SCRIPT), "--help"], capture_output=True, text=True, timeout=60,
                          cwd=REPO)
    assert done.returncode == 0 and "--port" in done.stdout and "never guessed" in done.stdout
    missing = subprocess.run([sys.executable, str(SCRIPT)], capture_output=True, text=True, timeout=60, cwd=REPO)
    assert missing.returncode == 2 and "--port" in missing.stderr


def test_every_command_that_runs_it_names_the_extra() -> None:
    from monorobot.detect.types import robot_type

    rt = robot_type("hf_so100_follower")
    assert rt is not None and rt.extra == "hf_so101"
    texts = {path: path.read_text(encoding="utf-8") for path in [
        SCRIPT, REPO / "README.md", *sorted((REPO / "docs").glob("*.md")), *sorted((REPO / "tests").rglob("*.py"))]
        if path != Path(__file__).resolve()}
    runs = [(path.name, line) for path, text in texts.items() for line in text.splitlines()
            if "uv run" in line and "check_so100.py" in line]
    assert runs
    assert all(f"uv run --extra {rt.extra} python scripts/check_so100.py" in line for _, line in runs), runs

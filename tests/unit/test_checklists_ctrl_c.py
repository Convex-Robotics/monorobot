"""A Ctrl+C during an owner's checklist step that moves the arm to rest stops it where it is from a thread of its own,
as ``monorobot robot park`` does, and ends the run with the report written. A KeyboardInterrupt raised inside the
driver's call would land inside a bus packet or a held lock."""

from __future__ import annotations

import importlib.util
import os
import signal
import sys
import threading
import time
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from monorobot.hal.adapters.interbotix_xsarm import adapter as xs
from tests.robots.fake_dynamixel import STILL_TICKS, FakeDynamixelBus, fake_sdk_with_port_guard, ticks, wx250s_servos
from tests.robots.fake_sdk import install_modules
from tests.robots.rigs.interbotix_xsarm import hold_at

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[2]
PORT = "/dev/ttyDXL"
HARDWARE_ERROR_STATUS = 70
GOAL_POSITION = 116
SHOULDER = 2


def _script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"{name}_ctrl_c", REPO / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def blocked_arm(monkeypatch: pytest.MonkeyPatch) -> FakeDynamixelBus:
    """A WidowX 250 S left holding at a work pose, its shoulder blocked on the way down (its sleep pose is -1.80
    rad), on the stand-in servos with the servo maker SDK's port guard."""
    monkeypatch.setattr(xs, "REST_SPEED", 1.0)
    monkeypatch.setattr(xs, "REST_PROFILE_VELOCITY", 0)
    bus = FakeDynamixelBus(wx250s_servos())
    hold_at(bus, xs.WX250S, [0.2, -0.3, 0.3, 0.1, 0.2, 0.1])
    bus.block[SHOULDER] = float(ticks(-1.0))
    module, _ = fake_sdk_with_port_guard({PORT: bus})
    install_modules(monkeypatch, {"dynamixel_sdk": module})
    return bus


def _ctrl_c_once_the_sleep_goal_waits(bus: FakeDynamixelBus) -> dict[str, Any]:
    """Raise SIGINT inside a sync read of Hardware Error Status, 0.3 s after the sleep pose was sent as the goal: the
    move waits for the arm there, which the blocked shoulder can't reach."""
    sleep_goal = {i: ticks(v) for i, v in zip(xs.WX250S.joint_ids, xs.WX250S.sleep, strict=True)}
    seen: dict[str, Any] = {"sleep_goal_at": None, "fired": False}

    def in_packet(what: str, args: tuple) -> None:
        if what == "sync_write" and args[0] == GOAL_POSITION and args[1] == sleep_goal:
            seen["sleep_goal_at"] = time.monotonic()
        waited = seen["sleep_goal_at"] is not None and time.monotonic() - seen["sleep_goal_at"] > 0.3
        if what == "sync_read" and args[0] == HARDWARE_ERROR_STATUS and waited and not seen["fired"]:
            seen["fired"] = True
            signal.raise_signal(signal.SIGINT)

    bus.in_packet = in_packet
    return seen


def _assert_the_shoulder_holds(bus: FakeDynamixelBus) -> None:
    assert bus.busy_refusals == 0, "no packet of the stop's was refused"
    time.sleep(0.3)
    with bus.lock:
        bus.present(SHOULDER)
        shoulder = bus.servos[SHOULDER]
        assert shoulder.memory[64] == 1, "torque stays on"
        assert abs(shoulder.memory[GOAL_POSITION] - shoulder.position) <= STILL_TICKS, (
            "the blocked shoulder's goal is where it reads, so it no longer pushes toward its sleep pose")


@pytest.mark.parametrize(("step", "answers"), [
    (6, ["yes", "yes", "no", "no", "no", "yes"]),
    (7, ["yes", "yes", "no", "no", "no", "no", "yes"]),
], ids=["the end of an app", "Lower and release"])
def test_ctrl_c_during_a_dynamixel_checklists_move_to_sleep_holds_the_blocked_arm_and_ends_the_run(
        blocked_arm: FakeDynamixelBus, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step: int,
        answers: list[str]) -> None:
    """Connect and torque on, no small moves, stop or gripper; then step 6 (the end of an app) or step 7 (the Lower
    on the arm left holding), with Ctrl+C inside a sync read while the move waits for the arm at its sleep pose."""
    monkeypatch.chdir(tmp_path)
    module = _script("check_dynamixel_arm")
    seen = _ctrl_c_once_the_sleep_goal_waits(blocked_arm)
    queue = list(answers)
    said: list[str] = []
    check = module.Checklist("interbotix_wx250s", PORT, ask=lambda question: queue.pop(0) if queue else "no",
                             say=said.append, sdk=sys.modules["dynamixel_sdk"])
    assert check.run() == 0, [s.__dict__ for s in check.steps]
    assert seen["fired"]
    last = check.steps[-1]
    assert (last.number, last.result, last.saw) == (step, "SKIP", module.CTRL_C_WORDS)
    assert f"The run ended there: {module.CTRL_C_WORDS}." in said
    assert (tmp_path / "check_dynamixel_arm-interbotix_wx250s.json").exists()
    _assert_the_shoulder_holds(blocked_arm)


class _OneAtATimeArm:
    """A toy driver whose move holds ``_send`` until the arm answers, and whose stop needs ``_send`` too. Its stop
    gives up after ``GIVE_UP_S``, so a stop run on the thread that holds the lock fails the test quickly."""

    GIVE_UP_S = 1.0
    MOVE_S = 2.0

    def __init__(self, **settings: Any) -> None:
        self._send = threading.Lock()
        self._stopped = threading.Event()
        self.sent: list[str] = []
        self.stopped_on_the_main_thread: list[bool] = []
        self.lower_words: str | None = None
        self.moved_at_switch_rad: list[float] | None = None

    def connect(self) -> bool:
        return True

    def is_connected(self) -> bool:
        return True

    def disconnect(self) -> None:
        self.sent.append("close")

    def get_joint_positions(self) -> list[float]:
        return [0.0] * 7

    def emergency_stop(self) -> None:
        self.stopped_on_the_main_thread.append(threading.current_thread() is threading.main_thread())
        if not self._send.acquire(timeout=self.GIVE_UP_S):
            self.sent.append("stop not sent")
            return
        try:
            self.sent.append("stop")
        finally:
            self._send.release()
        self._stopped.set()

    def lower_to_rest(self) -> bool:
        with self._send:
            self.sent.append("move")
            signal.raise_signal(signal.SIGINT)        # the arm has yet to answer: the lock is held
        self._stopped.wait(self.MOVE_S)
        self.lower_words = "It was stopped, so it holds where it is." if self._stopped.is_set() else None
        return not self._stopped.is_set()


def _assert_stopped_off_the_main_thread(arm: _OneAtATimeArm) -> None:
    assert arm.sent[:2] == ["move", "stop"], arm.sent
    assert arm.stopped_on_the_main_thread[0] is False


def test_ctrl_c_during_the_widowx_ai_checklists_lower_stops_the_arm_and_ends_the_run() -> None:
    module = _script("check_widowx_ai")
    made: list[_OneAtATimeArm] = []

    def make(**settings: Any) -> _OneAtATimeArm:
        made.append(_OneAtATimeArm(**settings))
        return made[-1]

    checklist = module.Checklist(False, {"host": "192.168.1.2"}, ask=lambda question: "yes", say=lambda _: None,
                                 make_adapter=make)
    with pytest.raises(module._Ended):
        checklist.step8()
    _assert_stopped_off_the_main_thread(made[0])
    last = checklist.steps[-1]
    assert (last.number, last.name, last.result, last.saw) == (8, "lower", "SKIP", module.CTRL_C_WORDS)
    assert len(made) == 1, "nothing else was asked of the arm"


def test_ctrl_c_during_the_kinova_checklists_lower_stops_the_arm_and_ends_the_run() -> None:
    pytest.importorskip("google.protobuf")
    module = _script("check_kinova")
    made: list[_OneAtATimeArm] = []

    class Toy(_OneAtATimeArm):
        MODEL = None

        def __init__(self, **settings: Any) -> None:
            super().__init__(**settings)
            made.append(self)

    checklist = module.Checklist("kinova_gen3_7dof", {"host": "127.0.0.1"}, ask=lambda question: "yes",
                                 say=lambda _: None, make_adapter=Toy)
    checklist.adapter = Toy()
    with pytest.raises(module._Stopped):
        checklist.step8()
    _assert_stopped_off_the_main_thread(made[1])
    last = checklist.steps[-1]
    assert (last.number, last.name, last.result, last.saw) == (8, "lower", "SKIP", module.CTRL_C_WORDS)
    assert len(made) == 2, "nothing else was asked of the arm"


def test_a_checklists_ctrl_c_stop_is_left_as_it_was_after_the_step() -> None:
    from monorobot.hal.park import ctrl_c_stops

    before = signal.getsignal(signal.SIGINT)
    with ctrl_c_stops(_OneAtATimeArm()) as stopped:
        assert signal.getsignal(signal.SIGINT) is not before
    assert signal.getsignal(signal.SIGINT) is before
    assert stopped() is False



@pytest.mark.timeout(60)
def test_ctrl_c_during_a_kinova_checklists_turn_stops_the_arm_and_ends_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("google.protobuf")
    from monorobot.hal.adapters.kinova_gen3 import adapter as kinova
    from monorobot.hal.adapters.kinova_gen3 import link
    from tests.robots import fake_kortex
    from tests.robots.record import Recorder

    module = _script("check_kinova")
    arm = fake_kortex.FakeKortex(Recorder(fake_kortex.moves), allow_clear_faults=True, speedup=1.0)
    monkeypatch.setattr(link, "API_PORT", arm.port)
    answers = ["yes", "yes"]                     # ready, then step 4's turn; nothing else
    said: list[str] = []
    checklist = module.Checklist("kinova_gen3_7dof", {"host": "127.0.0.1"},
                                 ask=lambda question: answers.pop(0) if answers else "no", say=said.append,
                                 make_adapter=kinova.KinovaGen3Adapter, link_port=arm.port)
    start_deg = arm._now_deg()[6]

    def ctrl_c_once_it_turns() -> None:
        deadline = time.monotonic() + 20
        while not arm.actions and time.monotonic() < deadline:
            time.sleep(0.01)
        time.sleep(0.3)
        os.kill(os.getpid(), signal.SIGINT)      # Python runs its handler on the main thread

    try:
        threading.Thread(target=ctrl_c_once_it_turns, daemon=True).start()
        assert checklist.run() is True
        sent = [s.what for s in arm.recorder.sent]
        assert "Stop" in sent, sent
        assert len(arm.actions) == 1, "the turn back was never sent"
        assert not arm.moving()
        turned = abs(arm._now_deg()[6] - start_deg)
        assert 0.0 < turned < module.TURN_DEG - 0.5, f"stopped short of the goal: turned {turned:.2f} degrees"
        last = checklist.steps[-1]
        assert (last.number, last.name, last.result, last.saw) == (4, "turn the last joint", "SKIP",
                                                                   module.CTRL_C_WORDS)
        assert f"The run ended there: {module.CTRL_C_WORDS}." in said
    finally:
        arm.stop()

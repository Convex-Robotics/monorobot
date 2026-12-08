"""The SO-101 follower: a Stop during the fold at an app's end freezes the blocked arm once, whether the Stop or the
fold's close gets the bus first. The shoulder is blocked by something under the arm.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import pytest

from monorobot.hal.adapters.hf_so101 import SO101FollowerAdapter
from tests.robots import fake_lerobot

pytestmark = pytest.mark.unit

FLOOR = -60.0          # the blocked shoulder can't get below this
PRESSED_DEG = 2.0      # the Stop starts once the shoulder's goal is this far past FLOOR


class _Gate:
    """The follower's bus lock, holding the Stop's thread at its door until ``go_on`` is set."""

    def __init__(self, lock: Any) -> None:
        self._lock = lock
        self.go_on = threading.Event()
        self.held_back = threading.Event()

    def __enter__(self) -> Any:
        if threading.current_thread().name == "the-stop":
            self.held_back.set()
            assert self.go_on.wait(5.0)
        return self._lock.__enter__()

    def __exit__(self, *exc: Any) -> Any:
        return self._lock.__exit__(*exc)


@pytest.fixture
def follower(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    arm = fake_lerobot.new_arm()
    arm.present.update({"shoulder_pan": 10.0, "shoulder_lift": -40.0, "elbow_flex": 20.0, "wrist_flex": 20.0,
                        "wrist_roll": 5.0})
    arm.torque = dict.fromkeys(fake_lerobot.MOTORS, True)
    fake_lerobot.install(monkeypatch, arm)
    for name in ("HF_LEROBOT_HOME", "HF_HOME", "XDG_CACHE_HOME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HF_LEROBOT_CALIBRATION", str(tmp_path / "calibration"))
    calibration = tmp_path / "arm-calibration.json"
    calibration.write_text("{}", encoding="utf-8")
    state: dict[str, Any] = {"goals": [], "on_goal": lambda count: None}
    goal = fake_lerobot.FakeArm.goal

    def blocked(arm_self: fake_lerobot.FakeArm, values: Any) -> None:
        values = dict(values)
        if "shoulder_lift" in values:
            state["goals"].append(float(values["shoulder_lift"]))
            values["shoulder_lift"] = max(float(values["shoulder_lift"]), FLOOR)
        goal(arm_self, values)
        if "shoulder_lift" in values:
            state["on_goal"](len(state["goals"]))

    monkeypatch.setattr(fake_lerobot.FakeArm, "goal", blocked)

    def make() -> tuple[SO101FollowerAdapter, fake_lerobot.FakeArm, dict[str, Any]]:
        adapter = SO101FollowerAdapter(port="/dev/fake-so-arm", robot_id="arm-1", calibration_path=str(calibration),
                                       connect_mode="attach", on_exit="rest")
        assert adapter.connect() is True
        return adapter, arm, state

    return make


def _stop_during_the_fold(adapter: SO101FollowerAdapter, state: dict[str, Any], *,
                          held_back: bool) -> tuple[threading.Thread, _Gate | None]:
    gate = None
    if held_back:
        gate = _Gate(adapter._bus_lock)
        adapter._bus_lock = gate
    stop = threading.Thread(target=adapter.emergency_stop, name="the-stop", daemon=True)
    counted = adapter._stop_count

    def on_goal(count: int) -> None:
        if not stop.is_alive() and stop.ident is None and state["goals"][-1] < FLOOR - PRESSED_DEG:
            stop.start()
            deadline = time.monotonic() + 5.0
            while adapter._stop_count == counted:
                assert time.monotonic() < deadline
                time.sleep(0.001)

    state["on_goal"] = on_goal
    return stop, gate


@pytest.mark.parametrize("held_back", [True, False], ids=["the stop gets the bus last", "the stop gets it first"])
def test_a_stop_during_the_fold_at_an_apps_end_freezes_the_blocked_arm_once(follower: Any, held_back: bool) -> None:
    adapter, arm, state = follower()
    sent_before = len([s for s in arm.recorder.sent if s.what == "send_action"])
    stop, gate = _stop_during_the_fold(adapter, state, held_back=held_back)
    adapter.disconnect()
    if gate is not None:
        assert gate.held_back.is_set(), "the stop waited for the bus the fold was using"
        gate.go_on.set()
    stop.join(5.0)
    assert not stop.is_alive()
    assert adapter.exit_effect == "hold"
    assert arm.torque["shoulder_lift"] is True and arm.open is False
    assert state["goals"][-1] == pytest.approx(arm.present["shoulder_lift"]) == pytest.approx(FLOOR), (
        "the blocked shoulder's last goal is where it is: it no longer pushes toward rest")
    actions = [s.args[0] for s in arm.recorder.sent if s.what == "send_action"][sent_before:]
    freezes = [a for a in actions if a["shoulder_lift"] == pytest.approx(FLOOR)]
    assert len(freezes) == 1, "the freeze is written once, by whichever has the bus first"


def test_a_stop_before_a_connect_is_owed_nothing_on_it(follower: Any) -> None:
    adapter, arm, state = follower()
    adapter.disconnect()
    adapter._on_exit = "hold"
    adapter.emergency_stop()
    assert adapter.connect() is True
    sent = len(arm.recorder.sent)
    adapter.disconnect()
    assert [s.what for s in arm.recorder.sent[sent:]] == ["disconnect"]

"""``monorobot robot park``: a Ctrl+C that lands inside one of the arm's bus packets, on the real drivers over
stand-ins with the servo makers' port guard (a packet sent while another is under way on the same port is refused,
from the same thread too). The stop must run on a thread of its own, or its hold packets are refused."""

from __future__ import annotations

import os
import signal
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from monorobot.hal import park as park_module
from monorobot.hal.adapters.interbotix_xsarm import adapter as xs
from tests.robots import fake_lerobot
from tests.robots.fake_dynamixel import STILL_TICKS, FakeDynamixelBus, fake_sdk_with_port_guard, ticks, wx250s_servos
from tests.robots.fake_sdk import install_modules
from tests.robots.rigs.interbotix_xsarm import hold_at

pytestmark = pytest.mark.unit

PORT = "/dev/ttyDXL"
HARDWARE_ERROR_STATUS = 70
GOAL_POSITION = 116
SHOULDER = 2


@pytest.fixture
def stdin() -> Iterator[Any]:
    """A stdin that stays open: closing it is serve's Stop."""
    read_end, write_end = os.pipe()
    reader = os.fdopen(read_end, "rb", buffering=0)
    yield reader
    os.close(write_end)
    reader.close()


def _park(slug: str, stdin: Any, **kwargs: Any) -> tuple[int, list[str]]:
    events: list[dict] = []
    code = park_module.park(slug, robot_id="arm-1", emit=events.append, stdin=stdin, exit_now=None, **kwargs)
    return code, [event["event"] for event in events]


def test_ctrl_c_inside_a_sync_read_while_a_lower_waits_for_arrival_holds_the_blocked_arm(
        monkeypatch: pytest.MonkeyPatch, switch_env: Callable[..., None], stdin: Any) -> None:
    """Ctrl+C lands inside a sync read of Hardware Error Status while the Lower waits for a WidowX 250 S at its sleep
    pose, which its blocked shoulder can't reach."""
    switch_env(MONOROBOT_SIM_ONLY=None)        # a real robot type is parked only with the sim-only switch off
    monkeypatch.setattr(xs, "REST_SPEED", 1.0)
    monkeypatch.setattr(xs, "REST_PROFILE_VELOCITY", 0)
    bus = FakeDynamixelBus(wx250s_servos())
    hold_at(bus, xs.WX250S, [0.2, -0.3, 0.3, 0.1, 0.2, 0.1])
    bus.block[SHOULDER] = float(ticks(-1.0))   # something under the arm; its sleep pose is -1.80 rad
    module, _ = fake_sdk_with_port_guard({PORT: bus})
    install_modules(monkeypatch, {"dynamixel_sdk": module})
    sleep_goal = {i: ticks(v) for i, v in zip(xs.WX250S.joint_ids, xs.WX250S.sleep, strict=True)}
    seen = {"sleep_goal_at": None, "fired": False}

    def in_packet(what: str, args: tuple) -> None:
        if what == "sync_write" and args[0] == GOAL_POSITION and args[1] == sleep_goal:
            seen["sleep_goal_at"] = time.monotonic()
        waited = seen["sleep_goal_at"] is not None and time.monotonic() - seen["sleep_goal_at"] > 0.3
        if what == "sync_read" and args[0] == HARDWARE_ERROR_STATUS and waited and not seen["fired"]:
            seen["fired"] = True
            signal.raise_signal(signal.SIGINT)     # the handler runs here, with the port in use

    bus.in_packet = in_packet
    code, events = _park("interbotix_wx250s", stdin, port=PORT)
    assert seen["fired"], "the Ctrl+C landed inside the wait for arrival"
    assert code == park_module.EXIT_STOPPED
    assert events == ["connected", "lowering", "stopped"]
    assert bus.busy_refusals == 0, "no packet of the stop's was refused"
    time.sleep(0.3)                             # the stand-in's servos go on toward their goals meanwhile
    with bus.lock:
        shoulder = bus.servos[SHOULDER]
        bus.present(SHOULDER)
        assert shoulder.memory[64] == 1, "torque stays on"
        assert abs(shoulder.memory[GOAL_POSITION] - shoulder.position) <= STILL_TICKS, (
            "the blocked shoulder's goal is where it reads, so it no longer pushes toward its sleep pose")
    assert not bus.port_open


class _GuardedSO101:
    """The SO-101 stand-in's bus with a port guard: a packet while the port is in use is refused, as LeRobot 0.6's
    Feetech SDK did (``scservo_sdk/protocol_packet_handler.py``, raised as a ConnectionError). LeRobot 0.7's rustypot
    waits instead; the guard stays, so a second packet sent mid-read still shows. A shoulder that can't get below
    ``floor`` degrees. ``in_read`` runs inside each read, with the port in use."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, arm: fake_lerobot.FakeArm, floor: float) -> None:
        self.in_use = False
        self.refused = 0
        self.goals: list[float] = []
        self.in_read: Callable[[], None] = lambda: None
        follower = sys.modules["lerobot.robots.so_follower"].SOFollower
        monkeypatch.setattr(fake_lerobot.FakeBus, "sync_read", self._guard(fake_lerobot.FakeBus.sync_read, True))
        monkeypatch.setattr(fake_lerobot.FakeBus, "write", self._guard(fake_lerobot.FakeBus.write, False))
        monkeypatch.setattr(follower, "send_action", self._guard(follower.send_action, False))
        goal = fake_lerobot.FakeArm.goal

        def blocked(arm_self: fake_lerobot.FakeArm, values: Any) -> None:
            values = dict(values)
            if "shoulder_lift" in values:
                self.goals.append(float(values["shoulder_lift"]))
                values["shoulder_lift"] = max(float(values["shoulder_lift"]), floor)
            goal(arm_self, values)

        monkeypatch.setattr(fake_lerobot.FakeArm, "goal", blocked)
        self.arm = arm

    def _guard(self, call: Callable[..., Any], read: bool) -> Callable[..., Any]:
        def guarded(*args: Any, **kwargs: Any) -> Any:
            if self.in_use:
                self.refused += 1
                raise ConnectionError("Failed to sync read 'Present_Position'. [TxRxResult] Port is in use!")
            self.in_use = True
            try:
                if read:
                    self.in_read()
                return call(*args, **kwargs)
            finally:
                self.in_use = False

        return guarded


def test_ctrl_c_inside_a_read_of_an_so101_fold_holds_the_blocked_arm(
        monkeypatch: pytest.MonkeyPatch, switch_env: Callable[..., None], stdin: Any, tmp_path: Path) -> None:
    switch_env(MONOROBOT_SIM_ONLY=None)
    arm = fake_lerobot.new_arm()
    arm.present.update({"shoulder_pan": 10.0, "shoulder_lift": -40.0, "elbow_flex": 20.0, "wrist_flex": 20.0,
                        "wrist_roll": 5.0})
    arm.torque = dict.fromkeys(fake_lerobot.MOTORS, True)     # holding, as another run left it
    fake_lerobot.install(monkeypatch, arm)
    for name in ("HF_LEROBOT_HOME", "HF_HOME", "XDG_CACHE_HOME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HF_LEROBOT_CALIBRATION", str(tmp_path / "calibration"))
    calibration = tmp_path / "arm-calibration.json"
    calibration.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(park_module, "_check_port", lambda port, robot_type=None: None)   # no real port here
    bus = _GuardedSO101(monkeypatch, arm, floor=-60.0)
    reads = {"count": 0}

    def in_read() -> None:
        if bus.goals and min(bus.goals) < -60.0:          # the fold is pressing the shoulder on what is under it
            reads["count"] += 1
            if reads["count"] == 3:
                signal.raise_signal(signal.SIGINT)        # the handler runs here, with the port in use

    bus.in_read = in_read
    code, events = _park("hf_so101_follower", stdin, port="/dev/fake-so-arm",
                         kwargs={"calibration_path": str(calibration)})
    assert reads["count"] >= 3, "the Ctrl+C landed inside the fold"
    assert code == park_module.EXIT_STOPPED
    assert events == ["connected", "lowering", "stopped"]
    assert bus.refused == 0, "no packet of the stop's was refused"
    assert arm.torque["shoulder_lift"] is True, "torque stays on"
    assert bus.goals[-1] == pytest.approx(arm.present["shoulder_lift"]), (
        "the blocked shoulder's last goal is where it is, so it no longer pushes toward rest")

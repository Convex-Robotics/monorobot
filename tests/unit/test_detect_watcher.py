"""The USB watcher and the ports list (``detect/watcher.py``, ``detect/ports.py``). No hardware."""

from __future__ import annotations

import logging
import threading
import time
import types
from pathlib import Path
from typing import Any

import pytest

from monorobot import switches
from monorobot.detect.access import access_fix, rule_command
from monorobot.detect.ports import Port, list_ports, port_busy, port_of, read_ports
from monorobot.detect.store import RobotStore, StoredRobot
from monorobot.detect.watcher import NO_ANSWER_RETRY_MS, NO_ANSWER_WINDOW_MS, UsbWatcher
from monorobot.serve.deps import ServeDeps
from monorobot.serve.events import EventBus
from monorobot.serve.robots import RobotActivity, RobotsService
from monorobot.serve.server import EngineServer

from .feetech_fakes import follower, leader
from .usb_fakes import (
    CH340,
    CP2102,
    FTDI,
    LINUX_LOCATION,
    FakeComports,
    FakeProber,
    allow,
    busy_error,
    can_be_denied,
    deny,
    hold,
    past_the_interlock,
)

pytestmark = pytest.mark.unit

START = 1_791_800_000_000
FOLLOWER_SERIAL = "5B3D050214"
LEADER_SERIAL = "5B3D061177"


class Events:
    def __init__(self, bus: EventBus) -> None:
        self.sub, _, _ = bus.subscribe(topics=("robots",))

    def take(self) -> list[tuple[str, str, str]]:
        out = []
        while True:
            event = self.sub.next(timeout=0)
            if event is None:
                return out
            if event.topic == "robots":
                out.append((event.data["event"], event.data["robot"]["id"], event.data["robot"]["state"]))


class FakeRuns:
    def __init__(self) -> None:
        self.activity: dict[str, RobotActivity] = {}

    def robot_activity(self, robot_id: str) -> RobotActivity | None:
        return self.activity.get(robot_id)


class World:
    def __init__(self, folder: Path) -> None:
        self.clock = [START]
        self.bus = EventBus()
        self.events = Events(self.bus)
        self.store = RobotStore()
        self.runs = FakeRuns()
        self.comports = FakeComports(folder)
        self.robots = RobotsService(
            self.bus, self.store, ServeDeps(clock_ms=lambda: self.clock[0], comports=self.comports),
            runs=lambda: self.runs,
        )
        self.robots.refresh()
        self.prober = FakeProber()
        self.slept: list[float] = []
        self.while_asleep: list[Any] = []
        self.watcher = UsbWatcher(
            self.robots, self.comports, self.prober, clock=lambda: self.clock[0], sleep=self.sleep,
        )

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.clock[0] += round(seconds * 1000)
        while self.while_asleep:
            self.while_asleep.pop(0)()

    def plug(self, name: str, servos: Any, **kwargs: Any) -> str:
        info = self.comports.plug(name, **kwargs)
        if servos is not None:
            self.prober.boards[info.device] = servos
        return info.device

    def look(self, after_ms: int = 0) -> None:
        self.clock[0] += after_ms
        self.watcher.tick()
        assert self.watcher.wait_idle(10)

    def robot(self, robot_id: str) -> dict[str, Any]:
        payload = self.robots.payload(robot_id)
        assert payload is not None, f"no robot {robot_id}"
        return payload


@pytest.fixture
def real_ports(monkeypatch: pytest.MonkeyPatch) -> None:
    past_the_interlock(monkeypatch)


@pytest.fixture
def world(real_ports: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> World:
    monkeypatch.setenv("HF_LEROBOT_CALIBRATION", str(tmp_path / "calibration"))
    folder = tmp_path / "dev"
    folder.mkdir()
    return World(folder)


def test_a_follower_then_a_leader_are_found_within_a_second_and_a_half(world: World) -> None:
    plugged_at = world.clock[0]
    world.plug("cu.usbmodem5B3D0502141", follower(), serial=FOLLOWER_SERIAL, location="20-1.2")
    world.look()
    assert world.prober.total() == 0 and world.events.take() == []
    world.look(after_ms=1000)
    assert world.clock[0] - plugged_at <= 1500
    assert world.events.take() == [("found", "usb-5B3D050214", "ready")]
    lefty = world.robot("usb-5B3D050214")
    assert (lefty["type"], lefty["name"], lefty["via"], lefty["role_source"]) == (
        "hf_so101_follower", "SO-101 follower", "usb", "probe",
    )
    assert lefty["usb"] == {"serial_number": FOLLOWER_SERIAL, "vid": "1a86", "pid": "55d3", "location": "20-1.2"}
    assert lefty["port"].endswith("/cu.usbmodem5B3D0502141")
    assert lefty["detection"] == {
        "usb_id": "1a86:55d3", "port": lefty["port"], "motors_answered": [1, 2, 3, 4, 5, 6], "missing": [],
        "volts": 12.1, "role": "follower", "rule": "volts",
    }
    assert lefty["connected"] is True and lefty["added_at"] == world.clock[0]

    plugged_at = world.clock[0]
    world.plug("cu.usbmodem5B3D0611771", leader(), serial=LEADER_SERIAL, location="20-1.3")
    world.look(after_ms=500)
    world.look(after_ms=1000)
    assert world.clock[0] - plugged_at <= 1500
    assert world.events.take() == [("found", "usb-5B3D061177", "ready")]
    righty = world.robot("usb-5B3D061177")
    assert (righty["type"], righty["name"], righty["detection"]["rule"]) == (
        "hf_so101_leader", "SO-101 leader", "volts",
    )
    assert world.prober.calls == {lefty["port"]: 1, righty["port"]: 1}

    for _ in range(5):
        world.look(after_ms=1000)
    assert world.prober.total() == 2 and world.events.take() == []


def test_a_port_plugged_just_after_a_look_is_probed_as_soon_as_it_settles(world: World) -> None:
    world.look()
    assert world.watcher.next_wait() == 1.0
    plugged_at = world.clock[0] + 1
    world.plug("cu.usbmodem5B3D0502141", follower(), serial=FOLLOWER_SERIAL)
    world.look(after_ms=1000)
    assert world.prober.total() == 0
    wait = world.watcher.next_wait()
    assert wait == pytest.approx(0.5)
    world.look(after_ms=round(wait * 1000))
    assert world.events.take() == [("found", "usb-5B3D050214", "ready")]
    assert world.clock[0] - plugged_at <= 1500
    assert world.watcher.next_wait() == 1.0


def test_the_next_look_comes_when_a_busy_port_may_be_tried_again(world: World) -> None:
    device = world.plug("cu.usbmodem1", follower(), serial="BUSY")
    world.look()
    with hold(device):
        world.look(after_ms=500)
    assert world.prober.total() == 0
    assert world.watcher.next_wait() == 1.0
    world.look(after_ms=1000)
    assert world.watcher.next_wait() == pytest.approx(1.0)
    world.look(after_ms=600)
    assert world.watcher.next_wait() == pytest.approx(0.4)
    world.look(after_ms=400)
    assert world.prober.total() == 1


def test_the_loop_looks_again_when_a_new_ports_settle_ends(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    past_the_interlock(monkeypatch)
    comports = FakeComports(tmp_path)
    device = comports.plug("cu.usbmodem1", serial="S1").device
    prober = FakeProber(boards={device: follower()})
    watcher = UsbWatcher(RobotsService(EventBus(), RobotStore()), comports, prober,
                         clock=lambda: int(time.time() * 1000), interval=30.0, settle=0.05)
    watcher.start()
    try:
        deadline = time.monotonic() + 10
        while prober.total() == 0:
            assert time.monotonic() < deadline, "the loop waited a whole interval"
            time.sleep(0.01)
    finally:
        watcher.stop()
    assert prober.total() == 1


def test_a_port_waits_for_the_board_to_settle(world: World) -> None:
    world.plug("cu.usbmodem1", follower(), serial="S1")
    world.look()
    world.look(after_ms=499)
    assert world.prober.total() == 0
    world.look(after_ms=1)
    assert world.prober.total() == 1


def test_the_same_board_in_another_socket_keeps_its_id_and_name(world: World) -> None:
    world.plug("cu.usbmodem5B3D0502141", follower(), serial=FOLLOWER_SERIAL, location="20-1.2")
    world.look()
    world.look(after_ms=1000)
    world.events.take()
    world.store.update("usb-5B3D050214", name="Lefty")
    world.robots.refresh()
    world.events.take()

    world.comports.unplug("cu.usbmodem5B3D0502141")
    world.look(after_ms=1000)
    assert world.events.take() == [("lost", "usb-5B3D050214", "offline")]

    new_port = world.plug("cu.usbmodem5B3D0502143", follower(), serial=FOLLOWER_SERIAL, location="20-1.4")
    world.look(after_ms=1000)
    assert world.events.take() == [("changed", "usb-5B3D050214", "ready")]
    lefty = world.robot("usb-5B3D050214")
    assert (lefty["name"], lefty["port"], lefty["connected"]) == ("Lefty", new_port, True)
    world.look(after_ms=1000)
    assert world.prober.calls.get(new_port) == 1
    assert world.robot("usb-5B3D050214")["detection"]["port"] == new_port
    assert world.robot("usb-5B3D050214")["usb"]["location"] == "20-1.4"
    assert [r.id for r in world.store.list()] == ["usb-5B3D050214"]


def test_a_board_that_moves_between_two_looks_is_changed_not_lost(world: World) -> None:
    world.plug("cu.usbmodem5B3D0502141", follower(), serial=FOLLOWER_SERIAL)
    world.look()
    world.look(after_ms=1000)
    world.events.take()
    world.comports.unplug("cu.usbmodem5B3D0502141")
    new_port = world.plug("cu.usbmodem5B3D0502149", follower(), serial=FOLLOWER_SERIAL)
    world.look(after_ms=1000)
    assert world.events.take() == [("changed", "usb-5B3D050214", "ready")]
    assert world.robot("usb-5B3D050214")["port"] == new_port


def test_an_unplug_is_lost_and_every_listener_hears_it(world: World) -> None:
    heard: list[str] = []
    world.watcher.on_lost(heard.append)
    world.robots.on_lost(lambda robot_id: (_ for _ in ()).throw(RuntimeError("a broken listener")))
    world.robots.on_lost(lambda robot_id: heard.append(f"again {robot_id}"))
    world.plug("cu.usbmodem5B3D0502141", follower(), serial=FOLLOWER_SERIAL)
    world.look()
    world.look(after_ms=1000)
    world.events.take()

    world.comports.unplug("cu.usbmodem5B3D0502141")
    world.look(after_ms=1000)
    assert world.events.take() == [("lost", "usb-5B3D050214", "offline")]
    assert heard == ["usb-5B3D050214", "again usb-5B3D050214"]
    lefty = world.robot("usb-5B3D050214")
    assert lefty["connected"] is False and lefty["last_seen_at"] == world.clock[0]
    world.robots.refresh()
    assert world.events.take() == []

    world.look(after_ms=1000)
    assert heard == ["usb-5B3D050214", "again usb-5B3D050214"]


def test_an_unplug_is_lost_and_heard_even_when_robots_json_cannot_be_written(
    world: World, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    heard: list[str] = []
    world.watcher.on_lost(heard.append)
    world.plug("cu.usbmodem1", follower(), serial="ONE")
    world.plug("cu.usbmodem2", leader(), serial="TWO")
    world.look()
    world.look(after_ms=1000)
    world.events.take()

    def full_disk() -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(world.store, "save", full_disk)
    world.comports.unplug("cu.usbmodem1")
    world.comports.unplug("cu.usbmodem2")
    world.plug("cu.usbmodem3", follower(), serial="THREE")
    with caplog.at_level(logging.WARNING, logger="monorobot.detect"):
        world.look(after_ms=1000)
        world.look(after_ms=1000)
    assert heard == ["usb-ONE", "usb-TWO"]
    assert world.events.take() == [
        ("lost", "usb-ONE", "offline"), ("lost", "usb-TWO", "offline"), ("found", "usb-THREE", "ready"),
    ]
    assert world.robot("usb-ONE")["last_seen_at"] == world.clock[0] - 1000
    assert "could not save robots.json" in caplog.text


def test_saved_robots_are_connected_as_soon_as_their_board_shows(world: World) -> None:
    world.store.put(StoredRobot(
        id="usb-5B3D050214", type="hf_so101_follower", name="Lefty", via="usb",
        usb={"serial_number": FOLLOWER_SERIAL, "vid": "1a86", "pid": "55d3", "location": "20-1.2"},
        port="/dev/cu.usbmodem-old", role_source="probe", added_at=START - 10_000, last_seen_at=START - 5_000,
    ))
    world.robots.refresh()
    assert world.robot("usb-5B3D050214")["state"] == "offline"
    port = world.plug("cu.usbmodem5B3D0502141", follower(), serial=FOLLOWER_SERIAL)
    world.look()
    assert world.events.take() == [("changed", "usb-5B3D050214", "ready")]
    assert world.robot("usb-5B3D050214")["port"] == port


def test_an_unsure_arm_is_a_follower_that_needs_the_users_answer(world: World) -> None:
    world.plug("cu.usbmodem1", leader(volts=7.4), serial="NEWARM")
    world.look()
    world.look(after_ms=1000)
    assert world.events.take() == [("found", "usb-NEWARM", "needs_setup")]
    robot = world.robot("usb-NEWARM")
    assert robot["type"] == "hf_so101_follower"
    assert robot["setup"] == {"reason": "role", "job_id": None}
    assert robot["detection"]["role"] == "unsure" and robot["detection"]["rule"] is None


def test_a_found_arm_with_torque_on_is_stored_holding(world: World) -> None:
    servos = follower()
    servos[3].torque = 1
    world.plug("cu.usbmodem1", servos, serial="HOLDS")
    world.look()
    world.look(after_ms=1000)
    assert world.events.take() == [("found", "usb-HOLDS", "holding")]
    assert world.store.get("usb-HOLDS").state == "holding"


def test_a_board_moved_to_the_other_arm_changes_type_when_the_probe_set_it(world: World) -> None:
    device = world.plug("cu.usbmodem1", follower(), serial="BOARD")
    world.look()
    world.look(after_ms=1000)
    world.events.take()
    world.comports.unplug("cu.usbmodem1")
    world.look(after_ms=1000)
    world.prober.boards[device] = leader()
    world.comports.plug("cu.usbmodem1", serial="BOARD")
    world.look(after_ms=1000)
    world.look(after_ms=1000)
    assert world.events.take() == [
        ("lost", "usb-BOARD", "offline"), ("changed", "usb-BOARD", "ready"), ("changed", "usb-BOARD", "ready"),
    ]
    robot = world.robot("usb-BOARD")
    assert (robot["type"], robot["name"], robot["role_source"]) == ("hf_so101_leader", "SO-101 leader", "probe")


def _replug(world: World, device: str, serial: str, servos: Any) -> None:
    world.comports.unplug(Path(device).name)
    world.look(after_ms=1000)
    world.prober.boards[device] = servos
    world.comports.plug(Path(device).name, serial=serial)
    world.look(after_ms=1000)
    world.look(after_ms=1000)


@pytest.mark.parametrize("volts", [5.0, 7.4])
def test_a_saved_leader_found_holding_keeps_its_type_and_the_user_is_asked(world: World, volts: float) -> None:
    device = world.plug("cu.usbmodem1", leader(), serial="LEAD")
    world.look()
    world.look(after_ms=1000)
    assert world.robot("usb-LEAD")["type"] == "hf_so101_leader"
    _replug(world, device, "LEAD", leader(volts=volts, torque=1))
    robot = world.robot("usb-LEAD")
    assert (robot["type"], robot["name"]) == ("hf_so101_leader", "SO-101 leader")
    assert (robot["detection"]["role"], robot["detection"]["rule"]) == ("unsure", None)
    assert world.robots.setup_reason("usb-LEAD") == "role"


def test_a_saved_arm_found_holding_again_is_stored_holding_and_never_back_to_rest(world: World) -> None:
    device = world.plug("cu.usbmodem1", follower(), serial="LEFT")
    world.look()
    world.look(after_ms=1000)
    assert world.store.get("usb-LEFT").state == "rest"
    held = follower()
    held[2].torque = 1
    _replug(world, device, "LEFT", held)
    stored = world.store.get("usb-LEFT")
    assert (stored.state, stored.state_since) == ("holding", world.clock[0])
    assert world.robot("usb-LEFT")["state"] == "holding"
    _replug(world, device, "LEFT", follower())
    assert world.store.get("usb-LEFT").state == "holding"


def test_a_new_5_volt_arm_holding_with_factory_p_is_a_follower_that_needs_the_users_answer(world: World) -> None:
    world.plug("cu.usbmodem1", leader(torque=1), serial="HELD")
    world.look()
    world.look(after_ms=1000)
    robot = world.robot("usb-HELD")
    assert (robot["type"], robot["detection"]["role"], robot["detection"]["rule"]) == (
        "hf_so101_follower", "unsure", None,
    )
    assert world.robots.setup_reason("usb-HELD") == "role"


def test_the_users_answer_wins_and_the_board_is_never_probed_again(world: World) -> None:
    device = world.plug("cu.usbmodem1", leader(volts=7.4), serial="ASKED")
    world.look()
    world.look(after_ms=1000)
    world.store.update("usb-ASKED", type="hf_so101_leader", role_source="user")
    world.comports.unplug("cu.usbmodem1")
    world.look(after_ms=1000)
    world.prober.boards[device] = follower()
    world.comports.plug("cu.usbmodem1", serial="ASKED")
    world.look(after_ms=1000)
    world.look(after_ms=1000)
    assert world.prober.calls[device] == 1
    assert world.robot("usb-ASKED")["type"] == "hf_so101_leader"
    assert world.robot("usb-ASKED")["state"] == "ready"


def test_a_board_that_is_not_an_so101_is_probed_once_until_a_scan(world: World) -> None:
    other = follower()
    for servo in other.values():
        servo.model = 1060
    device = world.plug("cu.usbmodem1", other, serial="ARDUINO")
    world.look()
    for _ in range(4):
        world.look(after_ms=1000)
    assert world.prober.calls == {device: 1}
    world.comports.unplug("cu.usbmodem1")
    world.look(after_ms=1000)
    world.comports.plug("cu.usbmodem1", serial="ARDUINO")
    for _ in range(3):
        world.look(after_ms=1000)
    assert world.prober.calls == {device: 1}
    assert world.watcher.scan_now() == {"found": [], "lost": [], "changed": []}
    assert world.prober.calls == {device: 2}
    world.look(after_ms=1000)
    assert world.prober.calls == {device: 2}
    assert world.store.list() == []


def test_an_arm_that_does_not_answer_is_remembered_and_a_scan_finds_it_once_powered(world: World) -> None:
    device = world.plug("cu.usbmodem1", {}, serial="UNPOWERED")
    world.look()
    world.look(after_ms=1000)
    world.look(after_ms=1000)
    assert world.prober.calls == {device: 1} and world.store.list() == []
    world.prober.boards[device] = follower()
    world.look(after_ms=1000)
    assert world.prober.calls == {device: 1}
    world.clock[0] += 1000
    assert world.watcher.scan_now() == {"found": ["usb-UNPOWERED"], "lost": [], "changed": []}


def test_an_arm_with_a_motor_missing_is_probed_again_on_the_next_plug(world: World) -> None:
    servos = follower()
    del servos[4]
    device = world.plug("cu.usbmodem1", servos, serial="LOOSE")
    world.look()
    world.look(after_ms=1000)
    world.look(after_ms=1000)
    assert world.prober.calls == {device: 1} and world.store.list() == []
    world.comports.unplug("cu.usbmodem1")
    world.look(after_ms=1000)
    world.prober.boards[device] = follower()
    world.comports.plug("cu.usbmodem1", serial="LOOSE")
    world.look(after_ms=1000)
    world.look(after_ms=1000)
    assert world.prober.calls == {device: 2}
    assert world.events.take() == [("found", "usb-LOOSE", "ready")]


def test_a_generic_chip_is_listed_but_never_probed(world: World) -> None:
    world.plug("cu.usbserial-1410", follower(), serial=None, location="20-1.1", ids=CH340)
    world.plug("cu.usbserial-AL5D", None, serial="A9X1", ids=FTDI)
    for _ in range(4):
        world.look(after_ms=1000)
    assert world.prober.total() == 0
    assert world.watcher.scan_now() == {"found": [], "lost": [], "changed": []}
    assert world.prober.total() == 0
    listed = list_ports(world.comports, port_busy)
    assert [(p.known, p.busy) for p in listed] == [
        ({"family": "hf_so101", "auto": False}, False), ({"family": "lynxmotion_al5d", "auto": False}, False),
    ]


def test_a_busy_port_is_not_probed_until_it_is_free(world: World) -> None:
    device = world.plug("cu.usbmodem1", follower(), serial="BUSY")
    world.look()
    with hold(device):
        world.look(after_ms=1000)
        world.look(after_ms=1000)
        world.look(after_ms=1000)
        assert world.prober.total() == 0
        assert world.watcher.scan_now() == {"found": [], "lost": [], "changed": []}
        assert world.prober.total() == 0
    world.look(after_ms=1000)
    assert world.prober.total() == 0
    world.look(after_ms=1000)
    assert world.prober.total() == 1
    assert world.events.take() == [("found", "usb-BUSY", "ready")]


def test_a_port_that_turns_busy_during_the_probe_is_tried_again(world: World) -> None:
    device = world.plug("cu.usbmodem1", follower(), serial="RACE")
    world.prober.errors[device] = busy_error(device)
    world.look()
    world.look(after_ms=1000)
    assert world.prober.total() == 1 and world.store.list() == []
    del world.prober.errors[device]
    world.look(after_ms=1000)
    assert world.prober.total() == 1
    world.look(after_ms=1500)
    assert world.prober.total() == 2
    assert [r.id for r in world.store.list()] == ["usb-RACE"]


def test_one_probe_per_port_at_a_time(world: World) -> None:
    device = world.plug("cu.usbmodem1", follower(), serial="SLOW")
    world.prober.gate.clear()
    world.watcher.tick()
    world.clock[0] += 1000
    world.watcher.tick()
    assert world.prober.probing.wait(10)
    for _ in range(3):
        world.clock[0] += 1000
        world.watcher.tick()
    lock = world.robots.port_lock(device)
    assert lock.locked()
    world.prober.gate.set()
    assert world.watcher.wait_idle(10)
    assert world.prober.calls == {device: 1}
    assert not lock.locked()


def test_a_slow_probe_is_logged(world: World, caplog: pytest.LogCaptureFixture) -> None:
    world.watcher.probe_timeout = 0.0
    world.plug("cu.usbmodem1", follower(), serial="S")
    world.look()
    with caplog.at_level(logging.WARNING, logger="monorobot.detect"):
        world.look(after_ms=1000)
    assert any("budget" in r.getMessage() for r in caplog.records)


def test_a_port_unplugged_during_its_probe_adds_nothing(world: World) -> None:
    world.plug("cu.usbmodem1", follower(), serial="GONE")
    world.prober.gate.clear()
    world.look()
    world.clock[0] += 1000
    world.watcher.tick()
    assert world.prober.probing.wait(10)
    world.comports.unplug("cu.usbmodem1")
    world.clock[0] += 1000
    world.watcher.tick()
    world.prober.gate.set()
    assert world.watcher.wait_idle(10)
    assert world.store.list() == []


def test_another_program_on_a_saved_robots_port_reads_busy(world: World) -> None:
    device = world.plug("cu.usbmodem1", follower(), serial="SHARED")
    world.look()
    world.look(after_ms=1000)
    world.events.take()
    with hold(device):
        world.look(after_ms=5000)
        assert world.robot("usb-SHARED")["state"] == "busy"
        assert world.events.take() == [("changed", "usb-SHARED", "busy")]
    world.look(after_ms=5000)
    assert world.robot("usb-SHARED")["state"] == "ready"


def test_a_saved_robot_on_a_generic_chip_is_never_opened_to_check_it(world: World) -> None:
    """An open raises DTR and the close drops it, which can reset a controller on the board."""
    device = world.plug("cu.usbserial-AL5D", None, serial="A9X1", ids=FTDI)
    world.store.put(StoredRobot(
        id="usb-A9X1", type="lynxmotion_al5d", name="AL5D arm", via="usb",
        usb={"serial_number": "A9X1", "vid": "0403", "pid": "6015", "location": "20-1.2"}, port=device,
    ))
    opened: list[str] = []
    world.watcher._busy_check = lambda path: opened.append(path) or True
    world.look()
    assert world.robot("usb-A9X1")["connected"] is True
    for _ in range(3):
        world.look(after_ms=5000)
    assert (opened, world.prober.total()) == ([], 0)
    assert world.robot("usb-A9X1")["state"] == "ready"
    listed = list_ports(world.comports, world.watcher._busy_check, robot_for=lambda port: "usb-A9X1")
    assert [(p.robot_id, p.busy) for p in listed] == [("usb-A9X1", False)]
    assert opened == []


def test_a_port_serve_drives_is_never_opened_to_check_it(world: World) -> None:
    device = world.plug("cu.usbmodem1", follower(), serial="RUNNING")
    world.look()
    world.look(after_ms=1000)
    world.runs.activity["usb-RUNNING"] = RobotActivity(state="running", run_id="r_3f9a1c7be2d4")
    assert world.robots.serve_ports() == {device}
    opened: list[str] = []
    world.watcher._busy_check = lambda path: opened.append(path) or True
    with hold(device):
        world.look(after_ms=5000)
    assert opened == []
    assert world.robot("usb-RUNNING")["state"] == "running"
    assert list_ports(world.comports, world.watcher._busy_check, world.robots.serve_ports())[0].busy is True
    assert opened == []


def test_scan_now_says_what_was_found_lost_and_changed(world: World) -> None:
    first = world.plug("cu.usbmodem1", follower(), serial="ONE")
    world.plug("cu.usbmodem2", leader(), serial="TWO")
    world.look()
    world.look(after_ms=1000)
    world.events.take()
    before = world.robots.scanned_at

    world.plug("cu.usbmodem3", follower(), serial="THREE")
    world.look()
    world.comports.unplug("cu.usbmodem2")
    world.prober.boards[first] = leader()
    world.clock[0] += 1000
    assert world.watcher.scan_now() == {"found": ["usb-THREE"], "lost": ["usb-TWO"], "changed": ["usb-ONE"]}
    assert world.robot("usb-ONE")["type"] == "hf_so101_leader"
    assert world.robots.scanned_at == world.clock[0] > before
    assert world.watcher.scan_now() == {"found": [], "lost": [], "changed": []}


def test_scan_now_waits_for_a_port_plugged_just_before_to_settle_then_probes_it(world: World) -> None:
    world.plug("cu.usbmodem1", follower(), serial="FRESH")
    plugged_at = world.clock[0]
    assert world.watcher.scan_now() == {"found": ["usb-FRESH"], "lost": [], "changed": []}
    assert world.prober.total() == 1
    assert 500 <= world.clock[0] - plugged_at <= 550
    assert world.events.take() == [("found", "usb-FRESH", "ready")]
    world.look(after_ms=1000)
    assert world.prober.total() == 1


def test_scan_now_waits_only_for_the_rest_of_a_settle_a_look_began(world: World) -> None:
    world.plug("cu.usbmodem1", follower(), serial="FRESH")
    world.look()
    world.clock[0] += 300
    assert world.watcher.scan_now() == {"found": ["usb-FRESH"], "lost": [], "changed": []}
    assert world.slept == [pytest.approx(0.205)]
    world.slept.clear()
    assert world.watcher.scan_now() == {"found": [], "lost": [], "changed": []}
    assert world.slept == [] and world.prober.total() == 2


def test_scan_now_never_waits_for_a_port_it_would_not_probe(world: World) -> None:
    world.plug("cu.usbserial-AL5D", None, serial="A9X1", ids=FTDI)
    world.store.put(StoredRobot(id="usb-HAND", type="hf_so101_leader", name="Mine", via="usb",
                                usb={"serial_number": "HAND", "vid": "1a86", "pid": "55d3", "location": "20-1"},
                                role_source="type"))
    world.plug("cu.usbmodem1", leader(), serial="HAND")
    world.watcher.scan_now()
    assert (world.slept, world.prober.total()) == ([], 0)
    assert world.robot("usb-HAND")["connected"] is True


def test_a_port_unplugged_while_a_scan_waits_is_neither_probed_nor_found(world: World) -> None:
    world.plug("cu.usbmodem1", follower(), serial="BRIEF")
    world.while_asleep.append(lambda: world.comports.unplug("cu.usbmodem1"))
    assert world.watcher.scan_now() == {"found": [], "lost": [], "changed": []}
    assert world.prober.total() == 0 and world.store.list() == []


needs_denial = pytest.mark.skipif(not can_be_denied(), reason="root opens a mode-000 file anyway")


def _denied_logs(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if "may not open it" in r.getMessage()]


@needs_denial
def test_a_denied_port_is_kept_as_denied_logged_once_and_probed_once_let_in(
    world: World, caplog: pytest.LogCaptureFixture,
) -> None:
    world.robots.watcher = world.watcher
    device = world.plug("ttyACM0", follower(), serial=FOLLOWER_SERIAL, location="1-1.2:1.0")
    deny(device)
    with caplog.at_level(logging.INFO, logger="monorobot.detect"):
        world.look()
        world.look(after_ms=500)
        assert _denied_logs(caplog) == []
        for _ in range(4):
            world.look(after_ms=1000)
        assert world.prober.total() == 0 and world.events.take() == []
        assert len(_denied_logs(caplog)) == 1
        assert [p.access for p in world.robots.ports()] == ["denied"]
        assert world.watcher.next_wait() == world.watcher.interval
        allow(device)
        let_in_at = world.clock[0]
        world.look(after_ms=1000)
    assert world.prober.total() == 1 and world.clock[0] - let_in_at <= 2000
    assert world.events.take() == [("found", "usb-5B3D050214", "ready")]
    assert any("may open it now" in r.getMessage() for r in caplog.records)


@needs_denial
def test_a_saved_robot_on_a_denied_port_needs_setup_for_access(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    device = world.plug("ttyACM0", follower(), serial=FOLLOWER_SERIAL, location="1-1.2:1.0")
    world.store.put(StoredRobot(id="usb-5B3D050214", type="hf_so101_follower", name="Lefty", via="usb",
                                usb={"serial_number": FOLLOWER_SERIAL, "location": "1-1.2:1.0"}, port=device,
                                role_source="type"))
    deny(device)
    world.look()
    assert (world.robot("usb-5B3D050214")["state"], world.robots.setup_reason("usb-5B3D050214")) == ("ready", None)
    world.look(after_ms=1000)
    lefty = world.robot("usb-5B3D050214")
    assert (lefty["connected"], lefty["state"], lefty["setup"]) == (
        True, "needs_setup", {"reason": "access", "job_id": None, **access_fix(device).info()})
    assert world.robots.setup_reason("usb-5B3D050214") == "access"
    with monkeypatch.context() as linux:
        linux.setattr("sys.platform", "linux")
        linux.setattr("monorobot.detect.access.rule_installed", lambda _dirs=(): False)
        assert world.robot("usb-5B3D050214")["setup"] == {
            "reason": "access", "job_id": None, "fix": "rule", "command": rule_command()}
    allow(device)
    world.look(after_ms=1000)
    assert (world.robot("usb-5B3D050214")["state"], world.robot("usb-5B3D050214")["setup"]) == ("ready", None)
    world.comports.unplug("ttyACM0")
    deny(device)
    world.look(after_ms=1000)
    assert world.robots.setup_reason("usb-5B3D050214") is None
    assert [e[2] for e in world.events.take()] == ["needs_setup", "ready", "offline"]


@needs_denial
def test_a_port_denied_for_its_first_half_second_is_found_with_no_denied_state(
    world: World, caplog: pytest.LogCaptureFixture,
) -> None:
    """udev's rule and ACL land a moment after pyserial lists a new ttyACM."""
    world.robots.watcher = world.watcher
    device = world.plug("ttyACM0", follower(), serial=FOLLOWER_SERIAL, location="1-1.2:1.0")
    deny(device)
    with caplog.at_level(logging.INFO, logger="monorobot.detect"):
        world.look()
        assert [p.access for p in world.robots.ports()] == ["ok"]
        world.look(after_ms=500)
        assert [p.access for p in world.robots.ports()] == ["ok"]
        assert world.prober.total() == 0
        allow(device)
        world.look(after_ms=500)
    assert world.events.take() == [("found", "usb-5B3D050214", "ready")]
    assert _denied_logs(caplog) == []


def test_a_probe_refused_in_the_ports_first_second_is_tried_again(world: World) -> None:
    from monorobot.detect.serial_open import port_error

    device = world.plug("ttyACM0", follower(), serial=FOLLOWER_SERIAL, location="1-1.2:1.0")
    world.prober.errors[device] = port_error(device, PermissionError(13, "Permission denied"))
    world.look()
    world.look(after_ms=500)
    assert world.prober.total() == 1 and world.events.take() == []
    del world.prober.errors[device]
    world.look(after_ms=500)
    assert world.prober.total() == 2
    assert world.events.take() == [("found", "usb-5B3D050214", "ready")]


def _plug_linux_arm(world: World, n: int = 0, servos: Any = None, **kwargs: Any) -> str:
    info = world.comports.plug_linux(n, serial=FOLLOWER_SERIAL, **kwargs)
    world.prober.boards[info.device] = follower() if servos is None else servos
    return info.device


def test_an_arm_in_linux_shape_is_found_by_its_ttyacm_and_sysfs_place(world: World) -> None:
    device = _plug_linux_arm(world)
    link = world.comports.by_id(FOLLOWER_SERIAL)
    assert Path(device).name == "ttyACM0" and link.resolve() == Path(device).resolve()
    assert [p.device for p in read_ports(world.comports)] == [device]
    world.look()
    world.look(after_ms=1000)
    assert world.events.take() == [("found", "usb-5B3D050214", "ready")]
    lefty = world.robot("usb-5B3D050214")
    assert lefty["port"] == device
    assert lefty["usb"] == {"serial_number": FOLLOWER_SERIAL, "vid": "1a86", "pid": "55d3",
                            "location": LINUX_LOCATION}


def test_a_driver_that_opened_the_by_id_link_holds_the_same_lock(world: World) -> None:
    device = _plug_linux_arm(world)
    with hold(str(world.comports.by_id(FOLLOWER_SERIAL))):
        assert port_busy(device) is True
        world.look()
        world.look(after_ms=1000)
        assert world.prober.total() == 0
    world.look(after_ms=2000)
    assert world.events.take() == [("found", "usb-5B3D050214", "ready")]


def test_a_replug_while_ttyacm0_is_still_held_is_ttyacm1_with_one_robot_id(world: World) -> None:
    """The kernel can't reuse ttyACM0 while an app still holds it open, so the arm comes back as ttyACM1."""
    first = _plug_linux_arm(world)
    world.look()
    world.look(after_ms=1000)
    assert world.events.take() == [("found", "usb-5B3D050214", "ready")]
    with hold(first):
        world.comports.unplug("ttyACM0")
        second = _plug_linux_arm(world, 1)
        world.look(after_ms=1000)
        lefty = world.robot("usb-5B3D050214")
        assert (lefty["port"], lefty["connected"], lefty["state"]) == (second, True, "ready")
        assert world.comports.by_id(FOLLOWER_SERIAL).resolve() == Path(second).resolve()
        world.comports.unplug("ttyACM1")
        world.look(after_ms=1000)
        assert world.robot("usb-5B3D050214")["state"] == "offline"
        third = _plug_linux_arm(world, 2)
        world.look(after_ms=1000)
        world.look(after_ms=1000)
    lefty = world.robot("usb-5B3D050214")
    assert (lefty["port"], lefty["state"]) == (third, "ready")
    assert [r.id for r in world.store.list()] == ["usb-5B3D050214"]
    events = world.events.take()
    assert {e[1] for e in events} == {"usb-5B3D050214"}
    assert [e[0] for e in events].count("lost") == 1 and "found" not in [e[0] for e in events]


@pytest.mark.skipif(not can_be_denied(), reason="root opens a mode-000 file anyway")
def test_a_linux_arm_refused_for_its_first_half_second_is_found_with_no_denied_state(world: World) -> None:
    """udev's rule lands a moment after pyserial lists ttyACM0, and an open gets EACCES until then."""
    device = _plug_linux_arm(world)
    deny(device)
    world.look()
    world.look(after_ms=500)
    assert world.robots.setup_reason("usb-5B3D050214") is None and world.prober.total() == 0
    allow(device)
    world.look(after_ms=500)
    assert world.events.take() == [("found", "usb-5B3D050214", "ready")]


def test_an_arm_that_does_not_answer_just_after_its_plug_is_asked_once_more_after_3_s(world: World) -> None:
    """ModemManager may probe a new ttyACM at the same moment, and the arm does not answer during that overlap."""
    device = _plug_linux_arm(world, servos={})
    world.look()
    world.look(after_ms=1000)
    assert world.prober.calls == {device: 1} and world.events.take() == []
    world.prober.boards[device] = follower()
    world.look(after_ms=1000)
    world.look(after_ms=1000)
    assert world.prober.calls == {device: 1}
    world.look(after_ms=NO_ANSWER_RETRY_MS - 2000)
    assert world.prober.calls == {device: 2}
    assert world.events.take() == [("found", "usb-5B3D050214", "ready")]


def test_an_arm_that_never_answers_is_asked_twice_then_remembered(world: World) -> None:
    device = _plug_linux_arm(world, servos={})
    world.look()
    for _ in range(10):
        world.look(after_ms=1000)
    assert world.prober.calls == {device: 2} and world.store.list() == []
    world.prober.boards[device] = follower()
    world.look(after_ms=1000)
    assert world.prober.calls == {device: 2}
    assert world.watcher.scan_now()["found"] == ["usb-5B3D050214"]


def test_a_no_answer_after_the_first_3_s_is_remembered_at_once(world: World) -> None:
    device = _plug_linux_arm(world, servos={})
    with hold(device):
        world.look()
        world.look(after_ms=1000)
        assert world.prober.total() == 0
    world.look(after_ms=NO_ANSWER_WINDOW_MS)
    assert world.prober.calls == {device: 1}
    for _ in range(6):
        world.look(after_ms=1000)
    assert world.prober.calls == {device: 1}


def test_one_board_under_two_names_is_one_port_and_usbmodem_is_kept(
    world: World, monkeypatch: pytest.MonkeyPatch,
) -> None:
    world.comports.plug("cu.wchusbserial5B3D0502141", serial=FOLLOWER_SERIAL, location="20-1.2")
    world.comports.plug("cu.usbmodem5B3D0502141", serial=FOLLOWER_SERIAL, location="20-1.2")
    world.comports.plug("cu.wchusbserial1410", serial=None, location="20-1.1", ids=CH340)
    world.comports.plug("cu.usbserial1410", serial=None, location="20-1.1", ids=CH340)
    world.comports.plug("cu.Bluetooth-Incoming-Port", serial=None, location=None, ids=None,
                        description="n/a", product=None)
    with monkeypatch.context() as mac:
        mac.setattr("sys.platform", "darwin")
        names = [Path(p.device).name for p in read_ports(world.comports)]
    assert names == ["cu.Bluetooth-Incoming-Port", "cu.usbmodem5B3D0502141", "cu.wchusbserial1410"]
    world.prober.boards[str(world.comports.folder / "cu.usbmodem5B3D0502141")] = follower()
    world.look()
    world.look(after_ms=1000)
    assert world.prober.calls == {str(world.comports.folder / "cu.usbmodem5B3D0502141"): 1}


def _plug_a_linux_machine(world: World) -> tuple[str, str]:
    arm = world.comports.plug_linux(0, serial=FOLLOWER_SERIAL).device
    lidar = world.comports.plug("ttyUSB0", serial="0001", location="1-1.4:1.0", ids=CP2102,
                                description="CP2102 USB to UART Bridge Controller").device
    for name in ("ttyS0", "ttyS4"):
        world.comports.plug(name, serial=None, location=None, ids=None, description="n/a", product=None)
    return arm, lidar


def test_on_linux_ports_with_no_usb_ids_are_left_out(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    arm, lidar = _plug_a_linux_machine(world)
    monkeypatch.setattr("sys.platform", "linux")
    assert [p.device for p in read_ports(world.comports)] == [arm, lidar]
    listed = {p.device: p for p in list_ports(world.comports, port_busy)}
    assert list(listed) == [arm, lidar]
    assert (listed[arm].known, listed[lidar].known, listed[lidar].usb_id) == (
        {"family": "hf_so101", "auto": True}, None, "10c4:ea60")
    assert listed[lidar].busy is False


def test_off_linux_a_port_with_no_usb_ids_is_still_listed(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    arm, lidar = _plug_a_linux_machine(world)
    monkeypatch.setattr("sys.platform", "darwin")
    assert [Path(p.device).name for p in read_ports(world.comports)] == ["ttyACM0", "ttyS0", "ttyS4", "ttyUSB0"]


def test_a_port_in_its_documented_shape(world: World) -> None:
    device = world.comports.plug("cu.usbmodem5B3D0502141", serial=FOLLOWER_SERIAL, location="20-1.2").device
    world.store.put(StoredRobot(id="usb-5B3D050214", type="hf_so101_follower", name="Lefty", via="usb",
                                usb={"serial_number": FOLLOWER_SERIAL, "location": "20-1.2"}, port=device))
    listed = list_ports(world.comports, port_busy, robot_for=lambda p: "usb-5B3D050214")
    assert [p.to_dict() for p in listed] == [{
        "device": device, "vid": "1a86", "pid": "55d3", "serial_number": FOLLOWER_SERIAL, "location": "20-1.2",
        "description": "USB Single Serial", "manufacturer": "", "product": "USB Single Serial",
        "known": {"family": "hf_so101", "auto": True}, "busy": False, "access": "ok",
        "robot_id": "usb-5B3D050214",
    }]
    with hold(device):
        assert list_ports(world.comports, port_busy)[0].busy is True


def test_ports_from_pyserial_ids_and_text() -> None:
    class Info:
        device = "/dev/cu.usbmodem1"
        vid, pid = 0x1A86, 0x55D3
        serial_number = " 5B3D "
        location = ""
        description = None
        manufacturer = "QinHeng"
        product = None

    port = port_of(Info())
    assert (port.vid, port.pid, port.serial_number, port.location, port.description, port.manufacturer) == (
        "1a86", "55d3", "5B3D", None, "", "QinHeng",
    )
    assert port.usb_id == "1a86:55d3" and port.auto and port.board == "serial:5B3D"
    assert Port(device="/dev/cu.debug").usb_id is None
    assert Port(device="/dev/cu.debug").board == "device:/dev/cu.debug"


def test_the_busy_check_on_a_missing_device_is_not_busy(real_ports: None, tmp_path: Path) -> None:
    assert port_busy(str(tmp_path / "gone")) is False


def test_sim_only_lists_nothing_opens_nothing_and_keeps_the_watcher_off(tmp_path: Path) -> None:
    assert switches.sim_only()
    comports = FakeComports(tmp_path)
    comports.plug("cu.usbmodem5B3D0502141", serial=FOLLOWER_SERIAL)
    prober = FakeProber(boards={comports.ports[0].device: follower()})
    opened: list[str] = []
    assert list_ports(comports, lambda device: opened.append(device) or False) == []
    assert port_busy(comports.ports[0].device) is False
    robots = RobotsService(EventBus(), RobotStore())
    watcher = UsbWatcher(robots, comports, prober, clock=lambda: START)
    watcher.start()
    assert not watcher.running
    assert watcher.tick().to_dict() == {"found": [], "lost": [], "changed": []}
    assert watcher.scan_now() == {"found": [], "lost": [], "changed": []}
    assert (comports.calls, prober.total(), opened) == (0, 0, [])
    assert ServeDeps().comports() == []


def test_serve_starts_the_watcher_only_when_the_switches_allow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                               switch_env) -> None:
    comports = FakeComports(tmp_path)
    prober = FakeProber()
    deps = ServeDeps(comports=comports, open_serial=prober.open_serial)

    def started() -> bool:
        server = EngineServer(deps=deps)
        server.start()
        try:
            return server.usb_watcher.running
        finally:
            server.stop()

    assert started() is False
    switch_env(MONOROBOT_USB_WATCH="0")
    assert started() is False
    assert comports.calls == 0
    past_the_interlock(monkeypatch)
    assert started() is True
    view = types.SimpleNamespace(sim_only=lambda: False, usb_watch_enabled=lambda: False)
    monkeypatch.setattr("monorobot.serve.server.switches", view)
    assert started() is False


def test_serve_finds_an_arm_with_its_own_watcher(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    past_the_interlock(monkeypatch)
    comports = FakeComports(tmp_path)
    device = comports.plug("cu.usbmodem5B3D0502141", serial=FOLLOWER_SERIAL).device
    prober = FakeProber(boards={device: follower()})
    server = EngineServer(deps=ServeDeps(comports=comports, open_serial=prober.open_serial))
    server.usb_watcher.interval = 0.05
    server.usb_watcher._settle_ms = 0
    found = threading.Event()
    sub, _, _ = server.bus.subscribe(topics=("robots",))
    server.start()
    try:
        deadline = 100
        while deadline and not found.is_set():
            event = sub.next(timeout=0.1)
            if event is not None and event.data.get("event") == "found":
                found.set()
            deadline -= 1
        assert found.is_set()
        assert server.robots.payload("usb-5B3D050214")["type"] == "hf_so101_follower"
        assert len(prober.ports) == 1 and prober.ports[0].closed
    finally:
        server.stop()
    assert not server.usb_watcher.running


LEFT_SERIAL, RIGHT_SERIAL = "5B3D050214", "5A7A017927"
SET_ID = f"usb-set-{LEFT_SERIAL}"


def _store_set(world: World, *, left_port: str = "/dev/cu.old-left", right_port: str = "/dev/cu.old-right") -> None:
    world.store.put(StoredRobot(
        id=SET_ID, type="hf_so101_bimanual", name="Pair", via="usb", role_source="type",
        devices=[
            {"setting": "left_port", "port": left_port, "calibration_id": f"usb-{LEFT_SERIAL}",
             "usb": {"serial_number": LEFT_SERIAL, "vid": "1a86", "pid": "55d3", "location": "20-1.2"}},
            {"setting": "right_port", "port": right_port, "calibration_id": f"usb-{RIGHT_SERIAL}",
             "usb": {"serial_number": RIGHT_SERIAL, "vid": "1a86", "pid": "55d3", "location": "20-1.3"}},
        ],
        added_at=START - 10_000, last_seen_at=START - 5_000,
    ))
    world.robots.refresh()


def _plug_set(world: World) -> tuple[str, str]:
    left = world.plug("cu.usbmodem5B3D0502141", follower(), serial=LEFT_SERIAL, location="20-1.2")
    right = world.plug("cu.usbmodem5A7A0179271", follower(), serial=RIGHT_SERIAL, location="20-1.3")
    world.look()
    world.look(after_ms=1000)
    return left, right


def _arms(world: World) -> dict[str, dict[str, Any]]:
    return {arm["setting"]: arm for arm in world.robot(SET_ID)["devices"]}


def test_a_sets_boards_are_never_added_as_single_arms(world: World) -> None:
    _store_set(world)
    left, right = _plug_set(world)
    events = world.events.take()
    assert events and events[-1] == ("changed", SET_ID, "ready")
    assert not [e for e in events if e[0] == "found"]
    assert world.store.ids() == [SET_ID]
    assert world.prober.total() == 0                          # neither board is probed on its own
    pair = world.robot(SET_ID)
    assert (pair["port"], pair["usb"], pair["connected"]) == (None, None, True)
    assert {s: (a["port"], a["connected"], a["busy"], a["access"]) for s, a in _arms(world).items()} == {
        "left_port": (left, True, False, "ok"), "right_port": (right, True, False, "ok")}
    # A scan probes everything it would, and still adds neither.
    world.watcher.scan_now()
    assert world.store.ids() == [SET_ID] and world.prober.total() == 0


def test_one_board_out_makes_the_set_offline_and_lost_is_sent_once(world: World) -> None:
    heard: list[str] = []
    world.watcher.on_lost(heard.append)
    _store_set(world)
    _plug_set(world)
    world.events.take()
    world.comports.unplug("cu.usbmodem5A7A0179271")
    world.look(after_ms=1000)
    assert world.events.take() == [("lost", SET_ID, "offline")]
    assert heard == [SET_ID]
    assert {s: a["connected"] for s, a in _arms(world).items()} == {"left_port": True, "right_port": False}
    world.comports.unplug("cu.usbmodem5B3D0502141")
    world.look(after_ms=1000)
    assert world.events.take() == [("changed", SET_ID, "offline")]
    assert heard == [SET_ID]                                  # once
    assert world.store.ids() == [SET_ID]


def test_a_board_back_under_another_name_updates_that_arm_only(world: World) -> None:
    _store_set(world)
    left, _right = _plug_set(world)
    world.events.take()
    world.comports.unplug("cu.usbmodem5A7A0179271")
    world.look(after_ms=1000)
    moved = world.plug("cu.usbmodem5A7A0179273", follower(), serial=RIGHT_SERIAL, location="20-1.4")
    world.look(after_ms=1000)
    assert world.events.take()[-1] == ("changed", SET_ID, "ready")
    stored = world.store.get(SET_ID)
    assert stored is not None and [d["port"] for d in stored.devices] == [left, moved]
    assert stored.port is None and stored.usb is None
    assert world.prober.total() == 0


def test_another_program_on_one_arms_port_makes_the_set_busy(world: World) -> None:
    _store_set(world)
    left, right = _plug_set(world)
    world.events.take()
    with hold(right):
        world.look(after_ms=5000)
        assert world.robot(SET_ID)["state"] == "busy"
        assert {s: a["busy"] for s, a in _arms(world).items()} == {"left_port": False, "right_port": True}
    world.look(after_ms=5000)
    assert world.robot(SET_ID)["state"] == "ready"
    assert world.robots.serve_ports() == set()
    world.runs.activity[SET_ID] = RobotActivity(state="running", run_id="r_3f9a1c7be2d4")
    assert world.robots.serve_ports() == {left, right}


@needs_denial
def test_a_denied_arm_makes_the_set_need_setup_and_names_the_arm(world: World) -> None:
    _store_set(world)
    left = world.plug("ttyACM0", follower(), serial=LEFT_SERIAL, location="20-1.2")
    world.plug("ttyACM1", follower(), serial=RIGHT_SERIAL, location="20-1.3")
    deny(left)
    world.look()
    world.look(after_ms=1000)
    pair = world.robot(SET_ID)
    assert (pair["state"], pair["setup"]) == (
        "needs_setup", {"reason": "access", "job_id": None, **access_fix(left).info(), "setting": "left_port"})
    assert {s: a["access"] for s, a in _arms(world).items()} == {"left_port": "denied", "right_port": "ok"}
    allow(left)
    world.look(after_ms=1000)
    assert world.robot(SET_ID)["state"] == "ready"


def test_a_single_arm_whose_board_a_set_claims_reads_offline_and_never_runs(world: World) -> None:
    """As after an older engine found the arm again on its own: it is never deleted on its own."""
    world.store.put(StoredRobot(
        id=f"usb-{LEFT_SERIAL}", type="hf_so101_follower", name="Lefty", via="usb", role_source="probe",
        usb={"serial_number": LEFT_SERIAL, "vid": "1a86", "pid": "55d3", "location": "20-1.2"},
        port="/dev/cu.old-left",
    ))
    _store_set(world)
    _plug_set(world)
    lefty = world.robot(f"usb-{LEFT_SERIAL}")
    assert (lefty["state"], lefty["connected"], lefty["setup"]) == (
        "offline", False, {"reason": "in_set", "job_id": None, "robot_id": SET_ID})
    assert world.robot(SET_ID)["state"] == "ready"
    assert world.store.ids() == [f"usb-{LEFT_SERIAL}", SET_ID]

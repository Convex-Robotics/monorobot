"""``monorobot.serve.robots``: the API's ``Robot``, its live state and the ``robots`` events."""

from __future__ import annotations

import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from monorobot.detect.store import RobotStore, StoredRobot
from monorobot.detect.types import robot_type
from monorobot.hal.adapters.sim_so101 import _state
from monorobot.serve import robots as robots_module
from monorobot.serve.api import ApiError
from monorobot.serve.deps import ServeDeps
from monorobot.serve.robots import (
    ROBOT_FIELDS,
    RobotActivity,
    RobotsService,
    ServeUse,
    lerobot_calibration_root,
    robot_in_use,
)

pytestmark = pytest.mark.unit

# The API's Robot fields, in order.
CONTRACT_FIELDS = [
    "id", "type", "name", "via", "port", "host", "net_port", "usb", "calibration", "cameras", "role_source",
    "detection", "added_at", "last_seen_at", "connected", "runnable", "state", "state_since", "kept", "run_id",
    "job_id", "setup", "hold_unknown", "at_rest", "devices",
]
START = 1_791_800_000_000
USB = {"serial_number": "5B3D050214", "vid": "1a86", "pid": "55d3", "location": "20-1.2"}


class FakeBus:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    def publish(self, topic: str, data: dict[str, Any]) -> None:
        self.events.append((topic, data))

    def take(self) -> list[tuple[str, str, str]]:
        out = [(d["event"], d["robot"]["id"], d["robot"]["state"]) for _, d in self.events]
        assert all(topic == "robots" for topic, _ in self.events)
        self.events.clear()
        return out


class FakeJobs:
    def __init__(self) -> None:
        self.jobs: list[dict[str, Any]] = []

    def list_jobs(self, *, active: bool = False) -> list[dict[str, Any]]:
        assert active
        return list(self.jobs)


class FakeRuns:
    def __init__(self) -> None:
        self.activity: dict[str, Any] = {}

    def robot_activity(self, robot_id: str) -> Any:
        return self.activity.get(robot_id)


class World:
    def __init__(self) -> None:
        self.bus = FakeBus()
        self.jobs = FakeJobs()
        self.runs: FakeRuns | None = FakeRuns()
        self.clock = [START]
        self.store = RobotStore()
        self.service = RobotsService(
            self.bus, self.store, ServeDeps(clock_ms=lambda: self.clock[0]), jobs=self.jobs, runs=lambda: self.runs,
        )

    def payload(self, robot_id: str) -> dict[str, Any]:
        payload = self.service.payload(robot_id)
        assert payload is not None
        return payload

    def state(self, robot_id: str) -> str:
        return self.payload(robot_id)["state"]


@pytest.fixture
def calibration_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "lerobot-calibration"
    monkeypatch.setenv("HF_LEROBOT_CALIBRATION", str(root))
    return root


@pytest.fixture
def world(calibration_root: Path) -> World:
    return World()


@pytest.fixture
def hardware_allowed(switch_env) -> None:
    switch_env(MONOROBOT_SIM_ONLY=None)


def _usb(robot_id: str = "usb-5B3D050214", type: str = "hf_so101_follower", **changes: Any) -> StoredRobot:
    fields: dict[str, Any] = dict(
        id=robot_id, type=type, name="Lefty", via="usb", usb=dict(USB), port="/dev/cu.usbmodem5B3D0502141",
        role_source="probe", added_at=START - 5000, last_seen_at=START - 1000,
    )
    fields.update(changes)
    return StoredRobot(**fields)


def _sim(robot_id: str = "sim-follower-1", type: str = "sim_so101_follower", **changes: Any) -> StoredRobot:
    return StoredRobot(id=robot_id, type=type, name="SO-101 follower", via="sim", added_at=START, **changes)


def _sim_file(robot_id: str, **fields: Any) -> None:
    _state.update_state(_state.state_path(robot_id), fields)


def test_the_payload_has_exactly_the_contracts_fields(world: World) -> None:
    assert list(ROBOT_FIELDS) == CONTRACT_FIELDS
    world.store.put(_usb(cameras=[{"name": "wrist", "index": 1, "unique_id": "0x14", "label": "Arducam"}]))
    world.store.put(_sim())
    world.store.put(StoredRobot(id="net-192-168-1-40", type="softbank_pepper", name="Pepper", via="address",
                                host="192.168.1.40", net_port=9559))
    for payload in world.service.list():
        assert list(payload) == CONTRACT_FIELDS, payload["id"]
        json.dumps(payload)
    lefty = world.payload("usb-5B3D050214")
    assert lefty["usb"] == USB and lefty["port"] == "/dev/cu.usbmodem5B3D0502141"
    assert lefty["cameras"] == [{"name": "wrist", "index": 1, "unique_id": "0x14", "label": "Arducam"}]
    assert (lefty["run_id"], lefty["job_id"], lefty["kept"]) == (None, None, False)
    assert set(lefty["calibration"]) == {"id", "state", "at"}


def test_an_unknown_robot_has_no_payload(world: World) -> None:
    assert world.service.payload("usb-nope") is None
    assert world.service.get("usb-nope") is None
    assert world.service.setup_reason("usb-nope") is None


def test_sim_only_keeps_every_real_robot_offline_and_not_runnable(world: World) -> None:
    world.store.put(_usb())
    world.store.put(StoredRobot(id="net-pepper-local", type="softbank_pepper", name="Pepper", via="address",
                                host="pepper.local"))
    world.store.put(_sim())
    world.service.set_connected("usb-5B3D050214", True)
    for robot_id in ("usb-5B3D050214", "net-pepper-local"):
        payload = world.payload(robot_id)
        assert (payload["connected"], payload["runnable"], payload["state"]) == (False, False, "offline")
    sim = world.payload("sim-follower-1")
    assert (sim["connected"], sim["runnable"], sim["state"]) == (True, True, "ready")


def test_a_usb_robot_is_connected_while_the_watcher_says_so(world: World, hardware_allowed: None) -> None:
    world.store.put(_usb())
    assert world.payload("usb-5B3D050214")["connected"] is False
    world.service.set_connected("usb-5B3D050214", True)
    payload = world.payload("usb-5B3D050214")
    assert (payload["connected"], payload["runnable"], payload["state"]) == (True, True, "ready")
    world.service.set_connected("usb-5B3D050214", False)
    assert world.state("usb-5B3D050214") == "offline"


def test_robots_by_address_and_types_this_os_cant_run_are_not_runnable(
    world: World, hardware_allowed: None, monkeypatch: pytest.MonkeyPatch,
) -> None:
    world.store.put(StoredRobot(id="net-192-168-1-40", type="lynxmotion_al5d", name="AL5D", via="address",
                                host="192.168.1.40"))
    al5d = world.payload("net-192-168-1-40")
    assert (al5d["connected"], al5d["runnable"], al5d["state"]) == (True, False, "ready")
    world.store.put(_usb("usb-yam", type="i2rt_yam_pro_follower"))
    world.service.set_connected("usb-yam", True)
    world.store.put(_usb("usb-al5d", type="lynxmotion_al5d"))
    world.service.set_connected("usb-al5d", True)
    for system in ("Darwin", "Linux"):
        monkeypatch.setattr(platform, "system", lambda: system)
        assert (world.payload("usb-yam")["runnable"], world.payload("usb-al5d")["runnable"]) == (False, True)
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    assert (world.payload("usb-yam")["runnable"], world.payload("usb-al5d")["runnable"]) == (False, False)


def test_pepper_and_the_go2_added_by_their_address_are_runnable_where_their_drivers_work(
    world: World, hardware_allowed: None, monkeypatch: pytest.MonkeyPatch,
) -> None:
    world.store.put(StoredRobot(id="net-192-168-1-40", type="softbank_pepper", name="Pepper", via="address",
                                host="192.168.1.40"))
    world.store.put(StoredRobot(id="net-192-168-1-41", type="unitree_go2", name="Go2 EDU", via="address",
                                host="192.168.1.41"))
    monkeypatch.setattr("monorobot.robot_types._schema.environment_python", lambda: (3, 12))
    # Pepper's LibQi wheels are for a Mac with Apple silicon and Linux x86_64, the Go2's cyclonedds for any Mac too.
    for system, machine, pepper_runs, go2_runs in (("Darwin", "arm64", True, True), ("Linux", "x86_64", True, True),
                                                   ("Linux", "arm64", False, False),
                                                   ("Darwin", "x86_64", False, True)):
        monkeypatch.setattr(platform, "system", lambda s=system: s)
        monkeypatch.setattr(platform, "machine", lambda m=machine: m)
        pepper, go2 = world.payload("net-192-168-1-40"), world.payload("net-192-168-1-41")
        assert (pepper["connected"], pepper["runnable"]) == (True, pepper_runs), (system, machine)
        assert (go2["connected"], go2["runnable"]) == (True, go2_runs), (system, machine)
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    monkeypatch.setattr("monorobot.robot_types._schema.environment_python", lambda: (3, 14))
    # cyclonedds has no wheel for Python 3.14, and qi none for 3.13 or later.
    assert world.payload("net-192-168-1-41")["runnable"] is False
    assert world.payload("net-192-168-1-40")["runnable"] is False
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    assert world.payload("net-192-168-1-40")["runnable"] is False


def test_pepper_by_address_is_not_runnable_in_the_sim_only_engine(world: World) -> None:
    world.store.put(StoredRobot(id="net-192-168-1-40", type="softbank_pepper", name="Pepper", via="address",
                                host="192.168.1.40"))
    assert world.payload("net-192-168-1-40")["runnable"] is False


def test_health_lists_runs_by_address_and_run_input() -> None:
    from monorobot.serve.routes import all_capabilities

    words = all_capabilities()
    assert "robots_by_address" in words and "run_input" in words
    assert words.index("lower_kinds") == words.index("release") + 1


def test_a_simulated_arm_follows_its_state_file(world: World) -> None:
    world.store.put(_sim())
    assert world.payload("sim-follower-1")["connected"] is True
    _sim_file("sim-follower-1", connected=False)
    assert world.state("sim-follower-1") == "offline"
    _sim_file("sim-follower-1", connected=True, joints_deg=[0, 0, 0, 0, 0])
    assert world.state("sim-follower-1") == "ready"
    _state.state_path("sim-follower-1").write_text("{broken")
    assert world.payload("sim-follower-1")["connected"] is True


def test_so101_calibration_states(world: World, calibration_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    world.store.put(_usb())
    world.store.put(_usb("usb-LEADER", type="hf_so101_leader", calibration_id="usb-LEADER"))
    follower = world.payload("usb-5B3D050214")["calibration"]
    assert follower == {"id": "usb-5B3D050214", "state": "default", "at": None}

    path = calibration_root / "robots" / "so_follower" / "usb-5B3D050214.json"
    path.parent.mkdir(parents=True)
    path.write_text("{}")
    os.utime(path, (1_791_800_100, 1_791_800_100))
    assert world.payload("usb-5B3D050214")["calibration"] == {
        "id": "usb-5B3D050214", "state": "calibrated", "at": 1_791_800_100_000,
    }
    # The leader's file lives under teleoperators/so_leader, never next to the follower's.
    (calibration_root / "robots" / "so_follower" / "usb-LEADER.json").write_text("{}")
    assert world.payload("usb-LEADER")["calibration"]["state"] == "default"
    leader = calibration_root / "teleoperators" / "so_leader" / "usb-LEADER.json"
    leader.parent.mkdir(parents=True)
    leader.write_text("{}")
    assert world.payload("usb-LEADER")["calibration"]["state"] == "calibrated"


def test_a_copy_of_the_packaged_default_reads_default_until_the_arm_is_calibrated(
    world: World, calibration_root: Path,
) -> None:
    packaged = robots_module._PACKAGED_CALIBRATIONS
    world.store.put(_usb())
    world.store.put(_usb("usb-LEADER", type="hf_so101_leader"))
    path = calibration_root / "robots" / "so_follower" / "usb-5B3D050214.json"
    path.parent.mkdir(parents=True)
    shutil.copyfile(packaged / "follower_default.json", path)
    default = {"id": "usb-5B3D050214", "state": "default", "at": None}
    assert world.payload("usb-5B3D050214")["calibration"] == default
    path.write_text(json.dumps(json.loads(path.read_text())))
    assert world.payload("usb-5B3D050214")["calibration"] == default
    leader = calibration_root / "teleoperators" / "so_leader" / "usb-LEADER.json"
    leader.parent.mkdir(parents=True)
    shutil.copyfile(packaged / "leader_default.json", leader)
    assert world.payload("usb-LEADER")["calibration"]["state"] == "default"

    values = json.loads(path.read_text())
    values["shoulder_pan"]["homing_offset"] += 7
    path.write_text(json.dumps(values, indent=4))
    os.utime(path, (1_791_800_200, 1_791_800_200))
    assert world.payload("usb-5B3D050214")["calibration"] == {
        "id": "usb-5B3D050214", "state": "calibrated", "at": 1_791_800_200_000,
    }
    leader.write_text("not json")
    assert world.payload("usb-LEADER")["calibration"]["state"] == "calibrated"


def test_a_calibration_id_other_than_the_robot_id(world: World, calibration_root: Path) -> None:
    world.store.put(_usb(calibration_id="hf_so101_follower"))
    path = calibration_root / "robots" / "so_follower" / "hf_so101_follower.json"
    path.parent.mkdir(parents=True)
    path.write_text("{}")
    assert world.payload("usb-5B3D050214")["calibration"]["id"] == "hf_so101_follower"
    assert world.payload("usb-5B3D050214")["calibration"]["state"] == "calibrated"


def test_a_missing_calibration_needs_setup(
    world: World, hardware_allowed: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Every built-in type ships a default; a type without one would be in this case.
    monkeypatch.setattr(robots_module, "_PACKAGED_CALIBRATIONS", tmp_path / "none-shipped")
    world.store.put(_usb())
    world.service.set_connected("usb-5B3D050214", True)
    payload = world.payload("usb-5B3D050214")
    assert payload["calibration"]["state"] == "missing"
    assert (payload["state"], payload["setup"]) == ("needs_setup", {"reason": "calibration", "job_id": None})
    assert world.service.setup_reason("usb-5B3D050214") == "calibration"


def test_types_without_calibration_and_simulated_arms(world: World) -> None:
    world.store.put(StoredRobot(id="usb-al5d", type="lynxmotion_al5d", name="AL5D arm", via="usb"))
    assert world.payload("usb-al5d")["calibration"] == {"id": "usb-al5d", "state": "none", "at": None}
    world.store.put(_sim())
    assert world.payload("sim-follower-1")["calibration"] == {"id": "sim-follower-1", "state": "default", "at": None}
    _sim_file("sim-follower-1", calibrated_at=START + 7)
    assert world.payload("sim-follower-1")["calibration"] == {
        "id": "sim-follower-1", "state": "calibrated", "at": START + 7,
    }


def test_an_unsure_probe_asks_for_the_role_until_the_user_answers(world: World, hardware_allowed: None) -> None:
    unsure = {"usb_id": "1a86:55d3", "port": "/dev/cu.x", "motors_answered": [1, 2, 3, 4, 5, 6], "missing": [],
              "volts": 5.0, "role": "unsure", "rule": None}
    world.store.put(_usb(detection=unsure))
    world.service.set_connected("usb-5B3D050214", True)
    payload = world.payload("usb-5B3D050214")
    assert (payload["state"], payload["setup"]) == ("needs_setup", {"reason": "role", "job_id": None})
    world.store.update("usb-5B3D050214", role_source="user")
    payload = world.payload("usb-5B3D050214")
    assert (payload["state"], payload["setup"]) == ("ready", None)


def test_setup_shows_only_in_needs_setup_but_the_reason_is_always_known(world: World, hardware_allowed: None) -> None:
    world.store.put(_usb(detection={"role": "unsure"}, state="holding"))
    world.service.set_connected("usb-5B3D050214", True)
    payload = world.payload("usb-5B3D050214")
    assert (payload["state"], payload["setup"]) == ("holding", None)
    assert world.service.setup_reason("usb-5B3D050214") == "role"


@pytest.mark.parametrize("connected, busy, run, expected", [
    (True, False, None, True),
    (False, False, None, False),
    (True, True, None, False),
    (True, False, "running", False),
])
def test_at_rest_shows_only_while_the_payload_says_holding(
    world: World, hardware_allowed: None, connected: bool, busy: bool, run: str | None, expected: bool,
) -> None:
    world.store.put(_usb(state="holding", at_rest=True))
    world.service.set_connected("usb-5B3D050214", connected)
    world.service.set_busy("usb-5B3D050214", busy)
    if run is not None:
        assert world.runs is not None
        world.runs.activity["usb-5B3D050214"] = RobotActivity(state=run, run_id="r_3f9a1c7be2d4")
    assert world.payload("usb-5B3D050214")["at_rest"] is expected


def test_at_rest_is_false_for_a_robot_no_lower_folded(world: World, hardware_allowed: None) -> None:
    world.store.put(_usb(state="holding"))
    world.service.set_connected("usb-5B3D050214", True)
    payload = world.payload("usb-5B3D050214")
    assert (payload["state"], payload["at_rest"]) == ("holding", False)


def _forget_refused(world: World, robot_id: str) -> tuple[int, str, str]:
    with pytest.raises(ApiError) as refused:
        world.service.remove(robot_id)
    return refused.value.status, refused.value.code, refused.value.message


@pytest.mark.parametrize("slug", ["trossen_wxai", "trossen_wxai_leader", "kinova_gen3_7dof", "kinova_gen3_6dof"])
def test_forget_on_an_arm_a_lower_folded_says_to_switch_it_off_then_put_it_down(
    world: World, hardware_allowed: None, slug: str,
) -> None:
    world.store.put(StoredRobot(id="net-192-168-1-2", type=slug, name="Wrist", via="address", host="192.168.1.2",
                                state="holding", at_rest=True, added_at=START))
    assert world.payload("net-192-168-1-2")["at_rest"] is True
    assert _forget_refused(world, "net-192-168-1-2") == (
        409, "robot_holding",
        "Wrist is folded but still powered. Support the wrist, switch it off, then press I've put it down.")
    world.store.update("net-192-168-1-2", at_rest=False)
    assert _forget_refused(world, "net-192-168-1-2") == (409, "robot_holding", "Lower and release Wrist first.")
    assert "net-192-168-1-2" in world.store


def test_forget_on_a_holding_arm_of_today_keeps_its_words(world: World, hardware_allowed: None) -> None:
    world.store.put(_usb(state="holding", at_rest=True))
    world.service.set_connected("usb-5B3D050214", True)
    assert _forget_refused(world, "usb-5B3D050214") == (409, "robot_holding", "Lower and release Lefty first.")


def test_the_driver_hook_asks_for_a_driver(world: World) -> None:
    world.store.put(_sim())
    world.service.driver_setup = lambda robot: {"reason": "driver", "job_id": "j_123456789012"}
    payload = world.payload("sim-follower-1")
    assert (payload["state"], payload["setup"]) == ("needs_setup", {"reason": "driver", "job_id": "j_123456789012"})

    def broken(robot: StoredRobot) -> None:
        raise RuntimeError("boom")

    world.service.driver_setup = broken
    assert world.state("sim-follower-1") == "ready"


def test_the_calibration_folder_is_found_as_the_adapters_find_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    from monorobot.hal.adapters.hf_so101.follower import _lerobot_calibration_root

    cases: list[dict[str, str | None]] = [
        {"HF_LEROBOT_CALIBRATION": str(tmp_path / "a"), "HF_LEROBOT_HOME": None, "HF_HOME": None},
        {"HF_LEROBOT_CALIBRATION": None, "HF_LEROBOT_HOME": str(tmp_path / "b"), "HF_HOME": None},
        {"HF_LEROBOT_CALIBRATION": None, "HF_LEROBOT_HOME": None, "HF_HOME": str(tmp_path / "c")},
        {"HF_LEROBOT_CALIBRATION": None, "HF_LEROBOT_HOME": None, "HF_HOME": None,
         "XDG_CACHE_HOME": str(tmp_path / "d")},
        {"HF_LEROBOT_CALIBRATION": None, "HF_LEROBOT_HOME": None, "HF_HOME": "~/hf", "XDG_CACHE_HOME": None},
    ]
    for case in cases:
        for name, value in case.items():
            if value is None:
                monkeypatch.delenv(name, raising=False)
            else:
                monkeypatch.setenv(name, value)
        assert lerobot_calibration_root() == _lerobot_calibration_root(), case
    monkeypatch.setenv("HF_LEROBOT_CALIBRATION", str(tmp_path / "e"))
    assert lerobot_calibration_root() == tmp_path / "e"


def test_on_linux_serves_helpers_and_apps_find_the_calibration_folder_the_terminal_does(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """With no Hugging Face folder set, lerobot keeps calibration under ``$XDG_CACHE_HOME/huggingface/lerobot``."""
    from monorobot import proc

    for name in ("HF_LEROBOT_CALIBRATION", "HF_LEROBOT_HOME", "HF_HOME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setattr(sys, "platform", "linux")
    code = "from monorobot.hal.adapters.hf_so101.follower import _lerobot_calibration_root as r; print(r())"
    child = proc.run([sys.executable, "-c", code], env=proc.child_env(), timeout=60)
    assert child.returncode == 0, child.stderr
    terminal = tmp_path / "cache" / "huggingface" / "lerobot" / "calibration"
    assert Path(child.stdout.strip()) == lerobot_calibration_root() == terminal


PRECEDENCE = [
    # connected, busy, job kind, run state, stored, unsure probe, expected state
    (False, True, "calibrate", "running", "holding", True, "offline"),
    (True, True, "calibrate", "running", "holding", True, "busy"),
    (True, False, "calibrate", "running", "holding", True, "calibrating"),
    (True, False, "park", "running", "holding", True, "lowering"),
    (True, False, None, "starting", "holding", True, "starting"),
    (True, False, None, "running", "holding", True, "running"),
    (True, False, None, "stopping", "holding", True, "stopping"),
    (True, False, None, None, "holding", True, "holding"),
    (True, False, None, None, "rest", True, "needs_setup"),
    (True, False, None, None, "rest", False, "ready"),
]


@pytest.mark.parametrize("connected, busy, job, run, stored, unsure, expected", PRECEDENCE)
def test_state_precedence(
    world: World, hardware_allowed: None,
    connected: bool, busy: bool, job: str | None, run: str | None, stored: str, unsure: bool, expected: str,
) -> None:
    detection = {"role": "unsure"} if unsure else {"role": "follower"}
    world.store.put(_usb(state=stored, detection=detection))
    world.service.set_connected("usb-5B3D050214", connected)
    world.service.set_busy("usb-5B3D050214", busy)
    if job is not None:
        world.jobs.jobs = [
            {"id": "j_other0000000", "kind": "calibrate", "target": "usb-OTHER", "state": "running"},
            {"id": "j_install00000", "kind": "install", "target": "usb-5B3D050214", "state": "running"},
            {"id": "j_robot0000000", "kind": job, "target": "usb-5B3D050214", "state": "running"},
        ]
    if run is not None:
        assert world.runs is not None
        world.runs.activity["usb-5B3D050214"] = RobotActivity(state=run, run_id="r_3f9a1c7be2d4")
    payload = world.payload("usb-5B3D050214")
    assert payload["state"] == expected
    assert payload["job_id"] == ("j_robot0000000" if job else None)
    assert payload["run_id"] == ("r_3f9a1c7be2d4" if run else None)
    assert (payload["setup"] is not None) == (expected == "needs_setup")


def test_a_leader_in_a_run_is_guiding(world: World) -> None:
    world.store.put(_sim("sim-leader-1", type="sim_so101_leader"))
    world.store.put(_sim())
    assert world.runs is not None
    world.runs.activity = {
        "sim-leader-1": RobotActivity(state="running", run_id="r_3f9a1c7be2d4", role="leader"),
        "sim-follower-1": RobotActivity(state="running", run_id="r_3f9a1c7be2d4"),
    }
    assert world.state("sim-leader-1") == "guiding"
    assert world.state("sim-follower-1") == "running"
    world.runs.activity["sim-leader-1"] = RobotActivity(state="starting", run_id="r_3f9a1c7be2d4", role="leader")
    assert world.state("sim-leader-1") == "starting"


def test_any_object_with_the_run_fields_will_do_and_no_run_manager_is_fine(world: World) -> None:
    world.store.put(_sim())

    class Activity:
        state, run_id = "running", "r_000000000001"

    assert world.runs is not None
    world.runs.activity["sim-follower-1"] = Activity()
    assert (world.state("sim-follower-1"), world.payload("sim-follower-1")["run_id"]) == ("running", "r_000000000001")
    world.runs = None
    assert world.state("sim-follower-1") == "ready"


def test_robot_in_use_names_the_job_and_the_run(world: World) -> None:
    world.store.put(_sim())
    robot = world.store.get("sim-follower-1")
    assert robot is not None and world.service.serve_use(robot.id) is None
    world.jobs.jobs = [{"id": "j_park00000000", "kind": "park", "target": robot.id, "state": "running"}]
    assert world.runs is not None
    for run, use, info, doing in (
        (None, ServeUse("j_park00000000", None), {"job_id": "j_park00000000", "run_id": None}, "job j_park00000000"),
        ("r_3f9a1c7be2d4", ServeUse("j_park00000000", "r_3f9a1c7be2d4"),
         {"job_id": "j_park00000000", "run_id": "r_3f9a1c7be2d4"}, "run r_3f9a1c7be2d4 and job j_park00000000"),
    ):
        if run is not None:
            world.runs.activity[robot.id] = RobotActivity(state="running", run_id=run)
        assert world.service.serve_use(robot.id) == use
        error = robot_in_use(robot, use, "forget")
        assert (error.status, error.code, error.info) == (409, "robot_in_use", info)
        assert error.message == "SO-101 follower is busy. Wait for it to finish, then try again."
        assert error.detail == f"forget: sim-follower-1 is in use by {doing}"
    world.jobs.jobs = []
    use = world.service.serve_use(robot.id)
    assert use == ServeUse(None, "r_3f9a1c7be2d4")
    assert robot_in_use(robot, use, "a run check").to_dict()["error"]["info"] == {
        "job_id": None, "run_id": "r_3f9a1c7be2d4",
    }


def test_kept_is_the_stored_flag(world: World) -> None:
    world.store.put(_sim(state="holding", kept=True))
    payload = world.payload("sim-follower-1")
    assert (payload["state"], payload["kept"]) == ("holding", True)


def test_state_since_moves_only_when_the_state_changes(world: World, hardware_allowed: None) -> None:
    world.store.put(_usb())
    assert world.payload("usb-5B3D050214")["state_since"] == START - 1000
    world.clock[0] = START + 10
    world.service.set_connected("usb-5B3D050214", True)
    assert world.payload("usb-5B3D050214")["state_since"] == START + 10
    world.clock[0] = START + 20
    assert world.payload("usb-5B3D050214")["state_since"] == START + 10
    world.store.put(_sim(state="holding", state_since=START - 7))
    assert world.payload("sim-follower-1")["state_since"] == START - 7


def test_publish_sends_robots_events(world: World) -> None:
    world.store.put(_sim())
    payload = world.service.publish("found", world.store.get("sim-follower-1"))
    assert world.bus.events == [("robots", {"event": "found", "robot": payload})]
    assert list(payload) == CONTRACT_FIELDS
    world.bus.events.clear()
    with pytest.raises(ValueError, match="robots event"):
        world.service.publish("appeared", payload)

    world.store.remove("sim-follower-1")
    world.service.publish("removed", payload)
    assert world.bus.take() == [("removed", "sim-follower-1", "ready")]


def test_refresh_sends_changed_once_per_change(world: World, hardware_allowed: None) -> None:
    world.store.put(_usb())
    world.store.put(_sim())
    assert world.service.refresh() == []
    assert world.bus.take() == []

    world.service.set_connected("usb-5B3D050214", True)
    assert world.service.refresh() == ["usb-5B3D050214"]
    assert world.bus.take() == [("changed", "usb-5B3D050214", "ready")]
    assert world.service.refresh() == []

    world.store.update("usb-5B3D050214", last_seen_at=START + 99)
    assert world.service.refresh("usb-5B3D050214") == []

    world.store.update("usb-5B3D050214", name="Righty")
    _sim_file("sim-follower-1", connected=False)
    assert sorted(world.service.refresh()) == ["sim-follower-1", "usb-5B3D050214"]
    assert sorted(world.bus.take()) == [
        ("changed", "sim-follower-1", "offline"), ("changed", "usb-5B3D050214", "ready"),
    ]

    world.store.remove("sim-follower-1")
    assert world.service.refresh() == []
    world.store.put(_sim())
    assert world.service.refresh("sim-follower-1") == []


def test_a_published_robot_is_compared_with_what_was_published(world: World) -> None:
    world.store.put(_sim())
    world.service.publish("found", world.store.get("sim-follower-1"))
    world.bus.events.clear()
    assert world.service.refresh() == []
    _sim_file("sim-follower-1", connected=False)
    assert world.service.refresh() == ["sim-follower-1"]


def test_the_ticker_publishes_changes_made_outside_serve(calibration_root: Path) -> None:
    bus = FakeBus()
    store = RobotStore()
    store.put(_sim())
    service = RobotsService(bus, store, jobs=FakeJobs(), interval=0.02)
    service.start()
    try:
        _sim_file("sim-follower-1", connected=False)
        deadline = time.monotonic() + 5
        while not bus.events:
            assert time.monotonic() < deadline, "the ticker never noticed the unplug"
            time.sleep(0.01)
        assert bus.take()[0] == ("changed", "sim-follower-1", "offline")
    finally:
        service.stop()
    assert service._thread is None


def test_a_running_serve_has_the_service(world: World) -> None:
    from monorobot.serve.server import EngineServer

    server = EngineServer()
    try:
        assert isinstance(server.robots, RobotsService)
        server.robots.store.put(_sim())
        assert server.robots.payload("sim-follower-1")["state"] == "ready"
        assert server.robots.get("sim-follower-1").name == "SO-101 follower"
    finally:
        server.server_close()


def test_a_stored_robot_with_two_boards_of_a_type_that_is_no_set_reads_missing_and_never_fails(world: World) -> None:
    world.store.put(StoredRobot(
        id="usb-set-X", type="enactic_openarm_bimanual", name="Pair", via="usb", role_source="type",
        devices=[{"setting": name, "port": None, "calibration_id": f"usb-{i}",
                  "usb": {"serial_number": str(i), "location": None}}
                 for i, name in enumerate(robot_type("enactic_openarm_bimanual").device_kwargs)],
    ))
    payload = world.service.payload("usb-set-X")
    assert payload is not None
    assert payload["calibration"] == {"id": None, "state": "missing", "at": None}
    assert [d["calibration"] for d in payload["devices"]] == [None, None]

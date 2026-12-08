"""The SO-100 outside its driver: the probe and the role words keep its model, serve knows its calibration, the
calibration session takes it, and the port hint is the arm board's. Nothing here opens a serial port."""

from __future__ import annotations

import logging
import os
import queue
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from monorobot.cli.main import _port_example
from monorobot.detect import so101
from monorobot.detect.store import RobotStore, StoredRobot
from monorobot.detect.watcher import UsbWatcher
from monorobot.hal.adapters.hf_so101 import calibrate
from monorobot.serve.api import ApiError
from monorobot.serve.deps import ServeDeps
from monorobot.serve.events import EventBus
from monorobot.serve.robots import RobotsService
from monorobot.serve.role_check import contradicts
from tests.robots import fake_lerobot

from .feetech_fakes import FakeFeetechPort, follower, leader
from .usb_fakes import FakeComports, FakeProber, past_the_interlock

pytestmark = pytest.mark.unit

START = 1_791_800_000_000
USB = {"serial_number": "5B3D050299", "vid": "1a86", "pid": "55d3", "location": "20-1.3"}


class _Jobs:
    def list_jobs(self, *, active: bool = False) -> list[dict[str, Any]]:
        return []


class _Runs:
    def robot_activity(self, robot_id: str) -> Any:
        return None


class _Bus:
    def publish(self, topic: str, data: dict[str, Any]) -> None:
        pass


@pytest.fixture
def calibration_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "lerobot-calibration"
    monkeypatch.setenv("HF_LEROBOT_CALIBRATION", str(root))
    return root


@pytest.fixture
def service(calibration_root: Path) -> RobotsService:
    return RobotsService(_Bus(), RobotStore(), ServeDeps(clock_ms=lambda: START), jobs=_Jobs(), runs=lambda: _Runs())


def _usb(robot_id: str, type: str) -> StoredRobot:
    return StoredRobot(id=robot_id, type=type, name="Arm", via="usb", usb=dict(USB), port="/dev/cu.usbmodem99",
                       role_source="type", added_at=START - 5000, last_seen_at=START - 1000)


def _probe(servos: dict, **kwargs: Any) -> so101.ProbeResult:
    port = FakeFeetechPort(servos)
    return so101.probe("/dev/cu.usbmodem99", open_serial=lambda *_: port, **kwargs)


# ---------------------------------------------------------------------------------------------- the probe


def test_the_so100_has_the_probe_and_keeps_its_model() -> None:
    assert so101.has_probe("hf_so100_follower") and so101.has_probe("hf_so100_leader")
    assert _probe(follower(), type="hf_so100_leader").type == "hf_so100_follower"
    assert _probe(leader(), type="hf_so100_follower").type == "hf_so100_leader"
    assert _probe(follower(), type="hf_so101_leader").type == "hf_so101_follower"
    assert _probe(follower()).type == "hf_so101_follower"           # found on its own: an SO-101


def test_role_types_by_model() -> None:
    assert so101.role_type("follower") == "hf_so101_follower"
    assert so101.role_type("leader", "hf_so100_follower") == "hf_so100_leader"
    assert so101.role_type("follower", "hf_so100_leader") == "hf_so100_follower"
    assert so101.role_type("leader", "hf_so101_follower") == "hf_so101_leader"
    assert so101.role_type("unsure", "hf_so100_follower") is None
    assert so101.role_type("leader", "lynxmotion_al5d") == "hf_so101_leader"


def test_the_role_check_holds_an_so100_to_so100_types() -> None:
    assert not contradicts("hf_so100_follower", "follower")
    assert contradicts("hf_so100_follower", "leader")
    assert not contradicts("hf_so100_leader", "leader")
    assert not contradicts("hf_so100_follower", "unsure")
    assert not contradicts("hf_so101_follower", "follower") and contradicts("hf_so101_follower", "leader")


# ---------------------------------------------------------------------------------------------- serve


def test_changing_an_so100_s_role_keeps_it_an_so100(service: RobotsService) -> None:
    service.store.put(_usb("usb-5B3D050299", "hf_so100_follower"))
    assert service.patch("usb-5B3D050299", role="leader")["type"] == "hf_so100_leader"
    assert service.patch("usb-5B3D050299", role="follower")["type"] == "hf_so100_follower"


def test_an_so100_has_no_packaged_calibration(service: RobotsService, calibration_root: Path) -> None:
    service.store.put(_usb("usb-5B3D050299", "hf_so100_follower"))
    assert service.payload("usb-5B3D050299")["calibration"] == {"id": "usb-5B3D050299", "state": "missing", "at": None}
    path = calibration_root / "robots" / "so_follower" / "usb-5B3D050299.json"
    path.parent.mkdir(parents=True)
    path.write_text("{}")
    os.utime(path, (1_791_800_100, 1_791_800_100))
    assert service.payload("usb-5B3D050299")["calibration"] == {
        "id": "usb-5B3D050299", "state": "calibrated", "at": 1_791_800_100_000,
    }


def test_an_so100_leader_s_calibration_is_the_leader_folder(service: RobotsService, calibration_root: Path) -> None:
    service.store.put(_usb("usb-LEADER100", "hf_so100_leader"))
    (calibration_root / "robots" / "so_follower").mkdir(parents=True)
    (calibration_root / "robots" / "so_follower" / "usb-LEADER100.json").write_text("{}")
    assert service.payload("usb-LEADER100")["calibration"]["state"] == "missing"
    leader_file = calibration_root / "teleoperators" / "so_leader" / "usb-LEADER100.json"
    leader_file.parent.mkdir(parents=True)
    leader_file.write_text("{}")
    assert service.payload("usb-LEADER100")["calibration"]["state"] == "calibrated"


PACKAGED = Path(__file__).resolve().parents[2] / "monorobot" / "hal" / "adapters" / "hf_so101" / "calibrations"


@pytest.mark.parametrize(("so101_type", "so100_type", "folder", "default"), [
    ("hf_so101_follower", "hf_so100_follower", ("robots", "so_follower"), "follower_default.json"),
    ("hf_so101_leader", "hf_so100_leader", ("teleoperators", "so_leader"), "leader_default.json"),
])
def test_an_so100_added_back_on_the_so101_s_packaged_copy_is_missing_calibration(
    service: RobotsService, calibration_root: Path, so101_type: str, so100_type: str, folder: tuple[str, str],
    default: str,
) -> None:
    # The board answers as an SO-101, so the watcher adds it as one; a run seeds the SO-101's packaged default.
    robot_id = "usb-5B3D050299"
    service.store.put(_usb(robot_id, so101_type))
    path = calibration_root.joinpath(*folder, f"{robot_id}.json")
    path.parent.mkdir(parents=True)
    path.write_bytes((PACKAGED / default).read_bytes())
    assert service.payload(robot_id)["calibration"]["state"] == "default"
    service.remove(robot_id)                                    # forgetting it leaves the file in place
    assert path.is_file()
    service.store.put(_usb(robot_id, so100_type))               # added back by hand as an SO-100, the same id
    assert service.payload(robot_id)["calibration"] == {"id": robot_id, "state": "missing", "at": None}
    assert service.setup_reason(robot_id) == "calibration"
    path.write_text('{"made": "on this arm"}')                  # calibrated on the arm itself
    assert service.payload(robot_id)["calibration"]["state"] == "calibrated"


def test_an_so100_found_as_an_so101_is_forgotten_then_added_by_hand(
    tmp_path: Path, calibration_root: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The watcher finds the board as an SO-101, and adding it as an SO-100 is refused while that robot is kept.
    Forgotten, the board is added by hand as an SO-100, and the watcher leaves it so, this plug and the next."""
    past_the_interlock(monkeypatch)
    clock = [START]
    folder = tmp_path / "dev"
    folder.mkdir()
    comports, prober = FakeComports(folder), FakeProber()
    robots = RobotsService(EventBus(), RobotStore(), ServeDeps(clock_ms=lambda: clock[0], comports=comports,
                                                               open_serial=prober.open_serial), runs=lambda: _Runs())
    watcher = UsbWatcher(robots, comports, prober, clock=lambda: clock[0])
    robots.watcher = watcher

    def look(after_ms: int = 0) -> None:
        clock[0] += after_ms
        watcher.tick()
        assert watcher.wait_idle(10)

    device = comports.plug("cu.usbmodem5B3D0502991", serial=USB["serial_number"], location="20-1.3").device
    prober.boards[device] = follower()
    look()
    look(after_ms=1000)
    robot_id = f"usb-{USB['serial_number']}"
    assert robots.payload(robot_id)["type"] == "hf_so101_follower"

    with pytest.raises(ApiError) as refused:
        robots.add_usb(device, "hf_so100_follower")
    assert (refused.value.code, refused.value.info) == ("robot_exists", {"robot_id": robot_id})

    robots.remove(robot_id)
    look(after_ms=1000)
    assert robots.get(robot_id) is None                         # not found again this plug
    payload, probe = robots.add_usb(device, "hf_so100_follower")
    assert (payload["id"], payload["type"], payload["role_source"]) == (robot_id, "hf_so100_follower", "type")
    assert probe is not None and (probe.ok, probe.type) == (True, "hf_so100_follower")

    probes = prober.total()
    look(after_ms=1000)
    comports.unplug("cu.usbmodem5B3D0502991")
    look(after_ms=1000)
    comports.plug("cu.usbmodem5B3D0502991", serial=USB["serial_number"], location="20-1.3")
    look()
    look(after_ms=1000)
    assert prober.total() == probes                             # the user said what it is: never probed again
    assert robots.payload(robot_id)["type"] == "hf_so100_follower"


# ---------------------------------------------------------------------------------------------- the calibration session


def test_the_calibration_session_takes_the_so100(calibration_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert {"hf_so100_follower", "hf_so100_leader"} <= set(calibrate.TYPES)
    assert calibrate.calibration_file("hf_so100_follower", "arm_1") == calibration_root / "robots" / "so_follower" / \
        "arm_1.json"
    assert calibrate.calibration_file("hf_so100_leader", "arm_1") == calibration_root / "teleoperators" / \
        "so_leader" / "arm_1.json"
    fake_lerobot.install(monkeypatch, fake_lerobot.new_arm(), kinematics=False)
    built = calibrate.open_device("hf_so100_follower", "/dev/fake", "arm_1")
    assert type(built).__name__ == "SOFollower" and not built.is_connected
    assert type(calibrate.open_device("hf_so100_leader", "/dev/fake", "arm_1")).__name__ == "SOLeader"


def test_the_calibration_session_names_the_so100(calibration_root: Path, caplog, switch_env) -> None:
    assert calibrate.model_label("hf_so100_follower") == "SO-100" == calibrate.model_label("hf_so100_leader")
    assert calibrate.model_label("hf_so101_follower") == "SO-101"
    switch_env(MONOROBOT_SIM_ONLY=None)        # a stand-in bus: no serial port is opened
    bus = types.SimpleNamespace(connect=lambda: None, port_handler=types.SimpleNamespace(ser=None),
                                sync_read=lambda *a, **k: dict.fromkeys(calibrate.MOTORS, 0),
                                disable_torque=lambda: None, write=lambda *a, **k: None)
    session = calibrate.CalibrationSession(
        types.SimpleNamespace(bus=bus, cameras={}), port="/dev/fake", file=calibration_root / "arm.json",
        commands=queue.Queue(), emit=lambda line: None, label=calibrate.model_label("hf_so100_follower"),
    )
    with caplog.at_level(logging.INFO):
        session._connect()
    assert "SO-100 on /dev/fake: torque off on every motor" in caplog.text and "SO-101" not in caplog.text


def test_the_tables_come_from_the_robot_table() -> None:
    from monorobot.detect.types import ROBOT_TYPES

    arms = {slug for slug, rt in ROBOT_TYPES.items() if rt.family == "hf_so101"}
    assert set(calibrate.TYPES) == arms
    assert {so101.ROLE_TYPES_BY_MODEL[ROBOT_TYPES[slug].model][ROBOT_TYPES[slug].role] for slug in arms} == arms


# ---------------------------------------------------------------------------------------------- the CLI


@pytest.mark.parametrize(("servos", "words"), [
    (follower, "SO-100 follower: its motors' supply reads 12.1 V."),
    (leader, "SO-100 leader: its motors' supply reads 5.0 V"),
])
def test_the_probe_command_names_the_so100(monkeypatch: pytest.MonkeyPatch, servos, words: str) -> None:
    from typer.testing import CliRunner

    from monorobot.cli.main import app as cli_app
    from monorobot.detect import serial_open

    monkeypatch.setattr(serial_open, "open_quiet", lambda *_: FakeFeetechPort(servos()))
    result = CliRunner().invoke(cli_app, ["robot", "probe", "/dev/cu.usbmodem99", "--type", "hf_so100_follower"])
    assert result.exit_code == 0, result.output
    assert words in " ".join(result.output.split()) and "SO-101" not in result.output


@pytest.mark.parametrize("platform", ["darwin", "linux"])
def test_the_port_hint_for_an_so100_is_the_arm_board_s(platform: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", platform)
    assert _port_example("hf_so100_follower") == _port_example("hf_so101_follower")
    assert _port_example("hf_so100_leader") != _port_example("lynxmotion_al5d")

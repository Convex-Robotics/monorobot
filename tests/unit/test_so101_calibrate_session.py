"""The SO-101 calibration session (``hal/adapters/hf_so101/calibrate.py``) with lerobot faked.

``FakeBus`` reads a motor back as an STS3215 does: the present position is the actual one less the homing offset
written to it. Its "port" is a temporary file, so the session's port lock is a real ``flock``.
"""

from __future__ import annotations

import fcntl
import json
import os
import queue
import sys
import threading
import types
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import serial
from typer.testing import CliRunner

from monorobot import switches
from monorobot.cli.main import app
from monorobot.hal.adapters.hf_so101 import calibrate as session_module
from monorobot.hal.adapters.hf_so101.calibrate import (
    FULL_TURN,
    MOTORS,
    CalibrationSession,
    calibration_file,
    connect_error_code,
    main,
    open_device,
    to_degrees,
)

from .test_so101_follower_adapter import fake_lerobot  # noqa: F401 - fixture
from .test_so101_leader_adapter import fake_leader  # noqa: F401 - fixture

pytestmark = pytest.mark.unit

ARM = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
# Where each motor is when the user says "middle": the actual encoder counts.
MIDDLE = {"shoulder_pan": 2100, "shoulder_lift": 1990, "elbow_flex": 2060, "wrist_flex": 2300,
          "wrist_roll": 1000, "gripper": 2500}


@dataclass
class MotorCalibration:
    """lerobot's ``lerobot.motors.MotorCalibration``."""

    id: int
    drive_mode: int
    homing_offset: int
    range_min: int
    range_max: int


class FakeBus:
    """lerobot 0.7's serial motor bus on a temporary file, with scripted actual positions per motor. Its open takes
    the file's exclusive ``flock``, as rustypot does, and keeps the descriptor to itself."""

    def __init__(self, port: Path, *, connect_error: BaseException | None = None) -> None:
        self.port = port
        self.connect_error = connect_error
        self._fd: int | None = None
        self.is_connected = False
        self.actual = dict(MIDDLE)
        self.homing = dict.fromkeys(MOTORS, 0)
        self.writes: list[tuple[str, str, int]] = []
        self.torque_on = 0
        self.closes: list[bool] = []
        self.calibration: dict[str, Any] | None = None
        self.reads = 0
        self.read_hook: Any = None      # called before each read: a test moves the joints there
        self.torque = dict.fromkeys(MOTORS, 0)

    def connect(self, handshake: bool = True) -> None:
        fd = os.open(self.port, os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            refused = ConnectionError(f"Could not connect on port '{self.port}'.")
            raise refused from OSError("Unable to acquire exclusive lock on serial port")
        if self.connect_error is not None:
            os.close(fd)                  # as lerobot 0.7's failed handshake: the port is closed again
            raise self.connect_error
        self._fd = fd
        self.is_connected = True

    def disconnect(self, disable_torque: bool = True) -> None:
        self.closes.append(disable_torque)
        assert self._fd is not None
        os.close(self._fd)
        self._fd = None
        self.is_connected = False

    def write(self, data_name: str, motor: str, value: int, normalize: bool = True, num_retry: int = 0) -> None:
        self.writes.append((data_name, motor, int(value)))
        if data_name == "Torque_Enable" and value:
            self.torque_on += 1
        if data_name == "Homing_Offset":
            self.homing[motor] = int(value)

    def disable_torque(self, motors: Any = None, num_retry: int = 0) -> None:
        for motor in MOTORS:
            self.write("Torque_Enable", motor, 0)
            self.write("Lock", motor, 0)

    def enable_torque(self, motors: Any = None, num_retry: int = 0) -> None:
        self.torque_on += 1

    def sync_read(self, data_name: str, motors: Any = None, *, normalize: bool = True, num_retry: int = 0) -> dict:
        assert normalize is False
        if data_name == "Torque_Enable":
            return {motor: self.torque[motor] for motor in motors}
        assert data_name == "Present_Position"
        self.reads += 1
        if self.read_hook is not None:
            self.read_hook(self)
        return {motor: self.actual[motor] - self.homing[motor] for motor in motors}

    def set_half_turn_homings(self, motors: Any = None) -> dict[str, int]:
        """As lerobot's: reset each motor's calibration, read, then centre the range on the present position."""
        for motor in MOTORS:
            self.write("Homing_Offset", motor, 0)
            self.write("Min_Position_Limit", motor, 0)
            self.write("Max_Position_Limit", motor, 4095)
        present = self.sync_read("Present_Position", list(MOTORS), normalize=False)
        offsets = {motor: present[motor] - 2047 for motor in MOTORS}
        for motor, offset in offsets.items():
            self.write("Homing_Offset", motor, offset)
        return offsets

    def write_calibration(self, calibration_dict: dict[str, Any], cache: bool = True) -> None:
        for motor, calibration in calibration_dict.items():
            self.write("Homing_Offset", motor, calibration.homing_offset)
            self.write("Min_Position_Limit", motor, calibration.range_min)
            self.write("Max_Position_Limit", motor, calibration.range_max)
        self.calibration = calibration_dict


@pytest.fixture
def lerobot_motors() -> Iterator[None]:
    """``lerobot.motors`` with its ``MotorCalibration``, next to whichever fake lerobot a test installed."""
    sys.modules["lerobot.motors"] = types.SimpleNamespace(MotorCalibration=MotorCalibration)  # type: ignore[assignment]
    yield
    sys.modules.pop("lerobot.motors", None)


@pytest.fixture
def past_the_interlock(monkeypatch: pytest.MonkeyPatch) -> None:
    """The session sees sim only off. ``MONOROBOT_SIM_ONLY=1`` stays set, and nothing real is behind the bus."""
    assert switches.sim_only()
    monkeypatch.setattr(session_module, "switches", types.SimpleNamespace(sim_only=lambda: False))


@pytest.fixture
def calibration_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "calibration"
    monkeypatch.setenv("HF_LEROBOT_CALIBRATION", str(root))
    return root


@pytest.fixture
def tiocexcl(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, int]]:
    """Records ``ioctl`` calls instead of making them: a plain file refuses ``TIOCEXCL``."""
    calls: list[tuple[int, int]] = []
    monkeypatch.setattr(fcntl, "ioctl", lambda fd, request, *args: calls.append((fd, request)))
    return calls


@pytest.fixture
def port(tmp_path: Path) -> Path:
    path = tmp_path / "cu.usbmodem-test"
    path.write_bytes(b"")
    return path


class Driver:
    """Runs a session on a thread; the test sends commands and reads its events."""

    def __init__(self, bus: FakeBus, file: Path, port: Path) -> None:
        self.bus = bus
        self.file = file
        self.commands: queue.Queue[str | None] = queue.Queue()
        self.events: queue.Queue[dict[str, Any]] = queue.Queue()
        self.lives: list[dict[str, Any]] = []
        self.result: list[int] = []
        device = types.SimpleNamespace(bus=bus, cameras={})
        self.session = CalibrationSession(
            device, port=str(port), file=file, commands=self.commands, emit=self.events.put, interval=0.005,
        )
        self.thread = threading.Thread(target=lambda: self.result.append(self.session.run()), daemon=True)
        self.thread.start()

    def send(self, command: str | None) -> None:
        self.commands.put(command)

    def next(self, *, timeout: float = 5.0) -> dict[str, Any]:
        """The next event that isn't ``live`` (those are kept in ``lives``)."""
        while True:
            event = self.events.get(timeout=timeout)
            if event["event"] == "live":
                self.lives.append(event)
                continue
            return event

    def wait_lives(self, count: int, *, timeout: float = 5.0) -> list[dict[str, Any]]:
        while len(self.lives) < count:
            event = self.events.get(timeout=timeout)
            assert event["event"] == "live", event
            self.lives.append(event)
        return self.lives

    def end(self, *, timeout: float = 5.0) -> int:
        self.thread.join(timeout)
        assert not self.thread.is_alive()
        return self.result[0]


def _sweep(bus: FakeBus) -> None:
    """A person moving every joint but wrist_roll end to end, one step a read."""
    step = bus.reads % 40
    for i, motor in enumerate(m for m in MOTORS if m != "wrist_roll"):
        low, high = 900 + 50 * i, 3100 - 50 * i
        span = high - low
        bus.actual[motor] = low + span * step // 39 + bus.homing[motor]


def _held_elsewhere(path: Path) -> bool:
    fd = os.open(path, os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    finally:
        os.close(fd)
    return False


@pytest.mark.usefixtures("past_the_interlock", "lerobot_motors")
def test_a_calibration_turns_torque_off_writes_homings_at_middle_and_the_file_only_at_save(
    port: Path, calibration_root: Path, tiocexcl: list,
) -> None:
    bus = FakeBus(port)
    file = calibration_file("hf_so101_follower", "usb-5B3D050214")
    assert file == calibration_root / "robots" / "so_follower" / "usb-5B3D050214.json"
    run = Driver(bus, file, port)

    assert run.next() == {"event": "connected", "motors": list(MOTORS)}
    assert _held_elsewhere(port)                 # the port is locked to the session
    assert tiocexcl == []                        # lerobot 0.7's bus sets the exclusive mode itself
    assert [w for w in bus.writes if w[0] == "Torque_Enable"] == [("Torque_Enable", m, 0) for m in MOTORS]
    assert [w for w in bus.writes if w[0] == "Operating_Mode"] == [("Operating_Mode", m, 0) for m in MOTORS]
    assert not any(w[0] == "Homing_Offset" for w in bus.writes)

    run.send("middle")
    middle = run.next()
    assert middle["event"] == "middle"
    assert middle["homing_offsets"] == {m: MIDDLE[m] - 2047 for m in MOTORS}
    homings = [w for w in bus.writes if w[0] == "Homing_Offset" and w[2] != 0]
    assert homings == [("Homing_Offset", m, MIDDLE[m] - 2047) for m in MOTORS]
    assert not file.exists()

    bus.read_hook = _sweep
    run.send("range")
    lives = run.wait_lives(60)
    assert [j["name"] for j in lives[-1]["joints"]] == list(MOTORS)
    roll = next(j for j in lives[-1]["joints"] if j["name"] == "wrist_roll")
    assert (roll["min"], roll["max"]) == FULL_TURN                         # a full turn, never recorded
    pan = [next(j for j in live["joints"] if j["name"] == "shoulder_pan") for live in lives]
    assert pan[-1]["min"] == 900 and pan[-1]["max"] == 3100                # it followed the sweep
    assert all(a["max"] <= b["max"] and a["min"] >= b["min"] for a, b in zip(pan, pan[1:], strict=False))
    run.send("range_done")
    ranges = run.next()
    assert ranges["event"] == "range"
    assert ranges["ranges"]["wrist_roll"] == list(FULL_TURN)
    assert ranges["ranges"]["shoulder_lift"] == [950, 3050]
    assert ranges["ranges"]["gripper"] == [1100, 2900]
    assert not file.exists()

    bus.read_hook = None
    folded = {"shoulder_pan": 2000, "shoulder_lift": 950, "elbow_flex": 3000, "wrist_flex": 1100, "wrist_roll": 2047}
    for motor, present in folded.items():
        bus.actual[motor] = present + bus.homing[motor]
    run.send("rest")
    rest = run.next()
    expected = [round(to_degrees(folded[m], *ranges["ranges"][m]), 1) for m in ARM]
    assert rest == {"event": "rest", "rest_pose_deg": expected}
    assert expected[1] == -92.3            # shoulder_lift at the bottom of its recorded range
    assert not file.exists()

    run.send("save")
    saved = run.next()
    assert saved == {"event": "saved", "path": str(file)}
    assert run.end() == 0
    written = json.loads(file.read_text())
    assert list(written) == list(MOTORS)
    assert written["shoulder_pan"] == {
        "id": 1, "drive_mode": 0, "homing_offset": MIDDLE["shoulder_pan"] - 2047, "range_min": 900, "range_max": 3100,
    }
    assert written["wrist_roll"]["range_min"] == 0 and written["wrist_roll"]["range_max"] == 4095
    assert written["gripper"]["id"] == 6
    assert oct(file.stat().st_mode & 0o777) == "0o600"
    # The same calibration went to the motors, before the file.
    assert bus.calibration is not None
    assert {m: (c.homing_offset, c.range_min, c.range_max) for m, c in bus.calibration.items()} == {
        m: (e["homing_offset"], e["range_min"], e["range_max"]) for m, e in written.items()
    }
    # Torque was never turned on, and the port closed without a torque change.
    assert bus.torque_on == 0
    assert bus.closes == [False]
    assert not _held_elsewhere(port)


@pytest.mark.usefixtures("past_the_interlock", "lerobot_motors", "tiocexcl")
@pytest.mark.parametrize("closed_after", ["connected", "middle", "range", "rest"])
def test_stdin_closing_before_save_writes_nothing(closed_after: str, port: Path, calibration_root: Path) -> None:
    bus = FakeBus(port)
    file = calibration_file("hf_so101_follower", "usb-5B3D050214")
    file.parent.mkdir(parents=True)
    file.write_text('{"old": true}\n')
    run = Driver(bus, file, port)
    assert run.next()["event"] == "connected"
    if closed_after != "connected":
        run.send("middle")
        assert run.next()["event"] == "middle"
    if closed_after in ("range", "rest"):
        bus.read_hook = _sweep
        run.send("range")
        run.wait_lives(45)
        if closed_after == "rest":
            run.send("range_done")
            assert run.next()["event"] == "range"
            run.send("rest")
            assert run.next()["event"] == "rest"
    writes_before = len(bus.writes)
    run.send(None)                                  # the job was cancelled: stdin closed
    assert run.end() == 0
    assert file.read_text() == '{"old": true}\n'    # the old calibration stays
    assert bus.calibration is None
    assert len(bus.writes) == writes_before
    assert bus.torque_on == 0
    assert bus.closes == [False]


@pytest.mark.usefixtures("past_the_interlock", "lerobot_motors", "tiocexcl")
def test_a_joint_that_never_moved_is_named_and_the_ranges_go_on(port: Path, calibration_root: Path) -> None:
    bus = FakeBus(port)
    run = Driver(bus, calibration_file("hf_so101_leader", "usb-5B3D048523"), port)
    assert run.next()["event"] == "connected"
    run.send("middle")
    run.next()

    def all_but_the_gripper(bus: FakeBus) -> None:
        gripper = bus.actual["gripper"]
        _sweep(bus)
        bus.actual["gripper"] = gripper
    bus.read_hook = all_but_the_gripper
    run.send("range")
    run.wait_lives(45)
    run.send("range_done")
    assert run.next() == {"event": "range_incomplete", "joints": ["gripper"]}
    bus.read_hook = _sweep
    count = len(run.lives)
    run.wait_lives(count + 45)                       # it kept streaming
    run.send("range_done")
    assert run.next()["event"] == "range"
    run.send("save")
    saved = run.next()
    assert saved["event"] == "saved"
    assert Path(saved["path"]) == calibration_root / "teleoperators" / "so_leader" / "usb-5B3D048523.json"
    assert run.end() == 0


@pytest.mark.usefixtures("past_the_interlock", "lerobot_motors", "tiocexcl")
@pytest.mark.parametrize("command", ["rest", "save", "range", "range_done", "fold"])
def test_a_command_out_of_order_ends_the_session_and_writes_nothing(
    command: str, port: Path, calibration_root: Path,
) -> None:
    bus = FakeBus(port)
    file = calibration_file("hf_so101_follower", "usb-5B3D050214")
    run = Driver(bus, file, port)
    assert run.next()["event"] == "connected"
    run.send(command)
    error = run.next()
    assert (error["event"], error["code"]) == ("error", "bad_command")
    assert run.end() == 1
    assert not file.exists()
    assert bus.closes == [False]


@pytest.mark.usefixtures("past_the_interlock", "lerobot_motors", "tiocexcl")
def test_a_port_another_program_opened_without_a_lock_is_never_opened(
    port: Path, calibration_root: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """lerobot 0.7's bus sets TIOCEXCL at its open, which would lock the other program out until it quits."""
    from monorobot.detect.holders import Holder
    from monorobot.hal.adapters.hf_so101 import follower as follower_module

    monkeypatch.setattr(follower_module, "port_holders", lambda device: [Holder(4242, "screen")])
    bus = FakeBus(port)
    run = Driver(bus, calibration_file("hf_so101_follower", "usb-5B3D050214"), port)
    error = run.next()
    assert (error["event"], error["code"]) == ("error", "port_busy")
    assert run.end() == 1
    assert (bus.writes, bus.closes, bus.is_connected) == ([], [], False)


@pytest.mark.usefixtures("past_the_interlock", "lerobot_motors", "tiocexcl")
def test_a_port_another_program_holds_is_left_alone(port: Path, calibration_root: Path) -> None:
    bus = FakeBus(port)
    fd = os.open(port, os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)      # a running app holds the arm
        run = Driver(bus, calibration_file("hf_so101_follower", "usb-5B3D050214"), port)
        error = run.next()
        assert (error["event"], error["code"]) == ("error", "port_busy")
        assert "Another program is using" in error["message"]
        assert run.end() == 1
    finally:
        os.close(fd)
    assert bus.writes == []          # not one write: torque stays as the other program left it
    assert bus.closes == []          # lerobot 0.7's open itself was refused: the port never opened


@pytest.mark.usefixtures("past_the_interlock", "lerobot_motors", "tiocexcl")
def test_an_arm_found_holding_is_left_holding(port: Path, calibration_root: Path) -> None:
    bus = FakeBus(port)
    bus.torque["elbow_flex"] = 1           # a run ended without serve, and robots.json says rest
    run = Driver(bus, calibration_file("hf_so101_follower", "usb-5B3D050214"), port)
    error = run.next()
    assert (error["event"], error["code"]) == ("error", "holding")
    assert "elbow_flex" in error["message"]
    assert run.end() == 1
    assert bus.writes == []                # torque was not touched: the arm still holds
    assert bus.closes == [False]


@pytest.mark.parametrize(("exc", "code"), [
    (RuntimeError("SerialMotorsBus motor check failed on port '/dev/x':\n\nMissing motor IDs:\n  - 4"), "no_answer"),
    (ConnectionError("Could not connect on port"), "failed"),
])
@pytest.mark.usefixtures("past_the_interlock", "lerobot_motors", "tiocexcl")
def test_motors_that_dont_answer_say_so(exc: BaseException, code: str, port: Path, calibration_root: Path) -> None:
    bus = FakeBus(port, connect_error=exc)
    run = Driver(bus, calibration_file("hf_so101_follower", "usb-5B3D050214"), port)
    error = run.next()
    assert (error["event"], error["code"]) == ("error", code)
    assert run.end() == 1
    assert bus.writes == []
    assert bus.closes == []            # lerobot 0.7 closed the port itself after its failed handshake


def _wrapped(cause: BaseException) -> ConnectionError:
    exc = ConnectionError("Could not connect on port")
    exc.__cause__ = cause
    return exc


@pytest.mark.parametrize(("exc", "code"), [
    (_wrapped(serial.SerialException(2, "could not open port /dev/cu.x: No such file or directory")), "port_gone"),
    (_wrapped(FileNotFoundError("/dev/cu.x")), "port_gone"),
    (_wrapped(serial.SerialException(16, "could not open port /dev/cu.x: Resource busy")), "port_busy"),
    (RuntimeError("SerialMotorsBus motor check failed on port"), "no_answer"),
    # lerobot 0.7: rustypot's OSError has the message only, no errno.
    (_wrapped(OSError("No such file or directory")), "port_gone"),
    (_wrapped(OSError("No such device or address")), "port_gone"),
    (_wrapped(OSError("Device or resource busy")), "port_busy"),
    (_wrapped(OSError("Unable to acquire exclusive lock on serial port")), "port_busy"),
    (_wrapped(OSError("Permission denied")), "port_denied"),
    (RuntimeError("Some motors use an incompatible protocol."), "failed"),
])
def test_connect_error_codes(exc: BaseException, code: str) -> None:
    assert connect_error_code(exc) == code


def test_sim_only_refuses_before_lerobot_is_touched(monkeypatch: pytest.MonkeyPatch) -> None:
    def no(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("nothing may be built or opened under the interlock")
    monkeypatch.setattr(session_module, "open_device", no)
    monkeypatch.setattr(session_module, "read_commands", no)
    out: list[str] = []
    stream = types.SimpleNamespace(write=out.append, flush=lambda: None)
    assert main("hf_so101_follower", "/dev/cu.usbmodem5B3D0502141", "usb-5B3D050214", out=stream) == 1
    event = json.loads(out[0])
    assert (event["event"], event["code"]) == ("error", "sim_only")


@pytest.mark.usefixtures("past_the_interlock")
@pytest.mark.parametrize(("type_slug", "robot_id"), [
    ("hf_so101_leader", "../../escape"), ("hf_so101_follower", ""), ("lynxmotion_al5d", "usb-1"),
])
def test_a_bad_type_or_calibration_id_is_refused(
    type_slug: str, robot_id: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(session_module, "open_device", lambda *a: pytest.fail("nothing may be built"))
    out: list[str] = []
    stream = types.SimpleNamespace(write=out.append, flush=lambda: None)
    assert main(type_slug, "/dev/cu.x", robot_id, out=stream) == 1
    assert json.loads(out[0])["code"] == "bad_command"


@pytest.mark.usefixtures("calibration_root")
def test_open_device_builds_lerobots_arm_with_its_calibration_folder(fake_lerobot, fake_leader) -> None:  # noqa: F811
    follower_cls = fake_lerobot[0]
    config_cls = sys.modules["lerobot.robots.so_follower"].SOFollowerRobotConfig
    device = open_device("hf_so101_follower", "/dev/cu.x", "usb-5B3D050214")
    assert device is follower_cls.return_value
    kwargs = config_cls.call_args.kwargs
    assert (kwargs["port"], kwargs["id"]) == ("/dev/cu.x", "usb-5B3D050214")
    assert kwargs["calibration_dir"] == calibration_file("hf_so101_follower", "usb-5B3D050214").parent
    follower_cls.return_value.connect.assert_not_called()        # built, never connected

    leader_config = sys.modules["lerobot.teleoperators.so_leader"].SOLeaderTeleopConfig
    open_device("hf_so101_leader", "/dev/cu.y", "usb-5B3D048523")
    assert leader_config.call_args.kwargs["calibration_dir"].parts[-2:] == ("teleoperators", "so_leader")


def test_degrees_are_lerobots() -> None:
    assert to_degrees(2047, 0, 4095) == pytest.approx(-0.5 * 360 / 4095)
    assert to_degrees(3000, 1000, 3000) == pytest.approx(1000 * 360 / 4095)


def test_the_command_is_hidden_and_refuses_under_sim_only() -> None:
    runner = CliRunner()
    listing = runner.invoke(app, ["robot", "--help"])
    assert listing.exit_code == 0 and "calibrate-session" not in listing.output
    assert runner.invoke(app, ["robot", "calibrate-session", "--help"]).exit_code == 0
    result = runner.invoke(app, [
        "robot", "calibrate-session", "--type", "hf_so101_follower", "--port", "/dev/cu.usbmodem5B3D0502141",
        "--robot-id", "usb-5B3D050214",
    ])
    assert result.exit_code == 1
    event = json.loads(result.stdout.strip().splitlines()[-1])
    assert (event["event"], event["code"]) == ("error", "sim_only")

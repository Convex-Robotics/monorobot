"""SO-101 adapters share one lerobot serial bus between two threads, and keep its port to themselves.

lerobot is faked with an arm whose bus opens a temporary file where the serial port would be and takes its exclusive
``flock`` there, as lerobot 0.7's bus (rustypot, on the Rust serialport crate) does at its open, so the lock is
real. A second open fails as rustypot's does: an OSError with its message and no errno, in lerobot's
``ConnectionError``. A plain file has no exclusive mode, so ``TIOCEXCL`` is left out.
"""

from __future__ import annotations

import contextlib
import errno
import fcntl
import logging
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import serial

from monorobot.hal.adapters.hf_so101.follower import (
    ARM_MOTOR_NAMES,
    GRIPPER_MOTOR_NAME,
    SO101FollowerAdapter,
    SO101PortBusy,
    _port_was_busy,
)
from monorobot.hal.adapters.hf_so101.leader import SO101LeaderAdapter
from monorobot.hal.base import TorqueMode, UnsupportedTorqueModeError

from .test_so101_follower_adapter import (  # noqa: F401 — fixtures
    _fake_observation,
    fake_lerobot,
    no_hf_cache_variables,
)
from .test_so101_leader_adapter import _fake_action, fake_leader  # noqa: F401 — fixture


class _OverlapProbe:
    """Stands in for a call that must not run on two threads at once, and counts the times it did."""

    def __init__(self, reply: dict[str, float] | None = None) -> None:
        self._reply = reply
        self._guard = threading.Lock()
        self._active = 0
        self.calls = 0
        self.overlaps = 0

    def __call__(self, *args, **kwargs):
        with self._guard:
            self._active += 1
            self.calls += 1
            self.overlaps += self._active > 1
        time.sleep(0.001)  # one serial round trip: the other thread gets to run
        with self._guard:
            self._active -= 1
        return dict(self._reply) if self._reply is not None else None


class _FakeKinematics:
    """placo-like FK/IK whose calls go through one probe, as they share placo's joint state."""

    def __init__(self) -> None:
        self.probe = _OverlapProbe()

    def fk(self, joints_rad):
        self.probe()
        return np.eye(4)

    def ik_converge(self, target_pose, q_init_rad, **kwargs):
        self.probe()
        return np.asarray(q_init_rad, dtype=float), 1, 0.0

    def plan_cartesian_path(self, pose_start, pose_end, num_waypoints):
        return [np.eye(4)] * num_waypoints


@contextlib.contextmanager
def _telemetry_thread(arm):
    """Call ``get_telemetry()`` back to back on another thread, as an isolated driver does."""
    frames: list = []
    errors: list[Exception] = []
    stop = threading.Event()

    def _run() -> None:
        while not stop.is_set():
            try:
                frames.append(arm.get_telemetry())
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    try:
        yield frames
    finally:
        stop.set()
        thread.join(timeout=5)
    assert errors == []


def test_follower_commands_and_telemetry_take_turns_on_the_bus(fake_lerobot):  # noqa: F811
    _, follower = fake_lerobot
    bus = _OverlapProbe(_fake_observation([0.0] * 5, gripper=100.0))
    follower.get_observation.side_effect = bus
    follower.send_action.side_effect = bus

    arm = SO101FollowerAdapter(port="/dev/null", calibrate_on_connect=False)
    assert arm.connect() is True
    with _telemetry_thread(arm) as frames:
        for _ in range(20):
            arm.move_joints([0.0] * 5)
            arm.send_teleop_action([0.0] * 5, 0.5)
            arm.gripper_close()
            arm.get_joint_positions()
            arm.emergency_stop()

    assert frames
    assert bus.overlaps == 0


def test_follower_telemetry_keeps_flowing_during_a_long_move(fake_lerobot):  # noqa: F811
    _, follower = fake_lerobot
    bus = _OverlapProbe(_fake_observation([0.0] * 5, gripper=100.0))
    follower.get_observation.side_effect = bus
    follower.send_action.side_effect = bus

    arm = SO101FollowerAdapter(port="/dev/null", calibrate_on_connect=False)
    assert arm.connect() is True
    kin = _FakeKinematics()
    arm._kinematics = kin

    # 5 cm in 11 waypoints, about 0.2 s.
    with _telemetry_thread(arm) as frames:
        assert arm.move_to_pose((0.05, 0.0, 0.0), speed=1.0) is True

    assert len(frames) >= 10
    assert bus.overlaps == 0
    assert kin.probe.overlaps == 0


def test_follower_emergency_stop_from_another_thread_ends_a_running_move(fake_lerobot):  # noqa: F811
    """With isolate: false a stop can come from another thread; the move must not send again after it."""
    _, follower = fake_lerobot
    follower.get_observation.return_value = _fake_observation([0.0] * 5, gripper=100.0)
    two_waypoints_out = threading.Event()

    def _send_action(action):
        if follower.send_action.call_count >= 2:
            two_waypoints_out.set()
    follower.send_action.side_effect = _send_action

    arm = SO101FollowerAdapter(port="/dev/null", calibrate_on_connect=False)
    assert arm.connect() is True
    arm._kinematics = _FakeKinematics()

    # 5 cm at 5 cm/s: 11 waypoints about 90 ms apart.
    result: list[bool] = []
    move = threading.Thread(target=lambda: result.append(arm.move_to_pose((0.05, 0.0, 0.0), speed=0.05)))
    move.start()
    assert two_waypoints_out.wait(timeout=5)
    arm.emergency_stop()
    sends_after_stop = follower.send_action.call_count
    move.join(timeout=5)

    assert result == [False]
    assert follower.send_action.call_count == sends_after_stop  # the freeze was the last command

    # The stop ends that move only: the next motion command runs.
    follower.send_action.side_effect = None
    assert arm.move_to_pose((0.01, 0.0, 0.0), speed=1.0) is True
    assert follower.send_action.call_count > sends_after_stop


def test_leader_commands_and_telemetry_take_turns_on_the_bus(fake_leader):  # noqa: F811
    _, leader = fake_leader
    bus = _OverlapProbe(_fake_action([0.0] * 5, gripper=100.0))
    for call in (leader.get_action, leader.send_feedback, leader.enable_torque, leader.disable_torque):
        call.side_effect = bus

    arm = SO101LeaderAdapter(port="/dev/null", calibrate_on_connect=False)
    assert arm.connect() is True
    with _telemetry_thread(arm) as frames:
        for _ in range(20):
            arm.set_torque_mode(TorqueMode.HOLD)
            arm.move_joints([0.0] * 5)
            arm.gripper_open()
            arm.get_joint_positions()
            arm.emergency_stop()

    assert frames
    assert bus.overlaps == 0


def test_leader_telemetry_keeps_flowing_during_a_long_move(fake_leader):  # noqa: F811
    _, leader = fake_leader
    bus = _OverlapProbe(_fake_action([0.0] * 5, gripper=100.0))
    leader.get_action.side_effect = bus
    leader.send_feedback.side_effect = bus

    arm = SO101LeaderAdapter(port="/dev/null", calibrate_on_connect=False, initial_torque_mode=TorqueMode.HOLD)
    assert arm.connect() is True
    kin = _FakeKinematics()
    arm._kinematics = kin

    with _telemetry_thread(arm) as frames:
        assert arm.move_to_pose((0.05, 0.0, 0.0), speed=1.0) is True

    assert len(frames) >= 10
    assert bus.overlaps == 0
    assert kin.probe.overlaps == 0


def test_leader_write_never_lands_after_an_emergency_stop(fake_leader):  # noqa: F811
    """A stop on another thread between a command's torque-mode check and its bus write wins."""
    _, leader = fake_leader
    arm = SO101LeaderAdapter(port="/dev/null", calibrate_on_connect=False, initial_torque_mode=TorqueMode.HOLD)
    assert arm.connect() is True
    check = arm._require_position_control_mode

    def _check_then_lose_the_race() -> None:
        check()
        arm._require_position_control_mode = check
        arm.emergency_stop()  # the other thread gets in right after the check
    arm._require_position_control_mode = _check_then_lose_the_race

    with pytest.raises(UnsupportedTorqueModeError):
        arm.move_joints([0.0] * 5)
    leader.send_feedback.assert_not_called()
    assert arm.torque_mode is TorqueMode.OFF


def _pose() -> dict[str, float]:
    pose = {f"{name}.pos": 0.0 for name in ARM_MOTOR_NAMES}
    pose[f"{GRIPPER_MOTOR_NAME}.pos"] = 100.0
    return pose


def _held_elsewhere(path: Path) -> bool:
    """Whether some other open file holds the lock on ``path``, asked through a fresh descriptor."""
    fd = os.open(path, os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    finally:
        os.close(fd)
    return False


class _FakeBus:
    """lerobot 0.7's motor bus: ``connect()`` opens the "port" (a temporary file) and locks it as rustypot does."""

    def __init__(self, path: Path, open_error: BaseException | None = None) -> None:
        self.path = path
        self.open_error = open_error
        self._fd: int | None = None             # rustypot's: out of the driver's reach
        self.is_connected = False
        self.closes: list[bool] = []

    def connect(self, handshake: bool = True) -> None:
        if self.open_error is not None:
            raise self.open_error
        fd = os.open(self.path, os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            refused = ConnectionError(f"Could not connect on port '{self.path}'.")
            raise refused from OSError("Unable to acquire exclusive lock on serial port")
        self._fd = fd
        self.is_connected = True

    def disconnect(self, disable_torque: bool = True) -> None:
        self.closes.append(disable_torque)
        assert self._fd is not None
        os.close(self._fd)
        self._fd = None
        self.is_connected = False

    def sync_read(self, data_name: str, motors=None, **kwargs) -> dict[str, int]:
        """Every register reads 0 (torque off on every motor): only the torque is read before configure()."""
        return dict.fromkeys(motors or (*ARM_MOTOR_NAMES, GRIPPER_MOTOR_NAME), 0)


class _FakeArm:
    """lerobot's SOFollower or SOLeader: the adapters open its bus, read the torque, then ``configure()`` writes."""

    is_calibrated = True

    def __init__(self, path: Path, open_error: BaseException | None = None) -> None:
        self.bus = _FakeBus(path, open_error)
        self.cameras: dict = {}
        self.config = SimpleNamespace(disable_torque_on_disconnect=True)
        self.writes = 0                  # the calibration and configure() writes lerobot would send
        self.locked_before_writing: bool | None = None

    @property
    def is_connected(self) -> bool:
        return self.bus.is_connected

    def configure(self) -> None:
        self.locked_before_writing = _held_elsewhere(self.bus.path)
        self.writes += 1                 # torque off on every motor, P 16, ...

    def disconnect(self) -> None:
        self.bus.disconnect(disable_torque=self.config.disable_torque_on_disconnect)

    def get_observation(self) -> dict[str, float]:
        return _pose()

    get_action = get_observation

    def disable_torque(self) -> None:
        self.writes += 1


@pytest.fixture
def port_file(tmp_path: Path) -> Path:
    path = tmp_path / "cu.usbmodem-test"
    path.write_bytes(b"")
    return path


@pytest.fixture
def tiocexcl(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, int]]:
    """Records ``ioctl`` calls instead of making them: a plain file refuses ``TIOCEXCL``."""
    calls: list[tuple[int, int]] = []
    monkeypatch.setattr(fcntl, "ioctl", lambda fd, request, *args: calls.append((fd, request)))
    return calls


@pytest.fixture
def arms(fake_lerobot, fake_leader, port_file: Path) -> list[_FakeArm]:  # noqa: F811
    """Every SOFollower and SOLeader the adapters build is a ``_FakeArm`` on ``port_file``, in order."""
    made: list[_FakeArm] = []

    def build(config) -> _FakeArm:
        made.append(_FakeArm(port_file))
        return made[-1]

    fake_lerobot[0].side_effect = build
    fake_leader[0].side_effect = build
    return made


def _follower(port: Path) -> SO101FollowerAdapter:
    return SO101FollowerAdapter(port=str(port), calibrate_on_connect=False, on_exit="release")


def _leader(port: Path) -> SO101LeaderAdapter:
    return SO101LeaderAdapter(port=str(port), calibrate_on_connect=False)


@pytest.mark.parametrize("make", [_follower, _leader], ids=["follower", "leader"])
def test_a_second_adapter_on_the_same_port_fails_with_the_busy_message(
    make, arms, port_file: Path, tiocexcl, caplog,
) -> None:
    first = make(port_file)
    assert first.connect() is True
    assert _held_elsewhere(port_file)

    second = make(port_file)
    with caplog.at_level(logging.ERROR):
        assert second.connect() is False
    assert f"Another program is using {port_file}. Quit it, then try again." in caplog.text
    assert second.is_connected() is False
    # Its port never opened: nothing was written to the motors, and nothing was closed.
    assert arms[1].writes == 0
    assert arms[1].bus.closes == []
    assert first.is_connected() is True
    first.disconnect()


def test_a_leader_cannot_take_a_followers_port(arms, port_file: Path, tiocexcl, caplog) -> None:
    follower = _follower(port_file)
    assert follower.connect() is True
    with caplog.at_level(logging.ERROR):
        assert _leader(port_file).connect() is False
    assert "Another program is using" in caplog.text
    assert arms[1].writes == 0
    follower.disconnect()


@pytest.mark.parametrize("make", [_follower, _leader], ids=["follower", "leader"])
def test_the_lock_is_taken_before_lerobot_writes(make, arms, port_file: Path, tiocexcl) -> None:
    adapter = make(port_file)
    assert adapter.connect() is True
    assert arms[0].locked_before_writing is True
    adapter.disconnect()


@pytest.mark.parametrize("make", [_follower, _leader], ids=["follower", "leader"])
def test_the_driver_leaves_the_exclusive_mode_to_lerobots_bus(make, arms, port_file: Path, tiocexcl) -> None:
    adapter = make(port_file)
    assert adapter.connect() is True
    assert tiocexcl == []
    adapter.disconnect()


@pytest.mark.parametrize("make", [_follower, _leader], ids=["follower", "leader"])
def test_the_lock_ends_with_the_port(make, arms, port_file: Path, tiocexcl) -> None:
    first = make(port_file)
    assert first.connect() is True
    first.disconnect()
    assert not _held_elsewhere(port_file)
    again = make(port_file)
    assert again.connect() is True
    again.disconnect()


@pytest.mark.parametrize("make", [_follower, _leader], ids=["follower", "leader"])
def test_a_port_another_program_opened_exclusively_gives_the_busy_message(
    make, fake_lerobot, fake_leader, port_file: Path, caplog,  # noqa: F811
) -> None:
    # lerobot 0.7's own open fails with EBUSY when another program set TIOCEXCL: rustypot raises an OSError with
    # the message only, which lerobot wraps in a ConnectionError.
    refused = ConnectionError(f"Could not connect on port '{port_file}'.")
    refused.__cause__ = OSError("Device or resource busy")
    fake_lerobot[0].side_effect = lambda config: _FakeArm(port_file, open_error=refused)
    fake_leader[0].side_effect = lambda config: _FakeArm(port_file, open_error=refused)
    with caplog.at_level(logging.ERROR):
        assert make(port_file).connect() is False
    assert f"Another program is using {port_file}." in caplog.text


@pytest.mark.parametrize("make", [_follower, _leader], ids=["follower", "leader"])
def test_a_port_another_program_holds_is_refused_before_the_bus_opens_it(
    make, arms, port_file: Path, tiocexcl, caplog, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """lerobot 0.7's bus sets TIOCEXCL at its open and gives no descriptor to clear it with: opened on a port another
    program holds, it would leave that program unable to open the port again until it quits. So it is never opened."""
    from monorobot.detect.holders import Holder
    from monorobot.hal.adapters.hf_so101 import follower as follower_module

    monkeypatch.setattr(follower_module, "port_holders", lambda port: [Holder(4242, "screen")])
    with caplog.at_level(logging.ERROR):
        assert make(port_file).connect() is False
    assert f"Another program is using {port_file}: screen (pid 4242). Quit it, then try again." in caplog.text
    assert not _held_elsewhere(port_file)
    assert (arms[0].bus.is_connected, arms[0].bus.closes, arms[0].writes) == (False, [], 0)


def test_a_bus_without_a_file_descriptor_connects_with_no_warning(fake_lerobot, caplog) -> None:  # noqa: F811
    """lerobot 0.7's bus gives the driver no file descriptor; it locks the port itself, so there is nothing to say."""
    _, instance = fake_lerobot
    instance.get_observation.return_value = _pose()
    adapter = SO101FollowerAdapter(port="/dev/cu.fake", calibrate_on_connect=False, on_exit="release")
    with caplog.at_level(logging.WARNING):
        assert adapter.connect() is True
    assert "could not lock" not in caplog.text
    adapter.disconnect()


def _wrapped(cause: BaseException) -> ConnectionError:
    exc = ConnectionError("Could not connect on port")
    exc.__cause__ = cause
    return exc


@pytest.mark.parametrize(("exc", "busy"), [
    (SO101PortBusy("Another program is using /dev/cu.x."), True),
    (OSError(errno.EBUSY, "Resource busy"), True),
    (BlockingIOError(errno.EWOULDBLOCK, "Resource temporarily unavailable"), True),
    (_wrapped(serial.SerialException(errno.EBUSY, "could not open port")), True),
    (_wrapped(serial.SerialException(errno.ENOENT, "could not open port")), False),
    # lerobot 0.7: rustypot's OSError has the message only (serialport's TIOCEXCL EBUSY, then its flock).
    (_wrapped(OSError("Device or resource busy")), True),
    (_wrapped(OSError("Resource busy")), True),
    (_wrapped(OSError("Unable to acquire exclusive lock on serial port")), True),
    (_wrapped(OSError("No such file or directory")), False),
    (_wrapped(OSError("Permission denied")), False),
    (_wrapped(OSError(errno.ENOENT, "Device or resource busy")), False),
    (ConnectionError("Could not connect on port"), False),
    (RuntimeError("Motor 'gripper' was not found"), False),
])
def test_port_was_busy(exc: BaseException, busy: bool) -> None:
    assert _port_was_busy(exc) is busy

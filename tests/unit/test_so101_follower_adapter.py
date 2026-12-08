"""SO-101 follower adapter unit tests, with lerobot's SOFollower faked (no hardware, no lerobot)."""

from __future__ import annotations

import logging
import math
import re
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from monorobot.hal.adapters.hf_so101.follower import (
    ARM_DOFS,
    ARM_MOTOR_NAMES,
    GRIPPER_CLOSED_LEROBOT,
    GRIPPER_MOTOR_NAME,
    GRIPPER_OPEN_LEROBOT,
    HOME_JOINT_POSITIONS_RAD,
    SO101FollowerAdapter,
)
from monorobot.hal.registry import _ADAPTER_MAP, PORT_REGISTRY


def _fake_observation(arm_deg: list[float], gripper: float) -> dict[str, float]:
    obs = {f"{name}.pos": arm_deg[i] for i, name in enumerate(ARM_MOTOR_NAMES)}
    obs[f"{GRIPPER_MOTOR_NAME}.pos"] = gripper
    return obs

MOTORS = (*ARM_MOTOR_NAMES, GRIPPER_MOTOR_NAME)


def fake_registers() -> dict:
    """What the fake bus's ``sync_read`` answers, per register (raw values): one for every motor, or ``{motor: value}``.

    Torque off on every motor (an arm at rest), a 12.1 V supply, the hottest motor at 31 C.
    """
    return {"Torque_Enable": 0, "Present_Position": 2048, "Present_Voltage": 121, "Present_Temperature": 31}


def fake_bus(device: MagicMock, read: str = "get_observation") -> dict:
    """Give a MagicMock lerobot device a bus that opens and answers ``sync_read`` from its registers (returned).

    ``read`` is the device's own read of every motor (``get_observation`` or ``get_action``); it answers the position
    read before each goal when a test sets no ``registers["present"]``.
    """
    registers = fake_registers()
    device.is_connected = False
    device.is_calibrated = True
    device.cameras = {}
    device.bus.is_connected = False

    def _open(*args, **kwargs):
        device.bus.is_connected = True
        device.is_connected = True
    device.bus.connect.side_effect = _open

    def _sync_read(data_name, motors=None, **kwargs):
        names = list(MOTORS) if motors is None else list(motors)
        if data_name == "Present_Position" and kwargs.get("normalize", True):
            # Normalised (degrees, the gripper 0-100), as the adapters read before each goal: from
            # registers["present"] when a test sets it ({motor: value}), else what the device's read says.
            present = registers.get("present")
            if present is not None:
                positions = present()
                return {motor: positions[motor] for motor in names}
            observation = getattr(device, read)()
            return {motor: observation[f"{motor}.pos"] for motor in names}
        value = registers[data_name]
        return {motor: value[motor] if isinstance(value, dict) else value for motor in names}
    device.bus.sync_read.side_effect = _sync_read
    return registers


def _install_fake_lerobot() -> tuple[MagicMock, MagicMock]:
    """Install a fake ``lerobot.robots.so_follower``; return the SOFollower class mock and its instance."""
    follower_instance = MagicMock()
    follower_instance.registers = fake_bus(follower_instance)

    def _disconnect():
        follower_instance.is_connected = False
    follower_instance.disconnect.side_effect = _disconnect

    follower_cls = MagicMock(return_value=follower_instance)
    config_cls = MagicMock()

    mod_lerobot = types.ModuleType("lerobot")
    mod_robots = types.ModuleType("lerobot.robots")
    mod_so_follower = types.ModuleType("lerobot.robots.so_follower")
    mod_so_follower.SOFollower = follower_cls  # type: ignore[attr-defined]
    mod_so_follower.SOFollowerRobotConfig = config_cls  # type: ignore[attr-defined]

    sys.modules["lerobot"] = mod_lerobot
    sys.modules["lerobot.robots"] = mod_robots
    sys.modules["lerobot.robots.so_follower"] = mod_so_follower

    return follower_cls, follower_instance

class _FakeClock:
    """Stands in for the ``time`` module in ``follower``: ``sleep()`` moves the clock on at once."""

    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now

    perf_counter = monotonic

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += max(0.0, seconds)

@pytest.fixture
def instant_moves(monkeypatch) -> _FakeClock:
    """Streamed moves (move_to_pose, the move to rest on disconnect) run without waiting."""
    from monorobot.hal.adapters.hf_so101 import follower as follower_module

    clock = _FakeClock()
    monkeypatch.setattr(follower_module, "time", clock)
    return clock

# These move lerobot's calibration cache away from ~/.cache/huggingface; a developer's own must not
# send these tests to their real cache.
_HF_CACHE_VARIABLES = ("HF_LEROBOT_CALIBRATION", "HF_LEROBOT_HOME", "HF_HOME", "XDG_CACHE_HOME")

@pytest.fixture(autouse=True)
def no_hf_cache_variables(monkeypatch):
    for name in _HF_CACHE_VARIABLES:
        monkeypatch.delenv(name, raising=False)

@pytest.fixture
def fake_lerobot(tmp_path, monkeypatch):
    """Fresh fake lerobot + a home dir that already has a calibration file."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    calib_dir = tmp_path / ".cache/huggingface/lerobot/calibration/robots/so_follower"
    calib_dir.mkdir(parents=True)
    (calib_dir / "hf_so101_follower.json").write_text("{}")

    follower_cls, follower_instance = _install_fake_lerobot()
    yield follower_cls, follower_instance

    for name in ("lerobot.robots.so_follower", "lerobot.robots", "lerobot"):
        sys.modules.pop(name, None)


def test_registered_in_adapter_map():
    assert "hf_so101_follower" in _ADAPTER_MAP
    module_path, class_name = _ADAPTER_MAP["hf_so101_follower"]
    assert module_path == "monorobot.hal.adapters.hf_so101"
    assert class_name == "SO101FollowerAdapter"

def test_registered_in_port_registry():
    assert "hf_so101_follower" in PORT_REGISTRY
    cmd_port, tel_port = PORT_REGISTRY["hf_so101_follower"]
    assert (cmd_port, tel_port) == (5571, 5572)


def test_construction_does_not_import_lerobot():
    a = SO101FollowerAdapter(port="/dev/null")
    assert a.is_connected() is False
    # Both are no-ops while disconnected.
    a.disconnect()
    a.emergency_stop()

def test_connect_returns_false_when_lerobot_missing(monkeypatch):
    for name in list(sys.modules):
        if name.startswith("lerobot"):
            sys.modules.pop(name, None)

    real_import = __import__

    def _no_lerobot(name, *args, **kwargs):
        if name.startswith("lerobot"):
            raise ImportError("simulated missing lerobot")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", _no_lerobot)

    a = SO101FollowerAdapter(port="/dev/null", require_calibration=False)
    assert a.connect() is False
    assert a.is_connected() is False

def test_get_joint_positions_when_not_connected_raises():
    a = SO101FollowerAdapter(port="/dev/null")
    with pytest.raises(RuntimeError, match="not connected"):
        a.get_joint_positions()


def test_connect_fails_when_calibration_missing_and_required(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)  # no calibration file
    _install_fake_lerobot()
    try:
        a = SO101FollowerAdapter(
            port="/dev/null",
            require_calibration=True,
            calibrate_on_connect=False,
        )
        assert a.connect() is False
        assert a.is_connected() is False
    finally:
        for name in ("lerobot.robots.so_follower", "lerobot.robots", "lerobot"):
            sys.modules.pop(name, None)


@pytest.mark.usefixtures("instant_moves")
def test_connect_disconnect_roundtrip(fake_lerobot):
    follower_cls, follower_instance = fake_lerobot
    follower_instance.get_observation.return_value = _fake_observation(
        [0.0] * 5, gripper=100.0
    )

    a = SO101FollowerAdapter(port="/dev/tty.usbmodem123", calibrate_on_connect=False)
    assert a.connect() is True
    assert a.is_connected() is True
    follower_cls.assert_called_once()

    a.disconnect()
    assert a.is_connected() is False

def test_get_joint_positions_converts_degrees_to_radians(fake_lerobot):
    _, follower_instance = fake_lerobot
    # lerobot returns degrees when use_degrees=True.
    follower_instance.get_observation.return_value = _fake_observation(
        [0.0, 90.0, -45.0, 30.0, 180.0], gripper=50.0
    )

    a = SO101FollowerAdapter(port="/dev/null", calibrate_on_connect=False)
    assert a.connect() is True

    joints = a.get_joint_positions()
    assert len(joints) == ARM_DOFS
    assert joints[0] == pytest.approx(0.0)
    assert joints[1] == pytest.approx(math.pi / 2)
    assert joints[2] == pytest.approx(-math.pi / 4)
    assert joints[3] == pytest.approx(math.pi / 6)
    assert joints[4] == pytest.approx(math.pi)


def _servos_that_follow(follower_instance, arm_deg: list[float], gripper: float) -> dict[str, float]:
    """Servos that reach each goal at once: where the follower reads them is the last goal sent (returned)."""
    positions = {name: float(arm_deg[i]) for i, name in enumerate(ARM_MOTOR_NAMES)}
    positions[GRIPPER_MOTOR_NAME] = gripper

    def write(action):
        positions.update({key.removesuffix(".pos"): float(value) for key, value in action.items()})
        return action
    follower_instance.send_action.side_effect = write
    follower_instance.registers["present"] = lambda: dict(positions)
    return positions

def test_move_joints_converts_radians_to_degrees_and_preserves_gripper(fake_lerobot):
    _, follower_instance = fake_lerobot
    # Initial obs so connect() can seed the last-commanded gripper.
    follower_instance.get_observation.return_value = _fake_observation(
        [0.0] * 5, gripper=75.0
    )
    _servos_that_follow(follower_instance, [0.0] * 5, gripper=75.0)

    a = SO101FollowerAdapter(port="/dev/null", calibrate_on_connect=False)
    assert a.connect() is True

    ok = a.move_joints([0.0, math.pi / 2, -math.pi / 4, math.pi / 6, math.pi])
    assert ok is True

    sent = follower_instance.send_action.call_args.args[0]
    assert sent["shoulder_pan.pos"] == pytest.approx(0.0)
    assert sent["shoulder_lift.pos"] == pytest.approx(90.0)
    assert sent["elbow_flex.pos"] == pytest.approx(-45.0)
    assert sent["wrist_flex.pos"] == pytest.approx(30.0)
    assert sent["wrist_roll.pos"] == pytest.approx(180.0)
    assert sent["gripper.pos"] == pytest.approx(75.0)  # preserved from connect()

def test_move_joints_rejects_wrong_arity(fake_lerobot):
    _, follower_instance = fake_lerobot
    follower_instance.get_observation.return_value = _fake_observation(
        [0.0] * 5, gripper=100.0
    )

    a = SO101FollowerAdapter(port="/dev/null", calibrate_on_connect=False)
    a.connect()
    with pytest.raises(ValueError, match="expects 5 values"):
        a.move_joints([0.0, 0.0])

def test_move_to_home_sends_all_zeros(fake_lerobot):
    _, follower_instance = fake_lerobot
    follower_instance.get_observation.return_value = _fake_observation(
        [0.0] * 5, gripper=100.0
    )

    a = SO101FollowerAdapter(port="/dev/null", calibrate_on_connect=False)
    a.connect()
    assert a.move_to_home() is True

    sent = follower_instance.send_action.call_args.args[0]
    for name in ARM_MOTOR_NAMES:
        assert sent[f"{name}.pos"] == pytest.approx(0.0)

def test_home_position_constants_are_all_zero():
    assert HOME_JOINT_POSITIONS_RAD == [0.0] * ARM_DOFS


def test_gripper_open_commands_100(fake_lerobot):
    _, follower_instance = fake_lerobot
    follower_instance.get_observation.return_value = _fake_observation(
        [10.0] * 5, gripper=0.0
    )

    a = SO101FollowerAdapter(port="/dev/null", calibrate_on_connect=False)
    a.connect()
    assert a.gripper_open() is True

    sent = follower_instance.send_action.call_args.args[0]
    assert sent["gripper.pos"] == pytest.approx(GRIPPER_OPEN_LEROBOT)
    for name in ARM_MOTOR_NAMES:
        assert sent[f"{name}.pos"] == pytest.approx(10.0)

def test_gripper_close_commands_0(fake_lerobot):
    _, follower_instance = fake_lerobot
    follower_instance.get_observation.return_value = _fake_observation(
        [10.0] * 5, gripper=100.0
    )

    a = SO101FollowerAdapter(port="/dev/null", calibrate_on_connect=False)
    a.connect()
    assert a.gripper_close() is True

    sent = follower_instance.send_action.call_args.args[0]
    assert sent["gripper.pos"] == pytest.approx(GRIPPER_CLOSED_LEROBOT)

def test_gripper_get_width_normalises_0_to_1(fake_lerobot):
    _, follower_instance = fake_lerobot
    follower_instance.get_observation.return_value = _fake_observation(
        [0.0] * 5, gripper=50.0
    )

    a = SO101FollowerAdapter(port="/dev/null", calibrate_on_connect=False)
    a.connect()
    assert a.gripper_get_width() == pytest.approx(0.5)


def test_get_telemetry_returns_arm_joints_and_normalised_gripper(fake_lerobot):
    _, follower_instance = fake_lerobot
    follower_instance.get_observation.return_value = _fake_observation(
        [0.0, 90.0, 0.0, 0.0, 0.0], gripper=100.0
    )

    a = SO101FollowerAdapter(port="/dev/null", calibrate_on_connect=False)
    a.connect()

    frame = a.get_telemetry()
    assert len(frame.joints) == ARM_DOFS
    assert frame.joints[1] == pytest.approx(math.pi / 2)
    # A frame's gripper is 0.0 open and 1.0 closed; lerobot's 100 is open.
    assert frame.gripper == pytest.approx(0.0)
    assert frame.robot == "hf_so101_follower"
    assert frame.is_moving is False


def test_telemetry_extra_comes_about_once_a_second(fake_lerobot, instant_moves):
    _, follower_instance = fake_lerobot
    follower_instance.get_observation.return_value = _fake_observation([0.0] * 5, gripper=100.0)
    follower_instance.registers["Present_Voltage"] = dict(zip(MOTORS, (121, 122, 120, 121, 119, 123), strict=True))
    follower_instance.registers["Present_Temperature"] = {name: 30 + i for i, name in enumerate(MOTORS)}

    a = SO101FollowerAdapter(port="/dev/null", calibrate_on_connect=False)
    a.connect()
    assert a.get_telemetry().extra == {"supply_v": 12.1, "max_temp_c": 35.0}
    instant_moves.sleep(0.5)
    assert a.get_telemetry().extra is None
    instant_moves.sleep(0.6)
    assert a.get_telemetry().extra == {"supply_v": 12.1, "max_temp_c": 35.0}


def test_telemetry_extra_waits_while_a_command_has_the_bus(fake_lerobot, instant_moves):
    import threading

    _, follower_instance = fake_lerobot
    follower_instance.get_observation.return_value = _fake_observation([0.0] * 5, gripper=100.0)
    a = SO101FollowerAdapter(port="/dev/null", calibrate_on_connect=False)
    a.connect()
    reads_before = follower_instance.bus.sync_read.call_count

    taken, release = threading.Event(), threading.Event()

    def command() -> None:
        with a._bus_lock:
            taken.set()
            release.wait(5)

    holder = threading.Thread(target=command)
    holder.start()
    assert taken.wait(5)
    try:
        assert a._telemetry_extra.due(a._bus_lock, follower_instance) is None   # never waits for the bus
    finally:
        release.set()
        holder.join()
    assert follower_instance.bus.sync_read.call_count == reads_before
    assert a.get_telemetry().extra is not None                                   # the next frame has it


def test_emergency_stop_freezes_at_current_pose(fake_lerobot):
    _, follower_instance = fake_lerobot
    follower_instance.get_observation.return_value = _fake_observation(
        [10.0, 20.0, 30.0, 40.0, 50.0], gripper=42.0
    )

    a = SO101FollowerAdapter(port="/dev/null", calibrate_on_connect=False)
    a.connect()

    a.emergency_stop()

    sent = follower_instance.send_action.call_args.args[0]
    assert sent["shoulder_pan.pos"] == pytest.approx(10.0)
    assert sent["shoulder_lift.pos"] == pytest.approx(20.0)
    assert sent["gripper.pos"] == pytest.approx(42.0)

def test_emergency_stop_when_not_connected_is_noop():
    a = SO101FollowerAdapter(port="/dev/null")
    a.emergency_stop()
    assert a.is_connected() is False


def test_move_to_pose_requires_kinematics_extra_when_missing(fake_lerobot):
    """The ``fake_lerobot`` stub has no ``lerobot.model.kinematics``, so the guard fires."""
    from monorobot.hal.kinematics import KinematicsExtraNotInstalled

    _, follower_instance = fake_lerobot
    follower_instance.get_observation.return_value = _fake_observation(
        [0.0] * 5, gripper=100.0
    )

    a = SO101FollowerAdapter(port="/dev/null", calibrate_on_connect=False)
    a.connect()
    import importlib.util
    if importlib.util.find_spec("placo") is not None:
        pytest.skip("placo is installed; the not-installed-guard test doesn't apply")
    with pytest.raises(KinematicsExtraNotInstalled, match="so101_ik"):
        a.move_to_pose((0.1, 0.0, 0.2))

def test_get_end_effector_pose_requires_kinematics_extra_when_missing(fake_lerobot):
    from monorobot.hal.kinematics import KinematicsExtraNotInstalled

    _, follower_instance = fake_lerobot
    follower_instance.get_observation.return_value = _fake_observation(
        [0.0] * 5, gripper=100.0
    )

    a = SO101FollowerAdapter(port="/dev/null", calibrate_on_connect=False)
    a.connect()
    import importlib.util
    if importlib.util.find_spec("placo") is not None:
        pytest.skip("placo is installed; the not-installed-guard test doesn't apply")
    with pytest.raises(KinematicsExtraNotInstalled, match="so101_ik"):
        a.get_end_effector_pose()


@pytest.fixture
def empty_home(tmp_path, monkeypatch):
    """Fake HOME with no lerobot cache yet (no calibration seeded)."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    yield tmp_path

def _cache_dir(home: Path) -> Path:
    return home / ".cache/huggingface/lerobot/calibration/robots/so_follower"

def test_calibration_path_copied_into_cache(empty_home):
    _install_fake_lerobot()
    try:
        user_calib = empty_home / "my_arm_calibration.json"
        user_calib.write_text('{"shoulder_pan": {"id": 1}}')

        a = SO101FollowerAdapter(
            port="/dev/null",
            calibrate_on_connect=False,
            calibration_path=user_calib,
        )
        assert a.connect() is True

        target = _cache_dir(empty_home) / "hf_so101_follower.json"
        assert target.exists()
        assert target.read_text() == user_calib.read_text()
    finally:
        for name in ("lerobot.robots.so_follower", "lerobot.robots", "lerobot"):
            sys.modules.pop(name, None)

def test_calibration_path_missing_file_fails(empty_home):
    _install_fake_lerobot()
    try:
        a = SO101FollowerAdapter(
            port="/dev/null",
            calibrate_on_connect=False,
            calibration_path=empty_home / "does_not_exist.json",
        )
        assert a.connect() is False
    finally:
        for name in ("lerobot.robots.so_follower", "lerobot.robots", "lerobot"):
            sys.modules.pop(name, None)

def test_use_default_calibration_seeds_from_packaged_default(empty_home):
    from monorobot.hal.adapters.hf_so101.follower import _PACKAGED_DEFAULT_CALIBRATION

    assert _PACKAGED_DEFAULT_CALIBRATION.exists(), (
        f"Packaged default calibration missing: {_PACKAGED_DEFAULT_CALIBRATION}. "
        "Did you forget to commit it?"
    )

    _install_fake_lerobot()
    try:
        a = SO101FollowerAdapter(
            port="/dev/null",
            calibrate_on_connect=False,
            use_default_calibration=True,
        )
        assert a.connect() is True

        target = _cache_dir(empty_home) / "hf_so101_follower.json"
        assert target.exists()
        assert target.read_bytes() == _PACKAGED_DEFAULT_CALIBRATION.read_bytes()
    finally:
        for name in ("lerobot.robots.so_follower", "lerobot.robots", "lerobot"):
            sys.modules.pop(name, None)

def test_use_default_calibration_does_not_overwrite_user_file(empty_home):
    cache = _cache_dir(empty_home)
    cache.mkdir(parents=True)
    user_content = '{"shoulder_pan": {"id": 1, "custom": true}}'
    (cache / "hf_so101_follower.json").write_text(user_content)

    _install_fake_lerobot()
    try:
        a = SO101FollowerAdapter(
            port="/dev/null",
            calibrate_on_connect=False,
            use_default_calibration=True,  # even with this flag on
        )
        assert a.connect() is True

        target = _cache_dir(empty_home) / "hf_so101_follower.json"
        assert target.read_text() == user_content
    finally:
        for name in ("lerobot.robots.so_follower", "lerobot.robots", "lerobot"):
            sys.modules.pop(name, None)

def test_calibration_path_takes_priority_over_default(empty_home):
    _install_fake_lerobot()
    try:
        user_calib = empty_home / "explicit.json"
        user_calib.write_text('{"marker": "explicit"}')

        a = SO101FollowerAdapter(
            port="/dev/null",
            calibrate_on_connect=False,
            calibration_path=user_calib,
            use_default_calibration=True,
        )
        assert a.connect() is True

        target = _cache_dir(empty_home) / "hf_so101_follower.json"
        assert target.read_text() == '{"marker": "explicit"}'
    finally:
        for name in ("lerobot.robots.so_follower", "lerobot.robots", "lerobot"):
            sys.modules.pop(name, None)


# lerobot 0.6.1 registers the arm as so101_follower; hf_so101_follower is only monorobot's slug.
_CALIBRATE_COMMAND = (
    "lerobot-calibrate --robot.type=so101_follower --robot.port=/dev/null --robot.id=hf_so101_follower"
)

@pytest.fixture
def fake_lerobot_no_file(empty_home):
    follower_cls, follower_instance = _install_fake_lerobot()
    yield follower_cls, follower_instance
    for name in ("lerobot.robots.so_follower", "lerobot.robots", "lerobot"):
        sys.modules.pop(name, None)

@pytest.fixture
def no_terminal(monkeypatch):
    """An isolated driver's output is piped, so an input() prompt would hang startup unseen."""
    prompts: list[str] = []

    def _input(prompt: str = "") -> str:
        prompts.append(prompt)
        raise EOFError("no terminal")

    monkeypatch.setattr("builtins.input", _input)
    return prompts

def _lerobot_calibration_flow(instance: MagicMock, *, file_calibration: dict, motors_match: bool) -> None:
    """Make the fake behave like lerobot 0.6.1's SOFollower around calibration.

    Its connect() calls calibrate() when the motors' stored calibration differs from the file (or
    there is no file, ``is_calibrated``), and calibrate() asks for ENTER on stdin before writing the
    file to the motors. The adapter takes those steps itself and must never prompt.
    """
    instance.calibration = file_calibration
    instance.calibration_fpath = Path("/cache/robots/so_follower/hf_so101_follower.json")
    instance.is_calibrated = motors_match
    instance.calibrate.side_effect = lambda: input("Press ENTER to use provided calibration file")

def test_missing_calibration_error_prints_a_command_lerobot_accepts(fake_lerobot_no_file, caplog):
    with caplog.at_level(logging.ERROR):
        assert SO101FollowerAdapter(port="/dev/null").connect() is False
    assert _CALIBRATE_COMMAND in caplog.text

def test_packaged_default_warning_prints_a_command_lerobot_accepts(fake_lerobot_no_file, caplog):
    a = SO101FollowerAdapter(port="/dev/null", calibrate_on_connect=False, use_default_calibration=True)
    with caplog.at_level(logging.WARNING):
        assert a.connect() is True
    assert _CALIBRATE_COMMAND in caplog.text

def test_connect_writes_the_file_calibration_to_disagreeing_motors_without_prompting(
    fake_lerobot, no_terminal
):
    _, follower_instance = fake_lerobot
    follower_instance.get_observation.return_value = _fake_observation([0.0] * 5, gripper=100.0)
    file_calibration = {"shoulder_pan": object()}
    _lerobot_calibration_flow(follower_instance, file_calibration=file_calibration, motors_match=False)

    a = SO101FollowerAdapter(port="/dev/null")  # calibrate_on_connect defaults to True
    assert a.connect() is True
    assert no_terminal == []
    follower_instance.bus.write_calibration.assert_called_once_with(file_calibration)

def test_connect_leaves_agreeing_motors_alone(fake_lerobot, no_terminal):
    _, follower_instance = fake_lerobot
    follower_instance.get_observation.return_value = _fake_observation([0.0] * 5, gripper=100.0)
    _lerobot_calibration_flow(follower_instance, file_calibration={"shoulder_pan": object()}, motors_match=True)

    assert SO101FollowerAdapter(port="/dev/null").connect() is True
    assert no_terminal == []
    follower_instance.bus.write_calibration.assert_not_called()

def test_connect_without_any_calibration_fails_with_instructions_instead_of_prompting(
    fake_lerobot_no_file, no_terminal, caplog
):
    _, follower_instance = fake_lerobot_no_file
    _lerobot_calibration_flow(follower_instance, file_calibration={}, motors_match=False)

    a = SO101FollowerAdapter(port="/dev/null", require_calibration=False)
    with caplog.at_level(logging.ERROR):
        assert a.connect() is False
    assert no_terminal == []
    assert _CALIBRATE_COMMAND in caplog.text
    assert a.is_connected() is False
    follower_instance.bus.disconnect.assert_called_once()  # the serial port is closed again

def test_failed_connect_closes_the_port_and_the_cameras(fake_lerobot):
    """lerobot 0.6.1's connect() opens the bus, then the cameras, then configure()s the motors."""
    _, follower_instance = fake_lerobot
    camera = MagicMock(is_connected=False)
    camera.connect.side_effect = lambda: setattr(camera, "is_connected", True)
    follower_instance.cameras = {"wrist": camera}
    follower_instance.configure.side_effect = RuntimeError("configure: no status packet from motor 3")

    a = SO101FollowerAdapter(port="/dev/null", calibrate_on_connect=False)
    assert a.connect() is False
    follower_instance.bus.disconnect.assert_called_once_with(disable_torque=False)
    camera.disconnect.assert_called_once()  # free for the next connect


def _config_kwargs() -> dict:
    """The keyword arguments the adapter gave the fake SOFollowerRobotConfig."""
    return sys.modules["lerobot.robots.so_follower"].SOFollowerRobotConfig.call_args.kwargs

def _sent(follower_instance) -> list[dict[str, float]]:
    return [c.args[0] for c in follower_instance.send_action.call_args_list]

def _arm_deg(action: dict[str, float]) -> list[float]:
    return [action[f"{name}.pos"] for name in ARM_MOTOR_NAMES]

def _connected(follower_instance, arm_deg: list[float], gripper: float, **kwargs) -> SO101FollowerAdapter:
    """A connected follower whose servos sit at ``arm_deg`` (they move only where a test moves them)."""
    follower_instance.get_observation.return_value = _fake_observation(arm_deg, gripper=gripper)
    a = SO101FollowerAdapter(port="/dev/null", calibrate_on_connect=False, **kwargs)
    assert a.connect() is True
    return a

def test_the_teleop_cap_is_90_degrees_and_every_other_goal_keeps_10():
    from monorobot.hal.pacing import MAX_LEAD_DEG, TELEOP_MAX_LEAD_DEG

    assert (MAX_LEAD_DEG, TELEOP_MAX_LEAD_DEG) == (10.0, 90.0)

def _teleop_stream(a, start, target, *, step: float = 9.0, radians: bool = True, gripper: float = 0.5) -> int:
    """Send ``a`` a steady teleop stream from ``start`` to ``target`` (degrees; lerobot units with ``radians=False``),
    as Teleop and TeleopBridge stream: a first goal at ``start``, then each at most ``step`` from the one before on
    every joint. Returns how many goals it sent."""
    start, target = np.asarray(start, dtype=float), np.asarray(target, dtype=float)
    steps = max(1, math.ceil(float(np.max(np.abs(target - start))) / step))
    for k in range(steps + 1):
        goal = start + (target - start) * k / steps
        assert a.send_teleop_action([math.radians(v) for v in goal] if radians else goal.tolist(), gripper) is True
    return steps + 1

def _lagging_servos(follower_instance, arm_deg, creep=0.5) -> dict:
    """Servos that move each arm joint at most ``creep`` toward its goal just before each position read (the read
    before each goal): an arm that lags its goals and keeps moving, as soft servos chasing a far goal do, or, where
    ``creep`` is 0, a blocked joint (the table, an object, a hand). ``creep``: one number or one per joint, lerobot
    units (degrees with ``use_degrees``); set ``servos["creep"]`` to block or free joints. Returns the servos:
    ``pos`` and ``goal`` (``{motor: value}``) and ``leads`` (each goal's arm joints less where they were)."""
    pos = {name: float(arm_deg[i]) for i, name in enumerate(ARM_MOTOR_NAMES)}
    pos[GRIPPER_MOTOR_NAME] = float(follower_instance.get_observation.return_value[f"{GRIPPER_MOTOR_NAME}.pos"])
    servos = {"pos": pos, "goal": dict(pos), "creep": creep, "leads": []}

    def present():
        creeps = np.broadcast_to(np.asarray(servos["creep"], dtype=float), (len(ARM_MOTOR_NAMES),))
        for name, most in zip(ARM_MOTOR_NAMES, creeps):
            pos[name] += max(-most, min(most, servos["goal"][name] - pos[name]))
        return dict(pos)

    def write(action):
        servos["goal"].update({key.removesuffix(".pos"): float(value) for key, value in action.items()})
        servos["leads"].append(np.array([servos["goal"][name] - pos[name] for name in ARM_MOTOR_NAMES]))

    follower_instance.registers["present"] = present
    follower_instance.send_action.side_effect = write
    follower_instance.get_observation.side_effect = lambda: {f"{name}.pos": value for name, value in pos.items()}
    return servos

def _arm_pos(servos) -> np.ndarray:
    return np.array([servos["pos"][name] for name in ARM_MOTOR_NAMES])

def test_a_steady_teleop_stream_leads_the_arm_by_up_to_90_degrees_whole(fake_lerobot, caplog):
    """Teleop as it streams: a first goal at the arm, then each within 10 degrees of the last. On an arm that lags its
    goals and keeps moving, every goal goes out as asked, elbow_flex up to 85 degrees ahead: the follower keeps up with
    the leader."""
    _, follower_instance = fake_lerobot
    here = [0.0, 10.0, -20.0, 30.0, 0.0]
    a = _connected(follower_instance, here, gripper=50.0)
    servos = _lagging_servos(follower_instance, here)              # half a degree a goal
    order: list[str] = []
    read, write = follower_instance.bus.sync_read.side_effect, follower_instance.send_action.side_effect

    def reading(name, *args, **kwargs):
        order.append(name)
        return read(name, *args, **kwargs)

    def writing(action):
        order.append("send")
        write(action)
    follower_instance.bus.sync_read.side_effect = reading
    follower_instance.send_action.side_effect = writing

    asked = [46.0, 10.0, -110.0, 33.0, -4.0]                # pan +46, elbow -90, wrist +3, roll -4
    with caplog.at_level(logging.WARNING):
        count = _teleop_stream(a, here, asked, gripper=0.0)

    sent = _sent(follower_instance)
    assert len(sent) == count
    assert _arm_deg(sent[-1]) == pytest.approx(asked)
    assert sent[-1]["gripper.pos"] == pytest.approx(0.0)
    assert order[-2:] == ["Present_Position", "send"]       # measured in the same bus step, just before
    assert max(abs(lead[2]) for lead in servos["leads"]) > 80.0
    assert a.cut_goals == 0 and a._last_cut_deg == 0.0
    assert "cut to" not in caplog.text

def test_a_steady_teleop_stream_is_cut_to_90_degrees_from_where_the_arm_is(fake_lerobot, caplog):
    _, follower_instance = fake_lerobot
    here = [0.0, 10.0, -20.0, 30.0, 0.0]
    a = _connected(follower_instance, here, gripper=50.0)
    servos = _lagging_servos(follower_instance, here)

    asked = [120.0, 10.0, -125.0, 33.0, -4.0]               # pan +120, elbow -105, wrist +3, roll -4
    with caplog.at_level(logging.WARNING):
        _teleop_stream(a, here, asked, gripper=0.0)

    sent = _sent(follower_instance)[-1]
    lead = np.array(_arm_deg(sent)) - _arm_pos(servos)      # from where the arm was read, just before
    assert lead[[0, 2]] == pytest.approx([90.0, -90.0])     # cut to 90 from the arm
    assert _arm_deg(sent)[3:] == pytest.approx([33.0, -4.0])   # near joints as asked
    assert sent["gripper.pos"] == pytest.approx(0.0)        # the gripper isn't cut: a grip pushes past
    assert a.cut_goals > 0 and a._last_cut_deg > 0.0
    assert a._last_goal is None                             # a paced move after it starts from where the arm is
    first = next(r.getMessage() for r in caplog.records if "cut to" in r.getMessage())
    assert first.startswith("SO-101: a goal ") and first.endswith(
        "degrees from where the arm is was cut to 90 degrees from it; the arm lags its goals (blocked, overloaded, "
        "or sent a far goal) and catches up 90 degrees a goal")

def test_the_first_teleop_goal_after_connect_is_cut_to_10_degrees_from_the_arm(fake_lerobot, caplog):
    """A stream that starts far from the arm (an app that copies a far leader as it reads it, with no glide): its
    first goal starts a stream, so it gets the 10 degree cut every other goal gets, not 90. Never a 90 degree swing."""
    _, follower_instance = fake_lerobot
    a = _connected(follower_instance, [0.0, 10.0, -20.0, 30.0, 0.0], gripper=50.0)
    with caplog.at_level(logging.WARNING):
        assert a.send_teleop_action([math.radians(v) for v in (120.0, 10.0, -125.0, 33.0, -4.0)], 0.0) is True
    assert _arm_deg(_sent(follower_instance)[-1]) == pytest.approx([10.0, 10.0, -30.0, 33.0, -4.0])
    assert a.cut_goals == 1
    assert "SO-101: a goal 120 degrees from where the arm is was cut to 10 degrees from it" in caplog.text

def test_a_far_teleop_stream_is_approached_10_degrees_a_goal_then_widens(fake_lerobot):
    """A raw copy of a far leader, on servos that reach each goal: 10 degrees a goal while the target is more than 10
    from the last goal sent; once it is within 10, the stream is steady and the goal goes out whole."""
    _, follower_instance = fake_lerobot
    a = _connected(follower_instance, [0.0] * 5, gripper=50.0)
    positions = _servos_that_follow(follower_instance, [0.0] * 5, gripper=50.0)
    target = [math.radians(v) for v in (60.0, -35.0, 0.0, 0.0, 0.0)]
    pans = []
    for _ in range(8):
        before = positions["shoulder_pan"]
        assert a.send_teleop_action(target, 0.5)
        pans.append(positions["shoulder_pan"])
        assert positions["shoulder_pan"] - before <= 10.0 + 1e-9
    assert pans == pytest.approx([10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 60.0, 60.0])
    assert positions["shoulder_lift"] == pytest.approx(-35.0)

def test_a_teleop_goal_that_jumps_more_than_10_degrees_from_the_last_is_cut_to_10(fake_lerobot):
    """A wild policy action or a glitchy leader read mid-stream starts a stream again: cut to 10 from the arm. The
    reference is the goal as sent, so a stream that stays far stays cut to 10."""
    _, follower_instance = fake_lerobot
    a = _connected(follower_instance, [0.0] * 5, gripper=50.0)
    servos = _lagging_servos(follower_instance, [0.0] * 5)

    def pan_lead_after(deg: float) -> float:
        assert a.send_teleop_action([math.radians(deg), 0.0, 0.0, 0.0, 0.0], 0.5)
        return _sent(follower_instance)[-1]["shoulder_pan.pos"] - servos["pos"]["shoulder_pan"]

    _teleop_stream(a, [0.0] * 5, [30.0, 0.0, 0.0, 0.0, 0.0])
    assert _sent(follower_instance)[-1]["shoulder_pan.pos"] == pytest.approx(30.0)   # steady: whole
    assert pan_lead_after(39.5) > 30.0                      # 9.5 from the last: steady, whole
    assert _sent(follower_instance)[-1]["shoulder_pan.pos"] == pytest.approx(39.5)
    assert pan_lead_after(50.0) == pytest.approx(10.0)      # 10.5 from the last: a jump, cut to 10 from the arm
    assert pan_lead_after(55.0) == pytest.approx(10.0)      # 5 from the 50 asked, far from the goal sent: still 10

@pytest.mark.parametrize("between", ["emergency_stop", "move_joints", "gripper_open"])
def test_after_a_stop_or_another_command_the_next_teleop_goal_starts_a_stream(fake_lerobot, instant_moves, between):
    """Only a teleop goal continues a teleop stream: after a stop or another command's goal, the next one is cut to 10
    from the arm, even within 10 of the last teleop goal."""
    _, follower_instance = fake_lerobot
    a = _connected(follower_instance, [0.0] * 5, gripper=50.0)
    servos = _lagging_servos(follower_instance, [0.0] * 5)
    _teleop_stream(a, [0.0] * 5, [30.0, 0.0, 0.0, 0.0, 0.0])
    assert _sent(follower_instance)[-1]["shoulder_pan.pos"] == pytest.approx(30.0)
    if between == "emergency_stop":
        a.emergency_stop()
    elif between == "move_joints":
        assert a.move_joints([math.radians(v) for v in _arm_pos(servos)]) is True   # where the arm is: one goal
    else:
        assert a.gripper_open() is True
    assert a._teleop is None                                # the stream has ended
    assert a.send_teleop_action([math.radians(35.0), 0.0, 0.0, 0.0, 0.0], 0.5)
    assert _sent(follower_instance)[-1]["shoulder_pan.pos"] - servos["pos"]["shoulder_pan"] == pytest.approx(10.0)

def test_move_joints_right_after_teleop_paces_from_the_arm(fake_lerobot, instant_moves):
    """The arm trails its last teleop goal by over 50 degrees: a paced move back starts from where the arm is, not from
    that goal, so none of its goals pushes the arm on toward the abandoned teleop goal."""
    _, follower_instance = fake_lerobot
    a = _connected(follower_instance, [0.0] * 5, gripper=50.0)
    servos = _lagging_servos(follower_instance, [0.0] * 5)
    teleop = _teleop_stream(a, [0.0] * 5, [60.0, 0.0, 0.0, 0.0, 0.0])
    assert _sent(follower_instance)[-1]["shoulder_pan.pos"] == pytest.approx(60.0)
    servos["creep"] = 0.0                                   # blocked from here
    at = servos["pos"]["shoulder_pan"]
    assert a.move_joints([math.radians(-20.0), 0.0, 0.0, 0.0, 0.0]) is False     # blocked: abandoned
    pans = [action["shoulder_pan.pos"] for action in _sent(follower_instance)[teleop:]]
    assert pans and max(pans) <= at + 1e-9 and min(pans) == pytest.approx(at - 10.0)

def test_a_blocked_arm_is_pushed_at_most_10_degrees_ahead_by_a_steady_stream(fake_lerobot, caplog):
    """The table, an object or a hand: the stream walks on 3 degrees a tick, but a joint that made no progress toward
    its last goal (pacing.stalled) is cut to 10 from where it is, so it pushes no harder than any other goal makes
    it."""
    _, follower_instance = fake_lerobot
    a = _connected(follower_instance, [0.0] * 5, gripper=50.0)     # its servos never move
    with caplog.at_level(logging.WARNING):
        for k in range(1, 41):                              # a stream walking away 3 degrees a tick, to 120
            assert a.send_teleop_action([math.radians(3.0 * k), 0.0, 0.0, 0.0, 0.0], 0.5) is True
    pans = [action["shoulder_pan.pos"] for action in _sent(follower_instance)]
    assert pans[:3] == pytest.approx([3.0, 6.0, 9.0]) and max(pans) == pytest.approx(10.0)
    assert a.cut_goals == 37                                # 12 to 120, each cut to 10
    assert "cut to 90" not in caplog.text and "cut to 10 degrees from it" in caplog.text

def test_a_lagging_joint_that_keeps_moving_is_never_cut_to_10(fake_lerobot):
    """The same stream on an arm that lags it but moves half a degree a goal: led by up to 90, cut there, never 10."""
    _, follower_instance = fake_lerobot
    a = _connected(follower_instance, [0.0] * 5, gripper=50.0)
    servos = _lagging_servos(follower_instance, [0.0] * 5)
    for k in range(1, 41):
        assert a.send_teleop_action([math.radians(3.0 * k), 0.0, 0.0, 0.0, 0.0], 0.5) is True
    pan_leads = [lead[0] for lead in servos["leads"]]
    assert max(pan_leads) == pytest.approx(90.0) and pan_leads[-1] == pytest.approx(90.0)
    assert a._cuts.count == 0 and a._teleop_cuts.count > 0

STEP_DEG = 360.0 / 4096                                    # one STS3215 encoder step

def test_a_stalled_joint_freed_comes_back_10_degrees_a_goal_never_by_its_whole_lead(fake_lerobot):
    """Held by a hand while the leader walks on to 63; let go, the joint moves freely (3 degrees a goal at a 10 degree
    error). It is approached as a stream start: 10 degrees ahead a goal until its goal is near the one sent, so the
    first whole goal is at most 20 degrees ahead, never the 60 the leader is ahead by."""
    _, follower_instance = fake_lerobot
    a = _connected(follower_instance, [0.0] * 5, gripper=50.0)
    servos = _lagging_servos(follower_instance, [0.0] * 5, creep=0.0)  # held
    for k in range(1, 22):                                  # to 63, 3 a tick
        assert a.send_teleop_action([math.radians(3.0 * k), 0.0, 0.0, 0.0, 0.0], 0.5)
    assert max(lead[0] for lead in servos["leads"]) == pytest.approx(10.0)
    held = len(servos["leads"])
    servos["creep"] = 3.0                                   # let go
    for _ in range(30):                                     # the leader stays at 63
        assert a.send_teleop_action([math.radians(63.0), 0.0, 0.0, 0.0, 0.0], 0.5)
    after = [lead[0] for lead in servos["leads"][held:]]
    assert after[0] == pytest.approx(10.0) and max(after) <= 20.0 + 1e-9
    assert _sent(follower_instance)[-1]["shoulder_pan.pos"] == pytest.approx(63.0)   # there, whole, in the end

def test_a_blocked_joint_whose_read_jitters_stays_held_at_10(fake_lerobot):
    """A blocked joint whose read moves 3 encoder steps on (0.26 degrees, over the stall threshold) is not let go."""
    _, follower_instance = fake_lerobot
    a = _connected(follower_instance, [0.0] * 5, gripper=50.0)
    servos = _lagging_servos(follower_instance, [0.0] * 5, creep=0.0)
    for k in range(1, 21):
        assert a.send_teleop_action([math.radians(3.0 * k), 0.0, 0.0, 0.0, 0.0], 0.5)
    servos["pos"]["shoulder_pan"] += 3 * STEP_DEG           # jitter on, still blocked
    assert a.send_teleop_action([math.radians(63.0), 0.0, 0.0, 0.0, 0.0], 0.5)
    servos["pos"]["shoulder_pan"] -= STEP_DEG               # and a step back
    assert a.send_teleop_action([math.radians(66.0), 0.0, 0.0, 0.0, 0.0], 0.5)
    assert max(lead[0] for lead in servos["leads"]) == pytest.approx(10.0)

def test_a_blocked_joint_with_a_step_of_read_noise_is_still_held(fake_lerobot):
    """Read noise of an encoder step either way, goal after goal, is no progress: under the stall threshold."""
    _, follower_instance = fake_lerobot
    a = _connected(follower_instance, [0.0] * 5, gripper=50.0)
    servos = _lagging_servos(follower_instance, [0.0] * 5, creep=0.0)
    for k in range(1, 41):
        servos["pos"]["shoulder_pan"] = STEP_DEG if k % 2 else -STEP_DEG
        assert a.send_teleop_action([math.radians(3.0 * k), 0.0, 0.0, 0.0, 0.0], 0.5)
    assert max(lead[0] for lead in servos["leads"]) <= 10.0 + 2 * STEP_DEG

def test_a_hold_is_said_once_naming_the_joint_and_its_progress(fake_lerobot, caplog):
    """The real-arm check of the stall threshold: shoulder_lift too weak at its error for its load (0.1 degrees a goal)
    is held and said once, with its progress; shoulder_pan, free, isn't; wrist_flex, at rest a degree or two under its
    goal (sag), is held too, but the cap cuts nothing there, so nothing is said."""
    _, follower_instance = fake_lerobot
    a = _connected(follower_instance, [0.0] * 5, gripper=50.0)
    _lagging_servos(follower_instance, [0.0] * 5, creep=[0.5, 0.1, 0.5, 0.0, 0.5])
    with caplog.at_level(logging.WARNING):
        for k in range(1, 31):
            assert a.send_teleop_action([math.radians(v) for v in (3.0 * k, 3.0 * k, 0.0, 1.5, 0.0)], 0.5)
    lines = [r.getMessage() for r in caplog.records if "is held to" in r.getMessage()]
    assert lines == [
        "SO-101: shoulder_lift is held to 10 degrees from the arm in teleop: it moved 0.10 degrees toward its goal "
        "since the last call, under 0.25 twice in a row (blocked, or too weak at that error for its load); it widens "
        "again once its goal is within 10 degrees of the goal sent"
    ]

def test_hold_lines_are_said_once_then_counted_every_5_s(fake_lerobot, instant_moves, caplog):
    """A blocked joint with its goal 15 degrees off, held only by "stalled twice in a row": a read that moves 3 steps
    on every third call ends each hold, and the next two start another. 5.5 s of it at 60 calls a second is one line,
    then, past 5 s, one more counting the rest, as the cut line is said."""
    _, follower_instance = fake_lerobot
    a = _connected(follower_instance, [0.0] * 5, gripper=50.0)
    servos = _lagging_servos(follower_instance, [0.0] * 5, creep=0.0)
    for k in range(1, 6):
        assert a.send_teleop_action([math.radians(3.0 * k), 0.0, 0.0, 0.0, 0.0], 0.5)
    with caplog.at_level(logging.WARNING):
        for k in range(330):                                # 5.5 s at 60 calls a second
            servos["pos"]["shoulder_pan"] = 3 * STEP_DEG if k % 3 == 0 else 0.0
            assert a.send_teleop_action([math.radians(15.0), 0.0, 0.0, 0.0, 0.0], 0.5)
            instant_moves.sleep(1 / 60)
    lines = [r.getMessage() for r in caplog.records if "held to" in r.getMessage() or "teleop hold" in r.getMessage()]
    assert a._holds.count > 50 and len(lines) == 2
    assert lines[0].startswith("SO-101: shoulder_pan is held to 10 degrees from the arm in teleop")
    summary = re.fullmatch(r"SO-101: (\d+) more teleop hold\(s\) in 5 s: shoulder_pan (\d+) \(moved 0.00 to 0.00\)",
                           lines[1])
    assert summary and int(summary[1]) == int(summary[2]) > 90
    assert max(lead[0] for lead in servos["leads"]) <= 15.0 + 1e-9

def test_a_hold_of_a_joint_moving_away_from_its_goal_is_not_blamed_on_its_load(fake_lerobot, caplog):
    """Pushed back (or coasting the old way through a turn), the joint moved away from its goal: the line says so, so
    the real-arm check doesn't read it as a joint too weak for its load."""
    _, follower_instance = fake_lerobot
    a = _connected(follower_instance, [0.0] * 5, gripper=50.0)
    servos = _lagging_servos(follower_instance, [0.0] * 5, creep=0.0)
    with caplog.at_level(logging.WARNING):
        for k in range(1, 11):
            servos["pos"]["shoulder_pan"] -= 0.5             # pushed back half a degree a goal
            assert a.send_teleop_action([math.radians(3.0 * k), 0.0, 0.0, 0.0, 0.0], 0.5)
    lines = [r.getMessage() for r in caplog.records if "is held to" in r.getMessage()]
    assert len(lines) == 1 and "it moved -0.50 degrees toward its goal" in lines[0]
    assert "(moved away from its goal: coasting through a turn, or pushed back)" in lines[0]
    assert "too weak" not in lines[0]

def test_a_goal_ends_the_teleop_stream_before_its_write(fake_lerobot):
    """A move_joints goal whose write fails still ended the stream: the next teleop goal, within 10 of the last one but
    far from the arm, starts a stream and is cut to 10."""
    _, follower_instance = fake_lerobot
    a = _connected(follower_instance, [0.0] * 5, gripper=50.0)
    servos = _lagging_servos(follower_instance, [0.0] * 5)
    _teleop_stream(a, [0.0] * 5, [60.0, 0.0, 0.0, 0.0, 0.0])
    write = follower_instance.send_action.side_effect
    follower_instance.send_action.side_effect = RuntimeError("no status packet")
    with pytest.raises(RuntimeError, match="no status packet"):
        a.move_joints([math.radians(v) for v in _arm_pos(servos)])   # where the arm is: one goal, its write fails
    follower_instance.send_action.side_effect = write
    assert a.send_teleop_action([math.radians(63.0), 0.0, 0.0, 0.0, 0.0], 0.5)
    assert servos["leads"][-1][0] == pytest.approx(10.0)

def test_one_stalled_goal_alone_does_not_cut_a_lagging_joint(fake_lerobot):
    """A late tick that brings two calls together reads as no progress once: nothing is cut for it."""
    _, follower_instance = fake_lerobot
    a = _connected(follower_instance, [0.0] * 5, gripper=50.0)
    servos = _lagging_servos(follower_instance, [0.0] * 5)
    for k in range(1, 16):
        assert a.send_teleop_action([math.radians(3.0 * k), 0.0, 0.0, 0.0, 0.0], 0.5)
    servos["creep"] = 0.0                                   # the bunched call: no time to move
    assert a.send_teleop_action([math.radians(48.0), 0.0, 0.0, 0.0, 0.0], 0.5)
    servos["creep"] = 0.5
    assert a.send_teleop_action([math.radians(51.0), 0.0, 0.0, 0.0, 0.0], 0.5)
    assert [lead[0] > 30.0 for lead in servos["leads"][-2:]] == [True, True]
    assert a._cuts.count == 0

def test_one_stalled_joint_is_cut_to_10_while_the_others_follow(fake_lerobot):
    """Per joint: shoulder_lift held by a hand, shoulder_pan free and lagging. The lift is pushed 10 degrees ahead at
    most; the pan's goals go out whole, up to 75 degrees ahead of it."""
    _, follower_instance = fake_lerobot
    a = _connected(follower_instance, [0.0] * 5, gripper=50.0)
    servos = _lagging_servos(follower_instance, [0.0] * 5, creep=[0.5, 0.0, 0.5, 0.5, 0.5])
    for k in range(1, 31):                                  # both to 90, 3 degrees a tick
        assert a.send_teleop_action([math.radians(3.0 * k), math.radians(3.0 * k), 0.0, 0.0, 0.0], 0.5)
    leads = np.array(servos["leads"])
    assert np.max(leads[:, 1]) == pytest.approx(10.0)       # held: no harder than 10
    assert np.max(leads[:, 0]) > 70.0                       # free: whole
    assert _sent(follower_instance)[-1]["shoulder_pan.pos"] == pytest.approx(90.0)

def test_only_teleop_goals_get_the_90_degree_cap(fake_lerobot, instant_moves, caplog):
    """The same lagging arm: a steady teleop stream leads it by up to 90 degrees, but move_joints by 10
    (pacing.MAX_LEAD_DEG), straight after the stream, and each cut line names the cap it cut to."""
    _, follower_instance = fake_lerobot
    a = _connected(follower_instance, [0.0] * 5, gripper=50.0)
    servos = _lagging_servos(follower_instance, [0.0] * 5)

    with caplog.at_level(logging.WARNING):
        teleop = _teleop_stream(a, [0.0] * 5, [120.0, 0.0, 0.0, 0.0, 0.0])
        assert servos["leads"][-1][0] == pytest.approx(90.0)
        servos["creep"] = 0.0                               # blocked from here
        at = servos["pos"]["shoulder_pan"]
        assert a.move_joints([math.radians(40.0), 0.0, 0.0, 0.0, 0.0]) is False   # blocked: abandoned
    moves = [action["shoulder_pan.pos"] for action in _sent(follower_instance)[teleop:]]
    assert len(moves) > 10 and max(moves) == pytest.approx(at + 10.0)   # from the arm, each cut to 10
    lines = [r.getMessage() for r in caplog.records if "cut to" in r.getMessage()]
    assert "was cut to 90 degrees from it" in lines[0] and "catches up 90 degrees a goal" in lines[0]
    assert "was cut to 10 degrees from it" in lines[1] and "catches up 10 degrees a goal" in lines[1]

def test_a_connect_ends_the_teleop_stream_even_when_its_first_read_fails(fake_lerobot):
    """connect() again mid-run, its first read failing: the old stream is gone, so a goal within 10 of its last one,
    far from the arm, starts a stream and is cut to 10."""
    _, follower_instance = fake_lerobot
    a = _connected(follower_instance, [0.0] * 5, gripper=50.0)
    servos = _lagging_servos(follower_instance, [0.0] * 5)
    _teleop_stream(a, [0.0] * 5, [60.0, 0.0, 0.0, 0.0, 0.0])
    observe = follower_instance.get_observation.side_effect
    follower_instance.get_observation.side_effect = RuntimeError("no status packet")
    assert a.connect() is True                              # "using open as default"
    follower_instance.get_observation.side_effect = observe
    assert a._teleop is None and a._last_goal is None
    assert a.send_teleop_action([math.radians(63.0), 0.0, 0.0, 0.0, 0.0], 0.5)
    assert servos["leads"][-1][0] == pytest.approx(10.0)

def test_disconnect_and_connect_end_the_teleop_stream(fake_lerobot):
    _, follower_instance = fake_lerobot
    a = _connected(follower_instance, [0.0] * 5, gripper=50.0, on_exit="hold")
    servos = _lagging_servos(follower_instance, [0.0] * 5)
    _teleop_stream(a, [0.0] * 5, [60.0, 0.0, 0.0, 0.0, 0.0])
    a.disconnect()
    assert a._teleop is None
    assert a.connect() is True
    assert a.send_teleop_action([math.radians(63.0), 0.0, 0.0, 0.0, 0.0], 0.5)
    assert servos["leads"][-1][0] == pytest.approx(10.0)

def test_with_use_degrees_false_the_stream_rules_are_in_degrees(fake_lerobot):
    """In lerobot's units a step is measured in degrees: 7 units on wrist_roll's full turn is 12.6 degrees, a jump."""
    _, follower_instance = fake_lerobot
    _range_calibration(follower_instance)
    a = _connected(follower_instance, [0.0] * 5, gripper=50.0, use_degrees=False)
    servos = _lagging_servos(follower_instance, [0.0] * 5)
    _teleop_stream(a, [0.0] * 5, [0.0, 0.0, 0.0, 0.0, 30.0], step=5.0, radians=False)   # 9 degrees a goal: steady
    assert _arm_deg(_sent(follower_instance)[-1])[4] == pytest.approx(30.0)
    assert a.send_teleop_action([0.0, 0.0, 0.0, 0.0, 37.0], 0.5)                       # 7 units: a jump
    assert servos["leads"][-1][4] == pytest.approx(10.0 * 200 / 360)                   # 10 degrees' worth

def test_move_joints_sends_its_last_goal_again_until_the_arm_can_take_it_whole(fake_lerobot, instant_moves):
    """An arm that lags a paced move by 30 degrees: the last goals are cut, and sent again until the arm is near."""
    _, follower_instance = fake_lerobot
    a = _connected(follower_instance, [0.0] * 5, gripper=50.0)
    positions = _servos_that_follow(follower_instance, [0.0] * 5, gripper=50.0)
    write = follower_instance.send_action.side_effect
    lagging: list[float] = []

    def slow(action):                                       # the servo gets only a third of the way there
        here = positions["shoulder_pan"]
        write(action)
        positions["shoulder_pan"] = here + (positions["shoulder_pan"] - here) / 3
        lagging.append(action["shoulder_pan.pos"] - here)
    follower_instance.send_action.side_effect = slow

    assert a.move_joints([math.radians(90.0), 0.0, 0.0, 0.0, 0.0], speed=1.0) is True
    assert max(lagging) <= 10.0 + 1e-9                       # never further ahead of the arm than that
    assert a.cut_goals > 0
    assert _sent(follower_instance)[-1]["shoulder_pan.pos"] == pytest.approx(90.0)   # the target, whole

def _paced_send_time(gap_deg: float, speed: float = 0.5) -> float:
    """How long the paced move's goals take to send, one per tick (``_stream_waypoints``)."""
    from monorobot.hal.pacing import RATE_HZ, waypoints

    return len(waypoints([0.0], [gap_deg], speed)) / RATE_HZ

def test_move_joints_on_a_blocked_arm_gives_up_after_catch_up_s(fake_lerobot, instant_moves, caplog):
    from monorobot.hal.pacing import CATCH_UP_S

    _, follower_instance = fake_lerobot
    a = _connected(follower_instance, [0.0] * 5, gripper=50.0)     # its servos never move
    began = instant_moves.now
    with caplog.at_level(logging.WARNING):
        assert a.move_joints([math.radians(40.0), 0.0, 0.0, 0.0, 0.0]) is False
    assert max(action["shoulder_pan.pos"] for action in _sent(follower_instance)) == pytest.approx(10.0)
    assert instant_moves.now - began == pytest.approx(_paced_send_time(40.0) + CATCH_UP_S, abs=0.05)
    assert "is it blocked? Move abandoned" in caplog.text
    a.emergency_stop()                                      # the freeze: where the arm is, nothing cut
    assert a._last_cut_deg == 0.0

def test_the_cut_is_said_once_then_at_most_every_5_s(fake_lerobot, instant_moves, caplog):
    _, follower_instance = fake_lerobot
    a = _connected(follower_instance, [0.0] * 5, gripper=50.0)
    _lagging_servos(follower_instance, [0.0] * 5)          # half a degree a goal
    far = [math.radians(135.0), 0.0, 0.0, 0.0, 0.0]
    with caplog.at_level(logging.WARNING):
        _teleop_stream(a, [0.0] * 5, [135.0, 0.0, 0.0, 0.0, 0.0])  # 9 degrees a goal: the last 5 cut to 90
        for _ in range(30):                                 # 30 more far goals in 1 s
            a.send_teleop_action(far, 0.5)
            instant_moves.sleep(1 / 30)
        instant_moves.sleep(5.0)
        a.send_teleop_action(far, 0.5)
    lines = [r.getMessage() for r in caplog.records if "cut to" in r.getMessage()]
    assert len(lines) == 2 and a.cut_goals == 36
    assert lines[1].startswith("SO-101: 35 more goal(s) cut to 90 degrees from where the arm is in 6 s (the farthest ")

def test_the_cut_line_names_the_cap_of_the_joint_it_cut(fake_lerobot, caplog):
    """With a per-joint ``max_relative_target`` the caps differ (here 2 on shoulder_lift, 10 elsewhere): the line names
    the joint cut furthest past its own cap, not the widest cap."""
    _, follower_instance = fake_lerobot
    caps = {**{name: 30 for name in ARM_MOTOR_NAMES}, "shoulder_lift": 2, GRIPPER_MOTOR_NAME: 100}
    a = _connected(follower_instance, [0.0] * 5, gripper=50.0, max_relative_target=caps)
    with caplog.at_level(logging.WARNING):
        assert a.send_teleop_action([math.radians(15.0), math.radians(20.0), 0.0, 0.0, 0.0], 0.5)
    assert _arm_deg(_sent(follower_instance)[-1])[:2] == pytest.approx([10.0, 2.0])
    assert "a goal 20 degrees from where the arm is was cut to 2 degrees from it" in caplog.text

def test_max_relative_target_is_applied_by_the_adapter_not_lerobot(fake_lerobot):
    """lerobot's own check logs under the bus lock, so the adapter cuts the arm joints and the gripper itself."""
    _, follower_instance = fake_lerobot
    a = _connected(follower_instance, [0.0] * 5, gripper=50.0, max_relative_target=4)
    assert _config_kwargs()["max_relative_target"] is None
    assert a.send_teleop_action([math.radians(20.0), 0.0, 0.0, 0.0, 0.0], 0.0)
    sent = _sent(follower_instance)[-1]
    assert sent["shoulder_pan.pos"] == pytest.approx(4.0) and sent["gripper.pos"] == pytest.approx(46.0)

def test_max_relative_target_tightens_the_cap_but_never_loosens_it(fake_lerobot, instant_moves):
    _, follower_instance = fake_lerobot
    caps = {**{name: 30 for name in ARM_MOTOR_NAMES}, "shoulder_pan": 120, "shoulder_lift": 2, GRIPPER_MOTOR_NAME: 25}
    a = _connected(follower_instance, [0.0] * 5, gripper=50.0, max_relative_target=caps)
    servos = _lagging_servos(follower_instance, [0.0] * 5)
    teleop = _teleop_stream(a, [0.0] * 5, [150.0, 40.0, 40.0, 0.0, 0.0], gripper=1.0)
    sent = _sent(follower_instance)[-1]
    lead = np.array(_arm_deg(sent)) - _arm_pos(servos)
    assert lead[:3] == pytest.approx([90.0, 2.0, 30.0])     # 120 doesn't loosen the teleop 90; 2, 30 tighten it
    assert sent["gripper.pos"] == pytest.approx(75.0)
    # Every other goal: 30 and 120 don't loosen the 10; 2 tightens it. A blocked arm, from where it is.
    servos["creep"] = 0.0
    assert a.move_joints([math.radians(v) for v in (-40.0, -40.0, -40.0, 0.0, 0.0)]) is False   # blocked: abandoned
    moves = np.array([_arm_deg(action) for action in _sent(follower_instance)[teleop:]]) - _arm_pos(servos)
    assert np.max(np.abs(moves), axis=0)[:3] == pytest.approx([10.0, 2.0, 10.0])

def _range_calibration(follower_instance) -> dict:
    """Give the fake bus the calibration lerobot normalises with: the packaged default's ranges (shoulder_pan
    2704 encoder steps, about 238 degrees; wrist_roll 4095, a full turn)."""
    import json

    from monorobot.hal.adapters.hf_so101 import follower as follower_module

    data = json.loads(follower_module._PACKAGED_DEFAULT_CALIBRATION.read_text())
    calibration = {name: types.SimpleNamespace(**fields) for name, fields in data.items()}
    follower_instance.bus.calibration = calibration
    return calibration

def _units_a_degree(entry) -> float:
    """lerobot's -100..100 units in a degree on a joint with this calibrated range (an STS3215: 4095 steps a turn)."""
    return 200.0 * 4095 / (360.0 * (entry.range_max - entry.range_min))

def _farthest_sent(follower_instance, after: int = 0) -> list[float]:
    """Each arm joint's farthest goal from 0 among the actions written after the first ``after``."""
    return np.max(np.abs([_arm_deg(action) for action in _sent(follower_instance)[after:]]), axis=0).tolist()

def test_with_use_degrees_false_the_cut_is_10_degrees_in_each_joints_units(fake_lerobot, instant_moves, caplog):
    """lerobot's -100..100 spans each joint's calibrated range, so 10 units are 18 degrees on wrist_roll's full
    turn. The cut is 10 degrees on every joint in both unit modes: 10 degrees' worth of that joint's units. Here
    move_joints on a blocked arm: each goal cut to 10 degrees from it."""
    _, follower_instance = fake_lerobot
    calibration = _range_calibration(follower_instance)
    a = _connected(follower_instance, [0.0] * 5, gripper=50.0, use_degrees=False)
    signs = [1.0, -1.0, 1.0, -1.0, 1.0]

    with caplog.at_level(logging.WARNING):
        assert a.move_joints([100.0 * s for s in signs]) is False             # blocked: abandoned

    expected = [10.0 * _units_a_degree(calibration[name]) for name in ARM_MOTOR_NAMES]
    farthest = _farthest_sent(follower_instance)
    assert farthest == pytest.approx(expected)
    assert farthest[0] == pytest.approx(8.41, abs=0.01) and farthest[4] == pytest.approx(5.56, abs=0.01)
    assert "cut to 10 degrees from it" in caplog.text

def test_with_use_degrees_false_a_steady_teleop_stream_is_cut_to_90_degrees_in_each_joints_units(
    fake_lerobot, caplog,
):
    """In lerobot's units the stream's steps and the cut are measured in degrees too: 5 units a goal is at most 9
    degrees (wrist_roll's full turn), and 90 degrees is 75.7 units on shoulder_pan, 50 on wrist_roll."""
    _, follower_instance = fake_lerobot
    calibration = _range_calibration(follower_instance)
    signs = np.array([1.0, -1.0, 1.0, -1.0, 1.0])
    start = -10.0 * signs                                   # 10 units the other way from each joint's target
    a = _connected(follower_instance, list(start), gripper=50.0, use_degrees=False)
    servos = _lagging_servos(follower_instance, start)     # half a unit a goal: 0.48 to 0.9 degrees

    near = start.copy()
    near[0] = 60.0
    _teleop_stream(a, start, near, step=5.0, radians=False)
    assert _arm_deg(_sent(follower_instance)[-1])[0] == pytest.approx(60.0)   # about 63 units, 75 degrees: whole
    with caplog.at_level(logging.WARNING):
        _teleop_stream(a, near, 100.0 * signs, step=5.0, radians=False)

    lead = np.array(_arm_deg(_sent(follower_instance)[-1])) - _arm_pos(servos)
    expected = [s * 90.0 * _units_a_degree(calibration[name]) for s, name in zip(signs, ARM_MOTOR_NAMES)]
    assert lead == pytest.approx(expected)
    assert lead[0] == pytest.approx(75.72, abs=0.01) and lead[4] == pytest.approx(50.0, abs=0.01)
    assert "cut to 90 degrees from it" in caplog.text

def test_with_use_degrees_false_max_relative_target_is_still_lerobot_units(fake_lerobot, instant_moves):
    _, follower_instance = fake_lerobot
    _range_calibration(follower_instance)
    a = _connected(follower_instance, [0.0] * 5, gripper=50.0, use_degrees=False, max_relative_target=7)
    servos = _lagging_servos(follower_instance, [0.0] * 5)
    teleop = _teleop_stream(a, [0.0] * 5, [100.0] * 5, step=5.0, radians=False, gripper=0.0)
    sent = _sent(follower_instance)[-1]
    # 7 units tightens every joint's 90 degrees in teleop (75.7 units on shoulder_pan, 50 on wrist_roll).
    assert np.array(_arm_deg(sent)) - _arm_pos(servos) == pytest.approx([7.0] * 5)
    assert sent["gripper.pos"] == pytest.approx(43.0)
    # Every other goal: 7 units tightens shoulder_pan's 8.4 (10 degrees); wrist_roll's 10 degrees, 5.6 units, is
    # tighter than 7. A blocked arm, from where it is to -100.
    servos["creep"] = 0.0
    assert a.move_joints([-100.0] * 5) is False
    moves = np.array([_arm_deg(action) for action in _sent(follower_instance)[teleop:]]) - _arm_pos(servos)
    assert np.max(np.abs(moves), axis=0) == pytest.approx([7.0, 7.0, 7.0, 7.0, 10.0 * 200 / 360])

def test_with_use_degrees_false_and_no_readable_range_each_joint_is_taken_as_a_full_turn(fake_lerobot, caplog):
    """The widest range there is: the fewest units a degree, so the cut is never looser than 90 degrees in teleop
    (10 everywhere else)."""
    _, follower_instance = fake_lerobot
    with caplog.at_level(logging.WARNING):
        a = _connected(follower_instance, [0.0] * 5, gripper=50.0, use_degrees=False)
    assert "calibrated range" in caplog.text
    np.testing.assert_allclose(a._arm_caps * a._units_a_degree, [10.0 * 200 / 360] * 5)
    servos = _lagging_servos(follower_instance, [0.0] * 5)
    _teleop_stream(a, [0.0] * 5, [100.0] * 5, step=5.0, radians=False)
    lead = np.array(_arm_deg(_sent(follower_instance)[-1])) - _arm_pos(servos)
    assert lead == pytest.approx([90.0 * 200 / 360] * 5)

def test_with_use_degrees_true_the_calibration_changes_nothing(fake_lerobot):
    _, follower_instance = fake_lerobot
    _range_calibration(follower_instance)
    a = _connected(follower_instance, [0.0] * 5, gripper=50.0)
    servos = _lagging_servos(follower_instance, [0.0] * 5)
    _teleop_stream(a, [0.0] * 5, [120.0] * 5)
    assert np.array(_arm_deg(_sent(follower_instance)[-1])) - _arm_pos(servos) == pytest.approx([90.0] * 5)

@pytest.mark.parametrize("bad", [0, -5, True, "ten", float("nan"), {"shoulder_pan": 5.0}])
def test_max_relative_target_rejects_values_lerobot_cannot_use(bad):
    with pytest.raises(ValueError, match="max_relative_target"):
        SO101FollowerAdapter(port="/dev/null", max_relative_target=bad)


# lerobot 0.6.1 keeps calibration in lerobot.utils.constants.HF_LEROBOT_CALIBRATION, which these move.
_CALIBRATION_ROOTS = [
    ({"HF_LEROBOT_CALIBRATION": "{tmp}/cal"}, "{tmp}/cal"),
    ({"HF_LEROBOT_HOME": "{tmp}/lerobot_home"}, "{tmp}/lerobot_home/calibration"),
    ({"HF_HOME": "{tmp}/hf"}, "{tmp}/hf/lerobot/calibration"),
    ({"HF_HOME": "~/hf"}, "{tmp}/hf/lerobot/calibration"),
    ({"XDG_CACHE_HOME": "{tmp}/xdg"}, "{tmp}/xdg/huggingface/lerobot/calibration"),
    ({"HF_LEROBOT_CALIBRATION": "{tmp}/cal", "HF_HOME": "{tmp}/hf"}, "{tmp}/cal"),
    ({"HF_LEROBOT_HOME": "{tmp}/lerobot_home", "XDG_CACHE_HOME": "{tmp}/xdg"}, "{tmp}/lerobot_home/calibration"),
]

@pytest.mark.parametrize(("variables", "root"), _CALIBRATION_ROOTS)
def test_default_calibration_is_seeded_where_lerobot_looks(
    variables, root, fake_lerobot_no_file, empty_home, monkeypatch
):
    monkeypatch.setenv("HOME", str(empty_home))
    for name, value in variables.items():
        monkeypatch.setenv(name, value.format(tmp=empty_home))
    expected_dir = Path(root.format(tmp=empty_home)) / "robots/so_follower"
    from monorobot.hal.adapters.hf_so101.follower import _PACKAGED_DEFAULT_CALIBRATION

    a = SO101FollowerAdapter(port="/dev/null", calibrate_on_connect=False, use_default_calibration=True)
    assert a.connect() is True
    seeded = expected_dir / "hf_so101_follower.json"
    assert seeded.read_bytes() == _PACKAGED_DEFAULT_CALIBRATION.read_bytes()
    assert not _cache_dir(empty_home).exists()
    # lerobot is told the same directory, so it loads the file monorobot checked or seeded.
    assert _config_kwargs()["calibration_dir"] == expected_dir

@pytest.mark.parametrize(("variables", "root"), _CALIBRATION_ROOTS[:3])
def test_existing_calibration_is_found_where_lerobot_keeps_it(
    variables, root, fake_lerobot_no_file, empty_home, monkeypatch
):
    for name, value in variables.items():
        monkeypatch.setenv(name, value.format(tmp=empty_home))
    expected_dir = Path(root.format(tmp=empty_home)) / "robots/so_follower"
    expected_dir.mkdir(parents=True)
    (expected_dir / "hf_so101_follower.json").write_text('{"from": "lerobot-calibrate"}')

    # No calibration_path and no default: only the file lerobot-calibrate wrote can satisfy this.
    a = SO101FollowerAdapter(port="/dev/null", calibrate_on_connect=False)
    assert a.connect() is True
    assert (expected_dir / "hf_so101_follower.json").read_text() == '{"from": "lerobot-calibrate"}'

def test_calibration_directory_is_unchanged_without_the_variables(fake_lerobot):
    _, follower_instance = fake_lerobot
    follower_instance.get_observation.return_value = _fake_observation([0.0] * 5, gripper=100.0)

    a = SO101FollowerAdapter(port="/dev/null", calibrate_on_connect=False)
    assert a.connect() is True
    assert _config_kwargs()["calibration_dir"] == _cache_dir(Path.home())

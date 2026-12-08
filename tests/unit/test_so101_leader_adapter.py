"""SO-101 leader adapter unit tests, with lerobot's SOLeader faked (no hardware, no lerobot)."""

from __future__ import annotations

import logging
import math
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from monorobot.hal.adapters.hf_so101.follower import (
    ARM_DOFS,
    ARM_MOTOR_NAMES,
    GRIPPER_MOTOR_NAME,
    GRIPPER_OPEN_LEROBOT,
)
from monorobot.hal.adapters.hf_so101.leader import (
    SO101LeaderAdapter,
)
from monorobot.hal.base import (
    TorqueMode,
    UnsupportedTorqueModeError,
)
from monorobot.hal.registry import _ADAPTER_MAP, PORT_REGISTRY

from .test_so101_follower_adapter import fake_bus, instant_moves, no_hf_cache_variables  # noqa: F401 — fixtures


def _fake_action(arm_deg: list[float], gripper: float) -> dict[str, float]:
    a = {f"{name}.pos": arm_deg[i] for i, name in enumerate(ARM_MOTOR_NAMES)}
    a[f"{GRIPPER_MOTOR_NAME}.pos"] = gripper
    return a

def _follow_goals(instance: MagicMock, start: dict[str, float]) -> None:
    """Make the fake leader's servos go to each goal sent (``send_feedback``) at once, from ``start``.

    A fold to rest (``on_exit="rest"``) turns torque off only once the joints read at rest.
    """
    present = dict(start)
    instance.get_action.side_effect = lambda: dict(present)
    instance.send_feedback.side_effect = present.update

def _install_fake_lerobot_leader() -> tuple[MagicMock, MagicMock]:
    """Install a fake ``lerobot.teleoperators.so_leader`` whose bus answers as ``fake_bus`` does."""
    instance = MagicMock()
    instance.registers = fake_bus(instance, read="get_action")

    def _disconnect():
        instance.is_connected = False
    instance.disconnect.side_effect = _disconnect

    cls = MagicMock(return_value=instance)
    config_cls = MagicMock()

    mod_lerobot = types.ModuleType("lerobot")
    mod_teleops = types.ModuleType("lerobot.teleoperators")
    mod_so_leader = types.ModuleType("lerobot.teleoperators.so_leader")
    mod_so_leader.SOLeader = cls  # type: ignore[attr-defined]
    mod_so_leader.SOLeaderTeleopConfig = config_cls  # type: ignore[attr-defined]

    sys.modules["lerobot"] = mod_lerobot
    sys.modules["lerobot.teleoperators"] = mod_teleops
    sys.modules["lerobot.teleoperators.so_leader"] = mod_so_leader

    return cls, instance

@pytest.fixture
def fake_leader(tmp_path, monkeypatch):
    """Fresh fake leader + a home dir that already has a leader calibration file."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    calib_dir = tmp_path / ".cache/huggingface/lerobot/calibration/teleoperators/so_leader"
    calib_dir.mkdir(parents=True)
    (calib_dir / "hf_so101_leader.json").write_text("{}")

    cls, instance = _install_fake_lerobot_leader()
    instance.get_action.return_value = _fake_action([0.0] * 5, gripper=100.0)

    yield cls, instance

    for name in (
        "lerobot.teleoperators.so_leader",
        "lerobot.teleoperators",
        "lerobot",
    ):
        sys.modules.pop(name, None)


def test_registered_in_adapter_map():
    assert "hf_so101_leader" in _ADAPTER_MAP
    module_path, class_name = _ADAPTER_MAP["hf_so101_leader"]
    assert module_path == "monorobot.hal.adapters.hf_so101"
    assert class_name == "SO101LeaderAdapter"

def test_registered_in_port_registry():
    assert PORT_REGISTRY["hf_so101_leader"] == (5573, 5574)


def test_construction_does_not_import_lerobot():
    a = SO101LeaderAdapter(port="/dev/null")
    assert a.is_connected() is False
    a.disconnect()
    a.emergency_stop()

def test_supported_torque_modes_are_off_hold_track():
    assert SO101LeaderAdapter.SUPPORTED_TORQUE_MODES == {
        TorqueMode.OFF,
        TorqueMode.HOLD,
        TorqueMode.TRACK,
    }

def test_gravity_comp_not_supported_by_so101_leader():
    assert TorqueMode.GRAVITY_COMP not in SO101LeaderAdapter.SUPPORTED_TORQUE_MODES
    assert TorqueMode.FORCE_FEEDBACK not in SO101LeaderAdapter.SUPPORTED_TORQUE_MODES

def test_init_with_unsupported_initial_torque_mode_raises():
    with pytest.raises(UnsupportedTorqueModeError, match="GRAVITY_COMP|gravity_comp"):
        SO101LeaderAdapter(port="/dev/null", initial_torque_mode=TorqueMode.GRAVITY_COMP)


def test_connect_disconnect_roundtrip(fake_leader):
    cls, instance = fake_leader

    a = SO101LeaderAdapter(port="/dev/tty.X", calibrate_on_connect=False)
    assert a.connect() is True
    assert a.is_connected() is True
    cls.assert_called_once()

    a.disconnect()
    assert a.is_connected() is False

def test_initial_torque_mode_off_calls_disable_torque(fake_leader):
    _, instance = fake_leader
    a = SO101LeaderAdapter(port="/dev/null", calibrate_on_connect=False)
    a.connect()
    # OFF is the default; connect() applies it through set_torque_mode(OFF).
    assert a.torque_mode == TorqueMode.OFF
    instance.disable_torque.assert_called()

def test_initial_torque_mode_hold_calls_enable_torque(fake_leader):
    _, instance = fake_leader
    a = SO101LeaderAdapter(
        port="/dev/null",
        calibrate_on_connect=False,
        initial_torque_mode=TorqueMode.HOLD,
    )
    a.connect()
    assert a.torque_mode == TorqueMode.HOLD
    # Through the bus, each limp motor's goal set where it is first (test_so101_leader_cap).
    instance.bus.enable_torque.assert_called()

@pytest.mark.usefixtures("instant_moves")
def test_disconnect_leaves_leader_in_off_mode(fake_leader):
    _, instance = fake_leader
    _follow_goals(instance, _fake_action([0.0] * 5, gripper=100.0))
    a = SO101LeaderAdapter(
        port="/dev/null",
        calibrate_on_connect=False,
        initial_torque_mode=TorqueMode.HOLD,
    )
    a.connect()
    instance.disable_torque.reset_mock()

    a.disconnect()
    instance.disable_torque.assert_called()


def test_set_torque_mode_off_to_hold(fake_leader):
    _, instance = fake_leader
    a = SO101LeaderAdapter(port="/dev/null", calibrate_on_connect=False)
    a.connect()

    assert a.torque_mode == TorqueMode.OFF
    assert a.set_torque_mode(TorqueMode.HOLD) is True
    assert a.torque_mode == TorqueMode.HOLD
    instance.bus.enable_torque.assert_called()

def test_set_torque_mode_hold_to_off(fake_leader):
    _, instance = fake_leader
    a = SO101LeaderAdapter(
        port="/dev/null",
        calibrate_on_connect=False,
        initial_torque_mode=TorqueMode.HOLD,
    )
    a.connect()

    instance.disable_torque.reset_mock()
    assert a.set_torque_mode(TorqueMode.OFF) is True
    assert a.torque_mode == TorqueMode.OFF
    instance.disable_torque.assert_called()

def test_set_torque_mode_unsupported_raises(fake_leader):
    a = SO101LeaderAdapter(port="/dev/null", calibrate_on_connect=False)
    a.connect()

    with pytest.raises(UnsupportedTorqueModeError, match="gravity_comp"):
        a.set_torque_mode(TorqueMode.GRAVITY_COMP)

def test_set_torque_mode_when_not_connected_raises():
    a = SO101LeaderAdapter(port="/dev/null")
    with pytest.raises(RuntimeError, match="not connected"):
        a.set_torque_mode(TorqueMode.HOLD)


def test_get_joint_positions_converts_degrees_to_radians(fake_leader):
    _, instance = fake_leader
    instance.get_action.return_value = _fake_action(
        [0.0, 90.0, -45.0, 30.0, 180.0], gripper=50.0
    )

    a = SO101LeaderAdapter(port="/dev/null", calibrate_on_connect=False)
    a.connect()

    joints = a.get_joint_positions()
    assert len(joints) == ARM_DOFS
    assert joints[0] == pytest.approx(0.0)
    assert joints[1] == pytest.approx(math.pi / 2)
    assert joints[4] == pytest.approx(math.pi)

@pytest.mark.usefixtures("instant_moves")
def test_reads_work_in_all_torque_modes(fake_leader):
    _, instance = fake_leader
    instance.get_action.return_value = _fake_action([10.0] * 5, gripper=42.0)

    for mode in (TorqueMode.OFF, TorqueMode.HOLD, TorqueMode.TRACK):
        a = SO101LeaderAdapter(port="/dev/null", calibrate_on_connect=False)
        a.connect()
        a.set_torque_mode(mode)
        _ = a.get_joint_positions()
        _ = a.gripper_get_width()
        _ = a.get_telemetry()
        a.disconnect()

def test_get_telemetry_reports_leader_robot_name(fake_leader):
    _, instance = fake_leader
    instance.get_action.return_value = _fake_action([0.0] * 5, gripper=100.0)

    a = SO101LeaderAdapter(port="/dev/null", calibrate_on_connect=False)
    a.connect()
    frame = a.get_telemetry()
    assert frame.robot == "hf_so101_leader"
    assert len(frame.joints) == ARM_DOFS
    assert frame.gripper == pytest.approx(0.0)  # lerobot's 100 is open: 0.0 in the frame

def test_telemetry_extra_comes_about_once_a_second(fake_leader, instant_moves):  # noqa: F811
    _, instance = fake_leader
    instance.registers["Present_Voltage"] = 50          # a leader's 5 V supply
    instance.registers["Present_Temperature"] = {name: 25 + i for i, name in enumerate(
        (*ARM_MOTOR_NAMES, GRIPPER_MOTOR_NAME))}

    a = SO101LeaderAdapter(port="/dev/null", calibrate_on_connect=False)
    a.connect()
    assert a.get_telemetry().extra == {"supply_v": 5.0, "max_temp_c": 30.0}
    assert a.get_telemetry().extra is None
    instant_moves.sleep(1.0)
    assert a.get_telemetry().extra == {"supply_v": 5.0, "max_temp_c": 30.0}


def test_move_joints_in_off_mode_raises(fake_leader):
    a = SO101LeaderAdapter(port="/dev/null", calibrate_on_connect=False)
    a.connect()
    assert a.torque_mode == TorqueMode.OFF
    with pytest.raises(UnsupportedTorqueModeError, match="off"):
        a.move_joints([0.0] * 5)

@pytest.mark.usefixtures("instant_moves")
def test_move_joints_in_hold_mode_sends_feedback(fake_leader):
    """A 90 degree move is paced (test_so101_leader_cap); its last goal is the target, in degrees."""
    _, instance = fake_leader
    _follow_goals(instance, _fake_action([0.0] * 5, gripper=75.0))

    a = SO101LeaderAdapter(
        port="/dev/null",
        calibrate_on_connect=False,
        initial_torque_mode=TorqueMode.HOLD,
    )
    a.connect()

    assert a.move_joints([0.0, math.pi / 2, 0.0, 0.0, 0.0]) is True
    sent = instance.send_feedback.call_args.args[0]
    assert sent["shoulder_pan.pos"] == pytest.approx(0.0)
    assert sent["shoulder_lift.pos"] == pytest.approx(90.0)
    assert sent["gripper.pos"] == pytest.approx(75.0)

@pytest.mark.usefixtures("instant_moves")
def test_move_joints_in_track_mode_sends_feedback(fake_leader):
    _, instance = fake_leader
    instance.get_action.return_value = _fake_action([0.0] * 5, gripper=25.0)

    a = SO101LeaderAdapter(port="/dev/null", calibrate_on_connect=False)
    a.connect()
    a.set_torque_mode(TorqueMode.TRACK)

    a.move_joints([math.radians(10)] * 5)
    sent = instance.send_feedback.call_args.args[0]
    for name in ARM_MOTOR_NAMES:
        assert sent[f"{name}.pos"] == pytest.approx(10.0)

def test_gripper_open_in_off_mode_raises(fake_leader):
    a = SO101LeaderAdapter(port="/dev/null", calibrate_on_connect=False)
    a.connect()
    with pytest.raises(UnsupportedTorqueModeError):
        a.gripper_open()

def test_gripper_open_in_hold_mode_sends_feedback(fake_leader):
    _, instance = fake_leader
    instance.get_action.return_value = _fake_action([10.0] * 5, gripper=0.0)

    a = SO101LeaderAdapter(
        port="/dev/null",
        calibrate_on_connect=False,
        initial_torque_mode=TorqueMode.HOLD,
    )
    a.connect()
    a.gripper_open()

    sent = instance.send_feedback.call_args.args[0]
    assert sent["gripper.pos"] == pytest.approx(GRIPPER_OPEN_LEROBOT)


def test_emergency_stop_disables_torque_and_sets_off(fake_leader):
    _, instance = fake_leader
    a = SO101LeaderAdapter(
        port="/dev/null",
        calibrate_on_connect=False,
        initial_torque_mode=TorqueMode.HOLD,
    )
    a.connect()

    instance.disable_torque.reset_mock()
    a.emergency_stop()

    instance.disable_torque.assert_called()
    assert a.torque_mode == TorqueMode.OFF

def test_emergency_stop_when_not_connected_is_noop():
    a = SO101LeaderAdapter(port="/dev/null")
    a.emergency_stop()


def test_leader_calibration_path_is_teleoperators_so_leader(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    a = SO101LeaderAdapter(port="/dev/null")
    expected = (
        tmp_path
        / ".cache/huggingface/lerobot/calibration/teleoperators/so_leader"
        / "hf_so101_leader.json"
    )
    assert a._cache_calibration_path() == expected

def test_use_default_calibration_seeds_from_leader_default(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    from monorobot.hal.adapters.hf_so101.leader import _PACKAGED_DEFAULT_CALIBRATION

    assert _PACKAGED_DEFAULT_CALIBRATION.exists()

    _install_fake_lerobot_leader()
    try:
        a = SO101LeaderAdapter(
            port="/dev/null",
            calibrate_on_connect=False,
            use_default_calibration=True,
        )
        assert a.connect() is True

        target = (
            tmp_path
            / ".cache/huggingface/lerobot/calibration/teleoperators/so_leader"
            / "hf_so101_leader.json"
        )
        assert target.exists()
        assert target.read_bytes() == _PACKAGED_DEFAULT_CALIBRATION.read_bytes()
    finally:
        for name in (
            "lerobot.teleoperators.so_leader",
            "lerobot.teleoperators",
            "lerobot",
        ):
            sys.modules.pop(name, None)


def test_set_torque_mode_accepts_the_plain_string_an_isolated_driver_receives(fake_leader):
    _, instance = fake_leader
    a = SO101LeaderAdapter(port="/dev/null", calibrate_on_connect=False)
    a.connect()

    assert a.set_torque_mode("hold") is True
    assert a.torque_mode is TorqueMode.HOLD
    instance.bus.enable_torque.assert_called()
    with pytest.raises(UnsupportedTorqueModeError, match="Unknown torque mode"):
        a.set_torque_mode("wobble")


_SUPPORTED = r"Supported: \['hold', 'off', 'track'\]"

@pytest.mark.parametrize("mode", ["gravity_comp", "force_feedback"])
def test_init_with_unsupported_torque_mode_string_raises(mode):
    with pytest.raises(UnsupportedTorqueModeError, match=rf"does not support {mode}\. {_SUPPORTED}"):
        SO101LeaderAdapter(port="/dev/null", initial_torque_mode=mode)

def test_init_with_unknown_torque_mode_string_raises():
    with pytest.raises(UnsupportedTorqueModeError, match=rf"Unknown torque mode 'wobble'\. {_SUPPORTED}"):
        SO101LeaderAdapter(port="/dev/null", initial_torque_mode="wobble")

def test_init_accepts_a_supported_torque_mode_string(fake_leader):
    _, instance = fake_leader
    a = SO101LeaderAdapter(port="/dev/null", calibrate_on_connect=False, initial_torque_mode="hold")
    assert a.connect() is True
    assert a.torque_mode is TorqueMode.HOLD
    instance.bus.enable_torque.assert_called()


# lerobot 0.6.1 registers the arm as so101_leader; hf_so101_leader is only monorobot's slug.
_CALIBRATE_COMMAND = (
    "lerobot-calibrate --teleop.type=so101_leader --teleop.port=/dev/null --teleop.id=hf_so101_leader"
)

@pytest.fixture
def fake_leader_no_file(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    cls, instance = _install_fake_lerobot_leader()
    instance.get_action.return_value = _fake_action([0.0] * 5, gripper=100.0)
    yield cls, instance
    for name in ("lerobot.teleoperators.so_leader", "lerobot.teleoperators", "lerobot"):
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
    """Make the fake behave like lerobot 0.6.1's SOLeader around calibration (see the follower's)."""
    instance.calibration = file_calibration
    instance.calibration_fpath = Path("/cache/teleoperators/so_leader/hf_so101_leader.json")
    instance.is_calibrated = motors_match
    instance.calibrate.side_effect = lambda: input("Press ENTER to use provided calibration file")

def test_missing_calibration_error_prints_a_command_lerobot_accepts(fake_leader_no_file, caplog):
    with caplog.at_level(logging.ERROR):
        assert SO101LeaderAdapter(port="/dev/null").connect() is False
    assert _CALIBRATE_COMMAND in caplog.text

def test_packaged_default_warning_prints_a_command_lerobot_accepts(fake_leader_no_file, caplog):
    a = SO101LeaderAdapter(port="/dev/null", calibrate_on_connect=False, use_default_calibration=True)
    with caplog.at_level(logging.WARNING):
        assert a.connect() is True
    assert _CALIBRATE_COMMAND in caplog.text

def test_connect_writes_the_file_calibration_to_disagreeing_motors_without_prompting(
    fake_leader, no_terminal
):
    _, instance = fake_leader
    file_calibration = {"shoulder_pan": object()}
    _lerobot_calibration_flow(instance, file_calibration=file_calibration, motors_match=False)

    a = SO101LeaderAdapter(port="/dev/null")  # calibrate_on_connect defaults to True
    assert a.connect() is True
    assert no_terminal == []
    instance.bus.write_calibration.assert_called_once_with(file_calibration)

def test_connect_without_any_calibration_fails_with_instructions_instead_of_prompting(
    fake_leader_no_file, no_terminal, caplog
):
    _, instance = fake_leader_no_file
    _lerobot_calibration_flow(instance, file_calibration={}, motors_match=False)

    a = SO101LeaderAdapter(port="/dev/null", require_calibration=False)
    with caplog.at_level(logging.ERROR):
        assert a.connect() is False
    assert no_terminal == []
    assert _CALIBRATE_COMMAND in caplog.text
    assert a.is_connected() is False
    instance.bus.disconnect.assert_called_once()  # the serial port is closed again


def _config_kwargs() -> dict:
    """The keyword arguments the adapter gave the fake SOLeaderTeleopConfig."""
    return sys.modules["lerobot.teleoperators.so_leader"].SOLeaderTeleopConfig.call_args.kwargs

@pytest.mark.parametrize(
    ("variables", "root"),
    [
        ({"HF_LEROBOT_CALIBRATION": "{tmp}/cal"}, "{tmp}/cal"),
        ({"HF_LEROBOT_HOME": "{tmp}/lerobot_home"}, "{tmp}/lerobot_home/calibration"),
        ({"HF_HOME": "{tmp}/hf"}, "{tmp}/hf/lerobot/calibration"),
        ({"XDG_CACHE_HOME": "{tmp}/xdg"}, "{tmp}/xdg/huggingface/lerobot/calibration"),
    ],
)
def test_default_calibration_is_seeded_where_lerobot_looks(
    variables, root, fake_leader_no_file, tmp_path, monkeypatch
):
    for name, value in variables.items():
        monkeypatch.setenv(name, value.format(tmp=tmp_path))
    expected_dir = Path(root.format(tmp=tmp_path)) / "teleoperators/so_leader"
    from monorobot.hal.adapters.hf_so101.leader import _PACKAGED_DEFAULT_CALIBRATION

    a = SO101LeaderAdapter(port="/dev/null", calibrate_on_connect=False, use_default_calibration=True)
    assert a.connect() is True
    seeded = expected_dir / "hf_so101_leader.json"
    assert seeded.read_bytes() == _PACKAGED_DEFAULT_CALIBRATION.read_bytes()
    assert not (tmp_path / ".cache").exists()
    assert _config_kwargs()["calibration_dir"] == expected_dir

def test_calibration_directory_is_unchanged_without_the_variables(fake_leader, tmp_path):
    a = SO101LeaderAdapter(port="/dev/null", calibrate_on_connect=False)
    assert a.connect() is True
    assert _config_kwargs()["calibration_dir"] == (
        tmp_path / ".cache/huggingface/lerobot/calibration/teleoperators/so_leader"
    )

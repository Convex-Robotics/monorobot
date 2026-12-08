"""SO-101 adapters taking over a holding arm (``connect_mode``).

lerobot's ``SOFollower.connect()`` runs ``configure()``, which turns torque off on every motor while it writes, so a
holding arm sags or drops. lerobot is faked here (``fake_lerobot``).
"""

from __future__ import annotations

import logging
from unittest.mock import MagicMock, call

import pytest

from monorobot.hal.adapters.hf_so101.follower import (
    ARM_MOTOR_NAMES,
    GRIPPER_MOTOR_NAME,
    SO101FollowerAdapter,
)
from monorobot.hal.adapters.hf_so101.leader import SO101LeaderAdapter
from monorobot.hal.adapters.sim_so101 import SimSO101FollowerAdapter, SimSO101LeaderAdapter

from .test_so101_follower_adapter import (  # noqa: F401 — fixtures
    _fake_observation,
    fake_lerobot,
    no_hf_cache_variables,
)
from .test_so101_leader_adapter import fake_leader  # noqa: F401 — fixture

MOTORS = (*ARM_MOTOR_NAMES, GRIPPER_MOTOR_NAME)
HOLDING_LINE = "SO-101: found the arm holding; taking over without letting go"


def _follower(fake, **kwargs) -> tuple[SO101FollowerAdapter, MagicMock]:
    _, device = fake
    device.get_observation.return_value = _fake_observation([0.0, -40.0, 20.0, 20.0, 0.0], gripper=30.0)
    return SO101FollowerAdapter(port="/dev/null", **kwargs), device


def _torque_writes(device: MagicMock) -> list:
    """Every write that turns a motor's torque off: lerobot's ``disable_torque()`` or ``Torque_Enable`` 0."""
    zeros = [c for c in device.bus.write.call_args_list if c.args[:1] == ("Torque_Enable",) and c.args[2] == 0]
    return zeros + device.bus.disable_torque.call_args_list + device.disable_torque.call_args_list


def test_attach_opens_the_bus_only_and_never_turns_torque_off(fake_lerobot) -> None:  # noqa: F811
    arm, device = _follower(fake_lerobot, connect_mode="attach")
    device.registers["Torque_Enable"] = 1
    device.is_calibrated = False          # even a calibration mismatch writes nothing
    device.calibration = {"shoulder_pan": object()}

    assert arm.connect() is True
    device.bus.connect.assert_called_once()
    device.connect.assert_not_called()
    device.configure.assert_not_called()
    device.bus.write_calibration.assert_not_called()
    assert _torque_writes(device) == []
    device.bus.enable_torque.assert_not_called()          # every motor held already
    device.bus.write.assert_not_called()
    assert arm.is_connected()


def test_attach_gives_a_limp_motor_its_goal_where_it_is_before_its_torque_goes_on(fake_lerobot) -> None:  # noqa: F811
    arm, device = _follower(fake_lerobot, connect_mode="attach")
    device.registers["Torque_Enable"] = {name: 1 for name in ARM_MOTOR_NAMES} | {GRIPPER_MOTOR_NAME: 0}
    device.registers["Present_Position"] = {name: 2000 + i for i, name in enumerate(MOTORS)}

    assert arm.connect() is True
    bus_calls = [c for c in device.bus.mock_calls if c[0] in ("write", "enable_torque")]
    assert bus_calls == [
        call.write("Goal_Position", GRIPPER_MOTOR_NAME, 2005, normalize=False, num_retry=2),
        call.enable_torque([GRIPPER_MOTOR_NAME]),
    ]
    device.configure.assert_not_called()
    assert _torque_writes(device) == []


def test_attach_on_a_limp_arm_holds_it_where_it_is(fake_lerobot) -> None:  # noqa: F811
    arm, device = _follower(fake_lerobot, connect_mode="attach")     # registers: torque off everywhere
    assert arm.connect() is True
    goals = [c for c in device.bus.mock_calls if c[0] == "write"]
    assert [c.args[:2] for c in goals] == [("Goal_Position", name) for name in MOTORS]
    assert device.bus.mock_calls.index(goals[-1]) < device.bus.mock_calls.index(call.enable_torque(list(MOTORS)))
    device.configure.assert_not_called()


def test_attach_connects_the_cameras(fake_lerobot) -> None:  # noqa: F811
    arm, device = _follower(fake_lerobot, connect_mode="attach")
    camera = MagicMock(is_connected=False)
    device.cameras = {"wrist": camera}
    assert arm.connect() is True
    camera.connect.assert_called_once()


def test_configure_on_a_holding_arm_takes_it_over_without_letting_go(fake_lerobot, caplog) -> None:  # noqa: F811
    arm, device = _follower(fake_lerobot)            # connect_mode defaults to "configure"
    device.registers["Torque_Enable"] = {name: 0 for name in MOTORS} | {"elbow_flex": 1}

    with caplog.at_level(logging.INFO):
        assert arm.connect() is True
    device.configure.assert_not_called()
    device.connect.assert_not_called()
    assert _torque_writes(device) == []
    assert HOLDING_LINE in caplog.text
    limp = [name for name in MOTORS if name != "elbow_flex"]
    device.bus.enable_torque.assert_called_once_with(limp)


def test_configure_on_an_arm_with_torque_off_sets_it_up_as_lerobot_does(fake_lerobot, caplog) -> None:  # noqa: F811
    arm, device = _follower(fake_lerobot)
    with caplog.at_level(logging.INFO):
        assert arm.connect() is True
    device.configure.assert_called_once()
    device.bus.enable_torque.assert_not_called()
    device.bus.write.assert_not_called()
    assert "found the arm holding" not in caplog.text
    # The torque was read right after the bus opened, before configure().
    names = [c[0] for c in device.mock_calls]
    assert names.index("bus.connect") < names.index("bus.sync_read") < names.index("configure")


def test_a_gripper_alone_with_torque_on_is_not_a_holding_arm(fake_lerobot) -> None:  # noqa: F811
    arm, device = _follower(fake_lerobot)
    device.registers["Torque_Enable"] = {name: 0 for name in ARM_MOTOR_NAMES} | {GRIPPER_MOTOR_NAME: 1}
    assert arm.connect() is True
    device.configure.assert_called_once()


def test_configure_writes_the_file_calibration_only_when_the_motors_disagree(fake_lerobot) -> None:  # noqa: F811
    arm, device = _follower(fake_lerobot, calibrate_on_connect=True)
    device.is_calibrated = False
    device.calibration = {"shoulder_pan": object()}
    assert arm.connect() is True
    device.bus.write_calibration.assert_called_once_with(device.calibration)
    names = [c[0] for c in device.mock_calls]
    assert names.index("bus.write_calibration") < names.index("configure")


def test_a_busy_port_fails_before_the_torque_is_even_read(fake_lerobot, monkeypatch, caplog) -> None:  # noqa: F811
    from monorobot.hal.adapters.hf_so101 import follower as follower_module

    def busy(bus, port, label, warn):
        raise follower_module.SO101PortBusy(follower_module._port_busy_message(port))

    monkeypatch.setattr(follower_module, "_lock_port", busy)
    arm, device = _follower(fake_lerobot, connect_mode="attach")
    with caplog.at_level(logging.ERROR):
        assert arm.connect() is False
    assert "Another program is using /dev/null" in caplog.text
    device.bus.sync_read.assert_not_called()
    device.bus.enable_torque.assert_not_called()
    device.bus.disconnect.assert_called_once_with(disable_torque=False)


def test_the_drivers_log_names_the_program_that_holds_the_port(
    fake_lerobot, fake_leader, monkeypatch, caplog,  # noqa: F811
) -> None:
    from monorobot.detect.holders import Holder
    from monorobot.hal.adapters.hf_so101 import follower as follower_module
    from monorobot.hal.adapters.hf_so101 import leader as leader_module

    def held(bus, port, label, warn):
        raise follower_module.SO101PortBusy(follower_module._port_busy_message(port, [Holder(4242, "screen")]))

    monkeypatch.setattr(follower_module, "_lock_port", held)
    monkeypatch.setattr(leader_module, "_lock_port", held)
    arm, _ = _follower(fake_lerobot, connect_mode="attach")
    with caplog.at_level(logging.ERROR):
        assert arm.connect() is False
        assert SO101LeaderAdapter(port="/dev/null", connect_mode="attach").connect() is False
    named = "Another program is using /dev/null: screen (pid 4242). Quit it, then try again."
    assert [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR] == [named, named]


@pytest.mark.parametrize("cls", [SO101FollowerAdapter, SO101LeaderAdapter])
def test_connect_mode_is_checked(cls) -> None:
    assert cls(port="/dev/null")._connect_mode == "configure"
    assert cls(port="/dev/null", connect_mode="attach")._connect_mode == "attach"
    with pytest.raises(ValueError, match="connect_mode must be 'configure' or 'attach'"):
        cls(port="/dev/null", connect_mode="takeover")


@pytest.mark.parametrize("cls", [SO101FollowerAdapter, SO101LeaderAdapter])
def test_a_first_run_gets_30_seconds_to_start(cls) -> None:
    assert cls.READY_TIMEOUT_S == 30.0


@pytest.mark.parametrize(("sim", "real"), [
    (SimSO101FollowerAdapter, SO101FollowerAdapter), (SimSO101LeaderAdapter, SO101LeaderAdapter),
])
def test_the_simulated_pair_takes_the_same_connect_settings(sim, real) -> None:
    import inspect

    for name in ("connect_mode", "rest_pose_deg", "on_exit"):
        assert inspect.signature(sim).parameters[name].default == inspect.signature(real).parameters[name].default


def test_leader_attach_opens_the_bus_only(fake_leader) -> None:  # noqa: F811
    _, device = fake_leader
    device.is_calibrated = False
    device.calibration = {"shoulder_pan": object()}
    arm = SO101LeaderAdapter(port="/dev/null", connect_mode="attach")
    assert arm.connect() is True
    device.bus.connect.assert_called_once()
    device.connect.assert_not_called()
    device.configure.assert_not_called()
    device.bus.write_calibration.assert_not_called()


def test_leader_configure_sets_it_up_as_lerobot_does(fake_leader) -> None:  # noqa: F811
    _, device = fake_leader
    arm = SO101LeaderAdapter(port="/dev/null", calibrate_on_connect=False)
    assert arm.connect() is True
    device.configure.assert_called_once()
    device.connect.assert_not_called()

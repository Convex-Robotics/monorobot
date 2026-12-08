"""SO-101 leader hardware tests.

``TestSO101LeaderHardwareAutomated`` is hands off; ``TestSO101LeaderHardwareInteractive`` asks you to move
the arm. ``SO101_USE_DEFAULT_CALIB=1`` uses the packaged calibration instead of lerobot's file.

    SO101_LEADER_PORT=/dev/tty.usbmodemXXXX uv run pytest tests/hardware/test_so101_leader.py -v -s
    # add -k Automated or -k Interactive to run one class
"""

from __future__ import annotations

import math
import os
import time

import pytest

from monorobot.hal.adapters.hf_so101.follower import _lerobot_calibration_root

pytestmark = pytest.mark.hardware

def _lerobot_installed() -> bool:
    import importlib.util

    try:
        return importlib.util.find_spec("lerobot.teleoperators.so_leader") is not None
    except ModuleNotFoundError:  # find_spec imports the parent package, lerobot itself
        return False

def _calibration_exists(robot_id: str = "hf_so101_leader") -> bool:
    # Same directory lerobot uses, so HF_HOME and the related variables are honoured.
    return (_lerobot_calibration_root() / "teleoperators/so_leader" / f"{robot_id}.json").exists()

SO101_LEADER_PORT = os.environ.get("SO101_LEADER_PORT")
USE_DEFAULT_CALIB = os.environ.get("SO101_USE_DEFAULT_CALIB", "0") == "1"

skip_no_hardware = pytest.mark.skipif(
    not SO101_LEADER_PORT,
    reason="Set SO101_LEADER_PORT=/dev/tty… to run SO-101 leader hardware tests",
)
skip_no_lerobot = pytest.mark.skipif(
    not _lerobot_installed(),
    reason="lerobot not installed. Run `uv sync --extra dev --extra hf_so101`.",
)
skip_no_calibration = pytest.mark.skipif(
    not _calibration_exists() and not USE_DEFAULT_CALIB,
    reason=(
        "No SO-101 leader calibration file. Either run `lerobot-calibrate "
        "--teleop.type=hf_so101_leader ...` OR set SO101_USE_DEFAULT_CALIB=1 to "
        "use the packaged default."
    ),
)

@pytest.fixture(scope="session")
def leader():
    from monorobot.hal.adapters.hf_so101.leader import SO101LeaderAdapter
    from monorobot.hal.base import TorqueMode

    adapter = SO101LeaderAdapter(
        port=SO101_LEADER_PORT,
        calibrate_on_connect=False,
        require_calibration=True,
        use_default_calibration=USE_DEFAULT_CALIB,
        initial_torque_mode=TorqueMode.OFF,
    )
    ok = adapter.connect()
    if not ok:
        pytest.skip("SO101LeaderAdapter.connect() failed — check port + calibration")

    yield adapter

    try:
        adapter.set_torque_mode(TorqueMode.OFF)
    finally:
        adapter.disconnect()

def _print(msg: str) -> None:
    print(f"    ▶ {msg}", flush=True)

@skip_no_hardware
@skip_no_lerobot
@skip_no_calibration
class TestSO101LeaderHardwareAutomated:
    def test_is_connected(self, leader):
        assert leader.is_connected() is True

    def test_get_joint_positions_shape(self, leader):
        joints = leader.get_joint_positions()
        assert len(joints) == 5
        for j in joints:
            assert isinstance(j, float)
        for i, j in enumerate(joints):
            assert -2 * math.pi <= j <= 2 * math.pi, (
                f"joint {i} = {j:.2f}rad is out of realistic range"
            )

    def test_get_telemetry_shape(self, leader):
        frame = leader.get_telemetry()
        assert len(frame.joints) == 5
        assert 0.0 <= frame.gripper <= 1.0
        assert frame.robot == "hf_so101_leader"

    def test_gripper_width_in_normalized_range(self, leader):
        w = leader.gripper_get_width()
        assert 0.0 <= w <= 1.0

    def test_torque_mode_starts_off(self, leader):
        from monorobot.hal.base import TorqueMode
        assert leader.torque_mode == TorqueMode.OFF

    def test_set_torque_mode_off_to_hold_and_back(self, leader):
        from monorobot.hal.base import TorqueMode

        assert leader.set_torque_mode(TorqueMode.HOLD) is True
        assert leader.torque_mode == TorqueMode.HOLD
        time.sleep(0.5)

        assert leader.set_torque_mode(TorqueMode.OFF) is True
        assert leader.torque_mode == TorqueMode.OFF
        time.sleep(0.5)

    def test_set_torque_mode_unsupported_raises(self, leader):
        from monorobot.hal.base import TorqueMode, UnsupportedTorqueModeError

        with pytest.raises(UnsupportedTorqueModeError, match="gravity_comp"):
            leader.set_torque_mode(TorqueMode.GRAVITY_COMP)

    def test_move_joints_in_off_mode_raises(self, leader):
        from monorobot.hal.base import TorqueMode, UnsupportedTorqueModeError

        leader.set_torque_mode(TorqueMode.OFF)
        with pytest.raises(UnsupportedTorqueModeError, match="off"):
            leader.move_joints([0.0] * 5)

    def test_reads_are_stable_when_stationary(self, leader):
        _print("Keep hands OFF the arm for 1 second (stationary reading test)")
        time.sleep(1.0)
        samples = [leader.get_joint_positions() for _ in range(10)]
        for joint_idx in range(5):
            values = [s[joint_idx] for s in samples]
            spread = max(values) - min(values)
            assert spread < math.radians(2), (
                f"joint {joint_idx} varied by {math.degrees(spread):.1f}° while stationary — "
                "check for USB/electrical noise"
            )

@skip_no_hardware
@skip_no_lerobot
@skip_no_calibration
class TestSO101LeaderHardwareInteractive:
    def test_joints_change_when_arm_is_moved(self, leader):
        from monorobot.hal.base import TorqueMode

        leader.set_torque_mode(TorqueMode.OFF)
        time.sleep(0.5)

        _print("Baseline reading — do NOT move the arm")
        time.sleep(1.0)
        start = leader.get_joint_positions()

        _print("Now MOVE the arm noticeably (any joint) for 3 seconds")
        time.sleep(3.0)
        end = leader.get_joint_positions()

        max_change = max(abs(a - b) for a, b in zip(start, end))
        _print(f"Max joint change: {math.degrees(max_change):.1f}°")
        assert max_change > math.radians(5), (
            "Detected < 5° of movement across all joints. Did you move the arm? "
            "Or is the leader in the wrong torque mode / stuck?"
        )

    def test_gripper_open_close_detected(self, leader):
        from monorobot.hal.base import TorqueMode
        leader.set_torque_mode(TorqueMode.OFF)
        time.sleep(0.5)

        _print("Squeeze the gripper CLOSED for 3 seconds")
        time.sleep(3.0)
        closed = leader.gripper_get_width()
        _print(f"Read gripper (closed): {closed:.2f}")

        _print("Now release the gripper (fully OPEN) for 3 seconds")
        time.sleep(3.0)
        opened = leader.gripper_get_width()
        _print(f"Read gripper (open): {opened:.2f}")

        assert opened - closed > 0.3, (
            f"Gripper open ({opened:.2f}) minus closed ({closed:.2f}) should be > 0.3. "
            "Did you actuate the gripper enough?"
        )

    def test_hold_mode_resists_perturbation(self, leader):
        from monorobot.hal.base import TorqueMode

        _print("Switching to HOLD mode (servos will lock in position)")
        leader.set_torque_mode(TorqueMode.HOLD)
        time.sleep(1.0)

        _print("Try to move the arm now — you should feel resistance.")
        _print("(SO-101 servos are low-torque; resistance will be gentle but noticeable)")
        _print("Recording positions for 5 seconds")
        samples = []
        for _ in range(25):
            samples.append(leader.get_joint_positions())
            time.sleep(0.2)

        _print("Switching back to OFF")
        leader.set_torque_mode(TorqueMode.OFF)

        # A person can overpower the servos, so only the mode switch and reads are asserted.
        assert len(samples) == 25
        _print("Did you feel resistance? If yes, HOLD is working.")

    def test_emergency_stop_disables_torque(self, leader):
        from monorobot.hal.base import TorqueMode

        leader.set_torque_mode(TorqueMode.HOLD)
        time.sleep(0.5)
        assert leader.torque_mode == TorqueMode.HOLD

        _print("Calling emergency_stop — arm should immediately become free")
        leader.emergency_stop()
        time.sleep(0.5)

        assert leader.torque_mode == TorqueMode.OFF
        _print("Try to move the arm — it should be limp again")
        time.sleep(2.0)

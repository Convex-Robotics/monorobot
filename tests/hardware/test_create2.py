"""Hardware tests for Create2Adapter on a real iRobot Create 2 (its USB FTDI cable on CREATE2_PORT).

    CREATE2_PORT='/dev/serial/by-id/usb-FTDI_<cable>-if00-port0' \\
        uv run pytest tests/hardware/test_create2.py -v -m hardware --robot irobot_create2

No port is guessed: /dev/ttyUSB0 may be another device, such as a lidar. These tests drive the robot:
give it about 1 m of flat floor in every direction. Safe mode stops the wheels on a cliff or wheel drop.
"""

import os
import time

import pytest

from monorobot.hal.adapters.irobot_create2 import Create2Adapter
from monorobot.hal.adapters.irobot_create2.adapter import OI_MODE_SAFE

CREATE2_PORT = os.environ.get("CREATE2_PORT")


def _settle(create2, seconds: float = 1.5):
    create2.stop_base()
    time.sleep(seconds)

@pytest.fixture(scope="session")
def create2(robot_name):
    if robot_name != "irobot_create2":
        pytest.skip("requires --robot irobot_create2")
    if not CREATE2_PORT:
        pytest.skip("Set CREATE2_PORT to the Create 2 cable's port to run the Create 2 hardware tests")
    adapter = Create2Adapter(port=CREATE2_PORT, baud=115200)
    if not adapter.connect():
        pytest.skip("could not connect to Create 2")
    yield adapter
    adapter.disconnect()

@pytest.mark.hardware
def test_create2_connect(create2):
    assert create2.is_connected()
    sensors = create2.read_sensors()
    assert sensors.oi_mode == OI_MODE_SAFE

@pytest.mark.hardware
def test_create2_telemetry(create2):
    frame = create2.get_telemetry()
    assert frame.robot == "irobot_create2"
    assert frame.joints == []
    assert frame.base_velocity is not None

@pytest.mark.hardware
def test_create2_battery(create2):
    sensors = create2.read_sensors()
    assert sensors.battery_capacity_mah > 0, "Battery capacity should be > 0"
    assert 0 <= sensors.battery_pct <= 100, f"Battery pct out of range: {sensors.battery_pct}"
    assert sensors.voltage_mv > 10000, f"Voltage too low: {sensors.voltage_mv} mV"

    frame = create2.get_telemetry()
    assert frame.battery_pct is not None, "battery_pct should be set"
    assert 0 <= frame.battery_pct <= 100

    print(f"\n  Battery: {frame.battery_pct:.1f}%")
    print(f"  Voltage: {sensors.voltage_v:.2f} V")
    print(f"  Current: {sensors.current_ma} mA")
    print(f"  Charge:  {sensors.battery_charge_mah} / {sensors.battery_capacity_mah} mAh")

@pytest.mark.hardware
def test_create2_read_sensors(create2):
    sensors = create2.read_sensors()
    assert sensors.any_cliff is False, "Cliff detected — is the robot on a table edge?"

@pytest.mark.hardware
def test_create2_get_sensors(create2):
    readings = create2.get_sensors()
    sensors = create2.read_sensors()
    assert readings["oi_mode"] == sensors.oi_mode == OI_MODE_SAFE
    assert readings["any_cliff"] is False and readings["any_wheel_drop"] is False
    assert readings["any_bump"] is False, "A bumper reads pressed: is the robot against something?"
    assert readings["age_s"] is not None and readings["age_s"] < 1.0
    print(f"\n  Press the front bumper within 5 s to see it read (optional): {readings}")
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and not create2.get_sensors()["any_bump"]:
        time.sleep(0.05)

@pytest.mark.hardware
def test_create2_encoder_counts(create2):
    sensors = create2.read_sensors()
    assert 0 <= sensors.left_encoder <= 65535
    assert 0 <= sensors.right_encoder <= 65535

@pytest.mark.hardware
def test_create2_drive_forward(create2):
    create2.reset_odometry()
    for _ in range(20):
        create2.move_base(0.1, 0.0, 0.0)
        time.sleep(0.1)
    _settle(create2)

@pytest.mark.hardware
def test_create2_drive_backward(create2):
    for _ in range(20):
        create2.move_base(-0.1, 0.0, 0.0)
        time.sleep(0.1)
    _settle(create2)

@pytest.mark.hardware
def test_create2_spin(create2):
    for _ in range(20):
        create2.move_base(0.0, 0.0, 1.0)
        time.sleep(0.1)
    _settle(create2)

@pytest.mark.hardware
def test_create2_stop_base(create2):
    create2.move_base(0.2, 0.0, 0.0)
    time.sleep(1.0)
    create2.stop_base()
    time.sleep(1.0)
    sensors = create2.read_sensors()
    assert sensors is not None
    _settle(create2)

@pytest.mark.hardware
def test_create2_beep(create2):
    """You should hear a short tone."""
    create2.beep()
    time.sleep(1)

@pytest.mark.hardware
def test_create2_play_notes(create2):
    notes = [
        (60, 16),   # C4, 0.25s
        (64, 16),   # E4, 0.25s
        (67, 16),   # G4, 0.25s
        (72, 32),   # C5, 0.5s
    ]
    create2.play_notes(notes)
    time.sleep(2)

@pytest.mark.hardware
def test_create2_display(create2):
    """You should see the 7-segment display near the buttons show TEST, then ROBO."""
    create2.display("TEST")
    time.sleep(2)
    create2.display("ROBO")
    time.sleep(2)
    create2.display("    ")  # clear
    time.sleep(1)

# Keep this test last.
@pytest.mark.hardware
def test_create2_emergency_stop(create2):
    create2.move_base(0.2, 0.0, 0.0)
    time.sleep(1.0)
    create2.emergency_stop()
    time.sleep(1.5)

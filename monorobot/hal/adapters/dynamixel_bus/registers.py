"""The Dynamixel X-series control table on protocol 2.0: the registers the engine reads or writes, by name.

Addresses and sizes are those of the ``dynamixel_easy_sdk/control_table/*.model`` files in the dynamixel-sdk 4.1.0
wheel. The XL430-W250 names address 126 Present Load.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Register:
    name: str        # as the maker's control table names it
    address: int
    size: int
    eeprom: bool     # in the EEPROM area: the servo takes a write only while its Torque Enable reads 0
    signed: bool = False


MODEL_NUMBER = Register("Model Number", 0, 2, True)
FIRMWARE_VERSION = Register("Firmware Version", 6, 1, True)
ID = Register("ID", 7, 1, True)
BAUD_RATE = Register("Baud Rate", 8, 1, True)
RETURN_DELAY_TIME = Register("Return Delay Time", 9, 1, True)
DRIVE_MODE = Register("Drive Mode", 10, 1, True)
OPERATING_MODE = Register("Operating Mode", 11, 1, True)
SECONDARY_ID = Register("Secondary(Shadow) ID", 12, 1, True)
HOMING_OFFSET = Register("Homing Offset", 20, 4, True, signed=True)
TEMPERATURE_LIMIT = Register("Temperature Limit", 31, 1, True)
MAX_VOLTAGE_LIMIT = Register("Max Voltage Limit", 32, 2, True)
MIN_VOLTAGE_LIMIT = Register("Min Voltage Limit", 34, 2, True)
PWM_LIMIT = Register("PWM Limit", 36, 2, True)
CURRENT_LIMIT = Register("Current Limit", 38, 2, True)
VELOCITY_LIMIT = Register("Velocity Limit", 44, 4, True)
MAX_POSITION_LIMIT = Register("Max Position Limit", 48, 4, True)
MIN_POSITION_LIMIT = Register("Min Position Limit", 52, 4, True)
STARTUP_CONFIGURATION = Register("Startup Configuration", 60, 1, True)
SHUTDOWN = Register("Shutdown", 63, 1, True)
TORQUE_ENABLE = Register("Torque Enable", 64, 1, False)
HARDWARE_ERROR_STATUS = Register("Hardware Error Status", 70, 1, False)
# 0: no watchdog; positive: set, in 20 ms units; -1: tripped, and the servo answers new goals with a Data Range Error.
BUS_WATCHDOG = Register("Bus Watchdog", 98, 1, False, signed=True)
GOAL_PWM = Register("Goal PWM", 100, 2, False, signed=True)
GOAL_CURRENT = Register("Goal Current", 102, 2, False, signed=True)
PROFILE_ACCELERATION = Register("Profile Acceleration", 108, 4, False)
PROFILE_VELOCITY = Register("Profile Velocity", 112, 4, False)
GOAL_POSITION = Register("Goal Position", 116, 4, False, signed=True)
MOVING = Register("Moving", 122, 1, False)
PRESENT_CURRENT = Register("Present Current", 126, 2, False, signed=True)
PRESENT_VELOCITY = Register("Present Velocity", 128, 4, False, signed=True)
PRESENT_POSITION = Register("Present Position", 132, 4, False, signed=True)
PRESENT_INPUT_VOLTAGE = Register("Present Input Voltage", 144, 2, False)
PRESENT_TEMPERATURE = Register("Present Temperature", 146, 1, False)

ALL: tuple[Register, ...] = (
    MODEL_NUMBER, FIRMWARE_VERSION, ID, BAUD_RATE, RETURN_DELAY_TIME, DRIVE_MODE, OPERATING_MODE, SECONDARY_ID,
    HOMING_OFFSET, TEMPERATURE_LIMIT, MAX_VOLTAGE_LIMIT, MIN_VOLTAGE_LIMIT, PWM_LIMIT, CURRENT_LIMIT, VELOCITY_LIMIT,
    MAX_POSITION_LIMIT, MIN_POSITION_LIMIT, STARTUP_CONFIGURATION, SHUTDOWN, TORQUE_ENABLE, HARDWARE_ERROR_STATUS,
    BUS_WATCHDOG, GOAL_PWM, GOAL_CURRENT, PROFILE_ACCELERATION, PROFILE_VELOCITY, GOAL_POSITION, MOVING,
    PRESENT_CURRENT, PRESENT_VELOCITY, PRESENT_POSITION, PRESENT_INPUT_VOLTAGE, PRESENT_TEMPERATURE,
)
# Not in the 4.1.0 wheel's tables; the address is the ROBOTIS e-Manual's.
FROM_THE_E_MANUAL = (STARTUP_CONFIGURATION,)

# Drive Mode bits, from the e-Manual.
DRIVE_REVERSE_BIT = 0          # 1: the servo turns the other way (a shadow servo, a reversed joint)
DRIVE_TIME_PROFILE_BIT = 2     # 0: velocity-based profile, 1: time-based
DRIVE_TORQUE_ON_BY_GOAL_BIT = 3  # 1: a goal write turns torque on by itself (firmware V45 or later)
# Startup Configuration bit 0 turns torque on at power-up. It must stay 0.
STARTUP_TORQUE_ON_BIT = 0
# Startup Configuration and Drive Mode bit 3 exist from this firmware on.
FIRMWARE_WITH_STARTUP = 45

# The only operating modes the engine writes. The others leave the arm held by a host loop or no longer fenced by
# the servo's own position limits.
POSITION_MODE = 3
CURRENT_BASED_POSITION_MODE = 5
WRITABLE_MODES = (POSITION_MODE, CURRENT_BASED_POSITION_MODE)

# Baud Rate 3 is 1 Mbit/s, as both makers set it.
BAUD_1M = 3

# Model Numbers, from the wheel's dynamixel.model.
XM430_W350 = 1020
XM540_W270 = 1120
XL430_W250 = 1060
XL330_M288 = 1200
XL330_M077 = 1190
MODEL_NAMES: dict[int, str] = {
    XM430_W350: "XM430-W350", XM540_W270: "XM540-W270", XL430_W250: "XL430-W250", XL330_M288: "XL330-M288",
    XL330_M077: "XL330-M077",
}
MODEL_FILES: dict[int, str] = {
    XM430_W350: "xm430_w350.model", XM540_W270: "xm540_w270.model", XL430_W250: "xl430_w250.model",
    XL330_M288: "xl330_m288.model", XL330_M077: "xl330_m077.model",
}
# Models with no current sensing: no Current Limit, no Goal Current, no current-based position mode.
NO_CURRENT = frozenset({XL430_W250})

# Hardware Error Status bits, in the e-Manual's words.
HARDWARE_ERRORS: dict[int, str] = {
    0: "an input voltage error",
    2: "overheating",
    3: "a motor encoder error",
    4: "an electrical shock",
    5: "an overload",
}

# Tick 2048 is zero, as both makers' drivers map it.
TICKS_PER_TURN = 4096
ZERO_TICK = 2048
# Profile Velocity and Velocity Limit count 0.229 rev/min.
VELOCITY_UNIT_RAD_S = 0.0239691227
# Profile Acceleration counts 214.577 rev/min^2.
ACCELERATION_UNIT_RAD_S2 = 214.577 * 2 * math.pi / 3600.0


def hardware_error_words(status: int) -> str:
    found = [words for bit, words in HARDWARE_ERRORS.items() if status & (1 << bit)]
    if not found:
        return "no error" if status == 0 else f"hardware error 0x{status:02x}"
    return " and ".join(found)


def with_bit(value: int, bit: int, on: bool) -> int:
    return value | (1 << bit) if on else value & ~(1 << bit)


def bit(value: int, number: int) -> bool:
    return bool(value & (1 << number))


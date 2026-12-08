"""The shared Dynamixel bus: its register map against the maker's control tables, and what it refuses to do."""

from __future__ import annotations

import ast
import inspect
import logging
from pathlib import Path

import pytest

from monorobot.hal.adapters.dynamixel_bus import bus as bus_module
from monorobot.hal.adapters.dynamixel_bus import registers as reg
from monorobot.hal.adapters.dynamixel_bus.bus import BusError, DynamixelBus, rad_to_ticks, ticks_to_rad
from tests.robots.fake_dynamixel import FakeDynamixelBus, FakeServo, fake_sdk_for, limp_since, wx250s_servos

pytestmark = pytest.mark.unit

TABLES = Path(__file__).parent / "fixtures" / "dynamixel_sdk_4.1.0"
BUS_FOLDER = Path(bus_module.__file__).parent


def _table(name: str) -> dict[str, tuple[int, int]]:
    lines = (TABLES / name).read_text(encoding="utf-8").splitlines()
    start = lines.index("[control table]") + 2
    out: dict[str, tuple[int, int]] = {}
    for line in lines[start:]:
        if not line.strip():
            continue
        address, size, data_name = line.split("\t")
        out.setdefault(data_name.strip(), (int(address), int(size)))
    return out


def _model_numbers() -> dict[int, str]:
    lines = (TABLES / "dynamixel.model").read_text(encoding="utf-8").splitlines()[1:]
    return {int(number): name for number, name in (line.split("\t") for line in lines if line.strip())}


def _open(servos: list[FakeServo], **kwargs: object) -> tuple[DynamixelBus, FakeDynamixelBus, object]:
    fake = FakeDynamixelBus(servos, **kwargs)
    sdk, recorder = fake_sdk_for({"/dev/ttyDXL": fake})
    bus = DynamixelBus(sdk, "/dev/ttyDXL", 1_000_000, "test arm")
    bus.open()
    return bus, fake, recorder


@pytest.mark.parametrize("register", [r for r in reg.ALL if r not in reg.FROM_THE_E_MANUAL], ids=lambda r: r.name)
def test_each_register_is_the_xm430_tables(register: reg.Register) -> None:
    table = _table("xm430_w350.model")
    assert table[register.name] == (register.address, register.size)


@pytest.mark.parametrize("model", sorted(reg.MODEL_FILES))
def test_each_models_table_has_the_same_addresses(model: int) -> None:
    table = _table(reg.MODEL_FILES[model])
    for register in reg.ALL:
        if register in reg.FROM_THE_E_MANUAL:
            continue
        if model in reg.NO_CURRENT and register in (reg.CURRENT_LIMIT, reg.GOAL_CURRENT):
            assert register.name not in table, f"{register.name} on a model with no current sensing"
            continue
        name = "Present Load" if model in reg.NO_CURRENT and register is reg.PRESENT_CURRENT else register.name
        assert table[name] == (register.address, register.size), (reg.MODEL_FILES[model], register.name)


def test_the_model_numbers_are_the_wheels() -> None:
    numbers = _model_numbers()
    for model, file_name in reg.MODEL_FILES.items():
        assert numbers[model] == file_name
        assert reg.MODEL_NAMES[model].lower().replace("-", "_") + ".model" == file_name


def test_startup_configuration_is_not_in_the_wheels_tables_and_comes_from_the_e_manual() -> None:
    # The e-Manual (XM430-W350 page, control table): address 60, 1 byte, "Startup Configuration", firmware V45+.
    assert reg.STARTUP_CONFIGURATION.address == 60 and reg.STARTUP_CONFIGURATION.size == 1
    for file_name in reg.MODEL_FILES.values():
        table = _table(file_name)
        assert "Startup Configuration" not in table
        assert all(address != 60 for address, _ in table.values())
    assert "e-Manual" in inspect.getsource(reg)


def test_the_eeprom_area_ends_where_torque_enable_begins() -> None:
    for register in reg.ALL:
        assert register.eeprom == (register.address < reg.TORQUE_ENABLE.address), register.name


def test_ticks_and_radians_meet_at_2048() -> None:
    assert ticks_to_rad(2048) == 0.0
    assert ticks_to_rad(2048 + 1024) == pytest.approx(1.5707963, abs=1e-6)
    assert rad_to_ticks(-1.5707963) == 1024
    assert rad_to_ticks(ticks_to_rad(819)) == 819


def _source_names() -> set[str]:
    names: set[str] = set()
    for path in BUS_FOLDER.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                names.add(node.attr)
            elif isinstance(node, ast.Name):
                names.add(node.id)
            elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                names.add(node.name)
    return names


def test_the_bus_has_no_reboot_watchdog_write_factory_reset_or_id_change() -> None:
    names = {n.lower() for n in _source_names()}
    for word in ("reboot", "factoryreset", "factory_reset", "clearmultiturn"):
        assert not [n for n in names if word in n], f"the bus names {word}"
    assert [n for n in names if "watchdog" in n] == ["bus_watchdog"]
    assert [r for r in reg.ALL if r.address == 98] == [reg.BUS_WATCHDOG]
    assert reg.BUS_WATCHDOG.signed and reg.BUS_WATCHDOG.size == 1 and not reg.BUS_WATCHDOG.eeprom
    public = {name for name, _ in inspect.getmembers(DynamixelBus, inspect.isfunction) if not name.startswith("_")}
    assert not [name for name in public if "off" in name or "release" in name or "mode" in name]


def test_nothing_in_the_engine_writes_the_bus_watchdog() -> None:
    engine = Path(bus_module.__file__).resolve().parents[3]
    uses = []
    for path in engine.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            named = any(isinstance(a, ast.Attribute) and a.attr == "BUS_WATCHDOG" for a in node.args)
            called = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
            if named and called not in ("read", "sync_read"):
                uses.append((path.name, called))
    assert uses == [], "Bus Watchdog is only ever read"


def test_the_one_torque_off_is_private_named_and_called_only_by_the_release_at_rest() -> None:
    private = {name for name, _ in inspect.getmembers(DynamixelBus, inspect.isfunction) if "off" in name}
    assert private == {"_torque_off"}
    doc = bus_module.__doc__ or ""
    assert "``_torque_off``" in doc and "no torque off at all" not in doc
    engine = Path(bus_module.__file__).resolve().parents[3]
    callers = []
    for path in engine.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                calls = [n for n in ast.walk(node) if isinstance(n, ast.Attribute) and n.attr == "_torque_off"]
                if calls and node.name != "_torque_off":
                    callers.append((path.parent.name, node.name))
    assert callers == [("interbotix_xsarm", "_release_at_rest")]


def test_only_position_and_current_based_position_have_names() -> None:
    assert reg.WRITABLE_MODES == (3, 5)
    values = {getattr(reg, name) for name in dir(reg)
              if name.endswith("_MODE") and name.isupper() and isinstance(getattr(reg, name), int)}
    assert values == {3, 5}


@pytest.mark.parametrize("mode", [0, 1, 4, 16])
def test_no_other_operating_mode_is_ever_written(mode: int) -> None:
    bus, fake, _ = _open([FakeServo(id=1, model=1020)])
    with pytest.raises(BusError, match=f"operating mode {mode}"):
        bus.write_eeprom(1, reg.OPERATING_MODE, mode)
    assert fake.servos[1].memory[11] == 3
    bus.write_eeprom(1, reg.OPERATING_MODE, 5)
    assert fake.servos[1].memory[11] == 5


@pytest.mark.parametrize("register", [reg.ID, reg.BAUD_RATE, reg.MODEL_NUMBER, reg.FIRMWARE_VERSION])
def test_id_and_baud_are_never_written(register: reg.Register) -> None:
    bus, fake, recorder = _open([FakeServo(id=1, model=1020)])
    mark = recorder.mark()
    with pytest.raises(BusError, match="never written"):
        bus.write_eeprom(1, register, 4)
    assert not [s for s in recorder.since(mark) if s.what == "write"]


def test_torque_enable_and_eeprom_are_not_ram_writes() -> None:
    bus, _, _ = _open([FakeServo(id=1, model=1020)])
    for register in (reg.TORQUE_ENABLE, reg.DRIVE_MODE, reg.MIN_POSITION_LIMIT):
        with pytest.raises(BusError, match="not a RAM register"):
            bus.write_ram(1, register, 0)
        with pytest.raises(BusError, match="not a RAM register"):
            bus.sync_write(register, {1: 0})


def test_the_bus_refuses_a_bus_watchdog_write_itself() -> None:
    bus, fake, recorder = _open([FakeServo(id=1, model=1020), FakeServo(id=2, model=1020)])
    by_hand = reg.Register("Bus Watchdog", 98, 1, False, signed=True)
    mark = recorder.mark()
    for register in (reg.BUS_WATCHDOG, by_hand):
        for value in (0, 5, -1):
            with pytest.raises(BusError, match="Bus Watchdog is not a RAM register this bus writes"):
                bus.write_ram(1, register, value)
            with pytest.raises(BusError, match="Bus Watchdog is not a RAM register this bus writes"):
                bus.sync_write(register, {1: value, 2: value})
    assert recorder.since(mark) == [] and fake.writes == [], "nothing was sent"
    assert [fake.servos[i].memory[98] for i in (1, 2)] == [0, 0]
    assert bus.read(1, reg.BUS_WATCHDOG) == 0, "it is still read"
    assert bus_module.NOT_RAM_WRITES == {reg.TORQUE_ENABLE.address, reg.BUS_WATCHDOG.address} == {64, 98}
    bus.write_ram(1, reg.GOAL_PWM, 300)
    bus.sync_write(reg.GOAL_POSITION, {1: 2048, 2: 2048})


def test_an_eeprom_write_is_refused_by_the_bus_itself_with_torque_on() -> None:
    bus, fake, recorder = _open([FakeServo(id=1, model=1020)])
    bus.torque_on([1])
    mark = recorder.mark()
    with pytest.raises(BusError, match="servo 1 has torque on"):
        bus.write_eeprom(1, reg.RETURN_DELAY_TIME, 0)
    assert [s.what for s in recorder.since(mark)] == ["read"], "only the torque was read"
    assert fake.servos[1].memory[9] == 250


def test_the_servo_refuses_an_eeprom_write_with_torque_on_too() -> None:
    fake = FakeDynamixelBus([FakeServo(id=1, model=1020)])
    fake.write(1, 64, 1, 1)
    assert fake.write(1, 9, 1, 0) == (0, 7)


def test_a_drive_mode_write_keeps_the_direction_and_torque_by_goal_bits() -> None:
    bus, fake, _ = _open([FakeServo(id=1, model=1020, drive_mode=0b1101)])
    before = bus.read(1, reg.DRIVE_MODE)
    after = bus.write_eeprom_bit(1, reg.DRIVE_MODE, reg.DRIVE_TIME_PROFILE_BIT, False, before)
    assert after == 0b1001 == fake.servos[1].memory[10]
    assert reg.bit(after, reg.DRIVE_REVERSE_BIT) and reg.bit(after, reg.DRIVE_TORQUE_ON_BY_GOAL_BIT)


def test_a_bit_already_right_is_not_written() -> None:
    bus, _, recorder = _open([FakeServo(id=1, model=1020, drive_mode=1)])
    mark = recorder.mark()
    assert bus.write_eeprom_bit(1, reg.DRIVE_MODE, reg.DRIVE_TIME_PROFILE_BIT, False, 1) == 1
    assert recorder.since(mark) == []


def test_a_write_through_a_primary_reaches_its_shadow_and_the_shadow_written_last_keeps_its_reverse() -> None:
    # A shadow servo also takes the EEPROM writes sent to its primary's ID.
    bus, fake, _ = _open(wx250s_servos())
    primary, shadow = bus.read(2, reg.DRIVE_MODE), bus.read(3, reg.DRIVE_MODE)
    assert (primary, shadow) == (0b100, 0b101)
    bus.write_eeprom_bit(2, reg.DRIVE_MODE, reg.DRIVE_TIME_PROFILE_BIT, False, primary)
    assert fake.servos[3].memory[10] == 0b000, "the write to ID 2 reached ID 3"
    bus.write_eeprom_bit(3, reg.DRIVE_MODE, reg.DRIVE_TIME_PROFILE_BIT, False, shadow)
    assert bus.read(2, reg.DRIVE_MODE) == 0b000 and bus.read(3, reg.DRIVE_MODE) == 0b001


def test_the_wrong_order_leaves_the_shadow_turning_the_same_way_and_the_pair_fights() -> None:
    bus, fake, _ = _open(wx250s_servos())
    primary, shadow = bus.read(2, reg.DRIVE_MODE), bus.read(3, reg.DRIVE_MODE)
    bus.write_eeprom_bit(3, reg.DRIVE_MODE, reg.DRIVE_TIME_PROFILE_BIT, False, shadow)
    bus.write_eeprom_bit(2, reg.DRIVE_MODE, reg.DRIVE_TIME_PROFILE_BIT, False, primary)
    assert bus.read(3, reg.DRIVE_MODE) & 1 == 0, "the shadow lost its reverse bit"
    bus.torque_on([2])
    assert fake.torque()[2] == 0 and bus.read(2, reg.HARDWARE_ERROR_STATUS) == 1 << 5


def test_startup_configuration_is_untouched_below_firmware_45(caplog: pytest.LogCaptureFixture) -> None:
    bus, fake, recorder = _open([FakeServo(id=1, model=1020, firmware=44)])
    mark = recorder.mark()
    with caplog.at_level(logging.INFO):
        assert bus.startup_configuration(1) is None
        bus.write_eeprom(1, reg.STARTUP_CONFIGURATION, 0)
    assert "servo 1 firmware V44 has no startup setting" in caplog.text
    assert [s.args for s in recorder.since(mark)] == [(1, 6), (1, 6)], "only the firmware was read"


def test_startup_configuration_is_read_and_written_from_firmware_45() -> None:
    bus, fake, _ = _open([FakeServo(id=1, model=1020, firmware=45, startup=1)])
    assert bus.startup_configuration(1) == 1
    bus.write_eeprom_bit(1, reg.STARTUP_CONFIGURATION, reg.STARTUP_TORQUE_ON_BIT, False, 1)
    assert fake.servos[1].memory[60] == 0


def test_a_servo_that_does_not_answer_raises_and_never_reads_zero() -> None:
    bus, fake, _ = _open([FakeServo(id=1, model=1020), FakeServo(id=2, model=1020)])
    fake.silent.add(2)
    with pytest.raises(BusError, match="servo 2 did not answer"):
        bus.read(2, reg.PRESENT_POSITION)
    with pytest.raises(BusError, match="servo 2 did not answer"):
        bus.sync_read(reg.PRESENT_POSITION, [1, 2])
    with pytest.raises(BusError, match="servo 2 did not answer a ping"):
        bus.ping(2)


def test_signed_registers_read_signed() -> None:
    bus, fake, _ = _open([FakeServo(id=1, model=1020)])
    fake.servos[1].memory[20] = -40
    assert bus.read(1, reg.HOMING_OFFSET) == -40


def test_a_sync_write_and_read_round_trip() -> None:
    bus, fake, _ = _open([FakeServo(id=1, model=1020, position=1000), FakeServo(id=2, model=1060, position=3000)])
    assert bus.sync_read(reg.PRESENT_POSITION, [1, 2]) == {1: 1000, 2: 3000}
    bus.sync_write(reg.GOAL_POSITION, {1: 1000, 2: 3000})
    bus.torque_on([1, 2])
    bus.sync_write(reg.GOAL_POSITION, {1: 1100, 2: 2900})
    assert fake.positions() == {1: 1100, 2: 2900}


def test_closing_the_port_sends_nothing() -> None:
    bus, fake, recorder = _open(wx250s_servos())
    bus.torque_on([1, 2])
    mark = recorder.mark()
    bus.close()
    assert recorder.since(mark) == [] and limp_since(recorder, 0) == []
    assert fake.torque()[1] == 1 and not fake.port_open

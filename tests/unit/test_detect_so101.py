"""The SO-101 probe, the quiet port opener and ``monorobot robot probe``. No hardware."""

from __future__ import annotations

import errno
import types

import pytest
import serial
from typer.testing import CliRunner

from monorobot import switches
from monorobot.cli.main import app as cli_app
from monorobot.detect import feetech, serial_open, so101
from monorobot.detect.serial_open import PortBusy, PortError, PortGone, open_quiet
from monorobot.detect.so101 import Motor, ProbeResult, decide, probe

from .feetech_fakes import FakeFeetechPort, FakeServo, follower, leader

PORT = "/dev/cu.usbmodem5B3D0502141"
CONTRACT_KEYS = {"port", "family", "ok", "role", "type", "rule", "motors", "missing", "volts"}
MOTOR_KEYS = {"id", "model", "volts", "p_coef", "torque", "pos", "temp_c"}

runner = CliRunner()


class _Opener:
    def __init__(self, port: FakeFeetechPort | None = None, error: BaseException | None = None) -> None:
        self.port = port
        self.error = error
        self.calls: list[tuple[str, int, float]] = []

    def __call__(self, path: str, baud: int, timeout: float) -> FakeFeetechPort:
        self.calls.append((path, baud, timeout))
        if self.error is not None:
            raise self.error
        assert self.port is not None
        return self.port


def _probe(servos: dict[int, FakeServo], **kwargs) -> tuple[ProbeResult, FakeFeetechPort]:
    port = FakeFeetechPort(servos)
    return probe(PORT, open_serial=_Opener(port), **kwargs), port


def _assert_read_only(port: FakeFeetechPort) -> None:
    assert port.written, "the probe wrote nothing"
    assert port.malformed == []
    assert len(port.requests) == len(port.written)
    for request in port.requests:
        assert request.instruction in (feetech.PING, feetech.READ)
        # The six arm motors, and a ping of the wheel motors a LeKiwi has beside them.
        wheel_ping = request.motor_id in so101.WHEEL_IDS and request.instruction == feetech.PING
        assert 1 <= request.motor_id <= 6 or wheel_ping


@pytest.fixture(autouse=True)
def _no_real_serial(monkeypatch: pytest.MonkeyPatch) -> None:
    def _refuse(*args, **kwargs):
        raise AssertionError("a test built a real serial.Serial")

    monkeypatch.setattr(serial, "Serial", _refuse)


def test_follower_on_12_volts() -> None:
    result, port = _probe(follower())
    assert result.ok is True
    assert (result.role, result.type, result.rule) == ("follower", "hf_so101_follower", "volts")
    assert result.volts == 12.1
    assert result.missing == ()
    assert [m.id for m in result.motors] == [1, 2, 3, 4, 5, 6]
    assert port.closed
    _assert_read_only(port)


def test_leader_on_5_volts() -> None:
    result, port = _probe(leader())
    assert result.ok is True
    assert (result.role, result.type, result.rule) == ("leader", "hf_so101_leader", "volts")
    assert result.volts == 5.0
    _assert_read_only(port)


def test_a_follower_that_has_run_is_found_by_its_p_coefficient_on_any_supply() -> None:
    result, _ = _probe(follower(volts=5.0))
    assert (result.role, result.rule) == ("follower", "p_coef")


def test_an_arm_holding_with_torque_on_is_a_follower() -> None:
    servos = leader(volts=7.4)
    servos[2].torque = 1
    result, _ = _probe(servos)
    assert (result.role, result.type, result.rule) == ("follower", "hf_so101_follower", "torque")


def test_a_5_volt_factory_p_arm_holding_with_torque_on_is_unsure_not_a_follower() -> None:
    servos = leader()
    for servo in servos.values():
        servo.torque = 1
    result, port = _probe(servos)
    assert result.ok is True
    assert (result.role, result.type, result.rule) == ("unsure", None, None)
    _assert_read_only(port)


def test_a_never_run_follower_between_the_voltages_is_unsure() -> None:
    result, _ = _probe(leader(volts=7.4))
    assert result.ok is True
    assert (result.role, result.type, result.rule) == ("unsure", None, None)
    assert result.volts == 7.4


def test_a_5_volt_arm_with_mixed_p_coefficients_is_unsure() -> None:
    servos = leader()
    for motor_id in (1, 2, 3):
        servos[motor_id].p_coef = 16
    result, _ = _probe(servos)
    assert (result.role, result.type, result.rule) == ("unsure", None, None)


def test_the_gripper_p_coefficient_does_not_decide() -> None:
    servos = follower(volts=5.0)
    servos[6].p_coef = 32
    assert _probe(servos)[0].rule == "p_coef"


def test_volts_is_the_median_supply() -> None:
    servos = follower()
    for motor_id, volts in zip(range(1, 7), (11.9, 12.0, 12.2, 12.2, 12.4, 3.0)):
        servos[motor_id].volts = volts
    assert _probe(servos)[0].volts == 12.1       # (12.0 + 12.2) / 2: the 3.0 V motor does not pull it down


def test_motor_4_missing_is_incomplete() -> None:
    servos = follower()
    del servos[4]
    result, port = _probe(servos)
    assert result.ok is False
    assert result.reason == "incomplete"
    assert result.missing == (4,)
    assert (result.role, result.type, result.rule) == (None, None, None)
    assert [m.id for m in result.motors] == [1, 2, 3, 5, 6]
    _assert_read_only(port)


def test_a_model_1060_is_not_an_so101() -> None:
    servos = follower()
    servos[3].model = 1060
    result, port = _probe(servos)
    assert result.ok is False
    assert result.reason == "not_so101"
    assert result.models == (1060,)
    assert result.to_dict()["models"] == [1060]
    _assert_read_only(port)


def test_another_model_wins_over_a_missing_motor() -> None:
    servos = {1: FakeServo(model=1060)}
    result, _ = _probe(servos)
    assert result.reason == "not_so101"
    assert result.missing == (2, 3, 4, 5, 6)


def test_silence_is_no_answer() -> None:
    result, port = _probe({})
    assert result.ok is False
    assert result.reason == "no_answer"
    assert result.motors == ()
    assert result.missing == (1, 2, 3, 4, 5, 6)
    assert result.volts is None
    assert port.closed
    _assert_read_only(port)
    assert [(r.motor_id, r.instruction) for r in port.requests] == [
        (i, instruction) for i in range(1, 7) for instruction in (feetech.READ, feetech.PING)
    ]


@pytest.mark.parametrize("fault", ["short", "bad_checksum", "wrong_id"])
def test_a_short_or_damaged_reply_is_no_reply(fault: str) -> None:
    servos = follower()
    servos[3].fault = fault
    result, port = _probe(servos)
    assert result.reason == "incomplete"
    assert result.missing == (3,)
    _assert_read_only(port)


def test_noise_before_a_reply_still_reads() -> None:
    servos = follower()
    servos[2].fault = "noise"
    result, _ = _probe(servos)
    assert result.ok is True and result.role == "follower"


@pytest.mark.parametrize("fault", ["refuse_long", "refuse_long_status"])
def test_a_servo_refusing_the_long_read_is_read_in_two_parts(fault: str) -> None:
    servos = follower()
    servos[5].fault = fault
    result, port = _probe(servos)
    assert result.ok is True and result.role == "follower"
    assert result.motors[4] == Motor(id=5, model=777, volts=12.1, p_coef=16, torque=0, pos=2048, temp_c=31)
    asked = [(r.instruction, r.params) for r in port.requests if r.motor_id == 5]
    assert asked == [
        (feetech.READ, bytes((3, 61))),
        (feetech.PING, b""),
        (feetech.READ, bytes((3, 22))),
        (feetech.READ, bytes((40, 24))),
    ]
    _assert_read_only(port)


def test_every_motor_is_read_once_with_one_long_read() -> None:
    _, port = _probe(follower())
    assert [(r.motor_id, r.instruction, r.params) for r in port.requests] == [
        (i, feetech.READ, bytes((3, 61))) for i in range(1, 7)
    ] + [(i, feetech.PING, b"") for i in so101.WHEEL_IDS]


def test_negative_positions_decode() -> None:
    servos = follower()
    servos[1].pos = -120
    assert _probe(servos)[0].motors[0].pos == -120


def test_the_board_vanishing_mid_probe_is_port_gone_and_the_port_is_closed() -> None:
    port = FakeFeetechPort(follower(), read_error=serial.SerialException(
        "device reports readiness to read but returned no data (device disconnected or multiple access on port?)",
    ))
    with pytest.raises(PortGone) as caught:
        probe(PORT, open_serial=_Opener(port))
    assert caught.value.port == PORT
    assert port.closed


@pytest.mark.parametrize("error", [PortBusy(PORT, "busy"), PortGone(PORT, "gone")])
def test_the_openers_errors_pass_through(error: PortError) -> None:
    with pytest.raises(type(error)):
        probe(PORT, open_serial=_Opener(error=error))


def test_the_probe_opens_at_1_mbaud_with_a_20_ms_timeout() -> None:
    opener = _Opener(FakeFeetechPort(follower()))
    probe(PORT, open_serial=opener)
    assert opener.calls == [(PORT, 1_000_000, 0.02)]


def test_the_default_opener_is_open_quiet_so_the_interlock_refuses() -> None:
    assert switches.sim_only()
    with pytest.raises(PortBusy, match="sim only"):
        probe(PORT)


@pytest.mark.parametrize("slug", ["lynxmotion_al5d", "irobot_create2", "softbank_pepper", "sim_so101_follower"])
def test_a_type_without_a_probe_answers_ok_null_and_opens_nothing(slug: str) -> None:
    opener = _Opener(FakeFeetechPort(follower()))
    result = probe(PORT, type=slug, open_serial=opener)
    assert result.ok is None
    assert result.type == slug
    assert result.family == so101.ROBOT_TYPES[slug].family
    assert opener.calls == []
    assert set(result.to_dict()) == CONTRACT_KEYS


def test_an_unknown_type_is_refused_before_opening() -> None:
    opener = _Opener(FakeFeetechPort(follower()))
    with pytest.raises(ValueError, match="unknown robot type"):
        probe(PORT, type="not_a_robot", open_serial=opener)
    assert opener.calls == []


def test_an_so101_type_probes_and_the_motors_decide_the_type() -> None:
    result, _ = _probe(follower(), type="hf_so101_leader")
    assert result.type == "hf_so101_follower"


def test_has_probe() -> None:
    assert so101.has_probe("hf_so101_follower") and so101.has_probe("hf_so101_leader")
    assert not so101.has_probe("sim_so101_follower")
    assert not so101.has_probe("lynxmotion_al5d")
    assert not so101.has_probe("nope")


def test_ok_answer_has_exactly_the_contract_keys() -> None:
    result, _ = _probe(follower())
    body = result.to_dict()
    assert set(body) == CONTRACT_KEYS
    assert body["motors"][0] == {
        "id": 1, "model": 777, "volts": 12.1, "p_coef": 16, "torque": 0, "pos": 2048, "temp_c": 31,
    }
    assert all(set(m) == MOTOR_KEYS for m in body["motors"])
    assert body["family"] == "hf_so101"
    assert body["port"] == PORT


@pytest.mark.parametrize(("servos", "reason", "extra"), [
    ({}, "no_answer", {"reason"}),
    ({1: FakeServo()}, "incomplete", {"reason"}),
    ({1: FakeServo(model=1060)}, "not_so101", {"reason", "models"}),
])
def test_failed_answers_add_reason_and_models(servos: dict, reason: str, extra: set[str]) -> None:
    body = _probe(servos)[0].to_dict()
    assert body["ok"] is False
    assert body["reason"] == reason
    assert set(body) == CONTRACT_KEYS | extra


def test_decide_as_a_table() -> None:
    def six(volts: float, p: int, torque: int = 0) -> list[Motor]:
        return [Motor(id=i, model=777, volts=volts, p_coef=p, torque=torque, pos=0, temp_c=30) for i in range(1, 7)]

    cases = [
        (six(12.0, 32), ("follower", "volts")),
        (six(9.0, 32), ("follower", "volts")),
        (six(8.9, 16), ("follower", "p_coef")),
        (six(6.0, 32, torque=1), ("unsure", None)),
        (six(7.4, 32, torque=1), ("follower", "torque")),
        (six(5.0, 20, torque=1), ("follower", "torque")),
        (six(9.0, 32, torque=1), ("follower", "volts")),
        (six(5.0, 16, torque=1), ("follower", "p_coef")),
        (six(7.0, 32), ("leader", "volts")),
        (six(4.8, 32), ("leader", "volts")),
        (six(7.1, 32), ("unsure", None)),
        (six(5.0, 20), ("unsure", None)),
    ]
    for motors, expected in cases:
        result = decide(PORT, motors, [])
        assert (result.role, result.rule) == expected, motors[0]


class _RecordingSerial:
    made: list[_RecordingSerial] = []
    fail_with: BaseException | None = None

    def __init__(self, *args, **kwargs) -> None:
        assert not args and not kwargs, "the port must be built unopened"
        self.settings: list[tuple[str, object]] = []
        self.at_open: dict[str, object] | None = None
        self.opens = 0
        _RecordingSerial.made.append(self)

    def __setattr__(self, name: str, value: object) -> None:
        if name in ("port", "baudrate", "timeout", "write_timeout", "exclusive", "dtr", "rts"):
            self.settings.append((name, value))
        object.__setattr__(self, name, value)

    def open(self) -> None:
        self.opens += 1
        self.at_open = dict(self.settings)
        if _RecordingSerial.fail_with is not None:
            raise _RecordingSerial.fail_with


@pytest.fixture
def recording_serial(monkeypatch: pytest.MonkeyPatch) -> type[_RecordingSerial]:
    _RecordingSerial.made = []
    _RecordingSerial.fail_with = None
    monkeypatch.setattr(serial, "Serial", _RecordingSerial)
    return _RecordingSerial


def test_open_quiet_sets_dtr_and_rts_low_and_exclusive_before_open(recording_serial) -> None:
    ser = serial_open._open_port(PORT, 1_000_000, 0.02)
    assert recording_serial.made == [ser]
    assert ser.opens == 1
    assert ser.at_open == {
        "port": PORT, "baudrate": 1_000_000, "timeout": 0.02,
        "write_timeout": serial_open.WRITE_TIMEOUT_S, "exclusive": True, "dtr": False, "rts": False,
    }


@pytest.mark.parametrize(("error", "expected"), [
    (serial.SerialException(errno.EWOULDBLOCK, f"Could not exclusively lock port {PORT}: [Errno 35]"), PortBusy),
    (serial.SerialException(errno.EBUSY, f"could not open port {PORT}: [Errno 16] Resource busy"), PortBusy),
    (serial.SerialException(errno.ENOENT, f"could not open port {PORT}: [Errno 2] No such file"), PortGone),
    (serial.SerialException(errno.ENXIO, f"could not open port {PORT}: [Errno 6] Device not configured"), PortGone),
    (serial.SerialException("Could not configure port: (25, 'Inappropriate ioctl for device')"), PortError),
])
def test_open_quiet_turns_open_errors_into_port_errors(recording_serial, error, expected) -> None:
    recording_serial.fail_with = error
    with pytest.raises(PortError) as caught:
        serial_open._open_port(PORT, 1_000_000, 0.02)
    assert type(caught.value) is expected
    assert caught.value.port == PORT
    if expected is PortBusy:
        assert str(caught.value) == f"Another program is using {PORT}."


def test_open_quiet_refuses_under_the_interlock_without_building_a_port(recording_serial) -> None:
    assert switches.sim_only()
    with pytest.raises(PortBusy) as caught:
        open_quiet(PORT)
    assert str(caught.value) == "sim only"
    assert recording_serial.made == []


def test_open_quiet_opens_once_past_the_interlock(recording_serial, monkeypatch: pytest.MonkeyPatch) -> None:
    # Only serial_open's view of the switches changes; the environment keeps MONOROBOT_SIM_ONLY=1.
    monkeypatch.setattr(serial_open, "switches", types.SimpleNamespace(sim_only=lambda: False))
    ser = open_quiet(PORT, 1_000_000, 0.02)
    assert recording_serial.made == [ser] and ser.opens == 1
    assert ser.at_open["dtr"] is False and ser.at_open["rts"] is False


READ_ONLY_LINE = "Reads only. Nothing moves and torque is not changed."


@pytest.fixture
def fake_opener(monkeypatch: pytest.MonkeyPatch):
    def use(servos: dict[int, FakeServo] | None = None, error: BaseException | None = None) -> _Opener:
        opener = _Opener(FakeFeetechPort(servos or {}), error=error)
        monkeypatch.setattr(serial_open, "open_quiet", opener)
        return opener

    return use


def test_cli_help_says_it_reads_only() -> None:
    result = runner.invoke(cli_app, ["robot", "probe", "--help"], terminal_width=200)
    assert result.exit_code == 0, result.output
    assert READ_ONLY_LINE in result.output


def test_cli_under_the_interlock_opens_nothing(recording_serial) -> None:
    result = runner.invoke(cli_app, ["robot", "probe", PORT])
    assert result.exit_code == 1
    assert result.output.startswith(READ_ONLY_LINE)
    assert "MONOROBOT_SIM_ONLY=1 is set, so no serial port is opened" in result.output
    assert recording_serial.made == []


def test_cli_follower(fake_opener) -> None:
    opener = fake_opener(follower())
    result = runner.invoke(cli_app, ["robot", "probe", PORT])
    assert result.exit_code == 0, result.output
    assert result.output.startswith(READ_ONLY_LINE)
    assert opener.calls == [(PORT, 1_000_000, 0.02)]
    assert "SO-101 follower: its motors' supply reads 12.1 V." in result.output
    for motor_id in range(1, 7):
        assert f"  {motor_id}      777    12.1" in result.output


def test_cli_leader(fake_opener) -> None:
    fake_opener(leader())
    result = runner.invoke(cli_app, ["robot", "probe", PORT])
    assert result.exit_code == 0, result.output
    assert "SO-101 leader: its motors' supply reads 5.0 V, P is the factory 32 and torque is off." in result.output


def test_cli_unsure(fake_opener) -> None:
    fake_opener(leader(volts=7.4))
    result = runner.invoke(cli_app, ["robot", "probe", PORT])
    assert result.exit_code == 0, result.output
    assert "not clearly a follower or a leader" in result.output


def test_cli_a_5_volt_arm_holding_is_unsure_not_a_follower(fake_opener) -> None:
    fake_opener(leader(torque=1))
    result = runner.invoke(cli_app, ["robot", "probe", PORT])
    assert result.exit_code == 0, result.output
    assert "SO-101 follower" not in result.output
    assert "not clearly a follower or a leader" in result.output
    assert "reads 5.0 V and a motor is holding with torque on." in " ".join(result.output.split())


def test_cli_names_the_missing_motor_and_the_cable(fake_opener) -> None:
    servos = follower()
    del servos[4]
    fake_opener(servos)
    result = runner.invoke(cli_app, ["robot", "probe", PORT])
    assert result.exit_code == 1
    assert "not answering" in result.output
    assert "motor 4 isn't answering. Check the cable between motors 3 and 4" in result.output


def test_cli_several_missing_motors(fake_opener) -> None:
    servos = follower()
    for motor_id in (1, 2):
        del servos[motor_id]
    fake_opener(servos)
    result = runner.invoke(cli_app, ["robot", "probe", PORT])
    assert "motors 1 and 2 aren't answering. Check the cable between the board and motor 1" in result.output


def test_cli_no_power(fake_opener) -> None:
    fake_opener({})
    result = runner.invoke(cli_app, ["robot", "probe", PORT])
    assert result.exit_code == 1
    assert "no motor is answering. Check the arm's power supply" in result.output


def test_cli_not_an_so101(fake_opener) -> None:
    fake_opener({i: FakeServo(model=1060) for i in range(1, 7)})
    result = runner.invoke(cli_app, ["robot", "probe", PORT])
    assert result.exit_code == 1
    assert "not an SO-101's: model 1060" in result.output


def test_cli_port_busy(fake_opener) -> None:
    fake_opener(error=PortBusy(PORT, serial_open.busy_message(PORT)))
    result = runner.invoke(cli_app, ["robot", "probe", PORT])
    assert result.exit_code == 1
    assert f"Another program is using {PORT}. Quit it, then try again" in result.output


def test_cli_port_gone(fake_opener) -> None:
    fake_opener(error=PortGone(PORT, serial_open.gone_message(PORT)))
    result = runner.invoke(cli_app, ["robot", "probe", PORT])
    assert result.exit_code == 1
    assert "is not there" in result.output


def test_cli_type_without_a_probe_opens_nothing(fake_opener) -> None:
    opener = fake_opener(follower())
    result = runner.invoke(cli_app, ["robot", "probe", PORT, "--type", "lynxmotion_al5d"])
    assert result.exit_code == 0, result.output
    assert "AL5D arm has no probe" in result.output
    assert opener.calls == []


def test_cli_says_when_the_motors_disagree_with_the_type(fake_opener) -> None:
    opener = fake_opener(follower())
    result = runner.invoke(cli_app, ["robot", "probe", PORT, "--type", "hf_so101_leader"])
    assert result.exit_code == 0, result.output
    assert opener.calls == [(PORT, 1_000_000, 0.02)]
    assert "you expected an SO-101 leader, but the motors say SO-101 follower" in result.output


def test_cli_says_nothing_more_when_the_motors_agree(fake_opener) -> None:
    fake_opener(leader())
    result = runner.invoke(cli_app, ["robot", "probe", PORT, "--type", "hf_so101_leader"])
    assert result.exit_code == 0, result.output
    assert "you expected" not in result.output


def test_cli_unknown_type(fake_opener) -> None:
    opener = fake_opener(follower())
    result = runner.invoke(cli_app, ["robot", "probe", PORT, "--type", "nope"])
    assert result.exit_code == 2
    assert "unknown robot type nope" in result.output
    assert opener.calls == []

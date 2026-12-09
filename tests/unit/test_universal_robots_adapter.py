"""The Universal Robots driver against ``FakeUrController``: connect and its refusals, units, speed caps, the stop,
the controller's watchdog, a lost link, and programs that start late, pause or were already playing. Nothing here
reaches a real controller."""

from __future__ import annotations

import math
import socket
import struct
import threading
import time
from collections.abc import Iterator

import pytest

from monorobot.hal.adapters.universal_robots import adapter as ur
from monorobot.hal.adapters.universal_robots import client
from monorobot.hal.adapters.universal_robots.adapter import UR5Adapter, UR5eAdapter, UR10eAdapter
from monorobot.hal.safety import SafetyMonitor, SafetyViolation
from tests.robots.fake_ur import DASHBOARD, SECONDARY, FakeUrController

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

CB3_VERSION = "3.15.8.106339"
TARGET = [0.2, -1.4, 0.3, -1.4, 0.2, 0.1]
FAR = [2.0, -1.5708, 0.0, -1.5708, 0.0, 0.0]


@pytest.fixture
def fake() -> Iterator[FakeUrController]:
    controller = FakeUrController().start()
    yield controller
    controller.close()


@pytest.fixture
def arm(fake: FakeUrController) -> Iterator[ur.UniversalRobotsAdapter]:
    adapter = UR5eAdapter(**fake.settings)
    assert adapter.connect() is True
    yield adapter
    adapter.disconnect()


def _commands(fake: FakeUrController, channel: str) -> list[str]:
    return [sent.what for sent in fake.recorder.sent if sent.channel == channel]


def _wait_for_stop(fake: FakeUrController) -> None:
    """The fake reads on its own threads: wait until a stop program has reached it."""
    fake.recorder.wait_for(lambda sent: sent.channel == SECONDARY and sent.what.startswith("def monorobot_stop():"))


def _run(call, *args):
    out: dict = {}
    thread = threading.Thread(target=lambda: out.setdefault("result", call(*args)), daemon=True)
    thread.start()
    return thread, out


# ---------------------------------------------------------------------------------------------- connect


def test_connect_reads_the_controller_and_moves_nothing(fake: FakeUrController, arm) -> None:
    assert _commands(fake, DASHBOARD) == [
        "PolyscopeVersion", "get robot model", "robotmode", "safetystatus", "is in remote control",
    ]
    assert _commands(fake, SECONDARY) == []
    fake.recorder.assert_still_since(0)
    assert arm.get_controller_version() == "5.15.0.12345"
    assert arm.get_robot_mode() == "RUNNING" and arm.get_safety_mode() == "NORMAL"
    assert arm.get_program_state() == "STOPPED"


def test_a_cb3_asks_for_its_safety_mode_and_not_for_remote_control() -> None:
    with FakeUrController(version=CB3_VERSION, model="UR5") as fake:
        arm = UR5Adapter(**fake.settings)
        assert arm.connect() is True
        try:
            assert _commands(fake, DASHBOARD) == ["PolyscopeVersion", "get robot model", "robotmode", "safetymode"]
            assert arm.is_in_remote_control() is True
        finally:
            arm.disconnect()


def test_connect_never_powers_on_or_releases_the_brakes(fake: FakeUrController) -> None:
    fake.robot_mode = 3                          # POWER_OFF
    arm = UR5eAdapter(**fake.settings)
    try:
        assert arm.connect() is True
        assert arm.get_robot_mode() == "POWER_OFF"
        assert not {"power on", "brake release"} & set(_commands(fake, DASHBOARD))
        with pytest.raises(RuntimeError, match="power_on_and_release"):
            arm.move_joints(TARGET)
        fake.recorder.assert_still_since(0)
    finally:
        arm.disconnect()


@pytest.mark.parametrize(("change", "words"), [
    ({"version": "10.7.0"}, "PolyScope X"),
    ({"version": CB3_VERSION}, "CB3 arm's"),
    ({"model": "UR10"}, "UR10 e-Series arm, not a UR5e"),
    ({"remote": "false"}, "Remote Control"),
    ({"register_answer": "IN_USE"}, "used by another program"),
    ({"register_answer": "NOT_FOUND"}, "no RTDE input"),
])
def test_connect_refuses_with_a_reason_and_leaves_nothing_open(change: dict, words: str,
                                                               caplog: pytest.LogCaptureFixture,
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    opened: list[socket.socket] = []
    real = socket.create_connection

    def recorded(*args, **kwargs):
        sock = real(*args, **kwargs)
        opened.append(sock)
        return sock

    monkeypatch.setattr(socket, "create_connection", recorded)
    with FakeUrController() as fake:
        for key, value in change.items():
            setattr(fake, key, value)
        arm = UR5eAdapter(**fake.settings)
        assert arm.connect() is False
        assert arm.is_connected() is False
        assert opened and all(sock.fileno() == -1 for sock in opened), "a refused connect left a socket open"
        assert words in caplog.text
        fake.recorder.assert_still_since(0)
        arm.emergency_stop()                     # still safe


def test_no_dashboard_server_names_polyscope_x(caplog: pytest.LogCaptureFixture) -> None:
    with FakeUrController() as fake:
        settings = fake.settings
        fake.refuse_connections()
        assert UR5eAdapter(**settings).connect() is False
    assert "PolyScope X" in caplog.text


def test_the_secondary_state_stream_is_read_and_dropped(fake: FakeUrController, arm) -> None:
    assert arm.move_joints(TARGET, 1.0) is True  # the greeting bytes did not block anything


# ---------------------------------------------------------------------------------------------- units


def test_a_known_actual_q_is_the_known_radians() -> None:
    q = (0.1, -1.5707963267948966, 3.0, -0.5, 6.0, -6.2)
    payload = struct.pack(">d6d6d6diiIi", 12.5, *q, *([0.0] * 6), 0.4, 0.1, 0.3, 0.0, 3.14, 0.0, 7, 1, 2, -9)
    types = ("DOUBLE", "VECTOR6D", "VECTOR6D", "VECTOR6D", "INT32", "INT32", "UINT32", "INT32")
    state = client.decode_state(types, payload, 1.0)
    assert state.q == q
    assert state.tcp == (0.4, 0.1, 0.3, 0.0, 3.14, 0.0)
    assert (state.timestamp, state.robot_mode, state.safety_mode, state.runtime_state) == (12.5, 7, 1, 2)
    assert state.token == -9
    assert client.outputs(24)[-1] == "output_int_register_24"


def test_an_rtde_package_has_its_size_and_type_first() -> None:
    assert client.pack(client.REQUEST_PROTOCOL_VERSION, b"\x00\x02") == b"\x00\x05V\x00\x02"
    assert client.pack(client.START) == b"\x00\x03S"


def test_movej_carries_radians_and_the_speed_in_rad_s() -> None:
    program = client.movej_program([0.5, -1.0, 0.25, 0.0, 1.5, -3.0], 1.0, 0.785398, 24, 7)
    assert "movej([0.500000, -1.000000, 0.250000, 0.000000, 1.500000, -3.000000], a=1.000000, v=0.785398)" \
        in program
    assert "servoj" not in program


def test_the_speed_fraction_is_of_the_slowest_joint_and_capped() -> None:
    ur5e = UR5eAdapter(host="192.0.2.1")
    assert ur5e.joint_speed(0.2) == pytest.approx(0.2 * math.pi)                # 180 deg/s on every joint
    assert ur5e.joint_speed(1.0) == pytest.approx(0.25 * math.pi)               # max_speed 0.25
    ur10e = UR10eAdapter(host="192.0.2.1", max_speed=1.0)
    assert ur10e.joint_speed(1.0) == pytest.approx(math.radians(120.0))         # its shoulders' 120 deg/s
    with pytest.raises(ValueError):
        ur5e.joint_speed(0.0)
    with pytest.raises(ValueError):
        ur5e.joint_speed(1.5)


def test_a_move_sends_the_capped_speed(fake: FakeUrController, arm) -> None:
    assert arm.move_joints(TARGET, 1.0) is True
    program = _commands(fake, SECONDARY)[-1]
    assert f"v={0.25 * math.pi:.6f}" in program
    assert arm.get_joint_positions() == pytest.approx(TARGET)


def test_quaternions_and_rotation_vectors() -> None:
    half = math.sqrt(0.5)
    assert client.quat_to_rotvec((0.0, 0.0, half, half)) == pytest.approx((0.0, 0.0, math.pi / 2))
    assert client.rotvec_to_quat((0.0, 0.0, math.pi / 2)) == pytest.approx((0.0, 0.0, half, half))
    assert client.quat_to_rotvec((0.0, 0.0, 0.0, -1.0)) == (0.0, 0.0, 0.0)
    for r in [(0.1, -0.2, 0.3), (0.0, math.pi - 1e-6, 0.0), (1.0, 1.0, 1.0)]:
        assert client.quat_to_rotvec(client.rotvec_to_quat(r)) == pytest.approx(r, abs=1e-9)
    with pytest.raises(ValueError):
        client.quat_to_rotvec((0.0, 0.0, 0.0, 0.0))


def test_move_to_pose_sends_movel_in_metres_with_a_rotation_vector(fake: FakeUrController, arm) -> None:
    half = math.sqrt(0.5)
    arm.move_to_pose((0.3, 0.2, 0.25), (0.0, 0.0, half, half), 0.1)
    program = _commands(fake, SECONDARY)[-1]
    assert f"movel(p[0.300000, 0.200000, 0.250000, 0.000000, 0.000000, {math.pi / 2:.6f}], a=0.500000, " \
           f"v=0.100000)" in program


def test_move_to_pose_keeps_the_orientation_and_reports_the_pose(fake: FakeUrController, arm) -> None:
    assert arm.move_to_pose((0.3, 0.2, 0.25), None, 5.0) is True
    assert "v=0.250000" in _commands(fake, SECONDARY)[-1]                       # max_tool_speed_m_s
    position, quat = arm.get_end_effector_pose()
    assert position.tolist() == pytest.approx([0.3, 0.2, 0.25])
    assert quat.tolist() == pytest.approx(list(client.rotvec_to_quat((0.0, math.pi, 0.0))), abs=1e-6)


def test_telemetry_has_the_six_joints_and_no_gripper(arm) -> None:
    frame = arm.get_telemetry()
    assert len(frame.joints) == 6 and len(frame.pose) == 7 and frame.gripper == 0.0


# ---------------------------------------------------------------------------------------------- limits


def test_the_safety_monitor_refuses_past_reach_and_below_the_base() -> None:
    monitor = SafetyMonitor.for_adapter(UR5eAdapter)
    monitor.validate("move_to_pose", {"position": [0.5, 0.0, 0.3]})
    with pytest.raises(SafetyViolation, match="max reach"):
        monitor.validate("move_to_pose", {"position": [0.8, 0.0, 0.4]})
    with pytest.raises(SafetyViolation, match="floor"):
        monitor.validate("move_to_pose", {"position": [0.3, 0.0, -0.01]})


def test_the_driver_refuses_on_its_own_too(fake: FakeUrController, arm) -> None:
    mark = fake.recorder.mark()
    with pytest.raises(ValueError, match="elbow"):
        arm.move_joints([0.0, 0.0, math.pi + 0.02, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="reach"):
        arm.move_to_pose((0.8, 0.0, 0.4))
    with pytest.raises(ValueError, match="below"):
        arm.move_to_pose((0.3, 0.0, -0.01))
    with pytest.raises(ValueError, match="not finite"):
        arm.move_joints([math.nan, 0.0, 0.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="6 numbers"):
        arm.move_joints([0.0] * 5)
    fake.recorder.assert_still_since(mark)


def test_a_move_slower_than_the_longest_allowed_is_refused(fake: FakeUrController, arm) -> None:
    mark = fake.recorder.mark()
    with pytest.raises(ValueError, match="would take about"):
        arm.move_joints([6.0, -1.5708, 0.0, -1.5708, 0.0, 0.0], 0.001)
    fake.recorder.assert_still_since(mark)


def test_one_move_at_a_time(fake: FakeUrController, arm) -> None:
    thread, out = _run(arm.move_joints, [2.0, -1.5708, 0.0, -1.5708, 0.0, 0.0], 0.05)
    time.sleep(0.3)
    with pytest.raises(RuntimeError, match="one move at a time"):
        arm.move_joints(TARGET)
    arm.emergency_stop()
    thread.join(2.0)
    assert out["result"] is False


# ---------------------------------------------------------------------------------------------- stop


def test_a_stop_is_stopj_on_the_secondary_and_ends_the_move(fake: FakeUrController, arm) -> None:
    thread, out = _run(arm.move_joints, [2.0, -1.5708, 0.0, -1.5708, 0.0, 0.0], 0.05)
    time.sleep(0.3)
    assert fake.moving
    arm.emergency_stop()
    thread.join(2.0)
    assert out["result"] is False
    _wait_for_stop(fake)
    mark = fake.recorder.mark()
    assert _commands(fake, SECONDARY)[-1] == client.stop_program(ur.STOP_DECELERATION_RAD_S2)
    assert "stopj(4.000000)" in _commands(fake, SECONDARY)[-1]
    assert fake.wait_still(1.0)
    time.sleep(0.1)
    fake.recorder.assert_still_since(mark)


def test_after_the_latch_nothing_moves_and_connect_is_refused(fake: FakeUrController, arm) -> None:
    arm._stop_and_latch()
    mark = fake.recorder.mark()
    assert arm.move_joints(TARGET) is False
    assert arm.move_to_pose((0.3, 0.0, 0.3)) is False
    assert arm.move_to_home() is False
    assert arm.power_on_and_release() is False
    arm.disconnect()
    fake.recorder.assert_still_since(mark)
    assert arm.connect() is False


def test_disconnect_sends_a_stop_and_closes(fake: FakeUrController, arm) -> None:
    arm.disconnect()
    _wait_for_stop(fake)
    assert _commands(fake, SECONDARY)[-1].startswith("def monorobot_stop():")
    assert arm.is_connected() is False
    arm.disconnect()
    arm.emergency_stop()


def test_a_program_ended_by_someone_else_is_not_a_success(fake: FakeUrController, arm) -> None:
    thread, out = _run(arm.move_joints, [2.0, -1.5708, 0.0, -1.5708, 0.0, 0.0], 0.05)
    time.sleep(0.3)
    client.send_once("127.0.0.1", fake.secondary.port, client.stop_program(2.0))
    thread.join(3.0)
    assert out["result"] is False


def test_a_protective_stop_ends_the_move_with_false(fake: FakeUrController, arm) -> None:
    thread, out = _run(arm.move_joints, [2.0, -1.5708, 0.0, -1.5708, 0.0, 0.0], 0.05)
    time.sleep(0.3)
    fake.protective_stop()
    thread.join(3.0)
    assert out["result"] is False
    with pytest.raises(RuntimeError, match="PROTECTIVE_STOP"):
        arm.move_joints(TARGET)


# ---------------------------------------------------------------------------------------------- watchdog


def test_every_move_starts_with_the_makers_watchdog_and_marks_itself(fake: FakeUrController, arm) -> None:
    assert arm.move_joints(TARGET, 1.0) is True
    lines = _commands(fake, SECONDARY)[-1].splitlines()
    assert lines[1].strip() == f'rtde_set_watchdog("input_int_register_24", {1 / client.WATCHDOG_S:.6f}, "stop")'
    token = arm._token
    assert lines[2].strip() == f"write_output_integer_register(24, {token})"
    assert lines[3].strip().startswith("movej(")
    assert lines[4].strip() == f"write_output_integer_register(24, {-token})"
    assert fake.output_registers[24] == -token
    assert arm.move_joints(TARGET, 1.0) is True
    assert arm._token != token                   # each move its own mark


def test_the_heartbeat_keeps_changing_the_register(fake: FakeUrController, arm) -> None:
    first = fake.heartbeats
    time.sleep(0.3)
    assert fake.heartbeats >= first + 3
    assert fake.last_heartbeat is not None and fake.last_heartbeat > 0


def _start_far(arm) -> tuple[threading.Thread, dict]:
    thread, out = _run(arm.move_joints, FAR, 0.05)
    time.sleep(0.3)
    return thread, out


def test_the_controller_stops_the_arm_when_the_heartbeat_stops(fake: FakeUrController, arm) -> None:
    thread, out = _start_far(arm)
    assert fake.moving
    mark = fake.recorder.mark()
    fake.deaf = True                             # this computer's heartbeat no longer arrives; RTDE still reads
    went = time.monotonic()
    assert fake.wait_still(client.WATCHDOG_S + 1.0)
    assert time.monotonic() - went < client.WATCHDOG_S + 0.5
    assert fake.watchdog_trips == 1
    thread.join(3.0)
    assert out["result"] is False                # the program ended without its end mark
    fake.recorder.assert_still_since(mark)


def test_holding_the_heartbeat_trips_the_watchdog_too(fake: FakeUrController, arm) -> None:
    thread, out = _start_far(arm)
    arm._hold_heartbeat()
    thread.join(3.0)
    assert out["result"] is False and fake.watchdog_trips == 1
    assert fake.wait_still(1.0)
    arm._release_heartbeat()
    assert arm.move_joints(TARGET, 1.0) is True


def test_rtde_going_quiet_stops_the_arm_on_the_open_secondary(fake: FakeUrController, arm,
                                                             caplog: pytest.LogCaptureFixture) -> None:
    thread, out = _start_far(arm)
    fake.silent = True                           # RTDE goes quiet; the secondary still works
    thread.join(3.0)
    assert out["result"] is False
    _wait_for_stop(fake)
    assert _commands(fake, SECONDARY)[-1].startswith("def monorobot_stop():")
    assert fake.wait_still(1.0)
    assert len(fake.secondary.conns) == 1        # the open connection carried it
    assert arm.is_connected() is False
    assert "no RTDE data" in caplog.text
    with pytest.raises(RuntimeError, match="not connected"):
        arm.get_joint_positions()


def test_a_broken_link_sends_the_stop_on_a_new_connection(fake: FakeUrController, arm,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    sent_once: list[str] = []
    real = client.send_once

    def spy(host: str, port: int, program: str) -> None:
        sent_once.append(program)
        real(host, port, program)

    monkeypatch.setattr(client, "send_once", spy)
    thread, out = _start_far(arm)
    fake.cut_cable(secondary_reconnects=True)
    thread.join(3.0)
    assert out["result"] is False
    _wait_for_stop(fake)
    assert sent_once == [client.stop_program(ur.STOP_DECELERATION_RAD_S2)]
    assert len(fake.secondary.conns) == 2
    assert fake.wait_still(1.0)
    assert arm.is_connected() is False


def test_a_cut_cable_leaves_the_stop_to_the_controller_watchdog(fake: FakeUrController, arm,
                                                               caplog: pytest.LogCaptureFixture) -> None:
    thread, out = _start_far(arm)
    went = time.monotonic()
    fake.cut_cable()                             # nothing reaches the controller any more
    assert fake.wait_still(client.WATCHDOG_S + 1.0)
    assert time.monotonic() - went < client.WATCHDOG_S + 0.5
    assert fake.watchdog_trips == 1
    thread.join(3.0)
    assert out["result"] is False
    assert "the stop could not be sent" in caplog.text


# ---------------------------------------------------------------------------------------------- program timing


def _wait_until(test, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while not test():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.002)


def test_a_move_while_the_stop_still_slows_the_arm_is_its_own(fake: FakeUrController, arm) -> None:
    fake.gap_s = fake.start_delay_s = 0.1
    fake.program_stop_decel = 0.5                # the replaced move slows gently, so the stop program has work
    thread, out = _run(arm.move_joints, FAR, 1.0)
    time.sleep(0.4)
    arm.emergency_stop()
    thread.join(3.0)
    assert out["result"] is False
    _wait_until(lambda: fake.runtime_state == 2)  # the stop program plays while it slows the arm
    assert fake.moving
    assert arm.move_joints(TARGET, 1.0) is True
    assert arm.get_joint_positions() == pytest.approx(TARGET, abs=ur.JOINT_TOLERANCE_RAD)


def test_a_program_from_the_teach_pendant_is_not_replaced(fake: FakeUrController, arm,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ur, "IDLE_WAIT_S", 0.3)
    fake.play_foreign()
    mark = fake.recorder.mark()
    with pytest.raises(RuntimeError, match="does not replace it"):
        arm.move_joints(TARGET, 1.0)
    fake.recorder.assert_still_since(mark)


def test_a_move_waits_for_a_program_that_ends_soon(fake: FakeUrController, arm) -> None:
    fake.play_foreign()
    threading.Timer(0.3, fake.stop_foreign).start()
    assert arm.move_joints(TARGET, 1.0) is True


def test_a_program_that_starts_late_is_still_followed(fake: FakeUrController, arm) -> None:
    fake.start_delay_s = 0.6
    assert arm.move_joints(TARGET, 1.0) is True
    assert arm.get_joint_positions() == pytest.approx(TARGET, abs=ur.JOINT_TOLERANCE_RAD)


def test_a_paused_and_resumed_move_ends_true(fake: FakeUrController, arm) -> None:
    thread, out = _run(arm.move_joints, TARGET, 0.1)
    _wait_until(lambda: fake.runtime_state == 2)
    fake.pause()
    time.sleep(0.4)
    assert thread.is_alive()
    fake.resume()
    thread.join(10.0)
    assert out["result"] is True


def test_a_slowed_speed_slider_still_ends_true(fake: FakeUrController, arm) -> None:
    fake.speed_scaling = 0.5
    assert arm.move_joints(TARGET, 1.0) is True


def test_connect_after_a_lost_link_starts_again(fake: FakeUrController, arm) -> None:
    fake.silent = True
    time.sleep(0.8)
    assert arm.is_connected() is False
    fake.silent = False
    assert arm.connect() is True
    assert arm.move_joints(TARGET, 1.0) is True


# ---------------------------------------------------------------------------------------------- power, gripper


def test_power_on_and_release_is_explicit_and_waits_for_running(fake: FakeUrController) -> None:
    fake.robot_mode = 3
    arm = UR5eAdapter(**fake.settings)
    try:
        assert arm.connect() is True
        assert arm.power_on_and_release(timeout_s=5.0) is True
        assert _commands(fake, DASHBOARD)[-2:] == ["power on", "brake release"]
        assert arm.get_robot_mode() == "RUNNING"
        assert arm.power_on_and_release() is True                   # already running: nothing more is sent
        assert _commands(fake, DASHBOARD)[-1] == "brake release"
    finally:
        arm.disconnect()


def test_the_gripper_calls_say_there_is_none(fake: FakeUrController, arm) -> None:
    mark = fake.recorder.mark()
    assert arm.gripper_open() is False
    assert arm.gripper_close() is False
    assert arm.gripper_get_width() == 0.0
    assert fake.recorder.since(mark) == []


def test_building_checks_the_settings_and_opens_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    # Count the driver's own connections, not the process's files: other tests' threads open and close files
    # meanwhile, so a count of /dev/fd moved under this test on a busy machine.
    tried: list[tuple] = []
    real = socket.create_connection

    def recorded(address, *args, **kwargs):
        if address[0].strip() == "192.0.2.1":
            tried.append(address)
        return real(address, *args, **kwargs)

    monkeypatch.setattr(socket, "create_connection", recorded)
    arm = UR5eAdapter(host=" 192.0.2.1 ")
    assert arm.host == "192.0.2.1" and arm.net_port == 29999
    assert (arm.secondary_port, arm.rtde_port, arm.watchdog_register) == (30002, 30004, 24)
    assert tried == []
    with pytest.raises(ValueError, match="host"):
        UR5eAdapter(host="")
    assert arm.is_connected() is False
    arm.emergency_stop()
    arm.disconnect()


def test_every_move_ends_before_the_call_timeout(fake: FakeUrController, arm, monkeypatch: pytest.MonkeyPatch) -> None:
    waits: list[float] = []

    def wait(token: int, stops: int, sent_at: float, deadline: float, there) -> bool:
        waits.append(deadline - sent_at)
        return True

    monkeypatch.setattr(arm, "_wait", wait)
    monkeypatch.setattr(arm, "_send_motion", lambda program, stops: True)
    # The slowest moves a call may ask for, just under MAX_MOVE_S: 1 rad, and 0.1 m.
    start = arm.get_joint_positions()
    goal = [start[0] + 1.0, *start[1:]]
    assert arm.move_joints(goal, (1.0 / 89.0) / UR5eAdapter.MODEL.top_speed_rad_s) is True
    position, _ = arm.get_end_effector_pose()
    assert arm.move_to_pose((position[0], position[1], position[2] - 0.1), None, 0.1 / 89.0) is True
    assert len(waits) == 2 and min(waits) > 80.0
    assert max(waits) <= ur.LONGEST_WAIT_S
    # The wait for an idle arm, a move's poll, its stop and the answer all fit in the call's timeout.
    assert UR5eAdapter.RPC_TIMEOUT_S >= ur.IDLE_WAIT_S + ur.LONGEST_WAIT_S + 20.0

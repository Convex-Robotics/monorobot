"""Unit tests for PepperAdapter, with the NAOqi services mocked (no qi package or robot needed)."""

from __future__ import annotations

import math
import threading
from unittest.mock import MagicMock

import pytest

from monorobot.hal.adapters.softbank_pepper.adapter import (
    ALL_BODY_JOINTS,
    CAMERA_BOTTOM,
    CAMERA_TOP,
    DEFAULT_JOINT_SPEED,
    HAND_JOINTS,
    HEAD_JOINTS,
    JOINT_LIMITS,
    LEFT_ARM_JOINTS,
    LEG_JOINTS,
    MAX_BASE_SPEED_M_S,
    MAX_BASE_YAW_RAD_S,
    RIGHT_ARM_JOINTS,
    TELEMETRY_JOINTS,
    TELEMETRY_LIMITS_HI,
    TELEMETRY_LIMITS_LO,
    PepperAdapter,
    _PepperArmView,
)
from monorobot.hal.base import RobotBase
from monorobot.hal.protocol import TelemetryFrame
from monorobot.hal.safety import RobotCapabilities, SafetyMonitor, SafetyViolation, check_calls


@pytest.fixture
def adapter() -> PepperAdapter:
    return PepperAdapter(ip="192.0.2.1")  # TEST-NET-1, unreachable

@pytest.fixture
def connected_adapter() -> PepperAdapter:
    a = PepperAdapter(ip="192.0.2.1")
    a._connected = True
    a._session = MagicMock()

    motion = MagicMock()
    motion.getAngles.return_value = [0.0] * len(TELEMETRY_JOINTS)
    motion.getPosition.return_value = [0.1, 0.2, 0.3, 0.0, 0.0, 0.0]
    motion.getRobotVelocity.return_value = [0.0, 0.0, 0.0]
    a._motion = motion

    a._posture = MagicMock()
    # goToPosture blocks, so it goes out with _async=True: its future says whether Pepper got there.
    a._posture.goToPosture.return_value = MagicMock(value=MagicMock(return_value=True))
    a._tts = MagicMock()
    a._video = MagicMock()
    a._memory = MagicMock()
    a._memory.getData.return_value = 0.91
    a._autolife = MagicMock()
    a._autolife.getState.return_value = "disabled"
    return a


@pytest.mark.unit
def test_adapter_init_defaults(adapter):
    assert adapter.ip == "192.0.2.1"
    assert adapter.port == 9559
    assert adapter.disable_autolife is True
    assert adapter.is_connected() is False

@pytest.mark.unit
def test_capabilities_has_required_fields():
    caps = PepperAdapter.CAPABILITIES
    assert caps["dof"] == 10
    assert caps["max_reach_m"] > 0
    assert caps["has_gripper"] is True
    assert caps["position_feedback"] is True
    assert caps["max_base_speed_m_s"] == MAX_BASE_SPEED_M_S
    assert caps["max_vyaw_rad_s"] == MAX_BASE_YAW_RAD_S
    assert len(caps["joint_limits_lo"]) == 10
    assert len(caps["joint_limits_hi"]) == 10

@pytest.mark.unit
def test_capabilities_integrate_with_safety_monitor():
    caps = RobotCapabilities.from_dict(PepperAdapter.CAPABILITIES)
    monitor = SafetyMonitor(caps)
    monitor.validate("move_base", {"vx": 0.2, "vy": 0.0, "vyaw": 0.5})

@pytest.mark.unit
def test_safety_rejects_excessive_base_speed():
    caps = RobotCapabilities.from_dict(PepperAdapter.CAPABILITIES)
    monitor = SafetyMonitor(caps)
    with pytest.raises(SafetyViolation, match="[Ss]peed"):
        monitor.validate("move_base", {"vx": 2.0, "vy": 0.0, "vyaw": 0.0})

@pytest.mark.unit
def test_declares_longer_start_and_stop_budgets():
    """wakeUp() on connect and rest() on disconnect outlast the default 30 s and 2 s."""
    assert PepperAdapter.READY_TIMEOUT_S > RobotBase.READY_TIMEOUT_S == 30.0
    assert PepperAdapter.DISCONNECT_TIMEOUT_S > RobotBase.DISCONNECT_TIMEOUT_S == 2.0

@pytest.mark.unit
def test_capabilities_extras_present():
    extras = PepperAdapter.CAPABILITIES["extras"]
    assert extras["robot_model"] == "Pepper 1.8"
    assert extras["speech"] is True
    assert extras["tablet"] is True
    assert extras["wheels"] == 3
    assert "cameras_top_bottom_depth" in extras["sensors"]


@pytest.mark.unit
def test_joint_group_counts():
    assert len(HEAD_JOINTS) == 2
    assert len(LEFT_ARM_JOINTS) == 5
    assert len(RIGHT_ARM_JOINTS) == 5
    assert len(HAND_JOINTS) == 2
    assert len(LEG_JOINTS) == 3
    assert len(ALL_BODY_JOINTS) == 17
    assert len(TELEMETRY_JOINTS) == 10

@pytest.mark.unit
def test_telemetry_joints_are_both_arms():
    assert TELEMETRY_JOINTS == LEFT_ARM_JOINTS + RIGHT_ARM_JOINTS

@pytest.mark.unit
def test_joint_limits_every_joint_covered():
    covered = set(JOINT_LIMITS.keys())
    expected = set(ALL_BODY_JOINTS)
    assert expected.issubset(covered)

@pytest.mark.unit
def test_joint_limits_lo_less_than_hi():
    for name, (lo, hi) in JOINT_LIMITS.items():
        assert lo < hi, f"{name}: lo={lo} >= hi={hi}"

@pytest.mark.unit
def test_telemetry_limits_align_with_joint_names():
    for i, j in enumerate(TELEMETRY_JOINTS):
        assert TELEMETRY_LIMITS_LO[i] == JOINT_LIMITS[j][0]
        assert TELEMETRY_LIMITS_HI[i] == JOINT_LIMITS[j][1]


@pytest.mark.unit
def test_move_joints_calls_setangles(connected_adapter):
    target = [0.5, 0.3, -0.2, -0.5, 0.0]
    assert connected_adapter.move_joints(target) is True
    args = connected_adapter._motion.setAngles.call_args[0]
    assert args[0] == LEFT_ARM_JOINTS
    assert args[2] == DEFAULT_JOINT_SPEED

@pytest.mark.unit
def test_move_joints_clips_to_limits(connected_adapter):
    out_of_range = [100.0, 100.0, 100.0, 100.0, 100.0]
    assert connected_adapter.move_joints(out_of_range) is True
    clipped = connected_adapter._motion.setAngles.call_args[0][1]
    for i, j in enumerate(LEFT_ARM_JOINTS):
        assert clipped[i] == pytest.approx(JOINT_LIMITS[j][1], abs=1e-6)

@pytest.mark.unit
def test_move_joints_wrong_count_returns_false(connected_adapter):
    assert connected_adapter.move_joints([0.0, 0.0]) is False
    connected_adapter._motion.setAngles.assert_not_called()


@pytest.mark.unit
def test_move_base_calls_motion_move(connected_adapter):
    connected_adapter.move_base(0.2, 0.0, 0.3)
    connected_adapter._motion.move.assert_called_once_with(0.2, 0.0, 0.3)

@pytest.mark.unit
def test_move_base_clips_linear_speed(connected_adapter):
    connected_adapter.move_base(10.0, 10.0, 0.0)
    connected_adapter._motion.move.assert_called_once_with(
        MAX_BASE_SPEED_M_S, MAX_BASE_SPEED_M_S, 0.0
    )

@pytest.mark.unit
def test_configured_joint_speed_used_as_default():
    a = PepperAdapter(ip="192.0.2.1", joint_speed=0.7)
    a._connected = True
    a._session = MagicMock()
    a._motion = MagicMock()
    a.move_joints([0.0] * 5)
    args = a._motion.setAngles.call_args[0]
    assert args[2] == pytest.approx(0.7)

@pytest.mark.unit
def test_per_call_speed_overrides_default():
    a = PepperAdapter(ip="192.0.2.1", joint_speed=0.2)
    a._connected = True
    a._session = MagicMock()
    a._motion = MagicMock()
    a.move_joints([0.0] * 5, speed=0.9)
    args = a._motion.setAngles.call_args[0]
    assert args[2] == pytest.approx(0.9)

@pytest.mark.unit
def test_configured_linear_cap_lowers_clip():
    a = PepperAdapter(ip="192.0.2.1", max_linear_speed_m_s=0.1)
    a._connected = True
    a._session = MagicMock()
    a._motion = MagicMock()
    a.move_base(1.0, 0.0, 0.0)
    a._motion.move.assert_called_once_with(0.1, 0.0, 0.0)

@pytest.mark.unit
def test_configured_speeds_clamped_to_hardware_limits():
    a = PepperAdapter(
        ip="192.0.2.1",
        max_linear_speed_m_s=99.0,
        max_yaw_speed_rad_s=99.0,
    )
    assert a.max_linear_speed_m_s == MAX_BASE_SPEED_M_S
    assert a.max_yaw_speed_rad_s == MAX_BASE_YAW_RAD_S

@pytest.mark.unit
def test_move_base_clips_yaw_speed(connected_adapter):
    connected_adapter.move_base(0.0, 0.0, 99.0)
    connected_adapter._motion.move.assert_called_once_with(0.0, 0.0, MAX_BASE_YAW_RAD_S)

@pytest.mark.unit
def test_stop_base_calls_stopmove(connected_adapter):
    connected_adapter.stop_base()
    connected_adapter._motion.stopMove.assert_called_once()

@pytest.mark.unit
def test_navigate_to_calls_moveto(connected_adapter):
    """moveTo() blocks in NAOqi, so it is sent with ``_async=True`` and then waited for."""
    assert connected_adapter.navigate_to(0.5, 0.0, 0.0) is True
    connected_adapter._motion.moveTo.assert_called_once_with(0.5, 0.0, 0.0, _async=True)


@pytest.mark.unit
def test_move_to_home_calls_standinit(connected_adapter):
    assert connected_adapter.move_to_home() is True
    connected_adapter._posture.goToPosture.assert_called_once_with("StandInit", 0.5, _async=True)


@pytest.mark.unit
def test_gripper_open_calls_openhand(connected_adapter):
    assert connected_adapter.gripper_open() is True
    connected_adapter._motion.openHand.assert_called_once_with("LHand", _async=True)

@pytest.mark.unit
def test_gripper_close_calls_closehand(connected_adapter):
    assert connected_adapter.gripper_close() is True
    connected_adapter._motion.closeHand.assert_called_once_with("LHand", _async=True)

@pytest.mark.unit
def test_gripper_get_width_reads_lhand(connected_adapter):
    connected_adapter._motion.getAngles.return_value = [0.75]
    assert connected_adapter.gripper_get_width() == pytest.approx(0.75)


@pytest.mark.unit
def test_emergency_stop_kills_all_motion(connected_adapter):
    connected_adapter.emergency_stop()
    connected_adapter._motion.stopMove.assert_called_once()
    connected_adapter._motion.killAll.assert_called_once()
    connected_adapter._motion.setStiffnesses.assert_called_with("Body", 0.0)

@pytest.mark.unit
def test_emergency_stop_from_another_thread_ends_navigate_to(connected_adapter):
    """stopMove() ends a blocking moveTo() early, as NAOqi does."""
    moving = threading.Event()
    move_stopped = threading.Event()

    def move_to(x: float, y: float, theta: float, _async: bool = False):
        from tests.fake_qi import FakeFuture

        moving.set()
        return FakeFuture(done=move_stopped)

    connected_adapter._motion.moveTo.side_effect = move_to
    connected_adapter._motion.stopMove.side_effect = move_stopped.set
    outcome: dict[str, bool] = {}
    walker = threading.Thread(
        target=lambda: outcome.update(result=connected_adapter.navigate_to(2.0, 0.0, 0.0)),
        daemon=True,
    )
    walker.start()
    assert moving.wait(1.0)

    connected_adapter.emergency_stop()
    walker.join(timeout=1.0)

    assert not walker.is_alive()
    assert outcome["result"] is False

@pytest.mark.unit
def test_disconnect_calls_rest(connected_adapter):
    connected_adapter.disconnect()
    connected_adapter._motion.rest.assert_called_once()
    assert connected_adapter.is_connected() is False


@pytest.mark.unit
def test_get_telemetry_returns_frame(connected_adapter):
    frame = connected_adapter.get_telemetry()
    assert isinstance(frame, TelemetryFrame)
    assert frame.robot == "softbank_pepper"
    assert len(frame.joints) == 10
    assert len(frame.pose) == 7
    assert 0.0 <= frame.gripper <= 1.0
    assert frame.base_velocity is not None

@pytest.mark.unit
def test_get_telemetry_gripper_inversion(connected_adapter):
    """Telemetry gripper = 1 - LHand (TelemetryFrame: closed=1; NAOqi: open=1)."""
    connected_adapter._motion.getAngles.side_effect = [
        [0.0] * 10,
        [0.8],
    ]
    frame = connected_adapter.get_telemetry()
    assert frame.gripper == pytest.approx(0.2, abs=1e-6)

@pytest.mark.unit
def test_get_telemetry_is_moving_true_when_base_moves(connected_adapter):
    connected_adapter._motion.getRobotVelocity.return_value = [0.1, 0.0, 0.0]
    frame = connected_adapter.get_telemetry()
    assert frame.is_moving is True

@pytest.mark.unit
def test_get_telemetry_is_moving_false_when_still(connected_adapter):
    connected_adapter._motion.getRobotVelocity.return_value = [0.0, 0.0, 0.0]
    frame = connected_adapter.get_telemetry()
    assert frame.is_moving is False

@pytest.mark.unit
def test_get_joint_positions_returns_ten(connected_adapter):
    connected_adapter._motion.getAngles.return_value = list(range(10))
    joints = connected_adapter.get_joint_positions()
    assert joints == list(range(10))


@pytest.mark.unit
def test_say_calls_tts(connected_adapter):
    assert connected_adapter.say("hello") is True
    connected_adapter._tts.say.assert_called_once_with("hello")

@pytest.mark.unit
def test_get_battery_reads_memory(connected_adapter):
    assert connected_adapter.get_battery() == pytest.approx(0.91)
    connected_adapter._memory.getData.assert_called_once_with(
        "Device/SubDeviceList/Battery/Charge/Sensor/Value"
    )

@pytest.mark.unit
def test_capture_image_returns_numpy(connected_adapter):
    import numpy as np
    h, w = 240, 320
    fake_image = (b"\x00" * (h * w * 3))
    connected_adapter._video.subscribeCamera.return_value = "sub_id"
    connected_adapter._video.getImageRemote.return_value = [w, h, 0, 0, 0, 0, fake_image]
    arr = connected_adapter.capture_image(camera=CAMERA_TOP)
    assert arr is not None
    assert arr.shape == (h, w, 3)
    assert arr.dtype == np.uint8
    connected_adapter._video.unsubscribe.assert_called_once_with("sub_id")

@pytest.mark.unit
def test_capture_image_bottom_camera_passes_id(connected_adapter):
    connected_adapter._video.subscribeCamera.return_value = "sub_id"
    connected_adapter._video.getImageRemote.return_value = None
    connected_adapter.capture_image(camera=CAMERA_BOTTOM)
    args = connected_adapter._video.subscribeCamera.call_args[0]
    assert args[1] == CAMERA_BOTTOM


@pytest.mark.unit
def test_move_base_raises_if_not_connected(adapter):
    with pytest.raises(RuntimeError, match="not connected: call connect\\(\\) first"):
        adapter.move_base(0.1, 0.0, 0.0)

@pytest.mark.unit
def test_move_joints_raises_if_not_connected(adapter):
    with pytest.raises(RuntimeError, match="not connected"):
        adapter.move_joints([0.0] * 5)

@pytest.mark.unit
def test_say_raises_if_not_connected(adapter):
    with pytest.raises(RuntimeError, match="not connected"):
        adapter.say("hello")

@pytest.mark.unit
def test_emergency_stop_raises_if_not_connected(adapter):
    with pytest.raises(RuntimeError, match="not connected"):
        adapter.emergency_stop()

@pytest.mark.unit
def test_capture_image_raises_if_not_connected(adapter):
    with pytest.raises(RuntimeError, match="not connected"):
        adapter.capture_image()

@pytest.mark.unit
def test_get_battery_raises_if_not_connected(adapter):
    with pytest.raises(RuntimeError, match="not connected"):
        adapter.get_battery()


@pytest.mark.unit
def test_get_left_arm_returns_view(connected_adapter):
    view = connected_adapter.get_left_arm()
    assert isinstance(view, _PepperArmView)
    assert view._side == "left"
    assert view._joints == LEFT_ARM_JOINTS
    assert view._hand == "LHand"

@pytest.mark.unit
def test_get_right_arm_returns_view(connected_adapter):
    view = connected_adapter.get_right_arm()
    assert isinstance(view, _PepperArmView)
    assert view._side == "right"
    assert view._joints == RIGHT_ARM_JOINTS
    assert view._hand == "RHand"

@pytest.mark.unit
def test_right_arm_move_joints_uses_right_joints(connected_adapter):
    view = connected_adapter.get_right_arm()
    view.move_joints([0.0] * 5)
    args = connected_adapter._motion.setAngles.call_args[0]
    assert args[0] == RIGHT_ARM_JOINTS

@pytest.mark.unit
def test_right_arm_gripper_opens_rhand(connected_adapter):
    connected_adapter.get_right_arm().gripper_open()
    connected_adapter._motion.openHand.assert_called_once_with("RHand", _async=True)

@pytest.mark.unit
def test_left_arm_gripper_opens_lhand(connected_adapter):
    connected_adapter.get_left_arm().gripper_open()
    connected_adapter._motion.openHand.assert_called_once_with("LHand", _async=True)


class _Naoqi:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import sys

        from tests.fake_qi import fake_qi_module

        self.calls: list[tuple] = []
        self.before: dict = {}
        self.answers: dict = {}
        monkeypatch.setitem(sys.modules, "qi", fake_qi_module(self.calls.append, before=self.before,
                                                              answers=self.answers))
        self.adapter = PepperAdapter(ip="192.0.2.1")
        assert self.adapter.connect()

    def methods(self, since: int = 0) -> list[str]:
        return [method for _service, method, _args, _kwargs in self.calls[since:]]

    def after_the_last_stop(self) -> list[tuple]:
        stops = [at for at, call in enumerate(self.calls) if call[1:3] == ("setStiffnesses", ("Body", 0.0))]
        assert stops, "no stop reached Pepper"
        return self.calls[stops[-1] + 1:]


@pytest.fixture
def naoqi(monkeypatch: pytest.MonkeyPatch) -> _Naoqi:
    return _Naoqi(monkeypatch)


def _moves(calls: list[tuple]) -> list[tuple]:
    from tests.fake_qi import moves_or_stiffens

    return [call for call in calls if moves_or_stiffens(call)]


@pytest.mark.unit
def test_disconnect_after_an_emergency_stop_moves_nothing(naoqi: _Naoqi) -> None:
    """rest() after a stop would stiffen Pepper again and move it into its rest posture."""
    naoqi.adapter.move_base(0.2, 0.0, 0.0)
    naoqi.adapter.emergency_stop()
    stopped = len(naoqi.calls)
    # The motion first, then the words: a stop also silences Pepper.
    assert naoqi.methods(stopped - 4) == ["stopMove", "killAll", "setStiffnesses", "stopAll"]
    naoqi.adapter.disconnect()
    assert _moves(naoqi.after_the_last_stop()) == []
    assert "rest" not in naoqi.methods()
    assert naoqi.adapter.is_connected() is False


@pytest.mark.unit
def test_a_normal_disconnect_still_goes_to_rest(naoqi: _Naoqi) -> None:
    connected = len(naoqi.calls)
    naoqi.adapter.disconnect()
    assert [call[:2] for call in _moves(naoqi.calls[connected:])] == [("ALMotion", "rest")]
    assert naoqi.adapter.is_connected() is False


@pytest.mark.unit
def test_a_stop_during_the_move_to_rest_ends_it_and_nothing_follows(naoqi: _Naoqi) -> None:
    resting = threading.Event()
    rested = threading.Event()

    def rest(*_args, **kwargs):
        resting.set()
        if kwargs.get("_async"):
            from tests.fake_qi import FakeFuture

            return FakeFuture(done=rested)
        rested.wait(10.0)
        return None

    naoqi.answers["rest"] = rest
    closing = threading.Thread(target=naoqi.adapter.disconnect, daemon=True)
    closing.start()
    assert resting.wait(5.0)
    naoqi.adapter.emergency_stop()      # killAll() ends the move to rest on a real Pepper
    rested.set()
    closing.join(5.0)
    assert not closing.is_alive()
    assert naoqi.methods().count("rest") == 1
    assert _moves(naoqi.after_the_last_stop()) == []


@pytest.mark.unit
def test_a_stop_that_comes_as_rest_goes_out_is_sent_again_after_it(naoqi: _Naoqi) -> None:
    naoqi.before["rest"] = naoqi.adapter.emergency_stop
    naoqi.adapter.disconnect()
    assert naoqi.methods().count("rest") == 1
    assert naoqi.methods().index("rest") < len(naoqi.calls) - 3
    assert _moves(naoqi.after_the_last_stop()) == []


@pytest.mark.unit
def test_wake_up_after_a_stop_stiffens_pepper_and_the_end_rests_again(naoqi: _Naoqi) -> None:
    naoqi.adapter.emergency_stop()
    woken = len(naoqi.calls)
    assert naoqi.adapter.wake_up() is True
    assert _moves(naoqi.calls[woken:]) == [("ALMotion", "wakeUp", (), {"_async": True}),
                                           ("ALMotion", "setStiffnesses", ("Body", 1.0), {})]
    naoqi.adapter.disconnect()
    assert naoqi.methods()[-1] == "rest"


@pytest.mark.unit
def test_a_stop_during_wake_up_keeps_pepper_stopped(naoqi: _Naoqi) -> None:
    naoqi.adapter.emergency_stop()
    naoqi.answers["wakeUp"] = lambda *_args, **_kwargs: naoqi.adapter.emergency_stop()
    assert naoqi.adapter.wake_up() is False
    naoqi.adapter.disconnect()
    assert _moves(naoqi.after_the_last_stop()) == []
    assert "rest" not in naoqi.methods()


@pytest.mark.unit
def test_a_new_connect_after_a_stop_ends_at_rest_again(naoqi: _Naoqi) -> None:
    naoqi.adapter.emergency_stop()
    naoqi.adapter.disconnect()
    assert "rest" not in naoqi.methods()
    assert naoqi.adapter.connect()
    naoqi.adapter.disconnect()
    assert naoqi.methods()[-1] == "rest"


@pytest.mark.unit
def test_pepper_reads_its_telemetry_ten_times_a_second() -> None:
    """Each reading is four NAOqi calls over Wi-Fi: 10 a second, not the default 60."""
    from monorobot.hal.base import RobotBase

    assert PepperAdapter.TELEMETRY_HZ == 10.0
    assert RobotBase.TELEMETRY_HZ == 60.0


MOTION_CALLS = [
    pytest.param("wake_up", [], id="wake_up"),
    pytest.param("navigate_to", [1.0, 0.0, 0.0], id="navigate_to"),
    pytest.param("move_to_home", [], id="move_to_home"),
    pytest.param("move_joints", [[0.0, 0.1, 0.0, -0.1, 0.0]], id="move_joints"),
    pytest.param("move_to_pose", [[0.2, 0.1, 0.1]], id="move_to_pose"),
    pytest.param("gripper_open", [], id="gripper_open"),
    pytest.param("gripper_close", [], id="gripper_close"),
    pytest.param("move_base", [0.2, 0.0, 0.0], id="move_base"),
]


@pytest.mark.unit
@pytest.mark.parametrize(("method", "args"), MOTION_CALLS)
def test_a_call_past_the_drivers_latch_check_when_a_stop_comes_sends_nothing(
    naoqi: _Naoqi, method: str, args: list,
) -> None:
    from monorobot.hal.rpc_protocol import Request, decode_response
    from monorobot.hal.subprocess_entry import RpcServer

    server = RpcServer(adapter=naoqi.adapter, robot_name="softbank_pepper", cmd_port=None, tel_port=None, tel_hz=10.0)
    try:
        server._running = True
        handle = server._handle_request

        def stop_lands_now(req: Request) -> bytes:
            server.latched = True                     # the receive loop, as the Stop arrives
            with server._stops_lock:
                server._stops_received += 1
            server._dispatch("stop_and_latch", [], {})  # the stop worker
            return handle(req)

        server._handle_request = stop_lands_now  # type: ignore[method-assign]
        server._ordered_requests.put((b"app", Request(id=1, method=method, args=args, kwargs={}),
                                      server._stops_received))
        server._ordered_requests.put(None)
        server._worker_loop(server._ordered_requests)
        reply = decode_response(server._replies.get_nowait()[1])
        assert reply.ok and not reply.result
        server._dispatch("disconnect", [], {})
    finally:
        server._teardown_sockets()
    assert _moves(naoqi.after_the_last_stop()) == []
    assert "rest" not in naoqi.methods()


@pytest.mark.unit
@pytest.mark.parametrize(("method", "args"), MOTION_CALLS)
def test_a_stop_that_lands_as_a_command_goes_out_is_sent_once_more(naoqi: _Naoqi, method: str, args: list) -> None:
    naoqi.adapter.disconnect = lambda: None
    sends = {"wake_up": "wakeUp", "navigate_to": "moveTo", "move_to_home": "goToPosture",
             "move_joints": "setAngles", "move_to_pose": "setPositions", "gripper_open": "openHand",
             "gripper_close": "closeHand", "move_base": "move"}
    naoqi.before[sends[method]] = naoqi.adapter._stop_and_latch
    called = len(naoqi.calls)
    assert not getattr(naoqi.adapter, method)(*args)
    assert naoqi.methods(called).count(sends[method]) == 1
    assert _moves(naoqi.after_the_last_stop()) == []


@pytest.mark.unit
def test_once_latched_nothing_moves_pepper_again(naoqi: _Naoqi) -> None:
    naoqi.adapter._stop_and_latch()
    stopped = len(naoqi.calls)
    assert naoqi.adapter.wake_up() is False
    assert naoqi.adapter.move_to_home() is False
    assert naoqi.adapter.navigate_to(1.0, 0.0, 0.0) is False
    naoqi.adapter.move_base(0.2, 0.0, 0.0)
    assert naoqi.calls[stopped:] == []
    naoqi.adapter.disconnect()
    # The close drops stiffness once more, in case something stiffened Pepper since (goToPosture may wake it).
    assert naoqi.calls[stopped:] == [("ALMotion", "setStiffnesses", ("Body", 0.0), {})]
    assert naoqi.adapter.connect() is False
    assert _moves(naoqi.calls[stopped:]) == []


@pytest.mark.unit
def test_the_sdk_latches_an_in_process_pepper_with_its_own_latch(naoqi: _Naoqi) -> None:
    from monorobot.sdk.app import _latch_one

    _latch_one(naoqi.adapter)
    stopped = len(naoqi.calls)
    assert naoqi.adapter.move_joints([0.0, 0.1, 0.0, -0.1, 0.0]) is False
    assert naoqi.calls[stopped:] == []


@pytest.mark.unit
def test_a_stop_during_the_move_to_rest_is_sent_once_more_when_it_ends(naoqi: _Naoqi) -> None:
    from tests.fake_qi import FakeFuture

    resting, rested = threading.Event(), threading.Event()
    naoqi.answers["rest"] = lambda *_args, **_kwargs: (resting.set(), FakeFuture(done=rested))[1]
    closing = threading.Thread(target=naoqi.adapter.disconnect, daemon=True)
    closing.start()
    assert resting.wait(5.0)
    naoqi.adapter.emergency_stop()
    rested.set()
    closing.join(5.0)
    assert not closing.is_alive()
    after_rest = naoqi.methods(naoqi.methods().index("rest"))
    assert after_rest.count("killAll") == 2                 # the stop's, then once more as the move ended
    assert _moves(naoqi.after_the_last_stop()) == []


@pytest.mark.unit
def test_a_wake_up_that_fails_with_no_stop_drops_stiffness_again(naoqi: _Naoqi) -> None:
    def refuse(*_args, **_kwargs):
        raise RuntimeError("ALMotion::wakeUp: robot is fallen")

    naoqi.adapter.emergency_stop()
    naoqi.answers["wakeUp"] = refuse
    woken = len(naoqi.calls)
    assert naoqi.adapter.wake_up() is False
    assert naoqi.calls[woken:][-1] == ("ALMotion", "setStiffnesses", ("Body", 0.0), {})
    naoqi.adapter.disconnect()
    assert "rest" not in naoqi.methods()


# --- speech, gestures, people, touch and eyes, on fake_qi


def _service_calls(naoqi: _Naoqi, service: str, since: int = 0) -> list[tuple]:
    return [(method, args, kwargs) for name, method, args, kwargs in naoqi.calls[since:] if name == service]


def _speaking(naoqi: _Naoqi, service: str = "ALTextToSpeech") -> threading.Event:
    """Sentences that last until the returned event is set; stopAll() sets it, as NAOqi's stops the sentence."""
    from tests.fake_qi import FakeFuture

    said = threading.Event()
    naoqi.answers["say"] = lambda *_args, **_kwargs: FakeFuture(done=said)
    naoqi.answers["stopAll"] = lambda *_args, **_kwargs: said.set()
    return said


@pytest.mark.unit
def test_say_returns_at_once_and_is_speaking_follows_it(naoqi: _Naoqi) -> None:
    import time

    said = _speaking(naoqi)
    started = time.monotonic()
    assert naoqi.adapter.say("Hello, I am Pepper.", wait=False) is True
    assert time.monotonic() - started < 0.1
    assert naoqi.adapter.is_speaking()
    assert _service_calls(naoqi, "ALTextToSpeech")[-1] == ("say", ("Hello, I am Pepper.",), {"_async": True})
    said.set()
    assert not naoqi.adapter.is_speaking()


@pytest.mark.unit
def test_say_with_a_language_and_tags_taken_out(naoqi: _Naoqi) -> None:
    long = "a" * 600
    naoqi.adapter.say("hi ^run(animations/x) \\\\rspd=200\\\\ there", language="French", wait=False)
    naoqi.adapter.say(long, wait=False)
    calls = _service_calls(naoqi, "ALTextToSpeech")
    assert calls[-2] == ("say", ("hi run(animations/x) rspd=200 there", "French"), {"_async": True})
    assert calls[-1][1] == ("a" * 500,)
    assert naoqi.adapter.say("^^\\\\", wait=False) is False


@pytest.mark.unit
def test_animated_speech_and_a_gesture_go_through_the_motion_latch(naoqi: _Naoqi) -> None:
    from monorobot.hal.adapters.softbank_pepper.adapter import GESTURES

    assert naoqi.adapter.say("Welcome!", animated=True, wait=False) is True
    assert naoqi.adapter.say("Hello!", gesture="hello", wait=False) is True
    calls = _service_calls(naoqi, "ALAnimatedSpeech")
    assert calls[0] == ("say", ("Welcome!", {"bodyLanguageMode": "contextual"}), {"_async": True})
    assert calls[1] == ("say", ("^startTag(hello) Hello!", {"bodyLanguageMode": "contextual"}), {"_async": True})
    with pytest.raises(ValueError, match="not a gesture"):
        naoqi.adapter.say("hi", gesture="dab", wait=False)
    assert set(GESTURES) == {"hello", "yes", "no", "explain", "you", "me", "here", "there", "think", "show",
                             "happy", "bow"}
    assert all(tag == name for name, tag in GESTURES.items())
    naoqi.adapter._stop_and_latch()
    stopped = len(naoqi.calls)
    assert naoqi.adapter.say("one more", animated=True, wait=False) is False
    assert naoqi.adapter.say("and plain words", wait=False) is False            # a stopped Pepper says nothing more
    assert naoqi.calls[stopped:] == []


@pytest.mark.unit
def test_a_new_sentence_stops_the_one_being_said(naoqi: _Naoqi) -> None:
    _speaking(naoqi)
    naoqi.adapter.say("first", wait=False)
    before = len(naoqi.calls)
    naoqi.adapter.say("second", wait=False)
    assert [m for m, _a, _k in _service_calls(naoqi, "ALTextToSpeech", before)] == ["stopAll", "say"]


@pytest.mark.unit
def test_get_touch_answers_while_a_sentence_plays_and_a_head_touch_then_stop_speech_ends_it(naoqi: _Naoqi) -> None:
    import time

    said = _speaking(naoqi)
    naoqi.answers["getStatus"] = lambda *_a, **_k: [["Head/Touch/Front", True, []], ["RHand/Touch/Back", False, []],
                                                    ["Bumper/Back", True, []], ["Something/Else", True, []]]
    naoqi.adapter.say("A long answer about the lab and its opening hours.", wait=False)
    touch = naoqi.adapter.get_touch()
    assert touch == {"head_front": True, "head_middle": False, "head_rear": False, "hand_left": False,
                     "hand_right": False, "bumper_back": True}
    assert naoqi.adapter.is_speaking()
    touched = time.monotonic()
    naoqi.adapter.stop_speech()
    while naoqi.adapter.is_speaking() and time.monotonic() - touched < 1.0:
        time.sleep(0.005)
    assert not naoqi.adapter.is_speaking() and said.is_set()
    assert time.monotonic() - touched < 0.2


@pytest.mark.unit
def test_stop_speech_cancels_animated_speech(naoqi: _Naoqi) -> None:
    from tests.fake_qi import FakeFuture

    future = FakeFuture(done=threading.Event())
    naoqi.answers["say"] = lambda *_a, **_k: future
    naoqi.adapter.say("Hello there", animated=True, wait=False)
    assert naoqi.adapter.is_speaking()
    naoqi.adapter.stop_speech()
    assert future.cancelled and not naoqi.adapter.is_speaking()


@pytest.mark.unit
@pytest.mark.parametrize("stop", ["emergency_stop", "_stop_and_latch"])
def test_every_stop_silences_pepper_ends_the_gesture_and_the_tracking(naoqi: _Naoqi, stop: str) -> None:
    from tests.fake_qi import FakeFuture

    gesture = FakeFuture(done=threading.Event())
    speech = FakeFuture(done=threading.Event())
    naoqi.answers["runTag"] = lambda *_a, **_k: gesture
    naoqi.answers["say"] = lambda *_a, **_k: speech
    assert naoqi.adapter.track_face(True)
    assert naoqi.adapter.run_animation("think")
    assert naoqi.adapter.say("Let me think.", animated=True, wait=False)
    before = len(naoqi.calls)
    getattr(naoqi.adapter, stop)()
    after = naoqi.calls[before:]
    methods = [(service, method) for service, method, _a, _k in after]
    assert methods.index(("ALMotion", "setStiffnesses")) < methods.index(("ALTextToSpeech", "stopAll"))
    assert ("ALTracker", "stopTracker") in methods and ("ALTracker", "unregisterAllTargets") in methods
    assert gesture.cancelled and speech.cancelled
    assert not naoqi.adapter.is_speaking()


@pytest.mark.unit
def test_gestures_head_and_breathing(naoqi: _Naoqi) -> None:
    assert naoqi.adapter.run_animation("bow")
    assert _service_calls(naoqi, "ALAnimationPlayer")[-1] == ("runTag", ("bow",), {"_async": True})
    with pytest.raises(ValueError):
        naoqi.adapter.run_animation("moonwalk")
    assert naoqi.adapter.move_head(5.0, -3.0, speed=0.9)
    method, args, _ = _service_calls(naoqi, "ALMotion")[-1]
    assert method == "setAngles" and args[0] == ["HeadYaw", "HeadPitch"]
    assert args[1] == [JOINT_LIMITS["HeadYaw"][1], JOINT_LIMITS["HeadPitch"][0]] and args[2] == 0.3
    naoqi.adapter.move_head(0.0, 0.0, speed=0.0)
    assert _service_calls(naoqi, "ALMotion")[-1][1][2] == 0.05
    assert naoqi.adapter.set_breathing(True) and naoqi.adapter.set_breathing(False)
    assert _service_calls(naoqi, "ALMotion")[-2:] == [("setBreathEnabled", ("Body", True), {}),
                                                     ("setBreathEnabled", ("Body", False), {})]


@pytest.mark.unit
def test_track_face_uses_the_head_only(naoqi: _Naoqi) -> None:
    assert naoqi.adapter.track_face(True, face_width_m=0.12)
    assert _service_calls(naoqi, "ALTracker") == [("registerTarget", ("Face", 0.12), {}),
                                                  ("setMode", ("Head",), {}), ("track", ("Face",), {})]
    assert naoqi.adapter.track_face(False)
    assert [m for m, _a, _k in _service_calls(naoqi, "ALTracker")][-2:] == ["stopTracker", "unregisterAllTargets"]


@pytest.mark.unit
def test_the_moving_methods_are_refused_once_latched_and_the_after_latch_ones_still_run(naoqi: _Naoqi) -> None:
    naoqi.adapter.track_face(True)
    naoqi.adapter.watch_people(True)
    naoqi.adapter._stop_and_latch()
    stopped = len(naoqi.calls)
    assert naoqi.adapter.run_animation("hello") is False
    assert naoqi.adapter.track_face(True) is False
    assert naoqi.adapter.move_head(0.2, 0.0) is False
    assert naoqi.adapter.set_breathing(True) is False
    assert _moves(naoqi.calls[stopped:]) == []
    assert [c for c in naoqi.calls[stopped:] if c[1] in ("runTag", "track", "registerTarget", "setAngles",
                                                          "setBreathEnabled")] == []
    naoqi.adapter.stop_speech()
    naoqi.adapter.stop_tracking()
    naoqi.adapter.stop_watching()
    assert naoqi.adapter.set_eyes("red")
    ran = [(s, m) for s, m, _a, _k in naoqi.calls[stopped:]]
    assert ("ALTextToSpeech", "stopAll") in ran and ("ALTracker", "stopTracker") in ran
    assert ("ALPeoplePerception", "unsubscribe") in ran and ("ALLeds", "fadeRGB") in ran


@pytest.mark.unit
def test_a_latched_driver_runs_only_the_after_latch_methods_among_the_new_ones() -> None:
    from monorobot.hal.rpc_protocol import AFTER_LATCH_METHODS
    from monorobot.hal.subprocess_entry import _runs_after_latch

    assert AFTER_LATCH_METHODS == {"stop_speech", "stop_tracking", "stop_watching", "set_eyes"}
    for method in AFTER_LATCH_METHODS | {"is_speaking", "get_people", "get_touch"}:
        assert _runs_after_latch(method), method
    for method in ("say", "run_animation", "track_face", "move_head", "set_breathing", "watch_people"):
        assert not _runs_after_latch(method), method


@pytest.mark.unit
def test_watching_people_and_reading_them_nearest_first(naoqi: _Naoqi) -> None:
    memory = {
        "PeoplePerception/PeopleList": [17, 4, 9],
        "EngagementZones/PeopleInZone1": [4],
        "PeoplePerception/Person/17/Distance": 2.4, "PeoplePerception/Person/17/AnglesYawPitch": [0.3, -0.1],
        "PeoplePerception/Person/17/IsLookingAtRobot": 0,
        "PeoplePerception/Person/4/Distance": 0.9, "PeoplePerception/Person/4/AnglesYawPitch": [-0.2, 0.05],
        "PeoplePerception/Person/4/IsLookingAtRobot": 1,
    }

    def get_data(key, *_a, **_k):
        if key not in memory:
            raise RuntimeError(f"ALMemory: no {key}")                        # person 9 just left
        return memory[key]

    naoqi.answers["getData"] = get_data
    assert naoqi.adapter.watch_people(True)
    for name in ("ALPeoplePerception", "ALEngagementZones", "ALGazeAnalysis"):
        assert ("subscribe", ("monorobot",), {}) in _service_calls(naoqi, name)
    assert ("setFirstLimitDistance", (1.2,), {}) in _service_calls(naoqi, "ALEngagementZones")
    assert naoqi.adapter.get_people() == [
        {"id": 4, "distance_m": 0.9, "yaw_rad": -0.2, "pitch_rad": 0.05, "looking": True, "in_zone1": True},
        {"id": 17, "distance_m": 2.4, "yaw_rad": 0.3, "pitch_rad": -0.1, "looking": False, "in_zone1": False},
    ]
    assert naoqi.adapter.watch_people(False)
    for name in ("ALPeoplePerception", "ALEngagementZones", "ALGazeAnalysis"):
        assert ("unsubscribe", ("monorobot",), {}) in _service_calls(naoqi, name)
    assert not [c for c in _moves(naoqi.calls) if c[0] in ("ALPeoplePerception", "ALEngagementZones",
                                                           "ALGazeAnalysis")]


@pytest.mark.unit
def test_eyes_take_only_the_listed_colours(naoqi: _Naoqi) -> None:
    from monorobot.hal.adapters.softbank_pepper.adapter import EYE_COLORS

    assert set(EYE_COLORS) == {"off", "white", "blue", "green", "yellow", "orange", "red", "purple"}
    assert naoqi.adapter.set_eyes("blue", duration_s=0.5)
    method, args, kwargs = _service_calls(naoqi, "ALLeds")[-1]
    assert (method, args[0], args[1:4], args[4], kwargs) == ("fadeRGB", "FaceLeds", EYE_COLORS["blue"], 0.5,
                                                             {"_async": True})
    with pytest.raises(ValueError, match="not an eye colour"):
        naoqi.adapter.set_eyes("pink")


@pytest.mark.unit
def test_a_missing_service_names_itself_and_pepper_still_connects(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    from monorobot.hal.adapters.softbank_pepper.adapter import PepperServiceMissing
    from tests.fake_qi import FakeSession, fake_qi_module

    calls: list[tuple] = []
    module = fake_qi_module(calls.append)
    plain = module.Session

    def session():
        made = plain()
        service = made.service

        def only_some(name: str):
            if name in ("ALTracker", "ALTouch", "ALAnimatedSpeech"):
                raise RuntimeError(f"Cannot find service '{name}' in index")
            return service(name)

        made.service = only_some
        return made

    module.Session = session
    monkeypatch.setitem(sys.modules, "qi", module)
    adapter = PepperAdapter(ip="192.0.2.1")
    assert adapter.connect()
    assert isinstance(adapter._session, FakeSession)
    for call in (
        lambda: adapter.track_face(True),
        adapter.get_touch,
        lambda: adapter.say("hi", animated=True, wait=False),
    ):
        with pytest.raises(PepperServiceMissing) as caught:
            call()
        assert caught.value.service in str(caught.value)
    assert issubclass(PepperServiceMissing, RuntimeError)
    adapter.stop_tracking()                     # never started: nothing to stop
    adapter.emergency_stop()                     # and a stop still silences what there is
    assert adapter.say("plain words still work", wait=False) is True


@pytest.mark.unit
def test_say_by_default_waits_for_the_sentence_as_it_always_did(naoqi: _Naoqi) -> None:
    assert naoqi.adapter.say("Hello, I am Pepper.") is True
    assert _service_calls(naoqi, "ALTextToSpeech")[-1] == ("say", ("Hello, I am Pepper.",), {})
    naoqi.adapter.say("Bonjour", language="French")
    assert _service_calls(naoqi, "ALTextToSpeech")[-1] == ("say", ("Bonjour", "French"), {})
    assert not naoqi.adapter.is_speaking()


@pytest.mark.unit
def test_an_animated_sentence_that_waits_ends_when_pepper_is_stopped(naoqi: _Naoqi) -> None:
    import time

    said = _speaking(naoqi)
    threading.Timer(0.2, naoqi.adapter._stop_and_latch).start()
    started = time.monotonic()
    assert naoqi.adapter.say("A long welcome.", animated=True) is True
    assert time.monotonic() - started < 1.5
    assert said.is_set()


# ---------------------------------------------------------------------------------------------- each arm's limits

ONE_DEGREE = math.radians(1.0)
# The middle of each arm's range.
_LEFT_MIDDLE = [sum(JOINT_LIMITS[j]) / 2 for j in LEFT_ARM_JOINTS]
_RIGHT_MIDDLE = [sum(JOINT_LIMITS[j]) / 2 for j in RIGHT_ARM_JOINTS]
# Show and Tell's left-arm poses, in degrees: StandInit and each pose of its wave, present and point gestures.
_SHOW_AND_TELL_POSES_DEG = (
    (89.4, 8.2, -70.4, -29.7, -1.8),
    (60.0, 75.0, -90.0, -40.0, 0.0), (-10.0, 75.0, -90.0, -75.0, 0.0), (-10.0, 75.0, -90.0, -40.0, 0.0),
    (95.0, 20.0, -90.0, -84.0, -80.0),
    (85.0, 36.0, -110.0, -84.0, 0.0),
)


@pytest.mark.unit
def test_capabilities_name_each_arm_and_its_limits():
    caps = PepperAdapter.CAPABILITIES
    assert caps["main_arm"] == "left"
    assert set(caps["arms"]) == {"left", "right"}
    for side, joints in (("left", LEFT_ARM_JOINTS), ("right", RIGHT_ARM_JOINTS)):
        assert caps["arms"][side]["joint_limits_lo"] == [JOINT_LIMITS[j][0] for j in joints]
        assert caps["arms"][side]["joint_limits_hi"] == [JOINT_LIMITS[j][1] for j in joints]
    arms = caps["arms"]
    assert arms["left"]["joint_limits_lo"] + arms["right"]["joint_limits_lo"] == caps["joint_limits_lo"]
    assert arms["left"]["joint_limits_hi"] + arms["right"]["joint_limits_hi"] == caps["joint_limits_hi"]


@pytest.mark.unit
@pytest.mark.parametrize("side", ["left", "right"])
def test_each_arm_view_refuses_one_degree_past_each_of_its_bounds(connected_adapter, side):
    robot = check_calls(connected_adapter)
    view = getattr(robot, f"get_{side}_arm")()
    joints = LEFT_ARM_JOINTS if side == "left" else RIGHT_ARM_JOINTS
    middle = _LEFT_MIDDLE if side == "left" else _RIGHT_MIDDLE
    for i, name in enumerate(joints):
        lo, hi = JOINT_LIMITS[name]
        for past in (lo - ONE_DEGREE, hi + ONE_DEGREE):
            target = list(middle)
            target[i] = past
            with pytest.raises(SafetyViolation, match=f"{side.capitalize()} arm: Joint {i} "):
                view.move_joints(target)
    connected_adapter._motion.setAngles.assert_not_called()
    for i, name in enumerate(joints):
        lo, hi = JOINT_LIMITS[name]
        for inside in (lo + ONE_DEGREE, hi - ONE_DEGREE):
            target = list(middle)
            target[i] = inside
            assert view.move_joints(target) is True
    assert connected_adapter._motion.setAngles.call_count == 2 * len(joints)
    assert all(call.args[0] == joints for call in connected_adapter._motion.setAngles.call_args_list)


@pytest.mark.unit
def test_a_right_arm_move_inside_the_left_arms_range_is_still_refused(connected_adapter):
    """The roll joints mirror each other: a left-arm roll on the right arm is past the right arm's limits."""
    right = check_calls(connected_adapter).get_right_arm()
    with pytest.raises(SafetyViolation, match="Right arm: Joint 1 angle 0.500 rad above upper limit -0.009"):
        right.move_joints([0.0, 0.5, 0.0, 0.5, 0.0])
    with pytest.raises(SafetyViolation, match="Right arm: 10 joint values for an arm of 5 joints"):
        right.move_joints(_LEFT_MIDDLE + _RIGHT_MIDDLE)
    connected_adapter._motion.setAngles.assert_not_called()


@pytest.mark.unit
def test_pepper_own_move_joints_is_checked_against_the_left_arm(connected_adapter):
    robot = check_calls(connected_adapter)
    with pytest.raises(SafetyViolation, match="Left arm: Joint 1 .* below lower limit"):
        robot.move_joints([0.0, -0.5, 0.0, -0.5, 0.0])
    assert robot.move_joints(_LEFT_MIDDLE) is True


@pytest.mark.unit
def test_show_and_tell_gestures_still_pass_the_check(connected_adapter):
    robot = check_calls(connected_adapter)
    for pose in _SHOW_AND_TELL_POSES_DEG:
        assert robot.move_joints([math.radians(v) for v in pose], 0.10) is True
        assert robot.get_left_arm().move_joints([math.radians(v) for v in pose], 0.10) is True
    assert connected_adapter._motion.setAngles.call_count == 2 * len(_SHOW_AND_TELL_POSES_DEG)


@pytest.mark.unit
def test_each_arm_view_checks_its_reach_and_finite_numbers(connected_adapter):
    right = check_calls(connected_adapter).get_right_arm()
    with pytest.raises(SafetyViolation, match="exceeds max reach"):
        right.move_to_pose((0.7, 0.0, 0.1))
    with pytest.raises(SafetyViolation, match="not a finite number"):
        right.move_joints([float("nan"), -0.5, 0.0, 0.5, 0.0])
    connected_adapter._motion.setPositions.assert_not_called()
    connected_adapter._motion.setAngles.assert_not_called()
    assert right.move_to_pose((0.2, -0.1, 0.1)) is True

"""``Robot`` gripper commands through real HAL dispatch and safety checks, without sockets or hardware."""

from types import SimpleNamespace

import numpy as np
import pytest

from monorobot.hal.adapters.i2rt_yam_pro import YAMProFollowerAdapter
from monorobot.hal.adapters.i2rt_yam_pro.common import YAM_PRO_JOINT_LIMITS
from monorobot.hal.protocol import Command
from monorobot.hal.safety import RobotCapabilities, SafetyMonitor
from monorobot.hal.server import HALServer
from monorobot.sdk.robot import GripperClient, Robot

pytestmark = pytest.mark.unit

class DispatchSocket:
    """Replace transport only; retain client serialization and HAL checks."""

    def __init__(self, adapter, capabilities):
        self.commands = []
        self.server = HALServer.__new__(HALServer)
        self.server.adapter = adapter
        self.server.safety_monitor = SafetyMonitor(capabilities)

    def send_json(self, raw):
        command = Command(**raw)
        self.commands.append(command)
        self.response = self.server._dispatch(command)

    def recv_json(self):
        return self.response.model_dump()

    def setsockopt(self, option, value):
        pass

def client_for(adapter, capabilities):
    # Never construct real ZMQ resources or invoke adapter.connect().
    client = Robot.__new__(Robot)
    client._timeout_ms = 5000
    client._socket = DispatchSocket(adapter, capabilities)
    client.gripper = GripperClient(client)
    return client

@pytest.mark.parametrize("kwargs", [{}, {"force": None}])
def test_gripper_default_omits_force_and_preserves_adapter_default(kwargs):
    received = []

    def close(force=10.0):
        received.append(force)
        return True

    client = client_for(SimpleNamespace(gripper_close=close), RobotCapabilities())
    client.gripper.close(**kwargs)
    assert client._socket.commands[-1].params == {}
    assert received == [10.0]

def test_gripper_explicit_force_survives_dispatch_and_safety_checks():
    received = []
    adapter = SimpleNamespace(gripper_close=lambda force: received.append(force))
    client = client_for(adapter, RobotCapabilities(max_gripper_force_n=20.0))
    client.gripper.close(force=12.5)
    assert client._socket.commands[-1].params == {"force": 12.5}
    assert received == [12.5]
    with pytest.raises(RuntimeError, match="Gripper force 21.0N exceeds"):
        client.gripper.close(force=21.0)
    assert received == [12.5], "unsafe force must not reach the adapter"

@pytest.fixture
def yam_client():
    # The real follower gripper method on a fake SDK: no SDK import, bus or controller.
    position = np.array([0.2, 1.0, 1.0, 0.2, 0.0, 0.0, 0.6])
    commands = []
    follower = YAMProFollowerAdapter(channel="fake-yam")
    follower._robot = SimpleNamespace(
        motor_chain=SimpleNamespace(running=True),
        _joint_limits=YAM_PRO_JOINT_LIMITS + np.array([-0.15, 0.15]),
        get_joint_pos=lambda: position.copy(),
        command_joint_pos=lambda target: commands.append(target.copy()),
    )
    follower._connected = True
    caps = RobotCapabilities.from_dict(follower.CAPABILITIES)
    return client_for(follower, caps), commands, position

def test_gripper_default_closes_yam_without_requesting_unsupported_force(yam_client):
    client, commands, position = yam_client
    client.gripper.close()
    assert len(commands) == 1
    assert commands[0][:6] == pytest.approx(position[:6])
    assert commands[0][6] == 0.0
    assert position[6] == 0.6, "a command must not overwrite measured feedback"

@pytest.mark.parametrize(
    ("force", "error"),
    [(5.0, "Per-command YAM gripper force"), (51.0, "51.0N exceeds limit 50.0N")],
)
def test_gripper_explicit_yam_force_is_rejected_without_sending(yam_client, force, error):
    client, commands, _ = yam_client
    with pytest.raises(RuntimeError, match=error):
        client.gripper.close(force=force)
    assert commands == []

def test_gripper_yam_default_respects_lower_configured_force_limit(yam_client):
    client, commands, _ = yam_client
    client._socket.server.safety_monitor.caps.max_gripper_force_n = 20.0
    with pytest.raises(RuntimeError, match="50.0N exceeds limit 20.0N"):
        client.gripper.close()
    assert commands == []

def test_the_hal_server_refuses_a_private_method():
    received = []
    adapter = SimpleNamespace(_send=lambda *args, **kwargs: received.append(args) or True, gripper_open=lambda: True)
    server = HALServer.__new__(HALServer)
    server.adapter = adapter
    server.safety_monitor = SafetyMonitor(RobotCapabilities())
    response = server._dispatch(Command(method="_send", params={"teleop": True}))
    assert response.success is False and "Unknown method: _send" in response.error
    assert received == []
    assert server._dispatch(Command(method="gripper_open", params={})).success is True

HEAD_CALLS = ("move_head", "look_at", "set_antennas", "turn_body", "get_head_pose", "wake_up", "sleep")


def test_the_client_s_head_calls_take_the_head_class_s_arguments():
    import inspect

    from monorobot.hal.base import HeadRobot

    for name in HEAD_CALLS:
        client = inspect.signature(getattr(Robot, name)).parameters
        head = inspect.signature(getattr(HeadRobot, name)).parameters
        assert [(p.name, p.default) for p in client.values()] == [(p.name, p.default) for p in head.values()], name


def test_head_calls_reach_a_head_through_hal_dispatch_and_its_checks():
    from tests.robots.fake_head import AWAKE, TinyHead

    head = TinyHead()
    assert head.connect() is True
    client = client_for(head, RobotCapabilities())
    assert client.wake_up() is True
    assert client.move_head(0.1, 0.0, -0.2, duration=0.05) is True
    assert client.set_antennas(0.3, -0.3, duration=0.05) is True
    assert client.turn_body(0.5, duration=0.05) is True
    assert client.look_at(1.0, 0.0, 0.0, duration=0.05) is True
    assert client.get_head_pose() == {**AWAKE, "body_yaw": 0.5, "right_antenna": 0.3, "left_antenna": -0.3}
    sent = len(head.recorder.sent)
    with pytest.raises(RuntimeError, match="yaw 2.000 rad is outside"):
        client.move_head(0.0, 0.0, 2.0)
    with pytest.raises(RuntimeError, match="not a finite number"):
        client.turn_body(float("nan"))
    assert len(head.recorder.sent) == sent
    assert client.sleep() is True


class _PepperLike:
    """A robot that is not a head, with Pepper's own move_head."""

    CAPABILITIES = {"kind": "wheeled_humanoid"}

    def __init__(self):
        self.calls = []

    def move_head(self, yaw_rad: float, pitch_rad: float, *, speed: float = 0.1) -> bool:
        self.calls.append((yaw_rad, pitch_rad, speed))
        return True


def test_a_head_call_on_a_pepper_is_refused_with_a_clear_message():
    import inspect

    from monorobot.hal.adapters.softbank_pepper.adapter import PepperAdapter

    def shape(method):
        return [(p.name, p.kind, p.default) for p in inspect.signature(method).parameters.values()]

    assert shape(_PepperLike.move_head) == shape(PepperAdapter.move_head)
    pepper = _PepperLike()
    client = client_for(pepper, RobotCapabilities())
    with pytest.raises(RuntimeError, match=r"move_head\(roll, pitch, yaw, duration\) is a head call, for heads "
                                           r"only.*its own move_head takes \(yaw_rad"):
        client.move_head(0.0, 0.1, 0.2)
    assert pepper.calls == []
    # Pepper's own call, with its own arguments, still reaches it.
    assert client._call("move_head", yaw_rad=0.1, pitch_rad=0.0) is True
    assert pepper.calls == [(0.1, 0.0, 0.1)]

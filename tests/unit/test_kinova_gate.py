"""The engine's copy of the Kinova Kortex API runs here with protobuf 6.33.5 and talks to a local Kortex stand-in.

Only a real arm can show that it talks to a Gen3.
"""

from __future__ import annotations

import importlib
import sys

import pytest

pytest.importorskip("google.protobuf")

from tests.robots import fake_kortex  # noqa: E402
from tests.robots.record import Recorder  # noqa: E402

pytestmark = pytest.mark.unit

API = "monorobot.hal.adapters.kinova_sdk.kortex_api"
MODULES = [
    "TCPTransport", "UDPTransport", "RouterClient", "SessionManager", "FrameHandler", "NotificationHandler",
    "BitMaskTools", "ITransportClient", "Exceptions.KException", "Exceptions.KClientException",
    "Exceptions.KServerException", "autogen.client_stubs.BaseClientRpc", "autogen.client_stubs.SessionClientRpc",
    "autogen.messages.Base_pb2", "autogen.messages.Common_pb2", "autogen.messages.Errors_pb2",
    "autogen.messages.Frame_pb2", "autogen.messages.ProductConfiguration_pb2", "autogen.messages.Session_pb2",
]


def test_the_pinned_protobuf_is_the_one_here() -> None:
    import google.protobuf

    assert google.protobuf.__version__ == "6.33.5"
    assert sys.version_info >= (3, 12)


@pytest.mark.parametrize("name", MODULES)
def test_each_module_of_the_copy_imports(name: str) -> None:
    importlib.import_module(f"{API}.{name}")


def test_a_base_message_round_trips() -> None:
    from monorobot.hal.adapters.kinova_sdk.kortex_api.autogen.messages import Base_pb2, ProductConfiguration_pb2

    action = Base_pb2.Action(name="reach")
    for i, value in enumerate((0.0, 15.0, 180.0, 230.0, 0.0, 55.0, 90.0)):
        action.reach_joint_angles.joint_angles.joint_angles.add(joint_identifier=i, value=value)
    action.reach_joint_angles.constraint.type = Base_pb2.JOINT_CONSTRAINT_DURATION
    action.reach_joint_angles.constraint.value = 4.5
    data = action.SerializeToString()
    back = Base_pb2.Action.FromString(data)
    assert back == action and back.SerializeToString() == data
    assert back.WhichOneof("action_parameters") == "reach_joint_angles"
    assert [a.value for a in back.reach_joint_angles.joint_angles.joint_angles] == [0, 15, 180, 230, 0, 55, 90]
    assert Base_pb2.ServoingMode.Name(Base_pb2.SINGLE_LEVEL_SERVOING) == "SINGLE_LEVEL_SERVOING"
    assert ProductConfiguration_pb2.ModelId.Value("MODEL_ID_L53") == 1
    assert ProductConfiguration_pb2.ModelId.Value("MODEL_ID_L31") == 2
    assert Base_pb2.NotificationOptions is not None and Base_pb2.Empty is not None


def test_the_generated_modules_name_the_compiler_s_runtime() -> None:
    from pathlib import Path

    from monorobot.hal.adapters import kinova_sdk

    folder = Path(kinova_sdk.__file__).parent / "kortex_api" / "autogen" / "messages"
    for path in sorted(folder.glob("*_pb2.py")):
        text = path.read_text(encoding="utf-8")
        assert "# Protobuf Python Version: 6.33.5" in text, path.name
        assert "serialized_pb=" not in text, path.name


def test_the_maker_s_transport_session_and_a_read_against_the_stand_in() -> None:
    from monorobot.hal.adapters.kinova_sdk.kortex_api.autogen.client_stubs.BaseClientRpc import BaseClient
    from monorobot.hal.adapters.kinova_sdk.kortex_api.autogen.messages import Session_pb2
    from monorobot.hal.adapters.kinova_sdk.kortex_api.RouterClient import RouterClient, RouterClientSendOptions
    from monorobot.hal.adapters.kinova_sdk.kortex_api.SessionManager import SessionManager
    from monorobot.hal.adapters.kinova_sdk.kortex_api.TCPTransport import TCPTransport

    arm = fake_kortex.FakeKortex(Recorder(fake_kortex.moves))
    errors: list[object] = []
    transport = TCPTransport()
    try:
        transport.connect("127.0.0.1", arm.port)
        router = RouterClient(transport, errors.append)
        session = SessionManager(router)
        info = Session_pb2.CreateSessionInfo(username="admin", password="admin", session_inactivity_timeout=10000,
                                             connection_inactivity_timeout=2000)
        options = RouterClientSendOptions()
        options.timeout_ms = 3000
        session.CreateSession(info, options)
        angles = BaseClient(router).GetMeasuredJointAngles(options=options)
        values = [a.value for a in angles.joint_angles]
        assert values == pytest.approx(arm.joints_deg)
        assert [a.joint_identifier for a in angles.joint_angles] == list(range(7))
        session.CloseSession(options)
    finally:
        transport.disconnect()
        arm.stop()
    assert not errors
    names = [s.what for s in arm.recorder.sent]
    assert names[0] == "CreateSession" and "GetMeasuredJointAngles" in names and names[-1] == "CloseSession"
    assert arm.sessions[0].username == "admin" and arm.closed_sessions == 1
    arm.assert_clean()

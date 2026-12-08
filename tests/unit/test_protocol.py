"""Unit tests for the HAL protocol models (Command, Response, TelemetryFrame)."""

import pytest

from monorobot.hal.protocol import Command, Response, TelemetryFrame


@pytest.mark.unit
def test_command_round_trip():
    cmd = Command(method="move_to_pose", params={"position": [0.3, 0.0, 0.1]})
    restored = Command.model_validate_json(cmd.model_dump_json())
    assert restored.method == cmd.method
    assert restored.params == cmd.params
    assert restored.id == cmd.id

@pytest.mark.unit
def test_response_round_trip():
    resp = Response(id="abc", success=True, result={"joints": [0.1, 0.2]})
    restored = Response.model_validate_json(resp.model_dump_json())
    assert restored.success is True
    assert restored.result == {"joints": [0.1, 0.2]}

@pytest.mark.unit
def test_response_error():
    resp = Response(id="abc", success=False, error="SafetyViolation: Z below floor")
    assert resp.success is False
    assert "SafetyViolation" in resp.error

@pytest.mark.unit
def test_telemetry_round_trip():
    frame = TelemetryFrame(
        ts=1741900000.0,
        robot="i2rt_yam_pro_follower",
        joints=[0.1, 0.2, 0.3, 0.0, 0.0, 0.0],
        pose=[0.3, 0.0, 0.2, 0.0, 0.0, 0.0, 1.0],
        gripper=0.5,
        is_moving=False,
    )
    restored = TelemetryFrame.model_validate_json(frame.model_dump_json())
    assert restored.robot == "i2rt_yam_pro_follower"
    assert restored.joints == frame.joints

@pytest.mark.unit
def test_command_auto_id():
    c1 = Command(method="stand")
    c2 = Command(method="stand")
    assert c1.id != c2.id

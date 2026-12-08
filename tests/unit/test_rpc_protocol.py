from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from monorobot.hal.rpc_protocol import (
    PROTOCOL_VERSION,
    Ping,
    Request,
    Response,
    decode_request,
    decode_response,
    decode_telemetry,
    encode_request,
    encode_response,
    encode_telemetry,
)


def test_request_roundtrip_empty_args():
    req = Request(id=1, method="get_joint_positions", args=[], kwargs={})
    decoded = decode_request(encode_request(req))
    assert decoded.id == 1
    assert decoded.method == "get_joint_positions"
    assert decoded.args == []
    assert decoded.kwargs == {}
    assert decoded.version == PROTOCOL_VERSION

def test_request_roundtrip_with_kwargs():
    req = Request(
        id=42, method="move_joints",
        args=[], kwargs={"joints": [0.1, 0.2, 0.3], "speed": 0.5},
    )
    decoded = decode_request(encode_request(req))
    assert decoded.kwargs["joints"] == [0.1, 0.2, 0.3]
    assert decoded.kwargs["speed"] == 0.5

def test_response_ok_roundtrip():
    resp = Response(id=7, ok=True, result=[1.0, 2.0, 3.0])
    decoded = decode_response(encode_response(resp))
    assert decoded.id == 7
    assert decoded.ok is True
    assert decoded.result == [1.0, 2.0, 3.0]
    assert decoded.error is None
    assert decoded.error_type is None

def test_response_error_roundtrip():
    resp = Response(
        id=9, ok=False, result=None,
        error="something broke\ntraceback...",
        error_type="ValueError",
    )
    decoded = decode_response(encode_response(resp))
    assert decoded.ok is False
    assert decoded.error_type == "ValueError"

def test_ping_roundtrip():
    from monorobot.hal.rpc_protocol import _ping_decoder, _ping_encoder
    p = Ping(id=1)
    payload = _ping_encoder.encode(p)
    decoded = _ping_decoder.decode(payload)
    assert decoded.id == 1

def test_encode_numpy_ndarray_in_result():
    arr = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    resp = Response(id=1, ok=True, result=arr)
    decoded = decode_response(encode_response(resp))
    assert decoded.result == [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]

def test_encode_numpy_scalar_in_result():
    resp = Response(id=1, ok=True, result=np.float32(3.14))
    decoded = decode_response(encode_response(resp))
    assert isinstance(decoded.result, float)
    assert decoded.result == pytest.approx(3.14, rel=1e-4)

def test_encode_tuple_in_result():
    resp = Response(id=1, ok=True, result=(1, 2, 3))
    decoded = decode_response(encode_response(resp))
    assert decoded.result == [1, 2, 3]

def test_encode_set_in_result():
    resp = Response(id=1, ok=True, result={"a", "b", "c"})
    decoded = decode_response(encode_response(resp))
    assert isinstance(decoded.result, list)
    assert set(decoded.result) == {"a", "b", "c"}

def test_encode_path_in_result():
    resp = Response(id=1, ok=True, result=Path("/tmp/foo/bar.json"))
    decoded = decode_response(encode_response(resp))
    assert decoded.result == "/tmp/foo/bar.json"

def test_encode_pydantic_model_in_result():
    from monorobot.hal.protocol import TelemetryFrame
    frame = TelemetryFrame(
        ts=123.0, robot="stub",
        joints=[0.1, 0.2], pose=[0, 0, 0, 0, 0, 0, 1],
        gripper=0.5, is_moving=False,
    )
    resp = Response(id=1, ok=True, result=frame)
    decoded = decode_response(encode_response(resp))
    assert decoded.result["robot"] == "stub"
    assert decoded.result["joints"] == [0.1, 0.2]

def test_encode_nested_numpy_in_dict():
    payload = {
        "joints": np.array([0.1, 0.2, 0.3]),
        "gripper": np.float32(0.5),
        "flag": True,
    }
    resp = Response(id=1, ok=True, result=payload)
    decoded = decode_response(encode_response(resp))
    assert decoded.result["joints"] == [
        pytest.approx(0.1), pytest.approx(0.2), pytest.approx(0.3),
    ]
    assert decoded.result["gripper"] == pytest.approx(0.5)
    assert decoded.result["flag"] is True

def test_encode_unsupported_type_raises_actionable_error():
    class Weird:
        pass

    resp = Response(id=1, ok=True, result=Weird())
    with pytest.raises(TypeError, match="Weird"):
        encode_response(resp)

def test_telemetry_roundtrip_dict():
    frame = {
        "ts": 100.5, "robot": "arm_1",
        "joints": [0.0, 0.1, 0.2],
        "pose": [0.3, 0.0, 0.2, 0, 0.707, 0, 0.707],
        "gripper": 0.5, "is_moving": False,
    }
    decoded = decode_telemetry(encode_telemetry(frame))
    assert decoded == frame

def test_telemetry_roundtrip_with_numpy():
    frame = {
        "joints": np.array([0.0, 0.1, 0.2]),
        "ts": 1.0, "robot": "arm", "gripper": 0.0,
        "pose": [0, 0, 0, 0, 0, 0, 1], "is_moving": False,
    }
    decoded = decode_telemetry(encode_telemetry(frame))
    assert decoded["joints"] == [
        pytest.approx(0.0), pytest.approx(0.1), pytest.approx(0.2),
    ]

def test_msgpack_smaller_than_json_for_typical_payload():
    import json

    req = Request(
        id=42, method="move_joints",
        args=[], kwargs={"joints": [0.1234, 0.5678, -0.9012, 1.3456, -0.7890]},
    )
    msgpack_bytes = encode_request(req)
    json_bytes = json.dumps({
        "id": req.id, "method": req.method,
        "args": req.args, "kwargs": req.kwargs,
        "version": req.version,
    }).encode()
    assert len(msgpack_bytes) < len(json_bytes), (
        f"msgpack {len(msgpack_bytes)}B >= json {len(json_bytes)}B — regression?"
    )

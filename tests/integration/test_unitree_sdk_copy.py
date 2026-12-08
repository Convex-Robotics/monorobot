"""The engine's copy of the Unitree SDK on cyclonedds 11.0.1, on DDS domain 77 (never 0, the robots' domain). Only a
real robot can show that it talks to the robot's own DDS."""

from __future__ import annotations

import importlib
import json
import platform
from pathlib import Path

import pytest

pytest.importorskip("cyclonedds")

from tests.robots.fake_unitree import SDK, TEST_DOMAIN, child, read_calls, wait_ready  # noqa: E402

pytestmark = [pytest.mark.integration, pytest.mark.timeout(120)]

COPY = Path(__file__).resolve().parents[2] / "monorobot" / "hal" / "adapters" / "unitree_sdk" / "unitree_sdk2py"
TRACE = Path("/tmp/cdds.LOG")
LOOPBACK = "lo0" if platform.system() == "Darwin" else "lo"


def _modules() -> list[str]:
    names = []
    for path in sorted(COPY.rglob("*.py")):
        parts = list(path.relative_to(COPY).with_suffix("").parts)
        if parts[-1] == "__init__":
            parts.pop()
        names.append(".".join([SDK, *parts]))
    return names


def _trace_stamp() -> float | None:
    return TRACE.stat().st_mtime if TRACE.exists() else None


@pytest.mark.parametrize("module", _modules())
def test_every_copied_module_imports(module: str) -> None:
    importlib.import_module(module)


def test_the_messages_the_drivers_use_are_built() -> None:
    default = importlib.import_module(f"{SDK}.idl.default")
    go = importlib.import_module(f"{SDK}.idl.unitree_go.msg.dds_")
    hg = importlib.import_module(f"{SDK}.idl.unitree_hg.msg.dds_")
    api = importlib.import_module(f"{SDK}.idl.unitree_api.msg.dds_")

    state = default.unitree_go_msg_dds__SportModeState_()
    assert isinstance(state, go.SportModeState_) and list(state.velocity) == [0.0, 0.0, 0.0]
    low = default.unitree_go_msg_dds__LowState_()
    assert isinstance(low, go.LowState_) and len(low.motor_state) == 20
    hg_low = default.unitree_hg_msg_dds__LowState_()
    assert isinstance(hg_low, hg.LowState_) and len(hg_low.motor_state) == 35
    # Built as rpc/client_base.py and rpc/server.py build them. (idl/default.py's own helper for a request is broken
    # upstream: it gives RequestLease_ four arguments. Nothing the drivers use calls it.)
    identity = api.RequestIdentity_(1, 1003)
    header = api.RequestHeader_(identity, api.RequestLease_(0), api.RequestPolicy_(0, False))
    request = api.Request_(header, "{}", [])
    response = api.Response_(api.ResponseHeader_(identity, api.ResponseStatus_(0)), "", [])
    assert isinstance(request, api.Request_) and isinstance(response, api.Response_)
    for message in (state, low, hg_low, request, response):
        # Compared as bytes: uint8 arrays come back as bytes, not lists.
        assert type(message).deserialize(message.serialize()).serialize() == message.serialize()


@pytest.mark.parametrize("form", ["address", "interface"])
def test_a_state_published_in_one_process_is_read_in_another(form: str) -> None:
    address, interface = ("127.0.0.1", None) if form == "address" else (None, LOOPBACK)
    before = _trace_stamp()
    publisher = child(f"publish_sport_state({TEST_DOMAIN}, {address!r}, {interface!r}, 15.0, 0.25)", wait=False)
    try:
        reader = child(f"read_sport_state({TEST_DOMAIN}, {address!r}, {interface!r}, 10.0)", timeout=60.0)
    finally:
        publisher.kill()
        publisher.communicate()
    assert reader.returncode == 0, reader.stderr
    got = json.loads(reader.stdout.strip().splitlines()[-1])
    assert got == {"velocity": [0.25, 0.0, 0.0], "mode": 1}
    assert _trace_stamp() == before, "a trace was written to /tmp/cdds.LOG"


def test_one_rpc_round_trip_through_the_copy_s_own_client_and_server(tmp_path: Path) -> None:
    log = tmp_path / "robot.jsonl"
    robot = child(f"serve_fake_robot({TEST_DOMAIN}, '127.0.0.1', None, 40.0, {str(log)!r})", wait=False)
    try:
        wait_ready(log)
        caller = child(f"rpc_round_trip({TEST_DOMAIN}, '127.0.0.1', 5.0)", timeout=60.0)
    finally:
        robot.kill()
        robot.communicate()
    assert caller.returncode == 0, caller.stderr
    assert json.loads(caller.stdout.strip().splitlines()[-1]) == {"StopMove": 0}
    assert read_calls(log) == ["ready", "StopMove"]

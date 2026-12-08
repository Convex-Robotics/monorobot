"""The shared fake kit of ``tests/robots``: each fake does what the drivers' tests will lean on."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
import types
import urllib.error
import urllib.request

import pytest
import serial

from monorobot.hal.adapters.hf_so101.follower import (
    _URDF_PATH,
    ARM_MOTOR_NAMES,
    JOINT_LIMITS_RAD,
    SO101FollowerAdapter,
)
from tests.robots.fake_can import Frame, fake_can_module
from tests.robots.fake_net import FakeHttpServer, FakeTcpServer
from tests.robots.fake_sdk import Recorded, fake_module, fake_package_dir, install_modules, put_on_child_path
from tests.robots.fake_serial import FakeLink, PtyDevice, patch_serial
from tests.robots.limits import assert_each_limit_is_refused, assert_limits_equal_urdf, read_urdf_limits
from tests.robots.record import Recorder

pytestmark = pytest.mark.unit


def _moves_word(channel: str, what: str, args: tuple, kwargs: dict) -> bool:
    return what.startswith("move")


# ---------------------------------------------------------------------------------------------- the recorder


def test_the_recorder_keeps_order_and_classifies() -> None:
    recorder = Recorder(_moves_word)
    recorder.add("sdk", "connect")
    mark = recorder.mark()
    recorder.add("sdk", "move_to", (1, 2), {"speed": 0.5})
    recorder.add("sdk", "read")
    assert [s.what for s in recorder.since(mark)] == ["move_to", "read"]
    assert [s.what for s in recorder.motion_since(0)] == ["move_to"]
    moved = recorder.motion_since(0)[0]
    assert moved.args == (1, 2) and moved.kwargs == {"speed": 0.5} and moved.channel == "sdk"
    assert recorder.sent[0].at <= moved.at
    recorder.assert_still_since(recorder.mark())
    with pytest.raises(AssertionError, match=r"1 motion command\(s\) were sent:\n  sdk move_to \(1, 2\)"):
        recorder.assert_still_since(mark)


def test_a_sender_may_classify_its_own() -> None:
    recorder = Recorder.still()
    assert recorder.add("serial", "#0P1500", moves=True).moves is True
    assert recorder.add("serial", "Q").moves is False


def test_the_recorder_is_thread_safe() -> None:
    recorder = Recorder(_moves_word)
    threads = [
        threading.Thread(target=lambda n=n: [recorder.add("t", f"move {n} {i}") for i in range(500)])
        for n in range(8)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    sent = recorder.sent
    assert len(sent) == 4000 and len({s.what for s in sent}) == 4000
    for n in range(8):   # each thread's own order is kept
        mine = [int(s.what.split()[2]) for s in sent if s.what.split()[1] == str(n)]
        assert mine == list(range(500))


def test_wait_for_sees_what_comes_later_and_times_out() -> None:
    recorder = Recorder(_moves_word)
    timer = threading.Timer(0.1, lambda: recorder.add("sdk", "move_late"))
    timer.start()
    assert recorder.wait_for(lambda s: s.what == "move_late", timeout=2.0).moves is True
    timer.join()
    started = time.monotonic()
    with pytest.raises(AssertionError, match="nothing matching was sent within 0.1 s"):
        recorder.wait_for(lambda s: s.what == "never", timeout=0.1)
    assert time.monotonic() - started < 1.0


# ---------------------------------------------------------------------------------------------- fake SDKs


def test_recorded_records_then_answers() -> None:
    recorder = Recorder(_moves_word)
    order: list[str] = []
    sdk = Recorded(
        "sdk:arm", recorder,
        answers={"read": lambda *a, **k: ("answer", a, k)},
        before={"move_to": lambda: order.append("before")},
        default=lambda name, args, kwargs: f"default {name}",
    )
    assert sdk.read(1, x=2) == ("answer", (1,), {"x": 2})
    assert sdk.move_to(3) == "default move_to"
    assert order == ["before"]
    assert [(s.channel, s.what, s.args) for s in recorder.sent] == [
        ("sdk:arm", "read", (1,)),
        ("sdk:arm", "move_to", (3,)),
    ]
    with pytest.raises(AttributeError):
        sdk._private  # noqa: B018 - an attribute read is the test


def test_install_modules_is_undone_after_the_test() -> None:
    module = fake_module("fakerobot.sdk.arm", Arm=object)
    with pytest.MonkeyPatch.context() as patch:
        install_modules(patch, {"fakerobot.sdk.arm": module})
        import fakerobot.sdk.arm as imported  # type: ignore[import-not-found]

        assert imported is module and imported.Arm is object
        assert sys.modules["fakerobot.sdk"].arm is module
    assert not {"fakerobot", "fakerobot.sdk", "fakerobot.sdk.arm"} & set(sys.modules)


def test_install_modules_takes_a_parent_given_with_its_child() -> None:
    parent, child = fake_module("fakecan"), fake_module("fakecan.interface")
    with pytest.MonkeyPatch.context() as patch:
        install_modules(patch, {"fakecan.interface": child, "fakecan": parent})
        assert sys.modules["fakecan"] is parent and parent.interface is child
    assert "fakecan" not in sys.modules


def test_a_fake_package_reaches_a_child_process(tmp_path, monkeypatch) -> None:
    root = fake_package_dir(tmp_path, {"fakexarm/__init__.py": "VERSION = '1.0'\n", "fakexarm/wrapper.py": "X = 7\n"})
    put_on_child_path(monkeypatch, root)
    code = "import fakexarm, fakexarm.wrapper; print(fakexarm.VERSION, fakexarm.wrapper.X)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env=os.environ)
    assert out.stdout.split() == ["1.0", "7"]
    assert os.environ["PYTHONPATH"].split(os.pathsep)[0] == str(root)


# ---------------------------------------------------------------------------------------------- serial


def test_a_fake_link_answers_through_pyserial(monkeypatch) -> None:
    recorder = Recorder.still()
    links = patch_serial(monkeypatch, lambda port, baud: FakeLink(
        port, baud, lambda data: data.upper() + b"\n" if data.startswith(b"hi") else None, recorder,
        moves=lambda data: data.startswith(b"#"),
    ))
    port = serial.Serial("/dev/fake", 115200, timeout=1)
    assert links == [port] and port.port == "/dev/fake" and port.baudrate == 115200
    port.write(b"hi there")
    assert port.in_waiting == 9
    assert port.readline() == b"HI THERE\n"
    port.write(b"hi")
    assert port.read(1) == b"H"
    port.reset_input_buffer()
    assert port.read(5) == b""
    port.write(b"#0P1500\r")
    assert [(s.what, s.moves) for s in recorder.sent] == [("hi there", False), ("hi", False), ("#0P1500", True)]
    port.close()
    assert not port.is_open
    with pytest.raises(OSError):
        port.write(b"hi")


class _Shouter(PtyDevice):
    def on_bytes(self, data: bytes) -> bytes | None:
        return data.upper()


def test_a_pty_device_talks_to_real_pyserial() -> None:
    with _Shouter() as device:
        port = serial.Serial(device.path, 115200, timeout=1)
        try:
            port.write(b"ping\n")
            assert port.readline() == b"PING\n"
        finally:
            port.close()
        assert bytes(device.received) == b"ping\n"


# ---------------------------------------------------------------------------------------------- CAN


class _Arm:
    def __init__(self) -> None:
        self.pushing = True

    def on_frame(self, frame: Frame) -> list[Frame]:
        return [Frame(frame.arbitration_id + 1, frame.data[::-1])]

    def periodic(self) -> list[Frame]:
        return [Frame(0x2A1, b"\x01\x02")] if self.pushing else []


def test_the_fake_can_bus_sends_answers_and_pushes() -> None:
    recorder = Recorder.still()
    responder = _Arm()
    can = fake_can_module(responder, recorder, moves=lambda f: f.arbitration_id == 0x155, period_s=0.01)
    assert can.interface.Bus is can.Bus and issubclass(can.CanError, Exception)
    bus = can.interface.Bus(interface="socketcan", channel="can0", bitrate=1_000_000)
    assert (bus.interface, bus.channel, bus.bitrate) == ("socketcan", "can0", 1_000_000)
    responder.pushing = False
    while bus.recv(timeout=0) is not None:     # drop what was pushed before
        pass
    bus.send(can.Message(arbitration_id=0x155, data=[1, 2, 3], is_extended_id=False))
    answer = bus.recv(timeout=1.0)
    assert answer.arbitration_id == 0x156 and bytes(answer.data) == b"\x03\x02\x01"
    assert [(s.channel, s.what, s.args, s.moves) for s in recorder.sent] == [("can", "0x155", (b"\x01\x02\x03",), True)]
    responder.pushing = True
    pushed = bus.recv(timeout=1.0)
    assert pushed.arbitration_id == 0x2A1 and bytes(pushed.data) == b"\x01\x02"
    bus.send(can.Message(arbitration_id=0x100, data=b""))
    assert recorder.sent[-1].moves is False
    bus.shutdown()
    assert bus.recv(timeout=0.05) is None
    with pytest.raises(can.CanError):
        bus.send(can.Message(arbitration_id=0x155, data=b""))


# ---------------------------------------------------------------------------------------------- network


def test_the_fake_tcp_server_answers_line_by_line() -> None:
    recorder = Recorder.still()

    def answer(data: bytes, conn) -> None:
        conn.send(b"ok " + data)

    with FakeTcpServer(answer, lines=True, recorder=recorder, channel="tcp:29999") as server:
        with socket.create_connection(("127.0.0.1", server.port), timeout=2.0) as client:
            client.sendall(b"robotmode\npower on\n")
            got = b""
            while got.count(b"\n") < 2:
                got += client.recv(1024)
    assert got == b"ok robotmode\nok power on\n"
    assert [(s.channel, s.what) for s in recorder.sent] == [("tcp:29999", "robotmode"), ("tcp:29999", "power on")]


def test_the_fake_tcp_server_hands_over_raw_reads() -> None:
    seen: list[bytes] = []
    with FakeTcpServer(lambda data, conn: seen.append(data)) as server:
        with socket.create_connection(("127.0.0.1", server.port), timeout=2.0) as client:
            client.sendall(b"\x00\x01no line")
            deadline = time.monotonic() + 2.0
            while not seen and time.monotonic() < deadline:
                time.sleep(0.01)
    assert b"".join(seen) == b"\x00\x01no line"


def test_the_fake_http_server_routes_requests() -> None:
    recorder = Recorder.still()
    routes = {
        ("GET", "/api/state"): lambda query, body: (200, {"pose": query.get("frame")}),
        ("POST", "/api/move"): lambda query, body: (202, {"got": body}),
    }
    with FakeHttpServer(routes, recorder=recorder) as server:
        base = f"http://127.0.0.1:{server.port}"
        with urllib.request.urlopen(f"{base}/api/state?frame=head", timeout=2.0) as reply:
            assert reply.status == 200 and json.load(reply) == {"pose": "head"}
        request = urllib.request.Request(f"{base}/api/move", data=json.dumps({"yaw": 0.1}).encode(),
                                         headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(request, timeout=2.0) as reply:
            assert reply.status == 202 and json.load(reply) == {"got": {"yaw": 0.1}}
        with pytest.raises(urllib.error.HTTPError) as missing:
            urllib.request.urlopen(f"{base}/nowhere", timeout=2.0)
        assert missing.value.code == 404
    assert [(s.what, s.args) for s in recorder.sent] == [
        ("GET /api/state", ({"frame": "head"}, None)),
        ("POST /api/move", ({}, {"yaw": 0.1})),
        ("GET /nowhere", ({}, None)),
    ]


# ---------------------------------------------------------------------------------------------- limits


def test_the_urdf_reader_matches_the_so101_limits() -> None:
    limits = read_urdf_limits(_URDF_PATH)
    assert tuple(limits[name] for name in ARM_MOTOR_NAMES) == JOINT_LIMITS_RAD
    assert "gripper" in limits


def test_the_so101_limits_equal_its_urdf() -> None:
    assert_limits_equal_urdf(SO101FollowerAdapter.CAPABILITIES, _URDF_PATH, ARM_MOTOR_NAMES)
    lo, hi = JOINT_LIMITS_RAD[0]
    assert_limits_equal_urdf(
        {**SO101FollowerAdapter.CAPABILITIES, "joint_limits_lo": [lo + 0.1, *SO101FollowerAdapter.CAPABILITIES[
            "joint_limits_lo"][1:]]},
        _URDF_PATH, ARM_MOTOR_NAMES, tighter={"shoulder_pan": (lo + 0.1, hi)},
    )
    with pytest.raises(AssertionError, match="lower limits differ"):
        assert_limits_equal_urdf(SO101FollowerAdapter.CAPABILITIES, _URDF_PATH, ARM_MOTOR_NAMES,
                                 tighter={"shoulder_pan": (lo + 0.1, hi)})
    with pytest.raises(AssertionError, match="no limits for"):
        assert_limits_equal_urdf(SO101FollowerAdapter.CAPABILITIES, _URDF_PATH, ["shoulder_pan", "nose"])


def test_each_so101_limit_is_refused_one_degree_past() -> None:
    assert_each_limit_is_refused(SO101FollowerAdapter, [0.0] * 5)


def test_the_refusal_check_wants_a_middle_inside_every_limit() -> None:
    from monorobot.hal.safety import SafetyViolation

    arm = type("Arm", (), {"CAPABILITIES": {"dof": 2, "joint_limits_lo": [-1.0, -1.0], "joint_limits_hi": [1.0, 1.0]}})
    with pytest.raises(SafetyViolation, match="Joint 1"):
        assert_each_limit_is_refused(arm, [0.0, 2.0])
    with pytest.raises(AssertionError, match="one middle value per limited joint"):
        assert_each_limit_is_refused(arm, [0.0])


def test_kit_modules_import_no_robot_sdk() -> None:
    code = (
        "import sys, tests.robots.fake_can, tests.robots.fake_net, tests.robots.fake_sdk, tests.robots.fake_serial, "
        "tests.robots.limits, tests.robots.record; "
        "print(sorted(m for m in ('can', 'qi', 'lerobot', 'xarm') if m in sys.modules))"
    )
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=root)
    assert out.stdout.strip() == "[]"


def test_fake_module_holds_its_attributes() -> None:
    module = fake_module("thing", a=1)
    assert isinstance(module, types.ModuleType) and module.__name__ == "thing" and module.a == 1

"""Stand-ins for a Unitree robot: fakes of the engine's SDK copy in this process, and a fake robot on loopback DDS.

The loopback tests use DDS domain 77, never 0, the robots' domain.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests.robots.fake_sdk import Recorded, fake_module, install_modules
from tests.robots.record import Recorder

SDK = "monorobot.hal.adapters.unitree_sdk.unitree_sdk2py"
REPO = Path(__file__).resolve().parents[2]
TEST_DOMAIN = 77

RC_OK = 0
RC_API_TIMEOUT = 3104

STOPS = frozenset({"Damp", "StopMove"})
MOTION = frozenset({
    "Move", "StandUp", "StandDown", "RecoveryStand", "BalanceStand", "Euler", "SwitchGait", "Sit", "RiseSit",
    "Hello", "Stretch", "Heart", "Dance1", "Dance2", "Scrape", "Content", "FrontFlip", "BackFlip", "LeftFlip",
    "FrontJump", "FrontPounce", "HandStand", "WalkUpright", "CrossStep", "FreeBound", "FreeJump", "FreeAvoid",
    "Pose", "ClassicWalk", "StaticWalk", "TrotRun", "FreeWalk", "EconomicGait", "SpeedLevel", "SwitchJoystick",
})


def moves(channel: str, what: str, args: tuple, kwargs: dict) -> bool:
    if channel.startswith("dds:"):
        return channel in ("dds:rt/lowcmd", "dds:rt/user_lowcmd")
    return channel == "sdk:sport" and what in MOTION


class FakeUnitree:
    def __init__(self, recorder: Recorder | None = None, *, joints: int = 12, wheels: int = 0) -> None:
        self.recorder = recorder or Recorder(moves)
        self.codes: dict[str, int] = {}
        self.hang: set[str] = set()
        self.released = threading.Event()
        self.init_ok = True
        self.silent = False                      # publish no state at all
        self.coasts = False                      # StopMove leaves the reported speed as it was
        self.inits: list[dict[str, Any]] = []
        self.timeouts: list[float] = []
        self.image: tuple[int, Any] = (3203, None)
        self._handlers: dict[str, Callable[[Any], None]] = {}
        self._lock = threading.Lock()
        self.sport_state = SimpleNamespace(
            velocity=[0.0, 0.0, 0.0], yaw_speed=0.0, imu_state=SimpleNamespace(rpy=[0.01, -0.02, 0.3]),
            progress=0.0, mode=1, body_height=0.32,
        )
        self.low_state = SimpleNamespace(
            motor_state=[SimpleNamespace(q=0.0, dq=0.0) for _ in range(20)],
            bms_state=SimpleNamespace(soc=87),
        )
        self.joints = joints
        self.wheels = wheels


    def set_speed(self, vx: float, vy: float = 0.0, vyaw: float = 0.0) -> None:
        self.sport_state.velocity = [float(vx), float(vy), 0.0]
        self.sport_state.yaw_speed = float(vyaw)

    def set_joints(self, values: list[float]) -> None:
        for i, value in enumerate(values):
            self.low_state.motor_state[i].q = float(value)

    def publish(self) -> None:
        """The real robot publishes its state at 500 Hz."""
        if self.silent:
            return
        with self._lock:
            handlers = dict(self._handlers)
        for topic, handler in handlers.items():
            if topic == "rt/sportmodestate":
                handler(self.sport_state)
            elif topic == "rt/lowstate":
                handler(self.low_state)

    def release(self) -> None:
        self.released.set()

    def sent(self, channel: str = "sdk:sport") -> list[str]:
        return [s.what for s in self.recorder.sent if s.channel == channel and s.what not in ("Init", "SetTimeout")]

    def answer(self, name: str, args: tuple) -> Any:
        if name == "SetTimeout":
            self.timeouts.append(float(args[0]))
            return None
        if name == "Init":
            return None
        if name in self.hang:
            self.released.wait(10.0)
            return RC_API_TIMEOUT
        if name == "Move":
            self.set_speed(*args)
        elif name == "StopMove" and not self.coasts:
            self.set_speed(0.0)
        elif name == "Damp":
            self.set_speed(0.0)
        return self.codes.get(name, RC_OK)


    def modules(self) -> dict[str, Any]:
        fake = self

        class ChannelFactory:
            def Init(self, id: int, networkInterface: str | None = None, qos: Any = None,
                     networkAddress: str | None = None) -> bool:
                fake.inits.append({"id": id, "interface": networkInterface, "address": networkAddress})
                return fake.init_ok

        def ChannelFactoryInitialize(id: int = 0, networkInterface: str | None = None) -> None:
            if not ChannelFactory().Init(id, networkInterface):
                raise Exception("channel factory init error.")

        class ChannelSubscriber:
            def __init__(self, name: str, type: Any) -> None:
                self.name = name

            def Init(self, handler: Callable[[Any], None] | None = None, queueLen: int = 0) -> None:
                if handler is not None:
                    with fake._lock:
                        fake._handlers[self.name] = handler
                    fake.publish()

            def Close(self) -> None:
                with fake._lock:
                    fake._handlers.pop(self.name, None)

            def Read(self, timeout: float | None = None) -> Any:
                return fake.sport_state if self.name == "rt/sportmodestate" else fake.low_state

        class ChannelPublisher:
            def __init__(self, name: str, type: Any) -> None:
                self.name = name

            def Init(self) -> None:
                pass

            def Write(self, sample: Any, timeout: float | None = None) -> bool:
                fake.recorder.add(f"dds:{self.name}", "Write", (sample,))
                return True

        def client(channel: str) -> Callable[..., Recorded]:
            def make(*args: Any, **kwargs: Any) -> Recorded:
                return Recorded(channel, fake.recorder, default=lambda name, a, k: fake.answer(name, a),
                                answers={"GetImageSample": lambda: fake.image} if channel == "sdk:video" else None)
            return make

        class SportModeState_:
            pass

        class LowState_:
            pass

        return {
            f"{SDK}.core.channel": fake_module(
                f"{SDK}.core.channel", ChannelFactory=ChannelFactory, ChannelFactoryInitialize=ChannelFactoryInitialize,
                ChannelSubscriber=ChannelSubscriber, ChannelPublisher=ChannelPublisher),
            f"{SDK}.go2.sport.sport_client": fake_module(f"{SDK}.go2.sport.sport_client",
                                                         SportClient=client("sdk:sport")),
            f"{SDK}.go2.video.video_client": fake_module(f"{SDK}.go2.video.video_client",
                                                         VideoClient=client("sdk:video")),
            f"{SDK}.idl.unitree_go.msg.dds_": fake_module(f"{SDK}.idl.unitree_go.msg.dds_",
                                                          SportModeState_=SportModeState_, LowState_=LowState_),
        }

    def install(self, monkeypatch: pytest.MonkeyPatch) -> FakeUnitree:
        install_modules(monkeypatch, self.modules())
        return self


def quick_connect(monkeypatch: pytest.MonkeyPatch) -> None:
    from monorobot.hal.adapters.unitree_go2 import adapter

    monkeypatch.setattr(adapter, "DISCOVERY_WAIT_S", 0.0)
    monkeypatch.setattr(adapter, "STATE_WAIT_S", 0.2)


# Everything below runs in a child process: the copy's DDS factory is one per process.


def child(call: str, *, timeout: float = 30.0, env: Mapping[str, str] | None = None,
          wait: bool = True) -> subprocess.Popen[str] | subprocess.CompletedProcess[str]:
    code = f"from tests.robots import fake_unitree as f; f.{call}"
    full_env = {**os.environ, **(env or {}), "PYTHONPATH": str(REPO)}
    args = [sys.executable, "-c", code]
    if wait:
        return subprocess.run(args, cwd=REPO, env=full_env, capture_output=True, text=True, timeout=timeout)
    return subprocess.Popen(args, cwd=REPO, env=full_env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def start_dds(domain: int, address: str | None = None, interface: str | None = None) -> None:
    from monorobot.hal.adapters.unitree_sdk.unitree_sdk2py.core.channel import ChannelFactory

    if not ChannelFactory().Init(domain, interface, networkAddress=address):
        raise RuntimeError(f"DDS did not start on domain {domain}")


def publish_sport_state(domain: int, address: str | None, interface: str | None, seconds: float,
                        vx: float) -> None:
    from monorobot.hal.adapters.unitree_sdk.unitree_sdk2py.core.channel import ChannelPublisher
    from monorobot.hal.adapters.unitree_sdk.unitree_sdk2py.idl.default import unitree_go_msg_dds__SportModeState_
    from monorobot.hal.adapters.unitree_sdk.unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_

    start_dds(domain, address, interface)
    publisher = ChannelPublisher("rt/sportmodestate", SportModeState_)
    publisher.Init()
    message = unitree_go_msg_dds__SportModeState_()
    message.velocity = [vx, 0.0, 0.0]
    message.mode = 1
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        publisher.Write(message)
        time.sleep(0.02)


def read_sport_state(domain: int, address: str | None, interface: str | None, timeout: float) -> None:
    from monorobot.hal.adapters.unitree_sdk.unitree_sdk2py.core.channel import ChannelSubscriber
    from monorobot.hal.adapters.unitree_sdk.unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_

    start_dds(domain, address, interface)
    subscriber = ChannelSubscriber("rt/sportmodestate", SportModeState_)
    subscriber.Init()
    deadline = time.monotonic() + timeout
    got = None
    while got is None and time.monotonic() < deadline:
        got = subscriber.Read(0.5)
    print(json.dumps(None if got is None else {"velocity": list(got.velocity), "mode": got.mode}), flush=True)


# The sport service's API ids (go2/sport/sport_api.py of the copy), by name.
SPORT_API_IDS = {
    "Damp": 1001, "BalanceStand": 1002, "StopMove": 1003, "StandUp": 1004, "StandDown": 1005,
    "RecoveryStand": 1006, "Euler": 1007, "Move": 1008, "Sit": 1009, "Hello": 1016, "Stretch": 1017,
    "Dance1": 1022, "Dance2": 1023, "Pose": 1028, "Scrape": 1029, "Heart": 1036, "StaticWalk": 1061,
    "TrotRun": 1062, "FreeWalk": 2045, "FreeAvoid": 2048, "ClassicWalk": 2049,
}
SPORT_API_NAMES = {number: name for name, number in SPORT_API_IDS.items()}


def serve_fake_robot(domain: int, address: str | None, interface: str | None, seconds: float, log: str) -> None:
    from monorobot.hal.adapters.unitree_sdk.unitree_sdk2py.core.channel import ChannelPublisher
    from monorobot.hal.adapters.unitree_sdk.unitree_sdk2py.idl.default import (
        unitree_go_msg_dds__LowState_,
        unitree_go_msg_dds__SportModeState_,
    )
    from monorobot.hal.adapters.unitree_sdk.unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_, SportModeState_
    from monorobot.hal.adapters.unitree_sdk.unitree_sdk2py.rpc.server import Server

    start_dds(domain, address, interface)
    state = unitree_go_msg_dds__SportModeState_()
    state.mode = 1
    low = unitree_go_msg_dds__LowState_()
    for i in range(12):
        low.motor_state[i].q = 0.1 * ((i % 3) - 1)
    low.bms_state.soc = 76
    lock = threading.Lock()

    def note(name: str, parameter: str) -> None:
        with open(log, "a", encoding="utf-8") as file:
            file.write(json.dumps({"call": name, "parameter": parameter, "at": time.time()}) + "\n")

    class FakeSport(Server):
        def __init__(self) -> None:
            super().__init__("sport")

        def Init(self) -> None:
            for name, number in SPORT_API_IDS.items():
                self._RegistHandler(number, self._handler(name), False)
            self._SetApiVersion("1.0.0.1")

        def _handler(self, name: str) -> Callable[[str], tuple[int, str]]:
            def handle(parameter: str) -> tuple[int, str]:
                with lock:
                    if name == "Move":
                        p = json.loads(parameter)
                        state.velocity = [float(p["x"]), float(p["y"]), 0.0]
                    elif name in ("StopMove", "Damp"):
                        state.velocity = [0.0, 0.0, 0.0]
                note(name, parameter)
                return 0, ""
            return handle

    server = FakeSport()
    server.Init()
    server.Start(False)
    states = ChannelPublisher("rt/sportmodestate", SportModeState_)
    states.Init()
    lows = ChannelPublisher("rt/lowstate", LowState_)
    lows.Init()
    note("ready", "")
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        with lock:
            states.Write(state)
        lows.Write(low)
        time.sleep(0.02)


def read_calls(log: Path) -> list[str]:
    if not log.exists():
        return []
    return [json.loads(line)["call"] for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]


def wait_ready(log: Path, timeout: float = 20.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if "ready" in read_calls(log):
            return
        time.sleep(0.1)
    raise AssertionError(f"the fake robot did not start within {timeout} s")


def rpc_round_trip(domain: int, address: str | None, timeout: float) -> None:
    from monorobot.hal.adapters.unitree_sdk.unitree_sdk2py.go2.sport.sport_client import SportClient

    start_dds(domain, address, None)
    time.sleep(1.0)
    client = SportClient()
    client.SetTimeout(timeout)
    client.Init()
    print(json.dumps({"StopMove": client.StopMove()}), flush=True)


__all__ = [
    "MOTION", "STOPS", "SDK", "TEST_DOMAIN", "FakeUnitree", "child", "moves", "publish_sport_state",
    "quick_connect", "read_calls", "read_sport_state", "rpc_round_trip", "serve_fake_robot", "wait_ready",
]

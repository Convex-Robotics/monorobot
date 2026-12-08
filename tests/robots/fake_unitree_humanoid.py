"""Stand-ins for a Unitree G1 EDU or R1 EDU: fakes of the engine's SDK copy in this process, and a fake robot on
loopback DDS (domain 77, never 0, the robots' domain).

As in the SDK, an API the client did not register answers 3103.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from tests.robots.fake_sdk import fake_module
from tests.robots.fake_unitree import REPO, SDK, TEST_DOMAIN, FakeUnitree, read_calls, wait_ready
from tests.robots.record import Recorder

RC_OK = 0
RC_NOT_REG = 3103
RC_API_TIMEOUT = 3104
ARM_STATE_TOPIC = "rt/arm/action/state"
RELEASED = {"holding": False, "id": 99, "name": "release_arm"}

# The SDK's helper methods: each throws away the return code, so the driver must never call one.
HELPERS = frozenset({
    "Damp", "Start", "Sit", "StopMove", "HighStand", "LowStand", "Move", "WaveHand", "ShakeHand", "ZeroTorque",
    "BalanceStand", "Squat2StandUp", "Lie2StandUp", "StandUp2Squat", "StandUp2Lie", "Stance",
})
# Calls that change the FSM, the posture or who drives the body: the driver never sends one.
FORBIDDEN = frozenset({"SetFsmId", "SetStandHeight", "SetBalanceMode", "SetSpeedMode", "SwitchToUserCtrl",
                       "SwitchToInternalCtrl"})


def moves(channel: str, what: str, args: tuple, kwargs: dict) -> bool:
    if channel.startswith("dds:"):
        return True
    if what == "SetVelocity":
        return any(float(v) != 0.0 for v in args[:3])
    if what == "_Call":
        return bool(args) and args[0] == 7108
    return what in ("SetTaskId", "ExecuteAction") or what in FORBIDDEN


def limp(channel: str, what: str, args: tuple, kwargs: dict) -> bool:
    if what in ("Damp", "ZeroTorque", "SwitchToUserCtrl"):
        return True
    return what == "SetFsmId" and bool(args) and int(args[0]) in (0, 1)


class FakeUnitreeHumanoid(FakeUnitree):
    def __init__(self, recorder: Recorder | None = None, *, robot: str = "g1", mode_machine: int = 5,
                 fsm_id: int = 500, fsm_mode: int = 0) -> None:
        super().__init__(recorder or Recorder(moves))
        self.robot = robot
        self.fsm_id = fsm_id
        self.fsm_mode = fsm_mode
        self.fsm_code = RC_OK
        self.codes: dict[str, int] = {}
        self.stop_codes: list[int] = []          # each stop's SetVelocity takes the next; 0 when none is left
        self.stop_hangs = False
        self.forbidden: list[str] = []
        self.action_list: Any = []
        self.taught_s: float | None = 0.05       # how long a taught motion plays; None: until stopped
        self.arm_state: dict[str, Any] = dict(RELEASED)
        self.arm_state_silent = False
        self.arm_takes_ids = True
        self.low_state = SimpleNamespace(
            mode_machine=mode_machine,
            imu_state=SimpleNamespace(rpy=[0.01, -0.02, 0.3]),
            motor_state=[SimpleNamespace(q=0.001 * i, dq=0.0) for i in range(35)],
        )

    def publish(self) -> None:
        super().publish()
        self.publish_arm_state()

    def publish_arm_state(self) -> None:
        if self.silent or self.arm_state_silent:
            return
        with self._lock:
            handler = self._handlers.get(ARM_STATE_TOPIC)
        if handler is not None:
            handler(SimpleNamespace(data=json.dumps(self.arm_state)))

    def play_taught(self, name: str) -> None:
        self.arm_state = {"holding": False, "id": 100, "name": name}
        self.publish_arm_state()
        if self.taught_s is not None:
            timer = threading.Timer(self.taught_s, self.end_taught, args=(name,))
            timer.daemon = True
            timer.start()

    def end_taught(self, name: str | None = None) -> None:
        if name is None or self.arm_state.get("name") == name:
            self.arm_state = dict(RELEASED)
            self.publish_arm_state()

    def calls(self, channel: str) -> list[tuple[str, tuple]]:
        return [(s.what, s.args) for s in self.recorder.sent if s.channel == channel]

    def names(self, channel: str) -> list[str]:
        return [what for what, _ in self.calls(channel) if what not in ("Init", "SetTimeout")]

    def wait_stop(self, count: int = 1, timeout: float = 2.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if sum(1 for what, _ in self.calls("sdk:stop") if what == "SetVelocity") >= count:
                return
            time.sleep(0.005)
        raise AssertionError(f"the stop client was not sent {count} SetVelocity within {timeout} s")

    def answer_call(self, channel: str, name: str, args: tuple) -> Any:
        if name in self.hang:
            self.released.wait(10.0)
            return RC_API_TIMEOUT
        if channel == "sdk:stop" and name == "SetVelocity":
            if self.stop_hangs:
                self.released.wait(10.0)
                return RC_API_TIMEOUT
            return self.stop_codes.pop(0) if self.stop_codes else RC_OK
        return self.codes.get(name, RC_OK)

    def install(self, monkeypatch: Any) -> FakeUnitreeHumanoid:
        # The real driver package first, so the fake SDK's parent packages are the real ones.
        import monorobot.hal.adapters.unitree_humanoid.adapter  # noqa: F401

        super().install(monkeypatch)
        return self

    def modules(self) -> dict[str, Any]:
        fake = self

        class _Client:
            SERVICE = "loco"

            def __init__(self) -> None:
                self._timeout = 1.0

            @property
            def channel(self) -> str:
                return f"sdk:{self.SERVICE}" if self._timeout >= 1.0 else \
                    "sdk:stop" if self.SERVICE == "loco" else f"sdk:{self.SERVICE}-stop"

            def _note(self, name: str, *args: Any) -> Any:
                fake.recorder.add(self.channel, name, args)
                return fake.answer_call(self.channel, name, args)

            def SetTimeout(self, timeout: float) -> None:
                self._timeout = float(timeout)
                fake.timeouts.append(float(timeout))
                fake.recorder.add(self.channel, "SetTimeout", (timeout,))

            def Init(self) -> None:
                fake.recorder.add(self.channel, "Init")

            def __getattr__(self, name: str) -> Callable[..., Any]:
                if name in HELPERS:
                    def helper(*args: Any, **kwargs: Any) -> None:
                        fake.forbidden.append(name)
                        fake.recorder.add(self.channel, name, args)
                        raise AssertionError(f"the driver called the SDK helper {name}, which hides its code")
                    return helper
                raise AttributeError(name)

        class _Loco(_Client):
            def _Call(self, api: int, parameter: str) -> tuple[int, str | None]:
                fake.recorder.add(self.channel, "_Call", (api, parameter))
                if api == 7001:
                    return fake.fsm_code, json.dumps({"data": fake.fsm_id}) if fake.fsm_code == 0 else None
                if api == 7002 and fake.robot == "g1":
                    code = fake.codes.get("GetFsmMode", RC_OK)
                    return code, json.dumps({"data": fake.fsm_mode}) if code == 0 else None
                return RC_NOT_REG, None

            def SetVelocity(self, vx: float, vy: float, omega: float, duration: float = 1.0) -> int:
                return self._note("SetVelocity", vx, vy, omega, duration)

            def SetTaskId(self, task_id: float) -> int:
                return self._note("SetTaskId", task_id)

            def SetFsmId(self, fsm_id: int) -> int:
                fake.forbidden.append("SetFsmId")
                return self._note("SetFsmId", fsm_id)

            def SwitchToUserCtrl(self) -> int:
                fake.forbidden.append("SwitchToUserCtrl")
                return self._note("SwitchToUserCtrl")

        class G1Loco(_Loco):
            def GetFsmId(self) -> tuple[int, int | None]:
                fake.recorder.add(self.channel, "GetFsmId")
                return fake.fsm_code, (fake.fsm_id if fake.fsm_code == 0 else None)

            def SetStandHeight(self, height: float) -> int:
                fake.forbidden.append("SetStandHeight")
                return self._note("SetStandHeight", height)

        class R1Loco(_Loco):
            pass

        class G1Arm(_Client):
            SERVICE = "arm"

            def __init__(self) -> None:
                super().__init__()
                self.apis = {7106, 7107}             # what the SDK's Init registers

            def _RegistApi(self, api: int, priority: int) -> None:
                self.apis.add(int(api))

            def _Call(self, api: int, parameter: str) -> tuple[int, str | None]:
                fake.recorder.add(self.channel, "_Call", (api, parameter))
                if api not in self.apis:
                    return RC_NOT_REG, None
                if api == 7107:
                    code = fake.answer_call(self.channel, "GetActionList", ())
                    return code, json.dumps(fake.action_list) if code == 0 else None
                if api == 7108:
                    code = fake.answer_call(self.channel, "ExecuteCustomAction", (parameter,))
                    if code == 0:
                        fake.play_taught(json.loads(parameter)["action_name"])
                    return code, "" if code == 0 else None
                if api == 7113:
                    code = fake.answer_call(self.channel, "StopCustomAction", ())
                    if code == 0:
                        fake.end_taught()
                    return code, "" if code == 0 else None
                return RC_NOT_REG, None

            def ExecuteAction(self, action_id: int) -> int:
                code = self._note("ExecuteAction", action_id)
                if code == 0 and fake.arm_takes_ids:
                    fake.arm_state = dict(RELEASED) if action_id == 99 else \
                        {"holding": True, "id": int(action_id), "name": f"action {action_id}"}
                    fake.publish_arm_state()
                return code

        class LowState_:
            pass

        class String_:
            pass

        return {
            **super().modules(),
            f"{SDK}.g1.loco.g1_loco_client": fake_module(f"{SDK}.g1.loco.g1_loco_client", LocoClient=G1Loco),
            f"{SDK}.g1.arm.g1_arm_action_client": fake_module(f"{SDK}.g1.arm.g1_arm_action_client",
                                                              G1ArmActionClient=G1Arm),
            f"{SDK}.r1.loco.r1_loco_client": fake_module(f"{SDK}.r1.loco.r1_loco_client", LocoClient=R1Loco),
            f"{SDK}.idl.unitree_hg.msg.dds_": fake_module(f"{SDK}.idl.unitree_hg.msg.dds_", LowState_=LowState_),
            f"{SDK}.idl.std_msgs.msg.dds_": fake_module(f"{SDK}.idl.std_msgs.msg.dds_", String_=String_),
        }


def quick(monkeypatch: Any, gesture_s: float = 0.05) -> None:
    from monorobot.hal.adapters.unitree_humanoid import adapter

    monkeypatch.setattr(adapter, "STATE_WAIT_S", 0.2)
    monkeypatch.setattr(adapter, "GESTURE_S", gesture_s)


# Everything below runs in a child process: the copy's DDS factory is one per process.


def child(call: str, *, timeout: float = 30.0, env: Mapping[str, str] | None = None,
          wait: bool = True) -> subprocess.Popen[str] | subprocess.CompletedProcess[str]:
    code = f"from tests.robots import fake_unitree_humanoid as f; f.{call}"
    full_env = {**os.environ, **(env or {}), "PYTHONPATH": str(REPO)}
    args = [sys.executable, "-c", code]
    if wait:
        return subprocess.run(args, cwd=REPO, env=full_env, capture_output=True, text=True, timeout=timeout)
    return subprocess.Popen(args, cwd=REPO, env=full_env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


# The G1 walking service's API ids (g1/loco/g1_loco_api.py of the copy), and the arm action service's.
LOCO_API_NAMES = {7001: "GetFsmId", 7002: "GetFsmMode", 7101: "SetFsmId", 7104: "SetStandHeight",
                  7105: "SetVelocity", 7106: "SetTaskId", 7110: "SwitchToUserCtrl", 7111: "SwitchToInternalCtrl"}
ARM_API_NAMES = {7106: "ExecuteAction", 7107: "GetActionList", 7108: "ExecuteCustomAction",
                 7113: "StopCustomAction"}


def serve_fake_humanoid(domain: int, address: str | None, seconds: float, log: str, mode_machine: int = 5,
                        fsm_id: int = 500, fsm_mode: int = 0, taught: tuple[str, ...] = (),
                        taught_s: float = 0.3) -> None:
    from monorobot.hal.adapters.unitree_sdk.unitree_sdk2py.core.channel import ChannelFactory, ChannelPublisher
    from monorobot.hal.adapters.unitree_sdk.unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_
    from monorobot.hal.adapters.unitree_sdk.unitree_sdk2py.idl.std_msgs.msg.dds_ import String_
    from monorobot.hal.adapters.unitree_sdk.unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
    from monorobot.hal.adapters.unitree_sdk.unitree_sdk2py.rpc.server import Server

    if not ChannelFactory().Init(domain, None, networkAddress=address):
        raise RuntimeError(f"DDS did not start on domain {domain}")
    low = unitree_hg_msg_dds__LowState_()
    low.mode_machine = mode_machine
    for i in range(35):
        low.motor_state[i].q = 0.01 * i
    low.imu_state.rpy = [0.01, -0.02, 0.3]

    arm: dict[str, Any] = {"state": dict(RELEASED), "until": math.inf}
    lock = threading.Lock()

    def note(service: str, name: str, parameter: str) -> None:
        with open(log, "a", encoding="utf-8") as file:
            file.write(json.dumps({"service": service, "call": name, "parameter": parameter, "at": time.time()})
                       + "\n")

    class FakeService(Server):
        def __init__(self, name: str, apis: dict[int, str], version: str) -> None:
            super().__init__(name)
            self._apis = apis
            self._version = version

        def Init(self) -> None:
            for number, name in self._apis.items():
                self._RegistHandler(number, self._handler(name), False)
            self._SetApiVersion(self._version)

        def _handler(self, name: str) -> Callable[[str], tuple[int, str]]:
            def handle(parameter: str) -> tuple[int, str]:
                note(self.GetName(), name, parameter)
                if name == "GetFsmId":
                    return 0, json.dumps({"data": fsm_id})
                if name == "GetFsmMode":
                    return 0, json.dumps({"data": fsm_mode})
                if name == "GetActionList":
                    return 0, json.dumps(list(taught))
                if name == "ExecuteCustomAction":
                    with lock:
                        arm["state"] = {"holding": False, "id": 100, "name": json.loads(parameter)["action_name"]}
                        arm["until"] = time.monotonic() + taught_s
                if name == "StopCustomAction":
                    with lock:
                        arm["state"], arm["until"] = dict(RELEASED), math.inf
                return 0, ""
            return handle

    services = [FakeService("sport", LOCO_API_NAMES, "1.0.0.0"), FakeService("arm", ARM_API_NAMES, "1.0.0.14")]
    for service in services:
        service.Init()
        service.Start(False)
    lows = ChannelPublisher("rt/lowstate", LowState_)
    lows.Init()
    states = ChannelPublisher(ARM_STATE_TOPIC, String_)
    states.Init()
    note("", "ready", "")
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        with lock:
            if time.monotonic() >= arm["until"]:
                arm["state"], arm["until"] = dict(RELEASED), math.inf
            lows.Write(low)
            states.Write(String_(data=json.dumps(arm["state"])))
        time.sleep(0.02)


def read_requests(log: Path) -> list[dict[str, Any]]:
    if not log.exists():
        return []
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [row for row in rows if row["call"] != "ready"]


__all__ = [
    "FORBIDDEN", "HELPERS", "SDK", "TEST_DOMAIN", "FakeUnitreeHumanoid", "child", "limp", "moves", "quick",
    "read_calls", "read_requests", "serve_fake_humanoid", "wait_ready",
]

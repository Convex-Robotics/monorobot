"""A stand-in for rby1-sdk 0.10.1, the parts the RB-Y1 driver uses, its command builders named and shaped as in the
SDK's ``python/robot_command_builder.cpp``. Anything the driver must never do, such as a torso part or a power, servo,
brake or control manager call, lands in ``violations``.
"""

from __future__ import annotations

import enum
import threading
import time
import types
from typing import Any, Protocol

import numpy as np

CHANNEL = "rby1"

# The SDK's joint order of each model (include/rby1-sdk/model.h).
JOINT_NAMES: dict[str, tuple[str, ...]] = {
    "A": ("right_wheel", "left_wheel", *(f"torso_{i}" for i in range(6)), *(f"right_arm_{i}" for i in range(7)),
          *(f"left_arm_{i}" for i in range(7)), "head_0", "head_1"),
    "M": ("wheel_fr", "wheel_fl", "wheel_rr", "wheel_rl", *(f"torso_{i}" for i in range(6)),
          *(f"right_arm_{i}" for i in range(7)), *(f"left_arm_{i}" for i in range(7)), "head_0", "head_1"),
}
# The maker's ready pose of its examples (26_cancel_control.py), the torso upright.
START = {"torso": [0.0] * 6, "right": [0.2, -0.2, 0.0, -1.0, 0.0, 0.7, 0.0],
         "left": [0.2, 0.2, 0.0, -1.0, 0.0, 0.7, 0.0], "head": [0.0, 0.0]}
STEP_S = 0.005

FORBIDDEN_BUILDERS = frozenset({
    "TorsoCommandBuilder", "CartesianCommandBuilder", "CartesianImpedanceControlCommandBuilder",
    "ImpedanceControlCommandBuilder", "JointImpedanceControlCommandBuilder", "GravityCompensationCommandBuilder",
    "OptimalControlCommandBuilder", "JointVelocityCommandBuilder", "JointGroupPositionCommandBuilder",
    "JogCommandBuilder",
})
# The maker's readying steps (examples/python/00_helper.py): the owner's checklist may run them, an app never.
READYING = frozenset({"power_on", "servo_on", "reset_fault_control_manager", "enable_control_manager"})
FORBIDDEN_CALLS = frozenset({
    "power_on", "power_off", "servo_on", "servo_off", "brake_engage", "brake_release", "reset_fault_control_manager",
    "enable_control_manager", "disable_control_manager", "create_command_stream", "set_time_scale",
    "home_offset_reset", "set_preset_position", "factory_reset_all_parameters", "reset_all_parameters",
})


def moves(channel: str, what: str, args: tuple, kwargs: dict) -> bool:
    return what == "send_command" and bool(args) and isinstance(args[0], dict) and bool(args[0].get("moves"))


class Records(Protocol):
    def add(self, channel: str, what: str, args: tuple = (), kwargs: dict | None = None) -> Any: ...


class FinishCode(enum.Enum):
    Unknown = 0
    Ok = 1
    Canceled = 2
    Preempted = 3
    InitializationFailed = 4
    ControlManagerIdle = 5
    ControlManagerFault = 6
    UnexpectedState = 7


class ManagerState(enum.Enum):
    Unknown = 0
    Idle = 1
    Enabled = 2
    MinorFault = 3
    MajorFault = 4


class RobotCommandFeedback:
    FinishCode = FinishCode

    def __init__(self, finish_code: FinishCode) -> None:
        self.finish_code = finish_code


class ControlManagerState:
    State = ManagerState

    def __init__(self, state: ManagerState, unlimited: bool) -> None:
        self.state = state
        self.unlimited_mode_enabled = unlimited
        self.time_scale = 1.0


class _Builder:
    """A command builder: each ``set_<name>(value)`` keeps the value under ``name`` and returns the builder."""

    def __init__(self, kind: str, fake: FakeRBY1) -> None:
        self.kind = kind
        self.fields: dict[str, Any] = {}
        self._fake = fake
        if kind in FORBIDDEN_BUILDERS:
            fake.violation(f"built a {kind}")

    def __getattr__(self, name: str) -> Any:
        if not name.startswith("set_"):
            raise AttributeError(name)
        key = name[len("set_"):]

        def setter(*args: Any) -> _Builder:
            if self.kind == "BodyComponentBasedCommandBuilder" and key == "torso_command":
                self._fake.violation("a body command with a torso part")
            self.fields[key] = args[0] if len(args) == 1 else args
            return self

        return setter


class Handler:
    """A sent command's handler, as the SDK's ``RobotCommandHandler``."""

    def __init__(self) -> None:
        self._done = threading.Event()
        self._code = FinishCode.Unknown
        self.parts: set[str] = set()

    def finish(self, code: FinishCode) -> None:
        if not self._done.is_set():
            self._code = code
            self._done.set()

    def is_done(self) -> bool:
        return self._done.is_set()

    def wait_for(self, timeout_ms: int) -> bool:
        return self._done.wait(timeout_ms / 1000.0)

    def get(self) -> RobotCommandFeedback:
        self._done.wait()
        return RobotCommandFeedback(self._code)

    def cancel(self) -> None:
        self.finish(FinishCode.Canceled)


class FakeRBY1:
    def __init__(self, recorder: Records, *, model: str = "A", version: str = "1.2", time_scale: float = 0.02) -> None:
        self.recorder = recorder
        self.model = model
        self.version = version
        self.time_scale = time_scale
        self.names = JOINT_NAMES[model]
        self.position = np.zeros(len(self.names))
        for part, values in START.items():
            for slot, value in zip(self.index(part), values, strict=True):
                self.position[slot] = value
        self.powered = True
        self.servo = True
        self.manager = ManagerState.Enabled
        self.unlimited = False
        self.refuse = False
        # With this set, the readying calls act and are recorded; otherwise each is a violation.
        self.allow_readying = False
        self.battery_percent = 87.0
        self.brakes = {f"torso_{i}" for i in range(6)}
        self.velocity = (0.0, 0.0, 0.0)
        self.violations: list[str] = []
        self.sent: list[dict[str, Any]] = []
        self.connected = False
        self._lock = threading.Lock()
        self._running: dict[str, Handler] = {}
        self._threads: list[threading.Thread] = []
        self._quit = threading.Event()


    def index(self, part: str) -> list[int]:
        prefix = {"left": "left_arm_", "right": "right_arm_", "head": "head_", "torso": "torso_"}[part]
        return [i for i, name in enumerate(self.names) if name.startswith(prefix)]

    def joints(self, part: str) -> list[float]:
        with self._lock:
            return [float(self.position[i]) for i in self.index(part)]

    def violation(self, what: str) -> None:
        self.violations.append(what)
        self.recorder.add(CHANNEL, "violation", (what,), {})

    def assert_clean(self) -> None:
        assert not self.violations, f"the driver did what it must never do: {self.violations}"

    def release(self) -> None:
        """End every command still running, and stop the threads."""
        self._quit.set()
        with self._lock:
            running = list(self._running.values())
            self._running.clear()
        for handler in running:
            handler.finish(FinishCode.Canceled)
        for thread in self._threads:
            thread.join(1.0)


    def _describe(self, builder: Any) -> dict[str, Any]:
        """What a ``RobotCommandBuilder`` asks, as a dict: ``stop``, or each part's command."""
        out: dict[str, Any] = {"parts": {}}
        command = getattr(builder, "fields", {}).get("command")
        if command is None:
            self.violation("an empty robot command")
            return out
        if command.kind == "WholeBodyCommandBuilder":
            inner = command.fields.get("command")
            if inner is not None and inner.kind == "StopCommandBuilder":
                out["stop"] = True
            else:
                self.violation(f"a whole-body {getattr(inner, 'kind', None)}")
            return out
        if command.kind != "ComponentBasedCommandBuilder":
            self.violation(f"a robot command of {command.kind}")
            return out
        body = command.fields.get("body_command")
        if body is not None:
            inner = body.fields.get("command")
            if inner is None or inner.kind != "BodyComponentBasedCommandBuilder":
                self.violation(f"a body command of {getattr(inner, 'kind', None)}")
            else:
                for side in ("left", "right"):
                    arm = inner.fields.get(f"{side}_arm_command")
                    if arm is not None:
                        out["parts"][side] = self._joint(arm, side)
        head = command.fields.get("head_command")
        if head is not None:
            out["parts"]["head"] = self._joint(head, "head")
        mobility = command.fields.get("mobility_command")
        if mobility is not None:
            se2 = mobility.fields.get("command")
            if se2 is None or se2.kind != "SE2VelocityCommandBuilder":
                self.violation(f"a mobility command of {getattr(se2, 'kind', None)}")
            else:
                linear, angular = se2.fields["velocity"]
                header = se2.fields.get("command_header")
                hold = header.fields.get("control_hold_time") if header is not None else None
                out["parts"]["base"] = {"velocity": [float(linear[0]), float(linear[1]), float(angular)],
                                        "minimum_time": se2.fields.get("minimum_time"), "hold_time": hold}
        return out

    def _joint(self, part: Any, name: str) -> dict[str, Any]:
        jp = part.fields.get("command")
        if jp is None or jp.kind != "JointPositionCommandBuilder":
            self.violation(f"a {name} command of {getattr(jp, 'kind', None)}")
            return {}
        return {"position": [float(v) for v in jp.fields["position"]],
                "velocity_limit": [float(v) for v in jp.fields.get("velocity_limit", ())],
                "minimum_time": float(jp.fields.get("minimum_time", 0.0))}

    def send_command(self, builder: Any, priority: int = 1) -> Handler:
        described = self._describe(builder)
        parts = described["parts"]
        motion = any(key in parts for key in ("left", "right", "head")) or \
            any(abs(v) > 0 for v in parts.get("base", {}).get("velocity", ()))
        described["moves"] = bool(motion)
        self.sent.append(described)
        self.recorder.add(CHANNEL, "send_command", (described,), {"priority": priority})
        handler = Handler()
        if described.get("stop"):
            self._end_all(FinishCode.Canceled)
            handler.finish(FinishCode.Ok)
            return handler
        if not self.servo or self.manager != ManagerState.Enabled:
            handler.finish(FinishCode.ControlManagerIdle)
            return handler
        handler.parts = set(parts)
        with self._lock:
            for part in parts:
                old = self._running.pop(part, None)
                if old is not None:
                    old.finish(FinishCode.Preempted)
            for part in parts:
                self._running[part] = handler
        thread = threading.Thread(target=self._run, args=(handler, parts), daemon=True, name="fake-rby1")
        self._threads.append(thread)
        thread.start()
        return handler

    def _end_all(self, code: FinishCode) -> None:
        with self._lock:
            running = set(self._running.values())
            self._running.clear()
            self.velocity = (0.0, 0.0, 0.0)
        for handler in running:
            handler.finish(code)

    def _run(self, handler: Handler, parts: dict[str, Any]) -> None:
        joints = {part: command for part, command in parts.items() if part != "base" and command}
        base = parts.get("base")
        durations = [c["minimum_time"] for c in joints.values()]
        if base is not None:
            durations.append(float(base["minimum_time"] or 0.0) + float(base["hold_time"] or 0.0))
        seconds = max(durations, default=0.0) * self.time_scale
        with self._lock:
            starts = {part: [float(self.position[i]) for i in self.index(part)] for part in joints}
            if base is not None:
                self.velocity = tuple(base["velocity"])
        began = time.monotonic()
        while not handler.is_done() and not self._quit.is_set():
            share = 1.0 if seconds <= 0 else min(1.0, (time.monotonic() - began) / seconds)
            with self._lock:
                for part, command in joints.items():
                    for slot, a, b in zip(self.index(part), starts[part], command["position"], strict=True):
                        self.position[slot] = a + share * (b - a)
            if share >= 1.0:
                with self._lock:
                    for part in parts:
                        if self._running.get(part) is handler:
                            del self._running[part]
                    if base is not None:
                        self.velocity = (0.0, 0.0, 0.0)
                handler.finish(FinishCode.Ok)
                return
            time.sleep(STEP_S)

    def ready(self, name: str, kwargs: dict[str, Any]) -> bool:
        if name == "power_on":
            self.powered = True
        elif name == "servo_on":
            if not self.powered:
                return False
            self.servo = True
        elif name == "reset_fault_control_manager":
            self.manager = ManagerState.Idle
        elif name == "enable_control_manager":
            if not self.servo:
                return False
            self.manager = ManagerState.Enabled
            self.unlimited = bool(kwargs.get("unlimited_mode_enabled", False))
        return True

    def cancel_control(self) -> bool:
        self.recorder.add(CHANNEL, "cancel_control", (), {})
        self._end_all(FinishCode.Canceled)
        return True

    @property
    def base_commands(self) -> list[dict[str, Any]]:
        return [s["parts"]["base"] for s in self.sent if "base" in s.get("parts", {})]


class _Info:
    def __init__(self, fake: FakeRBY1) -> None:
        self.robot_model_name = fake.model
        self.robot_model_version = fake.version
        self.sdk_version = "0.10.1"
        self.joint_infos = [types.SimpleNamespace(name=name, has_brake=name in fake.brakes, product_name="",
                                                  firmware_version="") for name in fake.names]


class _Model:
    def __init__(self, fake: FakeRBY1) -> None:
        self.model_name = fake.model
        self.robot_joint_names = list(fake.names)
        self.left_arm_idx = fake.index("left")
        self.right_arm_idx = fake.index("right")
        self.head_idx = fake.index("head")
        self.torso_idx = fake.index("torso")


class FakeRobot:
    """``rby1_sdk.create_robot(...)``'s answer, on a ``FakeRBY1``."""

    def __init__(self, fake: FakeRBY1, address: str, model: str) -> None:
        self._fake = fake
        self.address = address
        self.asked_model = model
        fake.recorder.add(CHANNEL, "create_robot", (address, model), {})

    def __getattr__(self, name: str) -> Any:
        if name in READYING and self._fake.allow_readying:
            def ready(*args: Any, **kwargs: Any) -> bool:
                self._fake.recorder.add(CHANNEL, name, args, kwargs)
                return self._fake.ready(name, kwargs)
            return ready
        if name in FORBIDDEN_CALLS:
            def forbidden(*args: Any, **kwargs: Any) -> bool:
                self._fake.violation(f"called {name}")
                return False
            return forbidden
        raise AttributeError(f"the stand-in for rby1-sdk has no {name}")

    def connect(self, max_retries: int = 5, timeout_ms: int = 1000) -> bool:
        self._fake.recorder.add(CHANNEL, "connect", (), {"max_retries": max_retries, "timeout_ms": timeout_ms})
        if self._fake.refuse:
            return False
        self._fake.connected = True
        return True

    def disconnect(self) -> None:
        self._fake.recorder.add(CHANNEL, "disconnect", (), {})
        self._fake.connected = False

    def is_connected(self) -> bool:
        return self._fake.connected

    def _live(self) -> None:
        if not self._fake.connected:
            raise RuntimeError("not connected")

    def model(self) -> _Model:
        return _Model(self._fake)

    def get_robot_info(self) -> _Info:
        self._live()
        return _Info(self._fake)

    def is_power_on(self, dev_name: str) -> bool:
        self._live()
        return self._fake.powered

    def is_servo_on(self, dev_name: str) -> bool:
        self._live()
        return self._fake.servo

    def get_control_manager_state(self) -> ControlManagerState:
        self._live()
        return ControlManagerState(self._fake.manager, self._fake.unlimited)

    def get_state(self) -> Any:
        self._live()
        with self._fake._lock:
            position = self._fake.position.copy()
        return types.SimpleNamespace(position=position,
                                     battery_state=types.SimpleNamespace(level_percent=self._fake.battery_percent))

    def send_command(self, builder: Any, priority: int = 1) -> Handler:
        self._live()
        return self._fake.send_command(builder, priority)

    def cancel_control(self) -> bool:
        self._live()
        return self._fake.cancel_control()


BUILDERS = (
    "RobotCommandBuilder", "ComponentBasedCommandBuilder", "BodyCommandBuilder", "BodyComponentBasedCommandBuilder",
    "ArmCommandBuilder", "HeadCommandBuilder", "MobilityCommandBuilder", "JointPositionCommandBuilder",
    "SE2VelocityCommandBuilder", "CommandHeaderBuilder", "WholeBodyCommandBuilder", "StopCommandBuilder",
    *sorted(FORBIDDEN_BUILDERS),
)


def modules(fake: FakeRBY1) -> dict[str, types.ModuleType]:
    module = types.ModuleType("rby1_sdk")
    module.__version__ = "0.10.1"   # type: ignore[attr-defined]

    def create_robot(address: str, model_name: str) -> FakeRobot:
        return FakeRobot(fake, address, model_name)

    module.create_robot = create_robot   # type: ignore[attr-defined]
    for name in BUILDERS:
        setattr(module, name, (lambda kind: lambda *args: _Builder(kind, fake))(name))
    module.RobotCommandFeedback = RobotCommandFeedback   # type: ignore[attr-defined]
    module.ControlManagerState = ControlManagerState     # type: ignore[attr-defined]
    return {"rby1_sdk": module}


def arm_moves(fake: FakeRBY1) -> list[dict[str, Any]]:
    return [s for s in fake.sent if {"left", "right"} & set(s.get("parts", {}))]


def stops(fake: FakeRBY1) -> int:
    return sum(1 for s in fake.sent if s.get("stop"))


__all__ = ["CHANNEL", "FakeRBY1", "FinishCode", "ManagerState", "Records", "arm_moves", "modules", "moves", "stops"]

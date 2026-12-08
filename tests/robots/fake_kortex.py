"""A stand-in for a Kinova Gen3's Kortex API server (API 2.8.0), written from the maker's .proto files. It speaks the
framing of the maker's ``TCPTransport`` on a local port, and keeps each call the driver must never make in
``forbidden``. Needs protobuf (the ``kinova_gen3`` extra).
"""

from __future__ import annotations

import math
import socket
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from tests.robots.record import Recorder

CHANNEL = "tcp:10000"
MAGIC = b"\x07xEtRoK\x07"
HEADER_SIZE = len(MAGIC) + 4
SESSION_ID = 0x2A
SERVICE_SESSION = 1
SERVICE_BASE = 2
RESPONSE, NOTIFICATION = 3, 5

# The calls that read or stop, and the session's own: nothing else counts as standing still.
STILL = {"CreateSession", "CloseSession", "KeepAlive", "GetConnections", "Stop", "StopAction", "PauseAction",
         "Unsubscribe"}
STILL_PREFIXES = ("Get", "Read", "Compute", "OnNotification", "Is")
NEVER = {"ApplyEmergencyStop", "ClearFaults", "SetServoingMode", "PlayCartesianTrajectory",
         "PlayCartesianTrajectoryPosition", "PlayCartesianTrajectoryOrientation", "PlayJointTrajectory",
         "PlaySelectedJointTrajectory", "SendTwistCommand", "SendWrenchCommand", "SendJointSpeedsCommand",
         "SendSelectedJointSpeedCommand", "SendTwistJoystickCommand", "SendWrenchJoystickCommand",
         "SendJointSpeedsJoystickCommand", "SendSelectedJointSpeedJoystickCommand", "PlayPreComputedJointTrajectory",
         "ExecuteWaypointTrajectory", "PlaySequence", "PlayAdvancedSequence", "ExecuteActionFromReference",
         "ResumeAction", "RebootRequest", "SetAdmittance", "SetOperatingMode", "RestoreFactorySettings",
         "RestoreFactoryProductConfiguration", "Reboot", "TakeControl", "ReleaseControl"}
ALLOWED_ACTION = "reach_joint_angles"


def moves(channel: str, what: str, args: tuple, kwargs: dict) -> bool:
    if what in STILL or what.startswith(STILL_PREFIXES):
        return False
    if what == "SendGripperCommand" and args:
        return not _gripper_held(args[0])
    return True


def _gripper_held(payload: bytes) -> bool:
    """A gripper command in speed mode with every finger at 0: the one the driver sends to stop the gripper."""
    base = _pb()[0]
    command = base.GripperCommand()
    command.ParseFromString(payload)
    return command.mode == base.GRIPPER_SPEED and len(command.gripper.finger) > 0 and \
        all(f.value == 0.0 for f in command.gripper.finger)


def _pb() -> Any:
    from monorobot.hal.adapters.kinova_sdk.kortex_api.autogen.client_stubs import BaseClientRpc, SessionClientRpc
    from monorobot.hal.adapters.kinova_sdk.kortex_api.autogen.messages import (
        Base_pb2,
        Errors_pb2,
        Frame_pb2,
        ProductConfiguration_pb2,
        Session_pb2,
    )

    names = {SERVICE_SESSION: {uid.value & 0xFFFF: uid.name[3:] for uid in SessionClientRpc.SessionFunctionUid},
             SERVICE_BASE: {uid.value & 0xFFFF: uid.name[3:] for uid in BaseClientRpc.BaseFunctionUid}}
    return Base_pb2, Errors_pb2, Frame_pb2, ProductConfiguration_pb2, Session_pb2, names


def wrap_deg(value: float) -> float:
    """Degrees into [0, 360), as the arm reports a joint."""
    out = math.fmod(value, 360.0)
    return out + 360.0 if out < 0 else out


@dataclass
class _Move:
    start: list[float]
    goal: list[float]
    seconds: float
    began: float
    done: bool = False


@dataclass
class FakeKortex:
    """One Gen3 arm. ``dof`` 7 or 6; ``model`` the ``ModelId`` name; ``firmware`` the main bundle version it reports;
    ``servoing`` the ``ServoingMode`` name; ``arm_state`` the ``ArmState`` name; ``gripper`` whether the two-finger
    gripper is fitted. ``speedup`` divides every move's time. ``refuse`` makes the next connection fail."""

    recorder: Recorder
    dof: int = 7
    model: str = "MODEL_ID_L53"
    firmware: str = "2.8.0"
    servoing: str = "SINGLE_LEVEL_SERVOING"
    arm_state: str = "ARMSTATE_SERVOING_READY"
    gripper: bool = True
    brake_type: str = "BRAKE_TYPE_NOT_INSTALLED"
    username: str = "admin"
    password: str = "admin"
    speedup: float = 1.0
    start_deg: list[float] | None = None
    # A finger stopped by something held: the gripper never closes past this.
    object_at: float | None = None
    # The seconds the fingers take for their whole stroke; None: a second, sped up as the moves are.
    finger_stroke_s: float | None = None
    # The arm answers every ExecuteAction with an abort carrying this sub error code name.
    abort_with: str | None = None
    # The arm never ends a move by itself.
    endless: bool = False
    # Which way round the arm takes a joint that turns without end to its target; the maker does not say.
    # "short": the shorter way. "plain": straight from its reading (0 to 360) to its target (0 to 360), so a move
    # across 0 goes the long way. "half": straight with both counted from -180 to 180, as the maker's ROS simulator
    # does, so a move across 180 goes the long way.
    continuous_way: str = "short"
    # The abort notice of a move a Stop ended comes this many seconds after the Stop, on a thread of its own.
    late_abort_s: float = 0.0
    # The arm refuses every ExecuteAction with an error carrying this sub error code name, and nothing moves
    # (SESSION_NOT_IN_CONTROL: another session, the web app or a gamepad, is in control).
    refuse_actions_with: str | None = None
    # Call names that answer with an error.
    failing: set[str] = field(default_factory=set)
    allow_clear_faults: bool = False
    # An arm slow to answer a Stop: the Stop is answered once this returns, on a thread of its own.
    before_stop_answer: Callable[[], None] | None = None
    # An arm slow to answer a move: it starts the move at once and answers once this returns.
    before_action_answer: Callable[[], None] | None = None
    # The same for a gripper command in position mode.
    before_gripper_answer: Callable[[], None] | None = None
    # The same for a gripper command in speed mode with a speed of 0.
    before_gripper_hold_answer: Callable[[], None] | None = None

    def __post_init__(self) -> None:
        (self._base, self._errors, self._frame, self._product, self._session, self._names) = _pb()
        self.joints_deg = [wrap_deg(v) for v in (self.start_deg or self._start())]
        self.finger = 0.0
        self._finger_goal = 0.0
        self._finger_since = time.monotonic()
        self._finger_from = 0.0
        self.refuse = False
        # Frames that did not arrive whole; the first closes the connection, since the next frame's start is lost.
        self.garbled = 0
        self.forbidden: list[str] = []
        self.actions: list[Any] = []
        self.sessions: list[Any] = []
        self.closed_sessions = 0
        self._move: _Move | None = None
        self._lock = threading.RLock()
        self._subscribers: list[tuple[Any, int]] = []
        self._next_handle = 100
        self._clients: list[socket.socket] = []
        self._stopping = threading.Event()
        self._listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._listener.bind(("127.0.0.1", 0))
        self._listener.listen(8)
        self.port = self._listener.getsockname()[1]
        self._thread = threading.Thread(target=self._accept, daemon=True, name="fake-kortex")
        self._thread.start()

    @property
    def continuous(self) -> tuple[int, ...]:
        """The joints that turn without end (the maker's description)."""
        return (0, 2, 4, 6) if self.dof == 7 else (0, 3, 5)

    def _start(self) -> list[float]:
        # An upright arm with its elbow bent: 0, 15, 0, 130 degrees on joints 1 to 4 (7 joints), then 0s.
        if self.dof == 7:
            return [0.0, 15.0, 0.0, 130.0, 0.0, 35.0, 0.0]
        return [0.0, 15.0, 130.0, 0.0, 35.0, 0.0]


    def _accept(self) -> None:
        while not self._stopping.is_set():
            try:
                client, _ = self._listener.accept()
            except OSError:
                return
            if self.refuse:
                client.close()
                continue
            with self._lock:
                self._clients.append(client)
            threading.Thread(target=self._serve, args=(client,), daemon=True, name="fake-kortex-client").start()

    def close_listener(self) -> None:
        self.refuse = True
        try:
            # On Linux close() alone leaves a listener blocked in accept() taking connections; shutdown wakes it.
            self._listener.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            self._listener.close()
        except OSError:
            pass

    def stop(self) -> None:
        self._stopping.set()
        self.close_listener()
        with self._lock:
            clients, self._clients = list(self._clients), []
        for client in clients:
            try:
                client.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            client.close()

    def open_clients(self) -> int:
        with self._lock:
            return sum(1 for c in self._clients if c.fileno() != -1)

    def hold_at(self, joints_rad: list[float]) -> None:
        """Hold at these joints, in radians, with no move under way."""
        with self._lock:
            self._move = None
            self.joints_deg = [wrap_deg(math.degrees(v)) for v in joints_rad]

    def holds(self) -> list[bool]:
        """Each joint holds with its motor: the stand-in has no way to turn one off, and the driver none to ask."""
        return [True] * self.dof

    def finger_now(self) -> float:
        """Where the gripper's fingers are now, 0 open to 1 closed."""
        return self._finger_now()

    def moving(self) -> bool:
        with self._lock:
            return self._move is not None and not self._move.done

    def assert_clean(self) -> None:
        assert not self.forbidden, f"the driver sent what it never may: {self.forbidden}"

    @staticmethod
    def _read_exact(client: socket.socket, size: int) -> bytes | None:
        data = b""
        while len(data) < size:
            try:
                chunk = client.recv(size - len(data))
            except OSError:
                return None
            if not chunk:
                return None
            data += chunk
        return data

    def _serve(self, client: socket.socket) -> None:
        try:
            while not self._stopping.is_set():
                header = self._read_exact(client, HEADER_SIZE)
                if header is None:
                    return
                if header[: len(MAGIC)] != MAGIC:
                    self.garbled += 1
                    return
                size = int.from_bytes(header[len(MAGIC):], "big")
                payload = self._read_exact(client, size)
                if payload is None:
                    return
                frame = self._frame.Frame()
                try:
                    frame.ParseFromString(payload)
                except Exception:  # noqa: BLE001 - protobuf's DecodeError, by whatever name this protobuf gives it
                    self.garbled += 1
                    return
                self._answer(client, frame)
        finally:
            with self._lock:
                if client in self._clients:
                    self._clients.remove(client)
                self._subscribers = [(c, h) for c, h in self._subscribers if c is not client]
            try:
                client.close()
            except OSError:
                pass

    def _send(self, client: socket.socket, frame: Any) -> None:
        data = frame.SerializeToString()
        try:
            client.sendall(MAGIC + len(data).to_bytes(4, "big") + data)
        except OSError:
            pass

    def _reply(self, client: socket.socket, request: Any, payload: bytes = b"", error: str | None = None,
               sub: str = "METHOD_FAILED") -> None:
        frame = self._frame.Frame()
        frame.header.message_info = (SESSION_ID << 16) | (request.header.message_info & 0xFFFF)
        frame.header.service_info = request.header.service_info
        info = (1 << 28) | (RESPONSE << 24)
        if error is not None:
            code = self._errors.ErrorCodes.Value(error)
            sub_code = self._errors.SubErrorCodes.Value(sub)
            info |= (code << 12) | (sub_code & 0xFFF)
            failure = self._frame.Error(error_code=code, error_sub_code=sub_code, error_sub_string=f"stand-in: {sub}")
            payload = failure.SerializeToString()
        frame.header.frame_info = info
        frame.header.payload_info = len(payload) & 0xFFFFFF
        frame.payload = payload
        self._send(client, frame)

    def _reply_after(self, wait: Callable[[], None] | None, client: socket.socket, request: Any) -> None:
        """Answer ``request`` at once, or on a thread of its own once ``wait()`` returns."""
        if wait is None:
            self._reply(client, request)
            return

        def late() -> None:
            wait()
            self._reply(client, request)

        threading.Thread(target=late, daemon=True, name="fake-kortex-late-answer").start()

    def _notify_action(self, event: str, sub: str = "SUB_ERROR_NONE") -> None:
        note = self._base.ActionNotification()
        note.action_event = self._base.ActionEvent.Value(event)
        note.abort_details = self._errors.SubErrorCodes.Value(sub)
        payload = note.SerializeToString()
        with self._lock:
            subscribers = list(self._subscribers)
        for client, handle in subscribers:
            frame = self._frame.Frame()
            frame.header.message_info = (SESSION_ID << 16) | (handle & 0xFFFF)
            frame.header.service_info = (1 << 28) | (SERVICE_BASE << 16) | 0x6A
            frame.header.frame_info = (1 << 28) | (NOTIFICATION << 24)
            frame.header.payload_info = len(payload)
            frame.payload = payload
            self._send(client, frame)


    def _now_deg(self) -> list[float]:
        with self._lock:
            move = self._move
            if move is None:
                return list(self.joints_deg)
            share = 1.0 if move.seconds <= 0 else min(1.0, (time.monotonic() - move.began) / move.seconds)
            if self.endless:
                share = min(share, 0.5)
            now = [a + (b - a) * share for a, b in zip(move.start, move.goal, strict=True)]
            return [wrap_deg(v) for v in now]

    def _end_move(self, move: _Move) -> None:
        delay = move.seconds
        deadline = move.began + delay
        while not self._stopping.is_set():
            left = deadline - time.monotonic()
            if left <= 0:
                break
            time.sleep(min(left, 0.01))
        with self._lock:
            if self._move is not move or move.done or self.endless:
                return
            move.done = True
            self.joints_deg = [wrap_deg(v) for v in move.goal]
            self._move = None
        self._notify_action("ACTION_END")

    def _finger_now(self) -> float:
        with self._lock:
            rate = 1.0 / self.finger_stroke_s if self.finger_stroke_s else 1.0 * self.speedup
            travelled = (time.monotonic() - self._finger_since) * rate
            goal = self._finger_goal
            if self.object_at is not None and goal > self.object_at:
                goal = self.object_at
            if goal >= self._finger_from:
                return min(goal, self._finger_from + travelled)
            return max(goal, self._finger_from - travelled)

    def _execute(self, client: socket.socket, request: Any, action: Any) -> None:
        kind = action.WhichOneof("action_parameters")
        self.actions.append(action)
        if kind != ALLOWED_ACTION:
            self.forbidden.append(f"ExecuteAction {kind}")
            self._reply(client, request, error="ERROR_DEVICE", sub="UNSUPPORTED_ACTION")
            return
        if self.refuse_actions_with is not None:
            self._reply(client, request, error="ERROR_DEVICE", sub=self.refuse_actions_with)
            return
        if self.abort_with is not None:
            self._reply(client, request)
            self._notify_action("ACTION_ABORT", self.abort_with)
            return
        angles = {a.joint_identifier: a.value for a in action.reach_joint_angles.joint_angles.joint_angles}
        if sorted(angles) != list(range(self.dof)):
            self._reply(client, request, error="ERROR_DEVICE", sub="INVALID_PARAM")
            return
        constraint = action.reach_joint_angles.constraint
        start = self._now_deg()
        goal = [angles[i] for i in range(self.dof)]
        for i in self.continuous:
            if self.continuous_way == "short":
                goal[i] = start[i] + math.remainder(goal[i] - start[i], 360.0)
            elif self.continuous_way == "half":
                start[i], goal[i] = math.remainder(start[i], 360.0), math.remainder(goal[i], 360.0)
        # Every other joint goes the plain way from its reading (0 to 360) to its target (0 to 360).
        if constraint.type == self._base.JOINT_CONSTRAINT_DURATION:
            seconds = float(constraint.value)
        else:
            seconds = max(abs(b - a) for a, b in zip(start, goal, strict=True)) / 20.0
        move = _Move(start=start, goal=goal, seconds=max(0.0, seconds) / self.speedup, began=time.monotonic())
        with self._lock:
            self._move = move
        self._reply_after(self.before_action_answer, client, request)
        self._notify_action("ACTION_START")
        threading.Thread(target=self._end_move, args=(move,), daemon=True, name="fake-kortex-move").start()

    def _hold_finger(self) -> None:
        with self._lock:
            finger = self._finger_now()
            self._finger_from = self._finger_goal = finger
            self._finger_since = time.monotonic()

    def _stop_arm(self) -> None:
        # The maker says Stop "stops robot movement"; whether it ends a gripper command is unconfirmed, so here it
        # does not.
        with self._lock:
            move = self._move
            now = self._now_deg()
            if move is None or move.done:
                return
            move.done = True
            self.joints_deg = now
            self._move = None
        if self.late_abort_s > 0:
            late = threading.Timer(self.late_abort_s, self._notify_action, ("ACTION_ABORT", "SUB_ERROR_NONE"))
            late.daemon = True
            late.start()
            return
        self._notify_action("ACTION_ABORT", "SUB_ERROR_NONE")

    def _answer(self, client: socket.socket, request: Any) -> None:
        service = (request.header.service_info >> 16) & 0xFFF
        function = request.header.service_info & 0xFFFF
        name = self._names.get(service, {}).get(function, f"service {service} function {function}")
        payload = bytes(request.payload)
        self.recorder.add(CHANNEL, name, (payload,), {"service": service})
        if service not in (SERVICE_SESSION, SERVICE_BASE):
            self.forbidden.append(name)
            self._reply(client, request, error="ERROR_PROTOCOL_SERVER", sub="UNSUPPORTED_SERVICE")
            return
        if name in NEVER and not (name == "ClearFaults" and self.allow_clear_faults):
            self.forbidden.append(name)
            self._reply(client, request, error="ERROR_DEVICE", sub="METHOD_FAILED")
            return
        if name in self.failing:
            self._reply(client, request, error="ERROR_DEVICE", sub="METHOD_FAILED")
            return
        handler = getattr(self, f"_on_{name}", None)
        if handler is None:
            self._reply(client, request, error="ERROR_PROTOCOL_SERVER", sub="UNSUPPORTED_METHOD")
            return
        handler(client, request, payload)

    def _on_CreateSession(self, client: socket.socket, request: Any, payload: bytes) -> None:  # noqa: N802
        info = self._session.CreateSessionInfo()
        info.ParseFromString(payload)
        self.sessions.append(info)
        if info.username != self.username:
            self._reply(client, request, error="ERROR_DEVICE", sub="USER_NOT_FOUND")
            return
        if info.password != self.password:
            self._reply(client, request, error="ERROR_DEVICE", sub="INVALID_PASSWORD")
            return
        self._reply(client, request)

    def _on_CloseSession(self, client: socket.socket, request: Any, payload: bytes) -> None:  # noqa: N802
        self.closed_sessions += 1
        self._reply(client, request)

    def _on_KeepAlive(self, client: socket.socket, request: Any, payload: bytes) -> None:  # noqa: N802
        self._reply(client, request)

    def _on_GetProductConfiguration(self, client: socket.socket, request: Any, payload: bytes) -> None:  # noqa: N802
        config = self._product.CompleteProductConfiguration()
        config.model = self._product.ModelId.Value(self.model)
        config.degree_of_freedom = self.dof
        config.brake_type = self._product.BrakeType.Value(self.brake_type)
        config.end_effector_type = 3 if self.gripper else 1
        self._reply(client, request, config.SerializeToString())

    def _on_GetFirmwareBundleVersions(self, client: socket.socket, request: Any, payload: bytes) -> None:  # noqa: N802
        self._reply(client, request, self._base.FirmwareBundleVersions(
            main_bundle_version=self.firmware).SerializeToString())

    def _on_GetServoingMode(self, client: socket.socket, request: Any, payload: bytes) -> None:  # noqa: N802
        info = self._base.ServoingModeInformation(servoing_mode=self._base.ServoingMode.Value(self.servoing))
        self._reply(client, request, info.SerializeToString())

    def _on_GetArmState(self, client: socket.socket, request: Any, payload: bytes) -> None:  # noqa: N802
        from monorobot.hal.adapters.kinova_sdk.kortex_api.autogen.messages import Common_pb2

        info = self._base.ArmStateInformation(active_state=Common_pb2.ArmState.Value(self.arm_state))
        self._reply(client, request, info.SerializeToString())

    def _on_GetMeasuredJointAngles(self, client: socket.socket, request: Any, payload: bytes) -> None:  # noqa: N802
        angles = self._base.JointAngles()
        for i, value in enumerate(self._now_deg()):
            angles.joint_angles.add(joint_identifier=i, value=value)
        self._reply(client, request, angles.SerializeToString())

    def _on_GetMeasuredGripperMovement(self, client: socket.socket, request: Any, payload: bytes) -> None:  # noqa: N802
        if not self.gripper:
            self._reply(client, request, error="ERROR_DEVICE", sub="METHOD_FAILED")
            return
        gripper = self._base.Gripper()
        gripper.finger.add(finger_identifier=1, value=self._finger_now())
        self._reply(client, request, gripper.SerializeToString())

    def _on_OnNotificationActionTopic(self, client: socket.socket, request: Any, payload: bytes) -> None:  # noqa: N802
        with self._lock:
            self._next_handle += 1
            handle = self._next_handle
            self._subscribers.append((client, handle))
        self._reply(client, request, self._base.NotificationHandle(identifier=handle).SerializeToString())

    def _on_Unsubscribe(self, client: socket.socket, request: Any, payload: bytes) -> None:  # noqa: N802
        handle = self._base.NotificationHandle()
        handle.ParseFromString(payload)
        with self._lock:
            self._subscribers = [(c, h) for c, h in self._subscribers if h != handle.identifier]
        self._reply(client, request)

    def _on_ExecuteAction(self, client: socket.socket, request: Any, payload: bytes) -> None:  # noqa: N802
        action = self._base.Action()
        action.ParseFromString(payload)
        self._execute(client, request, action)

    def _on_Stop(self, client: socket.socket, request: Any, payload: bytes) -> None:  # noqa: N802
        self._stop_arm()
        self._reply_after(self.before_stop_answer, client, request)

    def _on_StopAction(self, client: socket.socket, request: Any, payload: bytes) -> None:  # noqa: N802
        self._stop_arm()
        self._reply(client, request)

    def _on_ClearFaults(self, client: socket.socket, request: Any, payload: bytes) -> None:  # noqa: N802
        self.arm_state = "ARMSTATE_SERVOING_READY"
        self._reply(client, request)

    def _on_SendGripperCommand(self, client: socket.socket, request: Any, payload: bytes) -> None:  # noqa: N802
        command = self._base.GripperCommand()
        command.ParseFromString(payload)
        if self.gripper and _gripper_held(payload):
            self._hold_finger()
            self._reply_after(self.before_gripper_hold_answer, client, request)
            return
        if not self.gripper or command.mode != self._base.GRIPPER_POSITION or len(command.gripper.finger) != 1:
            if command.mode != self._base.GRIPPER_POSITION:
                self.forbidden.append(f"SendGripperCommand mode {command.mode}")
            self._reply(client, request, error="ERROR_DEVICE", sub="INVALID_PARAM")
            return
        with self._lock:
            self._finger_from = self._finger_now()
            self._finger_goal = min(1.0, max(0.0, command.gripper.finger[0].value))
            self._finger_since = time.monotonic()
        self._reply_after(self.before_gripper_answer, client, request)


    def decoded(self, sent: Any) -> Any:
        """The message one recorded ExecuteAction or SendGripperCommand carried."""
        message = self._base.Action() if sent.what == "ExecuteAction" else self._base.GripperCommand()
        message.ParseFromString(sent.args[0])
        return message


__all__ = ["CHANNEL", "FakeKortex", "NEVER", "moves", "wrap_deg"]

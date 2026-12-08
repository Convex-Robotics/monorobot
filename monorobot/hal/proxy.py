"""AdapterProxy: the app's thread-safe handle to an adapter running in its own subprocess.

``load_adapter(name, isolate=True)`` returns a generated subclass with one forwarding stub per public adapter method.
"""

from __future__ import annotations

import inspect
import itertools
import logging
import threading
from collections.abc import Callable
from concurrent.futures import Future, InvalidStateError
from typing import Any, ClassVar

import zmq

from monorobot.hal.command_thread import CommandThread
from monorobot.hal.health import ComponentHealth, SystemHealth
from monorobot.hal.hold import HOLD_WORDS
from monorobot.hal.registry import _module_path_for
from monorobot.hal.rpc_protocol import (
    IMMEDIATE_METHODS,
    KEEPALIVE_METHOD,
    LATCHED_ERROR,
    STOP_AND_LATCH_METHOD,
    Request,
    StoppedByUser,
    decode_response,
    decode_telemetry,
    encode_request,
)
from monorobot.hal.safety import SafetyViolation, refuse_non_finite
from monorobot.hal.supervisor import (
    AdapterProcessDied,
    AdapterSupervisor,
    SubprocessEndpoints,
)

logger = logging.getLogger(__name__)

DEFAULT_DISCONNECT_TIMEOUT_S = 2.0

DEFAULT_RPC_TIMEOUT_S = 30.0

# Seconds between keepalives to the subprocess, and between the pings that check it is alive.
DEFAULT_HEARTBEAT_INTERVAL_S = 2.0

# The subprocess gives up on this process after hearing nothing for this many heartbeat intervals.
APP_SILENCE_INTERVALS = 3

# What an arm's disconnect() can leave it doing; "unreachable": it was to hold, but its motors stopped answering.
EXIT_EFFECTS: tuple[str, ...] = ("rest", "hold", "release", "unreachable")

class RpcTimeoutError(TimeoutError):
    """Raised when an RPC call doesn't get a response in time."""

class ProxyClosed(RuntimeError):
    """Raised when calling a method on a closed proxy."""

class CommandThreadFailed(AdapterProcessDied):
    """Passed to ``on_died``: the proxy's command thread ended on an error, so nothing reaches the driver any more.

    The thread latched the driver on its way out, and its watchdog then stops the robot and exits. ``exit_code`` is
    None: no process ended.
    """

    def __init__(self, *, robot_name: str) -> None:
        super(AdapterProcessDied, self).__init__(
            f"The command thread of the proxy for {robot_name!r} failed: it latched the driver on its way out, and "
            "nothing more reaches it from this process. The driver stops the robot and exits once it hears nothing."
        )
        self.robot_name = robot_name
        self.exit_code = None
        self.stderr_tail = []

_LOCAL_ONLY: frozenset[str] = frozenset({
    "attach_device", "attach_devices", "detach_device", "devices",
    "set_strict_devices", "get_manifest", "process_info",
    "__enter__", "__exit__", "__init__", "__del__",
    # Run only by a driver that holds an arm after its app ended, never by an app.
    "lower_to_rest", "release",
})

def _resolve_exception(name: str) -> type[Exception]:
    """Map a remote ``error_type`` to an exception class: builtins and ``SafetyViolation`` only, with no eval."""
    for cls in (
        ValueError, TypeError, KeyError, AttributeError,
        PermissionError, FileNotFoundError, TimeoutError,
        NotImplementedError, SafetyViolation, RuntimeError,
    ):
        if cls.__name__ == name:
            return cls
    return RuntimeError

class AdapterProxy:
    """In-process handle to an adapter running in an isolated subprocess.

    Apps get a generated subclass from ``load_adapter(isolate=True)`` and do not construct this directly.
    The subprocess stops the robot and exits after ``APP_SILENCE_INTERVALS`` heartbeat intervals without hearing
    from this process.
    """

    #: Whether a latched driver's ``disconnect()`` holds where the stop left it; declared by the class, never inherited.
    HOLDS_WHEN_LATCHED: ClassVar[bool] = False
    #: ``HoldsAtStop.HOLD_NEEDS_THE_PROCESS``: then ``close()`` leaves the driver's process running, holding.
    HOLD_NEEDS_THE_PROCESS: ClassVar[bool] = False

    def __init__(
        self,
        *,
        supervisor: AdapterSupervisor,
        endpoints: SubprocessEndpoints,
        adapter_class_name: str,
        rpc_timeout_s: float = DEFAULT_RPC_TIMEOUT_S,
        heartbeat_interval_s: float = DEFAULT_HEARTBEAT_INTERVAL_S,
        disconnect_timeout_s: float = DEFAULT_DISCONNECT_TIMEOUT_S,
    ) -> None:
        self._supervisor = supervisor
        self._endpoints = endpoints
        self._adapter_class_name = adapter_class_name
        self._device_proxies: dict[str, Any] = {}
        self._rpc_timeout_s = rpc_timeout_s
        self._heartbeat_interval_s = heartbeat_interval_s
        self._disconnect_timeout_s = disconnect_timeout_s

        self._id_counter = itertools.count(1)
        self._pending: dict[int, Future] = {}
        self._immediate_ids: set[int] = set()
        self._pending_lock = threading.Lock()

        self._closed = False
        self._close_lock = threading.Lock()
        self.exit_effect: str | None = None
        # Outlives _closed: close() still needs the reply to its "disconnect" call.
        self._stop_replies = False
        self._stop_heartbeats = False
        self._heartbeat_pause = threading.Event()
        self.latched = False
        # Keepalives go on until close() has the reply to "disconnect", so a slow fold is never taken for a frozen app.
        self._stop_keepalives = threading.Event()
        self._keepalive = encode_request(
            Request(id=0, method=KEEPALIVE_METHOD, args=[], kwargs={})
        )

        self._ctx = zmq.Context()

        # Every ZMQ socket here has one user thread: libzmq sockets are not thread-safe even with the sends
        # serialized. Each is made here, handed over by Thread.start(), and closed by close() once its thread ended.
        self._dealer = self._ctx.socket(zmq.DEALER)
        self._dealer.setsockopt(zmq.LINGER, 0)
        self._dealer.connect(endpoints.cmd)
        self._command = CommandThread(
            self._dealer,
            name=f"proxy-cmd-{adapter_class_name}",
            route=lambda payload: self._route_reply(payload),
            wanted=lambda request_id: request_id in self._pending,
            finished=lambda: self._stop_replies,
            on_end=self._command_ended,
            farewell=self._farewell,
        )
        self._cmd_thread = self._command.thread
        # The keepalive thread has a socket of its own, so a busy command thread never holds a keepalive up.
        self._keepalive_socket = self._ctx.socket(zmq.DEALER)
        self._keepalive_socket.setsockopt(zmq.LINGER, 0)
        self._keepalive_socket.connect(endpoints.cmd)

        self._sub = self._ctx.socket(zmq.SUB)
        self._sub.setsockopt(zmq.LINGER, 0)
        self._sub.setsockopt(zmq.SUBSCRIBE, b"")
        self._sub.setsockopt(zmq.CONFLATE, 1)  # keep only the newest frame
        self._sub.connect(endpoints.tel)
        self._tel_wake = self._wake_pair("tel")
        self._last_reply_id: int | None = None

        self._latest_telemetry: dict[str, Any] | None = None
        self._telemetry_lock = threading.Lock()
        self._telemetry_callbacks: list[Callable[[dict[str, Any]], None]] = []
        self._callback_lock = threading.Lock()

        self._died_callbacks: list[Callable[[AdapterProcessDied], None]] = []
        self._died_callback_lock = threading.Lock()
        self._died_fired = False
        self._missed_heartbeats = 0
        # Set when a call outlives its own timeout with the process alive; cleared by the next in-order reply.
        self._stalled = False

        self._tel_thread = threading.Thread(
            target=self._telemetry_recv_loop,
            daemon=True,
            name=f"proxy-tel-{adapter_class_name}",
        )
        self._heartbeat_thread = threading.Thread(
            target=self._heartbeat_loop,
            daemon=True,
            name=f"proxy-hb-{adapter_class_name}",
        )
        self._keepalive_thread = threading.Thread(
            target=self._keepalive_loop,
            daemon=True,
            name=f"proxy-alive-{adapter_class_name}",
        )
        self._command.start()
        self._tel_thread.start()
        self._heartbeat_thread.start()
        self._keepalive_thread.start()

    def _rpc(
        self,
        method: str,
        *args: Any,
        _rpc_timeout_s: float | None = None,
        **kwargs: Any,
    ) -> Any:
        """Call ``method`` in the subprocess and return its result. Thread-safe; every stub ends here.

        Once ``close()`` has begun, calls raise ``ProxyClosed``, except ``emergency_stop`` while ``close()`` still
        waits for the adapter's ``disconnect()``. A motion call carrying a NaN or infinity raises ``SafetyViolation``
        before it leaves the app.
        """
        if self._closed and (method not in IMMEDIATE_METHODS or self._stop_replies):
            raise ProxyClosed(
                f"AdapterProxy for {self._adapter_class_name} is closed"
            )
        refuse_non_finite(method, args, kwargs)
        timeout = _rpc_timeout_s if _rpc_timeout_s is not None else self._rpc_timeout_s
        return self._call(method, args, kwargs, timeout)

    def _call(self, method: str, args: tuple, kwargs: dict, timeout: float, *, last: bool = False) -> Any:
        """Send one request and wait for its reply; unlike ``_rpc``, also works while closing."""
        self._supervisor.check_alive_or_raise()

        req_id = next(self._id_counter)
        future: Future = Future()

        with self._pending_lock:
            if self._stop_replies:
                raise ProxyClosed(f"AdapterProxy for {self._adapter_class_name} is closed")
            self._pending[req_id] = future
            if last:
                self._last_reply_id = req_id
            if method in IMMEDIATE_METHODS:
                # Kept until the reply arrives, even after a timeout: a late reply still overtook.
                self._immediate_ids.add(req_id)

        try:
            payload = encode_request(
                Request(
                    id=req_id, method=method,
                    args=list(args), kwargs=dict(kwargs),
                )
            )
            if not self._command.hand_over(req_id, payload, stop=method in IMMEDIATE_METHODS):
                raise ProxyClosed(f"AdapterProxy for {self._adapter_class_name} is closed")

            try:
                response = future.result(timeout=timeout)
            except TimeoutError:
                try:
                    self._supervisor.check_alive_or_raise()
                except AdapterProcessDied:
                    raise
                if method != "_ping" and method not in IMMEDIATE_METHODS:
                    self._stalled = True
                raise RpcTimeoutError(
                    f"RPC {method}(...) did not return within {timeout:.1f}s"
                )
        finally:
            with self._pending_lock:
                self._pending.pop(req_id, None)

        if response.ok:
            return response.result
        if response.error == LATCHED_ERROR:
            call = f"{self._adapter_class_name}.{method}"
            raise StoppedByUser(f"[{call}] {LATCHED_ERROR}", call=call)
        exc_cls = _resolve_exception(response.error_type or "RuntimeError")
        raise exc_cls(
            f"[{self._adapter_class_name}.{method}] {response.error}"
        )

    def _wake_pair(self, kind: str) -> tuple[zmq.Socket, zmq.Socket]:
        endpoint = f"inproc://proxy-wake-{kind}-{id(self)}"
        inner = self._ctx.socket(zmq.PAIR)
        inner.setsockopt(zmq.LINGER, 0)
        inner.bind(endpoint)
        outer = self._ctx.socket(zmq.PAIR)
        outer.setsockopt(zmq.LINGER, 0)
        outer.connect(endpoint)
        return inner, outer

    def _wake_telemetry(self) -> None:
        """End the telemetry receiver's wait. Only after its stop flag: a wake without the flag would spin it."""
        try:
            self._tel_wake[1].send(b"", zmq.NOBLOCK)
        except zmq.ZMQError:
            pass

    def _route_reply(self, payload: bytes) -> bool:
        try:
            resp = decode_response(payload)
        except Exception:  # noqa: BLE001
            logger.exception("proxy: failed to decode Response")
            return False

        with self._pending_lock:
            future = self._pending.pop(resp.id, None)
            immediate = resp.id in self._immediate_ids
            self._immediate_ids.discard(resp.id)
            last = resp.id == self._last_reply_id
            if last:
                self._stop_replies = True
        if not immediate:
            # The process answers these in order, so the reply means it got past a stuck call.
            self._stalled = False
        if future is not None and not future.done():
            try:
                future.set_result(resp)
            except InvalidStateError:
                pass
        return last

    def _farewell(self) -> bytes:
        """What the command thread sends first if it ends on an error: a ``stop_and_latch``."""
        return encode_request(Request(id=next(self._id_counter), method=STOP_AND_LATCH_METHOD, args=[], kwargs={}))

    def _command_ended(self, abnormal: bool) -> None:
        """Runs on the command thread as it ends. After an error the keepalives stop, so the driver's watchdog stops
        the robot, and ``on_died`` fires with ``CommandThreadFailed`` unless close() is under way."""
        if abnormal:
            self._stop_keepalives.set()
            self._stop_heartbeats = True
            self._heartbeat_pause.set()
        with self._pending_lock:
            self._stop_replies = True
        if not abnormal:
            self._fail_all_pending(ProxyClosed(f"AdapterProxy for {self._adapter_class_name} is closed"))
            return
        self._fail_all_pending(ProxyClosed(
            f"AdapterProxy for {self._adapter_class_name}: its command thread failed, so nothing reaches the driver"
        ))
        if not self._closed:
            self._on_confirmed_death(CommandThreadFailed(robot_name=self._adapter_class_name))

    def _telemetry_recv_loop(self) -> None:
        poller = zmq.Poller()
        poller.register(self._sub, zmq.POLLIN)
        poller.register(self._tel_wake[0], zmq.POLLIN)
        while not self._closed:
            try:
                if self._sub not in dict(poller.poll(200)):
                    continue
                payload = self._sub.recv(zmq.NOBLOCK)
            except zmq.error.Again:
                continue
            except zmq.error.ContextTerminated:
                break
            except zmq.error.ZMQError:
                break

            try:
                frame = decode_telemetry(payload)
            except Exception:  # noqa: BLE001
                logger.exception("proxy: failed to decode telemetry frame")
                continue

            with self._telemetry_lock:
                self._latest_telemetry = frame

            with self._callback_lock:
                callbacks = list(self._telemetry_callbacks)
            for cb in callbacks:
                try:
                    cb(frame)
                except Exception:  # noqa: BLE001
                    logger.exception("proxy: telemetry callback raised")

    def _heartbeat_loop(self) -> None:
        """Ping the subprocess so a death is noticed even while the app makes no calls.

        The subprocess answers one call at a time, so a ping queued behind a long call counts as missed only once
        that call has outlived its own timeout.
        """
        while not self._stop_heartbeats:
            self._heartbeat_pause.wait(self._heartbeat_interval_s)
            if self._stop_heartbeats:
                return
            busy = self._ordered_call_in_flight()
            try:
                # _call, not _rpc: pings go on while close() stops the devices.
                self._call("_ping", (), {}, self._heartbeat_interval_s * 2)
                self._missed_heartbeats = 0
            except AdapterProcessDied as exc:
                if not self._closed:
                    self._on_confirmed_death(exc)
                return
            except RpcTimeoutError:
                busy = busy or self._ordered_call_in_flight()
                if busy and not self._stalled:
                    continue
                self._missed_heartbeats += 1
                if self._missed_heartbeats == 3:
                    logger.warning(
                        "proxy: %s missed 3 heartbeats in a row with no call running "
                        "within its timeout; it may be hung",
                        self._adapter_class_name,
                    )
            except ProxyClosed:
                continue
            except Exception:  # noqa: BLE001
                self._missed_heartbeats += 1

    def _keepalive_loop(self) -> None:
        """Tell the subprocess this process is alive, every heartbeat interval, until close() ends it.

        The subprocess never answers a keepalive, so nothing it is doing holds one up.
        """
        while not self._stop_keepalives.is_set():
            try:
                self._keepalive_socket.send(self._keepalive, zmq.NOBLOCK)
            except zmq.error.Again:
                pass
            except zmq.ZMQError:
                return
            if self._stop_keepalives.wait(self._heartbeat_interval_s):
                return

    def _ordered_call_in_flight(self) -> bool:
        """True while a request the process answers in order (not an emergency_stop) awaits its reply."""
        with self._pending_lock:
            return any(req_id not in self._immediate_ids for req_id in self._pending)

    def _on_confirmed_death(self, exc: AdapterProcessDied) -> None:
        if self._died_fired:
            return
        self._died_fired = True
        self._fail_all_pending(
            ProxyClosed("subprocess died: see the on_died callback for details")
        )
        with self._died_callback_lock:
            callbacks = list(self._died_callbacks)
        for cb in callbacks:
            try:
                cb(exc)
            except Exception:  # noqa: BLE001
                logger.exception("proxy: on_died callback raised")

    def _fail_all_pending(self, exc: Exception) -> None:
        with self._pending_lock:
            pending = dict(self._pending)
            self._pending.clear()
            self._immediate_ids.clear()
        for fut in pending.values():
            if not fut.done():
                fut.set_exception(exc)

    def get_latest_telemetry(self) -> dict[str, Any] | None:
        """Return the newest telemetry frame received, or ``None`` before the first one."""
        with self._telemetry_lock:
            return dict(self._latest_telemetry) if self._latest_telemetry else None

    def subscribe_telemetry(self, callback: Callable[[dict[str, Any]], None]) -> None:
        """Call ``callback(frame)`` for every telemetry frame.

        Runs on the receive thread: keep it fast, or hand work to your own queue.
        """
        with self._callback_lock:
            self._telemetry_callbacks.append(callback)

    def unsubscribe_telemetry(self, callback: Callable[[dict[str, Any]], None]) -> None:
        with self._callback_lock:
            try:
                self._telemetry_callbacks.remove(callback)
            except ValueError:
                pass

    def on_died(self, callback: Callable[[AdapterProcessDied], None]) -> None:
        """Call ``callback(AdapterProcessDied)`` once when the subprocess dies.

        The exception carries the exit code and the stderr tail. Runs on the heartbeat thread, so keep it fast.
        If the process is already gone, the callback runs immediately.
        """
        with self._died_callback_lock:
            self._died_callbacks.append(callback)
        if not self._supervisor.is_alive():
            try:
                self._supervisor.check_alive_or_raise()
            except AdapterProcessDied as exc:
                try:
                    callback(exc)
                except Exception:  # noqa: BLE001
                    logger.exception("on_died callback raised")

    def get_health(self) -> SystemHealth:
        """Health of the adapter subprocess and every attached device subprocess.

        ``overall_healthy`` is True iff every subprocess is alive; check
        ``missed_heartbeats`` to spot a hung one.
        """
        robot_health = ComponentHealth.from_supervisor(self._supervisor, self._missed_heartbeats)
        device_healths: dict[str, ComponentHealth] = {}
        for name, dp in self._device_proxies.items():
            # Not dp.get_health(): a device class's own get_health would replace it with an RPC stub.
            device_healths[name] = ComponentHealth.from_supervisor(dp._supervisor)
        return SystemHealth(robot=robot_health, devices=device_healths)

    def attach_device(self, name: str, device: Any) -> None:
        """Run ``device`` in its own subprocess and attach the resulting DeviceProxy as ``name``.

        Only the device's class and constructor kwargs are used; the subprocess builds a fresh instance. The kwargs
        must survive ``serialize_adapter_kwargs`` (JSON plus ``Path``), else ``TypeError``.
        """
        if not name:
            raise ValueError("device role name must be a non-empty string")
        proxies = self._device_proxies
        if name in proxies:
            raise ValueError(
                f"device role name {name!r} already attached; "
                "detach first or pick a different name"
            )

        from monorobot.hal.device_proxy import build_device_proxy
        from monorobot.hal.device_supervisor import DeviceSupervisor

        module_path, class_name, ctor_kwargs, stream_shape, stream_dtype = \
            self._describe_device_for_isolation(device)

        supervisor = DeviceSupervisor(
            device_name=name,
            device_module=module_path,
            device_class=class_name,
            device_kwargs=ctor_kwargs,
            stream_shape=stream_shape,
            stream_dtype=stream_dtype,
            tel_hz=60.0,
        )
        endpoints = supervisor.start()

        device_proxy = build_device_proxy(
            type(device),
            supervisor=supervisor,
            endpoints=endpoints,
            device_role_name=name,
            device_kind=getattr(device, "KIND", "device"),
        )
        proxies[name] = device_proxy

    def attach_devices(
        self,
        mapping: dict[str, Any] | None = None,
        /,
        **kwargs: Any,
    ) -> None:
        """Attach several devices, as ``RobotBase.attach_devices`` does."""
        if mapping is not None:
            for name, dev in mapping.items():
                self.attach_device(name, dev)
        for name, dev in kwargs.items():
            self.attach_device(name, dev)

    def detach_device(self, name: str) -> Any:
        """Stop the device's subprocess and remove it from ``self.devices``."""
        proxies = self._device_proxies
        if name not in proxies:
            raise KeyError(f"no attached device named {name!r}")
        device_proxy = proxies.pop(name)
        try:
            device_proxy.close()
        except Exception:  # noqa: BLE001
            logger.exception(
                "proxy: device_proxy.close() raised for %r", name,
            )
        return device_proxy

    @property
    def devices(self) -> dict:
        """Read-view of attached device proxies. Mutate via attach/detach."""
        return dict(self._device_proxies)

    def _describe_device_for_isolation(self, device: Any) -> tuple[str, str, dict, tuple[int, ...] | None, str | None]:
        cls = type(device)
        module_path = _module_path_for(cls)
        class_name = cls.__name__
        ctor_kwargs = self._extract_ctor_kwargs(device)
        stream_shape, stream_dtype = self._infer_stream_spec(device)
        return module_path, class_name, ctor_kwargs, stream_shape, stream_dtype

    @staticmethod
    def _extract_ctor_kwargs(device: Any) -> dict[str, Any]:
        """Constructor kwargs: ``device.get_ctor_kwargs()`` if defined, else the
        well-known Camera / Microphone / Speaker attributes that first-party drivers accept."""
        if hasattr(device, "get_ctor_kwargs"):
            return dict(device.get_ctor_kwargs())
        kwargs: dict[str, Any] = {"name": device.name}
        for attr in (
            "device_index", "pulse_source", "pulse_sink", "resolution", "fps",
            "sample_rate", "channels", "chunk_duration_s",
        ):
            if hasattr(device, attr):
                v = getattr(device, attr)
                if v is not None:
                    kwargs[attr] = list(v) if isinstance(v, tuple) else v
        return kwargs

    @staticmethod
    def _infer_stream_spec(device: Any) -> tuple[tuple[int, ...] | None, str | None]:
        kind = getattr(device, "KIND", None)
        if kind == "camera":
            # (height, width, 3) uint8 RGB, as devices/camera/base.py defines it.
            resolution = getattr(device, "resolution", None)
            if resolution and len(resolution) == 2:
                w, h = resolution
                return (h, w, 3), "uint8"
        elif kind == "microphone":
            # One chunk of float32 samples in [-1, 1]: chunk_duration_s * sample_rate long.
            sr = getattr(device, "sample_rate", None)
            ch = getattr(device, "channels", 1)
            dur = getattr(device, "chunk_duration_s", 0.1)
            if sr:
                n = int(sr * dur)
                shape: tuple[int, ...] = (n,) if ch == 1 else (n, ch)
                return shape, "float32"
        return None, None

    def get_manifest(self) -> dict[str, Any]:
        proxies = self._device_proxies
        return {
            "robot": {
                "class": self._adapter_class_name,
                "connected": self.is_connected_proxy(),
                "isolated": True,
                "endpoints": {
                    "cmd": self._endpoints.cmd,
                    "tel": self._endpoints.tel,
                },
            },
            "devices": {
                name: dp.get_metadata() for name, dp in proxies.items()
            },
        }

    def process_info(self) -> dict[str, Any]:
        """``{"pid", "cmd", "tel"}``: the driver process and its two endpoints. ``pid`` is None before it started."""
        proc = getattr(self._supervisor, "proc", None)
        return {
            "pid": proc.pid if proc is not None else None,
            "cmd": self._endpoints.cmd,
            "tel": self._endpoints.tel,
        }

    def stop_and_latch(self, timeout_s: float | None = None) -> None:
        """Stop the robot now and latch its driver: every later call but reads and ``disconnect`` is refused.

        The subprocess runs ``emergency_stop()`` as soon as this arrives, beside any call in progress, and the
        adapter's ``on_exit`` then holds rather than folds. There is no unlatch. The SDK sends it when an app run by
        serve sees its stdin close; apps do not call it.
        """
        self._rpc(STOP_AND_LATCH_METHOD, _rpc_timeout_s=timeout_s)
        self.latched = True

    def is_connected_proxy(self) -> bool:
        """True while the proxy is open and its subprocess alive.

        The adapter's own ``is_connected``, forwarded over RPC, reports the robot SDK connection instead.
        """
        return self._supervisor.is_alive() and not self._closed

    def close(self) -> None:
        """Stop attached devices and the subprocess, then release the sockets. Safe to repeat.

        In-flight and later calls fail with ``ProxyClosed``, except ``emergency_stop()`` from another thread while
        this waits for the adapter's ``disconnect()``: it still runs, and cuts a slow disconnect short. Afterwards
        ``exit_effect`` says what the disconnect left the robot doing (``EXIT_EFFECTS``), or None.
        """
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
        self._wake_telemetry()

        self._fail_all_pending(ProxyClosed("proxy closed"))

        proxies = self._device_proxies
        for name in list(proxies):
            try:
                proxies[name].close()
            except Exception:  # noqa: BLE001
                logger.exception("proxy: device %r close raised", name)
        proxies.clear()

        # Disconnect before SIGTERM: SIGTERM allows only the supervisor's kill_timeout_s, and on Windows it kills
        # outright.
        self._stop_heartbeats = True
        self._heartbeat_pause.set()
        try:
            effect = self._call("disconnect", (), {}, self._disconnect_timeout_s, last=True)
        except Exception:  # noqa: BLE001
            effect = None
        self.exit_effect = effect if effect in EXIT_EFFECTS else None
        self._stop_keepalives.set()
        self._stop_replies = True
        self._command.wake()
        # A heartbeat ping can slip in meanwhile; fail it so its thread exits.
        self._fail_all_pending(ProxyClosed("proxy closed"))

        if effect == "hold" and type(self).HOLD_NEEDS_THE_PROCESS:
            slug = self._supervisor.robot_name
            logger.warning(HOLD_WORDS["app_end"].format(slug=slug))
            try:
                self._supervisor.leave_holding()
            except Exception:  # noqa: BLE001
                logger.exception("proxy: supervisor.leave_holding() raised during close()")
        else:
            try:
                self._supervisor.stop()
            except Exception:  # noqa: BLE001
                logger.exception("proxy: supervisor.stop() raised during close()")

        # Join the threads before closing their sockets: closing a ZMQ socket during recv is unsafe and can hang
        # context termination. Skip the current thread, since an on_died callback may call close() from it.
        current_thread = threading.current_thread()
        threads = (self._cmd_thread, self._tel_thread, self._heartbeat_thread, self._keepalive_thread)
        for t in threads:
            if t is not current_thread and t.is_alive():
                t.join(timeout=1.0)

        running = [t for t in threads if t is not current_thread and t.is_alive()]
        if running:
            logger.warning("proxy: %s still running after close(); its sockets are left to it",
                           ", ".join(t.name for t in running))
        others_closed = True
        if self._keepalive_thread in running:
            others_closed = False
        else:
            try:
                self._keepalive_socket.close(linger=0)
            except Exception:  # noqa: BLE001
                pass
        if self._tel_thread in running:
            others_closed = False
        else:
            for sock in (self._sub, *self._tel_wake):
                try:
                    sock.close(linger=0)
                except Exception:  # noqa: BLE001
                    pass
        self._command.close(then=self._ctx.term if others_closed else None)

    def __enter__(self) -> AdapterProxy:
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.close()

    def __repr__(self) -> str:
        state = "closed" if self._closed else "open"
        return (
            f"<AdapterProxy[{self._adapter_class_name}] {state} "
            f"cmd={self._endpoints.cmd}>"
        )

_proxy_class_cache: dict[type, type[AdapterProxy]] = {}

def build_proxy_class(adapter_cls: type) -> type[AdapterProxy]:
    """Return the ``AdapterProxy`` subclass mirroring ``adapter_cls``, cached per class.

    Each public method becomes a ``*args, **kwargs`` stub that keeps the original name and docstring.
    """
    if adapter_cls in _proxy_class_cache:
        return _proxy_class_cache[adapter_cls]

    method_names = _discover_rpc_methods(adapter_cls)
    stubs: dict[str, Any] = {}
    for name in method_names:
        source_method = getattr(adapter_cls, name, None)
        stubs[name] = _make_stub(name, source_method)

    proxy_class_name = f"{adapter_cls.__name__}Proxy"
    # This class's own declaration only: a subclass that closes otherwise is never opted in by inheritance.
    stubs["HOLDS_WHEN_LATCHED"] = vars(adapter_cls).get("HOLDS_WHEN_LATCHED") is True
    # Inherited, unlike the one above: the hold marker is meant to be.
    stubs["HOLD_NEEDS_THE_PROCESS"] = getattr(adapter_cls, "HOLD_NEEDS_THE_PROCESS", False) is True
    proxy_cls = type(proxy_class_name, (AdapterProxy,), stubs)
    proxy_cls.__module__ = adapter_cls.__module__
    proxy_cls.__doc__ = (
        f"Proxy for {adapter_cls.__name__} — same method surface, "
        f"marshaled over ZMQ to an isolated subprocess."
    )

    _proxy_class_cache[adapter_cls] = proxy_cls
    return proxy_cls

def _discover_rpc_methods(target_cls: type, local_only: frozenset[str] = _LOCAL_ONLY) -> list[str]:
    found: set[str] = set()
    for cls in inspect.getmro(target_cls):
        if cls is object:
            continue
        for name, value in cls.__dict__.items():
            if name in local_only:
                continue
            if name.startswith("_"):
                continue
            if isinstance(value, property):
                continue
            if callable(value) or isinstance(value, (staticmethod, classmethod)):
                found.add(name)
    return sorted(found)

def _make_stub(method_name: str, source: Any, owner: str = "AdapterProxy") -> Callable[..., Any]:
    def stub(self: Any, *args: Any, **kwargs: Any) -> Any:
        return self._rpc(method_name, *args, **kwargs)

    stub.__name__ = method_name
    stub.__qualname__ = f"{owner}.{method_name}"
    if source is not None and hasattr(source, "__doc__"):
        stub.__doc__ = source.__doc__
    return stub

def build_proxy(
    adapter_cls: type,
    supervisor: AdapterSupervisor,
    endpoints: SubprocessEndpoints,
    **proxy_kwargs: Any,
) -> AdapterProxy:
    """Return a live proxy for ``adapter_cls`` bound to the already-started ``supervisor``.

    ``disconnect_timeout_s`` and ``rpc_timeout_s`` default to the adapter's ``DISCONNECT_TIMEOUT_S`` and
    ``RPC_TIMEOUT_S``.
    """
    if proxy_kwargs.get("disconnect_timeout_s") is None:
        proxy_kwargs["disconnect_timeout_s"] = float(
            getattr(adapter_cls, "DISCONNECT_TIMEOUT_S", DEFAULT_DISCONNECT_TIMEOUT_S)
        )
    if proxy_kwargs.get("rpc_timeout_s") is None:
        proxy_kwargs["rpc_timeout_s"] = float(getattr(adapter_cls, "RPC_TIMEOUT_S", DEFAULT_RPC_TIMEOUT_S))
    proxy_cls = build_proxy_class(adapter_cls)
    return proxy_cls(
        supervisor=supervisor,
        endpoints=endpoints,
        adapter_class_name=adapter_cls.__name__,
        **proxy_kwargs,
    )

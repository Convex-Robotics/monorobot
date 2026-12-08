"""DeviceProxy: in-process handle to a device running in its own subprocess.

Device methods are RPC stubs over DEALER/ROUTER. Streaming devices also offer ``latest_frame()``, which reads the
newest frame from the device's shared-memory ring.
"""

from __future__ import annotations

import itertools
import logging
import threading
from concurrent.futures import Future, InvalidStateError
from typing import Any

import numpy as np
import zmq

from monorobot.hal.command_thread import CommandThread
from monorobot.hal.device_supervisor import (
    DeviceEndpoints,
    DeviceSupervisor,
)
from monorobot.hal.health import ComponentHealth
from monorobot.hal.proxy import (
    ProxyClosed,
    RpcTimeoutError,
    _discover_rpc_methods,
    _make_stub,
    _resolve_exception,
)
from monorobot.hal.rpc_protocol import (
    Request,
    decode_response,
    encode_request,
)
from monorobot.hal.shm_transport import SharedFrameBuffer
from monorobot.hal.supervisor import AdapterProcessDied

logger = logging.getLogger(__name__)

_LOCAL_ONLY: frozenset[str] = frozenset({
    "__init__", "__del__", "__enter__", "__exit__",
    "get_metadata", "discover", "latest_frame", "latest_frame_view",
})

class DeviceProxy:
    """In-process handle to a device running in an isolated subprocess."""

    def __init__(
        self,
        *,
        supervisor: DeviceSupervisor,
        endpoints: DeviceEndpoints,
        device_class_name: str,
        device_role_name: str,
        device_kind: str,
        rpc_timeout_s: float = 30.0,
    ) -> None:
        self._supervisor = supervisor
        self._endpoints = endpoints
        self._device_class_name = device_class_name
        self._device_role_name = device_role_name
        self._device_kind = device_kind
        self._rpc_timeout_s = rpc_timeout_s

        self._id_counter = itertools.count(1)
        self._pending: dict[int, Future] = {}
        self._pending_lock = threading.Lock()
        self._closed = False
        # Outlives _closed: close() still needs the reply to its "disconnect" call.
        self._stop_replies = False
        self._failed = False
        self._last_reply_id: int | None = None
        self._close_lock = threading.Lock()

        self._ctx = zmq.Context()

        # The command thread is the DEALER's only user: libzmq sockets are not thread-safe (see ``command_thread``).
        self._dealer = self._ctx.socket(zmq.DEALER)
        self._dealer.setsockopt(zmq.LINGER, 0)
        self._dealer.connect(endpoints.cmd)
        self._command = CommandThread(
            self._dealer,
            name=f"devproxy-cmd-{device_role_name}",
            route=lambda payload: self._route_reply(payload),
            wanted=lambda request_id: request_id in self._pending,
            finished=lambda: self._stop_replies,
            on_end=self._command_ended,
        )
        self._cmd_thread = self._command.thread

        self._shm: SharedFrameBuffer | None = None
        self._notify_socket: zmq.Socket | None = None
        self._latest_seq: int = 0
        self._latest_seq_lock = threading.Lock()

        if endpoints.shm_spec is not None:
            self._shm = SharedFrameBuffer.attach(endpoints.shm_spec)
            self._notify_socket = self._ctx.socket(zmq.SUB)
            self._notify_socket.setsockopt(zmq.LINGER, 0)
            self._notify_socket.setsockopt(zmq.RCVTIMEO, 200)
            self._notify_socket.setsockopt(zmq.SUBSCRIBE, b"")
            self._notify_socket.setsockopt(zmq.CONFLATE, 1)
            self._notify_socket.connect(endpoints.notify)

        self._command.start()

        if self._notify_socket is not None:
            self._notify_thread = threading.Thread(
                target=self._notify_recv_loop,
                daemon=True,
                name=f"devproxy-notify-{device_role_name}",
            )
            self._notify_thread.start()
        else:
            self._notify_thread = None

    def _rpc(
        self,
        method: str,
        *args: Any,
        _rpc_timeout_s: float | None = None,
        **kwargs: Any,
    ) -> Any:
        if self._closed:
            raise ProxyClosed(f"DeviceProxy for {self._device_role_name!r} is closed")
        timeout = _rpc_timeout_s if _rpc_timeout_s is not None else self._rpc_timeout_s
        return self._call(method, args, kwargs, timeout)

    def _call(self, method: str, args: tuple, kwargs: dict, timeout: float, *, last: bool = False) -> Any:
        """Send one request and wait for its reply; unlike ``_rpc``, also works while closing.

        ``last`` marks the last reply this proxy reads: the command thread ends once it has routed it.
        """
        self._supervisor.check_alive_or_raise()

        req_id = next(self._id_counter)
        future: Future = Future()
        with self._pending_lock:
            if self._stop_replies:
                raise ProxyClosed(f"DeviceProxy for {self._device_role_name!r} is closed")
            self._pending[req_id] = future
            if last:
                self._last_reply_id = req_id

        try:
            payload = encode_request(
                Request(id=req_id, method=method, args=list(args), kwargs=dict(kwargs))
            )
            if not self._command.hand_over(req_id, payload, stop=False):
                raise ProxyClosed(f"DeviceProxy for {self._device_role_name!r} is closed")

            try:
                response = future.result(timeout=timeout)
            except TimeoutError:
                try:
                    self._supervisor.check_alive_or_raise()
                except AdapterProcessDied:
                    raise
                raise RpcTimeoutError(
                    f"Device RPC {method}(...) did not return within {timeout:.1f}s"
                )
        finally:
            with self._pending_lock:
                self._pending.pop(req_id, None)

        if response.ok:
            return response.result
        exc_cls = _resolve_exception(response.error_type or "RuntimeError")
        raise exc_cls(
            f"[{self._device_class_name}.{method}] {response.error}"
        )

    def _route_reply(self, payload: bytes) -> bool:
        """Hand one Response to its waiting call; True for the last reply."""
        try:
            resp = decode_response(payload)
        except Exception:  # noqa: BLE001
            logger.exception("device proxy: decode failed")
            return False
        with self._pending_lock:
            future = self._pending.pop(resp.id, None)
            last = resp.id == self._last_reply_id
            if last:
                self._stop_replies = True
        if future is not None and not future.done():
            try:
                future.set_result(resp)
            except InvalidStateError:
                pass
        return last

    def _command_ended(self, abnormal: bool) -> None:
        """Runs on the command thread as it ends: no call waiting will get a reply."""
        if abnormal:
            self._failed = True
        with self._pending_lock:
            self._stop_replies = True
        why = "its command thread failed" if abnormal else "is closed"
        self._fail_all_pending(ProxyClosed(f"DeviceProxy for {self._device_role_name!r} {why}"))

    def _fail_all_pending(self, exc: Exception) -> None:
        with self._pending_lock:
            pending = dict(self._pending)
            self._pending.clear()
        for fut in pending.values():
            if not fut.done():
                try:
                    fut.set_exception(exc)
                except InvalidStateError:
                    pass

    def _notify_recv_loop(self) -> None:
        assert self._notify_socket is not None
        while not self._closed:
            try:
                payload = self._notify_socket.recv()
            except zmq.error.Again:
                continue
            except (zmq.error.ContextTerminated, zmq.error.ZMQError):
                break
            if len(payload) >= 8:
                seq = int.from_bytes(payload[:8], "little", signed=False)
                with self._latest_seq_lock:
                    if seq > self._latest_seq:
                        self._latest_seq = seq

    def latest_frame(self) -> tuple[np.ndarray | None, int]:
        """Return ``(frame_copy, seq)`` for the newest frame, or ``(None, 0)`` before the first one.

        Raises ``RuntimeError`` for a device that does not stream (a speaker); check :meth:`has_stream` first.
        """
        if self._shm is None:
            raise RuntimeError(
                f"Device {self._device_role_name!r} ({self._device_class_name}) "
                "does not stream frames: use RPC methods (get_reading, etc.) "
                "or check .has_stream before calling."
            )
        return self._shm.latest()

    def latest_frame_view(self) -> tuple[np.ndarray | None, int]:
        """Zero-copy view of the newest frame; drop it before closing the proxy.

        See :meth:`SharedFrameBuffer.latest_view` for the constraints.
        """
        if self._shm is None:
            raise RuntimeError(
                f"Device {self._device_role_name!r} does not stream frames"
            )
        return self._shm.latest_view()

    def has_stream(self) -> bool:
        """True if this device streams frames via SHM (cameras, mics, LiDARs)."""
        return self._shm is not None

    def get_metadata(self) -> dict[str, Any]:
        """Device description, served locally without a round trip. ``pid`` is the device's own process."""
        proc = getattr(self._supervisor, "proc", None)
        return {
            "kind": self._device_kind,
            "name": self._device_role_name,
            "driver": self._device_class_name,
            "connected": self.is_connected_proxy(),
            "isolated": True,
            "pid": proc.pid if proc is not None else None,
            "endpoints": {
                "cmd": self._endpoints.cmd,
                "notify": self._endpoints.notify,
                "shm": self._endpoints.shm_spec.to_dict()
                       if self._endpoints.shm_spec else None,
            },
        }

    def is_connected_proxy(self) -> bool:
        """True while the proxy is open, its command thread working, and its subprocess alive."""
        return self._supervisor.is_alive() and not self._closed and not self._failed

    def get_health(self) -> ComponentHealth:
        """Health of this device's subprocess.

        ``missed_heartbeats`` stays 0: devices are not pinged; only the adapter is.
        """
        return ComponentHealth.from_supervisor(self._supervisor)

    def close(self) -> None:
        """Disconnect the device, stop its subprocess, and release the sockets. Idempotent."""
        with self._close_lock:
            if self._closed:
                return
            self._closed = True

        self._fail_all_pending(ProxyClosed("device proxy closed"))

        # Disconnect before SIGTERM, so a camera or microphone releases its hardware cleanly.
        try:
            self._call("disconnect", (), {}, 2.0, last=True)
        except Exception:  # noqa: BLE001
            pass
        self._stop_replies = True
        self._command.wake()

        try:
            self._supervisor.stop()
        except Exception:  # noqa: BLE001
            logger.exception("device proxy: supervisor.stop() raised")

        # Join the threads before closing their sockets: closing a libzmq socket under a thread inside recv()
        # aborts the whole process (SIGABRT). A thread still running after its join keeps its sockets.
        current_thread = threading.current_thread()
        threads = [t for t in (self._cmd_thread, self._notify_thread) if t is not None and t is not current_thread]
        for t in threads:
            if t.is_alive():
                t.join(timeout=1.0)
        running = [t for t in threads if t.is_alive()]
        if running:
            logger.warning("device proxy: %s still running after close(); its sockets are left to it",
                           ", ".join(t.name for t in running))

        if self._shm is not None:
            try:
                self._shm.close()
            except Exception:  # noqa: BLE001
                pass
        others_closed = True
        if self._notify_socket is not None:
            if self._notify_thread in running:
                others_closed = False
            else:
                try:
                    self._notify_socket.close(linger=0)
                except Exception:  # noqa: BLE001
                    pass
        self._command.close(then=self._ctx.term if others_closed else None)

    def __enter__(self) -> DeviceProxy:
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.close()

    def __repr__(self) -> str:
        state = "closed" if self._closed else "open"
        stream = " streaming" if self._shm is not None else ""
        return (
            f"<DeviceProxy[{self._device_class_name}] {self._device_role_name!r} "
            f"{state}{stream}>"
        )

_proxy_class_cache: dict[type, type[DeviceProxy]] = {}

def build_device_proxy_class(device_cls: type) -> type[DeviceProxy]:
    """Return the ``DeviceProxy`` subclass mirroring ``device_cls``, cached per class."""
    if device_cls in _proxy_class_cache:
        return _proxy_class_cache[device_cls]

    method_names = _discover_rpc_methods(device_cls, _LOCAL_ONLY)
    stubs: dict[str, Any] = {}
    for name in method_names:
        source = getattr(device_cls, name, None)
        stubs[name] = _make_stub(name, source, owner="DeviceProxy")

    cls_name = f"{device_cls.__name__}Proxy"
    proxy_cls = type(cls_name, (DeviceProxy,), stubs)
    proxy_cls.__module__ = device_cls.__module__
    proxy_cls.__doc__ = (
        f"Proxy for {device_cls.__name__} — same method surface, "
        "marshaled over ZMQ + shared memory to an isolated subprocess."
    )
    _proxy_class_cache[device_cls] = proxy_cls
    return proxy_cls

def build_device_proxy(
    device_cls: type,
    supervisor: DeviceSupervisor,
    endpoints: DeviceEndpoints,
    *,
    device_role_name: str,
    device_kind: str,
) -> DeviceProxy:
    """Return a live proxy for ``device_cls`` bound to the already-started ``supervisor``."""
    proxy_cls = build_device_proxy_class(device_cls)
    return proxy_cls(
        supervisor=supervisor,
        endpoints=endpoints,
        device_class_name=device_cls.__name__,
        device_role_name=device_role_name,
        device_kind=device_kind,
    )

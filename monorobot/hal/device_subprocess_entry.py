"""Device subprocess entry point, spawned by ``DeviceSupervisor``: one process per attached device.

Serves RPC on a ROUTER socket. A streaming device also fills a ``SharedFrameBuffer`` and announces each new frame's
seq as 8 little-endian bytes on a PUB socket. Ready line: ``DEVICE_READY <cmd> <notify | none> <shm_spec_json>``.
"""

from __future__ import annotations

import argparse
import importlib
import json
import logging
import signal
import sys
import threading
import time
import traceback
from typing import Any

import numpy as np
import zmq

from monorobot.devices.base import Device, Sensor
from monorobot.hal.rpc_protocol import (
    Response,
    decode_request,
    encode_response,
)
from monorobot.hal.shm_transport import SharedFrameBuffer
from monorobot.hal.subprocess_entry import (
    _CALL_RETURN_GRACE_S,
    EXIT_APP_GONE,
    _bind,
    _cleanup_ipc_files,
    _configure_logging,
    _exit_after,
    _load_module_from_file,
    _quiet_closed_output,
    _report,
    _watch_for_app_exit,
    _write_line,
)
from monorobot.hal.supervisor import deserialize_adapter_kwargs
from monorobot.proc import unblock_signals

logger = logging.getLogger(__name__)

_READY_PREFIX = "DEVICE_READY "

_FORBIDDEN_METHODS: frozenset[str] = frozenset({
    "__init__", "__del__", "__enter__", "__exit__",
})

class DeviceRpcServer:
    """RPC loop, plus a stream loop for streaming devices, for one isolated device."""

    def __init__(
        self,
        *,
        device: Device,
        stream_shape: tuple[int, ...] | None,
        stream_dtype: str | None,
        stream_slots: int,
        tel_hz: float,
        cmd_port: int | None,
        notify_port: int | None,
    ) -> None:
        self.device = device
        self.tel_hz = float(tel_hz)
        self._running = False
        self._shutdown_asked = False
        self._stream_thread: threading.Thread | None = None
        self.app_gone: str | None = None
        self._app_gone_lock = threading.Lock()

        self.ctx = zmq.Context.instance()
        endpoint_name = f"device_{device.name}"

        self.cmd_socket = self.ctx.socket(zmq.ROUTER)
        self.cmd_socket.setsockopt(zmq.RCVTIMEO, 200)
        self.cmd_socket.setsockopt(zmq.LINGER, 0)
        self.cmd_endpoint = _bind(self.cmd_socket, endpoint_name, "cmd", cmd_port)

        self.shm_buffer: SharedFrameBuffer | None = None
        self.shm_spec_dict: dict[str, Any] = {}
        self.notify_socket: zmq.Socket | None = None
        self.notify_endpoint: str = ""

        if stream_shape is not None and stream_dtype is not None:
            self.shm_buffer = SharedFrameBuffer.create(
                shape=tuple(stream_shape),
                dtype=np.dtype(stream_dtype),
                num_slots=stream_slots,
            )
            self.shm_spec_dict = self.shm_buffer.spec().to_dict()

            self.notify_socket = self.ctx.socket(zmq.PUB)
            self.notify_socket.setsockopt(zmq.LINGER, 0)
            self.notify_socket.setsockopt(zmq.SNDHWM, 16)  # drop under back-pressure
            self.notify_endpoint = _bind(
                self.notify_socket, endpoint_name, "notify", notify_port,
            )

    def run(self) -> None:
        self._running = self.app_gone is None and not self._shutdown_asked
        if not _write_line(
            sys.stdout,
            f"{_READY_PREFIX}{self.cmd_endpoint} "
            f"{self.notify_endpoint or 'none'} "
            f"{json.dumps(self.shm_spec_dict)}",
        ):
            self.stop_because_app_is_gone("the app stopped reading this device's output")

        if self.shm_buffer is not None:
            self._stream_thread = threading.Thread(
                target=self._stream_loop,
                daemon=True,
                name=f"devrpc-stream-{self.device.name}",
            )
            self._stream_thread.start()

        try:
            self._cmd_loop()
        finally:
            self._teardown()

    def shutdown(self) -> None:
        self._shutdown_asked = True
        self._running = False

    def stop_because_app_is_gone(self, reason: str) -> None:
        """End serving because the app that uses this device is gone. Safe from any thread; only the first call acts."""
        with self._app_gone_lock:
            if self.app_gone is not None:
                return
            self.app_gone = reason
        self._running = False
        _report(f"monorobot device {self.device.name}: {reason}, so this device process is exiting.")

    def _teardown(self) -> None:
        try:
            self.cmd_socket.close(linger=0)
        except Exception:  # noqa: BLE001
            pass
        if self.notify_socket is not None:
            try:
                self.notify_socket.close(linger=0)
            except Exception:  # noqa: BLE001
                pass
        if self.shm_buffer is not None:
            try:
                self.shm_buffer.close()
            except Exception:  # noqa: BLE001
                pass
        try:
            self.ctx.term()
        except Exception:  # noqa: BLE001
            pass

    def _cmd_loop(self) -> None:
        while self._running:
            try:
                frames = self.cmd_socket.recv_multipart()
            except zmq.error.Again:
                continue
            except zmq.error.ContextTerminated:
                break

            if len(frames) < 2:
                continue
            identity = frames[0]
            payload = frames[-1]
            response_bytes = self._handle_request(payload)
            try:
                self.cmd_socket.send_multipart([identity, response_bytes])
            except zmq.error.ContextTerminated:
                break
            except Exception:  # noqa: BLE001
                logger.exception("DeviceRpcServer send failed")

    def _handle_request(self, payload: bytes) -> bytes:
        req_id = -1
        try:
            req = decode_request(payload)
            req_id = req.id
            result = self._dispatch(req.method, req.args, req.kwargs)
            return encode_response(Response(id=req_id, ok=True, result=result))
        except Exception as exc:  # noqa: BLE001
            tb = traceback.format_exc(limit=8)
            return encode_response(Response(
                id=req_id, ok=False, result=None,
                error=f"{exc}\n{tb}", error_type=type(exc).__name__,
            ))

    def _dispatch(self, method: str, args: list, kwargs: dict) -> Any:
        if method == "_ping":
            return {"kind": self.device.KIND, "name": self.device.name}
        if method in _FORBIDDEN_METHODS or method.startswith("_"):
            raise PermissionError(
                f"Method {method!r} not callable over device RPC"
            )
        if not hasattr(self.device, method):
            raise AttributeError(
                f"{type(self.device).__name__} has no method {method!r}"
            )
        fn = getattr(self.device, method)
        return fn(*args, **kwargs)

    def _stream_loop(self) -> None:
        assert self.shm_buffer is not None
        assert self.notify_socket is not None

        if not isinstance(self.device, Sensor):
            logger.warning(
                "DeviceRpcServer: device %s isn't a Sensor — stream loop skipped",
                self.device.name,
            )
            return

        interval = 1.0 / self.tel_hz
        next_tick = time.monotonic()
        while self._running:
            next_tick += interval
            try:
                reading = self.device.get_reading()
                if not isinstance(reading, np.ndarray):
                    logger.debug(
                        "DeviceRpcServer: reading is %s, not ndarray — skipping stream frame",
                        type(reading).__name__,
                    )
                else:
                    seq = self.shm_buffer.publish(reading)
                    try:
                        self.notify_socket.send(
                            seq.to_bytes(8, "little", signed=False),
                            flags=zmq.NOBLOCK,
                        )
                    except zmq.error.Again:
                        pass
            except Exception as exc:  # noqa: BLE001
                logger.debug(
                    "DeviceRpcServer stream_loop: get_reading raised (%s)",
                    exc,
                )

            now = time.monotonic()
            sleep_for = next_tick - now
            if sleep_for > 0:
                time.sleep(sleep_for)
            else:
                next_tick = now

def _parse_shape(s: str | None) -> tuple[int, ...] | None:
    if not s:
        return None
    return tuple(int(x) for x in s.split(","))

def main(argv: list[str] | None = None) -> int:
    """CLI entry for ``python -m monorobot.hal.device_subprocess_entry``; returns the exit code."""
    parser = argparse.ArgumentParser(
        prog="monorobot.hal.device_subprocess_entry",
        description="Run an isolated device in its own subprocess.",
    )
    parser.add_argument("--device-module", required=True)
    parser.add_argument("--device-class", required=True)
    parser.add_argument(
        "--kwargs-json", default="{}",
        help="JSON dict of device constructor kwargs",
    )
    parser.add_argument("--cmd-port", type=int, default=None)
    parser.add_argument("--notify-port", type=int, default=None)
    parser.add_argument("--tel-hz", type=float, default=60.0)
    parser.add_argument(
        "--stream-shape", default=None,
        help='Comma-separated ints, e.g. "480,640,3". Omit for non-streaming devices.',
    )
    parser.add_argument("--stream-dtype", default=None)
    parser.add_argument("--stream-slots", type=int, default=3)
    parser.add_argument(
        "--watch-stdin", action="store_true",
        help="Disconnect the device and exit once stdin closes (the app that holds it has ended)",
    )
    args = parser.parse_args(argv)

    _configure_logging()
    # Handlers first, then the unblock, before any thread starts: a SIGTERM or SIGINT that arrives while the device
    # loads and connects is noted, so serving never begins and the device still disconnects.
    asked: list[int] = []
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda signum, _frame: asked.append(signum))
    unblocked = unblock_signals((signal.SIGTERM, signal.SIGINT))
    if unblocked:
        logger.debug("device_subprocess_entry: signals %s were blocked by the process that started this one; "
                     "unblocked", unblocked)

    try:
        kwargs = deserialize_adapter_kwargs(args.kwargs_json)
    except Exception as exc:  # noqa: BLE001
        print(f"device_subprocess_entry: bad --kwargs-json: {exc}", file=sys.stderr)
        return 2

    try:
        if args.device_module.startswith("@file:"):
            module = _load_module_from_file(
                args.device_module[len("@file:"):], kind="Device", module_prefix="_monorobot_devscript_",
            )
        else:
            module = importlib.import_module(args.device_module)
        cls = getattr(module, args.device_class)
    except Exception as exc:  # noqa: BLE001
        print(
            f"device_subprocess_entry: could not import "
            f"{args.device_module}.{args.device_class}: {exc}",
            file=sys.stderr,
        )
        traceback.print_exc(file=sys.stderr)
        return 3

    if not isinstance(cls, type) or not issubclass(cls, Device):
        print(
            f"device_subprocess_entry: {cls} is not a Device subclass",
            file=sys.stderr,
        )
        return 3

    try:
        device = cls(**kwargs)
    except Exception as exc:  # noqa: BLE001
        print(
            f"device_subprocess_entry: {args.device_class}(**kwargs) failed: {exc}",
            file=sys.stderr,
        )
        traceback.print_exc(file=sys.stderr)
        return 3

    logger.info(
        "device_subprocess_entry: connecting device %s(%s)",
        args.device_class, device.name,
    )
    try:
        connected = device.connect()
    except Exception as exc:  # noqa: BLE001
        print(f"device_subprocess_entry: device.connect() raised: {exc}",
              file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        return 4
    if not connected:
        print(
            f"device_subprocess_entry: device.connect() returned False for "
            f"{args.device_class}",
            file=sys.stderr,
        )
        return 5

    server = DeviceRpcServer(
        device=device,
        stream_shape=_parse_shape(args.stream_shape),
        stream_dtype=args.stream_dtype,
        stream_slots=args.stream_slots,
        tel_hz=args.tel_hz,
        cmd_port=args.cmd_port,
        notify_port=args.notify_port,
    )

    def _signal_handler(signum: int, _frame: Any) -> None:
        logger.info(
            "device_subprocess_entry: signal %d received, shutting down",
            signum,
        )
        server.shutdown()

    signal.signal(signal.SIGTERM, _signal_handler)
    signal.signal(signal.SIGINT, _signal_handler)
    if asked:
        logger.info("device_subprocess_entry: signal %d received before serving began, shutting down", asked[0])
        server.shutdown()

    if args.watch_stdin:
        def _app_gone(reason: str) -> None:
            # A device that hangs in disconnect() must not keep the process alive forever.
            _exit_after(_CALL_RETURN_GRACE_S, f"monorobot device {device.name}")
            server.stop_because_app_is_gone(reason)

        _watch_for_app_exit(_app_gone)

    try:
        server.run()
    finally:
        logger.info("device_subprocess_entry: disconnecting %s", args.device_class)
        try:
            device.disconnect()
        except Exception:  # noqa: BLE001
            logger.exception("device.disconnect() raised")
        _cleanup_ipc_files(server.cmd_endpoint, server.notify_endpoint)

    if server.app_gone is not None:
        _quiet_closed_output()
        return EXIT_APP_GONE
    return 0

if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

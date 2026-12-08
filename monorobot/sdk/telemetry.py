"""``TelemetryStream``: background subscriber that keeps the latest ``TelemetryFrame`` (``robot.telemetry``)."""

from __future__ import annotations

import threading

import zmq

from monorobot.hal.protocol import TelemetryFrame


class TelemetryStream:
    """Subscribes to the HALServer's telemetry PUB socket in a daemon thread and caches the latest frame."""

    def __init__(self, tel_port: int) -> None:
        self._latest: TelemetryFrame | None = None
        self._lock = threading.Lock()
        self._ctx = zmq.Context()
        self._socket = self._ctx.socket(zmq.SUB)
        self._socket.setsockopt_string(zmq.SUBSCRIBE, "")
        self._socket.setsockopt(zmq.RCVTIMEO, 1000)
        self._socket.connect(f"tcp://127.0.0.1:{tel_port}")
        self._running = True
        self._thread = threading.Thread(target=self._recv_loop, daemon=True)
        self._thread.start()

    @property
    def latest(self) -> TelemetryFrame | None:
        """The most recent frame, or ``None`` before the first one arrives. Thread-safe."""
        with self._lock:
            return self._latest

    def _recv_loop(self) -> None:
        while self._running:
            try:
                raw = self._socket.recv_json()
                frame = TelemetryFrame(**raw)
                with self._lock:
                    self._latest = frame
            except zmq.error.Again:
                continue
            except zmq.error.ContextTerminated:
                break

    def stop(self) -> None:
        """Stop the thread (waits up to 2 s) and release ZMQ resources. Not reusable afterwards."""
        self._running = False
        self._thread.join(timeout=2.0)
        self._socket.close()
        self._ctx.term()

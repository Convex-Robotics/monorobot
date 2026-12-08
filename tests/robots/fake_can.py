"""A stand-in for python-can, so a CAN driver runs in the test environment with no python-can and no bus."""

from __future__ import annotations

import queue
import threading
import time
import types
from collections.abc import Callable
from typing import Any, NamedTuple, Protocol

from tests.robots.record import Recorder


class Frame(NamedTuple):
    arbitration_id: int
    data: bytes
    is_extended_id: bool = False
    is_fd: bool = False
    bitrate_switch: bool = False


class CanResponder(Protocol):
    def on_frame(self, frame: Frame) -> list[Frame]: ...
    def periodic(self) -> list[Frame]: ...


def fake_can_module(responder: CanResponder, recorder: Recorder, *, moves: Callable[[Frame], bool],
                    period_s: float = 0.005) -> types.ModuleType:
    """Bus.send records each frame and queues the responder's answers; Bus.recv returns them, then periodic frames."""
    module = types.ModuleType("can")

    class CanError(Exception):
        pass

    class Message:
        def __init__(self, arbitration_id: int = 0, data: Any = b"", is_extended_id: bool = False,
                     timestamp: float | None = None, is_fd: bool = False, bitrate_switch: bool = False,
                     **_: Any) -> None:
            self.arbitration_id = int(arbitration_id)
            self.data = bytearray(data)
            self.dlc = len(self.data)
            self.is_extended_id = bool(is_extended_id)
            self.is_fd = bool(is_fd)
            self.bitrate_switch = bool(bitrate_switch)
            self.timestamp = time.time() if timestamp is None else timestamp

        def __repr__(self) -> str:
            return f"Message(0x{self.arbitration_id:x}, {bytes(self.data).hex()})"

    class Bus:
        def __init__(self, channel: Any = None, interface: str | None = None, bitrate: int | None = None,
                     fd: bool = False, data_bitrate: int | None = None, **kwargs: Any) -> None:
            self.channel = channel
            self.interface = interface
            self.bitrate = bitrate
            self.fd = bool(fd)
            self.data_bitrate = data_bitrate
            self.kwargs = kwargs
            self._inbox: queue.Queue[Frame] = queue.Queue()
            self._halt = threading.Event()
            self.is_shutdown = False
            self._thread = threading.Thread(target=self._push, daemon=True, name="fake-can-bus")
            self._thread.start()

        def _push(self) -> None:
            while not self._halt.wait(period_s):
                for frame in responder.periodic():
                    self._inbox.put(frame)

        def send(self, msg: Message, timeout: float | None = None) -> None:
            if self.is_shutdown:
                raise CanError("the bus is shut down")
            frame = Frame(msg.arbitration_id, bytes(msg.data), msg.is_extended_id,
                          bool(getattr(msg, "is_fd", False)), bool(getattr(msg, "bitrate_switch", False)))
            recorder.add("can", f"0x{frame.arbitration_id:x}", (frame.data,), moves=moves(frame))
            for answer in responder.on_frame(frame):
                self._inbox.put(answer)

        def recv(self, timeout: float | None = None) -> Message | None:
            if self.is_shutdown:
                return None
            try:
                frame = self._inbox.get(timeout=timeout) if timeout != 0 else self._inbox.get_nowait()
            except queue.Empty:
                return None
            return Message(frame.arbitration_id, frame.data, frame.is_extended_id, is_fd=frame.is_fd,
                           bitrate_switch=frame.bitrate_switch)

        def shutdown(self) -> None:
            self.is_shutdown = True
            self._halt.set()
            if self._thread is not threading.current_thread():
                self._thread.join(timeout=1.0)

        def __enter__(self) -> Bus:
            return self

        def __exit__(self, *exc: object) -> None:
            self.shutdown()

    interface = types.ModuleType("can.interface")
    interface.Bus = Bus  # type: ignore[attr-defined]
    module.Bus = Bus  # type: ignore[attr-defined]
    module.Message = Message  # type: ignore[attr-defined]
    module.CanError = CanError  # type: ignore[attr-defined]
    module.interface = interface  # type: ignore[attr-defined]
    return module


__all__ = ["CanResponder", "Frame", "fake_can_module"]

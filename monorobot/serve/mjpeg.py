"""The camera preview answer: a camera's pictures as ``multipart/x-mixed-replace``, one JPEG per part.

Between pictures the stream yields an empty chunk every half second, so the server can see that serve is
stopping or that the client left.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator

from monorobot.opencv import load_cv2
from monorobot.serve.api import ApiError
from monorobot.serve.frames import FrameHubs, NoCamera
from monorobot.serve.request import BinaryReply

BOUNDARY = "mrframe"
CONTENT_TYPE = f"multipart/x-mixed-replace; boundary={BOUNDARY}"
FIRST_WAIT_S = 1.0
IDLE_S = 0.5


def no_camera(detail: str) -> ApiError:
    return ApiError(404, "no_camera", "No camera on this robot.", detail)


def part(jpeg: bytes) -> bytes:
    head = f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpeg)}\r\n\r\n"
    return head.encode("ascii") + jpeg + b"\r\n"


def require_encoder() -> None:
    try:
        load_cv2()
    except Exception as exc:  # noqa: BLE001 - missing, or a broken install
        raise ApiError(500, "internal", "Something went wrong in the engine.",
                       f"OpenCV is missing, so serve can't show camera pictures: {exc}") from exc


def stream(
    frames: FrameHubs,
    index: int,
    *,
    closing: threading.Event,
    first_wait_s: float = FIRST_WAIT_S,
    idle_s: float = IDLE_S,
) -> Iterator[bytes]:
    """Camera ``index``'s pictures as parts. Subscribes on the first ``next()``: ``404 no_camera`` raised there."""
    try:
        sub = frames.subscribe(index)
    except NoCamera as exc:
        raise no_camera(str(exc) or f"camera {index} didn't open") from exc
    try:
        frame = sub.next(first_wait_s)
        yield part(frame.jpeg) if frame is not None else b""
        while not closing.is_set():
            frame = sub.next(idle_s)
            if frame is not None:
                yield part(frame.jpeg)
            elif sub.ended:
                return
            else:
                yield b""
    finally:
        sub.close()


def reply(frames: FrameHubs, index: int, *, closing: threading.Event) -> BinaryReply:
    require_encoder()
    return BinaryReply(200, CONTENT_TYPE, stream(frames, index, closing=closing))


__all__ = ["BOUNDARY", "CONTENT_TYPE", "no_camera", "part", "reply", "require_encoder", "stream"]

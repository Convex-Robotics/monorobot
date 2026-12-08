"""The cameras AVFoundation lists, and the order OpenCV numbers them in on macOS. Nothing opens.

OpenCV's AVFoundation backend (``cap_avfoundation_mac.mm``, 4.9 through 4.13) takes the video devices
plus the muxed ones, sorts them by ``uniqueID``, and opens slot ``n`` of that list. Listing starts no
capture session, so no camera light turns on and macOS asks no camera permission.
"""

from __future__ import annotations

import contextlib
import ctypes
import functools
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Protocol

LIBOBJC = "/usr/lib/libobjc.A.dylib"
AVFOUNDATION = "/System/Library/Frameworks/AVFoundation.framework/AVFoundation"
# OpenCV's two lists, in its order.
MEDIA_TYPES = ("AVMediaTypeVideo", "AVMediaTypeMuxed")
# The deviceType of a Mac's own camera (macOS 10.15 and later). A USB camera is AVCaptureDeviceTypeExternal.
BUILT_IN_TYPE = "AVCaptureDeviceTypeBuiltInWideAngleCamera"


class Unavailable(Exception):
    """AVFoundation can't be asked: not macOS, or the runtime, the framework, a class or a symbol is missing."""


@dataclass(frozen=True)
class CaptureDevice:
    """One camera as ``+[AVCaptureDevice devicesWithMediaType:]`` lists it."""

    name: str
    unique_id: str | None
    model_id: str | None
    # None before macOS 10.15.
    device_type: str | None = None
    built_in: bool | None = None


def opencv_sort_key(unique_id: str | None) -> bytes:
    """Sorts as OpenCV does: ``[d1.uniqueID compare:d2.uniqueID]``.

    ``compare:`` with no options is case sensitive and goes by UTF-16 units, which is what
    comparing the UTF-16 big-endian bytes does.
    """
    return (unique_id or "").encode("utf-16-be")


class Runtime(Protocol):
    """The few Objective-C questions the listing asks. ``_ObjC`` asks the real runtime; tests stand in."""

    def pool(self) -> contextlib.AbstractContextManager[None]: ...

    def media_devices(self, media_type: str) -> list[Any]: ...

    def text_property(self, obj: Any, name: str) -> str | None: ...

    def constant_text(self, name: str) -> str | None: ...


class _ObjC:
    """libobjc and AVFoundation through ``ctypes``.

    On arm64 ``objc_msgSend`` must be called with the exact types of the method it reaches, so each
    signature gets its own typed function pointer.
    """

    def __init__(self) -> None:
        if sys.platform != "darwin":
            raise Unavailable("AVFoundation is only on macOS")
        try:
            lib = ctypes.CDLL(LIBOBJC)
            self._framework = ctypes.CDLL(AVFOUNDATION)
            for name, restype, argtypes in (
                ("objc_getClass", ctypes.c_void_p, [ctypes.c_char_p]),
                ("sel_registerName", ctypes.c_void_p, [ctypes.c_char_p]),
                ("class_getClassMethod", ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_void_p]),
                ("objc_autoreleasePoolPush", ctypes.c_void_p, []),
                ("objc_autoreleasePoolPop", None, [ctypes.c_void_p]),
            ):
                function = getattr(lib, name)
                function.restype, function.argtypes = restype, argtypes
            send = ctypes.cast(lib.objc_msgSend, ctypes.c_void_p).value
        except (OSError, AttributeError) as exc:
            raise Unavailable(f"could not load the Objective-C runtime or AVFoundation ({exc})") from exc
        self._lib = lib
        # NSUInteger is unsigned long.
        void_p, char_p, ulong = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_ulong
        self._send_id = ctypes.CFUNCTYPE(void_p, void_p, void_p)(send)
        self._send_id_id = ctypes.CFUNCTYPE(void_p, void_p, void_p, void_p)(send)
        self._send_id_index = ctypes.CFUNCTYPE(void_p, void_p, void_p, ulong)(send)
        self._send_count = ctypes.CFUNCTYPE(ulong, void_p, void_p)(send)
        self._send_utf8 = ctypes.CFUNCTYPE(char_p, void_p, void_p)(send)
        self._send_responds = ctypes.CFUNCTYPE(ctypes.c_bool, void_p, void_p, void_p)(send)

    def _sel(self, name: str) -> int:
        return self._lib.sel_registerName(name.encode())

    @contextlib.contextmanager
    def pool(self) -> Iterator[None]:
        """An autorelease pool around the listing: the arrays and strings it gets back go when it ends."""
        token = self._lib.objc_autoreleasePoolPush()
        try:
            yield
        finally:
            self._lib.objc_autoreleasePoolPop(token)

    def _constant(self, name: str) -> int:
        try:
            value = ctypes.c_void_p.in_dll(self._framework, name).value
        except ValueError as exc:
            raise Unavailable(f"AVFoundation has no {name}") from exc
        if not value:
            raise Unavailable(f"AVFoundation's {name} is nil")
        return value

    def constant_text(self, name: str) -> str | None:
        try:
            return self._text(self._constant(name))
        except Unavailable:
            return None

    def _text(self, string: int | None) -> str | None:
        if not string:
            return None
        raw = self._send_utf8(string, self._sel("UTF8String"))
        return raw.decode("utf-8", "replace") if raw is not None else None

    def media_devices(self, media_type: str) -> list[int]:
        device_class = self._lib.objc_getClass(b"AVCaptureDevice")
        if not device_class:
            raise Unavailable("the Objective-C runtime has no AVCaptureDevice")
        selector = self._sel("devicesWithMediaType:")
        if not self._lib.class_getClassMethod(device_class, selector):
            raise Unavailable("AVCaptureDevice has no devicesWithMediaType:")
        array = self._send_id_id(device_class, selector, self._constant(media_type))
        if not array:
            return []
        count = self._send_count(array, self._sel("count"))
        at = self._sel("objectAtIndex:")
        return [self._send_id_index(array, at, index) for index in range(count)]

    def text_property(self, obj: int, name: str) -> str | None:
        selector = self._sel(name)
        if not obj or not self._send_responds(obj, self._sel("respondsToSelector:"), selector):
            return None
        return self._text(self._send_id(obj, selector))


@functools.lru_cache(maxsize=1)
def _runtime() -> _ObjC:
    return _ObjC()


def capture_devices(runtime: Runtime | None = None) -> list[CaptureDevice]:
    """The cameras AVFoundation lists, video devices then muxed ones, in its order. Opens nothing.

    Raises ``Unavailable`` when not on macOS or when AVFoundation cannot be asked.
    """
    objc = runtime if runtime is not None else _runtime()
    devices: list[CaptureDevice] = []
    with objc.pool():
        built_in_type = objc.constant_text(BUILT_IN_TYPE)
        for media_type in MEDIA_TYPES:
            for device in objc.media_devices(media_type):
                device_type = objc.text_property(device, "deviceType") or None
                devices.append(CaptureDevice(
                    name=objc.text_property(device, "localizedName") or "",
                    unique_id=objc.text_property(device, "uniqueID") or None,
                    model_id=objc.text_property(device, "modelID") or None,
                    device_type=device_type,
                    built_in=None if device_type is None or built_in_type is None else device_type == built_in_type,
                ))
    return devices


__all__ = [
    "AVFOUNDATION",
    "BUILT_IN_TYPE",
    "LIBOBJC",
    "MEDIA_TYPES",
    "CaptureDevice",
    "Runtime",
    "Unavailable",
    "capture_devices",
    "opencv_sort_key",
]

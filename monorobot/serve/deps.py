"""Everything serve reaches outside itself, in one place, so tests can swap it."""

from __future__ import annotations

import os
import socket
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from monorobot import switches
from monorobot.serve.events import now_ms
from monorobot.store.auth import DeviceCode, poll_device_flow, start_device_flow
from monorobot.store.github import GitHubClient


def _github(token: str | None) -> GitHubClient:
    return GitHubClient(token)


def _start_device_flow() -> DeviceCode:
    return start_device_flow()


def _poll_device_flow(code: DeviceCode, *, sleep: Callable[[float], None]) -> str:
    return poll_device_flow(code, sleep=sleep)


def _scan_cameras(*, listed: int | None = None, on_probe: Callable[[Any], None] | None = None) -> list[Any]:
    from monorobot.devices.scan import scan_cameras

    return scan_cameras(listed=listed, on_probe=on_probe)


def _camera_names(*, fresh: bool = False) -> list[Any]:
    from monorobot.devices.camera_names import list_names

    return list_names(fresh=fresh)


def _usb_cameras() -> list[Any] | None:
    from monorobot.devices.usb_cameras import usb_cameras

    return usb_cameras()


def _fresh_camera_names() -> list[Any] | None:
    from monorobot.devices.camera_names import fresh_names

    return fresh_names()


def _video_node(index: int) -> bool:
    return os.path.exists(f"/dev/video{index}")


def _camera_source(index: int) -> Any:
    from monorobot.devices.camera.usb import USBCamera

    camera = USBCamera(device_index=index, name=f"preview_{index}")
    return camera if camera.connect() else None


def _comports() -> list[Any]:
    if switches.sim_only():
        return []
    from serial.tools.list_ports import comports

    return list(comports())


def _tcp_connect(host: str, port: int, timeout: float) -> None:
    if switches.sim_only():
        raise OSError("sim only")
    with socket.create_connection((host, port), timeout=timeout):
        pass


def _open_serial(port: str, baud: int, timeout: float) -> Any:
    from monorobot.detect.serial_open import open_quiet

    return open_quiet(port, baud, timeout)


def _driver_python(family: str) -> Path | None:
    from monorobot.serve.driver_python import driver_python

    return driver_python(family)


def _driver_env(family: str) -> Any:
    from monorobot.serve.driver_python import ready_env

    return ready_env(family)


def _run_start_timeout(plan: Any) -> float:
    from monorobot.serve.runs import start_timeout_s

    return start_timeout_s(plan)


def _encode_clip(jpegs: list[bytes], path: Path, fps: float, **kwargs: Any) -> Any:
    from monorobot.video.encode import encode_clip

    return encode_clip(jpegs, path, fps, **kwargs)


def _codec_pin() -> Any:
    from monorobot.video.codec import platform_pin

    return platform_pin()


def _codec_fetch(base_url: str, pin: Any, **kwargs: Any) -> Path:
    from monorobot.video.codec import fetch

    return fetch(base_url, pin, **kwargs)


def _codec_check(choice: Any, **kwargs: Any) -> str:
    from monorobot.video.encode import check

    return check(choice, **kwargs)


def _recorder_argv() -> list[str]:
    """Serve's own ``sys.executable``, never resolved: in the desktop app it is a link in the engine's venv, and
    resolving it would lose the venv."""
    import sys

    from monorobot.video.recorder import MODULE

    return [sys.executable, "-P", "-m", MODULE]


def _backup_exclude(folder: Path) -> None:
    from monorobot.serve.recordings import exclude_from_backups

    exclude_from_backups(folder)


def _disk_free(path: Path) -> int:
    from monorobot.serve.clips import disk_free

    return disk_free(path)


def _spawn(argv: list[str], **kwargs: Any) -> subprocess.Popen:
    from monorobot import proc

    return proc.spawn_group(argv, **kwargs)


class PollDeviceFlow(Protocol):
    def __call__(self, code: DeviceCode, *, sleep: Callable[[float], None]) -> str: ...


class CameraScan(Protocol):
    def __call__(self, *, listed: int | None = None, on_probe: Callable[[Any], None] | None = None) -> list[Any]: ...


class CameraNames(Protocol):
    def __call__(self, *, fresh: bool = False) -> list[Any]: ...


class Spawn(Protocol):
    def __call__(self, argv: list[str], **kwargs: Any) -> subprocess.Popen: ...


class ClipEncoder(Protocol):
    def __call__(self, jpegs: list[bytes], path: Path, fps: float, **kwargs: Any) -> Any: ...


class CodecFetch(Protocol):
    def __call__(self, base_url: str, pin: Any, **kwargs: Any) -> Path: ...


class CodecCheck(Protocol):
    def __call__(self, choice: Any, **kwargs: Any) -> str: ...


@dataclass(frozen=True)
class DeviceFlow:
    """GitHub's browser sign-in with a one-time code.

    ``poll(code, sleep=)`` blocks until the code is approved and returns the token, waiting between polls with
    ``sleep``.
    """

    start: Callable[[], DeviceCode] = _start_device_flow
    poll: PollDeviceFlow = _poll_device_flow


@dataclass(frozen=True)
class ServeDeps:
    clock_ms: Callable[[], int] = now_ms
    github_factory: Callable[[str | None], GitHubClient] = _github
    device_flow: DeviceFlow = field(default_factory=DeviceFlow)
    camera_scan: CameraScan = _scan_cameras
    camera_names: CameraNames = _camera_names
    video_node: Callable[[int], bool] = _video_node
    usb_cameras: Callable[[], list[Any] | None] = _usb_cameras
    fresh_camera_names: Callable[[], list[Any] | None] = _fresh_camera_names
    camera_source: Callable[[int], Any] = _camera_source
    comports: Callable[[], list[Any]] = _comports
    open_serial: Callable[[str, int, float], Any] = _open_serial
    tcp_connect: Callable[[str, int, float], None] = _tcp_connect
    driver_python: Callable[[str], Path | None] = _driver_python
    driver_env: Callable[[str], Any] = _driver_env
    run_start_timeout: Callable[[Any], float] = _run_start_timeout
    spawn: Spawn = _spawn
    clip_encoder: ClipEncoder = _encode_clip
    codec_pin: Callable[[], Any] = _codec_pin
    codec_fetch: CodecFetch = _codec_fetch
    codec_check: CodecCheck = _codec_check
    disk_free: Callable[[Path], int] = _disk_free
    recorder_argv: Callable[[], list[str]] = _recorder_argv
    backup_exclude: Callable[[Path], None] = _backup_exclude


__all__ = ["DeviceFlow", "ServeDeps"]

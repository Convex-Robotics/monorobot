"""The desktop's sound server on Linux, as ``pactl`` describes it: PulseAudio, or PipeWire's PulseAudio service.

On a Linux desktop the sound server holds every sound card, so a raw ALSA device (``hw:1,0``) is busy.
Microphones and speakers go through PortAudio's ``pulse`` device instead, with ``PULSE_SOURCE`` or
``PULSE_SINK`` in the process environment naming the server's source or sink. Nothing here opens a device.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from monorobot import proc

logger = logging.getLogger(__name__)

PACTL = "/usr/bin/pactl"
PACTL_TIMEOUT_S = 3.0
# PortAudio's name for the sound server: the ALSA pulse plugin, from libasound2-plugins.
PORTAUDIO_DEVICE = "pulse"
SOURCE_ENV = "PULSE_SOURCE"
SINK_ENV = "PULSE_SINK"
_ENV_OF_KWARG = {"pulse_source": SOURCE_ENV, "pulse_sink": SINK_ENV}

_SPEC_RE = re.compile(r"\b(\d+)ch\s+(\d+)Hz\b")
# PulseAudio names its devices in printable ASCII with no space.
_NAME_RE = re.compile(r"[!-~]{1,255}")

# Takes ``pactl``'s arguments and returns its output, or None when it failed.
Runner = Callable[[list[str]], str | None]


@dataclass(frozen=True)
class ServerDevice:
    """One of the sound server's sources (a microphone) or sinks (a speaker)."""

    name: str
    description: str
    channels: int
    # 0 when the server says none.
    sample_rate: int
    is_default: bool
    card: str | None


def _pactl(args: list[str]) -> str | None:
    path = PACTL if os.access(PACTL, os.X_OK) else shutil.which("pactl")
    if path is None:
        return None
    try:
        done = proc.run([path, *args], env=proc.child_env({"LC_ALL": "C", "LANG": "C"}), timeout=PACTL_TIMEOUT_S)
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.debug("pactl %s failed: %s", " ".join(args), exc)
        return None
    if done.returncode != 0:
        logger.debug("pactl %s: exit %d: %s", " ".join(args), done.returncode, done.stderr.strip()[:200])
        return None
    return done.stdout


def _json(run: Runner, args: list[str], kind: type) -> Any:
    text = run(["-f", "json", *args])
    if not text:
        return None
    try:
        data = json.loads(text)
    except ValueError:
        logger.debug("pactl %s said something that isn't JSON", " ".join(args))
        return None
    return data if isinstance(data, kind) else None


def _devices(entries: list[Any], default: Any) -> list[ServerDevice] | None:
    found: list[ServerDevice] = []
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
            return None
        properties = entry.get("properties") if isinstance(entry.get("properties"), dict) else {}
        # A monitor source is what a sink plays, not a microphone.
        if properties.get("device.class") == "monitor" or entry["name"].endswith(".monitor"):
            continue
        if not _NAME_RE.fullmatch(entry["name"]):
            logger.debug("left out a sound server device whose name has a space or a control character")
            continue
        spec = _SPEC_RE.search(str(entry.get("sample_specification", "")))
        card = properties.get("alsa.card")
        found.append(ServerDevice(
            name=entry["name"],
            description=str(entry.get("description") or properties.get("device.description") or entry["name"]),
            channels=int(spec.group(1)) if spec else 0,
            sample_rate=int(spec.group(2)) if spec else 0,
            is_default=entry["name"] == default,
            card=str(card) if card is not None else None,
        ))
    return found


def read_server(*, run: Runner | None = None) -> tuple[list[ServerDevice], list[ServerDevice]] | None:
    """``(sources, sinks)`` of the sound server this session reaches, monitors left out; None when none answers.

    Asks ``pactl -f json`` (PulseAudio 15.99 and later), which only answers in a desktop session. None
    too when its answer cannot be read.
    """
    run = run or _pactl
    info = _json(run, ["info"], dict)
    if info is None:
        return None
    sources = _json(run, ["list", "sources"], list)
    sinks = _json(run, ["list", "sinks"], list)
    if sources is None or sinks is None:
        return None
    found_sources = _devices(sources, info.get("default_source_name"))
    found_sinks = _devices(sinks, info.get("default_sink_name"))
    if found_sources is None or found_sinks is None:
        return None
    return found_sources, found_sinks


def process_env(kwargs: Mapping[str, Any]) -> dict[str, str]:
    """The variables a device's own process starts with, from its constructor's ``kwargs``."""
    return {env: str(kwargs[kwarg]) for kwarg, env in _ENV_OF_KWARG.items() if kwargs.get(kwarg) is not None}


def _only_thread() -> bool:
    return threading.active_count() == 1


def name_in_this_process(variable: str, name: str) -> str | None:
    """Make ``variable`` (``PULSE_SOURCE`` or ``PULSE_SINK``) name ``name`` in this process; why not, or None.

    The environment is set only while this is the process's only thread: glibc's ``setenv`` races a
    ``getenv`` in another thread. One name per process: it names every stream on the ``pulse`` device.
    """
    have = os.environ.get(variable)
    if have == name:
        return None
    if have is not None:
        return f"this process's {variable} names {have} already: one per process"
    if not _only_thread():
        return (f"{variable} must be set before other threads start: attach the device to a robot that runs in its "
                "own process (isolate: true), or set the variable before the app starts")
    os.environ[variable] = name
    return None


def known(name: str, kind: str, *, run: Runner | None = None) -> str | None:
    """Why the sound server can't take ``name`` as one of its ``kind`` (``source`` or ``sink``), or None.

    None too when no server answers. PipeWire records from the default device when given a name it does
    not list, so such a name is refused at connect.
    """
    found = read_server(run=run)
    if found is None:
        return None
    devices = found[0] if kind == "source" else found[1]
    if any(device.name == name for device in devices):
        return None
    listed = ", ".join(device.name for device in devices) or "none"
    return f"the sound server has no {kind} {name}; it has: {listed}"


def portaudio_index(devices: list[Any]) -> int | None:
    """The index of PortAudio's ``pulse`` device in ``devices`` (``sounddevice.query_devices()``), or None."""
    return next((i for i, dev in enumerate(devices) if str(dev.get("name", "")) == PORTAUDIO_DEVICE), None)


__all__ = [
    "PACTL",
    "PACTL_TIMEOUT_S",
    "PORTAUDIO_DEVICE",
    "SINK_ENV",
    "SOURCE_ENV",
    "ServerDevice",
    "known",
    "name_in_this_process",
    "portaudio_index",
    "process_env",
    "read_server",
]

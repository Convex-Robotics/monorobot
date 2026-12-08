"""DeviceSupervisor: spawns and monitors one device subprocess (``device_subprocess_entry``).

Same lifecycle as ``AdapterSupervisor``. The ready line has three fields:
``DEVICE_READY <cmd_endpoint> <notify_endpoint | none> <shm_spec_json>``.
"""

from __future__ import annotations

import collections
import json
import logging
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from monorobot.api_keys import strip_keys
from monorobot.devices import sound_server
from monorobot.hal.shm_transport import SharedFrameBufferSpec
from monorobot.hal.supervisor import (
    DEFAULT_READY_TIMEOUT_S,
    AdapterProcessDied,
    ChildLogForwarder,
    SubprocessReadyTimeout,
    SubprocessStartFailure,
    SupervisorError,
    _close_stdin,
    _hold_watchdog_pipe,
    child_log_forwarder,
    driver_ready_floor_s,
    serialize_adapter_kwargs,
    wait_for_exit,
)

logger = logging.getLogger(__name__)

_READY_PREFIX = "DEVICE_READY "
_LOG_RING_LINES = 200

@dataclass
class DeviceEndpoints:
    """What the device subprocess exposes for the proxy to connect to."""
    cmd: str
    notify: str        # "none" if not a streaming device
    shm_spec: SharedFrameBufferSpec | None

@dataclass
class DeviceSupervisor:
    """Manages the lifecycle of one device subprocess.

    ``device_module`` is a dotted module path, or ``@file:<path>`` for a class defined in a directly-run script.
    ``stream_shape`` and ``stream_dtype`` describe one sensor reading; both are None for a device that does not stream.
    """

    device_name: str
    device_module: str
    device_class: str
    device_kwargs: dict[str, Any] = field(default_factory=dict)
    stream_shape: tuple[int, ...] | None = None
    stream_dtype: str | None = None
    stream_slots: int = 3
    tel_hz: float = 60.0
    cmd_port: int | None = None
    notify_port: int | None = None
    ready_timeout_s: float = field(default_factory=lambda: max(DEFAULT_READY_TIMEOUT_S, driver_ready_floor_s()))
    kill_timeout_s: float = 3.0
    python_exe: str | None = None

    proc: subprocess.Popen | None = field(default=None, init=False, repr=False)
    endpoints: DeviceEndpoints | None = field(default=None, init=False, repr=False)
    started_at: float = field(default=0.0, init=False, repr=False)
    _stdout_ring: collections.deque = field(
        default_factory=lambda: collections.deque(maxlen=_LOG_RING_LINES),
        init=False, repr=False,
    )
    _stderr_ring: collections.deque = field(
        default_factory=lambda: collections.deque(maxlen=_LOG_RING_LINES),
        init=False, repr=False,
    )
    _stdout_thread: threading.Thread | None = field(default=None, init=False, repr=False)
    _stderr_thread: threading.Thread | None = field(default=None, init=False, repr=False)
    _ready_event: threading.Event = field(default_factory=threading.Event, init=False, repr=False)
    _forwarder: ChildLogForwarder | None = field(default=None, init=False, repr=False)

    def start(self) -> DeviceEndpoints:
        if self.proc is not None:
            raise SupervisorError(f"DeviceSupervisor({self.device_name!r}) already started")

        argv = self._build_argv()
        env = self._build_env()
        self._forwarder = child_log_forwarder()

        logger.info(
            "DeviceSupervisor: spawning %s device subprocess (%s.%s)",
            self.device_name, self.device_module, self.device_class,
        )

        popen_kwargs: dict[str, Any] = {
            "stdin": subprocess.PIPE,  # the watchdog's pipe, see AdapterSupervisor
            "stdout": subprocess.PIPE, "stderr": subprocess.PIPE,
            "text": True, "bufsize": 1,
        }
        if os.name == "posix":
            popen_kwargs["start_new_session"] = True

        self.proc = subprocess.Popen(argv, env=env, **popen_kwargs)
        _hold_watchdog_pipe(self.proc)
        self.started_at = time.time()

        self._stdout_thread = threading.Thread(
            target=self._pump_stream,
            args=(self.proc.stdout, self._stdout_ring, True),
            daemon=True,
            name=f"devsupervisor-stdout-{self.device_name}",
        )
        self._stderr_thread = threading.Thread(
            target=self._pump_stream,
            args=(self.proc.stderr, self._stderr_ring, False),
            daemon=True,
            name=f"devsupervisor-stderr-{self.device_name}",
        )
        self._stdout_thread.start()
        self._stderr_thread.start()

        deadline = time.monotonic() + self.ready_timeout_s
        while time.monotonic() < deadline:
            if self._ready_event.wait(timeout=0.1):
                assert self.endpoints is not None
                logger.info(
                    "DeviceSupervisor: %s ready on cmd=%s notify=%s%s",
                    self.device_name,
                    self.endpoints.cmd,
                    self.endpoints.notify,
                    " (SHM stream)" if self.endpoints.shm_spec else "",
                )
                return self.endpoints
            if self.proc.poll() is not None:
                self._join_stream_threads(timeout=1.0)
                _close_stdin(self.proc)
                raise SubprocessStartFailure(
                    f"Device subprocess for {self.device_name!r} exited "
                    f"(code={self.proc.returncode}) before signalling ready.\n"
                    "stderr:\n" + "\n".join(list(self._stderr_ring)[-30:])
                )

        self._terminate_forcefully()
        _close_stdin(self.proc)
        raise SubprocessReadyTimeout(
            f"Device subprocess for {self.device_name!r} did not signal ready "
            f"within {self.ready_timeout_s:.1f}s."
        )

    def stop(self) -> int | None:
        if self.proc is None:
            return None
        if self.proc.poll() is None:
            try:
                self.proc.terminate()
            except ProcessLookupError:
                pass
            if not wait_for_exit(self.proc, self.kill_timeout_s):
                self._terminate_forcefully()
        self._join_stream_threads(timeout=1.0)
        _close_stdin(self.proc)  # once it has exited, so a stop never looks like the app dying
        return self.proc.returncode

    def poll(self) -> int | None:
        if self.proc is None:
            return None
        return self.proc.poll()

    def is_alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def check_alive_or_raise(self) -> None:
        if self.proc is None:
            raise SupervisorError(f"DeviceSupervisor({self.device_name!r}) not started")
        code = self.proc.poll()
        if code is not None:
            raise AdapterProcessDied(
                robot_name=self.device_name,
                exit_code=code,
                stderr_tail=list(self._stderr_ring),
            )

    def stderr_tail(self, n: int = 30) -> list[str]:
        return list(self._stderr_ring)[-n:]

    def _build_argv(self) -> list[str]:
        exe = self.python_exe or sys.executable
        argv = [
            exe, "-m", "monorobot.hal.device_subprocess_entry",
            "--device-module", self.device_module,
            "--device-class", self.device_class,
            "--tel-hz", str(self.tel_hz),
            "--stream-slots", str(self.stream_slots),
        ]
        if self.cmd_port is not None:
            argv += ["--cmd-port", str(self.cmd_port)]
        if self.notify_port is not None:
            argv += ["--notify-port", str(self.notify_port)]
        argv.append("--watch-stdin")
        if self.device_kwargs:
            argv += ["--kwargs-json", serialize_adapter_kwargs(self.device_kwargs)]
        if self.stream_shape is not None and self.stream_dtype is not None:
            argv += [
                "--stream-shape", ",".join(str(x) for x in self.stream_shape),
                "--stream-dtype", self.stream_dtype,
            ]
        return argv

    def _build_env(self) -> dict[str, str]:
        env = dict(os.environ)
        # An app's API keys never reach a driver or a device process.
        strip_keys(env)
        # A sound-server device gets its source or sink through the environment, set before the child runs any thread.
        env.update(sound_server.process_env(self.device_kwargs or {}))
        env.setdefault("PYTHONUNBUFFERED", "1")
        if "MONOROBOT_LOG_LEVEL" not in env:
            env["MONOROBOT_LOG_LEVEL"] = logging.getLevelName(logger.getEffectiveLevel())
        return env

    def _pump_stream(
        self,
        stream: Any,
        ring: collections.deque,
        watch_for_ready: bool,
    ) -> None:
        forwarder = self._forwarder
        source = f"device.{self.device_name}"
        level = "INFO" if watch_for_ready else "WARNING"
        try:
            for line in iter(stream.readline, ""):
                line = line.rstrip("\n")
                ring.append(line)
                if forwarder is not None and not line.startswith(_READY_PREFIX):
                    forwarder.put(source, line, level=level)
                if watch_for_ready and not self._ready_event.is_set():
                    if line.startswith(_READY_PREFIX):
                        rest = line[len(_READY_PREFIX):]
                        # maxsplit=2: the trailing JSON field may contain spaces.
                        parts = rest.split(maxsplit=2)
                        if len(parts) == 3:
                            cmd_ep, notify_ep, shm_json = parts
                            try:
                                shm_dict = json.loads(shm_json)
                            except json.JSONDecodeError:
                                shm_dict = {}
                            shm_spec = (
                                SharedFrameBufferSpec.from_dict(shm_dict)
                                if shm_dict else None
                            )
                            self.endpoints = DeviceEndpoints(
                                cmd=cmd_ep,
                                notify=notify_ep,
                                shm_spec=shm_spec,
                            )
                            self._ready_event.set()
                        else:
                            ring.append(f"[supervisor] malformed READY line: {line!r}")
        except (ValueError, OSError):
            pass
        finally:
            try:
                stream.close()
            except Exception:  # noqa: BLE001
                pass

    def _join_stream_threads(self, timeout: float) -> None:
        for t in (self._stdout_thread, self._stderr_thread):
            if t is not None and t.is_alive():
                t.join(timeout=timeout)

    def _terminate_forcefully(self) -> None:
        assert self.proc is not None
        try:
            self.proc.kill()
        except ProcessLookupError:
            return
        try:
            self.proc.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            logger.error(
                "DeviceSupervisor: %s survived SIGKILL for >1s", self.device_name,
            )

    def __enter__(self) -> DeviceSupervisor:
        self.start()
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.stop()

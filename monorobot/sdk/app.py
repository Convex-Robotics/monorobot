"""``App``: the base class every monorobot application subclasses."""

from __future__ import annotations

import json
import logging
import os
import signal
import threading
import time
import weakref
from collections.abc import Iterable, Mapping
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar

from monorobot.hal.rpc_protocol import StoppedByUser
from monorobot.proc import unblock_signals

logger = logging.getLogger(__name__)

SERVE_REPORT_ENV = "MONOROBOT_SERVE_REPORT"
RUN_REPORT_SCHEMA = "monorobot-run-report/1"
RUN_END_SCHEMA = "monorobot-run-end/1"
MAIN_ROLE = "main"
ROBOT_STARTING = "starting"
ROBOT_UP = "up"
EXIT_EFFECTS = ("rest", "hold", "release", "unreachable")

# Under `start --watch-stdin`, the exit code when the process has not ended STDIN_EXIT_DEADLINE_S after stdin closed.
STDIN_CLOSED_EXIT_CODE = 70
STDIN_EXIT_DEADLINE_S = 5.0
LATCH_TIMEOUT_S = 2.0
# The exit code when a second Ctrl+C ends the process: 128 + SIGINT, as a shell reports a Ctrl+C.
SECOND_CTRL_C_EXIT_CODE = 130
# The tick wait sleeps in slices: an Event's timed wait runs on the wall clock where Python lacks sem_clockwait.
TICK_SLICE_S = 0.02

if TYPE_CHECKING:
    from monorobot.hal.base import RobotBase
    from monorobot.sdk.app_config import AppConfig
    from monorobot.sdk.bindings import RunSettings
    from monorobot.sdk.module import Module


def _kind_of(dev: Any, cls: Any = None) -> str:
    from monorobot.devices.registry import device_kind

    return device_kind(dev.type) or getattr(cls, "KIND", None) or "device"

def _first_line(exc: BaseException) -> str:
    text = str(exc).strip()
    return text.splitlines()[0] if text else type(exc).__name__

def _is_user_stop(exc: BaseException) -> bool:
    return isinstance(exc, StoppedByUser)

def _shut_down(robot: Any) -> None:
    try:
        if hasattr(robot, "close"):
            robot.close()
        else:
            robot.disconnect()
    except Exception:  # noqa: BLE001
        logger.exception("App: robot teardown raised")

def _stop_in_background(robot: Any) -> threading.Thread | None:
    """Run ``robot.emergency_stop()`` on its own thread: a signal handler's interrupted thread may hold its lock."""
    if robot is None:
        return None

    def stop() -> None:
        try:
            robot.emergency_stop()
        except Exception as exc:  # noqa: BLE001 - a closed or dead robot has nothing left to stop
            logger.warning("App: emergency_stop() raised: %s", exc)

    thread = threading.Thread(target=stop, daemon=True, name="app-emergency-stop")
    thread.start()
    return thread

def _process_info(robot: Any) -> dict[str, Any]:
    info = getattr(robot, "process_info", None)
    if hasattr(robot, "close") and callable(info):
        try:
            found = info()
        except Exception as exc:  # noqa: BLE001 - the report says what it can
            logger.warning("App: could not read a robot's process for the run report: %s", exc)
        else:
            if isinstance(found, Mapping):
                entry = {"pid": found.get("pid"), "cmd": found.get("cmd"), "tel": found.get("tel")}
                if getattr(type(robot), "HOLD_NEEDS_THE_PROCESS", False) is True:
                    # Serve's end line waits for the driver's hand-over only for a robot whose hold needs it.
                    entry["hold_needs_the_process"] = True
                return entry
    return {"pid": None, "cmd": None, "tel": None}

def _never_connected(exc: BaseException, *, isolate: bool) -> bool:
    """A ready timeout may have left the robot up, so it counts as connected."""
    from monorobot.hal.registry import SimOnlyError
    from monorobot.hal.supervisor import NEVER_CONNECTED_EXIT_CODES, SubprocessStartFailure, SupervisorError

    if not isolate:
        return True
    if isinstance(exc, SubprocessStartFailure):
        return exc.exit_code in NEVER_CONNECTED_EXIT_CODES
    if isinstance(exc, SupervisorError):
        return False
    return isinstance(exc, (ValueError, ImportError, SimOnlyError))

def _exit_effect(robot: Any) -> str | None:
    effect = getattr(robot, "exit_effect", None)
    return effect if effect in EXIT_EFFECTS else None

def _end_path() -> Path | None:
    target = os.environ.get(SERVE_REPORT_ENV, "").strip()
    if not target:
        return None
    from monorobot.paths import monorobot_home

    report = monorobot_home() / Path(target).expanduser()
    return report.with_name(f"{report.name.removesuffix('.json').removesuffix('.report')}.end.json")

def _device_info(device: Any) -> dict[str, Any]:
    metadata: Any = {}
    get = getattr(device, "get_metadata", None)
    if callable(get):
        try:
            metadata = get()
        except Exception as exc:  # noqa: BLE001
            logger.warning("App: could not read a device's process for the run report: %s", exc)
    metadata = metadata if isinstance(metadata, Mapping) else {}
    endpoints = metadata.get("endpoints")
    pid = metadata.get("pid")
    return {
        "pid": pid if isinstance(pid, int) and not isinstance(pid, bool) else None,
        "shm": endpoints.get("shm") if isinstance(endpoints, Mapping) else None,
    }

def _exit_process(code: int) -> None:
    """End the process at once, skipping ``finally`` and ``on_exit``. Tests replace it."""
    os._exit(code)

def _signal_self(signum: int) -> None:
    """Tests replace it."""
    os.kill(os.getpid(), signum)

def _latchable(robot: Any) -> bool:
    return hasattr(robot, "close") and callable(getattr(robot, "stop_and_latch", None))

def _robot_words(robot: Any) -> str:
    return str(getattr(robot, "_adapter_class_name", None) or getattr(robot, "type", None) or type(robot).__name__)

def _latch_one(robot: Any, outcomes: dict[int, str] | None = None) -> None:
    """Stop and latch ``robot``; ``outcomes`` gets "latched", "stopped" (it has no latch, or its latch failed and it
    was sent a stop) or "failed", keyed by ``id(robot)``."""
    outcome = "failed"
    try:
        if _latchable(robot):
            try:
                robot.stop_and_latch(timeout_s=LATCH_TIMEOUT_S)
                outcome = "latched"
            except Exception as exc:  # noqa: BLE001 - the latch failed: the robot is still sent its stop
                logger.warning("App: could not latch %s (%s); sending it a stop", _robot_words(robot), exc)
                robot.emergency_stop()
                outcome = "stopped"
        elif callable(getattr(robot, "_stop_and_latch", None)):
            # An in-process adapter's own latch also refuses what the loop sends before the process ends.
            robot._stop_and_latch()
            outcome = "latched"
        else:
            robot.emergency_stop()
            outcome = "stopped"
    except Exception as exc:  # noqa: BLE001 - a closed or dead robot has nothing left to stop
        logger.warning("App: could not stop %s: %s", _robot_words(robot), exc)
    finally:
        if outcomes is not None:
            outcomes[id(robot)] = outcome

def _holds_through_close(robot: Any) -> bool:
    return getattr(robot, "latched", False) is True and getattr(robot, "HOLDS_WHEN_LATCHED", False) is True

def _latch(robots: list[Any], outcomes: dict[int, str] | None = None) -> bool:
    """Stop and latch every robot in parallel; True when one runs in this process, which must then end.

    ``outcomes`` gets what ``_latch_one`` says of each robot; one missing from it had not answered in time."""
    threads = []
    for robot in robots:
        thread = threading.Thread(target=_latch_one, args=(robot, outcomes), daemon=True, name="app-stdin-latch")
        thread.start()
        threads.append(thread)
    deadline = time.monotonic() + LATCH_TIMEOUT_S + 0.5
    for thread in threads:
        thread.join(timeout=max(0.0, deadline - time.monotonic()))
    return any(not _latchable(robot) for robot in robots)

def _arm_deadline() -> threading.Timer:
    timer = threading.Timer(STDIN_EXIT_DEADLINE_S, _exit_process, (STDIN_CLOSED_EXIT_CODE,))
    timer.daemon = True
    timer.start()
    return timer

_STDIN_LOCK = threading.Lock()

def on_stdin_closed() -> threading.Timer | None:
    """Treat the end of stdin as a Stop: latch every robot where it is, then end the app.

    Order: arm the exit deadline, latch every robot in parallel, end the loop, and only then log, so a
    full stderr pipe cannot delay a latch. Runs once; returns the deadline timer, None the second time.
    """
    with _STDIN_LOCK:
        if App.stdin_closed.is_set():
            return None
        App.stdin_closed.set()
    deadline = _arm_deadline()
    apps = list(App._running)
    robots = [robot for app in apps for robot in app._guarded_robots()]
    try:
        here = _latch(robots)
    finally:
        App.stdin_latched.set()
        for app in apps:
            app._app_stopping_event.set()
    if here:
        _exit_process(STDIN_CLOSED_EXIT_CODE)
        return deadline
    if apps:
        # Set here, not by SIGTERM, so a later signal does not read as a second Ctrl+C.
        for app in apps:
            app._request_stop = True
            wake = getattr(app, "_tick_wake", None)
            if wake is not None:
                wake.set()
    else:
        _signal_self(signal.SIGTERM)
    if robots:
        logger.warning("App: stdin closed, so every robot was stopped where it is; ending the app")
    else:
        logger.warning("App: stdin closed before any robot was up; ending the app")
    return deadline

def _wait_for_eof(fd: int) -> None:
    while True:
        try:
            if not os.read(fd, 4096):
                break
        except OSError:
            break
    on_stdin_closed()

def watch_stdin(fd: int = 0) -> threading.Thread:
    """Run ``on_stdin_closed()`` when ``fd`` ends, on a daemon thread it returns (``start --watch-stdin``).

    Robot App Store holds the pipe open and never writes to it; it ends when the run is stopped or the
    store is gone.
    """
    App.stdin_watched.set()
    thread = threading.Thread(target=_wait_for_eof, args=(fd,), daemon=True, name="app-stdin-watch")
    thread.start()
    return thread

class App:
    """Base class for monorobot applications.

    Override ``setup()``, ``loop()`` (called at ``rate_hz``, default 60), ``on_shutdown()`` and
    ``on_component_died(name, exc)``. Hooks see ``self.robot``, ``self.peers`` (the robots ``also_uses``
    names, by name; an optional one that did not start is absent), ``self.config``, ``self.rate_hz`` and
    ``self.tick``. After ``run()``, ``self.error`` holds what ``setup()`` or ``loop()`` raised,
    ``self.died`` what a robot's process died with, and ``self.stopped`` the ``StoppedByUser`` a Stop caused.
    Motion commands past the robot's declared limits raise ``SafetyViolation`` (a ``RuntimeError``).

    Under Robot App Store, ``MONOROBOT_APP_DATA`` names the app's own data folder, which updates and
    uninstalls keep. A terminal run does not set it: ``Path(os.environ.get("MONOROBOT_APP_DATA") or "data")``.
    """

    default_rate_hz: float = 60.0

    # Set once stdin closed under `start --watch-stdin`. Never cleared.
    stdin_closed: ClassVar[threading.Event] = threading.Event()
    # on_shutdown() waits for this, so the latch refuses what it sends.
    stdin_latched: ClassVar[threading.Event] = threading.Event()
    stdin_watched: ClassVar[threading.Event] = threading.Event()
    _running: ClassVar[weakref.WeakSet[App]] = weakref.WeakSet()

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.rate_hz: float = float(config.rate_hz or self.default_rate_hz)
        self.robot: RobotBase = None  # type: ignore[assignment]
        self.peers: dict[str, RobotBase] = {}
        self.tick: int = 0
        self.error: Exception | None = None
        self.died: Exception | None = None
        self.stopped: Exception | None = None
        self._user_asked = False
        # Set once on_shutdown() has returned: from then on no app code can send a move, only the teardown runs.
        self._app_code_done = False
        self._app_stopping_event = threading.Event()
        self._app_stop_asked = False
        self._app_finished = False
        self._app_inbox: Any = None
        self._app_inbox_lock = threading.Lock()
        self._closed_peers: set[str] = set()
        self._modules: dict[str, Module] = {}
        self._guarded: list[Any] = []
        self._guard_lock = threading.Lock()
        self._robot_ends: dict[str, str] = {}
        self._ends_lock = threading.Lock()
        self._began: set[str] = set()
        self._never_up: set[str] = set()
        self._by_role: dict[str, Any] = {}
        self._reported = False
        self._tick_wake = threading.Event()

    @property
    def _request_stop(self) -> bool:
        return self._app_stop_asked

    @_request_stop.setter
    def _request_stop(self, value: bool) -> None:
        self._app_stop_asked = bool(value)
        if value:
            self._app_stopping_event.set()

    @property
    def _finished(self) -> bool:
        return self._app_finished

    @_finished.setter
    def _finished(self, value: bool) -> None:
        self._app_finished = bool(value)
        if value:
            self._app_stopping_event.set()

    @property
    def stopping(self) -> bool:
        """True once the run is ending, for any reason (Stop, Ctrl+C, stdin closed, ``finish()``, a failure).

        It never goes back to False. Threads an app starts (model calls, listening, motion) check it and end.
        """
        if App.stdin_closed.is_set():
            self._app_stopping_event.set()
        return self._app_stopping_event.is_set()

    def wait_stopping(self, timeout_s: float) -> bool:
        """Wait up to ``timeout_s`` seconds for ``stopping``; True if it is True by then."""
        end = time.monotonic() + max(0.0, float(timeout_s))
        while not self.stopping:
            left = end - time.monotonic()
            if left <= 0:
                return False
            # Short waits, so the stdin flag (a class event) is seen too, and a clock set back stretches nothing.
            self._app_stopping_event.wait(min(left, 0.05))
        return True

    @property
    def inbox(self) -> Any:
        """The app's ``monorobot.sdk.inbox.Inbox``, made on first use.

        Under Robot App Store it reads what the person types in the Run view; from a terminal it watches
        ``request.txt`` in the app's data folder. Its ``wait()`` wakes when ``stopping`` turns True.
        """
        with self._app_inbox_lock:
            if self._app_inbox is None:
                from monorobot.sdk.inbox import Inbox

                self._app_inbox = Inbox(stopping=self._app_stopping_event)
            return self._app_inbox

    @classmethod
    def from_config(
        cls,
        config_path: str | Path,
        *,
        robot_kwargs: Mapping[str, Any] | None = None,
        leave_out_devices: Iterable[str] = (),
        run_settings: RunSettings | None = None,
    ) -> App:
        """Instantiate the app from a yaml config file.

        ``run_settings`` are laid over the file first, then ``robot_kwargs`` replace ``robot.kwargs``
        key by key. Devices in ``leave_out_devices`` are never opened; each must be ``required: false``.
        """
        from monorobot.sdk.app_config import AppConfig
        config = AppConfig.load(config_path)
        if run_settings is not None:
            from monorobot.sdk.bindings import apply_run_settings

            before = {dev.name for dev in config.devices}
            peers_before = [peer.name for peer in config.also_uses]
            config = apply_run_settings(config, run_settings)
            for name in sorted(before - {dev.name for dev in config.devices}):
                logger.info("App: camera %s is left out of this run", name)
            for name in peers_before:
                if name not in {peer.name for peer in config.also_uses}:
                    logger.info("App: %s is left out of this run; running without it", name)
        if robot_kwargs:
            config.robot.kwargs.update(robot_kwargs)
        left_out = set(leave_out_devices)
        kept = []
        for dev in config.devices:
            if dev.name not in left_out:
                kept.append(dev)
            elif dev.required:
                raise ValueError(f"device {dev.name!r} is required, so it can't be left out of the run")
            else:
                logger.info("App: %s %s is left out of this run", _kind_of(dev), dev.name)
        config.devices = kept
        return cls(config)

    def setup(self) -> None:
        """Called once after ``self.robot`` is up: load weights, open datasets, attach modules."""

    def loop(self) -> None:
        """Called every tick at ``self.rate_hz``. Default: no-op."""

    def on_shutdown(self) -> None:
        """Called before the framework tears down the robot: flush logs, save state, ..."""

    def finish(self) -> None:
        """End the app after the current tick, as if its work were done.

        ``on_shutdown()`` runs, each robot does what its ``on_exit`` says, and ``run()`` returns 0.
        Safe to call from any thread, and more than once.
        """
        self._finished = True

    def on_component_died(self, name: str, exc: Exception) -> None:
        """Called when a robot's own process dies (only with ``isolate: true``). Default: log and stop.

        ``name`` is ``"robot"`` for the main robot, else the peer's name in ``also_uses``. ``self.died``
        is already set, so ``run()`` returns 1; an override that brings the robot back with
        ``build_robot()`` or ``build_peers()`` sets ``self.died = None``. Device processes do not report here:
        ``self.robot.get_health()`` has their state.
        """
        logger.error("App: component %r died: %s", name, exc)
        self._request_stop = True

    @property
    def modules(self) -> Mapping[str, Module]:
        """Read-only view of attached modules by role name, e.g. ``self.modules["segmenter"]``."""
        return MappingProxyType(self._modules)

    def attach_module(self, name: str, module: Module) -> Module:
        """Attach ``module`` under ``name``, run its ``setup()``, and return it; ``run()`` tears it down.

        Raises ``ValueError`` on an empty or duplicate name.
        """
        if not name:
            raise ValueError("module name must be a non-empty string")
        if name in self._modules:
            raise ValueError(
                f"module {name!r} already attached; detach first or pick a new name"
            )
        self._modules[name] = module
        try:
            module._framework_setup()
        except Exception:
            self._modules.pop(name, None)
            raise
        return module

    def attach_modules(
        self,
        mapping: dict[str, Module] | None = None,
        /,
        **kwargs: Module,
    ) -> None:
        """Attach several modules, given as a dict and/or keyword arguments."""
        if mapping is not None:
            for name, mod in mapping.items():
                self.attach_module(name, mod)
        for name, mod in kwargs.items():
            self.attach_module(name, mod)

    def detach_module(self, name: str) -> Module:
        """Tear down and remove a module; return it."""
        if name not in self._modules:
            raise KeyError(f"no attached module named {name!r}")
        mod = self._modules.pop(name)
        mod._framework_teardown()
        return mod

    def _teardown_all_modules(self) -> None:
        for name in reversed(list(self._modules)):
            mod = self._modules[name]
            try:
                mod._framework_teardown()
            except Exception:  # noqa: BLE001
                logger.exception("App: module %r teardown raised", name)
        self._modules.clear()

    def build_robot(self) -> RobotBase:
        """Load the configured adapter and attach the configured devices.

        Override to change construction. Bring the robot up with ``load_adapter()`` or its ``connect()``:
        an override that raises before either counts as a start that never began.
        """
        from monorobot.hal.registry import load_adapter

        cfg = self.config
        try:
            robot = load_adapter(
                cfg.robot.type,
                isolate=cfg.robot.isolate,
                **cfg.robot.kwargs,
            )
        except BaseException as exc:
            if _never_connected(exc, isolate=cfg.robot.isolate):
                self._never_up.add(MAIN_ROLE)
            raise
        if hasattr(robot, "close"):
            # Guarded before its devices start, so a Stop meanwhile latches it.
            self._guard(robot, MAIN_ROLE)

        if cfg.devices:
            try:
                self._attach_devices_from_config(robot, cfg.devices)
            except BaseException:
                self._close_robot(MAIN_ROLE, robot)
                raise
            if self._reported:
                self._report_again(robot)

        return robot

    def build_peers(self) -> dict[str, RobotBase]:
        """Start and connect each robot ``also_uses`` names, and return them by name.

        A ``required: false`` peer that fails to start is left out; a required one raises, after the
        peers already started are stopped.
        """
        from monorobot.hal.registry import load_adapter

        peers: dict[str, RobotBase] = {}
        try:
            for peer in self.config.also_uses:
                if App.stdin_closed.is_set():
                    break
                logger.info("App: bringing up %s %r (isolate=%s)", peer.name, peer.type, peer.isolate)
                self._began.add(peer.name)
                try:
                    loaded = load_adapter(peer.type, isolate=peer.isolate, **peer.kwargs)
                except Exception as exc:
                    if _never_connected(exc, isolate=peer.isolate):
                        self._never_up.add(peer.name)
                    if peer.required:
                        raise
                    logger.warning("%s not found, running without it (%s)", peer.name, _first_line(exc))
                    continue
                try:
                    if not hasattr(loaded, "close") and not loaded.connect():
                        self._never_up.add(peer.name)
                        raise RuntimeError(f"App: {peer.type} adapter.connect() returned False")
                    robot = loaded
                except Exception as exc:
                    if peer.required:
                        raise
                    logger.warning("%s not found, running without it (%s)", peer.name, _first_line(exc))
                    continue
                peers[peer.name] = robot
                self._guard(robot, peer.name)
        except BaseException:
            for name, robot in reversed(list(peers.items())):
                self._close_robot(name, robot)
            raise
        return peers

    def _guard(self, robot: Any, role: str | None = None) -> None:
        """Note a robot for ``on_stdin_closed``; latch it now, before any log line, if stdin already closed."""
        with self._guard_lock:
            known = any(known is robot for known in self._guarded)
            if not known:
                self._guarded.append(robot)
            if role is not None:
                self._by_role[role] = robot
        if not known and App.stdin_closed.is_set():
            if _latch([robot]):
                _exit_process(STDIN_CLOSED_EXIT_CODE)
            logger.warning("App: stdin closed before this robot connected; it was stopped where it is")
        if role is None:
            return
        if known:
            self._note_end(role, ROBOT_UP, only_over=(ROBOT_STARTING, None))
            return
        self._note_end(role, ROBOT_UP)
        if self._reported:
            self._report_again(robot)

    def _report_again(self, robot: Any) -> None:
        """Rewrite the run report; when that fails, serve's Stop cannot reach the robot, so latch it and raise."""
        failed = self._write_run_report()
        if failed is None:
            return
        if _latch([robot]):
            _exit_process(1)
        raise RuntimeError(f"the run report could not be written again ({failed}), so this robot holds where it is")

    def _note_end(self, role: str, what: str | None, *, only_over: tuple[str | None, ...] | None = None) -> bool:
        """Set what the end file says of ``role`` (None removes it), only over ``only_over`` when given.

        Returns False when the write failed.
        """
        path = _end_path()
        if path is None:
            return True
        with self._ends_lock:
            if only_over is not None and self._robot_ends.get(role) not in only_over:
                return True
            if what is None:
                self._robot_ends.pop(role, None)
            else:
                self._robot_ends[role] = what
            return self._write_ends(path)

    def _note_starting(self, roles: Iterable[str]) -> bool:
        """Mark every role ``starting`` in the end file; False when it could not be written.

        Serve reads a missing end file as "no robot began its start".
        """
        path = _end_path()
        if path is None:
            return True
        with self._ends_lock:
            for role in roles:
                self._robot_ends[role] = ROBOT_STARTING
            return self._write_ends(path)

    def _write_ends(self, path: Path) -> bool:
        """Call with ``_ends_lock`` held."""
        from monorobot.fileio import write_private_atomic

        body = json.dumps({"schema": RUN_END_SCHEMA, "robots": dict(self._robot_ends)})
        try:
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            write_private_atomic(path, body + "\n")
        except OSError as exc:
            logger.warning("App: could not write the run's end file %s: %s", path, exc)
            return False
        return True

    def _close_robot(self, role: str, robot: Any) -> None:
        _shut_down(robot)
        self._note_end(role, _exit_effect(robot) or ROBOT_UP)

    def _guarded_robots(self) -> list[Any]:
        with self._guard_lock:
            return list(self._guarded)

    def _robots_to_stop(self) -> list[Any]:
        live = [peer for name, peer in self.peers.items() if name not in self._closed_peers]
        return [self.robot, *live]

    def _close_beside_peers(self) -> threading.Thread | None:
        """Close the main robot on its own thread beside the peers when it holds once latched; else None."""
        live = any(name not in self._closed_peers for name in self.peers)
        if not live or not _holds_through_close(self.robot):
            return None
        thread = threading.Thread(
            target=self._close_robot, args=(MAIN_ROLE, self.robot), daemon=True, name="app-close-robot",
        )
        try:
            thread.start()
        except RuntimeError:
            return None
        logger.info("App: closing the robot. Press Ctrl+C to stop it where it is.")
        return thread

    def _shut_down_peers(self) -> None:
        for name in reversed(list(self.peers)):
            logger.info("App: closing %s", name)
            self._close_robot(name, self.peers[name])
            self._closed_peers.add(name)

    def _attach_devices_from_config(self, robot: Any, device_configs: list) -> None:
        from monorobot.devices.registry import device_class

        for dev in device_configs:
            cls = None
            try:
                cls = device_class(dev.type)
                instance = cls(name=dev.name, **dev.kwargs)
                robot.attach_device(dev.name, instance)
            except Exception as exc:
                if dev.required:
                    raise
                logger.warning("%s %s not found, running without it (%s)",
                               _kind_of(dev, cls), dev.name, _first_line(exc))

    def _leave_out_devices_that_did_not_start(self, robot: Any) -> None:
        attached = getattr(robot, "devices", {})
        for dev in self.config.devices:
            device = attached.get(dev.name)
            if device is None or device.is_connected():
                continue
            if dev.required:
                raise RuntimeError(f"App: device {dev.name!r} did not start")
            robot.detach_device(dev.name)
            logger.warning("%s %s not found, running without it", _kind_of(dev, device), dev.name)

    def register_death_callbacks(self) -> None:
        """Route the death of an isolated robot's process into ``self.died`` and ``on_component_died``."""
        for name, robot in (("robot", self.robot), *self.peers.items()):
            if not hasattr(robot, "on_died"):
                continue

            def died(exc: Exception, name: str = name) -> None:
                # Set here, not in the overridable hook, so no override turns a dead robot into exit code 0.
                self.died = exc
                self.on_component_died(name, exc)

            robot.on_died(died)

    def run_report(self) -> dict[str, Any]:
        """This process, and the process and endpoints of each robot and device (None when in this process)."""
        peer_types = {peer.name: peer.type for peer in self.config.also_uses}
        with self._guard_lock:
            robot = self._by_role.get(MAIN_ROLE, self.robot)
            peers = {**self.peers, **{name: peer for name, peer in self._by_role.items() if name != MAIN_ROLE}}
        devices = getattr(robot, "devices", None)
        return {
            "schema": RUN_REPORT_SCHEMA,
            "app_pid": os.getpid(),
            "robot": {"role": "main", "type": self.config.robot.type, **_process_info(robot)},
            "peers": {
                name: {"type": peer_types.get(name, ""), **_process_info(peer)} for name, peer in peers.items()
            },
            "devices": {
                name: _device_info(device) for name, device in (devices.items() if isinstance(devices, Mapping) else ())
            },
        }

    def _write_run_report(self) -> Exception | None:
        """Write ``run_report()`` where ``MONOROBOT_SERVE_REPORT`` says; return what kept it from being written."""
        target = os.environ.get(SERVE_REPORT_ENV, "").strip()
        if not target:
            return None
        from monorobot.fileio import write_private_atomic
        from monorobot.paths import monorobot_home

        path = monorobot_home() / Path(target).expanduser()
        try:
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            write_private_atomic(path, json.dumps(self.run_report(), indent=2) + "\n")
        except (OSError, TypeError, ValueError) as exc:
            logger.error("App: could not write the run report %s: %s", path, exc)
            return exc
        logger.info("App: run report written to %s", path)
        return None

    def run(self) -> int:
        """Bring up the robot and its peers, call ``setup()``, run the loop, tear down, and return the exit code.

        The loop ends on ``finish()``, Ctrl+C or SIGTERM, or when ``setup()`` or ``loop()`` raises; then
        ``on_shutdown()`` runs and each peer, then the robot, does what its ``on_exit`` says. Returns 1 when
        ``setup()`` or ``loop()`` raised or a robot's process died, else 0; a robot, or a required peer or
        device, that fails to start raises instead. A command a Stop refused (``StoppedByUser``) ends the
        app as a stop, not an error. A second Ctrl+C stops and latches every robot where it is, as a Stop from
        Robot App Store does, so ``on_shutdown()`` cannot move it after that. Under ``--watch-stdin``,
        a closed stdin or a failed app latches every robot before ``on_shutdown()``, so each holds instead of
        doing its ``on_exit``.
        """
        def _handler(signum: int, _frame: Any) -> None:
            if signum == signal.SIGINT:
                self._user_asked = True
            if self._request_stop:
                self._latch_on_second_ctrl_c()
                return
            logger.info("App: signal %d received, requesting stop", signum)
            self._request_stop = True

        def _suspend(_signum: int, _frame: Any) -> None:
            # A suspended app keeps its pipe open, so the robot would carry on until its watchdog fires.
            logger.warning("App: suspended; stopping the robot first")
            stoppers = [_stop_in_background(robot) for robot in self._robots_to_stop()]
            deadline = time.monotonic() + 1.0
            for stopper in stoppers:
                if stopper is not None:
                    stopper.join(timeout=max(0.0, deadline - time.monotonic()))
            signal.signal(signal.SIGTSTP, signal.SIG_DFL)
            os.kill(os.getpid(), signal.SIGTSTP)
            signal.signal(signal.SIGTSTP, _suspend)

        # No robot may start before the end file says every role is starting.
        if not self._note_starting((MAIN_ROLE, *(peer.name for peer in getattr(self.config, "also_uses", ())))):
            logger.error("App: could not write the run's end file, so no robot was started")
            return 1
        previous = {sig: signal.signal(sig, _handler) for sig in (signal.SIGINT, signal.SIGTERM)}
        if hasattr(signal, "SIGTSTP"):
            previous[signal.SIGTSTP] = signal.signal(signal.SIGTSTP, _suspend)
        # A parent may leave SIGINT and SIGTERM blocked (the Linux desktop shell does), and drivers inherit the mask.
        unblocked = unblock_signals(previous)
        App._running.add(self)
        try:
            self._run()
        finally:
            App._running.discard(self)
            # A role whose start raised after a driver may have connected stays "starting": it may hold.
            for role, what in list(self._robot_ends.items()):
                if what == ROBOT_STARTING and (role not in self._began or role in self._never_up):
                    self._note_end(role, None, only_over=(ROBOT_STARTING,))
            for sig, handler in previous.items():
                if handler is not None:  # None: not set from Python, so it can't be put back
                    signal.signal(sig, handler)
            if unblocked:
                signal.pthread_sigmask(signal.SIG_BLOCK, unblocked)
        return 1 if self.error is not None or self.died is not None else 0

    def _run(self) -> None:
        from monorobot.hal.base import robot_starts

        logger.info("App: bringing up robot %r (isolate=%s)",
                    self.config.robot.type, self.config.robot.isolate)
        self._began.add(MAIN_ROLE)
        starts = robot_starts()
        try:
            self.robot = self.build_robot()
        except BaseException:
            if type(self).build_robot is not App.build_robot and robot_starts() == starts:
                self._never_up.add(MAIN_ROLE)
            raise

        needs_manual_connect = not hasattr(self.robot, "close")
        if needs_manual_connect:
            if not self.robot.connect():
                self._never_up.add(MAIN_ROLE)
                raise RuntimeError(
                    f"App: {self.config.robot.type} adapter.connect() returned False"
                )
            self._guard(self.robot, MAIN_ROLE)
            try:
                self._leave_out_devices_that_did_not_start(self.robot)
            except BaseException:
                self._close_robot(MAIN_ROLE, self.robot)
                raise
        else:
            self._guard(self.robot, MAIN_ROLE)

        if App.stdin_closed.is_set():
            logger.warning("App: stdin closed, so no other robot starts")
        else:
            own_peers = type(self).build_peers is not App.build_peers
            if own_peers:
                self._began.update(peer.name for peer in self.config.also_uses)
            starts = robot_starts()
            try:
                self.peers = self.build_peers()
            except BaseException:
                if own_peers and robot_starts() == starts:
                    self._never_up.update(peer.name for peer in self.config.also_uses)
                self._close_robot(MAIN_ROLE, self.robot)
                raise
            for name, peer in self.peers.items():
                self._guard(peer, name)

        unreported: Exception | None = None
        try:
            unreported = self._write_run_report()
            self._reported = unreported is None and bool(os.environ.get(SERVE_REPORT_ENV, "").strip())
            self.register_death_callbacks()

            if unreported is not None:
                self.error = RuntimeError(f"the run report could not be written ({unreported}), so the app doesn't run")
                logger.error("App: %s; every robot holds where it is", self.error)
            elif App.stdin_closed.is_set():
                logger.warning("App: stdin closed before setup(); skipping setup() and loop()")
            elif self._request_stop:
                logger.warning("App: asked to stop before setup(); skipping setup() and loop()")
            else:
                logger.info("App: calling setup()")
                try:
                    self.setup()
                except Exception as exc:  # noqa: BLE001 - the app's own code: end it, exit code 1
                    if _is_user_stop(exc):
                        self._note_refusal("setup", exc)
                    else:
                        logger.exception("App: setup() raised: %s", exc)
                        self.error = exc
                else:
                    if self._finished:
                        logger.info("App: finish() called in setup(); skipping the loop")
                    else:
                        logger.info("App: entering loop @ %.1f Hz", self.rate_hz)
                        self._loop_forever()
        finally:
            self._request_stop = True  # from here on, Ctrl+C stops the robot where it is
            if App.stdin_closed.is_set():
                # Not before every robot is latched, so the latch refuses what on_shutdown() sends.
                App.stdin_latched.wait(timeout=LATCH_TIMEOUT_S + 1.0)
            elif (App.stdin_watched.is_set() or unreported is not None) and (
                self.error is not None or self.died is not None
            ):
                self._hold_after_failure()
            elif App.stdin_watched.is_set() and self.stopped is not None:
                self._hold_after_stop()
            logger.info("App: calling on_shutdown()")
            try:
                self.on_shutdown()
            except Exception as exc:  # noqa: BLE001
                if _is_user_stop(exc):
                    self._note_refusal("on_shutdown", exc)
                else:
                    logger.exception("App: on_shutdown() raised")

            # Modules go first, so streaming modules stop reading devices that are still alive.
            self._app_code_done = True
            logger.info("App: tearing down modules")
            self._teardown_all_modules()

            # Peers first: a leader lets go at once, while the main robot may fold for seconds.
            beside = self._close_beside_peers()
            self._shut_down_peers()
            if beside is None:
                logger.info("App: closing the robot. Press Ctrl+C to stop it where it is.")
                self._close_robot(MAIN_ROLE, self.robot)
            else:
                beside.join()

    def _latch_on_second_ctrl_c(self) -> None:
        """Latch every robot as a Stop from Robot App Store does, waiting (at most LATCH_TIMEOUT_S, in parallel) so
        on_shutdown() cannot send a move after it: every later move is refused. A robot in this process with no latch
        of its own can only be stopped, so while the app's own code may still run the process ends at once, as it does
        when stdin closes; once on_shutdown() has returned, the stop only cuts the robot's close short. A robot in its
        own process whose latch failed or timed out was sent a stop."""
        robots = [robot for robot in self._robots_to_stop() if robot is not None]
        outcomes: dict[int, str] = {}
        _latch(robots, outcomes)
        said = {robot_id: outcomes.get(robot_id, "timed out") for robot_id in map(id, robots)}
        unlatched = [robot for robot in robots if said[id(robot)] != "latched"]
        if not unlatched:
            logger.warning("App: stop requested again; every robot was stopped where it is and latched, so nothing "
                           "moves it again")
            return
        logger.warning("App: stop requested again; %s", "; ".join(
            f"{_robot_words(robot)} {said[id(robot)]}" for robot in robots))
        if not self._app_code_done and any(not hasattr(robot, "close") for robot in unlatched):
            logger.warning("App: a robot in this process could only be stopped, not latched, so the app ends now")
            _exit_process(SECOND_CTRL_C_EXIT_CODE)

    def _hold_after_failure(self) -> None:
        """Latch every robot before ``on_shutdown()``, so a failed app leaves each one holding where it is."""
        if _latch(self._guarded_robots()):
            _exit_process(1)
        logger.warning("App: the app failed, so every robot was stopped where it is and holds")

    def _hold_after_stop(self) -> None:
        """Latch every robot before ``on_shutdown()``: serve's Stop may not have reached the others yet."""
        if _latch(self._guarded_robots()):
            _exit_process(STDIN_CLOSED_EXIT_CODE)
        if self._user_asked:
            logger.info("App: stopped by the user, so every robot holds where it is")
        else:
            logger.info("App: a robot's driver was stopped, so every robot holds where it is")

    def _note_refusal(self, where: str, exc: Exception) -> None:
        """Log a command a latched driver refused as a stop; an earlier failure stays the reason.

        Only Ctrl+C is logged as "stopped by the user": the app cannot tell serve's Stop from an unplug.
        """
        call = getattr(exc, "call", None) or "a command"
        if self.error is not None or self.died is not None:
            logger.info("App: %s()'s %s was not run: every robot holds after the failure", where, call)
            return
        if self.stopped is None:
            self.stopped = exc
        self._request_stop = True
        if self._user_asked:
            logger.info("App: stopped by the user during %s(): %s", where, _first_line(exc))
        else:
            logger.info("App: a robot's driver was stopped, so %s() ended: %s was not run", where, call)

    def _wait_for_tick(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while not (self._tick_wake.is_set() or self._request_stop):
            left = end - time.monotonic()
            if left <= 0:
                return
            time.sleep(min(left, TICK_SLICE_S))

    def _loop_forever(self) -> None:
        period = 1.0 / self.rate_hz
        overrun_threshold = 2.0 * period
        next_tick = time.monotonic()

        while not (self._request_stop or self._finished):
            next_tick += period
            t0 = time.monotonic()
            try:
                self.loop()
            except Exception as exc:  # noqa: BLE001 - the app's own code: end it, exit code 1
                if _is_user_stop(exc):
                    self._note_refusal("loop", exc)
                    break
                logger.exception("App: loop() raised: %s", exc)
                self.error = exc
                self._request_stop = True
                break

            elapsed = time.monotonic() - t0
            if elapsed > overrun_threshold:
                logger.warning(
                    "App: loop() took %.1f ms (>%.1f ms budget at %.1f Hz). "
                    "Consider lowering rate_hz or moving work off the loop.",
                    elapsed * 1000, period * 1000, self.rate_hz,
                )

            self.tick += 1
            if self._finished:
                logger.info("App: finish() called; ending after tick %d", self.tick)
                break

            now = time.monotonic()
            sleep_for = next_tick - now
            if sleep_for > 0:
                self._wait_for_tick(sleep_for)
            else:
                next_tick = now

"""The park job, the window's Lower: move a holding arm slowly to its rest pose, then turn its motors off, or, for a
type whose ``lower`` is ``hold``, leave its own controller holding it there.

The stored state is pessimistic: ``holding`` as soon as the arm is taken over, ``rest`` only once it is folded
and its motors are off. A cancel, a Stop or a failure leaves the arm holding where it is.
"""

from __future__ import annotations

import json
import logging
import queue
import signal
import subprocess
import threading
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from monorobot import proc
from monorobot.detect.access import DENIED
from monorobot.detect.store import StoredRobot
from monorobot.detect.types import robot_type
from monorobot.hal.hold import HELD_LOWER_TIMEOUT_S, DriverNotAnswered, pid_alive
from monorobot.packaging import envs
from monorobot.paths import ensure_private_dir, monorobot_home
from monorobot.redact import redact
from monorobot.serve.api import ApiError
from monorobot.serve.deps import ServeDeps
from monorobot.serve.driver_python import DriverMissing
from monorobot.serve.errors import api_error_for
from monorobot.serve.jobs import Job, JobContext, JobManager
from monorobot.serve.robots import (
    HOLD_STATES,
    SET_TYPES,
    RobotsService,
    arm_view,
    arm_word,
    is_simulated,
    motors_unreachable,
    not_runnable_sim_only,
    port_denied,
    robot_in_use,
)
from monorobot.serve.role_check import PORT_BUSY_MESSAGE
from monorobot.serve.run_plan import REAL_SO101, _address_of, _real_family, _set_seed
from monorobot.serve.run_plan import _seed as calibration_seed
from monorobot.serve.stop import Stopped

if TYPE_CHECKING:
    from monorobot.serve.hold import Held, HoldKeeper

log = logging.getLogger("monorobot.serve")

JOB_KIND = "park"
STEPS = ["connect", "lower", "release"]
# ``busy`` is let through: the helper then fails the job with ``port_busy``.
PARKABLE_STATES = ("holding", "hold_unknown", "ready", "busy")
# The helper's first import of lerobot can take a while.
CONNECT_TIMEOUT_S = 60.0
LOWER_TIMEOUT_S = 10.0
# The fold at 30 degrees a second takes under 8 s from any pose.
FOLD_TIMEOUT_S = 30.0
# A driver that lowers the arm itself says in its ``lowering`` event how long it may take; the job waits that long
# plus a margin.
MOST_S_RANGE = (1.0, 300.0)
MOST_S_MARGIN_S = 10.0
EXIT_TIMEOUT_S = 3.0
KILL_TIMEOUT_S = 2.0
STDERR_LINES = 20
# What lerobot logs when an arm's port opens but its motors don't answer, matched in lower case (lerobot 0.7's
# read with no reply says "motor 1: Operation timed out"; rustypot's "Timeout error" is a port that went away).
SILENT_MARKS = ("missing motor ids", "operation timed out", "there is no status packet")

CONNECT_WORDS = {"release": "Taking over the arm as it holds", "hold": "Reaching the arm's controller"}
LOWER_WORDS = "Lowering the arm to its rest pose"
RELEASED_WORDS = "At rest, torque off"
SETTLES_WORDS = "It may settle a little."
LOWERED_WORDS = "Lowered. Its controller holds it while it has power."
PARTLY_RELEASED_WORDS = "Some of {robot}'s servos may still hold. Support the arm, then switch its power off."

STOPPED_WORDS = "the park helper was stopped: the arm holds where it is"
STOPPED_EARLY_WORDS = "the park helper was stopped before it took the arm over, so the arm was not lowered"
STOPPED_LIMP_WORDS = "the park helper was stopped before the arm's motors came on: it lies as it was, motors off"

SET_STEPS = ["left", "right", "release"]
SET_ARM_WORDS = "Lowering the {side} arm to its rest pose"
SET_RELEASED_WORDS = "Both at rest, torque off"


def _parkable(payload: dict[str, Any]) -> bool:
    if payload["state"] in PARKABLE_STATES:
        return True
    return payload["state"] == "needs_setup" and (payload.get("setup") or {}).get("reason") == "driver"


def offers_lower_and_release(slug: str) -> bool:
    """Serve reads only the table: a driver this Python can't import is offered, and the helper says why it can't."""
    rt = robot_type(slug)
    return rt is not None and rt.lower is not None


def _no_lower_and_release(robot: StoredRobot, name: str) -> ApiError:
    return ApiError(
        409, "no_park",
        f"{name} has no lower-and-release yet: stop the app, support the arm, then switch it off.",
        f"{robot.type}'s row has no lower, so nothing can lower a holding arm of it",
        info={"robot_id": robot.id},
    )


def _so101_family(slug: str) -> bool:
    return _real_family(robot_type(slug)) == REAL_SO101


def _is_set(robot: StoredRobot) -> bool:
    return robot.type in SET_TYPES and robot.devices is not None


def _set_arms(robot: StoredRobot) -> list[str]:
    rt = robot_type(robot.type)
    order = list(rt.device_kwargs) if rt is not None else []
    have = [str(entry["setting"]) for entry in robot.devices or ()]
    return [name for name in order if name in have] + [name for name in have if name not in order]


def _reachable(robot: StoredRobot, simulated: bool) -> bool:
    if simulated:
        return True
    if robot.devices is not None:
        return bool(robot.devices) and all(entry.get("port") for entry in robot.devices)
    if robot.via == "address":
        return _address_of(robot) is not None
    return bool(robot.port)


class ParkFailed(RuntimeError):
    """The arm could not be parked (it holds where it is), or the helper ended without saying why.

    ``lower_words`` is only ever the driver's own sentence of why it did not lower the arm, never a log or an
    exception's text. ``engaged`` is False when the arm's motors were never on since the take-over, else None.
    """

    def __init__(self, message: str, *, lower_words: str | None = None, engaged: bool | None = None) -> None:
        super().__init__(message)
        self.lower_words = lower_words
        self.engaged = engaged


# The helper's error codes that say the arm was not lowered and stays as it was. Only their events may carry the
# driver's reason (``lower_words``).
LOWER_WORDS_CODES = ("holding", "connect_failed", "motors_unreachable")
LOWER_WORDS_MOST = 300


def _lower_words(event: dict[str, Any]) -> str | None:
    """The helper runs with the Python of the app that last ran on the robot, so its words pass on only as one
    printable line of at most ``LOWER_WORDS_MOST`` characters, secrets blanked."""
    words = event.get("lower_words")
    if event.get("code") not in LOWER_WORDS_CODES or not isinstance(words, str):
        return None
    said = redact(words.strip())
    if not said or len(said) > LOWER_WORDS_MOST or not said.isprintable():
        return None
    return said


def _not_lowered(robot: StoredRobot, why: ParkFailed) -> Exception:
    if why.lower_words is None and why.engaged is not False:
        return why
    error = api_error_for(why)
    info: dict[str, Any] = {**(error.info or {}), "robot_id": robot.id}
    if why.lower_words is not None:
        info["lower_words"] = why.lower_words
    if why.engaged is False:
        info["engaged"] = False
    return ApiError(error.status, error.code, error.message, error.detail, info=info)


def _never_engaged(event: dict[str, Any]) -> bool:
    return event.get("code") == "holding" and event.get("engaged") is False


def _offline(robot: StoredRobot, detail: str, setting: str | None = None) -> ApiError:
    info: dict[str, Any] = {"robot_id": robot.id}
    if setting is not None:
        info["setting"] = setting
    return ApiError(409, "robot_offline", f"{robot.name} is offline. Plug it in and switch on its power.", detail,
                    info=info)


def arm_seed(robot: StoredRobot, setting: str, known: list[StoredRobot]) -> dict[str, Any]:
    seed, _how = _set_seed(robot, known)
    path = seed.get(f"{arm_word(setting)}_calibration_path")
    return {"calibration_path": path} if isinstance(path, str) else {"use_default_calibration": True}


def _arm_out(robots: RobotsService, robot: StoredRobot) -> str | None:
    for setting in _set_arms(robot):
        entry = robot.device(setting) or {}
        if not entry.get("port") or not robots.board_connected(robot.id, setting):
            return setting
    return None


def _arm_refused(robot: StoredRobot, payload: dict[str, Any]) -> ApiError | None:
    """Asked before the job starts: a refused second arm would leave the set half lowered, and once the job runs
    the set's boards read as not busy."""
    boards = {str(board["setting"]): board for board in payload.get("devices") or ()}
    for setting in _set_arms(robot):
        board = boards.get(setting) or {}
        arm = arm_view(robot, setting)
        side = arm_word(setting)
        if board.get("access") == DENIED:
            refusal = port_denied(arm, f"{robot.id}: this account may not open its {side} arm's port {arm.port}")
        elif board.get("busy"):
            refusal = ApiError(409, "port_busy", PORT_BUSY_MESSAGE,
                               f"{robot.id}: another program holds its {side} arm's port {arm.port}")
        else:
            continue
        refusal.info = {**(refusal.info or {}), "robot_id": robot.id, "setting": setting}
        return refusal
    return None


def _arm_failed(robot: StoredRobot, setting: str, why: ParkFailed) -> ApiError:
    error = api_error_for(ParkFailed(f"the {arm_word(setting)} arm: {why}"))
    info = {**(error.info or {}), "robot_id": robot.id, "setting": setting}
    if why.lower_words is not None:
        info["lower_words"] = why.lower_words
    return ApiError(error.status, error.code, error.message, error.detail, info=info)


def _sim_state(robot_id: str) -> dict[str, Any] | None:
    from monorobot.hal.sim import state as _state

    try:
        return _state.read_state(_state.state_path(robot_id))
    except ValueError:
        return None


def app_python(app: str) -> Path | None:
    try:
        env = envs.env_status(app)
    except Exception:  # noqa: BLE001 - an app whose env can't be read just doesn't drive the park
        log.debug("could not read the environment of %s", app, exc_info=True)
        return None
    if env.state != "ready" or env.python is None or not env.python.exists():
        return None
    return env.python


def _kwarg(name: str, value: Any) -> str:
    """``robot park`` reads the value as YAML: a string goes quoted, so a path stays one."""
    text = json.dumps(value) if isinstance(value, str) else json.dumps(value).lower()
    return f"--kwarg={name}={text}"


def _refuse_while_releasing(robot: StoredRobot, held: Held) -> None:
    if held.ending:
        raise ApiError(409, "robot_in_use", f"{robot.name} is busy. Wait for it to finish, then try again.",
                       f"park: {robot.id} is being released", info={"robot_id": robot.id})


def helper_argv(python: Path, robot: StoredRobot, known: list[StoredRobot],
                seed: dict[str, Any] | None = None) -> list[str]:
    """``-P`` keeps the helper's working directory off ``sys.path``."""
    head = [str(python), "-P", "-m", "monorobot", "robot", "park", robot.type]
    rt = robot_type(robot.type)
    if rt is None or _so101_family(robot.type):
        argv = [*head, "--port", str(robot.port), "--robot-id", robot.calibration_id, "--json"]
        if robot.rest_pose_deg is not None:
            argv.append("--rest-pose=" + ",".join(repr(float(v)) for v in robot.rest_pose_deg))
        if seed is None:
            seed, _how = calibration_seed(robot, known)
        argv += [_kwarg(name, value) for name, value in seed.items()]
        return argv
    where = _address_of(robot) if robot.via == "address" else None
    if where is None or rt.address_kwargs is None:
        return [*head, "--port", str(robot.port), "--robot-id", robot.id, "--json"]
    host, net_port = where
    argv = [*head, "--robot-id", robot.id, "--json", _kwarg(rt.address_kwargs[0], host)]
    if len(rt.address_kwargs) == 2 and net_port is not None:
        argv.append(_kwarg(rt.address_kwargs[1], net_port))
    return argv


def most_s_wait(event: dict[str, Any]) -> float:
    most_s = event.get("most_s")
    if isinstance(most_s, bool) or not isinstance(most_s, (int, float)):
        return FOLD_TIMEOUT_S
    if not MOST_S_RANGE[0] <= most_s <= MOST_S_RANGE[1]:
        return FOLD_TIMEOUT_S
    return max(FOLD_TIMEOUT_S, float(most_s) + MOST_S_MARGIN_S)


class ParkRuns(Protocol):
    """Each member is probed with ``getattr``, so a partial run manager works."""

    @property
    def stopping(self) -> bool: ...

    def stop_mark(self) -> int: ...

    def stopped_since(self, mark: int, robot_ids: Iterable[str]) -> str | None: ...

    def history(self, *, robot_id: str | None = None, limit: int = ...) -> list[dict[str, Any]]: ...


class ParkService:
    def __init__(
        self,
        robots: RobotsService,
        jobs: JobManager,
        deps: ServeDeps | None = None,
        *,
        runs: Callable[[], ParkRuns | None] | None = None,
        holds: Callable[[], HoldKeeper | None] | None = None,
    ) -> None:
        self._robots = robots
        self._jobs = jobs
        self._deps = deps or ServeDeps()
        self._runs = runs or (lambda: None)
        self._holds = holds or (lambda: None)

    def start(self, robot_id: str) -> Job:
        """A Stop of this robot that comes while the request is checked cancels the job as it starts."""
        runs = self._runs()
        stop_mark = getattr(runs, "stop_mark", None)
        mark = stop_mark() if callable(stop_mark) else None
        robots = self._robots
        robot = robots.get(robot_id)
        payload = robots.payload(robot_id)
        if robot is None or payload is None:
            raise robots.unknown(robot_id)
        simulated = is_simulated(robot)
        keeper = self._holds()
        # A live driver that holds the arm after its app ended is the proof the arm is there, and it lowers it.
        held = keeper.held(robot_id) if keeper is not None else None
        if not simulated and held is None:
            robots.refuse_sim_only(robot_id)
        use = robots.serve_use(robot_id)
        if use is not None:
            raise robot_in_use(robot, use, "park")
        if held is not None:
            _refuse_while_releasing(robot, held)
        if held is None and _is_set(robot) and not simulated:
            out = _arm_out(robots, robot)
            if out is not None:
                raise _offline(robot, f"{robot_id}: its {arm_word(out)} arm is not connected", out)
        if held is None and (not payload["connected"] or not _reachable(robot, simulated)):
            raise _offline(robot, f"{robot_id} is not connected")
        rt = robot_type(robot.type)
        if rt is None or rt.stop_effect != "holds" or not _parkable(payload):
            why = (f"{robot.type} does not hold after a Stop" if rt is None or rt.stop_effect != "holds"
                   else f"{robot_id} is {payload['state']}")
            raise ApiError(409, "no_park", f"{robot.name} has nothing to lower.", why)
        if held is None and not offers_lower_and_release(robot.type):
            raise _no_lower_and_release(robot, rt.name)
        steps = STEPS
        if held is not None and keeper is not None:
            work = self._held_work(robot, held, keeper)
        elif _is_set(robot) and not simulated:
            refusal = _arm_refused(robot, payload)
            if refusal is not None:
                raise refusal
            python = self.helper_python(robot, rt.family)
            if python is None:
                raise DriverMissing(rt.family)
            work, steps = self._set_work(robot, python), SET_STEPS
        elif simulated:
            work = self._sim_fold_through_disconnect(robot)
        else:
            python = self.helper_python(robot, rt.family)
            if python is None:
                raise DriverMissing(rt.family)
            work = self._helper_work(robot, helper_argv(python, robot, robots.store.list()))
        if getattr(self._runs(), "stopping", False) is True:
            raise ApiError(503, "shutting_down", "Robot App Store is closing.", "serve is stopping")
        with robots.claims:
            # Checked again under the claim that starts the job, so a run and a park never both take the robot.
            use = robots.serve_use(robot_id)
            if use is not None:
                raise robot_in_use(robot, use, "park")
            if held is not None:
                _refuse_while_releasing(robot, held)
            job = self._jobs.start(
                JOB_KIND, robot_id, work, steps=list(steps), exclusive_key=f"robot:{robot_id}",
                on_end=lambda _job: robots.refresh(robot_id),
            )
        stopped_by = runs.stopped_since(mark, [robot_id]) if runs is not None and mark is not None else None
        if stopped_by is not None:
            log.info("a Stop (%s) came while lowering %s was asked for; job %s is cancelled", stopped_by, robot_id,
                     job.id)
            try:
                self._jobs.cancel(job.id)
            except ApiError:
                pass
        robots.refresh(robot_id)
        log.info("lowering %s (%s) to rest in job %s", robot_id, robot.type, job.id)
        return job

    def helper_python(self, robot: StoredRobot, family: str) -> Path | None:
        python = self._last_app_python(robot)
        if python is not None:
            return python
        return self._deps.driver_python(family)

    def _last_app_python(self, robot: StoredRobot) -> Path | None:
        history = getattr(self._runs(), "history", None)
        if history is None:
            return None
        try:
            last = history(robot_id=robot.id, limit=1)
        except Exception:  # noqa: BLE001 - no history means the driver's own Python
            log.exception("could not read the run history of %s", robot.id)
            return None
        app = last[0].get("app") if last else None
        return app_python(app) if isinstance(app, str) else None

    def stop_hook(self, robot_ids: frozenset[str] | None, source: str) -> list[Stopped]:
        """Cancel the park jobs on ``robot_ids`` (every robot when None). Every Stop calls it before it answers."""
        stopped: list[Stopped] = []
        for job in self._jobs.list_jobs(active=True):
            robot_id = job.get("target")
            if job.get("kind") != JOB_KIND or (robot_ids is not None and robot_id not in robot_ids):
                continue
            try:
                self._jobs.cancel(job["id"])
            except ApiError:
                continue
            log.info("stopped lowering %s (job %s, %s): it holds where it is", robot_id, job["id"], source)
            stopped.append(Stopped(robot_id=str(robot_id), job_id=job["id"]))
        return stopped

    def _store(self, robot: StoredRobot, state: str) -> None:
        stored = self._robots.store.get(robot.id)
        if stored is None:
            return
        changes: dict[str, Any] = {}
        if stored.state != state:
            changes.update(state=state, state_since=self._deps.clock_ms())
        if stored.at_rest:
            # Taken over to move again: no longer known to be at its rest pose.
            changes["at_rest"] = False
        if stored.kept:
            changes["kept"] = False
        if not changes:
            return
        try:
            self._robots.store.update(robot.id, **changes)
        except KeyError:
            log.warning("robot %s was forgotten while it was lowered", robot.id)
        except OSError as exc:
            log.warning("could not save robots.json for %s: %s", robot.id, exc)

    def _lies_as_found(self, robot: StoredRobot, before: dict[str, Any], ctx: JobContext) -> None:
        """A lower that never had the motors on: the driver read every motor off. An arm stored as a hold before is
        stored ``rest``; any other state is put back."""
        if not before:
            return
        changes = dict(before)
        if before["state"] in HOLD_STATES:
            changes = {"state": "rest", "state_since": self._deps.clock_ms(), "kept": False, "hold_unknown": None,
                       "at_rest": False}
        try:
            self._robots.store.update(robot.id, **changes)
        except KeyError:
            log.warning("robot %s was forgotten while it was lowered", robot.id)
            return
        except OSError as exc:
            log.warning("could not save robots.json for %s: %s", robot.id, exc)
            return
        if before["state"] in HOLD_STATES:
            ctx.log(f"its motors were never on: they all read off, so it is stored rest, not {before['state']}")
        else:
            ctx.log(f"its motors were never on: it lies as it was, stored {before['state']} again")

    def _hold_unknown(self, robot: StoredRobot, ctx: JobContext, reason: str) -> None:
        stored = self._robots.store.get(robot.id)
        if stored is not None and stored.state in HOLD_STATES:
            why = {"reason": reason, "run_id": None, "job_id": ctx.id}
            try:
                self._robots.store.update(robot.id, state="hold_unknown", state_since=self._deps.clock_ms(),
                                          hold_unknown=why, kept=False)
            except KeyError:
                log.warning("robot %s was forgotten while it was lowered", robot.id)
            except OSError as exc:
                log.warning("could not save robots.json for %s: %s", robot.id, exc)

    def _unreachable(self, robot: StoredRobot, ctx: JobContext, error: ApiError) -> ApiError:
        self._hold_unknown(robot, ctx, "motors_unreachable")
        ctx.log(f"the motors don't answer: {error.detail}")
        log.warning("lowering %s: its motors don't answer (%s)", robot.id, error.detail)
        return error

    def _partly_released(self, robot: StoredRobot, ctx: JobContext, error: ApiError) -> ApiError:
        self._hold_unknown(robot, ctx, "partly_released")
        ctx.log(f"partly released: {error.detail}")
        log.warning("lowering %s: some of its motors may still be on (%s)", robot.id, error.detail)
        return error

    def _released(self, robot: StoredRobot, ctx: JobContext, *, settles: bool = False) -> dict[str, Any]:
        ctx.step("release", f"{RELEASED_WORDS}. {SETTLES_WORDS}" if settles else RELEASED_WORDS)
        self._store(robot, "rest")
        ctx.log("at rest, torque off")
        return {"robot_id": robot.id}

    def _lowered(self, robot: StoredRobot, ctx: JobContext) -> dict[str, Any]:
        """Stored ``holding`` with ``at_rest``, so everything that warns about a holding arm still does."""
        ctx.step("release", LOWERED_WORDS)
        stored = self._robots.store.get(robot.id)
        if stored is not None:
            changes: dict[str, Any] = {"state": "holding", "at_rest": True, "kept": False}
            if stored.state != "holding":
                changes["state_since"] = self._deps.clock_ms()
            try:
                self._robots.store.update(robot.id, **changes)
            except KeyError:
                log.warning("robot %s was forgotten while it was lowered", robot.id)
            except OSError as exc:
                log.warning("could not save robots.json for %s: %s", robot.id, exc)
        ctx.log("at rest, held by its controller")
        return {"robot_id": robot.id, "held_by": "controller"}

    def _sim_fold_through_disconnect(self, robot: StoredRobot) -> Callable[[JobContext], dict[str, Any]]:
        def work(ctx: JobContext) -> dict[str, Any]:
            from monorobot.hal.registry import get_adapter_class

            ctx.step("connect", "Taking over the simulated arm as it holds")
            settings: dict[str, Any] = {"robot_id": robot.id, "connect_mode": "attach", "on_exit": "rest"}
            if robot.rest_pose_deg is not None:
                settings["rest_pose_deg"] = [float(v) for v in robot.rest_pose_deg]
            adapter = get_adapter_class(robot.type)(**settings)
            stop = threading.Event()

            def on_cancel() -> None:
                stop.set()
                adapter.emergency_stop()

            take_back = ctx.on_cancel(on_cancel)
            connected = False
            try:
                ctx.check()
                connected = adapter.connect()
                if not connected and getattr(adapter, "motors_unreachable", False):
                    raise self._unreachable(robot, ctx, motors_unreachable(
                        robot, f"{robot.id}: no motor answers (simulated: their power is off)"))
                if not connected:
                    raise _offline(robot, f"{robot.id} is unplugged (simulated)")
                self._store(robot, "holding")
                if stop.is_set():
                    adapter.emergency_stop()
                ctx.log("took over the arm as it holds")
                ctx.step("lower", "Lowering the arm to its rest pose")
                # disconnect() does the fold, then turns the torque off. After a stop it holds instead.
                adapter.disconnect()
                connected = False
            except BaseException:
                if connected:
                    adapter.emergency_stop()
                    adapter.disconnect()
                raise
            finally:
                take_back()
            if getattr(adapter, "exit_effect", None) == "rest":
                return self._released(robot, ctx)
            if stop.is_set():
                ctx.log("stopped: the arm holds where it stopped, torque on")
            ctx.check()
            if (_sim_state(robot.id) or {}).get("connected") is False:
                raise _offline(robot, f"{robot.id} was unplugged while it was lowered (simulated)")
            raise ParkFailed("the arm could not fold to rest, so it holds where it is with torque on")

        return work

    def _held_work(self, robot: StoredRobot, held: Held, keeper: HoldKeeper) -> Callable[[JobContext], dict[str, Any]]:
        """A Stop or a cancel ends the driver's lower, and the arm holds where it stopped."""
        def work(ctx: JobContext) -> dict[str, Any]:
            ctx.step("connect", "Reaching the driver that holds the arm")
            ctx.check()
            if held.client.ping() is None:
                raise ParkFailed("the driver that held the arm has ended: its motors are off")
            ctx.log(f"the driver (process {held.record.pid}) holds the arm")
            ctx.step("lower", "Lowering the arm to its rest pose")
            keeper.set_lowering(robot.id, True)
            take_back = ctx.on_cancel(held.client.stop)
            done = False
            try:
                ctx.check()
                done = held.client.lower(timeout_s=HELD_LOWER_TIMEOUT_S)
            except DriverNotAnswered:
                # Not "it holds": a driver that ended mid-lower turned its motors off.
                ctx.log("the driver did not answer the lower")
                if not pid_alive(held.record.pid):
                    raise ParkFailed("the driver that held the arm has ended: its motors are off") from None
                raise ParkFailed("the driver that holds the arm didn't answer: support the arm") from None
            except RuntimeError as exc:
                ctx.check()
                raise ParkFailed(f"the driver refused to lower the arm ({exc}), so it holds where it is") from None
            finally:
                take_back()
                if not done:
                    keeper.set_lowering(robot.id, False)
            if done:
                keeper.ended(robot.id)
                return self._released(robot, ctx)
            ctx.log("not lowered: the arm holds where it is")
            ctx.check()
            raise ParkFailed("the arm could not be lowered, so it holds where it is")

        return work

    def _helper_work(self, robot: StoredRobot, argv: list[str]) -> Callable[[JobContext], dict[str, Any]]:
        rt = robot_type(robot.type)
        kind = rt.lower if rt is not None and rt.lower is not None else "release"
        so101 = _so101_family(robot.type)

        def work(ctx: JobContext) -> dict[str, Any]:
            ctx.step("connect", CONNECT_WORDS.get(kind, CONNECT_WORDS["release"]))
            ctx.check()
            before: dict[str, Any] = {}

            def took_over() -> None:
                stored = self._robots.store.get(robot.id)
                if stored is not None:
                    before.update(state=stored.state, state_since=stored.state_since, kept=stored.kept,
                                  hold_unknown=stored.hold_unknown, at_rest=stored.at_rest)
                self._store(robot, "holding")

            helper = _Helper(argv, ctx, robot, on_connected=took_over)
            stored_as_it_lies = False
            try:
                with helper:
                    try:
                        helper.expect("connected", timeout=CONNECT_TIMEOUT_S)
                        ctx.step("lower", LOWER_WORDS)
                        lowering = helper.expect("lowering", timeout=LOWER_TIMEOUT_S)
                        end = helper.expect("released", "lowered", timeout=most_s_wait(lowering))
                    except ApiError as exc:
                        if exc.code == "motors_unreachable":
                            raise self._unreachable(robot, ctx, exc) from None
                        if exc.code == "partly_released":
                            raise self._partly_released(robot, ctx, exc) from None
                        raise
                    except ParkFailed as exc:
                        if exc.engaged is False:
                            stored_as_it_lies = True
                            self._lies_as_found(robot, before, ctx)
                        failed = _not_lowered(robot, exc)
                        # Raised from the helper's error, so serve's log keeps the driver's words as its cause.
                        raise failed from (exc if failed is not exc else None)
                    helper.wait_exit(end["event"])
            except BaseException:
                # A Stop or a cancel ends the wait before the helper says ``stopped``, so a stop before the motors
                # came on is stored here, once the helper has ended.
                if helper.stopped_limp and not stored_as_it_lies:
                    self._lies_as_found(robot, before, ctx)
                raise
            if end["event"] == "lowered":
                return self._lowered(robot, ctx)
            return self._released(robot, ctx, settles=not so101)

        return work

    def _set_work(self, robot: StoredRobot, python: Path) -> Callable[[JobContext], dict[str, Any]]:
        """The next arm starts only once this one is at rest with its torque off, and only while its board is still
        plugged in. A Stop, a cancel or a failure leaves the arms not yet lowered holding."""
        def work(ctx: JobContext) -> dict[str, Any]:
            for setting in _set_arms(robot):
                side = arm_word(setting)
                ctx.step(side, SET_ARM_WORDS.format(side=side))
                ctx.check()
                current = self._robots.store.get(robot.id) or robot
                try:
                    arm = arm_view(current, setting)
                except KeyError:
                    raise _offline(robot, f"{robot.id} has no {side} arm now", setting) from None
                if not arm.port:
                    raise _offline(robot, f"{robot.id}: its {side} arm has no port", setting)
                if not self._robots.board_connected(robot.id, setting):
                    # Linux gives a freed port name to the next board, so the stored port may name another board now.
                    raise _offline(robot, f"{robot.id}: its {side} arm is not connected", setting)
                known = self._robots.store.list()
                argv = helper_argv(python, arm, known, seed=arm_seed(current, setting, known))
                self._lower_one_arm(robot, arm, setting, argv, ctx)
                ctx.log(f"the {side} arm is at rest, torque off")
            ctx.step("release", SET_RELEASED_WORDS)
            self._store(robot, "rest")
            ctx.log("both arms at rest, torque off")
            return {"robot_id": robot.id}

        return work

    def _lower_one_arm(self, robot: StoredRobot, arm: StoredRobot, setting: str, argv: list[str],
                       ctx: JobContext) -> None:
        with _Helper(argv, ctx, arm, on_connected=lambda: self._store(robot, "holding")) as helper:
            try:
                helper.expect("connected", timeout=CONNECT_TIMEOUT_S)
                lowering = helper.expect("lowering", timeout=LOWER_TIMEOUT_S)
                helper.expect("released", timeout=most_s_wait(lowering))
            except ApiError as exc:
                exc.info = {**(exc.info or {}), "robot_id": robot.id, "setting": setting}
                if exc.code == "motors_unreachable":
                    raise self._unreachable(robot, ctx, exc) from None
                if exc.code == "partly_released":
                    raise self._partly_released(robot, ctx, exc) from None
                raise
            except ParkFailed as exc:
                raise _arm_failed(robot, setting, exc) from exc
            try:
                helper.wait_exit("released")
            except ParkFailed as exc:
                raise _arm_failed(robot, setting, exc) from exc


class _Helper:
    """Closing the park helper's stdin stops the arm where it is. ``on_connected`` runs on the reading thread."""
    def __init__(self, argv: list[str], ctx: JobContext, robot: StoredRobot, *,
                 on_connected: Callable[[], None]) -> None:
        self._argv = argv
        self._ctx = ctx
        self._robot = robot
        self._on_connected = on_connected
        self._events: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._stderr: list[str] = []
        self._silent_motors = False
        # A ``stopped`` before the take-over left the arm as it was.
        self._took_over = False
        # Read once the helper has ended, since a cancel ends the job's wait before the helper's ``stopped``.
        self.stopped_limp = False
        self._child: subprocess.Popen[str] | None = None
        self._threads: list[threading.Thread] = []
        self._take_back: Callable[[], None] = lambda: None

    def __enter__(self) -> _Helper:
        self._ctx.log("starting: " + " ".join(self._argv))
        self._child = proc.spawn_group(
            self._argv, env=proc.child_env(), cwd=ensure_private_dir(monorobot_home()), stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        for target, name in ((self._read_stdout, "stdout"), (self._read_stderr, "stderr")):
            thread = threading.Thread(target=target, daemon=True, name=f"serve-park-{name}")
            thread.start()
            self._threads.append(thread)
        self._take_back = self._ctx.on_cancel(self._on_cancel)
        return self

    def __exit__(self, *exc: object) -> None:
        self._take_back()
        self._close_stdin()
        child = self._child
        if child is None:
            return
        try:
            child.wait(timeout=EXIT_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            self._stop(signal.SIGTERM)
            try:
                child.wait(timeout=KILL_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                self._stop(signal.SIGKILL)
                child.wait(timeout=KILL_TIMEOUT_S)
        for thread in self._threads:
            thread.join(timeout=1.0)
        self._ctx.log(f"the park helper ended with code {child.returncode}")

    def _on_cancel(self) -> None:
        self._close_stdin()
        timer = threading.Timer(EXIT_TIMEOUT_S, self._stop_if_running)
        timer.daemon = True
        timer.start()

    def _stop_if_running(self) -> None:
        if self._child is not None and self._child.poll() is None:
            self._stop(signal.SIGTERM)

    def _stop(self, sig: int) -> None:
        child = self._child
        if child is None or child.poll() is not None:
            return
        if not proc.kill_group(child.pid, sig):
            try:
                child.send_signal(sig)
            except OSError:
                pass

    def _close_stdin(self) -> None:
        child = self._child
        if child is not None and child.stdin is not None:
            try:
                child.stdin.close()
            except OSError:
                pass

    def _read_stdout(self) -> None:
        assert self._child is not None and self._child.stdout is not None
        try:
            for line in self._child.stdout:
                text = line.strip()
                if not text:
                    continue
                try:
                    event = json.loads(text)
                except ValueError:
                    event = None
                if not isinstance(event, dict) or not isinstance(event.get("event"), str):
                    self._ctx.log(text)
                    continue
                self._ctx.log(f"helper: {text[:500]}")
                if event["event"] == "stopped" and self._took_over and event.get("engaged") is False:
                    self.stopped_limp = True
                if event["event"] == "connected":
                    self._took_over = True
                    try:
                        self._on_connected()
                    except Exception:  # noqa: BLE001 - the events still reach the job
                        log.exception("the park of %s could not note its take-over", self._robot.id)
                self._events.put(event)
        except (OSError, ValueError):
            pass
        self._events.put(None)

    def _read_stderr(self) -> None:
        assert self._child is not None and self._child.stderr is not None
        try:
            for line in self._child.stderr:
                text = line.rstrip("\r\n")
                if text:
                    self._ctx.log(text)
                    self._stderr = [*self._stderr[-(STDERR_LINES - 1):], text]
                    if any(mark in text.lower() for mark in SILENT_MARKS):
                        self._silent_motors = True
        except (OSError, ValueError):
            pass

    def expect(self, *names: str, timeout: float) -> dict[str, Any]:
        """An event already said wins over a cancel that came after it: a ``released`` arm is at rest."""
        name = " or ".join(names)
        deadline = time.monotonic() + timeout
        while True:
            try:
                event = self._events.get(timeout=0.1)
            except queue.Empty:
                self._ctx.check()
                if time.monotonic() >= deadline:
                    raise ParkFailed(f"the park helper did not say {name} in {timeout:.0f} s") from None
                continue
            if event is None:
                self._ctx.check()
                raise self._ended()
            if event["event"] in names:
                return event
            if event["event"] == "error":
                self._ctx.check()
                raise self._error(event)
            if event["event"] == "stopped":
                self._ctx.check()
                if self.stopped_limp:
                    raise ParkFailed(STOPPED_LIMP_WORDS, engaged=False)
                raise ParkFailed(STOPPED_WORDS if self._took_over else STOPPED_EARLY_WORDS)
            self._ctx.log(f"ignored an event the job did not ask for: {event['event']}")

    def wait_exit(self, said: str = "released") -> None:
        child = self._child
        assert child is not None
        try:
            code = child.wait(timeout=EXIT_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            log.warning("the park helper of %s did not end after it said %s", self._robot.id, said)
            return
        if code != 0:
            raise ParkFailed(f"the park helper said {said}, then ended with code {code}")

    def _motors_were_silent(self) -> bool:
        """An app environment with an older engine says only ``connect_failed``: the helper's log says why."""
        child = self._child
        if child is not None:
            try:
                child.wait(timeout=EXIT_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                pass
        for thread in self._threads:
            if thread.name.endswith("stderr"):
                thread.join(timeout=1.0)
        return self._silent_motors

    def _ended(self) -> ParkFailed:
        child = self._child
        code = child.poll() if child is not None else None
        if child is not None and code is None:
            try:
                code = child.wait(timeout=EXIT_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                code = None
        tail = " | ".join(self._stderr[-5:])
        return ParkFailed(f"the park helper ended (exit code {code})" + (f": {tail}" if tail else ""))

    def _error(self, event: dict[str, Any]) -> Exception:
        code = event.get("code")
        message = str(event.get("message") or code or "failed")
        if code == "port_busy":
            return ApiError(409, "port_busy", PORT_BUSY_MESSAGE, message, info={"robot_id": self._robot.id})
        if code == "port_denied":
            return port_denied(self._robot, message)
        if code == "motors_unreachable":
            unreachable = motors_unreachable(self._robot, message)
            words = _lower_words(event)
            if words is not None:
                # Some motors on and some off is no power or cable fault, so the driver's reason goes beside it.
                unreachable.info = {**(unreachable.info or {}), "lower_words": words}
            return unreachable
        if code == "partly_released":
            return ApiError(409, "partly_released", PARTLY_RELEASED_WORDS.format(robot=self._robot.name), message,
                            info={"robot_id": self._robot.id})
        if code == "connect_failed" and self._motors_were_silent():
            return motors_unreachable(self._robot, message)
        if code in ("port_gone", "connect_failed"):
            offline = _offline(self._robot, message)
            words = _lower_words(event)
            if words is not None:
                offline.info = {**(offline.info or {}), "lower_words": words}
            return offline
        if code == "sim_only":
            return not_runnable_sim_only(self._robot.id)
        return ParkFailed(message, lower_words=_lower_words(event), engaged=False if _never_engaged(event) else None)


__all__ = [
    "JOB_KIND",
    "PARKABLE_STATES",
    "SET_STEPS",
    "STEPS",
    "ParkFailed",
    "ParkService",
    "app_python",
    "arm_seed",
    "helper_argv",
    "most_s_wait",
]

"""The calibration job: ``POST /v0/robots/{id}/calibrate``, steps ``connect, middle, range, rest, save``.

Calibrating turns the motors' torque off, so a holding arm is refused: it would drop.
"""

from __future__ import annotations

import json
import logging
import math
import queue
import signal
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from monorobot import proc
from monorobot.detect.store import StoredRobot
from monorobot.detect.types import robot_type
from monorobot.paths import ensure_private_dir, monorobot_home
from monorobot.serve.api import ApiError
from monorobot.serve.body import refuse
from monorobot.serve.deps import ServeDeps
from monorobot.serve.driver_python import DriverMissing
from monorobot.serve.errors import api_error_for
from monorobot.serve.jobs import Job, JobContext, JobManager
from monorobot.serve.robots import (
    RobotsService,
    arm_view,
    arm_word,
    holding_refusal,
    is_simulated,
    not_runnable_sim_only,
    port_denied,
    robot_in_use,
)
from monorobot.serve.role_check import PORT_BUSY_MESSAGE, PortChecks

log = logging.getLogger("monorobot.serve")

JOB_KIND = "calibrate"
STEPS = ["connect", "middle", "range", "rest", "save"]
LIVE_INTERVAL_S = 0.2
# The helper's first import of lerobot can take a while.
CONNECT_TIMEOUT_S = 60.0
FIRST_LIVE_TIMEOUT_S = 10.0
STEP_TIMEOUT_S = 20.0
EXIT_TIMEOUT_S = 2.0
KILL_TIMEOUT_S = 2.0
STDERR_LINES = 20

# Raw motor steps around the middle (2047). wrist_roll turns all the way round.
SIM_MIDDLE = 2047
SIM_HALF_RANGES: dict[str, int] = {
    "shoulder_pan": 1100, "shoulder_lift": 1000, "elbow_flex": 1000, "wrist_flex": 1000, "gripper": 700,
}
SIM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
SIM_WIDEN_S = 2.0
SIM_FULL_TURN = (0, 4095)


def _offline(robot: StoredRobot, detail: str) -> ApiError:
    return ApiError(409, "robot_offline", f"{robot.name} is offline. Plug it in and switch on its power.", detail,
                    info={"robot_id": robot.id})


def sim_live(elapsed_s: float) -> dict[str, Any]:
    t = max(0.0, elapsed_s)
    widen = min(1.0, t / SIM_WIDEN_S)
    swing = math.sin(2 * math.pi * t / SIM_WIDEN_S)
    joints = []
    for name in SIM_JOINTS:
        if name == "wrist_roll":
            low, high = SIM_FULL_TURN
            pos = round(SIM_MIDDLE + 1500 * swing)
        else:
            reach = round(SIM_HALF_RANGES[name] * widen)
            low, high = SIM_MIDDLE - reach, SIM_MIDDLE + reach
            pos = round(SIM_MIDDLE + reach * swing)
        joints.append({"name": name, "pos": pos, "min": low, "max": high})
    return {"joints": joints}


def _step(name: str) -> dict[str, Any]:
    return {"kind": "calibrate_step", "step": name, "live": None}


def confirm_live(ctx: JobContext, step: str, live: Callable[[], dict[str, Any] | None]) -> None:
    stop = threading.Event()

    def republish() -> None:
        last: dict[str, Any] | None = None
        while not stop.wait(LIVE_INTERVAL_S):
            value = live()
            if value is not None and value != last and ctx.update_confirmation({"live": value}):
                last = value

    thread = threading.Thread(target=republish, daemon=True, name="serve-calibrate-live")
    thread.start()
    try:
        ctx.confirm({"kind": "calibrate_step", "step": step, "live": live()})
    finally:
        stop.set()
        thread.join(timeout=1.0)


class CalibrationFailed(RuntimeError):
    pass


def _arm_failed(owner: StoredRobot, setting: str, why: CalibrationFailed) -> ApiError:
    error = api_error_for(CalibrationFailed(f"the {arm_word(setting)} arm: {why}"))
    return ApiError(error.status, error.code, error.message, error.detail,
                    info={**(error.info or {}), "robot_id": owner.id, "setting": setting})


class CalibrationService:
    def __init__(self, robots: RobotsService, jobs: JobManager, deps: ServeDeps | None = None) -> None:
        self._robots = robots
        self._jobs = jobs
        self._deps = deps or ServeDeps()

    def start(self, robot_id: str, device: str | None = None) -> Job:
        """``device`` names the arm of a two-arm set: required for a set, refused for any other robot."""
        robots = self._robots
        robot = robots.get(robot_id)
        payload = robots.payload(robot_id)
        if robot is None or payload is None:
            raise RobotsService.unknown(robot_id)
        if robot.devices is not None:
            return self._start_arm(robot, payload, device)
        if device is not None:
            raise refuse("device", f"{robot.name} has one board: leave device out")
        rt = robot_type(robot.type)
        simulated = is_simulated(robot)
        if not simulated:
            robots.refuse_sim_only(robot_id)
        if rt is None or payload["calibration"]["state"] == "none":
            raise ApiError(409, "no_calibration", f"{robot.name} doesn't need calibrating.",
                           f"{robot.type} has no calibration")
        use = robots.serve_use(robot_id)
        if use is not None:
            raise robot_in_use(robot, use, "calibrate")
        if not payload["connected"] or (not simulated and not robot.port):
            raise _offline(robot, f"{robot_id} is not connected")
        if not simulated and robots.setup_reason(robot_id) == "access":
            raise port_denied(robot, f"{robot_id}: this account may not open {robot.port}")
        if payload["state"] == "busy":
            raise ApiError(409, "port_busy", PORT_BUSY_MESSAGE, f"{robot_id}: another program holds {robot.port}",
                           info={"robot_id": robot_id})
        if robot.state == "hold_unknown":
            # Its motors stopped answering: it may hold, and nothing can tell.
            raise holding_refusal(robot)
        if not simulated:
            # Read only, before anything turns a motor's torque off.
            PortChecks(robots, open_serial=self._deps.open_serial).recheck_role(robot)
        if robot.state == "holding" or (simulated and (_sim_state(robot_id) or {}).get("held") is True):
            raise ApiError(409, "robot_holding", f"Lower and release {robot.name} first.",
                           f"{robot_id} is holding its position; its motors would go limp")
        if simulated:
            work = self._sim_work(robot)
        else:
            python = self._deps.driver_python(rt.family)
            if python is None:
                raise DriverMissing(rt.family)
            work = self._session_work(robot, python)
        with robots.claims:
            # Checked again under the claim, so a run that began during the role re-check is seen.
            use = robots.serve_use(robot_id)
            if use is not None:
                raise robot_in_use(robot, use, "calibrate")
            job = self._jobs.start(
                JOB_KIND, robot_id, work, steps=list(STEPS), exclusive_key=f"robot:{robot_id}",
                on_end=lambda _job: robots.refresh(robot_id),
            )
        robots.refresh(robot_id)
        log.info("calibrating %s (%s) in job %s", robot_id, robot.type, job.id)
        return job

    def _start_arm(self, robot: StoredRobot, payload: dict[str, Any], device: str | None) -> Job:
        robots = self._robots
        robot_id = robot.id
        settings = [str(entry["setting"]) for entry in robot.devices or ()]
        if device is None:
            raise refuse("device", f"which arm: one of {', '.join(settings)}")
        if device not in settings:
            raise refuse("device", f"expected one of {', '.join(settings)}")
        robots.refuse_sim_only(robot_id)
        try:
            arm = arm_view(robot, device)
        except KeyError:
            raise ApiError(409, "no_calibration", f"{robot.name} doesn't need calibrating.",
                           f"{robot.type} has no calibration") from None
        rt = robot_type(arm.type)
        assert rt is not None
        arm_payload = next((d for d in payload.get("devices") or [] if d["setting"] == device), {})
        info = {"robot_id": robot_id, "setting": device}
        use = robots.serve_use(robot_id)
        if use is not None:
            raise robot_in_use(robot, use, "calibrate")
        if not arm_payload.get("connected") or not arm.port:
            offline = _offline(arm, f"{robot_id}: its {device} is not connected")
            raise ApiError(offline.status, offline.code, offline.message, offline.detail, info=info)
        if arm_payload.get("access") == "denied":
            denied = port_denied(arm, f"{robot_id}: this account may not open {arm.port}")
            raise ApiError(denied.status, denied.code, denied.message, denied.detail,
                           info={**(denied.info or {}), **info})
        if arm_payload.get("busy"):
            raise ApiError(409, "port_busy", PORT_BUSY_MESSAGE, f"{robot_id}: another program holds {arm.port}",
                           info=info)
        if robot.state == "hold_unknown":
            raise holding_refusal(robot)
        # Read only, before anything turns a motor's torque off.
        PortChecks(robots, open_serial=self._deps.open_serial).recheck_set_role(robot, device)
        if robot.state == "holding" or robots.held_by_process(robot_id):
            raise ApiError(409, "robot_holding", f"Lower and release {robot.name} first.",
                           f"{robot_id} is holding its position; its motors would go limp", info=info)
        python = self._deps.driver_python(rt.family)
        if python is None:
            raise DriverMissing(rt.family)
        work = self._session_work(arm, python, owner=robot, setting=device)
        with robots.claims:
            use = robots.serve_use(robot_id)
            if use is not None:
                raise robot_in_use(robot, use, "calibrate")
            job = self._jobs.start(
                JOB_KIND, robot_id, work, steps=list(STEPS), exclusive_key=f"robot:{robot_id}",
                on_end=lambda _job: robots.refresh(robot_id),
            )
        robots.refresh(robot_id)
        log.info("calibrating the %s of %s (as %s %s) in job %s", device, robot_id, arm.type, arm.calibration_id,
                 job.id)
        return job

    def _finish(self, robot: StoredRobot, rest_pose_deg: list[float], calibrated_at: int) -> dict[str, Any]:
        try:
            self._robots.store.update(robot.id, rest_pose_deg=rest_pose_deg)
        except KeyError:
            log.warning("robot %s was forgotten during its calibration", robot.id)
        return {"robot_id": robot.id, "calibrated_at": calibrated_at}

    def _found_holding(self, robot: StoredRobot) -> None:
        try:
            self._robots.store.update(robot.id, state="holding", state_since=self._deps.clock_ms())
        except KeyError:
            return
        log.warning("robot %s was found holding its position; it is stored as holding", robot.id)

    def _sim_work(self, robot: StoredRobot) -> Callable[[JobContext], dict[str, Any]]:
        def work(ctx: JobContext) -> dict[str, Any]:
            ctx.step("connect", "Turning the simulated arm's motors off")
            self._sim_connected(robot)
            ctx.step("middle", "Waiting for the arm in the middle of its range")
            ctx.confirm(_step("middle"))
            self._sim_connected(robot)
            ctx.step("range", "Recording the range of every joint")
            started = time.monotonic()
            confirm_live(ctx, "range", lambda: sim_live(time.monotonic() - started))
            self._sim_connected(robot)
            ctx.step("rest", "Waiting for the arm folded as it rests")
            ctx.confirm(_step("rest"))
            ctx.step("save", "Saving the calibration")
            state = self._sim_connected(robot)
            pose = _sim_rest_pose(state)
            calibrated_at = self._deps.clock_ms()
            from monorobot.hal.sim import state as _state

            _state.update_state(_state.state_path(robot.id), {"calibrated_at": calibrated_at})
            ctx.log(f"saved: calibrated_at {calibrated_at}, rest pose {pose}")
            return self._finish(robot, pose, calibrated_at)

        return work

    @staticmethod
    def _sim_connected(robot: StoredRobot) -> dict[str, Any] | None:
        state = _sim_state(robot.id)
        if state is not None and state.get("connected") is False:
            raise _offline(robot, f"{robot.id} is unplugged (simulated)")
        return state

    def _session_work(
        self, robot: StoredRobot, python: Path, *, owner: StoredRobot | None = None, setting: str | None = None,
    ) -> Callable[[JobContext], dict[str, Any]]:
        # -P keeps the working directory off sys.path: a monorobot/ or lerobot/ folder there is never
        # imported in place of the driver's.
        argv = [
            str(python), "-P", "-m", "monorobot", "robot", "calibrate-session",
            "--type", robot.type, "--port", str(robot.port), "--robot-id", robot.calibration_id,
        ]
        stored = owner if owner is not None else robot

        def work(ctx: JobContext) -> dict[str, Any]:
            try:
                return session(ctx)
            except CalibrationFailed as exc:
                if owner is None or setting is None:
                    raise
                raise _arm_failed(owner, setting, exc) from exc

        def session(ctx: JobContext) -> dict[str, Any]:
            ctx.step("connect", "Turning the arm's motors off")
            with _Helper(argv, ctx, robot, owner=owner, setting=setting) as helper:
                try:
                    helper.expect("connected", timeout=CONNECT_TIMEOUT_S)
                except ApiError as exc:
                    if exc.code == "robot_holding":
                        self._found_holding(stored)
                    raise
                ctx.step("middle", "Waiting for the arm in the middle of its range")
                ctx.confirm(_step("middle"))
                helper.send("middle")
                helper.expect("middle", timeout=STEP_TIMEOUT_S)
                ctx.step("range", "Recording the range of every joint")
                helper.send("range")
                helper.wait_live(timeout=FIRST_LIVE_TIMEOUT_S)
                while True:
                    confirm_live(ctx, "range", helper.latest_live)
                    helper.send("range_done")
                    answer = helper.expect("range", "range_incomplete", timeout=STEP_TIMEOUT_S)
                    if answer["event"] == "range":
                        break
                    still = ", ".join(str(name) for name in answer.get("joints") or [])
                    ctx.message(f"Move every joint from one end to the other: {still} did not move")
                ctx.step("rest", "Waiting for the arm folded as it rests")
                ctx.confirm(_step("rest"))
                helper.send("rest")
                pose = _pose(helper.expect("rest", timeout=STEP_TIMEOUT_S).get("rest_pose_deg"))
                ctx.step("save", "Saving the calibration")
                helper.send("save")
                saved = helper.expect("saved", timeout=STEP_TIMEOUT_S)
                ctx.log(f"saved {saved.get('path')}, rest pose {pose}")
            if owner is not None:
                return {"robot_id": owner.id, "device": setting, "calibrated_at": self._deps.clock_ms()}
            return self._finish(robot, pose, self._deps.clock_ms())

        return work


def _sim_state(robot_id: str) -> dict[str, Any] | None:
    from monorobot.hal.sim import state as _state

    try:
        return _state.read_state(_state.state_path(robot_id))
    except ValueError:
        return None


def _sim_rest_pose(state: dict[str, Any] | None) -> list[float]:
    joints = (state or {}).get("joints_deg")
    if isinstance(joints, list) and len(joints) == 5 and all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in joints
    ):
        return [round(float(v), 1) for v in joints]
    from monorobot.hal.adapters.sim_so101.follower import default_pose

    return [round(float(v), 1) for v in default_pose(None)]


def _pose(value: Any) -> list[float]:
    if not isinstance(value, list) or len(value) != 5 or not all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in value
    ):
        raise CalibrationFailed(f"the calibration helper sent a rest pose that isn't five angles: {value!r}")
    return [float(v) for v in value]


class _Helper:
    def __init__(self, argv: list[str], ctx: JobContext, robot: StoredRobot, *, owner: StoredRobot | None = None,
                 setting: str | None = None) -> None:
        self._argv = argv
        self._ctx = ctx
        self._robot = robot
        self._owner = owner
        self._setting = setting
        self._events: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._live: dict[str, Any] | None = None
        self._live_lock = threading.Lock()
        self._got_live = threading.Event()
        self._stderr: list[str] = []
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
            thread = threading.Thread(target=target, daemon=True, name=f"serve-calibrate-{name}")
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
        self._ctx.log(f"the calibration helper ended with code {child.returncode}")

    def _on_cancel(self) -> None:
        """Closes stdin: the helper ends without writing, so the old calibration stays."""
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
                if event["event"] == "live":
                    with self._live_lock:
                        self._live = {"joints": event.get("joints") or []}
                    self._got_live.set()
                else:
                    self._ctx.log(f"helper: {text[:500]}")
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
        except (OSError, ValueError):
            pass

    def latest_live(self) -> dict[str, Any] | None:
        with self._live_lock:
            return self._live

    def wait_live(self, *, timeout: float) -> None:
        deadline = time.monotonic() + timeout
        while not self._got_live.wait(0.1):
            self._ctx.check()
            if time.monotonic() >= deadline:
                raise CalibrationFailed(f"the calibration helper sent no positions in {timeout:.0f} s")

    def send(self, command: str) -> None:
        self._ctx.check()
        child = self._child
        assert child is not None and child.stdin is not None
        try:
            child.stdin.write(command + "\n")
            child.stdin.flush()
        except (OSError, ValueError) as exc:
            self._ctx.check()
            raise self._ended() from exc

    def expect(self, *names: str, timeout: float) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        while True:
            self._ctx.check()
            try:
                event = self._events.get(timeout=0.1)
            except queue.Empty:
                if time.monotonic() >= deadline:
                    raise CalibrationFailed(f"the calibration helper did not answer in {timeout:.0f} s") from None
                continue
            if event is None:
                self._ctx.check()
                raise self._ended()
            if event["event"] == "error":
                raise self._error(event)
            if event["event"] in names:
                return event
            self._ctx.log(f"ignored an answer the job did not ask for: {event['event']}")

    def _ended(self) -> CalibrationFailed:
        child = self._child
        code = child.poll() if child is not None else None
        if child is not None and code is None:
            try:
                code = child.wait(timeout=EXIT_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                code = None
        tail = " | ".join(self._stderr[-5:])
        return CalibrationFailed(f"the calibration helper ended (exit code {code})" + (f": {tail}" if tail else ""))

    def _error(self, event: dict[str, Any]) -> Exception:
        error = self._error_for(event)
        if self._owner is not None and isinstance(error, ApiError):
            error.info = {**(error.info or {}), "robot_id": self._owner.id, "setting": self._setting}
        return error

    def _error_for(self, event: dict[str, Any]) -> Exception:
        code = event.get("code")
        message = str(event.get("message") or code or "failed")
        if code == "port_busy":
            return ApiError(409, "port_busy", PORT_BUSY_MESSAGE, message, info={"robot_id": self._robot.id})
        if code == "port_denied":
            return port_denied(self._robot, message)
        if code in ("port_gone", "no_answer"):
            return _offline(self._robot, message)
        if code == "holding":
            # A set is lowered as one robot, so the words name the set.
            holder = self._owner if self._owner is not None else self._robot
            return ApiError(409, "robot_holding", f"Lower and release {holder.name} first.", message)
        if code == "sim_only":
            return not_runnable_sim_only(self._robot.id)
        return CalibrationFailed(message)


__all__ = [
    "JOB_KIND",
    "LIVE_INTERVAL_S",
    "STEPS",
    "CalibrationFailed",
    "CalibrationService",
    "confirm_live",
    "sim_live",
]

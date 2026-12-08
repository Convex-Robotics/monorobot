"""Run checks and the run settings file.

``plan_run`` starts nothing: it raises an ``ApiError`` for the first check that fails, in a fixed order.
``write_run_settings`` writes ``runs/<run_id>.binding.yaml``.
"""

from __future__ import annotations

import dataclasses
import io
import json
import logging
import re
import secrets
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from ruamel.yaml import YAML
from ruamel.yaml.representer import RoundTripRepresenter

from monorobot import __version__, api_keys, proc, switches
from monorobot.detect.serial_open import PortBusy, PortDenied, PortError
from monorobot.detect.store import StoredRobot
from monorobot.detect.types import RobotType, needs_port, robot_type, stands_in_for
from monorobot.devices.registry import device_kind
from monorobot.fileio import write_private_atomic
from monorobot.packaging.envs import AppEnv, env_status
from monorobot.packaging.install import InstalledApp, installed_app
from monorobot.packaging.manifest import ApiKeySlot, Manifest
from monorobot.paths import app_data_dir, ensure_private_dir, monorobot_home
from monorobot.sdk.app_config import AppConfig, PeerRobotConfig
from monorobot.serve.api import ApiError
from monorobot.serve.app_cameras import (
    NONE,
    NOT_IN_RUN,
    UNKNOWN,
    UNPLUGGED,
    camera_entries,
    camera_roles,
    check_answers,
    no_camera,
    resolve,
    unknown_cameras,
)
from monorobot.serve.app_cameras import load_app_config as _app_config
from monorobot.serve.apps import store_key
from monorobot.serve.body import refuse
from monorobot.serve.cameras import stored_slot
from monorobot.serve.install import needs_engine, not_installed
from monorobot.serve.robots import (
    CONNECT_TIMEOUT_S,
    JOB_STATES,
    SET_TYPES,
    RobotsService,
    ServeUse,
    arm_view,
    arm_word,
    calibration_file,
    holding_refusal,
    is_simulated,
    not_runnable_sim_only,
    port_denied,
    robot_in_use,
)
from monorobot.serve.role_check import (
    arm_role_refusal,
    contradicts,
    holder_info,
    needs_role_check,
    port_busy_message,
    role_refusal,
)
from monorobot.words import this_computer

log = logging.getLogger("monorobot.serve")

MAIN = "main"
RUNS_DIR = "runs"
ENV_STATES_THAT_RUN = ("ready", "stale")
SETUP_THAT_BLOCKS = ("role", "calibration")
REAL_SO101 = "hf_so101"
LEKIWI = "lerobot_lekiwi"

REPORT_ENV = "MONOROBOT_SERVE_REPORT"
HEARTBEAT_ENV = "MONOROBOT_HEARTBEAT_INTERVAL_S"
FORWARD_LOGS_ENV = "MONOROBOT_FORWARD_CHILD_LOGS"
APP_DATA_ENV = "MONOROBOT_APP_DATA"
DRIVER_READY_ENV = "MONOROBOT_DRIVER_READY_TIMEOUT_S"
# The file serve appends what the person types in the Run view to, one JSON line a message.
RUN_INPUT_ENV = "MONOROBOT_RUN_INPUT"
HEARTBEAT_INTERVAL_S = "0.5"
DRIVER_READY_TIMEOUT_S = "30"

PortFree = Callable[[str], bool]
ProbeRole = Callable[[StoredRobot], "str | None"]


def runs_dir() -> Path:
    return monorobot_home() / RUNS_DIR


def new_run_id() -> str:
    return "r_" + secrets.token_hex(6)


@dataclass(frozen=True)
class ActiveRun:
    id: str
    app: str
    robot_ids: tuple[str, ...]


Calibration = Literal["file", "copy", "default"]


@dataclass(frozen=True)
class RunRobot:
    role: str
    robot_id: str
    name: str
    type: str
    app_type: str
    via: str
    port: str | None
    kwargs: dict[str, Any]
    connect_mode: str
    stop_effect: str
    calibration: Calibration | None = None


@dataclass(frozen=True)
class CameraUse:
    device: str
    camera: str
    index: int


@dataclass(frozen=True)
class LeftOut:
    role: str
    camera: str | None
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {"role": self.role, "camera": self.camera, "reason": self.reason}


@dataclass(frozen=True)
class RecordCamera:
    camera: str
    index: int
    device: str | None


@dataclass(frozen=True)
class KeyUse:
    """Which API key a slot gets in this run, never its value (that travels in ``Run.key_env``)."""
    slot: str
    provider: str
    env: str
    id: str | None = None
    label: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"slot": self.slot, "provider": self.provider, "id": self.id, "label": self.label}


@dataclass(frozen=True)
class GivenKey:
    provider: str
    value: str = field(repr=False)
    id: str | None = None
    label: str | None = None


@dataclass(frozen=True)
class RunPlan:
    run_id: str
    app: str
    key: str | None
    version: str
    app_dir: Path
    env_state: str
    python: Path | None
    data_dir: Path
    robot: RunRobot
    peers: dict[str, RunRobot]
    cameras: tuple[CameraUse, ...]
    env: dict[str, str]
    settings: dict[str, Any] = field(default_factory=dict)
    camera_rule: str = "position"
    cameras_left_out: tuple[LeftOut, ...] = ()
    record: RecordCamera | None = None
    api_keys: tuple[KeyUse, ...] = ()
    inputs: tuple[str, ...] = ()

    @property
    def connect_mode(self) -> str:
        return self.robot.connect_mode

    @property
    def robots(self) -> tuple[RunRobot, ...]:
        return (self.robot, *self.peers.values())

    @property
    def binding_path(self) -> Path:
        return runs_dir() / f"{self.run_id}.binding.yaml"

    @property
    def report_path(self) -> Path:
        return runs_dir() / f"{self.run_id}.report.json"

    @property
    def end_path(self) -> Path:
        return runs_dir() / f"{self.run_id}.end.json"

    @property
    def input_path(self) -> Path:
        return runs_dir() / f"{self.run_id}.input.jsonl"

    @property
    def log_path(self) -> Path:
        return runs_dir() / f"{self.run_id}.log"

    def argv(self, python: Path | None = None) -> list[str]:
        interpreter = python if python is not None else self.python
        if interpreter is None:
            raise ValueError(f"{self.app}'s environment is {self.env_state}: rebuild it first")
        return [
            str(interpreter), "-m", "monorobot", "start", self.app,
            "--binding", str(self.binding_path), "--watch-stdin",
        ]


@dataclass(frozen=True)
class _Member:
    role: str
    robot: StoredRobot
    payload: dict[str, Any]


def plan_run(
    app: str,
    robot_id: str,
    also: Mapping[str, str | None] | None = None,
    *,
    robots: RobotsService,
    port_free: PortFree,
    probe_role: ProbeRole,
    apps: Callable[[str], InstalledApp | None] = installed_app,
    envs: Callable[[str], AppEnv] = env_status,
    active_runs: Iterable[ActiveRun] = (),
    active_jobs: Iterable[Mapping[str, Any]] = (),
    stopping: bool = False,
    run_id: str | None = None,
    environ: Mapping[str, str] | None = None,
    camera_slot: Callable[[Mapping[str, Any]], int | None] = stored_slot,
    cameras: Mapping[str, Any] | None = None,
    record_camera: str | None = None,
    camera_answers: Callable[[str, str], Mapping[str, str | None]] | None = None,
    keys: Mapping[str, Any] | None = None,
    tcp_connect: Callable[[str, int, float], None] | None = None,
) -> RunPlan:
    found = apps(app)
    if found is None:
        raise not_installed(app)
    config = _app_config(found)
    manifest = found.manifest
    assert manifest is not None
    if needs_engine(manifest.compat.monorobot):
        raise ApiError(409, "needs_update", "This app needs a newer engine.",
                       f"{app} needs monorobot {manifest.compat.monorobot}; this engine is {__version__}")
    env = envs(app)
    if env.state not in ENV_STATES_THAT_RUN:
        raise ApiError(409, "env_missing", f"{app} needs a minute of setup first.",
                       f"{app}'s Python environment is {env.state}", info={"name": app, "state": env.state})
    peer_configs = {peer.name: peer for peer in config.also_uses}
    asked = _asked_peers(app, also, peer_configs)
    asked_cameras = check_answers(cameras, camera_roles(config), app, key="cameras") if cameras is not None else None
    given_keys = _asked_keys(app, keys, manifest)

    main = _member(robots, MAIN, robot_id)
    given = {name: _member(robots, name, rid) for name, rid in asked.items() if rid is not None}
    peers = {**given, **_filled(robots, peer_configs, given, main)}
    peers = {name: peers[name] for name in peer_configs if name in peers}
    members = [main, *peers.values()]

    if switches.sim_only():
        for member in members:
            if not is_simulated(member.robot):
                raise not_runnable_sim_only(member.robot.id)
    for member in members:
        robot = member.robot
        if robots.held_by_process(robot.id):
            # Its driver still holds it and owns its bus, so a new run would fight the hold.
            raise holding_refusal(robot, by_process=True)
        if not member.payload["connected"]:
            raise _named(ApiError(409, "robot_offline", f"{robot.name} is offline. Plug it in and switch on its power.",
                                  f"{robot.id} is not connected", info={"robot_id": robot.id}),
                         _arm_unplugged(member.payload))
        if _portless(robot):
            raise _named(ApiError(409, "robot_offline",
                                  f"{robot.name} has no USB port saved. Remove it from My robots, then add it again.",
                                  f"{robot.id} ({robot.type}) has no serial port, and none is ever guessed",
                                  info={"robot_id": robot.id}),
                         _arm_portless(robot))
    for member in members:
        if not member.payload["runnable"]:
            raise ApiError(409, "robot_not_runnable", f"Running apps on {member.robot.name} is coming soon.",
                           f"{member.robot.id} ({member.robot.type}) can't run apps on {this_computer()} yet",
                           info={"robot_id": member.robot.id})
    for member in members:
        reason = robots.setup_reason(member.robot.id)
        if reason in SETUP_THAT_BLOCKS:
            raise _needs_setup(member.robot, reason)
    _check_main_type(app, main, manifest.compat.robots)
    _check_peers(app, robots, peer_configs, peers, main)
    _check_types_apart(app, members, manifest.compat.robots)
    _check_busy(members, active_runs)
    _check_jobs(members, active_jobs)
    for member in members:
        if member.robot.via != "usb":
            continue
        for setting, device in _boards(member.robot):
            try:
                free = port_free(str(device))
            except PortDenied as exc:
                raise _named(port_denied(member.robot, f"{member.robot.id}: {exc}", device), setting) from exc
            except PortBusy as exc:
                raise _named(_port_busy(member.robot, f"{member.robot.id}: {exc}", exc), setting) from exc
            if not free:
                raise _named(_port_busy(member.robot, f"{member.robot.id}: another program holds {device}"), setting)
    for member in members:
        for setting, robot in _role_checked(member.robot):
            if not needs_role_check(robot):
                continue
            try:
                role = probe_role(robot)
            except PortDenied as exc:
                raise _named(port_denied(member.robot, f"{robot.id}: {exc}", robot.port), setting) from exc
            except (PortError, OSError) as exc:
                raise _named(_port_busy(member.robot, f"{robot.id}: {exc}", exc), setting) from exc
            if contradicts(robot.type, role):
                raise role_refusal(member.robot, role) if setting is None else arm_role_refusal(
                    member.robot, setting, role)
    if stopping:
        raise ApiError(503, "shutting_down", "Robot App Store is closing.", "serve is stopping")
    if asked_cameras is None:
        uses, left_out = _cameras(config, main.robot, camera_slot)
    else:
        saved = dict(camera_answers(main.robot.id, app)) if camera_answers is not None else {}
        uses, left_out = _cameras_by_role(app, config, main.robot, saved, asked_cameras, camera_slot)
    record = _record_camera(main.robot, uses, record_camera, camera_slot)
    if tcp_connect is not None:
        _check_answers(members, tcp_connect)
    key_uses = _check_keys(app, manifest, given_keys)

    known = robots.store.list()
    plan = RunPlan(
        run_id=run_id or new_run_id(), app=app, key=store_key(found.origin, app), version=found.version,
        app_dir=found.path, env_state=env.state, python=env.python if env.state == "ready" else None,
        data_dir=app_data_dir(app), robot=_run_robot(main, config.robot.type, known),
        peers={name: _run_robot(member, peer_configs[name].type, known) for name, member in peers.items()},
        cameras=uses, env={}, camera_rule="position" if asked_cameras is None else "roles",
        cameras_left_out=left_out, record=record, api_keys=key_uses, inputs=tuple(manifest.inputs),
    )
    return dataclasses.replace(
        plan, env=_spawn_env(plan, environ), settings=_settings(plan, config, peer_configs),
    )


def _asked_peers(
    app: str, also: Mapping[str, str | None] | None, peer_configs: Mapping[str, PeerRobotConfig],
) -> dict[str, str | None]:
    asked: dict[str, str | None] = {}
    for name, robot_id in (also or {}).items():
        if name not in peer_configs:
            raise refuse(f"also.{name}", f"{app} uses no robot called {name}")
        if robot_id is not None and (not isinstance(robot_id, str) or not robot_id):
            raise refuse(f"also.{name}", "expected a robot id or null")
        asked[name] = robot_id
    return asked


MAX_KEY_SLOTS = 8
MAX_KEY_LABEL = 40
_KEY_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")


def _asked_keys(app: str, keys: Mapping[str, Any] | None, manifest: Manifest) -> dict[str, GivenKey | None]:
    """A refusal never holds a key's value: only slot names, provider slugs and variable names."""
    if keys is None:
        return {}
    if not isinstance(keys, Mapping):
        raise refuse("keys", "expected an object")
    if len(keys) > MAX_KEY_SLOTS:
        raise refuse("keys", f"at most {MAX_KEY_SLOTS} slots")
    slots = {slot.name: slot for slot in manifest.api_keys}
    given: dict[str, GivenKey | None] = {}
    for name, entry in keys.items():
        if not isinstance(name, str) or not api_keys.SLUG_RE.fullmatch(name):
            raise refuse("keys", "a slot name is lower-case letters, digits and _")
        slot = slots.get(name)
        if slot is None:
            raise refuse(f"keys.{name}", f"{app} asks for no API key called {name}")
        given[name] = None if entry is None else _given_key(name, slot, entry)
    by_env: dict[str, tuple[str, str]] = {}
    for name, key in given.items():
        if key is None:
            continue
        env = slots[name].env_for(key.provider)
        other = by_env.setdefault(env, (name, key.value))
        if other[1] != key.value:
            raise refuse(f"keys.{name}", f"{other[0]} and {name} both go in {env}, with different keys")
    return given


def _given_key(name: str, slot: ApiKeySlot, entry: Any) -> GivenKey:
    where = f"keys.{name}"
    if not isinstance(entry, Mapping):
        raise refuse(where, "expected an object or null")
    provider = entry.get("provider")
    if not isinstance(provider, str) or provider not in slot.providers:
        raise refuse(where, f"provider must be one of {', '.join(slot.providers)}")
    value = entry.get("value")
    if not isinstance(value, str) or not api_keys.KEY_VALUE_RE.fullmatch(value):
        raise refuse(where, "value must be 16 to 512 characters, none of them a space")
    key_id = entry.get("id")
    if key_id is not None and (not isinstance(key_id, str) or not _KEY_ID_RE.fullmatch(key_id)):
        raise refuse(where, "id must be 1 to 64 letters, digits, - and _")
    label = entry.get("label")
    if label is not None and (
        not isinstance(label, str) or len(label) > MAX_KEY_LABEL or any(ord(ch) < 32 or ord(ch) == 127 for ch in label)
    ):
        raise refuse(where, f"label must be one line of at most {MAX_KEY_LABEL} characters")
    return GivenKey(provider=provider, value=value, id=key_id, label=label)


def _check_keys(app: str, manifest: Manifest, given: Mapping[str, GivenKey | None]) -> tuple[KeyUse, ...]:
    missing = [slot for slot in manifest.api_keys if slot.required and given.get(slot.name) is None]
    if missing:
        what = " and ".join(f"{slot.name} ({' or '.join(slot.providers)})" for slot in missing)
        raise ApiError(409, "needs_api_key", "This app needs an API key.", f"{app} needs a key for {what}",
                       info={"slots": [{"name": slot.name, "providers": list(slot.providers)} for slot in missing],
                             "reason": "missing"})
    uses: list[KeyUse] = []
    for slot in manifest.api_keys:
        key = given.get(slot.name)
        if key is not None:
            uses.append(KeyUse(slot=slot.name, provider=key.provider, env=slot.env_for(key.provider),
                               id=key.id, label=key.label))
    return tuple(uses)


def key_env(plan: RunPlan, keys: Mapping[str, Any] | None) -> dict[str, str]:
    """Variable to value for the keys ``plan`` uses, given to the app's process beside ``plan.env``."""
    out: dict[str, str] = {}
    for use in plan.api_keys:
        entry = (keys or {}).get(use.slot)
        if isinstance(entry, Mapping) and isinstance(entry.get("value"), str):
            out[use.env] = entry["value"]
    return out


def key_line(use: KeyUse) -> str:
    """The run log's line for a key: which one, never its value."""
    if use.label:
        return f'uses the {use.provider} key "{use.label}" for {use.slot}'
    article = "an" if use.provider[:1] in "aeiou" else "a"
    return f"uses {article} {use.provider} key for {use.slot}"


def _member(robots: RobotsService, role: str, robot_id: str) -> _Member:
    robot = robots.get(robot_id)
    payload = robots.payload(robot_id) if robot is not None else None
    if robot is None or payload is None:
        raise RobotsService.unknown(robot_id)
    return _Member(role=role, robot=robot, payload=payload)


def _plays(slug: str, wanted: str) -> bool:
    return slug == wanted or stands_in_for(slug) == wanted


def _simulated(robot: StoredRobot) -> bool:
    rt = robot_type(robot.type)
    return rt is not None and rt.simulated


def _candidates(robots: RobotsService, wanted: str, taken: set[str], main: StoredRobot) -> list[str]:
    kind = _simulated(main)
    out: list[str] = []
    for robot in robots.store.list():
        if robot.id in taken or not _plays(robot.type, wanted) or _simulated(robot) != kind:
            continue
        payload = robots.payload(robot.id)
        if payload is not None and payload["connected"]:
            out.append(robot.id)
    return out


def _filled(
    robots: RobotsService, peer_configs: Mapping[str, PeerRobotConfig], given: Mapping[str, _Member], main: _Member,
) -> dict[str, _Member]:
    taken = {main.robot.id, *(member.robot.id for member in given.values())}
    filled: dict[str, _Member] = {}
    for name, peer in peer_configs.items():
        if name in given:
            continue
        candidates = _candidates(robots, peer.type, taken, main.robot)
        if len(candidates) == 1:
            filled[name] = _member(robots, name, candidates[0])
            taken.add(candidates[0])
    return filled


def _needs_setup(robot: StoredRobot, reason: str) -> ApiError:
    if reason == "role":
        message = f"Tell us whether {robot.name} is the follower or the leader first."
    else:
        message = f"Calibrate {robot.name} first."
    return ApiError(409, "robot_needs_setup", message, f"{robot.id} needs setting up: {reason}",
                    info={"robot_id": robot.id, "reason": reason})


def _type_name(slug: str) -> str:
    rt = robot_type(slug)
    return rt.name if rt is not None else slug


def _check_main_type(app: str, main: _Member, app_robots: list[str]) -> None:
    slug = main.robot.type
    if any(_plays(slug, wanted) for wanted in app_robots):
        return
    raise _wrong_robot(app, main.robot, app_robots, f"the app runs on {', '.join(app_robots) or 'nothing'}")


def _wrong_robot(app: str, robot: StoredRobot, app_robots: list[str], why: str) -> ApiError:
    rt = robot_type(robot.type)
    return ApiError(409, "wrong_robot", f"{app} doesn't run on {rt.model if rt is not None else robot.type}.",
                    f"{robot.id} is a {robot.type}; {why}", info={"robots": list(app_robots)})


def _check_types_apart(app: str, members: list[_Member], app_robots: list[str]) -> None:
    seen: dict[str, _Member] = {}
    for member in members:
        first = seen.setdefault(member.robot.type, member)
        if first is not member:
            raise _wrong_robot(app, member.robot, app_robots,
                               f"{first.robot.id} is one too, and a run tells its robots apart by type")


def _check_peers(
    app: str, robots: RobotsService, peer_configs: Mapping[str, PeerRobotConfig],
    peers: Mapping[str, _Member], main: _Member,
) -> None:
    for name, peer in peer_configs.items():
        member = peers.get(name)
        others = {main.robot.id, *(m.robot.id for n, m in peers.items() if n != name)}
        if member is None and not peer.required:
            continue
        if member is not None and member.robot.id not in others and _plays(member.robot.type, peer.type):
            continue
        candidates = _candidates(robots, peer.type, others, main.robot)
        if member is None:
            why = f"no robot for its {name}: {len(candidates)} connected could be"
        else:
            why = f"{member.robot.id} ({member.robot.type}) can't be its {name}, a {peer.type}"
        type_name = _type_name(peer.type)
        if candidates:
            reason, message = "choose", f"Choose which {type_name} guides {app}."
        else:
            reason, message = "none", f"Plug in the {type_name} to run {app}."
        raise ApiError(409, "needs_robot", message, why,
                       info={"role": name, "type": peer.type, "candidates": candidates, "reason": reason})


def _check_busy(members: list[_Member], active_runs: Iterable[ActiveRun]) -> None:
    runs = list(active_runs)
    for member in members:
        for run in runs:
            if member.robot.id in run.robot_ids:
                raise ApiError(
                    409, "robot_busy", f"{member.robot.name} is running {run.app}.",
                    f"{member.robot.id} is in run {run.id} of {run.app}",
                    info={"robot_id": member.robot.id, "run_id": run.id, "app": run.app},
                )


def _check_jobs(members: list[_Member], active_jobs: Iterable[Mapping[str, Any]]) -> None:
    _robots_in_jobs([member.robot for member in members], active_jobs)


def _robots_in_jobs(robots: Iterable[StoredRobot], active_jobs: Iterable[Mapping[str, Any]]) -> None:
    jobs = [job for job in active_jobs if job.get("kind") in JOB_STATES]
    for robot in robots:
        for job in jobs:
            if job.get("target") == robot.id:
                raise robot_in_use(robot, ServeUse(job.get("id"), None), "run")


def check_jobs_again(plan: RunPlan, robots: RobotsService, active_jobs: Iterable[Mapping[str, Any]]) -> None:
    """Call it under the robots' claim: ``plan_run`` checks without a lock, so a job may hold a robot since."""
    stored = [robots.get(robot.robot_id) for robot in plan.robots]
    _robots_in_jobs([robot for robot in stored if robot is not None], active_jobs)


def _port_busy(robot: StoredRobot, detail: str, exc: BaseException | None = None) -> ApiError:
    info = {"robot_id": robot.id, **(holder_info(exc) if exc is not None else {})}
    return ApiError(409, "port_busy", port_busy_message(robot), detail, info=info)


def _cameras(
    config: AppConfig, robot: StoredRobot, camera_slot: Callable[[Mapping[str, Any]], int | None] = stored_slot,
) -> tuple[tuple[CameraUse, ...], tuple[LeftOut, ...]]:
    theirs = [c for c in robot.cameras if stored_slot(c) is not None or c.get("unique_id")]
    uses: list[CameraUse] = []
    left_out: list[LeftOut] = []
    position = 0
    for device in config.devices:
        if device_kind(device.type) != "camera":
            continue
        camera = theirs[position] if position < len(theirs) else None
        position += 1
        slot = camera_slot(camera) if camera is not None else None
        name = str(camera.get("name") or device.name) if camera is not None else None
        if camera is not None and slot is not None:
            uses.append(CameraUse(device=device.name, camera=str(name), index=slot))
            continue
        reason = NONE if camera is None else UNPLUGGED
        if device.required:
            why = "has no camera" if camera is None else f"has its {camera.get('name')} camera unplugged"
            raise no_camera(409, robot.id, device.name, name, reason, f"{why} for the app's {device.name}")
        left_out.append(LeftOut(role=device.name, camera=name, reason=reason))
    return tuple(uses), tuple(left_out)


def _cameras_by_role(
    app: str, config: AppConfig, robot: StoredRobot, saved: Mapping[str, str | None],
    asked: Mapping[str, str | None], camera_slot: Callable[[Mapping[str, Any]], int | None] = stored_slot,
) -> tuple[tuple[CameraUse, ...], tuple[LeftOut, ...]]:
    entries = camera_entries(robot.cameras)
    unknown = unknown_cameras(asked, entries)
    if unknown is not None:
        role, camera = unknown
        raise no_camera(409, robot.id, role, camera, UNKNOWN, f"has no camera called {camera} for {app}'s {role}")
    taken = {camera for camera in asked.values() if camera is not None}
    answers = {role: camera for role, camera in saved.items() if role not in asked and camera not in taken}
    answers.update(asked)
    uses: list[CameraUse] = []
    left_out: list[LeftOut] = []
    for got in resolve(camera_roles(config), list(entries), answers):
        entry = entries.get(got.camera) if got.camera is not None else None
        slot = camera_slot(entry) if entry is not None else None
        if entry is not None and slot is not None:
            uses.append(CameraUse(device=got.role.name, camera=str(got.camera), index=slot))
            continue
        reason = NONE if entry is None else UNPLUGGED
        if got.role.required:
            why = f"has no camera for {app}'s {got.role.name}" if entry is None else (
                f"has its {got.camera} camera unplugged, {app}'s {got.role.name}")
            raise no_camera(409, robot.id, got.role.name, got.camera, reason, why)
        left_out.append(LeftOut(role=got.role.name, camera=got.camera, reason=reason))
    return tuple(uses), tuple(left_out)


def _record_camera(
    robot: StoredRobot, uses: tuple[CameraUse, ...], wanted: str | None,
    camera_slot: Callable[[Mapping[str, Any]], int | None] = stored_slot,
) -> RecordCamera | None:
    if wanted is None:
        return RecordCamera(camera=uses[0].camera, index=uses[0].index, device=uses[0].device) if uses else None
    use = next((use for use in uses if use.camera == wanted), None)
    if use is not None:
        return RecordCamera(camera=use.camera, index=use.index, device=use.device)
    entry = camera_entries(robot.cameras).get(wanted)
    if entry is None:
        raise no_camera(409, robot.id, None, wanted, UNKNOWN, f"has no camera called {wanted} to record")
    if uses:
        raise no_camera(409, robot.id, None, wanted, NOT_IN_RUN,
                        f"the run doesn't use its {wanted} camera, so it can't record it")
    slot = camera_slot(entry)
    if slot is None:
        raise no_camera(409, robot.id, None, wanted, UNPLUGGED, f"has its {wanted} camera unplugged, asked to record")
    return RecordCamera(camera=wanted, index=slot, device=None)


def _seed(robot: StoredRobot, known: list[StoredRobot]) -> tuple[dict[str, Any], Calibration]:
    own = calibration_file(robot)
    if own is not None and own.is_file():
        return {"use_default_calibration": True}, "file"
    alike = [r for r in known if r.type == robot.type]
    legacy = robot.copy()
    legacy.calibration_id = robot.type
    default = calibration_file(legacy)
    if len(alike) == 1 and default is not None and default.is_file():
        return {"calibration_path": str(default)}, "copy"
    return {"use_default_calibration": True}, "default"


def _address_of(robot: StoredRobot) -> tuple[str, int | None] | None:
    """The port is None for a type whose driver takes the host alone: it has no TCP port to try."""
    rt = robot_type(robot.type)
    if robot.via != "address" or not robot.host or rt is None or rt.address_kwargs is None:
        return None
    if len(rt.address_kwargs) == 1:
        return robot.host, None
    port = robot.net_port or rt.default_net_port
    return (robot.host, port) if port else None


def _check_answers(members: Iterable[_Member], tcp_connect: Callable[[str, int, float], None]) -> None:
    for member in members:
        robot = member.robot
        where = _address_of(robot)
        if where is None:
            continue
        host, port = where
        if port is None:
            log.info("%s at %s: checked by the driver when it connects", robot.id, host)
            continue
        try:
            tcp_connect(host, port, CONNECT_TIMEOUT_S)
        except OSError as exc:
            raise ApiError(409, "robot_offline", f"Nothing answered at {host}. Check that {robot.name} is on and on "
                           "this network.", f"{robot.id}: {host}:{port}: {exc}",
                           info={"robot_id": robot.id, "host": host, "net_port": port, "reason": "no_answer"}) from exc


def _run_port(robot: StoredRobot) -> str | None:
    return robot.port if robot.via == "usb" and robot.port else None


def _boards(robot: StoredRobot) -> list[tuple[str | None, str | None]]:
    if robot.devices is not None:
        return [(str(entry["setting"]), entry.get("port")) for entry in robot.devices]
    return [(None, robot.port)]


def _role_checked(robot: StoredRobot) -> list[tuple[str | None, StoredRobot]]:
    if robot.devices is not None and robot.type in SET_TYPES:
        return [(str(entry["setting"]), arm_view(robot, str(entry["setting"]))) for entry in robot.devices]
    return [(None, robot)]


def _named(error: ApiError, setting: str | None) -> ApiError:
    if setting is not None:
        error.info = {**(error.info or {}), "setting": setting}
    return error


def _arm_unplugged(payload: Mapping[str, Any]) -> str | None:
    return next((str(board["setting"]) for board in payload.get("devices") or () if not board.get("connected")), None)


def _arm_portless(robot: StoredRobot) -> str | None:
    if robot.devices is None:
        return None
    return next((setting for setting, port in _boards(robot) if not port), None)


def _portless(robot: StoredRobot) -> bool:
    if robot.devices is not None:
        return any(not port for _setting, port in _boards(robot))
    if _run_port(robot) is not None or robot.via == "address":
        return False
    return robot.via == "usb" or needs_port(robot.type)


def _set_seed(robot: StoredRobot, known: list[StoredRobot]) -> tuple[dict[str, Any], Calibration]:
    """The set driver uses an arm's own file, else its ``<side>_calibration_path``, else the packaged default.

    So ``use_default_calibration`` is always sent, and an arm with no file of its own gets the file the driver's
    default id left (``hf_so101_bimanual_left.json``) when exactly one set of this type is known.
    """
    seed: dict[str, Any] = {"use_default_calibration": True}
    hows: list[Calibration] = []
    alike = [r for r in known if r.type == robot.type]
    for entry in robot.devices or ():
        setting = str(entry["setting"])
        arm = arm_view(robot, setting)
        own = calibration_file(arm)
        if own is not None and own.is_file():
            hows.append("file")
            continue
        legacy = arm.copy()
        legacy.calibration_id = f"{robot.type}_{arm_word(setting)}"
        default = calibration_file(legacy)
        if len(alike) == 1 and default is not None and default.is_file():
            seed[f"{arm_word(setting)}_calibration_path"] = str(default)
            hows.append("copy")
        else:
            hows.append("default")
    how: Calibration = "default" if "default" in hows else "copy" if "copy" in hows else "file"
    return seed, how


def _real_family(rt: RobotType | None) -> str:
    if rt is None:
        return ""
    if rt.simulated and rt.stands_in_for is not None:
        real = robot_type(rt.stands_in_for)
        return real.family if real is not None else ""
    return rt.family


def _run_robot(member: _Member, app_type: str, known: list[StoredRobot]) -> RunRobot:
    robot = member.robot
    rt = robot_type(robot.type)
    simulated = rt is not None and rt.simulated
    so101 = _real_family(rt) == REAL_SO101
    follower = rt is not None and rt.role == "follower" and so101
    # An arm that may be holding is taken over as it is.
    connect_mode = "attach" if robot.state in ("holding", "hold_unknown") else "configure"
    kwargs: dict[str, Any] = {}
    calibration: Calibration | None = None
    port = _run_port(robot)
    if robot.devices is not None and robot.type in SET_TYPES:
        # The set driver takes each arm's port and calibration id, never port, robot_id, connect_mode or a rest
        # pose. It takes over an arm found holding as it is.
        for entry in robot.devices:
            side = arm_word(str(entry["setting"]))
            kwargs[str(entry["setting"])] = entry.get("port")
            kwargs[f"{side}_robot_id"] = entry["calibration_id"]
        seed, calibration = _set_seed(robot, known)
        kwargs.update(seed)
        if rt is not None and rt.role == "follower":
            kwargs["on_exit"] = "rest"
        return RunRobot(
            role=member.role, robot_id=robot.id, name=robot.name, type=robot.type, app_type=app_type, via=robot.via,
            port=None, kwargs=kwargs, connect_mode=connect_mode, stop_effect=rt.stop_effect if rt else "stops",
            calibration=calibration,
        )
    if port is not None:
        kwargs["port"] = port
    if robot.type == LEKIWI:
        # Its constructor takes no calibration seed, connect mode or rest pose; it takes over an arm found holding.
        kwargs.update(robot_id=robot.calibration_id, on_exit="rest")
        return RunRobot(
            role=member.role, robot_id=robot.id, name=robot.name, type=robot.type, app_type=app_type, via=robot.via,
            port=port, kwargs=kwargs, connect_mode=connect_mode, stop_effect=rt.stop_effect if rt else "stops",
        )
    if simulated:
        kwargs["robot_id"] = robot.id
    elif so101:
        kwargs["robot_id"] = robot.calibration_id
        seed, calibration = _seed(robot, known)
        kwargs.update(seed)
    if so101 and (follower or connect_mode == "attach"):
        kwargs["connect_mode"] = connect_mode
    where = _address_of(robot)
    if where is not None and rt is not None and rt.address_kwargs is not None:
        host, net_port = where
        kwargs[rt.address_kwargs[0]] = host
        if len(rt.address_kwargs) == 2:
            kwargs[rt.address_kwargs[1]] = net_port
        # Written as None so a value in the app's robot.yaml can't reach another robot than the one added.
        for name in rt.address_clears:
            kwargs[name] = None
    if follower:
        kwargs["on_exit"] = "rest"
        if robot.rest_pose_deg is not None:
            kwargs["rest_pose_deg"] = [float(v) for v in robot.rest_pose_deg]
    return RunRobot(
        role=member.role, robot_id=robot.id, name=robot.name, type=robot.type, app_type=app_type, via=robot.via,
        port=port, kwargs=kwargs, connect_mode=connect_mode,
        stop_effect=rt.stop_effect if rt is not None else "stops", calibration=calibration,
    )


def _settings(plan: RunPlan, config: AppConfig, peer_configs: Mapping[str, PeerRobotConfig]) -> dict[str, Any]:
    """A peer left out of the run is written ``null``, so the app never starts it with robot.yaml's own port."""
    run: dict[str, Any] = {"isolate": True}
    if plan.robot.type != config.robot.type:
        run["robot_type"] = plan.robot.type
    changed: dict[str, Any] = {}
    for name, peer in peer_configs.items():
        member = plan.peers.get(name)
        if member is None:
            changed[name] = None
        elif member.type != peer.type:
            changed[name] = {"type": member.type}
    if changed:
        run["peers"] = changed
    return {
        "run": run,
        "robots": {robot.type: {"kwargs": dict(robot.kwargs)} for robot in plan.robots},
        "devices": {use.device: {"kwargs": {"device_index": use.index}} for use in plan.cameras},
    }


def _spawn_env(plan: RunPlan, environ: Mapping[str, str] | None) -> dict[str, str]:
    return proc.child_env({
        REPORT_ENV: str(plan.report_path),
        HEARTBEAT_ENV: HEARTBEAT_INTERVAL_S,
        FORWARD_LOGS_ENV: "1",
        APP_DATA_ENV: str(plan.data_dir),
        RUN_INPUT_ENV: str(plan.input_path),
        DRIVER_READY_ENV: DRIVER_READY_TIMEOUT_S,
        "PYTHONUNBUFFERED": "1",
        # Set on every run, so one in serve's own environment never reaches an app. Names only, never a value.
        api_keys.ENV_VAR: json.dumps({use.slot: {"provider": use.provider, "env": use.env} for use in plan.api_keys}),
    }, environ=environ)


class _SettingsRepresenter(RoundTripRepresenter):
    """ruamel writes None as an empty value; this writes ``null``."""


_SettingsRepresenter.add_representer(
    type(None), lambda r, _value: r.represent_scalar("tag:yaml.org,2002:null", "null"),
)


def settings_yaml(settings: Mapping[str, Any]) -> str:
    y = YAML()
    y.indent(mapping=2, sequence=4, offset=2)
    y.default_flow_style = False
    y.width = 1 << 16                  # a long path stays on one line
    y.Representer = _SettingsRepresenter
    stream = io.StringIO()
    y.dump(_plain(settings), stream)
    return stream.getvalue()


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def write_run_settings(plan: RunPlan, path: Path | None = None) -> Path:
    target = path if path is not None else plan.binding_path
    ensure_private_dir(target.parent)
    write_private_atomic(target, settings_yaml(plan.settings))
    log.info("run %s: settings for %s written to %s", plan.run_id, plan.app, target)
    return target


__all__ = [
    "APP_DATA_ENV",
    "DRIVER_READY_ENV",
    "ENV_STATES_THAT_RUN",
    "FORWARD_LOGS_ENV",
    "HEARTBEAT_ENV",
    "MAIN",
    "REPORT_ENV",
    "RUN_INPUT_ENV",
    "ActiveRun",
    "CameraUse",
    "GivenKey",
    "KeyUse",
    "LeftOut",
    "RecordCamera",
    "RunPlan",
    "RunRobot",
    "arm_view",
    "check_jobs_again",
    "key_env",
    "key_line",
    "new_run_id",
    "plan_run",
    "runs_dir",
    "settings_yaml",
    "write_run_settings",
]

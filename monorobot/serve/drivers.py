"""Robot drivers on this computer: ``GET /v0/drivers``, the ``driver`` job and the ``drivers`` events.

A family's driver is ready when its own driver environment is, or when an installed app's environment built with
the family's extra is. A missing driver never blocks a run: the app's own environment carries it.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from monorobot.detect.types import driver_families, driver_size_hint, family_model, robot_type
from monorobot.packaging import envs
from monorobot.packaging.envs import AppEnv, EnvBuildFailed, build_driver_env, driver_status
from monorobot.serve.api import ApiError
from monorobot.serve.deps import ServeDeps
from monorobot.serve.errors import require_uv
from monorobot.serve.events import EventBus
from monorobot.serve.request import Reply
from monorobot.serve.topics import DRIVERS
from monorobot.store.errors import NetworkError

if TYPE_CHECKING:
    from monorobot.detect.store import StoredRobot
    from monorobot.serve.jobs import JobContext, JobManager
    from monorobot.serve.robots import DriverNeeded, RobotsService

log = logging.getLogger("monorobot.serve")

TOPIC = DRIVERS
KIND = "driver"
STEPS = ("python",)
STATES = ("missing", "building", "ready", "failed")
DRIVER_FIELDS = ("family", "state", "size_hint", "built_at", "job_id")
READY_TTL_S = 2.0
_PARTS = {
    "venv": "Making the driver's Python environment",
    "install": "Installing the driver from the download cache",
    "download": "Downloading the driver",
    "verify": "Checking the driver",
}


def exclusive_key(family: str) -> str:
    return f"driver:{family}"


class DriversService:
    def __init__(
        self,
        bus: EventBus,
        jobs: JobManager,
        deps: ServeDeps | None = None,
        *,
        robots: RobotsService | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._bus = bus
        self._jobs = jobs
        self._deps = deps or ServeDeps()
        self._robots = robots
        self._clock = clock
        self._cache_lock = threading.Lock()
        self._ready: dict[str, tuple[float, AppEnv | None]] = {}
        # Moves on each forget, so an answer read before it isn't kept.
        self._generation = 0
        self._publish_lock = threading.RLock()   # one publish at a time, so events go out in order
        self._local = threading.local()
        self._sent: dict[str, dict[str, Any]] = {}
        self._started = False

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        envs.add_listener(self._app_env_changed)
        envs.add_driver_listener(self._driver_env_changed)
        with self._publish_lock:
            for family in self.families():
                self._sent[family] = self.driver(family)

    def stop(self) -> None:
        envs.remove_listener(self._app_env_changed)
        envs.remove_driver_listener(self._driver_env_changed)
        self._started = False

    @staticmethod
    def families() -> list[str]:
        return driver_families()

    def driver(self, family: str) -> dict[str, Any]:
        job_id = self.job_id(family)
        env = self.ready_env(family)
        built_at: int | None = None
        if env is not None:
            state = "ready"
            built_at = getattr(env, "built_at", None)
        elif job_id is not None:
            state = "building"
        else:
            state = self._built_state(family)
        return {
            "family": family, "state": state, "size_hint": driver_size_hint(family), "built_at": built_at,
            "job_id": job_id,
        }

    def list(self) -> dict[str, Any]:
        return {"drivers": [self.driver(family) for family in self.families()]}

    def ready_env(self, family: str) -> AppEnv | None:
        now = self._clock()
        with self._cache_lock:
            hit = self._ready.get(family)
            generation = self._generation
        if hit is not None and now - hit[0] < READY_TTL_S:
            return hit[1]
        try:
            env = self._deps.driver_env(family)
        except Exception:  # noqa: BLE001 - an env that can't be read is not ready; the robots must still show
            log.exception("could not tell whether the %s driver is ready", family)
            env = None
        with self._cache_lock:
            if generation == self._generation:
                self._ready[family] = (now, env)
        flipped = hit is not None and (hit[1] is None) != (env is None)
        if flipped and self._started and not getattr(self._local, "publishing", False):
            # Another program (a terminal's ``monorobot install --env``) built or removed an env.
            self.publish(family)
        return env

    def job_id(self, family: str) -> str | None:
        for job in self._jobs.list_jobs(active=True):
            if job.get("kind") == KIND and job.get("target") == family:
                return str(job["id"])
        return None

    def _built_state(self, family: str) -> str:
        try:
            state = driver_status(family).state
        except Exception:  # noqa: BLE001 - unreadable reads as missing: preparing it builds it again
            log.debug("could not read the %s driver environment", family, exc_info=True)
            return "missing"
        return state if state in ("building", "failed") else "missing"

    def setup_for(self, robot: StoredRobot) -> DriverNeeded | None:
        rt = robot_type(robot.type)
        if rt is None or rt.simulated or not rt.extra or robot.via != "usb" or not rt.works_on():
            return None
        if self.ready_env(rt.family) is not None:
            return None
        return {"reason": "driver", "job_id": self.job_id(rt.family)}

    def prepare(self, family: str) -> Reply:
        if family not in self.families():
            raise ApiError(404, "not_found", "This engine doesn't know that robot driver.",
                           f"no robot driver {family[:64]!r}")
        current = self.driver(family)
        if current["state"] == "ready":
            return Reply(200, {"driver": current})
        require_uv()
        job = self._jobs.start(
            KIND, family, lambda ctx: self._build(ctx, family), steps=list(STEPS),
            exclusive_key=exclusive_key(family), on_end=lambda _job: self.changed(family),
        )
        self.changed(family)
        return Reply(202, {"job": job.to_dict()})

    def _build(self, ctx: JobContext, family: str) -> dict[str, Any]:
        ctx.step("python", f"Getting the {family_model(family)} driver ready")
        with ctx.env_slot():
            try:
                env = build_driver_env(
                    family, log=ctx.log, progress=ctx.progress, cancelled=ctx.cancelled, on_cancel=ctx.on_cancel,
                    on_step=lambda part: ctx.message(_PARTS.get(part, part)), clock_ms=self._deps.clock_ms,
                )
            except EnvBuildFailed as exc:
                if exc.reason == "network":
                    raise NetworkError(str(exc)) from exc
                raise
        ctx.log(f"the {family} driver is ready")
        return {"family": family, "env_key": env.key}

    def forget(self) -> None:
        with self._cache_lock:
            self._ready.clear()
            self._generation += 1

    def publish(self, family: str | None = None) -> list[str]:
        sent: list[str] = []
        with self._publish_lock:
            self._local.publishing = True
            try:
                for name in [family] if family is not None else self.families():
                    driver = self.driver(name)
                    if self._sent.get(name) == driver:
                        continue
                    self._sent[name] = driver
                    self._bus.publish(TOPIC, {"event": "changed", "driver": driver})
                    sent.append(name)
            finally:
                self._local.publishing = False
        return sent

    def changed(self, family: str | None = None) -> None:
        self.forget()
        self.publish(family)
        if self._robots is not None:
            try:
                self._robots.refresh()
            except Exception:  # noqa: BLE001 - the drivers' own events went out; the robots' ticker catches up
                log.exception("refreshing the robots after a driver change failed")

    def _app_env_changed(self, _name: str, _env: AppEnv) -> None:
        # An app env built with a robot extra makes that family's driver ready, and its removal may not.
        self.changed()

    def _driver_env_changed(self, family: str, _env: AppEnv) -> None:
        self.changed(family if family in self.families() else None)


__all__ = ["DRIVER_FIELDS", "KIND", "STATES", "STEPS", "TOPIC", "DriversService", "exclusive_key"]

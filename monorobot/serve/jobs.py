"""Jobs: work that takes a while (an install, a sign-in, a calibration), run on a background thread.

Tokens are blanked out of messages, log lines and errors. Results and confirmations go out as they are.
"""

from __future__ import annotations

import copy
import logging
import secrets
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from monorobot.cancel import JobCancelled
from monorobot.serve.api import ApiError
from monorobot.serve.errors import api_error_for, redact
from monorobot.serve.events import EventBus, now_ms
from monorobot.serve.topics import JOBS

log = logging.getLogger("monorobot.serve")

TOPIC = JOBS
ACTIVE_STATES = frozenset({"queued", "running", "needs_confirmation"})
FINISHED_STATES = frozenset({"done", "failed", "cancelled"})
PROGRESS_UNITS = ("bytes", "items", "none")
MAX_FINISHED = 200
LOG_LINES = 500
MAX_LOG_LINE = 1000
PROGRESS_INTERVAL_MS = 200
RATE_WINDOW_MS = 2000
WAITING_FOR_SETUP = "Waiting for another setup to finish"
ENV_KIND = "env"

_ENV_SLOT = threading.Semaphore(1)

JobFn = Callable[["JobContext"], "dict[str, Any] | None"]


def new_job_id() -> str:
    return "j_" + secrets.token_urlsafe(9)


def _no_progress() -> dict[str, Any]:
    return {"done": 0, "total": None, "unit": "none", "rate": None, "eta_ms": None}


@dataclass(eq=False)
class Job:
    """Change it only through the manager and its context."""
    id: str
    kind: str
    target: str
    steps: list[str]
    created_at: int
    updated_at: int
    state: str = "queued"
    step: str = ""
    progress: dict[str, Any] = field(default_factory=_no_progress)
    message: str = ""
    confirmation: dict[str, Any] | None = None
    result: dict[str, Any] | None = None
    error: dict[str, Any] | None = None
    lock: threading.RLock = field(repr=False, kw_only=True)

    @property
    def active(self) -> bool:
        return self.state in ACTIVE_STATES

    def to_dict(self) -> dict[str, Any]:
        with self.lock:
            return copy.deepcopy({
                "id": self.id, "kind": self.kind, "target": self.target,
                "state": self.state, "step": self.step, "steps": self.steps,
                "progress": self.progress, "message": self.message,
                "confirmation": self.confirmation, "result": self.result, "error": self.error,
                "created_at": self.created_at, "updated_at": self.updated_at,
            })


class JobContext:
    """What a job's work uses to report and to notice a cancel. Methods are safe from any thread."""

    def __init__(self, manager: JobManager, job: Job) -> None:
        self.job = job
        self.cancelled = threading.Event()
        self._manager = manager
        self._answered = threading.Event()
        self._on_cancel: list[Callable[[], None]] = []
        self._log: deque[str] = deque(maxlen=LOG_LINES)
        self._samples: deque[tuple[int, int]] = deque()
        self._published_progress_at: int | None = None
        self._confirmations = 0
        self._holds_slot = False
        self.thread: threading.Thread | None = None

    @property
    def id(self) -> str:
        return self.job.id

    def step(self, name: str, message: str = "") -> None:
        with self.job.lock:
            self.job.step = name
            self.job.message = redact(message)
            self.job.progress = _no_progress()
            self._samples.clear()
            self._published_progress_at = None
            self._manager._changed(self.job)

    def set_steps(self, steps: list[str]) -> None:
        with self.job.lock:
            self.job.steps = list(steps)
            self._manager._changed(self.job)

    def message(self, text: str) -> None:
        with self.job.lock:
            self.job.message = redact(text)
            self._manager._changed(self.job)

    def progress(self, done: int, total: int | None = None, unit: str = "bytes") -> None:
        """Raises ``JobCancelled`` once the job is cancelled."""
        self.check()
        if unit not in PROGRESS_UNITS:
            raise ValueError(f"progress unit must be one of {', '.join(PROGRESS_UNITS)}")
        with self.job.lock:
            now = self._manager._clock_ms()
            previous = self.job.progress
            if previous["unit"] != unit or done < previous["done"]:
                self._samples.clear()
            self._samples.append((now, done))
            while len(self._samples) > 2 and self._samples[1][0] <= now - RATE_WINDOW_MS:
                self._samples.popleft()
            rate: int | None = None
            eta_ms: int | None = None
            (t0, d0), (t1, d1) = self._samples[0], self._samples[-1]
            if t1 > t0:
                rate = round((d1 - d0) * 1000 / (t1 - t0))
                if total is not None and rate > 0:
                    eta_ms = round(max(total - done, 0) * 1000 / rate)
            self.job.progress = {"done": done, "total": total, "unit": unit, "rate": rate, "eta_ms": eta_ms}
            last = self._published_progress_at
            if last is None or now - last >= PROGRESS_INTERVAL_MS:
                self._published_progress_at = now
                self._manager._changed(self.job)
            else:
                self.job.updated_at = self._manager._stamp(self.job)

    def partial_result(self, result: dict[str, Any]) -> None:
        """Publish the result so far. It goes out as it is: never put a token in it."""
        with self.job.lock:
            self.job.result = copy.deepcopy(result)
            self._manager._changed(self.job)

    def log(self, line: str) -> None:
        text = redact(str(line).rstrip("\r\n"))
        if len(text) > MAX_LOG_LINE:
            text = text[:MAX_LOG_LINE] + "..."
        with self.job.lock:
            self._log.append(text)
        log.debug("job %s: %s", self.job.id, text)

    def log_lines(self) -> list[str]:
        with self.job.lock:
            return list(self._log)

    def confirm(self, payload: dict[str, Any]) -> None:
        """Ask the user. Returns once they accept; raises ``JobCancelled`` when they refuse or cancel.

        ``payload`` reaches the window as it is: never put a token in it.
        """
        with self.job.lock:
            # Checked under the lock: a cancel either came before or wakes the wait below.
            self.check()
            self._answered.clear()
            self._confirmations += 1
            confirmation = {"id": str(self._confirmations)}
            confirmation.update((k, v) for k, v in payload.items() if k != "id")
            self.job.state = "needs_confirmation"
            self.job.confirmation = confirmation
            self._manager._changed(self.job)
        self._answered.wait()
        self.check()

    def update_confirmation(self, changes: dict[str, Any]) -> bool:
        with self.job.lock:
            if self.job.state != "needs_confirmation" or self.job.confirmation is None:
                return False
            confirmation = dict(self.job.confirmation)
            confirmation.update((k, v) for k, v in changes.items() if k != "id")
            self.job.confirmation = confirmation
            self._manager._changed(self.job)
            return True

    def check(self) -> None:
        if self.cancelled.is_set():
            raise JobCancelled(f"job {self.job.id} was cancelled")

    def on_cancel(self, fn: Callable[[], None]) -> Callable[[], None]:
        """Call ``fn`` once if the job is cancelled, from the thread that cancels it. Already cancelled: at once.

        Returns a function that takes it back. Call it once a subprocess has ended: its process group id may be reused.
        """
        with self.job.lock:
            if not self.cancelled.is_set():
                self._on_cancel.append(fn)

                def remove() -> None:
                    with self.job.lock:
                        if fn in self._on_cancel:
                            self._on_cancel.remove(fn)
                return remove
        _call_quietly(fn)
        return lambda: None

    def _cancel(self) -> list[Callable[[], None]]:
        """Returns the callbacks, to call once, outside the lock."""
        with self.job.lock:
            self.cancelled.set()
            self._answered.set()
            callbacks, self._on_cancel = self._on_cancel, []
        return callbacks

    @contextmanager
    def env_slot(self) -> Iterator[None]:
        if self._holds_slot:
            yield
            return
        slot = self._manager._env_slot
        if not slot.acquire(blocking=False):
            with self.job.lock:
                before = self.job.message
                self.job.message = WAITING_FOR_SETUP
                self._manager._changed(self.job)
            self._wait_for_slot()
            with self.job.lock:
                if self.job.message == WAITING_FOR_SETUP:
                    self.job.message = before
                self._manager._changed(self.job)
        self._holds_slot = True
        try:
            yield
        finally:
            self._holds_slot = False
            slot.release()

    def _wait_for_slot(self) -> None:
        slot = self._manager._env_slot
        while not slot.acquire(timeout=0.1):
            self.check()
        if self.cancelled.is_set():
            slot.release()
            self.check()


def _call_quietly(fn: Callable[[], None]) -> None:
    try:
        fn()
    except Exception:  # noqa: BLE001 — a failing cancel hook must not stop the others
        log.exception("a job's cancel hook failed")


class JobManager:
    def __init__(
        self,
        bus: EventBus,
        *,
        clock_ms: Callable[[], int] = now_ms,
        env_slot: threading.Semaphore | None = None,
        max_finished: int = MAX_FINISHED,
    ) -> None:
        self._bus = bus
        self._clock_ms = clock_ms
        self._env_slot = env_slot if env_slot is not None else _ENV_SLOT
        self._max_finished = max_finished
        # Guards every job's state and this manager's tables.
        self._lock = threading.RLock()
        self._jobs: dict[str, JobContext] = {}
        self._finished: deque[str] = deque()
        self._keys: dict[str, str] = {}
        self._closed = False

    @property
    def env_slot(self) -> threading.Semaphore:
        return self._env_slot

    def start(
        self, kind: str, target: str, fn: JobFn, *, steps: list[str], exclusive_key: str | None = None,
        on_end: Callable[[Job], None] | None = None,
    ) -> Job:
        """Start ``fn(ctx)`` on its own thread and return the job, still ``queued``.

        Raises ``409 busy`` while another job holds ``exclusive_key`` and ``503 shutting_down`` once serve is
        stopping. ``on_end(job)`` runs on the job's thread after its final state went out.
        """
        with self._lock:
            self._refuse(exclusive_key)
            job_id = new_job_id()
            while job_id in self._jobs:
                job_id = new_job_id()
            now = self._clock_ms()
            job = Job(id=job_id, kind=kind, target=target, steps=list(steps), created_at=now, updated_at=now,
                      lock=self._lock)
            ctx = JobContext(self, job)
            self._jobs[job_id] = ctx
            if exclusive_key is not None:
                self._keys[exclusive_key] = job_id
            self._bus.publish(TOPIC, job.to_dict())
            ctx.thread = threading.Thread(
                target=self._run, args=(ctx, fn, exclusive_key, on_end), daemon=True, name=f"serve-job-{kind}",
            )
            ctx.thread.start()
        return job

    def ensure_free(self, exclusive_key: str) -> None:
        """Raise what ``start`` would, without starting anything."""
        with self._lock:
            self._refuse(exclusive_key)

    def _refuse(self, exclusive_key: str | None) -> None:
        """Called with the lock held."""
        if self._closed:
            raise ApiError(503, "shutting_down", "Robot App Store is closing.", "serve is stopping")
        if exclusive_key is not None and exclusive_key in self._keys:
            other = self._keys[exclusive_key]
            raise ApiError(
                409, "busy", "Still working on the last request. Try again in a moment.",
                f"job {other} is still working on {exclusive_key}", info={"job_id": other},
            )

    def _run(
        self, ctx: JobContext, fn: JobFn, exclusive_key: str | None, on_end: Callable[[Job], None] | None = None,
    ) -> None:
        job = ctx.job
        state, result, error = "done", None, None
        try:
            if job.kind == ENV_KIND:
                ctx._wait_for_slot()
                ctx._holds_slot = True
            with self._lock:
                ctx.check()
                job.state = "running"
                self._changed(job)
            result = fn(ctx)
            if result is None:
                result = {}
        except JobCancelled:
            state = "cancelled"
        except BaseException as exc:  # noqa: BLE001 — whatever happens, the job must end
            if ctx.cancelled.is_set():
                # A subprocess killed by the cancel fails in its own way: the job is still cancelled.
                state = "cancelled"
            else:
                state = "failed"
                mapped = api_error_for(exc)
                if mapped.code == "internal":
                    log.error("job %s (%s) failed", job.id, job.kind, exc_info=exc)
                error = mapped.to_dict()["error"]
        finally:
            if job.kind == ENV_KIND and ctx._holds_slot:
                ctx._holds_slot = False
                self._env_slot.release()
        self._finish(ctx, state, result if state == "done" else None, error, exclusive_key)
        if on_end is not None:
            try:
                on_end(job)
            except Exception:  # noqa: BLE001 - the job has ended either way
                log.exception("the end hook of job %s (%s) failed", job.id, job.kind)

    def _finish(
        self, ctx: JobContext, state: str, result: dict[str, Any] | None, error: dict[str, Any] | None,
        exclusive_key: str | None,
    ) -> None:
        job = ctx.job
        with self._lock:
            if exclusive_key is not None and self._keys.get(exclusive_key) == job.id:
                del self._keys[exclusive_key]
            job.state = state
            job.result = result
            job.error = error
            job.confirmation = None
            self._changed(job)
            self._finished.append(job.id)
            while len(self._finished) > self._max_finished:
                self._jobs.pop(self._finished.popleft(), None)

    def _stamp(self, job: Job) -> int:
        """Stamps grow strictly, even within one millisecond: a client keeps the message with the larger stamp."""
        return max(self._clock_ms(), job.updated_at + 1)

    def _changed(self, job: Job) -> None:
        """Called with the lock held, so events go out in order."""
        with self._lock:
            job.updated_at = self._stamp(job)
            self._bus.publish(TOPIC, job.to_dict())

    def _context(self, job_id: str) -> JobContext:
        ctx = self._jobs.get(job_id)
        if ctx is None:
            raise ApiError(404, "not_found", "That job is gone.", f"no job {job_id}")
        return ctx

    def get(self, job_id: str) -> Job:
        with self._lock:
            return self._context(job_id).job

    def log_lines(self, job_id: str) -> list[str]:
        with self._lock:
            return self._context(job_id).log_lines()

    def list_jobs(self, *, active: bool = False) -> list[dict[str, Any]]:
        with self._lock:
            return [c.job.to_dict() for c in reversed(self._jobs.values()) if not active or c.job.active]

    def confirm(self, job_id: str, *, accept: bool, confirmation_id: str | None = None) -> dict[str, Any]:
        """Answer the waiting confirmation. Refusing cancels the job and may leave the id out.

        A job cancelled while it waited is never turned back into ``running``.
        """
        if accept and confirmation_id is None:
            raise ApiError(400, "bad_request", "Bad request.", "$.confirmation_id: expected a string")
        with self._lock:
            ctx = self._context(job_id)
            if ctx.job.state != "needs_confirmation" or ctx.cancelled.is_set():
                state = "cancelled" if ctx.cancelled.is_set() else ctx.job.state
                raise ApiError(409, "job_not_waiting", "That job is not waiting for an answer.",
                               f"job {job_id} is {state}")
            waiting = (ctx.job.confirmation or {}).get("id")
            if confirmation_id is not None and confirmation_id != waiting:
                raise ApiError(409, "job_not_waiting", "That job is waiting for another answer.",
                               f"job {job_id} waits on confirmation {waiting}, not {confirmation_id}")
            if accept:
                ctx.job.state = "running"
                ctx.job.confirmation = None
                self._changed(ctx.job)
                ctx._answered.set()
                return ctx.job.to_dict()
        return self.cancel(job_id)

    def cancel(self, job_id: str) -> dict[str, Any]:
        """Ask a job to stop. It ends ``cancelled`` on its own thread; the ``jobs`` topic says when."""
        with self._lock:
            ctx = self._context(job_id)
            if not ctx.job.active:
                raise ApiError(409, "job_finished", "That job has already finished.",
                               f"job {job_id} is {ctx.job.state}")
            callbacks = ctx._cancel()
            answer = ctx.job.to_dict()
        for fn in callbacks:
            _call_quietly(fn)
        return answer

    def shutdown(self, *, timeout: float = 2.0) -> None:
        with self._lock:
            self._closed = True
            active = [c for c in self._jobs.values() if c.job.active]
        for ctx in active:
            for fn in ctx._cancel():
                _call_quietly(fn)
        deadline = time.monotonic() + timeout
        for ctx in active:
            if ctx.thread is not None:
                ctx.thread.join(max(0.0, deadline - time.monotonic()))
        still = [c.job.id for c in active if c.job.active]
        if still:
            log.warning("jobs still running as serve stops: %s", ", ".join(still))


__all__ = [
    "ACTIVE_STATES",
    "FINISHED_STATES",
    "MAX_FINISHED",
    "TOPIC",
    "WAITING_FOR_SETUP",
    "Job",
    "JobContext",
    "JobManager",
    "new_job_id",
]

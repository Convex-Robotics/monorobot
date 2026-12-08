"""Video: the codec's state and switch, "Record each run's camera", and the ``codec`` job.

While the codec's switch is off, serve never downloads, loads or keeps the library.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from monorobot.fileio import write_private_atomic
from monorobot.paths import ensure_private_dir, monorobot_home
from monorobot.serve.api import ApiError
from monorobot.serve.clips import ClipsUnavailable
from monorobot.serve.deps import ServeDeps
from monorobot.serve.events import EventBus
from monorobot.serve.topics import VIDEO
from monorobot.store.errors import NetworkError
from monorobot.video import codec
from monorobot.video.codec import Choice
from monorobot.video.encode import CodecLoadFailed

if TYPE_CHECKING:
    from monorobot.serve.jobs import Job, JobContext, JobManager

log = logging.getLogger("monorobot.serve")

TOPIC = VIDEO
KIND = "codec"
STEPS = ["download", "verify", "check"]
EXCLUSIVE_KEY = "codec"
STATES = ("ready", "downloading", "missing", "failed", "off")
RETRY_S = 600.0
SETTINGS_SCHEMA = "monorobot-video/1"
SETTINGS_FILE = "video.json"
_MISSING_CODES = ("offline", "disk_full")


def settings_path() -> Path:
    return monorobot_home() / SETTINGS_FILE


def read_record_runs() -> bool:
    try:
        data = json.loads(settings_path().read_text(encoding="utf-8"))
    except FileNotFoundError:
        return True
    except (OSError, ValueError) as exc:
        log.warning("%s can't be read, so runs are recorded: %s", settings_path(), exc)
        return True
    return not (isinstance(data, dict) and data.get("record_runs") is False)


def write_record_runs(value: bool) -> None:
    ensure_private_dir(monorobot_home())
    text = json.dumps({"schema": SETTINGS_SCHEMA, "record_runs": value}, indent=1) + "\n"
    write_private_atomic(settings_path(), text)


class VideoService:
    """Lock order: ``_ops``, then ``_lock``. ``_lock`` is never held across file work, a job call, a publish or a
    listener."""

    def __init__(self, bus: EventBus, jobs: JobManager, *, deps: ServeDeps | None = None) -> None:
        self._bus = bus
        self._jobs = jobs
        self._deps = deps or ServeDeps()
        self._lock = threading.Lock()
        self._ops = threading.RLock()
        self._outbox: list[dict[str, Any]] = []
        self._dispatching = False
        self._state = "missing"
        self._version = codec.VERSION
        self._choice: Choice | None = None
        self._pending_choice: Choice | None = None
        self._record_runs = True
        self._downloads = True
        self._job_id: str | None = None
        self._last_try: float | None = None
        self._retry_pending = False
        self._listeners: list[Callable[[dict[str, Any]], None]] = []
        self.clock: Callable[[], float] = time.monotonic


    def follow(self, runs: Any) -> None:
        runs.before_spawn(self._before_run)

    def start(self) -> None:
        """A missing codec is downloaded at serve's start: the OpenH264 licence asks for the download at install."""
        with self._ops:
            record_runs = read_record_runs()
            with self._lock:
                self._record_runs = record_runs
            self._evaluate(publish=False)
            state = self.state()
        self._flush()
        log.info("video codec: %s (%s)", state, self.codec_info()["version"])
        if state == "missing":
            self._retry("serve's start", force=True)

    def close(self) -> None:
        with self._lock:
            self._listeners = []

    def on_change(self, fn: Callable[[dict[str, Any]], None]) -> None:
        """``fn`` runs on the thread that made the change, with no lock held. It must not block."""
        with self._lock:
            self._listeners.append(fn)


    def state(self) -> str:
        with self._lock:
            return self._state

    def ready(self) -> bool:
        return self.state() == "ready"

    def record_runs(self) -> bool:
        with self._lock:
            return self._record_runs

    def codec_info(self, state: str | None = None) -> dict[str, Any]:
        with self._lock:
            return self._codec_locked(state)

    def _codec_locked(self, state: str | None = None) -> dict[str, Any]:
        return {"name": codec.NAME, "version": self._version, "state": state or self._state, "notice": codec.NOTICE}

    def video(self) -> dict[str, Any]:
        with self._lock:
            return {"record_runs": self._record_runs, "codec": self._codec_locked()}

    def unavailable(self) -> ClipsUnavailable:
        state = self.state()
        reason = {"off": "off", "failed": "failed"}.get(state, "missing")
        return ClipsUnavailable(reason, f"the video codec is {state}")

    def encoder_choice(self) -> Choice:
        with self._lock:
            if self._state == "ready" and self._choice is not None:
                return self._choice
        raise self.unavailable()

    def encode_failed(self, detail: str) -> None:
        with self._lock:
            if self._state != "ready" or (self._choice is not None and self._choice.fake):
                return
            log.warning("the video codec doesn't load here: %s", detail)
            self._set_locked("failed")
        self._flush()


    def patch(self, *, record_runs: bool | None = None, codec_enabled: bool | None = None) -> dict[str, Any]:
        retry = False
        with self._ops:
            if record_runs is not None and record_runs != self.record_runs():
                write_record_runs(record_runs)
                with self._lock:
                    self._record_runs = record_runs
                    self._queue_locked()
            if codec_enabled is False and self.state() != "off":
                self._turn_off()
            elif codec_enabled is True:
                if self.state() == "off":
                    codec.write_settings(True, None)
                    self._evaluate(publish=True)
                retry = self.state() == "missing"
        self._flush()
        if retry:
            self._retry("the switch turned on", force=True)
        return self.video()

    def _turn_off(self) -> None:
        """Called with ``_ops`` held."""
        codec.write_settings(False, None)
        with self._lock:
            job_id, self._job_id = self._job_id, None
            self._choice = None
            self._retry_pending = False
            self._set_locked("off")
        if job_id is not None:
            try:
                self._jobs.cancel(job_id)
            except ApiError:
                pass
        codec.remove()


    def start_job(self) -> Job:
        try:
            with self._ops:
                return self._start_job()
        finally:
            self._flush()

    def _start_job(self) -> Job:
        """Called with ``_ops`` held."""
        if self.state() == "off":
            raise ClipsUnavailable("off", "the video codec is off")
        self._jobs.ensure_free(EXCLUSIVE_KEY)
        with self._lock:
            before = self._state
            self._last_try = self.clock()
            self._set_locked("downloading")
        try:
            job = self._jobs.start(KIND, "", self._work, steps=list(STEPS), exclusive_key=EXCLUSIVE_KEY,
                                   on_end=self._ended)
        except BaseException:
            with self._lock:
                self._set_locked(before)
            raise
        with self._lock:
            self._job_id = job.id
            self._retry_pending = False
        return job

    def _retry(self, why: str, *, force: bool = False, wait: bool = True) -> None:
        if not self._ops.acquire(blocking=wait):
            return
        job: Job | None = None
        try:
            with self._lock:
                state, downloads, last_try = self._state, self._downloads, self._last_try
            if state not in ("missing", "failed") or not downloads:
                return
            if codec.download_base() is None:
                return
            if not force and last_try is not None and self.clock() - last_try < RETRY_S:
                return
            try:
                job = self._start_job()
            except ApiError as exc:
                if exc.code == "busy":
                    with self._lock:
                        self._retry_pending = True
                log.info("the video codec isn't fetched at %s: %s", why, exc.detail or exc.code)
        finally:
            self._ops.release()
            self._flush()
        if job is not None:
            log.info("getting the video codec (%s): job %s", why, job.id)

    def _before_run(self, run: Any) -> None:
        """Never in a run's way: it waits for nothing and raises nothing."""
        if getattr(getattr(run, "plan", None), "cameras", None):
            try:
                self._retry("a run with a camera", wait=False)
            except Exception:  # noqa: BLE001 - never in a run's way
                log.exception("the video codec's retry failed")

    def _work(self, ctx: JobContext) -> dict[str, Any]:
        pin = self._deps.codec_pin()
        env, why = codec.env_choice(pin)
        placed: list[Path] = []
        ctx.step("download", "Getting the video codec")
        try:
            if env is not None:
                choice = env
                ctx.step("verify", "The video codec named by the test switches")
            elif why is not None or pin is None:
                raise ClipsUnavailable("failed", why or "this platform has no pinned video codec")
            else:
                library = codec.installed(pin)
                if library is None:
                    base = codec.download_base()
                    if base is None:
                        raise NetworkError("the interlock reaches no codec host without MONOROBOT_OPENH264_URL")
                    archive = self._deps.codec_fetch(base, pin, progress=lambda done, total: ctx.progress(done, total))
                    placed.append(archive)
                    ctx.check()
                    ctx.step("verify", "Checking the video codec against its pins")
                    library = codec.unpack(archive, pin)
                    placed.append(library)
                else:
                    ctx.step("verify", "The video codec is on disk already")
                choice = Choice(library=str(library), sha256=pin.library_sha256)
            ctx.check()
            ctx.step("check", "Trying the video codec")
            try:
                version = self._deps.codec_check(choice, on_cancel=ctx.on_cancel)
            except Exception as exc:  # noqa: BLE001 - CodecLoadFailed, or a child that didn't run
                ctx.check()
                log.warning("the video codec doesn't work here: %s", exc)
                if env is None and choice.library is not None:
                    placed.append(Path(choice.library))
                # Any other error's text may name a path, and an answer never carries one.
                why = str(exc) if isinstance(exc, CodecLoadFailed) else type(exc).__name__
                raise ClipsUnavailable("failed", f"the video codec doesn't load or encode here: {why}") from exc
            ctx.check()
            if placed:
                codec.write_settings(True, pin.library_sha256 if pin is not None else None)
        except BaseException as exc:
            for path in placed:
                _unlink(path)
            if isinstance(exc, OSError):
                log.warning("the video codec's files can't be written: %s", exc)
                raise _without_paths(exc) from exc
            raise
        ctx.log(f"video codec ready: {version}")
        with self._lock:
            self._pending_choice = choice
        return {"codec": {**self.codec_info("ready"), "version": choice.version}}

    def _ended(self, job: Job) -> None:
        retry = False
        with self._ops:
            with self._lock:
                if self._job_id == job.id:
                    self._job_id = None
                off = self._state == "off"
            if off:
                codec.remove()
            elif job.state == "done":
                with self._lock:
                    self._choice, self._pending_choice = self._pending_choice, None
                    self._version = self._choice.version if self._choice is not None else codec.VERSION
                    self._set_locked("ready" if self._choice is not None else "failed")
            elif job.state == "cancelled":
                self._evaluate(publish=True)
            else:
                code = (job.error or {}).get("code")
                with self._lock:
                    self._choice = None
                    self._set_locked("missing" if code in _MISSING_CODES else "failed")
                log.info("the video codec job ended %s (%s): the codec reads %s", job.state, code, self.state())
            with self._lock:
                retry, self._retry_pending = self._retry_pending and self._state in ("missing", "failed"), False
        self._flush()
        if retry:
            self._retry("a retry asked for while the last job ran", force=True)


    def _evaluate(self, *, publish: bool) -> None:
        with self._ops:
            pin = self._deps.codec_pin()
            state, choice, downloads = self._read_state(pin)
            with self._lock:
                self._choice = choice
                self._version = choice.version if choice is not None else codec.VERSION
                self._downloads = downloads
                if publish:
                    self._set_locked(state)
                else:
                    self._state = state

    def _read_state(self, pin: codec.Pin | None) -> tuple[str, Choice | None, bool]:
        if not codec.read_enabled():
            codec.remove()
            return "off", None, False
        env, why = codec.env_choice(pin)
        if env is not None:
            return "ready", env, False
        if why is not None:
            return "failed", None, False
        if pin is None:
            log.info("no video codec is pinned for this platform %s", codec.platform_key())
            return "failed", None, False
        library = codec.installed(pin)
        if library is not None:
            return "ready", Choice(library=str(library), sha256=pin.library_sha256), True
        if (codec.library_dir() / pin.library).exists():
            log.warning("the video codec on disk isn't the pinned file, so it is fetched again")
            codec.remove()
        return "missing", None, True

    def _set_locked(self, state: str) -> None:
        """Called with ``_lock`` held."""
        if state != self._state:
            self._state = state
            self._queue_locked()

    def _queue_locked(self) -> None:
        self._outbox.append({"record_runs": self._record_runs, "codec": self._codec_locked()})

    def _flush(self) -> None:
        """One thread delivers at a time. A thread that finds another delivering leaves its events to it."""
        with self._lock:
            if self._dispatching:
                return
            self._dispatching = True
        try:
            while True:
                with self._lock:
                    if not self._outbox:
                        self._dispatching = False
                        return
                    batch, self._outbox = self._outbox, []
                    listeners = list(self._listeners)
                for video in batch:
                    self._bus.publish(TOPIC, {"event": "changed", "video": video})
                    for fn in listeners:
                        try:
                            fn(video)
                        except Exception:  # noqa: BLE001 - a listener's bug never stops the switch
                            log.exception("a video listener failed")
        except BaseException:
            with self._lock:
                self._dispatching = False
            raise


def _without_paths(exc: OSError) -> OSError:
    """An answer never carries a path: only the errno and the system's reason are kept."""
    reason = exc.strerror or "the codec's files can't be written"
    return OSError(reason) if exc.errno is None else OSError(exc.errno, reason)


def _unlink(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    except OSError as exc:
        log.warning("%s can't be deleted: %s", path, exc)


__all__ = [
    "EXCLUSIVE_KEY",
    "KIND",
    "RETRY_S",
    "STATES",
    "STEPS",
    "TOPIC",
    "VideoService",
    "read_record_runs",
    "settings_path",
    "write_record_runs",
]

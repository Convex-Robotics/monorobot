"""``serve/video.py``: the codec's states, both switches, the ``codec`` job and its retries.

The pin, the download and the check are stand-ins: nothing is downloaded and no library is loaded.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from monorobot.paths import monorobot_home
from monorobot.serve.api import ApiError
from monorobot.serve.clips import ClipsUnavailable
from monorobot.serve.deps import ServeDeps
from monorobot.serve.errors import api_error_for
from monorobot.serve.events import EventBus
from monorobot.serve.jobs import JobManager
from monorobot.serve.video import RETRY_S, VideoService
from monorobot.store.errors import DiskFullError, IntegrityError, NetworkError
from monorobot.video import codec
from monorobot.video.codec import FAKE, Choice
from monorobot.video.encode import CodecLoadFailed
from tests.unit.video_helpers import StandIn, stand_in

pytestmark = pytest.mark.unit

SEAM = "http://127.0.0.1:5999/"
NOTICE = "OpenH264 Video Codec provided by Cisco Systems, Inc."


def _wait(check: Callable[[], bool], timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


class Runs:
    def __init__(self) -> None:
        self.before: list[Any] = []

    def before_spawn(self, fn: Any) -> None:
        self.before.append(fn)

    def spawn(self, *, cameras: tuple[Any, ...] = ("wrist",)) -> None:
        run = SimpleNamespace(plan=SimpleNamespace(cameras=cameras))
        for fn in self.before:
            fn(run)


class Setup:
    def __init__(self, lib: StandIn) -> None:
        self.lib = lib
        self.pin = lib.pin
        self.bus = EventBus()
        self.events, _, _ = self.bus.subscribe(topics=("video",))
        self.jobs = JobManager(self.bus)
        self.fetches: list[str] = []
        self.checks: list[Choice] = []
        self.fetch_fails: BaseException | None = None
        self.check_fails: BaseException | None = None
        self.archive: bytes = lib.archive
        self.gate = threading.Event()
        self.gate.set()
        deps = ServeDeps(codec_pin=lambda: self.pin, codec_fetch=self._fetch, codec_check=self._check)
        self.video = VideoService(self.bus, self.jobs, deps=deps)
        self.runs = Runs()
        self.video.follow(self.runs)
        self.now = 1000.0
        self.video.clock = lambda: self.now

    def _fetch(self, base: str, pin: Any, *, progress: Any = None) -> Path:
        self.fetches.append(base)
        assert self.gate.wait(10)
        if self.fetch_fails is not None:
            raise self.fetch_fails
        folder = codec.library_dir()
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f".{pin.archive}.stand-in"                 # a name of its own, as the real download's
        path.write_bytes(self.archive)
        try:
            if progress is not None:
                progress(len(self.archive), pin.archive_size)
        except BaseException:
            path.unlink()                                          # a failure leaves no file, as the real one
            raise
        return path

    def _check(self, choice: Choice, *, on_cancel: Any = None) -> str:
        self.checks.append(choice)
        if self.check_fails is not None:
            raise self.check_fails
        return choice.version

    def states(self) -> list[str]:
        out = []
        while (event := self.events.next(0.05)) is not None:
            out.append(event.data["video"]["codec"]["state"])
        return out

    def job_done(self) -> dict[str, Any]:
        jobs = [j for j in self.jobs.list_jobs() if j["kind"] == "codec"]
        assert jobs, "no codec job"
        _wait(lambda: self.jobs.get(jobs[0]["id"]).state in ("done", "failed", "cancelled"))
        _wait(lambda: self.video.state() != "downloading")
        return self.jobs.get(jobs[0]["id"]).to_dict()

    def install(self) -> Path:
        folder = codec.library_dir()
        folder.mkdir(parents=True, exist_ok=True)
        (folder / self.pin.library).write_bytes(self.lib.library)
        return folder / self.pin.library

    def close(self) -> None:
        self.gate.set()
        self.jobs.shutdown(timeout=2.0)


@pytest.fixture
def setup() -> Iterator[Setup]:
    made = Setup(stand_in())
    yield made
    made.close()


@pytest.fixture
def seam(switch_env) -> None:
    """The codec's download goes to a loopback seam, the only host the test interlock lets it reach."""
    switch_env(MONOROBOT_TEST_SEAMS="1", MONOROBOT_OPENH264_URL=SEAM)


def test_under_the_interlock_without_a_seam_the_codec_stays_missing(setup: Setup) -> None:
    setup.video.start()
    assert setup.video.video() == {"record_runs": True, "codec": {
        "name": "OpenH264", "version": "2.7.0", "state": "missing", "notice": NOTICE}}
    assert not setup.video.ready() and setup.jobs.list_jobs() == []
    with pytest.raises(ClipsUnavailable) as caught:
        setup.video.encoder_choice()
    assert caught.value.reason == "missing"
    setup.runs.spawn()                                          # a run with a camera: still no host
    assert setup.jobs.list_jobs() == [] and setup.fetches == []


def test_the_fake_encoder_reads_ready_with_version_fake(setup: Setup, fake_encoder: None) -> None:
    setup.video.start()
    assert setup.video.codec_info() == {"name": "OpenH264", "version": "fake", "state": "ready", "notice": NOTICE}
    assert setup.video.encoder_choice() is FAKE
    assert setup.jobs.list_jobs() == [] and setup.fetches == []


def test_a_library_on_disk_is_hashed_again_before_it_reads_ready(setup: Setup) -> None:
    library = setup.install()
    setup.video.start()
    assert setup.video.state() == "ready"
    assert setup.video.encoder_choice() == Choice(library=str(library), sha256=setup.pin.library_sha256)
    library.write_bytes(b"tampered")
    setup.video._evaluate(publish=False)
    assert setup.video.state() == "missing" and not codec.library_dir().exists()


def test_monorobot_openh264_is_used_only_when_it_is_the_pinned_file(setup: Setup, switch_env, tmp_path: Path) -> None:
    named = tmp_path / "lib.so"
    named.write_bytes(setup.lib.library)
    switch_env(MONOROBOT_OPENH264=str(named), MONOROBOT_TEST_SEAMS="1", MONOROBOT_OPENH264_URL=SEAM)
    setup.video.start()
    assert setup.video.state() == "ready"
    assert setup.video.encoder_choice().library == str(named)
    named.write_bytes(b"something else")
    setup.video._evaluate(publish=False)
    assert setup.video.state() == "failed"
    setup.runs.spawn()
    assert setup.fetches == []                                  # MONOROBOT_OPENH264: nothing is ever downloaded


def test_a_platform_with_no_pin_reads_failed_and_downloads_nothing(setup: Setup, seam: None) -> None:
    setup.pin = None
    setup.video.start()
    assert setup.video.state() == "failed"
    setup.runs.spawn()
    assert setup.fetches == [] and setup.jobs.list_jobs() == []


def test_serve_fetches_a_missing_codec_at_its_start(setup: Setup, seam: None) -> None:
    setup.video.start()
    done = setup.job_done()
    assert done["state"] == "done", done
    assert (done["kind"], done["target"], done["steps"]) == ("codec", "", ["download", "verify", "check"])
    assert done["result"] == {"codec": {"name": "OpenH264", "version": "2.7.0", "state": "ready", "notice": NOTICE}}
    assert setup.fetches == [SEAM]
    assert setup.video.state() == "ready" and setup.states() == ["downloading", "ready"]
    library = codec.library_dir() / setup.pin.library
    assert setup.checks == [Choice(library=str(library), sha256=setup.pin.library_sha256)]
    assert sorted(p.name for p in codec.library_dir().iterdir()) == [setup.pin.library]   # the .bz2 is gone
    assert json.loads(codec.settings_path().read_text())["sha256"] == setup.pin.library_sha256


@pytest.mark.parametrize(("fail", "code", "state"), [
    (NetworkError("no route to host"), "offline", "missing"),
    (DiskFullError("No space left on device"), "disk_full", "missing"),
    (IntegrityError("not the pinned file"), "damaged_download", "failed"),
])
def test_a_failed_download_leaves_the_codec_missing_or_failed(
    setup: Setup, seam: None, fail: BaseException, code: str, state: str,
) -> None:
    setup.fetch_fails = fail
    setup.video.start()
    done = setup.job_done()
    assert (done["state"], done["error"]["code"]) == ("failed", code)
    assert setup.video.state() == state
    assert not (codec.library_dir() / setup.pin.library).exists()


def test_an_archive_that_isnt_the_pinned_one_fails_verify(setup: Setup, seam: None) -> None:
    setup.archive = b"another file"
    setup.video.start()
    done = setup.job_done()
    assert (done["state"], done["error"]["code"]) == ("failed", "damaged_download")
    assert setup.video.state() == "failed" and setup.checks == []
    assert list(codec.library_dir().iterdir()) == []


def test_a_library_that_doesnt_load_here_reads_failed_and_isnt_kept(setup: Setup, seam: None) -> None:
    setup.check_fails = CodecLoadFailed("dlopen: wrong architecture")
    setup.video.start()
    done = setup.job_done()
    assert (done["state"], done["error"]["code"], done["error"]["info"]) == (
        "failed", "clips_unavailable", {"reason": "failed"})
    assert setup.video.state() == "failed"
    assert not (codec.library_dir() / setup.pin.library).exists()


def test_a_cancelled_job_leaves_no_library_and_no_archive(setup: Setup, seam: None) -> None:
    setup.gate.clear()
    setup.video.start()
    [job] = setup.jobs.list_jobs()
    _wait(lambda: setup.fetches)
    setup.jobs.cancel(job["id"])
    setup.gate.set()
    done = setup.job_done()
    assert done["state"] == "cancelled"
    assert setup.video.state() == "missing"
    assert not codec.library_dir().exists() or list(codec.library_dir().iterdir()) == []


def test_one_codec_job_at_a_time_and_none_while_off(setup: Setup, seam: None) -> None:
    setup.gate.clear()
    setup.video.start()
    [job] = setup.jobs.list_jobs()
    with pytest.raises(ApiError) as caught:
        setup.video.start_job()
    assert (caught.value.status, caught.value.code, caught.value.info) == (409, "busy", {"job_id": job["id"]})
    assert setup.video.state() == "downloading"
    setup.gate.set()
    setup.job_done()
    setup.video.patch(codec_enabled=False)
    with pytest.raises(ClipsUnavailable) as off:
        setup.video.start_job()
    err = api_error_for(off.value)
    assert (err.status, err.code, err.info) == (503, "clips_unavailable", {"reason": "off"})


def test_try_again_on_a_ready_codec_checks_it_again_without_a_download(setup: Setup, seam: None) -> None:
    setup.install()
    setup.video.start()
    job = setup.video.start_job()
    assert setup.job_done()["state"] == "done" and job.kind == "codec"
    assert setup.fetches == [] and len(setup.checks) == 1 and setup.video.ready()


def test_a_library_on_disk_that_an_encode_found_broken_is_checked_again_and_dropped(setup: Setup, seam: None) -> None:
    setup.install()
    setup.video.start()
    setup.video.encode_failed("dlopen failed")
    setup.check_fails = CodecLoadFailed("dlopen failed")
    setup.now += RETRY_S
    setup.runs.spawn()                                           # the retry before a run with a camera
    done = setup.job_done()
    assert (done["state"], done["error"]["info"]) == ("failed", {"reason": "failed"})
    assert setup.fetches == [] and not (codec.library_dir() / setup.pin.library).exists()
    assert setup.video.state() == "failed"


def test_turning_the_codec_off_deletes_it_and_cancels_its_job(setup: Setup, seam: None) -> None:
    setup.gate.clear()
    setup.video.start()
    [job] = setup.jobs.list_jobs()
    heard: list[dict[str, Any]] = []
    setup.video.on_change(heard.append)
    answer = setup.video.patch(codec_enabled=False)
    setup.gate.set()
    assert answer["codec"]["state"] == "off" and heard[-1]["codec"]["state"] == "off"
    _wait(lambda: setup.jobs.get(job["id"]).state == "cancelled")
    _wait(lambda: not codec.library_dir().exists())
    assert setup.video.state() == "off"
    assert json.loads(codec.settings_path().read_text())["enabled"] is False
    with pytest.raises(ClipsUnavailable) as caught:
        setup.video.encoder_choice()
    assert caught.value.reason == "off"
    fresh = VideoService(EventBus(), setup.jobs, deps=ServeDeps(codec_pin=lambda: setup.pin))
    fresh.start()
    assert fresh.state() == "off"                               # it stays off across a restart


def test_a_switch_off_at_start_keeps_no_library_left_from_before(setup: Setup) -> None:
    """The licence: while the codec is off, serve keeps no library, even one a crash left behind."""
    setup.install()
    codec.write_settings(False)
    setup.video.start()
    assert setup.video.state() == "off" and not codec.library_dir().exists()


def test_turning_the_codec_on_again_fetches_it(setup: Setup, seam: None) -> None:
    setup.install()
    setup.video.start()
    setup.video.patch(codec_enabled=False)
    assert not codec.library_dir().exists()
    setup.video.patch(codec_enabled=True)
    assert setup.job_done()["state"] == "done"
    assert setup.video.state() == "ready" and setup.fetches == [SEAM]
    assert setup.video.patch(codec_enabled=True)["codec"]["state"] == "ready"      # on and on: nothing new
    assert setup.fetches == [SEAM]


def test_turning_a_missing_codec_on_fetches_it_at_once(setup: Setup, seam: None) -> None:
    setup.fetch_fails = NetworkError("offline")
    setup.video.start()
    setup.job_done()
    assert setup.video.state() == "missing" and len(setup.fetches) == 1
    setup.fetch_fails = None
    setup.video.patch(codec_enabled=True)                        # on already, and missing: fetched now
    _wait(lambda: setup.video.state() == "ready")
    assert len(setup.fetches) == 2


def test_the_fake_encoders_switch_still_turns_it_off_and_on(setup: Setup, fake_encoder: None) -> None:
    setup.video.start()
    assert setup.video.patch(codec_enabled=False)["codec"]["state"] == "off"
    assert setup.video.patch(codec_enabled=True)["codec"] == {
        "name": "OpenH264", "version": "fake", "state": "ready", "notice": NOTICE}
    assert setup.fetches == []


def test_record_runs_is_kept_privately_and_heard(setup: Setup) -> None:
    setup.video.start()
    heard: list[dict[str, Any]] = []
    setup.video.on_change(heard.append)
    assert setup.video.record_runs() is True
    assert setup.video.patch(record_runs=False)["record_runs"] is False
    path = monorobot_home() / "video.json"
    assert json.loads(path.read_text()) == {"schema": "monorobot-video/1", "record_runs": False}
    assert os.stat(path).st_mode & 0o777 == 0o600
    assert heard and heard[-1]["record_runs"] is False
    setup.video.patch(record_runs=False)                         # no change: no event
    assert len(heard) == 1
    fresh = VideoService(EventBus(), setup.jobs, deps=ServeDeps(codec_pin=lambda: setup.pin))
    fresh.start()
    assert fresh.record_runs() is False
    path.write_text("{broken")
    fresh.start()
    assert fresh.record_runs() is True                           # unreadable: on


def test_a_missing_codec_is_tried_again_before_a_run_with_a_camera_at_most_every_ten_minutes(
    setup: Setup, seam: None,
) -> None:
    setup.fetch_fails = NetworkError("offline")
    setup.video.start()
    setup.job_done()
    assert setup.fetches == [SEAM] and setup.video.state() == "missing"
    setup.runs.spawn()                                          # within 10 minutes: not again
    setup.runs.spawn(cameras=())                                # no camera: never
    assert len(setup.fetches) == 1
    setup.now += RETRY_S
    setup.fetch_fails = None
    setup.runs.spawn(cameras=())
    assert len(setup.jobs.list_jobs()) == 1
    setup.runs.spawn()
    _wait(lambda: len([j for j in setup.jobs.list_jobs() if j["kind"] == "codec"]) == 2)
    _wait(lambda: setup.video.state() == "ready")
    assert len(setup.fetches) == 2


def test_an_encode_that_cant_load_the_library_makes_the_codec_failed(setup: Setup) -> None:
    setup.install()
    setup.video.start()
    setup.video.encode_failed("dlopen failed")
    assert setup.video.state() == "failed" and setup.states() == ["failed"]
    with pytest.raises(ClipsUnavailable) as caught:
        setup.video.encoder_choice()
    assert caught.value.reason == "failed"


def test_the_fake_never_reads_failed(setup: Setup, fake_encoder: None) -> None:
    setup.video.start()
    setup.video.encode_failed("not possible")
    assert setup.video.state() == "ready"


def _from_another_thread(fn: Callable[[], Any], timeout: float = 2.0) -> bool:
    done = threading.Event()

    def call() -> None:
        fn()
        done.set()

    threading.Thread(target=call, daemon=True).start()
    return done.wait(timeout)


def test_events_and_listeners_run_with_no_lock_of_the_service_held(setup: Setup, fake_encoder: None) -> None:
    setup.video.start()
    heard: list[tuple[str, bool, bool]] = []

    def listener(video: dict[str, Any]) -> None:
        reads = _from_another_thread(lambda: (setup.video.ready(), setup.video.video()))
        changes = _from_another_thread(lambda: setup.video.patch(record_runs=True))
        heard.append((video["codec"]["state"], reads, changes))

    setup.video.on_change(listener)
    setup.video.patch(codec_enabled=False)
    setup.video.patch(codec_enabled=True)
    assert heard == [("off", True, True), ("ready", True, True)]
    assert setup.states() == ["off", "ready"]


def test_health_and_an_encode_never_wait_on_the_files(setup: Setup, monkeypatch: pytest.MonkeyPatch) -> None:
    library = setup.install()
    setup.video.start()
    hashing = threading.Event()
    release = threading.Event()
    real = codec.installed

    def slow(pin: Any) -> Any:
        hashing.set()
        assert release.wait(10)
        return real(pin)

    monkeypatch.setattr(codec, "installed", slow)
    worker = threading.Thread(target=lambda: setup.video._evaluate(publish=True), daemon=True)
    worker.start()
    try:
        assert hashing.wait(5)
        started = time.monotonic()
        assert setup.video.ready() and setup.video.encoder_choice().library == str(library)
        assert setup.video.video()["codec"]["state"] == "ready"
        assert time.monotonic() - started < 0.5
    finally:
        release.set()
        worker.join(5)


def test_a_run_never_waits_for_a_change_in_progress(setup: Setup, seam: None) -> None:
    held, release = threading.Event(), threading.Event()

    def hold() -> None:                                            # as another change that hashes or deletes
        with setup.video._ops:
            held.set()
            release.wait(10)

    holder = threading.Thread(target=hold, daemon=True)
    holder.start()
    try:
        assert held.wait(5)
        started = time.monotonic()
        setup.runs.spawn()
        assert time.monotonic() - started < 0.2 and setup.jobs.list_jobs() == []
    finally:
        release.set()
        holder.join(5)
    setup.runs.spawn()                                             # free again: the retry is made
    _wait(lambda: setup.video.state() == "ready")


def test_off_and_on_again_while_a_download_hangs_fetches_once_it_ends(setup: Setup, seam: None) -> None:
    """The cancelled job keeps the ``codec`` key until its download returns: the retry asked for meanwhile is refused
    busy, so it is remembered and made when that job ends."""
    setup.gate.clear()
    setup.video.start()
    [first] = setup.jobs.list_jobs()
    _wait(lambda: setup.fetches)
    setup.video.patch(codec_enabled=False)
    assert setup.video.patch(codec_enabled=True)["codec"]["state"] == "missing"
    assert len(setup.jobs.list_jobs()) == 1                       # refused busy: the first job still runs
    setup.gate.set()
    _wait(lambda: setup.jobs.get(first["id"]).state == "cancelled")
    _wait(lambda: setup.video.state() == "ready")
    assert len(setup.fetches) == 2 and len(setup.jobs.list_jobs()) == 2


def test_a_cancel_alone_is_not_undone(setup: Setup, seam: None) -> None:
    setup.gate.clear()
    setup.video.start()
    [job] = setup.jobs.list_jobs()
    _wait(lambda: setup.fetches)
    setup.jobs.cancel(job["id"])
    setup.gate.set()
    _wait(lambda: setup.jobs.get(job["id"]).state == "cancelled")
    _wait(lambda: setup.video.state() == "missing")
    time.sleep(0.2)
    assert len(setup.jobs.list_jobs()) == 1                       # nothing asked for a retry meanwhile

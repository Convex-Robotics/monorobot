from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from typing import Any

import pytest

from monorobot.cancel import JobCancelled
from monorobot.packaging.install import InstallError
from monorobot.serve.api import ApiError
from monorobot.serve.events import EventBus
from monorobot.serve.jobs import WAITING_FOR_SETUP, JobContext, JobManager
from monorobot.store.errors import DiskFullError, StoreOff

TOKEN = "ghp_" + "a" * 36


class FakeClock:
    def __init__(self) -> None:
        self.now = 1_791_800_000_000

    def __call__(self) -> int:
        return self.now


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def bus() -> EventBus:
    return EventBus()


@pytest.fixture
def jobs(bus: EventBus, clock: FakeClock):
    manager = JobManager(bus, clock_ms=clock, env_slot=threading.Semaphore(1))
    try:
        yield manager
    finally:
        manager.shutdown(timeout=2.0)


def _wait_state(manager: JobManager, job_id: str, *states: str, timeout: float = 5.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while True:
        job = manager.get(job_id).to_dict()
        if job["state"] in states:
            return job
        if time.monotonic() > deadline:
            raise AssertionError(f"job {job_id} is {job['state']}, not {states}")
        time.sleep(0.01)


def _wait_for(condition: Callable[[], bool], timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("condition not met in time")
        time.sleep(0.01)


def _events(sub) -> list[dict[str, Any]]:
    out = []
    while (event := sub.next(timeout=0)) is not None:
        assert event.topic == "jobs"
        out.append(event.data)
    return out


def test_a_job_goes_queued_running_done_with_its_result(jobs: JobManager, bus: EventBus, clock: FakeClock) -> None:
    sub, _, _ = bus.subscribe()
    gate = threading.Event()

    def work(ctx: JobContext) -> dict[str, Any]:
        gate.wait(5)
        ctx.step("download", "Downloading 6.2 MB")
        ctx.step("verify")
        return {"name": "pick", "version": "0.2.0", "path": "/x"}

    job = jobs.start("install", "acme/pick", work, steps=["resolve", "download", "verify"], exclusive_key="app:pick")
    first = job.to_dict()
    assert first["id"].startswith("j_") and len(first["id"]) == 14
    assert first["state"] in ("queued", "running")
    assert set(first) == {"id", "kind", "target", "state", "step", "steps", "progress", "message",
                          "confirmation", "result", "error", "created_at", "updated_at"}
    assert first["progress"] == {"done": 0, "total": None, "unit": "none", "rate": None, "eta_ms": None}
    assert first["created_at"] == clock.now
    gate.set()
    done = _wait_state(jobs, job.id, "done")
    assert done["result"] == {"name": "pick", "version": "0.2.0", "path": "/x"}
    assert (done["step"], done["error"], done["confirmation"]) == ("verify", None, None)

    events = _events(sub)
    assert [(e["state"], e["step"]) for e in events] == [
        ("queued", ""), ("running", ""), ("running", "download"), ("running", "verify"), ("done", "verify"),
    ]
    assert events[2]["message"] == "Downloading 6.2 MB"


def test_a_job_that_returns_nothing_ends_done_with_an_empty_result(jobs: JobManager) -> None:
    job = jobs.start("env", "pick", lambda ctx: None, steps=["python"])
    assert _wait_state(jobs, job.id, "done")["result"] == {}


def test_a_failure_is_mapped_to_an_error_object(jobs: JobManager) -> None:
    def refused(ctx: JobContext) -> None:
        raise ApiError(409, "app_running", "Stop pick first.", "pick is running", info={"name": "pick"})

    job = jobs.start("update", "pick", refused, steps=["install"])
    failed = _wait_state(jobs, job.id, "failed")
    assert failed["error"] == {"code": "app_running", "message": "Stop pick first.", "detail": "pick is running",
                               "info": {"name": "pick"}}
    assert failed["result"] is None


def test_engine_exceptions_fail_the_job_with_the_error_tables_code_and_info(jobs: JobManager) -> None:
    def no_room(ctx: JobContext) -> None:
        message = "pick needs 2 GB but only 1 GB is free"
        raise InstallError(message) from DiskFullError(message, needed_bytes=2_000_000_000)

    def store_off(ctx: JobContext) -> None:
        raise StoreOff(f"the store is off; token {TOKEN}")

    full = _wait_state(jobs, jobs.start("install", "acme/pick", no_room, steps=["install"]).id, "failed")
    assert (full["error"]["code"], full["error"]["info"]) == ("disk_full", {"needed_bytes": 2_000_000_000})
    off = _wait_state(jobs, jobs.start("update", "pick", store_off, steps=["resolve"]).id, "failed")
    assert off["error"]["code"] == "store_unavailable"
    assert off["error"]["message"] == "The store is off on this computer."
    assert "info" not in off["error"]
    assert TOKEN not in off["error"]["detail"]


def test_an_unexpected_exception_is_internal_and_never_shows_a_token(
    jobs: JobManager, caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger="monorobot.serve")

    def broken(ctx: JobContext) -> None:
        raise RuntimeError(f"push failed with {TOKEN}")

    failed = _wait_state(jobs, jobs.start("publish", "", broken, steps=["pack"]).id, "failed")
    assert failed["error"]["code"] == "internal"
    assert TOKEN not in failed["error"]["detail"]
    assert "[token]" in failed["error"]["detail"]
    assert "Traceback" in caplog.text and "push failed with [token]" in caplog.text
    assert TOKEN not in caplog.text


def test_a_second_job_on_the_same_key_is_refused_before_it_runs(jobs: JobManager) -> None:
    gate = threading.Event()
    first = jobs.start("install", "acme/pick", lambda ctx: gate.wait(5) and None, steps=["install"],
                       exclusive_key="app:pick")
    ran = []
    with pytest.raises(ApiError) as caught:
        jobs.start("uninstall", "pick", lambda ctx: ran.append(1), steps=["remove"], exclusive_key="app:pick")
    assert (caught.value.status, caught.value.code) == (409, "busy")
    assert caught.value.info == {"job_id": first.id}
    assert caught.value.to_dict()["error"]["info"] == {"job_id": first.id}
    other = jobs.start("install", "acme/wave", lambda ctx: None, steps=["install"], exclusive_key="app:wave")
    _wait_state(jobs, other.id, "done")
    gate.set()
    _wait_state(jobs, first.id, "done")
    assert ran == []
    again = jobs.start("uninstall", "pick", lambda ctx: None, steps=["remove"], exclusive_key="app:pick")
    _wait_state(jobs, again.id, "done")


def test_a_confirmation_waits_for_the_answer(jobs: JobManager) -> None:
    def work(ctx: JobContext) -> dict[str, Any]:
        ctx.step("verify")
        ctx.confirm({"kind": "install_sheet", "reasons": ["permissions_changed"], "sheet": {}})
        ctx.step("install")
        return {"name": "pick"}

    job = jobs.start("install", "acme/pick", work, steps=["verify", "install"])
    waiting = _wait_state(jobs, job.id, "needs_confirmation")
    assert waiting["confirmation"] == {
        "id": "1", "kind": "install_sheet", "reasons": ["permissions_changed"], "sheet": {},
    }
    answered = jobs.confirm(job.id, accept=True, confirmation_id="1")
    assert (answered["state"], answered["confirmation"]) == ("running", None)
    assert _wait_state(jobs, job.id, "done")["result"] == {"name": "pick"}
    with pytest.raises(ApiError) as caught:
        jobs.confirm(job.id, accept=True, confirmation_id="1")
    assert (caught.value.status, caught.value.code) == (409, "job_not_waiting")


def test_stamps_grow_strictly_on_a_clock_that_stands_still(
    jobs: JobManager, bus: EventBus, clock: FakeClock,
) -> None:
    """Each stamp is ``max(now, previous updated_at + 1)``, so no two messages share one."""
    sub, _, _ = bus.subscribe(topics=("jobs",))
    answered = threading.Event()

    def work(ctx: JobContext) -> None:
        ctx.step("connect")
        ctx.message("connected")
        ctx.progress(1, 10, "items")                 # published
        ctx.progress(2, 10, "items")                 # throttled: stamped, not published
        ctx.confirm({"kind": "calibrate_step", "step": "middle", "live": None})
        answered.wait(5)
        ctx.step("save")

    job = jobs.start("calibrate", "sim-follower-1", work, steps=["connect", "save"])
    _wait_state(jobs, job.id, "needs_confirmation")
    # The clock never moved, so every stamp past the first is the one before plus one millisecond.
    answer = jobs.confirm(job.id, accept=True, confirmation_id="1")
    answered.set()
    _wait_state(jobs, job.id, "done")
    events = _events(sub)
    stamps = [e["updated_at"] for e in events]
    assert stamps[0] == clock.now == events[0]["created_at"]          # queued: the clock's own time
    assert all(later > earlier for earlier, later in zip(stamps, stamps[1:], strict=False)), stamps
    assert [(e["state"], e["step"]) for e in events][-3:] == [
        ("running", "connect"), ("running", "save"), ("done", "save"),
    ]
    # The confirm's answer is the change the answer made: older than the next step's event, never tied.
    assert answer["state"] == "running" and answer["updated_at"] in stamps
    next_step = next(e for e in events if e["step"] == "save")
    assert answer["updated_at"] < next_step["updated_at"]
    assert jobs.get(job.id).updated_at == stamps[-1]


def test_each_confirmation_of_a_job_gets_the_next_id(jobs: JobManager, bus: EventBus) -> None:
    sub, _, _ = bus.subscribe(topics=("jobs",))

    def work(ctx: JobContext) -> None:
        payload = {"id": "mine", "kind": "calibrate_step", "step": "middle", "live": None}
        ctx.confirm(payload)
        assert payload["id"] == "mine"   # the caller's dict is left as it was
        ctx.confirm({"kind": "calibrate_step", "step": "range", "live": None})

    job = jobs.start("calibrate", "sim-follower-1", work, steps=["middle", "range"])
    first = _wait_state(jobs, job.id, "needs_confirmation")["confirmation"]
    assert first == {"id": "1", "kind": "calibrate_step", "step": "middle", "live": None}
    jobs.confirm(job.id, accept=True, confirmation_id="1")
    _wait_for(lambda: (jobs.get(job.id).confirmation or {}).get("id") == "2")
    second = jobs.get(job.id).to_dict()["confirmation"]
    assert (second["id"], second["step"]) == ("2", "range")
    # The first prompt, answered late: refused, and the job keeps waiting on the second.
    with pytest.raises(ApiError) as caught:
        jobs.confirm(job.id, accept=True, confirmation_id="1")
    assert (caught.value.status, caught.value.code) == (409, "job_not_waiting")
    assert "waits on confirmation 2, not 1" in caught.value.detail
    assert jobs.get(job.id).state == "needs_confirmation"
    jobs.confirm(job.id, accept=True, confirmation_id="2")
    _wait_state(jobs, job.id, "done")
    waiting_ids = [e["confirmation"]["id"] for e in _events(sub) if e["state"] == "needs_confirmation"]
    assert waiting_ids == ["1", "2"]


def test_a_republished_confirmation_keeps_its_id(jobs: JobManager, bus: EventBus) -> None:
    published = threading.Event()
    results: list[bool] = []

    def work(ctx: JobContext) -> None:
        def widen() -> None:
            _wait_for(lambda: ctx.job.state == "needs_confirmation")
            for pos in (2000, 2100):
                results.append(ctx.update_confirmation({"live": {"joints": [{"pos": pos}]}, "id": "9"}))
            published.set()

        threading.Thread(target=widen, daemon=True).start()
        ctx.confirm({"kind": "calibrate_step", "step": "range", "live": None})
        results.append(ctx.update_confirmation({"live": None}))   # answered: nothing waits any more

    job = jobs.start("calibrate", "sim-follower-1", work, steps=["range"])
    assert published.wait(5)
    waiting = jobs.get(job.id).to_dict()["confirmation"]
    assert waiting == {"id": "1", "kind": "calibrate_step", "step": "range", "live": {"joints": [{"pos": 2100}]}}
    jobs.confirm(job.id, accept=True, confirmation_id="1")
    _wait_state(jobs, job.id, "done")
    assert results == [True, True, False]


def test_accepting_needs_the_confirmation_id(jobs: JobManager) -> None:
    job = jobs.start("install", "acme/pick", lambda ctx: ctx.confirm({"kind": "install_sheet"}), steps=["verify"])
    _wait_state(jobs, job.id, "needs_confirmation")
    with pytest.raises(ApiError) as caught:
        jobs.confirm(job.id, accept=True)
    assert (caught.value.status, caught.value.code) == (400, "bad_request")
    assert jobs.get(job.id).state == "needs_confirmation"
    with pytest.raises(ApiError) as caught:
        jobs.confirm(job.id, accept=False, confirmation_id="7")   # an id that is given must match
    assert caught.value.code == "job_not_waiting"
    assert jobs.get(job.id).state == "needs_confirmation"
    jobs.confirm(job.id, accept=False)   # refusing may leave the id out
    _wait_state(jobs, job.id, "cancelled")


def test_refusing_a_confirmation_cancels_the_job(jobs: JobManager) -> None:
    after = []

    def work(ctx: JobContext) -> None:
        ctx.confirm({"kind": "calibrate_step", "step": "middle", "live": None})
        after.append("went on")

    job = jobs.start("calibrate", "usb-1", work, steps=["connect", "middle"])
    _wait_state(jobs, job.id, "needs_confirmation")
    jobs.confirm(job.id, accept=False, confirmation_id="1")
    cancelled = _wait_state(jobs, job.id, "cancelled")
    assert cancelled["confirmation"] is None and cancelled["error"] is None
    assert after == []


def test_confirm_on_a_running_job_is_refused(jobs: JobManager) -> None:
    gate = threading.Event()
    job = jobs.start("env", "pick", lambda ctx: gate.wait(5) and None, steps=["python"])
    _wait_state(jobs, job.id, "running")
    with pytest.raises(ApiError) as caught:
        jobs.confirm(job.id, accept=True, confirmation_id="1")
    assert caught.value.code == "job_not_waiting"
    gate.set()


def test_an_answer_after_a_cancel_is_refused_even_before_the_job_has_ended(jobs: JobManager, bus: EventBus) -> None:
    after = []

    def work(ctx: JobContext) -> None:
        ctx.confirm({"kind": "install_sheet", "reasons": ["first_install"], "sheet": {}})
        after.append("went on")

    job = jobs.start("install", "acme/pick", work, steps=["resolve"])
    _wait_state(jobs, job.id, "needs_confirmation")
    sub, _, _ = bus.subscribe(topics=("jobs",))
    with jobs._lock:   # the job's thread can't end the job while this is held
        jobs.cancel(job.id)
        for accept in (True, False):
            with pytest.raises(ApiError) as caught:
                jobs.confirm(job.id, accept=accept, confirmation_id="1")
            assert (caught.value.status, caught.value.code) == (409, "job_not_waiting")
            assert caught.value.detail == f"job {job.id} is cancelled"
        assert jobs.get(job.id).state == "needs_confirmation"
    assert _wait_state(jobs, job.id, "cancelled")["confirmation"] is None
    assert [e["state"] for e in _events(sub)] == ["cancelled"]
    assert after == []


def test_cancel_reaches_a_download_through_progress(jobs: JobManager) -> None:
    started = threading.Event()
    blocks = []

    def download(ctx: JobContext) -> None:
        ctx.step("download")
        started.set()
        for block in range(10_000):
            ctx.progress(block * 1024, 10_000 * 1024)
            blocks.append(block)
            time.sleep(0.001)

    job = jobs.start("install", "acme/pick", download, steps=["download"])
    started.wait(5)
    answer = jobs.cancel(job.id)
    assert answer["id"] == job.id
    cancelled = _wait_state(jobs, job.id, "cancelled")
    assert cancelled["error"] is None and cancelled["result"] is None
    assert len(blocks) < 10_000
    with pytest.raises(ApiError) as caught:
        jobs.cancel(job.id)
    assert (caught.value.status, caught.value.code) == (409, "job_finished")


def test_a_job_cancelled_while_queued_never_runs(jobs: JobManager, bus: EventBus) -> None:
    ran = []
    sub, _, _ = bus.subscribe(topics=("jobs",))
    with jobs._lock:   # the job's thread waits here before it can move to running
        job = jobs.start("install", "acme/pick", lambda ctx: ran.append("work"), steps=["resolve"])
        answer = jobs.cancel(job.id)
        assert answer["state"] == "queued"
    cancelled = _wait_state(jobs, job.id, "cancelled")
    assert (cancelled["error"], cancelled["result"]) == (None, None)
    assert ran == []
    assert [e["state"] for e in _events(sub)] == ["queued", "cancelled"]


def test_on_cancel_runs_once_from_the_cancelling_thread(jobs: JobManager) -> None:
    calls: list[str] = []
    registered = threading.Event()

    def build(ctx: JobContext) -> None:
        ctx.on_cancel(lambda: calls.append(threading.current_thread().name))
        removed = ctx.on_cancel(lambda: calls.append("removed"))
        removed()
        registered.set()
        ctx.cancelled.wait(5)
        ctx.check()

    job = jobs.start("env", "pick", build, steps=["python"])
    registered.wait(5)
    jobs.cancel(job.id)
    try:
        jobs.cancel(job.id)   # a second cancel calls nothing again
    except ApiError as exc:
        assert exc.code == "job_finished"
    _wait_state(jobs, job.id, "cancelled")
    assert calls == [threading.current_thread().name]


def test_on_cancel_after_the_cancel_runs_at_once(jobs: JobManager) -> None:
    calls = []

    def late(ctx: JobContext) -> None:
        ctx.cancelled.wait(5)
        ctx.on_cancel(lambda: calls.append("now"))
        assert calls == ["now"]
        ctx.check()

    job = jobs.start("env", "pick", late, steps=["python"])
    _wait_state(jobs, job.id, "running")
    jobs.cancel(job.id)
    _wait_state(jobs, job.id, "cancelled")


def test_a_failure_after_a_cancel_counts_as_cancelled(jobs: JobManager) -> None:
    def killed(ctx: JobContext) -> None:
        ctx.cancelled.wait(5)
        raise RuntimeError("uv exited with signal 15")   # what a killed subprocess looks like

    job = jobs.start("env", "pick", killed, steps=["python"])
    _wait_state(jobs, job.id, "running")
    jobs.cancel(job.id)
    assert _wait_state(jobs, job.id, "cancelled")["error"] is None


@pytest.mark.parametrize("ending", ["done", "failed", "cancelled"])
def test_the_end_hook_runs_once_the_final_state_is_out(ending: str, jobs: JobManager, bus: EventBus) -> None:
    sub, _, _ = bus.subscribe(topics=("jobs",))
    seen: list[tuple[str, bool, list[str]]] = []
    ended = threading.Event()

    def work(ctx: JobContext) -> dict[str, Any]:
        if ending == "failed":
            raise RuntimeError("the helper broke")
        if ending == "cancelled":
            ctx.confirm({"kind": "calibrate_step", "step": "middle", "live": None})
        return {"ok": True}

    def on_end(job: Any) -> None:
        states = [e["state"] for e in _events(sub)]
        seen.append((job.state, job.active, states))
        ended.set()

    def broken(job: Any) -> None:
        raise RuntimeError("a hook that raises")

    job = jobs.start("calibrate", "sim-follower-1", work, steps=["middle"], exclusive_key="robot:sim-follower-1",
                     on_end=on_end)
    if ending == "cancelled":
        _wait_state(jobs, job.id, "needs_confirmation")
        jobs.cancel(job.id)
    assert ended.wait(5)
    assert seen == [(ending, False, seen[0][2])]
    assert seen[0][2][-1] == ending                      # its final state went out before the hook ran
    again = jobs.start("calibrate", "sim-follower-1", lambda ctx: None, steps=["middle"],
                       exclusive_key="robot:sim-follower-1", on_end=broken)
    assert _wait_state(jobs, again.id, "done")["state"] == "done"   # the key was free; a broken hook is logged


def test_unknown_jobs_are_404(jobs: JobManager) -> None:
    for call in (lambda: jobs.get("j_nothing"), lambda: jobs.cancel("j_nothing"),
                 lambda: jobs.confirm("j_x", accept=False),
                 lambda: jobs.confirm("j_x", accept=True, confirmation_id="1"),
                 lambda: jobs.log_lines("j_nothing")):
        with pytest.raises(ApiError) as caught:
            call()
        assert (caught.value.status, caught.value.code) == (404, "not_found")


def test_progress_is_published_at_most_five_times_a_second_with_rate_and_time_left(
    jobs: JobManager, bus: EventBus, clock: FakeClock,
) -> None:
    step = threading.Event()
    done = threading.Event()
    calls: list[tuple[int, int]] = []   # (ms to move the clock, bytes done)

    def download(ctx: JobContext) -> None:
        ctx.step("download")
        for advance, value in calls:
            clock.now += advance
            ctx.progress(value, 10_000)
        step.set()
        done.wait(5)

    # 10 calls 100 ms apart, 100 bytes each: published at 0, 200, 400, 600 and 800 ms.
    calls.extend([(0, 0)] + [(100, 100 * i) for i in range(1, 10)])
    sub, _, _ = bus.subscribe()
    job = jobs.start("install", "acme/pick", download, steps=["download"])
    step.wait(5)
    progress = [e["progress"] for e in _events(sub) if e["step"] == "download" and e["progress"]["unit"] == "bytes"]
    assert [p["done"] for p in progress] == [0, 200, 400, 600, 800]
    assert progress[0]["rate"] is None and progress[0]["eta_ms"] is None   # one sample: no rate yet
    assert progress[1]["rate"] == 1000                                      # 200 bytes in 200 ms
    assert progress[1]["eta_ms"] == 9800                                    # 9800 bytes left at 1000 a second
    latest = jobs.get(job.id).to_dict()["progress"]
    assert latest == {"done": 900, "total": 10_000, "unit": "bytes", "rate": 1000, "eta_ms": 9100}
    done.set()
    _wait_state(jobs, job.id, "done")


def test_the_rate_comes_from_the_last_two_seconds(jobs: JobManager, clock: FakeClock) -> None:
    ready = threading.Event()
    finish = threading.Event()

    def download(ctx: JobContext) -> None:
        ctx.progress(0, None)
        clock.now += 1000
        ctx.progress(100, None)          # slow at first: 100 bytes a second
        for _ in range(4):
            clock.now += 1000
            ctx.progress(ctx.job.progress["done"] + 1000, None)   # then 1000 a second
        ready.set()
        finish.wait(5)

    job = jobs.start("install", "acme/pick", download, steps=["download"])
    ready.wait(5)
    progress = jobs.get(job.id).to_dict()["progress"]
    assert progress["rate"] == 1000
    assert progress["eta_ms"] is None   # no total: no time left
    finish.set()
    _wait_state(jobs, job.id, "done")


def test_a_new_step_starts_progress_over(jobs: JobManager) -> None:
    ready = threading.Event()
    finish = threading.Event()

    def work(ctx: JobContext) -> None:
        ctx.step("download")
        ctx.progress(5, 10)
        ctx.step("python")
        ready.set()
        finish.wait(5)

    job = jobs.start("install", "acme/pick", work, steps=["download", "python"])
    ready.wait(5)
    assert jobs.get(job.id).to_dict()["progress"] == {"done": 0, "total": None, "unit": "none", "rate": None,
                                                      "eta_ms": None}
    finish.set()
    _wait_state(jobs, job.id, "done")


def test_steps_can_shrink_once_known(jobs: JobManager) -> None:
    def work(ctx: JobContext) -> None:
        ctx.set_steps(["resolve", "download", "verify", "install", "python"])

    job = jobs.start("install", "acme/pick", work, steps=["resolve", "download", "verify", "weights", "install"])
    assert _wait_state(jobs, job.id, "done")["steps"] == ["resolve", "download", "verify", "install", "python"]


def test_the_log_keeps_the_last_500_lines_without_tokens(jobs: JobManager) -> None:
    def chatty(ctx: JobContext) -> None:
        for i in range(600):
            ctx.log(f"line {i}\n")
        ctx.log(f"Authorization: token {TOKEN}")
        ctx.log("x" * 5000)

    job = jobs.start("env", "pick", chatty, steps=["python"])
    _wait_state(jobs, job.id, "done")
    lines = jobs.log_lines(job.id)
    assert len(lines) == 500
    assert lines[0] == "line 102"
    assert lines[-2] == "Authorization: token [token]"
    assert len(lines[-1]) < 1100
    assert not any(TOKEN in line for line in lines)


def test_step_and_message_text_never_carries_a_token(jobs: JobManager, bus: EventBus) -> None:
    sub, _, _ = bus.subscribe(topics=("jobs",))
    seen = []

    def work(ctx: JobContext) -> dict[str, Any]:
        ctx.step("download", f"fetching with {TOKEN}")
        seen.append(jobs.get(ctx.id).message)
        ctx.message(f"Authorization: Bearer {TOKEN}")
        seen.append(jobs.get(ctx.id).message)
        return {"name": "ghp_arm"}   # a name may look like a token: results go out as they are

    job = jobs.start("install", "acme/ghp_arm", work, steps=["download"])
    done = _wait_state(jobs, job.id, "done")
    assert seen == ["fetching with [token]", "Authorization: Bearer [token]"]
    assert done["result"] == {"name": "ghp_arm"}
    published = [e["message"] for e in _events(sub)]
    assert "fetching with [token]" in published
    assert not any(TOKEN in message for message in published)


def test_the_201st_finished_job_evicts_the_oldest(bus: EventBus, clock: FakeClock) -> None:
    manager = JobManager(bus, clock_ms=clock, env_slot=threading.Semaphore(1))
    try:
        ids = []
        for _ in range(201):
            job = manager.start("clip", "r_1", lambda ctx: None, steps=["collect"])
            _wait_state(manager, job.id, "done")
            ids.append(job.id)
        listed = [j["id"] for j in manager.list_jobs()]
        assert len(listed) == 200
        assert listed[0] == ids[-1]            # newest first
        assert ids[0] not in listed
        with pytest.raises(ApiError):
            manager.get(ids[0])
    finally:
        manager.shutdown()


def test_listing_active_jobs_keeps_queued_running_and_waiting_ones(jobs: JobManager) -> None:
    gate = threading.Event()
    finished = jobs.start("clip", "r_1", lambda ctx: None, steps=["collect"])
    _wait_state(jobs, finished.id, "done")
    running = jobs.start("env", "pick", lambda ctx: gate.wait(5) and None, steps=["python"])
    waiting = jobs.start("install", "acme/pick", lambda ctx: ctx.confirm({"kind": "install_sheet"}), steps=["verify"])
    _wait_state(jobs, waiting.id, "needs_confirmation")
    _wait_state(jobs, running.id, "running")
    assert [j["id"] for j in jobs.list_jobs(active=True)] == [waiting.id, running.id]
    assert [j["id"] for j in jobs.list_jobs()] == [waiting.id, running.id, finished.id]
    gate.set()


def test_env_jobs_build_one_at_a_time_and_the_second_waits_queued(jobs: JobManager) -> None:
    gate = threading.Event()
    order: list[str] = []

    def build(name: str) -> Callable[[JobContext], None]:
        def work(ctx: JobContext) -> None:
            order.append(f"{name} start")
            if name == "first":
                gate.wait(5)
            order.append(f"{name} end")
        return work

    first = jobs.start("env", "pick", build("first"), steps=["python"], exclusive_key="app:pick")
    _wait_state(jobs, first.id, "running")
    second = jobs.start("env", "wave", build("second"), steps=["python"], exclusive_key="app:wave")
    time.sleep(0.3)
    assert jobs.get(second.id).to_dict()["state"] == "queued"
    gate.set()
    _wait_state(jobs, second.id, "done")
    assert order == ["first start", "first end", "second start", "second end"]


def test_other_jobs_wait_for_the_slot_in_their_step(jobs: JobManager) -> None:
    gate = threading.Event()
    env = jobs.start("env", "pick", lambda ctx: gate.wait(5) and None, steps=["python"])
    _wait_state(jobs, env.id, "running")

    def install(ctx: JobContext) -> None:
        ctx.step("python", "Setting up")
        with ctx.env_slot():
            ctx.log("building")

    job = jobs.start("install", "acme/wave", install, steps=["python"])
    _wait_for(lambda: jobs.get(job.id).to_dict()["message"] == WAITING_FOR_SETUP)
    waiting = jobs.get(job.id).to_dict()
    assert (waiting["state"], waiting["step"]) == ("running", "python")
    gate.set()
    done = _wait_state(jobs, job.id, "done")
    assert done["message"] == "Setting up"


def test_a_queued_env_job_can_be_cancelled(jobs: JobManager) -> None:
    gate = threading.Event()
    first = jobs.start("env", "pick", lambda ctx: gate.wait(5) and None, steps=["python"])
    _wait_state(jobs, first.id, "running")
    ran = []
    second = jobs.start("env", "wave", lambda ctx: ran.append(1), steps=["python"])
    time.sleep(0.1)
    jobs.cancel(second.id)
    _wait_state(jobs, second.id, "cancelled")
    gate.set()
    _wait_state(jobs, first.id, "done")
    third = jobs.start("env", "wave", lambda ctx: ran.append(3), steps=["python"])
    _wait_state(jobs, third.id, "done")   # the slot was released
    assert ran == [3]


def test_shutdown_cancels_active_jobs_and_refuses_new_ones(bus: EventBus, clock: FakeClock) -> None:
    manager = JobManager(bus, clock_ms=clock, env_slot=threading.Semaphore(1))
    killed = []

    def build(ctx: JobContext) -> None:
        ctx.on_cancel(lambda: killed.append(True))
        while True:
            ctx.progress(0, None, unit="none")
            time.sleep(0.01)

    job = manager.start("env", "pick", build, steps=["python"])
    _wait_state(manager, job.id, "running")
    manager.shutdown(timeout=2.0)
    assert manager.get(job.id).to_dict()["state"] == "cancelled"
    assert killed == [True]
    with pytest.raises(ApiError) as caught:
        manager.start("env", "pick", build, steps=["python"])
    assert (caught.value.status, caught.value.code) == (503, "shutting_down")


def test_job_cancelled_is_not_a_store_or_os_error() -> None:
    from monorobot.store.errors import StoreError

    assert not issubclass(JobCancelled, (StoreError, OSError))

"""``POST /v0/runs/{id}/input``: what the person types to a running app.

The route and the run manager's part, without a process. ``tests/integration/test_serve_runs.py`` runs a fixture
app that reads the messages, and checks the file is made 0600 at the spawn and deleted at every end.
"""

from __future__ import annotations

import json
import logging
import os
import stat
import threading
import time
import types
from pathlib import Path
from typing import Any

import pytest

from monorobot.serve import runs as runs_module
from monorobot.serve.api import ApiError
from monorobot.serve.request import Request
from monorobot.serve.routes import all_capabilities, all_routes
from monorobot.serve.routes.runs import CAPABILITIES, _input, input_text
from monorobot.serve.run_plan import MAIN, RUN_INPUT_ENV, RunPlan, RunRobot, _spawn_env, runs_dir
from monorobot.serve.runs import INPUT_MAX_MESSAGES, RunManager, remove_old_files

RUN_ID = "r_0123456789ab"
AT = 1762862400123


def _plan(*, inputs: tuple[str, ...] = ("text",), run_id: str = RUN_ID) -> RunPlan:
    robot = RunRobot(
        role=MAIN, robot_id="sim-follower-1", name="SO-101 follower", type="sim_so101_follower",
        app_type="sim_so101_follower", via="sim", port=None, kwargs={}, connect_mode="configure", stop_effect="holds",
    )
    return RunPlan(
        run_id=run_id, app="tell-it", key=None, version="0.1.0", app_dir=Path("/nowhere"), env_state="ready",
        python=None, data_dir=Path("/nowhere"), robot=robot, peers={}, cameras=(), env={}, inputs=inputs,
    )


def _manager(*runs: runs_module.Run) -> RunManager:
    """A run manager with only what ``send_input`` reads: its lock, its runs and its clock."""
    manager = object.__new__(RunManager)
    manager._lock = threading.RLock()
    manager._runs = {run.id: run for run in runs}
    manager._clock_ms = lambda: AT
    return manager


def _running(plan: RunPlan | None = None) -> runs_module.Run:
    run = runs_module.Run(plan=plan or _plan(), started_at=0, state="running")
    runs_module._new_input_file(run.plan.input_path)
    return run


def _post(manager: RunManager, body: Any, run_id: str = RUN_ID) -> Any:
    server = types.SimpleNamespace(runs=manager)
    return _input(server, Request(params={"id": run_id}, query={}, body=body))  # type: ignore[arg-type]


def _refusal(manager: RunManager, body: Any, run_id: str = RUN_ID) -> ApiError:
    with pytest.raises(ApiError) as caught:
        _post(manager, body, run_id)
    return caught.value


def test_the_route_is_mounted_and_health_lists_run_input() -> None:
    assert "run_input" in CAPABILITIES and "run_input" in all_capabilities()
    mounted = [(route.method, route.pattern.pattern) for route in all_routes()]
    assert any(method == "POST" and pattern.endswith("/input") for method, pattern in mounted)
    route = next(r for r in all_routes() if r.method == "POST" and r.pattern.pattern.endswith("/input"))
    assert route.shell_only is False


def test_each_message_gets_the_next_number_and_is_one_whole_line() -> None:
    run = _running()
    manager = _manager(run)
    answers = [_post(manager, {"text": text}) for text in ("put the red block in the bowl", "now the blue one",
                                                           "and wave é")]
    assert answers == [{"seq": 1, "at": AT}, {"seq": 2, "at": AT}, {"seq": 3, "at": AT}]
    raw = run.plan.input_path.read_bytes()
    assert raw.endswith(b"\n") and raw.count(b"\n") == 3
    lines = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
    assert lines[0] == {"seq": 1, "at": AT, "kind": "text", "text": "put the red block in the bowl"}
    assert [line["text"] for line in lines] == ["put the red block in the bowl", "now the blue one", "and wave é"]
    assert stat.S_IMODE(run.plan.input_path.stat().st_mode) == 0o600


def test_messages_sent_at_once_from_many_threads_stay_whole_and_numbered() -> None:
    run = _running()
    manager = _manager(run)
    seqs: list[int] = []

    def send(i: int) -> None:
        seqs.append(_post(manager, {"text": f"message {i} " + "x" * 1500})["seq"])

    threads = [threading.Thread(target=send, args=(i,)) for i in range(40)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(seqs) == list(range(1, 41))
    lines = [json.loads(line) for line in run.plan.input_path.read_text().splitlines()]
    assert [line["seq"] for line in lines] == list(range(1, 41))


@pytest.mark.parametrize(("sent", "kept"), [
    ("  hello  ", "hello"),
    ("pick\tthe\nblock", "pick the block"),
    ("\n\tstop\n", "stop"),
    ("x" * 2000, "x" * 2000),
    ("  " + "y" * 2000 + "\n", "y" * 2000),
])
def test_text_is_trimmed_and_tabs_and_newlines_become_spaces(sent: str, kept: str) -> None:
    assert input_text({"text": sent}) == kept


@pytest.mark.parametrize(("body", "detail"), [
    ({"text": ""}, "text is empty"),
    ({"text": " \n\t "}, "text is empty"),
    ({"text": "x" * 2001}, "text is longer than 2000 characters"),
    ({"text": "bell\x07"}, "text holds a control character"),
    ({"text": "carriage\rreturn"}, "text holds a control character"),
    ({"text": "escape\x1b[2J"}, "text holds a control character"),
    ({"text": "nul\x00"}, "text holds a control character"),
    ({"text": "del\x7f"}, "text holds a control character"),
    ({"text": "c1\x85"}, "text holds a control character"),
    ({"text": 3}, "text must be a string"),
    ({}, "text must be a string"),
    ({"text": "hi", "kind": "speech"}, 'kind must be "text"'),
    ({"text": "hi", "kind": "voice"}, 'kind must be "text"'),
    ({"text": "hi", "kind": None}, 'kind must be "text"'),
])
def test_a_bad_body_is_bad_request_and_names_the_field(body: dict[str, Any], detail: str) -> None:
    run = _running()
    error = _refusal(_manager(run), body)
    assert (error.status, error.code, error.detail) == (400, "bad_request", detail)
    assert run.plan.input_path.read_bytes() == b""


def test_no_such_run_is_not_found() -> None:
    error = _refusal(_manager(), {"text": "hello"}, "r_ffffffffffff")
    assert (error.status, error.code) == (404, "not_found")


@pytest.mark.parametrize("state", ["starting", "stopping", "stopped", "exited", "failed"])
def test_a_run_that_is_not_running_takes_nothing(state: str) -> None:
    run = _running()
    run.state = state
    error = _refusal(_manager(run), {"text": "hello"})
    assert (error.status, error.code, error.message) == (409, "run_not_active", "The app isn't running anymore.")


def test_a_run_that_is_ending_takes_nothing() -> None:
    run = _running()
    run.ending = True
    assert _refusal(_manager(run), {"text": "hello"}).code == "run_not_active"


@pytest.mark.parametrize("inputs", [(), ("speech",)])
def test_an_app_that_reads_no_typed_text_refuses_it(inputs: tuple[str, ...]) -> None:
    run = _running(_plan(inputs=inputs))
    error = _refusal(_manager(run), {"text": "hello"})
    assert (error.status, error.code, error.message) == (409, "input_not_read", "This app doesn't read typed text.")
    assert run.plan.input_path.read_bytes() == b""


def test_a_run_takes_at_most_a_thousand_messages() -> None:
    assert INPUT_MAX_MESSAGES == 1000
    run = _running()
    manager = _manager(run)
    for _ in range(INPUT_MAX_MESSAGES):
        _post(manager, {"text": "again"})
    error = _refusal(manager, {"text": "one more"})
    assert (error.status, error.code, error.message) == (
        409, "input_full", "This run has had all the messages it can take. Start it again.")
    assert len(run.plan.input_path.read_text().splitlines()) == INPUT_MAX_MESSAGES


def test_the_log_line_counts_characters_and_never_holds_the_text(caplog: pytest.LogCaptureFixture) -> None:
    manager = _manager(_running())
    with caplog.at_level(logging.INFO, logger="monorobot.serve"):
        _post(manager, {"text": "put the red block in the bowl"})
    lines = [r.getMessage() for r in caplog.records]
    assert f"run {RUN_ID}: input 1 (29 characters)" in lines
    assert "red block" not in caplog.text


def test_a_write_that_fails_says_so_without_the_text() -> None:
    run = _running()
    run.plan.input_path.unlink()
    run.plan.input_path.mkdir()                       # a folder where the file was: the write fails
    error = _refusal(_manager(run), {"text": "secret words"})
    assert (error.status, error.code) == (500, "internal")
    assert "secret" not in error.detail
    assert run.input_seq == 0


def test_the_spawn_environment_names_the_runs_input_file() -> None:
    env = _spawn_env(_plan(), environ={"MONOROBOT_RUN_INPUT": "/somewhere/else"})
    assert env[RUN_INPUT_ENV] == str(runs_dir() / f"{RUN_ID}.input.jsonl")
    assert RUN_INPUT_ENV == "MONOROBOT_RUN_INPUT"


def test_the_input_file_is_made_empty_and_private() -> None:
    path = _plan().input_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("left from before\n")
    os.chmod(path, 0o644)
    runs_module._new_input_file(path)
    assert path.read_bytes() == b""
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_the_file_is_dropped_and_a_missing_one_is_fine() -> None:
    run = _running()
    runs_module._drop_input_file(run)
    assert not run.plan.input_path.exists()
    runs_module._drop_input_file(run)


def test_a_leftover_input_file_goes_with_the_old_runs() -> None:
    folder = runs_dir()
    folder.mkdir(parents=True, exist_ok=True)
    old, new = folder / "r_aaaaaaaaaaaa.input.jsonl", folder / "r_bbbbbbbbbbbb.input.jsonl"
    old.write_text("{}\n")
    new.write_text("{}\n")
    week_ago = time.time() - 8 * 86400
    os.utime(old, (week_ago, week_ago))
    removed = remove_old_files(folder)
    assert "r_aaaaaaaaaaaa.input.jsonl" in removed
    assert not old.exists() and new.exists()

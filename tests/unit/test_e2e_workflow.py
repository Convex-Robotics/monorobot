"""Unit tests for ``.github/workflows/e2e.yml``: when it runs, and what reaches the tests."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

WORKFLOW = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "e2e.yml"
# An action pinned to a full commit SHA, never a movable tag.
PINNED = re.compile(r"[\w.-]+/[\w.-]+@[0-9a-f]{40}")


@pytest.fixture(scope="module")
def workflow() -> dict[Any, Any]:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def _steps(workflow: dict[Any, Any], job: str) -> list[dict[str, Any]]:
    return list(workflow["jobs"][job]["steps"])


def _step(workflow: dict[Any, Any], job: str, name: str) -> dict[str, Any]:
    found = [step for step in _steps(workflow, job) if step.get("name") == name]
    assert len(found) == 1, f"{job}: no single step named {name!r}"
    return found[0]


def test_it_runs_on_pull_requests_and_pushes_to_main_and_by_hand(workflow: dict[Any, Any]) -> None:
    on = workflow.get("on", workflow.get(True))     # YAML 1.1 reads a bare `on` as true
    assert set(on) == {"pull_request", "push", "workflow_dispatch"}
    for event in ("pull_request", "push"):
        assert on[event]["branches"] == ["main"]
        assert on[event]["paths-ignore"] == ["**.md", "docs/**"]
    assert workflow["permissions"] == {"contents": "read"}
    assert workflow["concurrency"]["cancel-in-progress"] == "${{ github.event_name == 'pull_request' }}"
    assert "github.ref" in workflow["concurrency"]["group"]


def test_linux_runs_on_every_change_and_macos_only_by_hand(workflow: dict[Any, Any]) -> None:
    jobs = workflow["jobs"]
    assert set(jobs) == {"e2e", "e2e-macos"}
    assert jobs["e2e"]["runs-on"] == "ubuntu-22.04"     # the Linux floor, never ubuntu-latest
    assert jobs["e2e"]["if"] == "github.event_name != 'workflow_dispatch'"
    assert jobs["e2e-macos"]["runs-on"] == "macos-14"
    assert jobs["e2e-macos"]["if"] == "github.event_name == 'workflow_dispatch'"
    # About 6 minutes before the recording stages, which add about 10 (tests/e2e/README.md, "In CI").
    assert all(job["timeout-minutes"] <= 30 for job in jobs.values())


def test_both_jobs_run_the_same_steps_and_only_linux_installs_apt_libs(workflow: dict[Any, Any]) -> None:
    linux_only = ("Install system libs", "Fetch the pinned OpenH264 library")
    linux = [step for step in _steps(workflow, "e2e") if step.get("name") not in linux_only]
    assert all(_step(workflow, "e2e", name) for name in linux_only)
    macos = _steps(workflow, "e2e-macos")
    assert "libportaudio2" in _step(workflow, "e2e", "Install system libs")["run"]

    def same(step: dict[str, Any]) -> dict[str, Any]:
        if "with" not in step:
            return step
        return {**step, "with": {k: v for k, v in step["with"].items() if k != "name"}}

    assert [same(step) for step in linux] == [same(step) for step in macos]


@pytest.mark.parametrize("job", ["e2e", "e2e-macos"])
def test_no_secret_reaches_the_job_and_only_this_repo_is_checked_out(workflow: dict[Any, Any], job: str) -> None:
    assert "env" not in workflow["jobs"][job]
    assert "secrets." not in WORKFLOW.read_text(encoding="utf-8")
    checkouts = [step for step in _steps(workflow, job) if step.get("uses", "").startswith("actions/checkout@")]
    assert len(checkouts) == 1 and PINNED.fullmatch(checkouts[0]["uses"]), checkouts
    assert checkouts[0]["with"] == {"persist-credentials": False}
    for step in _steps(workflow, job):
        assert "secrets." not in json.dumps(step), step


@pytest.mark.parametrize("job", ["e2e", "e2e-macos"])
def test_the_tests_run_on_the_synced_environment(workflow: dict[Any, Any], job: str) -> None:
    names = [step.get("name") for step in _steps(workflow, job)]
    assert names.index("Sync dependencies") < names.index("Run the end-to-end tests")
    run = _step(workflow, job, "Run the end-to-end tests")
    assert run["env"] == {"E2E_TMP": "${{ runner.temp }}/e2e"}
    script = run["run"]
    assert script == "uv run pytest tests/e2e -q --e2e-keep"
    for never in ("--e2e-real-uv", "--e2e-engine", "--e2e-bundled", "validator", "CATALOG"):
        assert never not in script
    sync = _step(workflow, job, "Sync dependencies")["run"]
    assert sync == "uv sync --locked --extra dev --extra camera"
    setup_uv = [step for step in _steps(workflow, job) if step.get("uses", "").startswith("astral-sh/setup-uv@")]
    assert [step["with"]["cache-dependency-glob"] for step in setup_uv] == ["uv.lock"]


@pytest.mark.parametrize("job", ["e2e", "e2e-macos"])
def test_a_failure_uploads_the_logs_and_nothing_else(workflow: dict[Any, Any], job: str) -> None:
    upload = _step(workflow, job, "Upload the logs")
    assert upload["if"] == "failure()"
    assert upload["uses"].startswith("actions/upload-artifact@") and PINNED.fullmatch(upload["uses"]), upload
    assert upload["with"]["path"] == "${{ runner.temp }}/e2e/*/logs/"
    assert upload["with"]["retention-days"] == 7
    uploads = [step for step in _steps(workflow, job) if "upload-artifact" in step.get("uses", "")]
    assert uploads == [upload]

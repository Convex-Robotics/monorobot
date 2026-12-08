"""Tests for the fake uv: it answers exactly the commands ``packaging/envs.py`` sends, and its switches work.

``envs.build_env`` runs against it here, so a change in what envs.py sends fails in this file first.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from monorobot import __version__
from monorobot.packaging import envs
from monorobot.packaging.build import build_mrbot
from monorobot.packaging.envs import EnvBuildFailed, build_env, read_pointer, uv_commands, uv_list_command
from monorobot.packaging.install import install_mrbot
from tests.e2e import fake_uv
from tests.e2e.fake_uv import BIN_UV, PYVENV_MARK, REQUIREMENTS_FILE, write_wrapper

APPS = Path(__file__).resolve().parent / "apps"


@pytest.fixture(autouse=True)
def _engine_env(monkeypatch: pytest.MonkeyPatch):
    """No engine wheel, checkout, Python or uv cache from the developer's shell; no mark from another test."""
    for var in (envs.ENGINE_WHEEL_ENV, envs.ENGINE_SOURCE_ENV, envs.ENGINE_ID_ENV, envs.PYTHON_ENV, "UV_CACHE_DIR"):
        monkeypatch.delenv(var, raising=False)
    envs.reset_marks()
    yield
    envs.reset_marks()


def _calls(log: Path) -> list[dict]:
    try:
        return [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
    except FileNotFoundError:
        return []


def _run(uv: Path, *args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run([str(uv), *args], env=env, capture_output=True, text=True, check=False, timeout=60)


def _installed_wave_hello(tmp_path: Path) -> tuple[str, Path]:
    project = tmp_path / "src" / "wave-hello"
    shutil.copytree(APPS / "wave-hello", project)
    package = build_mrbot(project, out_dir=tmp_path / "dist", author_handle="convex-robotics")
    path, manifest = install_mrbot(package)
    return manifest.name, path


def test_the_checked_in_bin_uv_runs_the_fake_with_the_interpreter_it_is_given(tmp_path: Path) -> None:
    env = {**os.environ, "FAKE_UV_PYTHON": sys.executable, "FAKE_UV_LOG": str(tmp_path / "uv.log")}
    answer = _run(BIN_UV, "--version", env=env)
    assert (answer.returncode, answer.stdout) == (0, "uv 0.13.0 (fake)\n")


def test_the_wrapper_carries_its_switches_and_the_log_keeps_names_never_values(tmp_path: Path) -> None:
    log = tmp_path / "uv.log"
    uv = write_wrapper(tmp_path / "uv", log=log, switches={"FAKE_UV_FAIL": "build"})
    env = {"PATH": os.environ.get("PATH", ""), "SECRET_FOR_THE_LOG": "gho_never_written"}
    for args in (["--version"], ["-V"], ["version"]):
        assert _run(uv, *args, env=env).stdout == "uv 0.13.0 (fake)\n"
    calls = _calls(log)
    assert [c["argv"] for c in calls] == [["--version"], ["-V"], ["version"]]
    assert "SECRET_FOR_THE_LOG" in calls[0]["env"] and "FAKE_UV_FAIL" in calls[0]["env"]
    assert "gho_never_written" not in log.read_text()
    with pytest.raises(ValueError, match="not a fake uv switch"):
        write_wrapper(tmp_path / "uv2", log=log, switches={"GH_TOKEN": "x"})


@pytest.mark.parametrize("args", [
    ["self", "update"],
    ["pip", "install", "x"],                                   # envs.py always names the env with --python
    ["pip", "install", "--python", "/nowhere/bin/python", "x"],  # an env the fake never made
    ["pip", "install", "--python", "/x/bin/python", "--frobnicate"],
    ["venv"],
])
def test_anything_else_is_refused(tmp_path: Path, args: list[str]) -> None:
    answer = _run(write_wrapper(tmp_path / "uv", log=tmp_path / "uv.log"), *args)
    assert answer.returncode == 2 and answer.stderr == f"fake uv: unsupported: {' '.join(args)}\n"


def test_a_venv_runs_the_harness_interpreter_and_python_find_names_it(tmp_path: Path) -> None:
    uv = write_wrapper(tmp_path / "uv", log=tmp_path / "uv.log")
    env = tmp_path / "env"
    assert _run(uv, "venv", str(env), "--python", "/usr/bin/python3", "--no-project").returncode == 0
    assert PYVENV_MARK in (env / "pyvenv.cfg").read_text()
    assert os.readlink(env / "bin" / "python3") == os.readlink(env / "bin" / "python3.12") == "python"
    for python in ("python", "python3", "python3.12"):
        out = subprocess.run([str(env / "bin" / python), "-c", "import monorobot, sys; print(monorobot.__version__)"],
                             capture_output=True, text=True, check=True, timeout=60)
        assert out.stdout.strip() == __version__
    assert _run(uv, "python", "find").stdout.strip() == sys.executable


def test_a_driver_import_is_answered_as_installed_unless_strict(tmp_path: Path) -> None:
    uv = write_wrapper(tmp_path / "uv", log=tmp_path / "uv.log")
    env = tmp_path / "env"
    _run(uv, "venv", str(env))
    python = str(env / "bin" / "python")
    code = "import lerobot.robots.so_follower; import lerobot.teleoperators.so_leader"
    answer = subprocess.run([python, "-c", code], capture_output=True, text=True, timeout=60, check=False)
    if fake_uv._importable("lerobot"):
        pytest.skip("this interpreter has lerobot, so the import runs for real")
    assert answer.returncode == 0 and "answered as installed" in answer.stderr
    # Code that does more than import runs for real, and fails for real.
    answer = subprocess.run([python, "-c", "import lerobot; print(1)"], capture_output=True, text=True, timeout=60,
                            check=False)
    assert answer.returncode == 1 and "ModuleNotFoundError" in answer.stderr

    strict = write_wrapper(tmp_path / "uv-strict", log=tmp_path / "uv.log", switches={"FAKE_UV_STRICT": "1"})
    strict_env = tmp_path / "strict-env"
    _run(strict, "venv", str(strict_env))
    answer = subprocess.run([str(strict_env / "bin" / "python"), "-c", code], capture_output=True, text=True,
                            timeout=60, check=False)
    assert answer.returncode == 1 and "ModuleNotFoundError" in answer.stderr


def test_pip_install_records_requirements_and_pip_list_answers_them(tmp_path: Path) -> None:
    uv = write_wrapper(tmp_path / "uv", log=tmp_path / "uv.log")
    env = tmp_path / "env"
    _run(uv, "venv", str(env))
    reqs = tmp_path / "reqs.txt"
    reqs.write_text("# a comment\nmsgspec>=0.18\n-r /somewhere/constraints-base.txt\n")
    python = str(env / "bin" / "python")
    answer = _run(uv, "pip", "install", "--python", python, "--no-build", "-r", str(reqs), "-c", str(reqs),
                  "--override", str(reqs), "--offline")
    assert answer.returncode == 0 and "Resolved 2 packages" in answer.stdout
    assert _run(uv, "pip", "install", "--python", python, "--offline", "--no-deps", "-e", "/src/x").returncode == 0
    assert (env / REQUIREMENTS_FILE).read_text().splitlines() == [
        "msgspec>=0.18", "-r /somewhere/constraints-base.txt", "-e /src/x",
    ]
    listed = _run(uv, "pip", "list", "--python", python, "--format", "json", "--offline")
    assert json.loads(listed.stdout) == [{"name": "monorobot", "version": __version__},
                                         {"name": "msgspec", "version": "0.0.0"}]


def test_switches_fail_and_delay_pip(tmp_path: Path) -> None:
    env = tmp_path / "env"
    _run(write_wrapper(tmp_path / "uv", log=tmp_path / "uv.log"), "venv", str(env))
    python = str(env / "bin" / "python")
    network = _run(write_wrapper(tmp_path / "uv-net", log=tmp_path / "uv.log", switches={"FAKE_UV_FAIL": "network"}),
                   "pip", "install", "--python", python, "x")
    assert network.returncode == 2 and "Failed to fetch" in network.stderr and "dns error" in network.stderr
    build = _run(write_wrapper(tmp_path / "uv-build", log=tmp_path / "uv.log", switches={"FAKE_UV_FAIL": "build"}),
                 "pip", "install", "--python", python, "x")
    assert build.returncode == 1 and "FAKE_UV_FAIL=build" in build.stderr
    strict = _run(write_wrapper(tmp_path / "uv-strict", log=tmp_path / "uv.log", switches={"FAKE_UV_STRICT": "1"}),
                  "pip", "install", "--python", python, "msgspec", "no-such-package-e2e", "monorobot[camera]")
    assert strict.returncode == 1 and "no-such-package-e2e" in strict.stderr and "msgspec" not in strict.stderr
    slow = write_wrapper(tmp_path / "uv-slow", log=tmp_path / "uv.log", switches={"FAKE_UV_DELAY_S": "30"})
    proc = subprocess.Popen([str(slow), "pip", "install", "--python", python, "x"], stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)
    try:
        with pytest.raises(subprocess.TimeoutExpired):
            proc.wait(timeout=0.5)
        proc.terminate()                         # a SIGTERM ends the sleep, as it ends uv
        assert proc.wait(timeout=10) != 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    assert not (env / REQUIREMENTS_FILE).exists()      # nothing failed or stopped was recorded


def test_the_engines_builder_makes_a_ready_env_with_the_fake(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    log = tmp_path / "uv.log"
    uv = write_wrapper(tmp_path / "uv", log=log)
    monkeypatch.setenv(envs.UV_ENV, str(uv))
    name, path = _installed_wave_hello(tmp_path)

    env = build_env(name, path)

    assert env.state == "ready" and env.path is not None and read_pointer(name).active == env.key
    req = envs.requirements_for(path, envs.Manifest.load(path / "manifest.json"))
    assert set(req.extras) >= {"hf_so101", "camera"}
    sent = [call["argv"] for call in _calls(log)]
    expected = [cmd[1:] for cmd in uv_commands(env.path, req, uv=str(uv))] + [uv_list_command(env.path, uv=str(uv))[1:]]
    assert sent == expected, "the fake got other commands than envs.py sends"
    recorded = (env.path / REQUIREMENTS_FILE).read_text().splitlines()
    assert any(line.startswith("-r ") and line.endswith("constraints-hf_so101.txt") for line in recorded)
    assert recorded[-1] == f"-e {envs.dev_checkout()}"
    assert PYVENV_MARK in (env.path / "pyvenv.cfg").read_text()


def test_the_engines_builder_reads_the_fakes_failures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    name, path = _installed_wave_hello(tmp_path)
    for fail, reason in (("network", "network"), ("build", "other")):
        uv = write_wrapper(tmp_path / f"uv-{fail}", log=tmp_path / "uv.log", switches={"FAKE_UV_FAIL": fail})
        monkeypatch.setenv(envs.UV_ENV, str(uv))
        envs.reset_marks()
        with pytest.raises(EnvBuildFailed) as failed:
            build_env(name, path)
        assert failed.value.reason == reason
        assert envs.env_folders(name) == []

"""Per-app environments, the half that builds: uv's command lines, the build, verify, cancel, rollback, ``--env``."""

from __future__ import annotations

import base64
import fcntl
import hashlib
import json
import logging
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import zipfile
from collections import namedtuple
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from monorobot import __version__, robot_types
from monorobot.cancel import JobCancelled
from monorobot.cli.init import init_project
from monorobot.cli.main import app
from monorobot.packaging import constraints, envs
from monorobot.packaging.build import build_mrbot
from monorobot.packaging.envs import (
    AppEnv,
    EnvBuildFailed,
    EnvBusy,
    EnvDiskFull,
    NoUv,
    Pointer,
    PythonMismatch,
    build_env,
    env_folders,
    env_status,
    read_pointer,
    read_stamp,
    remove_envs,
    requirements_for,
    switch_to_previous,
    uv_commands,
    uv_environment,
)
from monorobot.packaging.install import InstallError, install_mrbot, installed_app, rollback_app
from monorobot.packaging.manifest import Compat, Manifest
from monorobot.paths import apps_root, cache_root, envs_root
from monorobot.store.errors import DiskFullError
from monorobot.units import format_size
from monorobot.words import this_computer

from .fake_uv import FakeUv, write_fake_uv

CHECKOUT = envs.dev_checkout()
LOCK_CONSTRAINTS = constraints.CONSTRAINTS_DIR
runner = CliRunner()


@pytest.fixture(autouse=True)
def _engine_env(monkeypatch: pytest.MonkeyPatch):
    for var in (envs.ENGINE_WHEEL_ENV, envs.ENGINE_SOURCE_ENV, envs.ENGINE_ID_ENV, envs.PYTHON_ENV, "UV_CACHE_DIR"):
        monkeypatch.delenv(var, raising=False)
    envs.reset_marks()
    yield
    envs.reset_marks()


@pytest.fixture
def fake_uv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeUv:
    fake = write_fake_uv(tmp_path / "fake-uv")
    monkeypatch.setenv(envs.UV_ENV, str(fake.path))
    return fake


def _project(tmp_path: Path, *, name: str = "pick", version: str = "0.1.0", robot: str = "sim_so101_follower",
             deps: list[str] | None = None) -> Path:
    project = init_project(name, parent=tmp_path / f"src-{name}-{version}")
    py = project / "pyproject.toml"
    text = py.read_text(encoding="utf-8").replace('version = "0.1.0"', f'version = "{version}"')
    if deps is not None:
        start = text.index("dependencies = [")
        end = text.index("\n]\n", start) + 2
        text = text[:start] + "dependencies = " + json.dumps(deps) + text[end:]
    py.write_text(text, encoding="utf-8")
    robot_yaml = project / "robot.yaml"
    config = yaml.safe_load(robot_yaml.read_text())
    config["robot"] = {"type": robot, "isolate": True, "kwargs": {}}
    robot_yaml.write_text(yaml.safe_dump(config))
    return project


def _install(tmp_path: Path, **kwargs) -> tuple[str, Path]:
    package = build_mrbot(_project(tmp_path, **kwargs), author_handle="acme")
    path, manifest = install_mrbot(package, force=True)
    return manifest.name, path


def _wait_for(check, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if check():
            return
        time.sleep(0.02)
    raise AssertionError("timed out")


def _gone(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


def _manifest(robots: list[str]) -> Manifest:
    return Manifest(name="pick", version="0.1.0", compat=Compat(robots=robots, python=">=3.12"))


def test_uv_commands_from_the_package_index(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(envs, "dev_checkout", lambda: None)
    req = requirements_for(_project(tmp_path, deps=["monorobot[camera]", "numpy"]), _manifest([]))
    env = tmp_path / "envs" / "pick" / ("a" * 12)
    base, camera = constraints.constraint_file("base"), constraints.constraint_file("camera")

    assert uv_commands(env, req, uv="/bin/uv", python="/py/python3.12") == [
        ["/bin/uv", "venv", str(env), "--python", "/py/python3.12", "--no-project"],
        ["/bin/uv", "pip", "install", "--python", f"{env}/bin/python", "--no-build",
         "-r", f"{env}/.requirements.txt", "-c", str(base), "-c", str(camera),
         "--override", f"{env}/.overrides.txt", "--offline"],
    ]
    assert req.text() == f"monorobot[camera]=={__version__}\nnumpy\n"


def test_uv_commands_for_a_bundled_wheel_find_its_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    wheel = tmp_path / "payload" / f"monorobot-{__version__}-py3-none-any.whl"
    wheel.parent.mkdir()
    wheel.write_bytes(b"wheel")
    monkeypatch.setenv(envs.ENGINE_WHEEL_ENV, str(wheel))
    req = requirements_for(_project(tmp_path), _manifest(["sim_so101_follower"]))
    env = tmp_path / "env"

    venv, install = uv_commands(env, req, uv="uv", python="py")
    assert venv == ["uv", "venv", str(env), "--python", "py", "--no-project"]
    assert install == [
        "uv", "pip", "install", "--python", f"{env}/bin/python", "--no-build", "-r", f"{env}/.requirements.txt",
        "-c", str(constraints.constraint_file("base")), "--override", f"{env}/.overrides.txt", "--offline",
        "--find-links", str(wheel.parent.resolve()),
    ]


@pytest.mark.source_tree
def test_uv_commands_from_a_checkout_install_it_last_with_no_deps(tmp_path: Path) -> None:
    req = requirements_for(_project(tmp_path), _manifest(["sim_so101_follower"]))
    assert req.engine_source == "checkout" and CHECKOUT is not None
    env = tmp_path / "env"

    commands = uv_commands(env, req, uv="uv", python="py")
    assert len(commands) == 3
    assert "--no-build" in commands[1] and "-e" not in commands[1]
    assert commands[2] == ["uv", "pip", "install", "--python", f"{env}/bin/python", "--offline", "--no-deps",
                           "-e", str(CHECKOUT)]


def test_the_so101_driver_builds_nothing_from_source(tmp_path: Path) -> None:
    """lerobot 0.7 dropped the Feetech SDK (source only) for rustypot, which has wheels."""
    req = requirements_for(_project(tmp_path), _manifest(["hf_so101_follower"]))
    install = uv_commands(tmp_path / "env", req, uv="uv", python="py")[1]
    assert "--no-build" in install
    assert "--only-binary" not in install and "--no-binary" not in install
    assert install.count("-c") == len(req.constraints) == 2


# No package is a build exception today; the rule stays for the next one. These tests make rustypot, a package the
# SO-101 extra pins with its hashes, one, as the Feetech SDK was until lerobot 0.7.
SOURCE_ONLY = "rustypot"


@pytest.fixture
def source_only(monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setattr(envs, "BUILD_EXCEPTIONS", {"hf_so101": (SOURCE_ONLY,), "hf_so101_ik": (SOURCE_ONLY,)})
    return SOURCE_ONLY


def _source_only_version() -> str:
    text = constraints.constraint_file("hf_so101").read_text()
    found = re.search(rf"(?m)^{SOURCE_ONLY}==(\S+)", text)
    assert found, f"{SOURCE_ONLY} is not pinned in constraints-hf_so101.txt"
    return found.group(1)


def _source_only_wheel_name() -> str:
    return f"{SOURCE_ONLY.replace('-', '_')}-{_source_only_version()}-py3-none-any.whl"


def test_a_build_exception_is_built_from_source_with_only_binary_for_the_rest(tmp_path: Path, source_only) -> None:
    req = requirements_for(_project(tmp_path), _manifest(["hf_so101_follower"]))
    install = uv_commands(tmp_path / "env", req, uv="uv", python="py")[1]
    assert "--no-build" not in install
    at = install.index("--only-binary")
    assert install[at:at + 4] == ["--only-binary", ":all:", "--no-binary", SOURCE_ONLY]
    assert install.count("-c") == len(req.constraints) == 2


def _wheel(folder: Path, name: str, version: str) -> Path:
    dist = name.replace("-", "_")
    info = f"{dist}-{version}.dist-info"
    files = {
        f"{dist}/__init__.py": "",
        f"{info}/METADATA": f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n",
        f"{info}/WHEEL": "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    }
    record = []
    for member, text in files.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(text.encode()).digest()).rstrip(b"=").decode()
        record.append(f"{member},sha256={digest},{len(text.encode())}")
    files[f"{info}/RECORD"] = "\n".join([*record, f"{info}/RECORD,,"]) + "\n"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{dist}-{version}-py3-none-any.whl"
    with zipfile.ZipFile(path, "w") as whl:
        for member, text in files.items():
            whl.writestr(member, text)
    return path


def _payload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, prebuilt: bool) -> Path:
    folder = tmp_path / "engine" / "wheels"
    folder.mkdir(parents=True)
    wheel = folder / f"monorobot-{__version__}-py3-none-any.whl"
    wheel.write_bytes(b"the engine wheel")
    shutil.copytree(constraints.CONSTRAINTS_DIR, folder / "constraints", ignore=shutil.ignore_patterns("*.py", "__*"))
    if prebuilt:
        _wheel(folder, SOURCE_ONLY, _source_only_version())
    monkeypatch.setenv(envs.ENGINE_WHEEL_ENV, str(wheel))
    return folder.resolve()


def _staged_constraints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prebuilt: Path) -> Path:
    digest = hashlib.sha256(prebuilt.read_bytes()).hexdigest()
    folder = tmp_path / "engine-package-data"
    shutil.copytree(constraints.CONSTRAINTS_DIR, folder, ignore=shutil.ignore_patterns("*.py", "__*"))
    for path in folder.glob("constraints-*.txt"):
        text = path.read_text()
        path.write_text(re.sub(rf"(?m)^({SOURCE_ONLY}==\S+)", rf"\1 --hash=sha256:{digest}", text))
    monkeypatch.setattr(constraints, "CONSTRAINTS_DIR", folder)
    return folder


def _flag_values(argv: list[str], flag: str) -> list[str]:
    return [argv[i + 1] for i, arg in enumerate(argv) if arg == flag]


def test_find_links_names_the_wheel_folder_on_both_attempts(
    fake_uv: FakeUv, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    folder = _payload(tmp_path, monkeypatch, prebuilt=False)
    fake_uv.configure(offline_exit=1)
    name, path = _install(tmp_path)
    assert build_env(name, path).state == "ready"
    installs = [a for a in fake_uv.argvs() if a[:2] == ["pip", "install"]]
    assert len(installs) == 2 and "--offline" in installs[0] and "--offline" not in installs[1]
    assert [_flag_values(argv, "--find-links") for argv in installs] == [[str(folder)], [str(folder)]]

    fake_uv.forget()
    monkeypatch.delenv(envs.ENGINE_WHEEL_ENV)
    assert build_env(name, path).state == "ready"
    installs = [a for a in fake_uv.argvs() if a[:2] == ["pip", "install"]]
    assert installs and not any("--find-links" in argv for argv in installs)


def test_a_bundled_engine_installs_the_prebuilt_wheel_of_an_exception_and_builds_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, source_only,
) -> None:
    folder = _payload(tmp_path, monkeypatch, prebuilt=True)
    staged = _staged_constraints(tmp_path, monkeypatch, folder / _source_only_wheel_name())
    caplog.set_level(logging.INFO, logger="monorobot.envs")
    req = requirements_for(_project(tmp_path), _manifest(["hf_so101_follower"]))
    assert (req.engine_source, req.extras) == ("wheel", ("hf_so101",))

    install = uv_commands(tmp_path / "env", req, uv="uv", python="py")[1]
    assert "--no-build" in install
    assert "--no-binary" not in install and "--only-binary" not in install
    used = _flag_values(install, "-c")
    assert used == [str(p) for p in constraints.constraint_files(["hf_so101"])]
    assert all(Path(p).parent == staged for p in used)
    assert _flag_values(install, "--find-links") == [str(folder)]
    driver = uv_commands(tmp_path / "driver", envs.driver_requirements("hf_so101"), uv="uv", python="py")[1]
    assert "--no-build" in driver and "--no-binary" not in driver
    assert "source package" not in caplog.text


@pytest.mark.parametrize("case", ["staged_before_4b", "hash_not_listed",
                                  pytest.param("checkout", marks=pytest.mark.source_tree)])
def test_without_a_prebuilt_wheel_an_exception_is_built_from_source(
    case: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, source_only,
) -> None:
    if case != "checkout":
        _payload(tmp_path, monkeypatch, prebuilt=case == "hash_not_listed")
    caplog.set_level(logging.INFO, logger="monorobot.envs")
    req = requirements_for(_project(tmp_path), _manifest(["hf_so101_follower"]))
    assert req.engine_source == ("checkout" if case == "checkout" else "wheel")

    install = uv_commands(tmp_path / "env", req, uv="uv", python="py")[1]
    assert "--no-build" not in install
    at = install.index("--only-binary")
    assert install[at:at + 4] == ["--only-binary", ":all:", "--no-binary", SOURCE_ONLY]
    assert _flag_values(install, "-c") == [str(p) for p in constraints.constraint_files(["hf_so101"])]
    built = [r.getMessage() for r in caplog.records if "source package" in r.getMessage()]
    assert len(built) == 1 and f"building {SOURCE_ONLY}" in built[0]


def test_the_engine_page_says_the_apps_engine_builds_none_of_the_exceptions() -> None:
    text = (Path(__file__).resolve().parents[2] / "docs" / "engine-in-robot-app-store.md").read_text(encoding="utf-8")
    start = text.index("## Running inside Robot App Store")
    paragraphs = [" ".join(p.split()) for p in text[start:text.index("\n## ", start + 1)].split("\n\n")]
    for package in sorted({pkg for pkgs in envs.BUILD_EXCEPTIONS.values() for pkg in pkgs}):
        named = [p for p in paragraphs if f"`{package}`" in p]
        assert len(named) == 1, (f"name `{package}` in one paragraph of Running inside Robot App Store in "
                                 "docs/engine-in-robot-app-store.md")
        assert "the app's engine builds nothing" in named[0]
        assert "(`--no-build` with `--find-links`)" in named[0]
        assert "such as a checkout, builds this one package" in named[0]


def test_a_prebuilt_wheel_counts_only_when_every_file_that_pins_it_lists_its_hash(tmp_path: Path) -> None:
    folder = tmp_path / "wheels"
    prebuilt = _wheel(folder, "feetech-servo-sdk", "1.0.0")
    digest = hashlib.sha256(prebuilt.read_bytes()).hexdigest()
    source = "d4d3832e4b1b22a8222133a414db9f868224c2fb639426a1b11d96ddfe84e69c"
    staged = tmp_path / "staged.txt"
    staged.write_text(f"feetech-servo-sdk==1.0.0 --hash=sha256:{source} --hash=sha256:{digest}\nnumpy==2.2.6 \\\n"
                      f"    --hash=sha256:{'a' * 64}\n")
    exported = tmp_path / "exported.txt"
    exported.write_text(f"feetech-servo-sdk==1.0.0 \\\n    --hash=sha256:{source}\nfilelock==4.2.0 \\\n"
                        f"    --hash=sha256:{digest}\n")
    base = tmp_path / "base.txt"
    base.write_text(f"numpy==2.2.6 \\\n    --hash=sha256:{'b' * 64}\n")

    assert envs._pinned_hashes(staged, "Feetech_Servo.SDK") == {source, digest}
    assert envs._pinned_hashes(exported, "feetech-servo-sdk") == {source}
    assert envs._pinned_hashes(base, "feetech-servo-sdk") is None
    assert envs._pinned_hashes(tmp_path / "missing.txt", "feetech-servo-sdk") is None

    assert envs._prebuilt(folder, "feetech-servo-sdk", [base, staged]) == prebuilt
    assert envs._prebuilt(folder, "feetech-servo-sdk", [staged, exported]) is None
    assert envs._prebuilt(folder, "feetech-servo-sdk", [base]) is None
    assert envs._prebuilt(tmp_path / "nowhere", "feetech-servo-sdk", [staged]) is None
    prebuilt.rename(folder / "feetech_servo_sdk-1.0.0.whl")
    assert envs._prebuilt(folder, "feetech-servo-sdk", [staged]) is None


@pytest.mark.skipif(shutil.which("uv") is None, reason="uv is not installed")
def test_uv_installs_the_prebuilt_wheel_with_no_build_offline_and_checks_its_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source_only,
) -> None:
    folder = _payload(tmp_path, monkeypatch, prebuilt=True)
    _staged_constraints(tmp_path, monkeypatch, folder / _source_only_wheel_name())
    uv = shutil.which("uv") or "uv"
    env_dir = tmp_path / "env"
    req = requirements_for(_project(tmp_path), _manifest(["hf_so101_follower"]))
    venv, install = uv_commands(env_dir, req, uv=uv, python=sys.executable)
    assert "--no-build" in install
    environ = {k: v for k, v in os.environ.items() if not k.startswith("UV_") and k != "VIRTUAL_ENV"}
    environ.update(UV_NO_CONFIG="1", UV_CACHE_DIR=str(tmp_path / "cache"), UV_PYTHON_DOWNLOADS="never")

    def run(argv: list[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.run(argv, cwd=tmp_path, env=environ, capture_output=True, text=True, timeout=120,
                              check=False)

    assert run(venv).returncode == 0
    (env_dir / envs.REQUIREMENTS_FILE).write_text(f"{SOURCE_ONLY}\n")
    (env_dir / envs.OVERRIDES_FILE).write_text("")
    local = [*install, "--no-index"]

    done = run(local)
    assert done.returncode == 0, done.stderr
    assert list(env_dir.glob(f"lib/python*/site-packages/{SOURCE_ONLY}-{_source_only_version()}.dist-info"))

    shutil.rmtree(env_dir)
    assert run(venv).returncode == 0
    (env_dir / envs.REQUIREMENTS_FILE).write_text(f"{SOURCE_ONLY}\n")
    (env_dir / envs.OVERRIDES_FILE).write_text("")
    exported = str(LOCK_CONSTRAINTS / "constraints-hf_so101.txt")
    swapped = [exported if arg == str(constraints.constraint_file("hf_so101")) else arg for arg in local]
    assert swapped != local
    refused = run(swapped)
    assert refused.returncode != 0 and "Hash mismatch" in refused.stderr, refused.stderr


def test_uv_runs_with_the_allowlist_and_its_own_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for name in ("GH_TOKEN", "GITHUB_TOKEN", "MONOROBOT_GITHUB_TOKEN", "HF_TOKEN", "UV_INDEX_URL"):
        monkeypatch.setenv(name, "ghp_" + "x" * 36)
    monkeypatch.setenv("VIRTUAL_ENV", str(tmp_path / "venv"))
    env = uv_environment()
    secret = {"GH_TOKEN", "GITHUB_TOKEN", "MONOROBOT_GITHUB_TOKEN", "HF_TOKEN", "UV_INDEX_URL", "VIRTUAL_ENV"}
    assert not secret & set(env)
    assert env["UV_NO_CONFIG"] == "1" and env["UV_PYTHON_DOWNLOADS"] == "never"
    assert env["UV_CACHE_DIR"] == str(cache_root() / "uv")
    monkeypatch.setenv("UV_CACHE_DIR", str(tmp_path / "shared-cache"))
    assert uv_environment()["UV_CACHE_DIR"] == str(tmp_path / "shared-cache")


def test_no_uv(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv(envs.UV_ENV, raising=False)
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    with pytest.raises(NoUv, match="uv is missing"):
        envs.uv_path()

    name, path = _install(tmp_path)
    with pytest.raises(NoUv) as excinfo:
        build_env(name, path)
    assert isinstance(excinfo.value, InstallError)
    assert env_status(name).state == "failed" and isinstance(env_status(name).error, NoUv)


@pytest.mark.source_tree
def test_a_build_runs_every_command_and_makes_the_env_ready(fake_uv: FakeUv, tmp_path: Path) -> None:
    name, path = _install(tmp_path)
    steps: list[str] = []
    lines: list[str] = []
    env = build_env(name, path, log=lines.append, on_step=steps.append, clock_ms=lambda: 1791800000123)

    assert env.state == "ready" and env.built_at == 1791800000123
    assert env.path == envs_root() / name / env.key
    argvs = fake_uv.argvs()
    assert [a[:2] for a in argvs] == [["venv", str(env.path)], ["pip", "install"], ["pip", "install"], ["pip", "list"]]
    req = requirements_for(path, installed_app(name).manifest)
    for argv in argvs[1:2]:
        assert "--no-build" in argv and "--offline" in argv
        assert [argv[i + 1] for i, a in enumerate(argv) if a == "-c"] == [str(p) for p in req.constraints]
    assert argvs[2][-3:] == ["--no-deps", "-e", str(CHECKOUT)]
    assert steps == ["venv", "install", "verify"]
    assert "Creating virtual environment at: " + str(env.path) in lines

    assert (env.path / envs.REQUIREMENTS_FILE).read_text() == req.text()
    assert (env.path / envs.OVERRIDES_FILE).read_text() == req.overrides_text()
    stamp = read_stamp(env.path)
    assert stamp is not None and stamp["built_at"] == 1791800000123 and stamp["app"] == name
    assert read_pointer(name) == Pointer(active=env.key, previous=None)
    assert env_status(name).state == "ready"

    version_call = fake_uv.python_calls()[0]
    assert version_call["argv"] == ["-c", "import monorobot; print(monorobot.__version__)"]
    assert version_call["cwd"] == str(env.path)
    assert not any(k.startswith("UV_") for k in version_call["env"])

    fake_uv.forget()
    assert build_env(name, path).state == "ready"
    assert fake_uv.calls() == []


def test_uv_gets_no_token_no_stdin_and_its_own_process_group(
    fake_uv: FakeUv, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    for var in ("GH_TOKEN", "MONOROBOT_GITHUB_TOKEN", "HF_TOKEN"):
        monkeypatch.setenv(var, "gho_" + "s" * 36)
    monkeypatch.setenv("VIRTUAL_ENV", str(tmp_path / "other-venv"))
    name, path = _install(tmp_path)
    build_env(name, path)

    for call in fake_uv.calls():
        assert not {"GH_TOKEN", "MONOROBOT_GITHUB_TOKEN", "HF_TOKEN", "VIRTUAL_ENV"} & set(call["env"])
        assert call["env"]["UV_NO_CONFIG"] == "1"
        assert call["env"]["UV_PYTHON_DOWNLOADS"] == "never"
        assert call["env"]["UV_CACHE_DIR"] == str(cache_root() / "uv")
        assert call["stdin"] == ""
        assert call["pgid"] == call["pid"] != os.getpgrp()
    assert not any("gho_" in json.dumps(c["env"]) for c in fake_uv.python_calls())


@pytest.mark.source_tree
def test_offline_first_then_online_once(fake_uv: FakeUv, tmp_path: Path) -> None:
    fake_uv.configure(offline_exit=1, offline_lines=["numpy was not found in the cache"])
    name, path = _install(tmp_path)
    steps: list[str] = []
    lines: list[str] = []
    assert build_env(name, path, log=lines.append, on_step=steps.append).state == "ready"

    installs = [a for a in fake_uv.argvs() if a[:2] == ["pip", "install"]]
    assert len(installs) == 4                        # each install: offline, then online
    assert "--offline" in installs[0] and installs[1] == [a for a in installs[0] if a != "--offline"]
    assert "--offline" in installs[2] and installs[3] == [a for a in installs[2] if a != "--offline"]
    assert steps == ["venv", "install", "download", "download", "verify"]
    assert "Not everything it needs is in the download cache, so the rest is downloaded" in lines


def test_progress_follows_uv_package_counts(fake_uv: FakeUv, tmp_path: Path) -> None:
    fake_uv.configure(install_lines=[
        "Resolved 7 packages in 3ms", "Prepared 3 packages in 1ms", "Installed 7 packages in 2ms", " + numpy==2.3.4",
    ])
    name, path = _install(tmp_path)
    seen: list[tuple[int, int, str]] = []
    build_env(name, path, progress=lambda done, total, unit="bytes": seen.append((done, total, unit)))
    assert seen[:3] == [(0, 7, "items"), (3, 7, "items"), (7, 7, "items")]


def test_tokens_in_uv_output_are_blanked_out(fake_uv: FakeUv, tmp_path: Path) -> None:
    token = "ghp_" + "t" * 36
    fake_uv.configure(install_lines=[f"Fetching https://x-access-token:{token}@example.test/simple"])
    name, path = _install(tmp_path)
    lines: list[str] = []
    build_env(name, path, log=lines.append)
    assert not any(token in line for line in lines)
    assert any("[token]" in line for line in lines)


def test_a_wrong_engine_version_fails_the_verify_step(fake_uv: FakeUv, tmp_path: Path) -> None:
    fake_uv.configure(python_says="0.0.1")
    name, path = _install(tmp_path)
    with pytest.raises(EnvBuildFailed, match=f"it has monorobot 0.0.1, not {__version__}") as excinfo:
        build_env(name, path)
    assert excinfo.value.reason == "verify"
    assert env_folders(name) == []
    assert read_pointer(name) == Pointer()
    status = env_status(name)
    assert status.state == "failed" and status.error is excinfo.value


def test_two_opencv_packages_fail_the_verify_step(fake_uv: FakeUv, tmp_path: Path) -> None:
    fake_uv.configure(listed=[{"name": "opencv-python", "version": "4.12"},
                              {"name": "opencv-python-headless", "version": "4.13"},
                              {"name": "monorobot", "version": __version__}])
    name, path = _install(tmp_path)
    with pytest.raises(EnvBuildFailed, match="2 OpenCV packages") as excinfo:
        build_env(name, path)
    assert excinfo.value.reason == "verify"
    assert env_folders(name) == []


def test_one_opencv_package_is_fine(fake_uv: FakeUv, tmp_path: Path) -> None:
    fake_uv.configure(listed=[{"name": "opencv-python-headless", "version": "4.13"}])
    name, path = _install(tmp_path)
    assert build_env(name, path).state == "ready"


def test_the_driver_is_imported_when_the_app_has_a_robot_extra(
    fake_uv: FakeUv, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _plenty_of_disk(monkeypatch)
    name, path = _install(tmp_path, robot="hf_so101_follower")
    build_env(name, path)
    imports = [c["argv"] for c in fake_uv.python_calls() if "lerobot" in " ".join(c["argv"])]
    assert imports == [["-c", "import lerobot.robots.so_follower; import lerobot.teleoperators.so_leader"]]

    fake_uv.configure(driver_exit=1)
    other, other_path = _install(tmp_path, name="teleop", robot="hf_so101_follower")
    with pytest.raises(EnvBuildFailed, match="its robot driver doesn't import") as excinfo:
        build_env(other, other_path)
    assert excinfo.value.reason == "verify"


def test_a_package_with_no_wheel_is_named(fake_uv: FakeUv, tmp_path: Path) -> None:
    fake_uv.configure(install_exit=1, install_lines=[
        "Using Python 3.12.12 environment at: env",
        "  × No solution found when resolving dependencies:",
        "  ╰─▶ Because feetech-servo-sdk==1.0.0 has no usable wheels and you require",
        "      feetech-servo-sdk==1.0.0, we can conclude that your requirements are unsatisfiable.",
        "",
        "      hint: Wheels are required for `feetech-servo-sdk` because building from",
        "      source is disabled for all packages (i.e., with `--no-build`)",
    ])
    name, path = _install(tmp_path)
    computer = this_computer()
    with pytest.raises(EnvBuildFailed, match=f"feetech-servo-sdk has no ready-made package for {computer}") as excinfo:
        build_env(name, path)
    assert (excinfo.value.reason, excinfo.value.package) == ("sdist_only", "feetech-servo-sdk")
    assert "hint: Wheels are required" in str(excinfo.value)


@pytest.mark.parametrize(
    ("lines", "reason", "package"),
    [
        (["error: Distribution `tinysd==1.0 @ registry+https://pypi.org/simple` can't be installed because it is",
          "marked as `--no-build` but has no binary distribution"], "sdist_only", "tinysd"),
        (["error: Failed to fetch: `https://pypi.org/simple/numpy/`", "  Caused by: dns error"], "network", None),
        (["  × No solution found when resolving dependencies:",
          "  ╰─▶ Because you require numpy==1.0 and numpy==2.0, we can conclude that your",
          "      requirements are unsatisfiable."], "resolve", "numpy"),
        (["error: something else"], "other", None),
    ],
)
def test_why_uv_failed(lines: list[str], reason: str, package: str | None) -> None:
    error = envs._failure("pick", lines)
    assert (error.reason, error.package) == (reason, package)
    assert str(error).splitlines()[1:] == lines


def test_a_failure_keeps_the_last_20_lines() -> None:
    error = envs._failure("pick", [f"line {i}" for i in range(50)])
    assert str(error).splitlines()[1:] == [f"line {i}" for i in range(30, 50)]


def test_a_failed_update_keeps_the_old_env(fake_uv: FakeUv, tmp_path: Path) -> None:
    name, path = _install(tmp_path)
    old = build_env(name, path)
    _install(tmp_path, version="0.2.0")
    fake_uv.configure(install_exit=1, install_lines=["error: something broke"])

    with pytest.raises(EnvBuildFailed, match="something broke"):
        build_env(name, path)
    assert read_pointer(name) == Pointer(active=old.key, previous=None)
    assert env_folders(name) == [old.key]
    status = env_status(name)
    assert status.state == "failed" and status.key != old.key and status.path == old.path


def test_a_bad_requirement_fails_before_uv_runs(fake_uv: FakeUv, tmp_path: Path) -> None:
    name, path = _install(tmp_path, deps=["monorobot", "x @ https://example.test/x.whl"])
    with pytest.raises(EnvBuildFailed) as excinfo:
        build_env(name, path)
    assert excinfo.value.reason == "bad_requirement"
    assert fake_uv.calls() == []


def test_a_python_the_app_excludes_is_refused_before_uv_runs(fake_uv: FakeUv, tmp_path: Path) -> None:
    name, path = _install(tmp_path)
    data = json.loads((path / "manifest.json").read_text())
    data["compat"]["python"] = ">=3.99"
    (path / "manifest.json").write_text(json.dumps(data))
    with pytest.raises(PythonMismatch):
        build_env(name, path)
    assert fake_uv.calls() == []


def test_the_disk_check_before_a_drivers_first_env(
    fake_uv: FakeUv, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    free = _plenty_of_disk(monkeypatch, {"bytes": envs.disk_needed() - 1})
    sim, sim_path = _install(tmp_path, name="sim")
    assert build_env(sim, sim_path).state == "ready"

    name, path = _install(tmp_path, robot="hf_so101_follower")
    with pytest.raises(EnvDiskFull, match="free for its robot driver") as excinfo:
        build_env(name, path)
    assert isinstance(excinfo.value, InstallError) and isinstance(excinfo.value, DiskFullError)
    assert excinfo.value.needed_bytes == envs.disk_needed()
    assert not [a for a in fake_uv.argvs() if str(envs_root() / name) in " ".join(a)]

    free["bytes"] = envs.disk_needed()
    assert build_env(name, path).state == "ready"
    free["bytes"] = 1024**2
    other, other_path = _install(tmp_path, name="teleop", robot="hf_so101_follower")
    assert build_env(other, other_path).state == "ready"


def test_an_app_for_a_robot_that_doesnt_work_here_is_set_up_without_its_driver(
    fake_uv: FakeUv, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    # The YAM Pro's extra needs packages built, which --no-build refuses.
    _plenty_of_disk(monkeypatch, {"bytes": 1024**2})
    caplog.set_level(logging.WARNING, logger="monorobot.envs")
    name, path = _install(tmp_path, robot="i2rt_yam_pro_follower")
    env = build_env(name, path)
    assert env.state == "ready" and env.path is not None
    stamp = read_stamp(env.path)
    assert stamp is not None and stamp["extras"] == []
    assert "i2rt" not in (env.path / envs.REQUIREMENTS_FILE).read_text()
    said = [r.getMessage() for r in caplog.records if "doesn't work on" in r.getMessage()]
    assert len(said) == 1 and "lists the YAM Pro, which doesn't work on" in said[0]
    assert envs.left_out(path) == ["i2rt_yam_pro_follower"]


def test_an_app_that_asks_for_a_driver_that_doesnt_work_here_itself_is_set_up_without_it(
    fake_uv: FakeUv, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _plenty_of_disk(monkeypatch, {"bytes": 1024**2})
    name, path = _install(tmp_path, robot="i2rt_yam_pro_follower", deps=["monorobot[i2rt_yam_pro_ik]"])
    env = build_env(name, path)
    assert env.state == "ready" and env.path is not None
    stamp = read_stamp(env.path)
    assert stamp is not None and stamp["extras"] == []
    assert "i2rt" not in (env.path / envs.REQUIREMENTS_FILE).read_text()


def test_the_left_out_robot_is_said_once_per_build_not_at_every_status_read(
    fake_uv: FakeUv, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    _plenty_of_disk(monkeypatch, {"bytes": 1024**2})
    caplog.set_level(logging.WARNING, logger="monorobot.envs")
    name, path = _install(tmp_path, robot="i2rt_yam_pro_follower")
    lines: list[str] = []
    assert build_env(name, path, log=lines.append).state == "ready"
    assert [line for line in lines if "doesn't work on" in line] == [
        envs.left_out_line(name, ["i2rt_yam_pro_follower"])
    ]
    caplog.clear()
    for _ in range(3):
        assert env_status(name).state == "ready"
    assert build_env(name, path).state == "ready"
    assert "doesn't work on" not in caplog.text


def _build_in_thread(name: str, path: Path, **kwargs) -> tuple[threading.Thread, dict]:
    outcome: dict = {}

    def run() -> None:
        try:
            outcome["env"] = build_env(name, path, **kwargs)
        except BaseException as exc:  # noqa: BLE001
            outcome["error"] = exc

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, outcome


def test_cancel_stops_uv_and_its_children_and_removes_the_folder(fake_uv: FakeUv, tmp_path: Path) -> None:
    fake_uv.configure(sleep=30, grandchild=True)
    name, path = _install(tmp_path)
    hooks: list = []

    def on_cancel(fn):
        hooks.append(fn)
        return lambda: hooks.remove(fn) if fn in hooks else None

    events: list[str] = []
    listener = lambda _app, env: events.append(env.state)  # noqa: E731
    envs.add_listener(listener)
    try:
        thread, outcome = _build_in_thread(name, path, on_cancel=on_cancel)
        _wait_for(lambda: fake_uv.pid() is not None and fake_uv.pid("grandchild") is not None)
        assert env_status(name).state == "building"
        uv_pid, grandchild = fake_uv.pid(), fake_uv.pid("grandchild")
        started = time.monotonic()
        for hook in list(hooks):
            hook()
        thread.join(10)
    finally:
        envs.remove_listener(listener)

    assert not thread.is_alive() and time.monotonic() - started < 5
    assert isinstance(outcome.get("error"), JobCancelled)
    _wait_for(lambda: _gone(uv_pid) and _gone(grandchild))
    assert env_folders(name) == []
    assert env_status(name) == AppEnv("missing")
    assert events[0] == "building" and events[-1] == "missing"


def test_cancel_by_the_event_alone(fake_uv: FakeUv, tmp_path: Path) -> None:
    fake_uv.configure(sleep=30)
    name, path = _install(tmp_path)
    cancelled = threading.Event()
    thread, outcome = _build_in_thread(name, path, cancelled=cancelled)
    _wait_for(lambda: fake_uv.pid() is not None)
    cancelled.set()
    thread.join(10)
    assert isinstance(outcome.get("error"), JobCancelled)
    _wait_for(lambda: _gone(fake_uv.pid()))
    assert env_folders(name) == []


def _ignores_sigterm(sig: int) -> int:
    """The signal a uv that ignores SIGTERM acts on: SIGTERM only pauses it, any other signal goes through."""
    return signal.SIGSTOP if sig == signal.SIGTERM else sig


def test_a_uv_that_ignores_sigterm_gets_sigkill(
    fake_uv: FakeUv, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(envs, "_KILL_AFTER_S", 0.3)
    fake_uv.configure(sleep=30, grandchild=True)
    real_kill_group = envs.proc.kill_group
    sent: list[int] = []

    def kill_group(pgid: int, sig: int) -> bool:
        sent.append(sig)
        return real_kill_group(pgid, _ignores_sigterm(sig))

    monkeypatch.setattr(envs.proc, "kill_group", kill_group)
    name, path = _install(tmp_path)
    cancelled = threading.Event()
    thread, outcome = _build_in_thread(name, path, cancelled=cancelled)
    _wait_for(lambda: fake_uv.pid("grandchild") is not None and fake_uv.pid() is not None)
    cancelled.set()
    thread.join(10)
    assert isinstance(outcome.get("error"), JobCancelled)
    assert sent == [signal.SIGTERM, signal.SIGKILL]
    _wait_for(lambda: _gone(fake_uv.pid("grandchild")))


def test_three_builds_keep_the_last_two(fake_uv: FakeUv, tmp_path: Path) -> None:
    keys = []
    for version in ("0.1.0", "0.2.0", "0.3.0"):
        name, path = _install(tmp_path, version=version)
        keys.append(build_env(name, path).key)
    assert len(set(keys)) == 3
    assert read_pointer("pick") == Pointer(active=keys[2], previous=keys[1])
    assert env_folders("pick") == sorted(keys[1:])


def test_rollback_switches_back_at_once_and_rebuilds_when_the_env_is_gone(fake_uv: FakeUv, tmp_path: Path) -> None:
    name, path = _install(tmp_path)
    old = build_env(name, path)
    _install(tmp_path, version="0.2.0")
    new = build_env(name, path)
    assert switch_to_previous(name) is True
    assert read_pointer(name) == Pointer(active=new.key, previous=old.key)

    rollback_app(name)
    fake_uv.forget()
    assert env_status(name).state == "stale"
    assert switch_to_previous(name) is True
    assert read_pointer(name) == Pointer(active=old.key, previous=new.key)
    assert env_status(name).state == "ready" and fake_uv.calls() == []

    rollback_app(name)
    shutil.rmtree(new.path)
    assert switch_to_previous(name) is False
    assert build_env(name, path).key == new.key
    assert read_pointer(name) == Pointer(active=new.key, previous=old.key)
    assert switch_to_previous("ghost") is False


def test_remove_envs(fake_uv: FakeUv, tmp_path: Path) -> None:
    name, path = _install(tmp_path)
    build_env(name, path)
    envs._set_mark(name, envs._Mark("building", "b" * 12))
    with pytest.raises(EnvBusy):
        remove_envs(name)
    envs.reset_marks()
    assert remove_envs(name) is True
    assert not (envs_root() / name).exists()
    assert remove_envs(name) is False
    assert env_status(name) == AppEnv("missing")


def test_one_build_of_an_app_at_a_time(fake_uv: FakeUv, tmp_path: Path) -> None:
    name, path = _install(tmp_path)
    envs._set_mark(name, envs._Mark("building", "b" * 12))
    with pytest.raises(EnvBusy, match="being set up already"):
        build_env(name, path)
    envs.reset_marks()

    folder = envs_root() / name
    folder.mkdir(parents=True)
    with open(folder / envs.LOCK_FILE, "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        with pytest.raises(EnvBusy, match="another program"):
            build_env(name, path)
    assert env_status(name) == AppEnv("missing")
    assert fake_uv.calls() == []
    assert build_env(name, path).state == "ready"


def test_listeners_hear_building_then_ready(fake_uv: FakeUv, tmp_path: Path) -> None:
    name, path = _install(tmp_path)
    heard: list[tuple[str, str]] = []
    listener = lambda app_name, env: heard.append((app_name, env.state))  # noqa: E731
    envs.add_listener(listener)
    try:
        build_env(name, path)
    finally:
        envs.remove_listener(listener)
    assert heard == [(name, "building"), (name, "ready")]


def _plenty_of_disk(monkeypatch: pytest.MonkeyPatch, free: dict[str, int] | None = None) -> dict[str, int]:
    every = [family.family for family in robot_types.families()]
    free = free if free is not None else {"bytes": 2 * max(envs.DISK_UNMEASURED, envs.disk_needed(families=every))}
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: namedtuple("Usage", "total used free")(0, 0, free["bytes"]))
    return free


@pytest.mark.source_tree
def test_a_driver_env_holds_monorobot_with_the_familys_extra_and_nothing_else(tmp_path: Path, switch_env) -> None:
    req = envs.driver_requirements("hf_so101")
    assert (req.lines, req.extras, req.engine_source) == ((), ("hf_so101",), "checkout")
    assert req.constraints == (constraints.constraint_file("base"), constraints.constraint_file("hf_so101"))
    install = uv_commands(tmp_path / "env", req, uv="uv", python="py")[1]
    assert "--no-build" in install and "--only-binary" not in install

    switch_env(MONOROBOT_ENV_NO_ROBOT_EXTRAS="1")
    assert envs.driver_requirements("hf_so101").extras == ()

    for family in ("sim_so101", "lynxmotion_al5d", "no_such_family"):
        with pytest.raises(EnvBuildFailed, match="not a robot family with a driver"):
            envs.driver_requirements(family)
        assert envs.driver_status(family) == AppEnv("missing")
    with pytest.raises(ValueError):
        envs.driver_envs_dir("../apps")


def test_a_driver_build_is_its_own_env_with_the_app_fields_empty(
    fake_uv: FakeUv, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _plenty_of_disk(monkeypatch)
    heard: list[tuple[str, str]] = []
    apps_heard: list[str] = []
    listener = lambda family, env: heard.append((family, env.state))  # noqa: E731
    app_listener = lambda name, _env: apps_heard.append(name)  # noqa: E731
    envs.add_driver_listener(listener)
    envs.add_listener(app_listener)
    try:
        assert envs.driver_status("hf_so101") == AppEnv("missing")
        env = envs.build_driver_env("hf_so101", clock_ms=lambda: 1791800000123)
    finally:
        envs.remove_driver_listener(listener)
        envs.remove_listener(app_listener)

    assert (env.state, env.built_at) == ("ready", 1791800000123)
    assert env.path == envs_root() / ".drivers" / "hf_so101" / env.key
    assert heard == [("hf_so101", "building"), ("hf_so101", "ready")] and apps_heard == []
    stamp = read_stamp(env.path)
    assert stamp is not None
    assert (stamp["app"], stamp["app_version"], stamp["app_sha256"], stamp["extras"]) == ("", "", "", ["hf_so101"])
    assert envs.read_driver_pointer("hf_so101") == Pointer(active=env.key, previous=None)
    assert envs.driver_status("hf_so101") == env
    imports = [c["argv"] for c in fake_uv.python_calls() if "lerobot" in " ".join(c["argv"])]
    assert imports == [["-c", "import lerobot.robots.so_follower; import lerobot.teleoperators.so_leader"]]

    fake_uv.forget()
    assert envs.build_driver_env("hf_so101") == env
    assert fake_uv.calls() == []


def test_a_driver_env_counts_for_the_disk_check_and_one_builds_at_a_time(
    fake_uv: FakeUv, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    free = _plenty_of_disk(monkeypatch, {"bytes": envs.disk_needed() - 1})
    with pytest.raises(EnvDiskFull, match="free for its robot driver"):
        envs.build_driver_env("hf_so101")
    assert fake_uv.calls() == []

    folder = envs.driver_envs_dir("hf_so101")
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / envs.LOCK_FILE, "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        with pytest.raises(EnvBusy, match="another program"):
            envs.build_driver_env("hf_so101")
    envs._set_mark(envs._driver_mark("hf_so101"), envs._Mark("building", "b" * 12))
    assert envs.driver_status("hf_so101") == AppEnv("building", key="b" * 12)
    with pytest.raises(EnvBusy, match="being set up already"):
        envs.build_driver_env("hf_so101")
    envs.reset_marks()

    free["bytes"] = envs.disk_needed()
    assert envs.build_driver_env("hf_so101").state == "ready"
    free["bytes"] = 1024**2
    name, path = _install(tmp_path, robot="hf_so101_follower")
    assert build_env(name, path).state == "ready"


@pytest.mark.parametrize(("system", "machine"), [("Darwin", "arm64"), ("Linux", "x86_64")])
def test_the_disk_check_asks_each_os_for_its_measured_need_plus_a_margin(
    fake_uv: FakeUv, monkeypatch: pytest.MonkeyPatch, system: str, machine: str,
) -> None:
    monkeypatch.setattr(platform, "system", lambda: system)
    monkeypatch.setattr(platform, "machine", lambda: machine)
    needed = envs.family_disk_needed("hf_so101")
    assert needed == envs.DISK_FLOOR >= 1.25 * envs.DISK_MEASURED[(system, machine)] > 0
    assert envs.disk_needed() == needed   # a family nobody measured needs as much as the SO-101 here
    free = _plenty_of_disk(monkeypatch, {"bytes": needed - 1})
    with pytest.raises(EnvDiskFull, match=re.escape(f"needs {format_size(needed)} free")) as excinfo:
        envs.build_driver_env("hf_so101")
    assert excinfo.value.needed_bytes == needed
    assert fake_uv.calls() == []
    envs.reset_marks()
    free["bytes"] = needed
    assert envs.build_driver_env("hf_so101").state == "ready"


def test_a_platform_nobody_measured_needs_what_pypis_cuda_build_took() -> None:
    for system, machine in [("Linux", "aarch64"), ("Darwin", "x86_64"), ("Windows", "AMD64")]:
        assert envs.disk_needed(system, machine) == envs.DISK_UNMEASURED == 7 * 1024**3, (system, machine)
    every = [family.family for family in robot_types.families()]
    for system, machine in [("Darwin", "arm64"), ("Linux", "x86_64")]:
        assert envs.DISK_UNMEASURED >= envs.disk_needed(system, machine, families=every), (system, machine)
    assert envs.DISK_UNMEASURED >= 1.25 * envs.DISK_MEASURED_CUDA
    assert envs.disk_needed() == envs.disk_needed(platform.system(), platform.machine())


def test_the_disk_check_on_linux_aarch64_asks_for_the_cuda_builds_need(
    fake_uv: FakeUv, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(platform, "machine", lambda: "aarch64")
    free = _plenty_of_disk(monkeypatch, {"bytes": 3 * 1024**3})
    with pytest.raises(EnvDiskFull, match=re.escape(f"needs {format_size(7 * 1024**3)} free")):
        envs.build_driver_env("hf_so101")
    assert fake_uv.calls() == []
    envs.reset_marks()
    free["bytes"] = 7 * 1024**3
    assert envs.build_driver_env("hf_so101").state == "ready"


def test_a_failed_driver_build_reads_failed_and_leaves_nothing(
    fake_uv: FakeUv, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _plenty_of_disk(monkeypatch)
    fake_uv.configure(install_exit=1, install_lines=["error: Failed to fetch: `https://pypi.org/simple/x/`"])
    with pytest.raises(EnvBuildFailed) as excinfo:
        envs.build_driver_env("hf_so101")
    assert excinfo.value.reason == "network"
    assert "the hf_so101 driver" in str(excinfo.value)
    status = envs.driver_status("hf_so101")
    assert status.state == "failed" and status.error is excinfo.value
    assert envs.read_driver_pointer("hf_so101") == Pointer()
    assert [e for e in os.listdir(envs.driver_envs_dir("hf_so101")) if not e.startswith(".")] == []

    fake_uv.configure(install_exit=0, install_lines=[])
    assert envs.build_driver_env("hf_so101").state == "ready"


def test_install_with_env_sets_it_up(fake_uv: FakeUv, tmp_path: Path) -> None:
    package = build_mrbot(_project(tmp_path, deps=["monorobot", "numpy"]), author_handle="acme")
    result = runner.invoke(app, ["install", "--env", str(package)])
    assert result.exit_code == 0, result.output
    assert "Setting up its Python environment" in result.output
    assert "making a new environment" in result.output and "checking that it works" in result.output
    assert "Its Python environment is ready" in result.output
    assert "pip install" not in result.output
    assert env_status("pick").state == "ready"


def test_install_with_env_says_each_part_once(fake_uv: FakeUv, tmp_path: Path) -> None:
    fake_uv.configure(offline_exit=1)
    result = runner.invoke(app, ["install", "--env", str(build_mrbot(_project(tmp_path), author_handle="acme"))])
    assert result.exit_code == 0, result.output
    assert result.output.count("downloading what the cache doesn't have") == 1


def test_install_with_env_that_fails_exits_1_and_keeps_the_app(fake_uv: FakeUv, tmp_path: Path) -> None:
    fake_uv.configure(install_exit=1, install_lines=["error: Failed to fetch: `https://pypi.org/simple/numpy/`"])
    package = build_mrbot(_project(tmp_path), author_handle="acme")
    result = runner.invoke(app, ["install", "--env", str(package)])
    assert result.exit_code == 1
    assert "error: setting up pick needs the internet, and the download failed" in result.output
    assert "Failed to fetch" in result.output
    assert "`monorobot start pick` runs it with this Python" in result.output
    assert (apps_root() / "pick" / "main.py").is_file()
    assert env_status("pick").state == "failed"


def test_install_with_env_and_no_uv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(envs.UV_ENV, raising=False)
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    result = runner.invoke(app, ["install", "--env", str(build_mrbot(_project(tmp_path), author_handle="acme"))])
    assert result.exit_code == 1
    assert "uv is missing" in result.output and "MONOROBOT_UV" in result.output
    assert (apps_root() / "pick").is_dir()


def test_install_without_env_builds_nothing(fake_uv: FakeUv, tmp_path: Path) -> None:
    result = runner.invoke(app, ["install", str(build_mrbot(_project(tmp_path), author_handle="acme"))])
    assert result.exit_code == 0, result.output
    assert "Python environment" not in result.output
    assert fake_uv.calls() == []

"""Tests for the harness itself: what reaches a serve's environment, the fake uv, the option files, app folders,
and a bundled engine (``--e2e-bundled``) on a stand-in support folder."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from monorobot import __version__
from tests.e2e import harness
from tests.e2e.harness import (
    APP_SUPPORT,
    APPS_DIR,
    BUNDLED_SERVE_ENV,
    CLIPS_DIR_OPTION,
    CONTRACT_CAPABILITIES,
    FAKE_UV,
    HOOKS_MODULE,
    LEAK_TOKENS,
    LISTED_ONLY_ON,
    NO_PROXY,
    NOT_SIM_ONLY,
    NOT_THE_BUNDLED_ENGINE,
    PACKAGE_INDEX_HOSTS,
    PROXY_ENV,
    REQUIRED_FILE,
    BundledEngine,
    Engine,
    Harness,
    not_listed_here,
    read_engine_env,
    read_env_file,
    read_words,
    required_here,
    sim_only,
)
from tests.sandbox import real_home

REPO_ROOT = Path(__file__).resolve().parents[2]
ENGINE_ID = "0.2.0-e2e0e2e0e2e0"

# A stand-in for serve: the ready line, then a health that lists robots but says nothing of sim_only.
FAKE_SERVE = """
import json, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        body = json.dumps({"engine": "monorobot", "capabilities": ["catalog", "apps", "jobs", "robots"]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
print("MONOROBOT_SERVE_READY", server.server_address[1], "t" * 43, flush=True)
sys.stdin.read()
"""


def test_a_serve_gets_a_sandbox_home_fakegh_and_no_token(e2e: Harness, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("MONOROBOT_GITHUB_TOKEN", "MONOROBOT_SIGNING_KEY", "GH_TOKEN", "GITHUB_TOKEN", "HF_TOKEN"):
        monkeypatch.setenv(name, "gho_should_never_reach_a_child")
    monkeypatch.setenv("MONOROBOT_STORE_URL", "https://example.com")
    monkeypatch.setenv("NO_PROXY", "example.com")
    eng = e2e.engine(signed_in="e2e-maker")
    try:
        env = eng.environment()
        assert "gho_should_never_reach_a_child" not in "\n".join(env.values())
        assert Path(env["HOME"]) == eng.user_home == eng.home.parent and e2e.root in eng.user_home.parents
        assert Path(env["HOME"]).resolve() != real_home().resolve()
        assert Path(env["MONOROBOT_HOME"]) == eng.home and e2e.root in eng.home.parents
        assert (env["MONOROBOT_SIM_ONLY"], env["MONOROBOT_TEST_SEAMS"]) == ("1", "1")
        assert (env["MONOROBOT_USB_WATCH"], env["MONOROBOT_FAKE_CAMERAS"]) == ("0", "0")
        assert env["MONOROBOT_STORE_URL"] == e2e.fakegh.base("store")
        assert not [name for name in env if name.startswith("MONOROBOT_CATALOG")]
        assert env["MONOROBOT_GITHUB_API_URL"] == e2e.fakegh.base("api")
        assert env["MONOROBOT_UV"] == eng.uv_path and os.access(env["MONOROBOT_UV"], os.X_OK)
        assert e2e.options.real_uv or Path(env["MONOROBOT_UV"]).parent == e2e.root / "bin"
        assert all(env[name] == e2e.fakegh.url for name in PROXY_ENV)
        assert env["NO_PROXY"] == env["no_proxy"] == NO_PROXY
        assert Path(env["GH_CONFIG_DIR"]).is_dir() and not any(Path(env["GH_CONFIG_DIR"]).iterdir())
        credentials = eng.home / "credentials.json"
        assert credentials.stat().st_mode & 0o777 == 0o600
        assert eng.health()["home"] == str(eng.home)
        eng.restart(signed_in=None)
        assert not credentials.exists()
    finally:
        eng.stop()
    assert not eng.running


def test_serve_sees_only_the_sandbox_home(e2e: Harness) -> None:
    eng = e2e.engine()
    try:
        health = eng.health()
        assert Path(health["home"]) == eng.home and e2e.root in Path(health["home"]).parents
        assert sim_only(health)
        env = eng.environment()
        assert Path(env["HOME"]) == eng.user_home and e2e.root in eng.user_home.parents
    finally:
        eng.stop()


@pytest.mark.parametrize("name", ["HOME", "MONOROBOT_HOME"])
def test_a_home_outside_the_root_is_refused_before_serve_starts(e2e: Harness, tmp_path: Path, name: str) -> None:
    with pytest.raises(RuntimeError, match=f"refusing to start serve: {name}="):
        e2e.engine(env={name: str(tmp_path / "elsewhere")})
    assert not e2e.engines[-1].running and e2e.engines[-1].proc is None


def _fake_serve(e2e: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    script = tmp_path / "fake_serve.py"
    script.write_text(FAKE_SERVE)
    monkeypatch.setattr(Harness, "engine_command", property(lambda self: [sys.executable, str(script)]))
    monkeypatch.setattr(e2e, "bundled", None)


def test_a_serve_that_is_not_sim_only_fails_the_start(
    e2e: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_serve(e2e, tmp_path, monkeypatch)
    monkeypatch.delenv("RAS_E2E_HARDWARE", raising=False)
    with pytest.raises(RuntimeError, match=NOT_SIM_ONLY):
        e2e.engine()
    stopped: Engine = e2e.engines[-1]
    assert not stopped.running and stopped.proc is None


def test_hardware_runs_skip_the_sim_only_check(e2e: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_serve(e2e, tmp_path, monkeypatch)
    monkeypatch.setenv("RAS_E2E_HARDWARE", "1")
    eng = e2e.engine()
    try:
        assert eng.running
    finally:
        eng.stop()


@pytest.mark.parametrize("health, ok", [
    ({"sim_only": True, "capabilities": ["robots"]}, True),
    ({"capabilities": ["catalog", "apps", "jobs"]}, True),
    ({"capabilities": ["catalog", "robots"]}, False),
    ({"sim_only": False}, False),
    ({"sim_only": "true"}, False),
    ("nope", False),
])
def test_the_sim_only_rule(health, ok: bool) -> None:
    assert sim_only(health) is ok


def test_the_fake_uv_answers_its_version_and_refuses_the_rest(tmp_path: Path) -> None:
    env = {**os.environ, "FAKE_UV_PYTHON": sys.executable, "FAKE_UV_LOG": str(tmp_path / "uv.log")}
    version = subprocess.run([str(FAKE_UV), "--version"], env=env, capture_output=True, text=True, check=False)
    assert version.returncode == 0 and version.stdout == "uv 0.13.0 (fake)\n"
    other = subprocess.run([str(FAKE_UV), "pip", "install", "x"], env=env, capture_output=True, text=True,
                           check=False)
    assert other.returncode == 2 and other.stderr == "fake uv: unsupported: pip install x\n"
    assert len((tmp_path / "uv.log").read_text().splitlines()) == 2


def test_option_files(tmp_path: Path) -> None:
    words = tmp_path / "required.txt"
    words.write_text("# a comment\ncatalog\n\napps  # inline\n")
    assert read_words(words) == ["catalog", "apps"]
    assert read_words(tmp_path / "missing.txt") == []
    env = tmp_path / "engine.env"
    env.write_text("# bundled engine\nexport MONOROBOT_ENGINE_ID=0.2.0-abc\nPYTHONPATH='/x y'\nEMPTY=\n")
    assert read_env_file(env) == {"MONOROBOT_ENGINE_ID": "0.2.0-abc", "PYTHONPATH": "/x y", "EMPTY": ""}
    env.write_text("not a line\n")
    with pytest.raises(ValueError, match="KEY=VALUE"):
        read_env_file(env)


def test_the_required_words_are_this_waves(e2e: Harness) -> None:
    words = {"catalog", "apps", "jobs", "install", "envs", "account", "robots", "cameras", "sim",
             "runs", "stop", "park", "shutdown", "drivers", "clips", "publish", "remix", "video"}
    assert words <= set(read_words(REQUIRED_FILE))
    assert required_here(words) <= e2e.required


def test_clips_and_video_are_required_on_every_os() -> None:
    """Health lists ``clips`` once the video codec is ready, which the fake encoder every serve here runs with is."""
    words = {"clips", "runs", "video"}
    assert required_here(words, "darwin") == required_here(words, "linux") == words
    assert not_listed_here("clips", "linux") is None and not_listed_here("video", "linux") is None
    assert {"clips", "video", "recordings"} <= CONTRACT_CAPABILITIES
    assert set(LISTED_ONLY_ON) <= CONTRACT_CAPABILITIES


def test_every_serve_runs_with_the_fake_encoder(e2e: Harness) -> None:
    eng = Engine(e2e, n=950 + len(e2e.engines), signed_in=None, env=None)
    env = eng.environment()
    assert env["MONOROBOT_FAKE_ENCODER"] == "1"
    assert "MONOROBOT_OPENH264" not in env and "MONOROBOT_OPENH264_URL" not in env


def test_the_real_encoder_leg_gets_the_pinned_library_and_no_fake(
    e2e: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from monorobot.video import codec

    library = tmp_path / "libopenh264.stand-in"
    library.write_bytes(b"not a codec")
    pinned = codec.Pin(archive="a.bz2", archive_size=1, archive_sha256="0" * 64, library=library.name,
                       library_size=library.stat().st_size,
                       library_sha256=hashlib.sha256(library.read_bytes()).hexdigest())
    pin = dataclasses.replace(pinned, library_sha256="0" * 64)
    monkeypatch.setattr(codec, "platform_pin", lambda: pinned)
    monkeypatch.setattr(harness, "OPENH264_FILE", str(library))
    env = harness.real_encoder_env()
    assert env == {"MONOROBOT_OPENH264": str(library.resolve()), "MONOROBOT_FAKE_ENCODER": "0"}
    eng = Engine(e2e, n=960 + len(e2e.engines), signed_in=None, env=env)
    assert {k: eng.environment()[k] for k in env} == env
    monkeypatch.setattr(codec, "platform_pin", lambda: pin)
    with pytest.raises(pytest.fail.Exception, match="isn't this platform's pinned library"):
        harness.real_encoder_env()
    monkeypatch.setattr(harness, "OPENH264_FILE", None)
    monkeypatch.setattr(harness, "REQUIRE_OPENH264", False)
    with pytest.raises(pytest.skip.Exception, match="no OpenH264 library"):
        harness.real_encoder_env()
    monkeypatch.setattr(harness, "REQUIRE_OPENH264", True)
    with pytest.raises(pytest.fail.Exception, match="RAS_REQUIRE_OPENH264=1"):
        harness.real_encoder_env()


def test_hooks_run_serve_through_serve_hooks_and_only_this_checkouts(e2e: Harness) -> None:
    eng = Engine(e2e, n=970 + len(e2e.engines), signed_in=None, env=None,
                 hooks={"recorder": "tests.e2e.recorder_hang"})
    argv = eng.serve_argv()
    assert argv[:7] == [e2e.engine_python, "-m", HOOKS_MODULE, "--recorder", "tests.e2e.recorder_hang", "--",
                        "serve"], argv
    with pytest.raises(ValueError, match="no such serve hook"):
        Engine(e2e, n=971, signed_in=None, env=None, hooks={"clock": "x"})
    from tests.e2e import serve_hooks

    with pytest.raises(SystemExit, match="a module of this suite"):
        serve_hooks.main(["--recorder", "os", "--", "--version"])
    with pytest.raises(SystemExit, match="after --"):
        serve_hooks.main(["--recorder", "tests.e2e.recorder_hang"])
    done = subprocess.run([e2e.engine_python, "-m", HOOKS_MODULE, "--recorder", "tests.e2e.recorder_hang", "--",
                           "--version"], cwd=e2e.root, capture_output=True, text=True, timeout=60, check=False)
    assert done.returncode == 0 and done.stdout.startswith("monorobot "), done


def test_copy_app_lays_out_a_fixture_app_in_the_serves_home(e2e: Harness) -> None:
    eng = Engine(e2e, n=900 + len(e2e.engines), signed_in=None, env=None)
    path = eng.copy_app("publish-me")
    assert eng.home_dir == eng.user_home and path == eng.home_dir / "robots" / "publish-me"
    assert (path / "main.py").read_bytes() == (APPS_DIR / "publish-me" / "main.py").read_bytes()
    other = eng.copy_app("publish-me", as_name="publish-me-2")
    assert other == eng.home_dir / "robots" / "publish-me-2"
    assert tomllib.loads((other / "pyproject.toml").read_text())["project"]["name"] == "publish-me-2"
    assert e2e.root in other.parents and not (other / "dist").exists()


def test_fakegh_api_reads_what_github_holds(e2e: Harness) -> None:
    token = e2e.token_for("e2e-maker")
    status, repo = e2e.fakegh.api("/repos/convex-robotics/teleop", token=token)
    assert status == 200 and repo["private"] is True and repo["full_name"] == "convex-robotics/teleop"
    assert e2e.fakegh.api("/repos/convex-robotics/teleop")[0] == 404
    assert "convex-robotics/teleop" in e2e.fakegh.store_catalog()["apps"]


def test_each_serve_saves_its_clips_in_its_own_folder_under_the_root(e2e: Harness) -> None:
    if not e2e.serve_has_option(CLIPS_DIR_OPTION):
        pytest.skip(f"this engine's serve has no {CLIPS_DIR_OPTION}")
    eng = e2e.engine()
    try:
        assert eng.clips_dir == e2e.root / f"clips-{eng.n}"
        assert eng.proc is not None and eng.proc.args[-2:] == [CLIPS_DIR_OPTION, str(eng.clips_dir)]
        assert eng.clips_dir.is_dir() and eng.clips_dir.stat().st_mode & 0o777 == 0o700
    finally:
        eng.stop()


def test_a_serve_whose_help_lacks_the_clips_option_gets_none(
    e2e: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_serve(e2e, tmp_path, monkeypatch)
    monkeypatch.setenv("RAS_E2E_HARDWARE", "1")
    eng = e2e.engine()
    try:
        assert not e2e.serve_has_option(CLIPS_DIR_OPTION)
        assert eng.proc is not None and CLIPS_DIR_OPTION not in eng.proc.args
    finally:
        eng.stop()


def test_each_serve_gets_its_own_fake_uv_with_its_switches_and_dummy_tokens(e2e: Harness) -> None:
    if e2e.options.real_uv:
        pytest.skip("the real uv has no switches")
    eng = e2e.engine(env={"FAKE_UV_FAIL": "build", "FAKE_UV_DELAY_S": ""})
    try:
        env = eng.environment()
        assert env["MONOROBOT_UV"] == eng.uv_path == str(e2e.root / "bin" / f"uv-{eng.n}")
        assert {name: env[name] for name in LEAK_TOKENS} == LEAK_TOKENS
        assert eng.fake_uv_switches() == {"FAKE_UV_FAIL": "build"}
        wrapper = Path(eng.uv_path).read_text()
        assert "FAKE_UV_FAIL=build" in wrapper and str(eng.fake_uv_log) in wrapper
        assert eng.health()["uv"] == {"path": eng.uv_path, "version": "0.13.0"}
        eng.restart(env={"FAKE_UV_FAIL": None})
        assert "FAKE_UV_FAIL" not in Path(eng.uv_path).read_text() and "FAKE_UV_FAIL" not in eng.extra_env
        assert {tuple(call["argv"]) for call in eng.fake_uv_calls()} == {("--version",)}
    finally:
        eng.stop()


def test_cli_runs_monorobot_in_the_serves_sandbox(e2e: Harness) -> None:
    eng = e2e.engine()
    try:
        answer = eng.cli("--help")
        assert answer.returncode == 0 and "install" in answer.stdout
    finally:
        eng.stop()


def _app_engine_env(values: dict[str, str]) -> str:
    """``engine.env`` as the app writes it (the desktop shell's ``runtime.rs``, ``engine_env``)."""
    def quote(value: str) -> str:
        return "'" + value.replace("'", "'\\''") + "'"

    lines = ["# Written by Robot App Store when it set up this engine. Sourced by the monorobot command line tool."]
    lines += [f"export {name}={quote(value)}" for name, value in values.items()]
    lines.append("export UV_PYTHON_DOWNLOADS=never UV_PYTHON_PREFERENCE=only-managed UV_NO_CONFIG=1")
    lines.append(': "${UV_CACHE_DIR:=${MONOROBOT_HOME:-$HOME/.monorobot}/cache/uv}"; export UV_CACHE_DIR')
    return "\n".join(lines) + "\n"


def _support(tmp_path: Path, *, ready_id: str = ENGINE_ID, extra_env: dict[str, str] | None = None) -> Path:
    """A stand-in for the support folder the app sets up, with a space and a quote in its path.

    ``engine/<id>/bin/python`` runs this checkout's interpreter, so serve is this checkout's
    engine with the bundled engine's variables.
    """
    support = tmp_path / "Application Support" / "it's ai.convexrobotics.robotappstore"
    engine = support / "engine" / ENGINE_ID
    (engine / "bin").mkdir(parents=True)
    (engine / "wheels").mkdir()
    wheel = engine / "wheels" / f"monorobot-{__version__}-py3-none-any.whl"
    wheel.write_bytes(b"a stand-in")
    python = engine / "bin" / "python"
    python.write_text(f"#!/bin/sh\nexec {shlex.quote(sys.executable)} \"$@\"\n", encoding="utf-8")
    uv = engine / "bin" / "uv"
    uv.write_text("#!/bin/sh\nexit 2\n", encoding="utf-8")
    for program in (python, uv):
        program.chmod(0o755)
    values = {
        "MONOROBOT_UV": str(uv),
        "MONOROBOT_PYTHON": str(python),
        "MONOROBOT_ENGINE_WHEEL": str(wheel),
        "MONOROBOT_ENGINE_ID": ENGINE_ID,
        "UV_PYTHON_INSTALL_DIR": str(support / "python"),
        **(extra_env or {}),
    }
    (engine / "engine.env").write_text(_app_engine_env(values), encoding="utf-8")
    ready = {"schema": 1, "engine_id": ready_id, "monorobot": {"version": __version__}, "ready_at": 1}
    (engine / ".ready").write_text(json.dumps(ready, indent=2), encoding="utf-8")
    (support / "engine" / "current").symlink_to(ENGINE_ID)
    return support


def test_engine_env_reads_as_sh_sources_it(tmp_path: Path) -> None:
    path = _support(tmp_path) / "engine" / ENGINE_ID / "engine.env"
    read = read_engine_env(path)
    assert read["MONOROBOT_ENGINE_ID"] == ENGINE_ID and "/it's ai.convexrobotics.robotappstore/" in read["MONOROBOT_UV"]
    assert (read["UV_PYTHON_DOWNLOADS"], read["UV_PYTHON_PREFERENCE"], read["UV_NO_CONFIG"]) == ("never",
                                                                                               "only-managed", "1")
    assert "UV_CACHE_DIR" not in read          # its default needs a shell; the harness sets it
    dump = "import json, os; print(json.dumps(dict(os.environ)))"
    sourced = subprocess.run(["/bin/sh", "-c", '. "$1" && exec "$2" -c "$3"', "sh", str(path), sys.executable, dump],
                             env={"HOME": str(tmp_path), "PATH": "/usr/bin:/bin"}, capture_output=True, text=True,
                             timeout=60, check=True)
    shell = json.loads(sourced.stdout)
    assert {name: shell.get(name) for name in read} == read
    assert shell["UV_CACHE_DIR"] == f"{tmp_path}/.monorobot/cache/uv"


def test_engine_env_reads_exports_only(tmp_path: Path) -> None:
    path = tmp_path / "engine.env"
    path.write_text("# a comment\nexport A='1' B=two  # the rest is a comment\nexport C\n"
                    ": \"${D:=x}\"; export D\nexport E='it'\\''s'\n", encoding="utf-8")
    assert read_engine_env(path) == {"A": "1", "B": "two", "E": "it's"}


@pytest.mark.parametrize("line", [
    'export MONOROBOT_UV="$HOME/uv"',
    "export MONOROBOT_UV=$HOME/uv",
    "export MONOROBOT_UV=`command -v uv`",
    "export MONOROBOT_UV='/a'; rm -rf /tmp/nothing",
    "export MONOROBOT_UV='/a",
    "export 1UV='/a'",
])
def test_an_engine_env_line_that_needs_a_shell_is_refused(tmp_path: Path, line: str) -> None:
    path = tmp_path / "engine.env"
    path.write_text(f"# a comment\n{line}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"engine\.env:2: "):
        read_engine_env(path)


def test_a_bundled_engine_is_the_folder_current_names(tmp_path: Path) -> None:
    support = _support(tmp_path)
    found = BundledEngine.find(support)
    folder = (support / "engine" / ENGINE_ID).resolve()
    assert (found.support, found.dir, found.engine_id, found.version) == (support.resolve(), folder, ENGINE_ID,
                                                                         __version__)
    assert found.python == folder / "bin" / "python"
    assert Path(found.uv).resolve() == folder / "bin" / "uv"
    assert found.env["MONOROBOT_ENGINE_ID"] == ENGINE_ID


@pytest.mark.parametrize(("damage", "why"), [
    ("no current", "set up no engine there"),
    ("current outside", "points outside"),
    ("no .ready", ".ready can't be read"),
    ("no engine_id", ".ready names no engine_id"),
    ("python can't run", "bin/python is missing or can't run"),
    ("engine.env needs a shell", "needs a shell to read"),
])
def test_a_support_folder_without_a_usable_engine_is_refused(tmp_path: Path, damage: str, why: str) -> None:
    support = _support(tmp_path)
    engine = support / "engine" / ENGINE_ID
    current = support / "engine" / "current"
    if damage == "no current":
        current.unlink()
    elif damage == "current outside":
        current.unlink()
        (tmp_path / "elsewhere").mkdir()
        current.symlink_to(tmp_path / "elsewhere")
    elif damage == "no .ready":
        (engine / ".ready").unlink()
    elif damage == "no engine_id":
        (engine / ".ready").write_text("{}", encoding="utf-8")
    elif damage == "python can't run":
        (engine / "bin" / "python").chmod(0o644)
    else:
        (engine / "engine.env").write_text("export MONOROBOT_UV=$HOME/uv\n", encoding="utf-8")
    with pytest.raises(ValueError, match=re.escape(why)):
        BundledEngine.find(support)


def test_the_accounts_own_app_folder_is_never_a_tests_engine(tmp_path: Path) -> None:
    for folder in (real_home() / APP_SUPPORT, real_home() / APP_SUPPORT / "engine"):
        with pytest.raises(ValueError, match="this account's own Robot App Store folder"):
            BundledEngine.find(folder)
    with pytest.raises(ValueError, match="is not a folder"):
        BundledEngine.find(tmp_path / "missing")


def test_a_bundled_engine_must_be_the_one_ready_names(tmp_path: Path) -> None:
    found = BundledEngine.find(_support(tmp_path))
    health = {"sim_only": True, "engine_id": ENGINE_ID, "version": __version__,
              "capabilities": sorted(CONTRACT_CAPABILITIES)}
    assert found.mismatches(health) == []
    assert found.mismatches({**health, "sim_only": None}) == ["sim_only is None, not true"]
    assert found.mismatches({**health, "engine_id": None}) == [f"engine_id is None, not {ENGINE_ID!r} as .ready says"]
    older = found.mismatches({**health, "version": "0.0.1"})
    assert older == [f"version is '0.0.1', not {__version__!r} as .ready says"]
    lacking = found.mismatches({**health, "capabilities": [w for w in health["capabilities"] if w != "remix"]})
    assert lacking == ["capabilities lack remix"]
    assert len(found.mismatches({})) == 4
    no_clips = {**health, "capabilities": [w for w in health["capabilities"] if w != "clips"]}
    assert found.mismatches(no_clips, "darwin") == ["capabilities lack clips"]
    assert found.mismatches(no_clips, "linux") == ["capabilities lack clips"]
    no_video = {**health, "capabilities": [w for w in health["capabilities"] if w != "video"]}
    assert found.mismatches(no_video) == ["capabilities lack video"]
    no_recordings = {**health, "capabilities": [w for w in health["capabilities"] if w != "recordings"]}
    assert found.mismatches(no_recordings) == ["capabilities lack recordings"]


def test_a_bundled_serve_gets_engine_env_under_the_harnesss_own(
    e2e: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    support = _support(tmp_path, extra_env={"MONOROBOT_SIM_ONLY": "0", "HOME": "/elsewhere",
                                            "MONOROBOT_GITHUB_TOKEN": "gho_never_from_engine_env"})
    for name in ("VIRTUAL_ENV", "PYTHONPATH", "UV_INDEX_URL", "CONDA_PREFIX", "SOME_TOOL_SETTING"):
        monkeypatch.setenv(name, "/elsewhere")
    monkeypatch.setenv("PATH", os.pathsep.join([str(Path(sys.prefix) / "bin"), "/usr/bin", "/bin"]))
    bundled = BundledEngine.find(support)
    monkeypatch.setattr(e2e, "bundled", bundled)
    monkeypatch.setattr(e2e, "options", dataclasses.replace(e2e.options, real_uv=False))
    eng = e2e.engine(signed_in="e2e-maker")
    try:
        assert eng.proc is not None and eng.proc.args[:3] == [str(bundled.python), "-m", "monorobot"]
        health = eng.health()
        assert (health["engine_id"], health["version"], health["sim_only"]) == (ENGINE_ID, __version__, True)
        assert health["uv"] == {"path": eng.uv_path, "version": "0.13.0"}
        env = eng.environment()
        taken = ("MONOROBOT_ENGINE_ID", "MONOROBOT_ENGINE_WHEEL", "MONOROBOT_PYTHON", "UV_PYTHON_INSTALL_DIR",
                 "UV_PYTHON_DOWNLOADS", "UV_PYTHON_PREFERENCE", "UV_NO_CONFIG")
        assert {name: env[name] for name in taken} == {name: bundled.env[name] for name in taken}
        assert {name: env[name] for name in BUNDLED_SERVE_ENV} == BUNDLED_SERVE_ENV
        assert (env["MONOROBOT_SIM_ONLY"], env["HOME"]) == ("1", str(eng.user_home))
        assert env["MONOROBOT_UV"] == eng.uv_path and Path(eng.uv_path).parent == e2e.root / "bin"
        assert env["UV_CACHE_DIR"] == str(e2e.uv_cache)
        assert {name: env[name] for name in LEAK_TOKENS} == LEAK_TOKENS
        assert not {"MONOROBOT_GITHUB_TOKEN", "MONOROBOT_ENGINE_SOURCE", "MONOROBOT_ENV_NO_ROBOT_EXTRAS"} & set(env)
        assert not {"VIRTUAL_ENV", "PYTHONPATH", "UV_INDEX_URL", "CONDA_PREFIX", "SOME_TOOL_SETTING"} & set(env)
        assert env["PATH"].split(os.pathsep) == ["/usr/bin", "/bin"]
        assert f"FAKE_UV_PYTHON={shlex.quote(str(bundled.python))};" in Path(eng.uv_path).read_text()
        assert e2e.env_python() == bundled.env["MONOROBOT_PYTHON"]
        assert e2e.required >= required_here(CONTRACT_CAPABILITIES)
    finally:
        eng.stop()


@pytest.mark.parametrize("hardware", ["", "1"])
def test_a_bundled_serve_that_is_not_the_engine_set_up_fails_the_start(
    e2e: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hardware: str,
) -> None:
    monkeypatch.setattr(e2e, "bundled", BundledEngine.find(_support(tmp_path, ready_id="0.2.0-000000000000")))
    monkeypatch.setattr(e2e, "options", dataclasses.replace(e2e.options, real_uv=False))
    monkeypatch.setenv("RAS_E2E_HARDWARE", hardware)      # the hardware switch never skips this check
    with pytest.raises(RuntimeError, match=f"{NOT_THE_BUNDLED_ENGINE} in .*: engine_id is '{ENGINE_ID}', "
                                           "not '0.2.0-000000000000' as .ready says"):
        e2e.engine()
    stopped: Engine = e2e.engines[-1]
    assert not stopped.running and stopped.proc is None


def test_with_the_real_uv_a_bundled_serve_gets_the_bundled_uv_and_no_robot_extras(
    e2e: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundled = BundledEngine.find(_support(tmp_path))
    monkeypatch.setattr(e2e, "bundled", bundled)
    monkeypatch.setattr(e2e, "options", dataclasses.replace(e2e.options, real_uv=True))
    eng = Engine(e2e, n=900 + len(e2e.engines), signed_in=None, env=None)
    env = eng.environment()
    assert env["MONOROBOT_UV"] == eng.uv_path == bundled.uv
    assert env["MONOROBOT_ENV_NO_ROBOT_EXTRAS"] == "1"
    assert e2e.proxy_hosts == ()
    monkeypatch.setattr(e2e, "bundled", None)
    assert e2e.proxy_hosts == PACKAGE_INDEX_HOSTS


@pytest.mark.parametrize(("flags", "says"), [
    (["--e2e-bundled", "{missing}"], "is not a folder"),
    (["--e2e-bundled", "{support}", "--e2e-engine", "/bin/false"], "leave out --e2e-engine"),
])
def test_a_wrong_bundled_option_is_a_usage_error(tmp_path: Path, flags: list[str], says: str) -> None:
    support = _support(tmp_path)
    argv = [flag.format(missing=tmp_path / "missing", support=support) for flag in flags]
    (tmp_path / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    (tmp_path / "test_nothing.py").write_text("def test_nothing():\n    pass\n", encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k != "PYTEST_ADDOPTS"}
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "tests.e2e.conftest", "-p", "no:cacheprovider", "-q",
         str(tmp_path / "test_nothing.py"), *argv],
        cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=120, check=False,
    )
    out = proc.stdout + proc.stderr
    assert proc.returncode == pytest.ExitCode.USAGE_ERROR, out
    assert "--e2e-bundled" in out and says in out and "1 passed" not in out

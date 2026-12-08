"""``scripts/e2e_sim.py``: Run and Stop on the simulated SO-101 pair, and with ``--full`` the rest of the engine.

The flow tests run the script as a process on the fixture apps of ``tests/e2e/apps/``, with the sim-only interlock
and the fake ``uv``: no hardware, no network. The other tests check its refusals and its local catalog.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
from pathlib import Path
from typing import Any

import pytest

from monorobot.packaging.build import build_mrbot
from monorobot.packaging.signing import verify_file
from monorobot.switches import is_loopback_http
from scripts import e2e_sim
from tests.sandbox import real_home, sandboxed_env
from tests.unit.store_helpers import requires_sshsig

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "e2e_sim.py"
FIXTURE_APPS = REPO_ROOT / "tests" / "e2e" / "apps"
FLOW_TIMEOUT_S = 360
# A few of the checks, by name: each must print a PASS line.
KEY_CHECKS = (
    "serve starts in sim-only mode",
    "leader and follower telemetry within 2 s",
    "Teleop moves are paced",
    "POST /v0/stop answers in under 300 ms",
    "after Stop the follower holds",
    "Stop 1 s into a park leaves the arm holding",
    "a park to the end leaves the arm resting",
    "Wave hello runs to its end",
    "Replay runs with its leader unplugged",
    "Wave when seen's preview pictures arrive",
    "a second run on the busy follower is refused",
    "unplugging the follower mid-run",
    "shutdown leaves no app process",
)
# What --full adds, in order. The two clip checks run with the fake encoder (MONOROBOT_FAKE_ENCODER=1).
CLIP_CHECKS = ("a clip of the synthetic camera is saved", "the clip's video answers a Range request")
FULL_CHECKS = (
    "the local catalog is set up",
    "serve reads the local catalog",
    *CLIP_CHECKS,
    "the SO-101 driver gets ready without robot extras",
    "a newer Wave hello shows in the updates",
    "update Wave hello with the sheet",
    "roll Wave hello back",
    "uninstall Wave hello, keeping its data folder",
    "remix teleop",
    "a publish check of a fixture folder offline",
)


def build_fixture_apps(folder: Path) -> Path:
    """The fixture apps, each built into ``<folder>/<app>/dist/<app>-<version>.mrbot``, as ``--apps`` wants them."""
    for app in e2e_sim.APPS:
        project = folder / app
        shutil.copytree(FIXTURE_APPS / app, project)
        build_mrbot(project, author_handle="convex-robotics")
    return folder


def tree(folder: Path) -> dict[str, str]:
    return {path.relative_to(folder).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(folder.rglob("*")) if path.is_file()}


def get(url: str) -> tuple[int, bytes]:
    """A plain GET to this computer, never through a proxy: ``(status, body)``."""
    parts = urllib.parse.urlsplit(url)
    conn = http.client.HTTPConnection(parts.hostname, parts.port, timeout=10)
    try:
        conn.request("GET", parts.path)
        resp = conn.getresponse()
        return resp.status, resp.read()
    finally:
        conn.close()


def run_script(*argv: str, child_home: Path) -> tuple[subprocess.CompletedProcess[str], str]:
    done = subprocess.run(
        [sys.executable, str(SCRIPT), *argv], cwd=REPO_ROOT, env=sandboxed_env(child_home), capture_output=True,
        text=True, timeout=FLOW_TIMEOUT_S, check=False,
    )
    return done, f"stdout:\n{done.stdout}\nstderr:\n{done.stderr[-6000:]}"


@pytest.mark.timeout(FLOW_TIMEOUT_S + 60)
def test_the_m4_flow_passes_on_the_simulated_pair(tmp_path: Path, child_home: Path) -> None:
    apps = build_fixture_apps(tmp_path / "apps")
    root = tmp_path / "root"
    done, report = run_script("--apps", str(apps), "--root", str(root), child_home=child_home)
    lines = done.stdout.splitlines()
    assert done.returncode == 0, report
    assert lines and all(line.startswith("PASS ") for line in lines), report
    for name in KEY_CHECKS:
        assert any(line.startswith(f"PASS {name}: ") for line in lines), f"no PASS line for {name!r}\n{report}"
    # The fixture copies the leader as it reads it, so the follower's driver cuts its first goals when the leader
    # starts far from it.
    paced = next(line for line in lines if line.startswith("PASS Teleop moves are paced: "))
    assert "the leader starting far from it" in paced, report
    for app in e2e_sim.APPS:
        assert any(line.startswith(f"PASS install {app}: ") for line in lines), report
        assert any(line.startswith(f"PASS environment for {app}: ") for line in lines), report
    assert f"all {len(lines)} checks passed" in done.stderr, report
    # Serve and every app ran in the scratch folder: its own HOME and MONOROBOT_HOME, never the real ones.
    assert (root / "home" / ".monorobot" / "runs" / "index.jsonl").is_file(), report
    assert (root / "logs" / "serve.log").is_file(), report
    assert not any(line.startswith(f"PASS {name}: ") for name in FULL_CHECKS for line in lines), report


@requires_sshsig      # the local catalog's packages are signed, and serve verifies them
@pytest.mark.timeout(FLOW_TIMEOUT_S + 60)
def test_the_full_flow_passes_on_a_local_catalog(tmp_path: Path, child_home: Path) -> None:
    apps = build_fixture_apps(tmp_path / "apps")
    before = tree(apps)
    root = tmp_path / "root"
    done, report = run_script("--full", "--apps", str(apps), "--root", str(root), child_home=child_home)
    lines = done.stdout.splitlines()
    failed = [line for line in lines if not line.startswith("PASS ")]
    # Serve runs with the fake encoder, so a clip is saved on every OS with no codec.
    assert done.returncode == 0 and lines and not failed, report
    expected = (*KEY_CHECKS, *FULL_CHECKS)
    for name in expected:
        assert any(line.startswith(f"PASS {name}: ") for line in lines), f"no PASS line for {name!r}\n{report}"
    # The local catalog comes first, before serve starts; shutdown stays the last check.
    assert lines[0].startswith("PASS the local catalog is set up: "), report
    assert lines[-1].startswith("PASS shutdown leaves no app process: "), report
    # Wave hello came from the local catalog with its sheet; the other apps from their files.
    installs = {line.partition(":")[0].removeprefix("PASS install "): line for line in lines
                if line.startswith("PASS install ")}
    assert set(installs) == set(e2e_sim.APPS), report
    assert "from the local catalog" in installs[e2e_sim.UPDATE_APP], report
    assert all("from the local catalog" not in installs[app] for app in e2e_sim.APPS if app != e2e_sim.UPDATE_APP)

    # The apps folder was only read: the packages were copied and signed in the scratch folder.
    assert tree(apps) == before, report
    home = root / "home" / ".monorobot"
    assert not (home / "credentials.json").exists(), report
    # Wave hello is gone, its data folder (made by its run) kept; the remix and the checked folder are in ~/robots.
    assert not (home / "apps" / e2e_sim.UPDATE_APP).exists() and (home / "data" / e2e_sim.UPDATE_APP).is_dir()
    assert sorted(p.name for p in (root / "home" / "robots").iterdir()) == ["publish-me", e2e_sim.REMIX_NAME]
    assert not (root / "home" / "robots" / "publish-me" / "dist").exists(), report
    assert len(list((root / "clips").glob("*.mp4"))) == 1, report


def test_a_scratch_folder_inside_the_real_home_is_refused_before_anything_starts(tmp_path: Path, capsys) -> None:
    inside = real_home() / ".monorobot-e2e-sim-refused"
    assert not inside.exists()
    assert e2e_sim.main(["--apps", str(tmp_path), "--root", str(inside)]) == 2
    assert not inside.exists()
    out = capsys.readouterr()
    assert out.out == ""
    assert "inside the real home" in out.err


def test_a_used_scratch_folder_is_refused_and_left_as_it_is(tmp_path: Path, capsys) -> None:
    root = tmp_path / "root"
    (root / "home" / ".monorobot").mkdir(parents=True)
    (root / "home" / ".monorobot" / "robots.json").write_text("{}", encoding="utf-8")
    assert e2e_sim.main(["--apps", str(tmp_path), "--root", str(root)]) == 2
    assert (root / "home" / ".monorobot" / "robots.json").read_text(encoding="utf-8") == "{}"
    assert sorted(p.name for p in root.iterdir()) == ["home"]
    assert "is not empty" in capsys.readouterr().err


def test_a_uv_cache_without_the_real_uv_is_refused(tmp_path: Path, capsys) -> None:
    root = tmp_path / "root"
    argv = ["--apps", str(tmp_path), "--root", str(root), "--uv-cache", str(tmp_path / "cache")]
    assert e2e_sim.main(argv) == 2
    assert not root.exists()
    assert "--real-uv only" in capsys.readouterr().err


def test_the_real_home_and_its_engine_home_are_refused(tmp_path: Path) -> None:
    for path in (real_home(), real_home() / ".monorobot", real_home() / "Documents" / "scratch"):
        with pytest.raises(e2e_sim.Refused, match="inside the real home"):
            e2e_sim.check_outside_real_home(tmp_path, path)
    e2e_sim.check_outside_real_home(tmp_path, tmp_path / "home", tmp_path / "home" / ".monorobot")


def test_serve_gets_the_scratch_homes_the_switches_and_no_token(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("GH_TOKEN", "gho_e2e_sim_leak")
    monkeypatch.setenv("HF_TOKEN", "hf_e2esimleak0000000000000")
    monkeypatch.setenv("MONOROBOT_GITHUB_TOKEN", "gho_e2e_sim_leak")
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example:3128")
    scratch = e2e_sim.Scratch(tmp_path)
    env = e2e_sim.environment(scratch, real_uv=False, uv_cache=None)
    assert env["HOME"] == str(tmp_path / "home")
    assert env["MONOROBOT_HOME"] == str(tmp_path / "home" / ".monorobot")
    assert env["MONOROBOT_SIM_ONLY"] == "1"
    assert env["MONOROBOT_FAKE_CAMERAS"] == "1"
    assert env["MONOROBOT_ENV_NO_ROBOT_EXTRAS"] == "1"
    assert env["MONOROBOT_ENGINE_SOURCE"] == str(REPO_ROOT)
    for name in ("GH_TOKEN", "HF_TOKEN", "MONOROBOT_GITHUB_TOKEN"):
        assert name not in env
    # Nothing leaves the machine: every web request and GitHub go to a closed local port.
    assert env["HTTPS_PROXY"] == env["HTTP_PROXY"] == e2e_sim.CLOSED_PORT_URL
    assert env["MONOROBOT_TEST_SEAMS"] == "1"
    assert all(env[name].startswith(e2e_sim.CLOSED_PORT_URL) for name in e2e_sim.GITHUB_URL_ENV)
    uv = Path(env["MONOROBOT_UV"])
    assert uv.is_file() and uv.is_relative_to(tmp_path)


def test_a_serve_that_is_not_sim_only_is_stopped_at_once(tmp_path: Path, monkeypatch, capsys) -> None:
    closed: list[bool] = []

    def start(self: e2e_sim.Serve, step: e2e_sim.Step) -> None:
        self.port, self.token = 1, "t"

    def call(self: e2e_sim.Serve, method: str, path: str, body: Any = None, **_kwargs: Any) -> tuple[int, Any]:
        assert (method, path) == ("GET", "/v0/health"), "nothing but health may be asked first"
        return 200, {"ok": True, "capabilities": ["robots", "runs"]}     # no "sim_only": true

    monkeypatch.setattr(e2e_sim.Serve, "start", start)
    monkeypatch.setattr(e2e_sim.Serve, "call", call)
    monkeypatch.setattr(e2e_sim.Serve, "close", lambda self, wait=20.0: closed.append(True))
    monkeypatch.setattr(e2e_sim.Flow, "run_all", lambda self: pytest.fail("a step ran"))
    assert e2e_sim.main(["--apps", str(tmp_path), "--root", str(tmp_path / "root")]) == 2
    assert closed == [True]
    out = capsys.readouterr()
    assert out.out == ""
    assert "not in sim-only mode" in out.err


@pytest.mark.parametrize(("health", "ok"), [
    ({"sim_only": True}, True),
    ({"sim_only": False}, False),
    ({"capabilities": ["catalog"]}, False),      # an engine from before robots: this script needs them
    ({"sim_only": "true"}, False),
    (None, False),
])
def test_only_a_health_answer_that_says_sim_only_passes(health: Any, ok: bool) -> None:
    assert e2e_sim.sim_only(health) is ok


def test_the_newest_package_of_an_app_is_installed(tmp_path: Path) -> None:
    dist = tmp_path / "teleop" / "dist"
    dist.mkdir(parents=True)
    for version in ("0.1.0", "0.10.0", "0.9.1", "0.11.0rc1"):
        (dist / f"teleop-{version}.mrbot").write_bytes(b"")
    (dist / "teleop-extra-0.99.0.mrbot").write_bytes(b"")    # another app's name: not a version
    assert e2e_sim.newest_package(tmp_path, "teleop") == dist / "teleop-0.10.0.mrbot"


def test_an_app_without_a_package_says_how_to_build_it(tmp_path: Path) -> None:
    (tmp_path / "replay").mkdir()
    with pytest.raises(e2e_sim.Fail, match=r"monorobot build .*replay"):
        e2e_sim.newest_package(tmp_path, "replay")


def test_a_timeout_names_the_macos_prompts_to_look_for(capsys) -> None:
    flow = e2e_sim.Flow.__new__(e2e_sim.Flow)
    flow.passed = flow.failed = 0
    flow.dirty = False

    def slow(step: e2e_sim.Step) -> str:
        step.until(lambda: False, "the camera", every=0.01)
        return "never"

    assert not flow.check("a camera step", 0.05, (e2e_sim.CAMERA_ACCESS,), slow)
    line = capsys.readouterr().out.strip()
    assert line.startswith("FAIL a camera step: the camera: no answer within 0.05 s.")
    assert e2e_sim.CAMERA_ACCESS in line
    assert flow.failed == 1 and flow.dirty


def test_full_is_off_unless_asked(tmp_path: Path) -> None:
    assert e2e_sim.parse(["--apps", str(tmp_path)]).full is False
    assert e2e_sim.parse(["--full", "--apps", str(tmp_path)]).full is True


@pytest.mark.parametrize(("version", "after"), [
    ("0.1.0", "0.1.1"),
    ("0.9.9", "0.9.10"),
    ("2", "3"),
    ("1.0.0rc1", "1.0.1"),       # past a pre-release too: a stable version sorts after it
    ("0.3.1+local", "0.3.2"),
])
def test_the_next_version_raises_the_last_number(version: str, after: str) -> None:
    from monorobot.store.catalog import version_sort_key

    assert e2e_sim.next_version(version) == after
    assert version_sort_key(after) > version_sort_key(version)


def test_with_the_real_uv_this_computer_is_never_reached_through_a_proxy(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MONOROBOT_UV", str(tmp_path / "uv"))
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example:3128")
    monkeypatch.setenv("NO_PROXY", "intranet.example")
    env = e2e_sim.environment(e2e_sim.Scratch(tmp_path), real_uv=True, uv_cache=None)
    assert env["HTTPS_PROXY"] == "http://proxy.example:3128"          # uv still reaches the package index
    assert env["NO_PROXY"] == env["no_proxy"] == "intranet.example,127.0.0.1,localhost"
    assert env["MONOROBOT_UV"] == str(tmp_path / "uv")


@requires_sshsig
def test_the_local_catalog_lists_signed_copies_and_releases_the_next_version_when_asked(tmp_path: Path) -> None:
    apps = build_fixture_apps(tmp_path / "apps")
    before = tree(apps)
    store = e2e_sim.LocalStore.build(tmp_path / "store", apps)
    assert tree(apps) == before                       # copies are signed: the apps folder is only read
    assert {name: (listed.key, listed.version) for name, listed in store.apps.items()} == {
        name: (f"{e2e_sim.ORG}/{name}", "0.1.0") for name in e2e_sim.APPS}
    assert store.next_version == "0.1.1"

    # Each copy's signature verifies with the run's own key, made in the store's folder.
    public = (tmp_path / "store" / "keys" / f"{e2e_sim.SIGNER}.pub").read_text(encoding="utf-8")
    for name in e2e_sim.APPS:
        package = tmp_path / "store" / "packages" / f"{name}-0.1.0.mrbot"
        verify_file(package, package.with_name(f"{package.name}.sig"), principal=e2e_sim.SIGNER,
                    public_keys=[public])

    store.start(tmp_path / "fakegh.log")
    try:
        env = store.serve_env()
        assert env["MONOROBOT_TEST_SEAMS"] == "1"
        assert not [name for name in env if name.startswith("MONOROBOT_CATALOG")]
        urls = [value for name, value in env.items() if name.endswith("_URL")]
        assert len(urls) == 4 and all(is_loopback_http(url) for url in urls), env
        catalog_url = f"{env['MONOROBOT_STORE_URL']}/v1/catalog"

        # Public and anonymous: the catalog, each app at 0.1.0 signed by the run's signer, and the signer's key.
        status, body = get(catalog_url)
        assert status == 200, body
        catalog = json.loads(body)
        assert sorted(catalog["apps"]) == sorted(f"{e2e_sim.ORG}/{name}" for name in e2e_sim.APPS)
        wave = catalog["apps"][store.apps[e2e_sim.UPDATE_APP].key]
        assert (wave["latest"], list(wave["versions"])) == ("0.1.0", ["0.1.0"])
        entry = wave["versions"]["0.1.0"]
        assert entry["signed_by"] == e2e_sim.SIGNER and "private" not in entry, entry
        assert entry["mrbot_url"].startswith(f"{env['MONOROBOT_GITHUB_WEB_URL']}/{e2e_sim.ORG}/"), entry
        status, keys = get(f"{env['MONOROBOT_GITHUB_WEB_URL']}/{e2e_sim.SIGNER}.keys")
        assert (status, keys.decode().strip()) == (200, public.strip())

        # Released when asked, as its maker's push would: then listed as the latest, with its notes.
        store.publish_update()
        catalog = json.loads(get(catalog_url)[1])
        wave = catalog["apps"][store.apps[e2e_sim.UPDATE_APP].key]
        assert wave["latest"] == "0.1.1" and wave["versions"]["0.1.1"]["notes"] == e2e_sim.UPDATE_NOTES, wave
        with pytest.raises(e2e_sim.Fail, match="would not release"):
            store.publish_update()                    # released once: nothing is staged any more
    finally:
        store.stop()
    assert "fakegh GET store /v1/catalog" in (tmp_path / "fakegh.log").read_text(encoding="utf-8")


@requires_sshsig
def test_without_wave_hellos_own_folder_the_local_catalog_says_what_it_needs(tmp_path: Path) -> None:
    apps = build_fixture_apps(tmp_path / "apps")
    (apps / e2e_sim.UPDATE_APP / "pyproject.toml").unlink()        # only its dist/ left
    with pytest.raises(e2e_sim.Fail, match="builds wave-hello's next version from its folder"):
        e2e_sim.LocalStore.build(tmp_path / "store", apps)


def test_a_codec_that_isnt_ready_fails_the_clip_check_with_the_reason() -> None:
    class Answers:
        """Serve as far as the clip check reads it: a running run, then 503 clips_unavailable."""

        def run(self, run_id: str) -> dict[str, Any]:
            return {"id": run_id, "state": "running", "running_at": 0, "cause": None}

        def call(self, method: str, path: str, body: Any = None, **_kwargs: Any) -> tuple[int, Any]:
            assert (method, path, body) == ("POST", "/v0/runs/r_0123456789ab/clip", {"seconds": e2e_sim.CLIP_SECONDS})
            return 503, {"error": {"code": "clips_unavailable", "info": {"reason": "missing"},
                                   "message": "Robot App Store is still getting its video codec."}}

    flow = e2e_sim.Flow.__new__(e2e_sim.Flow)
    flow.serve = Answers()  # type: ignore[assignment]
    with pytest.raises(e2e_sim.Fail, match=r"clips_unavailable \(missing\): the video codec isn't ready"):
        flow.clip_of(e2e_sim.Step(5.0), "r_0123456789ab")


READ_TOKEN = "gho_e2e_sim_read_only_0001"     # fakegh's read-only token for the signer
SIGNED_IN_CHECKS = (
    "serve starts in sim-only mode",
    "serve is signed in with the read-only token",
    "serve reads the store, signed in",
    "the account's apps",
    "the apps shared with the account",
    "a publish check of a fixture folder online",
    "serve shuts down",
    "the token is in no file of the scratch folder",
)


def _signed_in_store(root: Path, apps: Path) -> e2e_sim.LocalStore:
    """The local store of ``--full``, made to look like the real one: a read-only token for the signer, an app of the
    organization the store doesn't list, and another maker's app shared with it."""
    from tests.e2e.fakegh import GHState

    store = e2e_sim.LocalStore.build(root, apps)
    gh = GHState(root / "fakegh")
    gh.token(READ_TOKEN, e2e_sim.SIGNER, ("repo",), read_only=True)
    draft = gh.repo(e2e_sim.ORG, "draft-arm", private=True, topics=[e2e_sim.APP_TOPIC], description="Not listed yet.")
    meta = json.loads((draft / "repo.json").read_text(encoding="utf-8"))
    (draft / "repo.json").write_text(json.dumps({**meta, "pushed_at": "2026-10-22T09:00:00Z"}), encoding="utf-8")
    gh.release(e2e_sim.ORG, "draft-arm", "v0.2.0", {"draft-arm-0.2.0.mrbot": b"a package"}, author=e2e_sim.SIGNER)
    gh.repo(e2e_sim.ORG, "website", private=False, description="Not an app: no monorobot-app topic.")
    gh.user("other-maker")
    gh.repo("other-maker", "secret-arm", private=True, collaborators={e2e_sim.SIGNER: "read"},
            topics=[e2e_sim.APP_TOPIC], description="Shared privately.")
    return store


@requires_sshsig      # the local catalog's packages are signed
@pytest.mark.timeout(FLOW_TIMEOUT_S + 60)
def test_signed_in_checks_the_account_and_a_publish_with_the_token_in_serve_alone(
    tmp_path: Path, child_home: Path,
) -> None:
    store = _signed_in_store(tmp_path / "store", build_fixture_apps(tmp_path / "apps"))
    store.start(tmp_path / "fakegh.log")
    root = tmp_path / "root"
    try:
        env = sandboxed_env(child_home, **store.serve_env(), **{e2e_sim.TOKEN_ENV: READ_TOKEN},
                            **dict.fromkeys(e2e_sim.PROXY_ENV, e2e_sim.CLOSED_PORT_URL))
        done = subprocess.run(
            [sys.executable, str(SCRIPT), "--signed-in", "--root", str(root)], cwd=REPO_ROOT, env=env,
            capture_output=True, text=True, timeout=FLOW_TIMEOUT_S, check=False,
        )
        calls = list(store.server.server.calls)
    finally:
        store.stop()
    report = f"stdout:\n{done.stdout}\nstderr:\n{done.stderr[-6000:]}"
    lines = done.stdout.splitlines()
    assert done.returncode == 0, report
    assert [line.partition(":")[0] for line in lines] == [f"PASS {name}" for name in SIGNED_IN_CHECKS], report
    said = {line.partition(":")[0].removeprefix("PASS "): line.partition(": ")[2] for line in lines}
    assert said["serve is signed in with the read-only token"].startswith(f"{e2e_sim.SIGNER}, source env"), report
    assert said["serve reads the store, signed in"].startswith("4 apps, read from the store without the token"), (
        report)
    # Newest push first: the unlisted app of the organization; the repo without the app topic is left out.
    apps = said["the account's apps"]
    assert apps.startswith("5, 4 of them listed in the store: convex-robotics/draft-arm, "), report
    assert "website" not in apps, report
    assert said["the apps shared with the account"] == "1, 0 of them listed in the store: other-maker/secret-arm"
    assert said["a publish check of a fixture folder online"].startswith(
        f"convex-robotics/publish-me 0.1.0 as {e2e_sim.SIGNER}: online ok "), report

    # The token: in serve's environment alone, so in no line, no file of the scratch folder, no saved sign-in.
    assert READ_TOKEN not in done.stdout + done.stderr
    assert e2e_sim.files_holding(root, (READ_TOKEN,))[0] == []
    assert not (root / "home" / ".monorobot" / "credentials.json").exists()
    # fakegh saw it, as the signer, and nothing was made: every call read, but the store's sign-in and sign-out
    # (the check asks the store about the organization).
    assert any(call["auth"] == e2e_sim.SIGNER for call in calls if call["area"] == "api"), calls
    assert [call for call in calls if call["method"] not in ("GET", "HEAD")
            and not (call["area"] == "store" and call["path"].startswith("/v1/auth/"))] == []
    assert not (root / "home" / "robots" / "publish-me" / "dist").exists()


def test_signed_in_without_the_token_says_by_hand_only_and_makes_nothing(
    tmp_path: Path, monkeypatch, capsys,
) -> None:
    monkeypatch.delenv(e2e_sim.TOKEN_ENV, raising=False)
    root = tmp_path / "root"
    assert e2e_sim.main(["--signed-in", "--root", str(root)]) == 2
    assert not root.exists()
    out = capsys.readouterr()
    assert out.out == ""
    assert "by hand only" in out.err and e2e_sim.TOKEN_ENV in out.err and "gh auth token" in out.err


@pytest.mark.parametrize("token", ["   ", "gho_a b", "gho_a\nb"])
def test_a_token_that_cant_be_one_is_refused(token: str) -> None:
    with pytest.raises(e2e_sim.Refused):
        e2e_sim.read_only_token({e2e_sim.TOKEN_ENV: token})
    assert e2e_sim.read_only_token({e2e_sim.TOKEN_ENV: " gho_ok_123 \n"}) == "gho_ok_123"


@pytest.mark.parametrize(("argv", "said"), [
    (["--signed-in", "--full"], "leave out --full"),
    (["--signed-in", "--apps", "apps"], "leave out --apps"),
    (["--signed-in", "--real-uv"], "leave out --real-uv"),
    (["--signed-in", "--uv-cache", "cache"], "leave out --uv-cache"),
    ([], "--apps is needed"),                     # every other flow runs the starter apps
])
def test_signed_in_runs_alone_and_every_other_flow_needs_apps(argv: list[str], said: str, capsys) -> None:
    with pytest.raises(SystemExit) as exited:
        e2e_sim.parse(argv)
    assert exited.value.code == 2
    assert said in capsys.readouterr().err
    options = e2e_sim.parse(["--signed-in"])
    assert (options.signed_in, options.apps, options.full) == (True, None, False)


def test_signed_in_takes_every_github_and_store_address_of_a_local_fake_or_none() -> None:
    local = {name: f"http://127.0.0.1:4100/{name.split('_')[2].lower()}" for name in e2e_sim.GITHUB_URL_ENV}
    local["MONOROBOT_STORE_URL"] = "http://127.0.0.1:4100/store"
    assert e2e_sim.github_seams({}) == {}                 # no seams: the real GitHub and store
    assert e2e_sim.github_seams(local) == {"MONOROBOT_TEST_SEAMS": "1", **local}
    with pytest.raises(e2e_sim.Refused, match="or none of these"):
        e2e_sim.github_seams({"MONOROBOT_GITHUB_API_URL": local["MONOROBOT_GITHUB_API_URL"]})
    with pytest.raises(e2e_sim.Refused, match="or none of these"):
        e2e_sim.github_seams({"MONOROBOT_STORE_URL": local["MONOROBOT_STORE_URL"]})
    with pytest.raises(e2e_sim.Refused, match="MONOROBOT_GITHUB_API_URL must be"):
        e2e_sim.github_seams({**local, "MONOROBOT_GITHUB_API_URL": "https://api.github.com"})
    with pytest.raises(e2e_sim.Refused, match="MONOROBOT_STORE_URL must be"):
        e2e_sim.github_seams({**local, "MONOROBOT_STORE_URL": "https://store-api.convexrobotics.ai"})


def test_signed_in_serve_reaches_github_and_only_serve_gets_the_token(tmp_path: Path, monkeypatch) -> None:
    for name in e2e_sim.SEAM_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(e2e_sim.TOKEN_ENV, READ_TOKEN)
    monkeypatch.setenv("MONOROBOT_GITHUB_TOKEN", "gho_not_this_one")
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example:3128")
    scratch = e2e_sim.Scratch(tmp_path)
    env = e2e_sim.environment(scratch, real_uv=False, uv_cache=None, signed_in=True)
    # GitHub itself: no address of a fake, no closed port for it; the caller's proxy carries serve there.
    assert not set(e2e_sim.SEAM_ENV) & set(env) and "MONOROBOT_TEST_SEAMS" not in env
    assert env["HTTPS_PROXY"] == "http://proxy.example:3128"
    assert "127.0.0.1,localhost" in env["NO_PROXY"]
    assert env["MONOROBOT_SIM_ONLY"] == "1" and env["HOME"] == str(tmp_path / "home")
    assert READ_TOKEN not in env.values() and "gho_not_this_one" not in env.values()

    started: list[dict[str, str]] = []

    def popen(*_args: Any, env: dict[str, str], **_kwargs: Any) -> None:
        started.append(env)
        raise OSError("not started here")

    monkeypatch.setattr(e2e_sim.subprocess, "Popen", popen)
    serve = e2e_sim.Serve(scratch, env, secret_env={e2e_sim.SERVE_TOKEN_ENV: READ_TOKEN})
    with pytest.raises(OSError, match="not started here"):
        serve.start(e2e_sim.Step(5.0))
    assert started[0]["MONOROBOT_GITHUB_TOKEN"] == READ_TOKEN        # serve's own environment
    assert READ_TOKEN not in serve.env.values()                       # what the script's own commands get


def test_signed_in_runs_in_a_temp_folder_only(tmp_path: Path) -> None:
    e2e_sim.check_in_temp(tmp_path / "root")
    for outside in (Path("/opt/e2e-sim-scratch"), Path(tempfile.gettempdir())):
        with pytest.raises(e2e_sim.Refused, match="is not in a temp folder"):
            e2e_sim.check_in_temp(outside)


def test_serve_never_gets_a_home_outside_the_scratch_folder(tmp_path: Path) -> None:
    scratch = e2e_sim.Scratch(tmp_path / "root")
    e2e_sim.check_in_scratch(scratch, {"HOME": str(scratch.home), "MONOROBOT_HOME": str(scratch.engine_home)})
    with pytest.raises(e2e_sim.Refused, match="MONOROBOT_HOME"):
        e2e_sim.check_in_scratch(scratch, {"HOME": str(scratch.home), "MONOROBOT_HOME": str(tmp_path / ".monorobot")})


def test_no_line_shows_the_token(capsys) -> None:
    flow = e2e_sim.Flow.__new__(e2e_sim.Flow)
    flow.passed = flow.failed = 0
    flow.dirty = False
    flow.secrets = (READ_TOKEN,)

    def refused(_step: e2e_sim.Step) -> str:
        raise e2e_sim.Fail(f"answered {READ_TOKEN}")

    assert flow.check("a check", 5.0, (e2e_sim.NO_PROMPT,), lambda step: f"saw {READ_TOKEN}")
    flow.dirty = False                      # no robots to put back
    assert not flow.check("another", 5.0, (e2e_sim.NO_PROMPT,), refused)
    out = capsys.readouterr().out
    assert READ_TOKEN not in out
    assert out.splitlines() == ["PASS a check: saw [token]", "FAIL another: answered [token]"]


def test_the_files_that_hold_a_token_are_found_and_links_are_not_followed(tmp_path: Path) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_text(f"token={READ_TOKEN}\n", encoding="utf-8")
    root = tmp_path / "root"
    (root / "logs").mkdir(parents=True)
    (root / "logs" / "serve.log").write_text(f"oops {READ_TOKEN}\n", encoding="utf-8")
    (root / "logs" / "clean.log").write_text("nothing here\n", encoding="utf-8")
    (root / "link.txt").symlink_to(outside)
    assert e2e_sim.files_holding(root, (READ_TOKEN,)) == ([root / "logs" / "serve.log"], 2)


class _AccountAnswers:
    """Serve as far as the account apps check reads it."""

    def __init__(self, apps: list[dict[str, Any]]) -> None:
        self.apps = apps

    def ok(self, method: str, path: str, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
        assert method == "GET" and path in ("/v0/account/apps", "/v0/account/shared")
        return {"apps": self.apps}


def _account_app(app_id: str, *, pushed_at: int | None, shared_by: str | None = None, **changes: Any) -> dict[str, Any]:
    owner = app_id.split("/")[0]
    return {"id": app_id, "owner": owner, "repo": f"https://github.com/{app_id}", "private": True, "description": "",
            "latest_version": "0.1.0", "robots": [], "listed": False, "shared_by": shared_by, "installed": None,
            "pushed_at": pushed_at, **changes}


@pytest.mark.parametrize(("shared", "apps", "fails"), [
    (False, [_account_app("acme/a", pushed_at=2), _account_app("acme/b", pushed_at=None)], None),
    (False, [_account_app("acme/a", pushed_at=1), _account_app("acme/b", pushed_at=2)], "newest push first"),
    (False, [_account_app("acme/a", pushed_at=1), _account_app("ACME/A", pushed_at=1)], "lists an app twice"),
    (False, [{**_account_app("acme/a", pushed_at=1), "extra": 1}], "with the fields"),
    (False, [_account_app("acme/a", pushed_at=1, shared_by="acme")], "names who shared it"),
    (True, [_account_app("acme/a", pushed_at=1, shared_by="acme")], None),
    (True, [_account_app("acme/a", pushed_at=1, shared_by="someone")], "names its owner in shared_by"),
    (True, [_account_app("acme/a", pushed_at=1, shared_by="acme", private=False)], "is private"),
])
def test_the_account_apps_check_holds_each_app_to_the_contract(
    shared: bool, apps: list[dict[str, Any]], fails: str | None,
) -> None:
    flow = e2e_sim.Flow.__new__(e2e_sim.Flow)
    flow.serve = _AccountAnswers(apps)  # type: ignore[assignment]
    if fails is None:
        assert flow.account_apps(e2e_sim.Step(5.0), shared=shared).startswith(f"{len(apps)}, 0 of them listed")
    else:
        with pytest.raises(e2e_sim.Fail, match=fails):
            flow.account_apps(e2e_sim.Step(5.0), shared=shared)

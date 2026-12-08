"""Test switches (``monorobot/switches.py``): the sim-only interlock, the other switches and the GitHub test seam."""

from __future__ import annotations

import logging
import os
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from monorobot import switches
from monorobot.serve import api
from monorobot.serve.runtime import switch_notes
from monorobot.store import endpoints
from monorobot.store.github import GitHubClient

REPO_ROOT = Path(__file__).resolve().parents[2]
SwitchEnv = Callable[..., None]

API = "MONOROBOT_GITHUB_API_URL"
WEB = "MONOROBOT_GITHUB_WEB_URL"
UPLOAD = "MONOROBOT_GITHUB_UPLOAD_URL"
FAKE = "http://127.0.0.1:5001"


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == "monorobot.switches" and r.levelno == logging.WARNING]


def test_the_interlock_is_on_for_every_test_and_every_child_it_starts() -> None:
    assert os.environ["MONOROBOT_SIM_ONLY"] == "1"
    assert switches.sim_only() is True
    code = "from monorobot import switches; print(switches.sim_only(), switches.test_seams())"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=REPO_ROOT,
                         timeout=60)
    assert out.stdout.split() == ["True", "False"]


def test_every_other_switch_starts_off() -> None:
    assert [name for name in switches.ALL_VARS if name in os.environ] == ["MONOROBOT_SIM_ONLY"]
    assert switches.usb_watch_enabled() is False      # sim only
    assert switches.fake_cameras() == 0
    assert switches.env_no_robot_extras() is False
    assert switches.test_seams() is False
    assert switches.github_endpoints() == switches.GITHUB


def test_test_seams_is_not_collected_as_a_test() -> None:
    assert switches.test_seams.__test__ is False   # type: ignore[attr-defined]


@pytest.mark.parametrize(("value", "on"), [
    (None, False), ("", False), ("  ", False),
    ("1", True), ("true", True), ("YES", True), (" on ", True),
    ("0", False), ("false", False), ("No", False), ("off", False),
])
def test_sim_only(switch_env: SwitchEnv, caplog: pytest.LogCaptureFixture, value: str | None, on: bool) -> None:
    switch_env(MONOROBOT_SIM_ONLY=value)
    assert switches.sim_only() is on
    assert _warnings(caplog) == []


def test_an_unclear_sim_only_reads_as_on(switch_env: SwitchEnv, caplog: pytest.LogCaptureFixture) -> None:
    switch_env(MONOROBOT_SIM_ONLY="sim")
    assert switches.sim_only() is True
    assert switches.usb_watch_enabled() is False
    assert _warnings(caplog) == ["MONOROBOT_SIM_ONLY is neither 1 nor 0; reading it as 1"]


@pytest.mark.parametrize(("sim_only", "usb_watch", "enabled"), [
    (None, None, True),
    (None, "1", True),
    (None, "0", False),
    (None, "off", False),
    ("1", None, False),       # the interlock turns the watcher off whatever USB_WATCH says
    ("1", "1", False),
    ("0", "1", True),
])
def test_usb_watch(switch_env: SwitchEnv, sim_only: str | None, usb_watch: str | None, enabled: bool) -> None:
    switch_env(MONOROBOT_SIM_ONLY=sim_only, MONOROBOT_USB_WATCH=usb_watch)
    assert switches.usb_watch_enabled() is enabled


def test_an_unclear_usb_watch_reads_as_off(switch_env: SwitchEnv, caplog: pytest.LogCaptureFixture) -> None:
    switch_env(MONOROBOT_SIM_ONLY=None, MONOROBOT_USB_WATCH="later")
    assert switches.usb_watch_enabled() is False
    assert _warnings(caplog) == ["MONOROBOT_USB_WATCH is neither 1 nor 0; reading it as 0"]


@pytest.mark.parametrize(("value", "count", "warning"), [
    (None, 0, None),
    ("", 0, None),
    ("0", 0, None),
    ("1", 1, None),
    (" 3 ", 3, None),
    ("8", 8, None),
    ("9", 8, "MONOROBOT_FAKE_CAMERAS is above 8; reading it as 8"),
    ("-1", 0, "MONOROBOT_FAKE_CAMERAS is below 0; reading it as 0"),
    ("two", 0, "MONOROBOT_FAKE_CAMERAS is not a number; reading it as 0"),
])
def test_fake_cameras(switch_env: SwitchEnv, caplog: pytest.LogCaptureFixture, value: str | None, count: int,
                      warning: str | None) -> None:
    switch_env(MONOROBOT_FAKE_CAMERAS=value)
    assert switches.fake_cameras() == count
    assert _warnings(caplog) == ([warning] if warning else [])


@pytest.mark.parametrize(("value", "on"), [(None, False), ("0", False), ("1", True), ("true", True)])
def test_env_no_robot_extras(switch_env: SwitchEnv, value: str | None, on: bool) -> None:
    switch_env(MONOROBOT_ENV_NO_ROBOT_EXTRAS=value)
    assert switches.env_no_robot_extras() is on


@pytest.mark.parametrize(("value", "on"), [(None, False), ("0", False), ("1", True), ("on", True)])
def test_test_seams(switch_env: SwitchEnv, value: str | None, on: bool) -> None:
    switch_env(MONOROBOT_TEST_SEAMS=value)
    assert switches.test_seams() is on


@pytest.mark.parametrize("name", ["MONOROBOT_TEST_SEAMS", "MONOROBOT_ENV_NO_ROBOT_EXTRAS"])
def test_an_unclear_value_reads_as_off(switch_env: SwitchEnv, caplog: pytest.LogCaptureFixture, name: str) -> None:
    switch_env(**{name: "maybe"})
    assert switches.test_seams() is False and switches.env_no_robot_extras() is False
    assert _warnings(caplog) == [f"{name} is neither 1 nor 0; reading it as 0"]


def test_values_are_read_once_per_process(switch_env: SwitchEnv, monkeypatch: pytest.MonkeyPatch,
                                          caplog: pytest.LogCaptureFixture) -> None:
    switch_env(MONOROBOT_SIM_ONLY="1", MONOROBOT_FAKE_CAMERAS="2", MONOROBOT_TEST_SEAMS="1", **{API: "https://x.example"})
    assert switches.sim_only() is True and switches.fake_cameras() == 2
    monkeypatch.setenv("MONOROBOT_SIM_ONLY", "0")
    monkeypatch.setenv("MONOROBOT_FAKE_CAMERAS", "5")
    assert switches.sim_only() is True and switches.fake_cameras() == 2   # a running engine never flips
    switches.github_endpoints()
    switches.github_endpoints()
    assert _warnings(caplog) == [f"ignoring {API}: only a loopback test server is allowed"]   # once
    switches.reset()
    assert switches.sim_only() is False and switches.fake_cameras() == 5


def test_overrides_are_ignored_without_the_test_seams(switch_env: SwitchEnv, caplog: pytest.LogCaptureFixture) -> None:
    switch_env(**{API: f"{FAKE}/api", WEB: f"{FAKE}/web", UPLOAD: f"{FAKE}/uploads"})
    assert switches.github_endpoints() == switches.GITHUB
    assert switches.github_overridden() is False
    assert endpoints.api_base() == "https://api.github.com"
    assert GitHubClient("tok").web_base == "https://github.com"
    assert _warnings(caplog) == [
        f"ignoring {name}: it counts only with MONOROBOT_TEST_SEAMS=1" for name in (API, WEB, UPLOAD)
    ]


@pytest.mark.parametrize("value", [
    "https://127.0.0.1:5001",            # https: a test server has no certificate
    "https://api.github.example",
    "http://10.0.0.7:5001",              # not loopback
    "http://example.com:5001",
    "http://127.0.0.1",                  # no port
    "http://localhost/api",
    "http://127.0.0.1:0",
    "http://127.0.0.1:99999",
    "http://user:pass@127.0.0.1:5001",
])
def test_overrides_are_ignored_unless_plain_http_on_loopback_with_a_port(
    switch_env: SwitchEnv, caplog: pytest.LogCaptureFixture, value: str,
) -> None:
    switch_env(MONOROBOT_TEST_SEAMS="1", **{API: value})
    assert switches.github_endpoints().api == "https://api.github.com"
    assert _warnings(caplog) == [f"ignoring {API}: only a loopback test server is allowed"]
    assert "pass" not in caplog.text


def test_overrides_are_honoured_with_the_test_seams(switch_env: SwitchEnv, caplog: pytest.LogCaptureFixture) -> None:
    switch_env(MONOROBOT_TEST_SEAMS="1",
               **{API: f"{FAKE}/api/", WEB: "http://localhost:5001/web", UPLOAD: FAKE})
    assert switches.github_endpoints() == switches.Endpoints(
        api=f"{FAKE}/api", web="http://localhost:5001/web", upload=FAKE,
    )
    assert switches.github_overridden() is True
    assert (endpoints.api_base(), endpoints.web_base(), endpoints.upload_base()) == (
        f"{FAKE}/api", "http://localhost:5001/web", FAKE,
    )
    assert _warnings(caplog) == []


def test_one_override_leaves_the_others_on_github(switch_env: SwitchEnv) -> None:
    switch_env(MONOROBOT_TEST_SEAMS="1", **{API: FAKE})
    assert switches.github_endpoints() == switches.Endpoints(
        api=FAKE, web="https://github.com", upload="https://uploads.github.com",
    )


@pytest.mark.parametrize(("value", "on"), [(None, False), ("1", True), ("0", False), ("maybe", False)])
def test_fake_encoder(switch_env: SwitchEnv, value: str | None, on: bool) -> None:
    switch_env(MONOROBOT_FAKE_ENCODER=value)
    assert switches.fake_encoder() is on


def test_the_codec_library_is_read_as_an_absolute_path(switch_env: SwitchEnv, tmp_path: Path,
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    switch_env(MONOROBOT_OPENH264=None)
    assert switches.openh264_library() is None
    monkeypatch.chdir(tmp_path)
    switch_env(MONOROBOT_OPENH264="lib/libopenh264.so")
    assert switches.openh264_library() == os.path.join(os.getcwd(), "lib", "libopenh264.so")
    switch_env(MONOROBOT_OPENH264="~/libopenh264.dylib")
    assert switches.openh264_library() == str(Path.home() / "libopenh264.dylib")


@pytest.mark.parametrize(("value", "seconds", "test_times"), [
    (None, None, False), ("", None, False), ("20", 20, True), (" 7 ", 7, True), ("0", None, False),
    ("-5", None, False), ("1.5", None, False), ("soon", None, False), (str(10 * 86_400 + 1), None, False),
])
def test_the_recording_times_take_whole_seconds_and_else_keep_their_defaults(
    switch_env: SwitchEnv, value: str | None, seconds: int | None, test_times: bool,
) -> None:
    """With either time set, the sweeper looks every 5 s."""
    switch_env(MONOROBOT_RECORDING_CAP_S=value)
    assert switches.recording_cap_s() == (seconds or 1800)
    assert switches.recording_keep_s() == 86_400
    assert switches.recording_test_times() is test_times
    switch_env(MONOROBOT_RECORDING_CAP_S=None, MONOROBOT_RECORDING_KEEP_S=value)
    assert switches.recording_keep_s() == (seconds or 86_400)
    assert switches.recording_cap_s() == 1800
    assert switches.recording_test_times() is test_times


def test_the_codec_seam_counts_only_with_the_test_seams_and_only_on_loopback(
    switch_env: SwitchEnv, caplog: pytest.LogCaptureFixture,
) -> None:
    switch_env(MONOROBOT_OPENH264_URL=f"{FAKE}/codec")
    with caplog.at_level(logging.WARNING, logger="monorobot.switches"):
        assert switches.openh264_url() is None
    assert "MONOROBOT_TEST_SEAMS=1" in caplog.text
    switch_env(MONOROBOT_TEST_SEAMS="1")
    assert switches.openh264_url() == f"{FAKE}/codec/"
    switch_env(MONOROBOT_OPENH264_URL="https://codec.example/")
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="monorobot.switches"):
        assert switches.openh264_url() is None
    assert "only a loopback test server" in caplog.text


def test_the_codec_seam_never_reaches_a_child(switch_env: SwitchEnv) -> None:
    from monorobot import proc

    env = proc.child_env(environ={"MONOROBOT_OPENH264_URL": f"{FAKE}/", "MONOROBOT_FAKE_ENCODER": "1",
                                  "MONOROBOT_OPENH264": "/x/lib.so"})
    assert env.get("MONOROBOT_FAKE_ENCODER") == "1" and env.get("MONOROBOT_OPENH264") == "/x/lib.so"
    assert "MONOROBOT_OPENH264_URL" not in env


DOC_FOLDERS = ("monorobot", "tests", "scripts", "examples", "docs")


@pytest.mark.source_tree
def test_every_doc_that_names_an_override_says_it_needs_the_test_seams() -> None:
    """Without the test seams the engine ignores the overrides and talks to the real GitHub."""
    docs = [REPO_ROOT / "README.md", *(p for d in DOC_FOLDERS for p in sorted((REPO_ROOT / d).rglob("*.md")))]
    missing, seen = [], 0
    for path in docs:
        if not path.is_file():
            continue
        for block in re.split(r"\n\s*\n|\n(?=\|)", path.read_text(encoding="utf-8")):
            if any(name in block for name in switches.GITHUB_URL_VARS):
                seen += 1
                if switches.TEST_SEAMS_ENV not in block:
                    missing.append(f"{path.relative_to(REPO_ROOT)}: {block.strip()[:120]}")
    assert seen >= 2   # the serve README's table row and the e2e README's paragraph at least
    assert not missing, "say the overrides count only with MONOROBOT_TEST_SEAMS=1:\n" + "\n".join(missing)


# The GitHub hosts are written in switches.py only; every store call goes through it.
HOSTS = ("api.github.com", "uploads.github.com", "raw.githubusercontent.com", "github.com/login")
SWITCH = (r"(?:SIM_ONLY|USB_WATCH|FAKE_CAMERAS|ENV_NO_ROBOT_EXTRAS|TEST_SEAMS|GITHUB_(?:API|WEB|UPLOAD)_URL"
          r"|FAKE_ENCODER|OPENH264(?:_URL)?)")
NAMES = rf"MONOROBOT_{SWITCH}"
CONSTANTS = rf"(?:{SWITCH}|API|WEB|UPLOAD)_ENV"
ENV_READ = re.compile(
    rf"""(?:os\.environ\.get|os\.getenv|os\.environ\.pop|os\.environ\[)\(?\s*(?:["']{NAMES}["']|[\w.]*{CONSTANTS}\b)"""
)


def _package_sources() -> list[Path]:
    return sorted(p for p in (REPO_ROOT / "monorobot").rglob("*.py") if "__pycache__" not in p.parts)


def test_github_hosts_are_written_only_in_switches() -> None:
    found = []
    for path in _package_sources():
        if path == REPO_ROOT / "monorobot" / "switches.py":
            continue
        text = path.read_text(encoding="utf-8")
        found += [f"{path.relative_to(REPO_ROOT)}: {host}" for host in HOSTS if host in text]
    assert found == []


def test_switches_are_read_only_in_switches() -> None:
    found = []
    for path in _package_sources():
        if path == REPO_ROOT / "monorobot" / "switches.py":
            continue
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if ENV_READ.search(line):
                found.append(f"{path.relative_to(REPO_ROOT)}:{n}: {line.strip()}")
    assert found == []


@pytest.mark.parametrize("line", [
    'os.environ.get("MONOROBOT_SIM_ONLY")',
    "os.getenv('MONOROBOT_TEST_SEAMS', '')",
    'os.environ["MONOROBOT_GITHUB_API_URL"]',
    "os.environ.get(switches.SIM_ONLY_ENV)",
    "os.environ.get(API_ENV)",
])
def test_the_read_check_finds_a_read(line: str) -> None:
    assert ENV_READ.search(line)


@pytest.mark.parametrize(("env", "notes"), [
    ({"MONOROBOT_SIM_ONLY": None}, []),
    ({}, ["sim only: no serial port is opened"]),
    ({"MONOROBOT_SIM_ONLY": None, "MONOROBOT_TEST_SEAMS": "1"},
     ["test seams on: GitHub calls go to https://api.github.com"]),
    ({"MONOROBOT_TEST_SEAMS": "1", API: f"{FAKE}/api"},
     [f"test seams on: GitHub calls go to {FAKE}/api", "sim only: no serial port is opened"]),
    ({API: f"{FAKE}/api"}, ["sim only: no serial port is opened"]),   # no seams: the override is ignored
    ({"MONOROBOT_FAKE_ENCODER": "1"}, ["sim only: no serial port is opened",
                                       "fake encoder: every video is a gray H.264 stream, and no codec is downloaded"]),
    ({"MONOROBOT_SIM_ONLY": None, "MONOROBOT_OPENH264": "/x/lib.so"},
     ["video codec from MONOROBOT_OPENH264: /x/lib.so, nothing downloaded"]),
    ({"MONOROBOT_SIM_ONLY": None, "MONOROBOT_TEST_SEAMS": "1", "MONOROBOT_OPENH264_URL": f"{FAKE}/c"},
     ["test seams on: GitHub calls go to https://api.github.com",
      f"test seams on: the video codec is downloaded from {FAKE}/c/"]),
    ({"MONOROBOT_SIM_ONLY": None, "MONOROBOT_RECORDING_KEEP_S": "60"},
     ["recording times for tests: a 1800 s cap, kept 60 s after a run, the sweeper every 5 s"]),
])
def test_serve_says_at_start_which_switches_are_on(switch_env: SwitchEnv, env: dict[str, str | None],
                                                   notes: list[str]) -> None:
    switch_env(**env)
    assert switch_notes() == notes


def test_health_says_sim_only(switch_env: SwitchEnv) -> None:
    payload = api.health(boot="b00710ad00000000", capabilities=("catalog",))
    assert payload["sim_only"] is True
    keys = list(payload)
    assert keys.index("uv") + 1 == keys.index("sim_only") == keys.index("shell_key") - 1
    assert keys.index("shell_key") + 1 == keys.index("capabilities")
    switch_env(MONOROBOT_SIM_ONLY=None)
    assert api.health(boot="b00710ad00000000")["sim_only"] is False
    switch_env(MONOROBOT_SIM_ONLY="0")
    assert api.health(boot="b00710ad00000000")["sim_only"] is False

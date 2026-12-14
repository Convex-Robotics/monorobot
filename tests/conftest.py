"""Shared pytest fixtures, command-line options and the ``--skip-passed`` plugin.

Hardware tests need a physical robot: ``uv run pytest tests/hardware/ --robot i2rt_yam_pro_follower``.
"""

import hashlib
import importlib
import json
import os
from pathlib import Path

import pytest

from tests import cv2_guard
from tests.sandbox import real_ssh_listing

_PASSED_CACHE_FILE = Path(".pytest_cache") / "go2_passed.json"

# The pinned OpenH264 library as the run was started: every test starts without MONOROBOT_OPENH264
# (``_test_switches``), and the ``openh264_library`` fixture sets it back.
_OPENH264_FILE = os.environ.get("MONOROBOT_OPENH264") or None
_REQUIRE_OPENH264 = os.environ.get("RAS_REQUIRE_OPENH264") == "1"
NO_OPENH264 = "no OpenH264 library: set MONOROBOT_OPENH264 to the pinned file to run the real-encoder tests"


def _detect_go2_interface() -> str:
    """The network interface on the Go2 subnet (192.168.123.x); 'eth0' if none is found or not on Linux."""
    try:
        import array
        import fcntl
        import socket
        import struct
        import sys

        # SIOCGIFCONF lists interfaces on Linux without extra dependencies.
        if sys.platform != "linux":
            return "eth0"

        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        buf = array.array("B", b"\0" * 4096)
        ifconf = struct.pack("iL", len(buf), buf.buffer_info()[0])
        result = fcntl.ioctl(sock.fileno(), 0x8912, ifconf)  # SIOCGIFCONF
        size = struct.unpack("iL", result)[0]

        offset = 0
        while offset < size:
            name = buf[offset : offset + 16].tobytes().split(b"\0", 1)[0].decode()
            ip_bytes = buf[offset + 20 : offset + 24]
            ip_addr = ".".join(str(b) for b in ip_bytes)
            if ip_addr.startswith("192.168.123."):
                sock.close()
                return name
            offset += 40  # struct ifreq is 40 bytes on Linux

        sock.close()
    except Exception:
        pass
    return "eth0"


def pytest_addoption(parser):
    parser.addoption("--robot", action="store", default="", help="Physical robot name for hardware tests")
    parser.addoption(
        "--interface",
        action="store",
        default="",
        help="Network interface for robot connection (e.g. eth0, enp4s0). Auto-detected if omitted.",
    )
    parser.addoption(
        "--skip-passed",
        action="store_true",
        default=False,
        help=(
            "Skip tests that have already passed in a previous run, "
            "as long as their source file hasn't changed. Cache file: "
            f"{_PASSED_CACHE_FILE}"
        ),
    )
    parser.addoption(
        "--reset-passed",
        action="store_true",
        default=False,
        help="Clear the --skip-passed cache before running.",
    )


# --skip-passed maps each passed test's nodeid to the SHA-1 of its file; editing the file re-runs its tests.

def _file_fingerprint(path: Path) -> str:
    try:
        return hashlib.sha1(path.read_bytes()).hexdigest()
    except OSError:
        return ""


def _load_passed_cache() -> dict:
    if not _PASSED_CACHE_FILE.exists():
        return {}
    try:
        return json.loads(_PASSED_CACHE_FILE.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def _save_passed_cache(cache: dict) -> None:
    _PASSED_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    _PASSED_CACHE_FILE.write_text(json.dumps(cache, indent=2, sort_keys=True))


# MONOROBOT_TEST_COMPILED=1 runs the tests against the installed compiled engine wheel, from a copy of the repository
# without monorobot/. Tests marked source_tree are skipped.
COMPILED = os.environ.get("MONOROBOT_TEST_COMPILED") == "1"
SOURCE_TREE_SKIP = "reads the engine's source files: runs against a checkout only, not the compiled wheel"
_COMPILED_SAMPLE = ("monorobot", "monorobot.cli.main", "monorobot.hal.proxy", "monorobot.hal.subprocess_entry",
                    "monorobot.sdk.app", "monorobot.serve.api", "monorobot.video.encode")


def compiled_engine_problems(root: Path) -> list[str]:
    """Why the engine these tests import is not the installed compiled one (empty when it is)."""
    import importlib.machinery
    import sysconfig

    site = {os.path.realpath(sysconfig.get_paths()[k]) for k in ("purelib", "platlib")}
    problems = []
    if (root / "monorobot").exists():
        problems.append(f"{root} holds a monorobot folder: run from a copy without it")
    for name in _COMPILED_SAMPLE:
        module = importlib.import_module(name)
        path = os.path.realpath(getattr(module, "__file__", "") or "")
        if not any(path.startswith(s + os.sep) for s in site):
            problems.append(f"{name} is {path}, not in this Python's site-packages")
        # monorobot/__init__ is an extension of its own; every other module is in a shared one.
        compiled = isinstance(module.__spec__.loader, importlib.machinery.ExtensionFileLoader) or (
            type(module.__spec__.loader).__name__ == "CompiledEngineLoader")
        if not compiled:
            problems.append(f"{name} is not a compiled module ({path})")
    return problems


def pytest_configure(config):
    if COMPILED:
        problems = compiled_engine_problems(Path(str(config.rootpath)))
        if problems:
            raise pytest.UsageError("MONOROBOT_TEST_COMPILED=1, but " + "; ".join(problems))


def pytest_report_header(config):
    if COMPILED:
        import monorobot

        return f"compiled engine: {monorobot.__file__}"
    return None


def pytest_collection_modifyitems(config, items):
    """Skip source_tree tests against the compiled engine; deselect already-passed tests with --skip-passed."""
    if COMPILED:
        for item in items:
            if item.get_closest_marker("source_tree"):
                item.add_marker(pytest.mark.skip(reason=SOURCE_TREE_SKIP))
    if config.getoption("--reset-passed") and _PASSED_CACHE_FILE.exists():
        _PASSED_CACHE_FILE.unlink()
    if not config.getoption("--skip-passed"):
        return

    cache = _load_passed_cache()
    if not cache:
        return

    keep, deselect = [], []
    for item in items:
        entry = cache.get(item.nodeid)
        if entry is None:
            keep.append(item)
            continue
        fp = _file_fingerprint(Path(str(item.fspath)))
        if entry.get("fingerprint") == fp and fp:
            deselect.append(item)
        else:
            keep.append(item)

    if deselect:
        config.hook.pytest_deselected(items=deselect)
        items[:] = keep
        terminal = config.pluginmanager.get_plugin("terminalreporter")
        if terminal is not None:
            terminal.write_line(
                f"[skip-passed] Deselected {len(deselect)} previously-passed tests."
            )


def pytest_terminal_summary(terminalreporter):
    """Say at the end of a run when pseudo-terminal or real-encoder tests were skipped."""
    from tests.unit.usb_fakes import pty_skip_note

    skipped = terminalreporter.stats.get("skipped", [])
    note = pty_skip_note(skipped)
    if note:
        terminalreporter.write_sep("=", "pseudo-terminal tests skipped", yellow=True, bold=True)
        terminalreporter.write_line(note, yellow=True)
    codec = sum(1 for report in skipped if NO_OPENH264 in str(getattr(report, "longrepr", "")))
    if codec:
        terminalreporter.write_sep("=", "real-encoder tests skipped", yellow=True, bold=True)
        terminalreporter.write_line(
            f"{codec} tests skipped: {NO_OPENH264}. RAS_REQUIRE_OPENH264=1 makes this a failure.", yellow=True,
        )


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if report.when != "call" or report.outcome != "passed":
        return
    cache = _load_passed_cache()
    cache[item.nodeid] = {
        "fingerprint": _file_fingerprint(Path(str(item.fspath))),
    }
    _save_passed_cache(cache)


# The cv2 a test found in sys.modules, read before its fixtures are set up.
_CV2_FOUND = pytest.StashKey[object]()
_CV2_GUARD = cv2_guard.Guard()


def pytest_sessionstart(session):
    """Import the real OpenCV up front, so the cv2 guard knows it whatever a fixture does first."""
    try:
        _CV2_GUARD.see(importlib.import_module("cv2"))
    except Exception:  # noqa: BLE001 - not installed, or broken: the guard learns it later, or never needs it
        pass


def pytest_runtest_setup(item):
    item.stash[_CV2_FOUND] = cv2_guard.now()


@pytest.hookimpl(wrapper=True)
def pytest_fixture_setup(fixturedef, request):
    """Note a module-, class-, package- or session-scoped fixture that puts a fake cv2 there, until it is finalized."""
    before = cv2_guard.now()
    try:
        return (yield)
    finally:
        entry = _CV2_GUARD.fixture_set(before, cv2_guard.now(), fixturedef.scope)
        if entry is not None:
            fixturedef.addfinalizer(lambda: _CV2_GUARD.release(entry))


@pytest.hookimpl(trylast=True)
def pytest_runtest_teardown(item, nextitem):
    """Fail a test that leaves ``sys.modules["cv2"]`` worse than it found it, once its fixtures are gone.

    Removing the real OpenCV makes every later ``import cv2`` fail ("partially initialized module 'cv2' has no
    attribute 'mat_wrapper'"). Swap it with ``monkeypatch.setitem``. The real module is put back here first.
    """
    if _CV2_FOUND not in item.stash:
        return
    problem = _CV2_GUARD.verdict(item.stash[_CV2_FOUND], cv2_guard.now())
    if problem is not None:
        _CV2_GUARD.restore()
        raise AssertionError(problem)


@pytest.fixture(autouse=True)
def _isolated_monorobot_home(request, tmp_path, monkeypatch) -> Path:
    """No test may touch the real ``~/.monorobot`` or ``~/.ssh``.

    ``MONOROBOT_HOME`` is ``<tmp>/.monorobot``, where a patched ``Path.home()`` would put it. Keys live in
    ``<tmp>/home/.ssh``. Returns ``<tmp>/home``, the ``HOME`` of every process a test starts.
    """
    child_home = tmp_path / "home"
    monkeypatch.setattr("monorobot.store.keys.ssh_dir", lambda: child_home / ".ssh")
    # The developer's GitHub token, signing key and `gh auth token` are never a test's.
    for var in ("MONOROBOT_GITHUB_TOKEN", "MONOROBOT_SIGNING_KEY", "GH_TOKEN", "GITHUB_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr("monorobot.store.auth.gh_cli_token", lambda: None)
    monkeypatch.setattr("monorobot.cli.login.gh_cli_token", lambda: None)
    if request.node.get_closest_marker("hardware"):
        # Real arms need their real calibration files, which live under HF_HOME (set below).
        from monorobot.hal.adapters.hf_so101.follower import _lerobot_calibration_root

        monkeypatch.setenv("HF_LEROBOT_CALIBRATION", str(_lerobot_calibration_root()))
    monkeypatch.setenv("MONOROBOT_HOME", str(tmp_path / ".monorobot"))
    # Never the developer's Hugging Face token, and never the real Hub: an accidental call hits a closed port.
    for var in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_TOKEN_PATH", "HF_HUB_OFFLINE"):
        monkeypatch.delenv(var, raising=False)
    # Never the developer's own model keys, nor a run's list of them (monorobot/api_keys.py).
    for var in ("ANTHROPIC_API_KEY", "OPENROUTER_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "MONOROBOT_API_KEYS"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path / ".hf"))
    monkeypatch.setenv("HF_ENDPOINT", "http://127.0.0.1:9")
    return child_home


@pytest.fixture(autouse=True)
def _test_switches(request, monkeypatch):
    """The sim-only interlock is on for every test but the hardware ones; every other test switch is off.

    Switches are read once per process: a test that changes one uses ``switch_env``, or calls
    ``switches.reset()`` after ``monkeypatch.setenv``.
    """
    from monorobot import switches

    for var in switches.ALL_VARS:
        monkeypatch.delenv(var, raising=False)
    if not request.node.get_closest_marker("hardware"):
        monkeypatch.setenv(switches.SIM_ONLY_ENV, "1")
    switches.reset()
    yield
    switches.reset()


@pytest.fixture(autouse=True)
def _store_off(monkeypatch):
    """No test reaches the hosted store unless it points ``MONOROBOT_STORE_URL`` at a fake one."""
    monkeypatch.setenv("MONOROBOT_STORE_URL", "off")


@pytest.fixture(autouse=True)
def _dev_null_is_no_robot_port(monkeypatch):
    """The SO-101 drivers' tests open their stand-in buses on ``/dev/null``, which most programs hold open. The
    drivers look for other holders of the port before and after it opens; for ``/dev/null`` they find none here.
    Every other port is looked up for real, and a test can still set ``port_holders`` itself. The module is imported
    here, so a test that imports the driver first in its own body is covered too."""
    from monorobot.hal.adapters.hf_so101 import follower

    real = follower.port_holders

    def holders(port, *args, **kwargs):
        if os.path.realpath(port) == os.devnull:
            return []
        return real(port, *args, **kwargs)

    monkeypatch.setattr(follower, "port_holders", holders)


@pytest.fixture
def switch_env(monkeypatch):
    """Set test switch variables for this test, then read them again: ``switch_env(MONOROBOT_SIM_ONLY=None)``.

    ``None`` unsets a variable. Each call adds to the ones before.
    """
    from monorobot import switches

    def apply(**values: str | None) -> None:
        for name, value in values.items():
            if value is None:
                monkeypatch.delenv(name, raising=False)
            else:
                monkeypatch.setenv(name, value)
        switches.reset()

    return apply


@pytest.fixture
def openh264_library(switch_env) -> Path:
    """The pinned OpenH264 library, set as ``MONOROBOT_OPENH264`` for this test.

    Skipped when the run was started without one, failed instead with ``RAS_REQUIRE_OPENH264=1``. A file that
    isn't this platform's pinned library fails.
    """
    from monorobot.video import codec

    if not _OPENH264_FILE or not Path(_OPENH264_FILE).is_file():
        if _REQUIRE_OPENH264:
            pytest.fail(f"RAS_REQUIRE_OPENH264=1, but {NO_OPENH264}")
        pytest.skip(NO_OPENH264)
    pin = codec.platform_pin()
    if pin is None or not codec.matches(Path(_OPENH264_FILE), pin.library_size, pin.library_sha256, follow_links=True):
        pytest.fail(f"MONOROBOT_OPENH264 names {_OPENH264_FILE}, which isn't this platform's pinned library")
    switch_env(MONOROBOT_OPENH264=_OPENH264_FILE)
    return Path(_OPENH264_FILE)


@pytest.fixture
def fake_encoder(switch_env) -> None:
    """``MONOROBOT_FAKE_ENCODER=1`` for this test: the codec reads ``ready`` with no library."""
    switch_env(MONOROBOT_FAKE_ENCODER="1")


@pytest.fixture
def child_home(_isolated_monorobot_home: Path) -> Path:
    """``<tmp>/home``, created: pass it as ``HOME`` to every process a test starts.

    Its ``MONOROBOT_HOME`` is ``<tmp>/home/.monorobot``; the test's own is ``<tmp>/.monorobot``.
    """
    _isolated_monorobot_home.mkdir(exist_ok=True)
    return _isolated_monorobot_home


@pytest.fixture(scope="session", autouse=True)
def _real_ssh_untouched():
    before = real_ssh_listing()
    yield
    after = real_ssh_listing()
    if after != before:
        changed = sorted(name for name in set(before) | set(after) if before.get(name) != after.get(name))
        pytest.fail(f"the real ~/.ssh changed during the test session: {', '.join(changed)}", pytrace=False)


@pytest.fixture(scope="session")
def robot_name(request):
    return request.config.getoption("--robot")


@pytest.fixture(scope="session")
def net_interface(request):
    iface = request.config.getoption("--interface")
    if not iface:
        iface = _detect_go2_interface()
    return iface

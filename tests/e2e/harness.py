"""The engine smoke harness: fakegh and ``monorobot serve`` as real processes, each serve in a sandbox home.

``Harness.engine()`` starts ``monorobot serve --port 0`` sim-only, with every GitHub address on fakegh, the fake
``uv``, no token of whoever runs the tests, and every other outbound request sent to fakegh's refusing proxy.
"""

from __future__ import annotations

import http.client
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

from monorobot.packaging import envs
from monorobot.store.auth import Credentials, clear_credentials, save_credentials
from tests.e2e import fake_uv
from tests.e2e.fakegh import READY_PREFIX as FAKEGH_READY
from tests.e2e.store_fixture import STORE_PATH, StoreInfo, build_store
from tests.e2e.wsclient import OP_PING, OP_PONG, OP_TEXT, WSClient
from tests.sandbox import real_home

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
APPS_DIR = HERE / "apps"
FAKE_UV = HERE / "bin" / "uv"
REQUIRED_FILE = HERE / "required.txt"
SERVE_READY = "MONOROBOT_SERVE_READY"
CLIENT_ID = "e2e-client"
HARDWARE_ENV = "RAS_E2E_HARDWARE"   # hardware runs only: run on a serve that is not in sim-only mode
NOT_SIM_ONLY = "serve is not in sim-only mode; set MONOROBOT_SIM_ONLY=1"
START_TIMEOUT_S = 60.0     # a shared, busy machine can be slow to import the engine
STOP_TIMEOUT_S = 15.0
TAIL_LINES = 80

# Never reach a child: credentials and tokens of whoever runs the tests.
REMOVED_ENV = ("MONOROBOT_GITHUB_TOKEN", "MONOROBOT_SIGNING_KEY", "GH_TOKEN", "GITHUB_TOKEN", "HF_TOKEN",
               "HUGGING_FACE_HUB_TOKEN", "GH_HOST", "GH_ENTERPRISE_TOKEN", "GITHUB_ENTERPRISE_TOKEN")
PROXY_ENV = ("HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "https_proxy", "http_proxy", "all_proxy")
NO_PROXY = "127.0.0.1,localhost"
# Dummy tokens every serve gets on purpose: the child allowlist, not the harness, must keep them from uv.
LEAK_TOKENS = {"GH_TOKEN": "gho_e2e_leak", "GITHUB_TOKEN": "gho_e2e_leak", "HF_TOKEN": "hf_e2e_leak"}
# The real-uv lane's package index: the only hosts fakegh's proxy tunnels to.
PACKAGE_INDEX_HOSTS = ("pypi.org", "files.pythonhosted.org")
JOB_TIMEOUT_S = 60.0
FINISHED = frozenset({"done", "failed", "cancelled"})
RUN_TIMEOUT_S = 60.0
RUN_ENDED = frozenset({"stopped", "exited", "failed"})
RUN_LOG_LINES = 40         # a run's last lines, added to a failed wait
CLIPS_DIR_OPTION = "--clips-dir"   # where serve saves clip videos

# Every capability word an engine lists. A bundled engine must list each one this computer has.
CONTRACT_CAPABILITIES = frozenset({
    "catalog", "apps", "envs", "jobs", "install", "account", "robots", "cameras", "sim", "runs", "stop", "park",
    "drivers", "clips", "publish", "remix", "shutdown", "video", "recordings",
})
# The words health lists only on some OSes (``sys.platform``), and why it leaves them out elsewhere.
# Such a word is required only on those OSes; elsewhere a stage that needs it skips with that reason.
LISTED_ONLY_ON: dict[str, tuple[frozenset[str], str]] = {}
# The desktop app's own folder, under the account's real home: never a test's engine.
APP_SUPPORT = Path("Library") / "Application Support" / "ai.convexrobotics.robotappstore"
NOT_THE_BUNDLED_ENGINE = "serve is not the engine the app set up"
# What a bundled serve takes from the harness's own environment, as the app does. Never another Python's settings
# (an inherited PYTHON*, UV_*, VIRTUAL_ENV or CONDA*).
BUNDLED_INHERITED = (
    "PATH", "USER", "LOGNAME", "SHELL", "TERM", "TMPDIR", "TZ", "LANG", "SSL_CERT_FILE", "SSL_CERT_DIR",
)
# What the app sets for a bundled serve besides engine.env's values.
BUNDLED_SERVE_ENV = {"PYTHONUNBUFFERED": "1", "PYTHONFAULTHANDLER": "1", "PYTHONNOUSERSITE": "1", "NO_COLOR": "1"}
_ENV_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# Outside single quotes these need a shell to read: an expansion, a second command, a glob, a redirection.
_NEEDS_SHELL = frozenset("$`\"\\;&|<>(){}[]*?~!")

# Lines a stage keeps for the session's summary (Stop times), printed at the end by conftest.py.
NOTES: list[str] = []

# The pinned OpenH264 library the session was started with. Read once, here: every serve's environment drops
# inherited MONOROBOT_* variables, so a stage passes it on by name.
OPENH264_FILE = os.environ.get("MONOROBOT_OPENH264") or None
REQUIRE_OPENH264 = os.environ.get("RAS_REQUIRE_OPENH264") == "1"
NO_OPENH264 = "no OpenH264 library: set MONOROBOT_OPENH264 to the pinned file to run the real-encoder legs"
# `engine(hooks=...)`: serve through this module, with the hooks its command line names (tests/e2e/serve_hooks.py).
HOOKS_MODULE = "tests.e2e.serve_hooks"
HOOK_NAMES = frozenset({"recorder"})


def now_ms() -> int:
    return int(time.time() * 1000)


def note(text: str) -> None:
    """Keep ``text`` for the summary at the end of the session (``pytest -q`` shows it too)."""
    NOTES.append(text)


def real_encoder_env() -> dict[str, str]:
    """The variables of a serve that encodes with the real OpenH264 library.

    Skips without a file, fails instead under ``RAS_REQUIRE_OPENH264=1``; a file that isn't this platform's
    pinned library fails.
    """
    import pytest

    from monorobot.video import codec

    if not OPENH264_FILE or not Path(OPENH264_FILE).is_file():
        if REQUIRE_OPENH264:
            pytest.fail(f"RAS_REQUIRE_OPENH264=1, but {NO_OPENH264}", pytrace=False)
        pytest.skip(NO_OPENH264)
    pin = codec.platform_pin()
    path = Path(OPENH264_FILE).expanduser().resolve()
    if pin is None or not codec.matches(path, pin.library_size, pin.library_sha256, follow_links=True):
        pytest.fail(f"MONOROBOT_OPENH264 names {OPENH264_FILE}, which isn't this platform's pinned library",
                    pytrace=False)
    return {"MONOROBOT_OPENH264": str(path), "MONOROBOT_FAKE_ENCODER": "0"}


def tail(path: Path, lines: int = TAIL_LINES) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return "\n".join(text.splitlines()[-lines:])


def read_env_file(path: Path) -> dict[str, str]:
    """``KEY=VALUE`` lines (``export`` and quotes allowed, ``#`` comments), as a shell would source them."""
    out: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        line = line.removeprefix("export ").strip()
        key, sep, value = line.partition("=")
        if not sep or not key.strip().isidentifier():
            raise ValueError(f"{path}: not a KEY=VALUE line: {raw!r}")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        out[key.strip()] = value
    return out


def read_engine_env(path: Path) -> dict[str, str]:
    """What a bundled engine's ``engine.env`` exports, read as text: never sourced, never run by a shell.

    Only ``export`` lines of single-quoted or plain words are read; other lines are skipped, and an ``export``
    line that needs a shell (``$``, a backtick, a double quote, a second command) raises ``ValueError``.
    """
    exported: dict[str, str] = {}
    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line.startswith("export "):
            continue
        where = f"{path}:{number}"
        for word in _sh_words(line.removeprefix("export "), where):
            name, sep, value = word.partition("=")
            if not _ENV_NAME_RE.fullmatch(name):
                raise ValueError(f"{where}: {name!r} is not a variable name")
            if sep:                     # a bare `export NAME` exports what the shell has: nothing to read
                exported[name] = value
    return exported


def _sh_words(text: str, where: str) -> list[str]:
    """``text`` split into words as ``/bin/sh`` splits them, for single quotes and plain words only."""
    words: list[str] = []
    word: list[str] = []
    started = quoted = False
    i = 0
    while i < len(text):
        char = text[i]
        if quoted:
            if char == "'":
                quoted = False
            else:
                word.append(char)
        elif char == "'":
            quoted = started = True
        elif char == "\\" and text[i + 1:i + 2] == "'":     # the `'\''` that writes a quote
            word.append("'")
            started = True
            i += 1
        elif char in " \t":
            if started:
                words.append("".join(word))
                word, started = [], False
        elif char == "#" and not started:                    # a comment, to the end of the line
            break
        elif char in _NEEDS_SHELL:
            raise ValueError(f"{where}: {char!r} outside single quotes needs a shell to read")
        else:
            word.append(char)
            started = True
        i += 1
    if quoted:
        raise ValueError(f"{where}: a quote is not closed")
    if started:
        words.append("".join(word))
    return words


def sim_only(health: Any) -> bool:
    """``"sim_only": true``, or no ``sim_only`` on an engine whose capabilities name no ``robots``."""
    if not isinstance(health, dict):
        return False
    if "sim_only" in health:
        return health["sim_only"] is True
    capabilities = health.get("capabilities", [])
    return isinstance(capabilities, list) and "robots" not in capabilities


def not_listed_here(word: str, platform: str = sys.platform) -> str | None:
    """Why health may leave ``word`` out on ``platform`` (``LISTED_ONLY_ON``), or None where every engine lists it."""
    where = LISTED_ONLY_ON.get(word)
    if where is None or platform in where[0]:
        return None
    return where[1]


def required_here(words: Iterable[str], platform: str = sys.platform) -> set[str]:
    """``words`` less those health lists only on other OSes (``LISTED_ONLY_ON``)."""
    return {word for word in words if not_listed_here(word, platform) is None}


def read_words(path: Path) -> list[str]:
    """One capability word per line; ``#`` starts a comment."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    return [word for line in text.splitlines() if (word := line.split("#", 1)[0].strip())]


@dataclass(frozen=True)
class Options:
    """The ``--e2e-*`` command-line options."""

    require: tuple[str, ...] = ()
    required_file: Path = REQUIRED_FILE
    engine: str = ""
    engine_env: Path | None = None
    real_uv: bool = False
    uv_cache: Path | None = None
    keep: bool = False
    bundled: Path | None = None        # the support folder of a bundled engine (--e2e-bundled)


@dataclass(frozen=True)
class BundledEngine:
    """An engine the desktop app set up (``--e2e-bundled``): the folder ``<support>/engine/current`` names.

    ``current`` is read once, when the session starts, so a later flip can't change the engine during a run.
    """

    support: Path
    dir: Path
    env: Mapping[str, str]
    ready: Mapping[str, Any]

    @classmethod
    def find(cls, support: Path) -> BundledEngine:
        """The engine ``engine/current`` names under ``support``; ``ValueError`` says what is wrong.

        Refuses this account's own Robot App Store folder: its engine is never a test's.
        """
        support = support.expanduser().resolve()
        own = (real_home() / APP_SUPPORT).resolve()
        if support == own or own in support.parents:
            raise ValueError(f"{support} is this account's own Robot App Store folder; "
                             "give the support folder of a sandboxed launch")
        if not support.is_dir():
            raise ValueError(f"{support} is not a folder")
        current = support / "engine" / "current"
        if not current.is_dir():
            raise ValueError(f"{current} is missing: the app has set up no engine there")
        folder = current.resolve()
        if folder.parent != (support / "engine").resolve():
            raise ValueError(f"{current} points outside {support / 'engine'}: {folder}")
        try:
            ready = json.loads((folder / ".ready").read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"{folder / '.ready'} can't be read: {exc}") from exc
        if not isinstance(ready, dict) or not isinstance(ready.get("engine_id"), str) or not ready["engine_id"]:
            raise ValueError(f"{folder / '.ready'} names no engine_id")
        try:
            env = read_engine_env(folder / "engine.env")
        except OSError as exc:
            raise ValueError(f"{folder / 'engine.env'} can't be read: {exc}") from exc
        python = folder / "bin" / "python"
        if not os.access(python, os.X_OK):
            raise ValueError(f"{python} is missing or can't run")
        return cls(support=support, dir=folder, env=env, ready=ready)

    @property
    def engine_id(self) -> str:
        return str(self.ready["engine_id"])

    @property
    def version(self) -> str | None:
        """The monorobot version ``.ready`` names (``monorobot.version``), or None."""
        engine = self.ready.get("monorobot")
        version = engine.get("version") if isinstance(engine, dict) else None
        return version if isinstance(version, str) and version else None

    @property
    def python(self) -> Path:
        """The engine's interpreter, ``engine/<id>/bin/python``: serve and every app run use it."""
        return self.dir / "bin" / "python"

    @property
    def uv(self) -> str:
        """The bundled uv, as ``engine.env`` names it (``MONOROBOT_UV``)."""
        return self.env.get("MONOROBOT_UV") or str(self.dir / "bin" / "uv")

    def mismatches(self, health: Mapping[str, Any], platform: str = sys.platform) -> list[str]:
        """Where a serve's ``GET /v0/health`` differs from this engine (empty when it is this engine).

        It must say ``"sim_only": true``, name the engine id and the version of ``.ready`` and list
        every capability word that ``platform`` has (``required_here``).
        """
        problems = []
        if health.get("sim_only") is not True:
            problems.append(f"sim_only is {health.get('sim_only')!r}, not true")
        if health.get("engine_id") != self.engine_id:
            problems.append(f"engine_id is {health.get('engine_id')!r}, not {self.engine_id!r} as .ready says")
        if self.version is not None and health.get("version") != self.version:
            problems.append(f"version is {health.get('version')!r}, not {self.version!r} as .ready says")
        listed = health.get("capabilities")
        missing = required_here(CONTRACT_CAPABILITIES, platform) - set(listed if isinstance(listed, list) else ())
        if missing:
            problems.append(f"capabilities lack {', '.join(sorted(missing))}")
        return problems


def _bundled_inherited(environ: Mapping[str, str]) -> dict[str, str]:
    """What a bundled serve takes from ``environ`` (``BUNDLED_INHERITED`` and ``LC_*``).

    ``PATH`` loses this checkout's own environment (``<sys.prefix>/bin``, which ``uv run`` puts
    first), so the bundled engine finds nothing of this checkout's engine.
    """
    env = {k: v for k, v in environ.items() if k in BUNDLED_INHERITED or k.startswith("LC_")}
    if "PATH" in env:
        own = (Path(sys.prefix) / "bin").resolve()
        env["PATH"] = os.pathsep.join(part for part in env["PATH"].split(os.pathsep)
                                      if part and Path(part).resolve() != own)
    return env


class Response(NamedTuple):
    status: int
    body: Any                  # parsed JSON, or None for an empty body
    headers: Mapping[str, str]

    @property
    def error(self) -> dict[str, Any]:
        """The ``error`` object of a refusal (an empty dict for a success)."""
        return self.body.get("error", {}) if isinstance(self.body, dict) else {}


class FakeGHProcess:
    """fakegh as a child process (``python -m tests.e2e.fakegh``), its stdin held open until ``stop()``."""

    def __init__(self, state: Path, log_path: Path, *, allow_hosts: Iterable[str] = ()) -> None:
        self.state = state
        self.log_path = log_path
        self.allow_hosts = tuple(allow_hosts)
        self.proc: subprocess.Popen[str] | None = None
        self.port = 0

    def start(self) -> FakeGHProcess:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        log = self.log_path.open("a", encoding="utf-8")
        env = {k: v for k, v in os.environ.items() if k not in PROXY_ENV}
        argv = [sys.executable, "-m", "tests.e2e.fakegh", "--state", str(self.state), "--port", "0"]
        if self.allow_hosts:
            argv += ["--allow-host", ",".join(self.allow_hosts)]
        self.proc = subprocess.Popen(
            argv, cwd=REPO_ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True,
        )
        log.close()
        line = _read_line(self.proc, START_TIMEOUT_S)
        if not line.startswith(f"{FAKEGH_READY} "):
            self.stop()
            raise RuntimeError(f"fakegh did not start: {line!r}\n{tail(self.log_path)}")
        self.port = int(line.split()[1])
        return self

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def base(self, area: str) -> str:
        return f"{self.url}/{area}"

    def control(self, path: str, body: Mapping[str, Any] | None = None) -> Any:
        """``GET /_control/<path>``, or ``POST`` with ``body``. Raises on any answer but 200."""
        status, data = _http(self.port, "GET" if body is None else "POST", f"/_control/{path}",
                             body=None if body is None else json.dumps(body).encode("utf-8"),
                             headers={"Content-Type": "application/json"})
        if status != 200:
            raise RuntimeError(f"fakegh /_control/{path} answered {status}: {data!r}")
        return json.loads(data)

    def calls(self, since: int = 0) -> list[dict[str, Any]]:
        """The call log from ``since`` (Unix ms, inclusive): ``{seq, ts, method, area, path, auth, status, range}``."""
        return list(self.control(f"calls?since={int(since)}")["calls"])

    def api(self, path: str, *, token: str | None = None, raw: bool = False) -> tuple[int, Any]:
        """``GET /api<path>`` as a GitHub client sends it, straight (no proxy): ``(status, body)``.

        The body comes back parsed from JSON, or as bytes with ``raw`` (GitHub's raw media type).
        """
        headers = {"Accept": "application/vnd.github.raw+json" if raw else "application/vnd.github+json"}
        if token is not None:
            headers["Authorization"] = f"Bearer {token}"
        status, data = _http(self.port, "GET", f"/api{path}", headers=headers)
        if raw:
            return status, data
        return status, json.loads(data) if data.strip() else None

    def store_catalog(self) -> dict[str, Any]:
        """What the fake store lists now (its ``monorobot-catalog/1.0`` document, links as written)."""
        return dict(self.control("store")["catalog"])

    def store_listing(self, mode: str) -> None:
        """``live`` lists, ``held`` holds every listing for review, ``unavailable`` answers 503 to listing calls."""
        self.control("store", {"listing": mode})

    def escapes(self) -> list[dict[str, Any]]:
        return list(self.control("escapes")["escapes"])

    def proxy(self, *, allow: bool | None = None) -> dict[str, Any]:
        """The proxy's tunnels: ``{allow, hosts, allowed}``; ``allow`` given switches them on or off first."""
        return dict(self.control("proxy", None if allow is None else {"allow": allow}))

    def reset(self) -> None:
        self.control("reset", {})

    def stop(self) -> None:
        _stop(self.proc)


class Engine:
    """``monorobot serve`` in its own sandbox home, with a bearer token and no ``Origin``."""

    def __init__(self, harness: Harness, *, n: int, signed_in: str | None, env: Mapping[str, str] | None,
                 token: str | None = None, hooks: Mapping[str, str] | None = None) -> None:
        unknown = set(hooks or {}) - HOOK_NAMES
        if unknown:
            raise ValueError(f"no such serve hook: {', '.join(sorted(unknown))}")
        if hooks and harness.bundled is not None:
            raise ValueError("serve hooks swap this checkout's code: a bundled engine takes none")
        self.harness = harness
        self.n = n
        self.hooks = dict(hooks or {})
        self.user_home = harness.root / "homes" / f"engine-{n}"   # serve's HOME
        self.home = self.user_home / ".monorobot"                # serve's MONOROBOT_HOME
        self.clips_dir = harness.root / f"clips-{n}"             # serve's --clips-dir, when it has the option
        self.log_path = harness.logs / f"serve-{n}.log"
        self.extra_env = dict(env or {})
        self.signed_in = signed_in
        self.sign_in_token = token       # signed in with this token of `signed_in` instead of its first one
        self.proc: subprocess.Popen[str] | None = None
        self.port = 0
        self.token = ""
        self.starts = 0

    @property
    def home_dir(self) -> Path:
        """The child's ``HOME``. Serve takes app folders in it only (``body_path``)."""
        return self.user_home

    def copy_app(self, name: str, *, as_name: str | None = None) -> Path:
        """Copy the fixture app ``tests/e2e/apps/<name>`` to ``<home_dir>/robots/<as_name or name>``; its path.

        With ``as_name`` the copy's ``[project] name`` becomes it, so it publishes as another app.
        """
        target = self.home_dir / "robots" / (as_name or name)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(APPS_DIR / name, target, ignore=shutil.ignore_patterns("__pycache__", "dist"))
        if as_name is not None:
            pyproject = target / "pyproject.toml"
            text = pyproject.read_text(encoding="utf-8")
            changed = text.replace(f'\nname = "{name}"\n', f'\nname = "{as_name}"\n', 1)
            if changed == text:
                raise ValueError(f"{pyproject}: no `name = \"{name}\"` line to change")
            pyproject.write_text(changed, encoding="utf-8")
        return target

    @property
    def host_header(self) -> str:
        return f"127.0.0.1:{self.port}"

    @property
    def url(self) -> str:
        return f"http://{self.host_header}"

    def environment(self) -> dict[str, str]:
        """Serve's environment: the inherited one less any token and ``MONOROBOT_*``, then the harness's own.

        A bundled serve instead takes only ``BUNDLED_INHERITED``, then ``engine.env``'s values, then the harness's
        own; without ``MONOROBOT_ENGINE_SOURCE``, app envs install the bundled engine's wheel.
        """
        h = self.harness
        bundled = h.bundled
        if bundled is None:
            env = {k: v for k, v in os.environ.items()
                   if k not in REMOVED_ENV and k not in PROXY_ENV and not k.startswith("MONOROBOT_")
                   and k.upper() != "NO_PROXY"}
        else:
            env = _bundled_inherited(os.environ)
            env.update({k: v for k, v in bundled.env.items() if k not in REMOVED_ENV})
            env.update(BUNDLED_SERVE_ENV)
        env.update({
            "HOME": str(self.user_home),
            "MONOROBOT_HOME": str(self.home),
            "MONOROBOT_SIM_ONLY": "1",
            "MONOROBOT_TEST_SEAMS": "1",
            "MONOROBOT_STORE_URL": h.fakegh.base(STORE_PATH),
            "MONOROBOT_GITHUB_API_URL": h.fakegh.base("api"),
            "MONOROBOT_GITHUB_WEB_URL": h.fakegh.base("web"),
            "MONOROBOT_GITHUB_UPLOAD_URL": h.fakegh.base("uploads"),
            "MONOROBOT_GITHUB_CLIENT_ID": CLIENT_ID,
            "MONOROBOT_UV": self.uv_path,
            "MONOROBOT_USB_WATCH": "0",
            "MONOROBOT_FAKE_CAMERAS": "0",      # a stage that needs a camera asks for one
            "MONOROBOT_FAKE_ENCODER": "1",      # no video codec downloaded or loaded; clips on every OS
            "UV_CACHE_DIR": str(h.uv_cache),
            "GH_CONFIG_DIR": str(h.gh_config),
            "HF_HOME": str(h.root / "hf"),
            "NO_PROXY": NO_PROXY,
            "no_proxy": NO_PROXY,
            **LEAK_TOKENS,
        })
        if bundled is None:
            env["MONOROBOT_ENGINE_SOURCE"] = str(REPO_ROOT)
        elif h.options.real_uv:
            env["MONOROBOT_ENV_NO_ROBOT_EXTRAS"] = "1"
        env.update({name: h.fakegh.url for name in PROXY_ENV})
        env.update(h.engine_env)
        env.update(self.extra_env)
        return env

    @property
    def uv_path(self) -> str:
        """The uv this serve builds app environments with: its own fake uv wrapper, or the real uv."""
        if self.harness.options.real_uv:
            return self.harness.real_uv()
        return str(self.harness.root / "bin" / f"uv-{self.n}")

    @property
    def fake_uv_log(self) -> Path:
        return self.harness.logs / f"fake-uv-{self.n}.log"

    def fake_uv_switches(self) -> dict[str, str]:
        """The ``FAKE_UV_*`` switches this serve's fake uv gets (from ``--e2e-engine-env``, then ``env=``)."""
        merged = {**self.harness.engine_env, **self.extra_env}
        return {name: merged[name] for name in fake_uv.SWITCHES if merged.get(name)}

    def _write_uv_wrapper(self) -> None:
        """``<root>/bin/uv-<n>``: ``bin/uv`` with the interpreter, the log and the switches written in.

        Serve passes a child only its allowlisted environment, so ``FAKE_UV_*`` can't reach the fake from serve's.
        Written at each start, so a restart with other switches takes effect.
        """
        if not self.harness.options.real_uv:
            fake_uv.write_wrapper(Path(self.uv_path), log=self.fake_uv_log, switches=self.fake_uv_switches(),
                                  python=self.harness.engine_python)

    def fake_uv_calls(self) -> list[dict[str, Any]]:
        """Every call this serve's fake uv got: ``{ts, argv, cwd, env}`` (``env`` holds names only)."""
        try:
            text = self.fake_uv_log.read_text(encoding="utf-8")
        except FileNotFoundError:
            return []
        return [json.loads(line) for line in text.splitlines() if line.strip()]

    def _checked_environment(self) -> dict[str, str]:
        """``environment()``, refused unless ``HOME`` and ``MONOROBOT_HOME`` both resolve under the harness root."""
        env = self.environment()
        root = self.harness.root.resolve()
        for name in ("HOME", "MONOROBOT_HOME"):
            value = env.get(name, "")
            place = Path(value).expanduser().resolve() if value else None
            if place is None or root not in place.parents:
                raise RuntimeError(f"refusing to start serve: {name}={value!r} is not under {root}")
        return env

    def _check_health(self) -> None:
        """Stop serve and fail unless it is in sim-only mode and, when bundled, the engine set up.

        ``RAS_E2E_HARDWARE=1`` skips the sim-only rule, never a bundled engine's (``BundledEngine.mismatches``).
        """
        bundled = self.harness.bundled
        hardware = os.environ.get(HARDWARE_ENV) == "1"
        if hardware and bundled is None:
            return
        try:
            status, data = _http(self.port, "GET", "/v0/health", headers={"Authorization": f"Bearer {self.token}"})
            health = json.loads(data) if status == 200 else None
            answer = f"answered {status}"
        except (OSError, ValueError) as exc:
            health, answer = None, f"gave no answer ({exc})"
        if not isinstance(health, dict):
            self.stop()
            raise RuntimeError(f"serve's GET /v0/health {answer}, so sim-only mode can't be checked")
        if not hardware and not sim_only(health):
            self.stop()
            raise RuntimeError(f"{NOT_SIM_ONLY} (health: {json.dumps(health)[:300]})")
        problems = bundled.mismatches(health) if bundled is not None else []
        if problems:
            self.stop()
            raise RuntimeError(f"{NOT_THE_BUNDLED_ENGINE} in {bundled.dir}: {'; '.join(problems)}")

    def _write_credentials(self) -> None:
        self.home.mkdir(parents=True, exist_ok=True, mode=0o700)
        if self.signed_in is None:
            clear_credentials(self.home)
            return
        token = self.sign_in_token or self.harness.token_for(self.signed_in)
        save_credentials(Credentials(token, self.signed_in, "token"), self.home)

    def serve_argv(self) -> list[str]:
        """``monorobot serve --port 0``, plus ``--clips-dir <root>/clips-<n>`` once serve lists that option.

        So no clip video lands in a default folder. With ``hooks`` the command is
        ``python -m tests.e2e.serve_hooks --<hook> <value> ... -- serve ...``.
        """
        command = self.harness.engine_command
        if self.hooks:
            command = [self.harness.engine_python, "-m", HOOKS_MODULE]
            for name, value in sorted(self.hooks.items()):
                command += [f"--{name}", value]
            command.append("--")
        argv = [*command, "serve", "--port", "0"]
        if self.harness.serve_has_option(CLIPS_DIR_OPTION):
            argv += [CLIPS_DIR_OPTION, str(self.clips_dir)]
        return argv

    def start(self) -> Engine:
        env = self._checked_environment()
        argv = self.serve_argv()
        self._write_credentials()
        self._write_uv_wrapper()
        self.harness.logs.mkdir(parents=True, exist_ok=True)
        log = self.log_path.open("a", encoding="utf-8")
        self.starts += 1
        log.write(f"--- start {self.starts} (signed in: {self.signed_in or 'no'}) ---\n")
        log.flush()
        self.proc = subprocess.Popen(
            argv,
            cwd=self.user_home, env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True,
        )
        log.close()
        line = _read_line(self.proc, START_TIMEOUT_S)
        parts = line.split()
        if len(parts) != 3 or parts[0] != SERVE_READY:
            self.stop()
            raise RuntimeError(f"serve did not start: {line!r}\n{tail(self.log_path)}")
        self.port, self.token = int(parts[1]), parts[2]
        # Anything else serve prints on stdout goes to its log, so the pipe never fills.
        threading.Thread(target=_drain, args=(self.proc, self.log_path), daemon=True).start()
        self._check_health()
        return self

    def stop(self) -> None:
        _stop(self.proc)
        self.proc = None

    def kill(self) -> None:
        """SIGKILL serve, as a crash would: none of its own shutdown runs. The home stays for a ``start()``."""
        proc, self.proc = self.proc, None
        if proc is None or proc.poll() is not None:
            return
        proc.kill()
        proc.wait(STOP_TIMEOUT_S)
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except OSError:
            pass

    def restart(self, *, signed_in: str | None | object = ..., env: Mapping[str, str | None] | None = None) -> Engine:
        """Stop, then start again with the same home.

        ``signed_in`` changes the saved sign-in first (with the login's first token); ``env``
        changes the extra environment (a value of None removes the variable), ``FAKE_UV_*``
        switches included.
        """
        self.stop()
        if signed_in is not ...:
            self.signed_in = signed_in  # type: ignore[assignment]
            self.sign_in_token = None
        for name, value in (env or {}).items():
            if value is None:
                self.extra_env.pop(name, None)
            else:
                self.extra_env[name] = value
        return self.start()

    @property
    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def request(self, method: str, path: str, *, body: bytes | None = None, headers: Mapping[str, str] | None = None,
                token: str | None | object = ..., timeout: float = 30.0) -> Response:
        """One request with the bearer token (``token=None``: none). JSON comes back parsed."""
        sent = dict(headers or {})
        bearer = self.token if token is ... else token
        if bearer is not None:
            sent["Authorization"] = f"Bearer {bearer}"
        status, data, answer = _http(self.port, method, path, body=body, headers=sent, timeout=timeout,
                                     with_headers=True)
        try:
            parsed = json.loads(data) if data else None
        except ValueError:
            parsed = data
        return Response(status, parsed, answer)

    def _json(self, method: str, path: str, payload: Any) -> Response:
        if payload is None:
            return self.request(method, path)
        return self.request(method, path, body=json.dumps(payload).encode("utf-8"),
                            headers={"Content-Type": "application/json"})

    def get(self, path: str) -> Response:
        return self.request("GET", path)

    def post(self, path: str, payload: Any = None) -> Response:
        return self._json("POST", path, payload)

    def patch(self, path: str, payload: Any = None) -> Response:
        return self._json("PATCH", path, payload)

    def delete(self, path: str, payload: Any = None) -> Response:
        return self._json("DELETE", path, payload)

    def raw(self, data: bytes, *, timeout: float = 30.0) -> bytes:
        """Send bytes as they are and read until serve closes the connection."""
        with socket.create_connection(("127.0.0.1", self.port), timeout=timeout) as sock:
            sock.sendall(data)
            chunks = []
            while chunk := sock.recv(65536):
                chunks.append(chunk)
        return b"".join(chunks)

    def health(self) -> dict[str, Any]:
        answer = self.get("/v0/health")
        assert answer.status == 200, answer
        return answer.body

    def events(self, topics: Iterable[str] | None = None, *, query: str = "") -> EventStream:
        """``/v0/events``, filtered to ``topics`` when given. ``query`` is added as it is."""
        parts = [f"topics={','.join(topics)}"] if topics is not None else []
        if query:
            parts.append(query.lstrip("?&"))
        stream = EventStream(self, "?" + "&".join(parts) if parts else "")
        self.harness.streams.append(stream)
        return stream

    def start_job(self, method: str, path: str, payload: Any = None) -> dict[str, Any]:
        """A route that starts a job: asserts ``202 {"job"}`` and returns the job."""
        answer = self._json(method, path, {} if payload is None else payload)
        assert answer.status == 202, f"{method} {path} answered {answer.status}: {answer.body!r}"
        return dict(answer.body["job"])

    def job(self, job_id: str, *, log: bool = False) -> dict[str, Any]:
        """``GET /v0/jobs/{id}``: the job (and, with ``log``, its ``log`` lines under ``"log"``)."""
        answer = self.get(f"/v0/jobs/{job_id}" + ("?log=1" if log else ""))
        assert answer.status == 200, answer
        job = dict(answer.body["job"])
        if log:
            job["log"] = answer.body.get("log", [])
        return job

    def wait_job(self, job_id: str, *, states: Iterable[str] = (*FINISHED, "needs_confirmation"),
                 timeout: float = JOB_TIMEOUT_S, where: Callable[[dict[str, Any]], bool] | None = None,
                 ) -> dict[str, Any]:
        """Poll the job until its state is one of ``states`` (and ``where`` holds); the job, with its log."""
        wanted = set(states)
        deadline = time.monotonic() + timeout
        while True:
            job = self.job(job_id)
            if job["state"] in wanted and (where is None or where(job)):
                return self.job(job_id, log=True)
            if time.monotonic() >= deadline:
                last = self.job(job_id, log=True)
                raise AssertionError(f"job {job_id} is {last['state']} at {last['step']!r} after {timeout}s: "
                                     f"{json.dumps(last)[:2000]}")
            time.sleep(0.05)

    def confirm(self, job_id: str, *, accept: bool = True) -> dict[str, Any]:
        """Answer the job's waiting confirmation (by its id); the job as the answer gives it."""
        waiting = self.job(job_id)
        assert waiting["state"] == "needs_confirmation", waiting
        body: dict[str, Any] = {"accept": accept, "confirmation_id": waiting["confirmation"]["id"]}
        answer = self.post(f"/v0/jobs/{job_id}/confirm", body)
        assert answer.status == 200, answer
        return dict(answer.body["job"])

    def apps(self) -> dict[str, dict[str, Any]]:
        """``GET /v0/apps``, by name."""
        answer = self.get("/v0/apps")
        assert answer.status == 200, answer
        return {app["name"]: app for app in answer.body["apps"]}

    def preview(self, key: str, *, version: str | None = None) -> dict[str, Any]:
        """The install sheet of ``<handle>/<app>`` (``GET /v0/catalog/{handle}/{app}/preview``)."""
        answer = self.get(f"/v0/catalog/{key}/preview" + (f"?version={version}" if version else ""))
        assert answer.status == 200, answer
        return dict(answer.body)

    def install(self, ref: str, *, version: str | None = None, accept_sheet: bool = True, wait: bool = True,
                **body: Any) -> dict[str, Any]:
        """``POST /v0/apps/install``, as the window does it: the sheet's digest as ``accepted`` (``accept_sheet``).

        Returns the job once it has finished or waits for a confirmation (``wait``), else as started.
        ``body`` adds fields (``replace``, ``robot_id``, ``accepted`` to send another digest).
        """
        payload: dict[str, Any] = {"ref": ref, "version": version, **body}
        if accept_sheet and "accepted" not in body:
            payload["accepted"] = self.preview(ref, version=version)["digest"]
        job = self.start_job("POST", "/v0/apps/install", payload)
        return self.wait_job(job["id"]) if wait else job

    def start_run(self, app: str, robot_id: str, also: Mapping[str, str] | None = None) -> dict[str, Any]:
        """``POST /v0/runs``: asserts ``200 {"run"}`` and returns the run (``starting``)."""
        body: dict[str, Any] = {"app": app, "robot_id": robot_id}
        if also is not None:
            body["also"] = dict(also)
        answer = self.post("/v0/runs", body)
        assert answer.status == 200, f"POST /v0/runs {body} answered {answer.status}: {answer.body!r}"
        return dict(answer.body["run"])

    def run(self, run_id: str) -> dict[str, Any]:
        answer = self.get(f"/v0/runs/{run_id}")
        assert answer.status == 200, answer
        return dict(answer.body["run"])

    def run_log(self, run_id: str, tail: int = RUN_LOG_LINES) -> list[str]:
        """The run's last lines (``GET /v0/runs/{id}/log``), each as ``LEVEL logger: text``."""
        answer = self.get(f"/v0/runs/{run_id}/log?tail={tail}")
        if answer.status != 200:
            return [f"(no log: {answer.status})"]
        return [f"{line['level']} {line['logger']}: {line['text']}" for line in answer.body["lines"]]

    def wait_run(self, run_id: str, *, states: Iterable[str] = RUN_ENDED, timeout: float = RUN_TIMEOUT_S,
                 where: Callable[[dict[str, Any]], bool] | None = None) -> dict[str, Any]:
        """Poll the run until its state is one of ``states`` (and ``where`` holds); the run.

        Waiting for ``running`` also returns a run that has ended, so the caller sees why.
        A wait that times out fails with the run and its last lines.
        """
        wanted = set(states)
        if "running" in wanted:
            wanted |= RUN_ENDED
        deadline = time.monotonic() + timeout
        while True:
            run = self.run(run_id)
            if run["state"] in wanted and (where is None or where(run)):
                return run
            if time.monotonic() >= deadline:
                lines = "\n".join(self.run_log(run_id))
                raise AssertionError(f"run {run_id} is {run['state']} after {timeout}s: {json.dumps(run)}\n{lines}")
            time.sleep(0.05)

    def sim_state(self, robot_id: str) -> dict[str, Any]:
        """A simulated arm's state file (``sim/<id>.json``), as it is now."""
        return json.loads((self.home / "sim" / f"{robot_id}.json").read_text(encoding="utf-8"))

    def cli(self, *args: str, timeout: float = 120.0) -> subprocess.CompletedProcess[str]:
        """``monorobot <args>`` in this serve's sandbox (the same checked environment and homes), to its end."""
        env = self._checked_environment()
        self.user_home.mkdir(parents=True, exist_ok=True)
        return subprocess.run(
            [*self.harness.engine_command, *args], cwd=self.user_home, env=env, stdin=subprocess.DEVNULL,
            capture_output=True, text=True, timeout=timeout, check=False,
        )


class EventStream:
    """``/v0/events`` read on a thread. ``status`` is 101 when connected; ``body`` holds a refusal."""

    def __init__(self, engine: Engine, query: str) -> None:
        self.client = WSClient(engine, query=query)
        self.status = self.client.status
        self.body = self.client.body
        self.messages: list[dict[str, Any]] = []
        self.closed = threading.Event()
        self._cond = threading.Condition()
        if self.status == 101:
            self.client.sock.settimeout(None)
            threading.Thread(target=self._read, daemon=True, name="e2e-events").start()
        else:
            self.closed.set()

    def _read(self) -> None:
        try:
            while True:
                opcode, payload = self.client.recv()
                if opcode == OP_PING:
                    self.client.send(OP_PONG, payload)
                elif opcode == OP_TEXT:
                    with self._cond:
                        self.messages.append(json.loads(payload))
                        self._cond.notify_all()
                else:
                    break
        except (OSError, EOFError, ValueError, AssertionError):
            pass
        finally:
            self.closed.set()
            with self._cond:
                self._cond.notify_all()

    def wait(self, topic: str, where: Callable[[dict[str, Any]], bool] | None = None,
             timeout: float = 10.0) -> dict[str, Any]:
        """The first message on ``topic`` (and matching ``where``, given the whole message), waiting for it."""
        deadline = time.monotonic() + timeout
        with self._cond:
            while True:
                for message in self.messages:
                    if message.get("topic") == topic and (where is None or where(message)):
                        return message
                left = deadline - time.monotonic()
                if left <= 0 or self.closed.is_set():
                    raise AssertionError(f"no {topic} event within {timeout}s; got {self.messages!r}")
                self._cond.wait(min(left, 0.5))

    def close(self) -> None:
        try:
            self.client.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.client.close()
        self.closed.wait(2.0)


@dataclass
class Harness:
    root: Path
    options: Options
    store: StoreInfo = field(init=False)
    fakegh: FakeGHProcess = field(init=False)
    bundled: BundledEngine | None = field(init=False, default=None)    # --e2e-bundled
    engines: list[Engine] = field(default_factory=list)
    streams: list[EventStream] = field(default_factory=list)
    _capabilities: set[str] | None = None
    _warm: bool = False
    _serve_help: dict[tuple[str, ...], str] = field(default_factory=dict)    # by engine command

    def __post_init__(self) -> None:
        self.root = self.root.resolve()
        if self.options.bundled is not None:
            if self.options.engine:
                raise ValueError("--e2e-bundled runs the bundled engine: leave out --e2e-engine")
            self.bundled = BundledEngine.find(self.options.bundled)
            note(f"bundled engine {self.bundled.engine_id} (monorobot {self.bundled.version}): {self.bundled.dir}")
        self.logs = self.root / "logs"
        self.logs.mkdir(parents=True, exist_ok=True)
        self.gh_config = self.root / "gh-config"
        self.gh_config.mkdir(exist_ok=True)
        self.uv_cache = self.options.uv_cache or self.root / "uv-cache"
        self.engine_env = read_env_file(self.options.engine_env) if self.options.engine_env else {}
        self.store = build_store(self.root / "store" / "state")
        self.fakegh = FakeGHProcess(Path(self.store.state), self.logs / "fakegh.log",
                                    allow_hosts=self.proxy_hosts).start()

    @property
    def proxy_hosts(self) -> tuple[str, ...]:
        """The hosts fakegh's proxy tunnels to: the package index for the real uv.

        None for a bundled engine: every package it installs comes from the wheels beside its own.
        """
        return PACKAGE_INDEX_HOSTS if self.options.real_uv and self.bundled is None else ()

    def real_uv(self) -> str:
        """The real uv (``--e2e-real-uv``): a bundled engine's own (``engine.env``), else the one on the PATH."""
        if self.bundled is not None:
            if not os.access(self.bundled.uv, os.X_OK):
                raise RuntimeError(f"--e2e-real-uv: the bundled engine's uv {self.bundled.uv} is missing")
            return self.bundled.uv
        found = shutil.which("uv")
        if found is None:
            raise RuntimeError("--e2e-real-uv: there is no uv on the PATH")
        return found

    @property
    def engine_command(self) -> list[str]:
        if self.bundled is not None:
            return [str(self.bundled.python), "-m", "monorobot"]
        if self.options.engine:
            return [self.options.engine]
        script = Path(sys.executable).with_name("monorobot")
        return [str(script)] if script.is_file() else [sys.executable, "-m", "monorobot"]

    @property
    def engine_python(self) -> str:
        """The interpreter the engine's code runs on: a bundled engine's own, else this one."""
        return str(self.bundled.python) if self.bundled is not None else sys.executable

    def env_python(self) -> str:
        """The Python app envs are made from, as serve finds it (``MONOROBOT_PYTHON``).

        For a bundled engine, ``engine.env``'s (the app's own Python); else this checkout's.
        """
        if self.bundled is not None:
            return self.bundled.env.get(envs.PYTHON_ENV) or str(self.bundled.python)
        return envs.env_python().path

    @property
    def required(self) -> set[str]:
        """The capability words whose stages must run, a skip failing them.

        The words of ``required.txt`` and, for a bundled engine, every capability word, less those health lists
        only on other OSes; and every word of ``--e2e-require``.
        """
        words = set(read_words(self.options.required_file))
        if self.bundled is not None:
            words |= CONTRACT_CAPABILITIES
        return required_here(words) | set(self.options.require)

    def token_for(self, login: str) -> str:
        for account in self.store.accounts:
            if account["login"] == login:
                return str(account["token"])
        raise KeyError(f"no fixture account {login!r}")

    def engine(self, *, signed_in: str | None = None, env: Mapping[str, str] | None = None,
               token: str | None = None, hooks: Mapping[str, str] | None = None) -> Engine:
        """A serve in a fresh sandbox home: signed in as ``signed_in`` (with ``token``, else its first token), and
        run through ``serve_hooks.py`` with ``hooks``."""
        engine = Engine(self, n=len(self.engines) + 1, signed_in=signed_in, env=env, token=token, hooks=hooks)
        self.engines.append(engine)
        return engine.start()

    def warm_sim(self) -> None:
        """Load the simulated arm's driver code once in a sandboxed child, so Python's byte-code caches exist.

        On a fresh checkout a run's first driver compiles numpy, scipy and ikpy, and the first camera preview loads
        OpenCV (which macOS checks the first time); either can take longer than a stage gives it.
        """
        if self._warm:
            return
        warm = Engine(self, n=0, signed_in=None, env=None)
        env = warm._checked_environment()
        warm.user_home.mkdir(parents=True, exist_ok=True)
        code = ("from monorobot.hal.adapters.sim_so101.follower import sim_kinematics\n"
                "sim_kinematics()\n"
                "try:\n    import cv2  # noqa: F401\nexcept ImportError:\n    pass\n")
        done = subprocess.run([self.engine_python, "-c", code], cwd=warm.user_home, env=env,
                              stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=300, check=False)
        if done.returncode != 0:
            raise RuntimeError(f"could not load the simulated arm's driver: {done.stderr[-2000:]}")
        self._warm = True

    def serve_has_option(self, option: str) -> bool:
        """Whether ``monorobot serve --help`` lists ``option`` (asked once per engine, in a sandboxed child)."""
        command = tuple(self.engine_command)
        if command not in self._serve_help:
            probe = Engine(self, n=0, signed_in=None, env=None)
            env = {**probe._checked_environment(), "NO_COLOR": "1", "COLUMNS": "200", "TERM": "dumb"}
            probe.user_home.mkdir(parents=True, exist_ok=True)
            done = subprocess.run([*command, "serve", "--help"], cwd=probe.user_home, env=env,
                                  stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120, check=False)
            if done.returncode != 0:
                raise RuntimeError(f"monorobot serve --help failed: {done.stderr[-2000:]}")
            self._serve_help[command] = done.stdout
        return option in self._serve_help[command]

    def capabilities(self) -> set[str]:
        """The engine's health ``capabilities``, asked once from a short-lived signed-out serve."""
        if self._capabilities is None:
            probe = self.engine()
            try:
                self._capabilities = set(probe.health().get("capabilities") or [])
            finally:
                probe.stop()
        return self._capabilities

    def close_streams(self) -> None:
        while self.streams:
            self.streams.pop().close()

    def stop_engines(self) -> None:
        self.close_streams()
        for engine in self.engines:
            engine.stop()

    def close(self) -> None:
        self.stop_engines()
        self.fakegh.stop()
        if not self.options.keep:
            shutil.rmtree(self.root, ignore_errors=True)


def _read_line(proc: subprocess.Popen[str], timeout: float) -> str:
    """The first stdout line of ``proc``, or "" when it exits or says nothing in time."""
    found: list[str] = []
    reader = threading.Thread(target=lambda: found.append(proc.stdout.readline() if proc.stdout else ""),
                              daemon=True)
    reader.start()
    reader.join(timeout)
    return found[0].strip() if found else ""


def _drain(proc: subprocess.Popen[str], log_path: Path) -> None:
    if proc.stdout is None:
        return
    for line in proc.stdout:
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"[stdout] {line}")


def _stop(proc: subprocess.Popen[str] | None) -> None:
    """Close stdin (serve and fakegh exit on that), then terminate, then kill."""
    if proc is None or proc.poll() is not None:
        return
    try:
        if proc.stdin is not None:
            proc.stdin.close()
    except OSError:
        pass
    try:
        proc.wait(STOP_TIMEOUT_S)
        return
    except subprocess.TimeoutExpired:
        proc.terminate()
    try:
        proc.wait(5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def _http(port: int, method: str, path: str, *, body: bytes | None = None, headers: Mapping[str, str] | None = None,
          timeout: float = 30.0, with_headers: bool = False):
    """One request to 127.0.0.1:``port`` with an exact ``Host``, straight (no proxy)."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
        conn.putheader("Host", f"127.0.0.1:{port}")
        for name, value in (headers or {}).items():
            conn.putheader(name, value)
        if body is not None:
            conn.putheader("Content-Length", str(len(body)))
        conn.endheaders(body)
        resp = conn.getresponse()
        data = resp.read()
        answer = {k.lower(): v for k, v in resp.getheaders()}
    finally:
        conn.close()
    return (resp.status, data, answer) if with_headers else (resp.status, data)


__all__ = [
    "APPS_DIR",
    "CLIPS_DIR_OPTION",
    "CONTRACT_CAPABILITIES",
    "FAKE_UV",
    "FINISHED",
    "LEAK_TOKENS",
    "HOOKS_MODULE",
    "LISTED_ONLY_ON",
    "NOTES",
    "NO_OPENH264",
    "OPENH264_FILE",
    "PACKAGE_INDEX_HOSTS",
    "REQUIRED_FILE",
    "RUN_ENDED",
    "BundledEngine",
    "Engine",
    "EventStream",
    "FakeGHProcess",
    "Harness",
    "Options",
    "Response",
    "not_listed_here",
    "note",
    "now_ms",
    "read_engine_env",
    "read_env_file",
    "read_words",
    "real_encoder_env",
    "required_here",
    "sim_only",
    "tail",
]

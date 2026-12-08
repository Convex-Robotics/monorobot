#!/usr/bin/env python3
"""Quick smoke of Run and Stop on the simulated SO-101 pair, with locally built starter apps.

Usage: ``uv run python scripts/e2e_sim.py --apps DIR [--full] [--keep]``, or ``--signed-in`` for the real store
with ``CONVEX_READ_TOKEN`` set. Everything runs in a scratch folder outside the real home, and serve must report
sim-only mode before the first step. Exit code 0 when every check passed, 1 when one failed, 2 when refused.
"""

from __future__ import annotations

import argparse
import base64
import http.client
import json
import os
import pwd
import queue
import re
import secrets
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.e2e import fake_uv  # noqa: E402

if TYPE_CHECKING:
    from monorobot.store.catalog import Catalog
    from tests.e2e.fakegh import FakeGH

APPS = ("teleop", "replay", "wave-hello", "wave-when-seen")
FOLLOWER_TYPE = "sim_so101_follower"
LEADER_TYPE = "sim_so101_leader"
CAMERA = "front"
SERVE_READY = "MONOROBOT_SERVE_READY"
# Nothing listens on port 9, so a web request there fails at once.
CLOSED_PORT_URL = "http://127.0.0.1:9"

# The shell's own Stop fallback fires after this.
STOP_ANSWER_MS = 300
TELEMETRY_WITHIN_S = 2.0
TELEOP_RUN_S = 3.0
PARK_STOP_AFTER_S = 1.0
PREVIEW_FRAMES = 3
HTTP_TIMEOUT_S = 30.0
# The simulated follower's log warnings: a goal far from its pose, and a goal it cut to stay near the arm.
BIG_GOAL = "single goal"
CUT_GOAL = "was cut to"
# Where a person left the leader before Teleop, motors off: over 100 degrees from the follower folded at rest.
LEADER_AWAY_DEG = [0.0, -40.0, 20.0, 20.0, 0.0]
NO_LEADER = re.compile(r"\bleader\b.*\b(not found|not used|without)\b", re.IGNORECASE)
ENDED = ("stopped", "exited", "failed")
JOB_ENDED = ("done", "failed", "cancelled")
JOB_ASKS = (*JOB_ENDED, "needs_confirmation")

ORG = "convex-robotics"
SIGNER = "e2e-maker"
APP_TOPIC = "monorobot-app"
UPDATE_APP = "wave-hello"
UPDATE_NOTES = "Waves a little longer."
DRIVER_FAMILY = "hf_so101"
CLIP_SECONDS = 5
CLIP_AFTER_S = 2.0
RANGE = (0, 1023)
REMIX_APP = "teleop"
REMIX_NAME = "teleop-mine"
PUBLISH_FIXTURE = ROOT / "tests" / "e2e" / "apps" / "publish-me"
# The publish check's lines in their order; a check leaves out the ones that don't apply.
CHECK_IDS = ("files", "name_version", "robots", "also_uses", "declared", "dependencies", "remix", "store", "built",
             "signed", "description", "online")
CHECK_STEPS = ["build", "manifest", "key", "robots", "online"]
COPY_IGNORED = ("dist", "__pycache__", ".git", ".venv", ".ruff_cache", ".pytest_cache")

# Credentials of whoever runs the script, never handed to serve. --signed-in passes the token under its own name.
REMOVED_ENV = ("GH_TOKEN", "GITHUB_TOKEN", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_ENTERPRISE_TOKEN",
               "GITHUB_ENTERPRISE_TOKEN", "CONVEX_READ_TOKEN", "CATALOG_READ_TOKEN", "RAS_SERVER_CATALOG_TOKEN",
               "VIRTUAL_ENV")
PROXY_ENV = ("HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "https_proxy", "http_proxy", "all_proxy")
GITHUB_URL_ENV = ("MONOROBOT_GITHUB_API_URL", "MONOROBOT_GITHUB_WEB_URL", "MONOROBOT_GITHUB_UPLOAD_URL")
STORE_URL_ENV = "MONOROBOT_STORE_URL"
KEPT_WITH_REAL_UV = ("MONOROBOT_UV", "MONOROBOT_PYTHON")

TOKEN_ENV = "CONVEX_READ_TOKEN"
SERVE_TOKEN_ENV = "MONOROBOT_GITHUB_TOKEN"
SEAM_ENV = (*GITHUB_URL_ENV, STORE_URL_ENV)
ACCOUNT_APP_KEYS = frozenset({"id", "owner", "repo", "private", "description", "latest_version", "robots", "listed",
                              "shared_by", "installed", "pushed_at"})
BY_HAND_ONLY = (
    f"--signed-in runs on the real GitHub and store with a read-only token, by hand only. It takes the token "
    f"from {TOKEN_ENV} alone, never from `gh auth token` or a saved sign-in, and {TOKEN_ENV} is not set"
)

NO_PROMPT = "none is expected here"
FIREWALL = "\"Do you want the application Python to accept incoming network connections?\""
ACCESSORY = "\"Allow accessory to connect?\" (a USB board; none should be in use in sim-only mode)"
LOCAL_NETWORK = "Python asking to find devices on your local network"
CAMERA_ACCESS = "camera access for your terminal (System Settings, Privacy and Security, Camera)"


class Fail(Exception):
    pass


class Refused(Exception):
    pass


class Timeout(Exception):
    def __init__(self, seconds: float, waiting_for: str) -> None:
        super().__init__(f"{waiting_for}: no answer within {seconds:g} s")
        self.seconds = seconds


def real_home() -> Path:
    """The user's home from the password database, whatever ``HOME`` says."""
    return Path(pwd.getpwuid(os.getuid()).pw_dir).resolve()


def check_outside_real_home(*paths: Path) -> None:
    home = real_home()
    for path in paths:
        resolved = path.expanduser().resolve()
        if resolved == home or home in resolved.parents:
            raise Refused(f"{resolved} is inside the real home {home}; use a scratch folder outside it")


def check_in_scratch(scratch: Scratch, env: Mapping[str, str]) -> None:
    root = scratch.root.resolve()
    for name in ("HOME", "MONOROBOT_HOME"):
        path = Path(env[name]).expanduser().resolve()
        if path != root and root not in path.parents:
            raise Refused(f"serve's {name} {path} is not in the scratch folder {root}")


def check_in_temp(path: Path) -> None:
    resolved = path.expanduser().resolve()
    temps = {Path(tempfile.gettempdir()).resolve(), Path("/tmp").resolve()}
    if not any(temp in resolved.parents for temp in temps):
        shown = " or ".join(sorted(str(temp) for temp in temps))
        raise Refused(f"--signed-in: the scratch folder {resolved} is not in a temp folder ({shown})")


def read_only_token(environ: Mapping[str, str]) -> str:
    token = (environ.get(TOKEN_ENV) or "").strip()
    if not token:
        raise Refused(BY_HAND_ONLY)
    if not token.isprintable() or any(char.isspace() for char in token):
        raise Refused(f"{TOKEN_ENV} holds spaces or control characters, so it is no GitHub token")
    return token


def github_seams(environ: Mapping[str, str]) -> dict[str, str]:
    from monorobot.switches import is_loopback_http

    given = {name: environ[name] for name in SEAM_ENV if environ.get(name)}
    if not given:
        return {}
    missing = [name for name in SEAM_ENV if name not in given]
    if missing:
        raise Refused(f"--signed-in: {', '.join(sorted(given))} is set without {', '.join(missing)}. Set the three "
                      f"MONOROBOT_GITHUB_*_URL and {STORE_URL_ENV} for a local fake GitHub and store, or none of "
                      "these for GitHub and the store themselves")
    bad = [name for name in SEAM_ENV if not is_loopback_http(given[name])]
    if bad:
        raise Refused(f"--signed-in: {', '.join(bad)} must be http://127.0.0.1:<port> or http://localhost:<port>, "
                      "a local fake GitHub and store")
    return {"MONOROBOT_TEST_SEAMS": "1", **given}


def scrub(text: str, secrets: tuple[str, ...]) -> str:
    for secret in secrets:
        if secret:
            text = text.replace(secret, "[token]")
    return text


def files_holding(root: Path, secrets: tuple[str, ...]) -> tuple[list[Path], int]:
    needles = [secret.encode("utf-8") for secret in secrets if secret]
    found: list[Path] = []
    read = 0
    for folder, _dirs, names in os.walk(root):
        for name in names:
            path = Path(folder) / name
            try:
                if path.is_symlink() or not path.is_file():
                    continue
                data = path.read_bytes()
            except OSError:
                continue
            read += 1
            if any(needle in data for needle in needles):
                found.append(path)
    return sorted(found), read


def sim_only(health: Any) -> bool:
    """Only ``"sim_only": true`` passes: this script moves robots, so a missing field is refused."""
    return isinstance(health, dict) and health.get("sim_only") is True


def newest_package(apps: Path, name: str) -> Path:
    from monorobot.store.catalog import version_sort_key

    dist = apps / name / "dist"
    found: list[tuple[tuple[int, tuple[int, ...]], Path]] = []
    for path in dist.glob(f"{name}-*.mrbot"):
        key = version_sort_key(path.name[len(name) + 1:-len(".mrbot")])
        # Only a release number, so not another app's package such as ``<name>-extra-...``.
        if key[1]:
            found.append((key, path))
    if not found:
        raise Fail(f"no {name}-<version>.mrbot in {dist}; build it with: monorobot build {apps / name}")
    return max(found)[1]


@dataclass(frozen=True)
class Scratch:
    root: Path

    @property
    def home(self) -> Path:
        return self.root / "home"

    @property
    def engine_home(self) -> Path:
        return self.home / ".monorobot"

    @property
    def logs(self) -> Path:
        return self.root / "logs"

    @property
    def serve_log(self) -> Path:
        return self.logs / "serve.log"

    @property
    def clips(self) -> Path:
        return self.root / "clips"

    @property
    def store(self) -> Path:
        return self.root / "store"

    @property
    def robots(self) -> Path:
        return self.home / "robots"


def environment(scratch: Scratch, *, real_uv: bool, uv_cache: Path | None, signed_in: bool = False) -> dict[str, str]:
    """Serve's environment: the scratch homes, the test switches, no token, nothing that can leave the machine.

    ``real_uv`` lets uv reach the package index; ``signed_in`` lets serve reach GitHub.
    """
    keep = KEPT_WITH_REAL_UV if real_uv else ()
    reach_out = real_uv or signed_in
    env = {k: v for k, v in os.environ.items()
           if k not in REMOVED_ENV and (not k.startswith("MONOROBOT_") or k in keep)
           and (reach_out or (k not in PROXY_ENV and k.upper() != "NO_PROXY"))}
    env.update({
        "HOME": str(scratch.home),
        "MONOROBOT_HOME": str(scratch.engine_home),
        "MONOROBOT_SIM_ONLY": "1",
        "MONOROBOT_FAKE_CAMERAS": "1",
        "MONOROBOT_FAKE_ENCODER": "1",
        "MONOROBOT_USB_WATCH": "0",
        "MONOROBOT_ENV_NO_ROBOT_EXTRAS": "1",
        "MONOROBOT_ENGINE_SOURCE": str(ROOT),
        "UV_CACHE_DIR": str(uv_cache or scratch.root / "uv-cache"),
        "GH_CONFIG_DIR": str(scratch.root / "gh"),
        "HF_HOME": str(scratch.root / "hf"),
        "HF_ENDPOINT": CLOSED_PORT_URL,
        "HF_LEROBOT_CALIBRATION": str(scratch.root / "calibration"),
        "PYTHONUNBUFFERED": "1",
    })
    if signed_in:
        env.update(github_seams(os.environ))
    else:
        env.update({
            "MONOROBOT_TEST_SEAMS": "1",
            **{name: f"{CLOSED_PORT_URL}/{name.split('_')[2].lower()}" for name in GITHUB_URL_ENV},
            STORE_URL_ENV: f"{CLOSED_PORT_URL}/store",
        })
    if real_uv:
        uv = env.get("MONOROBOT_UV") or shutil.which("uv")
        if not uv:
            raise Refused("--real-uv: no uv on the PATH (or set MONOROBOT_UV)")
        env["MONOROBOT_UV"] = uv
    else:
        wrapper = fake_uv.write_wrapper(scratch.root / "bin" / "uv", log=scratch.logs / "fake-uv.log",
                                        python=sys.executable)
        env["MONOROBOT_UV"] = str(wrapper)
    if reach_out:
        kept = env.get("NO_PROXY") or env.get("no_proxy") or ""
        env["NO_PROXY"] = env["no_proxy"] = ",".join(filter(None, (kept, "127.0.0.1,localhost")))
    else:
        env.update({name: CLOSED_PORT_URL for name in PROXY_ENV})
        env["NO_PROXY"] = env["no_proxy"] = "127.0.0.1,localhost"
    return env


def next_version(version: str) -> str:
    from monorobot.packaging.install import parse_release

    release, _prerelease = parse_release(version)
    if not release:
        raise Fail(f"{version!r} has no release number to raise")
    return ".".join(str(part) for part in (*release[:-1], release[-1] + 1))


def make_signing_key(folder: Path, login: str) -> tuple[Path, str]:
    from monorobot.packaging.signing import ssh_keygen

    folder.mkdir(parents=True, exist_ok=True)
    path = folder / login
    subprocess.run([ssh_keygen(), "-q", "-t", "ed25519", "-N", "", "-C", login, "-f", str(path)],
                   check=True, stdin=subprocess.DEVNULL, capture_output=True, timeout=30)
    return path, path.with_name(f"{login}.pub").read_text(encoding="utf-8").strip()


def build_next(source: Path, out: Path, *, version: str, author: str) -> Path:
    from monorobot.packaging.build import build_mrbot
    from monorobot.packaging.pyproject_edit import set_tool_value, set_value

    if not (source / "pyproject.toml").is_file():
        raise Fail(f"no pyproject.toml in {source}: --full builds {source.name}'s next version from its folder")
    project = out / f"{source.name}-{version}"
    shutil.copytree(source, project, ignore=shutil.ignore_patterns(*COPY_IGNORED))
    set_value(project / "pyproject.toml", ("project",), "version", version)
    set_tool_value(project / "pyproject.toml", "whats_new", UPDATE_NOTES)
    return build_mrbot(project, out_dir=out / "dist", author_handle=author)


@dataclass(frozen=True)
class Listed:
    key: str
    version: str


@dataclass(frozen=True)
class _Release:
    assets: dict[str, Path]
    entry: dict[str, Any]


def _release(catalog: Catalog | None, package: Path, key: Path, *, handle: str, published_at: str) -> _Release:
    from monorobot.packaging.hashing import sha256_file
    from monorobot.packaging.install import read_manifest
    from monorobot.packaging.signing import sign_file
    from monorobot.store.catalog import VersionEntry
    from monorobot.store.endpoints import DEFAULT_WEB_BASE
    from monorobot.store.push import catalog_version_entry

    manifest = read_manifest(package)
    signature = sign_file(package, key)
    digest, size = sha256_file(package)
    repo_url = f"{DEFAULT_WEB_BASE}/{handle}/{manifest.name}"
    mrbot_url = f"{repo_url}/releases/download/v{manifest.version}/{package.name}"
    sig_url = f"{mrbot_url}.sig"
    entry = catalog_version_entry(manifest, mrbot_url=mrbot_url, sig_url=sig_url, sha256=digest, size=size,
                                  signed_by=SIGNER, private=False, published_at=published_at)
    if catalog is not None:
        app = catalog.upsert_version(manifest, handle=handle, repo_url=repo_url, mrbot_url=mrbot_url, sha256=digest,
                                     size=size, sig_url=sig_url, published_at=published_at, signed_by=SIGNER)
        app.versions[manifest.version] = VersionEntry.from_dict(manifest.version, entry,
                                                                f"{handle}/{manifest.name}@{manifest.version}")
    return _Release({package.name: package, signature.name: signature}, entry)


class LocalStore:
    """``--full``'s store, on this computer only: fakegh's fake store listing the ``--apps`` packages."""

    def __init__(self, root: Path, apps: dict[str, Listed], next_version: str) -> None:
        self.root = root
        self.apps = apps
        self.next_version = next_version
        self._server: FakeGH | None = None
        self._log: IO[str] | None = None
        self._lock = threading.Lock()

    @classmethod
    def build(cls, root: Path, apps: Path) -> LocalStore:
        from monorobot.packaging.install import read_manifest
        from monorobot.store.catalog import Catalog
        from tests.e2e.fakegh import GHState

        packages = root / "packages"
        packages.mkdir(parents=True)
        key, public = make_signing_key(root / "keys", SIGNER)
        gh = GHState(root / "fakegh")
        gh.user(SIGNER, keys=[public], signing_keys=[public])
        catalog = Catalog()
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        handles = {ORG}
        listed: dict[str, Listed] = {}
        for name in APPS:
            built = newest_package(apps, name)
            package = packages / built.name
            # Signed in the copy: the seed folder is only read.
            shutil.copy2(built, package)
            manifest = read_manifest(package)
            handle = manifest.author.handle or ORG
            handles.add(handle)
            gh.repo(handle, name, private=False, topics=[APP_TOPIC], description=manifest.description)
            release = _release(catalog, package, key, handle=handle, published_at=now)
            gh.release(handle, name, f"v{manifest.version}", release.assets, author=SIGNER, created_at=now)
            listed[name] = Listed(f"{handle}/{name}", manifest.version)

        update = listed[UPDATE_APP]
        handle = update.key.split("/", 1)[0]
        version = next_version(update.version)
        package = build_next(apps / UPDATE_APP, packages / "next", version=version, author=handle)
        release = _release(None, package, key, handle=handle, published_at=now)
        gh.stage(update.key, version, owner=handle, repo=UPDATE_APP, assets=release.assets, author=SIGNER,
                 catalog_app=update.key, catalog_entry=release.entry, created_at=now)

        for each in sorted(handles):
            gh.org(each, members=[SIGNER], public_members=[SIGNER])
        gh.store_catalog(catalog.to_dict())
        return cls(root, listed, version)


    def start(self, log: Path) -> None:
        from tests.e2e.fakegh import FakeGH

        self._log = log.open("a", encoding="utf-8")
        self._server = FakeGH(self.root / "fakegh", log=self._write).start()

    def _write(self, line: str) -> None:
        with self._lock:
            if self._log is not None:
                self._log.write(line + "\n")
                self._log.flush()

    def stop(self) -> None:
        if self._server is not None:
            self._server.stop()
            self._server = None
        with self._lock:
            if self._log is not None:
                self._log.close()
                self._log = None

    @property
    def server(self) -> FakeGH:
        if self._server is None:
            raise Fail("the local catalog's fakegh is not running")
        return self._server

    @property
    def url(self) -> str:
        return self.server.url

    def serve_env(self) -> dict[str, str]:
        base = self.server.base
        return {
            "MONOROBOT_TEST_SEAMS": "1",
            "MONOROBOT_GITHUB_API_URL": base("api"),
            "MONOROBOT_GITHUB_WEB_URL": base("web"),
            "MONOROBOT_GITHUB_UPLOAD_URL": base("uploads"),
            STORE_URL_ENV: base("store"),
        }

    def publish_update(self) -> None:
        key = self.apps[UPDATE_APP].key
        body = json.dumps({"key": key, "version": self.next_version}).encode("utf-8")
        conn = http.client.HTTPConnection("127.0.0.1", self.server.server.port, timeout=HTTP_TIMEOUT_S)
        try:
            conn.request("POST", "/_control/publish", body=body, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            answer = resp.read()
        finally:
            conn.close()
        if resp.status != 200:
            raise Fail(f"fakegh would not release {key} {self.next_version}: {resp.status} {_short(answer)}")


@dataclass
class Step:
    seconds: float
    prompts: tuple[str, ...] = (NO_PROMPT,)
    began: float = field(default_factory=time.monotonic)

    @property
    def deadline(self) -> float:
        return self.began + self.seconds

    def left(self, most: float = 10.0) -> float:
        return max(0.2, min(most, self.deadline - time.monotonic()))

    def until(self, check: Callable[[], Any], what: str, *, every: float = 0.05,
              within: float | None = None) -> Any:
        deadline = self.deadline if within is None else min(self.deadline, time.monotonic() + within)
        while True:
            value = check()
            if value:
                return value
            if time.monotonic() >= deadline:
                raise Timeout(within if within is not None else self.seconds, what)
            time.sleep(every)


class Serve:
    """Serve with ``--shell-key-stdin``; its stdin stays open, so serve stops every run if this script dies."""

    def __init__(self, scratch: Scratch, env: Mapping[str, str], *,
                 secret_env: Mapping[str, str] | None = None) -> None:
        self.scratch = scratch
        self.env = dict(env)
        self._secret_env = dict(secret_env or {})
        self.proc: subprocess.Popen[str] | None = None
        self.port = 0
        self.token = ""
        self.shell_key = secrets.token_urlsafe(32)

    def start(self, step: Step) -> None:
        self.scratch.logs.mkdir(parents=True, exist_ok=True)
        with self.scratch.serve_log.open("a", encoding="utf-8") as log:
            self.proc = subprocess.Popen(
                [sys.executable, "-m", "monorobot", "serve", "--shell-key-stdin",
                 "--clips-dir", str(self.scratch.clips)],
                cwd=self.scratch.root, env={**self.env, **self._secret_env}, stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=log, text=True,
            )
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(self.shell_key + "\n")
        self.proc.stdin.flush()
        lines: queue.Queue[str] = queue.Queue()
        out = self.proc.stdout

        # Keep reading after the ready line, so serve never blocks on a full pipe.
        def drain() -> None:
            for line in iter(out.readline, ""):
                lines.put(line)
            lines.put("")

        threading.Thread(target=drain, daemon=True, name="e2e-sim-serve-out").start()
        try:
            line = lines.get(timeout=step.left(step.seconds))
        except queue.Empty:
            raise Timeout(step.seconds, "serve's ready line") from None
        parts = line.split()
        if len(parts) != 3 or parts[0] != SERVE_READY:
            raise Fail(f"serve did not start (exit code {self.proc.poll()}): {line.strip()!r}")
        self.port, self.token = int(parts[1]), parts[2]

    @property
    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def call(self, method: str, path: str, body: Any = None, *, shell: bool = False,
             timeout: float = HTTP_TIMEOUT_S) -> tuple[int, Any]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            headers = {"Authorization": f"Bearer {self.token}"}
            if shell:
                headers["X-Shell-Key"] = self.shell_key
            data = None
            if body is not None:
                data = json.dumps(body).encode("utf-8")
                headers["Content-Type"] = "application/json"
            conn.request(method, path, body=data, headers=headers)
            resp = conn.getresponse()
            raw = resp.read()
        finally:
            conn.close()
        try:
            return resp.status, json.loads(raw) if raw else None
        except ValueError:
            return resp.status, raw.decode("utf-8", "replace")

    def ok(self, method: str, path: str, body: Any = None, *, want: int = 200, **kwargs: Any) -> Any:
        status, answer = self.call(method, path, body, **kwargs)
        if status != want:
            raise Fail(f"{method} {path} answered {status}: {_short(answer)}")
        return answer

    def fetch(self, path: str, headers: Mapping[str, str]) -> tuple[int, dict[str, str], bytes]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=HTTP_TIMEOUT_S)
        try:
            conn.request("GET", path, headers={"Authorization": f"Bearer {self.token}", **headers})
            resp = conn.getresponse()
            return resp.status, {name.lower(): value for name, value in resp.getheaders()}, resp.read()
        finally:
            conn.close()

    def refusal(self, method: str, path: str, body: Any = None) -> tuple[int, dict[str, Any]]:
        status, answer = self.call(method, path, body)
        if status < 400 or not isinstance(answer, dict) or not isinstance(answer.get("error"), dict):
            raise Fail(f"{method} {path} answered {status}: {_short(answer)}")
        return status, answer["error"]


    def run(self, run_id: str) -> dict[str, Any]:
        return self.ok("GET", f"/v0/runs/{run_id}")["run"]

    def robot(self, robot_id: str) -> dict[str, Any]:
        return self.ok("GET", f"/v0/robots/{robot_id}")["robot"]

    def job(self, job_id: str) -> dict[str, Any]:
        return self.ok("GET", f"/v0/jobs/{job_id}")["job"]

    def log_lines(self, run_id: str) -> list[dict[str, Any]]:
        return list(self.ok("GET", f"/v0/runs/{run_id}/log?tail=2000")["lines"])

    def stop_all(self, robot_id: str | None = None, source: str = "menu") -> tuple[float, dict[str, Any]]:
        began = time.perf_counter()
        answer = self.ok("POST", "/v0/stop", {"robot_id": robot_id, "source": source}, shell=True)
        return (time.perf_counter() - began) * 1000, answer


    def close(self, wait: float = 20.0) -> int | None:
        if self.proc is None:
            return None
        if self.running and self.port:
            try:
                self.call("POST", "/v0/shutdown", {}, shell=True, timeout=5.0)
            except (OSError, http.client.HTTPException):
                pass
        if self.proc.stdin is not None:
            try:
                self.proc.stdin.close()
            except OSError:
                pass
        for sig in (None, signal.SIGTERM, signal.SIGKILL):
            if sig is not None and self.proc.poll() is None:
                self.proc.send_signal(sig)
            try:
                return self.proc.wait(timeout=wait if sig is None else 5.0)
            except subprocess.TimeoutExpired:
                continue
        return self.proc.poll()


class Events:
    def __init__(self, serve: Serve, topics: str) -> None:
        self.sock = socket.create_connection(("127.0.0.1", serve.port), timeout=10)
        key = base64.b64encode(os.urandom(16)).decode()
        head = (f"GET /v0/events?topics={topics} HTTP/1.1\r\nHost: 127.0.0.1:{serve.port}\r\n"
                f"Upgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {key}\r\n"
                f"Sec-WebSocket-Version: 13\r\nAuthorization: Bearer {serve.token}\r\n\r\n")
        self.sock.sendall(head.encode("ascii"))
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise Fail("the events stream closed before it opened")
            buf += chunk
        answer, _, self._buf = buf.partition(b"\r\n\r\n")
        status = answer.split(b"\r\n", 1)[0].decode("latin-1")
        if " 101 " not in f"{status} ":
            raise Fail(f"the events stream was refused: {status}")
        self.sock.settimeout(None)
        self.messages: list[tuple[float, dict[str, Any]]] = []
        self._lock = threading.Lock()
        threading.Thread(target=self._read, daemon=True, name="e2e-sim-events").start()

    def _exactly(self, n: int) -> bytes:
        while len(self._buf) < n:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise EOFError
            self._buf += chunk
        out, self._buf = self._buf[:n], self._buf[n:]
        return out

    def _read(self) -> None:
        try:
            while True:
                first, second = self._exactly(2)
                size = second & 0x7F
                if size == 126:
                    size = struct.unpack("!H", self._exactly(2))[0]
                elif size == 127:
                    size = struct.unpack("!Q", self._exactly(8))[0]
                payload = self._exactly(size)
                opcode = first & 0x0F
                if opcode == 0x1:
                    message = json.loads(payload)
                    with self._lock:
                        self.messages.append((time.monotonic(), message))
                elif opcode == 0x9:
                    self._send(0xA, payload)
                elif opcode == 0x8:
                    return
        except (OSError, EOFError, ValueError):
            return

    def _send(self, opcode: int, payload: bytes) -> None:
        mask = os.urandom(4)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        self.sock.sendall(bytes([0x80 | opcode, 0x80 | len(payload)]) + mask + masked)

    def seen(self, topic: str | None = None) -> list[tuple[float, dict[str, Any]]]:
        with self._lock:
            return [(at, m) for at, m in self.messages if topic is None or m.get("topic") == topic]

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass


def preview_frames(serve: Serve, path: str, count: int, step: Step) -> int:
    conn = http.client.HTTPConnection("127.0.0.1", serve.port, timeout=step.left(step.seconds))
    try:
        try:
            conn.request("GET", path, headers={"Authorization": f"Bearer {serve.token}"})
            resp = conn.getresponse()
        except TimeoutError:
            raise Timeout(step.seconds, f"the answer to GET {path}") from None
        if resp.status != 200:
            raise Fail(f"GET {path} answered {resp.status}: {_short(resp.read(2000))}")
        frames = 0
        while frames < count:
            if time.monotonic() >= step.deadline:
                raise Timeout(step.seconds, f"{count} preview pictures ({frames} came)")
            try:
                line = resp.readline()
            except TimeoutError:
                raise Timeout(step.seconds, f"{count} preview pictures ({frames} came)") from None
            if not line:
                raise Fail(f"the preview ended after {frames} pictures")
            if line.strip() != b"--mrframe":
                continue
            length = None
            while (header := resp.readline()).strip():
                name, _, value = header.decode("latin-1").partition(":")
                if name.strip().lower() == "content-length":
                    length = int(value.strip())
            if length is None:
                raise Fail("a preview part came without Content-Length")
            if resp.read(length)[:2] == b"\xff\xd8":
                frames += 1
        return frames
    finally:
        conn.close()


def our_process(pid: int) -> bool:
    """``pid`` is alive and still monorobot's: the system may have given it to another program since."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return False
    found = subprocess.run(["ps", "-o", "command=", "-p", str(pid)], capture_output=True, text=True, check=False)
    return "monorobot" in found.stdout


def _short(value: Any, most: int = 300) -> str:
    text = value if isinstance(value, str) else json.dumps(value) if not isinstance(value, bytes) else value.decode(
        "utf-8", "replace")
    return text if len(text) <= most else text[:most] + "..."


def _fmt_ms(ms: float) -> str:
    return f"{ms:.0f} ms"


def look_for(prompts: tuple[str, ...]) -> str:
    waiting = [prompt for prompt in prompts if prompt != NO_PROMPT]
    if not waiting:
        return "No macOS prompt is expected at this step: see serve's log"
    return f"Look for a macOS prompt ({'; '.join(waiting)}), answer it, then run again"


class Flow:
    # Never printed: --signed-in's token.
    secrets: tuple[str, ...] = ()

    def __init__(self, serve: Serve, apps: Path | None, scratch: Scratch, *, full: bool = False,
                 signed_in: bool = False, secrets: tuple[str, ...] = ()) -> None:
        self.serve = serve
        self.apps = apps
        self.scratch = scratch
        self.full = full
        self.signed_in = signed_in
        self.secrets = tuple(secret for secret in secrets if secret)
        self.login = ""
        self.passed = 0
        self.failed = 0
        self.dirty = False
        self.follower = ""
        self.leader = ""
        self.teleop: str | None = None
        self.park: dict[str, Any] | None = None
        self.camera_run: str | None = None
        self.store: LocalStore | None = None
        self.clip: dict[str, Any] | None = None


    def check(self, name: str, seconds: float, prompts: tuple[str, ...], work: Callable[[Step], str]) -> bool:
        if self.dirty:
            self.settle()
        step = Step(seconds, prompts)
        try:
            detail = work(step)
        except Timeout as exc:
            self._fail(name, f"{exc}. {look_for(step.prompts)}")
            return False
        except TimeoutError:
            self._fail(name, f"serve did not answer within {HTTP_TIMEOUT_S:g} s. {look_for(step.prompts)}")
            return False
        except Fail as exc:
            self._fail(name, str(exc))
            return False
        except (OSError, http.client.HTTPException) as exc:
            self._fail(name, f"serve gave no answer: {exc!r}")
            return False
        except Refused:
            raise
        except Exception as exc:  # noqa: BLE001 - an answer of another shape fails this check, not the whole run
            self._fail(name, f"unexpected: {exc!r}")
            return False
        print(f"PASS {name}: {scrub(detail, self.secrets)}", flush=True)
        self.passed += 1
        return True

    def _fail(self, name: str, why: str) -> None:
        print(f"FAIL {name}: {scrub(why, self.secrets)}", flush=True)
        self.failed += 1
        self.dirty = True

    def settle(self) -> None:
        self.dirty = False
        for attempt in (1, 2):
            if not self.serve.running:
                return
            try:
                runs = self.serve.ok("GET", "/v0/runs?active=1")["runs"]
                jobs = self.serve.ok("GET", "/v0/jobs?active=1")["jobs"]
                if runs or any(job["kind"] == "park" for job in jobs):
                    self.serve.stop_all(source="menu")
                Step(20.0).until(lambda: not self.serve.ok("GET", "/v0/runs?active=1")["runs"], "the runs to end")
                for robot_id in (self.follower, self.leader):
                    if robot_id and not self.serve.robot(robot_id)["connected"]:
                        self.simulate(robot_id, "plug")
                return
            except (Fail, Timeout, OSError, http.client.HTTPException) as exc:
                _say(f"e2e_sim: could not put the robots back after a failed check (try {attempt}): {exc}")


    def start_run(self, app: str, **body: Any) -> dict[str, Any]:
        run = self.serve.ok("POST", "/v0/runs", {"app": app, "robot_id": self.follower, **body})["run"]
        if run["state"] != "starting":
            raise Fail(f"{app} started as {run['state']}")
        return run

    def wait_running(self, step: Step, run_id: str) -> dict[str, Any]:
        run = step.until(lambda: (r := self.serve.run(run_id))["state"] != "starting" and r,
                         f"run {run_id} to reach running")
        if run["state"] != "running":
            raise Fail(f"run {run_id} is {run['state']} (cause {_short(run['cause'])}) instead of running")
        return run

    def wait_ended(self, step: Step, run_id: str, within: float | None = None) -> dict[str, Any]:
        return step.until(lambda: (r := self.serve.run(run_id))["state"] in ENDED and r,
                          f"run {run_id} to end", within=within)

    def wait_robot(self, step: Step, robot_id: str, state: str, within: float = 10.0) -> dict[str, Any]:
        try:
            return step.until(lambda: (r := self.serve.robot(robot_id))["state"] == state and r,
                              f"{robot_id} to read {state}", within=within)
        except Timeout:
            raise Fail(f"{robot_id} reads {self.serve.robot(robot_id)['state']}, not {state}") from None

    def wait_job(self, step: Step, job_id: str, until: tuple[str, ...] = JOB_ENDED) -> dict[str, Any]:
        return step.until(lambda: (j := self.serve.job(job_id))["state"] in until and j, f"job {job_id} to end")

    def job_done(self, step: Step, job: dict[str, Any]) -> dict[str, Any]:
        job = self.wait_job(step, job["id"], JOB_ASKS)
        if job["state"] == "needs_confirmation":
            reasons = (job["confirmation"] or {}).get("reasons")
            self.serve.call("POST", f"/v0/jobs/{job['id']}/cancel", {})
            raise Fail(f"the {job['kind']} job stopped to ask ({reasons}); it was cancelled")
        if job["state"] != "done":
            raise Fail(f"the {job['kind']} job ended {job['state']} at {job['step']!r}: {_short(job['error'])}")
        return job

    def app(self, name: str) -> dict[str, Any]:
        found = next((a for a in self.serve.ok("GET", "/v0/apps")["apps"] if a["name"] == name), None)
        if found is None:
            raise Fail(f"{name} is not installed")
        return found

    def big_goals(self, run_id: str) -> list[str]:
        return [line["text"] for line in self.serve.log_lines(run_id) if BIG_GOAL in line["text"]]

    def simulate(self, robot_id: str, event: str) -> dict[str, Any]:
        return self.serve.ok("POST", f"/v0/robots/{robot_id}/simulate", {"event": event})["robot"]


    def run_all(self) -> None:
        if self.signed_in:
            self.signed_in_checks()
            return
        if not self.setup():
            return
        self.teleop_checks()
        self.stop_checks()
        self.park_checks()
        self.check("Wave hello runs to its end", 120.0, (ACCESSORY, LOCAL_NETWORK), self.wave_hello)
        self.check("Replay runs with its leader unplugged", 120.0, (ACCESSORY, LOCAL_NETWORK), self.replay_no_leader)
        self.camera_checks()
        if self.full:
            self.full_checks()
        self.check("shutdown leaves no app process", 90.0, (ACCESSORY, LOCAL_NETWORK), self.shutdown)

    def full_checks(self) -> None:
        self.clip_checks()
        self.check("the SO-101 driver gets ready without robot extras", 600.0, (NO_PROMPT,), self.driver)
        self.update_checks()
        self.check("remix teleop", 30.0, (NO_PROMPT,), self.remix)
        self.check("a publish check of a fixture folder offline", 120.0, (NO_PROMPT,), self.publish_check)

    def setup(self) -> bool:
        if not self.check("simulated follower and leader added", 20.0, (NO_PROMPT,), self.add_pair):
            return False
        if self.full and not self.check("serve reads the local catalog", 30.0, (NO_PROMPT,), self.reads_store):
            return False
        for app in APPS:
            if self.full and app == UPDATE_APP:
                installed = self.check(f"install {app}", 600.0, (NO_PROMPT,), self.install_with_sheet)
            else:
                installed = self.check(f"install {app}", 120.0, (NO_PROMPT,),
                                       lambda step, app=app: self.install(step, app))
            if not installed:
                return False
        for app in APPS:
            if not self.check(f"environment for {app}", 600.0, (NO_PROMPT,),
                              lambda step, app=app: self.environment(step, app)):
                return False
        return True

    def add_pair(self, step: Step) -> str:
        follower = self.serve.ok("POST", "/v0/robots", {"via": "sim", "type": FOLLOWER_TYPE})["robot"]
        leader = self.serve.ok("POST", "/v0/robots", {"via": "sim", "type": LEADER_TYPE})["robot"]
        for robot in (follower, leader):
            if not (robot["connected"] and robot["runnable"] and robot["via"] == "sim"):
                raise Fail(f"{robot['id']} is not a connected, runnable simulated arm: {_short(robot)}")
        self.follower, self.leader = follower["id"], leader["id"]
        return f"{self.follower} and {self.leader}"

    def app_folders(self) -> Path:
        if self.apps is None:
            raise Fail("no --apps folder")
        return self.apps

    def install(self, step: Step, app: str) -> str:
        mrbot = newest_package(self.app_folders(), app)
        done = subprocess.run(
            [sys.executable, "-m", "monorobot", "install", str(mrbot)], cwd=self.scratch.root, env=self.serve.env,
            capture_output=True, text=True, timeout=step.left(step.seconds), check=False,
        )
        if done.returncode != 0:
            raise Fail(f"monorobot install {mrbot} exited {done.returncode}: {_short(done.stderr or done.stdout)}")
        listed = step.until(lambda: next((a for a in self.serve.ok("GET", "/v0/apps")["apps"]
                                          if a["name"] == app), None), f"{app} in GET /v0/apps")
        if not listed["ok"]:
            raise Fail(f"{app} is installed but broken: {listed['problem']}")
        return f"{app} {listed['version']} from {mrbot}"


    def set_up_store(self, step: Step) -> str:
        try:
            self.store = LocalStore.build(self.scratch.store, self.app_folders())
            self.store.start(self.scratch.logs / "fakegh.log")
        except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as exc:
            raise Fail(f"the local catalog could not be made: {exc}") from exc
        self.serve.env.update(self.store.serve_env())
        update = self.store.apps[UPDATE_APP]
        return (f"{len(self.store.apps)} apps signed by {SIGNER} with a key made for this run, served by fakegh at "
                f"{self.store.url}; {update.key} {self.store.next_version} waits to be released")

    def reads_store(self, step: Step) -> str:
        assert self.store is not None
        catalog = self.serve.ok("GET", "/v0/catalog?refresh=1")
        found = sorted(app["id"] for app in catalog["apps"])
        listed = sorted(app.key for app in self.store.apps.values())
        if found != listed:
            raise Fail(f"GET /v0/catalog lists {found}, not {listed}")
        if (catalog["access"], catalog["private"]) != ("anonymous", False):
            raise Fail(f"the catalog was read {catalog['access']}, private {catalog['private']}: signed out, a public "
                       "store is expected")
        return f"{', '.join(found)}, read signed out ({catalog['source']})"

    def install_with_sheet(self, step: Step) -> str:
        assert self.store is not None
        listed = self.store.apps[UPDATE_APP]
        sheet = self.serve.ok("GET", f"/v0/catalog/{listed.key}/preview?robot_id={self.follower}")
        if (sheet["version"], sheet["source"], sheet["listed"], sheet["signed_by"]) != (
                listed.version, "catalog", True, SIGNER):
            raise Fail(f"the sheet: {_short(sheet)}")
        confirm = sheet["confirm"]
        if not confirm["required"] or "first_install" not in confirm["reasons"]:
            raise Fail(f"a first install's sheet must ask: {confirm}")
        if (sheet["target"] or {}).get("robot_id") != self.follower:
            raise Fail(f"the sheet's robot is {sheet['target']}, not {self.follower}")
        job = self.serve.ok("POST", "/v0/apps/install", {
            "ref": listed.key, "version": None, "robot_id": self.follower, "replace": False,
            "accepted": sheet["digest"]}, want=202)["job"]
        job = self.job_done(step, job)
        if job["result"]["version"] != listed.version:
            raise Fail(f"it installed {job['result']}")
        app = self.app(UPDATE_APP)
        origin = app["origin"]
        if (app["key"], origin["source"], origin["via"], origin["robot_id"]) != (
                listed.key, "store", "app", self.follower):
            raise Fail(f"{UPDATE_APP} reads key {app['key']}, origin {_short(origin)}")
        if app["env"]["state"] != "ready":
            raise Fail(f"its environment is {app['env']['state']}: {_short(app['env']['error'])}")
        if not (self.scratch.engine_home / ".installed-once").is_file():
            raise Fail("no .installed-once after the first install from the store")
        reasons = ", ".join(confirm["reasons"])
        return (f"{listed.key} {listed.version} from the local catalog: the sheet asked ({reasons}), its digest went "
                f"with the install, which asked nothing more; installed from the app for {self.follower}, "
                "environment ready")

    def environment(self, step: Step, app: str) -> str:
        job = self.serve.ok("POST", f"/v0/apps/{app}/env", {}, want=202)["job"]
        job = self.wait_job(step, job["id"])
        if job["state"] != "done":
            raise Fail(f"the env job ended {job['state']}: {_short(job['error'])}")
        env = next(a for a in self.serve.ok("GET", "/v0/apps")["apps"] if a["name"] == app)["env"]
        if env["state"] != "ready":
            raise Fail(f"{app}'s environment is {env['state']}: {_short(env['error'])}")
        return f"ready ({env['key']})"


    def teleop_checks(self) -> None:
        events: Events | None = None
        try:
            try:
                events = Events(self.serve, "runs,run/*/telemetry")
            except (OSError, Fail) as exc:
                self._fail("Teleop runs on the pair", f"the events stream would not open: {exc}")
                return
            self.leave_the_leader_away()
            if not self.check("Teleop runs on the pair", 90.0, (ACCESSORY, LOCAL_NETWORK), self.teleop_runs):
                return
            self.check("leader and follower telemetry within 2 s", 10.0, (LOCAL_NETWORK,),
                       lambda step: self.telemetry(step, events))
            self.check("the leader reads guiding", 10.0, (NO_PROMPT,), self.guiding)
            self.check("Teleop moves are paced", 20.0, (NO_PROMPT,), self.teleop_paced)
        finally:
            if events is not None:
                events.close()

    def leave_the_leader_away(self) -> None:
        from monorobot.hal.sim.state import update_state

        path = self.scratch.engine_home / "sim" / f"{self.leader}.json"
        update_state(path, {"joints_deg": list(LEADER_AWAY_DEG), "torque": "off", "held": False})

    def teleop_runs(self, step: Step) -> str:
        run = self.start_run("teleop", also={"leader": self.leader})
        self.teleop = run["id"]
        run = self.wait_running(step, run["id"])
        if run["peers"].get("leader", {}).get("robot_id") != self.leader:
            raise Fail(f"the run's peers are {_short(run['peers'])}")
        return f"{run['id']} running in {(run['running_at'] - run['started_at']) / 1000:.1f} s"

    def telemetry(self, step: Step, events: Events) -> str:
        run_id = self.teleop
        topic = f"run/{run_id}/telemetry"

        def running_at() -> float | None:
            return next((at for at, m in events.seen("runs")
                         if m["data"]["run"]["id"] == run_id and m["data"]["run"]["state"] == "running"), None)

        began = step.until(running_at, "the run's running event")
        step.until(lambda: time.monotonic() >= began + TELEMETRY_WITHIN_S + 0.2, "2 s of telemetry", every=0.1)
        frames = [(at, m["data"]) for at, m in events.seen(topic) if at <= began + TELEMETRY_WITHIN_S]
        main = [data for _, data in frames if data["role"] == "main"]
        leader = [data for _, data in frames if data["role"] == "leader"]
        if not main or not leader:
            raise Fail(f"in 2 s: {len(main)} follower and {len(leader)} leader telemetry frames")
        poses = {tuple(round(j["deg"], 2) for j in data["joints"]) for data in leader}
        if len(poses) < 2:
            raise Fail(f"the leader's {len(leader)} frames all show one pose: it doesn't tick")
        return f"{len(main)} follower and {len(leader)} leader frames, the leader moving"

    def guiding(self, step: Step) -> str:
        leader = self.wait_robot(step, self.leader, "guiding")
        follower = self.serve.robot(self.follower)
        if follower["state"] != "running":
            raise Fail(f"the follower reads {follower['state']}, not running")
        return f"{leader['id']} guiding, {follower['id']} running, run {leader['run_id']}"

    def teleop_paced(self, step: Step) -> str:
        run = self.serve.run(self.teleop or "")
        step.until(lambda: time.time() * 1000 >= run["running_at"] + TELEOP_RUN_S * 1000, "Teleop to move", every=0.1)
        if self.serve.run(run["id"])["state"] != "running":
            raise Fail(f"Teleop ended: {_short(self.serve.run(run['id']))}")
        lines = [line["text"] for line in self.serve.log_lines(run["id"])]
        found = [text for text in lines if BIG_GOAL in text]
        if found:
            raise Fail(f"{len(found)} goal(s) far from the arm's pose: {found[0]}")
        cut = next((text for text in lines if CUT_GOAL in text), None)
        how = f"; the follower kept the far ones near it: {cut!r}" if cut else ""
        return f"no goal far from the arm's pose in {TELEOP_RUN_S:g} s, the leader starting far from it{how}"


    def stop_checks(self) -> None:
        if not self.check("POST /v0/stop answers in under 300 ms", 20.0, (NO_PROMPT,), self.stop):
            return
        if self.check("after Stop the follower holds", 20.0, (NO_PROMPT,), self.holds_after_stop):
            self.check("Keep holding", 10.0, (NO_PROMPT,), self.keep_holding)

    def stop(self, step: Step) -> str:
        if self.teleop is None or self.serve.run(self.teleop)["state"] != "running":
            raise Fail("no running Teleop to stop: an earlier check failed")
        ms, answer = self.serve.stop_all()
        if self.teleop not in answer["runs"]:
            raise Fail(f"the answer leaves Teleop out: {_short(answer)}")
        if ms >= STOP_ANSWER_MS:
            raise Fail(f"answered in {_fmt_ms(ms)}")
        return f"answered in {_fmt_ms(ms)}, runs {answer['runs']}, robots {answer['robots']}"

    def holds_after_stop(self, step: Step) -> str:
        run = self.wait_ended(step, self.teleop or "")
        if (run["state"], run["stopped_by"], run["after"]) != ("stopped", "menu", "holding"):
            raise Fail(f"Teleop ended {run['state']} by {run['stopped_by']}, after {run['after']}")
        robot = self.wait_robot(step, self.follower, "holding")
        return f"Teleop stopped by menu, {robot['id']} holding"

    def keep_holding(self, step: Step) -> str:
        robot = self.serve.ok("POST", f"/v0/robots/{self.follower}/keep-holding", {})["robot"]
        if not robot["kept"] or robot["state"] != "holding":
            raise Fail(f"{robot['id']} reads {robot['state']}, kept {robot['kept']}")
        return f"{robot['id']} holding, kept"


    def park_checks(self) -> None:
        if not self.check("a park starts and a second one is refused", 20.0, (NO_PROMPT,), self.park_twice):
            return
        self.check("Stop 1 s into a park leaves the arm holding", 30.0, (NO_PROMPT,), self.park_stopped)
        self.check("a park to the end leaves the arm resting", 60.0, (NO_PROMPT,), self.park_to_rest)

    def park_twice(self, step: Step) -> str:
        robot = self.serve.robot(self.follower)
        if robot["state"] != "holding":
            raise Fail(f"{robot['id']} reads {robot['state']}: there is nothing to lower")
        job = self.serve.ok("POST", f"/v0/robots/{self.follower}/park", {}, want=202)["job"]
        self.park = {"id": job["id"], "at": time.monotonic()}
        status, error = self.serve.refusal("POST", f"/v0/robots/{self.follower}/park", {})
        if (status, error["code"]) != (409, "robot_in_use") or (error.get("info") or {}).get("job_id") != job["id"]:
            raise Fail(f"the second park answered {status} {_short(error)}")
        return f"park {job['id']} {job['state']}; the second one 409 robot_in_use"

    def park_stopped(self, step: Step) -> str:
        if self.park is None:
            raise Fail("no park to stop: an earlier check failed")
        job_id = self.park["id"]
        step.until(lambda: time.monotonic() >= self.park["at"] + PARK_STOP_AFTER_S, "1 s into the park", every=0.02)
        ms, answer = self.serve.stop_all(self.follower)
        if answer["parks_cancelled"] != [job_id] or self.follower not in answer["robots"]:
            raise Fail(f"the Stop's answer: {_short(answer)} (park {self.serve.job(job_id)['state']})")
        job = self.wait_job(step, job_id)
        if job["state"] != "cancelled":
            raise Fail(f"the park ended {job['state']}")
        robot = self.wait_robot(step, self.follower, "holding")
        return f"answered in {_fmt_ms(ms)}, park cancelled, {robot['id']} holding"

    def park_to_rest(self, step: Step) -> str:
        job = self.serve.ok("POST", f"/v0/robots/{self.follower}/park", {}, want=202)["job"]
        job = self.wait_job(step, job["id"])
        if job["state"] != "done":
            raise Fail(f"the park ended {job['state']}: {_short(job['error'])}")
        robot = self.wait_robot(step, self.follower, "ready")
        if robot["kept"]:
            raise Fail(f"{robot['id']} still reads kept after the park")
        return f"park {job['id']} done, {robot['id']} ready (folded, torque off)"


    def wave_hello(self, step: Step) -> str:
        run = self.start_run("wave-hello")
        self.wait_running(step, run["id"])
        run = self.wait_ended(step, run["id"])
        if (run["state"], run["after"]) != ("exited", "resting"):
            raise Fail(f"it ended {run['state']} (cause {_short(run['cause'])}), after {run['after']}")
        found = self.big_goals(run["id"])
        if found:
            raise Fail(f"{len(found)} goal(s) far from the arm's pose: {found[0]}")
        robot = self.wait_robot(step, self.follower, "ready")
        took = (run["ended_at"] - run["running_at"]) / 1000
        return f"exited after {took:.1f} s, resting, paced; {robot['id']} ready"

    def replay_no_leader(self, step: Step) -> str:
        unplugged = self.simulate(self.leader, "unplug")
        if unplugged["connected"]:
            raise Fail(f"{self.leader} still reads connected")
        try:
            run = self.start_run("replay")
            if run["peers"]:
                raise Fail(f"the run took peers {_short(run['peers'])} with the leader unplugged")
            # Replay ends at its first tick and reads running for only tens of ms: wait for its end, then check
            # running_at.
            run = self.wait_ended(step, run["id"], within=max(1.0, step.deadline - time.monotonic() - 15.0))
        except Timeout:
            self.serve.stop_all(self.follower)
            raise
        finally:
            self.simulate(self.leader, "plug")
        if run["running_at"] is None:
            raise Fail(f"it never reached running: it ended {run['state']} (cause {_short(run['cause'])})")
        if run["state"] not in ("exited", "stopped"):
            raise Fail(f"it ended {run['state']} (cause {_short(run['cause'])})")
        said = [line["text"] for line in self.serve.log_lines(run["id"]) if NO_LEADER.search(line["text"])]
        if not said:
            raise Fail("its log never says it has no leader")
        return f"{run['state']}, with no peers; its log: {said[0]!r}"


    def camera_checks(self) -> None:
        if not self.check("a synthetic camera attached with PATCH", 10.0, (NO_PROMPT,), self.attach_camera):
            return
        if not self.check("Wave when seen's preview pictures arrive", 90.0, (CAMERA_ACCESS, ACCESSORY, LOCAL_NETWORK),
                          self.preview):
            return
        self.check("a second run on the busy follower is refused", 10.0, (NO_PROMPT,), self.busy)
        self.check("unplugging the follower mid-run", 30.0, (NO_PROMPT,), self.unplug_mid_run)

    def attach_camera(self, step: Step) -> str:
        cameras = [{"name": CAMERA, "index": 0, "unique_id": None}]
        robot = self.serve.ok("PATCH", f"/v0/robots/{self.follower}", {"cameras": cameras})["robot"]
        attached = [(c["name"], c["index"]) for c in robot["cameras"]]
        if attached != [(CAMERA, 0)]:
            raise Fail(f"{robot['id']}'s cameras are {attached}")
        label = robot["cameras"][0].get("label")
        return f"{robot['id']} has {CAMERA} at index 0" + (f" ({label})" if label else "")

    def preview(self, step: Step) -> str:
        run = self.start_run("wave-when-seen")
        self.camera_run = run["id"]
        run = self.wait_running(step, run["id"])
        if [(c["name"], c["index"]) for c in run["cameras"]] != [(CAMERA, 0)]:
            raise Fail(f"the run's cameras are {_short(run['cameras'])}")
        frames = preview_frames(self.serve, f"/v0/robots/{self.follower}/cameras/{CAMERA}.mjpeg", PREVIEW_FRAMES,
                                Step(max(1.0, step.deadline - time.monotonic()), step.prompts))
        return f"{frames} JPEG pictures from {CAMERA} while {run['id']} runs"

    def busy(self, step: Step) -> str:
        status, error = self.serve.refusal("POST", "/v0/runs", {"app": "wave-hello", "robot_id": self.follower})
        info = error.get("info") or {}
        if (status, error["code"], info.get("run_id")) != (409, "robot_busy", self.camera_run):
            raise Fail(f"answered {status} {_short(error)}")
        return f"409 robot_busy, run {info['run_id']} of {info.get('app')}"

    def unplug_mid_run(self, step: Step) -> str:
        run_id = self.camera_run or ""
        if self.serve.run(run_id)["state"] != "running":
            raise Fail("no running Wave when seen to unplug: an earlier check failed")
        try:
            self.simulate(self.follower, "unplug")
            run = self.wait_ended(step, run_id)
        finally:
            self.simulate(self.follower, "plug")
        cause = (run["cause"] or {}).get("code")
        if (run["state"], cause, run["stopped_by"]) != ("failed", "robot_disconnected", "unplug"):
            raise Fail(f"it ended {run['state']} by {run['stopped_by']}, cause {cause}")
        return f"{run_id} failed with robot_disconnected, after {run['after']}"


    def clip_checks(self) -> None:
        if self.check("a clip of the synthetic camera is saved", 90.0, (CAMERA_ACCESS, ACCESSORY, LOCAL_NETWORK),
                      self.save_clip):
            self.check("the clip's video answers a Range request", 10.0, (NO_PROMPT,), self.clip_range)

    def save_clip(self, step: Step) -> str:
        if not self.serve.robot(self.follower)["cameras"]:
            raise Fail("the follower has no camera: an earlier check failed")
        run = self.start_run("wave-when-seen")
        try:
            clip = self.clip_of(step, run["id"])
        finally:
            if self.serve.run(run["id"])["state"] not in ENDED:
                self.serve.stop_all(self.follower)
            self.wait_ended(step, run["id"], within=20.0)
        want = {"app": "wave-when-seen", "robot_id": self.follower, "robot_type": FOLLOWER_TYPE, "camera": CAMERA,
                "posted": None}
        if {name: clip.get(name) for name in want} != want:
            raise Fail(f"the clip: {_short(clip)}")
        if min(clip["duration_ms"], clip["width"], clip["height"], clip["size_bytes"]) <= 0:
            raise Fail(f"an empty clip: {_short(clip)}")
        videos = sorted(self.scratch.clips.glob("*.mp4"))
        if [video.stat().st_size for video in videos] != [clip["size_bytes"]]:
            raise Fail(f"the clips folder holds {[video.name for video in videos]}, not one video of "
                       f"{clip['size_bytes']} bytes")
        self.clip = clip
        return (f"{clip['id']}: {clip['duration_ms'] / 1000:.1f} s of {CAMERA}, {clip['width']}x{clip['height']}, "
                f"{clip['size_bytes']} bytes, in serve's clips folder as {videos[0].name!r}")

    def clip_of(self, step: Step, run_id: str) -> dict[str, Any]:
        run = self.wait_running(step, run_id)
        step.until(lambda: time.time() * 1000 >= run["running_at"] + CLIP_AFTER_S * 1000, "the camera to run",
                   every=0.1)
        status, answer = self.serve.call("POST", f"/v0/runs/{run_id}/clip", {"seconds": CLIP_SECONDS})
        error = answer.get("error") if isinstance(answer, dict) else None
        if status == 503 and isinstance(error, dict) and error.get("code") == "clips_unavailable":
            reason = (error.get("info") or {}).get("reason")
            raise Fail(f"serve answers clips_unavailable ({reason}): the video codec isn't ready")
        if status != 202:
            raise Fail(f"POST /v0/runs/{run_id}/clip answered {status}: {_short(answer)}")
        job = answer["job"]
        if (job["kind"], job["target"]) != ("clip", run_id):
            raise Fail(f"a {job['kind']} job for {job['target']}")
        return dict(self.job_done(step, job)["result"]["clip"])

    def clip_range(self, step: Step) -> str:
        clip = self.clip or {}
        size = clip["size_bytes"]
        first, last = RANGE[0], min(RANGE[1], size - 1)
        status, headers, body = self.serve.fetch(f"/v0/clips/{clip['id']}/video.mp4",
                                                 {"Range": f"bytes={RANGE[0]}-{RANGE[1]}"})
        want = f"bytes {first}-{last}/{size}"
        if (status, headers.get("content-range")) != (206, want):
            raise Fail(f"answered {status} with Content-Range {headers.get('content-range')!r}, not 206 with {want!r}")
        if headers.get("accept-ranges") != "bytes" or len(body) != last - first + 1:
            raise Fail(f"Accept-Ranges {headers.get('accept-ranges')!r}, {len(body)} bytes")
        if body[4:8] != b"ftyp":
            raise Fail(f"the first bytes are not an MP4's: {body[:12]!r}")
        if clip["id"] not in [each["id"] for each in self.serve.ok("GET", "/v0/clips")["clips"]]:
            raise Fail("GET /v0/clips leaves it out")
        return f"206 with {want}, the start of an MP4; GET /v0/clips lists it"


    def driver_state(self) -> dict[str, Any]:
        drivers = {each["family"]: each for each in self.serve.ok("GET", "/v0/drivers")["drivers"]}
        if DRIVER_FAMILY not in drivers:
            raise Fail(f"GET /v0/drivers lists {sorted(drivers)}, not {DRIVER_FAMILY}")
        return drivers[DRIVER_FAMILY]

    def driver(self, step: Step) -> str:
        from monorobot.packaging.envs import driver_envs_dir, read_stamp

        before = self.driver_state()
        if before["state"] != "missing":
            raise Fail(f"{DRIVER_FAMILY} reads {before['state']} before it was prepared: under "
                       "MONOROBOT_ENV_NO_ROBOT_EXTRAS=1 no app environment carries a robot extra")
        job = self.serve.ok("POST", f"/v0/drivers/{DRIVER_FAMILY}/prepare", {}, want=202)["job"]
        if (job["kind"], job["target"]) != ("driver", DRIVER_FAMILY):
            raise Fail(f"a {job['kind']} job for {job['target']}")
        key = self.job_done(step, job)["result"]["env_key"]
        after = self.driver_state()
        if (after["state"], after["job_id"]) != ("ready", None) or not isinstance(after["built_at"], int):
            raise Fail(f"after its job, {DRIVER_FAMILY} reads {_short(after)}")
        env = driver_envs_dir(DRIVER_FAMILY, envs_root=self.scratch.engine_home / "envs") / key
        extras = (read_stamp(env) or {}).get("extras")
        if extras != []:
            raise Fail(f"its environment {env} holds the extras {extras!r}: the switch should leave the robot one out")
        again = self.serve.ok("POST", f"/v0/drivers/{DRIVER_FAMILY}/prepare", {})
        if again["driver"]["state"] != "ready":
            raise Fail(f"asked again, it answers {_short(again)}")
        return (f"job {job['id']} built envs/.drivers/{DRIVER_FAMILY}/{key} with the engine alone (no robot extra); "
                "ready, and asked again it answers ready with no job")


    def update_checks(self) -> None:
        if self.check("a newer Wave hello shows in the updates", 30.0, (NO_PROMPT,), self.newer_version) and \
                self.check("update Wave hello with the sheet", 600.0, (NO_PROMPT,), self.update):
            self.check("roll Wave hello back", 120.0, (NO_PROMPT,), self.rollback)
        self.check("uninstall Wave hello, keeping its data folder", 60.0, (NO_PROMPT,), self.uninstall)

    def newer_version(self, step: Step) -> str:
        assert self.store is not None
        listed, version = self.store.apps[UPDATE_APP], self.store.next_version
        self.store.publish_update()

        def update() -> dict[str, Any] | None:
            updates = self.serve.ok("GET", "/v0/apps/updates?refresh=1")["updates"]
            return next((each for each in updates if each["name"] == UPDATE_APP), None)

        found = step.until(update, f"{UPDATE_APP} in GET /v0/apps/updates", every=0.5)
        seen = (found["installed"], found["latest"]["version"], found["notes"], found["needs_engine"], found["running"])
        want = (listed.version, version, UPDATE_NOTES, False, False)
        if seen != want:
            raise Fail(f"the update reads {seen}, not {want}")
        return f"{found['key']} {listed.version} to {version}, with its notes {UPDATE_NOTES!r}"

    def update(self, step: Step) -> str:
        assert self.store is not None
        listed, version = self.store.apps[UPDATE_APP], self.store.next_version
        sheet = self.serve.ok("GET", f"/v0/catalog/{listed.key}/preview")
        if sheet["version"] != version or (sheet["installed"] or {}).get("same_app") is not True:
            raise Fail(f"the sheet: {_short(sheet)}")
        job = self.serve.ok("POST", f"/v0/apps/{UPDATE_APP}/update", {"accepted": sheet["digest"]}, want=202)["job"]
        self.job_done(step, job)
        app = self.app(UPDATE_APP)
        seen = (app["version"], app["backup_version"], app["whats_new"], app["origin"]["robot_id"], app["env"]["state"])
        want = (version, listed.version, UPDATE_NOTES, self.follower, "ready")
        if seen != want:
            raise Fail(f"after the update {UPDATE_APP} reads {seen}, not {want}")
        return f"{version}, with {listed.version} kept as the backup and still for {self.follower}; environment ready"

    def rollback(self, step: Step) -> str:
        assert self.store is not None
        listed, newer = self.store.apps[UPDATE_APP], self.store.next_version
        job = self.serve.ok("POST", f"/v0/apps/{UPDATE_APP}/rollback", {}, want=202)["job"]
        self.job_done(step, job)
        app = self.app(UPDATE_APP)
        seen = (app["version"], app["backup_version"], app["env"]["state"])
        if seen != (listed.version, newer, "ready"):
            raise Fail(f"after the rollback {UPDATE_APP} reads {seen}")
        return f"back to {listed.version}, with {newer} kept as the backup; environment ready"

    def uninstall(self, step: Step) -> str:
        app = self.app(UPDATE_APP)
        if not app["data_dir"]:
            raise Fail(f"{UPDATE_APP} has no data folder to keep: its run in an earlier check failed")
        data = Path(app["data_dir"])
        job = self.serve.ok("DELETE", f"/v0/apps/{UPDATE_APP}", {}, want=202)["job"]
        result = self.job_done(step, job)["result"]
        want = {"name": UPDATE_APP, "key": app["key"], "version": app["version"], "data_kept": True}
        if result != want:
            raise Fail(f"the uninstall's result is {result}, not {want}")
        if any(each["name"] == UPDATE_APP for each in self.serve.ok("GET", "/v0/apps")["apps"]):
            raise Fail("GET /v0/apps still lists it")
        home = self.scratch.engine_home
        left = [str(path) for path in (home / "apps" / UPDATE_APP, home / "apps" / f"{UPDATE_APP}.backup",
                                       home / "envs" / UPDATE_APP) if path.exists()]
        if left:
            raise Fail(f"left behind: {left}")
        if not data.is_dir():
            raise Fail(f"its data folder {data} is gone")
        return f"{UPDATE_APP} {app['version']}, its backup and its environments removed; data/{data.name}/ kept"


    def remix(self, step: Step) -> str:
        import tomllib

        original = self.app(REMIX_APP)
        owner = original["origin"]["owner"]
        credit = f"{owner}/{REMIX_APP}@{original['version']}" if owner else ""
        answer = self.serve.ok("POST", f"/v0/apps/{REMIX_APP}/remix",
                               {"new_name": REMIX_NAME, "folder": str(self.scratch.robots)})
        path = Path(answer["path"])
        if path.resolve() != (self.scratch.robots / REMIX_NAME).resolve() or answer["remix_of"] != credit:
            raise Fail(f"the remix answered {_short(answer)}")
        project = tomllib.loads((path / "pyproject.toml").read_text(encoding="utf-8"))
        tool = project.get("tool", {}).get("monorobot", {})
        seen = (project["project"]["name"], project["project"]["version"], tool.get("remix_of", ""),
                "author" in tool or "publisher" in tool)
        if seen != (REMIX_NAME, "0.1.0", credit, False):
            raise Fail(f"its pyproject.toml reads name, version, remix_of, author or publisher: {seen}")
        if not ((path / "main.py").is_file() and (path / "robot.yaml").is_file()):
            raise Fail(f"{path} has no main.py or robot.yaml")
        note = f"; {answer['license_note']}" if answer["license_note"] else ""
        return (f"~/robots/{REMIX_NAME}: {REMIX_NAME} 0.1.0 crediting {credit or 'no maker'}, no author or "
                f"publisher{note}")

    def publish_check(self, step: Step) -> str:
        folder = self.scratch.robots / PUBLISH_FIXTURE.name
        shutil.copytree(PUBLISH_FIXTURE, folder, ignore=shutil.ignore_patterns(*COPY_IGNORED))
        job = self.serve.ok("POST", "/v0/publish/check", {"folder": str(folder), "visibility": None, "online": False},
                            want=202)["job"]
        if (job["kind"], job["steps"]) != ("publish_check", CHECK_STEPS):
            raise Fail(f"a {job['kind']} job of the steps {job['steps']}")
        check = self.job_done(step, job)["result"]
        lines = check["checks"]
        ids = [line["id"] for line in lines]
        if ids != [each for each in CHECK_IDS if each in ids] or len(set(ids)) != len(ids):
            raise Fail(f"the checks came in the order {ids}")
        failed = [f"{line['id']} ({line['code']})" for line in lines if line["state"] == "fail"]
        if failed:
            raise Fail(f"failed: {', '.join(failed)}")
        online = lines[-1]
        if (online["id"], online["state"], online["code"], check["ready"]) != ("online", "skipped", "offline", False):
            raise Fail(f"its last line is {online} and ready is {check['ready']}: offline, it can't be ready")
        package = check["package"] or {}
        if package.get("file") != f"{check['name']}-{check['version']}.mrbot":
            raise Fail(f"it packed {package}")
        if (folder / "dist").exists():
            raise Fail("the check wrote into the folder's own dist/")
        warned = [f"{line['id']} ({line['code']})" for line in lines if line["state"] == "warn"]
        return (f"{check['name']} {check['version']}: {len(ids)} checks in order, none failed"
                + (f" (warned: {', '.join(warned)})" if warned else "")
                + f"; online skipped, so not ready; {package['file']} packed outside the folder")


    def shutdown(self, step: Step) -> str:
        run = self.start_run("teleop", also={"leader": self.leader})
        run = self.wait_running(step, run["id"])
        pids: set[int] = set()
        for each in self.serve.ok("GET", "/v0/runs")["runs"]:
            pids.update(p for p in (each["pid"], *each["driver_pids"]) if isinstance(p, int))
        answer = self.serve.ok("POST", "/v0/shutdown", {}, shell=True)
        if not answer.get("stopping") or run["id"] not in answer.get("runs_stopped", []):
            raise Fail(f"the shutdown answer: {_short(answer)}")
        self.serve_exits(step)
        try:
            step.until(lambda: not [p for p in pids if our_process(p)], "the app processes to end", every=0.2,
                       within=5.0)
        except Timeout:
            raise Fail(f"still running after serve exited: {sorted(p for p in pids if our_process(p))}") from None
        return f"serve exited 0; none of the {len(pids)} app and driver processes is left"

    def serve_exits(self, step: Step) -> None:
        assert self.serve.proc is not None
        try:
            code = self.serve.proc.wait(timeout=step.left(30.0))
        except subprocess.TimeoutExpired:
            raise Timeout(30.0, "serve to exit") from None
        if code != 0:
            raise Fail(f"serve exited with code {code}")


    def signed_in_checks(self) -> None:
        if self.check("serve is signed in with the read-only token", 30.0, (NO_PROMPT,), self.account):
            self.check("serve reads the store, signed in", 60.0, (NO_PROMPT,), self.store_signed_in)
            self.check("the account's apps", 120.0, (NO_PROMPT,), lambda step: self.account_apps(step, shared=False))
            self.check("the apps shared with the account", 120.0, (NO_PROMPT,),
                       lambda step: self.account_apps(step, shared=True))
            self.check("a publish check of a fixture folder online", 180.0, (NO_PROMPT,), self.publish_check_online)
        self.check("serve shuts down", 60.0, (NO_PROMPT,), self.shut_down)

    def account(self, step: Step) -> str:
        account = self.serve.ok("GET", "/v0/account")
        seen = (account.get("signed_in"), account.get("source"), account.get("expired"))
        if seen != (True, "env", False) or not account.get("login"):
            raise Fail(f"GET /v0/account answered {_short(account)}: signed in by MONOROBOT_GITHUB_TOKEN (source env, "
                       "not expired) is expected")
        key = account.get("publishing_key") or {}
        if key.get("state") != "missing":
            raise Fail(f"its publishing key reads {_short(key)}: the scratch home holds none, and none is made")
        self.login = str(account["login"])
        return f"{self.login}, source env, not expired; no publishing key in the scratch home"

    def store_signed_in(self, step: Step) -> str:
        catalog = self.serve.ok("GET", "/v0/catalog?refresh=1")
        if (catalog["access"], catalog["private"]) != ("anonymous", False):
            raise Fail(f"the catalog was read {catalog['access']}, private {catalog['private']} "
                       f"({catalog['source']}): the store's catalog is public, read without the token")
        return f"{catalog['count']} apps, read from the store without the token ({catalog['source']})"

    def account_apps(self, step: Step, *, shared: bool) -> str:
        path = "/v0/account/shared" if shared else "/v0/account/apps"
        apps = self.serve.ok("GET", path)["apps"]
        for app in apps:
            if set(app) != ACCOUNT_APP_KEYS:
                raise Fail(f"{path} answered an app with the fields {sorted(app)}: {_short(app)}")
            if shared and (app["private"] is not True or app["shared_by"] != app["owner"]):
                raise Fail(f"a shared app is private and names its owner in shared_by: {_short(app)}")
            if not shared and app["shared_by"] is not None:
                raise Fail(f"an app of the account names who shared it: {_short(app)}")
        ids = [str(app["id"]) for app in apps]
        if len({each.lower() for each in ids}) != len(ids):
            raise Fail(f"{path} lists an app twice: {ids}")
        pushed = [app["pushed_at"] or 0 for app in apps]
        if pushed != sorted(pushed, reverse=True):
            raise Fail(f"{path} is not newest push first: {list(zip(ids, pushed, strict=True))}")
        if not apps:
            return "none"
        listed = sum(1 for app in apps if app["listed"])
        return f"{len(apps)}, {listed} of them listed in the store: {', '.join(ids)}"

    def publish_check_online(self, step: Step) -> str:
        folder = self.scratch.robots / PUBLISH_FIXTURE.name
        shutil.copytree(PUBLISH_FIXTURE, folder, ignore=shutil.ignore_patterns(*COPY_IGNORED))
        job = self.serve.ok("POST", "/v0/publish/check", {"folder": str(folder), "visibility": None, "online": True,
                                                          "list_private": False}, want=202)["job"]
        if (job["kind"], job["steps"]) != ("publish_check", CHECK_STEPS):
            raise Fail(f"a {job['kind']} job of the steps {job['steps']}")
        check = self.job_done(step, job)["result"]
        lines = check["checks"]
        ids = [line["id"] for line in lines]
        if ids != [each for each in CHECK_IDS if each in ids] or len(set(ids)) != len(ids):
            raise Fail(f"the checks came in the order {ids}")
        online = lines[-1]
        if online["id"] != "online" or online["state"] not in ("ok", "warn"):
            raise Fail(f"the online check: {_short(online)}")
        failed = [(line["id"], line["code"]) for line in lines if line["state"] == "fail"]
        if failed != [("signed", "key_missing")]:
            raise Fail(f"failed: {failed}; only signed may fail (key_missing: there is no publishing key here)")
        if check["ready"]:
            raise Fail("it reads ready with no publishing key")
        login = (check["signing"] or {}).get("login")
        if login != self.login:
            raise Fail(f"the dry run ran as {login!r}, not {self.login!r}")
        if (folder / "dist").exists():
            raise Fail("the check wrote into the folder's own dist/")
        return (f"{check['owner']}/{check['name']} {check['version']} as {login}: online {online['state']} "
                f"({online['message']}), existing {json.dumps(check['existing'])}; signed failed key_missing with no "
                "publishing key here, so not ready")

    def shut_down(self, step: Step) -> str:
        answer = self.serve.ok("POST", "/v0/shutdown", {}, shell=True)
        if not answer.get("stopping") or answer.get("runs_stopped"):
            raise Fail(f"the shutdown answer: {_short(answer)}")
        self.serve_exits(step)
        return "serve exited 0"

    def token_nowhere(self, step: Step) -> str:
        if self.serve.running:
            raise Fail("serve still runs, so its files may still change")
        found, read = files_holding(self.scratch.root, self.secrets)
        for path in found:
            path.unlink(missing_ok=True)
        if found:
            shown = ", ".join(str(path.relative_to(self.scratch.root)) for path in found)
            raise Fail(f"the token was in {shown} (now deleted)")
        if (self.scratch.engine_home / "credentials.json").exists():
            raise Fail("serve saved a credentials.json")
        return f"none of the {read} files holds it, and serve saved no credentials.json"


def _tail(path: Path, lines: int = 40) -> str:
    try:
        return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])
    except OSError:
        return ""


def _say(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


@dataclass
class Options:
    apps: Path | None
    root: Path | None = None
    keep: bool = False
    real_uv: bool = False
    uv_cache: Path | None = None
    full: bool = False
    signed_in: bool = False


def parse(argv: list[str] | None) -> Options:
    parser = argparse.ArgumentParser(description="The Run and Stop flow on the simulated SO-101 pair.")
    parser.add_argument("--apps", type=Path,
                        help="the folder with teleop/, replay/, wave-hello/ and wave-when-seen/, each built in dist/ "
                             "(needed, except with --signed-in)")
    parser.add_argument("--full", action="store_true",
                        help="also a local catalog (install with the sheet, update, rollback, uninstall), a clip, "
                             "the SO-101 driver, a remix and an offline publish check")
    parser.add_argument("--root", type=Path, help="the scratch folder (default: a new temp folder)")
    parser.add_argument("--keep", action="store_true", help="keep the scratch folder, even when every check passed")
    parser.add_argument("--real-uv", action="store_true",
                        help="build app environments with the real uv (downloads monorobot's dependencies once)")
    parser.add_argument("--uv-cache", type=Path,
                        help="uv's cache folder with --real-uv (default: in the scratch folder)")
    parser.add_argument("--signed-in", action="store_true",
                        help=f"by hand only: the account, its apps and an online publish check on the real "
                             f"store, with the read-only token in {TOKEN_ENV}; no robot and no app")
    args = parser.parse_args(argv)
    if args.signed_in:
        clash = [flag for flag, given in (("--apps", args.apps is not None), ("--full", args.full),
                                          ("--real-uv", args.real_uv), ("--uv-cache", args.uv_cache is not None))
                 if given]
        if clash:
            parser.error(f"--signed-in checks the account and a publish, with no app: leave out {', '.join(clash)}")
    elif args.apps is None:
        parser.error("--apps is needed (except with --signed-in)")
    return Options(apps=args.apps.expanduser().resolve() if args.apps is not None else None, root=args.root,
                   keep=args.keep, real_uv=args.real_uv,
                   uv_cache=args.uv_cache.expanduser().resolve() if args.uv_cache else None, full=args.full,
                   signed_in=args.signed_in)


def main(argv: list[str] | None = None) -> int:
    options = parse(argv)
    began = time.monotonic()
    made = options.root is None
    root = Path(tempfile.mkdtemp(prefix="e2e-sim-")) if made else options.root.expanduser().resolve()
    scratch = Scratch(root)
    token = ""
    try:
        check_outside_real_home(scratch.root, scratch.home, scratch.engine_home)
        if options.signed_in:
            check_in_temp(scratch.root)
            token = read_only_token(os.environ)
        if options.uv_cache is not None and not options.real_uv:
            raise Refused("--uv-cache is for --real-uv only")
        if not made and root.exists() and any(root.iterdir()):
            raise Refused(f"{root} is not empty; give --root a new or empty folder")
        scratch.home.mkdir(parents=True, exist_ok=True)
        scratch.logs.mkdir(parents=True, exist_ok=True)
        (scratch.root / "gh").mkdir(exist_ok=True)
        env = environment(scratch, real_uv=options.real_uv, uv_cache=options.uv_cache, signed_in=options.signed_in)
        check_outside_real_home(Path(env["HOME"]), Path(env["MONOROBOT_HOME"]))
        check_in_scratch(scratch, env)
    except Refused as exc:
        _say(f"e2e_sim: refused: {exc}")
        if made:
            shutil.rmtree(root, ignore_errors=True)
        return 2
    _say(f"e2e_sim: scratch folder {root} (serve's log: {scratch.serve_log})")

    # The token goes to serve's own environment alone, never to `env`, which the script's own commands get too.
    serve = Serve(scratch, env, secret_env={SERVE_TOKEN_ENV: token} if token else None)
    flow = Flow(serve, options.apps, scratch, full=options.full, signed_in=options.signed_in,
                secrets=(token,) if token else ())
    refused = False
    started = False
    try:
        def start(step: Step) -> str:
            serve.start(step)
            status, health = serve.call("GET", "/v0/health")
            if status != 200 or not sim_only(health):
                raise Refused(f"serve is not in sim-only mode (GET /v0/health answered {status}: {_short(health)})")
            return f"port {serve.port}, sim_only true, engine {health.get('version')}"

        ready = not options.full or flow.check("the local catalog is set up", 120.0, (NO_PROMPT,), flow.set_up_store)
        try:
            started = ready and flow.check("serve starts in sim-only mode", 90.0, (FIREWALL,), start)
        except Refused as exc:
            refused = True
            _say(f"e2e_sim: {exc}; stopped it at once")
            started = False
        if started:
            flow.run_all()
    except KeyboardInterrupt:
        _say("e2e_sim: interrupted; stopping serve, which stops every run")
        flow.failed += 1
    finally:
        code = serve.close()
        if flow.store is not None:
            flow.store.stop()
        if code not in (None, 0) and flow.failed == 0 and not refused:
            _say(f"e2e_sim: serve exited with code {code}")
    if token and serve.proc is not None:
        flow.check("the token is in no file of the scratch folder", 60.0, (NO_PROMPT,), flow.token_nowhere)
    took = time.monotonic() - began
    if refused:
        _say(f"e2e_sim: the scratch folder is kept: {root}")
        return 2
    if flow.failed:
        _say(f"e2e_sim: {flow.failed} of {flow.passed + flow.failed} checks failed in {took:.0f} s")
        _say(f"--- the end of serve's log ({scratch.serve_log}) ---\n{scrub(_tail(scratch.serve_log), flow.secrets)}")
        _say(f"e2e_sim: the scratch folder is kept: {root}")
        return 1
    _say(f"e2e_sim: all {flow.passed} checks passed in {took:.0f} s")
    if options.keep or not made:
        _say(f"e2e_sim: the scratch folder is kept: {root}")
    else:
        shutil.rmtree(root, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

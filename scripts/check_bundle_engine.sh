#!/usr/bin/env bash
# Check the engine the way Robot App Store bundles and runs it.
#
#   scripts/check_bundle_engine.sh                      # in a new scratch folder, removed when every check passed
#   scripts/check_bundle_engine.sh --keep               # keep the scratch folder, to read its logs
#   scripts/check_bundle_engine.sh --uv-cache DIR       # warm up from and into this uv cache (default: a new one)
#   scripts/check_bundle_engine.sh --python PATH        # the Python 3.12 every venv is made from
#   scripts/check_bundle_engine.sh --uv PATH            # the uv to use (default: the one on the PATH)
#   scripts/check_bundle_engine.sh --root DIR           # the scratch folder (kept)
#
# In order:
#   1. `uv build --wheel` builds the engine wheel, and scripts/check_engine_wheel.py checks it (no OpenH264
#      library in it either).
#   2. One online warm-up install of the wheel fills the uv cache. Then a fresh venv gets it with
#      `uv pip install --offline --no-build`, pinned by the engine's constraint files, as the app
#      installs its engine on first launch with no network.
#   3. `python -m monorobot --version`, with and without MONOROBOT_ENGINE_ID.
#   4. `python -m monorobot serve` from that venv, started as the app starts it (`--shell-key-stdin`) with
#      the variables the app sets: MONOROBOT_UV, MONOROBOT_PYTHON, MONOROBOT_ENGINE_WHEEL,
#      MONOROBOT_ENGINE_ID and UV_CACHE_DIR. Its ready line, then GET /v0/health: the engine id, uv
#      and every capability word (clips and video on every OS).
#   5. A small app made here is installed with `monorobot install`, and serve sets up its environment
#      (POST /v0/apps/{name}/env) without robot extras (MONOROBOT_ENV_NO_ROBOT_EXTRAS=1, so no SO-101
#      driver download). The uv install command shows --no-build and never --no-binary, the constraint
#      files of the installed wheel's own package data, and --find-links the wheel's folder; the env
#      builds offline from the cache, and its monorobot is the wheel.
#   6. POST /v0/shutdown, and serve exits on its own, with its stdin still open.
#
# Safety: every command runs under `env -i`, with HOME and MONOROBOT_HOME in the
# scratch folder (checked against the real home from the password database before anything starts),
# MONOROBOT_SIM_ONLY=1, MONOROBOT_USB_WATCH=0, MONOROBOT_FAKE_CAMERAS=1 and MONOROBOT_FAKE_ENCODER=1 (no
# video codec downloaded or loaded, so health lists clips under the interlock). Health must say
# "sim_only": true before any other call to serve. No token reaches any command. After the warm-up,
# every web request goes to a closed local port (the proxy variables), so nothing it starts can leave
# this Mac. A --uv-cache inside the real ~/.monorobot is refused.
#
# Each check prints `PASS <check>: <what it saw>` or `FAIL <check>: <why>` on stdout; the scratch
# folder and log tails go to stderr. Every step has a time limit; when one runs out, the line says
# which macOS prompt could be waiting. Exit code 0 when every check passed, 1 when one failed, 2 when
# the script refused to run.

set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
CLOSED="http://127.0.0.1:9"            # nothing listens there: a web request fails at once
APP="bundle-check"
NO_PROMPT="none is expected here"
FIREWALL='"Do you want the application Python to accept incoming network connections?"'

ROOT=""
KEEP=0
UV_CACHE=""
PY=""
UV=""
FAILED=0

say() { printf '%s\n' "check_bundle_engine: $*" >&2; }
refuse() { say "$*"; exit 2; }
pass() { printf 'PASS %s: %s\n' "$1" "$2"; }
fail() { printf 'FAIL %s: %s\n' "$1" "$2"; FAILED=$((FAILED + 1)); }

usage() {
  sed -n '2,/^$/p' "${BASH_SOURCE[0]}" | sed -e 's/^# \{0,1\}//'
}

while [ $# -gt 0 ]; do
  case "$1" in
    --root) [ $# -ge 2 ] || refuse "--root needs a folder"; ROOT=$2; shift 2 ;;
    --keep) KEEP=1; shift ;;
    --uv-cache) [ $# -ge 2 ] || refuse "--uv-cache needs a folder"; UV_CACHE=$2; shift 2 ;;
    --python) [ $# -ge 2 ] || refuse "--python needs a path"; PY=$2; shift 2 ;;
    --uv) [ $# -ge 2 ] || refuse "--uv needs a path"; UV=$2; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) refuse "unknown option $1 (see --help)" ;;
  esac
done

# ---------------------------------------------------------------------------
# The scratch folder, outside the real home
# ---------------------------------------------------------------------------

ACCOUNT=$(id -un) || refuse "can't read this account's name"
case "$ACCOUNT" in
  ""|*[!A-Za-z0-9._-]*) refuse "can't read this account's name safely: $ACCOUNT" ;;
esac
# `~name` comes from the password database, so a moved HOME can't fool this.
REAL_HOME=$(eval "cd ~$ACCOUNT && pwd -P") || refuse "can't find the home folder of $ACCOUNT"
[ -n "$REAL_HOME" ] && [ "$REAL_HOME" != "/" ] || refuse "the home folder of $ACCOUNT is ${REAL_HOME:-unknown}"

inside() {  # inside <path> <folder>: the path is the folder or in it
  case "$1/" in "$2"/*) return 0 ;; esac
  return 1
}

resolved() {  # the path with its existing part resolved (links, /private), without making anything
  local path=$1 rest=""
  case "/$path/" in */../*) return 1 ;; esac
  case "$path" in /*) ;; *) path="$PWD/$path" ;; esac
  while [ ! -d "$path" ]; do
    rest="/$(basename "$path")$rest"
    path=$(dirname "$path")
  done
  printf '%s%s\n' "$(cd "$path" && pwd -P)" "$rest"
}

# Both folders are checked before anything is made.
if [ -n "$ROOT" ]; then
  ROOT=$(resolved "$ROOT") || refuse "write --root without .."
  inside "$ROOT" "$REAL_HOME" && refuse "$ROOT is inside the real home $REAL_HOME; use a scratch folder outside it"
fi
if [ -n "$UV_CACHE" ]; then
  UV_CACHE=$(resolved "$UV_CACHE") || refuse "write --uv-cache without .."
  inside "$UV_CACHE" "$REAL_HOME/.monorobot" && refuse "$UV_CACHE is in the desktop app's own folder; pick another"
fi

MADE_ROOT=0
if [ -z "$ROOT" ]; then
  TMP_BASE=$(resolved "${TMPDIR:-/tmp}") || refuse "TMPDIR has a .. in it; pass --root"
  inside "$TMP_BASE" "$REAL_HOME" && refuse "TMPDIR $TMP_BASE is inside the real home $REAL_HOME; pass --root"
  ROOT=$(mktemp -d "$TMP_BASE/check-bundle-engine.XXXXXX") || refuse "can't make a scratch folder"
  ROOT=$(cd "$ROOT" && pwd -P) || refuse "can't open $ROOT"
  MADE_ROOT=1
else
  mkdir -p "$ROOT" || refuse "can't make $ROOT"
fi
if [ -z "$UV_CACHE" ]; then
  UV_CACHE="$ROOT/uv-cache"
fi
mkdir -p "$UV_CACHE" || refuse "can't make $UV_CACHE"

if [ -z "$UV" ]; then
  UV=$(command -v uv) || refuse "no uv on the PATH (or pass --uv)"
fi
[ -x "$UV" ] || refuse "$UV can't be run"
UV="$(cd "$(dirname "$UV")" && pwd -P)/$(basename "$UV")"

if [ -z "$PY" ]; then
  # Asked with this shell's own environment, so uv sees the Pythons it manages; from the scratch
  # folder with --system, so no project's venv answers.
  PY=$(cd "$ROOT" && "$UV" python find --system 3.12 2>/dev/null) || refuse "no Python 3.12 found (pass --python)"
fi
[ -x "$PY" ] || refuse "$PY can't be run"
PY_MINOR=$("$PY" -I -c 'import sys; print("%d.%d" % sys.version_info[:2])') || refuse "$PY does not run"
[ "$PY_MINOR" = "3.12" ] || refuse "$PY is Python $PY_MINOR; the engine is bundled with 3.12"

S="$ROOT"
mkdir -p "$S/home" "$S/logs" "$S/bin" "$S/tmp" "$S/hf" || refuse "can't fill $S"
LOGS="$S/logs"
say "scratch folder: $S"
say "uv cache: $UV_CACHE"

# The proxy variables send every web request to the closed port. Empty until the warm-up is done.
OFFLINE=()

clean() {  # clean [NAME=value ...] command ...: run it with this environment only, never this shell's
  env -i \
    PATH=/usr/bin:/bin:/usr/sbin:/sbin \
    HOME="$S/home" \
    MONOROBOT_HOME="$S/home/.monorobot" \
    TMPDIR="$S/tmp" \
    LANG=en_US.UTF-8 \
    MONOROBOT_SIM_ONLY=1 \
    MONOROBOT_USB_WATCH=0 \
    MONOROBOT_FAKE_CAMERAS=1 \
    MONOROBOT_FAKE_ENCODER=1 \
    MONOROBOT_STORE_URL=off \
    UV_CACHE_DIR="$UV_CACHE" \
    UV_NO_CONFIG=1 \
    UV_PYTHON_DOWNLOADS=never \
    HF_HOME="$S/hf" \
    HF_ENDPOINT="$CLOSED" \
    PYTHONNOUSERSITE=1 \
    NO_COLOR=1 \
    ${OFFLINE[@]+"${OFFLINE[@]}"} \
    "$@"
}

# One step's time limit: the command and everything it starts are stopped when it runs out (exit 124).
LIMIT="$S/bin/limit.py"
cat > "$LIMIT" <<'PY'
"""limit.py <seconds> <what> <prompt> <command...>: run the command, stop its process group after <seconds>."""
import os
import signal
import subprocess
import sys

seconds, what, prompt, argv = float(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4:]
child = subprocess.Popen(argv, start_new_session=True)
try:
    sys.exit(child.wait(timeout=seconds))
except subprocess.TimeoutExpired:
    print(f"check_bundle_engine: {what}: no end within {seconds:g} s. A macOS prompt that could be "
          f"waiting: {prompt}", file=sys.stderr)
except KeyboardInterrupt:
    pass
# Its own group, made above: never this script's.
for sig in (signal.SIGTERM, signal.SIGKILL):
    if child.pid <= 1 or child.pid == os.getpgrp():
        child.send_signal(sig)
    else:
        try:
            os.killpg(child.pid, sig)
        except ProcessLookupError:
            break
    try:
        child.wait(timeout=5)
        break
    except subprocess.TimeoutExpired:
        continue
sys.exit(124)
PY

step() {  # step <seconds> <log name> <prompt> [NAME=value ...] command ...: one limited command, output to a log
  local seconds=$1 name=$2 prompt=$3
  shift 3
  clean "$PY" -I "$LIMIT" "$seconds" "$name" "$prompt" /usr/bin/env "$@" > "$LOGS/$name.log" 2>&1
}

tail_of() {  # the end of a step's log, to stderr
  say "the end of $LOGS/$1.log:"
  tail -n 25 "$LOGS/$1.log" | sed -e 's/^/    /' >&2
}

setup_failed() {  # a setup step failed: the later checks can't run
  fail "$1" "$2"
  tail_of "$3"
  finish
}

finish() {
  if [ "$FAILED" -gt 0 ]; then
    say "$FAILED check(s) failed; the scratch folder stays for its logs: $S"
    exit 1
  fi
  if [ "$KEEP" -eq 1 ] || [ "$MADE_ROOT" -eq 0 ]; then
    say "every check passed; the scratch folder stays: $S"
  else
    chmod -R u+w "$S" 2>/dev/null
    rm -rf "$S"
    say "every check passed"
  fi
  exit 0
}

pyval() {  # pyval <code> [args...]: one line from the scratch Python
  clean "$PY" -I -c "$1" "${@:2}"
}

# ---------------------------------------------------------------------------
# 1. The wheel
# ---------------------------------------------------------------------------

EPOCH=$(git -C "$REPO" log -1 --format=%ct 2>/dev/null || echo 315532800)
step 600 build "$NO_PROMPT" SOURCE_DATE_EPOCH="$EPOCH" "$UV" build --wheel --python "$PY" --out-dir "$S/dist" "$REPO" \
  || setup_failed "wheel built" "uv build failed" build
WHEELS=$(cd "$S/dist" && ls monorobot-*-py3-none-any.whl 2>/dev/null)
[ "$(printf '%s\n' "$WHEELS" | grep -c .)" -eq 1 ] || setup_failed "wheel built" "not one wheel in $S/dist: $WHEELS" build
WHEEL="$S/dist/$WHEELS"
VERSION=${WHEELS#monorobot-}
VERSION=${VERSION%-py3-none-any.whl}
WHEEL_SHA=$(pyval 'import hashlib, sys; print(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest())' "$WHEEL")
WHEEL_URI=$(pyval 'import pathlib, sys; print(pathlib.Path(sys.argv[1]).as_uri())' "$WHEEL")
# Shaped like the payload's id: the version and 12 hex characters.
ENGINE_ID="$VERSION-$(printf '%s' "$WHEEL_SHA" | cut -c1-12)"
pass "wheel built" "$WHEELS ($(du -k "$WHEEL" | cut -f1) KB), engine id $ENGINE_ID"

clean "$PY" -I "$REPO/scripts/check_engine_wheel.py" "$WHEEL" --repo "$REPO" > "$LOGS/check_engine_wheel.log" 2>&1
WHEEL_CODE=$?
grep -E '^(PASS|FAIL) ' "$LOGS/check_engine_wheel.log"
WHEEL_FAILS=$(grep -c '^FAIL ' "$LOGS/check_engine_wheel.log")
FAILED=$((FAILED + WHEEL_FAILS))
if [ "$WHEEL_CODE" -ne 0 ] && [ "$WHEEL_FAILS" -eq 0 ]; then
  fail "wheel contents" "scripts/check_engine_wheel.py did not run: $(tail -n 1 "$LOGS/check_engine_wheel.log")"
fi

# ---------------------------------------------------------------------------
# 2. The engine venv: one online warm-up, then a fresh install offline
# ---------------------------------------------------------------------------

C="$REPO/monorobot/packaging/constraints"
ENGINE_REQ="monorobot[camera] @ $WHEEL_URI"   # the payload's engine extras (app/engine-pins.json)
PINS=(-c "$C/constraints-base.txt" -c "$C/constraints-camera.txt" --override "$C/overrides.txt")

step 120 warm-venv "$NO_PROMPT" "$UV" venv "$S/warm" --python "$PY" --no-project \
  || setup_failed "warm-up" "uv venv failed" warm-venv
step 900 warm-up "$NO_PROMPT" "$UV" pip install --python "$S/warm/bin/python" --no-build "$ENGINE_REQ" "${PINS[@]}" \
  || setup_failed "warm-up" "the online install into the warm-up venv failed" warm-up
pass "warm-up" "the wheel and its pinned dependencies are in the uv cache"

OFFLINE=(
  HTTP_PROXY="$CLOSED" HTTPS_PROXY="$CLOSED" ALL_PROXY="$CLOSED"
  http_proxy="$CLOSED" https_proxy="$CLOSED" all_proxy="$CLOSED"
  NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
)
ENGINE="$S/engine"
ENGINE_PY="$ENGINE/bin/python"
step 120 engine-venv "$NO_PROMPT" "$UV" venv "$ENGINE" --python "$PY" --no-project \
  || setup_failed "engine installed offline" "uv venv failed" engine-venv
step 300 engine-install "$NO_PROMPT" "$UV" pip install --offline --no-build --python "$ENGINE_PY" "$ENGINE_REQ" "${PINS[@]}" \
  || setup_failed "engine installed offline" "uv pip install --offline failed" engine-install
INSTALLED=$(clean "$ENGINE_PY" -I -c '
import json, cv2, monorobot
from monorobot.packaging import constraints
print(json.dumps([monorobot.__version__, str(constraints.CONSTRAINTS_DIR), monorobot.__file__]))' 2> "$LOGS/engine-import.log") \
  || setup_failed "engine installed offline" "the installed engine does not import" engine-import
ENGINE_CONSTRAINTS=$(pyval 'import json, sys; print(json.loads(sys.argv[1])[1])' "$INSTALLED")
INSTALLED_VERSION=$(pyval 'import json, sys; print(json.loads(sys.argv[1])[0])' "$INSTALLED")
if [ "$INSTALLED_VERSION" != "$VERSION" ]; then
  setup_failed "engine installed offline" "the venv has monorobot $INSTALLED_VERSION, the wheel $VERSION" engine-install
elif ! inside "$ENGINE_CONSTRAINTS" "$ENGINE/lib"; then
  setup_failed "engine installed offline" "its constraint files are at $ENGINE_CONSTRAINTS, outside the venv" engine-install
fi
pass "engine installed offline" "monorobot $VERSION and OpenCV import; constraint files in its package data"

# The video codec is never bundled: each user's serve downloads it at first launch. The
# wheel's own check says so for the wheel; here, for everything the engine's install put in its venv.
CODEC_FILES=$(find "$ENGINE" \( -iname 'libopenh264*' -o -iname '*openh264*.dylib' -o -iname '*openh264*.so*' \) \
  -print 2>/dev/null | head -n 5)
if [ -n "$CODEC_FILES" ]; then
  fail "no video codec in the engine" "the OpenH264 library is in the engine's venv: $(echo $CODEC_FILES)"
else
  pass "no video codec in the engine" "no OpenH264 library in the engine's venv"
fi

# ---------------------------------------------------------------------------
# 3. --version
# ---------------------------------------------------------------------------

PLAIN=$(clean "$ENGINE_PY" -m monorobot --version 2>&1)
NAMED=$(clean MONOROBOT_ENGINE_ID="$ENGINE_ID" "$ENGINE_PY" -m monorobot --version 2>&1)
if [ "$PLAIN" = "monorobot $VERSION" ] && [ "$NAMED" = "monorobot $VERSION (engine $ENGINE_ID)" ]; then
  pass "version line" "\"$PLAIN\", and with the engine id \"$NAMED\""
else
  fail "version line" "without the id: \"$PLAIN\"; with it: \"$NAMED\""
fi

# ---------------------------------------------------------------------------
# 4 and 5. Serve, health, and an app environment
# ---------------------------------------------------------------------------

# uv as serve calls it, each command line recorded (arguments split by the unit separator), then run.
UV_CALLS="$LOGS/uv-calls.log"
quote() { printf "'%s'" "$(printf '%s' "$1" | sed -e "s/'/'\\\\''/g")"; }
cat > "$S/bin/uv" <<SH
#!/bin/sh
# Records each uv command line, then runs uv.
{ for arg in "\$@"; do printf '%s\037' "\$arg"; done; printf '\n'; } >> $(quote "$UV_CALLS")
exec $(quote "$UV") "\$@"
SH
chmod 0755 "$S/bin/uv"

mkdir -p "$S/app"
cat > "$S/app/pyproject.toml" <<TOML
[project]
name = "$APP"
version = "0.1.0"
requires-python = ">=3.12"
dependencies = ["monorobot"]

[tool.monorobot]
description = "Holds still for a moment, then ends. Made by check_bundle_engine.sh."
license = "Apache-2.0"
whats_new = "First version."

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["."]
TOML
cat > "$S/app/robot.yaml" <<'YAML'
rate_hz: 30
robot:
  type: hf_so101_follower
  isolate: true
  kwargs: {use_default_calibration: true}
devices:
  - {name: camera, type: camera, required: false}
YAML
cat > "$S/app/main.py" <<'PY'
"""Holds still for a second, then ends."""

import sys

from monorobot.sdk.app import App


class BundleCheck(App):
    def loop(self) -> None:
        if self.tick >= self.rate_hz:
            self.finish()


if __name__ == "__main__":
    sys.exit(BundleCheck.from_config("robot.yaml").run())
PY
step 120 app-build "$NO_PROMPT" "$ENGINE_PY" -m monorobot build "$S/app" --out-dir "$S/app-dist" \
  || setup_failed "app installed" "monorobot build failed" app-build
PACKAGE=$(ls "$S/app-dist"/"$APP"-*.mrbot 2>/dev/null | head -n 1)
[ -n "$PACKAGE" ] || setup_failed "app installed" "monorobot build made no package" app-build
step 120 app-install "$NO_PROMPT" "$ENGINE_PY" -m monorobot install "$PACKAGE" \
  || setup_failed "app installed" "monorobot install failed" app-install
pass "app installed" "$(basename "$PACKAGE") with the engine's own monorobot install"

SMOKE="$S/bin/serve_smoke.py"
cat > "$SMOKE" <<'PY'
"""Serve from the bundled-style venv: ready line, health, an app env through serve, shutdown.

Runs in the clean environment check_bundle_engine.sh built. Prints PASS and FAIL lines; exit 0, 1, or
2 when serve is not in sim-only mode.
"""

import argparse
import hashlib
import http.client
import json
import os
import queue
import secrets
import subprocess
import sys
import threading
import time
from pathlib import Path

CAPABILITIES = ("catalog", "apps", "envs", "jobs", "install", "account", "robots", "cameras", "sim",
                "runs", "stop", "park", "drivers", "clips", "video", "publish", "remix", "shutdown")
# Health lists clips on every OS once the video codec is ready: with
# MONOROBOT_FAKE_ENCODER=1 it always is.
JOB_ENDED = ("done", "failed", "cancelled")
SEP = "\x1f"

parser = argparse.ArgumentParser()
for name in ("engine-python", "version", "engine-id", "wheel", "wheel-uri", "constraints", "uv-shim",
             "uv-calls", "app", "serve-log", "firewall"):
    parser.add_argument(f"--{name}", required=True)
args = parser.parse_args()
failed = 0


def report(ok: bool, check: str, text: str) -> None:
    global failed
    print(f"{'PASS' if ok else 'FAIL'} {check}: {text}", flush=True)
    failed += 0 if ok else 1


class Serve:
    def __init__(self) -> None:
        self.key = secrets.token_urlsafe(32)
        log = open(args.serve_log, "a", encoding="utf-8")
        self.proc = subprocess.Popen([args.engine_python, "-m", "monorobot", "serve", "--shell-key-stdin"],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True,
                                     env=dict(os.environ), cwd=os.environ["TMPDIR"])
        self.proc.stdin.write(self.key + "\n")
        self.proc.stdin.flush()
        self.lines: queue.Queue = queue.Queue()
        threading.Thread(target=self._drain, daemon=True).start()
        self.port, self.token = 0, ""

    def _drain(self) -> None:
        for line in iter(self.proc.stdout.readline, ""):
            self.lines.put(line)
        self.lines.put("")

    def ready(self, seconds: float) -> str:
        try:
            line = self.lines.get(timeout=seconds)
        except queue.Empty:
            return f"no ready line within {seconds:g} s. A macOS prompt that could be waiting: {args.firewall}"
        parts = line.split()
        if len(parts) != 3 or parts[0] != "MONOROBOT_SERVE_READY":
            return f"serve did not start (exit code {self.proc.poll()}): {line.strip()!r}"
        self.port, self.token = int(parts[1]), parts[2]
        return ""

    def call(self, method: str, path: str, body=None, *, shell: bool = False, timeout: float = 30.0):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            headers = {"Authorization": f"Bearer {self.token}"}
            if shell:
                headers["X-Shell-Key"] = self.key
            data = None
            if body is not None:
                data = json.dumps(body).encode()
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

    def close(self) -> int | None:
        if self.proc.stdin and not self.proc.stdin.closed:
            try:
                self.proc.stdin.close()
            except OSError:
                pass
        for sig in (None, 15, 9):
            if sig is not None and self.proc.poll() is None:
                self.proc.send_signal(sig)
            try:
                return self.proc.wait(timeout=20 if sig is None else 5)
            except subprocess.TimeoutExpired:
                continue
        return self.proc.poll()


def short(value) -> str:
    text = json.dumps(value) if not isinstance(value, str) else value
    return text if len(text) <= 300 else text[:300] + "..."


def uv_installs() -> list[list[str]]:
    try:
        lines = Path(args.uv_calls).read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    calls = [line.split(SEP)[:-1] for line in lines if line]
    return [call for call in calls if call[:2] == ["pip", "install"] and "-r" in call]


def values(argv: list[str], flag: str) -> list[str]:
    return [argv[i + 1] for i, arg in enumerate(argv[:-1]) if arg == flag]


serve = Serve()
try:
    problem = serve.ready(90.0)
    report(not problem, "serve ready", problem or f"MONOROBOT_SERVE_READY on port {serve.port}")
    if problem:
        sys.exit(1)

    status, health = serve.call("GET", "/v0/health")
    if status != 200 or not isinstance(health, dict) or health.get("sim_only") is not True:
        print(f"FAIL sim only: health answered {status}: {short(health)}", flush=True)
        print("check_bundle_engine: serve is not in sim-only mode; stopping it", file=sys.stderr)
        sys.exit(2)
    report(True, "sim only", "health says sim_only: true")

    problems = []
    if health.get("version") != args.version:
        problems.append(f"version {health.get('version')!r}, not {args.version}")
    if health.get("engine_id") != args.engine_id:
        problems.append(f"engine_id {health.get('engine_id')!r}, not {args.engine_id}")
    uv = health.get("uv") or {}
    if uv.get("path") != args.uv_shim or not uv.get("version"):
        problems.append(f"uv {short(uv)}, not {args.uv_shim} with its version")
    if health.get("shell_key") is not True:
        problems.append("shell_key is not true")
    if not str(health.get("python", "")).startswith("3.12."):
        problems.append(f"python {health.get('python')!r}")
    words = health.get("capabilities") or []
    missing = [word for word in CAPABILITIES if word not in words]
    if missing:
        problems.append(f"capabilities without {', '.join(missing)}")
    report(not problems, "health", "; ".join(problems) or
           f"monorobot {args.version}, engine {args.engine_id}, uv {uv.get('version')}, "
           f"all {len(CAPABILITIES)} capability words")

    status, answer = serve.call("POST", f"/v0/apps/{args.app}/env", {})
    job = answer.get("job") if isinstance(answer, dict) else None
    if status != 202 or not isinstance(job, dict):
        report(False, "app env", f"POST /v0/apps/{args.app}/env answered {status}: {short(answer)}")
        sys.exit(1)
    deadline = time.monotonic() + 900
    while job["state"] not in JOB_ENDED and time.monotonic() < deadline:
        time.sleep(0.5)
        status, answer = serve.call("GET", f"/v0/jobs/{job['id']}")
        if status == 200:
            job = answer["job"]
    if job["state"] != "done":
        _, logged = serve.call("GET", f"/v0/jobs/{job['id']}?log=1")
        tail = (logged or {}).get("log", [])[-15:] if isinstance(logged, dict) else []
        state = job["state"] if job["state"] in JOB_ENDED else "still running after 900 s"
        report(False, "app env", f"the env job is {state}: {short(job.get('error'))}")
        for line in tail:
            print(f"    {line}", file=sys.stderr)
        sys.exit(1)
    env_key = (job.get("result") or {}).get("env_key", "")
    env = Path(os.environ["MONOROBOT_HOME"]) / "envs" / args.app / env_key
    report(True, "app env", f"set up through serve: {env}")

    installs = uv_installs()
    if not installs:
        report(False, "uv install command", f"no uv pip install was recorded in {args.uv_calls}")
        sys.exit(1)
    first = installs[0]
    wheel_dir = str(Path(args.wheel).parent)
    constraints = values(first, "-c")
    wanted = [str(Path(args.constraints) / "constraints-base.txt"), str(Path(args.constraints) / "constraints-camera.txt")]
    problems = []
    if "--no-build" not in first:
        problems.append("no --no-build")
    for flag in ("--no-binary", "--only-binary"):
        if flag in first:
            problems.append(f"{flag} {' '.join(values(first, flag))}")
    if values(first, "--find-links") != [wheel_dir]:
        problems.append(f"--find-links {values(first, '--find-links')}, not [{wheel_dir}]")
    if constraints != wanted:
        problems.append(f"-c {constraints}, not {wanted}")
    if Path(wheel_dir, "constraints").exists():
        problems.append(f"a constraints folder beside the wheel ({wheel_dir}/constraints)")
    report(not problems, "uv install command", "; ".join(problems) or
           f"--no-build, -c constraints-base.txt and constraints-camera.txt from {args.constraints}, "
           f"--find-links {wheel_dir}, no --no-binary")

    online = [call for call in installs if "--offline" not in call]
    report(not online, "env offline", f"{len(online)} install(s) went online after --offline failed" if online
           else f"{len(installs)} install command(s), all --offline, from the uv cache")

    problems = []
    try:
        stamp = json.loads((env / ".monorobot-env.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        stamp = {}
        problems.append(f"no stamp: {exc}")
    sha = hashlib.sha256(Path(args.wheel).read_bytes()).hexdigest()
    expect = {"engine_source": "wheel", "engine_id": args.engine_id, "engine_sha256": sha, "extras": ["camera"],
              "engine_version": args.version}
    for field, value in expect.items():
        if stamp and stamp.get(field) != value:
            problems.append(f"stamp {field} {stamp.get(field)!r}, not {value!r}")
    requirements = (env / ".requirements.txt").read_text(encoding="utf-8") if (env / ".requirements.txt").exists() else ""
    if f"monorobot[camera] @ {args.wheel_uri}" not in requirements.splitlines():
        problems.append("the requirements file does not name the wheel")
    probe = subprocess.run([str(env / "bin" / "python"), "-I", "-c",
                            "import json, monorobot; from monorobot.packaging import constraints; "
                            "print(json.dumps([monorobot.__version__, str(constraints.CONSTRAINTS_DIR)]))"],
                           capture_output=True, text=True, timeout=120, env=dict(os.environ))
    if probe.returncode != 0:
        problems.append(f"the env's monorobot does not import: {probe.stderr.strip()[-300:]}")
    else:
        version, folder = json.loads(probe.stdout)
        if version != args.version:
            problems.append(f"the env has monorobot {version}")
        if not folder.startswith(str(env.resolve()) + os.sep) and not folder.startswith(str(env) + os.sep):
            problems.append(f"the env's constraint files are at {folder}")
    direct = list(env.glob(f"lib/python3.12/site-packages/monorobot-{args.version}.dist-info/direct_url.json"))
    try:
        url = json.loads(direct[0].read_text(encoding="utf-8")).get("url") if direct else None
    except (OSError, ValueError):
        url = None
    if url != args.wheel_uri:
        problems.append(f"the env's monorobot came from {url!r}, not the wheel")
    report(not problems, "env engine", "; ".join(problems) or
           f"the stamp names the wheel build (engine_id, sha256); its monorobot {args.version} is the wheel")

    # Serve must end on its own after the answer, with its stdin still open: closing stdin stops it too.
    status, answer = serve.call("POST", "/v0/shutdown", {}, shell=True)
    stopping = status == 200 and isinstance(answer, dict) and answer.get("stopping") is True
    try:
        code, by_itself = serve.proc.wait(timeout=30), True
    except subprocess.TimeoutExpired:
        code, by_itself = serve.close(), False
    how = "on its own" if by_itself else "only after its stdin was closed"
    report(stopping and by_itself and code == 0, "shutdown",
           f"POST /v0/shutdown answered {status}, serve exited {how} with code {code}")
finally:
    if serve.proc.poll() is None:
        serve.close()
sys.exit(1 if failed else 0)
PY

clean \
  MONOROBOT_UV="$S/bin/uv" \
  MONOROBOT_PYTHON="$PY" \
  MONOROBOT_ENGINE_WHEEL="$WHEEL" \
  MONOROBOT_ENGINE_ID="$ENGINE_ID" \
  MONOROBOT_ENV_NO_ROBOT_EXTRAS=1 \
  PYTHONUNBUFFERED=1 \
  "$PY" -I "$LIMIT" 1200 "serve and the app env" "$FIREWALL" \
  "$ENGINE_PY" -I "$SMOKE" \
    --engine-python "$ENGINE_PY" --version "$VERSION" --engine-id "$ENGINE_ID" \
    --wheel "$WHEEL" --wheel-uri "$WHEEL_URI" --constraints "$ENGINE_CONSTRAINTS" \
    --uv-shim "$S/bin/uv" --uv-calls "$UV_CALLS" --app "$APP" --serve-log "$LOGS/serve.log" \
    --firewall "$FIREWALL" | tee "$LOGS/serve-checks.log"
SMOKE_CODE=${PIPESTATUS[0]}
SMOKE_FAILS=$(grep -c '^FAIL ' "$LOGS/serve-checks.log")
case "$SMOKE_CODE" in
  0) ;;
  2) say "serve was not in sim-only mode, so the run stopped"; exit 2 ;;
  *)
    if [ "$SMOKE_FAILS" -eq 0 ]; then
      fail "serve" "the serve checks ended with exit code $SMOKE_CODE"
    fi
    FAILED=$((FAILED + SMOKE_FAILS))
    say "the end of $LOGS/serve.log:"
    tail -n 25 "$LOGS/serve.log" | sed -e 's/^/    /' >&2
    ;;
esac

finish

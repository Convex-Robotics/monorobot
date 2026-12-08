"""Call a running ``monorobot serve`` from a terminal, for manual checks during development.

    export HOME=/private/tmp/eng-check/home
    export MONOROBOT_HOME=/private/tmp/eng-check/home/.monorobot
    export MONOROBOT_SIM_ONLY=1
    .venv/bin/python scripts/serve_call.py GET /v0/health

Run it with the checkout's own ``.venv``: with ``HOME`` moved, ``uv run`` looks for its cache and settings under the
scratch home. It refuses a ``MONOROBOT_HOME`` in the real ``~/.monorobot`` and, without ``--hardware``, any serve not
proven to be in sim-only mode (exit 2).
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import pwd
import sys
import time
import urllib.parse
from pathlib import Path
from typing import Any

FINISHED = ("done", "failed", "cancelled")
NOT_SIM_ONLY = "serve is not in sim-only mode; set MONOROBOT_SIM_ONLY=1"


def _engine_home() -> Path:
    value = os.environ.get("MONOROBOT_HOME", "")
    if not value:
        sys.exit("serve_call: set MONOROBOT_HOME to a scratch folder first (never the real ~/.monorobot).")
    home = Path(value).expanduser().resolve()
    # The real home is the password database's: HOME itself points at the scratch folder in a check.
    real_engine = (Path(pwd.getpwuid(os.getuid()).pw_dir) / ".monorobot").resolve()
    if home == real_engine or real_engine in home.parents:
        sys.exit(f"serve_call: MONOROBOT_HOME is the real {real_engine}. Use a scratch folder.")
    return home


def _state(home: Path) -> tuple[str, int, str]:
    path = home / "serve.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        sys.exit(f"serve_call: no running serve found ({path}: {exc}).")
    url = urllib.parse.urlsplit(str(data.get("url", "")))
    if url.hostname != "127.0.0.1" or url.port is None:
        sys.exit(f"serve_call: {path} does not name a serve on 127.0.0.1.")
    return url.hostname, url.port, str(data.get("token", ""))


def call(host: str, port: int, token: str, method: str, path: str, body: Any = None) -> tuple[int, Any]:
    conn = http.client.HTTPConnection(host, port, timeout=30)
    try:
        headers = {"Authorization": f"Bearer {token}"}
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
        payload = json.loads(raw) if raw else None
    except ValueError:
        payload = raw.decode("utf-8", "replace")
    return resp.status, payload


def sim_only(health: Any) -> bool:
    """An engine with no ``robots`` capability predates the ``sim_only`` field."""
    if not isinstance(health, dict):
        return False
    if "sim_only" in health:
        return health["sim_only"] is True
    capabilities = health.get("capabilities", [])
    return isinstance(capabilities, list) and "robots" not in capabilities


def _show(status: int, payload: Any) -> None:
    print(status)
    print(json.dumps(payload, indent=2) if not isinstance(payload, str) else payload)


def wait_job(host: str, port: int, token: str, job_id: str, *, timeout: float) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    seen: tuple[Any, ...] = ()
    while True:
        status, payload = call(host, port, token, "GET", f"/v0/jobs/{job_id}")
        if status != 200:
            _show(status, payload)
            sys.exit(1)
        job = payload["job"]
        now = (job["state"], job["step"], json.dumps(job.get("confirmation"), sort_keys=True))
        if now != seen:
            seen = now
            line = f"job {job_id}: {job['state']}"
            if job["step"]:
                line += f", step {job['step']}"
            if job["message"]:
                line += f": {job['message']}"
            print(line, flush=True)
            if job["state"] == "needs_confirmation":
                confirmation = job.get("confirmation") or {}
                answer = json.dumps({"accept": True, "confirmation_id": confirmation.get("id", "")})
                print(f"  waiting on: {json.dumps(confirmation)}", flush=True)
                print(f"  to accept: POST /v0/jobs/{job_id}/confirm '{answer}'", flush=True)
        if job["state"] in FINISHED:
            return job
        if time.monotonic() > deadline:
            sys.exit(f"serve_call: job {job_id} did not end within {timeout:.0f} s.")
        time.sleep(0.3)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Call a running monorobot serve (development checks).")
    parser.add_argument("method", type=str.upper, help="GET, POST, PATCH or DELETE")
    parser.add_argument("path", help="such as /v0/health")
    parser.add_argument("body", nargs="?", help="a JSON object, for POST, PATCH and DELETE")
    parser.add_argument("--wait-job", action="store_true", help="follow the job the answer started until it ends")
    parser.add_argument("--timeout", type=float, default=600.0, help="seconds to wait for the job (default 600)")
    parser.add_argument("--hardware", action="store_true",
                        help="call a serve that is not in sim-only mode (hardware runs only)")
    args = parser.parse_args(argv)

    body = None
    if args.body is not None:
        try:
            body = json.loads(args.body)
        except ValueError as exc:
            parser.error(f"the body is not JSON: {exc}")
    elif args.method in ("POST", "PATCH", "PUT", "DELETE"):
        body = {}

    host, port, token = _state(_engine_home())
    if not args.hardware:
        try:
            status, health = call(host, port, token, "GET", "/v0/health")
        except (OSError, http.client.HTTPException) as exc:
            print(f"serve_call: GET /v0/health gave no answer ({exc}). {NOT_SIM_ONLY}", file=sys.stderr)
            return 2
        if status != 200:
            _show(status, health)
            print(f"serve_call: GET /v0/health failed, so sim-only mode can't be checked. {NOT_SIM_ONLY}",
                  file=sys.stderr)
            return 2
        if not sim_only(health):
            print(f"serve_call: {NOT_SIM_ONLY}", file=sys.stderr)
            return 2
    status, payload = call(host, port, token, args.method, args.path, body)
    _show(status, payload)
    ok = 200 <= status < 300
    if not (args.wait_job and ok):
        return 0 if ok else 1
    job_id = payload.get("job", {}).get("id") if isinstance(payload, dict) else None
    if not job_id:
        print("serve_call: the answer started no job.", file=sys.stderr)
        return 1
    job = wait_job(host, port, token, job_id, timeout=args.timeout)
    print(json.dumps(job, indent=2))
    return 0 if job["state"] == "done" else 1


if __name__ == "__main__":
    sys.exit(main())

"""A fake ``uv`` for the environment builder's tests.

It logs every call to ``calls.jsonl`` and does what ``config.json`` next to it says.
"""

from __future__ import annotations

import json
import shlex
import stat
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_UV = r'''
import json, os, shlex, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "config.json").read_text())


def record(argv):
    stdin = sys.stdin.read() if sys.stdin is not None else None
    entry = {"argv": argv, "env": dict(os.environ), "cwd": os.getcwd(), "pid": os.getpid(),
             "pgid": os.getpgrp(), "stdin": stdin}
    with open(HERE / "calls.jsonl", "a") as stream:
        stream.write(json.dumps(entry) + "\n")


def say(lines):
    for line in lines:
        print(line, flush=True)


def main(argv):
    record(argv)
    if argv[:1] == ["venv"]:
        env = Path(argv[1])
        (env / "bin").mkdir(parents=True, exist_ok=True)
        python = env / "bin" / "python"
        python.write_text("#!/bin/sh\nexec %s %s \"$@\"\n" % (
            shlex.quote(CONFIG["python"]), shlex.quote(str(HERE / "fake_python.py"))))
        python.chmod(0o755)
        (env / "pyvenv.cfg").write_text("home = /fake\n")
        say(["Using CPython 3.12.12", "Creating virtual environment at: " + str(env)])
        return CONFIG.get("venv_exit", 0)
    if argv[:2] == ["pip", "install"]:
        if CONFIG.get("sleep"):
            if CONFIG.get("grandchild"):
                child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
                (HERE / "grandchild").write_text(str(child.pid))
            (HERE / "pid").write_text(str(os.getpid()))
            time.sleep(CONFIG["sleep"])
        offline = "--offline" in argv
        if CONFIG.get("install_files") and "--python" in argv:
            env = Path(argv[argv.index("--python") + 1]).parent.parent
            for rel, text in CONFIG["install_files"].items():
                (env / rel).parent.mkdir(parents=True, exist_ok=True)
                (env / rel).write_text(text)
        say(CONFIG.get("offline_lines" if offline and "offline_lines" in CONFIG else "install_lines", []))
        return CONFIG.get("offline_exit" if offline and "offline_exit" in CONFIG else "install_exit", 0)
    if argv[:2] == ["pip", "list"]:
        listed = CONFIG.get("listed", [{"name": "monorobot", "version": "0"}])
        say(["Using Python 3.12.12 environment at: env", json.dumps(listed)])
        return 0
    print("fake uv: unsupported: " + " ".join(argv), file=sys.stderr)
    return 2


sys.exit(main(sys.argv[1:]))
'''

_PYTHON = r'''
import json, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "config.json").read_text())
args = sys.argv[1:]
with open(HERE / "python_calls.jsonl", "a") as stream:
    stream.write(json.dumps({"argv": args, "cwd": os.getcwd(), "env": dict(os.environ)}) + "\n")
code = args[1] if args[:1] == ["-c"] and len(args) > 1 else ""
if code.startswith("import lerobot"):
    sys.exit(CONFIG.get("driver_exit", 0))
if "print(monorobot.__version__)" in code and CONFIG.get("python_says") is not None:
    print(CONFIG["python_says"])
    sys.exit(0)
os.execv(CONFIG["python"], [CONFIG["python"], *args])
'''


@dataclass
class FakeUv:
    """The fake ``uv`` in ``folder``: ``path`` is the script to point ``MONOROBOT_UV`` at."""

    folder: Path

    @property
    def path(self) -> Path:
        return self.folder / "uv"

    def configure(self, **values: Any) -> None:
        """``None`` removes a value."""
        config = json.loads((self.folder / "config.json").read_text())
        for key, value in values.items():
            if value is None:
                config.pop(key, None)
            else:
                config[key] = value
        (self.folder / "config.json").write_text(json.dumps(config))

    def calls(self) -> list[dict[str, Any]]:
        return _read_lines(self.folder / "calls.jsonl")

    def argvs(self) -> list[list[str]]:
        return [call["argv"] for call in self.calls()]

    def python_calls(self) -> list[dict[str, Any]]:
        return _read_lines(self.folder / "python_calls.jsonl")

    def forget(self) -> None:
        for name in ("calls.jsonl", "python_calls.jsonl"):
            (self.folder / name).unlink(missing_ok=True)

    def pid(self, name: str = "pid") -> int | None:
        """The pid the sleeping install wrote (``pid``), or its child's (``grandchild``)."""
        try:
            return int((self.folder / name).read_text())
        except (OSError, ValueError):
            return None


def _read_lines(path: Path) -> list[dict[str, Any]]:
    try:
        text = path.read_text()
    except FileNotFoundError:
        return []
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def write_fake_uv(folder: Path) -> FakeUv:
    folder.mkdir(parents=True, exist_ok=True)
    uv = folder / "uv"
    main = shlex.quote(str(folder / "fake_uv_main.py"))
    uv.write_text(f"#!/bin/sh\nexec {shlex.quote(sys.executable)} {main} \"$@\"\n")
    uv.chmod(uv.stat().st_mode | stat.S_IXUSR)
    (folder / "fake_uv_main.py").write_text(_UV)
    (folder / "fake_python.py").write_text(_PYTHON)
    (folder / "config.json").write_text(json.dumps({"python": sys.executable}))
    return FakeUv(folder)


__all__ = ["FakeUv", "write_fake_uv"]

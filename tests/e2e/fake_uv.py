"""A fake ``uv`` for the end-to-end tests: it builds app environments in a moment and writes down every call.

It answers only what ``monorobot/packaging/envs.py`` sends and exits 2 on anything else. ``FAKE_UV_LOG``,
``FAKE_UV_DELAY_S``, ``FAKE_UV_FAIL`` and ``FAKE_UV_STRICT`` set where it logs, how long it waits and how it fails.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shlex
import sys
import time
from collections.abc import Mapping
from pathlib import Path

VERSION = "0.13.0"
VERSION_LINE = f"uv {VERSION} (fake)"
REQUIREMENTS_FILE = "fake-uv-requirements.txt"
PYVENV_MARK = "fake-uv = true"
BIN_UV = Path(__file__).resolve().parent / "bin" / "uv"
SWITCHES = ("FAKE_UV_DELAY_S", "FAKE_UV_FAIL", "FAKE_UV_STRICT")

# uv's own words when the package index can't be reached (a DNS failure).
NETWORK_ERROR = (
    "error: Failed to fetch: `https://pypi.org/simple/numpy/`\n"
    "  Caused by: Request failed after 3 retries\n"
    "  Caused by: error sending request for url (https://pypi.org/simple/numpy/)\n"
    "  Caused by: client error (Connect)\n"
    "  Caused by: dns error: failed to lookup address information: nodename nor servname provided, or not known"
)
BUILD_ERROR = "fake uv: the install failed on purpose (FAKE_UV_FAIL=build)"

_VALUE_FLAGS = frozenset({
    "--python", "-p", "-r", "--requirement", "-c", "--constraint", "--constraints", "--override", "--overrides",
    "--only-binary", "--no-binary", "--find-links", "-f", "--index-url", "-i", "--extra-index-url", "-e",
    "--editable", "--format", "--torch-backend",
})
_BOOL_FLAGS = frozenset({"--no-build", "--offline", "--no-deps", "--strict", "--quiet", "-q", "--verbose", "-v"})
_IMPORT_RE = re.compile(r"^\s*import\s+([A-Za-z_][\w.]*(?:\s*,\s*[A-Za-z_][\w.]*)*)\s*$")


def interpreter() -> str:
    return os.environ.get("FAKE_UV_PYTHON") or sys.executable


def write_wrapper(path: Path, *, log: Path, switches: Mapping[str, str] | None = None,
                  python: str | None = None) -> Path:
    """Write ``path``: a ``uv`` that runs ``bin/uv`` with the interpreter, the log and ``switches`` set.

    Serve hands uv only its allowlisted environment, so whatever the fake needs is written into the wrapper.
    """
    values = {"FAKE_UV_PYTHON": python or sys.executable, "FAKE_UV_LOG": str(log)}
    for name, value in (switches or {}).items():
        if name not in SWITCHES:
            raise ValueError(f"{name} is not a fake uv switch ({', '.join(SWITCHES)})")
        values[name] = str(value)
    lines = ["#!/bin/sh", *(f"{name}={shlex.quote(value)}; export {name}" for name, value in values.items()),
             f"exec {shlex.quote(str(BIN_UV))} \"$@\""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def _log(argv: list[str]) -> None:
    path = os.environ.get("FAKE_UV_LOG")
    if not path:
        return
    line = json.dumps({"ts": int(time.time() * 1000), "argv": argv, "cwd": os.getcwd(), "env": sorted(os.environ)})
    with open(path, "a", encoding="utf-8") as stream:
        stream.write(line + "\n")


def _unsupported(argv: list[str]) -> int:
    print(f"fake uv: unsupported: {' '.join(argv)}", file=sys.stderr)
    return 2


def make_venv(env: Path) -> None:
    bin_dir = env / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    python = bin_dir / "python"
    # Serve runs this wrapper with its allowlisted environment, so the strict switch is written into it.
    strict = "FAKE_UV_STRICT=1 " if os.environ.get("FAKE_UV_STRICT") == "1" else ""
    python.write_text(
        "#!/bin/sh\n"
        f"{strict}exec {shlex.quote(interpreter())} {shlex.quote(str(Path(__file__).resolve()))} python "
        f"{shlex.quote(str(env))} \"$@\"\n",
        encoding="utf-8",
    )
    python.chmod(0o755)
    for alias in ("python3", "python3.12"):
        link = bin_dir / alias
        if not os.path.lexists(link):
            link.symlink_to("python")
    (env / "pyvenv.cfg").write_text(f"home = {Path(interpreter()).parent}\n{PYVENV_MARK}\nversion = 3.12\n",
                                    encoding="utf-8")


def _venv(args: list[str]) -> int:
    places = [a for i, a in enumerate(args) if not a.startswith("-") and (i == 0 or args[i - 1] != "--python")]
    if len(places) != 1:
        return _unsupported(["venv", *args])
    env = Path(places[0])
    make_venv(env)
    print(f"Using CPython 3.12 (fake) at: {interpreter()}")
    print(f"Creating virtual environment at: {env}")
    return 0


def _parse(args: list[str]) -> tuple[dict[str, list[str]], set[str], list[str]] | None:
    """``(flags with their values, flags without, plain arguments)``; None for a flag the fake doesn't know."""
    values: dict[str, list[str]] = {}
    flags: set[str] = set()
    plain: list[str] = []
    i = 0
    while i < len(args):
        arg = args[i]
        if arg in _VALUE_FLAGS:
            if i + 1 >= len(args):
                return None
            values.setdefault(arg, []).append(args[i + 1])
            i += 2
            continue
        if arg in _BOOL_FLAGS:
            flags.add(arg)
        elif arg.startswith("-"):
            return None
        else:
            plain.append(arg)
        i += 1
    return values, flags, plain


def _env_of(values: dict[str, list[str]]) -> Path | None:
    pythons = values.get("--python", []) + values.get("-p", [])
    if len(pythons) != 1:
        return None
    python = Path(pythons[0])
    return python.parent.parent if python.parent.name == "bin" else None


def _file_lines(path: str | Path) -> list[str]:
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return []
    return [line.strip() for line in text.splitlines() if line.strip() and not line.strip().startswith("#")]


def package_name(line: str) -> str:
    return re.split(r"[\s\[=<>!~;@(]", line.strip(), maxsplit=1)[0]


def is_plain(line: str) -> bool:
    """A requirement on a package, not an option line (``-r``, ``-e``, ``--hash``)."""
    return bool(line) and not line.startswith("-") and bool(package_name(line))


def _importable(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def recorded(env: Path) -> list[str]:
    return _file_lines(env / REQUIREMENTS_FILE)


def _install(sub: str, args: list[str]) -> int:
    parsed = _parse(args)
    env = _env_of(parsed[0]) if parsed is not None else None
    if parsed is None or env is None or not (env / "bin" / "python").exists():
        return _unsupported(["pip", sub, *args])
    values, _flags, plain = parsed
    lines: list[str] = []
    for path in values.get("-r", []) + values.get("--requirement", []):
        lines += _file_lines(path)
    if sub == "sync":
        for path in plain:
            lines += _file_lines(path)
    else:
        lines += plain
    lines += [f"-e {path}" for path in values.get("-e", []) + values.get("--editable", [])]

    delay = float(os.environ.get("FAKE_UV_DELAY_S") or 0)
    if delay > 0:
        time.sleep(delay)
    fail = os.environ.get("FAKE_UV_FAIL", "")
    if fail == "network":
        print(NETWORK_ERROR, file=sys.stderr)
        return 2
    if fail == "build":
        print(BUILD_ERROR, file=sys.stderr)
        return 1
    if os.environ.get("FAKE_UV_STRICT") == "1":
        for line in lines:
            name = package_name(line)
            if is_plain(line) and name.lower() != "monorobot" and not _importable(name.lower().replace("-", "_")):
                print(f"fake uv: strict: {name} can't be imported by {interpreter()}", file=sys.stderr)
                return 1
    with open(env / REQUIREMENTS_FILE, "a", encoding="utf-8") as stream:
        stream.writelines(f"{line}\n" for line in lines)
    count = sum(1 for line in lines if is_plain(line)) + 1
    print(f"Resolved {count} packages in 1ms")
    print(f"Installed {count} packages in 1ms")
    return 0


def _list(args: list[str]) -> int:
    parsed = _parse(args)
    env = _env_of(parsed[0]) if parsed is not None else None
    if parsed is None or env is None or parsed[2] or parsed[0].get("--format", ["json"]) != ["json"]:
        return _unsupported(["pip", "list", *args])
    from monorobot import __version__

    listed = [{"name": "monorobot", "version": __version__}]
    seen = {"monorobot"}
    for line in recorded(env):
        name = package_name(line)
        if is_plain(line) and name.lower() not in seen:
            seen.add(name.lower())
            listed.append({"name": name, "version": "0.0.0"})
    print(json.dumps(listed))
    return 0


def imports_only(code: str) -> list[str] | None:
    """The modules ``code`` imports when it is nothing but ``import`` lines; None otherwise."""
    modules: list[str] = []
    for part in re.split(r"[;\n]", code):
        if not part.strip():
            continue
        found = _IMPORT_RE.match(part)
        if found is None:
            return None
        modules += [m.strip() for m in found.group(1).split(",")]
    return modules or None


def _python(env: str, args: list[str]) -> int:
    python = interpreter()
    if args[:1] == ["-c"] and len(args) >= 2 and os.environ.get("FAKE_UV_STRICT") != "1":
        modules = imports_only(args[1]) or []
        missing = [m for m in modules if not _importable(m)]
        if missing:
            print(f"fake uv: {', '.join(missing)} answered as installed in {env}", file=sys.stderr)
            return 0
    os.execv(python, [python, *args])
    return 1


def main(argv: list[str]) -> int:
    # An env's bin/python, not a uv command: not logged.
    if argv[:1] == ["python"] and len(argv) >= 2 and os.path.isabs(argv[1]):
        return _python(argv[1], argv[2:])      # an env's bin/python, not a uv command: not logged
    _log(argv)
    if argv in (["--version"], ["-V"], ["version"]):
        print(VERSION_LINE)
        return 0
    if argv[:1] == ["venv"]:
        return _venv(argv[1:])
    if argv[:2] in (["pip", "install"], ["pip", "sync"]):
        return _install(argv[1], argv[2:])
    if argv[:2] == ["pip", "list"]:
        return _list(argv[2:])
    if argv == ["python", "find"]:
        print(interpreter())
        return 0
    return _unsupported(argv)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

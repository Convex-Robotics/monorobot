#!/usr/bin/env python3
"""Write monorobot's constraint files from ``uv.lock``.

Run it after every ``uv lock``; ``--check`` exits 1 when a file is missing, stale or extra. Neither ``uv export``
nor the wheel's metadata carries ``[tool.uv] override-dependencies``, so ``overrides.txt`` copies them. ``uv export``
names no index, so the export refuses a lock that takes a package from an index env installs can't use. A
dependency group with an extra's name joins that extra's file: it holds what PyPI's metadata can't, such as a git pin.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version

from monorobot.packaging.constraints import TORCH_CPU_BACKEND, TORCH_CPU_INDEX, TORCH_CPU_PACKAGES

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "monorobot" / "packaging" / "constraints"
BASE = "base"
SKIPPED_EXTRAS = ("dev",)
OVERRIDES = "overrides.txt"
PYPI = "https://pypi.org/simple"


def names(root: Path = ROOT) -> list[str]:
    with (root / "pyproject.toml").open("rb") as f:
        extras = tomllib.load(f)["project"].get("optional-dependencies", {})
    return [BASE, *sorted(e for e in extras if e not in SKIPPED_EXTRAS)]


def groups(root: Path = ROOT) -> set[str]:
    with (root / "pyproject.toml").open("rb") as f:
        return set(tomllib.load(f).get("dependency-groups", {}))


def file_name(name: str) -> str:
    return f"constraints-{name}.txt"


def export(name: str, *, root: Path = ROOT, uv: str | None = None) -> str:
    uv = uv or shutil.which("uv")
    if uv is None:
        raise RuntimeError("uv not found on the PATH")
    argv = [
        uv, "export", "--frozen", "--format", "requirements-txt",
        "--no-header", "--no-annotate", "--no-dev", "--no-emit-project",
    ]
    if name != BASE:
        argv += ["--extra", name]
        if name in groups(root):
            argv += ["--group", name]
    # No user or project uv.toml can change the output; the lock is the only input.
    env = {k: v for k, v in os.environ.items() if not k.startswith("UV_") and k != "VIRTUAL_ENV"}
    env["UV_NO_CONFIG"] = "1"
    done = subprocess.run(argv, cwd=root, env=env, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise RuntimeError(f"uv export for {name} failed:\n{done.stderr.strip()}")
    return done.stdout


def overrides(root: Path = ROOT) -> str:
    with (root / "pyproject.toml").open("rb") as f:
        lines = tomllib.load(f).get("tool", {}).get("uv", {}).get("override-dependencies", [])
    return "".join(f"{line}\n" for line in lines)


def index_problems(lock: dict) -> list[str]:
    problems: list[str] = []
    for package in lock.get("package", []):
        registry = package.get("source", {}).get("registry")
        if registry is None or registry == PYPI:
            continue
        name, version = str(package.get("name", "?")), str(package.get("version", "?"))
        where = f"{name} {version} from {registry}"
        if registry != TORCH_CPU_INDEX:
            problems.append(f"{where}: env installs reach no index but PyPI and {TORCH_CPU_INDEX}")
            continue
        if canonicalize_name(name) not in TORCH_CPU_PACKAGES:
            problems.append(f"{where}: --torch-backend {TORCH_CPU_BACKEND} takes only {', '.join(TORCH_CPU_PACKAGES)}"
                            " from that index")
        try:
            local = Version(version).local
        except InvalidVersion:
            local = None
        if local != TORCH_CPU_BACKEND:
            problems.append(f"{where}: not a +{TORCH_CPU_BACKEND} build, so no env install asks for that index")
        files = [*package.get("wheels", []), *([package["sdist"]] if "sdist" in package else [])]
        if not files or any(not str(f.get("hash", "")).startswith("sha256:") for f in files):
            problems.append(f"{where}: a file without a sha256 hash")
    return problems


def export_all(*, root: Path = ROOT, uv: str | None = None) -> dict[str, str]:
    with (root / "uv.lock").open("rb") as f:
        problems = index_problems(tomllib.load(f))
    if problems:
        raise RuntimeError("uv.lock takes a package from an index env installs can't use:\n" + "\n".join(problems))
    wanted = {file_name(name): export(name, root=root, uv=uv) for name in names(root)}
    wanted[OVERRIDES] = overrides(root)
    return wanted


def differences(out_dir: Path, wanted: dict[str, str]) -> list[str]:
    found = {p.name for p in out_dir.glob("constraints-*.txt")}
    if (out_dir / OVERRIDES).is_file():
        found.add(OVERRIDES)
    lines = [f"missing: {n}" for n in sorted(set(wanted) - found)]
    lines += [f"stale: {n}" for n in sorted(set(wanted) & found) if (out_dir / n).read_text() != wanted[n]]
    lines += [f"not an extra any more: {n}" for n in sorted(found - set(wanted))]
    return lines


def write(out_dir: Path, wanted: dict[str, str]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, text in wanted.items():
        (out_dir / name).write_text(text)
    for old in out_dir.glob("constraints-*.txt"):
        if old.name not in wanted:
            old.unlink()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="change nothing; exit 1 when a file is out of date")
    args = parser.parse_args(argv)
    try:
        wanted = export_all()
    except RuntimeError as exc:
        print(f"export_constraints: {exc}", file=sys.stderr)
        return 2
    if args.check:
        lines = differences(OUT_DIR, wanted)
        for line in lines:
            print(line)
        if lines:
            print("Run: uv run python scripts/export_constraints.py", file=sys.stderr)
        return 1 if lines else 0
    write(OUT_DIR, wanted)
    print(f"Wrote {len(wanted) - 1} constraint files and {OVERRIDES} to {OUT_DIR.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

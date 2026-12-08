#!/usr/bin/env python3
"""Check an engine wheel before Robot App Store bundles it: every file the engine needs, and no test or cache file.

Exits 0 when every check passed, 1 when one failed, 2 when the wheel can't be read. Standard library only, so any
Python 3.12 runs it.
"""

from __future__ import annotations

import argparse
import base64
import csv
import email.message
import email.parser
import hashlib
import io
import posixpath
import re
import subprocess
import sys
import tomllib
import zipfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree

REPO = Path(__file__).resolve().parents[1]
PACKAGE = "monorobot"
CONSOLE_SCRIPT = "monorobot = monorobot.cli.main:app"
GIT_TIMEOUT_S = 30.0

# Files the engine opens by path at run time. URDF meshes and each extra's constraint file are found in the wheel.
RUNTIME_FILES = (
    "monorobot/__main__.py",
    "monorobot/hal/adapters/hf_so101/calibrations/follower_default.json",
    "monorobot/hal/adapters/hf_so101/calibrations/leader_default.json",
    "monorobot/hal/adapters/hf_so101/urdf/so101_new_calib.urdf",
    "monorobot/hal/adapters/hf_so101/urdf/so100_middle_zero.urdf",
    "monorobot/hal/adapters/pollen_reachy_mini/description/reachy_mini_joints.urdf",
    "monorobot/cli/templates/app_template/.gitignore",
    "monorobot/cli/templates/app_template/README.md",
    "monorobot/cli/templates/app_template/main.py",
    "monorobot/cli/templates/app_template/pyproject.toml",
    "monorobot/cli/templates/app_template/robot.yaml",
    "monorobot/cli/templates/module_template/streaming.py.tpl",
    "monorobot/cli/templates/module_template/sync.py.tpl",
    "monorobot/packaging/constraints/constraints-base.txt",
    "monorobot/packaging/constraints/overrides.txt",
    "monorobot/hal/adapters/unitree_sdk/LICENSE",
    "monorobot/hal/adapters/unitree_sdk/SOURCE.txt",
    "monorobot/hal/adapters/unitree_go2/description/LICENSE",
    "monorobot/hal/adapters/unitree_humanoid/description/LICENSE",
    "monorobot/hal/adapters/kinova_sdk/LICENSE",
    "monorobot/hal/adapters/kinova_sdk/SOURCE.txt",
    "monorobot/hal/adapters/kinova_gen3/description/LICENSE",
    *sorted(path.relative_to(REPO).as_posix() for path in (REPO / "monorobot/robot_types").glob("*.toml")),
)
URDFS = (
    "monorobot/hal/adapters/hf_so101/urdf/so101_new_calib.urdf",
    "monorobot/hal/adapters/hf_so101/urdf/so100_middle_zero.urdf",
    "monorobot/hal/adapters/pollen_reachy_mini/description/reachy_mini_joints.urdf",
    "monorobot/hal/adapters/unitree_go2/description/go2_joints.urdf",
    "monorobot/hal/adapters/unitree_go2/description/go2w_joints.urdf",
    "monorobot/hal/adapters/unitree_humanoid/description/g1_29dof_joints.urdf",
    "monorobot/hal/adapters/unitree_humanoid/description/g1_23dof_joints.urdf",
    "monorobot/hal/adapters/unitree_humanoid/description/r1_joints.urdf",
    "monorobot/hal/adapters/enactic_openarm/description/v2.urdf",
    "monorobot/hal/adapters/enactic_openarm/description/v1.urdf",
    "monorobot/hal/adapters/interbotix_xsarm/description/wx250s.urdf",
    "monorobot/hal/adapters/interbotix_xsarm/description/vx300s.urdf",
    "monorobot/hal/adapters/interbotix_xsarm/description/px100.urdf",
    "monorobot/hal/adapters/interbotix_xsarm/description/px150.urdf",
    "monorobot/hal/adapters/interbotix_xsarm/description/rx150.urdf",
    "monorobot/hal/adapters/interbotix_xsarm/description/rx200.urdf",
    "monorobot/hal/adapters/interbotix_xsarm/description/wx200.urdf",
    "monorobot/hal/adapters/interbotix_xsarm/description/wx250.urdf",
    "monorobot/hal/adapters/interbotix_xsarm/description/vx250.urdf",
    "monorobot/hal/adapters/interbotix_xsarm/description/vx300.urdf",
    "monorobot/hal/adapters/robotis_omx/description/omx_f.urdf",
    "monorobot/hal/adapters/robotis_omx/description/omx_l.urdf",
    "monorobot/hal/adapters/robotis_omx/description/open_manipulator_x.urdf",
    "monorobot/hal/adapters/trossen_arm/description/wxai_follower.urdf",
    "monorobot/hal/adapters/elephant_mycobot/description/mycobot_280_m5.urdf",
    "monorobot/hal/adapters/elephant_mycobot/description/new_mycobot_pro_320_m5_2022.urdf",
    "monorobot/hal/adapters/elephant_mycobot/description/mecharm_270_m5.urdf",
    "monorobot/hal/adapters/kinova_gen3/description/gen3_7dof.urdf",
    "monorobot/hal/adapters/kinova_gen3/description/gen3_6dof.urdf",
    "monorobot/hal/adapters/rainbow_rby1/description/rby1a_v1.0_joints.urdf",
    "monorobot/hal/adapters/rainbow_rby1/description/rby1a_v1.1_joints.urdf",
    "monorobot/hal/adapters/rainbow_rby1/description/rby1a_v1.2_joints.urdf",
    "monorobot/hal/adapters/rainbow_rby1/description/rby1a_v1.2_upper.urdf",
    "monorobot/hal/adapters/rainbow_rby1/description/rby1m_v1.0_joints.urdf",
    "monorobot/hal/adapters/rainbow_rby1/description/rby1m_v1.1_joints.urdf",
    "monorobot/hal/adapters/rainbow_rby1/description/rby1m_v1.2_joints.urdf",
    "monorobot/hal/adapters/rainbow_rby1/description/rby1m_v1.3_joints.urdf",
    "monorobot/hal/adapters/rainbow_rby1/description/rby1m_v1.2_upper.urdf",
)
CONSTRAINTS_DIR = "monorobot/packaging/constraints"
NO_CONSTRAINTS_EXTRAS = frozenset({"dev"})

BAD_PARTS = frozenset({"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".git", ".venv", "tests",
                       ".hypothesis", "htmlcov"})
BAD_NAMES = frozenset({".DS_Store", "conftest.py", ".coverage"})
BAD_SUFFIXES = (".pyc", ".pyo", ".orig", ".rej", ".swp", "~")
CODEC_SUFFIXES = (".dylib", ".so", ".bz2", ".dll") + tuple(f".so.{n}" for n in range(10))
TEST_MODULE = re.compile(r"^(test_.*|.*_test)\.py$")

WHEEL_NAME = re.compile(r"^monorobot-(?P<version>[0-9A-Za-z][0-9A-Za-z.+!_]*)-py3-none-any\.whl$")
SHOWN = 5


class Unreadable(Exception):
    pass


@dataclass
class Result:
    name: str
    ok: bool
    text: str

    def line(self) -> str:
        return f"{'PASS' if self.ok else 'FAIL'} {self.name}: {self.text}"


def _names(paths: Iterable[str]) -> str:
    items = sorted(paths)
    shown = ", ".join(items[:SHOWN])
    return shown if len(items) <= SHOWN else f"{shown} and {len(items) - SHOWN} more"


def _normalize_extra(name: str) -> str:
    """Extras as the wheel's metadata spells them: ``hf_so101`` is ``hf-so101`` there (PEP 685)."""
    return re.sub(r"[-_.]+", "-", name).lower()


class Wheel:
    def __init__(self, path: Path) -> None:
        if not path.is_file():
            raise Unreadable(f"{path} is not a file")
        try:
            with zipfile.ZipFile(path) as archive:
                self.data = {info.filename: archive.read(info) for info in archive.infolist() if not info.is_dir()}
        except (zipfile.BadZipFile, OSError) as exc:
            raise Unreadable(f"{path} is not a wheel: {exc}") from exc
        self.path = path
        match = WHEEL_NAME.match(path.name)
        self.file_version = match.group("version") if match else None
        infos = sorted({name.split("/", 1)[0] for name in self.data if name.split("/", 1)[0].endswith(".dist-info")})
        self.dist_info = infos[0] if len(infos) == 1 else None
        self.metadata = self._parsed("METADATA")
        self.wheel_info = self._parsed("WHEEL")

    def _parsed(self, name: str) -> email.message.Message | None:
        raw = self.data.get(f"{self.dist_info}/{name}") if self.dist_info else None
        if raw is None:
            return None
        return email.parser.Parser().parsestr(raw.decode("utf-8", "replace"))

    def text(self, member: str) -> str:
        return self.data[member].decode("utf-8", "replace")

    @property
    def package_files(self) -> set[str]:
        return {name for name in self.data if name.startswith(f"{PACKAGE}/")}


def check_name(wheel: Wheel, repo: Path | None) -> Result:
    problems: list[str] = []
    if wheel.file_version is None:
        problems.append(f"{wheel.path.name} is not named monorobot-<version>-py3-none-any.whl")
    if wheel.dist_info is None or wheel.metadata is None:
        return Result("name", False, "no single .dist-info folder with a METADATA file")
    name, version = wheel.metadata.get("Name", ""), wheel.metadata.get("Version", "")
    if name != PACKAGE:
        problems.append(f"METADATA names {name!r}, not {PACKAGE}")
    if wheel.file_version is not None and version != wheel.file_version:
        problems.append(f"METADATA says version {version}, the file name {wheel.file_version}")
    if wheel.dist_info != f"{PACKAGE}-{version}.dist-info":
        problems.append(f"the metadata folder is {wheel.dist_info}")
    if wheel.wheel_info is None or wheel.wheel_info.get("Root-Is-Purelib", "").strip().lower() != "true":
        problems.append("WHEEL does not say Root-Is-Purelib: true")
    entry_points = wheel.data.get(f"{wheel.dist_info}/entry_points.txt", b"").decode("utf-8", "replace")
    scripts = re.search(r"^\[console_scripts\]\s*$(.*?)(?=^\[|\Z)", entry_points, re.MULTILINE | re.DOTALL)
    lines = {re.sub(r"\s+", " ", line.strip()) for line in (scripts.group(1) if scripts else "").splitlines()}
    if CONSOLE_SCRIPT not in lines:
        problems.append(f"entry_points.txt has no console script {CONSOLE_SCRIPT!r}")
    if f"{PACKAGE}/__main__.py" not in wheel.data:
        problems.append("no monorobot/__main__.py, so python -m monorobot can't run")
    if repo is not None:
        try:
            project = tomllib.loads((repo / "pyproject.toml").read_text(encoding="utf-8"))["project"]
            if project.get("version") != version:
                problems.append(f"{repo / 'pyproject.toml'} says version {project.get('version')}, the wheel {version}")
        except (OSError, KeyError, tomllib.TOMLDecodeError) as exc:
            problems.append(f"can't read the version in {repo / 'pyproject.toml'}: {exc}")
    if problems:
        return Result("name", False, "; ".join(problems))
    return Result("name", True, f"monorobot {version}, with the monorobot command and python -m monorobot")


def _urdf_meshes(wheel: Wheel, urdf: str) -> tuple[set[str], list[str]]:
    try:
        root = ElementTree.fromstring(wheel.data[urdf])
    except ElementTree.ParseError as exc:
        return set(), [f"{urdf} is not readable XML: {exc}"]
    folder = posixpath.dirname(urdf)
    meshes: set[str] = set()
    problems: list[str] = []
    for mesh in root.iter("mesh"):
        filename = mesh.get("filename", "")
        if not filename or "://" in filename or filename.startswith("/"):
            problems.append(f"{urdf} names a mesh outside the wheel: {filename!r}")
            continue
        meshes.add(posixpath.normpath(posixpath.join(folder, filename)))
    return meshes, problems


def check_runtime_files(wheel: Wheel) -> Result:
    wanted = set(RUNTIME_FILES)
    problems: list[str] = []
    for urdf in URDFS:
        if urdf in wheel.data:
            meshes, unreadable = _urdf_meshes(wheel, urdf)
            wanted |= meshes
            problems += unreadable
    extras = [] if wheel.metadata is None else wheel.metadata.get_all("Provides-Extra") or []
    offered = {_normalize_extra(extra) for extra in extras} - {_normalize_extra(e) for e in NO_CONSTRAINTS_EXTRAS}
    found = {
        _normalize_extra(posixpath.basename(name)[len("constraints-"):-len(".txt")]): name
        for name in wheel.data
        if posixpath.dirname(name) == CONSTRAINTS_DIR and posixpath.basename(name).startswith("constraints-")
        and name.endswith(".txt")
    }
    wanted |= {found[extra] for extra in offered if extra in found}
    no_file = sorted(offered - set(found))
    if no_file:
        problems.append(f"no constraint file for the extras {_names(no_file)}")
    missing = sorted(wanted - set(wheel.data))
    if missing:
        problems.insert(0, f"missing {_names(missing)}")
    empty = sorted(name for name in wanted & set(wheel.data) if not wheel.data[name].strip())
    if empty:
        problems.append(f"empty: {_names(empty)}")
    if problems:
        return Result("runtime files", False, "; ".join(problems))
    return Result("runtime files", True,
                  f"{len(wanted)} files, the URDF's meshes and the constraint files of {len(offered)} extras "
                  "among them")


def _git_files(repo: Path, *options: str) -> set[str]:
    try:
        done = subprocess.run(["git", "-C", str(repo), "ls-files", "-z", *options, "--", PACKAGE],
                              capture_output=True, timeout=GIT_TIMEOUT_S, check=False, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"git ls-files did not run: {exc}") from exc
    if done.returncode != 0:
        raise RuntimeError(f"{repo} is not a git checkout: {done.stderr.decode('utf-8', 'replace').strip()}")
    names = {name for name in done.stdout.decode("utf-8", "surrogateescape").split("\0") if name}
    return {name for name in names if (repo / name).is_file() and not (repo / name).is_symlink()}


def tracked_files(repo: Path) -> set[str]:
    return _git_files(repo)


def untracked_files(repo: Path) -> set[str]:
    """Files under ``monorobot/`` that git neither tracks nor ignores: a build packs them too."""
    return _git_files(repo, "--others", "--exclude-standard")


def check_tracked_files(wheel: Wheel, repo: Path, *, allow_untracked: bool = False) -> Result:
    try:
        tracked = tracked_files(repo)
        new = untracked_files(repo) if allow_untracked else set()
    except RuntimeError as exc:
        return Result("tracked files", False, f"{exc} (pass --no-git to check a wheel away from its checkout)")
    if not tracked:
        return Result("tracked files", False, f"git tracks no file under {repo / PACKAGE}")
    packed = wheel.package_files
    problems = []
    left_out = tracked - packed
    if left_out:
        problems.append(f"tracked by git but not in the wheel: {_names(left_out)}")
    stray = packed - tracked - new
    if stray:
        problems.append(f"in the wheel but not tracked by git: {_names(stray)}")
    if problems:
        return Result("tracked files", False, "; ".join(problems))
    other = sum(1 for name in tracked if not name.endswith(".py"))
    text = f"all {len(tracked)} files git tracks under monorobot/, {other} of them not Python, and no other"
    count = len(new & packed)
    if count:
        text += f", plus {count} new {'file' if count == 1 else 'files'} git doesn't track yet"
    return Result("tracked files", True, text)


def _bad(name: str) -> bool:
    parts = name.split("/")
    base = parts[-1]
    return (any(part in BAD_PARTS for part in parts[:-1]) or base in BAD_NAMES or base.endswith(BAD_SUFFIXES)
            or bool(TEST_MODULE.match(base)))


def check_no_test_or_cache_files(wheel: Wheel) -> Result:
    allowed_tops = {PACKAGE, wheel.dist_info}
    outside = sorted(name for name in wheel.data if name.split("/", 1)[0] not in allowed_tops or "/" not in name)
    bad = sorted(name for name in wheel.data if _bad(name))
    problems = []
    if bad:
        problems.append(f"test or cache files: {_names(bad)}")
    if outside:
        problems.append(f"outside monorobot/ and {wheel.dist_info}/: {_names(outside)}")
    if problems:
        return Result("no test or cache files", False, "; ".join(problems))
    return Result("no test or cache files", True, f"{len(wheel.data)} files, all in monorobot/ or {wheel.dist_info}/")


def _digest(data: bytes) -> str:
    return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")


def check_record(wheel: Wheel) -> Result:
    if wheel.dist_info is None:
        return Result("record", False, "no single .dist-info folder")
    record_name = f"{wheel.dist_info}/RECORD"
    if record_name not in wheel.data:
        return Result("record", False, f"no {record_name}")
    rows: dict[str, tuple[str, str]] = {}
    for row in csv.reader(io.StringIO(wheel.text(record_name))):
        if row:
            path, digest, size = (row + ["", ""])[:3]
            rows[path] = (digest, size)
    unlisted = sorted(set(wheel.data) - set(rows))
    phantom = sorted(set(rows) - set(wheel.data))
    wrong = sorted(
        path for path, (digest, size) in rows.items()
        if path in wheel.data and path != record_name
        and (digest != _digest(wheel.data[path]) or size != str(len(wheel.data[path])))
    )
    problems = []
    if unlisted:
        problems.append(f"not in RECORD: {_names(unlisted)}")
    if phantom:
        problems.append(f"in RECORD but not in the wheel: {_names(phantom)}")
    if wrong:
        problems.append(f"sha256 or size differs from RECORD: {_names(wrong)}")
    if problems:
        return Result("record", False, "; ".join(problems))
    return Result("record", True, f"{len(rows) - 1} files with their sha256 and size")


def _codec_library(name: str) -> bool:
    base = name.rsplit("/", 1)[-1].lower()
    return base.startswith("libopenh264") or ("openh264" in base and base.endswith(CODEC_SUFFIXES))


def check_no_codec(wheel: Wheel) -> Result:
    # OpenH264's binary licence covers only a library each user downloads, so it is never bundled.
    found = sorted(name for name in wheel.data if _codec_library(name))
    if found:
        return Result("no video codec", False, f"the OpenH264 library is bundled: {_names(found)}")
    return Result("no video codec", True, "no OpenH264 library: serve downloads it at first launch")


def run_checks(wheel_path: Path, repo: Path | None, *, allow_untracked: bool = False) -> list[Result]:
    wheel = Wheel(wheel_path)
    results = [check_name(wheel, repo), check_runtime_files(wheel)]
    if repo is not None:
        results.append(check_tracked_files(wheel, repo, allow_untracked=allow_untracked))
    results += [check_no_test_or_cache_files(wheel), check_record(wheel), check_no_codec(wheel)]
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check an engine wheel before Robot App Store bundles it.")
    parser.add_argument("wheel", type=Path, help="the monorobot-<version>-py3-none-any.whl to check")
    parser.add_argument("--repo", type=Path, default=REPO,
                        help=f"the checkout the wheel was built from (default: {REPO})")
    parser.add_argument("--no-git", action="store_true",
                        help="skip the checks that need the checkout: its version and the files git tracks")
    parser.add_argument("--allow-untracked", action="store_true",
                        help="accept new files git doesn't track yet (nor ignores), as in a working tree in progress")
    args = parser.parse_args(argv)
    try:
        results = run_checks(args.wheel.expanduser(), None if args.no_git else args.repo.expanduser().resolve(),
                             allow_untracked=args.allow_untracked)
    except Unreadable as exc:
        print(f"check_engine_wheel: {exc}", file=sys.stderr)
        return 2
    for result in results:
        print(result.line(), flush=True)
    failed = [result.name for result in results if not result.ok]
    if failed:
        print(f"check_engine_wheel: {len(failed)} of {len(results)} checks failed ({', '.join(failed)}): "
              f"{args.wheel}", file=sys.stderr)
        return 1
    print(f"check_engine_wheel: all {len(results)} checks passed: {args.wheel}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

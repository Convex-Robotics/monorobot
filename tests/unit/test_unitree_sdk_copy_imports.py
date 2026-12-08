"""The engine's copy of the Unitree SDK: its files, their sums and its imports, read as text, never imported."""

from __future__ import annotations

import ast
import hashlib
import re
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[2]
SUPPORT = REPO / "monorobot" / "hal" / "adapters" / "unitree_sdk"
COPY = SUPPORT / "unitree_sdk2py"
PACKAGE = "monorobot.hal.adapters.unitree_sdk.unitree_sdk2py"
PREFIX = f"{PACKAGE}."
UPSTREAM_WORD = re.compile(r"(?<![\w.])unitree_sdk2py\.")
FILE_LINE = re.compile(r"^(?P<sum>[0-9a-f]{64}|-)  (?P<path>\S+)(?:  (?P<mark>patched|added))?$")
# Files of ours in the copy's folder that are not the maker's.
OURS = {"ruff.toml"}
OUTSIDE = {"cyclonedds"}
CACHES = {"__pycache__", ".ruff_cache", ".pytest_cache", ".mypy_cache"}


def _listed() -> dict[str, tuple[str, str | None]]:
    """{path under unitree_sdk2py/: (sha256 or "-", mark)} from SOURCE.txt."""
    text = (SUPPORT / "SOURCE.txt").read_text(encoding="utf-8")
    found: dict[str, tuple[str, str | None]] = {}
    for line in text.splitlines():
        match = FILE_LINE.match(line)
        if match:
            assert match["path"] not in found, f"SOURCE.txt lists {match['path']} twice"
            found[match["path"]] = (match["sum"], match["mark"])
    return found


LISTED = _listed()


def _copied() -> list[str]:
    return sorted(p.relative_to(COPY).as_posix() for p in COPY.rglob("*")
                  if p.is_file() and not CACHES & set(p.parts) and p.name not in OURS)


def _python_files() -> list[Path]:
    return sorted(p for p in COPY.rglob("*.py") if not CACHES & set(p.parts))


def _module_file(dotted: str) -> Path | None:
    if dotted == PACKAGE:
        return COPY / "__init__.py"
    assert dotted.startswith(PREFIX), dotted
    base = COPY.joinpath(*dotted[len(PREFIX):].split("."))
    for candidate in (base.with_suffix(".py"), base / "__init__.py"):
        if candidate.is_file():
            return candidate
    return None


def _dotted(path: Path) -> str:
    parts = list(path.relative_to(COPY).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join([PACKAGE, *parts])


def _top_level_names(path: Path) -> tuple[set[str], bool]:
    names: set[str] = set()
    star = False
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if alias.name == "*":
                    star = True
                else:
                    names.add(alias.asname or alias.name.split(".")[0])
    return names, star


def test_source_lists_the_maker_commit_and_the_licence() -> None:
    text = (SUPPORT / "SOURCE.txt").read_text(encoding="utf-8")
    assert "https://github.com/unitreerobotics/unitree_sdk2_python" in text
    assert "814556d15970dd2ecf1c9984e845ca02ab07e206" in text
    assert (SUPPORT / "LICENSE").read_text(encoding="utf-8").startswith("BSD 3-Clause License")


def test_every_copied_file_is_listed_and_every_listed_file_is_there() -> None:
    copied = _copied()
    assert copied, "the copy is empty"
    assert sorted(LISTED) == copied


def test_each_file_not_patched_is_the_maker_file_once_the_rewrite_is_undone() -> None:
    checked = 0
    for path, (digest, mark) in LISTED.items():
        if mark is not None:
            continue
        data = (COPY / path).read_bytes().replace(PREFIX.encode(), b"unitree_sdk2py.")
        assert hashlib.sha256(data).hexdigest() == digest, f"{path} differs from the maker's file"
        checked += 1
    assert checked > 100


def test_patched_and_added_files_are_the_ones_the_source_explains() -> None:
    marked = {path: mark for path, (_, mark) in LISTED.items() if mark is not None}
    assert marked == {
        "__init__.py": "patched",
        "core/channel.py": "patched",
        "core/channel_config.py": "patched",
        "r1/__init__.py": "added",
        "r1/loco/__init__.py": "added",
    }
    for path, (digest, mark) in LISTED.items():
        assert (digest == "-") == (mark == "added"), f"{path}: an added file has no sum, and only it"


def test_no_file_names_the_maker_package_without_the_rewrite() -> None:
    for path in COPY.rglob("*"):
        if path.is_file() and not CACHES & set(path.parts):
            text = path.read_text(encoding="utf-8")
            left = UPSTREAM_WORD.findall(text.replace(PREFIX, ""))
            assert not left, f"{path.relative_to(COPY)} still names unitree_sdk2py. without the rewrite"


def test_every_import_resolves_to_a_copied_file_or_an_allowed_package() -> None:
    problems: list[str] = []
    for path in _python_files():
        here = _dotted(path)
        package = here if path.name == "__init__.py" else here.rsplit(".", 1)[0]
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            where = f"{path.relative_to(COPY)}:{getattr(node, 'lineno', 0)}"
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if alias.name.startswith(PREFIX):
                        if _module_file(alias.name) is None:
                            problems.append(f"{where}: {alias.name} is not in the copy")
                    elif top not in sys.stdlib_module_names and top not in OUTSIDE:
                        problems.append(f"{where}: imports {alias.name}, from outside the copy")
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0:
                    module = node.module or ""
                    top = module.split(".")[0]
                    if module.startswith(PREFIX) or module == PACKAGE:
                        target = _module_file(module)
                        if target is None:
                            problems.append(f"{where}: {module} is not in the copy")
                    elif top not in sys.stdlib_module_names and top not in OUTSIDE:
                        problems.append(f"{where}: imports from {module}, outside the copy")
                    continue
                base = package.split(".")
                if node.level > 1:
                    base = base[: -(node.level - 1)]
                module = ".".join(base + ([node.module] if node.module else []))
                target = _module_file(module)
                if target is None:
                    problems.append(f"{where}: {module} is not in the copy")
                    continue
                names, star = _top_level_names(target)
                for alias in node.names:
                    if alias.name == "*" or star or alias.name in names:
                        continue
                    if target.name == "__init__.py" and _module_file(f"{module}.{alias.name}") is not None:
                        continue
                    problems.append(f"{where}: {module} has no {alias.name}")
    assert not problems, "\n".join(problems)


def test_every_type_named_as_a_string_is_in_the_copy() -> None:
    named = re.compile(r"'(" + re.escape(PREFIX) + r"[\w.]+)'")
    seen = 0
    for path in _python_files():
        for dotted in named.findall(path.read_text(encoding="utf-8")):
            module, name = dotted.rsplit(".", 1)
            target = _module_file(module)
            assert target is not None, f"{path.relative_to(COPY)}: {module} is not in the copy"
            names, star = _top_level_names(target)
            assert star or name in names, f"{path.relative_to(COPY)}: {module} has no {name}"
            seen += 1
    assert seen > 20


def test_the_address_template_is_there_and_nothing_writes_a_trace() -> None:
    config = (COPY / "core" / "channel_config.py").read_text(encoding="utf-8")
    assert 'address="$__IF_ADDRESS__$"' in config
    assert 'name="$__IF_NAME__$"' in config
    for path in _python_files():
        text = path.read_text(encoding="utf-8")
        assert "<Tracing>" not in text and "cdds.LOG" not in text, f"{path.relative_to(COPY)} turns tracing on"
    channel = (COPY / "core" / "channel.py").read_text(encoding="utf-8")
    assert "networkAddress: str | None = None" in channel


def test_no_engine_module_imports_the_copy_outside_a_function() -> None:
    """The copy imports cyclonedds at its top, so the engine starts only if nothing imports it at import time."""
    found = []
    for path in sorted((REPO / "monorobot").rglob("*.py")):
        if SUPPORT in path.parents:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        inside = {id(n) for f in ast.walk(tree) if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef))
                  for n in ast.walk(f)}
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                names = [node.module or ""]
            if any(n.startswith("monorobot.hal.adapters.unitree_sdk") for n in names) and id(node) not in inside:
                found.append(f"{path.relative_to(REPO)}:{node.lineno}")
    assert not found, f"these import the Unitree SDK copy when they are imported: {found}"

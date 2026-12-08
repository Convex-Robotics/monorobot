"""The engine's copy of the Kinova Kortex API, read as text and never imported, so this runs with no extra installed."""

from __future__ import annotations

import ast
import hashlib
import re
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[2]
SUPPORT = REPO / "monorobot" / "hal" / "adapters" / "kinova_sdk"
COPY = SUPPORT / "kortex_api"
FILE_LINE = re.compile(r"^(?P<sum>[0-9a-f]{64})  (?P<path>\S+)(?:  (?P<mark>rewritten))?$")
OURS = {"ruff.toml"}
CACHES = {"__pycache__", ".ruff_cache", ".pytest_cache", ".mypy_cache"}
GENERATED = ("Base", "Common", "Errors", "Frame", "ProductConfiguration", "Session")
OUTSIDE = {"google", "deprecated"}


def _source() -> str:
    return (SUPPORT / "SOURCE.txt").read_text(encoding="utf-8")


def _listed() -> dict[str, tuple[str, str | None]]:
    found: dict[str, tuple[str, str | None]] = {}
    for line in _source().splitlines():
        match = FILE_LINE.match(line)
        if match and not match["path"].endswith(".proto"):
            assert match["path"] not in found, f"SOURCE.txt lists {match['path']} twice"
            found[match["path"]] = (match["sum"], match["mark"])
    return found


def _copied() -> list[str]:
    return sorted(p.relative_to(COPY).as_posix() for p in COPY.rglob("*")
                  if p.is_file() and not CACHES & set(p.parts) and p.name not in OURS)


def _undo_rewrite(path: str, data: bytes) -> bytes:
    if path == "UDPTransport.py":
        return data.replace(b"from .ITransportClient import", b"from kortex_api.ITransportClient import")
    if path.startswith("autogen/messages/") and path.endswith("_pb2.py"):
        text = data.decode("utf-8")
        text = re.sub(r"^from \. import (\w+_pb2) as", r"import \1 as", text, flags=re.M)
        text = re.sub(r"^from \.(\w+_pb2) import \*", r"from \1 import *", text, flags=re.M)
        return text.encode("utf-8")
    return data


def test_every_copied_file_is_listed_and_every_listed_file_is_copied() -> None:
    assert _copied() == sorted(_listed())


@pytest.mark.parametrize("path", sorted(_listed()))
def test_each_file_is_the_maker_s_or_the_compiler_s_with_only_the_listed_change(path: str) -> None:
    digest, mark = _listed()[path]
    data = (COPY / path).read_bytes()
    original = _undo_rewrite(path, data)
    assert hashlib.sha256(original).hexdigest() == digest, path
    imports_another = re.search(rb"^import \w+_pb2 as", original, flags=re.M) is not None
    if mark == "rewritten" or imports_another:
        assert original != data, f"{path} is listed as changed but is not"
    else:
        assert original == data


def test_the_generated_modules_are_the_six_the_copied_files_import() -> None:
    generated = sorted(p.stem for p in (COPY / "autogen" / "messages").glob("*_pb2.py"))
    assert generated == sorted(f"{name}_pb2" for name in GENERATED)
    for name in GENERATED:
        assert f"{name}.proto" in _source()


def test_no_cyclic_stub_nor_any_stub_the_driver_does_not_use_is_copied() -> None:
    stubs = sorted(p.name for p in (COPY / "autogen" / "client_stubs").glob("*.py"))
    assert stubs == ["BaseClientRpc.py", "SessionClientRpc.py", "__init__.py"]
    assert not list(COPY.rglob("*Cyclic*"))


def test_the_copy_imports_only_itself_the_standard_library_protobuf_and_deprecated() -> None:
    outside: set[str] = set()
    for path in sorted(COPY.rglob("*.py")):
        if CACHES & set(path.parts):
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                outside |= {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                outside.add(node.module.split(".")[0])
    assert outside - set(sys.stdlib_module_names) == OUTSIDE


def test_the_source_names_the_wheel_the_protos_the_compiler_and_the_licence() -> None:
    text = _source()
    assert "5796425d48f0ab70c56ce9ecf06b8ab91f0b951319266e5d4c0b179cdb9e99cf" in text
    assert "f99e50b3d1d1dd58ece71349e7782ff14ae3817b74cd1550263e1186e4371769" in text
    assert "libprotoc 33.5" in text and "grpcio-tools 1.81.0" in text
    assert "9782b6baca1a69a1a5204f9de8924d2dec7159aa" in text
    licence = (SUPPORT / "LICENSE").read_text(encoding="utf-8")
    assert licence.startswith("Copyright (c) 2018, Kinova inc.")
    assert "Neither the name of the copyright holder" in licence


def test_the_copy_keeps_the_lint_rules_off() -> None:
    assert 'exclude = ["*"]' in (COPY / "ruff.toml").read_text(encoding="utf-8")


def test_the_package_imports_nothing() -> None:
    tree = ast.parse((SUPPORT / "__init__.py").read_text(encoding="utf-8"))
    assert all(isinstance(node, ast.Expr) for node in tree.body)


def test_the_compiled_engine_ships_the_copy_as_source() -> None:
    text = (REPO / "scripts" / "build_compiled_wheel.py").read_text(encoding="utf-8")
    assert '"monorobot/hal/adapters/kinova_sdk/"' in text

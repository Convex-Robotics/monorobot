"""Change one value in an app's ``pyproject.toml`` as a text edit, keeping the maker's comments and layout.

The edited text, read with ``tomllib``, must be the old document with that one value changed. Anything that
can't be done safely raises ``PyprojectEditError`` and leaves the file untouched.
"""

from __future__ import annotations

import copy
import os
import re
import stat
import tempfile
import tomllib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

TOOL_TABLE: tuple[str, ...] = ("tool", "monorobot")

_BARE_KEY_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_ESCAPES = {'"': '\\"', "\\": "\\\\", "\b": "\\b", "\t": "\\t", "\n": "\\n", "\f": "\\f", "\r": "\\r"}


class PyprojectEditError(ValueError):
    """The value could not be written safely; the file was left as it was."""


def toml_string(text: str) -> str:
    out: list[str] = []
    for ch in text:
        code = ord(ch)
        if ch in _ESCAPES:
            out.append(_ESCAPES[ch])
        elif code < 0x20 or code == 0x7F:
            out.append(f"\\u{code:04X}")
        elif 0xD800 <= code <= 0xDFFF:
            raise PyprojectEditError("the text holds a broken character (a lone surrogate) that a file can't hold")
        else:
            out.append(ch)
    return '"' + "".join(out) + '"'


def _check_name(name: str, what: str) -> None:
    if not _BARE_KEY_RE.fullmatch(name):
        raise PyprojectEditError(f"{what} {name!r} must use only letters, digits, '_' and '-'")


def _parse(text: str, what: str) -> dict[str, Any]:
    try:
        return tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise PyprojectEditError(f"{what} is not valid TOML: {exc}") from exc


def _header_path(line: str) -> tuple[tuple[str, ...], bool]:
    """The table a header line opens, and whether it is an array of tables (``[[...]]``)."""
    node: Any = _parse(line, f"the table header {line.strip()!r}")
    path: list[str] = []
    while isinstance(node, dict) and len(node) == 1:
        name, node = next(iter(node.items()))
        path.append(name)
    if isinstance(node, list):
        return tuple(path), True
    return tuple(path), False


def _statement_length(lines: list[str], start: int) -> int:
    """How many lines the key/value statement at ``start`` takes: the shortest run that reads as TOML on its own."""
    for end in range(start + 1, len(lines) + 1):
        try:
            tomllib.loads("".join(lines[start:end]))
        except tomllib.TOMLDecodeError:
            continue
        return end - start
    raise PyprojectEditError(f"line {start + 1} of pyproject.toml can't be read")


def _locate(lines: list[str], table: tuple[str, ...], key: str) -> tuple[int | None, tuple[int, int] | None]:
    """Where ``[table]``'s header is, and where its ``key = ...`` statement is (first and end line), if anywhere."""
    header: int | None = None
    found: tuple[int, int] | None = None
    current: tuple[str, ...] | None = ()
    i = 0
    while i < len(lines):
        text = lines[i].strip()
        if not text or text.startswith("#"):
            i += 1
            continue
        if text.startswith("["):
            path, is_array = _header_path(lines[i])
            current = None if is_array else path
            if current == table:
                if header is not None:
                    raise PyprojectEditError(f"[{'.'.join(table)}] appears twice in pyproject.toml")
                header = i
            i += 1
            continue
        length = _statement_length(lines, i)
        if current == table and found is None:
            statement = _parse("".join(lines[i:i + length]), f"line {i + 1} of pyproject.toml")
            if list(statement) == [key]:
                found = (i, i + length)
        i += length
    return header, found


def _expected(document: dict[str, Any], table: tuple[str, ...], key: str, value: str) -> dict[str, Any]:
    expected = copy.deepcopy(document)
    node: Any = expected
    for name in table:
        node = node.setdefault(name, {})
        if not isinstance(node, dict):
            raise PyprojectEditError(f"{'.'.join(table)} in pyproject.toml is not a table")
    node[key] = value
    return expected


def set_value_in_text(text: str, table: Sequence[str], key: str, value: str) -> str:
    """``text`` (a whole ``pyproject.toml``) with ``[table] key = "value"``. Raises ``PyprojectEditError``."""
    path = tuple(table)
    if not path:
        raise PyprojectEditError("a table is needed")
    for name in path:
        _check_name(name, "the table name")
    _check_name(key, "the key")
    if not isinstance(value, str):
        raise PyprojectEditError(f"the value must be a string (got {type(value).__name__})")
    document = _parse(text, "pyproject.toml")
    expected = _expected(document, path, key, value)
    lines = text.splitlines(keepends=True)
    eol = "\r\n" if lines and lines[0].endswith("\r\n") else "\n"
    line = f"{key} = {toml_string(value)}{eol}"
    header, found = _locate(lines, path, key)
    if found is not None:
        start, end = found
        indent = lines[start][: len(lines[start]) - len(lines[start].lstrip(" \t"))]
        lines[start:end] = [indent + line]
    elif header is not None:
        if not lines[header].endswith(("\n", "\r")):
            lines[header] += eol
        lines.insert(header + 1, line)
    else:
        if lines and not lines[-1].endswith(("\n", "\r")):
            lines[-1] += eol
        if lines and lines[-1].strip():
            lines.append(eol)
        lines.append(f"[{'.'.join(path)}]{eol}")
        lines.append(line)
    edited = "".join(lines)
    if _parse(edited, "the edited pyproject.toml") != expected:
        raise PyprojectEditError(
            f"pyproject.toml is laid out in a way that can't be edited safely; set {key} under "
            f"[{'.'.join(path)}] by hand"
        )
    return edited


def _write(path: Path, data: bytes, mode: int) -> None:
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def set_value(path: Path, table: Sequence[str], key: str, value: str) -> None:
    path = Path(path)
    if path.is_symlink():
        raise PyprojectEditError(f"{path} is a link; edit the file it points to by hand")
    try:
        raw = path.read_bytes()
        mode = stat.S_IMODE(path.stat().st_mode)
    except OSError as exc:
        raise PyprojectEditError(f"{path} can't be read: {exc}") from exc
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise PyprojectEditError(f"{path} is not UTF-8 text") from exc
    edited = set_value_in_text(text, table, key, value)
    if edited == text:
        return
    try:
        _write(path, edited.encode("utf-8"), mode)
    except OSError as exc:
        raise PyprojectEditError(f"{path} can't be written: {exc}") from exc
    try:
        same = tomllib.loads(path.read_text(encoding="utf-8")) == tomllib.loads(edited)
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        same = False
    if not same:
        try:
            _write(path, raw, mode)
        except OSError as exc:
            raise PyprojectEditError(f"{path} changed while it was written and could not be put back: {exc}") from exc
        raise PyprojectEditError(f"{path} changed while it was written, so it was put back as it was")


def set_tool_value(path: Path, key: str, value: str) -> None:
    set_value(path, TOOL_TABLE, key, value)


__all__ = ["TOOL_TABLE", "PyprojectEditError", "set_tool_value", "set_value", "set_value_in_text", "toml_string"]

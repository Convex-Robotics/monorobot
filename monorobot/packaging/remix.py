"""Remix: copy an installed app into a folder of your own, to change it and publish it as yours.

Nothing appears at the destination until the copy is whole.
"""

from __future__ import annotations

import errno
import os
import re
import shutil
import stat
import tempfile
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from monorobot.packaging.install import INSTALL_RECORD, NotInstalledError, installed_app
from monorobot.packaging.manifest import APP_NAME_PATTERN, MANIFEST_FILENAME, REMIX_OF_RE
from monorobot.packaging.remote import path_key
from monorobot.paths import apps_root as _default_apps_root
from monorobot.paths import is_within, monorobot_home, tilde
from monorobot.store.errors import DiskFullError

REMIX_VERSION = "0.1.0"
PYPROJECT = "pyproject.toml"
# Licenses known to allow changed copies (SPDX ids, compared without case).
OPEN_LICENSES = ("MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC", "MPL-2.0")

_NAME_RE = re.compile(rf"^{APP_NAME_PATTERN}$")
_SKIP_AT_ROOT = frozenset({MANIFEST_FILENAME, INSTALL_RECORD, "dist"})
_SKIP_ANYWHERE = frozenset({"__pycache__", ".DS_Store"})
_SKIP_SUFFIXES = (".pyc",)
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")
_MAX_LICENSE_TEXT = 100
_OPEN = frozenset(name.casefold() for name in OPEN_LICENSES)
_DISK_FULL = {errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC)}


class RemixError(RuntimeError):
    """The installed app can't be copied: its folder is incomplete (no readable ``pyproject.toml``)."""


class BadRemixName(RemixError):
    pass


class BadRemixFolder(RemixError):
    """The destination folder can't hold the copy: not a folder, not writable, or inside the engine's folder."""


class RemixFolderExists(RemixError):
    pass


class RemixDiskFull(RemixError, DiskFullError):
    """The disk filled up while copying. Nothing is left behind."""


@dataclass(frozen=True)
class RemixResult:
    path: Path
    remix_of: str
    license_note: str | None

    def to_dict(self) -> dict[str, Any]:
        return {"path": str(self.path), "remix_of": self.remix_of, "license_note": self.license_note}


def remix_app(name: str, dest_folder: Path, new_name: str, *, apps_root: Path | None = None) -> RemixResult:
    """Copy the installed app ``name`` to ``<dest_folder>/<new_name>`` as a new app that credits it. ``dest_folder``
    is made when it is missing. Raises ``NotInstalledError`` or a ``RemixError``."""
    root = apps_root or _default_apps_root()
    app = installed_app(name, apps_root=root)
    if app is None:
        raise NotInstalledError(f"{name} is not installed", name=name)
    if not _NAME_RE.fullmatch(new_name):
        raise BadRemixName(
            f"{new_name!r} is not an app name: use lowercase letters, digits, '-' and '_', starting with a letter "
            "(at most 64)"
        )
    # The app folder may be a link: copy what it points to.
    source = app.path.resolve()
    credit = _credit(app.origin.owner, name, app.version)
    edited, remix_of = remix_pyproject(_read_pyproject(source, name), name=new_name, remix_of=credit, app=name)
    license_text = app.manifest.license if app.manifest is not None else ""

    parent = _destination(Path(dest_folder), source, root)
    dest = parent / new_name
    if os.path.lexists(dest):
        raise RemixFolderExists(f"{tilde(dest)} already exists. Pick another name")
    try:
        work = Path(tempfile.mkdtemp(prefix=f".{new_name}.", suffix=".remixing", dir=parent))
    except OSError as exc:
        raise _write_failure(exc, parent) from exc
    try:
        copy = work / new_name
        _copy_tree(source, copy, remote=_remote_weights(app.manifest), folder=parent)
        _write_text(copy / PYPROJECT, edited, parent)
        if os.path.lexists(dest):
            raise RemixFolderExists(f"{tilde(dest)} appeared while copying. Pick another name")
        try:
            os.rename(copy, dest)
        except OSError as exc:
            if exc.errno in (errno.EEXIST, errno.ENOTEMPTY, errno.ENOTDIR):
                raise RemixFolderExists(f"{tilde(dest)} appeared while copying. Pick another name") from exc
            raise _write_failure(exc, parent) from exc
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return RemixResult(path=dest, remix_of=remix_of, license_note=license_note(name, license_text))


def license_note(app: str, license_text: str) -> str | None:
    """A note when ``license_text`` (an SPDX id or expression) may not allow changed copies, else None."""
    text = _CONTROL_CHARS.sub("", license_text).strip()
    if _open_license(text):
        return None
    if not text:
        return (f"{app} names no license, so it may not allow changed copies. "
                "Check with its maker before you share yours.")
    if len(text) > _MAX_LICENSE_TEXT:
        text = text[:_MAX_LICENSE_TEXT - 3].rstrip() + "..."
    return f"The license of {app} ({text}) may not allow changed copies. Check it before you share yours."


def _open_license(text: str) -> bool:
    """True when the SPDX expression allows changed copies: ``A OR B`` with one open id, ``A AND B`` with all open.
    ``WITH <exception>`` only adds permissions, so it is read as the license before it."""
    words = text.replace("(", " ").replace(")", " ").split()
    ids: list[str] = []
    ops: set[str] = set()
    skip = False
    for word in words:
        upper = word.upper()
        if skip:
            skip = False
        elif upper == "WITH":
            skip = True
        elif upper in ("AND", "OR"):
            ops.add(upper)
        else:
            ids.append(word.removesuffix("+").casefold())
    if not ids:
        return False
    if ops == {"OR"}:
        return any(i in _OPEN for i in ids)
    return all(i in _OPEN for i in ids)


def _destination(folder: Path, source: Path, root: Path) -> Path:
    """The resolved folder to put the copy in, made when missing. Never the engine's own folder, nor the app."""
    try:
        parent = folder.expanduser().resolve()
        engine = [monorobot_home().expanduser().resolve(), root.resolve()]
    except (OSError, RuntimeError) as exc:
        raise BadRemixFolder(f"{folder} can't be resolved: {exc}") from exc
    # By file identity as well as by name: on a Mac, ~/.MONOROBOT/apps is the engine's ~/.monorobot/apps.
    for inside in engine:
        if is_within(parent, inside):
            raise BadRemixFolder(f"{tilde(parent)} is inside the engine's own folder {tilde(inside)}. Pick another one")
    if is_within(parent, source):
        raise BadRemixFolder(f"{tilde(parent)} is inside the app being copied. Pick another folder")
    try:
        parent.mkdir(parents=True, exist_ok=True)
    except FileExistsError as exc:
        raise BadRemixFolder(f"{tilde(parent)} is not a folder") from exc
    except OSError as exc:
        raise _write_failure(exc, parent) from exc
    if not parent.is_dir():
        raise BadRemixFolder(f"{tilde(parent)} is not a folder")
    return parent


def _credit(owner: str, name: str, version: str) -> str | None:
    credit = f"{owner}/{name}@{version}"
    return credit if owner and version and REMIX_OF_RE.fullmatch(credit) else None


def _remote_weights(manifest: Any) -> frozenset[str]:
    """The weight paths the app references on Hugging Face (hard links into the download cache), compared folded."""
    if manifest is None:
        return frozenset()
    return frozenset(path_key(entry.path) for entry in manifest.remote_weights)


def _read_pyproject(source: Path, name: str) -> str:
    path = source / PYPROJECT
    try:
        if not stat.S_ISREG(os.lstat(path).st_mode):
            raise RemixError(f"{name}'s {PYPROJECT} is not a plain file, so it can't be copied")
        # Not read_text: it would turn "\r\n" line ends into "\n".
        text = path.read_bytes().decode("utf-8")
        tomllib.loads(text)
    except FileNotFoundError as exc:
        raise RemixError(f"{name} has no {PYPROJECT}, so it can't be copied. Install it again") from exc
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise RemixError(f"{name}'s {PYPROJECT} can't be read: {exc}") from exc
    return text


def _skipped(rel: Path, remote: frozenset[str]) -> bool:
    if len(rel.parts) == 1 and rel.name in _SKIP_AT_ROOT:
        return True
    if rel.name in _SKIP_ANYWHERE or rel.name.endswith(_SKIP_SUFFIXES):
        return True
    return path_key(rel.as_posix()) in remote


def _copy_tree(source: Path, copy: Path, *, remote: frozenset[str], folder: Path) -> None:
    _make_dir(copy, folder)
    pending: list[Path] = [Path()]
    while pending:
        rel = pending.pop()
        try:
            with os.scandir(source / rel) as listing:
                entries = sorted(listing, key=lambda e: e.name)
        except OSError as exc:
            raise RemixError(f"could not read {tilde(source / rel)}: {exc}") from exc
        for entry in entries:
            child = rel / entry.name
            if _skipped(child, remote):
                continue
            try:
                info = entry.stat(follow_symlinks=False)
            except OSError as exc:
                raise RemixError(f"could not read {tilde(source / child)}: {exc}") from exc
            if stat.S_ISDIR(info.st_mode):
                _make_dir(copy / child, folder)
                pending.append(child)
            elif stat.S_ISREG(info.st_mode):
                _copy_file(source / child, copy / child, info.st_mode, folder)
            # Links and special files are never followed and never copied.


def _make_dir(path: Path, folder: Path) -> None:
    try:
        os.mkdir(path, 0o755)
    except OSError as exc:
        raise _write_failure(exc, folder) from exc


def _copy_file(src: Path, dst: Path, mode: int, folder: Path) -> None:
    """Copy one file without following links; the copy keeps its execute bits and is always yours to write."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(src, flags)
    except OSError as exc:
        raise RemixError(f"could not read {tilde(src)}: {exc}") from exc
    with os.fdopen(fd, "rb") as reader:
        try:
            out = os.open(dst, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
                          (mode & 0o777) | stat.S_IRUSR | stat.S_IWUSR)
            with os.fdopen(out, "wb") as writer:
                while chunk := _read(reader, src):
                    writer.write(chunk)
        # A full disk may first show when the copy is closed, not while writing.
        except OSError as exc:
            raise _write_failure(exc, folder) from exc


def _read(reader: Any, src: Path) -> bytes:
    try:
        return reader.read(1024 * 1024)
    except OSError as exc:
        raise RemixError(f"could not read {tilde(src)}: {exc}") from exc


def _write_text(path: Path, text: str, folder: Path) -> None:
    try:
        path.unlink(missing_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o644)
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
            stream.write(text)
    except OSError as exc:
        raise _write_failure(exc, folder) from exc


def _write_failure(exc: OSError, folder: Path) -> RemixError:
    if exc.errno in _DISK_FULL:
        return RemixDiskFull(f"the disk filled up while copying into {tilde(folder)}. Nothing was made")
    return BadRemixFolder(f"could not write in {tilde(folder)}: {exc.strerror or exc}")


_PART = r'(?:[A-Za-z0-9_-]+|"(?:[^"\\\n]|\\.)*"|\'[^\'\n]*\')'
_KEY = rf"{_PART}(?:[ \t]*\.[ \t]*{_PART})*"
_PART_RE = re.compile(_PART)
_KEY_RE = re.compile(rf"[ \t]*(?P<key>{_KEY})[ \t]*=")
_HEADER_RE = re.compile(rf"\[(?P<array>\[)?[ \t]*(?P<key>{_KEY})[ \t]*\](?(array)\])[ \t]*(?:#.*)?")
_BARE_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_ESCAPES = {"\b": "\\b", "\t": "\\t", "\n": "\\n", "\f": "\\f", "\r": "\\r", '"': '\\"', "\\": "\\\\"}
# Marks keys inside an array of tables, which these edits never touch.
_ARRAY_TABLE = "[]"

PROJECT = ("project",)
TOOL = ("tool", "monorobot")


class _Unreadable(ValueError):
    """The text edit met TOML it can't follow."""


@dataclass(frozen=True)
class _Statement:
    start: int
    end: int
    # For a header, ``table`` is the table it opens and ``key`` is ().
    table: tuple[str, ...]
    key: tuple[str, ...]
    key_text: str


def toml_string(text: str) -> str:
    out = []
    for char in text:
        if char in _ESCAPES:
            out.append(_ESCAPES[char])
        elif ord(char) < 0x20 or ord(char) == 0x7F:
            out.append(f"\\u{ord(char):04x}")
        else:
            out.append(char)
    return '"' + "".join(out) + '"'


def remix_pyproject(text: str, *, name: str, remix_of: str | None, app: str = "") -> tuple[str, str]:
    """The remix's ``pyproject.toml``, and the ``remix_of`` it ends up with ("" when none). With ``remix_of`` None,
    a ``remix_of`` already there stays. Raises ``RemixError`` when the edit can't be made."""
    try:
        edited = _set_key(text, PROJECT, "name", toml_string(name))
        edited = _set_key(edited, PROJECT, "version", toml_string(REMIX_VERSION))
        if remix_of:
            edited = _set_key(edited, TOOL, "remix_of", toml_string(remix_of))
        for key in ("author", "publisher"):
            edited = _remove_key(edited, TOOL, key)
        doc = tomllib.loads(edited)
    except (_Unreadable, tomllib.TOMLDecodeError) as exc:
        raise RemixError(f"{app or 'the app'}'s {PYPROJECT} can't be edited: {exc}") from exc
    project = _table(doc, PROJECT)
    tool = _table(doc, TOOL)
    final = tool.get("remix_of", "")
    if (
        project.get("name") != name
        or project.get("version") != REMIX_VERSION
        or (remix_of and final != remix_of)
        or "author" in tool
        or "publisher" in tool
    ):
        raise RemixError(f"{app or 'the app'}'s {PYPROJECT} is laid out in a way remix can't edit")
    return edited, final if isinstance(final, str) else ""


def _table(doc: dict[str, Any], path: tuple[str, ...]) -> dict[str, Any]:
    for key in path:
        doc = doc.get(key) if isinstance(doc, dict) else None
    return doc if isinstance(doc, dict) else {}


def _newline(text: str) -> str:
    return "\r\n" if "\r\n" in text else "\n"


def _key_parts(key_text: str) -> tuple[str, ...]:
    parts = []
    for raw in _PART_RE.findall(key_text):
        if raw.startswith('"'):
            parts.append(tomllib.loads(f"k = {raw}")["k"])
        elif raw.startswith("'"):
            parts.append(raw[1:-1])
        else:
            parts.append(raw)
    return tuple(parts)


def _key_text(parts: tuple[str, ...]) -> str:
    return ".".join(p if _BARE_RE.fullmatch(p) else toml_string(p) for p in parts)


def _line_end(text: str, pos: int) -> int:
    found = text.find("\n", pos)
    return len(text) if found < 0 else found + 1


def _statements(text: str) -> list[_Statement]:
    out: list[_Statement] = []
    table: tuple[str, ...] = ()
    pos = 0
    while pos < len(text):
        end = _line_end(text, pos)
        stripped = text[pos:end].strip()
        if not stripped or stripped.startswith("#"):
            pos = end
            continue
        if stripped.startswith("["):
            header = _HEADER_RE.fullmatch(stripped)
            if header is None:
                raise _Unreadable(f"line {text.count(chr(10), 0, pos) + 1}: a table header this edit can't read")
            table = _key_parts(header.group("key")) + ((_ARRAY_TABLE,) if header.group("array") else ())
            out.append(_Statement(pos, end, table, (), ""))
            pos = end
            continue
        key = _KEY_RE.match(text, pos)
        if key is None:
            raise _Unreadable(f"line {text.count(chr(10), 0, pos) + 1}: a line this edit can't read")
        end = _value_end(text, key.end())
        out.append(_Statement(pos, end, table, _key_parts(key.group("key")), key.group("key")))
        pos = end
    return out


def _value_end(text: str, pos: int) -> int:
    depth = 0
    i = pos
    while i < len(text):
        if text.startswith('"""', i) or text.startswith("'''", i):
            i = _close_multiline(text, i)
            continue
        char = text[i]
        if char in "\"'":
            i = _close_string(text, i)
            continue
        if char == "#":
            i = text.find("\n", i)
            if i < 0:
                return len(text)
            continue
        if char in "[{":
            depth += 1
        elif char in "]}":
            depth -= 1
        elif char == "\n" and depth <= 0:
            return i + 1
        i += 1
    if depth > 0:
        raise _Unreadable("an array or inline table that never closes")
    return len(text)


def _close_string(text: str, i: int) -> int:
    quote = text[i]
    j = i + 1
    while j < len(text) and text[j] != "\n":
        if quote == '"' and text[j] == "\\":
            j += 2
            continue
        if text[j] == quote:
            return j + 1
        j += 1
    raise _Unreadable("a string that never closes")


def _close_multiline(text: str, i: int) -> int:
    delim = text[i:i + 3]
    j = i + 3
    while j < len(text):
        if delim == '"""' and text[j] == "\\":
            j += 2
            continue
        if text.startswith(delim, j):
            end = j + 3
            extra = 0
            # TOML allows one or two quotes right before the closing delimiter.
            while extra < 2 and end < len(text) and text[end] == delim[0]:
                end += 1
                extra += 1
            return end
        j += 1
    raise _Unreadable("a multi-line string that never closes")


def _with_newline(text: str) -> str:
    return text if not text or text.endswith("\n") else text + _newline(text)


def _set_key(text: str, table: tuple[str, ...], key: str, value: str) -> str:
    """Set ``table.key`` to the TOML ``value``: on its own line where it is, else in its table, else in a new table."""
    nl = _newline(text)
    statements = _statements(text)
    path = (*table, key)
    for s in statements:
        if s.key and s.table + s.key == path:
            line = text[s.start:s.end]
            indent = line[:len(line) - len(line.lstrip(" \t"))]
            return text[:s.start] + f"{indent}{s.key_text} = {value}{nl}" + text[s.end:]
    for s in statements:
        if not s.key and s.table == table:
            head = _with_newline(text[:s.end])
            return head + f"{key} = {value}{nl}" + text[s.end:]
    # The table is made by dotted keys in a table above it (`[tool]` then `monorobot.author = ...`): add one more.
    dotted = [s for s in statements
              if s.key and len(s.table) < len(table) and (s.table + s.key)[:len(table)] == table]
    if dotted:
        s = dotted[-1]
        relative = _key_text((*table[len(s.table):], key))
        head = _with_newline(text[:s.end])
        return head + f"{relative} = {value}{nl}" + text[s.end:]
    # The app template ships a commented "# [tool.monorobot]" header: make it real, so its lines can be uncommented.
    commented = _commented_header(text, statements, table)
    if commented is not None:
        start, end = commented
        return text[:start] + f"[{_key_text(table)}]{nl}{key} = {value}{nl}" + text[end:]
    return _with_newline(text) + f"{nl}[{_key_text(table)}]{nl}{key} = {value}{nl}"


def _commented_header(text: str, statements: list[_Statement], table: tuple[str, ...]) -> tuple[int, int] | None:
    """The line ``# [<table>]`` when a real header can take its place: no key follows it before the next table."""
    line = re.compile(rf"(?m)^[ \t]*#[ \t]*\[[ \t]*{re.escape(_key_text(table))}[ \t]*\][ \t]*\r?$")
    for found in line.finditer(text):
        start, end = found.start(), _line_end(text, found.start())
        if any(s.start <= start < s.end for s in statements):
            continue
        after = next((s for s in statements if s.start >= end), None)
        if after is None or not after.key:
            return start, end
    return None


def _remove_key(text: str, table: tuple[str, ...], key: str) -> str:
    path = (*table, key)
    for s in reversed(_statements(text)):
        if s.key and s.table + s.key == path:
            text = text[:s.start] + text[s.end:]
    return text


__all__ = [
    "OPEN_LICENSES",
    "REMIX_VERSION",
    "BadRemixFolder",
    "BadRemixName",
    "RemixDiskFull",
    "RemixError",
    "RemixFolderExists",
    "RemixResult",
    "license_note",
    "remix_app",
    "remix_pyproject",
    "toml_string",
]

"""Shared helpers for CLI commands that operate on an app project and edit its robot.yaml.

robot.yaml is edited with ruamel's round-trip mode so user comments and formatting survive.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap, CommentedSeq
from ruamel.yaml.error import YAMLError

from monorobot.cli import ui


def find_project_root(start: Path | None = None) -> Path:
    """The first directory at or above ``start`` (default: cwd) that holds ``main.py`` and ``robot.yaml``.

    The walk stops at the user's home dir or the filesystem root, and exits with an error if nothing is found.
    """
    try:
        start = (start or Path.cwd()).resolve()
    except FileNotFoundError:
        raise ui.fail("the current directory no longer exists, `cd` somewhere else") from None
    home = Path.home().resolve()
    for candidate in [start, *start.parents]:
        if (candidate / "main.py").is_file() and (candidate / "robot.yaml").is_file():
            return candidate
        if candidate == home:
            break
    raise ui.fail(f"no monorobot app in {ui.path(start)} or above it. Run this inside an app (see `monorobot init`)")


def round_trip_yaml() -> YAML:
    y = YAML()
    y.preserve_quotes = True
    y.indent(mapping=2, sequence=4, offset=2)
    return y


def flow_style(value: Any) -> Any:
    """Recursively wrap lists / dicts so ruamel dumps them inline (``[640, 480]``, ``{a: 1}``)."""
    if isinstance(value, list):
        seq = CommentedSeq(flow_style(v) for v in value)
        seq.fa.set_flow_style()
        return seq
    if isinstance(value, dict):
        m = CommentedMap((k, flow_style(v)) for k, v in value.items())
        m.fa.set_flow_style()
        return m
    return value


def safe_load_yaml(y: YAML, path: Path) -> CommentedMap:
    """Load a yaml file as a mapping (empty for an empty file); a parse error or another root is a CLI error."""
    try:
        data = y.load(path)
    except YAMLError as exc:
        raise ui.fail(f"could not read {path.name}: {exc}") from exc
    if data is None:
        return CommentedMap()
    if not isinstance(data, Mapping):
        raise ui.fail(f"{path.name} must start with `key: value` pairs (found a {type(data).__name__})")
    return data


def atomic_dump_yaml(y: YAML, data: Any, path: Path) -> None:
    """Write yaml to a temp sibling, then rename it over ``path``: the file is either fully old or fully new.

    A symlink is followed, so its target is rewritten, and the target's mode is kept.
    """
    resolved = path.resolve() if path.is_symlink() else path
    tmp = resolved.with_name(f"{resolved.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as stream:
            y.dump(data, stream)
        try:
            existing_mode = os.stat(resolved).st_mode
        except FileNotFoundError:
            existing_mode = None
        if existing_mode is not None:
            os.chmod(tmp, existing_mode)
        os.replace(tmp, resolved)
    except BaseException:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass
        raise

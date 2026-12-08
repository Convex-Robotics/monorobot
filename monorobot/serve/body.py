"""Reading fields from a request body and its query, with one kind of refusal.

A JSON ``null`` reads as absent. A field of the wrong type or out of range is ``400 bad_request``.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from monorobot.paths import is_within, monorobot_home
from monorobot.serve.api import ApiError

MAX_QUERY_TEXT = 200
MAX_PATH_TEXT = 1024
ID_PATTERN = r"[A-Za-z0-9_-]{1,64}"

_ID_RE = re.compile(ID_PATTERN)
_TRUE = {"1", "true", "yes"}
_FALSE = {"", "0", "false", "no"}


def refuse(key: str, why: str, *, code: str = "bad_request") -> ApiError:
    return ApiError(400, code, "Bad request.", f"$.{key}: {why}")


def _field(body: dict[str, Any], key: str, *, required: bool, expected: str) -> Any:
    value = body.get(key)
    if value is None and required:
        raise refuse(key, expected)
    return value


def body_str(
    body: dict[str, Any], key: str, *, max_len: int = 200, required: bool = True, default: str | None = None,
) -> str | None:
    value = _field(body, key, required=required, expected="expected a string")
    if value is None:
        return default
    if not isinstance(value, str):
        raise refuse(key, "expected a string")
    if len(value) > max_len:
        raise refuse(key, f"at most {max_len} characters")
    return value


def body_bool(body: dict[str, Any], key: str, *, required: bool = True, default: bool | None = None) -> bool | None:
    value = _field(body, key, required=required, expected="expected true or false")
    if value is None:
        return default
    if not isinstance(value, bool):
        raise refuse(key, "expected true or false")
    return value


def body_int(
    body: dict[str, Any],
    key: str,
    *,
    min: int | None = None,   # noqa: A002 — reads like the contract: body_int(min, max)
    max: int | None = None,   # noqa: A002
    required: bool = True,
    default: int | None = None,
) -> int | None:
    value = _field(body, key, required=required, expected="expected an integer")
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int):
        raise refuse(key, "expected an integer")
    if (min is not None and value < min) or (max is not None and value > max):
        low = "" if min is None else f" from {min}"
        high = "" if max is None else f" to {max}"
        raise refuse(key, f"expected an integer{low}{high}")
    return value


def body_enum(
    body: dict[str, Any], key: str, choices: Iterable[str], *, required: bool = True, default: str | None = None,
) -> str | None:
    options = list(choices)
    expected = "expected one of " + ", ".join(options)
    value = _field(body, key, required=required, expected=expected)
    if value is None:
        return default
    if not isinstance(value, str) or value not in options:
        raise refuse(key, expected)
    return value


def body_dict(
    body: dict[str, Any], key: str, *, required: bool = True, default: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    value = _field(body, key, required=required, expected="expected an object")
    if value is None:
        return default
    if not isinstance(value, dict):
        raise refuse(key, "expected an object")
    return value


def body_list(
    body: dict[str, Any],
    key: str,
    *,
    max_items: int | None = None,
    required: bool = True,
    default: list[Any] | None = None,
) -> list[Any] | None:
    value = _field(body, key, required=required, expected="expected a list")
    if value is None:
        return default
    if not isinstance(value, list):
        raise refuse(key, "expected a list")
    if max_items is not None and len(value) > max_items:
        raise refuse(key, f"at most {max_items} items")
    return value


def body_id(body: dict[str, Any], key: str, *, required: bool = True, default: str | None = None) -> str | None:
    value = _field(body, key, required=required, expected="expected an id")
    if value is None:
        return default
    if not isinstance(value, str) or not _ID_RE.fullmatch(value):
        raise refuse(key, "expected an id (letters, digits, _ and -, at most 64)")
    return value


def body_path(
    body: dict[str, Any], key: str, *, required: bool = True, code: str = "bad_request",
) -> Path | None:
    """An absolute path in the user's home, resolved, never inside ``~/.monorobot``.

    Symlinks are resolved before judging, so a link in the home that points elsewhere is refused.
    Only the exact prefix ``~/`` is read against the home: ``~`` alone and ``~user/...`` are refused.
    """
    value = _field(body, key, required=required, expected="expected a path")
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise refuse(key, "expected a path")
    if len(value) > MAX_PATH_TEXT or "\x00" in value:
        raise refuse(key, "expected a path")
    from_home = value.startswith("~/")
    if not from_home and not os.path.isabs(value):
        raise refuse(key, "expected an absolute path", code=code)
    try:
        target = Path.home() / value[2:] if from_home else Path(value)
        resolved = target.resolve()
        home = Path.home().resolve()
        engine_home = monorobot_home().expanduser().resolve()
    except (OSError, RuntimeError, ValueError) as exc:
        raise refuse(key, f"cannot be resolved: {exc}", code=code) from exc
    if home not in resolved.parents:
        raise refuse(key, "must be inside your home folder", code=code)
    # By file identity too: ~/.MONOROBOT is ~/.monorobot on a Mac.
    if is_within(resolved, engine_home):
        raise refuse(key, "must not be inside the engine's own folder", code=code)
    return resolved


def query_text(query: dict[str, str], key: str, *, max_len: int = MAX_QUERY_TEXT) -> str:
    value = query.get(key, "")
    if len(value) > max_len:
        raise ApiError(400, "bad_request", "That search is too long.", f"{key} is over {max_len} characters")
    return value


def query_flag(query: dict[str, str], key: str) -> bool:
    value = query.get(key, "").lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    raise ApiError(400, "bad_request", "Bad request.", f"{key} must be 1 or 0, true or false")


__all__ = [
    "ID_PATTERN",
    "MAX_QUERY_TEXT",
    "body_bool",
    "body_dict",
    "body_enum",
    "body_id",
    "body_int",
    "body_list",
    "body_path",
    "body_str",
    "query_flag",
    "query_text",
    "refuse",
]

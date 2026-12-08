"""API keys an app asks for: the provider table and the rules build, serve, the SDK and ``monorobot start`` share.

An app declares key slots in ``[tool.monorobot] api_keys``. The keys themselves live in the desktop shell, in the
computer's secret store; at a run the app gets only the key picked for each slot, under the provider's usual
variable, and ``MONOROBOT_API_KEYS`` names the slots it got (names only, never a value). Driver and device processes
never get a key (``strip_keys``).
"""

from __future__ import annotations

import fnmatch
import json
import os
import re
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from monorobot import proc

if TYPE_CHECKING:
    from monorobot.packaging.manifest import ApiKeySlot

ENV_VAR = "MONOROBOT_API_KEYS"
# The same pattern as an also_uses name (manifest.PEER_NAME_PATTERN), for provider slugs and slot names.
SLUG_PATTERN = r"[a-z][a-z0-9_]{0,31}"
SLUG_RE = re.compile(rf"^{SLUG_PATTERN}$")
# A key as the shell sends it, trimmed: printable ASCII with no space. 16 is redact.MIN_EXACT_LENGTH.
KEY_VALUE_RE = re.compile(r"[!-~]{16,512}")
_ENV_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]{2,63}$")
_ENV_ENDINGS = ("_API_KEY", "_TOKEN", "_KEY")
_REFUSED_PREFIXES = (
    "MONOROBOT_", "PYTHON", "LD_", "DYLD_", "UV_", "GH_", "GITHUB_", "RAS_", "TAURI_", "SSH_", "XDG_", "LC_",
)


class ApiKeyError(ValueError):
    """A slot, a slug or a variable name that breaks a rule. The text never holds a key."""


@dataclass(frozen=True)
class Provider:
    name: str     # as people read it
    env: str      # the variable the app gets


PROVIDERS: dict[str, Provider] = {
    "anthropic": Provider("Anthropic", "ANTHROPIC_API_KEY"),
    "openrouter": Provider("OpenRouter", "OPENROUTER_API_KEY"),
    "openai": Provider("OpenAI", "OPENAI_API_KEY"),
    "gemini": Provider("Google Gemini", "GEMINI_API_KEY"),
    "huggingface": Provider("Hugging Face", "HF_TOKEN"),
}


def provider_name(slug: str) -> str:
    """``Anthropic`` for a known slug; any other slug with ``_`` read as a space and its first letter upper."""
    known = PROVIDERS.get(slug)
    if known is not None:
        return known.name
    text = slug.replace("_", " ")
    return text[:1].upper() + text[1:]


def check_slug(value: Any, ctx: str) -> str:
    if not isinstance(value, str):
        raise ApiKeyError(f"{ctx} must be a string (got {type(value).__name__})")
    if not SLUG_RE.fullmatch(value):
        raise ApiKeyError(f"{ctx} must match {SLUG_RE.pattern!r} (got {value!r})")
    return value


def check_env_name(name: Any, ctx: str) -> str:
    """``name`` when an app may get a key under it: never a variable the engine passes, refuses or reads itself."""
    if not isinstance(name, str):
        raise ApiKeyError(f"{ctx} must be a string (got {type(name).__name__})")
    if not _ENV_NAME_RE.fullmatch(name):
        raise ApiKeyError(f"{ctx} must be upper-case letters, digits and _, 3 to 64 of them (got {name!r})")
    if not name.endswith(_ENV_ENDINGS):
        raise ApiKeyError(f"{ctx} must end in _API_KEY, _TOKEN or _KEY (got {name!r})")
    taken = (*proc.ALLOWED, *proc.ALLOWED_ON_LINUX, *proc.DISPLAY_AND_BUS, *proc.REFUSED)
    if (
        name in taken
        or any(fnmatch.fnmatchcase(name, p) for p in proc.ALLOWED_PATTERNS)
        or name.startswith(_REFUSED_PREFIXES)
    ):
        raise ApiKeyError(f"{ctx} can't be {name!r}: the engine uses that variable for something else")
    return name


def env_for(provider: str, env: str | None = None) -> str:
    """The variable a key of ``provider`` goes in: the slot's own ``env``, the provider's, else ``<SLUG>_API_KEY``."""
    if env:
        return env
    known = PROVIDERS.get(provider)
    return known.env if known is not None else f"{provider.upper()}_API_KEY"


def known_env_names() -> tuple[str, ...]:
    return tuple(p.env for p in PROVIDERS.values())


def run_keys(environ: Mapping[str, str] | None = None) -> dict[str, dict[str, str]] | None:
    """``MONOROBOT_API_KEYS`` read: slot name to ``{"provider", "env"}``. None when it is not set.

    Raises ``ApiKeyError`` when it is set but can't be read.
    """
    source = os.environ if environ is None else environ
    text = source.get(ENV_VAR)
    if text is None:
        return None
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise ApiKeyError(f"{ENV_VAR} is not JSON") from exc
    if not isinstance(data, dict):
        raise ApiKeyError(f"{ENV_VAR} must be an object")
    out: dict[str, dict[str, str]] = {}
    for slot, entry in data.items():
        if not isinstance(entry, dict):
            raise ApiKeyError(f"{ENV_VAR}: slot {slot!r} must be an object")
        provider, env = entry.get("provider"), entry.get("env")
        check_slug(slot, f"{ENV_VAR} slot")
        check_slug(provider, f"{ENV_VAR}.{slot}.provider")
        check_env_name(env, f"{ENV_VAR}.{slot}.env")
        out[slot] = {"provider": str(provider), "env": str(env)}
    return out


def strip_keys(env: MutableMapping[str, str]) -> MutableMapping[str, str]:
    """Take every API key out of a driver's or a device's environment, in place.

    Removes each variable ``MONOROBOT_API_KEYS`` names and sets it to ``{}``. When it is set but can't be read,
    removes every provider's variable too: a driver never gets a key by mistake.
    """
    try:
        named = run_keys(env)
    except ApiKeyError:
        named = None
        for name in known_env_names():
            env.pop(name, None)
    for entry in (named or {}).values():
        env.pop(entry["env"], None)
    env[ENV_VAR] = "{}"
    return env


def slots_of_folder(path: Path) -> list[ApiKeySlot]:
    """The slots of the app in ``path``: its installed ``manifest.json``, else its ``pyproject.toml``.

    Raises ``ApiKeyError`` when the one it reads can't be read or breaks a rule.
    """
    from monorobot.packaging.manifest import MANIFEST_FILENAME, Manifest, ManifestError

    manifest = path / MANIFEST_FILENAME
    if manifest.is_file():
        try:
            return list(Manifest.load(manifest).api_keys)
        except ManifestError as exc:
            raise ApiKeyError(str(exc)) from exc
    pyproject = path / "pyproject.toml"
    if not pyproject.is_file():
        return []
    import tomllib

    from monorobot.packaging.build import BuildError, api_keys_of_tool

    try:
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ApiKeyError(f"{pyproject} can't be read: {exc}") from exc
    tool = (data.get("tool") or {}).get("monorobot") or {}
    if not isinstance(tool, dict):
        return []
    try:
        return api_keys_of_tool(tool)
    except BuildError as exc:
        raise ApiKeyError(str(exc)) from exc


__all__ = [
    "ENV_VAR", "KEY_VALUE_RE", "PROVIDERS", "SLUG_PATTERN", "SLUG_RE", "ApiKeyError", "Provider", "check_env_name",
    "check_slug", "env_for", "known_env_names", "provider_name", "run_keys", "slots_of_folder", "strip_keys",
]

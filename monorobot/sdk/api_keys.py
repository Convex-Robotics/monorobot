"""The API key an app asked for: ``api_key("model")``.

Under Robot App Store the app gets the key the person picked for each slot it declares in ``[tool.monorobot]
api_keys``, in the provider's usual variable, and ``MONOROBOT_API_KEYS`` names the slots (never a value).
``monorobot start`` in a terminal sets the same from the provider's variable you exported.
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path

from monorobot import api_keys as _keys
from monorobot import redact

# monorobot.sdk.app.SERVE_REPORT_ENV, not imported: that module loads the HAL.
_SERVE_REPORT_ENV = "MONOROBOT_SERVE_REPORT"

_lock = threading.Lock()
_filtered = False


class MissingApiKey(RuntimeError):
    """No key for ``slot``. The text says what to do, in one line, and never holds a key."""

    def __init__(self, slot: str, message: str) -> None:
        super().__init__(message)
        self.slot = slot


def _entry(slot: str) -> tuple[str, str] | None:
    """``(provider, variable)`` for ``slot`` in this run, or None when the run gave it no key."""
    try:
        named = _keys.run_keys()
    except _keys.ApiKeyError:
        return None
    if named is not None:
        entry = named.get(slot)
        return (entry["provider"], entry["env"]) if entry is not None else None
    # Not started by serve or `monorobot start`: a slot named like a known provider reads its variable.
    if slot in _keys.PROVIDERS:
        return slot, _keys.env_for(slot)
    return None


def _declared(slot: str) -> bool | None:
    """Whether the app in the current folder declares ``slot``; None when its list can't be read."""
    try:
        return any(s.name == slot for s in _keys.slots_of_folder(Path.cwd()))
    except (_keys.ApiKeyError, OSError):
        return None


def _providers_of(slot: str) -> list[str]:
    try:
        found = next((s for s in _keys.slots_of_folder(Path.cwd()) if s.name == slot), None)
    except (_keys.ApiKeyError, OSError):
        found = None
    if found is not None:
        return list(found.providers)
    return [slot] if _keys.SLUG_RE.fullmatch(slot) else []


def _missing(slot: str) -> MissingApiKey:
    if os.environ.get(_SERVE_REPORT_ENV, "").strip():
        # Serve runs the app in its own folder, so its manifest says which slots it declares. A key added in
        # Settings can never fill a slot the app doesn't declare: that one is the maker's to fix.
        if _declared(slot) is False:
            return MissingApiKey(
                slot, f'This app asks for a key it doesn\'t declare ("{slot}"). Tell its maker.')
        return MissingApiKey(
            slot, f'No API key for "{slot}". Add one in Robot App Store, Settings, API keys, then run again.')
    names = list(dict.fromkeys(_keys.env_for(p) for p in _providers_of(slot)))
    if not names:
        return MissingApiKey(slot, f'No API key for "{slot}": the app declares no such slot in [tool.monorobot] '
                                   "api_keys.")
    exports = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " or " + names[-1]
    return MissingApiKey(slot, f'No API key for "{slot}". Export {exports}, then run again.')


def protect(value: str) -> None:
    """From the first key on, this process's logs blank it out."""
    global _filtered
    redact.register(value)
    with _lock:
        if _filtered:
            return
        _filtered = True
    root = logging.getLogger()
    for handler in root.handlers:
        if not any(isinstance(f, redact.RedactingFilter) for f in handler.filters):
            handler.addFilter(redact.RedactingFilter())


def api_key(slot: str, *, required: bool = True) -> str | None:
    """The key for ``slot``. Raises ``MissingApiKey`` when there is none, or returns None with ``required=False``."""
    entry = _entry(slot)
    value = os.environ.get(entry[1], "").strip() if entry is not None else ""
    if not value:
        if required:
            raise _missing(slot)
        return None
    protect(value)
    return value


def api_key_provider(slot: str) -> str | None:
    """Which service filled ``slot`` (``"anthropic"``, ``"openrouter"``), or None when nothing did."""
    entry = _entry(slot)
    if entry is None or not os.environ.get(entry[1], "").strip():
        return None
    return entry[0]


__all__ = ["MissingApiKey", "api_key", "api_key_provider"]

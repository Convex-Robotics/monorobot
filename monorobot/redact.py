"""Secrets blanked out of logs, error details and job text: one pattern list for the whole engine.

``redact`` replaces secret-shaped words, bearer credentials and registered exact values with ``[token]``.
The desktop shell and the store server keep copies of these patterns and of the edge rule: change them together.
"""

from __future__ import annotations

import logging
import re
import threading

MASK = "[token]"
MIN_EXACT_LENGTH = 16

# Not after a letter or digit, unless that letter or digit ends an escape or a percent-encoded byte.
_EDGE = (
    r"(?:(?<![A-Za-z0-9])"
    r"|(?<=\\[abfnrtv])|(?<=\\x[0-9A-Fa-f]{2})|(?<=\\u[0-9A-Fa-f]{4})|(?<=\\U[0-9A-Fa-f]{8})"
    r"|(?<=%[0-9A-Fa-f]{2}))"
)
# A Google authorization code is 4/, a digit and a letter, then URL-safe characters. Without the digit
# and letter the shape also matches paths such as pytest-4/test_add_by_usb_refusals0.
GOOGLE_PATTERNS: tuple[str, ...] = (
    r"GOCSPX-[A-Za-z0-9_-]+",
    r"4/[0-9][A-Za-z][0-9A-Za-z_-]{18,}",
    r"4%2[Ff][0-9][A-Za-z][0-9A-Za-z_-]{18,}",
    r"ya29\.[A-Za-z0-9_.-]+",
    r"1//[A-Za-z0-9_-]+",
    r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+",
)
# The 20-character floors leave names readable: the robot slug hf_so101_follower, or sk-or-v1-0f1e2d3c.
PATTERNS: tuple[str, ...] = (
    r"gh[pousr]_[A-Za-z0-9_]+",
    r"github_pat_[A-Za-z0-9_]+",
    r"rass_[A-Za-z0-9_-]+",
    r"hf_[A-Za-z0-9]{20,}",
    r"sk-or-[A-Za-z0-9_-]{20,}",
    # API keys an app may ask for (monorobot/api_keys.py): Anthropic, OpenAI (project and legacy), Google.
    # From gitleaks' anthropic-api-key, openai-api-key and gcp-api-key rules, with lower floors.
    r"sk-ant-[A-Za-z0-9_-]{20,}",
    r"sk-(?:proj|svcacct|admin)-[A-Za-z0-9_-]{20,}",
    r"sk-[A-Za-z0-9]{40,}",
    r"AIza[0-9A-Za-z_-]{35}",
    *GOOGLE_PATTERNS,
)
_SHAPES_RE = re.compile(_EDGE + "(?:" + "|".join(PATTERNS) + ")")
_BEARER_RE = re.compile(r"(?i)" + _EDGE + r"(bearer\s+)[^\s\"',;]+")

_lock = threading.Lock()
_exact: frozenset[str] = frozenset()
_exact_re: re.Pattern[str] | None = None


def register(value: str | None) -> None:
    """Blank out this exact value from now on (a token or key this process knows). Short values are ignored."""
    global _exact, _exact_re
    if not value or len(value) < MIN_EXACT_LENGTH:
        return
    with _lock:
        if value in _exact:
            return
        _exact = _exact | {value}
        # Longest first, so a value that contains another is blanked whole.
        ordered = sorted(_exact, key=len, reverse=True)
        _exact_re = re.compile("|".join(re.escape(v) for v in ordered))


def redact(text: str) -> str:
    """``text`` with every registered value and every secret-shaped word replaced by ``[token]``."""
    if not text:
        return text
    exact = _exact_re
    if exact is not None:
        text = exact.sub(MASK, text)
    return _BEARER_RE.sub(r"\1" + MASK, _SHAPES_RE.sub(MASK, text))


class RedactingFilter(logging.Filter):
    """Blanks secrets out of a record's message, traceback and stack before any handler formats it.

    The redacted traceback is kept as ``exc_text`` and ``exc_info`` is dropped, so a handler that
    renders it itself cannot show the raw text.
    """

    _formatter = logging.Formatter()

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:  # noqa: BLE001 — a bad format string is for the handler to report
            message = None
        if message is not None:
            clean = redact(message)
            if clean != message:
                record.msg, record.args = clean, None
        if record.exc_info and not record.exc_text:
            record.exc_text = self._formatter.formatException(record.exc_info)
        if record.exc_text:
            record.exc_text = redact(record.exc_text)
            record.exc_info = None
        if record.stack_info:
            record.stack_info = redact(record.stack_info)
        return True


__all__ = ["GOOGLE_PATTERNS", "MASK", "MIN_EXACT_LENGTH", "PATTERNS", "RedactingFilter", "redact", "register"]

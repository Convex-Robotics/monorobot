"""The suite's guard on ``sys.modules["cv2"]``: a test may swap cv2, never leave a fake behind.

A fake that a wider-scoped fixture still holds is allowed until that fixture is finalized.
"""

from __future__ import annotations

import sys
from types import ModuleType

ABSENT = object()       # sys.modules has no "cv2"


def now() -> object:
    """What ``sys.modules["cv2"]`` holds right now, ``ABSENT`` when nothing."""
    return sys.modules.get("cv2", ABSENT)


def is_real(module: object) -> bool:
    """Whether ``module`` is OpenCV itself, loaded from its files: not a fake, nor ``None`` for "not installed"."""
    spec = getattr(module, "__spec__", None)
    return isinstance(module, ModuleType) and bool(getattr(module, "__file__", None)) and bool(
        getattr(spec, "origin", None))


class Guard:
    def __init__(self) -> None:
        self.real: ModuleType | None = None                  # the real OpenCV, once seen
        self.held: list[list[object]] = []                   # [fake] of each wider fixture that holds one now

    def see(self, value: object) -> None:
        if is_real(value):
            self.real = value  # type: ignore[assignment]

    def fixture_set(self, before: object, after: object, scope: str) -> list[object] | None:
        """A fixture of ``scope`` was set up: ``sys.modules["cv2"]`` went from ``before`` to ``after``.

        Returns the entry to ``release`` once that fixture is finalized, when it is a wider fixture that put
        a fake there; else None.
        """
        self.see(before)
        self.see(after)
        if after is before or scope == "function" or is_real(after):
            return None
        entry = [after]
        self.held.append(entry)
        return entry

    def release(self, entry: list[object]) -> None:
        """The wider fixture that made ``entry`` was finalized: what it put there is no exception any more."""
        self.held = [held for held in self.held if held is not entry]

    def verdict(self, found: object, left: object) -> str | None:
        """Why a test that found ``found`` and left ``left`` breaks cv2 for later tests, or None when it doesn't."""
        self.see(found)
        self.see(left)
        if left is found or is_real(left) or any(left is entry[0] for entry in self.held):
            return None
        if left is ABSENT and self.real is None:
            return None                                       # no real OpenCV was ever loaded: nothing goes stale
        if left is ABSENT:
            return ("this test took cv2 out of sys.modules; swap it with monkeypatch.setitem(sys.modules, 'cv2', ...), "
                    "which puts it back")
        return ("this test left another cv2 in sys.modules than the one it found; "
                "swap it with monkeypatch.setitem(sys.modules, 'cv2', ...), which puts it back")

    def restore(self) -> None:
        """Toward the real module only: put it back, or empty the slot when none was ever seen. Never a fake."""
        if self.real is not None:
            sys.modules["cv2"] = self.real
        else:
            sys.modules.pop("cv2", None)


__all__ = ["ABSENT", "Guard", "is_real", "now"]

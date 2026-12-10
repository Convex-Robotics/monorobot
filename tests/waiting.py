"""Waiting in tests for what another thread or process makes: poll up to a deadline, never a fixed sleep.

A fixed ``time.sleep`` then an assert holds only while the machine is fast; a CI runner with 2 slow cores or a
loaded Mac makes it fail at random. ``until`` asks again and again and fails, saying what it waited for, only
once ``timeout`` has passed. Waiting for something *not* to happen (a stop that holds, no new call) still needs a
fixed sleep: that is not what this is for.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")


def until(check: Callable[[], T], what: str = "the condition", *, timeout: float = 10.0, every: float = 0.02) -> T:
    """``check()``'s first truthy answer, asked every ``every`` s; AssertionError after ``timeout`` s."""
    deadline = time.monotonic() + timeout
    while True:
        got = check()
        if got:
            return got
        if time.monotonic() >= deadline:
            raise AssertionError(f"timed out after {timeout} s waiting for {what} (last answer: {got!r})")
        time.sleep(every)

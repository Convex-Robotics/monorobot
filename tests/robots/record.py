"""A recorder of everything a driver sends to its fake robot, and which of it would move the robot."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class Sent:
    at: float            # time.monotonic()
    channel: str         # "sdk:ALMotion", "serial", "can", "tcp:29999", "http"
    what: str            # method name, command word, or CAN id as "0x155"
    args: tuple
    kwargs: dict
    moves: bool          # what the recorder's classifier said


class Recorder:
    """Keeps every ``Sent`` in order. ``moves(channel, what, args, kwargs)`` says whether one moves the robot."""

    @classmethod
    def still(cls) -> Recorder:
        """A recorder whose classifier calls nothing a motion (for fakes that classify on their own)."""
        return cls(lambda *_: False)

    def __init__(self, moves: Callable[[str, str, tuple, dict], bool]) -> None:
        self._moves = moves
        self._sent: list[Sent] = []
        self._cond = threading.Condition()

    def add(self, channel: str, what: str, args: tuple = (), kwargs: dict | None = None, *,
            moves: bool | None = None) -> Sent:
        """Record one thing sent. Thread-safe. ``moves``, when given, is the sender's own word on it (a fake port
        with its own classifier); else the recorder's classifier decides."""
        kwargs = dict(kwargs or {})
        args = tuple(args)
        if moves is None:
            moves = bool(self._moves(channel, what, args, kwargs))
        sent = Sent(time.monotonic(), channel, what, args, kwargs, bool(moves))
        with self._cond:
            self._sent.append(sent)
            self._cond.notify_all()
        return sent

    @property
    def sent(self) -> list[Sent]:
        with self._cond:
            return list(self._sent)

    def mark(self) -> int:
        """A place in the record; ``since(mark)`` returns what came after it."""
        with self._cond:
            return len(self._sent)

    def since(self, mark: int) -> list[Sent]:
        with self._cond:
            return self._sent[mark:]

    def motion_since(self, mark: int) -> list[Sent]:
        return [s for s in self.since(mark) if s.moves]

    def assert_still_since(self, mark: int) -> None:
        """AssertionError listing every motion sent after ``mark``."""
        motion = self.motion_since(mark)
        if motion:
            lines = "\n".join(f"  {s.channel} {s.what} {s.args!r} {s.kwargs!r}" for s in motion)
            raise AssertionError(f"{len(motion)} motion command(s) were sent:\n{lines}")

    def wait_for(self, test: Callable[[Sent], bool], timeout: float = 2.0) -> Sent:
        """The first ``Sent`` (old or new) that passes ``test``; AssertionError after ``timeout`` seconds."""
        deadline = time.monotonic() + timeout
        seen = 0
        with self._cond:
            while True:
                for sent in self._sent[seen:]:
                    if test(sent):
                        return sent
                seen = len(self._sent)
                left = deadline - time.monotonic()
                if left <= 0:
                    raise AssertionError(f"nothing matching was sent within {timeout} s ({seen} sent in all)")
                self._cond.wait(left)


__all__ = ["Recorder", "Sent"]

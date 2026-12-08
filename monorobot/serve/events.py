"""The event bus behind ``GET /v0/events``: numbered events, a short history for reconnects, one queue per client.

A status event is never dropped silently: a client whose queue fills is disconnected and reconnects with ``since``.
Volatile events carry ``seq: null`` and are never kept: a client whose queue is over half full misses them.
"""

from __future__ import annotations

import json
import logging
import secrets
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from monorobot.serve.topics import is_volatile, wanted

log = logging.getLogger("monorobot.serve")

DEFAULT_HISTORY = 1000
DEFAULT_QUEUE_LIMIT = 1000
DROP_LOG_INTERVAL_S = 60.0


def now_ms() -> int:
    return time.time_ns() // 1_000_000


@dataclass(frozen=True)
class Event:
    topic: str
    seq: int | None
    ts: int                 # Unix time in milliseconds
    data: dict[str, Any]

    def to_json(self) -> str:
        # ASCII only: text from app makers may hold a lone surrogate (JSON allows "\ud800"),
        # which can't be encoded as UTF-8 but goes out fine as an escape.
        return json.dumps(
            {"topic": self.topic, "seq": self.seq, "ts": self.ts, "data": self.data},
            ensure_ascii=True, separators=(",", ":"),
        )


class StreamEnded(Exception):
    """The bus closed (serve is stopping) and every queued event was delivered."""


class StreamOverflowed(Exception):
    """The client fell behind and its queue filled; it must reconnect with ``since``."""


class Subscription:
    def __init__(
        self,
        limit: int,
        topics: tuple[str, ...] | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._items: deque[Event] = deque()
        self._cond = threading.Condition()
        self._limit = limit
        self.topics = topics
        self._clock = clock
        self._closed = False
        self._overflowed = False
        self.dropped = 0
        self._dropped_unlogged = 0
        self._drop_logged_at: float | None = None

    def wants(self, topic: str) -> bool:
        return wanted(topic, self.topics)

    def _offer(self, event: Event) -> None:
        if not self.wants(event.topic):
            return
        with self._cond:
            if self._closed or self._overflowed:
                return
            if event.seq is None:
                if len(self._items) * 2 > self._limit:
                    self._drop()
                    return
                self._items.append(event)
            elif len(self._items) >= self._limit:
                self._overflowed = True
            else:
                self._items.append(event)
            self._cond.notify_all()

    def _drop(self) -> None:
        self.dropped += 1
        self._dropped_unlogged += 1
        now = self._clock()
        if self._drop_logged_at is None or now - self._drop_logged_at >= DROP_LOG_INTERVAL_S:
            log.warning(
                "an event client reads too slowly: it missed %d log, telemetry and health events (%d in all)",
                self._dropped_unlogged, self.dropped,
            )
            self._drop_logged_at = now
            self._dropped_unlogged = 0

    def _close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    def next(self, timeout: float) -> Event | None:
        """None after ``timeout`` seconds with nothing new. Queued events always come out first, then
        ``StreamOverflowed`` or ``StreamEnded``."""
        with self._cond:
            if not self._items and not self._closed and not self._overflowed:
                self._cond.wait(timeout)
            if self._items:
                return self._items.popleft()
            if self._overflowed:
                raise StreamOverflowed()
            if self._closed:
                raise StreamEnded()
            return None


class EventBus:
    """Thread-safe publish and subscribe with a global sequence number.

    ``boot`` is random per serve launch: a ``since`` from another launch never matches.
    """

    def __init__(
        self,
        *,
        history: int = DEFAULT_HISTORY,
        queue_limit: int = DEFAULT_QUEUE_LIMIT,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.boot = secrets.token_hex(8)
        self._lock = threading.Lock()
        self._seq = 0
        self._history: deque[Event] = deque(maxlen=history)
        self._subs: set[Subscription] = set()
        self._queue_limit = queue_limit
        self._clock = clock
        self._closed = False

    @property
    def last_seq(self) -> int:
        with self._lock:
            return self._seq

    def publish(self, topic: str, data: dict[str, Any]) -> Event:
        with self._lock:
            if is_volatile(topic):
                event = Event(topic=topic, seq=None, ts=now_ms(), data=data)
            else:
                self._seq += 1
                event = Event(topic=topic, seq=self._seq, ts=now_ms(), data=data)
                self._history.append(event)
            for sub in self._subs:
                sub._offer(event)
        return event

    def subscribe(
        self,
        *,
        boot: str | None = None,
        since: int | None = None,
        topics: tuple[str, ...] | None = None,
    ) -> tuple[Subscription, int, bool]:
        """Returns ``(subscription, start, resync)``. Every numbered event the subscription yields has a seq above
        ``start``.

        ``resync`` is True when ``since`` can't be honoured (another launch, or too old): the client fetches the
        state again.
        """
        sub = Subscription(self._queue_limit, topics, clock=self._clock)
        with self._lock:
            resync = False
            start = self._seq
            if since is not None:
                first = self._history[0].seq if self._history else None
                oldest = first if first is not None else self._seq + 1
                if boot != self.boot or since > self._seq or since < oldest - 1:
                    resync = True
                else:
                    start = since
                    for event in self._history:
                        if event.seq is not None and event.seq > since:
                            sub._offer(event)
            if self._closed:
                sub._close()
            else:
                self._subs.add(sub)
            return sub, start, resync

    def listening(self, topic: str) -> bool:
        with self._lock:
            return any(sub.wants(topic) for sub in self._subs)

    def unsubscribe(self, sub: Subscription) -> None:
        with self._lock:
            self._subs.discard(sub)
        sub._close()
        if sub._dropped_unlogged:
            log.info("an event client left; it had missed %d log, telemetry and health events in all", sub.dropped)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            subs = list(self._subs)
            self._subs.clear()
        for sub in subs:
            sub._close()


__all__ = ["Event", "EventBus", "StreamEnded", "StreamOverflowed", "Subscription", "now_ms"]

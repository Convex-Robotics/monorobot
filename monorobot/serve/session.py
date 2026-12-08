"""The GitHub sign-in as serve sees it: the token every GitHub call in serve uses."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

from monorobot.store.auth import Credentials, resolve_credentials
from monorobot.store.errors import AuthError

CREDENTIALS_TTL_S = 60.0
EXPIRED_FOR_S = 300.0


class Session:
    def __init__(
        self,
        *,
        resolve: Callable[[], Credentials | None] = resolve_credentials,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._resolve = resolve
        self._clock = clock
        self._lock = threading.Lock()
        self._creds: Credentials | None = None
        self._read_at: float | None = None
        self._expired_at: float | None = None

    def credentials(self) -> Credentials | None:
        with self._lock:
            now = self._clock()
            if self._read_at is None or not 0 <= now - self._read_at < CREDENTIALS_TTL_S:
                try:
                    self._creds = self._resolve()
                except AuthError:
                    self._creds = None
                self._read_at = now
            return self._creds

    def token(self) -> str | None:
        if self.expired:
            return None
        creds = self.credentials()
        return creds.token if creds is not None else None

    @property
    def expired(self) -> bool:
        with self._lock:
            if self._expired_at is None:
                return False
            if 0 <= self._clock() - self._expired_at < EXPIRED_FOR_S:
                return True
            self._expired_at = None
            self._read_at = None
            return False

    def mark_expired(self) -> None:
        with self._lock:
            self._expired_at = self._clock()

    def reload(self) -> None:
        self._forget()

    def clear(self) -> None:
        self._forget()

    def _forget(self) -> None:
        with self._lock:
            self._creds = None
            self._read_at = None
            self._expired_at = None


__all__ = ["CREDENTIALS_TTL_S", "EXPIRED_FOR_S", "Session"]

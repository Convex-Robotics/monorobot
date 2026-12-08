"""``Module``: reusable computation units (segmentation, detection, VAD, safety filters) for apps.

A ``Module`` is called synchronously; a ``StreamingModule`` runs ``process()`` in a background thread on
each new frame from a source device. Modules run in the app's process, not a subprocess.
"""

from __future__ import annotations

import logging
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)

class Module(ABC):
    """Base class for a reusable synchronous computation unit.

    Subclasses implement ``process()`` and optionally ``setup()`` / ``teardown()``.
    ``name`` labels the module in logs; it defaults to the class name.
    """

    def __init__(self, *, name: str | None = None) -> None:
        self.name = name or type(self).__name__
        self._is_setup = False

    def setup(self) -> None:
        """One-shot init (load weights, open resources). ``App.attach_module`` runs it at most once."""

    @abstractmethod
    def process(self, inputs: Any) -> Any:
        """Transform ``inputs`` into outputs. Runs synchronously in the caller."""

    def teardown(self) -> None:
        """Cleanup (close files, free GPU memory). Default: no-op."""

    def _framework_setup(self) -> None:
        if self._is_setup:
            return
        self.setup()
        self._is_setup = True

    def _framework_teardown(self) -> None:
        if not self._is_setup:
            return
        try:
            self.teardown()
        except Exception:  # noqa: BLE001
            logger.exception("module %s teardown() raised", self.name)
        finally:
            self._is_setup = False

    def is_setup(self) -> bool:
        return self._is_setup

    def get_metadata(self) -> dict[str, Any]:
        """JSON-friendly summary of this module."""
        return {
            "name": self.name,
            "class": type(self).__name__,
            "is_setup": self._is_setup,
            "is_streaming": isinstance(self, StreamingModule),
        }

    def __repr__(self) -> str:
        return f"<{type(self).__name__} name={self.name!r} is_setup={self._is_setup}>"

class StreamingModule(Module):
    """A ``Module`` that processes the latest frame from a source in a background thread.

    The thread skips ticks where the source's seq has not advanced, and drops intermediate frames when
    the source is faster than ``rate_hz``. If ``process()`` returns ``None`` or raises, nothing is
    published. Subclasses override ``on_setup()`` and ``on_teardown()``, not ``setup()`` and ``teardown()``.

    ``source`` has ``latest_frame() -> (data, seq)``, ``get_frame()`` or ``get_reading()``. ``read_fn`` is
    a custom ``() -> (data, seq)`` reader and overrides ``source``.
    """

    def __init__(
        self,
        *,
        source: Any = None,
        read_fn: Callable[[], tuple[Any, int]] | None = None,
        rate_hz: float = 30.0,
        name: str | None = None,
    ) -> None:
        super().__init__(name=name)
        self.rate_hz = rate_hz

        if read_fn is not None:
            self._read_fn = read_fn
        elif source is not None and hasattr(source, "latest_frame"):
            self._read_fn = source.latest_frame  # type: ignore[assignment]
        elif source is not None and hasattr(source, "get_frame"):
            self._read_fn = self._make_polling_adapter(source.get_frame)
        elif source is not None and hasattr(source, "get_reading"):
            self._read_fn = self._make_polling_adapter(source.get_reading)
        else:
            raise ValueError(
                "StreamingModule needs either a `read_fn`, or a `source` "
                "with one of: `latest_frame()`, `get_frame()`, `get_reading()`."
            )

        self._latest_output: Any = None
        self._latest_seq: int = 0
        self._lock = threading.Lock()
        self._poll_seq_counter = 0

        self._thread: threading.Thread | None = None
        self._running = False
        self._subscribers: list[Callable[[Any, int], None]] = []
        self._subscriber_lock = threading.Lock()

    def setup(self) -> None:
        self.on_setup()
        self._running = True
        self._thread = threading.Thread(
            target=self._loop,
            daemon=True,
            name=f"streaming-module-{self.name}",
        )
        self._thread.start()

    def teardown(self) -> None:
        self._running = False
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=1.0)
        self._thread = None
        self.on_teardown()

    def on_setup(self) -> None:
        """Override for one-shot init. Default: no-op."""

    def on_teardown(self) -> None:
        """Override for cleanup. Default: no-op."""

    def _make_polling_adapter(
        self, get_fn: Callable[[], Any],
    ) -> Callable[[], tuple[Any, int]]:
        def adapter() -> tuple[Any, int]:
            data = get_fn()
            self._poll_seq_counter += 1
            return data, self._poll_seq_counter
        return adapter

    def latest_output(self) -> tuple[Any, int]:
        """Return ``(latest_output, seq)`` without blocking; ``(None, 0)`` before the first output."""
        with self._lock:
            return self._latest_output, self._latest_seq

    def subscribe(self, callback: Callable[[Any, int], None]) -> None:
        """Register ``callback(output, seq)`` for every new output. It runs on the background thread."""
        with self._subscriber_lock:
            self._subscribers.append(callback)

    def unsubscribe(self, callback: Callable[[Any, int], None]) -> None:
        with self._subscriber_lock:
            try:
                self._subscribers.remove(callback)
            except ValueError:
                pass

    def _loop(self) -> None:
        period = 1.0 / self.rate_hz
        last_input_seq = 0
        next_tick = time.monotonic()

        while self._running:
            next_tick += period
            try:
                data, seq = self._read_fn()
            except Exception as exc:  # noqa: BLE001
                logger.debug(
                    "StreamingModule %s: read_fn raised (%s) — skipping tick",
                    self.name, exc,
                )
                data, seq = None, last_input_seq

            if data is not None and seq > last_input_seq:
                try:
                    output = self.process(data)
                except Exception:  # noqa: BLE001
                    logger.exception(
                        "StreamingModule %s: process() raised on seq=%d",
                        self.name, seq,
                    )
                    output = None
                if output is not None:
                    with self._lock:
                        self._latest_output = output
                        self._latest_seq = seq
                    with self._subscriber_lock:
                        callbacks = list(self._subscribers)
                    for cb in callbacks:
                        try:
                            cb(output, seq)
                        except Exception:  # noqa: BLE001
                            logger.exception(
                                "StreamingModule %s: subscriber raised",
                                self.name,
                            )
                    last_input_seq = seq

            now = time.monotonic()
            sleep_for = next_tick - now
            if sleep_for > 0:
                time.sleep(sleep_for)
            else:
                # Slower than target: reset the clock instead of spinning to catch up.
                next_tick = now

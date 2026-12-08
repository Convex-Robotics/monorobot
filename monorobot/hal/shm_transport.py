"""Shared-memory ring buffer for zero-copy frame transport between processes.

The producer copies each frame into the next of N slots, then writes the sequence number last, so a reader never
sees a seq before its slot is complete. No locks: aligned 8-byte writes are atomic on x86-64 and ARM64.
"""

from __future__ import annotations

import logging
import struct
import time
from dataclasses import dataclass, field
from multiprocessing import resource_tracker, shared_memory
from typing import ClassVar

import numpy as np

logger = logging.getLogger(__name__)

# Fixed 32-byte header, little-endian; unused shape dims are 0:
#   u64 seq
#   u64 shape[0]   (height, or samples for audio)
#   u64 shape[1]   (width, or channels for multi-channel audio)
#   u32 shape[2]   (3 for RGB)
#   u32 dtype code (see _DTYPE_CODES)
_HEADER_STRUCT = struct.Struct("<QQQII")
_HEADER_BYTES = _HEADER_STRUCT.size
assert _HEADER_BYTES == 32, "Header size drifted from 32 B"

# Part of the header format: never renumber.
_DTYPE_CODES: dict[np.dtype, int] = {
    np.dtype(np.uint8):   1,
    np.dtype(np.uint16):  2,
    np.dtype(np.int16):   3,
    np.dtype(np.int32):   4,
    np.dtype(np.float32): 5,
    np.dtype(np.float64): 6,
}

def _dtype_to_code(dtype: np.dtype) -> int:
    if dtype not in _DTYPE_CODES:
        raise ValueError(
            f"SHM transport does not support dtype {dtype!r}. "
            f"Supported: {sorted(str(d) for d in _DTYPE_CODES)}"
        )
    return _DTYPE_CODES[dtype]

@dataclass
class SharedFrameBufferSpec:
    """What a consumer needs to ``SharedFrameBuffer.attach()`` to a producer's region."""

    shm_name: str
    slot_shape: tuple[int, ...]
    slot_dtype: str  # numpy dtype name, e.g. "uint8"
    num_slots: int

    def to_dict(self) -> dict:
        return {
            "shm_name": self.shm_name,
            "slot_shape": list(self.slot_shape),
            "slot_dtype": self.slot_dtype,
            "num_slots": self.num_slots,
        }

    @classmethod
    def from_dict(cls, d: dict) -> SharedFrameBufferSpec:
        return cls(
            shm_name=d["shm_name"],
            slot_shape=tuple(d["slot_shape"]),
            slot_dtype=d["slot_dtype"],
            num_slots=d["num_slots"],
        )

@dataclass
class SharedFrameBuffer:
    """N-slot shared-memory ring for numpy frames.

    The producer calls ``create()`` and ``publish(frame)``; consumers call
    ``attach(producer.spec())`` and ``latest()``.
    """

    _shm: shared_memory.SharedMemory
    _spec: SharedFrameBufferSpec
    _owner: bool = False  # True on the producer side (calls unlink() at close)

    # Numpy views are built per call and dropped: a view kept alive makes ``SharedMemory.close()`` fail with
    # "cannot close exported pointers exist".
    _slot_offsets: list[int] = field(default_factory=list, init=False, repr=False)
    _slot_dtype_cached: np.dtype = field(default=None, init=False, repr=False)  # type: ignore[assignment]
    _one_frame_elems: int = field(default=0, init=False, repr=False)

    # Pads the header to 64 B so slots start cache-line aligned.
    HEADER_PAD: ClassVar[int] = 64 - _HEADER_BYTES

    @classmethod
    def create(
        cls,
        *,
        shape: tuple[int, ...],
        dtype: np.dtype | str,
        num_slots: int = 3,
        name: str | None = None,
    ) -> SharedFrameBuffer:
        """Allocate a fresh SHM region and return the producer handle.

        ``shape`` is one frame's: ``(H, W, 3)`` for RGB, ``(N,)`` for mono audio, ``(N, channels)`` otherwise.
        ``dtype`` must be in ``_DTYPE_CODES``. ``name=None`` lets the OS pick the segment name.
        """
        dtype = np.dtype(dtype)
        _dtype_to_code(dtype)

        one_frame_bytes = int(np.prod(shape)) * dtype.itemsize
        total = _HEADER_BYTES + cls.HEADER_PAD + one_frame_bytes * num_slots

        shm = shared_memory.SharedMemory(create=True, size=total, name=name)

        spec = SharedFrameBufferSpec(
            shm_name=shm.name,
            slot_shape=tuple(shape),
            slot_dtype=str(dtype),
            num_slots=num_slots,
        )
        buf = cls(_shm=shm, _spec=spec, _owner=True)
        buf._init_views()
        buf._write_header(seq=0)  # seq 0 = no frame yet
        return buf

    @classmethod
    def attach(cls, spec: SharedFrameBufferSpec) -> SharedFrameBuffer:
        """Open an existing region as a consumer. Never unlinks it; the producer owns it."""
        shm = shared_memory.SharedMemory(name=spec.shm_name)
        # On POSIX the resource tracker would unlink this segment when the consumer process exits.
        try:
            resource_tracker.unregister(f"/{spec.shm_name}", "shared_memory")
        except Exception:  # noqa: BLE001
            pass

        buf = cls(_shm=shm, _spec=spec, _owner=False)
        buf._init_views()
        return buf

    def publish(self, frame: np.ndarray) -> int:
        """Copy ``frame`` into the next slot and return the new seq.

        Raises ``ValueError`` if the frame's shape or dtype differs from the spec.
        """
        if not self._owner:
            raise RuntimeError("publish() called on a consumer-side handle")
        if frame.shape != self._spec.slot_shape:
            raise ValueError(
                f"frame.shape {frame.shape} != slot_shape {self._spec.slot_shape}"
            )
        if str(frame.dtype) != self._spec.slot_dtype:
            raise ValueError(
                f"frame.dtype {frame.dtype} != slot_dtype {self._spec.slot_dtype}"
            )

        seq = self._read_seq() + 1
        slot_idx = seq % self._spec.num_slots
        slot_view = self._view_slot(slot_idx)
        np.copyto(slot_view, frame, casting="no")
        del slot_view
        # seq last: a reader must never see a seq whose slot is half-written.
        self._write_header(seq=seq)
        return seq

    def latest(self) -> tuple[np.ndarray | None, int]:
        """Return ``(frame_copy, seq)`` for the newest frame, or ``(None, 0)`` before the first publish."""
        seq = self._read_seq()
        if seq == 0:
            return None, 0
        slot_idx = seq % self._spec.num_slots
        return self._view_slot(slot_idx).copy(), seq

    def latest_view(self) -> tuple[np.ndarray | None, int]:
        """Zero-copy view of the newest slot. Drop the view before :meth:`close`, or the segment can't be released.

        The producer overwrites the slot ``num_slots`` publishes later.
        """
        seq = self._read_seq()
        if seq == 0:
            return None, 0
        slot_idx = seq % self._spec.num_slots
        return self._view_slot(slot_idx), seq

    def latest_copy(self) -> tuple[np.ndarray | None, int]:
        """Alias for :meth:`latest`."""
        return self.latest()

    def wait_next(self, since_seq: int, timeout_s: float = 1.0) -> tuple[np.ndarray | None, int]:
        """Poll every 1 ms for a seq newer than ``since_seq``: ``(frame_copy, seq)``, or ``(None, since_seq)`` late."""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            seq = self._read_seq()
            if seq > since_seq:
                slot_idx = seq % self._spec.num_slots
                return self._view_slot(slot_idx).copy(), seq
            time.sleep(0.001)
        return None, since_seq

    def current_seq(self) -> int:
        """Return the most-recent published seq without reading the frame."""
        return self._read_seq()

    def spec(self) -> SharedFrameBufferSpec:
        """Return the descriptor a consumer needs to attach."""
        return self._spec

    def close(self) -> None:
        """Unmap the segment; the producer also unlinks it. Safe to repeat.

        A ``latest_view()`` array still alive makes the unmap fail with ``BufferError``; the error is logged.
        """
        try:
            self._shm.close()
        except Exception:  # noqa: BLE001
            logger.debug("SharedFrameBuffer.close() shm.close raised", exc_info=True)
        if self._owner:
            try:
                self._shm.unlink()
            except FileNotFoundError:
                pass
            except Exception:  # noqa: BLE001
                logger.debug("SharedFrameBuffer.unlink() raised", exc_info=True)

    def __enter__(self) -> SharedFrameBuffer:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _init_views(self) -> None:
        self._slot_dtype_cached = np.dtype(self._spec.slot_dtype)
        self._one_frame_elems = int(np.prod(self._spec.slot_shape))
        one_frame_bytes = self._one_frame_elems * self._slot_dtype_cached.itemsize
        base = _HEADER_BYTES + self.HEADER_PAD
        self._slot_offsets = [base + i * one_frame_bytes for i in range(self._spec.num_slots)]

    def _view_slot(self, slot_idx: int) -> np.ndarray:
        offset = self._slot_offsets[slot_idx]
        view = np.frombuffer(
            self._shm.buf,
            dtype=self._slot_dtype_cached,
            count=self._one_frame_elems,
            offset=offset,
        )
        return view.reshape(self._spec.slot_shape)

    def _read_seq(self) -> int:
        header_bytes = bytes(self._shm.buf[:_HEADER_BYTES])
        seq, _h, _w, _c, _dt = _HEADER_STRUCT.unpack(header_bytes)
        return seq

    def _write_header(self, seq: int) -> None:
        dtype = self._slot_dtype_cached
        shape = self._spec.slot_shape
        h = shape[0] if len(shape) >= 1 else 0
        w = shape[1] if len(shape) >= 2 else 0
        c = shape[2] if len(shape) >= 3 else 0
        packed = _HEADER_STRUCT.pack(seq, h, w, c, _dtype_to_code(dtype))
        self._shm.buf[:_HEADER_BYTES] = packed

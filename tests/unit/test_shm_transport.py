"""Unit tests for SharedFrameBuffer, the shared-memory ring behind device frame streaming."""

from __future__ import annotations

import numpy as np
import pytest

from monorobot.hal.shm_transport import (
    SharedFrameBuffer,
    SharedFrameBufferSpec,
)


@pytest.fixture
def rgb_pair():
    prod = SharedFrameBuffer.create(shape=(4, 4, 3), dtype=np.uint8, num_slots=3)
    cons = SharedFrameBuffer.attach(prod.spec())
    yield prod, cons
    cons.close()
    prod.close()

@pytest.fixture
def mono_audio_pair():
    prod = SharedFrameBuffer.create(shape=(1600,), dtype=np.float32, num_slots=3)
    cons = SharedFrameBuffer.attach(prod.spec())
    yield prod, cons
    cons.close()
    prod.close()

def test_spec_serialization_roundtrip():
    s = SharedFrameBufferSpec(
        shm_name="test_shm_1", slot_shape=(480, 640, 3),
        slot_dtype="uint8", num_slots=3,
    )
    d = s.to_dict()
    s2 = SharedFrameBufferSpec.from_dict(d)
    assert s2 == s

def test_consumer_sees_none_before_any_publish(rgb_pair):
    prod, cons = rgb_pair
    frame, seq = cons.latest()
    assert frame is None
    assert seq == 0

def test_current_seq_starts_at_zero(rgb_pair):
    prod, _ = rgb_pair
    assert prod.current_seq() == 0

def test_publish_returns_incrementing_seq(rgb_pair):
    prod, _ = rgb_pair
    seqs = [prod.publish(np.full((4, 4, 3), i, dtype=np.uint8)) for i in range(5)]
    assert seqs == [1, 2, 3, 4, 5]

def test_consumer_reads_most_recent_frame(rgb_pair):
    prod, cons = rgb_pair
    for i in range(5):
        prod.publish(np.full((4, 4, 3), i * 10, dtype=np.uint8))
    frame, seq = cons.latest()
    assert seq == 5
    assert frame[0, 0, 0] == 40

def test_latest_returns_copy_not_view(rgb_pair):
    prod, cons = rgb_pair
    prod.publish(np.full((4, 4, 3), 100, dtype=np.uint8))
    frame1, _ = cons.latest()
    prod.publish(np.full((4, 4, 3), 200, dtype=np.uint8))
    # If latest() returned a view, frame1 would now show 200s.
    assert frame1[0, 0, 0] == 100

def test_latest_view_shares_buffer(rgb_pair):
    prod, cons = rgb_pair
    prod.publish(np.full((4, 4, 3), 100, dtype=np.uint8))
    view, seq_before = cons.latest_view()
    assert seq_before == 1
    # The next publish writes slot 2 (seq 2 % 3), leaving the viewed slot 1 intact.
    prod.publish(np.full((4, 4, 3), 200, dtype=np.uint8))
    assert view[0, 0, 0] == 100
    del view  # required before close

def test_ring_buffer_overwrites_oldest(rgb_pair):
    prod, cons = rgb_pair
    for i in range(4):
        prod.publish(np.full((4, 4, 3), i, dtype=np.uint8))
    frame, seq = cons.latest()
    # Latest is seq 4, in slot 4 % 3 = 1, which holds i=3.
    assert seq == 4
    assert frame[0, 0, 0] == 3

def test_slow_consumer_gets_latest_not_oldest(rgb_pair):
    prod, cons = rgb_pair
    for i in range(100):
        prod.publish(np.full((4, 4, 3), i % 200, dtype=np.uint8))
    frame, seq = cons.latest()
    assert seq == 100
    assert frame[0, 0, 0] == 99

def test_wait_next_returns_immediately_when_fresh(rgb_pair):
    prod, cons = rgb_pair
    prod.publish(np.full((4, 4, 3), 42, dtype=np.uint8))
    frame, seq = cons.wait_next(since_seq=0, timeout_s=0.5)
    assert frame is not None
    assert seq == 1

def test_wait_next_times_out_when_stale(rgb_pair):
    prod, cons = rgb_pair
    prod.publish(np.full((4, 4, 3), 42, dtype=np.uint8))
    frame, seq = cons.wait_next(since_seq=1, timeout_s=0.1)
    assert frame is None
    assert seq == 1

def test_publish_rejects_wrong_shape(rgb_pair):
    prod, _ = rgb_pair
    with pytest.raises(ValueError, match="frame.shape"):
        prod.publish(np.zeros((5, 5, 3), dtype=np.uint8))

def test_publish_rejects_wrong_dtype(rgb_pair):
    prod, _ = rgb_pair
    with pytest.raises(ValueError, match="frame.dtype"):
        prod.publish(np.zeros((4, 4, 3), dtype=np.float32))

def test_create_rejects_unsupported_dtype():
    with pytest.raises(ValueError, match="does not support dtype"):
        SharedFrameBuffer.create(shape=(4,), dtype=np.complex128)

def test_consumer_cannot_publish(rgb_pair):
    _, cons = rgb_pair
    with pytest.raises(RuntimeError, match="consumer-side"):
        cons.publish(np.zeros((4, 4, 3), dtype=np.uint8))

def test_audio_1d_publish_and_read(mono_audio_pair):
    prod, cons = mono_audio_pair
    chunk = np.linspace(-0.5, 0.5, 1600, dtype=np.float32)
    prod.publish(chunk)
    got, seq = cons.latest()
    assert seq == 1
    np.testing.assert_allclose(got, chunk)

def test_close_is_idempotent():
    prod = SharedFrameBuffer.create(shape=(4, 4, 3), dtype=np.uint8, num_slots=3)
    prod.close()
    prod.close()

def test_context_manager_closes_on_exit():
    with SharedFrameBuffer.create(shape=(4,), dtype=np.uint8, num_slots=2) as prod:
        prod.publish(np.array([1, 2, 3, 4], dtype=np.uint8))

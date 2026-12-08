"""``serve/frames.py`` and ``serve/mjpeg.py``: one picture source per camera, shared, paced, scaled; MJPEG parts."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import pytest

from monorobot.hal.shm_transport import SharedFrameBuffer
from monorobot.serve import mjpeg
from monorobot.serve.api import ApiError
from monorobot.serve.deps import ServeDeps
from monorobot.serve.frames import (
    HELD,
    IDLE,
    RING,
    FrameHubs,
    NoCamera,
    Throttle,
    encode_jpeg,
    ring_spec,
    scaled_size,
)


class FakeCamera:
    def __init__(self, source: Source, index: int) -> None:
        self.source = source
        self.index = index
        self.open = True
        self.frames = 0

    def get_frame(self) -> np.ndarray:
        if not self.open:
            raise RuntimeError("closed")
        self.source.on_frame(self)
        if self.source.broken.is_set():
            raise RuntimeError("unplugged")
        self.frames += 1
        return np.full((48, 64, 3), self.frames % 256, dtype=np.uint8)

    def disconnect(self) -> None:
        self.open = False
        self.source.closes += 1


class Source:
    """``ServeDeps.camera_source``: fake cameras, counted. ``missing`` slots don't open."""

    def __init__(self, *, pace_s: float = 0.005, missing: tuple[int, ...] = ()) -> None:
        self.pace_s = pace_s
        self.missing = set(missing)
        self.cameras: list[FakeCamera] = []
        self.closes = 0
        self.broken = threading.Event()
        self.running = threading.Event()       # cleared: every camera waits before its next frame
        self.running.set()
        self.hook: Callable[[FakeCamera], None] | None = None

    def __call__(self, index: int) -> FakeCamera | None:
        if index in self.missing:
            return None
        camera = FakeCamera(self, index)
        self.cameras.append(camera)
        return camera

    @property
    def opens(self) -> int:
        return len(self.cameras)

    @property
    def open_now(self) -> int:
        return sum(1 for camera in self.cameras if camera.open)

    def on_frame(self, camera: FakeCamera) -> None:
        self.running.wait(10)
        if self.hook is not None:
            self.hook(camera)
        elif self.pace_s:
            time.sleep(self.pace_s)


def fake_encode(frame: np.ndarray) -> tuple[bytes, int, int]:
    """A "JPEG" that carries the frame's first value, so a test can tell pictures apart."""
    return b"\xff\xd8" + bytes([int(np.asarray(frame).flat[0])]) + b"\xff\xd9", frame.shape[1], frame.shape[0]


def _wait(check: Callable[[], bool], timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


@pytest.fixture
def source() -> Source:
    return Source()


@pytest.fixture
def hubs(source: Source) -> Iterator[FrameHubs]:
    frames = FrameHubs(ServeDeps(camera_source=source), encode=fake_encode, interval_s=0.02)
    yield frames
    frames.close()


@pytest.fixture
def ring() -> Iterator[SharedFrameBuffer]:
    producer = SharedFrameBuffer.create(shape=(48, 64, 3), dtype=np.uint8, num_slots=3)
    yield producer
    producer.close()


def test_the_throttle_turns_a_30_fps_camera_into_10_pictures_a_second() -> None:
    throttle = Throttle(0.1)
    due = [k for k in range(90) if throttle.due(k / 30)]
    assert len(due) == 30 and due[:4] == [0, 3, 6, 9]


def test_the_throttle_passes_a_slow_camera_and_survives_jitter() -> None:
    slow = Throttle(0.1)
    assert all(slow.due(k / 5) for k in range(10))          # 5 fps: every frame
    jittery = Throttle(0.1)
    times = [0.0, 0.099, 0.2005, 0.299, 0.41, 0.5]
    assert [jittery.due(t) for t in times] == [True, True, True, True, True, True]
    assert jittery.wait_s(0.5) == pytest.approx(0.098)
    late = Throttle(0.1)
    assert late.due(0.0) and late.due(1.0) and not late.due(1.05) and late.due(1.1)


def test_scaled_size_keeps_the_shape_at_most_640_wide() -> None:
    assert scaled_size(1920, 1080) == (640, 360)
    assert scaled_size(1280, 720) == (640, 360)
    assert scaled_size(640, 480) == (640, 480)
    assert scaled_size(320, 240) == (320, 240)


def test_encoding_scales_down_and_writes_bgr() -> None:
    cv2 = pytest.importorskip("cv2")
    red = np.zeros((720, 1280, 3), dtype=np.uint8)
    red[:, :, 0] = 255                                      # RGB red
    jpeg, width, height = encode_jpeg(red)
    assert jpeg[:2] == b"\xff\xd8" and jpeg[-2:] == b"\xff\xd9"
    assert (width, height) == (640, 360)
    decoded = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape == (360, 640, 3)
    blue, green, red_channel = (float(decoded[:, :, c].mean()) for c in range(3))
    assert red_channel > 200 and blue < 50 and green < 50   # still red once OpenCV reads it back as BGR

    small = np.full((240, 320, 3), 128, dtype=np.uint8)
    jpeg, width, height = encode_jpeg(small)
    assert (width, height) == (320, 240)
    assert cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_UNCHANGED).shape[:2] == (240, 320)


def test_encoding_takes_gray_depth_and_four_channel_frames() -> None:
    cv2 = pytest.importorskip("cv2")
    for frame in (
        np.full((480, 640), 90, dtype=np.uint8),
        np.full((480, 640, 1), 90, dtype=np.uint8),
        np.arange(480 * 640, dtype=np.uint16).reshape(480, 640),
        np.zeros((480, 640, 4), dtype=np.uint8),
    ):
        jpeg, width, height = encode_jpeg(frame)
        assert (width, height) == (640, 480)
        assert cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_UNCHANGED) is not None
    with pytest.raises(ValueError, match="not a picture"):
        encode_jpeg(np.zeros((4, 4, 2), dtype=np.uint8))


def test_ring_spec_takes_only_a_ring() -> None:
    good = {"shm_name": "mr_wrist_5132", "slot_shape": [480, 640, 3], "slot_dtype": "uint8", "num_slots": 3}
    spec = ring_spec(good)
    assert spec is not None and spec.slot_shape == (480, 640, 3) and spec.num_slots == 3
    assert ring_spec(None) is None
    assert ring_spec({**good, "shm_name": ""}) is None
    assert ring_spec({**good, "slot_shape": [480]}) is None
    assert ring_spec({**good, "slot_shape": [480, 0, 3]}) is None
    assert ring_spec({**good, "slot_shape": [480, True, 3]}) is None
    assert ring_spec({**good, "slot_dtype": "float64"}) is None
    assert ring_spec({**good, "num_slots": 0}) is None


def test_serves_own_camera_is_the_synthetic_one_under_the_test_switches(switch_env) -> None:
    switch_env(MONOROBOT_FAKE_CAMERAS="1")
    camera = ServeDeps().camera_source(0)
    try:
        assert camera is not None and camera.is_connected()
        assert camera.get_metadata()["synthetic"] is True
        assert camera.get_frame().shape == (480, 640, 3)
    finally:
        camera.disconnect()
    assert ServeDeps().camera_source(1) is None             # not a test camera: refused, never opened


def test_two_subscribers_share_one_capture(hubs: FrameHubs, source: Source) -> None:
    first = hubs.subscribe(0)
    second = hubs.subscribe(0)
    a, b = first.next(2.0), second.next(2.0)
    assert a is not None and b is not None and a.source == b.source == "camera"
    assert source.opens == 1
    # Both get the same pictures: one encoding, handed to each.
    _wait(lambda: hubs.hub(0).pictures >= a.seq + 3)
    source.running.clear()                                   # the camera pauses: the newest picture stays
    time.sleep(0.1)
    later_a, later_b = first.next(2.0), second.next(2.0)
    assert later_a is not None and later_b is not None and later_a.seq > a.seq
    assert later_a is later_b and later_a.seq == hubs.hub(0).pictures
    assert source.opens == 1
    source.running.set()

    first.close()
    assert second.next(2.0) is not None and source.open_now == 1
    second.close()
    _wait(lambda: source.open_now == 0)                              # the last one gone: the camera closes
    assert not hubs.hub(0).camera_open
    assert first.next(0.05) is None and first.ended


def test_a_new_subscriber_after_the_last_one_left_opens_the_camera_again(hubs: FrameHubs, source: Source) -> None:
    with hubs.subscribe(0) as sub:
        assert sub.next(2.0) is not None
    _wait(lambda: source.open_now == 0)
    with hubs.subscribe(0) as sub:
        assert sub.next(2.0) is not None
    assert source.opens == 2


def test_the_pictures_come_at_most_10_a_second_with_a_fake_clock(source: Source) -> None:
    """A 30 fps camera on a fake clock: 30 frames make exactly 10 pictures."""
    clock = [100.0]
    produced = threading.Event()
    hold = threading.Event()

    def at_30_fps(camera: FakeCamera) -> None:
        if camera.frames >= 30:
            produced.set()
            hold.wait(10)
            return
        if camera.frames:
            clock[0] += 1 / 30

    source.hook = at_30_fps
    frames = FrameHubs(ServeDeps(camera_source=source), encode=fake_encode, clock=lambda: clock[0])
    try:
        sub = frames.subscribe(0)
        assert produced.wait(5)
        _wait(lambda: frames.hub(0).pictures == 10, timeout=2)
        time.sleep(0.05)
        assert frames.hub(0).pictures == 10
        assert source.cameras[0].frames == 30
        sub.close()
    finally:
        hold.set()
        frames.close()


def test_a_camera_that_does_not_open_is_no_camera_at_once() -> None:
    source = Source(missing=(3,))
    frames = FrameHubs(ServeDeps(camera_source=source), encode=fake_encode)
    try:
        started = time.monotonic()
        with pytest.raises(NoCamera, match="camera 3 didn't open"):
            frames.subscribe(3)
        assert time.monotonic() - started < 1.0
        assert frames.hub(3).subscribers == 0 and frames.hub(3).status == "failed"
        source.missing.clear()                                  # plugged in: the next ask opens it
        with frames.subscribe(3) as sub:
            assert sub.next(2.0) is not None
    finally:
        frames.close()


def test_a_camera_that_raises_on_open_is_no_camera() -> None:
    def explode(index: int) -> Any:
        raise OSError("device busy")

    frames = FrameHubs(ServeDeps(camera_source=explode), encode=fake_encode)
    try:
        with pytest.raises(NoCamera):
            frames.subscribe(0)
    finally:
        frames.close()


def test_a_camera_unplugged_mid_stream_ends_its_subscribers_after_trying_again(
    hubs: FrameHubs, source: Source, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from monorobot.serve import frames as frames_module

    monkeypatch.setattr(frames_module, "REOPEN_S", 0.3)
    sub = hubs.subscribe(0)
    assert sub.next(2.0) is not None
    source.missing.add(0)
    source.broken.set()
    _wait(lambda: sub.ended, timeout=3)
    assert sub.next(0.05) is None and "didn't open" in sub.reason
    assert source.open_now == 0


def test_frames_that_do_not_encode_end_the_subscribers(source: Source) -> None:
    def broken(frame: np.ndarray) -> tuple[bytes, int, int]:
        raise ImportError("No module named 'cv2'")

    frames = FrameHubs(ServeDeps(camera_source=source), encode=broken)
    try:
        try:
            sub = frames.subscribe(0)
        except NoCamera as exc:                              # it failed before subscribe answered
            reason = str(exc)
        else:
            _wait(lambda: sub.ended)
            reason = sub.reason
        assert "can't be shown" in reason
        _wait(lambda: source.open_now == 0)
    finally:
        frames.close()


def test_release_closes_the_camera_then_it_opens_again_after_the_run(hubs: FrameHubs, source: Source) -> None:
    hub = hubs.hub(0)
    sub = hubs.subscribe(0)
    assert sub.next(2.0) is not None and source.open_now == 1

    assert hubs.release(0, "r_000000000001") is True
    assert source.open_now == 0 and not hub.camera_open      # closed before release answered
    assert hub.mode == HELD
    assert sub.next(0.3) is None and not sub.ended
    assert source.opens == 1                                  # never opened while the run has it

    # Another subscriber meanwhile waits too, and opens nothing.
    with hubs.subscribe(0, wait_s=0.5) as other:
        assert other.next(0.2) is None
    assert source.opens == 1

    hubs.end_run(0, "r_000000000001")
    assert hub.mode == IDLE
    after = sub.next(2.0)
    assert after is not None and after.source == "camera"
    assert source.opens == 2
    sub.close()


def test_release_without_a_subscriber_answers_at_once(hubs: FrameHubs, source: Source) -> None:
    started = time.monotonic()
    assert hubs.release(5, "r_000000000001") is True
    assert time.monotonic() - started < 0.5
    with hubs.subscribe(5, wait_s=0.3) as sub:                # held: subscribing opens nothing
        assert sub.next(0.1) is None
    assert source.opens == 0
    hubs.end_run(5, "r_000000000001")
    hubs.end_run(5, "r_000000000001")                         # twice is fine
    hubs.end_run(7, "r_000000000001")                         # a camera nobody asked about
    assert hubs.hub(5).mode == IDLE


def test_during_a_run_the_pictures_come_from_its_ring(
    hubs: FrameHubs, source: Source, ring: SharedFrameBuffer,
) -> None:
    sub = hubs.subscribe(0)
    assert sub.next(2.0) is not None
    hubs.release(0, "r_000000000001")
    hubs.use_ring(0, "r_000000000001", ring.spec())
    assert hubs.hub(0).mode == RING

    seen: list[int] = []
    for value in (11, 12, 13):
        ring.publish(np.full((48, 64, 3), value, dtype=np.uint8))
        frame = sub.next(2.0)
        assert frame is not None and frame.source == "ring", frame
        seen.append(frame.jpeg[2])
    assert seen == [11, 12, 13]
    assert sub.next(0.1) is None                              # no new frame in the ring: no new picture
    assert source.opens == 1

    hubs.end_run(0, "r_000000000001")
    back = sub.next(2.0)
    assert back is not None and back.source == "camera"
    assert source.opens == 2
    sub.close()


def test_a_ring_that_cannot_be_opened_waits_for_the_run_to_end(hubs: FrameHubs, source: Source) -> None:
    gone = ring_spec({"shm_name": "mr_gone_1", "slot_shape": [48, 64, 3], "slot_dtype": "uint8", "num_slots": 3})
    hubs.release(0, "r_000000000001")
    hubs.use_ring(0, "r_000000000001", gone)
    with hubs.subscribe(0, wait_s=0.5) as sub:
        assert sub.next(0.4) is None and not sub.ended
        hubs.end_run(0, "r_000000000001")
        assert sub.next(2.0) is not None
    assert source.opens == 1


def test_follow_hooks_the_run_manager(hubs: FrameHubs, source: Source, ring: SharedFrameBuffer) -> None:
    from types import SimpleNamespace

    class Runs:
        def __init__(self) -> None:
            self.hooks: dict[str, Callable[..., None]] = {}

        def before_spawn(self, fn: Callable[..., None]) -> None:
            self.hooks["spawn"] = fn

        def on_report(self, fn: Callable[..., None]) -> None:
            self.hooks["report"] = fn

        def on_end(self, fn: Callable[..., None]) -> None:
            self.hooks["end"] = fn

    runs = Runs()
    hubs.follow(runs)
    use = SimpleNamespace(device="front", camera="wrist", index=0)
    run = SimpleNamespace(id="r_000000000001", plan=SimpleNamespace(cameras=(use,)))
    sub = hubs.subscribe(0)
    assert sub.next(2.0) is not None

    runs.hooks["spawn"](run)
    assert source.open_now == 0 and hubs.hub(0).mode == HELD
    runs.hooks["report"](run, {"devices": {"front": {"pid": 1, "shm": ring.spec().to_dict()}}})
    assert hubs.hub(0).mode == RING
    ring.publish(np.full((48, 64, 3), 42, dtype=np.uint8))
    frame = sub.next(2.0)
    assert frame is not None and frame.source == "ring" and frame.jpeg[2] == 42

    runs.hooks["end"](run)
    assert hubs.hub(0).mode == IDLE
    assert sub.next(2.0).source == "camera"
    sub.close()

    # A report without the camera's ring: held until the end.
    runs.hooks["spawn"](run)
    runs.hooks["report"](run, {"devices": {}})
    assert hubs.hub(0).mode == HELD
    runs.hooks["end"](run)
    assert hubs.hub(0).mode == IDLE


def test_closing_ends_subscribers_and_closes_the_camera(source: Source) -> None:
    closing = threading.Event()
    frames = FrameHubs(ServeDeps(camera_source=source), encode=fake_encode, closing=closing)
    sub = frames.subscribe(0)
    assert sub.next(2.0) is not None
    closing.set()
    _wait(lambda: source.open_now == 0)
    with pytest.raises(NoCamera, match="stopping"):
        frames.subscribe(1)
    frames.close()
    assert sub.ended and sub.next(0.05) is None
    with pytest.raises(NoCamera):
        frames.subscribe(0)


def test_a_part_carries_its_type_and_length() -> None:
    assert mjpeg.part(b"\xff\xd8ab\xff\xd9") == (
        b"--mrframe\r\nContent-Type: image/jpeg\r\nContent-Length: 6\r\n\r\n\xff\xd8ab\xff\xd9\r\n"
    )
    assert mjpeg.CONTENT_TYPE == "multipart/x-mixed-replace; boundary=mrframe"


def test_the_stream_yields_parts_then_ends_when_serve_stops(hubs: FrameHubs, source: Source) -> None:
    closing = threading.Event()
    chunks = mjpeg.stream(hubs, 0, closing=closing, idle_s=0.05)
    parts = [next(chunks) for _ in range(3)]
    assert all(p.startswith(b"--mrframe\r\n") for p in parts)
    assert hubs.hub(0).subscribers == 1
    closing.set()
    assert list(chunks) == []                               # ends at its next look
    assert hubs.hub(0).subscribers == 0
    _wait(lambda: source.open_now == 0)


def test_the_stream_sends_empty_chunks_while_a_run_starts(hubs: FrameHubs) -> None:
    hubs.release(0, "r_000000000001")
    chunks = mjpeg.stream(hubs, 0, closing=threading.Event(), first_wait_s=0.05, idle_s=0.05)
    assert next(chunks) == b"" and next(chunks) == b""
    chunks.close()                                          # the client went: the subscriber goes
    assert hubs.hub(0).subscribers == 0


def test_the_stream_is_no_camera_before_its_first_byte() -> None:
    frames = FrameHubs(ServeDeps(camera_source=Source(missing=(2,))), encode=fake_encode)
    try:
        chunks = mjpeg.stream(frames, 2, closing=threading.Event())
        with pytest.raises(ApiError) as caught:
            next(chunks)
        assert (caught.value.status, caught.value.code) == (404, "no_camera")
        # Closed before its first chunk (the 4-stream limit): nothing was opened.
        unopened = mjpeg.stream(frames, 2, closing=threading.Event())
        unopened.close()
        assert frames.hub(2).subscribers == 0
    finally:
        frames.close()


def test_the_stream_ends_when_the_camera_stops(hubs: FrameHubs, source: Source, monkeypatch) -> None:
    from monorobot.serve import frames as frames_module

    monkeypatch.setattr(frames_module, "REOPEN_S", 0.2)
    chunks = mjpeg.stream(hubs, 0, closing=threading.Event(), idle_s=0.05)
    assert next(chunks).startswith(b"--mrframe")
    source.missing.add(0)
    source.broken.set()
    rest = list(chunks)
    assert all(chunk == b"" or chunk.startswith(b"--mrframe") for chunk in rest)

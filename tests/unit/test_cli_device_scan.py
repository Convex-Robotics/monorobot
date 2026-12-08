"""Unit tests for ``monorobot device scan``. OpenCV and sounddevice are faked: no device is ever opened."""

from __future__ import annotations

import contextlib
import importlib.machinery
import io
import os
import re
import shlex
import sys
import types
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from typer.testing import CliRunner

from monorobot.cli.init import init_project
from monorobot.cli.main import app as cli_app
from monorobot.devices import scan
from monorobot.devices.camera.usb import _DISCOVERY_MAX_INDEX

runner = CliRunner()
ANSI = re.compile(r"\x1b\[[0-9;]*m")
ADD_COMMAND = re.compile(
    r"^  (monorobot device add \S+ \S+ --device-index \d+(?: --sample-rate \d+)?)(?: {3,}.*)?$", re.M,
)


def _color(h: int = 48, w: int = 64, brightness: float = 1.0) -> np.ndarray:
    rng = np.random.default_rng(0)
    scene = np.zeros((h, w, 3))
    scene[..., 0], scene[..., 1], scene[..., 2] = 10, 120, 200
    scene += rng.normal(0, 8, scene.shape)
    return np.clip(scene * brightness, 0, 255).astype(np.uint8)


def _gray(h: int = 48, w: int = 64) -> np.ndarray:
    """Equal channels, the way OpenCV hands over an infrared view."""
    plane = (np.arange(h * w) % 256).astype(np.uint8).reshape(h, w)
    return np.stack([plane] * 3, axis=2)


def _blank(h: int = 48, w: int = 64) -> np.ndarray:
    return np.zeros((h, w, 3), dtype=np.uint8)


class _FakeCapture:
    """A ``cv2.VideoCapture`` for one slot. ``spec`` None means the slot does not open."""

    def __init__(self, spec: dict[str, Any] | None, *, opened: bool = True) -> None:
        self.spec = spec or {}
        self.opened = spec is not None and opened
        self.frames = list(self.spec.get("frames", []))
        self.empty_reads = int(self.spec.get("empty_reads", 0))
        self.released = False

    def getBackendName(self) -> str:  # noqa: N802 - OpenCV's name
        return "AVFOUNDATION"

    def isOpened(self) -> bool:  # noqa: N802 - OpenCV's name
        return self.opened

    def get(self, prop: int) -> float:
        if self.spec.get("get_raises"):
            raise RuntimeError("device went away")
        w, h = self.spec.get("size", (0, 0))
        fourcc = float(int.from_bytes(self.spec.get("fourcc", "\0\0\0\0").encode(), "little"))
        return {3: float(w), 4: float(h), 5: float(self.spec.get("fps", 0.0)), 6: fourcc}.get(prop, 0.0)

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self.spec.get("read_raises"):
            raise RuntimeError("unplugged")
        if self.empty_reads:
            self.empty_reads -= 1
            return False, None
        if not self.frames:
            return False, None
        return True, self.frames.pop(0)

    def release(self) -> None:
        self.released = True


def _fake_cv2(slots: dict[int, dict[str, Any]]) -> types.ModuleType:
    cv2 = types.ModuleType("cv2")
    cv2.__spec__ = importlib.machinery.ModuleSpec("cv2", loader=None)  # type: ignore[attr-defined]
    cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS = 3, 4, 5  # type: ignore[attr-defined]
    cv2.CAP_PROP_FOURCC = 6  # type: ignore[attr-defined]
    cv2.CAP_AVFOUNDATION, cv2.CAP_V4L2 = 1200, 200  # type: ignore[attr-defined]
    cv2.captures = []  # type: ignore[attr-defined]
    cv2.calls = []  # type: ignore[attr-defined]

    def video_capture(index: int, *backend: int) -> _FakeCapture:
        cv2.calls.append((index, *backend))  # type: ignore[attr-defined]
        spec = slots.get(index)
        if spec is None:
            os.write(2, f"OpenCV: out device of bound (0-{len(slots) - 1}): {index}\n".encode())
        if (spec or {}).get("open_raises"):
            raise RuntimeError("backend error")
        # ``refusals``: how many opens of this slot fail before one works.
        refused = sum(1 for call in cv2.calls if call[0] == index) <= int((spec or {}).get("refusals", 0))
        cap = _FakeCapture(spec, opened=not refused)
        cv2.captures.append(cap)  # type: ignore[attr-defined]
        return cap

    def imwrite(path: str, frame: np.ndarray) -> bool:
        Path(path).write_bytes(b"\x89PNG fake " + frame.tobytes()[:8])
        return True

    cv2.VideoCapture = video_capture  # type: ignore[attr-defined]
    cv2.imwrite = MagicMock(side_effect=imwrite)  # type: ignore[attr-defined]
    return cv2


_AUDIO = [
    {"name": "Built-in Microphone", "max_input_channels": 1, "max_output_channels": 0,
     "default_samplerate": 48000.0},
    {"name": "Built-in Output", "max_input_channels": 0, "max_output_channels": 2,
     "default_samplerate": 48000.0},
    {"name": "USB Headset", "max_input_channels": 1, "max_output_channels": 2,
     "default_samplerate": 44100.0},
]


def _fake_sd(devices: list[dict[str, Any]], default: tuple[Any, Any] = (0, 1)) -> types.ModuleType:
    sd = types.ModuleType("sounddevice")
    sd.__spec__ = importlib.machinery.ModuleSpec("sounddevice", loader=None)  # type: ignore[attr-defined]
    sd.query_devices = MagicMock(return_value=devices)  # type: ignore[attr-defined]
    sd.default = types.SimpleNamespace(device=list(default))  # type: ignore[attr-defined]
    return sd


# A Mac with a depth camera plugged in: slot 0 is its infrared view, slot 1 the built-in camera.
_TWO_CAMERAS = {
    0: {"size": (640, 480), "fps": 30.0, "frames": [_gray()]},
    1: {"size": (1920, 1080), "fps": 30.0, "frames": [_color()]},
}


@pytest.fixture(autouse=True)
def fakes(monkeypatch: pytest.MonkeyPatch, switch_env) -> types.SimpleNamespace:
    """Sim only is off, so the scan goes to the fake OpenCV instead of the synthetic cameras."""
    switch_env(MONOROBOT_SIM_ONLY=None)
    cv2, sd = _fake_cv2(_TWO_CAMERAS), _fake_sd(_AUDIO)
    monkeypatch.setitem(sys.modules, "cv2", cv2)
    monkeypatch.setitem(sys.modules, "sounddevice", sd)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.delenv("NO_COLOR", raising=False)
    return types.SimpleNamespace(cv2=cv2, sd=sd)


def _use_cameras(monkeypatch: pytest.MonkeyPatch, slots: dict[int, dict[str, Any]]) -> types.ModuleType:
    cv2 = _fake_cv2(slots)
    monkeypatch.setitem(sys.modules, "cv2", cv2)
    return cv2


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    p = init_project("myapp", parent=tmp_path)
    monkeypatch.chdir(p)
    (p / "robot.yaml").write_text(
        "rate_hz: 30\nrobot:\n  type: hf_so101_follower\n  isolate: true\n  kwargs: {}\ndevices: []\n"
    )
    return p


def test_picture_kind_tells_color_from_gray() -> None:
    assert scan.picture_kind(_color()) == "color"
    assert scan.picture_kind(_gray()) == "gray"
    assert scan.picture_kind(_gray()[:, :, 0]) == "gray"  # a single-plane frame
    assert scan.picture_kind(_blank()) == "blank"
    assert scan.picture_kind(np.zeros((0, 0, 3), dtype=np.uint8)) == "blank"


def test_picture_kind_allows_compression_noise_on_gray_but_not_a_real_tint() -> None:
    noisy = _gray().astype(np.int16)
    noisy[..., 2] += 1  # a level off, as a compressed gray stream can be
    assert scan.picture_kind(np.clip(noisy, 0, 255).astype(np.uint8)) == "gray"
    tinted = _gray()
    tinted[10, 10] = (0, 0, 255)
    assert scan.picture_kind(tinted) == "color"
    bgra = np.concatenate([_gray(), np.full((48, 64, 1), 255, dtype=np.uint8)], axis=2)
    assert scan.picture_kind(bgra) == "gray"  # the alpha channel doesn't count


def test_picture_kind_calls_a_dim_frame_dark_instead_of_gray() -> None:
    # At 1% brightness a color scene's channels are a level or two apart, so it would pass for gray.
    assert scan.picture_kind(_color(brightness=0.01)) == "dark"
    assert scan.picture_kind((_gray() // 16).astype(np.uint8)) == "dark"
    assert scan.picture_kind(_color(brightness=0.3)) == "color"


def test_scan_cameras_reports_each_open_slot_and_releases_every_handle(fakes: types.SimpleNamespace) -> None:
    found = scan.scan_cameras()
    assert [(c.index, c.width, c.height, c.fps, c.picture, c.name) for c in found] == [
        (0, 640, 480, 30.0, "gray", ""),
        (1, 1920, 1080, 30.0, "color", ""),
    ]
    # Same slots and backend as USBCamera.discover(): 0 to 10, AVFoundation on macOS.
    from monorobot.devices.camera.usb import _DISCOVERY_MAX_INDEX
    assert fakes.cv2.calls == [(i, fakes.cv2.CAP_AVFOUNDATION) for i in range(_DISCOVERY_MAX_INDEX + 1)]
    assert len(fakes.cv2.captures) == _DISCOVERY_MAX_INDEX + 1
    assert all(cap.released for cap in fakes.cv2.captures)


def test_scan_cameras_releases_handles_when_a_camera_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    cv2 = _use_cameras(monkeypatch, {
        0: {"size": (640, 480), "fps": 30.0, "read_raises": True},
        1: {"get_raises": True},
        2: {"open_raises": True},
        3: {"size": (640, 480), "fps": 30.0, "frames": [_color()]},
    })
    found = scan.scan_cameras()
    assert [(c.index, c.picture) for c in found] == [(0, ""), (3, "color")]  # slot 1 broke mid-probe
    assert all(cap.released for cap in cv2.captures)


def test_scan_cameras_releases_handles_on_ctrl_c(monkeypatch: pytest.MonkeyPatch) -> None:
    cv2 = _use_cameras(monkeypatch, {0: {"size": (640, 480), "fps": 30.0, "frames": [_color()]}})
    original = scan._first_picture

    def interrupted(cap: Any, index: int, **kwargs: Any) -> Any:
        original(cap, index, **kwargs)
        raise KeyboardInterrupt

    monkeypatch.setattr(scan, "_first_picture", interrupted)
    with pytest.raises(KeyboardInterrupt):
        scan.scan_cameras()
    assert cv2.captures and all(cap.released for cap in cv2.captures)


def test_scan_cameras_skips_warmup_frames(monkeypatch: pytest.MonkeyPatch) -> None:
    _use_cameras(monkeypatch, {
        0: {"size": (640, 480), "fps": 30.0, "frames": [_blank(), _blank(), _color()]},
        1: {"size": (640, 480), "fps": 30.0, "frames": [_blank()] * 20},
    })
    found = scan.scan_cameras()
    assert [c.picture for c in found] == ["color", "blank"]


def test_an_infrared_view_that_starts_dark_is_judged_on_its_first_bright_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    # A D435i's infrared view often starts dark. A dark or blank frame decides nothing, and the first frame
    # bright enough to tell decides.
    dim = (_gray() // 16).astype(np.uint8)
    _use_cameras(monkeypatch, {
        0: {"size": (848, 480), "fps": 30.0, "frames": [_blank(), dim, dim, _gray()]},
        1: {"size": (848, 480), "fps": 30.0, "frames": [dim] * 40},
    })
    found = scan.scan_cameras()
    assert [c.picture for c in found] == ["gray", "dark"]
    from monorobot.serve.cameras import merge
    assert [c["picture"] for c in merge(found, [])] == ["gray", None]


FPS = 32   # a frame every 1/32 s: the fake clock adds it up to exactly one second


@pytest.fixture
def camera_clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """A clock for the scan that moves one frame time with every frame read, as a real camera's does."""
    now = [0.0]
    monkeypatch.setattr(scan, "_now", lambda: now[0])
    read = _FakeCapture.read

    def timed_read(self: _FakeCapture) -> tuple[bool, np.ndarray | None]:
        now[0] += 1 / FPS
        return read(self)

    monkeypatch.setattr(_FakeCapture, "read", timed_read)
    return now


def test_scan_cameras_waits_for_exposure_before_judging_and_saving(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, camera_clock: list[float],
) -> None:
    early, settled, later = _color(brightness=0.3), _color(), _color(brightness=0.9)
    warming = [_blank(), _color(brightness=0.01), _color(brightness=0.05)]
    frames = [*warming, *[early] * (FPS - len(warming) - 1), settled, *[later] * 5]   # `settled` comes at 1 s
    cv2 = _use_cameras(monkeypatch, {
        0: {"size": (640, 480), "fps": 30.0, "frames": frames},
        1: {"size": (640, 480), "fps": 30.0, "frames": [_color(brightness=0.01)] * 40},
    })
    found = scan.scan_cameras(tmp_path)
    assert [c.picture for c in found] == ["color", "dark"]
    saved = {Path(call.args[0]).name: call.args[1] for call in cv2.imwrite.call_args_list}
    # Not the first frame bright enough to judge: the one taken after a second, once exposure settled.
    assert saved["camera-0.png"] is settled
    assert len(cv2.captures[0].frames) == 5
    assert int(saved["camera-1.png"].max()) > 0
    assert len(cv2.captures[1].frames) == 40 - FPS  # gave up after a second of warming up

    # Without pictures to save, the scan judges the first frame bright enough and moves on.
    found = scan.scan_cameras()
    assert [c.picture for c in found] == ["color", "dark"]
    second_slot_0 = cv2.captures[_DISCOVERY_MAX_INDEX + 1]   # one capture per slot per scan
    assert len(second_slot_0.frames) == len(frames) - len(warming) - 1

    result = runner.invoke(cli_app, ["device", "scan", "--cameras"])
    assert re.search(r"\n  1 +640x480 +30 +too dark to tell\n", result.output)


def test_a_camera_that_answers_at_once_still_stops_while_settling(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    monkeypatch.setattr(scan, "_now", lambda: 0.0)   # time stands still: the second never passes
    cv2 = _use_cameras(monkeypatch, {0: {"size": (640, 480), "fps": 30.0, "frames": [_color()] * 200}})
    (cam,) = scan.scan_cameras(tmp_path)
    assert cam.picture == "color" and cam.snapshot == tmp_path / "camera-0.png"
    assert len(cv2.captures[0].frames) == 200 - scan._SNAPSHOT_MAX_READS


@pytest.fixture
def pauses(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """The pauses before a slot is opened again; none really waits."""
    waited: list[float] = []
    monkeypatch.setattr(scan, "_sleep", waited.append)
    return waited


def test_a_slow_camera_gets_a_few_reads_for_its_first_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    # OpenCV's AVFoundation read() gives up after a second; the D435i's infrared view can take longer.
    _use_cameras(monkeypatch, {
        0: {"size": (1280, 720), "fps": 30.0, "empty_reads": scan._FIRST_FRAME_READS - 1,
            "frames": [_gray(h=720, w=1280)]},
        1: {"size": (640, 480), "fps": 30.0, "empty_reads": scan._FIRST_FRAME_READS, "frames": [_color()]},
    })
    probes: list[scan.SlotProbe] = []
    found = scan.scan_cameras(on_probe=probes.append)
    assert [(c.index, c.picture) for c in found] == [(0, "gray"), (1, "")]
    assert probes[0].frame_size == (1280, 720) and probes[0].reason == ""
    assert probes[1].frame_size is None and probes[1].reason.startswith("timed out: no frame in ")


def test_the_first_frame_wait_has_a_time_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [0.0]
    monkeypatch.setattr(scan, "_now", lambda: now[0])
    cv2 = _use_cameras(monkeypatch, {0: {"size": (640, 480), "fps": 30.0, "empty_reads": 2, "frames": [_color()]}})
    read = _FakeCapture.read

    def slow_read(self: _FakeCapture) -> tuple[bool, np.ndarray | None]:
        now[0] += 3.0   # each empty read waits as long as a slow backend's
        return read(self)

    monkeypatch.setattr(_FakeCapture, "read", slow_read)
    probes: list[scan.SlotProbe] = []
    (cam,) = scan.scan_cameras(on_probe=probes.append)
    assert cam.picture == ""   # two reads (6 s) passed the 4 s wait: no third read
    assert cv2.captures[0].empty_reads == 0 and len(cv2.captures[0].frames) == 1
    assert probes[0].reason == "timed out: no frame in 6.0 s"


def test_a_listed_camera_that_does_not_open_is_tried_once_more(monkeypatch: pytest.MonkeyPatch,
                                                              pauses: list[float]) -> None:
    cv2 = _use_cameras(monkeypatch, {
        0: {"size": (1280, 720), "fps": 30.0, "refusals": 1, "frames": [_gray(h=720, w=1280)]},
        1: {"size": (640, 480), "fps": 30.0, "frames": [_color()]},
    })
    probes: list[scan.SlotProbe] = []
    found = scan.scan_cameras(listed=2, on_probe=probes.append)
    assert [(c.index, c.picture) for c in found] == [(0, "gray"), (1, "color")]
    assert [p.attempts for p in probes[:3]] == [2, 1, 1]
    assert pauses == [scan._REOPEN_PAUSE_S]
    # Only the slots the system lists get a second try; the empty ones are opened once.
    assert [call[0] for call in cv2.calls] == [0, 0, *range(1, _DISCOVERY_MAX_INDEX + 1)]
    assert all(cap.released for cap in cv2.captures)


def test_without_a_listed_count_a_camera_that_refuses_is_not_found(monkeypatch: pytest.MonkeyPatch,
                                                                    pauses: list[float]) -> None:
    _use_cameras(monkeypatch, {0: {"size": (640, 480), "fps": 30.0, "refusals": 1, "frames": [_color()]}})
    probes: list[scan.SlotProbe] = []
    assert scan.scan_cameras(on_probe=probes.append) == []
    assert (probes[0].found, probes[0].reason, probes[0].attempts, pauses) == (False, "did not open", 1, [])


def test_a_camera_that_refuses_twice_is_not_found(monkeypatch: pytest.MonkeyPatch, pauses: list[float]) -> None:
    _use_cameras(monkeypatch, {0: {"size": (640, 480), "fps": 30.0, "refusals": 2, "frames": [_color()]}})
    probes: list[scan.SlotProbe] = []
    assert scan.scan_cameras(listed=1, on_probe=probes.append) == []
    assert (probes[0].found, probes[0].attempts, pauses) == (False, 2, [scan._REOPEN_PAUSE_S])


def test_past_the_scan_budget_no_slot_waits_or_tries_again(monkeypatch: pytest.MonkeyPatch,
                                                           pauses: list[float]) -> None:
    monkeypatch.setattr(scan, "_SCAN_BUDGET_S", 0.0)
    _use_cameras(monkeypatch, {
        0: {"size": (640, 480), "fps": 30.0, "refusals": 1, "frames": [_color()]},
        1: {"size": (640, 480), "fps": 30.0, "empty_reads": 1, "frames": [_color()]},
    })
    probes: list[scan.SlotProbe] = []
    found = scan.scan_cameras(listed=2, on_probe=probes.append)
    assert [(c.index, c.picture) for c in found] == [(1, "")]
    assert (probes[0].attempts, pauses) == (1, [])


def test_each_slots_probe_says_how_it_went(monkeypatch: pytest.MonkeyPatch) -> None:
    _use_cameras(monkeypatch, {
        0: {"size": (640, 480), "fps": 30.0, "frames": [_color(h=480, w=640)]},
        1: {"get_raises": True},
        2: {"open_raises": True},
    })
    probes: list[scan.SlotProbe] = []
    scan.scan_cameras(on_probe=probes.append)
    assert [p.index for p in probes] == list(range(_DISCOVERY_MAX_INDEX + 1))
    first, broken, failing, empty = probes[:4]
    assert (first.found, first.backend, first.frame_size, first.reason, first.attempts) == (
        True, "AVFOUNDATION", (640, 480), "", 1,
    )
    assert first.seconds >= 0
    assert (broken.found, broken.backend, broken.reason) == (False, "AVFOUNDATION",
                                                              "error after it opened: device went away")
    assert (failing.found, failing.backend, failing.reason) == (False, "", "error: backend error")
    assert (empty.found, empty.reason) == (False, "did not open (OpenCV: out device of bound (0-2): 3)")


def test_synthetic_cameras_report_their_probes(switch_env) -> None:
    switch_env(MONOROBOT_SIM_ONLY="1", MONOROBOT_FAKE_CAMERAS="2")
    probes: list[scan.SlotProbe] = []
    assert len(scan.scan_cameras(listed=2, on_probe=probes.append)) == 2
    assert [(p.index, p.found, p.backend, p.frame_size) for p in probes] == [
        (0, True, "synthetic", (640, 480)), (1, True, "synthetic", (640, 480)),
    ]


def test_scan_cameras_falls_back_to_the_frame_size(monkeypatch: pytest.MonkeyPatch) -> None:
    _use_cameras(monkeypatch, {0: {"frames": [_color(h=72, w=128)]}})
    (cam,) = scan.scan_cameras()
    assert (cam.width, cam.height, cam.fps) == (128, 72, 0.0)


def test_linux_names_slots_from_sysfs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fakes: types.SimpleNamespace,
) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(scan, "_V4L_SYSFS", tmp_path)
    (tmp_path / "video0").mkdir()
    (tmp_path / "video0" / "name").write_text("Depth Camera: Infrared\n")
    (tmp_path / "video1").mkdir()
    (tmp_path / "video1" / "name").write_text("Integrated Camera: Integrated C\n")

    assert scan.camera_name(0) == "Depth Camera: Infrared"
    assert scan.camera_name(7) == ""
    # V4L2 cut the second node's name at 32 bytes: its last, cut word is never shown.
    assert [c.name for c in scan.scan_cameras()] == ["Depth Camera: Infrared", "Integrated Camera: Integrated"]
    assert fakes.cv2.calls[0] == (0, 200)  # V4L2 on Linux

    result = runner.invoke(cli_app, ["device", "scan", "--cameras"])
    assert result.exit_code == 0, result.output
    assert "SLOT  NAME" in result.output
    assert re.search(r"\n  0 +Depth Camera: Infrared +640x480 +30 +gray, often an infrared view\n", result.output)
    assert "doesn't say which slot" not in result.output
    assert "--snapshots" not in result.output


def test_linux_cameras_with_the_same_name_suggest_snapshots(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Two identical webcams (a wrist camera and a top camera) share a name, so only a picture tells them apart."""
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(scan, "_V4L_SYSFS", tmp_path)
    for index in (0, 2):
        (tmp_path / f"video{index}").mkdir()
        (tmp_path / f"video{index}" / "name").write_text("USB 2.0 Camera: USB Camera\n")
    frames = {"size": (640, 480), "fps": 30.0, "frames": [_color()]}
    _use_cameras(monkeypatch, {0: frames, 2: frames})
    result = runner.invoke(cli_app, ["device", "scan", "--cameras"])
    assert result.exit_code == 0, result.output
    assert "Some cameras have the same name. To see which is which" in result.output
    assert "--snapshots <folder>" in result.output

    # Two nodes the system gives no name, next to a named one, are just as hard to tell apart.
    (tmp_path / "video0" / "name").unlink()
    (tmp_path / "video2" / "name").unlink()
    (tmp_path / "video1").mkdir()
    (tmp_path / "video1" / "name").write_text("Integrated Camera\n")
    _use_cameras(monkeypatch, {0: frames, 1: frames, 2: frames})
    result = runner.invoke(cli_app, ["device", "scan", "--cameras"])
    assert "Some cameras have no name. To see which is which" in result.output


def test_on_linux_each_d435i_view_that_opens_is_named_by_what_it_shows(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Linux gives the D435i a node per view. Each is named from the formats its USB descriptors give its stream,
    never from the one format OpenCV picked to open it (UYVY for the infrared view here)."""
    from tests.unit.v4l_fakes import Sysfs, layout

    sysfs = Sysfs(tmp_path / "sys").build(layout())
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(scan, "_V4L_SYSFS", sysfs.root / "class" / "video4linux")
    view = {"size": (640, 480), "fps": 30.0}
    _use_cameras(monkeypatch, {
        0: {**view, "fourcc": "YUYV", "frames": [_color()]},          # the laptop's own camera
        2: {**view, "fourcc": "Z16 ", "frames": [_gray()]},           # the D435i's depth
        4: {**view, "fourcc": "UYVY", "frames": [_gray()]},           # its infrared
        6: {**view, "fourcc": "YUYV", "frames": [_color()]},          # its color
    })
    probes: list[scan.SlotProbe] = []
    found = scan.scan_cameras(listed=7, on_probe=probes.append)
    assert [(c.index, c.name, c.picture) for c in found] == [
        (0, "HP HD Camera", "color"), (2, "Intel RealSense D435i \u00b7 depth", "gray"),
        (4, "Intel RealSense D435i \u00b7 infrared", "gray"), (6, "Intel RealSense D435i \u00b7 color", "color"),
    ]
    assert {p.index: p.pixel_format for p in probes if p.found} == {0: "YUYV", 2: "Z16", 4: "UYVY", 6: "YUYV"}
    assert scan.camera_name(3) == "Intel RealSense Depth"             # a metadata node: never a cut-off name


def test_on_linux_the_scan_probes_every_video_node_there_is(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Each camera takes two nodes on Linux and a D435i six, so a capture node can be above video10."""
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(scan, "_V4L_SYSFS", tmp_path)
    for n in (0, 1, 8, 9, 10, 11, 12, 13):
        (tmp_path / f"video{n}").mkdir()
    view = {"size": (640, 480), "fps": 30.0, "fourcc": "YUYV", "frames": [_color()]}
    cv2 = _use_cameras(monkeypatch, {0: view, 12: view})
    found = scan.scan_cameras()
    assert [c.index for c in found] == [0, 12]
    assert sorted({call[0] for call in cv2.calls}) == [0, 1, 8, 9, 10, 11, 12, 13]


def test_off_linux_the_pixel_format_decides_nothing(fakes: types.SimpleNamespace, monkeypatch) -> None:
    """macOS's pixel formats are not Linux's."""
    _use_cameras(monkeypatch, {0: {"size": (640, 480), "fps": 30.0, "fourcc": "Z16 ", "frames": [_gray()]}})
    probes: list[scan.SlotProbe] = []
    assert [c.index for c in scan.scan_cameras(on_probe=probes.append)] == [0]
    assert probes[0].pixel_format == ""


def test_camera_names_are_not_guessed_on_macos(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(scan, "_V4L_SYSFS", tmp_path)
    (tmp_path / "video0").mkdir()
    (tmp_path / "video0" / "name").write_text("Some Camera\n")
    assert scan.camera_name(0) == ""


def test_native_stderr_is_hidden_only_while_probing_and_kept_for_the_reason(
    capfd: pytest.CaptureFixture[str],
) -> None:
    lines: list[str] = []
    with scan._native_stderr_captured(lines):
        os.write(2, b"OpenCV: out device of bound (0-1): 7\n")
        os.write(2, b"2026-10-26 10:00:00.000 python[1:2] OpenCV: device busy\n")
    os.write(2, b"after\n")
    assert capfd.readouterr().err == "after\n"
    assert scan._opencv_says(lines) == "OpenCV: out device of bound (0-1): 7; OpenCV: device busy"
    assert scan._opencv_says(["unrelated"]) == ""


def test_scan_prints_cameras_microphones_speakers_and_add_commands() -> None:
    result = runner.invoke(cli_app, ["device", "scan"])
    assert result.exit_code == 0, result.output
    out = result.output
    assert "  SLOT  RESOLUTION  FPS  PICTURE\n" in out
    assert "  0     640x480     30   gray, often an infrared view\n" in out
    assert "  1     1920x1080   30   color\n" in out
    assert "macOS doesn't say which slot is which camera" in out
    assert "--snapshots <folder>" in out
    assert "  0      Built-in Microphone (default)  1         48000 Hz\n" in out
    assert "  2      USB Headset                    1         44100 Hz\n" in out
    assert "  1      Built-in Output (default)  2         48000 Hz\n" in out
    assert ADD_COMMAND.findall(out) == [
        "monorobot device add camera camera_0 --device-index 0",
        "monorobot device add camera camera_1 --device-index 1",
        "monorobot device add microphone microphone_0 --device-index 0 --sample-rate 48000",
        "monorobot device add microphone microphone_2 --device-index 2 --sample-rate 44100",
        "monorobot device add speaker speaker_1 --device-index 1 --sample-rate 48000",
        "monorobot device add speaker speaker_2 --device-index 2 --sample-rate 44100",
    ]
    assert "Leave out `--device-index` to use the system default" in out


def test_printed_add_commands_work(project: Path) -> None:
    from monorobot.sdk.app_config import AppConfig

    out = runner.invoke(cli_app, ["device", "scan"]).output
    commands = ADD_COMMAND.findall(out)
    assert len(commands) == 6
    for command in commands:
        argv = shlex.split(command)
        assert argv[0] == "monorobot"
        result = runner.invoke(cli_app, argv[1:])
        assert result.exit_code == 0, (command, result.output)
    devices = {d.name: d for d in AppConfig.load(project / "robot.yaml").devices}
    tables = dict(re.findall(r"^(Microphones|Speakers)\n((?:  .*\n)+)", out, re.M))
    for command in commands:
        argv = shlex.split(command)
        kind, name, index = argv[3], argv[4], int(argv[argv.index("--device-index") + 1])
        assert devices[name].type == f"monorobot.devices.{kind}.usb.USB{kind.capitalize()}"
        assert devices[name].kwargs["device_index"] == index
        if kind != "camera":
            shown = re.search(rf"^  {index} .* (\d+) Hz$", tables[f"{kind.capitalize()}s"], re.M)
            assert shown and devices[name].kwargs["sample_rate"] == int(shown.group(1))


def test_audio_rates_match_discover(monkeypatch: pytest.MonkeyPatch) -> None:
    from monorobot.devices.microphone.usb import USBMicrophone
    from monorobot.devices.speaker.usb import USBSpeaker

    devices = [
        {"name": "Aggregate", "max_input_channels": 2, "max_output_channels": 2, "default_samplerate": 47999.7},
        {"name": "Pro Interface", "max_input_channels": 2, "max_output_channels": 2, "default_samplerate": 96000.0},
        {"name": "Odd One", "max_input_channels": 1, "max_output_channels": 1, "default_samplerate": 16200.0},
        {"name": "Unknown", "max_input_channels": 1, "max_output_channels": 1, "default_samplerate": 0},
    ]
    monkeypatch.setitem(sys.modules, "sounddevice", _fake_sd(devices))
    microphones, speakers = scan.scan_audio()
    assert [d.sample_rate for d in microphones] == [48000, 96000, 16000, 0]
    assert [d.sample_rate for d in speakers] == [48000, 96000, 16200, 0]
    assert [m.sample_rate for m in USBMicrophone.discover()][:3] == [d.sample_rate for d in microphones][:3]
    assert [s.sample_rate for s in USBSpeaker.discover()][:3] == [d.sample_rate for d in speakers][:3]

    out = runner.invoke(cli_app, ["device", "scan", "--audio"]).output
    assert "  monorobot device add microphone microphone_0 --device-index 0 --sample-rate 48000 " in out
    assert re.search(r"^  monorobot device add speaker speaker_3 --device-index 3 +Unknown$", out, re.M)


def test_snapshots_save_one_picture_per_camera(tmp_path: Path) -> None:
    folder = tmp_path / "pictures" / "today"
    result = runner.invoke(cli_app, ["device", "scan", "--cameras", "--snapshots", str(folder)])
    assert result.exit_code == 0, result.output
    assert sorted(p.name for p in folder.iterdir()) == ["camera-0.png", "camera-1.png"]
    assert (folder / "camera-0.png").read_bytes().startswith(b"\x89PNG")
    assert "Pictures" in result.output
    assert re.search(r"slot 0 +\S*camera-0\.png", result.output)
    assert re.search(r"slot 1 +\S*camera-1\.png", result.output)
    assert "doesn't say which slot" not in result.output
    assert "Microphones" not in result.output


def test_snapshots_report_a_camera_that_sent_no_picture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cv2 = _use_cameras(monkeypatch, {0: {"size": (640, 480), "fps": 30.0}, 1: dict(_TWO_CAMERAS[1])})
    cv2.imwrite.side_effect = lambda path, frame: False
    result = runner.invoke(cli_app, ["device", "scan", "--cameras", "--snapshots", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert "slot 0  none, the camera sent no picture" in result.output
    assert "slot 1  could not save one" in result.output
    assert list(tmp_path.iterdir()) == []


def test_snapshots_folder_that_is_a_file_fails_cleanly(tmp_path: Path, fakes: types.SimpleNamespace) -> None:
    target = tmp_path / "taken"
    target.write_text("x")
    result = runner.invoke(cli_app, ["device", "scan", "--snapshots", str(target)])
    assert result.exit_code != 0
    assert "Traceback" not in result.output
    assert fakes.cv2.calls == []


def test_kind_flags_limit_the_scan(fakes: types.SimpleNamespace) -> None:
    result = runner.invoke(cli_app, ["device", "scan", "--cameras"])
    assert result.exit_code == 0, result.output
    assert "Cameras" in result.output and "Microphones" not in result.output
    fakes.sd.query_devices.assert_not_called()

    fakes.cv2.calls.clear()
    result = runner.invoke(cli_app, ["device", "scan", "--audio"])
    assert result.exit_code == 0, result.output
    assert "Microphones" in result.output and "Speakers" in result.output and "Cameras" not in result.output
    assert fakes.cv2.calls == []

    result = runner.invoke(cli_app, ["device", "scan", "--cameras", "--audio"])
    assert "Cameras" in result.output and "Speakers" in result.output


def test_missing_extras_are_skipped_with_a_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "cv2", None)  # find_spec() then reports it missing
    monkeypatch.setitem(sys.modules, "sounddevice", None)
    result = runner.invoke(cli_app, ["device", "scan"])
    assert result.exit_code == 0, result.output
    assert (
        "OpenCV is not installed, so cameras were skipped. Install it with `pip install 'monorobot[camera]'`"
    ) in result.output
    assert (
        "sounddevice is not installed, so microphones and speakers were skipped. "
        "Install it with `pip install 'monorobot[audio]'`"
    ) in result.output
    assert "Looking for cameras" not in result.output
    assert "Traceback" not in result.output
    assert "monorobot device add" not in result.output


def test_one_missing_extra_leaves_the_other_kind(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "sounddevice", None)
    result = runner.invoke(cli_app, ["device", "scan"])
    assert result.exit_code == 0, result.output
    assert "monorobot device add camera camera_0" in result.output
    assert "monorobot[audio]" in result.output


def test_audio_library_that_fails_to_load_is_skipped_without_a_pip_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(name: str) -> Any:
        raise OSError("PortAudio library not found")

    monkeypatch.setattr(scan.importlib, "import_module", broken)
    result = runner.invoke(cli_app, ["device", "scan", "--audio"])
    assert result.exit_code == 0, result.output
    assert (
        "sounddevice failed to load (PortAudio library not found), so microphones and speakers were skipped"
    ) in result.output
    assert "pip install" not in result.output


def test_audio_listing_errors_are_skipped(fakes: types.SimpleNamespace) -> None:
    fakes.sd.query_devices.side_effect = RuntimeError("Error querying device -1")
    result = runner.invoke(cli_app, ["device", "scan", "--audio"])
    assert result.exit_code == 0, result.output
    assert "could not list audio devices (Error querying device -1)" in result.output


def test_no_default_audio_device_marks_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "sounddevice", _fake_sd(_AUDIO, default=(-1, None)))
    microphones, speakers = scan.scan_audio()
    assert not any(d.is_default for d in microphones + speakers)
    assert [d.index for d in microphones] == [0, 2] and [d.index for d in speakers] == [1, 2]


def test_one_camera_needs_no_which_slot_note(monkeypatch: pytest.MonkeyPatch) -> None:
    _use_cameras(monkeypatch, {1: dict(_TWO_CAMERAS[1])})
    result = runner.invoke(cli_app, ["device", "scan", "--cameras"])
    assert result.exit_code == 0, result.output
    assert "monorobot device add camera camera_1 --device-index 1" in result.output
    assert "doesn't say which slot" not in result.output


def test_no_cameras_on_macos_hints_at_camera_permission(monkeypatch: pytest.MonkeyPatch) -> None:
    _use_cameras(monkeypatch, {})
    result = runner.invoke(cli_app, ["device", "scan", "--cameras"])
    assert result.exit_code == 0, result.output
    assert "None found." in result.output
    assert "allow it and scan again" in result.output
    assert "monorobot device add" not in result.output


def test_help_warns_that_cameras_open() -> None:
    result = runner.invoke(cli_app, ["device", "scan", "--help"])
    assert result.exit_code == 0
    text = " ".join(result.output.split())
    assert "camera light may turn on" in text
    assert "let the terminal use the camera" in text
    assert "--snapshots" in text and "--cameras" in text and "--audio" in text
    group = runner.invoke(cli_app, ["device", "--help"]).output
    assert re.findall(r"^  (\w+) ", group.split("Commands:")[1], re.M) == ["scan", "add", "list", "remove"]


@contextlib.contextmanager
def _terminal() -> Iterator[io.StringIO]:
    class Terminal(io.StringIO):
        encoding = "utf-8"

        def isatty(self) -> bool:
            return True

    out = Terminal()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        yield out


def test_no_color_keeps_a_terminal_plain(monkeypatch: pytest.MonkeyPatch) -> None:
    with _terminal() as colored:
        cli_app(["device", "scan"], standalone_mode=False)
    assert "\x1b[" in colored.getvalue()

    monkeypatch.setenv("NO_COLOR", "1")
    with _terminal() as plain:
        cli_app(["device", "scan"], standalone_mode=False)
    assert "\x1b[" not in plain.getvalue()
    assert plain.getvalue().replace("`", "") == ANSI.sub("", colored.getvalue())
    assert "  monorobot device add camera camera_0 --device-index 0\n" in plain.getvalue()

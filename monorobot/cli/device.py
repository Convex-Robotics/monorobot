"""``monorobot device``: scan for host-attached devices, and add / list / remove them in ``robot.yaml``."""

from __future__ import annotations

import os
import re
import shlex
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import typer
from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap, CommentedSeq

from monorobot.cli import ui
from monorobot.cli._project import atomic_dump_yaml, find_project_root, flow_style, round_trip_yaml, safe_load_yaml

if TYPE_CHECKING:
    from monorobot.devices.scan import AudioDevice, CameraSlot, ScanUnavailable

_KIND_TO_TYPE_PATH = {
    "camera":     "monorobot.devices.camera.usb.USBCamera",
    "microphone": "monorobot.devices.microphone.usb.USBMicrophone",
    "speaker":    "monorobot.devices.speaker.usb.USBSpeaker",
}

def _validate_device_name(name: str) -> str:
    if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
        raise typer.BadParameter(
            f"device name must be snake_case identifier (got {name!r})"
        )
    return name

def _load_robot_yaml(project: Path) -> tuple[Path, CommentedMap, YAML]:
    yaml_path = project / "robot.yaml"
    if not yaml_path.is_file():
        raise ui.fail(f"no robot.yaml in {ui.path(project)}. Run this inside an app (see `monorobot init`)")
    y = round_trip_yaml()
    data = safe_load_yaml(y, yaml_path)
    return yaml_path, data, y

def _get_devices_seq(data: CommentedMap) -> CommentedSeq:
    existing = data.get("devices")
    if existing is None:
        seq = CommentedSeq()
        data["devices"] = seq
        return seq
    if isinstance(existing, CommentedSeq):
        return existing
    if isinstance(existing, list):
        seq = CommentedSeq(existing)
        data["devices"] = seq
        return seq
    raise ui.fail(
        f"`devices:` in robot.yaml must be a list (found a {type(existing).__name__}). "
        "Fix it by hand, nothing was changed"
    )

def _add_device(project: Path, name: str, type_path: str, kwargs: dict) -> None:
    yaml_path, data, y = _load_robot_yaml(project)
    devices = _get_devices_seq(data)
    for entry in devices:
        if isinstance(entry, Mapping) and entry.get("name") == name:
            raise ui.fail(f"{yaml_path.name} already has a device named {name}")

    entry = CommentedMap()
    entry["name"] = name
    entry["type"] = type_path
    entry["kwargs"] = CommentedMap(kwargs)
    devices.append(entry)

    atomic_dump_yaml(y, data, yaml_path)
    ui.success(f"Added {name} to {yaml_path.relative_to(project)}")
    ui.fields([("type", type_path)])
    ui.blank()
    ui.say(f'Read it in loop() with `self.robot.devices["{name}"]`.')

def _parse_resolution(text: str) -> list[int]:
    parts = text.lower().split("x")
    if len(parts) != 2:
        raise typer.BadParameter("resolution must be WxH (e.g. 640x480)")
    try:
        w, h = int(parts[0]), int(parts[1])
    except ValueError as exc:
        raise typer.BadParameter("resolution must be WxH with integer values") from exc
    if w <= 0 or h <= 0:
        raise typer.BadParameter("resolution values must be positive")
    return [w, h]

_PICTURES = {
    "color": "color",
    "gray": "gray, often an infrared view",
    "dark": "too dark to tell",
    "blank": "blank",
    "": "none",
}

def _add_command(kind: str, index: int, *options: str) -> str:
    return shlex.join(
        ["monorobot", "device", "add", kind, f"{kind}_{index}", "--device-index", str(index), *options]
    )

def _audio_add_command(kind: str, dev: AudioDevice) -> str:
    # The device's own rate: an ALSA hw device on Linux cannot convert to the add command's default.
    return _add_command(kind, dev.index, *(("--sample-rate", str(dev.sample_rate)) if dev.sample_rate else ()))

_SERVER_OPTION = {"microphone": "--pulse-source", "speaker": "--pulse-sink"}

def _server_add_command(kind: str, n: int, dev: AudioDevice) -> str:
    """The sound server converts rates, so its devices take the add command's default rate."""
    return shlex.join(["monorobot", "device", "add", kind, f"{kind}_{n}", _SERVER_OPTION[kind], dev.server_name])

def _why_cameras_look_alike(cameras: list[CameraSlot]) -> str:
    """Why the table can't tell these cameras apart, or ``""`` when it can."""
    names = [cam.name for cam in cameras]
    if len(set(names)) == len(names):
        return ""
    if not any(names):
        return f"{'macOS' if sys.platform == 'darwin' else 'This computer'} doesn't say which slot is which camera"
    given = [name for name in names if name]
    return "Some cameras have the same name" if len(set(given)) < len(given) else "Some cameras have no name"

def _over_ssh() -> bool:
    return any(os.environ.get(name) for name in ("SSH_CONNECTION", "SSH_CLIENT", "SSH_TTY"))

def _skipped(what: str, exc: ScanUnavailable) -> None:
    from monorobot.install_hints import scan_hint

    hint = f". {scan_hint(exc.extra)}" if exc.extra else ""
    ui.warn(f"{exc.reason}, so {what} were skipped{hint}")

def _show_cameras(snapshot_dir: Path | None) -> bool:
    """Scan and print the cameras; False when the scan was skipped."""
    from monorobot.devices.scan import ScanUnavailable, scan_cameras

    try:
        found = scan_cameras(snapshot_dir, log=ui.step)
    except ScanUnavailable as exc:
        _skipped("cameras", exc)
        return False
    ui.heading("Cameras")
    if not found:
        ui.say("  None found.")
        if sys.platform == "darwin":
            ui.say(
                "  If macOS asked to let your terminal use the camera, allow it and scan again "
                "(System Settings > Privacy & Security > Camera)."
            )
        elif sys.platform.startswith("linux") and _over_ssh():
            # Over SSH the account is not the one at the screen, so udev's uaccess does not open the camera for it.
            ui.say(
                "  Over SSH, cameras open only for the video group. Add your account with "
                "`sudo usermod -aG video $USER`, then log in again."
            )
        return True
    named = any(cam.name for cam in found)
    ui.table(
        ("SLOT", *(("NAME",) if named else ()), "RESOLUTION", "FPS", "PICTURE"),
        [
            (
                str(cam.index),
                *((ui.clean(cam.name),) if named else ()),
                f"{cam.width}x{cam.height}" if cam.width and cam.height else "-",
                f"{round(cam.fps, 2):g}" if cam.fps > 0 else "-",
                _PICTURES[cam.picture],
            )
            for cam in found
        ],
        indent=2,
    )
    if snapshot_dir is not None:
        ui.blank()
        ui.heading("Pictures")
        ui.fields([
            (
                f"slot {cam.index}",
                ui.path(cam.snapshot) if cam.snapshot
                else "could not save one" if cam.picture else "none, the camera sent no picture",
            )
            for cam in found
        ])
    elif lead := _why_cameras_look_alike(found):
        ui.blank()
        ui.say(
            f"{lead}. To see which is which, save a picture from each one "
            "with `monorobot device scan --cameras --snapshots <folder>`."
        )
    ui.commands("Add a camera with", [(_add_command("camera", cam.index), ui.clean(cam.name)) for cam in found])
    return True

def _show_audio_devices(title: str, kind: str, devices: list[AudioDevice]) -> None:
    """On Linux the sound server's devices have no index of their own: all open on PortAudio's ``pulse`` device."""
    through_server = any(dev.server_name for dev in devices)
    ui.heading(f"{title} (through the sound server)" if through_server else title)
    if not devices:
        ui.say("  None found.")
        return
    noted = any(dev.note for dev in devices)
    ui.table(
        (*(() if through_server else ("INDEX",)), "NAME", "CHANNELS", "SAMPLE RATE", *(("NOTE",) if noted else ())),
        [
            (
                *(() if through_server else (str(dev.index),)),
                ui.clean(dev.name) + (" (default)" if dev.is_default else ""),
                str(dev.channels),
                f"{dev.sample_rate} Hz" if dev.sample_rate else "-",
                *((dev.note,) if noted else ()),
            )
            for dev in devices
        ],
        indent=2,
    )
    ui.commands(f"Add a {kind} with", [
        (_server_add_command(kind, n, dev) if dev.server_name else _audio_add_command(kind, dev), ui.clean(dev.name))
        for n, dev in enumerate(devices, 1)
    ])

def register(app: typer.Typer) -> None:
    device_app = typer.Typer(
        name="device",
        help="Find, add, list and remove cameras, microphones and speakers.",
        cls=ui.listed_in_order("scan", "add", "list", "remove"),
        no_args_is_help=True,
    )

    @device_app.command("scan")
    def scan_cmd(
        cameras: bool = typer.Option(False, "--cameras", help="Look only for cameras"),
        audio: bool = typer.Option(False, "--audio", help="Look only for microphones and speakers"),
        snapshots: Path | None = typer.Option(
            None, "--snapshots", metavar="FOLDER", file_okay=False,
            help="Save a picture from each camera to FOLDER as camera-<slot>.png, to see which slot is which",
        ),
    ) -> None:
        """List the cameras, microphones and speakers on this computer.

        Shows the `monorobot device add` command for each one. Looking for cameras opens
        each one briefly, so a camera light may turn on, and your computer may ask you to
        let the terminal use the camera.
        """
        want_cameras = cameras or snapshots is not None or not audio
        want_audio = audio or not cameras
        if snapshots is not None:
            try:
                snapshots.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                raise ui.fail(f"could not create {ui.path(snapshots)}: {exc.strerror or exc}") from exc

        shown = want_cameras and _show_cameras(snapshots)
        audio_shown = through_server = False
        if want_audio:
            from monorobot.devices.scan import ScanUnavailable, scan_audio

            try:
                microphones, speakers = scan_audio()
            except ScanUnavailable as exc:
                _skipped("microphones and speakers", exc)
            else:
                for title, kind, devices in (("Microphones", "microphone", microphones),
                                             ("Speakers", "speaker", speakers)):
                    if shown:
                        ui.blank()
                    _show_audio_devices(title, kind, devices)
                    shown = audio_shown = True
                    through_server = through_server or any(dev.server_name for dev in devices)
        if shown:
            ui.blank()
            if through_server:
                ui.say("Leave out `--pulse-source` or `--pulse-sink` to use the system default microphone or speaker.")
            elif audio_shown:
                ui.say("Leave out `--device-index` to use the system default microphone or speaker.")
            ui.say("Slot and index numbers can change when you plug devices in or out, so scan again after you do.")
    add_app = typer.Typer(
        name="add",
        help="Add a camera, microphone or speaker to robot.yaml.",
        no_args_is_help=True,
    )

    @add_app.command("camera")
    def add_camera(
        name: str = typer.Argument(..., help="Device name (e.g. wrist_cam)"),
        device_index: int = typer.Option(0, "--device-index", "-i", help="OS camera index"),
        resolution: str = typer.Option("640x480", "--resolution", "-r", help="WxH, e.g. 640x480"),
        fps: int = typer.Option(30, "--fps", help="Target framerate"),
    ) -> None:
        """Add a USB camera."""
        if fps <= 0:
            raise typer.BadParameter("fps must be positive")
        _add_device(
            find_project_root(), _validate_device_name(name), _KIND_TO_TYPE_PATH["camera"],
            {
                "device_index": device_index,
                "resolution": flow_style(_parse_resolution(resolution)),
                "fps": fps,
            },
        )

    @add_app.command("microphone")
    def add_microphone(
        name: str = typer.Argument(..., help="Device name (e.g. room_mic)"),
        device_index: int | None = typer.Option(
            None, "--device-index", "-i", help="OS microphone index (default: the system's default microphone)",
        ),
        pulse_source: str | None = typer.Option(
            None, "--pulse-source", metavar="NAME",
            help="On Linux, the sound server's source, as `monorobot device scan` names it",
        ),
        sample_rate: int = typer.Option(16000, "--sample-rate", "-s", help="Hz"),
        channels: int = typer.Option(1, "--channels", "-c", help="1=mono, 2=stereo"),
    ) -> None:
        """Add a USB microphone."""
        if sample_rate <= 0:
            raise typer.BadParameter("sample_rate must be positive")
        if channels not in (1, 2):
            raise typer.BadParameter("channels must be 1 (mono) or 2 (stereo)")
        if device_index is not None and pulse_source is not None:
            raise ui.fail("name the microphone by --device-index or --pulse-source, not both")
        _add_device(
            find_project_root(), _validate_device_name(name), _KIND_TO_TYPE_PATH["microphone"],
            {
                **({"device_index": device_index} if device_index is not None else {}),
                **({"pulse_source": pulse_source} if pulse_source is not None else {}),
                "sample_rate": sample_rate,
                "channels": channels,
            },
        )

    @add_app.command("speaker")
    def add_speaker(
        name: str = typer.Argument(..., help="Device name (e.g. headphones)"),
        device_index: int | None = typer.Option(
            None, "--device-index", "-i", help="OS speaker index (default: the system's default speaker)",
        ),
        pulse_sink: str | None = typer.Option(
            None, "--pulse-sink", metavar="NAME",
            help="On Linux, the sound server's sink, as `monorobot device scan` names it",
        ),
        sample_rate: int = typer.Option(44100, "--sample-rate", "-s", help="Hz"),
    ) -> None:
        """Add a USB speaker."""
        if sample_rate <= 0:
            raise typer.BadParameter("sample_rate must be positive")
        if device_index is not None and pulse_sink is not None:
            raise ui.fail("name the speaker by --device-index or --pulse-sink, not both")
        _add_device(
            find_project_root(), _validate_device_name(name), _KIND_TO_TYPE_PATH["speaker"],
            {
                **({"device_index": device_index} if device_index is not None else {}),
                **({"pulse_sink": pulse_sink} if pulse_sink is not None else {}),
                "sample_rate": sample_rate,
            },
        )

    device_app.add_typer(add_app)

    @device_app.command("list")
    def list_cmd() -> None:
        """List the devices in robot.yaml."""
        _, data, _ = _load_robot_yaml(find_project_root())
        devices = _get_devices_seq(data)
        if not devices:
            ui.say("No devices yet. Add one with `monorobot device add camera <name>`.")
            return
        rows = []
        for entry in devices:
            if not isinstance(entry, Mapping):
                continue
            type_path = str(entry.get("type", ""))
            kind = next((k for k, v in _KIND_TO_TYPE_PATH.items() if v == type_path), "custom")
            rows.append((str(entry.get("name", "")), kind, type_path))
        ui.table(("NAME", "KIND", "TYPE"), rows)

    @device_app.command("remove")
    def remove_cmd(
        name: str = typer.Argument(..., help="Name of the device to remove"),
    ) -> None:
        """Remove a device from robot.yaml."""
        yaml_path, data, y = _load_robot_yaml(find_project_root())
        devices = _get_devices_seq(data)
        for i, entry in enumerate(devices):
            if isinstance(entry, Mapping) and entry.get("name") == name:
                del devices[i]
                if not devices:
                    devices.fa.set_flow_style()  # an empty block list isn't valid YAML; write `[]`
                atomic_dump_yaml(y, data, yaml_path)
                ui.success(f"Removed {name} from {yaml_path.name}")
                return
        raise ui.fail(f"{yaml_path.name} has no device named {name}")

    app.add_typer(device_app)

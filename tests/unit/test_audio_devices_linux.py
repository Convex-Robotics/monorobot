"""Microphones and speakers on Linux: the sound server's devices first, a raw ALSA device only without one.

PortAudio's list is made from ``/proc/asound`` files and the sound server's answer is ``pactl -f json`` output, both
in ``fixtures/audio/linux/``. The ``pactl`` answers are modeled on Ubuntu 22.04's PulseAudio 15.99.
"""

from __future__ import annotations

import importlib.machinery
import json
import os
import re
import shlex
import sys
import types
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from typer.testing import CliRunner

from monorobot.cli.init import init_project
from monorobot.cli.main import app as cli_app
from monorobot.devices import scan, sound_server
from monorobot.devices.microphone.usb import USBMicrophone
from monorobot.devices.speaker.usb import USBSpeaker

pytestmark = pytest.mark.unit

runner = CliRunner()
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "audio" / "linux"
LAPTOP = "pci-0000_00_1f.3-platform-skl_hda_dsp_generic"
USB_MIC = "alsa_input.usb-C-Media_Electronics_Inc._USB_PnP_Sound_Device-00.mono-fallback"
USB_SPEAKER = "alsa_output.usb-Jieli_Technology_UACDemoV1.0_1120022604030002-00.analog-stereo"
ADD_COMMAND = re.compile(r"monorobot device add \S+ \S+(?: --[a-z-]+ \S+)*")


# Channels and default rate per PCM, as PortAudio reports them for these cards' hw devices.
_PCM_SHAPE = {
    "HDA Analog": (2, 2, 48000.0), "HDA Digital": (2, 2, 48000.0), "HDMI": (0, 8, 48000.0),
    "DMIC": (4, 0, 48000.0), "USB PnP Sound Device": (1, 0, 44100.0), "UACDemoV1.0": (0, 2, 48000.0),
}
# The ALSA configuration's own PCMs, which PortAudio lists after the cards' hw devices, as (out, in). Each
# reaches card 0 or the sound server, never a card of its own name.
_VIRTUAL = {"sysdefault": (2, 2), "front": (2, 0), "surround40": (4, 0), "surround51": (6, 0), "dmix": (2, 0)}


def _cards() -> dict[int, str]:
    text = (FIXTURES / "asound-cards").read_text()
    return {int(m.group(1)): m.group(2).strip() for m in re.finditer(r"^\s*(\d+) \[[^\]]*\]: \S+ - (.+)$", text, re.M)}


def portaudio_list(*, server: bool) -> list[dict[str, Any]]:
    """``sounddevice.query_devices()`` on that machine.

    PortAudio names each PCM ``<card>: <pcm> (hw:C,D)``, with ``-`` for an empty PCM name, and lists ``pulse``
    only when a sound server answers.
    """
    cards = _cards()
    devices: list[dict[str, Any]] = []
    for line in (FIXTURES / "asound-pcm").read_text().splitlines():
        head, name, *streams = line.split(" : ")
        card, device = (int(n) for n in head.split(":", 1)[0].split("-"))
        pcm_id = head.split(": ", 1)[1].removesuffix(" (*)")
        key = next(k for k in _PCM_SHAPE if pcm_id.startswith(k) or cards[card] == k)
        ins, outs, rate = _PCM_SHAPE[key]
        devices.append({
            "name": f"{cards[card]}: {name.strip() or '-'} (hw:{card},{device})",
            "max_input_channels": ins if any("capture" in s for s in streams) else 0,
            "max_output_channels": outs if any("playback" in s for s in streams) else 0,
            "default_samplerate": rate,
        })
    for name, (outs, ins) in _VIRTUAL.items():
        devices.append({"name": name, "max_input_channels": ins, "max_output_channels": outs,
                        "default_samplerate": 44100.0})
    if server:
        devices.append({"name": "pulse", "max_input_channels": 32, "max_output_channels": 32,
                        "default_samplerate": 44100.0})
    devices.append({"name": "default", "max_input_channels": 32, "max_output_channels": 32,
                    "default_samplerate": 44100.0})
    return devices


class FakeSounddevice(types.ModuleType):
    """``sounddevice`` over that list. It records what each check and stream asks for and opens nothing."""

    def __init__(self, devices: list[dict[str, Any]]) -> None:
        super().__init__("sounddevice")
        self.__spec__ = importlib.machinery.ModuleSpec("sounddevice", loader=None)
        self.devices = devices
        self.query_devices = MagicMock(return_value=devices)
        default = next(i for i, d in enumerate(devices) if d["name"] == "default")
        self.default = types.SimpleNamespace(device=[default, default])
        self.opened: list[tuple[str, Any, str | None, str | None]] = []

    def _open(self, what: str, device: Any) -> None:
        self.opened.append((what, device, os.environ.get("PULSE_SOURCE"), os.environ.get("PULSE_SINK")))

    def check_input_settings(self, *, device: Any = None, **_: Any) -> None:
        self._open("check_input", device)

    def check_output_settings(self, *, device: Any = None, **_: Any) -> None:
        self._open("check_output", device)

    def rec(self, frames: int, *, channels: int, device: Any = None, **_: Any) -> np.ndarray:
        self._open("rec", device)
        return np.zeros((frames, channels), dtype=np.float32)

    def play(self, _samples: Any, *, device: Any = None, **_: Any) -> None:
        self._open("play", device)

    def wait(self) -> None:
        pass

    def stop(self) -> None:
        pass


def fake_pactl(*, answers: bool = True) -> Any:
    files = {("info",): "pactl-info.json", ("list", "sources"): "pactl-sources.json",
             ("list", "sinks"): "pactl-sinks.json"}

    def run(args: list[str]) -> str | None:
        assert args[:2] == ["-f", "json"], args
        return (FIXTURES / files[tuple(args[2:])]).read_text() if answers else None

    return run


@pytest.fixture
def linux(monkeypatch: pytest.MonkeyPatch, switch_env) -> Any:
    switch_env(MONOROBOT_SIM_ONLY=None)
    monkeypatch.setattr(sys, "platform", "linux")
    for name in ("PULSE_SOURCE", "PULSE_SINK"):
        monkeypatch.setenv(name, "x")
        monkeypatch.delenv(name)              # unset now, and unset again after the test whatever a device set
    monkeypatch.setattr(sound_server, "_only_thread", lambda: True)    # the process a device opens in, alone

    def use(*, server: bool) -> FakeSounddevice:
        sd = FakeSounddevice(portaudio_list(server=server))
        monkeypatch.setitem(sys.modules, "sounddevice", sd)
        monkeypatch.setattr(sound_server, "_pactl", fake_pactl(answers=server))
        return sd

    return use


def test_the_sound_server_lists_its_sources_and_sinks_without_the_monitors() -> None:
    found = sound_server.read_server(run=fake_pactl())
    assert found is not None
    sources, sinks = found
    assert [s.description for s in sources] == [
        "Headphones Stereo Microphone", "Digital Microphone", "USB PnP Sound Device Mono",
    ]
    assert [s.description for s in sinks] == [
        "Speaker + Headphones", "HDMI / DisplayPort 3 Output", "UACDemoV1.0 Analog Stereo",
    ]
    usb_mic = sources[2]
    assert (usb_mic.name, usb_mic.channels, usb_mic.sample_rate, usb_mic.card) == (USB_MIC, 1, 44100, "1")
    assert [s.is_default for s in sources] == [False, True, False]
    assert [s.is_default for s in sinks] == [True, False, False]
    assert sinks[2].name == USB_SPEAKER


@pytest.mark.parametrize("answer", [None, "", "not json", "{}", '[{"name": 3}]', '{"default_sink_name": 1}'])
def test_no_sound_server_or_an_answer_it_cant_read_is_none(answer: str | None) -> None:
    assert sound_server.read_server(run=lambda _args: answer) is None


def test_pactl_runs_with_this_computers_session_and_plain_words(monkeypatch: pytest.MonkeyPatch) -> None:
    """``pactl`` reaches the server through ``XDG_RUNTIME_DIR`` or ``PULSE_SERVER``."""
    seen: dict[str, Any] = {}

    def run(argv: list[str], *, env: dict[str, str], timeout: float) -> Any:
        seen.update(argv=argv, env=env, timeout=timeout)
        return types.SimpleNamespace(returncode=0, stdout="{}", stderr="")

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(sound_server.os, "access", lambda path, _mode: path == sound_server.PACTL)
    monkeypatch.setattr(sound_server.shutil, "which", lambda name: f"/home/you/bin/{name}")
    monkeypatch.setattr(sound_server.proc, "run", run)
    monkeypatch.setenv("XDG_RUNTIME_DIR", "/run/user/1000")
    monkeypatch.setenv("GH_TOKEN", "gho_" + "a" * 36)
    assert sound_server._pactl(["-f", "json", "info"]) == "{}"
    assert seen["argv"] == ["/usr/bin/pactl", "-f", "json", "info"]          # the system's, before the PATH's
    assert seen["env"]["XDG_RUNTIME_DIR"] == "/run/user/1000" and "GH_TOKEN" not in seen["env"]
    assert (seen["env"]["LC_ALL"], seen["timeout"]) == ("C", sound_server.PACTL_TIMEOUT_S)
    monkeypatch.setattr(sound_server.os, "access", lambda _path, _mode: False)
    assert sound_server._pactl(["-f", "json", "info"]) == "{}"
    assert seen["argv"][0] == "/home/you/bin/pactl"                          # none there: the PATH's
    monkeypatch.setattr(sound_server.shutil, "which", lambda _name: None)
    assert sound_server._pactl(["-f", "json", "info"]) is None


def test_a_device_whose_name_could_mislead_a_copied_command_is_left_out() -> None:
    """The names go into commands people copy. PulseAudio never makes one with a space or a control character."""
    sources = json.loads((FIXTURES / "pactl-sources.json").read_text())
    sources[-1]["name"] = "alsa_input.usb-Evil\x1b]0;title\x07-00.mono-fallback"
    sources[-2]["name"] = "alsa_input.with space"

    def run(args: list[str]) -> str | None:
        if args[2:] == ["list", "sources"]:
            return json.dumps(sources)
        return fake_pactl()(args)

    found = sound_server.read_server(run=run)
    assert found is not None
    assert [s.description for s in found[0]] == ["Headphones Stereo Microphone"]


def test_with_a_sound_server_the_list_is_its_devices_each_through_portaudios_pulse_device(linux: Any) -> None:
    sd = linux(server=True)
    microphones, speakers = scan.scan_audio()
    pulse = next(i for i, d in enumerate(sd.devices) if d["name"] == "pulse")
    assert [(m.name, m.server_name) for m in microphones] == [
        ("Headphones Stereo Microphone", f"alsa_input.{LAPTOP}.HiFi__hw_sofhdadsp__source"),
        ("Digital Microphone", f"alsa_input.{LAPTOP}.HiFi__hw_sofhdadsp_6__source"),
        ("USB PnP Sound Device Mono", USB_MIC),
    ]
    assert [s.name for s in speakers] == ["Speaker + Headphones", "HDMI / DisplayPort 3 Output",
                                          "UACDemoV1.0 Analog Stereo"]
    assert {d.index for d in (*microphones, *speakers)} == {pulse}
    assert [m.is_default for m in microphones] == [False, True, False]
    assert (microphones[2].channels, microphones[2].sample_rate, microphones[2].note) == (1, 44100, "")
    names = [d.name for d in (*microphones, *speakers)]
    assert sum("USB PnP Sound Device" in n for n in names) == 1 and sum("UACDemoV1.0" in n for n in names) == 1
    assert not any("(hw:" in n or n in ("pulse", "default", *_VIRTUAL) for n in names)


def test_without_a_sound_server_each_cards_raw_devices_are_listed_once_and_may_be_busy(linux: Any) -> None:
    """On a robot computer reached over SSH, no sound server answers."""
    linux(server=False)
    microphones, speakers = scan.scan_audio()
    assert [m.name for m in microphones] == [
        "sof-hda-dsp: - (hw:0,0)", "sof-hda-dsp: - (hw:0,1)", "sof-hda-dsp: - (hw:0,6)", "sof-hda-dsp: - (hw:0,7)",
        "USB PnP Sound Device: USB Audio (hw:1,0)",
    ]
    assert [s.name for s in speakers] == [
        "sof-hda-dsp: - (hw:0,0)", "sof-hda-dsp: - (hw:0,1)", "sof-hda-dsp: - (hw:0,3)", "sof-hda-dsp: - (hw:0,4)",
        "sof-hda-dsp: - (hw:0,5)", "UACDemoV1.0: USB Audio (hw:2,0)",
    ]
    assert all(d.note == scan.MAY_BE_BUSY and d.server_name == "" for d in (*microphones, *speakers))
    assert (microphones[-1].sample_rate, speakers[-1].sample_rate) == (44100, 48000)


def test_a_sound_server_without_portaudios_pulse_device_lists_the_raw_devices(linux: Any, monkeypatch) -> None:
    """Without the ALSA pulse plugin (libasound2-plugins), the server's devices cannot be opened."""
    sd = linux(server=True)
    sd.devices[:] = [d for d in sd.devices if d["name"] != "pulse"]
    sd.default.device = [len(sd.devices) - 1] * 2
    microphones, _ = scan.scan_audio()
    assert all("(hw:" in m.name for m in microphones)


def test_macos_keeps_its_list(monkeypatch: pytest.MonkeyPatch, linux: Any) -> None:
    linux(server=True)
    monkeypatch.setattr(sys, "platform", "darwin")
    microphones, _ = scan.scan_audio()
    assert "sysdefault" in [m.name for m in microphones]


def test_the_scan_says_it_opens_each_alsa_device_for_a_moment() -> None:
    doc = " ".join((scan.__doc__ or "").split())
    assert "opens nothing" not in doc
    assert "opens each ALSA device for a moment" in doc


def test_a_microphone_on_the_sound_server_records_through_pulse_with_its_source_named(linux: Any) -> None:
    sd = linux(server=True)
    pulse = next(i for i, d in enumerate(sd.devices) if d["name"] == "pulse")
    mic = USBMicrophone(pulse_source=USB_MIC, sample_rate=16000)
    assert mic.connect()
    chunk = mic.get_chunk(32000)                                 # 2 s at 16 kHz
    assert chunk.shape == (32000,)
    assert sd.opened == [("check_input", pulse, USB_MIC, None), ("rec", pulse, USB_MIC, None)]
    assert os.environ["PULSE_SOURCE"] == USB_MIC
    assert mic.get_metadata()["pulse_source"] == USB_MIC


def test_a_speaker_on_the_sound_server_plays_through_pulse_with_its_sink_named(linux: Any) -> None:
    sd = linux(server=True)
    pulse = next(i for i, d in enumerate(sd.devices) if d["name"] == "pulse")
    speaker = USBSpeaker(pulse_sink=USB_SPEAKER, sample_rate=48000)
    assert speaker.connect()
    speaker.play(np.zeros(96000, dtype=np.float32))              # 2 s at 48 kHz
    assert sd.opened == [("check_output", pulse, None, USB_SPEAKER), ("play", pulse, None, USB_SPEAKER)]
    assert os.environ["PULSE_SINK"] == USB_SPEAKER
    assert speaker.get_metadata()["pulse_sink"] == USB_SPEAKER


def test_the_environment_is_never_changed_under_another_thread(
    linux: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    """glibc's setenv races a getenv in another thread."""
    sd = linux(server=True)
    monkeypatch.setattr(sound_server, "_only_thread", lambda: False)
    assert not USBMicrophone(pulse_source=USB_MIC).connect()
    assert "PULSE_SOURCE" not in os.environ and sd.opened == []
    assert "isolate: true" in caplog.text
    monkeypatch.setenv("PULSE_SOURCE", USB_MIC)
    assert USBMicrophone(pulse_source=USB_MIC).connect()
    other = f"alsa_input.{LAPTOP}.HiFi__hw_sofhdadsp_6__source"
    assert not USBMicrophone(pulse_source=other).connect()
    assert "one per process" in caplog.text and os.environ["PULSE_SOURCE"] == USB_MIC


def test_a_device_process_starts_with_its_source_or_sink_named() -> None:
    from monorobot.hal.device_supervisor import DeviceSupervisor

    def env_of(kwargs: dict[str, Any]) -> dict[str, str]:
        supervisor = DeviceSupervisor(device_name="mic", device_module="monorobot.devices.microphone.usb",
                                      device_class="USBMicrophone", device_kwargs=kwargs)
        return supervisor._build_env()

    assert env_of({"pulse_source": USB_MIC})["PULSE_SOURCE"] == USB_MIC
    assert env_of({"pulse_sink": USB_SPEAKER})["PULSE_SINK"] == USB_SPEAKER
    assert sound_server.process_env({"device_index": 3}) == {}
    plain = env_of({"device_index": 3})
    assert plain.get("PULSE_SOURCE") == os.environ.get("PULSE_SOURCE")


def test_a_source_or_sink_this_computer_doesnt_have_is_refused_at_connect(
    linux: Any, caplog: pytest.LogCaptureFixture,
) -> None:
    """PulseAudio's names carry the device's own serial, so a robot.yaml from another computer names none here."""
    sd = linux(server=True)
    gone = "alsa_input.usb-C-Media_Electronics_Inc._USB_PnP_Sound_Device-01.mono-fallback"
    assert not USBMicrophone(pulse_source=gone).connect()
    assert not USBSpeaker(pulse_sink="alsa_output.usb-Other-00.analog-stereo").connect()
    assert sd.opened == [] and "PULSE_SOURCE" not in os.environ
    assert f"the sound server has no source {gone}; it has: " in caplog.text and USB_MIC in caplog.text


def test_a_sound_server_device_needs_portaudios_pulse_device(linux: Any, caplog: pytest.LogCaptureFixture) -> None:
    sd = linux(server=True)
    sd.devices[:] = [d for d in sd.devices if d["name"] != "pulse"]
    assert not USBMicrophone(pulse_source=USB_MIC).connect()
    assert not USBSpeaker(pulse_sink=USB_SPEAKER).connect()
    assert sd.opened == []
    assert "no `pulse` device" in caplog.text


def test_a_device_named_twice_is_refused() -> None:
    with pytest.raises(ValueError, match="device_index or pulse_source"):
        USBMicrophone(device_index=3, pulse_source=USB_MIC)
    with pytest.raises(ValueError, match="device_index or pulse_sink"):
        USBSpeaker(device_index=3, pulse_sink=USB_SPEAKER)


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    p = init_project("myapp", parent=tmp_path)
    monkeypatch.chdir(p)
    (p / "robot.yaml").write_text(
        "rate_hz: 30\nrobot:\n  type: hf_so101_follower\n  isolate: true\n  kwargs: {}\ndevices: []\n"
    )
    return p


def test_scan_prints_the_sound_servers_devices_and_their_add_commands(linux: Any, project: Path) -> None:
    from monorobot.sdk.app_config import AppConfig

    linux(server=True)
    result = runner.invoke(cli_app, ["device", "scan", "--audio"])
    assert result.exit_code == 0, result.output
    out = result.output
    assert "Microphones (through the sound server)" in out and "Speakers (through the sound server)" in out
    assert re.search(r"^  USB PnP Sound Device Mono +1 +44100 Hz$", out, re.M)
    assert re.search(r"^  Digital Microphone \(default\) +2 +48000 Hz$", out, re.M)
    commands = ADD_COMMAND.findall(out)
    assert f"monorobot device add microphone microphone_3 --pulse-source {USB_MIC}" in commands
    assert f"monorobot device add speaker speaker_3 --pulse-sink {USB_SPEAKER}" in commands
    assert len(commands) == 6
    for command in commands:
        result = runner.invoke(cli_app, shlex.split(command)[1:])
        assert result.exit_code == 0, (command, result.output)
    devices = {d.name: d for d in AppConfig.load(project / "robot.yaml").devices}
    assert devices["microphone_3"].kwargs == {"pulse_source": USB_MIC, "sample_rate": 16000, "channels": 1}
    assert devices["speaker_3"].kwargs == {"pulse_sink": USB_SPEAKER, "sample_rate": 44100}


def test_scan_without_a_sound_server_prints_the_raw_devices_at_their_own_rate(linux: Any) -> None:
    linux(server=False)
    out = runner.invoke(cli_app, ["device", "scan", "--audio"]).output
    assert "through the sound server" not in out
    assert "USB PnP Sound Device: USB Audio (hw:1,0)" in out
    assert "may be busy while a sound server holds its card" in out
    commands = ADD_COMMAND.findall(out)
    usb_mic = next(i for i, d in enumerate(portaudio_list(server=False)) if d["name"].startswith("USB PnP"))
    assert f"monorobot device add microphone microphone_{usb_mic} --device-index {usb_mic} --sample-rate 44100" in (
        commands)


def test_add_takes_one_way_to_name_a_device(project: Path) -> None:
    from monorobot.sdk.app_config import AppConfig

    result = runner.invoke(cli_app, ["device", "add", "microphone", "mic", "--device-index", "2",
                                     "--pulse-source", USB_MIC])
    assert result.exit_code != 0
    assert "--device-index or --pulse-source" in result.output
    assert AppConfig.load(project / "robot.yaml").devices == []


def test_a_sound_server_device_keeps_its_name_in_a_device_process() -> None:
    """An isolated robot's device is made again in a process of its own from its constructor's arguments."""
    from monorobot.hal.proxy import AdapterProxy

    mic = USBMicrophone(pulse_source=USB_MIC, name="room_mic")
    speaker = USBSpeaker(pulse_sink=USB_SPEAKER, name="voice")
    assert AdapterProxy._extract_ctor_kwargs(mic) == {
        "name": "room_mic", "pulse_source": USB_MIC, "sample_rate": 16000, "channels": 1, "chunk_duration_s": 0.1,
    }
    assert AdapterProxy._extract_ctor_kwargs(speaker) == {
        "name": "voice", "pulse_sink": USB_SPEAKER, "sample_rate": 22050, "channels": 1,
    }
    assert USBMicrophone(**AdapterProxy._extract_ctor_kwargs(mic)).pulse_source == USB_MIC

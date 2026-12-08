"""``video/codec.py``: the pins, the files under ``~/.monorobot/codecs``, the switch, the download and the verify step.

The download goes to a loopback server (``CodecHost``) serving a stand-in library of random bytes, never loaded,
with a pin made for it: no test reaches the codec's host.
"""

from __future__ import annotations

import bz2
import json
import os
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from monorobot.paths import monorobot_home
from monorobot.store.errors import IntegrityError, NetworkError
from monorobot.video import codec
from monorobot.video.codec import FAKE, Choice, Pin
from tests.unit.video_helpers import Answer, CodecHost, StandIn, pin_for, stand_in

pytestmark = pytest.mark.unit


@pytest.fixture
def host() -> Iterator[CodecHost]:
    made = CodecHost()
    yield made
    made.close()


@pytest.fixture
def lib() -> StandIn:
    return stand_in()


def test_the_pins_are_the_contracts() -> None:
    mac = codec.PINS[("darwin", "arm64")]
    assert (mac.archive, mac.archive_size, mac.library, mac.library_size) == (
        "libopenh264-2.7.0-mac-arm64.dylib.bz2", 467_536, "libopenh264-2.7.0-mac-arm64.dylib", 1_208_304)
    assert mac.archive_sha256 == "c9f2338359093a3e0628e01717be373c6948994a6070a706d303f052013e2b5f"
    assert mac.library_sha256 == "2e1ae3cd10c08328ca03a1f304fd2a1a2a7e5658c6d5a8582101a963f7995ef0"
    linux = codec.PINS[("linux", "x86_64")]
    assert (linux.archive, linux.archive_size, linux.library, linux.library_size) == (
        "libopenh264-2.7.0-linux64.8.so.bz2", 628_667, "libopenh264-2.7.0-linux64.8.so", 1_701_040)
    assert linux.archive_sha256 == "44ad0dd2c5af2bac84d26f89f2eb4e268708b8739323d15d33837f7221ce4980"
    assert linux.library_sha256 == "1522f873a482923c5ec018a4415e1866898197528828c50f90fd300c94620df3"
    assert len(codec.PINS) == 2
    assert codec.HOST.startswith("https://") and codec.VERSION == "2.7.0"
    assert codec.NOTICE == "OpenH264 Video Codec provided by Cisco Systems, Inc."


def test_only_the_two_pinned_platforms_get_a_download() -> None:
    assert codec.platform_key("linux", "AMD64") == ("linux", "x86_64")
    assert codec.platform_key("linux", "aarch64") == ("linux", "arm64")
    assert codec.platform_pin("darwin", "arm64") is codec.PINS[("darwin", "arm64")]
    assert codec.platform_pin("linux", "x86_64") is codec.PINS[("linux", "x86_64")]
    assert codec.platform_pin("linux", "aarch64") is None           # Linux arm64: no pin
    assert codec.platform_pin("darwin", "x86_64") is None           # an Intel Mac, or Rosetta: no pin
    assert codec.platform_pin("win32", "AMD64") is None


def test_the_codec_lives_under_the_monorobot_home() -> None:
    assert codec.library_dir() == monorobot_home() / "codecs" / "openh264-2.7.0"
    assert codec.settings_path() == monorobot_home() / "codecs" / "openh264.json"


def test_the_switch_reads_on_unless_its_file_says_off() -> None:
    assert codec.read_enabled() is True                              # no file
    codec.write_settings(False)
    data = json.loads(codec.settings_path().read_text())
    assert data == {"schema": "monorobot-codecs/1", "enabled": False, "version": "2.7.0", "sha256": None}
    assert codec.read_enabled() is False
    assert os.stat(codec.settings_path()).st_mode & 0o777 == 0o600
    assert os.stat(codec.codecs_dir()).st_mode & 0o777 == 0o700
    codec.write_settings(True, "ab" * 32)
    assert codec.read_enabled() is True
    assert json.loads(codec.settings_path().read_text())["sha256"] == "ab" * 32
    codec.settings_path().write_text("{not json")
    assert codec.read_enabled() is True                              # unreadable: on
    codec.settings_path().write_text('{"enabled": "no"}')
    assert codec.read_enabled() is True                              # only false is off


def test_a_file_matches_its_pin_only_with_its_size_and_hash(tmp_path: Path, lib: StandIn) -> None:
    pin = lib.pin
    path = tmp_path / pin.library
    path.write_bytes(lib.library)
    assert codec.matches(path, pin.library_size, pin.library_sha256)
    assert not codec.matches(path, pin.library_size + 1, pin.library_sha256)
    assert not codec.matches(path, pin.library_size, "0" * 64)
    link = tmp_path / "link.so"
    link.symlink_to(path)
    assert not codec.matches(link, pin.library_size, pin.library_sha256)           # a link is not the file
    assert codec.matches(link, pin.library_size, pin.library_sha256, follow_links=True)
    assert not codec.matches(tmp_path, 0, pin.library_sha256)                      # a folder
    assert not codec.matches(tmp_path / "gone", pin.library_size, pin.library_sha256)


def test_the_installed_library_is_hashed_again_and_remove_takes_its_folder(lib: StandIn) -> None:
    pin = lib.pin
    assert codec.installed(pin) is None
    folder = codec.library_dir()
    folder.mkdir(parents=True)
    (folder / pin.library).write_bytes(lib.library)
    assert codec.installed(pin) == folder / pin.library
    (folder / pin.library).write_bytes(lib.library[:-1] + b"\x01")
    assert codec.installed(pin) is None
    codec.remove()
    assert not folder.exists()
    codec.remove()                                                   # gone already: fine


def test_remove_never_follows_a_linked_folder(tmp_path: Path) -> None:
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "keep").write_text("mine")
    codec.codecs_dir().mkdir(parents=True)
    codec.library_dir().symlink_to(elsewhere)
    codec.remove()
    assert not codec.library_dir().exists() and (elsewhere / "keep").read_text() == "mine"


def test_the_fake_encoder_wins_and_needs_no_pin(switch_env) -> None:
    switch_env(MONOROBOT_FAKE_ENCODER="1", MONOROBOT_OPENH264="/nowhere/lib.so")
    assert codec.env_choice(None) == (FAKE, None)
    assert FAKE.fake and FAKE.version == "fake" and FAKE.job() == {"fake": True, "library": None, "sha256": None}


def test_monorobot_openh264_must_be_the_pinned_library(tmp_path: Path, switch_env, lib: StandIn) -> None:
    path = tmp_path / "lib.so"
    path.write_bytes(lib.library)
    switch_env(MONOROBOT_OPENH264=str(path))
    choice, why = codec.env_choice(lib.pin)
    assert why is None and choice == Choice(library=str(path), sha256=lib.pin.library_sha256)
    path.write_bytes(b"something else")
    assert codec.env_choice(lib.pin) == (None, "the library MONOROBOT_OPENH264 names isn't the pinned one")
    assert codec.env_choice(None) == (None, "this platform has no pinned codec library")
    switch_env(MONOROBOT_OPENH264=None)
    assert codec.env_choice(lib.pin) == (None, None)


def test_a_choice_read_back_from_a_job_line() -> None:
    choice = Choice(library="/abs/lib.so", sha256="ab" * 32)
    assert Choice.from_job(choice.job()) == choice
    assert Choice.from_job(FAKE.job()).fake
    for bad in (None, {}, {"library": "rel/lib.so", "sha256": "ab"}, {"library": "/abs/lib.so"}):
        with pytest.raises(ValueError):
            Choice.from_job(bad)


def test_the_download_goes_to_the_host_a_seam_or_nowhere(switch_env) -> None:
    switch_env(MONOROBOT_SIM_ONLY=None)
    assert codec.download_base() == codec.HOST
    switch_env(MONOROBOT_SIM_ONLY="1")
    assert codec.download_base() is None                             # the interlock reaches no host
    switch_env(MONOROBOT_OPENH264_URL="http://127.0.0.1:5001/codec")
    assert codec.download_base() is None                             # a seam counts only with the test seams
    switch_env(MONOROBOT_TEST_SEAMS="1")
    assert codec.download_base() == "http://127.0.0.1:5001/codec/"
    switch_env(MONOROBOT_OPENH264_URL="https://example.com/")
    assert codec.download_base() is None                             # only loopback


def test_the_download_writes_the_archive_privately_with_its_progress(host: CodecHost, lib: StandIn) -> None:
    host.answers["/" + lib.pin.archive] = Answer(lib.archive)
    heard: list[tuple[int, int | None]] = []
    archive = codec.fetch(host.url, lib.pin, progress=lambda done, total: heard.append((done, total)))
    assert archive.parent == codec.library_dir() and archive.name.startswith(f".{lib.pin.archive}.")
    assert archive.read_bytes() == lib.archive
    assert os.stat(archive).st_mode & 0o777 == 0o600
    assert os.stat(codec.library_dir()).st_mode & 0o777 == 0o700
    assert heard[-1] == (lib.pin.archive_size, lib.pin.archive_size)
    assert [done for done, _ in heard] == sorted(done for done, _ in heard)
    assert host.calls == ["/" + lib.pin.archive]


@pytest.mark.parametrize("status", [404, 403, 500, 503])
def test_a_host_that_has_no_file_for_us_is_offline(host: CodecHost, lib: StandIn, status: int) -> None:
    host.answers["/" + lib.pin.archive] = Answer(b"nope", status)
    with pytest.raises(NetworkError, match=str(status)):
        codec.fetch(host.url, lib.pin)
    assert list(codec.library_dir().iterdir()) == []


def test_nothing_listening_is_offline(lib: StandIn) -> None:
    closed = CodecHost()
    url = closed.url
    closed.close()
    with pytest.raises(NetworkError):
        codec.fetch(url, lib.pin, timeout=5)


def test_a_file_of_another_size_is_damaged_and_never_kept(host: CodecHost, lib: StandIn) -> None:
    path = "/" + lib.pin.archive
    host.answers[path] = Answer(lib.archive + b"x")                  # a declared length that isn't the pin's
    with pytest.raises(IntegrityError, match="bytes on the host"):
        codec.fetch(host.url, lib.pin)
    host.answers[path] = Answer(lib.archive + b"x" * 70_000, length=-1)    # no length, more bytes than the pin
    with pytest.raises(IntegrityError, match="over its pinned"):
        codec.fetch(host.url, lib.pin)
    assert list(codec.library_dir().iterdir()) == []


def test_a_download_cut_short_is_offline(host: CodecHost, lib: StandIn) -> None:
    host.answers["/" + lib.pin.archive] = Answer(lib.archive, cut_at=1000)
    with pytest.raises(NetworkError):
        codec.fetch(host.url, lib.pin, timeout=5)
    host.answers["/" + lib.pin.archive] = Answer(lib.archive[:1000], length=-1)
    with pytest.raises(NetworkError, match="stopped at 1000"):
        codec.fetch(host.url, lib.pin, timeout=5)
    assert list(codec.library_dir().iterdir()) == []


def test_a_cancel_from_the_progress_leaves_no_file(host: CodecHost, lib: StandIn) -> None:
    host.answers["/" + lib.pin.archive] = Answer(lib.archive)

    class Cancelled(Exception):
        pass

    def progress(_done: int, _total: int | None) -> None:
        raise Cancelled

    with pytest.raises(Cancelled):
        codec.fetch(host.url, lib.pin, progress=progress)
    assert list(codec.library_dir().iterdir()) == []


def _archive(lib: StandIn, data: bytes | None = None) -> Path:
    folder = codec.library_dir()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / lib.pin.archive
    path.write_bytes(lib.archive if data is None else data)
    return path


def test_verify_decompresses_the_pinned_archive_into_the_pinned_library(lib: StandIn) -> None:
    library = codec.unpack(_archive(lib), lib.pin)
    assert library == codec.library_dir() / lib.pin.library
    assert library.read_bytes() == lib.library
    assert os.stat(library).st_mode & 0o777 == 0o600
    assert sorted(p.name for p in codec.library_dir().iterdir()) == [lib.pin.library]     # the .bz2 is gone
    assert codec.installed(lib.pin) == library


def test_an_archive_that_isnt_the_pinned_one_is_never_decompressed(lib: StandIn) -> None:
    other = bz2.compress(b"x" * 1000)
    with pytest.raises(IntegrityError, match="isn't the pinned file"):
        codec.unpack(_archive(lib, other), lib.pin)
    assert list(codec.library_dir().iterdir()) == []


def test_a_library_that_isnt_the_pinned_one_is_not_kept(lib: StandIn) -> None:
    wrong = Pin(lib.pin.archive, lib.pin.archive_size, lib.pin.archive_sha256, lib.pin.library,
                lib.pin.library_size, "0" * 64)
    with pytest.raises(IntegrityError, match="isn't the pinned library"):
        codec.unpack(_archive(lib), wrong)
    assert list(codec.library_dir().iterdir()) == []


def test_a_library_bigger_than_its_pin_stops_the_decompression(lib: StandIn) -> None:
    small = Pin(lib.pin.archive, lib.pin.archive_size, lib.pin.archive_sha256, lib.pin.library, 1000,
                lib.pin.library_sha256)
    with pytest.raises(IntegrityError, match="over its pinned"):
        codec.unpack(_archive(lib), small)
    assert list(codec.library_dir().iterdir()) == []


def test_a_pinned_archive_that_isnt_bz2_is_damaged(lib: StandIn) -> None:
    junk = b"not a bz2 file at all" * 10
    pin = pin_for(lib.library, junk, lib.pin.library)
    with pytest.raises(IntegrityError, match="doesn't decompress"):
        codec.unpack(_archive(lib, junk), pin)
    assert list(codec.library_dir().iterdir()) == []


def test_a_redirect_from_a_loopback_seam_is_never_followed(host: CodecHost, lib: StandIn) -> None:
    host.answers["/" + lib.pin.archive] = Answer(b"", 302, headers={"Location": host.url + "elsewhere"})
    host.answers["/elsewhere"] = Answer(lib.archive)
    with pytest.raises(NetworkError, match="302"):
        codec.fetch(host.url, lib.pin)
    assert host.calls == ["/" + lib.pin.archive]                     # never sent on
    assert list(codec.library_dir().iterdir()) == []


def test_a_host_that_trickles_is_given_up_on_at_the_deadline(host: CodecHost, lib: StandIn) -> None:
    host.answers["/" + lib.pin.archive] = Answer(lib.archive, trickle=0.05)        # 1 KB every 50 ms
    heard: list[int] = []
    started = time.monotonic()
    with pytest.raises(NetworkError, match="took longer than"):
        codec.fetch(host.url, lib.pin, deadline_s=0.3, progress=lambda done, _total: heard.append(done))
    assert time.monotonic() - started < 3
    assert heard and heard[0] < 4096                                  # read as it comes, not a whole block
    assert list(codec.library_dir().iterdir()) == []


def test_a_host_that_goes_quiet_is_offline_after_the_read_timeout(host: CodecHost, lib: StandIn) -> None:
    gate = threading.Event()
    host.answers["/" + lib.pin.archive] = Answer(lib.archive, gate=gate)
    try:
        started = time.monotonic()
        with pytest.raises(NetworkError):
            codec.fetch(host.url, lib.pin, timeout=0.3)
        assert time.monotonic() - started < 3
    finally:
        gate.set()
    assert list(codec.library_dir().iterdir()) == []


def test_two_serves_on_one_home_never_write_each_others_files(host: CodecHost, lib: StandIn) -> None:
    host.answers["/" + lib.pin.archive] = Answer(lib.archive)
    first = codec.fetch(host.url, lib.pin)
    second = codec.fetch(host.url, lib.pin)
    assert first != second and first.read_bytes() == second.read_bytes() == lib.archive
    library = codec.unpack(first, lib.pin)                            # one serve placed the library
    damaged = second.parent / (second.name + "-damaged")
    damaged.write_bytes(b"not the archive")
    with pytest.raises(IntegrityError):
        codec.unpack(damaged, lib.pin)                                # the other's failure keeps it
    assert library.read_bytes() == lib.library
    assert sorted(p.name for p in codec.library_dir().iterdir()) == sorted([lib.pin.library, second.name])

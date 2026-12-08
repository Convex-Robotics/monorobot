"""Test switches: the variables that put the engine in a test mode, and the only code that reads them.

Values are read once per process, the first time a switch is asked; tests call ``reset()`` after changing
one. A word that is neither on nor off is read as the safe side, with one warning.
"""

from __future__ import annotations

import dataclasses
import logging
import os
import threading
import urllib.parse
from dataclasses import dataclass

log = logging.getLogger("monorobot.switches")

SIM_ONLY_ENV = "MONOROBOT_SIM_ONLY"
USB_WATCH_ENV = "MONOROBOT_USB_WATCH"
FAKE_CAMERAS_ENV = "MONOROBOT_FAKE_CAMERAS"
ENV_NO_ROBOT_EXTRAS_ENV = "MONOROBOT_ENV_NO_ROBOT_EXTRAS"
TEST_SEAMS_ENV = "MONOROBOT_TEST_SEAMS"
GITHUB_API_URL_ENV = "MONOROBOT_GITHUB_API_URL"
GITHUB_WEB_URL_ENV = "MONOROBOT_GITHUB_WEB_URL"
GITHUB_UPLOAD_URL_ENV = "MONOROBOT_GITHUB_UPLOAD_URL"
GITHUB_URL_VARS = (GITHUB_API_URL_ENV, GITHUB_WEB_URL_ENV, GITHUB_UPLOAD_URL_ENV)
# Where the SDK's model client sends its calls in place of OpenRouter: a stand-in on this computer, for tests.
MODELS_URL_ENV = "MONOROBOT_MODELS_URL"
FAKE_ENCODER_ENV = "MONOROBOT_FAKE_ENCODER"
OPENH264_ENV = "MONOROBOT_OPENH264"
OPENH264_URL_ENV = "MONOROBOT_OPENH264_URL"
VIDEO_VARS = (FAKE_ENCODER_ENV, OPENH264_ENV, OPENH264_URL_ENV)
RECORDING_CAP_ENV = "MONOROBOT_RECORDING_CAP_S"
RECORDING_KEEP_ENV = "MONOROBOT_RECORDING_KEEP_S"
RECORDING_VARS = (RECORDING_CAP_ENV, RECORDING_KEEP_ENV)
ALL_VARS = (
    SIM_ONLY_ENV, USB_WATCH_ENV, FAKE_CAMERAS_ENV, ENV_NO_ROBOT_EXTRAS_ENV, TEST_SEAMS_ENV, *GITHUB_URL_VARS,
    MODELS_URL_ENV, *VIDEO_VARS, *RECORDING_VARS,
)

FAKE_CAMERAS_MAX = 8
RECORDING_CAP_S = 1800
RECORDING_KEEP_S = 86_400
RECORDING_MAX_S = 10 * 86_400
LOOPBACK_HOSTS = ("127.0.0.1", "localhost")

_ON = frozenset({"1", "true", "yes", "on"})
_OFF = frozenset({"0", "false", "no", "off"})


@dataclass(frozen=True)
class Endpoints:
    """Where the store finds GitHub: the REST API, the website and release uploads."""

    api: str
    web: str
    upload: str


GITHUB = Endpoints(
    api="https://api.github.com",
    web="https://github.com",
    upload="https://uploads.github.com",
)
_GITHUB_FIELDS = (
    ("api", GITHUB_API_URL_ENV), ("web", GITHUB_WEB_URL_ENV),
    ("upload", GITHUB_UPLOAD_URL_ENV),
)


@dataclass(frozen=True)
class _Values:
    sim_only: bool
    usb_watch: bool
    fake_cameras: int
    env_no_robot_extras: bool
    test_seams: bool
    github: Endpoints
    fake_encoder: bool
    openh264_library: str | None
    openh264_url: str | None
    models_url: str | None
    recording_cap_s: int | None
    recording_keep_s: int | None


_values: _Values | None = None
_lock = threading.Lock()


def sim_only() -> bool:
    """The interlock (``MONOROBOT_SIM_ONLY=1``): serve opens no serial port and moves only simulated robots."""
    return _read().sim_only


def usb_watch_enabled() -> bool:
    """Whether serve watches USB for robots: false under ``sim_only()`` or with ``MONOROBOT_USB_WATCH=0``."""
    values = _read()
    return values.usb_watch and not values.sim_only


def fake_cameras() -> int:
    """How many synthetic cameras (``MONOROBOT_FAKE_CAMERAS``, 0 to 8) take the place of real ones."""
    return _read().fake_cameras


def env_no_robot_extras() -> bool:
    """Whether app environments skip robot extras such as lerobot (``MONOROBOT_ENV_NO_ROBOT_EXTRAS=1``)."""
    return _read().env_no_robot_extras


def test_seams() -> bool:
    """Whether ``MONOROBOT_TEST_SEAMS=1`` lets the GitHub address overrides count."""
    return _read().test_seams


test_seams.__test__ = False   # type: ignore[attr-defined]  # a function, not a pytest test


def github_endpoints() -> Endpoints:
    """GitHub's addresses, or a loopback test server's where ``MONOROBOT_TEST_SEAMS=1`` allows an override."""
    return _read().github


def github_overridden() -> bool:
    """True when any GitHub address points at a loopback test server."""
    return github_endpoints() != GITHUB


def fake_encoder() -> bool:
    """Whether every encode writes a gray H.264 stream with no codec (``MONOROBOT_FAKE_ENCODER=1``)."""
    return _read().fake_encoder


def openh264_library() -> str | None:
    """The OpenH264 library ``MONOROBOT_OPENH264`` names in place of the download, as an absolute path, or None."""
    return _read().openh264_library


def openh264_url() -> str | None:
    """Where the codec is downloaded from in place of its host: a loopback test server, only with the test seams."""
    return _read().openh264_url


def models_url() -> str | None:
    """Where model calls go in place of OpenRouter (``MONOROBOT_MODELS_URL``), without a trailing slash, or None.

    Only a loopback test server counts, and only with the test seams on; anything else is ignored with a warning,
    so the variable can never send a key to another machine.
    """
    value = _read().models_url
    return value.rstrip("/") if value else None


def recording_cap_s() -> int:
    """A recording's rolling cap in seconds: ``MONOROBOT_RECORDING_CAP_S``, else 1800 (30 minutes)."""
    value = _read().recording_cap_s
    return RECORDING_CAP_S if value is None else value


def recording_keep_s() -> int:
    """How long a recording is kept after its run ended, in seconds: ``MONOROBOT_RECORDING_KEEP_S``, else 86400."""
    value = _read().recording_keep_s
    return RECORDING_KEEP_S if value is None else value


def recording_test_times() -> bool:
    """Whether either recording variable is set: the recordings' sweeper then looks every 5 s, not every 10 minutes."""
    values = _read()
    return values.recording_cap_s is not None or values.recording_keep_s is not None


def reset() -> None:
    """Forget the values read so far; the next switch asked reads the environment again. For tests."""
    global _values
    with _lock:
        _values = None


def is_loopback_http(url: str) -> bool:
    """True for a plain ``http`` URL on this computer's loopback with a port: no user, password, query or fragment."""
    try:
        parts = urllib.parse.urlsplit(url)
        port = parts.port
    except ValueError:
        return False
    return (
        parts.scheme == "http"
        and (parts.hostname or "") in LOOPBACK_HOSTS
        and port is not None
        and port > 0
        and parts.username is None
        and parts.password is None
        and not parts.query
        and not parts.fragment
    )


def _read() -> _Values:
    global _values
    with _lock:
        if _values is None:
            seams = _flag(TEST_SEAMS_ENV, unset=False, unclear=False)
            _values = _Values(
                sim_only=_flag(SIM_ONLY_ENV, unset=False, unclear=True),
                usb_watch=_flag(USB_WATCH_ENV, unset=True, unclear=False),
                fake_cameras=_count(FAKE_CAMERAS_ENV, FAKE_CAMERAS_MAX),
                env_no_robot_extras=_flag(ENV_NO_ROBOT_EXTRAS_ENV, unset=False, unclear=False),
                test_seams=seams,
                github=_github(seams),
                fake_encoder=_flag(FAKE_ENCODER_ENV, unset=False, unclear=False),
                openh264_library=_library(OPENH264_ENV),
                openh264_url=_seam_url(OPENH264_URL_ENV, seams),
                models_url=_seam_url(MODELS_URL_ENV, seams),
                recording_cap_s=_seconds(RECORDING_CAP_ENV),
                recording_keep_s=_seconds(RECORDING_KEEP_ENV),
            )
        return _values


def _flag(name: str, *, unset: bool, unclear: bool) -> bool:
    """The variable ``name`` read as on or off: ``unset`` when it is unset or empty, ``unclear`` for any other word."""
    value = os.environ.get(name, "").strip().lower()
    if not value:
        return unset
    if value in _ON:
        return True
    if value in _OFF:
        return False
    log.warning("%s is neither 1 nor 0; reading it as %s", name, "1" if unclear else "0")
    return unclear


def _count(name: str, most: int) -> int:
    value = os.environ.get(name, "").strip()
    if not value:
        return 0
    try:
        number = int(value)
    except ValueError:
        log.warning("%s is not a number; reading it as 0", name)
        return 0
    if number < 0:
        log.warning("%s is below 0; reading it as 0", name)
        return 0
    if number > most:
        log.warning("%s is above %d; reading it as %d", name, most, most)
        return most
    return number


def _seconds(name: str) -> int | None:
    value = os.environ.get(name, "").strip()
    if not value:
        return None
    try:
        number = int(value)
    except ValueError:
        log.warning("%s is not a whole number of seconds; the default stands", name)
        return None
    if not 1 <= number <= RECORDING_MAX_S:
        log.warning("%s is not from 1 to %d seconds; the default stands", name, RECORDING_MAX_S)
        return None
    return number


def _library(name: str) -> str | None:
    value = os.environ.get(name, "").strip()
    if not value:
        return None
    return os.path.abspath(os.path.expanduser(value))


def _seam_url(name: str, seams: bool) -> str | None:
    value = os.environ.get(name, "").strip()
    if not value:
        return None
    if not seams:
        log.warning("ignoring %s: it counts only with %s=1", name, TEST_SEAMS_ENV)
        return None
    if not is_loopback_http(value):
        log.warning("ignoring %s: only a loopback test server is allowed", name)
        return None
    return value.rstrip("/") + "/"


def _github(seams: bool) -> Endpoints:
    """GitHub's addresses with each override that counts: only with the test seams on, only on loopback.

    These variables must never be able to send a token to another machine.
    """
    found: dict[str, str] = {}
    for field, name in _GITHUB_FIELDS:
        value = os.environ.get(name, "").strip()
        if not value:
            continue
        if not seams:
            # Never the value: a URL can carry a password.
            log.warning("ignoring %s: it counts only with %s=1", name, TEST_SEAMS_ENV)
        elif not is_loopback_http(value):
            log.warning("ignoring %s: only a loopback test server is allowed", name)
        else:
            found[field] = value.rstrip("/")
    return dataclasses.replace(GITHUB, **found)


__all__ = [
    "ALL_VARS",
    "ENV_NO_ROBOT_EXTRAS_ENV",
    "FAKE_CAMERAS_ENV",
    "FAKE_ENCODER_ENV",
    "FAKE_CAMERAS_MAX",
    "GITHUB",
    "GITHUB_API_URL_ENV",
    "GITHUB_UPLOAD_URL_ENV",
    "GITHUB_URL_VARS",
    "GITHUB_WEB_URL_ENV",
    "LOOPBACK_HOSTS",
    "MODELS_URL_ENV",
    "OPENH264_ENV",
    "OPENH264_URL_ENV",
    "RECORDING_CAP_ENV",
    "RECORDING_CAP_S",
    "RECORDING_KEEP_ENV",
    "RECORDING_KEEP_S",
    "RECORDING_VARS",
    "SIM_ONLY_ENV",
    "TEST_SEAMS_ENV",
    "USB_WATCH_ENV",
    "VIDEO_VARS",
    "Endpoints",
    "env_no_robot_extras",
    "fake_cameras",
    "fake_encoder",
    "github_endpoints",
    "github_overridden",
    "is_loopback_http",
    "models_url",
    "openh264_library",
    "openh264_url",
    "recording_cap_s",
    "recording_keep_s",
    "recording_test_times",
    "reset",
    "sim_only",
    "test_seams",
    "usb_watch_enabled",
]

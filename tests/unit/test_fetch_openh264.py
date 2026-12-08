"""``scripts/fetch_openh264.py`` and its steps in ``.github/workflows/test.yml`` and ``e2e.yml``.

The script runs against a loopback host serving a stand-in library: no test reaches the codec's host.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml

from monorobot.video import codec
from scripts import fetch_openh264
from tests.unit.video_helpers import Answer, CodecHost, stand_in

WORKFLOW = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "test.yml"
E2E_WORKFLOW = WORKFLOW.with_name("e2e.yml")


@pytest.fixture
def host() -> Iterator[CodecHost]:
    made = CodecHost()
    yield made
    made.close()


def test_it_fetches_checks_and_prints_the_library(
    host: CodecHost, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    lib = stand_in()
    host.answers["/" + lib.pin.archive] = Answer(lib.archive)
    monkeypatch.setattr(codec, "platform_pin", lambda: lib.pin)
    home = tmp_path / "ci-home"
    assert fetch_openh264.main(["--home", str(home), "--base", host.url]) == 0
    library = Path(capsys.readouterr().out.strip())
    assert library == home / "codecs" / "openh264-2.7.0" / lib.pin.library
    assert library.read_bytes() == lib.library
    assert sorted(p.name for p in library.parent.iterdir()) == [lib.pin.library]


def test_a_file_that_isnt_the_pinned_one_fails(
    host: CodecHost, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    lib = stand_in()
    other = stand_in()
    host.answers["/" + lib.pin.archive] = Answer(other.archive[: lib.pin.archive_size].ljust(lib.pin.archive_size,
                                                                                             b"\x00"))
    monkeypatch.setattr(codec, "platform_pin", lambda: lib.pin)
    assert fetch_openh264.main(["--home", str(tmp_path / "home"), "--base", host.url]) == 1
    out = capsys.readouterr()
    assert out.out == "" and "isn't the pinned file" in out.err


def test_it_refuses_another_host_or_a_platform_with_no_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    assert fetch_openh264.main(["--home", str(tmp_path), "--base", "https://example.com/"]) == 2
    monkeypatch.setattr(codec, "platform_pin", lambda: None)
    assert fetch_openh264.main(["--home", str(tmp_path), "--base", "http://127.0.0.1:9/"]) == 1
    assert "no OpenH264 library is pinned" in capsys.readouterr().err


def _steps(job: str = "test", workflow: Path = WORKFLOW) -> list[dict[str, Any]]:
    return list(yaml.safe_load(workflow.read_text(encoding="utf-8"))["jobs"][job]["steps"])


def test_ci_fetches_the_library_once_before_the_tests_and_requires_it() -> None:
    steps = _steps()
    names = [step.get("name") for step in steps]
    fetch = names.index("Fetch the pinned OpenH264 library")
    tests = names.index("Run unit + integration tests")
    assert names.index("Sync dependencies") < fetch < tests
    run = steps[fetch]["run"]
    assert "scripts/fetch_openh264.py" in run and "--base" not in run
    assert 'echo "MONOROBOT_OPENH264=$library" >> "$GITHUB_ENV"' in run
    assert 'echo "RAS_REQUIRE_OPENH264=1" >> "$GITHUB_ENV"' in run
    other = [step for i, step in enumerate(steps) if i != fetch]
    assert not any("openh264" in str(step.get("run", "")).lower() for step in other)
    assert all("openh264" not in str(step).lower() for step in _steps("lint"))


def test_the_e2e_job_fetches_the_library_once_for_its_real_encoder_legs() -> None:
    steps = _steps("e2e", E2E_WORKFLOW)
    names = [step.get("name") for step in steps]
    fetch = names.index("Fetch the pinned OpenH264 library")
    assert names.index("Sync dependencies") < fetch < names.index("Run the end-to-end tests")
    run = steps[fetch]["run"]
    assert "scripts/fetch_openh264.py" in run and "--base" not in run
    assert 'echo "MONOROBOT_OPENH264=$library" >> "$GITHUB_ENV"' in run
    assert 'echo "RAS_REQUIRE_OPENH264=1" >> "$GITHUB_ENV"' in run
    other = [step for i, step in enumerate(steps) if i != fetch]
    assert not any("openh264" in str(step.get("run", "")).lower() for step in other)
    assert all("openh264" not in str(step).lower() for step in _steps("e2e-macos", E2E_WORKFLOW))

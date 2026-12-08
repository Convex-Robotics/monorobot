"""The README and the docs tell someone without the source what to do, and mark the steps that need a copy of it."""

from __future__ import annotations

from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
GET_STARTED = "https://convexrobotics.ai/docs/get-started/"


def _read(name: str) -> str:
    return (REPO_ROOT / name).read_text(encoding="utf-8")


def _flat(text: str) -> str:
    return " ".join(text.split())


def test_the_readme_points_at_the_tool_before_the_pip_install() -> None:
    lines = _read("README.md").splitlines()
    pointer = lines.index("## Make apps with Robot App Store")
    install = lines.index("## Install")
    assert pointer < install
    section = _flat("\n".join(lines[pointer:install]))
    assert GET_STARTED in section
    assert "command line tool" in section and "`monorobot start .`" in section
    assert "pip install monorobot" in lines[install:]


def test_robots_md_marks_the_pip_extra_as_for_a_copy_of_the_source() -> None:
    text = _flat(_read("docs/robots.md"))
    pip = 'install an extra into your copy with `pip install -e "./monorobot[hf_so101]"`'
    assert f"From a copy of the source, {pip}" in text
    assert "With Robot App Store's command line tool, there is no extra to install" in text
    assert text.index("With Robot App Store's command line tool") < text.index("From a copy of the source")
    # The YAM Pro's driver and kinematics extra are left out on every computer (robot_types/i2rt_yam_pro.toml).
    assert ("The [YAM Pro](https://convexrobotics.ai/docs/robots/yam-pro/) is the exception: the tool can't set up "
            "its driver, and leaves out its kinematics extra too, so for now it needs a copy of the source.") in text
    assert "`i2rt_yam_pro_ik`, which works only from a copy of the source" in text


def test_linux_md_marks_the_usb_script_as_for_a_copy_of_the_source() -> None:
    text = _read("docs/linux.md")
    before = _flat(text.split("sudo bash scripts/linux/setup-usb-access.sh", 1)[0])
    assert "Robot App Store's Linux package installs a rule" in before
    assert "From a copy of the source without the app" in before
    # The package's rule opens the boards to the account at the screen only: an SSH session needs dialout.
    ssh = "Over SSH, add your account to dialout with `sudo usermod -aG dialout $USER`, then log out and back in."
    assert ssh in before

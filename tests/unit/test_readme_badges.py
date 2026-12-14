"""The README's badges say what pyproject.toml says, and its banner's pictures exist.

The badges are shields.io static badges, typed by hand: nothing else keeps them true.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path
from urllib.parse import unquote

import pytest
from packaging.specifiers import SpecifierSet

pytestmark = [pytest.mark.unit, pytest.mark.source_tree]

REPO_ROOT = Path(__file__).resolve().parents[2]
README = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
PROJECT = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
CLASSIFIERS: list[str] = PROJECT["classifiers"]

# [![alt](https://img.shields.io/badge/<label>-<message>-<colour>)](target)
BADGE = re.compile(r"\[!\[(?P<alt>[^\]]+)\]\((?P<image>[^)\s]+)\)\]\((?P<target>[^)\s]+)\)")


def _static(image: str) -> tuple[str, str]:
    """``(label, message)`` of a shields.io static badge URL: ``--`` is a dash, ``_`` and ``%20`` are spaces."""
    path = image.split("img.shields.io/badge/", 1)[1].split("?", 1)[0].removesuffix(".svg")
    parts = [unquote(p.replace("\0", "-")).replace("_", " ") for p in path.replace("--", "\0").split("-")]
    assert len(parts) == 3, image
    return parts[0], parts[1]


def _badges() -> dict[str, tuple[str, str, str]]:
    """alt text -> (label, message, link target), for the static badges of the README."""
    found = {}
    for m in BADGE.finditer(README):
        if "img.shields.io/badge/" in m["image"]:
            found[m["alt"]] = (*_static(m["image"]), m["target"])
    return found


def _message(alt: str) -> str:
    badges = _badges()
    assert alt in badges, f"the README has no {alt!r} badge: {sorted(badges)}"
    return badges[alt][1]


def test_the_version_badge_is_pypis_own() -> None:
    """The version comes from PyPI, so no hand-typed badge can fall behind the release."""
    pypi = [m for m in BADGE.finditer(README) if m["alt"] == "PyPI"]
    assert len(pypi) == 1, "the README has no single PyPI badge"
    assert pypi[0]["image"].startswith(f"https://img.shields.io/pypi/v/{PROJECT['name']}")
    assert pypi[0]["target"] == f"https://pypi.org/project/{PROJECT['name']}/"


def test_the_python_badge_names_versions_the_package_declares_and_accepts() -> None:
    named = [v.strip() for v in _message("Python").split("|")]
    minor = re.compile(r"Programming Language :: Python :: (3\.\d+)")
    declared = {m[1] for c in CLASSIFIERS if (m := minor.fullmatch(c))}
    assert named and set(named) == declared, (named, declared)
    assert all(v in SpecifierSet(PROJECT["requires-python"]) for v in named), PROJECT["requires-python"]


def test_the_licence_badge_is_the_package_licence() -> None:
    assert _message("License").replace(" ", "-") == PROJECT["license"]


def test_the_status_badge_is_the_development_status_classifier() -> None:
    status = [c.rsplit(" - ", 1)[1] for c in CLASSIFIERS if c.startswith("Development Status :: ")]
    assert len(status) == 1 and _message("Status") == status[0].lower(), status


def test_the_platform_badge_names_the_operating_system_classifiers() -> None:
    names = {"Operating System :: MacOS": "macOS", "Operating System :: POSIX :: Linux": "Linux"}
    declared = {names.get(c, c) for c in CLASSIFIERS if c.startswith("Operating System :: ")}
    assert {v.strip() for v in _message("Platform").split("|")} == declared


def test_the_badge_row_is_short() -> None:
    assert sorted(_badges()) == ["Discord", "License", "Platform", "Python", "Status", "X"]   # and PyPI's own version badge
    assert "## Install" in README.splitlines(), "the Platform badge links #install"


# Links into this repository are absolute, so they work on PyPI too.
BLOB = "https://github.com/Convex-Robotics/monorobot/blob/main/"
RAW = "https://raw.githubusercontent.com/Convex-Robotics/monorobot/main/"


def test_every_badge_that_links_a_file_links_one_that_exists() -> None:
    files = [target.removeprefix(BLOB).split("#", 1)[0] for *_, target in _badges().values()
             if target.startswith(BLOB)]
    assert files and [t for t in files if not (REPO_ROOT / t).is_file()] == []


def test_the_banner_pictures_exist() -> None:
    banner = README[:README.index("</picture>")]
    paths = re.findall(r'(?:srcset|src)="' + re.escape(RAW) + r'([^"]+)"', banner)
    assert {"docs/assets/readme-banner-dark.png", "docs/assets/readme-banner-light.png"} <= set(paths), paths
    assert 'media="(prefers-color-scheme: dark)"' in banner and 'width="100%"' in banner
    assert [p for p in paths if not (REPO_ROOT / p).is_file()] == []

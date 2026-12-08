"""The engine's constraint files: exact versions and hashes from monorobot's ``uv.lock``.

``constraints-base.txt`` pins the core dependencies and ``constraints-<extra>.txt`` everything one extra
installs, for ``uv pip install -c``. ``scripts/export_constraints.py`` writes them.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from pathlib import Path

from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version

CONSTRAINTS_DIR = Path(__file__).resolve().parent
BASE = "base"
# A constraint cannot remove a requirement, so installs pass this file with --override. The Unitree SDK asks for
# opencv-python, and only an override keeps that second cv2 wheel out of an env.
OVERRIDES_FILE = CONSTRAINTS_DIR / "overrides.txt"
# On Linux x86_64 the lock takes torch and torchvision from PyTorch's CPU index. As a plain --index it would be
# asked first for every package it carries, and uv's first-index rule fails on a version it lacks, so installs
# pass --torch-backend cpu, which asks that index for PyTorch's own packages only.
TORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"
TORCH_CPU_PACKAGES = ("torch", "torchvision")
TORCH_CPU_BACKEND = "cpu"
# An entry of a constraint file is a pin line, then its indented hash lines.
_ENTRY_RE = re.compile(r"\n(?=\S)")


def constraint_file(name: str) -> Path:
    """The constraint file for an extra (``hf_so101``, ``camera``, ...) or for ``"base"``."""
    path = CONSTRAINTS_DIR / f"constraints-{name}.txt"
    if not name or "/" in name or not path.is_file():
        raise ValueError(f"no constraint file for {name!r}; known: {', '.join(known_names())}")
    return path


def constraint_files(extras: Iterable[str]) -> list[Path]:
    names = [BASE]
    for extra in extras:
        if extra not in names:
            names.append(extra)
    return [constraint_file(name) for name in names]


def known_names() -> list[str]:
    return sorted(p.name[len("constraints-"):-len(".txt")] for p in CONSTRAINTS_DIR.glob("constraints-*.txt"))


def torch_backend(files: Iterable[Path], environment: Mapping[str, str] | None = None) -> str | None:
    """``"cpu"`` when one of ``files`` pins a ``+cpu`` build of a PyTorch package for this machine, else None.

    ``environment`` replaces some of this machine's PEP 508 marker values.
    """
    for path in files:
        for entry in _ENTRY_RE.split(path.read_text(encoding="utf-8")):
            try:
                req = Requirement(entry.split("\n", 1)[0].rstrip(" \\"))
            except InvalidRequirement:
                continue
            if canonicalize_name(req.name) not in TORCH_CPU_PACKAGES:
                continue
            if not any(_is_cpu_build(spec.version) for spec in req.specifier if spec.operator == "=="):
                continue
            if req.marker is None or req.marker.evaluate(dict(environment or {})):
                return TORCH_CPU_BACKEND
    return None


def _is_cpu_build(version: str) -> bool:
    try:
        return Version(version).local == TORCH_CPU_BACKEND
    except InvalidVersion:
        return False


def override_lines() -> list[str]:
    lines = (line.strip() for line in OVERRIDES_FILE.read_text(encoding="utf-8").splitlines())
    return [line for line in lines if line and not line.startswith("#")]


__all__ = [
    "BASE", "CONSTRAINTS_DIR", "OVERRIDES_FILE", "TORCH_CPU_BACKEND", "TORCH_CPU_INDEX", "TORCH_CPU_PACKAGES",
    "constraint_file", "constraint_files", "known_names", "override_lines", "torch_backend",
]

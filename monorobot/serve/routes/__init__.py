"""Serve's endpoints, one module per area.

Each module exports ``ROUTES`` and ``CAPABILITIES``, the words ``GET /v0/health`` lists.
"""

from __future__ import annotations

from types import ModuleType

from monorobot.serve.request import Route
from monorobot.serve.routes import (
    account,
    apps,
    cameras,
    clips,
    core,
    drivers,
    install,
    jobs,
    publish,
    recordings,
    robots,
    runs,
    sim,
    stop,
    video,
)

# Fixed order: routes are matched in it, and capabilities are listed in it.
MODULES: tuple[ModuleType, ...] = (
    core,
    apps,
    jobs,
    install,
    account,
    robots,
    cameras,
    sim,
    runs,
    stop,
    drivers,
    clips,
    video,
    recordings,
    publish,
)


def all_routes() -> list[Route]:
    return [route for module in MODULES for route in module.ROUTES]


def all_capabilities() -> tuple[str, ...]:
    words: list[str] = []
    for module in MODULES:
        words.extend(w for w in module.CAPABILITIES if w not in words)
    return tuple(words)


__all__ = ["MODULES", "all_capabilities", "all_routes"]

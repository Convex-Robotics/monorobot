"""The store page images an app lists under ``[tool.monorobot.store]``: an icon and up to 5 screenshots.

Each is a PNG of at most 2 MB inside the app's folder. A file that breaks a rule is left out, never fatal.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
MAX_IMAGE_BYTES = 2 * 1024 * 1024
MAX_SCREENSHOTS = 5
ICON_ASSET = "icon.png"
_TABLE = "[tool.monorobot.store]"


def screenshot_asset(n: int) -> str:
    return f"screenshot-{n}.png"


@dataclass(frozen=True)
class StoreImage:
    # Relative to the app's folder, with "/" between parts.
    path: str
    file: Path
    asset: str


@dataclass(frozen=True)
class StoreImages:
    # The project has a [tool.monorobot.store] table.
    declared: bool
    icon: StoreImage | None = None
    screenshots: tuple[StoreImage, ...] = ()
    # One message per file left out, naming it and why.
    left_out: tuple[str, ...] = ()
    left_out_files: tuple[str, ...] = ()

    @property
    def images(self) -> list[StoreImage]:
        return ([self.icon] if self.icon is not None else []) + list(self.screenshots)

    def media(self) -> dict[str, Any] | None:
        return media_of(image.asset for image in self.images)


def media_of(asset_names: Iterable[str]) -> dict[str, Any] | None:
    """The catalog version entry's ``media`` for a release's asset names, or None when none is a store image."""
    names = set(asset_names)
    icon = ICON_ASSET if ICON_ASSET in names else None
    shots = [screenshot_asset(n) for n in range(1, MAX_SCREENSHOTS + 1) if screenshot_asset(n) in names]
    if icon is None and not shots:
        return None
    return {"icon": icon, "screenshots": shots}


def is_store_image(data: bytes) -> bool:
    return len(data) <= MAX_IMAGE_BYTES and data.startswith(PNG_MAGIC)


def _problem(project: Path, value: str) -> tuple[Path | None, str | None]:
    """The file ``value`` names in ``project``, or why it can't be used."""
    if not value or "\x00" in value or Path(value).is_absolute() or value.startswith("~"):
        return None, f"{value or '(empty)'} is not a path inside the app's folder"
    root = project.resolve()
    try:
        file = (root / value).resolve()
    except (OSError, RuntimeError) as exc:
        return None, f"{value} can't be read ({exc})"
    if root not in file.parents:
        return None, f"{value} is not inside the app's folder"
    try:
        if not file.is_file():
            return None, f"{value} is not a file in the app's folder"
        size = file.stat().st_size
        with file.open("rb") as stream:
            head = stream.read(len(PNG_MAGIC))
    except OSError as exc:
        return None, f"{value} can't be read ({exc.strerror or exc})"
    if head != PNG_MAGIC:
        return None, f"{value} is not a PNG"
    if size > MAX_IMAGE_BYTES:
        return None, f"{value} is over 2 MB"
    return file, None


def read_store_images(project: Path, tool: Mapping[str, Any]) -> StoreImages:
    """The checked images of ``[tool.monorobot.store]``; ``tool`` is the project's ``[tool.monorobot]`` table."""
    raw = tool.get("store")
    if raw is None:
        return StoreImages(declared=False)
    if not isinstance(raw, Mapping):
        return StoreImages(declared=True, left_out=(f"{_TABLE} must be a table with icon and screenshots",))
    root = project.resolve()
    left_out: list[str] = []
    left_out_files: list[str] = []

    def check(value: Any, what: str, asset: str) -> StoreImage | None:
        if not isinstance(value, str):
            left_out.append(f"{_TABLE} {what} must be a path, like \"store/icon.png\"")
            return None
        file, why = _problem(project, value)
        if file is None:
            left_out.append(str(why))
            left_out_files.append(value)
            return None
        return StoreImage(path=file.relative_to(root).as_posix(), file=file, asset=asset)

    icon_raw = raw.get("icon")
    icon = check(icon_raw, "icon", ICON_ASSET) if icon_raw is not None else None
    shots_raw = raw.get("screenshots", [])
    if not isinstance(shots_raw, list):
        left_out.append(f'{_TABLE} screenshots must be a list of paths, like ["store/screenshot-1.png"]')
        shots_raw = []
    screenshots: list[StoreImage] = []
    for i, value in enumerate(shots_raw):
        if i >= MAX_SCREENSHOTS:
            shown = value if isinstance(value, str) else repr(value)
            left_out.append(f"{shown} is screenshot {i + 1}, and at most {MAX_SCREENSHOTS} are shown")
            left_out_files.append(shown)
            continue
        image = check(value, f"screenshots[{i}]", screenshot_asset(len(screenshots) + 1))
        if image is not None:
            screenshots.append(image)
    return StoreImages(
        declared=True, icon=icon, screenshots=tuple(screenshots),
        left_out=tuple(left_out), left_out_files=tuple(left_out_files),
    )


__all__ = [
    "ICON_ASSET",
    "MAX_IMAGE_BYTES",
    "MAX_SCREENSHOTS",
    "PNG_MAGIC",
    "StoreImage",
    "StoreImages",
    "is_store_image",
    "media_of",
    "read_store_images",
    "screenshot_asset",
]

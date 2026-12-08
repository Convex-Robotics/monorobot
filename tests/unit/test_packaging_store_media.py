"""``packaging/store_media.py``: the store page images of ``[tool.monorobot.store]``, checked."""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import pytest

from monorobot.packaging.store_media import MAX_IMAGE_BYTES, PNG_MAGIC, read_store_images

pytestmark = pytest.mark.unit


def png_bytes(width: int = 2, height: int = 2, *, pad: int = 0) -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    raw = b"".join(b"\x00" + b"\x80" * width for _ in range(height))
    body = chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw))
    if pad:
        body += chunk(b"tEXt", b"pad\x00" + b"x" * pad)
    return PNG_MAGIC + body + chunk(b"IEND", b"")


def _file(folder: Path, rel: str, data: bytes) -> None:
    path = folder / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def test_no_store_table_is_not_declared(tmp_path: Path) -> None:
    images = read_store_images(tmp_path, {"description": "x"})
    assert images.declared is False and images.images == [] and images.left_out == ()


def test_good_images_get_their_asset_names(tmp_path: Path) -> None:
    _file(tmp_path, "store/icon.png", png_bytes())
    _file(tmp_path, "store/a.png", png_bytes(3, 3))
    _file(tmp_path, "shots/b.png", png_bytes(4, 4))
    images = read_store_images(tmp_path, {"store": {"icon": "store/icon.png",
                                                    "screenshots": ["store/a.png", "./shots/b.png"]}})
    assert images.declared and images.left_out == ()
    assert images.icon is not None and (images.icon.path, images.icon.asset) == ("store/icon.png", "icon.png")
    assert [(s.path, s.asset) for s in images.screenshots] == [
        ("store/a.png", "screenshot-1.png"), ("shots/b.png", "screenshot-2.png"),
    ]
    assert [i.asset for i in images.images] == ["icon.png", "screenshot-1.png", "screenshot-2.png"]


def test_bad_files_are_left_out_and_named(tmp_path: Path) -> None:
    _file(tmp_path, "store/icon.jpg", b"\xff\xd8\xff\xe0 a jpeg")
    _file(tmp_path, "store/big.png", png_bytes(pad=MAX_IMAGE_BYTES))
    _file(tmp_path, "store/ok.png", png_bytes())
    outside = tmp_path.parent / f"{tmp_path.name}-outside.png"
    outside.write_bytes(png_bytes())
    (tmp_path / "store" / "link.png").symlink_to(outside)
    images = read_store_images(tmp_path, {"store": {
        "icon": "store/icon.jpg",
        "screenshots": ["store/big.png", "store/missing.png", "../x.png", "/etc/hosts", "store/link.png",
                        "store/ok.png", "store"],
    }})
    assert images.icon is None and images.screenshots == ()
    assert images.left_out == (
        "store/icon.jpg is not a PNG",
        "store/big.png is over 2 MB",
        "store/missing.png is not a file in the app's folder",
        "../x.png is not inside the app's folder",
        "/etc/hosts is not a path inside the app's folder",
        "store/link.png is not inside the app's folder",
        "store/ok.png is screenshot 6, and at most 5 are shown",
        "store is screenshot 7, and at most 5 are shown",
    )
    assert images.left_out_files == (
        "store/icon.jpg", "store/big.png", "store/missing.png", "../x.png", "/etc/hosts", "store/link.png",
        "store/ok.png", "store",
    )


def test_a_sixth_screenshot_is_left_out(tmp_path: Path) -> None:
    for n in range(1, 7):
        _file(tmp_path, f"s{n}.png", png_bytes())
    images = read_store_images(tmp_path, {"store": {"screenshots": [f"s{n}.png" for n in range(1, 7)]}})
    assert [s.asset for s in images.screenshots] == [f"screenshot-{n}.png" for n in range(1, 6)]
    assert images.left_out == ("s6.png is screenshot 6, and at most 5 are shown",)


def test_a_bad_screenshot_does_not_use_up_a_name(tmp_path: Path) -> None:
    _file(tmp_path, "a.png", png_bytes())
    _file(tmp_path, "c.png", png_bytes())
    images = read_store_images(tmp_path, {"store": {"screenshots": ["a.png", "b.png", "c.png"]}})
    assert [(s.path, s.asset) for s in images.screenshots] == [("a.png", "screenshot-1.png"),
                                                               ("c.png", "screenshot-2.png")]


def test_shapes_that_are_not_paths(tmp_path: Path) -> None:
    assert read_store_images(tmp_path, {"store": "icon.png"}).left_out == (
        "[tool.monorobot.store] must be a table with icon and screenshots",
    )
    images = read_store_images(tmp_path, {"store": {"icon": 3, "screenshots": "a.png"}})
    assert images.left_out == (
        '[tool.monorobot.store] icon must be a path, like "store/icon.png"',
        '[tool.monorobot.store] screenshots must be a list of paths, like ["store/screenshot-1.png"]',
    )

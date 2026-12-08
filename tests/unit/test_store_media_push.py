"""Store images on push: ``[tool.monorobot.store]`` goes up as release assets, and ``media``, against ``FakeGitHub``."""

from __future__ import annotations

from pathlib import Path

import pytest

from monorobot.packaging.install import read_manifest
from monorobot.packaging.store_media import MAX_IMAGE_BYTES, is_store_image, media_of
from monorobot.store.publish import publish
from monorobot.store.push import catalog_version_entry

from .store_api_fake import FakeStore, listing_store  # noqa: F401
from .store_helpers import FakeGitHub, local_server, make_ed25519_key, requires_sshsig  # noqa: F401
from .test_packaging_store_media import png_bytes
from .test_store_push_pull import _listed, _project, _push

pytestmark = requires_sshsig


@pytest.fixture
def gh(local_server, listing_store: FakeStore, tmp_path: Path) -> FakeGitHub:  # noqa: F811
    fake = FakeGitHub(local_server, login="wizard")
    fake.store = listing_store  # type: ignore[attr-defined]
    (tmp_path / "keys").mkdir()
    key, pub = make_ed25519_key(tmp_path / "keys", "monorobot_ed25519")
    fake.keys["wizard"] = [pub]
    fake.signing_key = key  # type: ignore[attr-defined]
    return fake


def _with_store(project: Path, files: dict[str, bytes], *, icon: str | None, screenshots: list[str]) -> Path:
    for rel, data in files.items():
        path = project / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    lines = ["", "[tool.monorobot.store]"]
    if icon is not None:
        lines.append(f'icon = "{icon}"')
    lines.append("screenshots = [" + ", ".join(f'"{s}"' for s in screenshots) + "]")
    py = project / "pyproject.toml"
    py.write_text(py.read_text(encoding="utf-8") + "\n".join(lines) + "\n", encoding="utf-8")
    return project


def _release_assets(gh: FakeGitHub, owner: str = "wizard", app: str = "demo_app") -> dict[str, dict]:
    release = gh.releases[(owner, app)][-1]
    return {a["name"]: a for a in release["assets"]}


def _uploads(gh: FakeGitHub) -> list[str]:
    return [c.rsplit(":", 1)[-1] for c in gh.calls if c.startswith("upload_asset")]


def test_push_uploads_the_store_images_under_their_names(gh: FakeGitHub, tmp_path: Path) -> None:
    icon, one, two = png_bytes(4, 4), png_bytes(8, 6), png_bytes(6, 8)
    project = _with_store(_project(tmp_path), {"store/icon.png": icon, "store/a.png": one, "shots/b.png": two},
                          icon="store/icon.png", screenshots=["store/a.png", "shots/b.png"])
    result = _push(gh, project, visibility="public")
    assert result.warnings == []
    assets = _release_assets(gh)
    assert list(assets) == [
        "demo_app-0.1.0.mrbot", "demo_app-0.1.0.mrbot.sig", "icon.png", "screenshot-1.png", "screenshot-2.png",
    ]
    assert {assets[n]["content_type"] for n in ("icon.png", "screenshot-1.png", "screenshot-2.png")} == {"image/png"}
    served = gh.server.root / "wizard" / "demo_app" / "releases" / "download" / "v0.1.0"
    assert [(served / n).read_bytes() for n in ("icon.png", "screenshot-1.png", "screenshot-2.png")] == [icon, one, two]

    entry = _listed(gh, result).get("wizard/demo_app")
    assert entry is not None
    listed = entry.versions["0.1.0"]
    assert listed.extra["media"] == {"icon": "icon.png", "screenshots": ["screenshot-1.png", "screenshot-2.png"]}
    assert listed.media is not None and listed.media.screenshots == ("screenshot-1.png", "screenshot-2.png")
    # The images ride beside the package; the package itself doesn't carry the store table's files.
    assert read_manifest(project / "dist" / "demo_app-0.1.0.mrbot").name == "demo_app"


def test_a_bad_image_is_left_out_with_a_warning(gh: FakeGitHub, tmp_path: Path) -> None:
    files = {
        "store/icon.jpg": b"\xff\xd8\xff\xe0 a jpeg",
        "store/big.png": png_bytes(pad=MAX_IMAGE_BYTES),
        "store/ok.png": png_bytes(),
    }
    project = _with_store(_project(tmp_path), files, icon="store/icon.jpg",
                          screenshots=["store/big.png", "store/ok.png"])
    result = _push(gh, project, visibility="public")
    assert len(result.warnings) == 2
    assert result.warnings[0].startswith("store/icon.jpg is not a PNG, so it is left out of the store page")
    assert result.warnings[1].startswith("store/big.png is over 2 MB, so it is left out of the store page")
    assert [n for n in _release_assets(gh) if not n.startswith("demo_app")] == ["screenshot-1.png"]
    assert (gh.server.root / "wizard" / "demo_app" / "releases" / "download" / "v0.1.0" / "screenshot-1.png"
            ).read_bytes() == files["store/ok.png"]
    entry = _listed(gh, result).get("wizard/demo_app")
    assert entry is not None and entry.versions["0.1.0"].extra["media"] == {
        "icon": None, "screenshots": ["screenshot-1.png"],
    }


def test_no_images_no_media(gh: FakeGitHub, tmp_path: Path) -> None:
    result = _push(gh, _project(tmp_path), visibility="public")
    assert list(_release_assets(gh)) == ["demo_app-0.1.0.mrbot", "demo_app-0.1.0.mrbot.sig"]
    entry = _listed(gh, result).get("wizard/demo_app")
    assert entry is not None and "media" not in entry.versions["0.1.0"].extra

    # A store table whose every image fails is the same: nothing uploaded, no media.
    other = _with_store(_project(tmp_path / "b", name="other_app"), {"store/x.png": b"not a png"},
                        icon="store/x.png", screenshots=[])
    result = _push(gh, other, visibility="public")
    assert len(result.warnings) == 1
    assert list(_release_assets(gh, app="other_app")) == ["other_app-0.1.0.mrbot", "other_app-0.1.0.mrbot.sig"]
    entry = _listed(gh, result).get("wizard/other_app")
    assert entry is not None and "media" not in entry.versions["0.1.0"].extra


def test_a_dry_run_reads_no_images(gh: FakeGitHub, tmp_path: Path) -> None:
    project = _with_store(_project(tmp_path), {"store/x.jpg": b"\xff\xd8\xff"}, icon="store/x.jpg", screenshots=[])
    result = _push(gh, project, visibility="public", dry_run=True)
    assert result.warnings == [] and _uploads(gh) == []


def test_a_listing_refresh_names_the_images_the_release_has(gh: FakeGitHub, tmp_path: Path) -> None:
    project = _with_store(_project(tmp_path), {"store/icon.png": png_bytes()}, icon="store/icon.png", screenshots=[])
    first = _push(gh, project, visibility="public", catalog=False)   # released, not listed
    assert first.listed is False
    (project / "store" / "icon.png").unlink()                 # the folder changed; the release did not
    again = _push(gh, project, visibility="public")
    assert again.uploaded is False
    entry = _listed(gh, again).get("wizard/demo_app")
    assert entry is not None and entry.versions["0.1.0"].extra["media"] == {"icon": "icon.png", "screenshots": []}


def test_a_relisted_package_keeps_its_entry(gh: FakeGitHub, tmp_path: Path) -> None:
    project = _project(tmp_path)
    _listed(gh, _push(gh, project, visibility="public"))
    # Images added to the release by hand later never rewrite a version already listed (versions are immutable).
    release = gh.releases[("wizard", "demo_app")][-1]
    release["assets"].append({"name": "icon.png", "size": 10})
    again = _push(gh, project, visibility="public")
    assert again.listed is True and again.uploaded is False


def test_make_public_lists_the_images_of_the_release(gh: FakeGitHub, tmp_path: Path) -> None:
    project = _with_store(_project(tmp_path), {"store/a.png": png_bytes(), "store/b.png": png_bytes(3, 3)},
                          icon=None, screenshots=["store/a.png", "store/b.png"])
    _push(gh, project, visibility="private")
    result = publish("wizard/demo_app", gh=gh, make_public=True, sleep=lambda _s: None)
    entry = _listed(gh, result).get("wizard/demo_app")
    assert entry is not None and entry.versions["0.1.0"].extra["media"] == {
        "icon": None, "screenshots": ["screenshot-1.png", "screenshot-2.png"],
    }


def test_catalog_version_entry_carries_media(gh: FakeGitHub, tmp_path: Path) -> None:
    result = _push(gh, _project(tmp_path), visibility="public")
    manifest = read_manifest(_project_tarball(tmp_path))
    fields = {"mrbot_url": result.mrbot_url, "sig_url": result.sig_url, "sha256": result.sha256,
              "size": result.size, "signed_by": "wizard", "private": False}
    media = {"icon": "icon.png", "screenshots": []}
    assert catalog_version_entry(manifest, **fields, media=media)["media"] == media
    assert "media" not in catalog_version_entry(manifest, **fields)


def _project_tarball(tmp_path: Path) -> Path:
    return tmp_path / "src" / "demo_app" / "dist" / "demo_app-0.1.0.mrbot"


def test_media_of_and_is_store_image() -> None:
    assert media_of([]) is None
    assert media_of(["demo-0.1.0.mrbot", "icon.jpg", "screenshot-6.png", "screenshot-0.png"]) is None
    assert media_of(["screenshot-3.png", "icon.png", "screenshot-1.png", "x.mrbot"]) == {
        "icon": "icon.png", "screenshots": ["screenshot-1.png", "screenshot-3.png"],
    }
    assert is_store_image(png_bytes()) and not is_store_image(b"\xff\xd8\xff\xe0")
    assert not is_store_image(png_bytes(pad=MAX_IMAGE_BYTES))

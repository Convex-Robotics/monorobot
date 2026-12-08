"""Edge cases of installing packages whose weights are referenced on the Hugging Face Hub."""

from __future__ import annotations

import errno
import hashlib
import os
import stat
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from monorobot.cli.init import init_project
from monorobot.packaging import install as install_module
from monorobot.packaging.build import build_mrbot
from monorobot.packaging.install import InstallError, install_mrbot, prefetch_weights, read_manifest
from monorobot.packaging.manifest import WeightEntry

from .hub_helpers import fake_hub  # noqa: F401 — fixture
from .mrbot_helpers import repack

MODEL = bytes(range(256)) * 4 * 1024
REF = "hf://acme/act/model.safetensors"
WEIGHT = "weights/model.safetensors"
APP = "edge_app"

posix_only = pytest.mark.skipif(os.name == "nt", reason="POSIX permissions, links and sparse files")


def _project(tmp_path: Path, weights: dict[str, str] | None = None) -> Path:
    project = init_project(APP, parent=tmp_path / "src")
    if weights:
        py = project / "pyproject.toml"
        lines = "".join(f'"{path}" = "{ref}"\n' for path, ref in weights.items())
        py.write_text(py.read_text() + "\n[tool.monorobot.weights]\n" + lines)
    return project


def _package(hub, tmp_path: Path, *, weights: dict[str, str] | None = None, **add_kw) -> Path:
    hub.add_file("acme/act", "model.safetensors", MODEL, **add_kw)
    return build_mrbot(_project(tmp_path, weights or {WEIGHT: REF}), out_dir=tmp_path / "dist")


def _plain_package(tmp_path: Path) -> Path:
    project = _project(tmp_path)
    (project / "weights").mkdir()
    (project / "weights" / "policy.pt").write_bytes(b"\x01\x02" * 2048)
    return build_mrbot(project, out_dir=tmp_path / "dist")


def _cache(tmp_path: Path) -> Path:
    return tmp_path / ".monorobot" / "cache"


def _apps(tmp_path: Path) -> Path:
    return tmp_path / "apps"


def _install(tarball: Path, tmp_path: Path, **kw):
    kw.setdefault("apps_root", _apps(tmp_path))
    kw.setdefault("cache_dir", _cache(tmp_path))
    return install_mrbot(tarball, **kw)


def _blob_of(tmp_path: Path, sha256: str) -> Path:
    return _cache(tmp_path) / "weights" / sha256


def _body_requests(cdn) -> list[tuple[str, dict[str, str]]]:
    return [(p, h) for p, h in cdn.requests if h.get("Range") != "bytes=0-0"]


def _leftovers(apps: Path) -> list[Path]:
    return list(apps.glob(".*.installing")) if apps.exists() else []


def _forget_requests(hub) -> None:
    hub.requests.clear()
    hub.cdn.requests.clear()


def _free_space(monkeypatch, free: int) -> None:
    usage = SimpleNamespace(total=10**13, used=10**13 - free, free=free)
    monkeypatch.setattr(install_module.shutil, "disk_usage", lambda _p: usage)


def _sparse_part(path: Path, size: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.truncate(size)
    if os.stat(path).st_blocks != 0:
        pytest.skip("this filesystem allocates blocks for a truncated file (no sparse files)")


def test_a_mirror_serving_bytes_itself_installs_without_touching_the_cdn(fake_hub, tmp_path: Path) -> None:  # noqa: F811
    tarball = _package(fake_hub, tmp_path)
    fake_hub.head_direct_200 = fake_hub.get_direct_200 = True
    _forget_requests(fake_hub)
    dest, manifest = _install(tarball, tmp_path)
    assert (dest / WEIGHT).read_bytes() == MODEL
    assert _blob_of(tmp_path, manifest.remote_weights[0].sha256).read_bytes() == MODEL
    assert fake_hub.cdn.requests == []
    gets = fake_hub.hub_requests(method="GET")
    assert gets, "the bytes must have come from the mirror itself"


def test_a_private_file_on_a_serving_mirror_sends_the_token_with_the_download(fake_hub, tmp_path: Path) -> None:  # noqa: F811
    token_file = tmp_path / ".hf" / "token"
    token_file.parent.mkdir(parents=True, exist_ok=True)
    token_file.write_text("hf_test")
    tarball = _package(fake_hub, tmp_path, private=True)
    fake_hub.head_direct_200 = fake_hub.get_direct_200 = True
    _forget_requests(fake_hub)
    dest, _ = _install(tarball, tmp_path)
    assert (dest / WEIGHT).read_bytes() == MODEL
    assert fake_hub.cdn.requests == []
    gets = fake_hub.hub_requests(method="GET")
    assert gets and all(h.get("Authorization") == "Bearer hf_test" for _m, _p, h in gets)


def _app_appears_during_fetch(monkeypatch, dest: Path) -> None:
    real = install_module.fetch_weights

    def racing(*args, **kwargs):
        dest.mkdir(parents=True)
        (dest / "mine.txt").write_text("installed by someone else")
        return real(*args, **kwargs)

    monkeypatch.setattr(install_module, "fetch_weights", racing)


def test_an_app_that_appears_during_the_download_is_left_alone(fake_hub, tmp_path: Path, monkeypatch) -> None:  # noqa: F811
    tarball = _package(fake_hub, tmp_path)
    dest = _apps(tmp_path) / APP
    _app_appears_during_fetch(monkeypatch, dest)
    with pytest.raises(InstallError, match="appeared while this install was running. Pass --force"):
        _install(tarball, tmp_path)
    assert [p.name for p in dest.iterdir()] == ["mine.txt"]
    assert (dest / "mine.txt").read_text() == "installed by someone else"
    assert not dest.with_name(APP + ".backup").exists()
    assert _leftovers(_apps(tmp_path)) == []
    sha = read_manifest(tarball).remote_weights[0].sha256
    assert _blob_of(tmp_path, sha).read_bytes() == MODEL


def test_force_replaces_an_app_that_appeared_during_the_download(fake_hub, tmp_path: Path, monkeypatch) -> None:  # noqa: F811
    tarball = _package(fake_hub, tmp_path)
    dest = _apps(tmp_path) / APP
    _app_appears_during_fetch(monkeypatch, dest)
    installed, _ = _install(tarball, tmp_path, force=True)
    assert installed == dest.resolve()
    assert (dest / WEIGHT).read_bytes() == MODEL and not (dest / "mine.txt").exists()
    backup = dest.with_name(APP + ".backup")
    assert (backup / "mine.txt").read_text() == "installed by someone else"
    assert _leftovers(_apps(tmp_path)) == []


def test_an_app_without_referenced_weights_installs_on_a_nearly_full_disk(tmp_path: Path, monkeypatch) -> None:
    tarball = _plain_package(tmp_path)
    _free_space(monkeypatch, 1024)
    dest, manifest = _install(tarball, tmp_path)
    assert manifest.remote_weights == [] and manifest.weights
    assert (dest / "weights" / "policy.pt").read_bytes() == b"\x01\x02" * 2048


@pytest.mark.parametrize("full", ["apps", "cache"])
def test_apps_on_another_disk_get_their_own_space_check(fake_hub, tmp_path: Path, monkeypatch, full: str) -> None:  # noqa: F811
    tarball = _package(fake_hub, tmp_path)
    cache, apps = _cache(tmp_path), _apps(tmp_path).resolve()
    unpacked = install_module._sum_member_sizes(tarball)
    margin = install_module._SPACE_MARGIN
    # Enough for the unpacked app but not for its own copy of the weights / not enough for the download.
    tight = {"apps": unpacked + margin + len(MODEL) - 1, "cache": margin + len(MODEL) - 1}[full]
    probed: list[Path] = []

    def fake_free_and_device(path: Path) -> tuple[int, int, Path]:
        path = Path(path)
        probed.append(path)
        is_cache = path.resolve() == cache.resolve()
        tiny = is_cache == (full == "cache")
        return (tight if tiny else 10**13), (1 if is_cache else 2), path

    monkeypatch.setattr(install_module, "_free_and_device", fake_free_and_device)
    _forget_requests(fake_hub)
    with pytest.raises(InstallError) as info:
        _install(tarball, tmp_path)
    message = str(info.value)
    named, other = (apps, cache) if full == "apps" else (cache, apps)
    assert f"is free on the disk holding {named}." in message
    assert str(other) not in message
    assert len(probed) == 2
    assert fake_hub.cdn.requests == [] and fake_hub.requests == []
    assert not (_apps(tmp_path) / APP).exists()


@posix_only
def test_a_sparse_part_counts_only_its_allocated_bytes(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    entry = WeightEntry(path=WEIGHT, size=3 * 1024**2, sha256="ab" * 32)
    part = cache / "weights" / f"{entry.sha256}.part"
    assert install_module._partial_bytes(cache, entry) == 0
    _sparse_part(part, entry.size)
    assert install_module._partial_bytes(cache, entry) == 0


@posix_only
def test_written_part_bytes_count_but_never_more_than_the_file(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    entry = WeightEntry(path=WEIGHT, size=3 * 1024**2, sha256="cd" * 32)
    part = cache / "weights" / f"{entry.sha256}.part"
    part.parent.mkdir(parents=True)
    part.write_bytes(b"\x07" * 1024**2)
    assert 1024**2 <= install_module._partial_bytes(cache, entry) < entry.size
    part.write_bytes(b"\x07" * (4 * 1024**2))
    assert install_module._partial_bytes(cache, entry) == entry.size


@posix_only
def test_a_preallocated_sparse_part_does_not_shrink_the_space_needed(fake_hub, tmp_path: Path, monkeypatch) -> None:  # noqa: F811
    tarball = _package(fake_hub, tmp_path)
    entry = read_manifest(tarball).remote_weights[0]
    _sparse_part(_cache(tmp_path) / "weights" / f"{entry.sha256}.part", entry.size)
    unpacked = install_module._sum_member_sizes(tarball)
    # One byte short of the full download: it fits only if the sparse part were (wrongly) counted as downloaded.
    _free_space(monkeypatch, unpacked + install_module._SPACE_MARGIN + entry.size - 1)
    _forget_requests(fake_hub)
    with pytest.raises(InstallError, match="for the app and its weights but only"):
        _install(tarball, tmp_path)
    assert _body_requests(fake_hub.cdn) == []
    assert not (_apps(tmp_path) / APP).exists()


def test_two_paths_to_one_file_download_once_and_count_once(fake_hub, tmp_path: Path, monkeypatch) -> None:  # noqa: F811
    weights = {WEIGHT: REF, "weights/copy/model.safetensors": REF}
    tarball = _package(fake_hub, tmp_path, weights=weights)
    manifest = read_manifest(tarball)
    assert len(manifest.remote_weights) == 2 and len({w.sha256 for w in manifest.remote_weights}) == 1
    plan = install_module.plan_weights(manifest, cache_dir=_cache(tmp_path))
    assert len(plan.needed) == 2 and len(plan.missing) == 1 and plan.download_bytes == len(MODEL)
    # Exactly one copy of the weights plus the app plus the margin: counting the file twice would refuse.
    _free_space(monkeypatch, len(MODEL) + install_module._sum_member_sizes(tarball) + install_module._SPACE_MARGIN)
    _forget_requests(fake_hub)
    dest, _ = _install(tarball, tmp_path)
    for rel in weights:
        assert (dest / rel).read_bytes() == MODEL
    assert len(_body_requests(fake_hub.cdn)) == 1
    assert len(fake_hub.hub_requests(method="HEAD")) == 1
    if os.name != "nt" and os.geteuid() != 0:
        blob = _blob_of(tmp_path, manifest.remote_weights[0].sha256)
        assert {os.stat(dest / rel).st_ino for rel in weights} == {os.stat(blob).st_ino}


@posix_only
def test_as_root_the_app_gets_its_own_read_only_copy(fake_hub, tmp_path: Path, monkeypatch) -> None:  # noqa: F811
    tarball = _package(fake_hub, tmp_path)
    monkeypatch.setattr(install_module.os, "geteuid", lambda: 0)
    dest, manifest = _install(tarball, tmp_path)
    placed = dest / WEIGHT
    blob = _blob_of(tmp_path, manifest.remote_weights[0].sha256)
    assert placed.read_bytes() == MODEL
    assert os.stat(placed).st_ino != os.stat(blob).st_ino
    assert os.stat(blob).st_nlink == 1
    assert stat.S_IMODE(os.stat(placed).st_mode) & 0o222 == 0


@posix_only
def test_as_root_the_space_check_counts_the_apps_own_copy(fake_hub, tmp_path: Path, monkeypatch) -> None:  # noqa: F811
    tarball = _package(fake_hub, tmp_path)
    monkeypatch.setattr(install_module.os, "geteuid", lambda: 0)          # placement will copy, not link
    unpacked = install_module._sum_member_sizes(tarball)
    # One byte short of: the download in the cache + the app's copy of it + the unpacked app + the margin.
    _free_space(monkeypatch, 2 * len(MODEL) + unpacked + install_module._SPACE_MARGIN - 1)
    _forget_requests(fake_hub)
    with pytest.raises(InstallError, match="for the app and its weights but only"):
        _install(tarball, tmp_path)
    assert _body_requests(fake_hub.cdn) == []


@posix_only
@pytest.mark.parametrize("code", [errno.EXDEV, errno.EPERM, errno.EACCES, errno.EMLINK], ids=errno.errorcode.get)
def test_a_failed_hardlink_falls_back_to_a_read_only_copy(fake_hub, tmp_path: Path, monkeypatch, code: int) -> None:  # noqa: F811
    tarball = _package(fake_hub, tmp_path)
    attempts: list[str] = []

    def no_link(_src, dst, **_kw):
        attempts.append(str(dst))
        raise OSError(code, os.strerror(code))

    monkeypatch.setattr(install_module.os, "link", no_link)
    dest, manifest = _install(tarball, tmp_path)
    placed = dest / WEIGHT
    blob = _blob_of(tmp_path, manifest.remote_weights[0].sha256)
    if os.geteuid() != 0:
        assert attempts, "a hardlink should have been tried first"
    assert placed.read_bytes() == MODEL
    assert os.stat(placed).st_ino != os.stat(blob).st_ino
    assert stat.S_IMODE(os.stat(placed).st_mode) & 0o222 == 0


@posix_only
@pytest.mark.parametrize("code", [errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC)], ids=["ENOSPC", "EDQUOT"])
def test_disk_full_while_copying_leaves_the_installed_app_alone(
    fake_hub, tmp_path: Path, monkeypatch, code: int,  # noqa: F811
) -> None:
    tarball = _package(fake_hub, tmp_path)
    dest, _ = _install(tarball, tmp_path)
    (dest / "notes.txt").write_text("keep me")
    monkeypatch.setattr(install_module.os, "geteuid", lambda: 0)          # copy, don't link
    copies: list[int] = []

    def fill_up(src, dst, length=0):
        copies.append(length)
        dst.write(src.read(4096))
        raise OSError(code, os.strerror(code))

    monkeypatch.setattr(install_module.shutil, "copyfileobj", fill_up)
    with pytest.raises(InstallError, match=f"disk filled up while placing {WEIGHT} — free some space"):
        _install(tarball, tmp_path, force=True)
    assert copies
    assert (dest / "notes.txt").read_text() == "keep me"
    assert (dest / WEIGHT).read_bytes() == MODEL
    assert not dest.with_name(APP + ".backup").exists()
    assert _leftovers(_apps(tmp_path)) == []


def _blob(tmp_path: Path, path: str = WEIGHT, data: bytes = b"weights!" * 64) -> tuple[Path, WeightEntry]:
    sha = hashlib.sha256(data).hexdigest()
    blob = tmp_path / "cache" / "weights" / sha
    blob.parent.mkdir(parents=True)
    blob.write_bytes(data)
    os.chmod(blob, 0o444)
    return blob, WeightEntry(path=path, size=len(data), sha256=sha)


@posix_only
@pytest.mark.parametrize(
    ("path", "linked"),
    [(WEIGHT, "weights"), ("weights/act/model.safetensors", "weights/act")],
)
def test_place_refuses_a_symlinked_folder_on_the_way(tmp_path: Path, path: str, linked: str) -> None:
    blob, entry = _blob(tmp_path, path)
    root, outside = tmp_path / "root", tmp_path / "outside"
    outside.mkdir()
    (root / linked).parent.mkdir(parents=True, exist_ok=True)
    os.symlink(outside, root / linked)
    with pytest.raises(InstallError, match=f"{linked.rsplit('/', 1)[-1]!r} in the package is not a plain folder"):
        install_module._place(blob, root, entry)
    assert list(outside.iterdir()) == []
    assert os.stat(blob).st_nlink == 1


def test_place_refuses_a_file_where_a_folder_goes(tmp_path: Path) -> None:
    blob, entry = _blob(tmp_path)
    root = tmp_path / "root"
    root.mkdir()
    (root / "weights").write_bytes(b"not a folder")
    with pytest.raises(InstallError, match="'weights' in the package is not a plain folder"):
        install_module._place(blob, root, entry)
    assert (root / "weights").read_bytes() == b"not a folder"


@posix_only
@pytest.mark.parametrize("link_works", [True, False], ids=["link", "exdev"])
@pytest.mark.parametrize("dangling", [False, True], ids=["to-a-file", "dangling"])
def test_place_never_writes_through_a_symlink_at_the_target(
    tmp_path: Path, monkeypatch, link_works: bool, dangling: bool,
) -> None:
    blob, entry = _blob(tmp_path)
    root = tmp_path / "root"
    (root / "weights").mkdir(parents=True)
    outside = tmp_path / "outside.txt"
    if not dangling:
        outside.write_bytes(b"precious")
        os.chmod(outside, 0o644)
    os.symlink(outside, root / WEIGHT)
    if not link_works:
        def no_link(_src, _dst, **_kw):
            raise OSError(errno.EXDEV, "Invalid cross-device link")
        monkeypatch.setattr(install_module.os, "link", no_link)
    with pytest.raises(InstallError, match=f"the package also contains a file at {WEIGHT!r}"):
        install_module._place(blob, root, entry)
    assert os.path.islink(root / WEIGHT)
    if dangling:
        assert not os.path.lexists(outside)
    else:
        assert outside.read_bytes() == b"precious"
        st = os.stat(outside)
        assert st.st_nlink == 1 and stat.S_IMODE(st.st_mode) == 0o644
    assert os.stat(blob).st_nlink == 1


def test_a_symlink_member_is_refused_before_any_hub_or_cdn_request(fake_hub, tmp_path: Path) -> None:  # noqa: F811
    tarball = _package(fake_hub, tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    hostile = repack(tarball, tmp_path / "hostile.mrbot", links=[("weights", tarfile.SYMTYPE, str(outside))])
    _forget_requests(fake_hub)
    refusal = "links are not allowed in a .mrbot — refusing symlink 'weights'"
    with pytest.raises(InstallError, match=refusal):
        _install(hostile, tmp_path)
    with pytest.raises(InstallError, match=refusal):
        prefetch_weights(hostile, cache_dir=_cache(tmp_path))
    assert fake_hub.requests == [] and fake_hub.cdn.requests == []
    assert list(outside.iterdir()) == []
    assert not (_cache(tmp_path) / "weights").exists()
    assert not (_apps(tmp_path) / APP).exists() and _leftovers(_apps(tmp_path)) == []


def test_an_internal_hardlink_installs_when_no_weights_are_referenced(tmp_path: Path) -> None:
    tarball = _plain_package(tmp_path)
    legacy = repack(tarball, tmp_path / "legacy.mrbot", links=[("main_copy.py", tarfile.LNKTYPE, "main.py")])
    dest, manifest = _install(legacy, tmp_path)
    assert manifest.remote_weights == []
    original = (dest / "main.py").read_bytes()
    assert original and (dest / "main_copy.py").read_bytes() == original


def test_the_same_hardlink_is_refused_when_weights_are_referenced(fake_hub, tmp_path: Path) -> None:  # noqa: F811
    tarball = _package(fake_hub, tmp_path)
    hostile = repack(tarball, tmp_path / "hostile.mrbot", links=[("main_copy.py", tarfile.LNKTYPE, "main.py")])
    _forget_requests(fake_hub)
    with pytest.raises(InstallError, match="links are not allowed in a .mrbot — refusing hardlink 'main_copy.py'"):
        _install(hostile, tmp_path)
    assert fake_hub.requests == [] and fake_hub.cdn.requests == []
    assert not (_apps(tmp_path) / APP).exists() and _leftovers(_apps(tmp_path)) == []

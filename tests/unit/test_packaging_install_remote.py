"""Installing packages whose weights are referenced on the Hugging Face Hub (fake Hub, two origins)."""

from __future__ import annotations

import errno
import os
import stat
from pathlib import Path

import pytest

from monorobot.cli.init import init_project
from monorobot.packaging import install as install_module
from monorobot.packaging.build import build_mrbot
from monorobot.packaging.install import InstallError, install_mrbot, prefetch_weights
from monorobot.packaging.manifest import Manifest

from .hub_helpers import fake_hub  # noqa: F401 — fixture
from .mrbot_helpers import repack

MODEL = bytes(range(256)) * 12 * 1024          # 3 MiB, several read blocks


def _project(tmp_path: Path, name: str = "remote_app", ref: str = "hf://acme/act/model.safetensors") -> Path:
    project = init_project(name, parent=tmp_path / "src")
    (project / "weights").mkdir()
    (project / "weights" / "config.json").write_bytes(b'{"chunk": 50}')
    py = project / "pyproject.toml"
    py.write_text(py.read_text() + f'\n[tool.monorobot.weights]\n"weights/model.safetensors" = "{ref}"\n')
    return project


def _package(fake, tmp_path: Path, name: str = "remote_app", **kw) -> Path:
    fake.add_file("acme/act", "model.safetensors", MODEL, **kw)
    return build_mrbot(_project(tmp_path, name, ref="hf://acme/act/model.safetensors"), out_dir=tmp_path / "dist")


def _cache(tmp_path: Path) -> Path:
    return tmp_path / ".monorobot" / "cache"


def _apps(tmp_path: Path) -> Path:
    return tmp_path / "apps"


def _install(tarball: Path, tmp_path: Path, **kw):
    kw.setdefault("apps_root", _apps(tmp_path))
    return install_mrbot(tarball, **kw)


def _body_requests(cdn) -> list[tuple[str, dict[str, str]]]:
    return [(p, h) for p, h in cdn.requests if h.get("Range") != "bytes=0-0"]


def test_install_fetches_into_the_cache_and_hardlinks(fake_hub, tmp_path: Path) -> None:  # noqa: F811
    tarball = _package(fake_hub, tmp_path)
    lines: list[str] = []
    dest, manifest = _install(tarball, tmp_path, log=lines.append)
    placed = dest / "weights" / "model.safetensors"
    blob = _cache(tmp_path) / "weights" / manifest.remote_weights[0].sha256
    assert placed.read_bytes() == MODEL and (dest / "weights" / "config.json").is_file()
    assert os.stat(placed).st_ino == os.stat(blob).st_ino
    if os.name != "nt":
        assert stat.S_IMODE(os.stat(blob).st_mode) == 0o444
    assert any("downloading weights/model.safetensors" in line for line in lines)
    assert all("Authorization" not in h for _p, h in fake_hub.cdn.requests)
    assert not list(_apps(tmp_path).glob(".*.installing"))


def test_on_step_names_the_weights_before_the_download_then_the_install(
    fake_hub, tmp_path: Path,  # noqa: F811
) -> None:
    tarball = _package(fake_hub, tmp_path)
    heard: list[tuple[str, int]] = []
    _install(tarball, tmp_path, on_step=lambda name: heard.append((name, len(_body_requests(fake_hub.cdn)))))
    assert heard == [("weights", 0), ("install", len(_body_requests(fake_hub.cdn)))]
    assert len(_body_requests(fake_hub.cdn)) > 0


def test_a_second_app_sharing_the_weights_downloads_nothing(fake_hub, tmp_path: Path) -> None:  # noqa: F811
    first = _package(fake_hub, tmp_path, "first_app")
    second = build_mrbot(_project(tmp_path, "second_app"), out_dir=tmp_path / "dist")
    _install(first, tmp_path)
    before_cdn, before_hub = len(fake_hub.cdn.requests), len(fake_hub.requests)
    dest, _ = _install(second, tmp_path)
    assert (len(fake_hub.cdn.requests), len(fake_hub.requests)) == (before_cdn, before_hub)
    assert (dest / "weights" / "model.safetensors").read_bytes() == MODEL


def test_reinstall_works_offline_from_the_cache(fake_hub, tmp_path: Path, monkeypatch) -> None:  # noqa: F811
    tarball = _package(fake_hub, tmp_path)
    _install(tarball, tmp_path)
    monkeypatch.setenv("HF_ENDPOINT", "http://127.0.0.1:9")            # the Hub is gone
    dest, _ = _install(tarball, tmp_path, force=True)
    assert (dest / "weights" / "model.safetensors").read_bytes() == MODEL


def test_prefetch_then_install_offline(fake_hub, tmp_path: Path, monkeypatch) -> None:  # noqa: F811
    tarball = _package(fake_hub, tmp_path)
    manifest, plan = prefetch_weights(tarball, cache_dir=_cache(tmp_path))
    assert [w.path for w in plan.missing] == ["weights/model.safetensors"]
    assert not _apps(tmp_path).exists()
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    dest, _ = _install(tarball, tmp_path)
    assert (dest / "weights" / "model.safetensors").read_bytes() == MODEL


def test_corrupt_cached_blob_is_downloaded_again(fake_hub, tmp_path: Path) -> None:  # noqa: F811
    tarball = _package(fake_hub, tmp_path)
    _, manifest = _install(tarball, tmp_path)
    blob = _cache(tmp_path) / "weights" / manifest.remote_weights[0].sha256
    os.chmod(blob, 0o644)
    blob.write_bytes(b"x" * len(MODEL))
    dest, _ = _install(tarball, tmp_path, force=True)
    assert (dest / "weights" / "model.safetensors").read_bytes() == MODEL


def test_link_failure_falls_back_to_a_private_copy(fake_hub, tmp_path: Path, monkeypatch) -> None:  # noqa: F811
    tarball = _package(fake_hub, tmp_path)

    def no_link(_src, _dst, **_kw):
        raise OSError(errno.EXDEV, "Invalid cross-device link")

    monkeypatch.setattr(install_module.os, "link", no_link)
    dest, manifest = _install(tarball, tmp_path)
    placed = dest / "weights" / "model.safetensors"
    blob = _cache(tmp_path) / "weights" / manifest.remote_weights[0].sha256
    assert placed.read_bytes() == MODEL and os.stat(placed).st_ino != os.stat(blob).st_ino


def test_existing_app_without_force_is_refused_before_any_download(fake_hub, tmp_path: Path) -> None:  # noqa: F811
    tarball = _package(fake_hub, tmp_path)
    fake_hub.requests.clear()                       # forget the build's own lookup
    (_apps(tmp_path) / "remote_app").mkdir(parents=True)
    with pytest.raises(InstallError, match="already exists"):
        _install(tarball, tmp_path)
    assert fake_hub.requests == [] and fake_hub.cdn.requests == []


def test_offline_install_is_explained_and_changes_nothing(fake_hub, tmp_path: Path, monkeypatch) -> None:  # noqa: F811
    tarball = _package(fake_hub, tmp_path)
    old = _apps(tmp_path) / "remote_app"
    old.mkdir(parents=True)
    (old / "main.py").write_text("old")
    monkeypatch.setenv("HF_ENDPOINT", "http://127.0.0.1:9")
    with pytest.raises(InstallError, match="can't be reached. Nothing was changed"):
        _install(tarball, tmp_path, force=True)
    assert (old / "main.py").read_text() == "old"
    assert not (_apps(tmp_path) / "remote_app.backup").exists()
    assert not list(_apps(tmp_path).glob(".*.installing"))


def test_hub_offline_flag_with_an_empty_cache(fake_hub, tmp_path: Path, monkeypatch) -> None:  # noqa: F811
    tarball = _package(fake_hub, tmp_path)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(InstallError, match="HF_HUB_OFFLINE is set"):
        _install(tarball, tmp_path)


def test_interrupted_download_resumes_and_never_touches_the_app(fake_hub, tmp_path: Path) -> None:  # noqa: F811
    tarball = _package(fake_hub, tmp_path)
    calls = [0]

    def interrupt(done: int, total: int | None) -> None:
        calls[0] += 1
        if calls[0] == 2:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        _install(tarball, tmp_path, progress=interrupt)
    assert not (_apps(tmp_path) / "remote_app").exists()
    assert not list(_apps(tmp_path).glob(".*.installing"))
    parts = list((_cache(tmp_path) / "weights").glob("*.part"))
    assert parts and 0 < parts[0].stat().st_size < len(MODEL)
    fake_hub.cdn.requests.clear()
    dest, _ = _install(tarball, tmp_path)
    assert (dest / "weights" / "model.safetensors").read_bytes() == MODEL
    ranges = [h.get("Range", "") for _p, h in _body_requests(fake_hub.cdn)]
    assert ranges and ranges[0].startswith("bytes=") and not ranges[0].startswith("bytes=0-")


def test_not_enough_disk_space_is_refused_up_front(fake_hub, tmp_path: Path, monkeypatch) -> None:  # noqa: F811
    tarball = _package(fake_hub, tmp_path)

    class Usage:
        total, used, free = 10**12, 10**12, 1024

    monkeypatch.setattr(install_module.shutil, "disk_usage", lambda _p: Usage)
    with pytest.raises(InstallError, match=r"needs 3\.\d MB for the app and its weights but only 1 KB is free"):
        _install(tarball, tmp_path)
    assert _body_requests(fake_hub.cdn) == []


def test_private_weights_need_a_hugging_face_login(fake_hub, tmp_path: Path) -> None:  # noqa: F811
    project = _project(tmp_path, ref="hf://acme/secret/model.safetensors")
    fake_hub.add_file("acme/secret", "model.safetensors", MODEL, private=True)
    token_file = tmp_path / ".hf" / "token"
    token_file.parent.mkdir(parents=True, exist_ok=True)
    token_file.write_text("hf_test")
    tarball = build_mrbot(project, out_dir=tmp_path / "dist")
    token_file.unlink()
    with pytest.raises(InstallError, match="comes from acme/secret on Hugging Face: .*hf auth login"):
        _install(tarball, tmp_path)
    token_file.write_text("hf_test")
    dest, _ = _install(tarball, tmp_path)
    assert (dest / "weights" / "model.safetensors").read_bytes() == MODEL


def test_hub_serving_other_bytes_is_refused_before_downloading(fake_hub, tmp_path: Path) -> None:  # noqa: F811
    tarball = _package(fake_hub, tmp_path)

    def lie(m: Manifest) -> None:
        m.weights = [w if not w.remote else type(w)(w.path, w.size, "f" * 64, w.url) for w in m.weights]

    tampered = repack(tarball, tmp_path / "tampered.mrbot", mutate=lie)
    with pytest.raises(InstallError, match="different file for weights/model.safetensors"):
        _install(tampered, tmp_path)
    assert _body_requests(fake_hub.cdn) == []


def test_weights_removed_from_the_hub_are_explained(fake_hub, tmp_path: Path) -> None:  # noqa: F811
    tarball = _package(fake_hub, tmp_path)
    for repo in fake_hub.repos.values():
        for tree in repo.commits.values():
            tree.pop("model.safetensors", None)
    with pytest.raises(InstallError, match="no longer available on Hugging Face — ask the publisher"):
        _install(tarball, tmp_path)


def test_a_bundled_copy_is_verified_instead_of_downloaded(fake_hub, tmp_path: Path) -> None:  # noqa: F811
    tarball = _package(fake_hub, tmp_path)
    with_copy = repack(tarball, tmp_path / "copy.mrbot", extra={"weights/model.safetensors": MODEL})
    fake_hub.requests.clear()
    dest, _ = _install(with_copy, tmp_path)
    assert (dest / "weights" / "model.safetensors").read_bytes() == MODEL
    assert fake_hub.requests == [] and _body_requests(fake_hub.cdn) == []
    bad_copy = repack(tarball, tmp_path / "bad.mrbot", extra={"weights/model.safetensors": b"evil" * 10})
    with pytest.raises(InstallError, match="sha256 mismatch"):
        _install(bad_copy, tmp_path, force=True)


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({"weights/model.safetensors/inner.pt": b"x"}, "inside the weight file"),
        ({"Weights/Model.Safetensors": b"x"}, "collides with the weight .* on case-insensitive disks"),
    ],
)
def test_colliding_members_are_refused(fake_hub, tmp_path: Path, extra: dict, message: str) -> None:  # noqa: F811
    tarball = _package(fake_hub, tmp_path)
    hostile = repack(tarball, tmp_path / "hostile.mrbot", extra=extra)
    with pytest.raises(InstallError, match=message):
        _install(hostile, tmp_path)
    assert not (_apps(tmp_path) / "remote_app").exists()


def test_a_file_where_the_weight_folder_goes_is_refused(fake_hub, tmp_path: Path) -> None:  # noqa: F811
    fake_hub.add_file("acme/act", "model.safetensors", MODEL)
    project = init_project("nested_app", parent=tmp_path / "src")
    py = project / "pyproject.toml"
    py.write_text(py.read_text() + '\n[tool.monorobot.weights]\n"weights/act/model.safetensors" = '
                  '"hf://acme/act/model.safetensors"\n')
    tarball = build_mrbot(project, out_dir=tmp_path / "dist")
    hostile = repack(tarball, tmp_path / "hostile.mrbot", extra={"weights/act": b"not a folder"})
    fake_hub.cdn.requests.clear()
    with pytest.raises(InstallError, match="where the folder of"):
        _install(hostile, tmp_path)
    assert _body_requests(fake_hub.cdn) == []


@pytest.mark.skipif(os.name == "nt", reason="POSIX permissions")
def test_a_cache_blob_others_can_write_is_refused(fake_hub, tmp_path: Path) -> None:  # noqa: F811
    tarball = _package(fake_hub, tmp_path)
    _, manifest = _install(tarball, tmp_path)
    blob = _cache(tmp_path) / "weights" / manifest.remote_weights[0].sha256
    os.chmod(blob, 0o666)
    with pytest.raises(InstallError, match="writable by other users"):
        _install(tarball, tmp_path, force=True)


def test_a_resumed_download_says_so(fake_hub, tmp_path: Path) -> None:  # noqa: F811
    tarball = _package(fake_hub, tmp_path)
    calls = [0]

    def interrupt(_done: int, _total: int | None) -> None:
        calls[0] += 1
        if calls[0] == 2:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        _install(tarball, tmp_path, progress=interrupt)
    lines: list[str] = []
    _install(tarball, tmp_path, log=lines.append)
    resumed = [line for line in lines if "resuming weights/model.safetensors" in line]
    assert resumed and "of 3.1 MB already downloaded" in resumed[0]
    assert not any(line.strip().startswith("downloading weights/") for line in lines)


def test_install_errors_read_as_one_clean_sentence(fake_hub, tmp_path: Path) -> None:  # noqa: F811
    project = _project(tmp_path, ref="hf://acme/secret/model.safetensors")
    fake_hub.add_file("acme/secret", "model.safetensors", MODEL, private=True)
    token_file = tmp_path / ".hf" / "token"
    token_file.parent.mkdir(parents=True, exist_ok=True)
    token_file.write_text("hf_test")
    tarball = build_mrbot(project, out_dir=tmp_path / "dist")
    token_file.unlink()
    with pytest.raises(InstallError) as excinfo:
        _install(tarball, tmp_path)
    text = str(excinfo.value)
    assert "hf auth login" in text and text.endswith("Nothing was changed.")
    assert ".." not in text and "datasets/" not in text     # the dataset hint is for authors, not installers

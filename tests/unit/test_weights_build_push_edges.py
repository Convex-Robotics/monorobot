"""Edge cases for referenced weights across parse, build and push."""

from __future__ import annotations

import os
import tarfile
from pathlib import Path

import pytest

from monorobot.cli.init import init_project
from monorobot.packaging import build as build_module
from monorobot.packaging.build import BuildError, build_mrbot
from monorobot.packaging.install import install_mrbot
from monorobot.packaging.manifest import MANIFEST_FILENAME, Manifest
from monorobot.packaging.remote import HFRef, RemoteRefError, parse_pinned_url, parse_reference
from monorobot.store import push as push_module
from monorobot.store.errors import StoreError
from monorobot.store.push import push

from .hub_helpers import fake_hub, git_sha1, no_sleep  # noqa: F401 — fixtures / helpers
from .store_helpers import FakeGitHub, LocalServer, local_server, make_ed25519_key, requires_sshsig  # noqa: F401

MODEL = bytes(range(256)) * 512                 # 128 KiB, stored as an LFS file on the fake Hub
COMMIT = "607a30d783dfa663caf39e06633721c8d4cfcd7e"


def _project(tmp_path: Path, name: str = "edge_app", refs: dict[str, str] | None = None) -> Path:
    project = init_project(name, parent=tmp_path / "src")
    if refs:
        lines = "".join(f'"{path}" = "{ref}"\n' for path, ref in refs.items())
        py = project / "pyproject.toml"
        py.write_text(py.read_text() + f"\n[tool.monorobot.weights]\n{lines}")
    return project


def _members(tarball: Path) -> dict[str, tarfile.TarInfo]:
    with tarfile.open(tarball, "r:gz") as tar:
        return {m.name: m for m in tar.getmembers()}


def _manifest(tarball: Path) -> Manifest:
    with tarfile.open(tarball, "r:gz") as tar:
        stream = tar.extractfile(MANIFEST_FILENAME)
        assert stream is not None
        return Manifest.from_json(stream.read().decode())


def _token_file(tmp_path: Path) -> None:
    # conftest points HF_HOME at tmp_path/.hf; this is where `hf auth login` would write.
    path = tmp_path / ".hf" / "token"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("hf_test")


def _bump_version(project: Path, version: str) -> None:
    py = project / "pyproject.toml"
    text = py.read_text()
    assert 'version = "0.1.0"' in text
    py.write_text(text.replace('version = "0.1.0"', f'version = "{version}"', 1))


def _github_mutations(gh: FakeGitHub) -> list[str]:
    prefixes = ("create_repo", "create_org_repo", "create_release", "upload_asset", "publish_release",
                "set_repo_visibility")
    return [c for c in gh.calls if c.startswith(prefixes)]


@pytest.fixture
def gh(local_server: LocalServer, tmp_path: Path) -> FakeGitHub:  # noqa: F811
    """A FakeGitHub whose login has a registered signing key (pushes sign like real ones)."""
    fake = FakeGitHub(local_server, login="wizard")
    (tmp_path / "keys").mkdir()
    key, pub = make_ed25519_key(tmp_path / "keys", "monorobot_ed25519")
    fake.keys["wizard"] = [pub]
    fake.signing_key = key  # type: ignore[attr-defined]
    return fake


@pytest.fixture
def gh_unsigned(local_server: LocalServer) -> FakeGitHub:  # noqa: F811
    """A FakeGitHub for pushes that never reach signing (no ssh-keygen needed)."""
    fake = FakeGitHub(local_server, login="wizard")
    return fake


def _push(gh: FakeGitHub, source: Path, **kw):
    kw.setdefault("visibility", "public")
    kw.setdefault("catalog", False)
    if "sign" not in kw:
        kw.setdefault("key_path", gh.signing_key)  # type: ignore[attr-defined]
    return push(source, gh=gh, sleep=no_sleep, **kw)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("https://huggingface.co/acme/repo/blob/refs/pr/3/model.safetensors",
         HFRef("model", "acme/repo", "refs/pr/3", "model.safetensors")),
        ("https://huggingface.co/acme/repo/resolve/refs/pr/3/model.safetensors?download=true",
         HFRef("model", "acme/repo", "refs/pr/3", "model.safetensors")),
        ("https://huggingface.co/acme/repo/resolve/refs/convert/parquet/a/b.pq",
         HFRef("model", "acme/repo", "refs/convert/parquet", "a/b.pq")),
        ("https://hf.co/datasets/acme/calib/raw/refs/convert/parquet/default/train/0000.parquet",
         HFRef("dataset", "acme/calib", "refs/convert/parquet", "default/train/0000.parquet")),
        ("https://huggingface.co/acme/repo/blob/refs/pr/12/sub%20dir/m.pt",
         HFRef("model", "acme/repo", "refs/pr/12", "sub dir/m.pt")),
    ],
)
def test_pasted_links_with_special_refs_keep_the_ref_whole(text: str, expected: HFRef) -> None:
    ref = parse_reference(text)
    assert ref == expected
    # The ref travels to the Hub as ONE quoted segment, not as extra path components.
    assert f"/resolve/{expected.revision.replace('/', '%2F')}/" in ref.resolve_path()


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("https://huggingface.co/acme/repo/blob/refs/pr/3", "names a repo, not a file"),
        ("https://huggingface.co/acme/repo/blob/refs/pr/3x/model.safetensors", "can't tell where the revision"),
        ("https://huggingface.co/acme/repo/resolve/refs/convert/parquet", "names a repo, not a file"),
    ],
)
def test_pasted_special_ref_links_without_a_clean_file_are_refused(text: str, message: str) -> None:
    with pytest.raises(RemoteRefError, match=message):
        parse_reference(text)


@pytest.mark.parametrize(
    ("text", "repo_id"),
    [
        ("hf://acme/_internal/m.pt", "acme/_internal"),
        ("hf://acme/internal_/m.pt", "acme/internal_"),
        ("hf://_acme/repo/m.pt", "_acme/repo"),
        ("https://huggingface.co/acme/_internal/resolve/main/m.pt", "acme/_internal"),
    ],
)
def test_repo_names_starting_or_ending_with_underscore_parse(text: str, repo_id: str) -> None:
    ref = parse_reference(text)
    assert ref.repo_id == repo_id and ref.path == "m.pt"
    pinned = ref.at(COMMIT)
    assert parse_pinned_url(pinned.url) == pinned


@pytest.mark.parametrize(
    "text",
    [
        "hf://acme/-x/m.pt",
        "hf://acme/x./m.pt",
        "hf://-acme/repo/m.pt",
        "hf://acme./repo/m.pt",
        "https://huggingface.co/acme/-x/resolve/main/m.pt",
        "https://huggingface.co/acme/x./blob/main/m.pt",
    ],
)
def test_repo_names_starting_with_dash_or_ending_with_dot_are_refused(text: str) -> None:
    with pytest.raises(RemoteRefError, match="is not a valid Hugging Face repo name"):
        parse_reference(text)


def test_build_pins_a_pasted_pr_link_to_the_pr_commit(fake_hub, tmp_path: Path) -> None:  # noqa: F811
    fake_hub.add_file("acme/repo", "model.safetensors", b"main bytes" * 100)          # main has other bytes
    sha, pr_commit = fake_hub.add_file("acme/repo", "model.safetensors", MODEL, rev="refs/pr/3")
    link = "https://huggingface.co/acme/repo/blob/refs/pr/3/model.safetensors"
    project = _project(tmp_path, refs={"weights/model.safetensors": link})
    manifest = _manifest(build_mrbot(project))
    (entry,) = manifest.remote_weights
    assert (entry.sha256, entry.size) == (sha, len(MODEL))
    assert entry.url == f"https://huggingface.co/acme/repo/resolve/{pr_commit}/model.safetensors"
    assert any("/resolve/refs%2Fpr%2F3/model.safetensors" in path for _m, path, _h in fake_hub.requests)


@pytest.mark.skipif(not hasattr(os, "link"), reason="needs hard links")
def test_hardlinked_project_files_are_packaged_as_regular_files_and_install(
    fake_hub, tmp_path: Path,  # noqa: F811
) -> None:
    fake_hub.add_file("acme/act", "model.safetensors", MODEL)
    # A referenced weight makes install refuse ANY link member, so this also proves build wrote none.
    project = _project(tmp_path, refs={"weights/model.safetensors": "hf://acme/act/model.safetensors"})
    weights = project / "weights"
    weights.mkdir()
    payload = b"checkpoint-10" * 300
    (weights / "epoch_10.pt").write_bytes(payload)
    os.link(weights / "epoch_10.pt", weights / "best.pt")        # a trainer hard-linking its best checkpoint
    assert os.stat(weights / "best.pt").st_ino == os.stat(weights / "epoch_10.pt").st_ino

    tarball = build_mrbot(project, out_dir=tmp_path / "dist")
    members = _members(tarball)
    for name in ("weights/best.pt", "weights/epoch_10.pt"):
        assert members[name].type == tarfile.REGTYPE and members[name].size == len(payload)
    assert not any(m.islnk() or m.issym() for m in members.values())
    bundled = {w.path: w for w in _manifest(tarball).bundled_weights}
    assert set(bundled) == {"weights/best.pt", "weights/epoch_10.pt"}
    assert bundled["weights/best.pt"].sha256 == bundled["weights/epoch_10.pt"].sha256

    dest, _manifest_out = install_mrbot(tarball, apps_root=tmp_path / "apps", cache_dir=tmp_path / "cache")
    assert (dest / "weights" / "best.pt").read_bytes() == payload
    assert (dest / "weights" / "epoch_10.pt").read_bytes() == payload
    assert (dest / "weights" / "model.safetensors").read_bytes() == MODEL
    assert os.stat(dest / "weights" / "best.pt").st_ino != os.stat(dest / "weights" / "epoch_10.pt").st_ino


def test_only_hf_download_debris_under_weights_is_skipped(tmp_path: Path) -> None:
    project = _project(tmp_path)
    files = {
        "modules/.cache/lut.npy": b"lookup-table",
        "modules/.cache/huggingface/keep.txt": b"not under weights/",
        "weights/.cache/x.bin": b"app data that happens to live in .cache",
        "weights/.cache/huggingface/download/x.bin.incomplete": b"partial",
        "weights/.cache/huggingface/.gitignore": b"*",
        "weights/policy.pt": b"\x00\x01" * 64,
    }
    for rel, data in files.items():
        (project / rel).parent.mkdir(parents=True, exist_ok=True)
        (project / rel).write_bytes(data)

    tarball = build_mrbot(project, out_dir=tmp_path / "dist")
    names = set(_members(tarball))
    assert {"modules/.cache/lut.npy", "modules/.cache/huggingface/keep.txt", "weights/.cache/x.bin",
            "weights/policy.pt"} <= names
    assert not any(n.startswith("weights/.cache/huggingface") for n in names)
    assert [w.path for w in _manifest(tarball).weights] == ["weights/.cache/x.bin", "weights/policy.pt"]

    dest, _m = install_mrbot(tarball, apps_root=tmp_path / "apps", cache_dir=tmp_path / "cache")
    assert (dest / "modules" / ".cache" / "lut.npy").read_bytes() == b"lookup-table"
    assert (dest / "weights" / ".cache" / "x.bin").read_bytes() == files["weights/.cache/x.bin"]
    assert not (dest / "weights" / ".cache" / "huggingface").exists()


def test_bundled_weights_are_listed_in_component_order(tmp_path: Path) -> None:
    project = _project(tmp_path)
    for rel in ("weights/a-b/y.pt", "weights/a/x.pt"):
        (project / rel).parent.mkdir(parents=True, exist_ok=True)
        (project / rel).write_bytes(rel.encode())
    manifest = _manifest(build_mrbot(project, out_dir=tmp_path / "dist"))
    # Plain string order would put "a-b/" first ('-' sorts before '/').
    assert [w.path for w in manifest.weights] == ["weights/a/x.pt", "weights/a-b/y.pt"]


def test_bundled_and_referenced_weights_share_one_component_order(fake_hub, tmp_path: Path) -> None:  # noqa: F811
    fake_hub.add_file("acme/act", "x.pt", MODEL)
    project = _project(tmp_path, refs={"weights/a/x.pt": "hf://acme/act/x.pt"})
    for rel in ("weights/a-b/y.pt", "weights/a.pt"):
        (project / rel).parent.mkdir(parents=True, exist_ok=True)
        (project / rel).write_bytes(rel.encode())
    manifest = _manifest(build_mrbot(project, out_dir=tmp_path / "dist"))
    assert [w.path for w in manifest.weights] == ["weights/a/x.pt", "weights/a-b/y.pt", "weights/a.pt"]
    assert [w.path for w in manifest.remote_weights] == ["weights/a/x.pt"]


@requires_sshsig
def test_existing_public_app_whose_weights_went_private_is_refused_before_any_upload(
    fake_hub, gh: FakeGitHub, tmp_path: Path,  # noqa: F811
) -> None:
    fake_hub.add_file("acme/act", "model.safetensors", MODEL)
    project = _project(tmp_path, name="weights_app", refs={"weights/model.safetensors": "hf://acme/act/model.safetensors"})
    first = _push(gh, project)
    assert first.uploaded and not first.private and first.created_repo

    fake_hub.repos[("model", "acme/act")].private = True       # the owner hid the model afterwards
    _token_file(tmp_path)                                       # the developer still has access
    _bump_version(project, "0.2.0")
    gh.calls.clear()
    with pytest.raises(StoreError, match="weights_app is public, but weights/model.safetensors comes from acme/act") \
            as exc:
        _push(gh, project, visibility=None)                     # later pushes follow the repo's visibility
    message = str(exc.value)
    assert "Make it public at https://huggingface.co/acme/act/settings" in message
    assert "Nothing was published" in message
    assert "monorobot push --private" not in message            # the repo exists: that hint can't apply
    assert _github_mutations(gh) == []
    assert [r["tag_name"] for r in gh.releases[("wizard", "weights_app")]] == ["v0.1.0"]


@requires_sshsig
def test_existing_private_app_with_private_weights_pushes_with_a_collaborator_warning(
    fake_hub, gh: FakeGitHub, tmp_path: Path,  # noqa: F811
) -> None:
    fake_hub.add_file("acme/secret", "model.safetensors", MODEL, private=True)
    _token_file(tmp_path)
    project = _project(tmp_path, name="weights_app",
                       refs={"weights/model.safetensors": "hf://acme/secret/model.safetensors"})
    first = _push(gh, project, visibility="private")
    assert first.created_repo and first.private

    _bump_version(project, "0.2.0")
    gh.calls.clear()
    second = _push(gh, project, visibility=None)
    assert not second.created_repo and second.private and second.uploaded
    collab = [w for w in second.warnings if "collaborators also need access" in w]
    assert len(collab) == 1 and "acme/secret" in collab[0] and "hf auth login" in collab[0]
    assert any(c.startswith("create_release:wizard/weights_app@v0.2.0") for c in gh.calls)
    assert any(c.startswith("upload_asset:wizard/weights_app:weights_app-0.2.0.mrbot") for c in gh.calls)


@requires_sshsig
def test_private_dataset_refusal_links_to_the_dataset_settings(
    fake_hub, gh: FakeGitHub, tmp_path: Path,  # noqa: F811
) -> None:
    fake_hub.add_file("acme/calib", "x.bin", MODEL, repo_type="dataset", private=True)
    _token_file(tmp_path)
    project = _project(tmp_path, name="weights_app", refs={"weights/x.bin": "hf://datasets/acme/calib/x.bin"})
    with pytest.raises(StoreError, match="would be public, but weights/x.bin comes from acme/calib") as exc:
        _push(gh, project)
    message = str(exc.value)
    assert "https://huggingface.co/datasets/acme/calib/settings" in message
    assert "https://huggingface.co/acme/calib/settings" not in message      # the model-repo link would 404
    assert _github_mutations(gh) == []


LARGE = 1024


def _shrink_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(push_module, "MAX_ASSET_BYTES", 10)
    monkeypatch.setattr(build_module, "LARGE_BUNDLED_WEIGHT_BYTES", LARGE)
    monkeypatch.setattr(push_module, "LARGE_BUNDLED_WEIGHT_BYTES", LARGE)


@pytest.mark.parametrize(("size", "big"), [(LARGE, True), (LARGE - 1, False), (LARGE * 4, True), (16, False)])
@pytest.mark.parametrize("prebuilt", [False, True], ids=["project", "prebuilt"])
def test_too_big_message_mentions_the_warnings_only_for_a_large_bundled_weight(
    gh_unsigned: FakeGitHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, size: int, big: bool, prebuilt: bool,
) -> None:
    _shrink_limits(monkeypatch)
    project = _project(tmp_path, name="big_app")
    (project / "weights").mkdir()
    (project / "weights" / "policy.pt").write_bytes(b"\x07" * size)
    source = build_mrbot(project, author_handle="wizard", out_dir=tmp_path / "prebuilt") if prebuilt else project

    lines: list[str] = []
    with pytest.raises(StoreError, match="capped at 2 GiB") as exc:
        _push(gh_unsigned, source, sign=False, log=lines.append)
    message = str(exc.value)
    warned = [line for line in lines if line.startswith("warning: weights/policy.pt is")]
    if big:
        assert "the warnings above show how for each file" in message
        assert len(warned) == 1 and "hf upload" in warned[0]
        assert 'e.g. "weights/model.safetensors"' not in message
    else:
        assert "warnings above" not in message
        assert 'e.g. "weights/model.safetensors" = "hf://<your-hf-username>/<repo>/model.safetensors"' in message
        assert warned == []
    assert _github_mutations(gh_unsigned) == []


def test_a_large_referenced_weight_does_not_count_as_a_warning(
    fake_hub, gh_unsigned: FakeGitHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    _shrink_limits(monkeypatch)
    fake_hub.add_file("acme/act", "model.safetensors", MODEL)               # far above LARGE, but not bundled
    project = _project(tmp_path, name="big_app", refs={"weights/model.safetensors": "hf://acme/act/model.safetensors"})
    (project / "weights").mkdir()
    (project / "weights" / "config.json").write_bytes(b"{}")
    lines: list[str] = []
    with pytest.raises(StoreError, match="capped at 2 GiB") as exc:
        _push(gh_unsigned, project, sign=False, log=lines.append)
    assert "warnings above" not in str(exc.value)
    assert not any(line.startswith("warning:") for line in lines)
    assert _github_mutations(gh_unsigned) == []


@pytest.mark.parametrize("bad", ["hf://acme/-x/m.pt", "hf://acme/x./m.pt"])
def test_build_refuses_an_invalid_repo_name_without_writing_a_package(tmp_path: Path, bad: str) -> None:
    project = _project(tmp_path, refs={"weights/m.pt": bad})
    with pytest.raises(BuildError, match=r'\[tool\.monorobot\.weights\] "weights/m\.pt": .*not a valid Hugging Face'):
        build_mrbot(project, out_dir=tmp_path / "dist")
    assert not (tmp_path / "dist").exists()                     # refused before anything was written

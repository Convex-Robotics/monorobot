"""Unit tests for ``monorobot.packaging.build.build_mrbot``."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import tarfile
import time
from datetime import datetime
from pathlib import Path

import pytest

from monorobot.cli.init import init_project
from monorobot.packaging import build as build_module
from monorobot.packaging.build import BuildError, _secret_in_parts, _secret_inside, build_mrbot
from monorobot.packaging.install import install_mrbot
from monorobot.packaging.manifest import MANIFEST_FILENAME, Manifest
from monorobot.redact import GOOGLE_PATTERNS, MASK, PATTERNS, redact

from .hub_helpers import fake_hub  # noqa: F401 — fixture

BIG = bytes(range(256)) * 1024


@pytest.fixture(autouse=True)
def _no_source_date_epoch(monkeypatch: pytest.MonkeyPatch) -> None:
    """A shell that sets it (Nix does) would change every build time here."""
    monkeypatch.delenv("SOURCE_DATE_EPOCH", raising=False)


def _prepare_project(tmp_path: Path, *, name: str = "smoke_app") -> Path:
    project = init_project(name, parent=tmp_path)
    weights = project / "weights"
    weights.mkdir()
    (weights / "policy.pt").write_bytes(b"\x00\x01\x02" * 32)
    return project


def _extract_manifest(tarball: Path) -> Manifest:
    with tarfile.open(tarball, "r:gz") as tar:
        member = tar.getmember(MANIFEST_FILENAME)
        stream = tar.extractfile(member)
        assert stream is not None
        return Manifest.from_json(stream.read().decode())


def _tar_names(tarball: Path) -> set[str]:
    with tarfile.open(tarball, "r:gz") as tar:
        return {m.name for m in tar.getmembers()}


def test_builds_tarball_with_expected_shape(tmp_path: Path) -> None:
    project = _prepare_project(tmp_path)
    out = build_mrbot(project)
    assert out.exists()
    assert out.name == "smoke_app-0.1.0.mrbot"

    names = _tar_names(out)
    assert MANIFEST_FILENAME in names
    assert "main.py" in names
    assert "robot.yaml" in names
    assert "pyproject.toml" in names
    assert "weights/policy.pt" in names
    assert not any("__pycache__" in n for n in names)
    assert not any(n.startswith("dist/") for n in names)


def test_manifest_records_project_name_version_and_robot(tmp_path: Path) -> None:
    project = _prepare_project(tmp_path)
    out = build_mrbot(project)
    manifest = _extract_manifest(out)

    assert manifest.name == "smoke_app"
    assert manifest.version == "0.1.0"
    assert manifest.compat.robots == ["hf_so101_follower"]
    assert manifest.compat.monorobot.startswith(">=")


def test_manifest_records_weight_sha256(tmp_path: Path) -> None:
    project = _prepare_project(tmp_path)
    payload = (project / "weights" / "policy.pt").read_bytes()
    expected = hashlib.sha256(payload).hexdigest()

    out = build_mrbot(project)
    manifest = _extract_manifest(out)

    assert len(manifest.weights) == 1
    entry = manifest.weights[0]
    assert entry.path == "weights/policy.pt"
    assert entry.size == len(payload)
    assert entry.sha256 == expected


def _all_files(project: Path) -> list[Path]:
    return [p for p in project.rglob("*") if p.is_file()]


def _later_clock(monkeypatch: pytest.MonkeyPatch, *, seconds: int, pid: int) -> None:
    """The clock a day or so on, and another process id, for everything a build might read them from."""
    real_time = time.time
    monkeypatch.setattr(time, "time", lambda: real_time() + seconds)

    class _Later(datetime):
        @classmethod
        def now(cls, tz=None):  # type: ignore[override]
            return datetime.fromtimestamp(time.time(), tz)

    monkeypatch.setattr(build_module, "datetime", _Later)
    monkeypatch.setattr(os, "getpid", lambda: pid)


def test_the_same_sources_give_the_same_bytes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = _prepare_project(tmp_path)
    (project / "modules").mkdir(exist_ok=True)
    (project / "modules" / "helper.py").write_text("X = 1\n")
    first = build_mrbot(project).read_bytes()

    # Later, in another process, with another umask's group bits, in another folder.
    _later_clock(monkeypatch, seconds=86_400 + 1, pid=os.getpid() + 12345)
    for path in _all_files(project):
        path.chmod(path.stat().st_mode | 0o020)
    copy = tmp_path / "elsewhere" / project.name
    shutil.copytree(project, copy, ignore=shutil.ignore_patterns("dist"))
    assert build_mrbot(project).read_bytes() == first
    assert build_mrbot(copy).read_bytes() == first


def test_changed_content_gives_other_bytes_even_at_the_same_time(tmp_path: Path) -> None:
    project = _prepare_project(tmp_path)
    policy = project / "weights" / "policy.pt"
    first = build_mrbot(project).read_bytes()
    st = policy.stat()
    policy.write_bytes(b"\x09" * st.st_size)
    os.utime(policy, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert build_mrbot(project).read_bytes() != first


def test_an_executable_stays_executable_and_nothing_else_is(tmp_path: Path) -> None:
    project = _prepare_project(tmp_path)
    tool = project / "modules" / "tool.sh"
    tool.parent.mkdir(exist_ok=True)
    tool.write_text("#!/bin/sh\n")
    tool.chmod(0o775)
    (project / "main.py").chmod(0o664)
    with tarfile.open(build_mrbot(project), "r:gz") as tar:
        modes = {m.name: m.mode for m in tar.getmembers()}
    assert modes["modules/tool.sh"] == 0o755
    assert set(modes.values()) == {0o644, 0o755}
    assert modes["main.py"] == 0o644


def test_created_is_when_the_newest_file_changed(tmp_path: Path) -> None:
    project = _prepare_project(tmp_path)
    for path in _all_files(project):
        os.utime(path, (1_700_000_000, 1_700_000_000))
    os.utime(project / "weights" / "policy.pt", (1_790_000_000.75, 1_790_000_000.75))
    out = build_mrbot(project)
    assert _extract_manifest(out).created == "2026-09-21T14:13:20+00:00"
    with tarfile.open(out, "r:gz") as tar:
        assert {m.mtime for m in tar.getmembers()} == {1_790_000_000}
        # Whole seconds only, so tarfile writes no pax header for the time.
        assert all(not m.pax_headers for m in tar.getmembers())


def test_source_date_epoch_sets_the_build_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = _prepare_project(tmp_path)
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "1767225600")
    lines: list[str] = []
    out = build_mrbot(project, log=lines.append)
    assert "build time from SOURCE_DATE_EPOCH (2026-01-01T00:00:00+00:00)" in lines
    assert _extract_manifest(out).created == "2026-01-01T00:00:00+00:00"
    with tarfile.open(out, "r:gz") as tar:
        assert {m.mtime for m in tar.getmembers()} == {1_767_225_600}
    header = out.read_bytes()[:10]
    assert header[3] & 0x08 == 0  # no file name in the gzip header
    assert int.from_bytes(header[4:8], "little") == 1_767_225_600


@pytest.mark.parametrize("value", ["soon", "-5", "1.5", str(1 << 32), "9" * 5000])
def test_a_bad_source_date_epoch_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: str,
) -> None:
    project = _prepare_project(tmp_path)
    monkeypatch.setenv("SOURCE_DATE_EPOCH", value)
    with pytest.raises(BuildError, match="SOURCE_DATE_EPOCH"):
        build_mrbot(project)
    assert not list((project / "dist").glob("*.mrbot*"))


def test_a_given_build_time_wins_over_the_files_and_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = _prepare_project(tmp_path)
    first = build_mrbot(project, out_dir=tmp_path / "a", build_time=1_767_225_600).read_bytes()
    for path in _all_files(project):
        os.utime(path, (1_800_000_000, 1_800_000_000))
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "1700000000")
    again = build_mrbot(project, out_dir=tmp_path / "b", build_time=1_767_225_600)
    assert again.read_bytes() == first
    assert _extract_manifest(again).created == "2026-01-01T00:00:00+00:00"


def test_a_repeatable_build_installs(tmp_path: Path) -> None:
    project = _prepare_project(tmp_path)
    tool = project / "modules" / "tool.sh"
    tool.parent.mkdir(exist_ok=True)
    tool.write_text("#!/bin/sh\n")
    tool.chmod(0o755)
    dest, manifest = install_mrbot(build_mrbot(project), apps_root=tmp_path / ".monorobot" / "apps")
    assert manifest.name == "smoke_app"
    assert (dest / "weights" / "policy.pt").read_bytes() == (project / "weights" / "policy.pt").read_bytes()
    assert os.access(dest / "modules" / "tool.sh", os.X_OK)
    assert not os.access(dest / "main.py", os.X_OK)


def test_author_flag_populates_manifest(tmp_path: Path) -> None:
    project = _prepare_project(tmp_path)
    out = build_mrbot(project, author_handle="author_x")
    manifest = _extract_manifest(out)
    assert manifest.author.handle == "author_x"


def test_out_dir_flag(tmp_path: Path) -> None:
    project = _prepare_project(tmp_path)
    custom = tmp_path / "elsewhere"
    out = build_mrbot(project, out_dir=custom)
    assert out.parent == custom.resolve()


def test_no_file_in_the_package_names_who_built_it(tmp_path: Path) -> None:
    """Without the filter, tar records the builder's user and group on every file."""
    project = _prepare_project(tmp_path)
    with tarfile.open(build_mrbot(project), "r:gz") as tar:
        members = tar.getmembers()
    assert {MANIFEST_FILENAME, "main.py", "robot.yaml", "weights/policy.pt"} <= {m.name for m in members}
    owners = {m.name: (m.uid, m.gid, m.uname, m.gname) for m in members}
    assert owners == dict.fromkeys(owners, (0, 0, "", ""))


def test_devices_scanned_from_robot_yaml(tmp_path: Path) -> None:
    project = _prepare_project(tmp_path)
    yaml = project / "robot.yaml"
    yaml.write_text(
        "rate_hz: 30\n"
        "robot:\n  type: hf_so101_follower\n  isolate: true\n  kwargs: {}\n"
        "devices:\n"
        "  - name: cam\n"
        "    type: monorobot.devices.camera.usb.USBCamera\n"
        "    kwargs: {}\n"
        "  - name: mic\n"
        "    type: monorobot.devices.microphone.usb.USBMicrophone\n"
        "    kwargs: {}\n"
    )
    out = build_mrbot(project)
    manifest = _extract_manifest(out)
    assert "camera" in manifest.devices.required
    assert "microphone" in manifest.devices.required
    assert manifest.devices.optional == []


def _robot_yaml_with_devices(project: Path, devices: str) -> None:
    (project / "robot.yaml").write_text(
        "rate_hz: 30\n"
        "robot:\n  type: hf_so101_follower\n  isolate: true\n  kwargs: {}\n"
        "devices:\n" + devices
    )


def test_devices_with_required_false_are_optional(tmp_path: Path) -> None:
    project = _prepare_project(tmp_path)
    _robot_yaml_with_devices(
        project,
        "  - {name: wrist, type: monorobot.devices.camera.usb.USBCamera, required: false, kwargs: {device_index: 0}}\n"
        "  - {name: mic, type: monorobot.devices.microphone.usb.USBMicrophone, required: true}\n"
        "  - {name: voice, type: monorobot.devices.speaker.usb.USBSpeaker}\n",
    )
    manifest = _extract_manifest(build_mrbot(project))
    assert manifest.devices.required == ["microphone", "speaker"]
    assert manifest.devices.optional == ["camera"]
    assert manifest.schema == "monorobot/1.0"


def test_a_kind_one_device_requires_is_required_even_if_another_is_optional(tmp_path: Path) -> None:
    project = _prepare_project(tmp_path)
    _robot_yaml_with_devices(
        project,
        "  - {name: room, type: monorobot.devices.camera.usb.USBCamera, required: false}\n"
        "  - {name: wrist, type: monorobot.devices.camera.usb.USBCamera}\n"
        "  - {name: side, type: monorobot.devices.camera.usb.USBCamera, required: false}\n",
    )
    manifest = _extract_manifest(build_mrbot(project))
    assert (manifest.devices.required, manifest.devices.optional) == (["camera"], [])


def test_short_names_and_slugs_are_filed_by_kind(tmp_path: Path) -> None:
    project = _prepare_project(tmp_path)
    _robot_yaml_with_devices(
        project,
        "  - {name: camera, type: camera, required: false}\n"
        "  - {name: mic, type: microphone}\n"
        "  - {name: voice, type: usb_speaker, required: false}\n",
    )
    manifest = _extract_manifest(build_mrbot(project))
    assert (manifest.devices.required, manifest.devices.optional) == (["microphone"], ["camera", "speaker"])


def test_a_kind_both_required_and_optional_is_listed_required_only(tmp_path: Path) -> None:
    project = _prepare_project(tmp_path)
    _robot_yaml_with_devices(
        project,
        "  - {name: room, type: camera, required: false}\n"
        "  - {name: wrist, type: usb_camera, required: true}\n"
        "  - {name: mic, type: microphone, required: false}\n"
        "  - {name: other, type: acme_devices.camera.Lidar}\n",   # not a kind this monorobot knows: left out
    )
    manifest = _extract_manifest(build_mrbot(project))
    assert (manifest.devices.required, manifest.devices.optional) == (["camera"], ["microphone"])


def test_the_template_builds_with_its_commented_camera(tmp_path: Path) -> None:
    project = init_project("plain", parent=tmp_path)
    text = (project / "robot.yaml").read_text()
    assert "#   - {name: camera, type: camera, required: false}" in text
    manifest = _extract_manifest(build_mrbot(project))
    assert (manifest.devices.required, manifest.devices.optional) == ([], [])
    assert manifest.schema == "monorobot/1.0"
    uncommented = text.replace("devices: []", "", 1).replace("# devices:", "devices:").replace("#   - {", "  - {")
    (project / "robot.yaml").write_text(uncommented)
    manifest = _extract_manifest(build_mrbot(project))
    assert (manifest.devices.required, manifest.devices.optional) == ([], ["camera"])


def test_a_device_required_that_is_not_a_bool_fails_the_build(tmp_path: Path) -> None:
    project = _prepare_project(tmp_path)
    _robot_yaml_with_devices(
        project, "  - {name: wrist, type: monorobot.devices.camera.usb.USBCamera, required: 'no'}\n",
    )
    with pytest.raises(BuildError, match=r"devices\[0\]\.required. must be true or false"):
        build_mrbot(project)


def test_missing_pyproject_rejected(tmp_path: Path) -> None:
    project = tmp_path / "no_project"
    project.mkdir()
    with pytest.raises(BuildError, match="missing"):
        build_mrbot(project)


def test_missing_robot_yaml_rejected(tmp_path: Path) -> None:
    project = init_project("no_yaml", parent=tmp_path)
    (project / "robot.yaml").unlink()
    with pytest.raises(BuildError, match="robot.yaml"):
        build_mrbot(project)


def test_missing_project_version_rejected(tmp_path: Path) -> None:
    project = init_project("bad_meta", parent=tmp_path)
    py = project / "pyproject.toml"
    py.write_text("[project]\nname = \"bad_meta\"\n")
    with pytest.raises(BuildError, match="version"):
        build_mrbot(project)


def test_build_reads_pyproject_description_and_license(tmp_path: Path) -> None:
    project = init_project("has_meta", parent=tmp_path)
    (project / "weights").mkdir()
    (project / "weights" / "policy.pt").write_bytes(b"x")
    py = project / "pyproject.toml"
    py.write_text(
        '[project]\n'
        'name = "has_meta"\n'
        'version = "0.2.0"\n'
        'description = "Autonomous pick-and-place demo"\n'
        'license = "Apache-2.0"\n'
        'requires-python = ">=3.12"\n'
        'dependencies = ["monorobot"]\n'
    )
    out = build_mrbot(project)
    manifest = _extract_manifest(out)
    assert manifest.description == "Autonomous pick-and-place demo"
    assert manifest.license == "Apache-2.0"
    assert manifest.compat.python == ">=3.12"


def test_build_no_weights_dir_yields_empty_weights_list(tmp_path: Path) -> None:
    project = init_project("no_weights", parent=tmp_path)
    assert not (project / "weights").exists()
    out = build_mrbot(project)
    manifest = _extract_manifest(out)
    assert manifest.weights == []


def test_build_empty_weights_dir_yields_empty_weights_list(tmp_path: Path) -> None:
    project = init_project("empty_weights", parent=tmp_path)
    (project / "weights").mkdir()
    out = build_mrbot(project)
    manifest = _extract_manifest(out)
    assert manifest.weights == []


def test_build_refuses_symlinked_weight(tmp_path: Path) -> None:
    project = init_project("symlink_app", parent=tmp_path)
    target = tmp_path / "real_weight.bin"
    target.write_bytes(b"realistic weight bytes" * 10)
    (project / "weights").mkdir()
    (project / "weights" / "policy.pt").symlink_to(target)

    with pytest.raises(BuildError, match="symlink"):
        build_mrbot(project)


@pytest.mark.parametrize(
    "license_field, expected",
    [
        ('license = "MIT"', "MIT"),
        ('license = { text = "Apache-2.0" }', "Apache-2.0"),
        ('license = { file = "LICENSE" }', "LICENSE"),
    ],
)
def test_build_extracts_all_pep621_license_shapes(
    tmp_path: Path, license_field: str, expected: str,
) -> None:
    project = init_project("lic_shapes", parent=tmp_path)
    py = project / "pyproject.toml"
    py.write_text(
        '[project]\n'
        'name = "lic_shapes"\n'
        'version = "0.1.0"\n'
        f'{license_field}\n'
        'dependencies = ["monorobot"]\n'
    )
    out = build_mrbot(project)
    assert _extract_manifest(out).license == expected


def test_build_refuses_symlinked_subdir_in_project(tmp_path: Path) -> None:
    project = init_project("symdir", parent=tmp_path)
    (project / "weights").mkdir()
    (project / "weights" / "checkpoints").symlink_to(tmp_path)
    with pytest.raises(BuildError, match="symlink"):
        build_mrbot(project)


@pytest.mark.parametrize("folder", ["modules", "weights"])
def test_build_refuses_a_bundled_folder_that_is_itself_a_symlink(tmp_path: Path, folder: str) -> None:
    """``modules -> ~/.ssh`` would pack private keys into a public release."""
    secrets = tmp_path / "outside" / ".ssh"
    secrets.mkdir(parents=True)
    (secrets / "id_ed25519").write_text("-----BEGIN OPENSSH PRIVATE KEY-----\nnot a real key\n")
    project = init_project("linked", parent=tmp_path)
    (project / folder).symlink_to(secrets, target_is_directory=True)
    with pytest.raises(BuildError, match=rf"{folder}/ is a symlink"):
        build_mrbot(project)
    assert list(project.glob("dist/*mrbot*")) == []

    (project / folder).unlink()
    (project / folder).symlink_to(tmp_path / "gone", target_is_directory=True)
    with pytest.raises(BuildError, match=rf"{folder}/ is a symlink"):
        build_mrbot(project)


def test_build_packs_nothing_that_resolves_outside_the_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from monorobot.packaging import build as build_module

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("not for the store")
    project = init_project("escaped", parent=tmp_path)
    (project / "modules").mkdir()
    (project / "modules" / "link").symlink_to(outside, target_is_directory=True)
    walk = build_module._walk_no_symlinks

    def missing_the_link(root: Path, **kwargs):
        if root.name == "modules":
            return iter([project / "modules" / "link" / "secret.txt"])
        return walk(root, **kwargs)

    monkeypatch.setattr(build_module, "_walk_no_symlinks", missing_the_link)
    with pytest.raises(BuildError, match="modules/link/secret.txt is outside the app's folder"):
        build_mrbot(project)


SECRET_WARNING = "warning: left out {}, which looks like a secret (a key, a password or an .env file)."


def test_known_secret_files_stay_out_of_the_package(tmp_path: Path) -> None:
    project = _prepare_project(tmp_path)
    files = {
        ".env": "OPENAI_API_KEY=sk-not-a-real-key\n",
        "modules/.env": "OPENAI_API_KEY=sk-not-a-real-key\n",
        "modules/id_ed25519": "-----BEGIN OPENSSH PRIVATE KEY-----\nnot a real key\n",
        "modules/.git/config": "[core]\n",
        "weights/.netrc": "machine huggingface.co login me password not-a-real-token\n",
        "modules/helpers.py": "SPEED = 1\n",
    }
    for rel, text in files.items():
        (project / rel).parent.mkdir(parents=True, exist_ok=True)
        (project / rel).write_text(text)
    lines: list[str] = []
    out = build_mrbot(project, log=lines.append)
    assert _tar_names(out) == {
        MANIFEST_FILENAME, "main.py", "robot.yaml", "pyproject.toml", "README.md", ".gitignore",
        "modules/helpers.py", "weights/policy.pt",
    }
    assert [w.path for w in _extract_manifest(out).weights] == ["weights/policy.pt"]
    assert lines == [SECRET_WARNING.format(rel) for rel in ("modules/.env", "modules/id_ed25519", "weights/.netrc")]


@pytest.mark.parametrize("rel", [
    "modules/.env", "modules/.env.local", "modules/tools/.envrc", "modules/.ENV", "modules/.netrc",
    "modules/.pypirc", "modules/.npmrc", "modules/.git-credentials", "modules/id_ed25519", "modules/keys/id_rsa",
    "modules/id_ecdsa_sk", "modules/certs/robot.pem", "modules/robot.KEY", "weights/.env", "weights/certs/hub.key",
])
def test_a_file_named_like_a_secret_is_left_out_with_a_warning(tmp_path: Path, rel: str) -> None:
    project = _prepare_project(tmp_path)
    (project / rel).parent.mkdir(parents=True, exist_ok=True)
    (project / rel).write_text("OPENAI_API_KEY=sk-not-a-real-key\n")
    lines: list[str] = []
    out = build_mrbot(project, log=lines.append)
    assert rel not in _tar_names(out) and "weights/policy.pt" in _tar_names(out)
    assert [w.path for w in _extract_manifest(out).weights] == ["weights/policy.pt"]
    assert lines == [SECRET_WARNING.format(rel)]


@pytest.mark.parametrize("rel, start", [
    ("modules/deploy_key", b"-----BEGIN OPENSSH PRIVATE KEY-----\n"),
    ("modules/robot/credentials.txt", b"\n  -----BEGIN RSA PRIVATE KEY-----\n"),
    ("modules/gpg.asc", b"-----BEGIN PGP PRIVATE KEY BLOCK-----\n"),
    ("weights/signing.bin", b"\xef\xbb\xbf-----BEGIN ENCRYPTED PRIVATE KEY-----\n"),
])
def test_a_file_that_starts_with_a_private_key_is_left_out_whatever_its_name(
    tmp_path: Path, rel: str, start: bytes,
) -> None:
    project = _prepare_project(tmp_path)
    (project / rel).parent.mkdir(parents=True, exist_ok=True)
    (project / rel).write_bytes(start + b"not a real key\n")
    lines: list[str] = []
    out = build_mrbot(project, log=lines.append)
    assert rel not in _tar_names(out)
    assert [w.path for w in _extract_manifest(out).weights] == ["weights/policy.pt"]
    assert lines == [SECRET_WARNING.format(rel)]


def test_files_close_to_a_secret_are_still_packed(tmp_path: Path) -> None:
    project = _prepare_project(tmp_path)
    kept = {
        "modules/id_map.py": b"IDS = {}\n",
        "modules/keys/id_ed25519.pub": b"ssh-ed25519 AAAAC3NzaC1lZDI1NTE5 robot\n",
        "modules/environment.py": b"NAME = 'lab'\n",
        "modules/certs/robot.crt": b"-----BEGIN CERTIFICATE-----\nnot a real certificate\n",
        "modules/crypto_notes.py": b'"""A key starts like this:\n-----BEGIN RSA PRIVATE KEY-----\n"""\n',
        "modules/.cache/lut.npy": b"lookup-table",
        "weights/key_points.pt": b"\x00\x01" * 8,
    }
    for rel, data in kept.items():
        (project / rel).parent.mkdir(parents=True, exist_ok=True)
        (project / rel).write_bytes(data)
    lines: list[str] = []
    out = build_mrbot(project, log=lines.append)
    assert set(kept) <= _tar_names(out)
    assert [w.path for w in _extract_manifest(out).weights] == ["weights/key_points.pt", "weights/policy.pt"]
    assert lines == []


# The stand-ins are as long as real tokens and mixed case like them. None is a real token.
def _stand_in(prefix: str, length: int) -> str:
    return prefix + ("StandIn0" * 20)[:length]


GITHUB_TOKEN = _stand_in("ghp_", 36)
HF_TOKEN = _stand_in("hf_", 34)
STORE_TOKEN = _stand_in("rass_", 43)
OPENROUTER_KEY = "sk-or-v1-" + "0f1e2d3c4b5a6978" * 4     # OpenRouter's shape: 64 lower-case hex characters
TOKENS = {
    **{_stand_in(prefix, 36): "a GitHub token" for prefix in ("ghp_", "gho_", "ghu_", "ghs_", "ghr_")},
    "github_pat_" + _stand_in("", 22) + "_" + _stand_in("", 59): "a GitHub token",
    STORE_TOKEN: "a store sign-in token",
    HF_TOKEN: "a Hugging Face token",
    OPENROUTER_KEY: "an OpenRouter key",
    _stand_in("sk-ant-api03-", 95): "an Anthropic key",
    _stand_in("sk-proj-", 74): "an OpenAI key",
    _stand_in("sk-", 48): "an OpenAI key",
    _stand_in("AIza", 35): "a Google API key",
}
SERVICE_ACCOUNT = (
    '{\n  "type": "service_account",\n  "project_id": "lab",\n'
    '  "private_key": "-----BEGIN PRIVATE KEY-----\\nnot a real key\\n-----END PRIVATE KEY-----\\n"\n}\n'
)


def test_every_token_shape_redact_blanks_is_found_at_its_real_length() -> None:
    # Google's shapes are blanked from logs only: no sign-in leaves one on a maker's machine for build to find.
    publishing = [pattern for pattern in PATTERNS if pattern not in GOOGLE_PATTERNS]
    assert all(any(re.fullmatch(pattern, token) for token in TOKENS) for pattern in publishing)
    for token, what in TOKENS.items():
        assert redact(token) == MASK
        assert _secret_inside(f'TOKEN = "{token}"\n'.encode()) == (what, 9)


def test_a_key_is_found_where_it_starts() -> None:
    assert _secret_inside(b"\n\n-----BEGIN OPENSSH PRIVATE KEY-----\nx\n") == ("a private key", 2)
    assert _secret_inside(b"\xef\xbb\xbfPuTTY-User-Key-File-3: ssh-ed25519\n") == ("a private key", 3)
    assert _secret_inside(b"# lab\n-----BEGIN EC PRIVATE KEY-----\nx\n-----END EC PRIVATE KEY-----\n") == (
        "a private key", 6,
    )
    assert _secret_inside(b"# lab\n-----BEGIN EC PRIVATE KEY-----\nx\n-----END RSA PRIVATE KEY-----\n") is None


WORD_STARTS = ["", " ", '"', "_", "=", "\\n", "\\t", "\\x22", "\\u0022", "\\U00000022", "%3A", "%3d", "%20"]
INSIDE_A_WORD = ["b", "x9", "\\z", "\\x2", "%3", "%G0", "\\u002"]


@pytest.mark.parametrize("before", WORD_STARTS + INSIDE_A_WORD)
def test_a_token_starts_where_redact_sees_a_word_start(before: str) -> None:
    for token, what in TOKENS.items():
        text = f"x={before}{token}&"
        blanked = redact(text) != text
        assert blanked == (before in WORD_STARTS)
        assert _secret_inside(text.encode()) == ((what, 2 + len(before)) if blanked else None)


HOLDS_A_SECRET = {
    "modules/credentials.json": f'{{"token": "{GITHUB_TOKEN}"}}\n',
    "modules/hosts.yml": f"github.com:\n    oauth_token: {_stand_in('gho_', 36)}\n    user: someone\n",
    "modules/settings.py": f'HF_TOKEN = "{HF_TOKEN}"\n',
    "modules/llm.py": f'client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key="{OPENROUTER_KEY}")\n',
    "modules/session.txt": f"{STORE_TOKEN}\n",
    "modules/env.json": f'{{"env": "A=1\\n{GITHUB_TOKEN}"}}\n',
    "modules/redirect.txt": f"next=https%3A%2F%2Fx-access-token%3A{_stand_in('ghs_', 36)}%40github.com%2Fo%2Fr\n",
    "modules/query.txt": f"auth=token%3D{GITHUB_TOKEN}\n",
    "modules/repr.txt": f"b'\\x22{HF_TOKEN}\\x22'\n",
    "modules/escaped.json": f'{{"line": "\\u0022{STORE_TOKEN}\\u0022"}}\n',
    "weights/notes.txt": "x" * 4000 + f"\nuploaded with {HF_TOKEN}\n",
    "modules/service-account.json": SERVICE_ACCOUNT,
    "modules/notes_key.txt":
        "# deploy key for the lab\n-----BEGIN RSA PRIVATE KEY-----\nnot a real key\n-----END RSA PRIVATE KEY-----\n",
    "modules/robot.ppk": "PuTTY-User-Key-File-3: ssh-ed25519\nEncryption: none\n",
    "modules/lab_key": "PuTTY-User-Key-File-2: ssh-rsa\nEncryption: none\n",
    "weights/train.log": "step 1200 loss 0.0123\n" * 70_000 + f"pushed to https://{GITHUB_TOKEN}@github.com/o/r\n",
    "modules/notes.txt":
        "x\n" * 600_000 + "-----BEGIN EC PRIVATE KEY-----\nnot a real key\n-----END EC PRIVATE KEY-----\n",
}


@pytest.mark.parametrize("rel, text", HOLDS_A_SECRET.items(), ids=list(HOLDS_A_SECRET))
def test_a_file_that_holds_a_token_or_a_whole_key_is_left_out_whatever_its_name(
    tmp_path: Path, rel: str, text: str,
) -> None:
    project = _prepare_project(tmp_path)
    (project / rel).parent.mkdir(parents=True, exist_ok=True)
    (project / rel).write_text(text)
    lines: list[str] = []
    out = build_mrbot(project, log=lines.append)
    assert rel not in _tar_names(out) and "weights/policy.pt" in _tar_names(out)
    assert [w.path for w in _extract_manifest(out).weights] == ["weights/policy.pt"]
    assert lines == [SECRET_WARNING.format(rel)]


def test_names_and_placeholders_shaped_like_tokens_are_still_packed(tmp_path: Path) -> None:
    project = _prepare_project(tmp_path)
    placeholders = (
        f"export GITHUB_TOKEN=ghp_{'x' * 36}\nexport HF_TOKEN=hf_{'X' * 34}\n"
        f"export OPENROUTER_API_KEY=sk-or-v1-{'0' * 64}\nexport OPENROUTER_API_KEY=sk-or-v1-{'x' * 64}\n"
        f"export ANTHROPIC_API_KEY=sk-ant-api03-{'x' * 95}\nexport OPENAI_API_KEY=sk-proj-{'X' * 74}\n"
        f"export OPENAI_API_KEY=sk-{'x' * 48}\nexport GEMINI_API_KEY=AIza{'X' * 35}\n"
    )
    kept = {
        "modules/robots.py": 'TYPE = "hf_so101_follower"\nghp_count = 3\nhf_downloadalltheweightsnow = True\n',
        "modules/SETUP.md": placeholders,
        "modules/brass.py": f"{_stand_in('brass_', 40)} = 1\n",
        "modules/pem_notes.md": "A key starts with -----BEGIN RSA PRIVATE KEY-----, as the docstring says.\n",
    }
    for rel, text in kept.items():
        (project / rel).parent.mkdir(parents=True, exist_ok=True)
        (project / rel).write_text(text)
    readme = project / "README.md"
    readme.write_text(readme.read_text() + placeholders)
    lines: list[str] = []
    out = build_mrbot(project, log=lines.append)
    assert {*kept, "README.md"} <= _tar_names(out)
    assert lines == []


@pytest.mark.parametrize("name, added, what", [
    ("main.py", f'\nHF_TOKEN = "{HF_TOKEN}"\n', "a Hugging Face token"),
    ("pyproject.toml", f"\n# pushed with {GITHUB_TOKEN}\n", "a GitHub token"),
    ("robot.yaml", f"\n# {STORE_TOKEN}\n", "a store sign-in token"),
    ("README.md", "\n-----BEGIN OPENSSH PRIVATE KEY-----\nnot a real key\n-----END OPENSSH PRIVATE KEY-----\n",
     "a private key"),
], ids=["main.py", "pyproject.toml", "robot.yaml", "README.md"])
def test_a_root_file_that_holds_a_token_or_a_key_fails_the_build(
    tmp_path: Path, name: str, added: str, what: str,
) -> None:
    """The root files are always packed, so a secret in one can't be left out."""
    project = _prepare_project(tmp_path)
    path = project / name
    text = path.read_text()
    path.write_text(text + added)
    line = text.count("\n") + 2
    with pytest.raises(BuildError) as raised:
        build_mrbot(project)
    assert str(raised.value) == (
        f"{name} line {line} holds what looks like {what}, and a package may be published. "
        f"Take it out of {name}, then build again."
    )
    assert not list((project / "dist").glob("*.mrbot"))


def test_a_root_file_is_read_to_its_end_and_the_error_names_the_right_line(tmp_path: Path) -> None:
    project = _prepare_project(tmp_path)
    readme = project / "README.md"
    text = readme.read_text() + "A line of notes about the arm.\n" * 50_000
    readme.write_text(text + f"HF_TOKEN={HF_TOKEN}\n")
    with pytest.raises(BuildError) as raised:
        build_mrbot(project)
    assert str(raised.value).startswith(
        f"README.md line {text.count(chr(10)) + 1} holds what looks like a Hugging Face token, "
    )


FILLER = b"step 1200 loss 0.0123\n" * 200                 # 4,400 bytes, more than build keeps from one part
KEY = b"-----BEGIN RSA PRIVATE KEY-----\nnot a real key\n-----END RSA PRIVATE KEY-----\n"
LONG_KEY = b"-----BEGIN PGP PRIVATE KEY BLOCK-----\n" + b"QUFB\n" * 1200 + b"-----END PGP PRIVATE KEY BLOCK-----\n"


@pytest.mark.parametrize("size", [3, 64, 4095, 4096, 4097, 6000, 1 << 20])
def test_a_secret_cut_between_two_reads_is_found_as_in_the_whole_file(size: int) -> None:
    def parts(data: bytes) -> list[bytes]:
        return [data[at:at + size] for at in range(0, len(data), size)]

    for secret, what, offset in (
        (f"x=%3A{GITHUB_TOKEN}&".encode(), "a GitHub token", len(FILLER) + 5),
        (KEY, "a private key", len(FILLER)),
        (LONG_KEY, "a private key", len(FILLER)),    # its END line is further from its BEGIN line than build keeps
    ):
        data = FILLER + secret + FILLER
        assert _secret_in_parts([data]) == (what, offset, 201)
        assert _secret_in_parts(parts(data)) == (what, offset, 201)
    for nothing in (
        _stand_in("brass_", 40).encode(),
        LONG_KEY[:LONG_KEY.index(b"-----END")],
        b"-----END RSA PRIVATE KEY-----\n" + KEY[:KEY.index(b"-----END")],
    ):
        assert _secret_in_parts(parts(FILLER + nothing + FILLER)) is None


def test_build_takes_a_version_of_at_most_64_characters(tmp_path: Path) -> None:
    longest = "1." + "0" * 62
    project = init_project("long_ver", parent=tmp_path)
    (project / "pyproject.toml").write_text(f'[project]\nname = "long_ver"\nversion = "{longest}"\n')
    assert _extract_manifest(build_mrbot(project)).version == longest
    (project / "pyproject.toml").write_text(f'[project]\nname = "long_ver"\nversion = "{longest}1"\n')
    with pytest.raises(BuildError, match=r"`\[project\] version` '1\.0+1' is over 64 characters"):
        build_mrbot(project)


def test_build_refuses_when_pyproject_version_wrong_type(tmp_path: Path) -> None:
    project = init_project("bad_ver", parent=tmp_path)
    (project / "pyproject.toml").write_text(
        '[project]\nname = "bad_ver"\nversion = 42\n'
    )
    with pytest.raises(BuildError, match="must be a string"):
        build_mrbot(project)


def test_build_skip_matches_by_component_not_substring(tmp_path: Path) -> None:
    holder = tmp_path / "some_dist_stuff"
    holder.mkdir()
    project = init_project("okay_app", parent=holder)
    out = build_mrbot(project)
    names = _tar_names(out)
    assert "main.py" in names
    assert "robot.yaml" in names


def test_robot_type_required(tmp_path: Path) -> None:
    project = init_project("no_type", parent=tmp_path)
    yaml = project / "robot.yaml"
    yaml.write_text("rate_hz: 30\nrobot:\n  isolate: true\n  kwargs: {}\ndevices: []\n")
    with pytest.raises(BuildError, match="robot.type"):
        build_mrbot(project)


@pytest.mark.parametrize("robot, message", [
    ("robot: sim_so101_follower", "`robot:` must be a mapping with `type:`, like robot: {type: sim_so101_follower} "
                                  "(got str)"),
    ("robot: [sim_so101_follower]", "`robot:` must be a mapping with `type:`, like robot: {type: <robot type>} "
                                    "(got list)"),
    ("robot:\n  type: 5", "`robot.type:` must be a robot type, like type: hf_so101_follower (got int)"),
    ("robot:\n  type: true", "`robot.type:` must be a robot type, like type: hf_so101_follower (got bool)"),
    ("robot:\n  type: [sim_so101_follower]", "`robot.type:` must be a robot type, like type: hf_so101_follower "
                                             "(got list)"),
    ("robot:\n  type: '  '", "`robot.type:` is required"),
])
def test_a_robot_that_is_not_a_mapping_with_a_type_is_refused_with_how_to_write_it(
    tmp_path: Path, robot: str, message: str,
) -> None:
    project = init_project("bad_robot", parent=tmp_path)
    (project / "robot.yaml").write_text(f"rate_hz: 30\n{robot}\ndevices: []\n")
    with pytest.raises(BuildError) as raised:
        build_mrbot(project)
    assert str(raised.value) == f"{project / 'robot.yaml'}: {message}"


def _reference(project: Path, mapping: dict[str, str]) -> None:
    lines = ["", "[tool.monorobot.weights]"] + [f'"{k}" = "{v}"' for k, v in mapping.items()]
    py = project / "pyproject.toml"
    py.write_text(py.read_text() + "\n".join(lines) + "\n")


def test_referenced_weight_is_pinned_and_left_out_of_the_package(fake_hub, tmp_path: Path) -> None:  # noqa: F811
    project = _prepare_project(tmp_path)
    (project / "weights" / "act").mkdir()
    (project / "weights" / "act" / "model.safetensors").write_bytes(BIG)
    sha, commit = fake_hub.add_file("acme/act", "model.safetensors", BIG)
    _reference(project, {"weights/act/model.safetensors": "hf://acme/act/model.safetensors"})
    lines: list[str] = []

    out = build_mrbot(project, log=lines.append)
    manifest = _extract_manifest(out)
    assert manifest.schema == "monorobot/1.1"
    remote = {w.path: w for w in manifest.remote_weights}
    entry = remote["weights/act/model.safetensors"]
    assert (entry.sha256, entry.size) == (sha, len(BIG))
    assert entry.url == f"https://huggingface.co/acme/act/resolve/{commit}/model.safetensors"   # not HF_ENDPOINT
    assert [w.path for w in manifest.bundled_weights] == ["weights/policy.pt"]
    assert "weights/act/model.safetensors" not in _tar_names(out)
    assert "weights/policy.pt" in _tar_names(out)
    assert any("main → " + commit[:7] in line and "matches your local copy" in line for line in lines)


def test_reference_without_a_local_copy_takes_size_and_hash_from_the_hub(fake_hub, tmp_path: Path) -> None:  # noqa: F811
    project = _prepare_project(tmp_path)
    sha, _ = fake_hub.add_file("lerobot/base", "model.safetensors", BIG)
    _reference(project, {"weights/base.safetensors": "hf://lerobot/base/model.safetensors"})
    lines: list[str] = []
    manifest = _extract_manifest(build_mrbot(project, log=lines.append))
    assert manifest.remote_weights[0].sha256 == sha
    assert any("no local copy" in line for line in lines)


def test_local_copy_that_differs_from_the_hub_is_refused(fake_hub, tmp_path: Path) -> None:  # noqa: F811
    project = _prepare_project(tmp_path)
    (project / "weights" / "model.pt").write_bytes(BIG[:-1] + b"X")
    fake_hub.add_file("acme/act", "model.pt", BIG)
    _reference(project, {"weights/model.pt": "hf://acme/act/model.pt"})
    with pytest.raises(BuildError, match=r"not the same file as hf://acme/act@main/model\.pt") as excinfo:
        build_mrbot(project)
    assert "hf upload acme/act weights/model.pt model.pt" in str(excinfo.value)
    assert not list((project / "dist").glob("*.mrbot"))


def test_symlinked_local_copy_of_a_referenced_file_is_fine(fake_hub, tmp_path: Path) -> None:  # noqa: F811
    project = _prepare_project(tmp_path)
    elsewhere = tmp_path / "hf-cache" / "model.pt"
    elsewhere.parent.mkdir()
    elsewhere.write_bytes(BIG)
    (project / "weights" / "model.pt").symlink_to(elsewhere)
    fake_hub.add_file("acme/act", "model.pt", BIG)
    _reference(project, {"weights/model.pt": "hf://acme/act/model.pt"})
    out = build_mrbot(project)
    assert "weights/model.pt" not in _tar_names(out)
    (project / "weights" / "other.pt").symlink_to(elsewhere)
    with pytest.raises(BuildError, match="symlink"):
        build_mrbot(project)


def test_hf_download_leftovers_are_not_packaged(tmp_path: Path) -> None:
    project = _prepare_project(tmp_path)
    cache = project / "weights" / "act" / ".cache" / "huggingface" / "download"
    cache.mkdir(parents=True)
    (cache / "model.safetensors.abc.incomplete").write_bytes(b"partial")
    (cache / "model.safetensors.lock").write_bytes(b"")
    out = build_mrbot(project)
    assert not any(".cache" in name for name in _tar_names(out))
    assert [w.path for w in _extract_manifest(out).weights] == ["weights/policy.pt"]


def test_builds_without_references_never_touch_the_network(tmp_path: Path) -> None:
    # conftest points HF_ENDPOINT at a closed port: any request would fail the build.
    out = build_mrbot(_prepare_project(tmp_path))
    manifest = _extract_manifest(out)
    assert manifest.schema == "monorobot/1.0" and not manifest.remote_weights


def test_reproducible_with_a_commit_pin_and_url_only_moves_with_the_branch(fake_hub, tmp_path: Path) -> None:  # noqa: F811
    project = _prepare_project(tmp_path)
    _sha, commit = fake_hub.add_file("acme/act", "model.pt", BIG)
    _reference(project, {"weights/model.pt": "hf://acme/act/model.pt"})
    first = _extract_manifest(build_mrbot(project)).to_dict()
    fake_hub.move_branch("acme/act")
    second = _extract_manifest(build_mrbot(project)).to_dict()
    for d in (first, second):
        d.pop("created")
    assert first != second
    first_w = [w for w in first["weights"] if "url" in w][0]
    second_w = [w for w in second["weights"] if "url" in w][0]
    assert (first_w["sha256"], first_w["size"]) == (second_w["sha256"], second_w["size"])
    assert first_w["url"] != second_w["url"]

    pinned = _prepare_project(tmp_path / "pinned")
    _reference(pinned, {"weights/model.pt": f"hf://acme/act@{commit}/model.pt"})
    a = _extract_manifest(build_mrbot(pinned)).to_dict()
    fake_hub.move_branch("acme/act")
    b = _extract_manifest(build_mrbot(pinned)).to_dict()
    a.pop("created")
    b.pop("created")
    assert a == b


@pytest.mark.parametrize(
    ("setup", "reference", "message"),
    [
        (lambda hub: None, "hf://acme/missing/model.pt", "no public model repo acme/missing"),
        (lambda hub: hub.add_file("acme/act", "other.pt", BIG), "hf://acme/act/model.pt",
         "(?s)has no file model.pt at main.*hf upload acme/act weights/model.pt model.pt"),
        (lambda hub: hub.add_file("acme/act", "model.pt", BIG), "hf://acme/act@v9/model.pt",
         "no branch, tag or commit named v9"),
        (lambda hub: hub.add_file("acme/gated", "model.pt", BIG, gated=True), "hf://acme/gated/model.pt",
         "is gated"),
        (lambda hub: hub.add_file("acme/act", "model.pt", b"{}", lfs=False), "hf://acme/act/model.pt",
         "(?s)small file kept in git.*curl -fL --create-dirs -o weights/model.pt https://huggingface.co/acme/act/resolve/"),
    ],
)
def test_hub_problems_are_explained(fake_hub, tmp_path: Path, setup, reference: str, message: str) -> None:  # noqa: F811
    project = _prepare_project(tmp_path)
    setup(fake_hub)
    _reference(project, {"weights/model.pt": reference})
    with pytest.raises(BuildError, match=message):
        build_mrbot(project)


def test_private_weights_use_the_hf_login_token(fake_hub, tmp_path: Path) -> None:  # noqa: F811
    project = _prepare_project(tmp_path)
    fake_hub.add_file("acme/secret", "model.pt", BIG, private=True)
    _reference(project, {"weights/model.pt": "hf://acme/secret/model.pt"})
    with pytest.raises(BuildError, match="hf auth login"):
        build_mrbot(project)
    token_file = tmp_path / ".hf" / "token"          # where `hf auth login` writes it (HF_HOME from conftest)
    token_file.parent.mkdir(parents=True, exist_ok=True)
    token_file.write_text("hf_test\n")
    assert _extract_manifest(build_mrbot(project)).remote_weights


def test_offline_build_with_references_is_explained(tmp_path: Path) -> None:
    project = _prepare_project(tmp_path)
    _reference(project, {"weights/model.pt": "hf://acme/act/model.pt"})
    with pytest.raises(BuildError, match="can't reach Hugging Face to check weights/model.pt"):
        build_mrbot(project)
    assert not list((project / "dist").glob("*.tmp"))


def test_renamed_model_repo_is_pinned_under_its_new_name(fake_hub, tmp_path: Path) -> None:  # noqa: F811
    project = _prepare_project(tmp_path)
    fake_hub.add_file("acme/old", "model.pt", BIG)
    fake_hub.rename("acme/old", "acme/new")
    _reference(project, {"weights/model.pt": "hf://acme/old/model.pt"})
    lines: list[str] = []
    manifest = _extract_manifest(build_mrbot(project, log=lines.append))
    assert "/acme/new/resolve/" in manifest.remote_weights[0].url
    assert any("acme/old moved to acme/new" in line for line in lines)


@pytest.mark.parametrize(
    ("table", "message"),
    [
        ('policy.pt = "hf://acme/act/policy.pt"', "is a table, not a link"),
        ('"policy.pt" = "hf://acme/act/policy.pt"', 'did you mean "weights/policy.pt"'),
        ('"weights/policy.pt" = "acme/act/policy.pt"', "expected hf://"),
        ('"weights/a.pt" = "hf://acme/act/a.pt"\n"weights/A.pt" = "hf://acme/act/a.pt"', "name the same file"),
        ('"Weights/a.pt" = "hf://acme/act/a.pt"', 'did you mean "weights/a.pt"'),
        ("weights/policy.pt = 1", "must be quoted"),
    ],
)
def test_config_mistakes_get_exact_fixes(tmp_path: Path, table: str, message: str) -> None:
    project = _prepare_project(tmp_path)
    py = project / "pyproject.toml"
    py.write_text(py.read_text() + "\n[tool.monorobot.weights]\n" + table + "\n")
    with pytest.raises(BuildError, match=message):
        build_mrbot(project)


def test_large_bundled_weights_get_the_hugging_face_recipe(tmp_path: Path, monkeypatch) -> None:
    from monorobot.packaging import build as build_module

    monkeypatch.setattr(build_module, "LARGE_BUNDLED_WEIGHT_BYTES", 50)
    project = _prepare_project(tmp_path)
    lines: list[str] = []
    out = build_mrbot(project, log=lines.append)
    assert out.is_file()
    warning = "\n".join(lines)
    assert "weights/policy.pt is" in warning and "hf upload <your-hf-username>/smoke_app" in warning
    assert '"weights/policy.pt" = "hf://<your-hf-username>/smoke_app/policy.pt"' in warning


TELEOP_YAML = (
    "rate_hz: 60\n"
    "robot:\n  type: hf_so101_follower\n  isolate: true\n  kwargs: {use_default_calibration: true}\n"
    "also_uses:\n"
    "  - name: leader\n"
    "    type: hf_so101_leader\n"
    "    required: true\n"
    "    isolate: true\n"
    "    kwargs: {use_default_calibration: true}\n"
    "devices: []\n"
)


def _teleop_project(tmp_path: Path, tool: str = "", *, robot_yaml: str = TELEOP_YAML) -> Path:
    project = init_project("teleop", parent=tmp_path)
    (project / "robot.yaml").write_text(robot_yaml)
    (project / "pyproject.toml").write_text(
        '[project]\nname = "teleop"\nversion = "0.1.0"\n'
        'description = "Move the leader arm and the follower copies it."\n'
        'license = "MIT"\ndependencies = ["monorobot"]\n'
        f'\n[tool.monorobot]\nauthor = "convex-robotics"\n{tool}'
    )
    return project


def test_build_writes_more_robots_and_the_second_robot_exactly(tmp_path: Path) -> None:
    from monorobot import __version__

    project = _teleop_project(
        tmp_path, 'robots = ["hf_so101_follower", "lynxmotion_al5d"]\nwhats_new = "First version."\n',
    )
    data = _extract_manifest(build_mrbot(project)).to_dict()
    assert data.pop("created")
    assert data == {
        "schema": "monorobot/1.2",
        "name": "teleop",
        "version": "0.1.0",
        "author": {"handle": "convex-robotics"},
        "compat": {"robots": ["hf_so101_follower", "lynxmotion_al5d"], "python": ">=3.12",
                   "monorobot": f">={__version__}"},
        "devices": {"required": [], "optional": []},
        "permissions": {"network": False, "filesystem_write": [], "gpu": "no"},
        "weights": [],
        "description": "Move the leader arm and the follower copies it.",
        "license": "MIT",
        "also_uses": [{"name": "leader", "type": "hf_so101_leader", "required": True}],
        "whats_new": "First version.",
    }


def test_engine_version_is_0_2_0_or_newer() -> None:
    # Manifest 1.2 is a visible break, so builds ask for at least 0.2.0.
    from monorobot import __version__
    from monorobot.packaging.install import _satisfies_min

    assert _satisfies_min(__version__, ">=0.2.0")


def test_second_robot_kwargs_stay_in_robot_yaml_and_required_defaults_to_true(tmp_path: Path) -> None:
    yaml = TELEOP_YAML.replace("    required: true\n", "")
    manifest = _extract_manifest(build_mrbot(_teleop_project(tmp_path, robot_yaml=yaml)))
    assert [p.to_dict() for p in manifest.also_uses] == [
        {"name": "leader", "type": "hf_so101_leader", "required": True},
    ]
    optional = TELEOP_YAML.replace("required: true", "required: false")
    manifest = _extract_manifest(build_mrbot(_teleop_project(tmp_path / "opt", robot_yaml=optional)))
    assert manifest.also_uses[0].required is False


def test_unknown_robot_type_warns_and_builds(tmp_path: Path) -> None:
    project = _teleop_project(tmp_path, 'robots = ["acme_arm_v9"]\n')
    lines: list[str] = []
    manifest = _extract_manifest(build_mrbot(project, log=lines.append))
    assert manifest.compat.robots == ["hf_so101_follower", "acme_arm_v9"]
    assert any("acme_arm_v9 is not a robot type this monorobot knows" in line for line in lines)


def test_repeated_robot_types_are_dropped(tmp_path: Path) -> None:
    project = _teleop_project(
        tmp_path, 'robots = ["lynxmotion_al5d", "hf_so101_follower", "lynxmotion_al5d"]\n',
    )
    lines: list[str] = []
    manifest = _extract_manifest(build_mrbot(project, log=lines.append))
    assert manifest.compat.robots == ["hf_so101_follower", "lynxmotion_al5d"]
    assert not any("not a robot type" in line for line in lines)


@pytest.mark.parametrize(
    ("tool", "message"),
    [
        ('robots = "lynxmotion_al5d"\n', "must be a list"),
        ('robots = ["Lynxmotion"]\n', "'Lynxmotion' is not a robot type"),
        ("robots = [7]\n", "7 is not a robot type"),
        ('robots = ["hf-so101"]\n', "'hf-so101' is not a robot type"),
        ('remix_of = "teleop"\n', "remix_of` must look like <handle>/<app>@<version>"),
        ("remix_of = 3\n", "remix_of`: expected a string"),
        ("whats_new = 3\n", "whats_new` must be a string"),
    ],
)
def test_tool_monorobot_mistakes_are_refused(tmp_path: Path, tool: str, message: str) -> None:
    with pytest.raises(BuildError, match=message):
        build_mrbot(_teleop_project(tmp_path, tool))


def test_remix_of_and_whats_new_are_written(tmp_path: Path) -> None:
    project = _teleop_project(tmp_path, 'remix_of = "convex-robotics/teleop@0.1.0"\nwhats_new = "  Smoother.\\n"\n')
    manifest = _extract_manifest(build_mrbot(project))
    assert manifest.remix_of == "convex-robotics/teleop@0.1.0"
    assert manifest.whats_new == "Smoother."


def test_long_whats_new_is_cut_to_500_characters(tmp_path: Path) -> None:
    project = _teleop_project(tmp_path, f'whats_new = "{"w" * 600}"\n')
    lines: list[str] = []
    manifest = _extract_manifest(build_mrbot(project, log=lines.append))
    assert manifest.whats_new == "w" * 500
    assert any("whats_new` is 600 characters" in line for line in lines)


@pytest.mark.parametrize(
    ("also_uses", "message"),
    [
        ("also_uses: leader\n", "`also_uses:` must be a list"),
        ("also_uses:\n  - leader\n", r"also_uses\[0\] must be a mapping"),
        ("also_uses:\n  - {name: Leader, type: hf_so101_leader}\n", r"also_uses\[0\].name must match"),
        ("also_uses:\n  - {name: leader, type: hf_so101_follower}\n", "main robot's type"),
        ("also_uses:\n  - {name: leader, type: hf_so101_leader, required: maybe}\n", "required must be true or false"),
        ("also_uses:\n  - {name: a, type: hf_so101_leader}\n  - {name: b, type: lynxmotion_al5d}\n",
         "At most 1 is allowed"),
    ],
)
def test_second_robot_mistakes_are_refused(tmp_path: Path, also_uses: str, message: str) -> None:
    yaml = "robot:\n  type: hf_so101_follower\n" + also_uses
    with pytest.raises(BuildError, match=message):
        build_mrbot(_teleop_project(tmp_path, robot_yaml=yaml))


def test_unknown_second_robot_type_warns(tmp_path: Path) -> None:
    yaml = "robot:\n  type: hf_so101_follower\nalso_uses:\n  - {name: helper, type: acme_arm_v9, required: false}\n"
    lines: list[str] = []
    manifest = _extract_manifest(build_mrbot(_teleop_project(tmp_path, robot_yaml=yaml), log=lines.append))
    assert manifest.also_uses[0].type == "acme_arm_v9"
    assert any("acme_arm_v9 is not a robot type this monorobot knows" in line for line in lines)


def test_second_robot_with_referenced_weights_takes_schema_1_2(fake_hub, tmp_path: Path) -> None:  # noqa: F811
    project = _teleop_project(tmp_path)
    fake_hub.add_file("acme/act", "model.pt", BIG)
    _reference(project, {"weights/model.pt": "hf://acme/act/model.pt"})
    manifest = _extract_manifest(build_mrbot(project))
    assert manifest.schema == "monorobot/1.2"
    assert manifest.remote_weights and manifest.also_uses


def test_template_project_still_builds_a_1_0_package(tmp_path: Path) -> None:
    project = init_project("plain", parent=tmp_path)
    manifest = _extract_manifest(build_mrbot(project))
    assert manifest.schema == "monorobot/1.0"
    assert manifest.compat.robots == ["hf_so101_follower"]
    data = manifest.to_dict()
    assert not {"also_uses", "remix_of", "whats_new"} & set(data)


# --- [tool.monorobot] inputs


def _with_tool(project: Path, tool: str) -> Path:
    pyproject = project / "pyproject.toml"
    pyproject.write_text(pyproject.read_text() + tool)
    return project


def test_inputs_reach_the_manifest(tmp_path: Path) -> None:
    project = _with_tool(_prepare_project(tmp_path), '\n[tool.monorobot]\ninputs = ["text"]\n')
    assert _extract_manifest(build_mrbot(project)).inputs == ["text"]


def test_no_inputs_writes_no_field(tmp_path: Path) -> None:
    out = build_mrbot(_prepare_project(tmp_path))
    with tarfile.open(out, "r:gz") as tar:
        stream = tar.extractfile(MANIFEST_FILENAME)
        assert stream is not None
        assert '"inputs"' not in stream.read().decode()


@pytest.mark.parametrize(("value", "words"), [
    ('["voice"]', '`[tool.monorobot] inputs` in pyproject.toml: "voice" is not an input. Use "text".'),
    ('[3]', '`[tool.monorobot] inputs` in pyproject.toml: 3 is not an input. Use "text".'),
    ('["text", "text"]', '`[tool.monorobot] inputs` in pyproject.toml lists "text" twice.'),
    ('"text"', '`[tool.monorobot] inputs` in pyproject.toml must be a list, like inputs = ["text"]'),
])
def test_a_bad_input_fails_the_build(tmp_path: Path, value: str, words: str) -> None:
    project = _with_tool(_prepare_project(tmp_path), f"\n[tool.monorobot]\ninputs = {value}\n")
    with pytest.raises(BuildError) as caught:
        build_mrbot(project)
    assert str(caught.value) == words


# --- LICENSE and NOTICE


def test_license_and_notice_are_packed_when_present(tmp_path: Path) -> None:
    project = _prepare_project(tmp_path)
    (project / "LICENSE").write_text("Apache License\nVersion 2.0, January 2004\n")
    (project / "NOTICE").write_text("Wave\nCopyright 2026 the wave authors\n")
    names = _tar_names(build_mrbot(project))
    assert {"LICENSE", "NOTICE"} <= names


def test_a_build_without_license_or_notice_still_works(tmp_path: Path) -> None:
    project = _prepare_project(tmp_path)
    for name in ("LICENSE", "NOTICE"):
        (project / name).unlink(missing_ok=True)
    names = _tar_names(build_mrbot(project))
    assert "LICENSE" not in names and "NOTICE" not in names
    assert {"main.py", "robot.yaml", "pyproject.toml"} <= names

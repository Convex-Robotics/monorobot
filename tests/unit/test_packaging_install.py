"""Unit tests for ``monorobot.packaging.install.install_mrbot``."""

from __future__ import annotations

import re
import tarfile
import tempfile
from io import BytesIO
from pathlib import Path

import pytest

from monorobot.cli.init import init_project
from monorobot.packaging.build import build_mrbot
from monorobot.packaging.install import (
    CompatError,
    InstallError,
    _compat_check,
    _parse_version_tuple,
    _satisfies_min,
    install_mrbot,
)
from monorobot.packaging.manifest import MANIFEST_FILENAME, SCHEMA_ALSO_USES, AlsoUses, Compat, Manifest
from tests.unit.mrbot_helpers import repack


def _prepare_project(tmp_path: Path, *, name: str = "installee") -> Path:
    project = init_project(name, parent=tmp_path)
    weights = project / "weights"
    weights.mkdir()
    (weights / "policy.pt").write_bytes(b"\x11\x22\x33" * 32)
    return project


def test_install_unpacks_to_apps_root(tmp_path: Path) -> None:
    project = _prepare_project(tmp_path)
    mrbot = build_mrbot(project)

    apps_root = tmp_path / ".monorobot" / "apps"
    dest, manifest = install_mrbot(mrbot, apps_root=apps_root)

    assert dest == (apps_root / "installee").resolve()
    assert (dest / "main.py").is_file()
    assert (dest / "robot.yaml").is_file()
    assert (dest / "weights" / "policy.pt").is_file()
    assert manifest.name == "installee"


def test_on_step_names_only_the_install_for_a_package_with_no_weights_to_fetch(tmp_path: Path) -> None:
    mrbot = build_mrbot(_prepare_project(tmp_path))
    apps_root = tmp_path / ".monorobot" / "apps"
    heard: list[tuple[str, bool]] = []

    def step(name: str) -> None:
        heard.append((name, (apps_root / "installee").exists()))

    install_mrbot(mrbot, apps_root=apps_root, on_step=step)
    assert heard == [("install", False)]


def test_install_verifies_weight_sha(tmp_path: Path) -> None:
    project = _prepare_project(tmp_path)
    mrbot = build_mrbot(project)

    tampered = tmp_path / "tampered.mrbot"

    def _flip_sha(m: Manifest) -> None:
        m.weights[0].sha256 = "0" * 64

    repack(mrbot, tampered, mutate=_flip_sha)

    with pytest.raises(InstallError, match="sha256 mismatch"):
        install_mrbot(tampered, apps_root=tmp_path / ".monorobot" / "apps")


def test_install_refuses_unknown_robot_slug(tmp_path: Path) -> None:
    project = _prepare_project(tmp_path)
    mrbot = build_mrbot(project)

    modified = tmp_path / "modified.mrbot"

    def _rewrite_robot(m: Manifest) -> None:
        m.compat.robots = ["nonexistent_robot_slug"]

    repack(mrbot, modified, mutate=_rewrite_robot)

    with pytest.raises(InstallError, match="not registered on this host"):
        install_mrbot(modified, apps_root=tmp_path / ".monorobot" / "apps")


def test_force_bypasses_compat_check(tmp_path: Path) -> None:
    project = _prepare_project(tmp_path)
    mrbot = build_mrbot(project)

    modified = tmp_path / "modified.mrbot"

    def _rewrite_robot(m: Manifest) -> None:
        m.compat.robots = ["nonexistent_robot_slug"]

    repack(mrbot, modified, mutate=_rewrite_robot)

    dest, _ = install_mrbot(modified, apps_root=tmp_path / ".monorobot" / "apps", force=True)
    assert dest.is_dir()


def test_install_refuses_newer_monorobot_requirement(tmp_path: Path) -> None:
    project = _prepare_project(tmp_path)
    mrbot = build_mrbot(project)

    modified = tmp_path / "modified.mrbot"

    def _bump_monorobot(m: Manifest) -> None:
        m.compat.monorobot = ">=99.0.0"

    repack(mrbot, modified, mutate=_bump_monorobot)

    with pytest.raises(CompatError, match="needs monorobot"):
        install_mrbot(modified, apps_root=tmp_path / ".monorobot" / "apps")


LEADER = AlsoUses(name="leader", type="hf_so101_leader", required=True)


def _compat_manifest(robots: list[str], also_uses: list[AlsoUses]) -> Manifest:
    return Manifest(
        name="multi", version="0.1.0", compat=Compat(robots=robots), also_uses=list(also_uses),
        schema=SCHEMA_ALSO_USES if also_uses else "monorobot/1.0",
    )


@pytest.mark.parametrize(
    ("robots", "also_uses", "problem"),
    [
        (["hf_so101_follower"], [], None),
        (["acme_arm_v9", "lynxmotion_al5d"], [], None),
        (["hf_so101_follower", "acme_arm_v9"], [], None),
        (["acme_arm_v9", "acme_arm_v10"], [], "not registered on this host: acme_arm_v9, acme_arm_v10"),
        (["hf_so101_follower"], [LEADER], None),
        (["hf_so101_follower"], [AlsoUses("helper", "acme_arm_v9", required=True)],
         r"second robot type\(s\) not registered on this host: acme_arm_v9 \(helper\)"),
        (["hf_so101_follower"], [AlsoUses("helper", "acme_arm_v9", required=False)], None),
        ([], [], None),
    ],
)
def test_compat_needs_one_known_robot_and_every_required_second_robot(
    robots: list[str], also_uses: list[AlsoUses], problem: str | None,
) -> None:
    problems = _compat_check(_compat_manifest(robots, also_uses), force=False)
    if problem is None:
        assert problems == []
    else:
        assert len(problems) == 1 and re.search(problem, problems[0])
    assert _compat_check(_compat_manifest(robots, also_uses), force=True) == []


def _repacked(tmp_path: Path, mutate) -> Path:
    mrbot = build_mrbot(_prepare_project(tmp_path))
    return repack(mrbot, tmp_path / "modified.mrbot", mutate=mutate)


def test_install_refuses_with_compat_error_when_a_required_second_robot_is_unknown(tmp_path: Path) -> None:
    def _add_peer(m: Manifest) -> None:
        m.schema = SCHEMA_ALSO_USES
        m.also_uses = [AlsoUses("helper", "acme_arm_v9", required=True)]

    modified = _repacked(tmp_path, _add_peer)
    with pytest.raises(CompatError, match="acme_arm_v9") as excinfo:
        install_mrbot(modified, apps_root=tmp_path / ".monorobot" / "apps")
    assert isinstance(excinfo.value, InstallError)
    dest, manifest = install_mrbot(modified, apps_root=tmp_path / ".monorobot" / "apps", force=True)
    assert dest.is_dir() and manifest.also_uses[0].name == "helper"


def test_install_accepts_an_app_for_several_robots_when_one_is_known(tmp_path: Path) -> None:
    def _more_robots(m: Manifest) -> None:
        m.compat.robots = ["acme_arm_v9", "hf_so101_follower"]
        m.schema = SCHEMA_ALSO_USES
        m.also_uses = [AlsoUses("leader", "hf_so101_leader", required=False)]

    dest, manifest = install_mrbot(_repacked(tmp_path, _more_robots), apps_root=tmp_path / ".monorobot" / "apps")
    assert dest.is_dir() and manifest.compat.robots == ["acme_arm_v9", "hf_so101_follower"]


def test_unknown_robots_raise_compat_error(tmp_path: Path) -> None:
    def _rewrite_robot(m: Manifest) -> None:
        m.compat.robots = ["nonexistent_robot_slug"]

    with pytest.raises(CompatError, match="not registered on this host"):
        install_mrbot(_repacked(tmp_path, _rewrite_robot), apps_root=tmp_path / ".monorobot" / "apps")


def test_install_refuses_existing_dir_without_force(tmp_path: Path) -> None:
    project = _prepare_project(tmp_path)
    mrbot = build_mrbot(project)
    apps_root = tmp_path / ".monorobot" / "apps"

    install_mrbot(mrbot, apps_root=apps_root)
    with pytest.raises(InstallError, match="already exists"):
        install_mrbot(mrbot, apps_root=apps_root)


def test_force_backs_up_existing_dir(tmp_path: Path) -> None:
    project = _prepare_project(tmp_path)
    mrbot = build_mrbot(project)
    apps_root = tmp_path / ".monorobot" / "apps"

    dest, _ = install_mrbot(mrbot, apps_root=apps_root)
    (dest / "user_edit.txt").write_text("do not lose me")

    dest2, _ = install_mrbot(mrbot, apps_root=apps_root, force=True)
    assert dest2 == dest
    backup = dest.with_name(dest.name + ".backup")
    assert backup.is_dir()
    assert (backup / "user_edit.txt").read_text() == "do not lose me"


def test_install_rejects_tarball_without_manifest(tmp_path: Path) -> None:
    bogus = tmp_path / "bogus.mrbot"
    with tarfile.open(bogus, "w:gz") as tar:
        info = tarfile.TarInfo(name="hello.txt")
        info.size = 5
        tar.addfile(info, BytesIO(b"hello"))

    with pytest.raises(InstallError, match="no manifest.json"):
        install_mrbot(bogus, apps_root=tmp_path / "apps")


@pytest.mark.parametrize(
    "installed, spec, expected",
    [
        ("0.1.0", ">=0.1.0", True),
        ("0.1.0", ">=0.1", True),
        ("0.1", ">=0.1.0", True),
        ("1.2.3", ">=1.0.0", True),
        ("1.0.0", ">=2.0.0", False),
        ("0.1.0", "", True),
        ("1.0.0+dirty", ">=1.0.0", True),
    ],
)
def test_satisfies_min_variants(installed: str, spec: str, expected: bool) -> None:
    assert _satisfies_min(installed, spec) is expected


def test_satisfies_min_rejects_unknown_operators() -> None:
    for spec in ["==1.0", "<1.0", "~=1.0", "1.0"]:
        with pytest.raises(InstallError, match="unsupported version specifier"):
            _satisfies_min("1.0.0", spec)


def test_parse_version_tuple_edge_cases() -> None:
    assert _parse_version_tuple("1.0.0") == (1, 0, 0)
    assert _parse_version_tuple("0") == (0,)
    assert _parse_version_tuple("") == ()
    assert _parse_version_tuple("2026.09.16") == (2026, 9, 16)
    assert _parse_version_tuple("1.0.0+dirty") == (1, 0, 0)


def test_parse_version_prerelease_strictly_less_than_stable() -> None:
    assert _parse_version_tuple("1.0.0a1") == (1, 0, 0)
    assert _parse_version_tuple("1.0.0-alpha") == (1, 0, 0)
    assert _satisfies_min("1.0.0a1", ">=1.0.0") is False
    assert _satisfies_min("1.0.0-alpha", ">=1.0.0") is False
    assert _satisfies_min("1.0.0a1", ">=1.0.0a1") is True


def test_install_verifies_weight_size_independent_of_sha(tmp_path: Path) -> None:
    project = _prepare_project(tmp_path)
    mrbot = build_mrbot(project)

    modified = tmp_path / "size_mismatch.mrbot"

    def _bump_size(m: Manifest) -> None:
        m.weights[0].size += 1

    repack(mrbot, modified, mutate=_bump_size)

    with pytest.raises(InstallError, match="size mismatch"):
        install_mrbot(modified, apps_root=tmp_path / ".monorobot" / "apps")


def test_install_refuses_gzip_bomb(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from monorobot.packaging import install as install_mod

    project = _prepare_project(tmp_path)
    mrbot = build_mrbot(project)
    monkeypatch.setattr(install_mod, "_MAX_UNCOMPRESSED_BYTES", 100)

    with pytest.raises(InstallError, match="uncompressed size"):
        install_mrbot(mrbot, apps_root=tmp_path / "apps")


def test_install_refuses_oversized_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from monorobot.packaging import install as install_mod

    project = _prepare_project(tmp_path)
    mrbot = build_mrbot(project)
    monkeypatch.setattr(install_mod, "_MAX_MANIFEST_BYTES", 32)

    with pytest.raises(InstallError, match="suspiciously large"):
        install_mrbot(mrbot, apps_root=tmp_path / "apps")


def test_install_rejects_symlink_member_escaping_dest(tmp_path: Path) -> None:
    project = _prepare_project(tmp_path)
    mrbot = build_mrbot(project)

    malicious = repack(
        mrbot, tmp_path / "sym_escape.mrbot", links=[("innocent", tarfile.SYMTYPE, "../../../../etc/passwd")],
    )

    with pytest.raises(InstallError, match="links are not allowed in a .mrbot — refusing symlink 'innocent'"):
        install_mrbot(malicious, apps_root=tmp_path / "apps")
    assert not (tmp_path / "apps" / "installee").exists()


def test_install_rejects_hardlink_escape(tmp_path: Path) -> None:
    project = _prepare_project(tmp_path)
    mrbot = build_mrbot(project)

    malicious = repack(
        mrbot, tmp_path / "hardlink_escape.mrbot", links=[("innocent", tarfile.LNKTYPE, "../../../../etc/passwd")],
    )

    # Packages without referenced weights may carry internal hardlinks; an escaping one is still refused.
    with pytest.raises(InstallError, match="refusing hardlink pointing outside install dir"):
        install_mrbot(malicious, apps_root=tmp_path / "apps")


def test_install_rejects_even_an_internal_symlink(tmp_path: Path) -> None:
    """build never packages links, and an internal one could redirect a later write, so all are refused."""
    project = _prepare_project(tmp_path)
    mrbot = build_mrbot(project)
    malicious = repack(mrbot, tmp_path / "internal_link.mrbot", links=[("shortcut", tarfile.SYMTYPE, "weights")])
    with pytest.raises(InstallError, match="links are not allowed"):
        install_mrbot(malicious, apps_root=tmp_path / "apps")


def test_force_install_failing_before_the_swap_keeps_the_old_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from monorobot.packaging import install as install_mod

    project = _prepare_project(tmp_path)
    mrbot = build_mrbot(project)
    apps_root = tmp_path / "apps"

    dest, _ = install_mrbot(mrbot, apps_root=apps_root)
    marker = dest / "USER_EDIT.txt"
    marker.write_text("do-not-lose")

    def _boom(_project: Path, _manifest) -> None:
        raise InstallError("simulated failure post-extract")

    monkeypatch.setattr(install_mod, "_verify_weights", _boom)

    with pytest.raises(InstallError, match="simulated failure"):
        install_mrbot(mrbot, apps_root=apps_root, force=True)

    assert dest.is_dir()
    assert marker.is_file()
    assert not dest.with_name(dest.name + ".backup").exists()


def test_force_install_failing_mid_swap_restores_the_backup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = _prepare_project(tmp_path)
    mrbot = build_mrbot(project)
    apps_root = tmp_path / "apps"

    dest, _ = install_mrbot(mrbot, apps_root=apps_root)
    marker = dest / "USER_EDIT.txt"
    marker.write_text("do-not-lose")

    real_replace = Path.replace

    def replace(self: Path, target):
        if self.name.endswith(".installing"):
            assert dest.with_name(dest.name + ".backup").is_dir(), "the old install should be moved aside first"
            raise OSError("simulated failure moving the new copy in")
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", replace)

    with pytest.raises(OSError, match="simulated failure"):
        install_mrbot(mrbot, apps_root=apps_root, force=True)

    assert marker.read_text() == "do-not-lose"
    assert not dest.with_name(dest.name + ".backup").exists()
    assert not list(apps_root.glob("*.installing"))


def test_install_rejects_path_traversal(tmp_path: Path) -> None:
    project = _prepare_project(tmp_path)
    mrbot = build_mrbot(project)

    malicious = tmp_path / "evil.mrbot"
    with tarfile.open(mrbot, "r:gz") as src:
        payloads = {m.name: src.extractfile(m).read() for m in src.getmembers() if m.isfile()}

    with tarfile.open(malicious, "w:gz") as dst:
        for name, data in payloads.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            dst.addfile(info, BytesIO(data))
        evil = tarfile.TarInfo(name="../evil.txt")
        evil.size = 4
        dst.addfile(evil, BytesIO(b"boom"))

    with pytest.raises(InstallError, match="outside install dir"):
        install_mrbot(malicious, apps_root=tmp_path / "apps")


def _versioned(tmp_path: Path, version: str, mutate=None) -> Path:
    project = init_project("installee", parent=Path(tempfile.mkdtemp(prefix=f"src-{version}-", dir=tmp_path)))
    py = project / "pyproject.toml"
    py.write_text(py.read_text().replace('version = "0.1.0"', f'version = "{version}"'), encoding="utf-8")
    mrbot = build_mrbot(project)
    if mutate is None:
        return mrbot
    return repack(mrbot, project.parent / "modified.mrbot", mutate=mutate)


def _needs_newer_engine(m: Manifest) -> None:
    m.compat.monorobot = ">=99.0.0"


def test_an_update_refuses_a_version_this_engine_cannot_run(tmp_path: Path) -> None:
    apps_root = tmp_path / ".monorobot" / "apps"
    install_mrbot(_versioned(tmp_path, "0.1.0"), apps_root=apps_root)
    newer = _versioned(tmp_path, "0.2.0", _needs_newer_engine)

    with pytest.raises(CompatError, match="needs monorobot >=99.0.0"):
        install_mrbot(newer, apps_root=apps_root, replace=True)
    assert Manifest.load(apps_root / "installee" / MANIFEST_FILENAME).version == "0.1.0"
    assert not (apps_root / "installee.backup").exists()

    dest, manifest = install_mrbot(newer, apps_root=apps_root, force=True)
    assert manifest.version == "0.2.0" and dest.is_dir()


def test_an_update_replaces_the_same_app_and_keeps_one_backup(tmp_path: Path) -> None:
    apps_root = tmp_path / ".monorobot" / "apps"
    install_mrbot(_versioned(tmp_path, "0.1.0"), apps_root=apps_root)
    with pytest.raises(InstallError, match="already exists"):
        install_mrbot(_versioned(tmp_path, "0.2.0"), apps_root=apps_root)

    install_mrbot(_versioned(tmp_path, "0.2.0"), apps_root=apps_root, replace=True)
    install_mrbot(_versioned(tmp_path, "0.3.0"), apps_root=apps_root, replace=True)

    assert sorted(p.name for p in apps_root.iterdir()) == ["installee", "installee.backup"]
    assert Manifest.load(apps_root / "installee" / MANIFEST_FILENAME).version == "0.3.0"
    assert Manifest.load(apps_root / "installee.backup" / MANIFEST_FILENAME).version == "0.2.0"


def test_replace_never_replaces_another_makers_app(tmp_path: Path) -> None:
    from monorobot.packaging.install import InstallOrigin, NameClashError

    apps_root = tmp_path / ".monorobot" / "apps"
    install_mrbot(_versioned(tmp_path, "0.1.0"), apps_root=apps_root, origin=InstallOrigin("store", owner="acme"))
    with pytest.raises(NameClashError):
        install_mrbot(
            _versioned(tmp_path, "0.2.0"), apps_root=apps_root, replace=True,
            origin=InstallOrigin("store", owner="zed"),
        )

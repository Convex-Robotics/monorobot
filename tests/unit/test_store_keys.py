"""``monorobot.store.keys``: signing-key onboarding."""

from __future__ import annotations

import os
import pwd
import stat
from pathlib import Path

import pytest

from monorobot.packaging.signing import SIGNING_KEY_ENV, default_key_path
from monorobot.paths import signing_key_dir
from monorobot.store.errors import StoreError
from monorobot.store.keys import (
    DEDICATED_KEY_NAME,
    ensure_signing_key,
    generate_dedicated_key,
    key_is_registered,
    local_ed25519_keys,
    match_key_on_github,
    read_local_key,
    upload_instructions,
)

from .store_helpers import FakeGitHub, local_server, make_ed25519_key, requires_sshsig  # noqa: F401

pytestmark = requires_sshsig


@pytest.fixture
def gh(local_server) -> FakeGitHub:  # noqa: F811
    return FakeGitHub(local_server, login="wizard")


def test_local_keys_only_ed25519_pairs(tmp_path: Path) -> None:
    ssh = tmp_path / "ssh"
    ssh.mkdir()
    _, pub_a = make_ed25519_key(ssh, "id_ed25519")
    make_ed25519_key(ssh, "work_key")
    (ssh / "orphan.pub").write_text(pub_a, encoding="utf-8")                      # no private half
    (ssh / "id_rsa.pub").write_text("ssh-rsa AAAAB3NzaC1yc2E= rsa\n", encoding="utf-8")
    (ssh / "id_rsa").write_text("not really a key", encoding="utf-8")

    found = local_ed25519_keys(ssh)
    assert [k.private_path.name for k in found] == ["id_ed25519", "work_key"]
    assert read_local_key(ssh / "id_rsa") is None
    assert read_local_key(ssh / "missing") is None


def test_match_against_github_keys(tmp_path: Path) -> None:
    key, pub = make_ed25519_key(tmp_path, "k")
    local = read_local_key(key)
    assert local is not None
    assert match_key_on_github([local], ["ssh-rsa AAAAB3NzaC1yc2E= old", pub]) is local
    assert match_key_on_github([local], ["ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOTHER other"]) is None


def test_generate_dedicated_key_is_idempotent_and_private(tmp_path: Path) -> None:
    ssh = tmp_path / "ssh"
    first = generate_dedicated_key(ssh, comment="monorobot wizard")
    assert first.private_path == ssh / DEDICATED_KEY_NAME
    assert first.public_line.startswith("ssh-ed25519 ")
    if os.name != "nt":
        assert stat.S_IMODE(os.stat(first.private_path).st_mode) == 0o600
        assert stat.S_IMODE(os.stat(ssh).st_mode) == 0o700
    second = generate_dedicated_key(ssh, comment="ignored")
    assert second == first


def _real_ssh_listing() -> list[tuple[str, int, int]]:
    """Names, sizes and modification times in the real user's ``~/.ssh``: looked at, never touched."""
    real = Path(pwd.getpwuid(os.getuid()).pw_dir) / ".ssh"
    if not real.is_dir():
        return []
    return sorted((p.name, p.lstat().st_size, p.lstat().st_mtime_ns) for p in real.iterdir())


@pytest.fixture
def fake_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    return home


def test_the_default_home_keeps_keys_in_ssh(fake_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MONOROBOT_HOME")
    assert signing_key_dir() == fake_home / ".ssh"
    monkeypatch.setenv("MONOROBOT_HOME", "")
    assert signing_key_dir() == fake_home / ".ssh"
    monkeypatch.setenv("MONOROBOT_HOME", str(fake_home / ".monorobot"))
    assert signing_key_dir() == fake_home / ".ssh"
    monkeypatch.setenv("MONOROBOT_HOME", str(fake_home / "x" / ".." / ".monorobot"))   # resolves to it
    assert signing_key_dir() == fake_home / ".ssh"
    monkeypatch.setenv("MONOROBOT_HOME", "~/.monorobot")
    assert signing_key_dir() == fake_home / ".ssh"
    monkeypatch.delenv(SIGNING_KEY_ENV, raising=False)
    assert default_key_path() == fake_home / ".ssh" / "id_ed25519"


def test_any_other_home_keeps_keys_in_its_own_folder(fake_home: Path, tmp_path: Path, monkeypatch) -> None:
    engine = tmp_path / "sandbox" / ".monorobot"
    monkeypatch.setenv("MONOROBOT_HOME", str(engine))
    assert signing_key_dir() == engine / "keys"
    monkeypatch.delenv(SIGNING_KEY_ENV, raising=False)
    assert default_key_path() == engine / "keys" / "id_ed25519"
    monkeypatch.setenv(SIGNING_KEY_ENV, str(tmp_path / "chosen"))
    assert default_key_path() == tmp_path / "chosen"
    monkeypatch.setenv("MONOROBOT_HOME", str(fake_home / "elsewhere"))   # under HOME, still not ~/.monorobot
    assert signing_key_dir() == fake_home / "elsewhere" / "keys"


def test_a_key_made_in_a_sandboxed_home_is_private_and_the_real_ssh_is_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    before = _real_ssh_listing()
    engine = tmp_path / "sandbox" / ".monorobot"
    monkeypatch.setenv("MONOROBOT_HOME", str(engine))
    key = generate_dedicated_key(signing_key_dir(), comment="monorobot wizard")
    assert key.private_path == engine / "keys" / DEDICATED_KEY_NAME
    if os.name != "nt":
        assert stat.S_IMODE(os.stat(key.private_path).st_mode) == 0o600
        assert stat.S_IMODE(os.stat(engine / "keys").st_mode) == 0o700
        assert stat.S_IMODE(os.stat(engine).st_mode) == 0o700
    assert [k.private_path for k in local_ed25519_keys(signing_key_dir())] == [key.private_path]
    assert _real_ssh_listing() == before


def test_a_loose_key_folder_in_the_engine_home_is_made_private(tmp_path: Path, monkeypatch) -> None:
    engine = tmp_path / ".monorobot"
    monkeypatch.setenv("MONOROBOT_HOME", str(engine))
    (engine / "keys").mkdir(parents=True)
    os.chmod(engine / "keys", 0o755)
    generate_dedicated_key(signing_key_dir(), comment="monorobot wizard")
    if os.name != "nt":
        assert stat.S_IMODE(os.stat(engine / "keys").st_mode) == 0o700


def test_ensure_reuses_a_local_key_already_on_github(gh: FakeGitHub, tmp_path: Path) -> None:
    ssh = tmp_path / "ssh"
    ssh.mkdir()
    _, pub = make_ed25519_key(ssh, "id_ed25519")
    gh.keys["wizard"] = [pub]
    setup = ensure_signing_key(gh, "wizard", ssh_directory=ssh)
    assert setup.status == "matched" and setup.registered
    assert setup.key is not None and setup.key.private_path == ssh / "id_ed25519"
    assert not any(c.startswith("add_ssh_signing_key") for c in gh.calls)
    assert not (ssh / DEDICATED_KEY_NAME).exists()


def test_ensure_creates_and_registers_a_dedicated_key(gh: FakeGitHub, tmp_path: Path) -> None:
    ssh = tmp_path / "ssh"
    ssh.mkdir()
    make_ed25519_key(ssh, "id_ed25519")   # personal key, NOT on this GitHub account
    setup = ensure_signing_key(gh, "wizard", ssh_directory=ssh)
    assert setup.status == "registered" and setup.created and setup.registered
    assert setup.key is not None and setup.key.private_path == ssh / DEDICATED_KEY_NAME
    assert key_is_registered(gh, "wizard", setup.key)
    assert (ssh / "id_ed25519").exists()  # personal key untouched


def test_ensure_reports_when_token_cannot_add_keys(gh: FakeGitHub, tmp_path: Path) -> None:
    gh.can_add_keys = False
    ssh = tmp_path / "ssh"
    setup = ensure_signing_key(gh, "wizard", ssh_directory=ssh)
    assert setup.status == "needs-upload" and not setup.registered
    assert setup.key is not None and setup.key.private_path.exists()
    text = upload_instructions(setup.key, "wizard", via_gh_cli=True)
    assert "gh auth refresh" in text and setup.key.public_line in text
    assert "gh auth refresh" not in upload_instructions(setup.key, "wizard", via_gh_cli=False)


def test_ensure_with_preferred_key(gh: FakeGitHub, tmp_path: Path) -> None:
    key, _pub = make_ed25519_key(tmp_path, "convex")
    setup = ensure_signing_key(gh, "wizard", preferred=key, ssh_directory=tmp_path / "unused")
    assert setup.status == "registered"
    assert setup.key is not None and setup.key.private_path == key
    with pytest.raises(StoreError, match="not found"):
        ensure_signing_key(gh, "wizard", preferred=tmp_path / "nope", ssh_directory=tmp_path / "unused")

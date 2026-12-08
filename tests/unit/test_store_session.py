"""``store/session.py``: sign-in with a token, and sign-out that deletes only the key monorobot made.

Every key file lives in the test's home (``tests/conftest.py`` points ``keys.ssh_dir()`` at
``<tmp>/home/.ssh``), never in the real ``~/.ssh``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from monorobot.store import keys as store_keys
from monorobot.store.auth import Credentials, credentials_path, save_credentials, saved_credentials
from monorobot.store.errors import AuthError, StoreError
from monorobot.store.session import key_fields, login_with_token, logout, lookup_login, public_half

from .store_helpers import FakeGitHub, local_server, requires_sshsig  # noqa: F401 (fixture)

BLOB = "AAAAC3NzaC1lZDI1NTE5AAAAIOv0bQ8r3w1lW8d0Yw0n4o6rjb3q1vTt2gqkqk3o9Hn1"
OTHER_BLOB = "AAAAC3NzaC1lZDI1NTE5AAAAIB9kYm9yb3RvbW9ub3JvYm90bW9ub3JvYm90bW9ubzEx"


@pytest.fixture
def fake(local_server) -> FakeGitHub:  # noqa: F811
    return FakeGitHub(local_server, login="wizard")


def _key(folder: Path, blob: str = BLOB, name: str = "monorobot_ed25519") -> Path:
    """A key pair as ``read_local_key`` sees one: the private file and a ``.pub`` with ``blob``."""
    folder.mkdir(parents=True, exist_ok=True)
    private = folder / name
    private.write_text("-----BEGIN OPENSSH PRIVATE KEY-----\nnot a real key\n", encoding="utf-8")
    (folder / f"{name}.pub").write_text(f"ssh-ed25519 {blob} monorobot wizard\n", encoding="utf-8")
    return private


def _signed_in_with(key: Path | None, *, managed: bool = True, public: str = f"ssh-ed25519 {BLOB}") -> None:
    save_credentials(Credentials(
        "gho_" + "t" * 36, "wizard", "token", signing_key=key, signing_key_registered=True,
        signing_key_managed=managed, signing_key_public=public,
    ))


def test_the_key_folder_is_the_test_home() -> None:
    assert store_keys.ssh_dir().parent.name == "home"


def test_lookup_login_asks_github_whose_token_it_is(fake: FakeGitHub) -> None:
    assert lookup_login("tok", github=lambda _t: fake) == "wizard"
    fake.login = ""
    with pytest.raises(StoreError, match="returned no login"):
        lookup_login("tok", github=lambda _t: fake)


def test_login_without_key_setup_saves_the_sign_in_and_makes_no_key(fake: FakeGitHub) -> None:
    creds = login_with_token(" gho_abc ", setup_key=False, github=lambda _t: fake)
    assert (creds.token, creds.login, creds.source, creds.signing_key) == ("gho_abc", "wizard", "token", None)
    saved = json.loads(credentials_path().read_text())
    assert saved["github_token"] == "gho_abc" and saved["login"] == "wizard" and saved["signing_key"] is None
    assert not store_keys.ssh_dir().exists()
    assert "add_ssh_signing_key" not in " ".join(fake.calls)


def test_signing_in_again_keeps_the_same_accounts_key_and_drops_another_accounts(fake: FakeGitHub) -> None:
    key = _key(store_keys.ssh_dir())
    _signed_in_with(key)
    creds = login_with_token("gho_new", setup_key=False, github=lambda _t: fake)
    assert (creds.signing_key, creds.signing_key_managed, creds.signing_key_public) == (
        key, True, f"ssh-ed25519 {BLOB}",
    )
    assert creds.token == "gho_new"

    fake.login = "someone-else"
    creds = login_with_token("gho_other", setup_key=False, github=lambda _t: fake)
    assert creds.login == "someone-else" and creds.signing_key is None
    assert key.exists()   # signing in never deletes a key

    _signed_in_with(key)
    fake.login = "wizard"
    creds = login_with_token("gho_cli", setup_key=False, github=lambda _t: fake, keep_saved_key=False)
    assert creds.signing_key is None   # the command line's --no-key: no key recorded


def test_signing_in_after_a_sign_out_records_the_kept_key_the_account_has(fake: FakeGitHub) -> None:
    key = _key(store_keys.ssh_dir())
    _signed_in_with(key)
    assert logout(keep_key=True).key_removed is False   # the key stays

    fake.keys["wizard"] = [f"ssh-ed25519 {BLOB} monorobot wizard"]
    creds = login_with_token("gho_again", setup_key=False, github=lambda _t: fake)
    assert (creds.signing_key, creds.signing_key_registered, creds.signing_key_managed) == (key, True, True)
    assert (creds.signing_key_public, creds.signing_key_needs_upload) == (f"ssh-ed25519 {BLOB}", False)
    assert saved_credentials().signing_key == key
    assert not [c for c in fake.calls if c.startswith("add_ssh_signing_key")]   # nothing uploaded
    assert logout(keep_key=False).key_removed is True   # recorded as monorobot's, so it may go

    # The account doesn't have it, or GitHub can't say: no key recorded, and the files stay.
    key = _key(store_keys.ssh_dir())
    fake.keys["wizard"] = [f"ssh-ed25519 {OTHER_BLOB} laptop"]
    assert login_with_token("gho_b", setup_key=False, github=lambda _t: fake).signing_key is None
    clear = logout(keep_key=False)
    assert (clear.key, clear.key_removed) == (None, False) and key.exists()

    class Unreachable(FakeGitHub):
        def fetch_ssh_keys(self, handle: str) -> list[str]:
            raise StoreError("github.com can't be reached")

    assert login_with_token("gho_c", setup_key=False, github=lambda _t: Unreachable(fake.server)).signing_key is None
    assert key.exists()


def test_login_with_a_known_login_skips_the_lookup(fake: FakeGitHub) -> None:
    creds = login_with_token("gho_abc", setup_key=False, login="wizard", source="gh", github=lambda _t: fake)
    assert creds.source == "gh" and "get_user" not in fake.calls
    assert "github_token" not in json.loads(credentials_path().read_text())   # gh's token is never copied


def test_a_refused_token_saves_nothing(fake: FakeGitHub) -> None:
    class Refusing(FakeGitHub):
        def get_user(self):
            raise AuthError("GitHub rejected the token")

    refusing = Refusing(fake.server)
    with pytest.raises(AuthError):
        login_with_token("gho_bad", setup_key=False, github=lambda _t: refusing)
    assert not credentials_path().exists()
    with pytest.raises(AuthError):
        login_with_token("   ", setup_key=False, github=lambda _t: fake)


@requires_sshsig
def test_login_with_key_setup_makes_registers_and_records_the_key(fake: FakeGitHub) -> None:
    creds = login_with_token("gho_abc", setup_key=True, github=lambda _t: fake)
    key = store_keys.ssh_dir() / "monorobot_ed25519"
    assert creds.signing_key == key and key.is_file()
    assert creds.signing_key_registered and creds.signing_key_managed and not creds.signing_key_needs_upload
    pub = key.with_name("monorobot_ed25519.pub").read_text()
    assert creds.signing_key_public == public_half(pub) and creds.signing_key_public.startswith("ssh-ed25519 ")
    assert any(public_half(line) == creds.signing_key_public for line in fake.keys["wizard"])
    saved = saved_credentials()
    assert saved is not None and saved.signing_key_public == creds.signing_key_public


@requires_sshsig
def test_a_token_that_cannot_add_keys_records_needs_upload(fake: FakeGitHub) -> None:
    fake.can_add_keys = False
    creds = login_with_token("gho_abc", setup_key=True, github=lambda _t: fake)
    assert creds.signing_key is not None and not creds.signing_key_registered
    assert creds.signing_key_needs_upload is True


def test_a_custom_key_setup_can_set_up_nothing(fake: FakeGitHub) -> None:
    creds = login_with_token("gho_abc", setup_key=True, github=lambda _t: fake, key_setup=lambda _gh, _login: None)
    assert creds.signing_key is None and key_fields(None) == {}


def test_public_half_drops_the_comment() -> None:
    assert public_half(f"ssh-ed25519 {BLOB} someone@somewhere") == f"ssh-ed25519 {BLOB}"
    assert public_half("garbage") == ""


def test_logout_signed_out_does_nothing() -> None:
    result = logout()
    assert (result.signed_out, result.key, result.key_removed) == (False, None, False)


def test_logout_deletes_the_managed_key_whose_public_half_matches() -> None:
    key = _key(store_keys.ssh_dir())
    personal = _key(store_keys.ssh_dir(), OTHER_BLOB, name="id_ed25519")
    _signed_in_with(key)
    result = logout()
    assert result.signed_out and result.key_removed and result.kept_because == ""
    assert not key.exists() and not key.with_name("monorobot_ed25519.pub").exists()
    assert personal.exists() and personal.with_name("id_ed25519.pub").exists()
    assert not credentials_path().exists()


def test_logout_keeps_the_key_when_asked() -> None:
    key = _key(store_keys.ssh_dir())
    _signed_in_with(key)
    result = logout(keep_key=True)
    assert result.signed_out and not result.key_removed and key.exists()
    assert not credentials_path().exists()


def test_a_managed_key_whose_pub_no_longer_matches_is_kept() -> None:
    key = _key(store_keys.ssh_dir(), OTHER_BLOB)   # someone replaced the key after sign-in
    _signed_in_with(key)
    lines: list[str] = []
    result = logout(log_line=lines.append)
    assert not result.key_removed and "no longer holds the key monorobot made" in result.kept_because
    assert key.exists() and key.with_name("monorobot_ed25519.pub").exists()
    assert lines and "kept the signing key" in lines[0]
    assert not credentials_path().exists()


def test_an_unmanaged_key_is_kept() -> None:
    key = _key(store_keys.ssh_dir(), name="id_ed25519")
    _signed_in_with(key, managed=False)
    result = logout()
    assert not result.key_removed and "your own key" in result.kept_because and key.exists()


def test_a_managed_key_without_a_recorded_public_half_is_kept() -> None:
    key = _key(store_keys.ssh_dir())
    _signed_in_with(key, public="")   # a sign-in saved before the public half was recorded
    result = logout()
    assert not result.key_removed and "did not record the public half" in result.kept_because and key.exists()


def test_a_managed_key_outside_this_homes_key_folder_is_kept(tmp_path: Path) -> None:
    key = _key(tmp_path / "elsewhere")
    _signed_in_with(key)
    result = logout()
    assert not result.key_removed and "not in this home's key folder" in result.kept_because and key.exists()


def test_a_managed_key_with_its_pub_missing_is_kept() -> None:
    key = _key(store_keys.ssh_dir())
    key.with_name("monorobot_ed25519.pub").unlink()
    _signed_in_with(key)
    result = logout()
    assert not result.key_removed and ".pub file is missing" in result.kept_because and key.exists()


def test_a_key_that_is_already_gone_is_neither_removed_nor_kept() -> None:
    _signed_in_with(store_keys.ssh_dir() / "monorobot_ed25519")
    result = logout()
    assert result.signed_out and not result.key_removed and result.kept_because == ""


def test_a_damaged_credentials_file_is_removed_and_deletes_no_key() -> None:
    key = _key(store_keys.ssh_dir())
    credentials_path().parent.mkdir(parents=True, exist_ok=True)
    credentials_path().write_text("{not json", encoding="utf-8")
    result = logout()
    assert result.signed_out and result.key is None and key.exists()


def test_a_gh_sign_in_signs_out_even_when_gh_is_logged_out() -> None:
    key = _key(store_keys.ssh_dir())
    save_credentials(Credentials(
        "gh-token", "wizard", "gh", signing_key=key, signing_key_registered=True, signing_key_managed=True,
        signing_key_public=f"ssh-ed25519 {BLOB}",
    ))
    result = logout()   # the autouse fixture: gh answers no token
    assert result.signed_out and result.key_removed and not key.exists()

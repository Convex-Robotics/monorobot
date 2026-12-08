"""Unit tests for ``monorobot.packaging.signing`` (real ssh-keygen, throwaway keys)."""

from __future__ import annotations

from pathlib import Path

import pytest

from monorobot.packaging.signing import (
    SigningError,
    filter_public_keys,
    sig_path_for,
    sign_file,
    verify_file,
)

from .store_helpers import make_ed25519_key, requires_sshsig

pytestmark = requires_sshsig


@pytest.fixture
def payload(tmp_path: Path) -> Path:
    path = tmp_path / "demo-0.1.0.mrbot"
    path.write_bytes(b"\x1f\x8b not really gzip but fine for signing" * 100)
    return path


def test_sign_then_verify_round_trip(tmp_path: Path, payload: Path) -> None:
    key, pub = make_ed25519_key(tmp_path)
    sig = sign_file(payload, key)
    assert sig == sig_path_for(payload)
    assert sig.is_file()

    confirmation = verify_file(payload, sig, principal="wizard", public_keys=[pub])
    assert "Good" in confirmation
    assert "wizard" in confirmation


def test_sign_replaces_an_existing_signature(tmp_path: Path, payload: Path) -> None:
    key, _pub = make_ed25519_key(tmp_path)
    sig_path_for(payload).write_bytes(b"stale")
    sig = sign_file(payload, key)
    assert sig.read_bytes() != b"stale"


def test_verify_rejects_signature_from_another_key(tmp_path: Path, payload: Path) -> None:
    key_a, _pub_a = make_ed25519_key(tmp_path, "a")
    _key_b, pub_b = make_ed25519_key(tmp_path, "b")
    sig = sign_file(payload, key_a)
    with pytest.raises(SigningError, match="does NOT verify"):
        verify_file(payload, sig, principal="wizard", public_keys=[pub_b])


def test_verify_rejects_tampered_payload(tmp_path: Path, payload: Path) -> None:
    key, pub = make_ed25519_key(tmp_path)
    sig = sign_file(payload, key)
    payload.write_bytes(payload.read_bytes() + b"x")
    with pytest.raises(SigningError, match="does NOT verify"):
        verify_file(payload, sig, principal="wizard", public_keys=[pub])


def test_verify_rejects_wrong_namespace(tmp_path: Path, payload: Path) -> None:
    key, pub = make_ed25519_key(tmp_path)
    sig = sign_file(payload, key)
    with pytest.raises(SigningError, match="does NOT verify"):
        verify_file(payload, sig, principal="wizard", public_keys=[pub], namespace="git")


def test_verify_requires_an_ed25519_key(tmp_path: Path, payload: Path) -> None:
    key, _pub = make_ed25519_key(tmp_path)
    sig = sign_file(payload, key)
    with pytest.raises(SigningError, match="no ed25519 public key"):
        verify_file(payload, sig, principal="wizard", public_keys=["ssh-rsa AAAAB3NzaC1yc2EAAAADAQABAAABAQ== x"])
    with pytest.raises(SigningError, match="no ed25519 public key"):
        verify_file(payload, sig, principal="wizard", public_keys=[])


def test_verify_rejects_bad_principal(tmp_path: Path, payload: Path) -> None:
    key, pub = make_ed25519_key(tmp_path)
    sig = sign_file(payload, key)
    with pytest.raises(SigningError, match="invalid signer principal"):
        verify_file(payload, sig, principal="wiz ard", public_keys=[pub])


def test_verify_missing_signature_file(tmp_path: Path, payload: Path) -> None:
    _key, pub = make_ed25519_key(tmp_path)
    with pytest.raises(SigningError, match="signature file missing"):
        verify_file(payload, tmp_path / "nope.sig", principal="wizard", public_keys=[pub])


def test_sign_with_missing_key_is_actionable(tmp_path: Path, payload: Path) -> None:
    with pytest.raises(SigningError, match="signing key not found"):
        sign_file(payload, tmp_path / "no_such_key")


def test_signing_key_env_overrides_default(tmp_path: Path, payload: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    key, pub = make_ed25519_key(tmp_path, "convex_key")
    monkeypatch.setenv("MONOROBOT_SIGNING_KEY", str(key))
    sig = sign_file(payload)
    assert "Good" in verify_file(payload, sig, principal="wizard", public_keys=[pub])


def test_filter_public_keys_keeps_only_well_formed_ed25519() -> None:
    keys = [
        "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIGo1 comment",
        "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIGo1 duplicate-with-other-comment",
        "ssh-rsa AAAAB3NzaC1yc2E= rsa-key",
        "ssh-ed25519",
        "ssh-ed25519 not*base64*",
        "",
    ]
    assert filter_public_keys(keys) == [("ssh-ed25519", "AAAAC3NzaC1lZDI1NTE5AAAAIGo1")]

"""Sign and verify ``.mrbot`` files with SSH keys (``ssh-keygen -Y``, which needs OpenSSH >= 8.0)."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import IO

from monorobot.paths import signing_key_dir

SIGNATURE_NAMESPACE = "monorobot"
SIG_SUFFIX = ".sig"
DEFAULT_KEY_PATH = Path("~/.ssh/id_ed25519")
SIGNING_KEY_ENV = "MONOROBOT_SIGNING_KEY"
ALLOWED_KEY_TYPES = frozenset({"ssh-ed25519"})
SUBPROCESS_TIMEOUT_S = 300.0

# Principals are GitHub handles: alphanumerics and '-', at most 39 characters.
_PRINCIPAL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9-]{0,38}$")
_B64_RE = re.compile(r"^[A-Za-z0-9+/]+={0,2}$")


class SigningError(RuntimeError):
    """Signing or verification could not be completed, or the signature is bad."""


def default_key_path() -> Path:
    """``$MONOROBOT_SIGNING_KEY`` if set, else ``id_ed25519`` in the engine's key folder."""
    override = os.environ.get(SIGNING_KEY_ENV, "").strip()
    if override:
        return Path(override).expanduser()
    return signing_key_dir() / DEFAULT_KEY_PATH.name


def sig_path_for(path: Path) -> Path:
    return path.with_name(path.name + SIG_SUFFIX)


def ssh_keygen() -> str:
    exe = shutil.which("ssh-keygen")
    if exe is None:
        raise SigningError("ssh-keygen not found — install OpenSSH (>= 8.0) to sign or verify packages")
    return exe


def _run(args: list[str], *, stdin: IO[bytes] | None = None) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            args, stdin=stdin, capture_output=True, text=True, check=False, timeout=SUBPROCESS_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired as exc:
        raise SigningError(f"{args[0]} did not finish within {SUBPROCESS_TIMEOUT_S:.0f}s") from exc
    except OSError as exc:
        raise SigningError(f"could not run {args[0]}: {exc}") from exc


def sign_file(path: Path, key_path: Path | None = None, *, namespace: str = SIGNATURE_NAMESPACE) -> Path:
    """Write ``<path>.sig`` with the private key at ``key_path``. ssh-keygen asks for a passphrase on the terminal,
    and signs through ``ssh-agent`` when ``key_path`` is the public half of a key loaded there."""
    key = key_path.expanduser() if key_path is not None else default_key_path()
    if not key.exists():
        raise SigningError(
            f"signing key not found at {key} — create one with `ssh-keygen -t ed25519`, add its "
            f"public half to your GitHub account, and point {SIGNING_KEY_ENV} (or --key) at it"
        )
    path = Path(path)
    if not path.is_file():
        raise SigningError(f"nothing to sign at {path}")
    sig = sig_path_for(path)
    sig.unlink(missing_ok=True)
    proc = _run([ssh_keygen(), "-Y", "sign", "-f", str(key), "-n", namespace, str(path)])
    if proc.returncode != 0 or not sig.is_file():
        detail = (proc.stderr or proc.stdout).strip()
        raise SigningError(f"ssh-keygen failed to sign {path.name}: {detail or f'exit {proc.returncode}'}")
    return sig


def filter_public_keys(keys: Iterable[str]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for line in keys:
        parts = line.strip().split()
        if len(parts) < 2 or parts[0] not in ALLOWED_KEY_TYPES or not _B64_RE.match(parts[1]):
            continue
        pair = (parts[0], parts[1])
        if pair not in out:
            out.append(pair)
    return out


def verify_file(
    path: Path,
    sig_path: Path,
    *,
    principal: str,
    public_keys: Iterable[str],
    namespace: str = SIGNATURE_NAMESPACE,
) -> str:
    """Return ssh-keygen's one-line confirmation when ``sig_path`` verifies ``path`` against one of ``public_keys``.
    Raises ``SigningError`` on any failure: missing tool, no usable key, or a signature that does not verify."""
    if not _PRINCIPAL_RE.match(principal):
        raise SigningError(f"invalid signer principal {principal!r}")
    usable = filter_public_keys(public_keys)
    if not usable:
        raise SigningError(
            f"{principal} has no ed25519 public key on GitHub — the signature can't be checked. "
            "The author must add the public half of their signing key under "
            "GitHub → Settings → SSH and GPG keys (as an authentication or a signing key)."
        )
    path = Path(path)
    sig_path = Path(sig_path)
    if not sig_path.is_file():
        raise SigningError(f"signature file missing: {sig_path}")

    with tempfile.TemporaryDirectory(prefix="monorobot-signers-") as tmp:
        allowed = Path(tmp) / "allowed_signers"
        allowed.write_text(
            "".join(f'{principal} namespaces="{namespace}" {ktype} {b64}\n' for ktype, b64 in usable),
            encoding="utf-8",
        )
        args = [
            ssh_keygen(), "-Y", "verify",
            "-f", str(allowed), "-I", principal, "-n", namespace, "-s", str(sig_path),
        ]
        with path.open("rb") as payload:
            proc = _run(args, stdin=payload)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip().splitlines()
        raise SigningError(
            f"signature on {path.name} does NOT verify for {principal}: "
            + (detail[-1] if detail else f"ssh-keygen exit {proc.returncode}")
        )
    return proc.stdout.strip() or f"Good signature for {principal}"


__all__ = [
    "ALLOWED_KEY_TYPES",
    "DEFAULT_KEY_PATH",
    "SIGNATURE_NAMESPACE",
    "SIGNING_KEY_ENV",
    "SIG_SUFFIX",
    "SigningError",
    "default_key_path",
    "filter_public_keys",
    "sig_path_for",
    "sign_file",
    "verify_file",
]

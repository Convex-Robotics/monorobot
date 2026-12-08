from __future__ import annotations

import logging
from pathlib import Path

import pytest

from monorobot.cancel import JobCancelled
from monorobot.packaging import install as install_mod
from monorobot.packaging.envs import EnvBuildFailed, EnvBusy, EnvDiskFull, NoUv, PythonMismatch
from monorobot.packaging.install import (
    AppRunningError,
    CompatError,
    InstallError,
    InstallOrigin,
    NameClashError,
    NoBackupError,
    NotInstalledError,
)
from monorobot.serve.api import ApiError, _store_error
from monorobot.serve.errors import SERVE_LOGGER, RedactingFilter, api_error_for, redact, redact_logs
from monorobot.store.errors import (
    AuthError,
    CatalogError,
    DiskFullError,
    GitHubError,
    HubError,
    IntegrityError,
    NetworkError,
    NotFoundError,
    PushError,
    SignerChangedError,
    StoreError,
    StoreOff,
    StoreUnavailable,
    UnsignedError,
    VerifyError,
)

ACME = InstallOrigin("store", owner="acme")
LOWTORQUE = InstallOrigin("store", owner="lowtorque")


def _wrapped(outer: BaseException, cause: BaseException) -> BaseException:
    outer.__cause__ = cause
    return outer


ROWS = [
    # (exception, status, code, info)
    (StoreOff("The store is off (MONOROBOT_STORE_URL=off). Unset it to use the Robot App Store."), 503,
     "store_unavailable",
     None),
    (StoreUnavailable("no catalog at https://x/v1/catalog (HTTP 404)", why="HTTP 404"), 503, "store_unavailable",
     None),
    (UnsignedError("acme/pick@0.1.0 is not signed and --require-signed was given"), 422, "not_signed", None),
    (SignerChangedError("acme has published signed releases before"), 422, "signer_changed", None),
    (VerifyError("signature does NOT verify"), 422, "not_trusted", None),
    (IntegrityError("sha256 mismatch"), 502, "damaged_download", None),
    (DiskFullError("the disk filled up", needed_bytes=1_200_000_000), 507, "disk_full",
     {"needed_bytes": 1_200_000_000}),
    (DiskFullError("the disk filled up while downloading weights/big"), 507, "disk_full", None),
    (NetworkError("GET https://api.github.com: timed out"), 503, "offline", None),
    (GitHubError(403, "API rate limit hit", rate_limited=True), 503, "rate_limited", None),
    (GitHubError(429, "API rate limit hit", rate_limited=True), 503, "rate_limited", None),
    (AuthError("not logged in, run `monorobot login` first"), 401, "auth_required", None),
    (NotFoundError("acme/pick has no version '9.9.9'"), 404, "not_found", None),
    (HubError("gone", code="EntryNotFound", status=404), 502, "weights_unavailable", None),
    (HubError("huggingface.co can't be reached", code="Offline"), 503, "offline", None),
    (CatalogError("catalog: root must be an object"), 503, "store_unavailable", None),
    (CompatError("compat check failed for pick==0.1.0: needs monorobot >=9.0.0"), 409, "needs_update", None),
    (NameClashError("you already have pick", installed=ACME, incoming=LOWTORQUE, name="pick"), 409, "name_clash",
     {"name": "pick", "installed_owner": "acme", "incoming_owner": "lowtorque"}),
    (AppRunningError("pick is running. Stop it, then run the same command again", name="pick"), 409,
     "app_running", {"name": "pick"}),
    (NotInstalledError("pick is not installed", name="pick"), 404, "not_installed", None),
    (NoBackupError("pick has no earlier version to go back to", name="pick"), 409, "no_backup", None),
    (StoreError("refusing catalog entry for acme/pick"), 503, "store_unavailable", None),
    (GitHubError(500, "server error"), 503, "store_unavailable", None),
    # A generic wrapper is answered for what it wraps.
    (_wrapped(CatalogError("cannot reach the catalog"), NetworkError("timed out")), 503, "offline", None),
    (_wrapped(CatalogError("rate limited"), GitHubError(403, "rate limit", rate_limited=True)), 503,
     "rate_limited", None),
    (_wrapped(InstallError("weights/model.pt: the Hub refused"), HubError("gone", code="RepoNotFound")), 502,
     "weights_unavailable", None),
    (_wrapped(InstallError("pick needs 1.0 GB"), DiskFullError("pick needs 1.0 GB", needed_bytes=10**9)), 507,
     "disk_full", {"needed_bytes": 10**9}),
    (_wrapped(InstallError("bad"), _wrapped(StoreError("outer"), IntegrityError("sha256 mismatch"))), 502,
     "damaged_download", None),
    # An app's own Python environment (the install job's `python` step, the env job).
    (EnvBuildFailed("pick needs feetech, which has no wheel", reason="sdist_only", package="feetech"), 422,
     "env_failed", {"reason": "sdist_only", "package": "feetech"}),
    (EnvBuildFailed("setting up pick failed"), 422, "env_failed", {"reason": "other"}),
    (PythonMismatch("pick needs Python >=3.13, and this engine has Python 3.12.12"), 409, "python_mismatch", None),
    (NoUv("uv is missing, so no Python environment can be set up"), 503, "no_uv", None),
    (EnvDiskFull("needs 3.2 GB free", needed_bytes=3 * 1024**3), 507, "disk_full", {"needed_bytes": 3 * 1024**3}),
    (EnvBusy("pick's Python environment is being set up already"), 409, "busy", {"job_id": None}),
    (EnvBusy("pick's Python environment is being set up by another program", another_program=True), 409, "busy",
     {"job_id": None, "reason": "another_program"}),
    # Push's refusals about the app's repo on GitHub: never "the store can't be reached".
    (PushError("https://github.com/me/desk-lamp is already public", reason="repo_is_public"), 409,
     "visibility_mismatch", None),
    (PushError("https://github.com/me/desk-lamp is private", reason="repo_is_private"), 409,
     "visibility_mismatch", None),
    (PushError("https://github.com/me/desk-lamp exists but has no commits", reason="repo_empty"), 409,
     "repo_not_ready", None),
    (PushError("GitHub created https://github.com/me/desk-lamp but it isn't ready yet", reason="repo_not_ready"),
     409, "repo_not_ready", None),
    (PushError("version 0.1.0 is released already", reason="already_published"), 409, "already_published", None),
]


@pytest.mark.parametrize("exc, status, code, info", ROWS, ids=[f"{type(r[0]).__name__}-{r[2]}" for r in ROWS])
def test_each_exception_maps_to_its_row(exc: BaseException, status: int, code: str, info: dict | None) -> None:
    err = api_error_for(exc)
    assert (err.status, err.code) == (status, code)
    assert err.message
    assert err.detail == redact(str(exc))
    assert err.info == info
    body = err.to_dict()["error"]
    assert set(body) == {"code", "message", "detail"} | ({"info"} if info is not None else set())


def test_an_api_error_passes_through_unchanged() -> None:
    original = ApiError(409, "busy", "Still working.", "a job runs", {"job_id": "j_abc"})
    assert api_error_for(original) is original


@pytest.mark.parametrize("exc", [RuntimeError("boom"), InstallError("not a valid .mrbot"), JobCancelled()])
def test_anything_else_is_internal(exc: BaseException) -> None:
    err = api_error_for(exc)
    assert (err.status, err.code) == (500, "internal")
    assert err.message and type(exc).__name__ in err.detail
    assert err.info is None


def test_the_new_classes_keep_old_handlers_working() -> None:
    assert issubclass(StoreOff, StoreUnavailable) and issubclass(StoreUnavailable, StoreError)
    assert issubclass(UnsignedError, VerifyError) and issubclass(SignerChangedError, VerifyError)
    assert issubclass(CompatError, InstallError)
    assert not issubclass(JobCancelled, StoreError)


@pytest.mark.parametrize("token", [
    "ghp_" + "a1B2" * 9,
    "gho_" + "Z9y8" * 9,
    "ghu_" + "x" * 36,
    "ghs_" + "Q" * 36,
    "ghr_" + "7" * 36,
    "github_pat_11ABCDEFG0_" + "h" * 59,
])
def test_redaction_catches_every_token_shape(token: str) -> None:
    text = f"GitHub refused {token} (https://api.github.com/user?t={token})"
    clean = redact(text)
    assert token not in clean
    assert clean == "GitHub refused [token] (https://api.github.com/user?t=[token])"
    err = api_error_for(AuthError(f"rejected: {token}"))
    assert token not in err.detail and "[token]" in err.detail


def test_redaction_catches_bearer_credentials() -> None:
    sent = "sent Authorization: Bearer abc.def-123 to the API"
    assert redact(sent) == "sent Authorization: Bearer [token] to the API"


@pytest.mark.parametrize("text", [
    "the ghost_town app", "laughs_out_loud", "github_patch_notes", "acme/pick@0.1.0 needs gh_cli", "",
    "a high_score of 9", "weights/model.safetensors (350.0 MB)",
])
def test_redaction_leaves_other_text_alone(text: str) -> None:
    assert redact(text) == text


TOKEN = "gho_" + "A" * 36


def test_serve_log_records_never_carry_a_token(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger=SERVE_LOGGER)
    log = logging.getLogger(SERVE_LOGGER)
    log.warning("GitHub refused %s", TOKEN)
    log.info("sent Authorization: Bearer %s", "abc.def")
    try:
        raise RuntimeError(f"upstream said: Authorization token {TOKEN}")
    except RuntimeError:
        log.exception("GET /v0/x failed")
    try:
        raise ValueError(f"wrapped {TOKEN}")
    except ValueError as exc:
        log.error("job failed", exc_info=exc)   # how the job manager logs
    log.debug("100% done for %s")   # a stray % with no args is left as it is
    assert TOKEN not in caplog.text
    assert "Bearer abc.def" not in caplog.text
    assert caplog.text.count("Traceback") == 2
    assert "Authorization token [token]" in caplog.text and "wrapped [token]" in caplog.text
    assert [r.getMessage() for r in caplog.records][:2] == [
        "GitHub refused [token]", "sent Authorization: Bearer [token]",
    ]
    assert caplog.records[-1].getMessage() == "100% done for %s"


def test_the_log_filter_is_on_the_serve_logger_once() -> None:
    import monorobot.serve  # noqa: F401 — any serve import puts it there

    redact_logs()
    filters = [f for f in logging.getLogger(SERVE_LOGGER).filters if isinstance(f, RedactingFilter)]
    assert len(filters) == 1


def test_the_disk_check_says_how_much_room_the_app_needs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``_check_space`` raises an ``InstallError`` (the CLI's type) that carries ``needed_bytes`` in its cause."""
    from monorobot.packaging.manifest import Manifest

    manifest = Manifest.from_dict({
        "schema": "monorobot/1.0", "name": "pick", "version": "0.1.0", "author": {"handle": "acme"},
        "compat": {"robots": [], "python": ">=3.12", "monorobot": ""},
    })
    monkeypatch.setattr(install_mod, "_free_and_device", lambda path: (10, 1, path))
    plan = install_mod.WeightsPlan()
    with pytest.raises(InstallError) as caught:
        install_mod._check_space(manifest, plan, cache_dir=tmp_path, apps_dir=tmp_path, unpacked=5_000)
    err = api_error_for(caught.value)
    assert (err.status, err.code, err.info) == (507, "disk_full", {"needed_bytes": 5_000})
    assert err.detail == str(caught.value)


def test_the_compat_refusal_is_a_compat_error(tmp_path: Path) -> None:
    from monorobot.cli.init import init_project
    from monorobot.packaging.build import build_mrbot

    from .mrbot_helpers import repack

    built = build_mrbot(init_project("newer", parent=tmp_path))
    newer = repack(
        built, tmp_path / "newer.mrbot", mutate=lambda m: setattr(m.compat, "monorobot", ">=99.0.0"),
    )
    with pytest.raises(CompatError, match="needs monorobot") as caught:
        install_mod.install_mrbot(newer, apps_root=tmp_path / "apps")
    err = api_error_for(caught.value)
    assert (err.status, err.code) == (409, "needs_update")


def test_a_name_clash_from_install_carries_both_owners(tmp_path: Path) -> None:
    apps = tmp_path / "apps"
    (apps / "pick").mkdir(parents=True)
    install_mod._write_record(apps / "pick", ACME)
    with pytest.raises(NameClashError) as caught:
        install_mod.check_install_target("pick", LOWTORQUE, apps_root=apps)
    err = api_error_for(caught.value)
    assert (err.code, err.info) == ("name_clash", {"name": "pick", "installed_owner": "acme",
                                                    "incoming_owner": "lowtorque"})


def test_store_errors_in_the_catalog_route_keep_their_m0_answers() -> None:
    offline = _store_error(_wrapped(CatalogError("cannot reach the catalog"), NetworkError("refused")))
    assert (offline.status, offline.code) == (503, "offline")
    assert offline.message == "You're offline. Installed apps still run."
    missing = _store_error(CatalogError("no catalog at https://example.invalid (HTTP 410)"))
    assert (missing.status, missing.code) == (503, "store_unavailable")
    assert missing.message == "The store can't be reached."
    assert missing.detail == "no catalog at https://example.invalid (HTTP 410)"


@pytest.mark.parametrize("status, message, limited", [
    (403, "API rate limit exceeded for 1.2.3.4", True),
    (429, "Too many requests", True),
    (403, "Resource not accessible by integration", False),
])
def test_github_marks_rate_limits(status: int, message: str, limited: bool) -> None:
    from monorobot.store.github import GitHubClient

    with pytest.raises(GitHubError) as caught:
        GitHubClient()._raise(status, {"message": message}, "https://api.github.com/x")
    assert caught.value.rate_limited is limited
    assert api_error_for(caught.value).code == ("rate_limited" if limited else "store_unavailable")


def test_pull_refuses_unsigned_packages_with_the_two_verify_subclasses(tmp_path: Path) -> None:
    import json

    from monorobot.store.github import GitHubClient
    from monorobot.store.pull import TRUSTED_SIGNERS_FILENAME, _verify_signature
    from monorobot.store.ref import AppRef

    ref = AppRef("acme", "pick", "0.1.0")
    gh = GitHubClient()
    with pytest.raises(UnsignedError, match="not signed and --require-signed"):
        _verify_signature(tmp_path / "pick.mrbot", None, ref, gh, cache_dir=tmp_path,
                          require_signed=True, allow_unsigned=False, warnings=[])
    # The catalog lists an earlier version as signed: a signer change, even with nothing trusted here,
    # and even when require_signed would refuse it anyway (the store's install path).
    for require_signed in (True, False):
        with pytest.raises(SignerChangedError, match="published signed releases before"):
            _verify_signature(tmp_path / "pick.mrbot", None, ref, gh, cache_dir=tmp_path,
                              require_signed=require_signed, allow_unsigned=False, warnings=[], signed_before=True)
    (tmp_path / TRUSTED_SIGNERS_FILENAME).write_text(json.dumps({"acme": "2026-10-01T00:00:00+00:00"}))
    for require_signed in (True, False):
        with pytest.raises(SignerChangedError, match="published signed releases before"):
            _verify_signature(tmp_path / "pick.mrbot", None, ref, gh, cache_dir=tmp_path,
                              require_signed=require_signed, allow_unsigned=False, warnings=[])
    # --allow-unsigned lets a signer change through, but never past require_signed.
    with pytest.raises(UnsignedError):
        _verify_signature(tmp_path / "pick.mrbot", None, ref, gh, cache_dir=tmp_path,
                          require_signed=True, allow_unsigned=True, warnings=[], signed_before=True)


def test_info_is_copied_with_the_error() -> None:
    err = ApiError(409, "app_running", "Stop it.", "", {"name": "pick"})
    again = err.copy()
    assert again.info == {"name": "pick"} and again.info is not err.info
    assert again.to_dict() == err.to_dict()
    assert "info" not in ApiError(404, "not_found", "Not found.").to_dict()["error"]

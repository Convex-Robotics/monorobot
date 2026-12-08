"""CLI tests for ``monorobot store …``, ``login`` / ``logout`` / ``whoami``,
and the top-level ``push`` / ``pull`` aliases (Typer CliRunner, FakeGitHub)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from monorobot.cli.init import init_project
from monorobot.cli.main import app
from monorobot.store.auth import Credentials
from monorobot.store.catalog import CATALOG_SCHEMA

from .store_api_fake import FakeStore, listing_store  # noqa: F401
from .store_helpers import FakeGitHub, local_server, make_ed25519_key, requires_sshsig  # noqa: F401

runner = CliRunner()


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.delenv("MONOROBOT_HOME", raising=False)
    monkeypatch.delenv("MONOROBOT_GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("MONOROBOT_SIGNING_KEY", raising=False)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.setattr("monorobot.store.auth.gh_cli_token", lambda: None)
    monkeypatch.setattr("monorobot.cli.login.gh_cli_token", lambda: None)
    monkeypatch.setattr("monorobot.store.keys.ssh_dir", lambda: home / ".ssh")
    return home


@pytest.fixture
def gh(local_server, listing_store: FakeStore, monkeypatch: pytest.MonkeyPatch) -> FakeGitHub:  # noqa: F811
    fake = FakeGitHub(local_server, login="wizard")
    fake.store = listing_store  # type: ignore[attr-defined]
    fake.creds = Credentials("fake-token", "wizard", "token")  # type: ignore[attr-defined]
    monkeypatch.setattr("monorobot.cli.store._client", lambda *, need_token: (fake, fake.creds))  # type: ignore[attr-defined]
    return fake


def _serve_catalog(gh: FakeGitHub, apps: dict) -> None:
    """What the store lists from now on; the engine's copy of the catalog is dropped, so the next read asks."""
    from monorobot.paths import cache_root
    from monorobot.store.catalog import META_FILENAME

    gh.store.catalog = json.loads(json.dumps({"schema": CATALOG_SCHEMA, "updated": "", "apps": apps}))  # type: ignore[attr-defined]
    (cache_root() / META_FILENAME).unlink(missing_ok=True)


def _entry(server, handle: str, app_name: str, *, description: str, robots: list[str], signed: bool = False) -> dict:
    base = f"{server.url}/{handle}/{app_name}/releases/download/v0.1.0/{app_name}-0.1.0.mrbot"
    return {
        "description": description,
        "robots": robots,
        "repo": f"{server.url}/{handle}/{app_name}",
        "latest": "0.1.0",
        "versions": {
            "0.1.0": {
                "mrbot_url": base,
                "sha256": "a" * 64,
                "size": 2048,
                "sig_url": base + ".sig" if signed else None,
                "monorobot": ">=0.1.0",
                "published_at": "2026-10-05T12:00:00+00:00",
            }
        },
    }


def _scaffold(tmp_path: Path) -> Path:
    project = init_project("cli_app", parent=tmp_path / "src")
    (project / "weights").mkdir()
    (project / "weights" / "w.bin").write_bytes(b"\x05" * 1024)
    return project


def test_search_lists_matching_apps(gh: FakeGitHub) -> None:
    _serve_catalog(gh, {
        "acme/pick": _entry(gh.server, "acme", "pick", description="Pick cubes", robots=["hf_so101_follower"]),
        "zed/stack": _entry(
            gh.server, "zed", "stack", description="Stack blocks", robots=["i2rt_yam_pro_follower"], signed=True,
        ),
    })
    result = runner.invoke(app, ["store", "search"])
    assert result.exit_code == 0, result.output
    assert "acme/pick  0.1.0  (unsigned)" in result.output
    assert "zed/stack  0.1.0\n" in result.output
    assert "2 apps. Install one with" in result.output

    result = runner.invoke(app, ["store", "search", "cubes"])
    assert "acme/pick" in result.output and "zed/stack" not in result.output

    result = runner.invoke(app, ["store", "search", "--robot", "i2rt_yam_pro_follower"])
    assert "zed/stack" in result.output and "acme/pick" not in result.output

    result = runner.invoke(app, ["store", "search", "nothing"])
    assert result.exit_code == 0 and "No apps match" in result.output


def test_search_on_empty_catalog(gh: FakeGitHub) -> None:
    _serve_catalog(gh, {})
    result = runner.invoke(app, ["store", "search"])
    assert result.exit_code == 0 and "The store has no apps yet" in result.output


def test_info_shows_versions_and_urls(gh: FakeGitHub) -> None:
    _serve_catalog(gh, {
        "acme/pick": _entry(
            gh.server, "acme", "pick", description="Pick cubes", robots=["hf_so101_follower"], signed=True,
        ),
    })
    result = runner.invoke(app, ["store", "info", "acme/pick@0.1.0"])
    assert result.exit_code == 0, result.output
    assert re.search(r"latest\s+0\.1\.0", result.output)
    assert "signed" in result.output
    assert re.search(r"sha256\s+" + "a" * 64, result.output)
    assert ".mrbot.sig" in result.output
    assert re.search(r"signer\s+acme", result.output)

    result = runner.invoke(app, ["store", "info", "acme/ghost"])
    assert result.exit_code == 1
    assert "error: acme/ghost is not in the catalog.\n" in result.output
    assert "\nReleases install before they are listed: `monorobot pull acme/ghost`\n" in result.output


def test_info_rejects_bad_ref(gh: FakeGitHub) -> None:
    result = runner.invoke(app, ["store", "info", "not-a-ref"])
    assert result.exit_code == 1
    assert "invalid app reference" in result.output


REJECTED_TOKEN = "bad"


class _Account:
    def __init__(self, token: str | None = None, **_kw) -> None:
        self.token = token

    def get_user(self) -> dict:
        if self.token == REJECTED_TOKEN:
            from monorobot.store.errors import AuthError
            raise AuthError("GitHub rejected the token")
        return {"login": "wizard"}


def _creds_file(home: Path) -> Path:
    return home / ".monorobot" / "credentials.json"


def test_whoami_when_logged_out() -> None:
    result = runner.invoke(app, ["whoami"])
    assert result.exit_code == 1
    assert "not logged in" in result.output


def test_login_explains_and_requires_consent(monkeypatch: pytest.MonkeyPatch, _isolated_home: Path) -> None:
    monkeypatch.setattr("monorobot.cli.login.GitHubClient", _Account)
    # CliRunner has no TTY: consent must be given explicitly.
    result = runner.invoke(app, ["login", "--token", "ghp_test", "--no-key"])
    assert result.exit_code == 1
    assert "publishes apps through GitHub" in result.output
    assert "remember the login in ~/.monorobot/credentials.json" in result.output
    assert "--yes" in result.output
    assert not _creds_file(_isolated_home).exists()


def test_login_names_the_credentials_file_it_will_write(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("MONOROBOT_HOME", str(tmp_path / "elsewhere"))
    result = runner.invoke(app, ["login", "--token", "ghp_test", "--no-key"])
    assert f"remember the login in {tmp_path / 'elsewhere' / 'credentials.json'}, readable only by you" in result.output


def test_login_with_token_then_whoami_then_logout(monkeypatch: pytest.MonkeyPatch, _isolated_home: Path) -> None:
    monkeypatch.setattr("monorobot.cli.login.GitHubClient", _Account)

    result = runner.invoke(app, ["login", "--token", "ghp_test", "--yes", "--no-key"])
    assert result.exit_code == 0, result.output
    assert "Logged in as wizard" in result.output
    saved = json.loads(_creds_file(_isolated_home).read_text())
    assert saved["github_token"] == "ghp_test" and saved["source"] == "token" and saved["signing_key"] is None

    result = runner.invoke(app, ["whoami"])
    assert result.exit_code == 0, result.output
    assert result.output.startswith("wizard")
    assert re.search(r"signing key\s+none", result.output)

    result = runner.invoke(app, ["login", "--yes", "--no-key"])
    assert result.exit_code == 0 and "Already logged in as wizard" in result.output
    assert re.search(r"signing key\s+none", result.output)

    result = runner.invoke(app, ["logout"])
    assert result.exit_code == 0 and "Logged out" in result.output
    assert not _creds_file(_isolated_home).exists()
    assert runner.invoke(app, ["whoami"]).exit_code == 1


def test_login_uses_gh_cli_account_without_copying_its_token(monkeypatch, _isolated_home: Path) -> None:
    monkeypatch.setattr("monorobot.cli.login.GitHubClient", _Account)
    monkeypatch.setattr("monorobot.cli.login.gh_cli_token", lambda: "gh-secret")
    result = runner.invoke(app, ["login", "--yes", "--no-key"])
    assert result.exit_code == 0, result.output
    assert "Logged in as wizard" in result.output
    saved = json.loads(_creds_file(_isolated_home).read_text())
    assert saved["source"] == "gh" and "github_token" not in saved
    assert "gh-secret" not in _creds_file(_isolated_home).read_text()


def test_login_with_rejected_token(monkeypatch: pytest.MonkeyPatch, _isolated_home: Path) -> None:
    monkeypatch.setattr("monorobot.cli.login.GitHubClient", _Account)
    result = runner.invoke(app, ["login", "--token", REJECTED_TOKEN, "--yes"])
    assert result.exit_code == 1
    assert "rejected" in result.output
    assert not _creds_file(_isolated_home).exists()


@requires_sshsig
def test_login_sets_up_a_key_and_logout_removes_it(local_server, monkeypatch, _isolated_home: Path) -> None:  # noqa: F811
    fake = FakeGitHub(local_server, login="wizard")
    monkeypatch.setattr("monorobot.cli.login.GitHubClient", lambda token=None, **_kw: fake)
    (_isolated_home / ".ssh").mkdir()
    make_ed25519_key(_isolated_home / ".ssh", "id_ed25519")

    result = runner.invoke(app, ["login", "--token", "ghp_test", "--yes"])
    assert result.exit_code == 0, result.output
    key_path = _isolated_home / ".ssh" / "monorobot_ed25519"
    assert key_path.is_file() and key_path.with_name("monorobot_ed25519.pub").is_file()
    assert "Created the signing key" in result.output and "added it to github.com/wizard" in result.output
    assert "You're ready to publish" in result.output
    saved = json.loads(_creds_file(_isolated_home).read_text())
    assert saved["signing_key"] == str(key_path)
    assert saved["signing_key_registered"] is True and saved["signing_key_managed"] is True
    assert any(line.startswith("ssh-ed25519") for line in fake.keys["wizard"])

    monkeypatch.setattr("monorobot.cli.login.GitHubClient", _Account)
    result = runner.invoke(app, ["whoami"])
    assert "created by monorobot, registered on GitHub" in result.output

    result = runner.invoke(app, ["logout"])
    assert result.exit_code == 0, result.output
    assert "Deleted the signing key" in result.output
    assert not key_path.exists() and not key_path.with_name("monorobot_ed25519.pub").exists()
    assert (_isolated_home / ".ssh" / "id_ed25519").exists()
    assert not _creds_file(_isolated_home).exists()


@requires_sshsig
def test_logout_keeps_a_managed_key_it_cannot_prove_it_made(local_server, monkeypatch, _isolated_home: Path) -> None:  # noqa: F811
    fake = FakeGitHub(local_server, login="wizard")
    monkeypatch.setattr("monorobot.cli.login.GitHubClient", lambda token=None, **_kw: fake)
    assert runner.invoke(app, ["login", "--token", "ghp_test", "--yes"]).exit_code == 0
    key_path = _isolated_home / ".ssh" / "monorobot_ed25519"
    key_path.unlink()
    key_path.with_name("monorobot_ed25519.pub").unlink()
    make_ed25519_key(_isolated_home / ".ssh", "monorobot_ed25519")

    result = runner.invoke(app, ["logout"])
    assert result.exit_code == 0, result.output
    assert "Kept the signing key" in result.output and "no longer holds the key monorobot made" in result.output
    assert key_path.exists() and key_path.with_name("monorobot_ed25519.pub").exists()
    assert not _creds_file(_isolated_home).exists()


@requires_sshsig
def test_login_via_gh_grants_the_missing_scope_and_retries(local_server, monkeypatch, _isolated_home: Path) -> None:  # noqa: F811
    fake = FakeGitHub(local_server, login="wizard")
    fake.can_add_keys = False
    monkeypatch.setattr("monorobot.cli.login.GitHubClient", lambda token=None, **_kw: fake)
    monkeypatch.setattr("monorobot.cli.login.gh_cli_token", lambda: "gh-tok")
    import shutil as _shutil

    real_which = _shutil.which
    monkeypatch.setattr(_shutil, "which", lambda name: "/usr/local/bin/gh" if name == "gh" else real_which(name))
    import subprocess as _subprocess

    real_run = _subprocess.run
    ran: list[list[str]] = []

    def fake_refresh(args, **kw):
        if args[:3] != ["/usr/local/bin/gh", "auth", "refresh"]:
            return real_run(args, **kw)
        ran.append(args)
        fake.can_add_keys = True
        return _subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(_subprocess, "run", fake_refresh)
    result = runner.invoke(app, ["login", "--yes"])
    assert result.exit_code == 0, result.output
    assert ran and ran[0][1:] == ["auth", "refresh", "-h", "github.com", "-s", "admin:ssh_signing_key"]
    assert "added it to github.com/wizard" in result.output
    saved = json.loads(_creds_file(_isolated_home).read_text())
    assert saved["source"] == "gh" and saved["signing_key_registered"] is True


@requires_sshsig
def test_login_when_already_logged_in_finishes_key_setup(local_server, monkeypatch, _isolated_home: Path) -> None:  # noqa: F811
    fake = FakeGitHub(local_server, login="wizard")
    monkeypatch.setattr("monorobot.cli.login.GitHubClient", lambda token=None, **_kw: fake)
    first = runner.invoke(app, ["login", "--token", "ghp_test", "--yes", "--no-key"])
    assert first.exit_code == 0 and json.loads(_creds_file(_isolated_home).read_text())["signing_key"] is None

    second = runner.invoke(app, ["login", "--yes"])
    assert second.exit_code == 0, second.output
    assert "Already logged in as wizard" in second.output
    assert "setting one up now" in second.output and "added it to github.com/wizard" in second.output
    saved = json.loads(_creds_file(_isolated_home).read_text())
    assert saved["signing_key"].endswith("monorobot_ed25519") and saved["signing_key_registered"] is True
    assert saved["github_token"] == "ghp_test"

    third = runner.invoke(app, ["login", "--yes"])
    assert "registered on GitHub" in third.output and "logout" in third.output


@requires_sshsig
def test_login_reports_when_token_cannot_register_the_key(local_server, monkeypatch, _isolated_home: Path) -> None:  # noqa: F811
    fake = FakeGitHub(local_server, login="wizard")
    fake.can_add_keys = False
    monkeypatch.setattr("monorobot.cli.login.GitHubClient", lambda token=None, **_kw: fake)
    result = runner.invoke(app, ["login", "--token", "ghp_test", "--yes"])
    assert result.exit_code == 0, result.output
    assert "isn't allowed to add SSH keys" in result.output
    assert "https://github.com/settings/ssh/new" in result.output
    saved = json.loads(_creds_file(_isolated_home).read_text())
    assert saved["signing_key_registered"] is False and saved["signing_key"].endswith("monorobot_ed25519")


def test_push_requires_login(tmp_path: Path) -> None:
    result = runner.invoke(app, ["push", str(_scaffold(tmp_path)), "--dry-run"])
    assert result.exit_code == 1
    assert "not logged in, run `monorobot login` first" in result.output


def test_push_dry_run_via_cli(gh: FakeGitHub, tmp_path: Path) -> None:
    result = runner.invoke(app, ["push", str(_scaffold(tmp_path)), "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "Dry run passed, nothing was published: wizard/cli_app@0.1.0 is ready" in result.output
    assert ("wizard", "cli_app") not in gh.repos


def test_push_owner_flag_publishes_under_the_org(gh: FakeGitHub, tmp_path: Path) -> None:
    key, pub = make_ed25519_key(tmp_path, "monorobot_ed25519")
    gh.keys["wizard"] = [pub]
    gh.creds = Credentials("fake-token", "wizard", "token", signing_key=key, signing_key_registered=True)  # type: ignore[attr-defined]
    gh.add_org("acme", members=["wizard"])
    project = _scaffold(tmp_path)
    result = runner.invoke(app, ["store", "push", "--public", "--owner", "acme", str(project)])
    assert result.exit_code == 0, result.output
    assert "Published acme/cli_app@0.1.0" in result.output
    assert re.search(r"signed\s+yes, by wizard for acme", result.output)
    assert ("acme", "cli_app") in gh.repos
    pulled = runner.invoke(app, ["pull", "acme/cli_app", "--no-install"])
    assert pulled.exit_code == 0, pulled.output
    assert re.search(r"signer\s+wizard, a member of acme", pulled.output)
    denied = runner.invoke(app, ["store", "push", "--public", "--owner", "ghost-org", str(project)])
    assert denied.exit_code == 1 and "no GitHub user or organization named 'ghost-org'" in denied.output


def test_push_then_pull_via_cli(gh: FakeGitHub, tmp_path: Path, _isolated_home: Path) -> None:
    project = _scaffold(tmp_path)
    result = runner.invoke(app, ["store", "push", "--public", str(project), "--no-catalog"])
    assert result.exit_code == 0, result.output
    assert "Published wizard/cli_app@0.1.0" in result.output
    assert re.search(r"signed\s+no\n", result.output)
    assert "run `monorobot login` to set up a signing key" in result.output
    assert "monorobot pull wizard/cli_app@0.1.0" in result.output

    result = runner.invoke(app, ["pull", "wizard/cli_app", "--no-install"])
    assert result.exit_code == 0, result.output
    assert "Downloaded and verified" in result.output
    cache_dir = _isolated_home / ".monorobot" / "cache" / "mrbot" / "wizard" / "cli_app" / "0.1.0"
    assert (cache_dir / "cli_app-0.1.0.mrbot").is_file()

    result = runner.invoke(app, ["pull", "wizard/cli_app@0.1.0", "--yes"])
    assert result.exit_code == 0, result.output
    assert "Installed cli_app 0.1.0" in result.output
    assert (_isolated_home / ".monorobot" / "apps" / "cli_app" / "main.py").is_file()
    assert "monorobot start cli_app" in result.output


@requires_sshsig
def test_push_signs_by_default_with_the_login_key(gh: FakeGitHub, tmp_path: Path) -> None:
    key, pub = make_ed25519_key(tmp_path, "monorobot_ed25519")
    gh.keys["wizard"] = [pub]
    gh.creds = Credentials("fake-token", "wizard", "token", signing_key=key, signing_key_registered=True)  # type: ignore[attr-defined]
    result = runner.invoke(app, ["push", "--public", str(_scaffold(tmp_path)), "--no-catalog"])
    assert result.exit_code == 0, result.output
    assert re.search(r"signed\s+yes\n", result.output)
    release = gh.get_release_by_tag("wizard", "cli_app", "v0.1.0")
    assert sorted(a["name"] for a in release["assets"]) == ["cli_app-0.1.0.mrbot", "cli_app-0.1.0.mrbot.sig"]

    pulled = runner.invoke(app, ["pull", "wizard/cli_app", "--require-signed", "--no-install"])
    assert pulled.exit_code == 0, pulled.output
    assert re.search(r"signed\s+yes, ", pulled.output)


@requires_sshsig
def test_push_refuses_a_login_key_that_is_not_on_github(gh: FakeGitHub, tmp_path: Path) -> None:
    key, _pub = make_ed25519_key(tmp_path, "monorobot_ed25519")
    gh.creds = Credentials("fake-token", "wizard", "token", signing_key=key, signing_key_registered=False)  # type: ignore[attr-defined]
    project = _scaffold(tmp_path)
    result = runner.invoke(app, ["push", "--public", str(project), "--no-catalog"])
    assert result.exit_code == 1
    assert "not registered on github.com/wizard" in result.output
    assert ("wizard", "cli_app") not in gh.repos

    unsigned = runner.invoke(app, ["push", "--public", str(project), "--no-catalog", "--no-sign"])
    assert unsigned.exit_code == 0, unsigned.output
    assert re.search(r"signed\s+no\n", unsigned.output)


def test_push_sign_and_no_sign_conflict(gh: FakeGitHub, tmp_path: Path) -> None:
    result = runner.invoke(app, ["push", str(_scaffold(tmp_path)), "--sign", "--no-sign"])
    assert result.exit_code == 2
    assert "contradict" in result.output


def test_pull_with_permissions_requires_consent_off_tty(gh: FakeGitHub, tmp_path: Path, _isolated_home: Path) -> None:
    project = _scaffold(tmp_path)
    py = project / "pyproject.toml"
    py.write_text(py.read_text() + '\n[tool.monorobot]\nnetwork = true\n', encoding="utf-8")
    assert runner.invoke(app, ["store", "push", "--public", str(project), "--no-catalog"]).exit_code == 0

    denied = runner.invoke(app, ["pull", "wizard/cli_app"])
    assert denied.exit_code == 1
    assert re.search(r"requests\s+network access", denied.output)
    assert "--yes" in denied.output
    assert not (_isolated_home / ".monorobot" / "apps" / "cli_app").exists()

    accepted = runner.invoke(app, ["pull", "wizard/cli_app", "--yes"])
    assert accepted.exit_code == 0, accepted.output
    assert (_isolated_home / ".monorobot" / "apps" / "cli_app" / "main.py").is_file()


def test_help_keeps_brackets_and_alias_docs() -> None:
    result = runner.invoke(app, ["store", "info", "--help"])
    assert result.exit_code == 0
    assert "<handle>/<app>@<version>" in result.output
    alias = runner.invoke(app, ["pull", "--help"])
    assert "Install an app from the store." in alias.output
    assert "Same as `monorobot store pull`" in alias.output
    build_help = runner.invoke(app, ["build", "--help"])
    assert "[tool.monorobot]" in build_help.output


def test_pull_require_signed_fails_cleanly_via_cli(gh: FakeGitHub, tmp_path: Path) -> None:
    runner.invoke(app, ["store", "push", "--public", str(_scaffold(tmp_path)), "--no-catalog"])
    result = runner.invoke(app, ["pull", "wizard/cli_app", "--require-signed"])
    assert result.exit_code == 1
    assert "not signed" in result.output


def test_pull_with_env_sets_up_the_apps_own_environment(
    gh: FakeGitHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, switch_env,
) -> None:
    from monorobot.packaging import envs

    from .fake_uv import write_fake_uv

    for var in (envs.ENGINE_WHEEL_ENV, envs.ENGINE_SOURCE_ENV, envs.ENGINE_ID_ENV, envs.PYTHON_ENV, "UV_CACHE_DIR"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv(envs.UV_ENV, str(write_fake_uv(tmp_path / "fake-uv").path))
    switch_env(MONOROBOT_ENV_NO_ROBOT_EXTRAS="1")
    assert runner.invoke(app, ["store", "push", "--public", str(_scaffold(tmp_path)), "--no-catalog"]).exit_code == 0

    refused = runner.invoke(app, ["pull", "wizard/cli_app", "--no-install", "--env"])
    assert refused.exit_code == 2
    assert "--env sets up an installed app, so it can't go with --no-install" in refused.output

    envs.reset_marks()
    try:
        result = runner.invoke(app, ["store", "pull", "wizard/cli_app@0.1.0", "--yes", "--env"])
        assert result.exit_code == 0, result.output
        assert "Installed cli_app 0.1.0" in result.output
        assert "Its Python environment is ready" in result.output
        assert envs.env_status("cli_app").state == "ready"
    finally:
        envs.reset_marks()


def test_pull_unknown_ref_via_cli(gh: FakeGitHub) -> None:
    result = runner.invoke(app, ["pull", "wizard/nothing-here"])
    assert result.exit_code == 1
    assert "error: wizard/nothing-here isn't in the store, and " in result.output
    assert "/wizard/nothing-here doesn't exist.\n" in result.output
    assert "\nIf it's a private app, the account you're logged in with can't see it.\n" in result.output


@requires_sshsig
def test_store_remove_via_cli(gh: FakeGitHub, tmp_path: Path) -> None:
    key, pub = make_ed25519_key(tmp_path, "monorobot_ed25519")
    gh.keys["wizard"] = [pub]
    gh.creds = Credentials("fake-token", "wizard", "token", signing_key=key, signing_key_registered=True)  # type: ignore[attr-defined]
    pushed = runner.invoke(app, ["store", "push", "--public", str(_scaffold(tmp_path))])
    assert pushed.exit_code == 0, pushed.output

    denied = runner.invoke(app, ["store", "remove", "wizard/cli_app"])
    assert denied.exit_code == 1 and "--yes" in denied.output

    result = runner.invoke(app, ["store", "remove", "wizard/cli_app@0.1.0", "--yes", "--delete-release"])
    assert result.exit_code == 0, result.output
    assert "Took wizard/cli_app@0.1.0 out of the store" in result.output
    assert re.search(r"catalog\s+taken out of the store", result.output)
    assert re.search(r"releases\s+deleted v0\.1\.0", result.output)
    assert gh.get_release_by_tag("wizard", "cli_app", "v0.1.0") is None

    other = runner.invoke(app, ["store", "remove", "someone-else/cli_app", "--yes"])
    assert other.exit_code == 1 and "only remove listings of your own apps" in other.output


def test_push_new_app_asks_public_or_private(gh: FakeGitHub, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("monorobot.cli.ui.interactive", lambda: True)
    result = runner.invoke(app, ["push", str(_scaffold(tmp_path)), "--no-catalog"], input="bogus\nprivate\n")
    assert result.exit_code == 0, result.output
    assert "Create it as private or public?" in result.output
    assert "Please answer private or public." in result.output
    assert "Published wizard/cli_app@0.1.0 (private)" in result.output
    assert "Collaborators on the repository can install it" in result.output
    assert gh.repos[("wizard", "cli_app")]["private"] is True


def test_push_new_app_without_a_terminal_needs_a_flag(gh: FakeGitHub, tmp_path: Path) -> None:
    result = runner.invoke(app, ["push", str(_scaffold(tmp_path)), "--no-catalog"])
    assert result.exit_code == 1
    assert "pass --public or --private" in result.output
    assert ("wizard", "cli_app") not in gh.repos


def test_push_private_and_public_flags_conflict(gh: FakeGitHub, tmp_path: Path) -> None:
    result = runner.invoke(app, ["push", "--private", "--public", str(_scaffold(tmp_path))])
    assert result.exit_code == 2 and "contradict" in result.output


@requires_sshsig
def test_store_publish_via_cli(gh: FakeGitHub, tmp_path: Path) -> None:
    key, pub = make_ed25519_key(tmp_path, "monorobot_ed25519")
    gh.keys["wizard"] = [pub]
    gh.creds = Credentials("fake-token", "wizard", "token", signing_key=key, signing_key_registered=True)  # type: ignore[attr-defined]
    pushed = runner.invoke(app, ["push", "--private", str(_scaffold(tmp_path))])
    assert pushed.exit_code == 0, pushed.output
    assert "private — not listed in the store" in pushed.output

    denied = runner.invoke(app, ["store", "publish", "wizard/cli_app"])
    assert denied.exit_code == 1 and "--yes" in denied.output
    assert gh.repos[("wizard", "cli_app")]["private"] is True

    result = runner.invoke(app, ["store", "publish", "wizard/cli_app", "--yes"])
    assert result.exit_code == 0, result.output
    assert "wizard/cli_app is now public" in result.output
    assert "wizard/cli_app@0.1.0 is in the store now" in result.output
    assert gh.repos[("wizard", "cli_app")]["private"] is False


def test_next_steps_list_the_apps_own_packages_quoted(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from monorobot.cli.store import next_steps_after_install

    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "a"\ndependencies = ["monorobot[camera]>=0.2", "torch>=2", "x; rm -rf ~"]\n'
    )
    next_steps_after_install(tmp_path, "a")
    out = capsys.readouterr().out
    assert "pip install 'torch>=2' 'x; rm -rf ~'" in out
    assert "monorobot[camera]" not in out
    assert "monorobot start a" in out

    (tmp_path / "pyproject.toml").write_text('[project]\nname = "a"\ndependencies = ["monorobot"]\n')
    next_steps_after_install(tmp_path, "a")
    assert "pip install" not in capsys.readouterr().out


def _browser_login(monkeypatch: pytest.MonkeyPatch, poll) -> list[str]:
    from monorobot.store.auth import DeviceCode

    opened: list[str] = []
    monkeypatch.setattr("monorobot.cli.ui.interactive", lambda: True)
    monkeypatch.setattr("monorobot.cli.login.GITHUB_OAUTH_CLIENT_ID", "client-1")
    monkeypatch.setattr("monorobot.cli.login.GitHubClient", _Account)
    monkeypatch.setattr("monorobot.cli.login.start_device_flow", lambda: DeviceCode(
        "dev", "ABCD-1234", "https://github.com/login/device", 5, 900,
    ))
    monkeypatch.setattr("monorobot.cli.login.poll_device_flow", poll)
    monkeypatch.setattr("monorobot.cli.login._can_open_browser", lambda: True)
    monkeypatch.setattr("typer.launch", lambda url: opened.append(url) or 0)
    return opened


def test_login_through_the_browser(monkeypatch: pytest.MonkeyPatch, _isolated_home: Path) -> None:
    opened = _browser_login(monkeypatch, lambda code: "gho_token")
    result = runner.invoke(app, ["login", "--no-key"], input="y\n\n")
    assert result.exit_code == 0, result.output
    assert "Your one-time code: ABCD-1234" in result.output
    assert opened == ["https://github.com/login/device"]
    assert "Logged in as wizard" in result.output
    saved = json.loads(_creds_file(_isolated_home).read_text())
    assert saved["github_token"] == "gho_token" and saved["source"] == "token"


def test_login_with_yes_prints_the_link_instead_of_opening_it(
    monkeypatch: pytest.MonkeyPatch, _isolated_home: Path,
) -> None:
    opened = _browser_login(monkeypatch, lambda code: "gho_token")
    result = runner.invoke(app, ["login", "--no-key", "--yes"])
    assert result.exit_code == 0, result.output
    assert "Open https://github.com/login/device in a browser on any device and enter it." in result.output
    assert opened == []


def test_ctrl_c_while_waiting_cancels_the_login(monkeypatch: pytest.MonkeyPatch, _isolated_home: Path) -> None:
    def interrupted(code):
        raise KeyboardInterrupt

    _browser_login(monkeypatch, interrupted)
    result = runner.invoke(app, ["login", "--no-key"], input="y\n\n")
    assert result.exit_code == 1
    assert "Cancelled. Nothing changed." in result.output
    assert not _creds_file(_isolated_home).exists()


def test_login_without_a_terminal_never_starts_the_browser_flow(
    monkeypatch: pytest.MonkeyPatch, _isolated_home: Path,
) -> None:
    def must_not_run():
        raise AssertionError("browser login needs someone at a terminal")

    monkeypatch.setattr("monorobot.cli.login.GITHUB_OAUTH_CLIENT_ID", "client-1")
    monkeypatch.setattr("monorobot.cli.login.start_device_flow", must_not_run)
    result = runner.invoke(app, ["login", "--yes", "--no-key"])
    assert result.exit_code == 1
    assert "no terminal to log in through the browser, pass --token" in result.output
    assert "in CI, skip login and set MONOROBOT_GITHUB_TOKEN" in result.output


def test_ctrl_c_at_the_enter_prompt_cancels_the_login(monkeypatch: pytest.MonkeyPatch, _isolated_home: Path) -> None:
    _browser_login(monkeypatch, lambda code: "gho_token")
    result = runner.invoke(app, ["login", "--no-key"], input="y\n")  # input ends at the Enter prompt
    assert result.exit_code == 1
    assert "Cancelled. Nothing changed." in result.output and "Aborted" not in result.output
    assert not _creds_file(_isolated_home).exists()


def test_login_says_where_to_go_when_no_browser_opens(monkeypatch: pytest.MonkeyPatch, _isolated_home: Path) -> None:
    _browser_login(monkeypatch, lambda code: "gho_token")
    monkeypatch.setattr("typer.launch", lambda url: 1)
    result = runner.invoke(app, ["login", "--no-key"], input="y\n\n")
    assert result.exit_code == 0, result.output
    assert "No browser opened. Go to https://github.com/login/device and enter the code." in result.output


def test_login_over_ssh_or_without_a_display_only_prints_the_link(
    monkeypatch: pytest.MonkeyPatch, _isolated_home: Path,
) -> None:
    opened = _browser_login(monkeypatch, lambda code: "gho_token")
    monkeypatch.setattr("monorobot.cli.login._can_open_browser", lambda: False)
    result = runner.invoke(app, ["login", "--no-key"], input="y\n")
    assert result.exit_code == 0, result.output
    assert "in a browser on any device and enter it." in result.output and "Press Enter" not in result.output
    assert opened == []


@pytest.mark.parametrize(("env", "on_linux", "on_mac"), [
    ({"SSH_CONNECTION": "10.0.0.2 5000 10.0.0.1 22"}, False, False),
    ({"DISPLAY": ":0"}, True, True),
    ({}, False, True),
])
def test_can_open_browser(monkeypatch: pytest.MonkeyPatch, env: dict[str, str], on_linux: bool, on_mac: bool) -> None:
    import sys

    from monorobot.cli.login import _can_open_browser

    for name in ("SSH_CONNECTION", "SSH_TTY", "DISPLAY", "WAYLAND_DISPLAY"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(sys, "platform", "linux")
    assert _can_open_browser() is on_linux
    monkeypatch.setattr(sys, "platform", "darwin")
    assert _can_open_browser() is on_mac


def test_a_browser_that_fails_to_start_is_not_fatal(monkeypatch: pytest.MonkeyPatch, _isolated_home: Path) -> None:
    _browser_login(monkeypatch, lambda code: "gho_token")

    def no_opener(url):
        raise FileNotFoundError("open")

    monkeypatch.setattr("typer.launch", no_opener)
    result = runner.invoke(app, ["login", "--no-key"], input="y\n\n")
    assert result.exit_code == 0, result.output
    assert "No browser opened." in result.output and "Logged in as wizard" in result.output


def test_a_stale_github_cli_login_falls_through_to_the_browser(
    monkeypatch: pytest.MonkeyPatch, _isolated_home: Path,
) -> None:
    _browser_login(monkeypatch, lambda code: "gho_token")
    monkeypatch.setattr("monorobot.cli.login.gh_cli_token", lambda: REJECTED_TOKEN)
    result = runner.invoke(app, ["login", "--no-key"], input="y\n\n")
    assert result.exit_code == 0, result.output
    assert "the GitHub CLI login no longer works" in result.output
    assert "Your one-time code" in result.output and "Logged in as wizard" in result.output
    assert json.loads(_creds_file(_isolated_home).read_text())["source"] == "token"


def test_a_broken_saved_login_is_replaced(monkeypatch: pytest.MonkeyPatch, _isolated_home: Path) -> None:
    creds = _creds_file(_isolated_home)
    creds.parent.mkdir(parents=True)
    creds.write_text(json.dumps({"login": "wizard", "source": "gh"}))
    creds.chmod(0o600)
    _browser_login(monkeypatch, lambda code: "gho_token")
    result = runner.invoke(app, ["login", "--no-key"], input="y\n\n")
    assert result.exit_code == 0, result.output
    assert "`gh` is no longer logged in, so this logs you in again" in result.output
    assert json.loads(creds.read_text())["github_token"] == "gho_token"


def test_a_broken_saved_login_warning_keeps_a_dash_in_the_home_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    home = tmp_path / "a — b" / ".monorobot"
    home.mkdir(parents=True)
    monkeypatch.setenv("MONOROBOT_HOME", str(home))
    creds = home / "credentials.json"
    creds.write_text("{not json")
    creds.chmod(0o600)
    _browser_login(monkeypatch, lambda code: "gho_token")
    result = runner.invoke(app, ["login", "--no-key"], input="y\n\n")
    assert result.exit_code == 0, result.output
    output = " ".join(result.output.split())
    assert f"{creds} is not valid JSON, so this logs you in again" in output
    assert "delete it and run" not in output


def test_login_in_ci_with_the_token_variable_set_is_a_no_op(
    monkeypatch: pytest.MonkeyPatch, _isolated_home: Path,
) -> None:
    monkeypatch.setenv("MONOROBOT_GITHUB_TOKEN", "ghp_from_ci")
    result = runner.invoke(app, ["login", "--yes", "--no-key"])
    assert result.exit_code == 0, result.output
    assert "Already logged in through MONOROBOT_GITHUB_TOKEN" in result.output
    assert not _creds_file(_isolated_home).exists()


_DECLARES = {
    "permissions": {"network": True, "filesystem_write": [], "gpu": "optional"},
    "devices": {"required": ["camera"], "optional": []},
    "weights_download": {"files": 2, "size": 3_000_000_000},
}


def test_info_shows_what_the_listing_says_the_app_uses(gh: FakeGitHub) -> None:
    entry = _entry(gh.server, "acme", "pick", description="Pick cubes", robots=["hf_so101_follower"], signed=True)
    entry["versions"]["0.1.0"].update(_DECLARES)
    _serve_catalog(gh, {"acme/pick": entry})

    for ref in ("acme/pick", "acme/pick@0.1.0"):
        result = runner.invoke(app, ["store", "info", ref])
        assert result.exit_code == 0, result.output
        assert re.search(r"requests\s+network access; a GPU \(optional\)\n", result.output)
        assert re.search(r"devices\s+camera\n", result.output)
        weights = r"weights\s+2 files from huggingface\.co, 3\.00 GB, downloaded during install\n"
        assert re.search(weights, result.output)

    _serve_catalog(gh, {"acme/pick": _entry(gh.server, "acme", "pick", description="d", robots=[])})
    result = runner.invoke(app, ["store", "info", "acme/pick", "--refresh"])
    assert result.exit_code == 0, result.output
    assert "requests" not in result.output


def _push_and_list(gh: FakeGitHub, tmp_path: Path, declares: dict) -> None:
    from monorobot.packaging.hashing import sha256_file

    pushed = runner.invoke(app, ["store", "push", "--public", str(_scaffold(tmp_path)), "--no-catalog"])
    assert pushed.exit_code == 0, pushed.output
    asset = gh.server.root / "wizard" / "cli_app" / "releases" / "download" / "v0.1.0" / "cli_app-0.1.0.mrbot"
    sha, size = sha256_file(asset)
    entry = _entry(gh.server, "wizard", "cli_app", description="d", robots=["hf_so101_follower"])
    entry["versions"]["0.1.0"].update(sha256=sha, size=size, **declares)
    _serve_catalog(gh, {"wizard/cli_app": entry})


def test_pull_asks_before_downloading_when_the_listing_asks_for_something(
    gh: FakeGitHub, tmp_path: Path, _isolated_home: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _push_and_list(gh, tmp_path, {"permissions": {"network": True}, "devices": {"required": ["camera"]}})

    denied = runner.invoke(app, ["pull", "wizard/cli_app"])
    assert denied.exit_code == 1
    assert "wizard/cli_app@0.1.0 says it uses:" in denied.output
    assert re.search(r"requests\s+network access", denied.output)
    assert "--yes" in denied.output
    assert gh.server.requests_for(".mrbot") == []

    asked: list[str] = []

    def answer(question: str, *, default: bool, assume_yes: bool = False) -> bool:
        asked.append(question)
        return True

    monkeypatch.setattr("monorobot.cli.ui.confirm", answer)
    py = tmp_path / "src" / "cli_app" / "pyproject.toml"
    assert "network" not in py.read_text()
    accepted = runner.invoke(app, ["pull", "wizard/cli_app"])
    assert accepted.exit_code == 0, accepted.output
    assert asked == ["This app requests the permissions above. Download and install it?"]
    assert (_isolated_home / ".monorobot" / "apps" / "cli_app" / "main.py").is_file()


def test_pull_asks_again_when_the_package_asks_for_more_than_its_listing(
    gh: FakeGitHub, tmp_path: Path, _isolated_home: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = _scaffold(tmp_path)
    py = project / "pyproject.toml"
    py.write_text(py.read_text() + '\n[tool.monorobot]\nnetwork = true\ngpu = "required"\n', encoding="utf-8")
    from monorobot.packaging.hashing import sha256_file

    assert runner.invoke(app, ["store", "push", "--public", str(project), "--no-catalog"]).exit_code == 0
    asset = gh.server.root / "wizard" / "cli_app" / "releases" / "download" / "v0.1.0" / "cli_app-0.1.0.mrbot"
    sha, size = sha256_file(asset)
    entry = _entry(gh.server, "wizard", "cli_app", description="d", robots=["hf_so101_follower"])
    entry["versions"]["0.1.0"].update(sha256=sha, size=size, permissions={"network": True})
    _serve_catalog(gh, {"wizard/cli_app": entry})

    asked: list[str] = []
    monkeypatch.setattr(
        "monorobot.cli.ui.confirm", lambda question, **_kw: asked.append(question) or True,
    )
    result = runner.invoke(app, ["pull", "wizard/cli_app"])
    assert result.exit_code == 0, result.output
    assert "different permissions than its store listing said" in result.output
    assert asked == [
        "This app requests the permissions above. Download and install it?",
        "This app requests the permissions above. Install it?",
    ]


def test_pull_shows_weights_to_download_without_asking(gh: FakeGitHub, tmp_path: Path) -> None:
    _push_and_list(gh, tmp_path, {"permissions": {}, "weights_download": {"files": 1, "size": 2_000_000}})
    result = runner.invoke(app, ["pull", "wizard/cli_app", "--no-install"])
    assert result.exit_code == 0, result.output
    assert re.search(r"weights\s+1 file from huggingface\.co, 2\.0 MB, downloaded during install", result.output)
    assert re.search(r"requests\s+no special permissions", result.output)


def test_pull_refuses_another_makers_app_with_the_same_name(
    gh: FakeGitHub, tmp_path: Path, _isolated_home: Path,
) -> None:
    from monorobot.packaging.build import build_mrbot

    _push_and_list(gh, tmp_path, {})
    mine = init_project("cli_app", parent=tmp_path / "mine")
    local = runner.invoke(app, ["install", str(build_mrbot(mine, author_handle="zed"))])
    assert local.exit_code == 0, local.output

    refused = runner.invoke(app, ["pull", "wizard/cli_app", "--yes", "--force"])
    assert refused.exit_code == 1
    assert "you already have cli_app 0.1.0 from a .mrbot file by zed, and this one is from wizard/cli_app" in (
        refused.output
    )
    assert "Pass --replace" in refused.output
    assert gh.server.requests_for(".mrbot") == []

    replaced = runner.invoke(app, ["pull", "wizard/cli_app", "--yes", "--replace"])
    assert replaced.exit_code == 0, replaced.output
    assert re.search(r"previous\s+~/\.monorobot/apps/cli_app\.backup", replaced.output)


def test_installing_a_pulled_download_later_is_the_same_store_app(
    gh: FakeGitHub, tmp_path: Path, _isolated_home: Path,
) -> None:
    import shutil

    from monorobot.packaging.install import read_origin

    assert runner.invoke(app, ["store", "push", "--public", str(_scaffold(tmp_path)), "--no-catalog"]).exit_code == 0
    pulled = runner.invoke(app, ["pull", "wizard/cli_app", "--no-install"])
    assert pulled.exit_code == 0, pulled.output
    cached = _isolated_home / ".monorobot" / "cache" / "mrbot" / "wizard" / "cli_app" / "0.1.0" / "cli_app-0.1.0.mrbot"
    assert "monorobot install ~/.monorobot/cache/mrbot/wizard/cli_app/0.1.0/cli_app-0.1.0.mrbot" in pulled.output

    installed = runner.invoke(app, ["install", str(cached)])
    assert installed.exit_code == 0, installed.output
    origin = read_origin(_isolated_home / ".monorobot" / "apps" / "cli_app")
    assert (origin.source, origin.owner, len(origin.sha256)) == ("store", "wizard", 64)

    updated = runner.invoke(app, ["pull", "wizard/cli_app", "--force", "--yes"])
    assert updated.exit_code == 0, updated.output
    back = runner.invoke(app, ["install", str(cached), "--force"])
    assert back.exit_code == 0, back.output

    copy = tmp_path / "cli_app-0.1.0.mrbot"
    shutil.copy(cached, copy)
    refused = runner.invoke(app, ["install", str(copy), "--force"])
    assert refused.exit_code == 1
    assert "from wizard/cli_app, and this one is from a .mrbot file by wizard" in refused.output


def _signed_for_push(gh: FakeGitHub, tmp_path: Path) -> None:
    key, pub = make_ed25519_key(tmp_path, "monorobot_ed25519")
    gh.keys["wizard"] = [pub]
    gh.creds = Credentials("fake-token", "wizard", "token", signing_key=key, signing_key_registered=True)  # type: ignore[attr-defined]


@pytest.fixture
def store(gh: FakeGitHub) -> FakeStore:
    return gh.store  # type: ignore[attr-defined]


@requires_sshsig
@pytest.mark.parametrize("wait", [False, True])
def test_push_exits_5_when_the_store_cannot_take_the_listing(
    gh: FakeGitHub, store, tmp_path: Path, wait: bool,
) -> None:
    _signed_for_push(gh, tmp_path)
    store.listing = "post_503"
    project = _scaffold(tmp_path)
    result = runner.invoke(app, ["push", "--public", *(["--wait"] if wait else []), str(project)])
    assert result.exit_code == 5, result.output
    flat = " ".join(result.output.split())
    assert "Published wizard/cli_app@0.1.0" in flat
    assert "the store couldn't take the listing" in flat and "Run `monorobot push` again in a few minutes" in flat
    store.listing = "live"
    again = runner.invoke(app, ["push", str(project)])
    assert again.exit_code == 0, again.output
    assert "listed in the store" in " ".join(again.output.split())


@requires_sshsig
def test_publish_and_remove_exit_5_when_the_store_cannot_take_them(gh: FakeGitHub, store, tmp_path: Path) -> None:
    _signed_for_push(gh, tmp_path)
    assert runner.invoke(app, ["push", "--private", str(_scaffold(tmp_path))]).exit_code == 0
    store.listing = "post_502"
    published = runner.invoke(app, ["store", "publish", "wizard/cli_app", "--yes"])
    assert published.exit_code == 5, published.output
    assert "Run `monorobot store publish wizard/cli_app@0.1.0` again" in " ".join(published.output.split())
    store.listing = "live"
    assert runner.invoke(app, ["store", "publish", "wizard/cli_app", "--yes"]).exit_code == 0

    store.removal = "post_503"
    removed = runner.invoke(app, ["store", "remove", "wizard/cli_app", "--yes", "--delete-release"])
    assert removed.exit_code == 5, removed.output
    flat = " ".join(removed.output.split())
    assert "wizard/cli_app is still in the store" in flat and "nothing was removed" in flat
    assert gh.get_release_by_tag("wizard", "cli_app", "v0.1.0") is not None


@requires_sshsig
def test_with_the_store_off_every_store_command_says_so(
    gh: FakeGitHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _signed_for_push(gh, tmp_path)
    monkeypatch.setenv("MONOROBOT_STORE_URL", "off")
    off = "The store is off (MONOROBOT_STORE_URL=off)"
    for args in (["store", "search"], ["store", "info", "acme/pick"], ["push", "--public", str(_scaffold(tmp_path))],
                 ["store", "publish", "wizard/cli_app", "--yes"], ["store", "remove", "wizard/cli_app", "--yes"]):
        result = runner.invoke(app, args)
        assert result.exit_code == 1, (args, result.output)
        assert off in " ".join(result.output.split()), (args, result.output)
    assert ("wizard", "cli_app") not in gh.repos
    pushed = runner.invoke(app, ["push", "--public", "--no-list", str(_scaffold(tmp_path / "b"))])
    assert pushed.exit_code == 0, pushed.output


@requires_sshsig
@pytest.mark.parametrize(("case", "said"), [
    ("post_201_listed", "listed in the store"),
    ("post_202_held", "waiting for a quick review before the store shows it"),
])
def test_push_says_what_the_store_did_and_wait_changes_nothing(
    gh: FakeGitHub, store, tmp_path: Path, case: str, said: str,
) -> None:
    _signed_for_push(gh, tmp_path)
    store.listing = case
    result = runner.invoke(app, ["push", "--public", "--wait", str(_scaffold(tmp_path))])
    assert result.exit_code == 0, result.output
    assert said in " ".join(result.output.split())


@requires_sshsig
def test_push_wait_after_a_store_refusal_is_not_a_listing(gh: FakeGitHub, store, tmp_path: Path) -> None:
    _signed_for_push(gh, tmp_path)
    store.listing = "post_422"
    result = runner.invoke(app, ["push", "--public", "--wait", str(_scaffold(tmp_path))])
    assert result.exit_code == 4, result.output
    assert "the store refused it" in " ".join(result.output.split())


@requires_sshsig
@pytest.mark.parametrize(("case", "said"), [
    ("post_422", "signature does not verify"),
    ("post_409_other_bytes", "is listed with other bytes"),
    ("post_429", "try again in 540 s"),
])
def test_push_exits_4_when_the_store_refuses_the_listing_without_wait_too(
    gh: FakeGitHub, store, tmp_path: Path, case: str, said: str,
) -> None:
    _signed_for_push(gh, tmp_path)
    store.listing = case
    result = runner.invoke(app, ["push", "--public", str(_scaffold(tmp_path))])
    assert result.exit_code == 4, result.output
    flat = " ".join(result.output.split())
    assert "Published wizard/cli_app@0.1.0" in flat
    assert "wizard/cli_app@0.1.0 is not listed in the store: " in flat and said in flat
    assert "the store refused it: " in flat


@requires_sshsig
@pytest.mark.parametrize("wait", [False, True])
def test_a_429_on_a_repush_of_a_listed_version_says_it_stays_listed_and_exits_0(
    gh: FakeGitHub, store, tmp_path: Path, wait: bool,
) -> None:
    _signed_for_push(gh, tmp_path)
    project = _scaffold(tmp_path)
    assert runner.invoke(app, ["push", "--public", str(project)]).exit_code == 0
    store.listing = "post_429"
    result = runner.invoke(app, ["push", *(["--wait"] if wait else []), str(project)])
    assert result.exit_code == 0, result.output
    flat = " ".join(result.output.split())
    assert "still listed in the store; the store didn't take this refresh now:" in flat
    assert "try again in 540 s" in flat
    assert "refused" not in flat and "is not listed" not in flat


@requires_sshsig
def test_remove_wait_ends_at_once_when_the_store_takes_it_out(gh: FakeGitHub, store, tmp_path: Path) -> None:
    _signed_for_push(gh, tmp_path)
    assert runner.invoke(app, ["push", "--public", str(_scaffold(tmp_path))]).exit_code == 0
    store.removal = (200, {}, {"app": "wizard/cli_app", "removed": ["0.1.0"], "listed": []})
    result = runner.invoke(app, ["store", "remove", "wizard/cli_app", "--yes", "--wait"])
    assert result.exit_code == 0, result.output
    flat = " ".join(result.output.split())
    assert "Took wizard/cli_app out of the store" in flat and "taken out of the store" in flat
    assert "DELETE /v1/listings/wizard/cli_app" in store.calls()


@requires_sshsig
def test_store_publish_says_so_when_the_store_lists_it_or_refuses(gh: FakeGitHub, store, tmp_path: Path) -> None:
    _signed_for_push(gh, tmp_path)
    assert runner.invoke(app, ["push", "--private", str(_scaffold(tmp_path))]).exit_code == 0
    store.listing = "post_422"
    refused = runner.invoke(app, ["store", "publish", "wizard/cli_app", "--yes"])
    assert refused.exit_code == 4, refused.output
    flat = " ".join(refused.output.split())
    assert "wizard/cli_app@0.1.0 is not listed in the store" in flat and "signature does not verify" in flat
    store.listing = "post_201_listed"
    listed = runner.invoke(app, ["store", "publish", "wizard/cli_app", "--yes"])
    assert listed.exit_code == 0, listed.output
    assert "wizard/cli_app@0.1.0 is in the store now" in " ".join(listed.output.split())

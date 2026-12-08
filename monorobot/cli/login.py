"""``monorobot login``, ``logout`` and ``whoami``: the one-time setup for publishing."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

import typer

from monorobot.cli import ui
from monorobot.store.auth import (
    GITHUB_OAUTH_CLIENT_ID,
    TOKEN_ENV,
    Credentials,
    CredentialSource,
    SavedLoginError,
    credentials_path,
    gh_cli_token,
    poll_device_flow,
    resolve_credentials,
    saved_credentials,
    start_device_flow,
)
from monorobot.store.errors import AuthError, StoreError
from monorobot.store.github import GitHubClient
from monorobot.store.keys import KeySetup, register_key, upload_instructions
from monorobot.store.session import login_with_token, logout, lookup_login, setup_signing_key


def _explain() -> None:
    ui.say("monorobot publishes apps through GitHub. Logging in will:")
    ui.blank()
    for line in (
        "use your GitHub account as your publisher name (your apps install as <you>/<app>)",
        "set up a signing key so people can check that your apps come from you",
        f"remember the login in {ui.path(credentials_path())}, readable only by you",
    ):
        ui.say(f"  {line}")
    ui.blank()


def _github(token: str) -> GitHubClient:
    return GitHubClient(token)


def _login_of(token: str) -> str:
    return lookup_login(token, github=_github)


def _print_key_status(setup: KeySetup, *, via_gh: bool, handle: str) -> None:
    key = ui.path(setup.key.private_path) if setup.key else ""
    if setup.status == "matched":
        ui.success(f"Signing key {key} is already on your GitHub account")
    elif setup.status == "registered":
        if setup.created:
            ui.success(f"Created the signing key {key} and added it to github.com/{handle}")
        else:
            ui.success(f"Added the signing key {key} to github.com/{handle}")
    elif setup.status == "needs-upload":
        ui.blank()
        ui.warn(upload_instructions(setup.key, handle, via_gh_cli=via_gh))  # type: ignore[arg-type]
        ui.say("Until then `monorobot push` refuses to publish, unless you pass --no-sign.")
    else:
        ui.warn(f"no signing key set up ({setup.message}), so releases are unsigned until it is")


def _grant_gh_scope_and_retry(setup: KeySetup, handle: str, *, yes: bool) -> KeySetup:
    """The gh CLI's default token cannot add keys: offer to grant the scope and retry."""
    gh_exe = shutil.which("gh")
    if gh_exe is None or setup.key is None:
        return setup
    ui.blank()
    ui.say("The GitHub CLI token can't add SSH keys yet. It needs the admin:ssh_signing_key scope.")
    if not yes and (not ui.interactive() or not typer.confirm("Grant it now with `gh auth refresh`?", default=True)):
        return setup
    refresh = [gh_exe, "auth", "refresh", "-h", "github.com", "-s", "admin:ssh_signing_key"]
    try:
        proc = subprocess.run(refresh, check=False)
    except OSError as exc:
        ui.warn(f"could not run gh: {exc}")
        return setup
    refreshed = gh_cli_token() if proc.returncode == 0 else None
    if refreshed is None:
        return setup
    return register_key(GitHubClient(refreshed), handle, setup.key, created=setup.created)


def _setup_key(gh: GitHubClient, handle: str, *, via_gh: bool, yes: bool) -> KeySetup | None:
    try:
        setup = setup_signing_key(gh, handle)
        if setup.status == "needs-upload" and via_gh:
            setup = _grant_gh_scope_and_retry(setup, handle, yes=yes)
    except StoreError as exc:
        ui.warn(f"no signing key set up ({exc}), so releases are unsigned until it is")
        return None
    _print_key_status(setup, via_gh=via_gh, handle=handle)
    return setup if setup.key is not None else None


def _sign_in(token: str, login: str, source: CredentialSource, *, with_key: bool, yes: bool) -> Credentials:
    return login_with_token(
        token, setup_key=with_key, source=source, login=login, github=_github, keep_saved_key=False,
        key_setup=lambda gh, handle: _setup_key(gh, handle, via_gh=source == "gh", yes=yes),
    )


def _can_open_browser() -> bool:
    if os.environ.get("SSH_CONNECTION") or os.environ.get("SSH_TTY"):
        return False
    if sys.platform.startswith("linux"):
        return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    return True


def _browser_login(*, yes: bool) -> str:
    code = start_device_flow()
    ui.blank()
    ui.heading(f"Your one-time code: {code.user_code}")
    try:
        if yes or not _can_open_browser():
            ui.say(f"Open {code.verification_uri} in a browser on any device and enter it.")
        else:
            typer.prompt(
                f"Press Enter to open {code.verification_uri} in your browser...",
                default="", show_default=False, prompt_suffix=" ",
            )
            try:
                opened = typer.launch(code.verification_uri) == 0
            except OSError:
                opened = False
            if not opened:
                ui.say(f"No browser opened. Go to {code.verification_uri} and enter the code.")
        ui.step("Waiting for you to approve monorobot in the browser")
        return poll_device_flow(code)
    except (KeyboardInterrupt, typer.Abort):
        ui.blank()
        raise ui.cancelled() from None


def _ready() -> None:
    ui.commands("You're ready to publish. From an app folder, run", ["monorobot push"])


def register(app: typer.Typer) -> None:
    @app.command("login", short_help="Log in with GitHub to publish apps.")
    def login_cmd(
        token: str | None = typer.Option(
            None, "--token", "-t",
            help="Use this GitHub token (scopes: repo, admin:ssh_signing_key) instead of your GitHub CLI "
                 f"account or the browser. In CI, skip login and set {TOKEN_ENV} instead.",
        ),
        yes: bool = typer.Option(False, "--yes", "-y", help="Don't ask for confirmation"),
        no_key: bool = typer.Option(False, "--no-key", help="Skip signing-key setup (releases will be unsigned)"),
    ) -> None:
        """Log in with GitHub and get ready to publish.

        Uses your GitHub CLI account if you have one, otherwise a one-time code
        you approve in the browser. Then it sets up the key that signs your apps.
        Run it once; `monorobot logout` switches accounts.
        """
        try:
            existing = None if token else saved_credentials()
        except StoreError as exc:
            reason = exc.reason if isinstance(exc, SavedLoginError) else str(exc)
            ui.warn(f"{reason}, so this logs you in again")
            existing = None
        if existing is not None:
            via = "the GitHub CLI" if existing.source == "gh" else "a saved token"
            ui.success(f"Already logged in as {existing.login}, through {via}")
            if existing.signing_key and existing.signing_key_registered:
                ui.fields([("signing key", f"{ui.path(existing.signing_key)}, registered on GitHub")])
                ui.blank()
                ui.say("To switch accounts, run `monorobot logout` first.")
                return
            if no_key:
                ui.fields([("signing key", "none, so releases are published unsigned")])
                return
            ui.step("No signing key yet, setting one up now")
            try:
                creds = _sign_in(existing.token, existing.login, existing.source, with_key=True, yes=yes)
            except StoreError as exc:
                raise ui.fail(str(exc)) from exc
            if creds.signing_key is not None and creds.signing_key_registered:
                _ready()
            return

        ui.banner()
        _explain()
        if not ui.confirm("Continue?", default=True, assume_yes=yes):
            raise ui.cancelled()

        try:
            source: CredentialSource = "token"
            if token:
                access = token.strip()
                login = _login_of(access)
            else:
                access = None
                gh_token = gh_cli_token()
                if gh_token:
                    try:
                        gh_login = _login_of(gh_token)
                    except AuthError:
                        ui.warn("the GitHub CLI login no longer works (`gh auth login` fixes it), so it is skipped")
                        gh_token = None
                if gh_token and ui.confirm(f"Use the GitHub CLI account {gh_login}?", default=True, assume_yes=yes):
                    access, login, source = gh_token, gh_login, "gh"
                if access is None and GITHUB_OAUTH_CLIENT_ID and ui.interactive():
                    access = _browser_login(yes=yes)
                    login = _login_of(access)
                if access is None:
                    if not ui.interactive() and os.environ.get(TOKEN_ENV, "").strip():
                        ui.success(f"Already logged in through {TOKEN_ENV}, which push and pull use directly")
                        return
                    if not ui.interactive():
                        raise StoreError(
                            "no GitHub CLI login and no terminal to log in through the browser, pass --token "
                            f"(in CI, skip login and set {TOKEN_ENV})"
                        )
                    ui.say("Create a token at https://github.com/settings/tokens with the scopes `repo` and")
                    ui.say("`admin:ssh_signing_key`, or install the GitHub CLI and run `gh auth login` first.")
                    access = typer.prompt("Paste a GitHub token", hide_input=True).strip()
                    if not access:
                        raise StoreError("no token entered")
                    login = _login_of(access)
            ui.success(f"Logged in as {login}")

            creds = _sign_in(access, login, source, with_key=not no_key, yes=yes)
            ui.success(f"Saved the login to {ui.path(credentials_path())}")
            if os.environ.get(TOKEN_ENV, "").strip():
                ui.warn(f"{TOKEN_ENV} is set in this shell and takes precedence over the saved login")
            if creds.signing_key is not None and creds.signing_key_registered:
                _ready()
        except StoreError as exc:
            raise ui.fail(str(exc)) from exc

    @app.command("logout", short_help="Log out of the store.")
    def logout_cmd(
        keep_key: bool = typer.Option(False, "--keep-key", help="Leave the monorobot signing key on disk"),
    ) -> None:
        """Log out: forget the login and delete the signing key monorobot created.

        After this, publishing needs `monorobot login` again. The key's public
        half stays on your GitHub account so releases you already signed keep
        verifying; a key of your own that login merely reused is left untouched.
        The key is deleted only when its .pub file still holds the key login made.
        """
        result = logout(keep_key=keep_key, log_line=lambda _line: None)
        if result.signed_out:
            ui.success(f"Logged out, removed {ui.path(credentials_path())}")
        else:
            ui.say("Not logged in.")
        for problem in result.problems:
            ui.warn(problem)
        if result.key_removed and result.key is not None:
            ui.success(
                f"Deleted the signing key {ui.path(result.key)}. "
                "Its public half stays on GitHub so your releases keep verifying."
            )
        elif result.managed and result.kept_because and not keep_key:
            ui.say(f"Kept the signing key: {result.kept_because}.")
        if os.environ.get(TOKEN_ENV, "").strip():
            ui.warn(f"{TOKEN_ENV} is still set in this shell, so publishing still works here")

    @app.command("whoami", short_help="Show your publishing account and key.")
    def whoami_cmd() -> None:
        """Show which GitHub account publishes, and which key signs."""
        try:
            creds = resolve_credentials()
            if creds is None:
                raise ui.fail("not logged in, run `monorobot login`")
            login = _login_of(creds.token)
        except StoreError as exc:
            raise ui.fail(str(exc)) from exc
        sources = {"env": TOKEN_ENV, "token": ui.path(credentials_path()), "gh": "the GitHub CLI"}
        if creds.signing_key:
            state = (
                "registered on GitHub" if creds.signing_key_registered
                else "NOT registered on GitHub, run `monorobot login`"
            )
            owner = "created by monorobot" if creds.signing_key_managed else "your own key"
            key = f"{ui.path(creds.signing_key)} ({owner}, {state})"
        else:
            key = "none, so releases are published unsigned"
        ui.heading(login)
        ui.fields([("token", sources.get(creds.source, creds.source)), ("signing key", key)])

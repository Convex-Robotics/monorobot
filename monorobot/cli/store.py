"""``monorobot store``: push, publish, pull, search, info and remove, plus the top-level ``push`` and ``pull``."""

from __future__ import annotations

import re
import shlex
import tomllib
from collections.abc import Callable
from enum import IntEnum
from pathlib import Path

import typer

from monorobot.cli import ui
from monorobot.cli._project import find_project_root
from monorobot.packaging.install import (
    InstallError,
    InstallOrigin,
    check_install_target,
    install_mrbot,
    prefetch_weights,
)
from monorobot.packaging.manifest import Manifest, Permissions
from monorobot.store.auth import Credentials, require_login, resolve_credentials
from monorobot.store.catalog import AppEntry, LoadedCatalog, VersionEntry, load_catalog, version_sort_key
from monorobot.store.errors import STORE_REFUSED, AuthError, StoreError
from monorobot.store.github import GitHubClient
from monorobot.store.publish import publish
from monorobot.store.pull import Resolved, pull
from monorobot.store.push import push
from monorobot.store.ref import AppRef
from monorobot.store.remove import remove
from monorobot.units import format_size

store_app = typer.Typer(
    name="store",
    help="Search, inspect, publish and remove store apps.",
    no_args_is_help=True,
    rich_markup_mode=None,
)

class _Exit(IntEnum):
    """Exit codes of a push, publish or remove whose store listing didn't change as asked."""

    REFUSED = 4       # the store answered and refused it
    UNAVAILABLE = 5   # the store couldn't take it now: run the same command again in a few minutes


# The store lists at once: --wait (it waited for a listing to merge) is accepted and does nothing, for one release.
_WAIT_HIDDEN = "Does nothing: the store lists at once"
_MONOROBOT_REQUIREMENT = re.compile(r"monorobot\s*(?:$|[\[<>=!~;@ ])", re.IGNORECASE)


def _client(*, need_token: bool) -> tuple[GitHubClient, Credentials | None]:
    """GitHub client for the current login. Publishing requires an explicit `monorobot login`."""
    if need_token:
        creds = require_login()
        return GitHubClient(creds.token), creds
    try:
        creds = resolve_credentials()
    except AuthError:
        creds = None  # installing never needs an account; a broken login shouldn't block it
    return GitHubClient(creds.token if creds else None), creds


def weights_summary(manifest: Manifest) -> str:
    """One line about weights referenced on Hugging Face (empty when everything is bundled)."""
    remote = manifest.remote_weights
    if not remote:
        return ""
    from monorobot.paths import cache_root
    from monorobot.store.hub import blob_path

    cached = sum(1 for w in remote if blob_path(cache_root(), w.sha256).is_file())
    files = "1 file" if len(remote) == 1 else f"{len(remote)} files"
    text = f"{files} from huggingface.co, {format_size(sum(w.size for w in remote))}, downloaded during install"
    if cached:
        text += f" ({cached} already downloaded)"
    return text


def _asks(perms: Permissions) -> str:
    asks: list[str] = []
    if perms.network:
        asks.append("network access")
    if perms.filesystem_write:
        asks.append("write access to " + ", ".join(ui.clean(p) for p in perms.filesystem_write))
    if perms.gpu != "no":
        asks.append(f"a GPU ({ui.clean(perms.gpu)})")
    return "; ".join(asks)


def permissions_summary(manifest: Manifest) -> str:
    """What the app asks for beyond running, or an empty string."""
    return _asks(manifest.permissions)


def listing_fields(version: VersionEntry) -> list[tuple[str, str]]:
    """What a catalog entry says the app uses, as the rows install shows (none when the store didn't record it)."""
    perms = version.permissions
    if perms is None:
        return []
    devices = version.devices
    weights = version.weights_download
    weights_row = ""
    if weights is not None and weights.files:
        files = "1 file" if weights.files == 1 else f"{weights.files} files"
        weights_row = f"{files} from huggingface.co, {format_size(weights.size)}, downloaded during install"
    return [
        ("devices", ", ".join(ui.clean(d) for d in devices.required) if devices else ""),
        ("requests", _asks(perms) or "no special permissions"),
        ("weights", weights_row),
    ]


def app_fields(manifest: Manifest) -> list[tuple[str, str]]:
    return [
        ("robots", ", ".join(ui.clean(r) for r in manifest.compat.robots)),
        ("devices", ", ".join(ui.clean(d) for d in manifest.devices.required)),
        ("requests", permissions_summary(manifest) or "no special permissions"),
        ("weights", weights_summary(manifest)),
    ]


def _app_packages(dest: Path) -> list[str]:
    """The Python packages an installed app lists in its pyproject.toml, besides monorobot itself."""
    try:
        project = tomllib.loads((dest / "pyproject.toml").read_text(encoding="utf-8")).get("project", {})
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        return []
    deps = project.get("dependencies") if isinstance(project, dict) else None
    if not isinstance(deps, list):
        return []
    return [
        ui.clean(d).strip() for d in deps
        if isinstance(d, str) and d.strip() and not _MONOROBOT_REQUIREMENT.match(d.strip())
    ]


def next_steps_after_install(dest: Path, name: str, *, env_ready: bool = False) -> None:
    """What to run next. With its own environment set up (``--env``), the app needs no ``pip install``."""
    steps: list[tuple[str, str]] = []
    packages = [] if env_ready else _app_packages(dest)
    if packages:
        # Quoted: the requirement strings come from the downloaded app.
        install = "pip install " + " ".join(shlex.quote(p) for p in packages)
        steps.append((install, "the app's Python packages, where monorobot is installed"))
    bind = _bind_step(dest)
    if bind is not None:
        steps.append(bind)
    steps.append((f"monorobot start {name}", ""))
    ui.commands("Next steps", steps)


_ENV_PARTS = {
    "venv": "making a new environment",
    "install": "installing its packages from the download cache",
    "download": "downloading what the cache doesn't have",
    "verify": "checking that it works",
}


ROBOT_HELP = (
    "With --env, the robot type it will run on, as in robot.yaml. An app whose robots need different drivers "
    "gets that robot's driver only (default: the first of its robots whose driver works on this OS, main robot "
    "first); another robot's is added the first time it starts there"
)


def robot_choice(manifest: Manifest, robot: str | None) -> tuple[str, ...]:
    """``--robot``: the app's robot type that ``robot`` runs as; exits 2 when the app doesn't run on it."""
    from monorobot.packaging import envs

    if robot is None:
        return ()
    played = envs.app_type_of(robot, manifest.compat.robots)
    if played is None:
        listed = ", ".join(ui.clean(r) for r in manifest.compat.robots) or "none"
        raise ui.fail(f"{manifest.name} doesn't run on {ui.clean(robot)}. Its robots: {listed}", code=2)
    return (played,)


def set_up_env(name: str, dest: Path, *, robots: tuple[str, ...] = ()) -> None:
    """``--env``: set up the installed app's own Python environment, with the drivers of ``robots`` too.

    A failure prints uv's last lines and exits 1; the app stays installed and still runs with this Python.
    """
    from monorobot.packaging import envs

    shown: list[str] = []

    def say_part(part: str) -> None:
        if shown[-1:] != [part]:
            shown.append(part)
            ui.step("  " + _ENV_PARTS.get(part, part))

    ui.blank()
    ui.step("Setting up its Python environment")
    try:
        env = envs.build_env(name, dest, on_step=say_part, robots=robots)
    except envs.NoUv as exc:
        raise ui.fail(
            f"{exc}. Install uv, or set MONOROBOT_UV to its path. "
            f"{name} is installed and runs with this Python meanwhile"
        ) from exc
    except InstallError as exc:
        # uv's lines can quote the app's own requirement text: printed without control characters.
        first, *rest = [ui.clean(line) for line in str(exc).splitlines() if line.strip()] or [type(exc).__name__]
        ui.error(first)
        for line in rest:
            ui.say("  " + line, err=True)
        if robots and envs.read_pointer(name).active is not None:
            ui.say(f"{name}'s Python environment stays as it was, without the driver for "
                   f"{envs.robot_names(robots)}.", err=True)
        else:
            ui.say(f"{name} is installed, without its own Python environment. "
                   f"`monorobot start {name}` runs it with this Python.", err=True)
        raise typer.Exit(1) from exc
    except KeyboardInterrupt:
        raise ui.fail(f"interrupted. {name} is installed, without its own Python environment", code=130) from None
    ui.success("Its Python environment is ready")
    ui.fields([("python", ui.path(env.python) if env.python is not None else "")])
    _say_env_robots(name, dest)


def _say_env_robots(name: str, dest: Path) -> None:
    """For an app whose robots need different drivers: which robots' drivers its environment holds."""
    from monorobot.packaging import envs
    from monorobot.packaging.manifest import MANIFEST_FILENAME, ManifestError

    try:
        manifest = Manifest.load(dest / MANIFEST_FILENAME)
    except ManifestError:
        return
    held = envs.env_robots(name, manifest)
    if held is not None:
        ui.say(f"It has the driver for {envs.robot_names(held)}. Another robot's driver is set up the first "
               "time the app starts on it.")


def _bind_step(dest: Path) -> tuple[str, str] | None:
    """`monorobot robot bind` with your port, when the app names its maker's port and this machine binds none."""
    import yaml

    from monorobot.sdk.app_config import AppConfig
    from monorobot.sdk.bindings import BindingError, binding_for

    try:
        robot = AppConfig.load(dest / "robot.yaml").robot
        if "port" not in robot.kwargs or "port" in binding_for(robot.type):
            return None
    except (OSError, ValueError, BindingError, yaml.YAMLError):
        return None
    return (
        f"monorobot robot bind {ui.clean(str(robot.type))} --kwarg port=<your port>",
        "your robot's port, saved once for every app you start here",
    )


def push_cmd(
    path: Path = typer.Argument(Path("."), help="App project directory (default: cwd) or a built .mrbot file"),
    sign: bool = typer.Option(False, "--sign", help="Insist on a signature (fails if no signing key is set up)"),
    no_sign: bool = typer.Option(False, "--no-sign", help="Publish unsigned even though a signing key is set up"),
    key: Path | None = typer.Option(
        None, "--key", help="Sign with this private key instead of the one `monorobot login` set up",
    ),
    no_list: bool = typer.Option(
        False, "--no-list", help="Publish the release but don't list it in the store",
    ),
    no_catalog: bool = typer.Option(False, "--no-catalog", hidden=True, help="Same as --no-list"),
    private: bool = typer.Option(
        False, "--private", help="New app: create its repository private (collaborators only, not listed)",
    ),
    public: bool = typer.Option(
        False, "--public", help="New app: create its repository public (listed in the store, source visible)",
    ),
    owner: str | None = typer.Option(
        None, "--owner",
        help="Publish under this GitHub organization instead of your login "
             "(or set `publisher = \"<org>\"` under [tool.monorobot] in pyproject.toml)",
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="Build and check everything, publish nothing"),
    wait: bool = typer.Option(False, "--wait", hidden=True, help=_WAIT_HIDDEN),
) -> None:
    """Publish this app to the store.

    Releases the app on GitHub as <you>/<app>, signed with the key `monorobot
    login` set up, and lists it in the store. The first push asks whether the
    app is private (only collaborators can install it) or public (listed, and
    its source is visible). Bump `version` in pyproject.toml to publish again.

    Pass --owner <org> to publish under an organization you belong to.
    A listing is public text: anyone can read its name, description, repo and signer.
    If the store can't take the listing, the release stays and the command exits 5:
    run it again in a few minutes to list it.

    Example:

    \b
        cd my_app
        monorobot push
        monorobot push --owner acme
        monorobot push --private
    """
    if sign and no_sign:
        raise ui.fail("--sign and --no-sign contradict each other", code=2)
    if private and public:
        raise ui.fail("--private and --public contradict each other", code=2)
    source = path
    if path == Path(".") or (path.is_dir() and not (path / "pyproject.toml").is_file()):
        source = find_project_root(path.resolve())

    def ask_visibility() -> str:
        if not ui.interactive():
            raise StoreError(
                "this is a new app and there is no terminal to ask private or public, pass --public or --private"
            )
        ui.blank()
        ui.say("This is the first push of this app, so its repository is created on GitHub now.")
        ui.fields([
            ("private", "only you and the collaborators you add can install it, and it isn't listed"),
            ("public", "listed in the store, and its source is visible to everyone"),
        ])
        ui.say("A private app can go public later with `monorobot store publish`.")
        while True:
            answer = typer.prompt("Create it as private or public?", default="private").strip().lower()
            if answer in ("private", "public"):
                return answer
            ui.say("Please answer private or public.")

    visibility: str | Callable[[], str] = "private" if private else ("public" if public else ask_visibility)
    try:
        gh, creds = _client(need_token=True)
        key_path = None if no_sign else (key or (creds.signing_key if creds else None))
        result = push(
            source, gh=gh, owner=owner,
            sign=False if no_sign else (True if sign else None),
            key_path=key_path,
            catalog=not (no_list or no_catalog), dry_run=dry_run, visibility=visibility, log=ui.step,
        )
    except StoreError as exc:
        raise ui.fail(str(exc)) from exc

    ui.blank()
    if result.dry_run:
        ui.success(f"Dry run passed, nothing was published: {result.ref} is ready")
        ui.blank()
        new_repo = " (new, you'll choose private or public)" if result.created_repo else ""
        ui.fields([
            ("repo", f"{result.repo_url}{new_repo}"),
            ("package", result.mrbot_url),
            ("sha256", result.sha256),
            ("catalog", result.catalog_note),
        ])
        return

    if result.uploaded:
        ui.success(f"Published {result.ref}" + (" (private)" if result.private else ""))
    else:
        ui.success(f"{result.ref} was already released, so nothing was uploaded")
    ui.blank()
    signed = "no"
    if result.sig_url:
        signed = f"yes, by {result.signed_by} for {result.handle}" if result.organization else "yes"
    ui.fields([
        ("release", result.release_url),
        ("package", f"{result.mrbot_url} ({format_size(result.size)})"),
        ("sha256", result.sha256),
        ("signed", signed),
        ("catalog", result.catalog_note),
    ])
    for warning in result.warnings:
        ui.warn(warning)
    who = "Collaborators on the repository" if result.private else "Anyone"
    ui.commands(f"{who} can install it with", [f"monorobot pull {result.ref}"])
    _refused_listing(result.ref, result.catalog_note)
    _exit_if_not_listed(result.catalog_note, unavailable=result.unavailable)


def _refused_listing(ref: str, note: str | None) -> None:
    if (note or "").startswith(STORE_REFUSED):
        ui.warn(f"{ref} is not listed in the store: {(note or '').removeprefix(STORE_REFUSED)}")


def _exit_if_not_listed(note: str | None, *, unavailable: bool) -> None:
    if unavailable:
        raise typer.Exit(_Exit.UNAVAILABLE)
    if (note or "").startswith(STORE_REFUSED):
        raise typer.Exit(_Exit.REFUSED)


def publish_cmd(
    ref: str = typer.Argument(..., help="<handle>/<app> (latest release) or <handle>/<app>@<version>"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Don't ask for confirmation"),
    wait: bool = typer.Option(False, "--wait", hidden=True, help=_WAIT_HIDDEN),
) -> None:
    """Make a private app public and list it in the store.

    Makes the GitHub repository public, so its source becomes visible, and
    lists the release. Nothing is rebuilt or uploaded again. For an
    organization's app you need admin rights on the repository.

    Example:

    \b
        monorobot store publish acme/pick-and-place
    """
    try:
        parsed = AppRef.parse(ref)
        gh, _creds = _client(need_token=True)
        repo = gh.get_repo(parsed.handle, parsed.app)
        is_private = bool(repo and repo.get("private"))
        if is_private and not yes:
            url = gh.repo_url(parsed.handle, parsed.app)
            ui.say(f"This makes {url} public, so its source becomes visible to everyone.")
            if not ui.confirm("Continue?", default=False):
                raise ui.cancelled()
        # Pass exactly what was confirmed: if the repo turned private since the check, publish() refuses it.
        result = publish(ref, gh=gh, make_public=is_private, log=ui.step)
    except StoreError as exc:
        raise ui.fail(str(exc)) from exc

    ui.blank()
    if result.made_public:
        ui.success(f"{result.handle}/{result.name} is now public")
    if result.listed_now:
        ui.success(f"{result.ref} is in the store now")
    elif result.held:
        ui.success(f"{result.ref} is sent in: the store shows it after a quick review")
    else:
        ui.warn(f"{result.ref} is not listed in the store")
    ui.blank()
    ui.fields([("catalog", result.catalog_note)])
    ui.commands("Anyone can install it with", [f"monorobot pull {result.ref}"])
    _exit_if_not_listed(result.catalog_note, unavailable=result.unavailable)


def pull_cmd(
    ref: str = typer.Argument(..., help="<handle>/<app> or <handle>/<app>@<version> — e.g. acme/pick-and-place@0.3.1"),
    force: bool = typer.Option(
        False, "--force", "-f", help="Overwrite an existing install of this app and bypass compat checks",
    ),
    replace: bool = typer.Option(
        False, "--replace", help="Replace an installed app of the same name from another maker or source",
    ),
    require_signed: bool = typer.Option(False, "--require-signed", help="Refuse releases that carry no signature"),
    allow_unsigned: bool = typer.Option(
        False, "--allow-unsigned",
        help="Accept an unsigned release from an author whose earlier releases were signed",
    ),
    refresh: bool = typer.Option(False, "--refresh", help="Re-fetch the catalog instead of using the cached copy"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Don't ask before installing an app that requests permissions"),
    no_install: bool = typer.Option(False, "--no-install", help="Download and verify only; leave it in the cache"),
    env: bool = typer.Option(
        False, "--env", help="Also set up the app's own Python environment, with its packages and robot drivers",
    ),
    robot: str | None = typer.Option(None, "--robot", help=ROBOT_HELP),
) -> None:
    """Install an app from the store.

    Downloads the app, checks its signature and installs it in
    ~/.monorobot/apps/<app>/. Without a version you get the latest one.
    An app of the same name from another maker is replaced only with --replace.
    With --env, the app also gets its own Python environment, as Robot App
    Store sets it up, and `monorobot start` uses it.

    Example:

    \b
        monorobot pull acme/pick-and-place
        monorobot pull acme/pick-and-place@0.3.1
        monorobot pull --env acme/pick-and-place
        monorobot pull --env --robot unitree_go2 acme/wave-hello
        monorobot start pick-and-place
    """
    if env and no_install:
        raise ui.fail("--env sets up an installed app, so it can't go with --no-install", code=2)
    if robot is not None and not env:
        raise ui.fail("--robot picks the driver --env sets up, so it goes with --env", code=2)
    previous: InstallOrigin | None = None
    if not no_install:
        try:
            parsed = AppRef.parse(ref)
            previous = check_install_target(
                parsed.app, InstallOrigin("store", owner=parsed.handle), force=force, replace_other=replace,
            )
        except (StoreError, InstallError) as exc:
            raise ui.fail(str(exc)) from exc

    bar = ui.Progress()
    accepted: Permissions | None = None

    def preview(pinned: AppRef, resolved: Resolved) -> None:
        """Show what the store listing says the app uses, and ask before downloading when it asks for something."""
        nonlocal accepted
        listing = resolved.listing
        perms = listing.permissions if listing is not None else None
        if listing is None or perms is None:
            return
        weights = listing.weights_download
        if not _asks(perms) and not (weights is not None and weights.files):
            return
        bar.end()
        ui.blank()
        ui.say(f"{pinned} says it uses:")
        ui.fields(listing_fields(listing))
        if _asks(perms) and not no_install:
            ui.blank()
            if not ui.confirm("This app requests the permissions above. Download and install it?",
                              default=False, assume_yes=yes):
                raise ui.cancelled("Nothing was downloaded.")
            accepted = perms

    try:
        gh, _creds = _client(need_token=False)
        result = pull(
            ref, gh=gh, force=force, require_signed=require_signed, allow_unsigned=allow_unsigned,
            refresh=refresh, install=False, progress=bar, log=bar.log, before_download=preview,
        )
    except StoreError as exc:
        bar.end()
        raise ui.fail(str(exc)) from exc
    bar.end()

    manifest = result.manifest
    ui.blank()
    ui.heading(str(result.ref))
    if manifest.description:
        ui.say(ui.clean(manifest.description))
    ui.blank()
    signer = ""
    if result.signed and result.signed_by.lower() != result.ref.handle.lower():
        signer = f"{ui.clean(result.signed_by)}, a member of {ui.clean(result.ref.handle)}"
    ui.fields([
        ("source", f"{result.source}" + (", private app" if result.private else "")),
        ("size", format_size(result.size)),
        ("sha256", result.sha256),
        ("signed", ("yes, " if result.signed else "no, ") + ui.clean(result.signature_note)),
        ("signer", signer),
        *app_fields(manifest),
    ])
    for warning in result.warnings:
        if warning != result.signature_note:
            ui.warn(warning)

    if no_install:
        if manifest.remote_weights:
            ui.blank()
            try:
                prefetch_weights(result.tarball, progress=bar, log=bar.log)
            except InstallError as exc:
                bar.end()
                raise ui.fail(str(exc)) from exc
            except KeyboardInterrupt:
                bar.end()
                raise ui.fail("interrupted. Run the same command again to resume the download", code=130) from None
            bar.end()
        ui.blank()
        offline = ", weights included, so installing works offline" if manifest.remote_weights else ""
        ui.success(f"Downloaded and verified{offline}")
        ui.fields([("saved", ui.path(result.tarball))])
        ui.commands("Install it later with", [f"monorobot install {ui.path(result.tarball)}"])
        return

    asks = permissions_summary(manifest)
    if asks and not (accepted is not None and _asks(accepted) == asks):
        if accepted is not None:
            ui.warn("the package asks for different permissions than its store listing said")
        ui.blank()
        if not ui.confirm("This app requests the permissions above. Install it?", default=False, assume_yes=yes):
            raise ui.cancelled("Nothing was installed.")

    chosen = robot_choice(manifest, robot)
    ui.blank()
    try:
        dest, _ = install_mrbot(
            result.tarball, force=force, replace_other=replace, origin=result.origin, progress=bar, log=bar.log,
        )
    except InstallError as exc:
        bar.end()
        raise ui.fail(str(exc)) from exc
    except KeyboardInterrupt:
        bar.end()
        raise ui.fail(
            "interrupted, nothing was installed. Run the same command again to resume the download", code=130,
        ) from None
    bar.end()

    ui.success(f"Installed {manifest.name} {manifest.version}")
    backup = dest.with_name(dest.name + ".backup")
    ui.fields([
        ("location", ui.path(dest)),
        ("previous", ui.path(backup) if previous is not None and backup.is_dir() else ""),
    ])
    if env:
        set_up_env(manifest.name, dest, robots=chosen)
    next_steps_after_install(dest, manifest.name, env_ready=env)


def _read_catalog(*, refresh: bool) -> LoadedCatalog:
    """The store's catalog. It is public: no sign-in is needed or sent."""
    try:
        return load_catalog(refresh=refresh)
    except StoreError as exc:
        raise ui.fail(str(exc)) from exc

def _print_entry(entry: AppEntry) -> None:
    latest = entry.versions[entry.latest]
    ui.heading(f"{entry.key}  {entry.latest}" + ("" if latest.signed else "  (unsigned)"))
    if entry.description:
        ui.say(f"  {ui.clean(entry.description)}")
    ui.fields([("robots", ", ".join(ui.clean(r) for r in entry.robots) or "any")])


def search_cmd(
    query: str = typer.Argument("", help="Text to match against name, description, and robot slugs"),
    robot: str | None = typer.Option(None, "--robot", help="Only apps that target this robot slug"),
    refresh: bool = typer.Option(False, "--refresh", help="Re-fetch the catalog"),
) -> None:
    """Search the store. With no query, lists every app."""
    loaded = _read_catalog(refresh=refresh)
    matches = loaded.catalog.search(query, robot=robot)
    if loaded.source == "stale-cache":
        ui.warn("the catalog could not be refreshed, showing the cached copy")
    if not matches:
        ui.say("No apps match." if (query or robot) else "The store has no apps yet.")
        return
    for entry in matches:
        _print_entry(entry)
        ui.blank()
    count = "1 app" if len(matches) == 1 else f"{len(matches)} apps"
    ui.say(f"{count}. Install one with `monorobot pull <owner>/<app>`.")


def info_cmd(
    ref: str = typer.Argument(..., help="<handle>/<app> or <handle>/<app>@<version>"),
    refresh: bool = typer.Option(False, "--refresh", help="Re-fetch the catalog"),
) -> None:
    """Show an app's versions, robots and signatures."""
    try:
        parsed = AppRef.parse(ref)
    except StoreError as exc:
        raise ui.fail(str(exc)) from exc
    loaded = _read_catalog(refresh=refresh)
    entry = loaded.catalog.get(parsed.key)
    if entry is None:
        raise ui.fail(
            f"{parsed.key} is not in the catalog.\n"
            f"Releases install before they are listed: `monorobot pull {parsed.key}`"
        )
    picked = parsed.version is not None and parsed.version in entry.versions
    ui.heading(entry.key)
    if entry.description:
        ui.say(ui.clean(entry.description))
    ui.blank()
    ui.fields([
        ("repo", entry.repo),
        ("robots", ", ".join(ui.clean(r) for r in entry.robots) or "any"),
        ("latest", entry.latest),
        *([] if picked else listing_fields(entry.versions[entry.latest])),
    ])
    ui.blank()
    ui.heading("Versions")
    for version in sorted(entry.versions, key=version_sort_key, reverse=True):
        v = entry.versions[version]
        marker = "*" if version == entry.latest else " "
        ui.say(
            f"  {marker} {version:<12} {format_size(v.size):>9}  {'signed  ' if v.signed else 'unsigned'}  "
            f"{v.published_at[:10]}  monorobot {v.monorobot or 'any'}"
        )
    if picked:
        v = entry.versions[parsed.version]
        ui.blank()
        ui.heading(parsed.version)
        ui.fields([
            ("package", v.mrbot_url),
            ("sha256", v.sha256),
            ("signature", v.sig_url or ""),
            ("signer", ui.clean(v.signed_by) if v.sig_url else ""),
            *listing_fields(v),
        ])


def remove_cmd(
    ref: str = typer.Argument(..., help="<handle>/<app> to remove the whole listing, or <handle>/<app>@<version>"),
    delete_release: bool = typer.Option(
        False, "--delete-release", help="Also delete the GitHub release(s), so the version can't be pulled by name",
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="Don't ask for confirmation"),
    wait: bool = typer.Option(False, "--wait", hidden=True, help=_WAIT_HIDDEN),
) -> None:
    """Remove one of your apps, or one version of it, from the store.

    The GitHub release stays, so it can still be pulled by version, unless you
    pass --delete-release. For an organization's app you need write access to
    its repository.

    Example:

    \b
        monorobot store remove acme/pick-and-place@0.3.1
        monorobot store remove acme/pick-and-place --delete-release
    """
    try:
        parsed = AppRef.parse(ref)
    except StoreError as exc:
        raise ui.fail(str(exc)) from exc
    what = f"{parsed.key}@{parsed.version}" if parsed.version else f"{parsed.key} (every version)"
    extra = " and delete its GitHub release(s)" if delete_release else ""
    if not ui.confirm(f"Remove {what} from the store{extra}?", default=False, assume_yes=yes):
        raise ui.cancelled()
    try:
        gh, _creds = _client(need_token=True)
        result = remove(ref, gh=gh, delete_release=delete_release, log=ui.step)
    except StoreError as exc:
        raise ui.fail(str(exc)) from exc

    ui.blank()
    if result.removed_now:
        ui.success(f"Took {result.ref} out of the store")
    elif result.unavailable or (result.catalog_note or "").startswith(STORE_REFUSED):
        ui.warn(f"{result.ref} is still in the store")
    else:
        ui.success(f"{result.ref} is not in the store")
    ui.blank()
    if result.deleted_releases:
        releases = f"deleted {', '.join(result.deleted_releases)}"
    else:
        releases = "kept, so `monorobot pull <owner>/<app>@<version>` still works"
    ui.fields([
        ("catalog", result.catalog_note),
        ("releases", releases),
    ])
    _exit_if_not_listed(result.catalog_note, unavailable=result.unavailable)


store_app.command("search")(search_cmd)
store_app.command("info")(info_cmd)
store_app.command("push")(push_cmd)
store_app.command("pull")(pull_cmd)
store_app.command("publish")(publish_cmd)
store_app.command("remove")(remove_cmd)


def register(app: typer.Typer) -> None:
    app.command("push", short_help="Publish this app to the store.", epilog="Same as `monorobot store push`.")(push_cmd)
    app.command("pull", short_help="Install an app from the store.", epilog="Same as `monorobot store pull`.")(pull_cmd)
    app.add_typer(store_app, name="store")

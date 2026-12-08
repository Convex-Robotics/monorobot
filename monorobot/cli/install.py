"""``monorobot install``, ``uninstall``, ``rollback`` and ``env``: put a ``.mrbot`` file into ``~/.monorobot/apps/``,
take an app out, go back to its version before the last update, or set up an installed app's Python environment."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import typer

from monorobot.cli import ui
from monorobot.cli.store import (
    ROBOT_HELP,
    app_fields,
    next_steps_after_install,
    robot_choice,
    set_up_env,
    weights_summary,
)
from monorobot.packaging.envs import app_envs_dir, env_status, read_pointer, remove_envs, switch_to_previous
from monorobot.packaging.install import (
    InstalledApp,
    InstallError,
    InstallOrigin,
    NoBackupError,
    check_install_target,
    install_mrbot,
    installed_app,
    installed_apps,
    read_manifest,
    refuse_if_running,
    rollback_app,
    uninstall_app,
)
from monorobot.paths import app_data_dir, apps_root, cache_root
from monorobot.store.errors import StoreError
from monorobot.store.pull import cached_download_origin
from monorobot.store.ref import AppRef
from monorobot.units import format_size


def register(app: typer.Typer) -> None:
    @app.command("install")
    def install_cmd(
        tarball: Path = typer.Argument(..., help="Path to a .mrbot file"),
        force: bool = typer.Option(
            False, "--force", "-f",
            help="Overwrite an existing install of this app (moves the old copy aside as .backup) "
                 "and bypass compat checks",
        ),
        replace: bool = typer.Option(
            False, "--replace", help="Replace an installed app of the same name from another maker or source",
        ),
        env: bool = typer.Option(
            False, "--env", help="Also set up the app's own Python environment, with its packages and robot drivers",
        ),
        robot: str | None = typer.Option(None, "--robot", help=ROBOT_HELP),
    ) -> None:
        """Install a .mrbot file.

        Installs into ~/.monorobot/apps/<name>/ after checking every weight
        file. Weights the app references on Hugging Face are downloaded once
        per machine, so reinstalls work offline. Refuses a version or robot
        mismatch, or an existing install, unless you pass --force. An app of
        the same name from the store or another maker is replaced only with
        --replace. With --env, the app also gets its own Python environment,
        as Robot App Store sets it up, and `monorobot start` uses it.

        Example:

        \b
            monorobot install ./dist/my_app-0.1.0.mrbot
            monorobot install --env ./dist/my_app-0.1.0.mrbot
        """
        if robot is not None and not env:
            raise ui.fail("--robot picks the driver --env sets up, so it goes with --env", code=2)
        try:
            preview = read_manifest(tarball)
            origin = cached_download_origin(tarball, preview) or InstallOrigin("file", owner=preview.author.handle)
            previous = check_install_target(preview.name, origin, force=force, replace_other=replace)
        except InstallError as exc:
            raise ui.fail(str(exc)) from exc
        chosen = robot_choice(preview, robot)
        ui.step(f"Installing {ui.clean(preview.name)} {ui.clean(preview.version)}")
        weights = weights_summary(preview)
        if weights:
            ui.step(f"weights: {weights}")

        bar = ui.Progress()
        try:
            path, manifest = install_mrbot(
                tarball, force=force, replace_other=replace, origin=origin, progress=bar, log=bar.log,
            )
        except InstallError as exc:
            bar.end()
            raise ui.fail(str(exc)) from exc
        except KeyboardInterrupt:
            bar.end()
            raise ui.fail(
                "interrupted, nothing was installed. Run the same command again to resume", code=130,
            ) from None
        bar.end()

        backup = path.with_name(path.name + ".backup")
        weights_row = ""
        if manifest.weights:
            files = "1 file" if len(manifest.weights) == 1 else f"{len(manifest.weights)} files"
            weights_row = f"{files}, {format_size(sum(w.size for w in manifest.weights))}"
            if manifest.remote_weights:
                weights_row += (
                    f" ({len(manifest.remote_weights)} from Hugging Face, shared and read-only: "
                    "save new checkpoints elsewhere)"
                )
        rows = dict(app_fields(manifest))
        rows["weights"] = weights_row

        ui.blank()
        ui.success(f"Installed {manifest.name} {ui.clean(manifest.version)}")
        ui.blank()
        ui.fields([
            ("location", ui.path(path)),
            ("previous", ui.path(backup) if previous is not None and backup.is_dir() else ""),
            *rows.items(),
        ])
        if env:
            set_up_env(manifest.name, path, robots=chosen)
        next_steps_after_install(path, manifest.name, env_ready=env)

    @app.command("uninstall")
    def uninstall_cmd(
        name: str = typer.Argument(..., help="The installed app, as you start it (or <handle>/<app>)"),
        yes: bool = typer.Option(False, "--yes", "-y", help="Don't ask for confirmation"),
    ) -> None:
        """Remove an installed app from this machine.

        Deletes ~/.monorobot/apps/<app>/, the copy of its previous version
        that an update keeps, and its Python environments
        (~/.monorobot/envs/<app>/). Its data folder (~/.monorobot/data/<app>/)
        stays. Weights it downloaded from Hugging Face stay in the download
        cache, shared with other apps. Your robot settings (`monorobot robot
        bindings`) are not touched. A running app is not removed: stop it
        first.

        Example:

        \b
            monorobot uninstall pick-and-place
        """
        owner = ""
        if "/" in name:
            try:
                parsed = AppRef.parse(name)
            except StoreError as exc:
                raise ui.fail(str(exc), code=2) from exc
            if parsed.version:
                raise ui.fail(f"uninstall takes an app, not a version: `monorobot uninstall {parsed.key}`", code=2)
            owner, name = parsed.handle, parsed.app

        app_info = _installed(name)
        origin = app_info.origin
        what = " ".join(filter(None, [name, ui.clean(app_info.version)]))
        source = origin.describe(name)
        if owner and owner.lower() != origin.owner.lower():
            raise ui.fail(f"the installed {what} is {source}, not from {owner}/{name}. Nothing was changed")

        ui.say(f"{what} {source}")
        extra = " and the copy of its previous version" if app_info.backup is not None else ""
        try:
            refuse_if_running(name)
            if not ui.confirm(f"Remove it{extra} from this machine?", default=False, assume_yes=yes):
                raise ui.cancelled()
            uninstall_app(name)
        except InstallError as exc:
            raise ui.fail(str(exc)) from exc
        try:
            envs_removed = remove_envs(name)
        except (InstallError, OSError) as exc:
            raise ui.fail(f"{name} is uninstalled, but its Python environments could not be deleted: {exc}") from exc

        ui.success(f"Uninstalled {what}")
        ui.blank()
        ui.fields([
            ("removed", ui.path(app_info.path)),
            ("previous", ui.path(app_info.backup) if app_info.backup is not None else ""),
            ("environments", ui.path(app_envs_dir(name)) if envs_removed else ""),
        ])
        if app_data_dir(name).is_dir():
            ui.blank()
            ui.say(f"Its data folder {ui.path(app_data_dir(name))} is kept.")
        if app_info.manifest is not None and app_info.manifest.remote_weights:
            ui.blank()
            ui.say(
                f"Its Hugging Face weights stay in {ui.path(cache_root())}, shared with other apps, "
                "so installing it again works offline."
            )
        if origin.source == "store" and origin.owner:
            ui.commands("Install it again with", [f"monorobot pull {origin.owner}/{name}"])

    @app.command("rollback")
    def rollback_cmd(
        name: str = typer.Argument(..., help="The installed app, as you start it"),
    ) -> None:
        """Go back to the version before the last update.

        An update keeps the version it replaced as ~/.monorobot/apps/<app>.backup/.
        This swaps the two, so the newer version is kept there in turn and a
        second rollback undoes the first. A running app is not changed: stop it
        first.

        Example:

        \b
            monorobot rollback pick-and-place
        """
        newer = _installed(name).version
        try:
            restored = rollback_app(name)
        except NoBackupError as exc:
            raise ui.fail(
                f"{name} has no earlier version to go back to. Only an update keeps one, "
                "and an uninstall removes it."
            ) from exc
        except InstallError as exc:
            raise ui.fail(str(exc)) from exc

        env_back = _env_back(name, restored.path)

        ui.success(" ".join(filter(None, [f"Went back to {name}", ui.clean(restored.version)])))
        ui.blank()
        ui.fields([
            ("location", ui.path(restored.path)),
            ("newer", " ".join(filter(None, [ui.clean(newer), "kept as", ui.path(restored.backup)]))
             if restored.backup is not None else ""),
            ("environment", ui.path(env_back.folder) if env_back.folder is not None else ""),
        ])
        if env_back.kind is _EnvBack.NOT_BUILT:
            ui.blank()
            ui.say(f"Its earlier Python environment is gone. Set it up again with `monorobot env {name}`, "
                   "or open it in Robot App Store.")
        ui.commands("Undo it with", [f"monorobot rollback {name}"])

    @app.command("env", short_help="Set up an installed app's own Python environment.")
    def env_cmd(
        name: str = typer.Argument(..., help="The installed app, as you start it"),
        robot: str | None = typer.Option(
            None, "--robot",
            help="Also set up the driver of this robot type, as in robot.yaml, for an app whose robots need "
                 "different drivers",
        ),
    ) -> None:
        """Set up an installed app's own Python environment, or set it up again.

        Builds the environment Robot App Store sets up for the app, with its
        packages and robot drivers, from the copy in ~/.monorobot/apps/<app>/.
        The app itself is not installed again. If an update kept the app's
        previous version, that copy stays, and `monorobot rollback` still
        goes back to it. An environment that is up to date is kept as it is.
        `monorobot start` runs the app in it.

        Example:

        \b
            monorobot env pick-and-place
            monorobot env wave-hello --robot unitree_go2
        """
        found = _installed(name)
        chosen = robot_choice(found.manifest, robot) if found.manifest is not None else ()
        set_up_env(name, found.path, robots=chosen)
        ui.commands("Next steps", [f"monorobot start {name}"])


def not_installed(name: str) -> typer.Exit:
    """Print that ``name`` is not installed, with the apps that are, and return the Exit to raise."""
    others = [a.name for a in installed_apps()]
    listed = f"Installed apps: {', '.join(others)}." if others else "No apps are installed."
    return ui.fail(f"{ui.clean(name)} is not installed in {ui.path(apps_root())}. {listed}")


def _installed(name: str) -> InstalledApp:
    app_info = installed_app(name)
    if app_info is None:
        raise not_installed(name)
    return app_info


class _EnvBack(Enum):
    RESTORED = "restored"
    NOT_BUILT = "not built for this version"
    NEVER_HAD = "never had one"


@dataclass(frozen=True)
class _EnvRollback:
    kind: _EnvBack
    folder: Path | None = None


def _env_back(name: str, app_dir: Path) -> _EnvRollback:
    """Point the app back at the Python environment it had. Best effort: the swap is done either way."""
    try:
        if switch_to_previous(name, app_dir):
            return _EnvRollback(_EnvBack.RESTORED, env_status(name).path)
        if read_pointer(name).active is None:
            return _EnvRollback(_EnvBack.NEVER_HAD)
    except (InstallError, OSError, ValueError) as exc:
        ui.warn(f"could not switch back to its earlier Python environment: {exc}")
    return _EnvRollback(_EnvBack.NOT_BUILT)

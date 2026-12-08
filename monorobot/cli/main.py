"""``monorobot`` CLI entry point: ``start``, the hidden legacy ``run`` and ``hal-status``, and every other
command module attached with ``register(app)``."""

from __future__ import annotations

import contextlib
import dataclasses
import importlib.util
import inspect
import json
import logging
import os
import re
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, NamedTuple

import typer
import zmq

from monorobot.cli import ui

if TYPE_CHECKING:
    from monorobot.sdk.app_config import AppConfig, PeerRobotConfig, RobotConfig
    from monorobot.sdk.bindings import RunSettings

    _YamlRobot = RobotConfig | PeerRobotConfig

app = typer.Typer(
    name="monorobot",
    help=ui.TAGLINE,
    cls=ui.listed_in_order(
        "init", "start", "python", "robot", "device", "module", "build", "install", "uninstall", "rollback", "env",
        "remix", "login", "logout", "whoami", "push", "pull", "store", "org", "serve",
    ),
    add_completion=False,
    # Rich would swallow the literal brackets in help strings (`[project]`, `[@<version>]`) as markup tags.
    rich_markup_mode=None,
)


def version_line() -> str:
    """``monorobot <version>``, plus `` (engine <id>)`` when ``MONOROBOT_ENGINE_ID`` is set."""
    from monorobot import __version__
    from monorobot.serve.api import engine_id

    line = f"monorobot {__version__}"
    bundled = engine_id()
    return f"{line} (engine {bundled})" if bundled else line


def _show_version(value: bool) -> None:
    if value:
        typer.echo(version_line())
        raise typer.Exit()


@app.callback(invoke_without_command=True)
def _main(
    ctx: typer.Context,
    version: bool = typer.Option(
        False, "--version", "-V", callback=_show_version, is_eager=True, help="Show the version and exit",
    ),
) -> None:
    """Write a robot app once, run it on any robot."""
    if ctx.invoked_subcommand is None:
        ui.banner()
        typer.echo(ctx.get_help())


def _start_hal_server_thread(
    robot_name: str,
    cmd_port: int,
    tel_port: int,
    adapter: object | None = None,
) -> tuple:
    from monorobot.hal.server import HALServer

    server = HALServer(
        robot_name=robot_name,
        cmd_port=cmd_port,
        tel_port=tel_port,
        adapter=adapter,
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    time.sleep(0.5)  # give ZMQ sockets time to bind
    return server, thread


@contextlib.contextmanager
def _load_app_entry(app_path: Path) -> Iterator[Callable]:
    if app_path.is_dir():
        main_file = app_path / "main.py"
    else:
        main_file = app_path

    if not main_file.exists():
        raise ui.fail(f"{main_file} not found")

    spec = importlib.util.spec_from_file_location(_app_module_name(main_file.resolve().parent), str(main_file))
    if spec is None or spec.loader is None:
        raise ui.fail(f"could not import {main_file}")
    with _imported(spec) as mod:
        if not hasattr(mod, "run"):
            raise ui.fail(f"{main_file} has no run() function")
        yield mod.run


def run(
    app_path: Path = typer.Argument(..., help="Path to app directory or main.py"),
    robot: str = typer.Option(
        ..., "--robot", "-r",
        help="Robot name. Its driver gets no settings, so one that needs any is refused (`monorobot robot info`)",
    ),
) -> None:
    """Run a legacy run(robot) app against a HALServer started in this process.

    The robot is emergency-stopped when the app returns, fails or is interrupted. The HALServer starts it
    with no settings, so a robot whose driver needs one (a port, a CAN channel, an address) is refused before
    the app is imported: none is ever guessed.
    """
    from monorobot.hal.registry import SimOnlyError, get_ports, required_settings
    from monorobot.sdk.robot import Robot

    try:
        needed = required_settings(robot)
    except (ValueError, ImportError, SimOnlyError) as exc:
        raise ui.fail(ui.clean(str(exc)), code=2) from None
    if needed:
        names = ", ".join(f"`{name}`" for name in needed)
        raise ui.fail(
            f"`monorobot run` starts {robot} with no settings, and its driver needs {names} (none is ever "
            f"guessed). Make the app an `App` with a robot.yaml that names {'it' if len(needed) == 1 else 'them'} "
            "(`monorobot init` makes one), then run it with `monorobot start`.",
            code=2,
        )
    logging.basicConfig(level=logging.INFO, format="[%(name)s] %(levelname)s: %(message)s")

    cmd_port, tel_port = get_ports(robot)
    with _load_app_entry(app_path) as run_fn:
        ui.step(f"Starting the HALServer for {robot} (ports {cmd_port} and {tel_port})")
        _start_hal_server_thread(robot, cmd_port, tel_port)
        sdk_robot = Robot(robot)

        exit_code = 0
        try:
            ui.step(f"Running {app_path}")
            run_fn(sdk_robot)
            ui.success("The app finished")
        except KeyboardInterrupt:
            ui.blank()
            ui.say("Stopped.")
            exit_code = 130
        except Exception as e:
            ui.error(f"the app failed: {e}")
            exit_code = 1
        finally:
            sdk_robot.emergency_stop()
            sdk_robot.close()
    if exit_code:
        raise typer.Exit(exit_code)


def start(
    project_path: str = typer.Argument(
        ".", help="An app folder (default: this one), or the name of an installed app",
    ),
    binding: Path | None = typer.Option(
        None, "--binding",
        help="Robot settings file to use instead of this machine's (~/.monorobot/bindings.yaml), same format",
    ),
    here: bool = typer.Option(
        False, "--here", help="Run the app with this Python, not with its own environment",
    ),
    watch_stdin: bool = typer.Option(
        False, "--watch-stdin",
        help="When stdin closes, stop every robot where it is, then end the app (Robot App Store runs apps so)",
    ),
) -> None:
    """Run an app: the one in this folder, a folder you name, or an installed app.

    Reads robot.yaml, imports main.py, finds its App subclass and runs it.
    Robot settings bound on this machine (`monorobot robot bind`) replace the
    same settings in robot.yaml, for the app's robot and for a second robot
    it uses (a teleop leader). While an installed app runs, it can't be
    uninstalled or replaced. Exits 0 when the app ends, 1 when its setup()
    or loop() raises, 2 when the --binding file names a robot the app
    doesn't run on.

    An installed app whose own Python environment is set up (`monorobot
    env <app>`, `install --env`, or Robot App Store) runs in it, with its
    packages and robot drivers; --here keeps this Python. An app whose
    robots need different drivers gets the driver of the robot it starts
    on, the first time it starts there. Under Robot App
    Store's engine (its command line tool), an app folder runs in an
    environment of its own too, made on its first start and again only
    when its dependencies or the engine change, and linked as the
    folder's .venv for your editor.

    Example:

    \b
        monorobot start              # the app in this folder
        monorobot start pick-and-place
        monorobot start wave-hello --binding go2.yaml   # on another robot it lists
        monorobot env wave-hello --robot unitree_go2    # or get that robot's driver first
    """
    import yaml

    from monorobot.hal.supervisor import SupervisorError
    from monorobot.sdk.app_config import AppConfig
    from monorobot.sdk.bindings import (
        BindingError,
        RunSettingsError,
        apply_run_settings,
        bindings_path,
        load_run_settings,
        machine_settings,
    )

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    project, installed_name, installed_only = _app_to_start(project_path)
    main_py = project / "main.py"
    yaml_path = project / "robot.yaml"
    if not yaml_path.is_file():
        raise ui.fail(f"{ui.path(yaml_path)} not found")
    if not installed_only and os.environ.get(IN_APP_ENV) != "1" and _shell_setup_active():
        ui.step(SHELL_SETUP_LINE)
    if installed_name is not None and not here:
        _run_in_app_env(installed_name, project_path, binding, watch_stdin=watch_stdin)
    elif installed_name is None and not installed_only and not here:
        _run_in_folder_env(project, binding, watch_stdin=watch_stdin)
    if not installed_only:
        # Serve gives a run its keys itself.
        _terminal_api_keys(project)
    if watch_stdin:
        # First, so a Stop while the app is still loading counts too.
        from monorobot.sdk.app import watch_stdin as _watch_stdin

        _watch_stdin()

    spec = importlib.util.spec_from_file_location(_app_module_name(project), str(main_py))
    if spec is None or spec.loader is None:
        raise ui.fail(f"could not import {ui.path(main_py)}")
    try:
        config = AppConfig.load(yaml_path)
    except (ValueError, yaml.YAMLError) as exc:
        raise ui.fail(f"{ui.path(yaml_path)} is not valid: {exc}") from None
    if binding is not None:
        binding = binding.expanduser().resolve()
        if not binding.is_file():
            raise ui.fail(f"{ui.path(binding)} not found")
    try:
        settings = load_run_settings(binding) if binding is not None else machine_settings()
    except BindingError as exc:
        raise ui.fail(f"{exc}. Fix or delete {ui.path(binding or bindings_path())}") from None
    app_robots = _app_robots(project, config)
    try:
        effective = apply_run_settings(config, settings, app_robots=app_robots)
    except RunSettingsError as exc:
        raise ui.fail(f"{ui.path(binding or bindings_path())}: {exc}", code=2) from None
    settings, left_out_why = _check_ports(config, effective, settings, yaml_path, binding)
    if left_out_why:
        # Only optional peers were added to left_out, so this can't raise where the first one didn't.
        effective = apply_run_settings(config, settings, app_robots=app_robots)

    with _marked_running(installed_name), _in_app_folder(project), _imported(spec) as module:
        app_cls = _app_class(module, main_py)
        ui.step(f"Starting {app_cls.__name__} with {ui.path(yaml_path)}")
        for line in _settings_lines(config, effective, settings, binding, left_out_why):
            ui.step(line)
        try:
            if settings.changes(config):
                instance = app_cls.from_config(yaml_path, run_settings=settings)
            else:
                instance = app_cls.from_config(yaml_path)
            exit_code = instance.run()
        except SupervisorError as exc:
            _say_process_error(exc)
            raise typer.Exit(1) from None
        except Exception as exc:  # noqa: BLE001
            typer.echo("", err=True)
            ui.error(f"{type(exc).__name__}: {exc}")
            hint = _extract_start_hint(str(exc))
            if hint:
                ui.say(f"Likely cause: {hint}", err=True)
            raise
        if exit_code:
            error = getattr(instance, "error", None)
            died = getattr(instance, "died", None)
            if died is not None or isinstance(error, SupervisorError):
                _say_process_error(died if died is not None else error)
            else:
                typer.echo("", err=True)
                ui.error(f"the app stopped on an error: {type(error).__name__}: {error}" if error else "the app failed")
            raise typer.Exit(exit_code)


class _AppToStart(NamedTuple):
    folder: Path
    installed_name: str | None
    installed_only: bool


def _app_to_start(raw: str) -> _AppToStart:
    """The folder to run, the installed app's name when it is one, and whether only an installed app may run."""
    from monorobot.paths import apps_root
    from monorobot.sdk.app import SERVE_REPORT_ENV

    # raw stays a str: pathlib strips a leading `./`, which separates a relative path from an installed app's name.
    candidate = Path(raw).resolve()
    installed_candidate: Path | None = None
    looks_like_path = (
        raw.startswith(("./", "../", ".\\", "..\\", "/", "\\", "~"))
        or raw in (".", "..")
        or "/" in raw
        or "\\" in raw
    )
    installed_name: str | None = None
    # With MONOROBOT_SERVE_REPORT set, a bare name means the installed app, never a folder of that name.
    installed_only = bool(os.environ.get(SERVE_REPORT_ENV, "").strip())
    if not looks_like_path and (installed_only or not (candidate / "main.py").is_file()):
        installed_candidate = (apps_root() / raw).resolve()
        if (installed_candidate / "main.py").is_file():
            candidate = installed_candidate
            installed_name = raw
        elif installed_only:
            candidate = installed_candidate
    elif candidate.parent == apps_root().resolve():
        installed_name = candidate.name
    main_py = candidate / "main.py"
    if not main_py.is_file():
        tried = ui.path(main_py)
        if installed_candidate is not None and not (installed_candidate / "main.py").is_file():
            tried += f" or {ui.path(installed_candidate / 'main.py')}"
        raise ui.fail(
            f"no app found ({tried} doesn't exist). Pass a folder with main.py and robot.yaml, "
            "or the name of an installed app"
        )
    return _AppToStart(candidate, installed_name, installed_only)


# Set on the re-run in the app's own environment, so that run never re-runs itself.
IN_APP_ENV = "MONOROBOT_IN_APP_ENV"
# A ROS 2 shell sets these, and some conda setups.
SHELL_SETUP_VARS = ("PYTHONPATH", "LD_LIBRARY_PATH")
SHELL_SETUP_LINE = (
    "A ROS 2 or conda setup is active in this shell. If the app fails to import, run it from a new terminal "
    "without it."
)


def _app_robots(project: Path, config: AppConfig) -> list[str]:
    import tomllib

    from monorobot.packaging.manifest import MANIFEST_FILENAME, Manifest, ManifestError

    manifest = project / MANIFEST_FILENAME
    if manifest.is_file():
        try:
            robots = list(Manifest.load(manifest).compat.robots)
        except (ManifestError, OSError, ValueError):
            robots = []
        if robots:
            return robots
    robots = [config.robot.type]
    try:
        tool = tomllib.loads((project / "pyproject.toml").read_text(encoding="utf-8")).get("tool", {})
        more = tool.get("monorobot", {}).get("robots") if isinstance(tool, dict) else None
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError, AttributeError):
        more = None
    for slug in more if isinstance(more, list) else []:
        if isinstance(slug, str) and slug not in robots:
            robots.append(slug)
    return robots


def _settings_lines(
    config: AppConfig, effective: AppConfig, settings: RunSettings, binding: Path | None,
    left_out_why: Mapping[str, str] | None = None,
) -> list[str]:
    lines: list[str] = []
    main, wanted = config.robot, effective.robot
    if wanted.type != main.type:
        lines.append(f"Running it on {wanted.type} (robot.yaml names {main.type})")
    pairs: list[tuple[str | None, str, str]] = [(None, main.type, wanted.type)]
    kept = {peer.name: peer for peer in effective.also_uses}
    for ours in config.also_uses:
        theirs = kept.get(ours.name)
        if theirs is None:
            why = (left_out_why or {}).get(ours.name)
            lines.append(f"Leaving out its {ours.name}: {why}. The app runs without it" if why
                         else f"Leaving out its {ours.name}: this run has none")
            continue
        pairs.append((theirs.name, ours.type, theirs.type))
    for role, before, after in pairs:
        if role is not None and after != before:
            lines.append(f"Running its {role} on {after} (robot.yaml names {before})")
        bound = settings.robots.get(after)
        if not bound:
            continue
        shown = ", ".join(f"{key}={_setting(value)}" for key, value in bound.items())
        whose = f"the {after} settings in {ui.path(binding)}" if binding else f"this machine's {after} settings"
        lines.append(f"Using {whose}{f' for its {role}' if role else ''}: {ui.clean(shown)}")
    return lines


def _port_problem(slug: str, port: object, name: str = "port") -> str | None:
    from monorobot.cli.init import PLACEHOLDER_PORTS
    from monorobot.detect.types import needs_port

    if isinstance(port, str) and port in PLACEHOLDER_PORTS.values():
        return f"{slug}'s {name} is still the new app's placeholder, {port}"
    if not needs_port(slug):
        return None
    if port is None or (isinstance(port, str) and not port.strip()):
        return f"{slug} has no {name} set, and none is ever guessed"
    if not isinstance(port, str):
        return f"{slug}'s {name} isn't a serial port's name (got {ui.clean(repr(port))})"
    if "<" in port or ">" in port:
        return f"{slug}'s {name} is still an example to fill in, {ui.clean(port)}"
    return None


def _first_port_problem(slug: str, kwargs: Mapping[str, Any]) -> tuple[str, str] | None:
    """A ``port`` that is not one of the type's ``device_kwargs`` is checked only for the new app's placeholder."""
    from monorobot.detect.types import device_kwargs, needs_port

    names = device_kwargs(slug) if needs_port(slug) else ()
    for name in names:
        why = _port_problem(slug, kwargs.get(name), name)
        if why is not None:
            return name, why
    if "port" in names:
        return None
    why = _placeholder_problem(slug, kwargs.get("port"))
    return None if why is None else ("port", why)


def _placeholder_problem(slug: str, port: object) -> str | None:
    from monorobot.cli.init import PLACEHOLDER_PORTS

    if isinstance(port, str) and port in PLACEHOLDER_PORTS.values():
        return f"{slug}'s port is still the new app's placeholder, {port}"
    return None


def _stray_port_words(robot: _RunRobot, why: str, yaml_path: Path, binding: Path | None) -> str:
    from monorobot.detect.types import device_kwargs
    from monorobot.sdk.bindings import bindings_path

    slug = robot.run.type
    where = yaml_path
    if _run_settings_chose(slug, "port", robot.run.kwargs, robot.yaml):
        where = binding if binding is not None else bindings_path()
    whose = "" if robot.name is None else f", its {robot.name}"
    names = " and ".join(device_kwargs(slug))
    return f"{ui.path(where)}{whose}: {why}. {slug} names its serial ports in {names}, not port: remove its port."


def _unset(value: object) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def _run_settings_chose(slug: str, setting: str, kwargs: Mapping[str, Any], ours: _YamlRobot | None) -> bool:
    """Whether the run's settings, not robot.yaml's entry ``ours``, decided ``setting``. None and blank are equal."""
    if ours is None or ours.type != slug:
        return True
    theirs, yaml = kwargs.get(setting), ours.kwargs.get(setting)
    if _unset(theirs) and _unset(yaml):
        return False
    return theirs != yaml


def _port_source_words(slug: str, kwargs: Mapping[str, Any], ours: _YamlRobot | None, binding: Path | None,
                       name: str = "port") -> str:
    yaml_port = ours.kwargs.get(name) if ours is not None and ours.type == slug else None
    whose = (f"this run's settings for {slug} in {ui.path(binding)}" if binding is not None
             else f"this computer's settings for {slug}")
    if binding is None and _port_problem(slug, yaml_port, name) is None:
        return f"{whose} replace robot.yaml's {name}, {ui.clean(str(yaml_port))}"
    return f"{whose} {f'name no {name}' if _unset(kwargs.get(name)) else f'set that {name}'}"


def _or_none(value: object) -> str:
    return ui.clean(str(value)) if isinstance(value, str) and value.strip() else "none"


@dataclasses.dataclass(frozen=True)
class _RunRobot:
    """A robot of this run. ``name`` is a peer's ``also_uses`` name, None for the app's robot."""

    name: str | None
    run: _YamlRobot
    yaml: _YamlRobot | None
    required: bool = True

    @property
    def role(self) -> str:
        return "its robot" if self.name is None else f"its {self.name}"


def _run_robots(config: AppConfig, effective: AppConfig) -> list[_RunRobot]:
    ours = {peer.name: peer for peer in config.also_uses}
    return [
        _RunRobot(None, effective.robot, config.robot),
        *(_RunRobot(peer.name, peer, ours.get(peer.name), peer.required) for peer in effective.also_uses),
    ]


def _check_ports(
    config: AppConfig, effective: AppConfig, settings: RunSettings, yaml_path: Path, binding: Path | None,
) -> tuple[RunSettings, dict[str, str]]:
    """Refuse a run whose robot has no port, or where two settings name one port or CAN channel.

    A ``required: false`` peer with no port is left out instead, and returned in ``left_out`` with why.
    A port is never guessed: the first USB serial port may be another device.
    """
    robots = _run_robots(config, effective)
    left = _peers_left_out(robots, yaml_path, binding)
    if left:
        settings = dataclasses.replace(settings, left_out=settings.left_out | frozenset(left))
    _refuse_shared_devices([robot for robot in robots if robot.name not in left], yaml_path, binding)
    return settings, left


def _peers_left_out(robots: list[_RunRobot], yaml_path: Path, binding: Path | None) -> dict[str, str]:
    from monorobot.detect.types import device_kwargs, needs_port

    left: dict[str, str] = {}
    for robot in robots:
        slug, kwargs = robot.run.type, robot.run.kwargs
        problem = _first_port_problem(slug, kwargs)
        if problem is None:
            continue
        name, why = problem
        if needs_port(slug) and name not in device_kwargs(slug):
            raise ui.fail(_stray_port_words(robot, why, yaml_path, binding), code=2)
        if robot.name is None or robot.required:
            raise ui.fail(_unset_port_words(robot, why, yaml_path, binding, name), code=2)
        if not _run_settings_chose(slug, name, kwargs, robot.yaml):
            left[robot.name] = why
        elif binding is not None:
            left[robot.name] = f"{why} ({_port_source_words(slug, kwargs, robot.yaml, binding, name)})"
        else:
            left[robot.name] = (f"{why} ({_port_source_words(slug, kwargs, robot.yaml, None, name)}; "
                                f"`monorobot robot unbind {slug} {name}` uses robot.yaml's again)")
    return left


def _refuse_shared_devices(robots: list[_RunRobot], yaml_path: Path, binding: Path | None) -> None:
    seen: dict[tuple[str, str], tuple[_RunRobot, str]] = {}
    for robot in robots:
        for what, device, setting in _device_keys(robot.run.type, robot.run.kwargs):
            key = (what, device)
            if key not in seen:
                seen[key] = (robot, setting)
                continue
            first = seen[key]
            if first[0] is robot:
                raise ui.fail(_one_robot_twice_words(robot, first[1], setting, what, device, yaml_path, binding),
                              code=2)
            raise ui.fail(_two_robots_words([first, (robot, setting)], what, device, yaml_path, binding), code=2)


def _setting_words(robot: _RunRobot, setting: str) -> str:
    from monorobot.detect.types import device_kwargs

    return robot.role if len(device_kwargs(robot.run.type)) < 2 else f"{robot.role}'s {setting}"


def _rebind_words(decided: list[tuple[_RunRobot, str]], what: str) -> tuple[str, str]:
    example = "'<interface>'" if what == "CAN channel" else _port_example(decided[-1][0].run.type)[0]
    binds = " or ".join(f"`monorobot robot bind {r.run.type} --kwarg {s}={example}`" for r, s in decided)
    unbinds = " and ".join(f"`monorobot robot unbind {r.run.type} {s}`" for r, s in decided)
    return binds, unbinds


def _yaml_says(decided: list[tuple[_RunRobot, str]]) -> str:
    return ", ".join(
        f"{_or_none(r.yaml.kwargs.get(s) if r.yaml is not None else None)} for {_setting_words(r, s)}"
        for r, s in decided
    )


def _two_robots_words(pair: list[tuple[_RunRobot, str]], what: str, device: str, yaml_path: Path,
                      binding: Path | None) -> str:
    from monorobot.sdk.bindings import bindings_path

    both = " and ".join(f"{r.role} ({r.run.type})" for r, _ in pair)
    decided = [(r, s) for r, s in pair if _run_settings_chose(r.run.type, s, r.run.kwargs, r.yaml)]
    if not decided:
        return f"{ui.path(yaml_path)}: {both} both name the {what} {device}. Give each robot its own {what}."
    types = " and ".join(r.run.type for r, _ in decided)
    if binding is not None:
        return (f"{ui.path(binding)}: {both} both name the {what} {device}, set by this run's settings for "
                f"{types}. Give each robot its own {what} there.")
    binds, unbinds = _rebind_words(decided, what)
    return (f"{ui.path(bindings_path())}: {both} both name the {what} {device}, set by this computer's settings "
            f"for {types} (robot.yaml names {_yaml_says(decided)}). Bind the right one with {binds}, or use "
            f"robot.yaml's again with {unbinds}.")


def _one_robot_twice_words(robot: _RunRobot, first: str, second: str, what: str, device: str, yaml_path: Path,
                           binding: Path | None) -> str:
    from monorobot.sdk.bindings import bindings_path

    said = (f"{robot.role} ({robot.run.type}) names the {what} {device} twice, as {first} and {second}. Its "
            f"{first} and {second} must each name their own {what}")
    pair = [(robot, first), (robot, second)]
    decided = [(r, s) for r, s in pair if _run_settings_chose(r.run.type, s, r.run.kwargs, r.yaml)]
    if not decided:
        return f"{ui.path(yaml_path)}: {said}."
    if binding is not None:
        return f"{ui.path(binding)}: {said}, set by this run's settings for {robot.run.type}. Change one there."
    binds, unbinds = _rebind_words(decided, what)
    return (f"{ui.path(bindings_path())}: {said}, set by this computer's settings for {robot.run.type} "
            f"(robot.yaml names {_yaml_says(decided)}). Bind the right one with {binds}, or use robot.yaml's "
            f"again with {unbinds}.")


def _device_keys(slug: str, kwargs: Mapping[str, Any]) -> list[tuple[str, str, str]]:
    """One ``(what, device, setting)`` per set device setting of a USB or CAN type.

    macOS's ``/dev/tty.<name>`` and ``/dev/cu.<name>`` are one device, and a ``/dev/serial/by-id/`` link is the
    device it points to."""
    from monorobot.detect.types import robot_type

    rt = robot_type(slug)
    if rt is None or rt.connect not in ("usb", "can"):
        return []
    keys: list[tuple[str, str, str]] = []
    for setting in rt.device_kwargs:
        value = kwargs.get(setting)
        if not isinstance(value, str) or not value.strip():
            continue
        if rt.connect == "can":
            keys.append(("CAN channel", value.strip(), setting))
            continue
        device = os.path.realpath(value.strip())
        if device.startswith("/dev/tty."):
            device = "/dev/cu." + device[len("/dev/tty."):]
        keys.append(("port", device, setting))
    return keys


def _unset_port_words(robot: _RunRobot, why: str, yaml_path: Path, binding: Path | None,
                      setting: str = "port") -> str:
    from monorobot.sdk.bindings import bindings_path

    slug, name, ours, kwargs = robot.run.type, robot.name, robot.yaml, robot.run.kwargs
    example, listing = _port_example(slug)
    whose = "" if name is None else f", its {name}"
    replaced = _run_settings_chose(slug, setting, kwargs, ours)
    if binding is None:
        bind = f"`monorobot robot bind {slug} --kwarg {setting}={example}` (every app on this computer)"
    else:
        bind = f"in {ui.path(binding)} for this run (`robots:`, `{slug}:`, `kwargs: {{{setting}: {example}}}`)"
    if replaced and binding is not None:
        did = f"name no {setting}" if _unset(kwargs.get(setting)) else f"set that {setting}"
        return (
            f"{ui.path(binding)}{whose}: {why}. This run's settings for {slug} {did}. Name its {setting} there "
            f"(`robots:`, `{slug}:`, `kwargs: {{{setting}: {example}}}`). {listing}"
        )
    if replaced:
        theirs = _port_source_words(slug, kwargs, ours, None, setting)
        return (
            f"{ui.path(bindings_path())}{whose}: {why}. {theirs[0].upper()}{theirs[1:]}. Bind the right one with "
            f"`monorobot robot bind {slug} --kwarg {setting}={example}`, or use robot.yaml's again with "
            f"`monorobot robot unbind {slug} {setting}`. {listing}"
        )
    if name is None:
        return (
            f"{ui.path(yaml_path)}: {why}. Set your robot's {setting} with `monorobot robot set {slug} --kwarg "
            f"{setting}={example}` (in this app), or {bind}. {listing}"
        )
    return (
        f"{ui.path(yaml_path)}{whose}: {why}. Set its {setting} in robot.yaml, in the `also_uses` entry named {name} "
        f"(`kwargs: {{{setting}: {example}}}`), or {'with ' if binding is None else ''}{bind}. {listing}"
    )


def _port_example(slug: str) -> tuple[str, str]:
    """An example port in this OS's shape, and what lists the ports.

    On macOS an SO-101 board is a ``usbmodem`` port and an FTDI cable a ``usbserial`` one. On Linux
    ``/dev/ttyACM0`` is whichever device was plugged in first. A ``<part>`` example is quoted for the shell.
    """
    from monorobot.detect.types import robot_type

    rt = robot_type(slug)
    arm_board = rt is None or rt.family == "hf_so101"
    if sys.platform == "darwin":
        if arm_board:
            return "/dev/tty.usbmodem123", "`ls /dev/cu.usbmodem*` lists the arms."
        return "'/dev/cu.usbserial-<id>'", "`ls /dev/cu.usbserial*` lists the USB serial cables."
    if arm_board:
        return ("'/dev/serial/by-id/usb-1a86_USB_Single_Serial_<serial>-if00'",
                "`ls -l /dev/serial/by-id/` lists the arms.")
    return ("'/dev/serial/by-id/usb-FTDI_<cable>-if00-port0'",
            "`ls -l /dev/serial/by-id/` lists the USB serial ports.")


def _shell_setup_active() -> bool:
    """Whether the shell set ``PYTHONPATH`` or ``LD_LIBRARY_PATH``, as ROS 2's ``setup.bash`` does.

    A package built for another Python (ROS 2 Humble's 3.10) can then shadow the app's own. Folders inside this
    Python's environment do not count: OpenCV's loader adds its own to ``LD_LIBRARY_PATH`` on import.
    """
    if not sys.platform.startswith("linux"):
        return False
    own = {os.path.realpath(sys.prefix), os.path.realpath(sys.base_prefix)}
    for name in SHELL_SETUP_VARS:
        for entry in os.environ.get(name, "").split(os.pathsep):
            path = os.path.realpath(entry) if entry.strip() else ""
            if path and not any(path == root or path.startswith(root + os.sep) for root in own):
                return True
    return False


def _terminal_api_keys(project: Path) -> None:
    """Fill each API key slot from the first of its providers' variables that is set.

    ``MONOROBOT_API_KEYS`` holds variable names only, so ``api_key()`` reads the right variable and the drivers
    get no key. Never refuses to start: ``api_key()`` says what is missing.
    """
    import json

    from monorobot import api_keys
    from monorobot.sdk.api_keys import protect

    try:
        slots = api_keys.slots_of_folder(project)
    except api_keys.ApiKeyError as exc:
        ui.warn(f"the app's API keys can't be read, so it gets none: {exc}")
        os.environ[api_keys.ENV_VAR] = "{}"
        return
    if not slots:
        # An app that declares no slot reads any variable: MONOROBOT_API_KEYS would hide that fallback.
        os.environ.pop(api_keys.ENV_VAR, None)
        return
    found: dict[str, dict[str, str]] = {}
    for slot in slots:
        for provider in slot.providers:
            name = slot.env_for(provider)
            value = os.environ.get(name, "").strip()
            if value:
                protect(value)
                found[slot.name] = {"provider": provider, "env": name}
                ui.step(f"key for {slot.name}: {name}")
                break
        else:
            if slot.required:
                names = list(dict.fromkeys(slot.variables))
                either = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " or " + names[-1]
                ui.warn(f"this app needs a key for {slot.name}: export {either}")
    os.environ[api_keys.ENV_VAR] = json.dumps(found)


def _run_in_app_env(name: str, project_path: str, binding: Path | None, *, watch_stdin: bool = False) -> None:
    """Replace this process with ``start`` in the installed app's env; return when already in it or it isn't ready.

    ``-P`` keeps a ``monorobot/`` folder in the current directory from shadowing the env's own engine.
    """
    from monorobot.packaging import envs

    if os.environ.get(IN_APP_ENV) == "1":
        return
    _prepare_robot_driver(name, binding)
    try:
        env = envs.env_status(name)
    except Exception as exc:  # noqa: BLE001 — the check never keeps an app from running
        logging.getLogger("monorobot.cli").debug("could not read the environment of %s: %s", name, exc)
        return
    if env.state != "ready" or env.path is None or env.python is None:
        what = "is out of date" if env.state == "stale" else "isn't set up"
        # `env`, never `install --force --env`: a reinstall would replace the copy of the previous version.
        ui.step(f"Its Python environment {what}. Run `monorobot env {name}` or open it in Robot App Store.")
        return
    if _same_folder(Path(sys.prefix), env.path):
        return
    ui.step(f"Using the app's own environment, {ui.path(env.path)}")
    _exec_start(env.python, project_path, binding, watch_stdin=watch_stdin)


def _prepare_robot_driver(name: str, binding: Path | None) -> None:
    """An installed app whose robots need different drivers gets the driver of the robot this start runs on the
    first time it starts there. Exits 1 when that fails; an app with no environment yet is left as it is."""
    from monorobot.cli.store import set_up_env
    from monorobot.packaging import envs
    from monorobot.packaging.install import installed_app
    from monorobot.sdk.bindings import load_run_settings

    try:
        found = installed_app(name)
        if found is None or found.manifest is None or envs.read_pointer(name).active is None:
            return
        robots = found.manifest.compat.robots
        wanted = robots[:1]
        if binding is not None and binding.expanduser().is_file():
            chosen = load_run_settings(binding.expanduser()).robot_type
            if chosen:
                wanted = [envs.app_type_of(chosen, robots) or chosen]
        adding = envs.robots_to_add(name, found.path, wanted)
    except Exception as exc:  # noqa: BLE001 - start itself says what is wrong with the app or its settings
        logging.getLogger("monorobot.cli").debug("could not tell which driver %s needs: %s", name, exc)
        return
    if not adding:
        return
    one = len(adding) == 1
    ui.step(f"First start on {envs.robot_names(adding)}: getting {'its driver' if one else 'their drivers'} ready")
    set_up_env(name, found.path, robots=tuple(adding))


def _run_in_folder_env(project: Path, binding: Path | None, *, watch_stdin: bool = False) -> None:
    """Replace this process with ``start`` in the folder's own env; return when there is none or already in it."""
    from monorobot.cli.folder_env import folder_env_python

    if os.environ.get(IN_APP_ENV) == "1":
        return
    python = folder_env_python(project)
    if python is None or _same_folder(Path(sys.prefix), python.parent.parent):
        return
    _exec_start(python, str(project), binding, watch_stdin=watch_stdin)


def _exec_start(python_path: Path, project_path: str, binding: Path | None, *, watch_stdin: bool) -> None:
    """Replace this process with ``start`` run by ``python_path``. Returns when that Python can't be run."""
    python = str(python_path)
    argv = [python, "-P", "-m", "monorobot", "start", project_path]
    if binding is not None:
        argv += ["--binding", str(binding.expanduser().resolve())]
    if watch_stdin:
        argv.append("--watch-stdin")
    sys.stdout.flush()
    sys.stderr.flush()
    os.environ[IN_APP_ENV] = "1"
    try:
        os.execv(python, argv)
    except OSError as exc:
        os.environ.pop(IN_APP_ENV, None)
        ui.warn(f"could not use the app's own environment ({exc}), so it runs with this Python")


def _same_folder(a: Path, b: Path) -> bool:
    try:
        return a.resolve() == b.resolve()
    except OSError:
        return False


def _say_process_error(exc: BaseException) -> None:
    lines = str(exc).splitlines()
    hint = _extract_start_hint(str(exc))
    typer.echo("", err=True)
    ui.error(lines[0] if lines else type(exc).__name__)
    if hint:
        ui.say(f"Likely cause: {hint}", err=True)
    else:
        for line in lines[1:]:
            ui.say(line, err=True)


@contextlib.contextmanager
def _marked_running(name: str | None) -> Iterator[None]:
    from monorobot.packaging.install import InstallError, app_running

    with contextlib.ExitStack() as stack:
        if name is not None:
            try:
                stack.enter_context(app_running(name))
            except InstallError as exc:
                raise ui.fail(str(exc)) from None
        yield


def _setting(value: object) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, default=str)


@contextlib.contextmanager
def _in_app_folder(project: Path) -> Iterator[None]:
    """Run an app the way `python main.py` runs from its folder: relative paths and imports resolve inside the app."""
    try:
        previous: Path | None = Path.cwd()
    except FileNotFoundError:
        previous = None
    sys.path.insert(0, str(project))
    os.chdir(project)
    try:
        yield
    finally:
        if previous is not None:
            os.chdir(previous)
        if str(project) in sys.path:
            sys.path.remove(str(project))


def _app_module_name(project: Path) -> str:
    """Never ``"__main__"``, so the app's ``if __name__ == "__main__":`` block stays off."""
    slug = re.sub(r"[^\w-]", "_", project.name) or "app"
    return f"_monorobot_app.{slug}"


@contextlib.contextmanager
def _imported(spec: importlib.machinery.ModuleSpec) -> Iterator[ModuleType]:
    """Import main.py and list it in sys.modules while the app runs.

    Without it a @dataclass under ``from __future__ import annotations`` fails. pickle imports a class's module by
    its full dotted name, so the empty parent package is listed too.
    """
    package = spec.name.rpartition(".")[0]
    added: dict[str, ModuleType] = {}
    if package and package not in sys.modules:
        added[package] = importlib.util.module_from_spec(
            importlib.util.spec_from_loader(package, None, is_package=True)  # type: ignore[arg-type]
        )
    module = importlib.util.module_from_spec(spec)
    added[spec.name] = module
    sys.modules.update(added)
    try:
        spec.loader.exec_module(module)  # type: ignore[union-attr]
        yield module
    finally:
        for name, listed in added.items():
            if sys.modules.get(name) is listed:
                del sys.modules[name]


def _app_class(module: ModuleType, main_py: Path) -> type:
    from monorobot.sdk.app import App

    defined_here: list[type[App]] = []
    imported: list[type[App]] = []
    for _name, obj in inspect.getmembers(module, inspect.isclass):
        if not issubclass(obj, App) or obj is App:
            continue
        (defined_here if obj.__module__ == module.__name__ else imported).append(obj)

    if len(defined_here) > 1:
        names = ", ".join(cls.__name__ for cls in defined_here)
        raise ui.fail(
            f"{ui.path(main_py)} defines multiple App subclasses ({names}), so it is unclear which to run. "
            "Keep just one",
            code=2,
        )
    if defined_here:
        return defined_here[0]
    if imported:
        return imported[0]
    raise ui.fail(f"no App subclass found in {ui.path(main_py)}", code=2)

_BOX_CHARS = set("╭╮╰╯│─═║╔╗╚╝┌┐└┘├┤┬┴┼")
# Fits every hint in monorobot/install_hints.py whole.
_HINT_LIMIT = 500
# The subprocesses' log format: "2026-10-08 07:27:22,069 ERROR some.logger: message".
_LOG_LINE = re.compile(r"^\d{4}-\d{2}-\d{2}[ T][\d:,.]+\s+(DEBUG|INFO|WARNING|ERROR|CRITICAL)\s+\S+?:\s*(.*)$")


def _extract_start_hint(message: str) -> str | None:
    """The last ERROR log line of a supervisor error, else its last line that is not a frame or INFO/DEBUG.

    Rich draws tracebacks inside a ``│…│`` frame, peeled off each line."""
    errors: list[str] = []
    interesting: list[str] = []
    for raw in message.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("│"):
            line = line[1:].strip()
        if line.endswith("│"):
            line = line[:-1].strip()
        if not line:
            continue
        if all(ch in _BOX_CHARS or ch == " " for ch in line):
            continue
        if line.startswith(("File ", "Traceback", "During handling", "The above")):
            continue
        logged = _LOG_LINE.match(line)
        if logged:
            level, text = logged.groups()
            if level in ("ERROR", "CRITICAL"):
                errors.append(text)
            elif level == "WARNING":
                interesting.append(text)
            continue
        interesting.append(line)
    found = errors or interesting
    if not found:
        return None
    line = found[-1]
    if len(line) <= _HINT_LIMIT:
        return line
    cut = line[:_HINT_LIMIT].rsplit(" ", 1)[0] if " " in line[:_HINT_LIMIT] else line[:_HINT_LIMIT]
    return cut.rstrip(" .,;:") + "..."


def hal_status(
    robot: str = typer.Option(..., "--robot", "-r", help="Robot name"),
) -> None:
    """Ping a running HALServer, then print its telemetry for 3 seconds."""
    from monorobot.hal.protocol import Command, Response
    from monorobot.hal.registry import get_ports

    cmd_port, tel_port = get_ports(robot)

    ctx = zmq.Context()
    sock = ctx.socket(zmq.REQ)
    sock.setsockopt(zmq.RCVTIMEO, 3000)
    sock.setsockopt(zmq.LINGER, 0)
    sock.connect(f"tcp://127.0.0.1:{cmd_port}")

    ui.step(f"Pinging the {robot} HALServer on port {cmd_port}")

    cmd = Command(method="get_state")
    sock.send_json(cmd.model_dump())

    try:
        raw = sock.recv_json()
        resp = Response(**raw)
        if resp.success:
            ui.success(f"Connected. State: {resp.result}")
        else:
            ui.error(str(resp.error))
    except zmq.error.Again:
        ui.error(f"no response, is a HALServer running for {robot}?")
    finally:
        sock.close()
        ctx.term()

    ui.blank()
    ui.step(f"Listening for telemetry on port {tel_port} for 3 seconds")
    sub_ctx = zmq.Context()
    sub = sub_ctx.socket(zmq.SUB)
    sub.setsockopt_string(zmq.SUBSCRIBE, "")
    sub.setsockopt(zmq.RCVTIMEO, 1000)
    sub.connect(f"tcp://127.0.0.1:{tel_port}")

    end = time.time() + 3.0
    count = 0
    while time.time() < end:
        try:
            raw = sub.recv_json()
            ui.say(f"  joints {raw.get('joints', [])[:4]}  moving {raw.get('is_moving')}")
            count += 1
        except zmq.error.Again:
            continue

    ui.say(f"Received {count} telemetry frames.")
    sub.close()
    sub_ctx.term()


from monorobot.cli import build as _build_cmd  # noqa: E402
from monorobot.cli import device as _device_cmd  # noqa: E402
from monorobot.cli import folder_env as _folder_env_cmd  # noqa: E402
from monorobot.cli import init as _init_cmd  # noqa: E402
from monorobot.cli import install as _install_cmd  # noqa: E402
from monorobot.cli import login as _login_cmd  # noqa: E402
from monorobot.cli import module as _module_cmd  # noqa: E402
from monorobot.cli import org as _org_cmd  # noqa: E402
from monorobot.cli import remix as _remix_cmd  # noqa: E402
from monorobot.cli import robot as _robot_cmd  # noqa: E402
from monorobot.cli import serve as _serve_cmd  # noqa: E402
from monorobot.cli import store as _store_cmd  # noqa: E402

_init_cmd.register(app)
app.command("start", short_help="Run an app.")(start)
_folder_env_cmd.register(app)
_robot_cmd.register(app)
_device_cmd.register(app)
_module_cmd.register(app)
_build_cmd.register(app)
_install_cmd.register(app)
_remix_cmd.register(app)
_login_cmd.register(app)
_store_cmd.register(app)
_org_cmd.register(app)
_serve_cmd.register(app)
app.command(hidden=True)(run)
app.command(name="hal-status", hidden=True)(hal_status)

"""``monorobot robot``: list adapters, inspect one, probe a serial port, set the robot in robot.yaml, bind this
machine's settings."""

from __future__ import annotations

import dataclasses
import inspect
import json
import keyword
import typing
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

import typer
from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap
from ruamel.yaml.error import YAMLError

from monorobot.cli import ui
from monorobot.cli._project import atomic_dump_yaml, find_project_root, flow_style, round_trip_yaml, safe_load_yaml
from monorobot.sdk.bindings import BindingError, bind, binding_for, bindings_path, load_bindings, unbind
from monorobot.words import port_example

if TYPE_CHECKING:
    from monorobot.detect.so101 import ProbeResult


def _coerce(value: str) -> Any:
    y = YAML(typ="safe")
    try:
        return y.load(value)
    except YAMLError:
        return value

def _capability_items(caps: Any) -> list[tuple[str, Any]]:
    if caps is None:
        return []
    if isinstance(caps, Mapping):
        return list(caps.items())
    if dataclasses.is_dataclass(caps) and not isinstance(caps, type):
        return [(f.name, getattr(caps, f.name)) for f in dataclasses.fields(caps)]
    return []

def _settings(cls: type) -> list[tuple[str, Any]]:
    found: dict[str, Any] = {}
    for klass in cls.__mro__:
        init = klass.__dict__.get("__init__")
        if init is None:
            continue
        try:
            params = inspect.signature(init).parameters.values()
        except (TypeError, ValueError):
            break
        forwards = False
        for param in params:
            if param.kind is param.VAR_KEYWORD:
                forwards = True
            elif param.name != "self" and param.kind is not param.VAR_POSITIONAL:
                found.setdefault(param.name, param.default)
        if not forwards:
            break
    return list(found.items())


def _choices(cls: type) -> dict[str, tuple[Any, ...]]:
    found: dict[str, tuple[Any, ...]] = {}
    for klass in cls.__mro__:
        init = klass.__dict__.get("__init__")
        if init is None:
            continue
        try:
            hints = typing.get_type_hints(init)
        except Exception:  # noqa: BLE001 - an annotation that doesn't resolve just shows no choices
            continue
        for name, hint in hints.items():
            if typing.get_origin(hint) is typing.Literal:
                found.setdefault(name, typing.get_args(hint))
    return found


def _replace_settings(block: Any, new: dict[str, Any]) -> list[str]:
    """Swap ``block["kwargs"]`` for ``new``, keeping comments, and return the names removed.

    ruamel stores the lines that follow a mapping on its last entry, so they move before that entry is deleted.
    An empty block mapping is not valid YAML, so an emptied map is written as ``{}``.
    """
    settings = block["kwargs"]
    if not isinstance(settings, CommentedMap) or settings.merge:
        # `<<: *alias` keys can't be removed one by one: start from a fresh map.
        removed = [str(k) for k in settings if k not in new]
        block["kwargs"] = CommentedMap(new)
        if not new:
            block["kwargs"].fa.set_flow_style()
        return removed
    old = [k for k in settings if k not in new]
    keys = list(settings)
    tail = None
    if keys and keys[-1] in old:
        entry = settings.ca.items.get(keys[-1])
        tail = entry[2] if entry else None
    for k in old:
        del settings[k]
    for k, v in new.items():
        settings[k] = v
    if not settings:
        settings.fa.set_flow_style()
    if tail is not None:
        if settings:
            _keep_trailing(tail, settings, list(settings)[-1])
        else:
            _keep_trailing(tail, block, "kwargs")
    return [str(k) for k in old]


def _keep_trailing(token: Any, owner: CommentedMap, key: Any) -> None:
    rest = token.value.split("\n", 1)[1] if "\n" in token.value else ""
    if not rest.strip():
        return
    entry = owner.ca.items.setdefault(key, [None, None, None, None])
    if entry[2] is None:
        token.value = "\n" + rest
        entry[2] = token
    else:
        entry[2].value = entry[2].value.rstrip("\n") + "\n" + rest


def _parse_kwargs(items: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for item in items:
        if "=" not in item:
            raise typer.BadParameter(f"--kwarg must be key=value (got {item!r})")
        key, _, val = item.partition("=")
        key, val = key.strip(), val.strip()
        if not key.isidentifier() or keyword.iskeyword(key):
            raise typer.BadParameter(f"kwarg key {key!r} is not a valid python identifier")
        if val == "":
            raise typer.BadParameter(
                f"kwarg {key!r} has empty value — pass an explicit value "
                "(e.g. `--kwarg port=none` writes the string 'none', "
                "or `--kwarg port=null` writes YAML null)"
            )
        out[key] = flow_style(_coerce(val))
    return out

def register(app: typer.Typer) -> None:
    robot_app = typer.Typer(
        name="robot",
        help="List robots, probe a serial port, choose the one your app uses, and bind this machine's robot settings.",
        no_args_is_help=True,
    )

    @robot_app.command("list")
    def list_cmd() -> None:
        """List every robot you can use in robot.yaml."""
        from monorobot.detect.types import robot_type
        from monorobot.hal.registry import list_robots
        from monorobot.robot_types import PREVIEW_LINE
        from monorobot.robot_types._schema import SIMULATED_LINE

        ui.heading("Robots")
        for name in sorted(list_robots()):
            rt = robot_type(name)
            line = None
            if rt is not None and rt.preview:
                line = PREVIEW_LINE
            elif rt is not None and rt.simulated:
                line = SIMULATED_LINE
            ui.say(f"  {name}  ({line})" if line else f"  {name}")
        ui.blank()
        ui.say("Use one with `monorobot robot set <robot>`. See its settings with `monorobot robot info <robot>`.")

    @robot_app.command("info")
    def info_cmd(
        slug: str = typer.Argument(..., help="Robot slug (see `monorobot robot list`)"),
    ) -> None:
        """Show a robot's capabilities and settings."""
        from monorobot.hal.registry import get_adapter_class, list_robots

        if slug not in list_robots():
            raise ui.fail(f"unknown robot {slug}, see `monorobot robot list`")

        try:
            cls = get_adapter_class(slug)
        except Exception as exc:  # noqa: BLE001
            # A missing or broken optional SDK raises ImportError, AttributeError, RuntimeError or OSError.
            raise ui.fail(f"could not load the driver for {slug}: {exc}", code=2) from exc

        from monorobot.detect.types import robot_type
        from monorobot.robot_types import PREVIEW_LINE

        ui.heading(slug)
        rows = [("class", f"{cls.__module__}:{cls.__qualname__}")]
        rt = robot_type(slug)
        if rt is not None and rt.preview:
            rows += [("status", PREVIEW_LINE), ("tested against", rt.tested_against or ""),
                     ("limits from", rt.limits_source or "")]
        if rt is not None and rt.simulated:
            from monorobot.robot_types._schema import SIMULATED_LINE

            rows += [("status", SIMULATED_LINE), ("stands in for", rt.stands_in_for or "")]
        ui.fields(rows)
        cap_items = _capability_items(getattr(cls, "CAPABILITIES", None))
        if cap_items:
            ui.blank()
            ui.heading("Capabilities")
            ui.fields([(str(key), str(value)) for key, value in cap_items])
        settings = _settings(cls)
        if settings:
            choices = _choices(cls)
            ui.blank()
            ui.heading("Settings (pass with --kwarg name=value)")
            ui.fields([
                (
                    name,
                    ("required" if default is inspect.Parameter.empty else repr(default))
                    + (f" (one of {', '.join(map(repr, choices[name]))})" if name in choices else ""),
                )
                for name, default in settings
            ])

    @robot_app.command("probe")
    def probe_cmd(
        port: str = typer.Argument(..., help=f"Serial port, e.g. {port_example('/dev/cu.usbmodem5B3D0502141')}"),
        robot_type: str | None = typer.Option(
            None, "--type", help="The robot type you expect (see `monorobot robot list`); default: an SO-101 arm",
        ),
    ) -> None:
        """Ask the motors on a serial port which robot they are.

        Reads only. Nothing moves and torque is not changed.

        Opens the port with DTR and RTS low, sends Feetech PING and READ
        packets to motors 1 to 6, and prints what each one says: model,
        supply voltage, P coefficient, torque, position and temperature.
        Then it says whether this is an SO-101 follower or leader, and why.

        Example:

        \b
            monorobot robot probe /dev/cu.usbmodem5B3D0502141
            monorobot robot probe '/dev/serial/by-id/usb-1a86_USB_Single_Serial_<serial>-if00'      (Linux)
        """
        from monorobot.detect import so101
        from monorobot.detect.access import access_fix, fix_words
        from monorobot.detect.serial_open import SIM_ONLY, PortBusy, PortDenied, PortError
        from monorobot.detect.types import ROBOT_TYPES
        from monorobot.switches import SIM_ONLY_ENV

        ui.say("Reads only. Nothing moves and torque is not changed.")
        if robot_type is not None and robot_type not in ROBOT_TYPES:
            raise ui.fail(f"unknown robot type {ui.clean(robot_type)}, see `monorobot robot list`", code=2)
        if robot_type is not None and not so101.has_probe(robot_type):
            ui.say(f"{ROBOT_TYPES[robot_type].name} has no probe, so nothing was read from {ui.clean(port)}.")
            ui.say("Add it by hand: its type is enough.")
            return
        try:
            result = so101.probe(port, type=robot_type)
        except PortBusy as exc:
            if str(exc) == SIM_ONLY:
                raise ui.fail(f"{SIM_ONLY_ENV}=1 is set, so no serial port is opened") from None
            raise ui.fail(f"{ui.clean(str(exc))} Quit it, then try again") from None
        except PortDenied:
            words = fix_words(access_fix(port))
            raise ui.fail(f"Your account isn't allowed to use {ui.clean(port)}. {words}") from None
        except PortError as exc:
            raise ui.fail(ui.clean(str(exc))) from None
        ui.blank()
        ui.heading(f"Motors 1 to 6 on {ui.clean(port)}")
        _print_probe(result, robot_type)
        if robot_type is not None and result.type is not None and result.type != robot_type:
            ui.warn(
                f"you expected an {ROBOT_TYPES[robot_type].name}, but the motors say "
                f"{ROBOT_TYPES[result.type].name}",
            )

    @robot_app.command("calibrate-session", hidden=True)
    def calibrate_session_cmd(
        robot_type: str = typer.Option(
            ..., "--type", help="hf_so101_follower, hf_so101_leader, hf_so100_follower or hf_so100_leader",
        ),
        port: str = typer.Option(..., "--port", help="The arm's serial port"),
        robot_id: str = typer.Option(..., "--robot-id", help="The arm's calibration id"),
    ) -> None:
        """Calibrate an SO-101 or SO-100 arm for serve's calibration job: commands on stdin, JSON lines on stdout.

        Serve starts this; people use the window's calibration screen. It turns the
        arm's torque off and never on.
        """
        import logging

        from monorobot.hal.adapters.hf_so101.calibrate import main as calibrate_main

        logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
        raise typer.Exit(calibrate_main(robot_type, port, robot_id))

    @robot_app.command("park")
    def park_cmd(
        robot_type: str = typer.Argument(
            ..., help="The arm's robot type: one whose type has a Lower (for a two-arm set, each arm's own type)",
        ),
        port: str | None = typer.Option(None, "--port", help="The arm's serial port (none for a simulated arm)"),
        robot_id: str = typer.Option(
            ..., "--robot-id", help="The arm's id: its calibration id, or a simulated arm's id",
        ),
        rest_pose: str | None = typer.Option(
            None, "--rest-pose", help="The rest pose, five joints in degrees: 0,-98,94,-94,0 (default: the driver's)",
        ),
        kwarg: list[str] = typer.Option(
            [], "--kwarg", "-k",
            help="Another driver setting as key=value (repeatable), parsed like `monorobot robot set`.",
        ),
        json_out: bool = typer.Option(False, "--json", help="Print events as JSON lines on stdout, for serve."),
    ) -> None:
        """Lower a holding arm to its rest pose, for any arm whose type has a Lower.

        An SO-101 family arm is taken over as it holds, so it does not drop,
        folded slowly (30 degrees a second or slower) and released; any other
        arm with a Lower is moved slowly to rest by its own driver, which then
        turns its motors off or leaves its controller holding it there.
        Ctrl+C, or closing stdin, stops it where it is, holding. Exit code 0
        once it is lowered, 70 when stopped, 1 when it could not be lowered.

        A two-arm set (hf_so101_bimanual) is lowered one arm at a time: park
        each arm as hf_so101_follower with its own --port and its own
        calibration id as --robot-id, or lower the set from the app.

        Example:

        \b
            monorobot robot park hf_so101_follower --port /dev/cu.usbmodem5B3D0502141 --robot-id my_arm
            monorobot robot park hf_so101_follower --robot-id my_arm \\
                --port '/dev/serial/by-id/usb-1a86_USB_Single_Serial_<serial>-if00'      (Linux)
        """
        import logging

        from monorobot.hal.adapters.hf_so101.calibrate import line_writer, protocol_stream
        from monorobot.hal.park import park

        pose: list[float] | None = None
        if rest_pose is not None:
            try:
                pose = [float(part) for part in rest_pose.split(",")]
            except ValueError:
                raise ui.fail(f"--rest-pose must be numbers of degrees separated by commas, not {ui.clean(rest_pose)}",
                              code=2) from None
        settings = _parse_kwargs(kwarg)

        logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
        emit = line_writer(protocol_stream()) if json_out else _park_printer(robot_type, robot_id)
        code = park(robot_type, robot_id=robot_id, port=port, rest_pose_deg=pose, kwargs=settings, emit=emit)
        raise typer.Exit(code)

    @robot_app.command("lower")
    def lower_cmd(
        robot_type: str = typer.Argument(..., help="The robot type whose driver holds the arm"),
        pid: int | None = typer.Option(None, "--pid", help="The holding driver's process, when more than one holds"),
    ) -> None:
        """Lower an arm its driver holds after a Stop to its rest pose, then turn its motors off.

        For a robot whose hold lasts only while its driver runs: after a Stop
        the app ends but its driver keeps holding. Ctrl+C stops the lower and
        the arm holds where it stopped. Exit code 0 once it is at rest, 70 when
        stopped, 1 when no driver holds, it could not be lowered, it refused
        or it did not answer, 2 when more than one holds and --pid is missing.

        Example:

        \b
            monorobot robot lower <robot_type>
        """
        import threading

        from monorobot.hal.hold import (
            HELD_LOWER_TIMEOUT_S,
            HOLD_WORDS,
            DriverNotAnswered,
            hold_log_path,
            pid_alive,
        )
        from monorobot.hal.park import EXIT_STOPPED

        driver = _held_driver_or_exit(robot_type, pid)
        # True or False: the driver's answer; None: no answer; a RuntimeError: it refused.
        result: list[bool | RuntimeError | None] = []

        def lower() -> None:
            try:
                result.append(driver.lower(timeout_s=HELD_LOWER_TIMEOUT_S))
            except DriverNotAnswered:
                result.append(None)
            except RuntimeError as exc:
                result.append(exc)

        worker = threading.Thread(target=lower, daemon=True, name="robot-lower")
        ui.say("Lowering it to rest, slowly. Press Ctrl+C to stop it where it is.")
        worker.start()
        try:
            while worker.is_alive():
                worker.join(timeout=0.2)
        except KeyboardInterrupt:
            driver.stop()
            worker.join(timeout=5.0)
            driver.close()
            ui.warn(HOLD_WORDS["cli_stopped"])
            raise typer.Exit(EXIT_STOPPED) from None
        driver.close()
        outcome = result[0] if result else None
        if outcome is True:
            ui.success("At rest, motors off.")
            raise typer.Exit(0)
        if isinstance(outcome, RuntimeError):
            raise ui.fail(f"Its driver refused: {ui.clean(str(outcome))}", code=1)
        if outcome is None:
            # Not "it holds": a driver that ended mid-lower turned its motors off.
            if not pid_alive(driver.record.pid):
                raise ui.fail(HOLD_WORDS["lost"].format(robot=ui.clean(robot_type)), code=1)
            raise ui.fail("Its driver didn't answer. Support the arm.", code=1)
        raise ui.fail(HOLD_WORDS["cli_not_lowered"].format(log_path=hold_log_path(driver.record.pid)), code=1)

    @robot_app.command("release")
    def release_cmd(
        robot_type: str = typer.Argument(..., help="The robot type whose driver holds the arm"),
        pid: int | None = typer.Option(None, "--pid", help="The holding driver's process, when more than one holds"),
        yes: bool = typer.Option(False, "--yes", "-y", help="Release without asking (for scripts)"),
    ) -> None:
        """Turn off the motors of an arm its driver holds after a Stop. The arm drops: support it first.

        Exit code 0 once released, 1 when no driver holds, it did not answer
        or you said no, 2 when more than one holds and --pid is missing.

        Example:

        \b
            monorobot robot release <robot_type>
        """
        from monorobot.hal.hold import HOLD_WORDS, RELEASE_TIMEOUT_S, DriverNotAnswered

        driver = _held_driver_or_exit(robot_type, pid)
        try:
            if not ui.confirm(HOLD_WORDS["release_ask"], default=False, assume_yes=yes):
                raise ui.cancelled("The arm still holds.")
            try:
                driver.release(timeout_s=RELEASE_TIMEOUT_S)
            except DriverNotAnswered:
                raise ui.fail("Its driver didn't answer. Support the arm.", code=1) from None
            except RuntimeError as exc:
                raise ui.fail(f"Its driver refused: {ui.clean(str(exc))}", code=1) from None
        finally:
            driver.close()
        ui.success("Released: motors off.")

    @robot_app.command("set")
    def set_cmd(
        slug: str = typer.Argument(..., help="Robot slug to write into robot.yaml"),
        # None keeps the yaml's value, so a hand-written `isolate: false` isn't flipped back on every run.
        isolate: bool | None = typer.Option(
            None, "--isolate/--no-isolate",
            help=(
                "Run the adapter in its own subprocess "
                "(default: keep existing yaml value; true when the block is new)"
            ),
        ),
        kwarg: list[str] = typer.Option(
            [], "--kwarg", "-k",
            help="Adapter constructor kwarg as key=value (repeatable). "
                 "Values are parsed as YAML: `port=/dev/foo`, `device_index=1`, "
                 "`use_default_calibration=true`, `resolution=[640, 480]`.",
        ),
    ) -> None:
        """Choose the robot this app uses.

        Writes it into robot.yaml and keeps your comments. For the same robot,
        --kwarg values are merged into its settings; switching to a different
        robot replaces the old robot's settings.

        Example:

        \b
            monorobot robot set hf_so101_follower \\
                --kwarg port=/dev/tty.usbmodem123 --kwarg use_default_calibration=true
        On Linux the port is the arm's /dev/serial/by-id/ name (`ls -l /dev/serial/by-id/`), never
        /dev/ttyACM0: that is whichever arm was plugged in first.
        """
        from monorobot.hal.registry import list_robots

        if slug not in list_robots():
            raise ui.fail(f"unknown robot {slug}, see `monorobot robot list`")

        project = find_project_root()
        yaml_path = project / "robot.yaml"

        y = round_trip_yaml()
        data = safe_load_yaml(y, yaml_path)

        kwargs = _parse_kwargs(kwarg)

        # Edited in place so ruamel keeps its comments. A different robot's settings are dropped: its driver
        # would fail on unknown arguments.
        robot_missing = "robot" not in data
        existing = None if robot_missing else data.get("robot")
        kept_existing_kwargs = False
        dropped: list[str] = []
        if robot_missing or existing is None:
            robot_block = CommentedMap()
            robot_block["type"] = slug
            robot_block["isolate"] = True if isolate is None else isolate
            robot_block["kwargs"] = CommentedMap(kwargs)
            keys = list(data.keys())
            if robot_missing:
                after_rate = keys.index("rate_hz") + 1 if "rate_hz" in keys else 0
                data.insert(after_rate, "robot", robot_block)
            else:
                # `robot:` is present but null: assign, since insert() would duplicate the key.
                data["robot"] = robot_block
        elif isinstance(existing, Mapping):
            previous_type = existing.get("type")
            switching = previous_type is not None and previous_type != slug
            existing["type"] = slug
            if isolate is not None:
                existing["isolate"] = isolate
            existing_kwargs = existing.get("kwargs")
            if existing_kwargs is None:
                existing["kwargs"] = CommentedMap(kwargs)
            elif isinstance(existing_kwargs, Mapping):
                if switching:
                    dropped = _replace_settings(existing, kwargs)
                else:
                    for k, v in kwargs.items():
                        existing_kwargs[k] = v
                kept_existing_kwargs = not kwargs and not switching
            else:
                raise ui.fail(
                    f"`robot.kwargs:` in robot.yaml must be `key: value` pairs (found a "
                    f"{type(existing_kwargs).__name__}). Fix it by hand, nothing was changed"
                )
        else:
            raise ui.fail(
                f"`robot:` in robot.yaml must be `key: value` pairs (found a {type(existing).__name__}). "
                "Fix it by hand, nothing was changed"
            )

        atomic_dump_yaml(y, data, yaml_path)
        ui.success(f"Robot set to {slug} in {yaml_path.relative_to(project)}")
        if dropped:
            ui.say(f"Removed the previous robot's settings: {', '.join(dropped)}.")
            ui.say(f"See what {slug} accepts with `monorobot robot info {slug}`.")
        if kept_existing_kwargs:
            ui.say("No --kwarg given, so its existing settings were kept.")
        try:
            shadowed = [key for key in kwargs if key in binding_for(slug)]
        except BindingError:
            shadowed = []
        if shadowed:
            ui.warn(
                f"this machine binds {', '.join(shadowed)} for {slug}, and that wins over robot.yaml when "
                "`monorobot start` runs the app here. See `monorobot robot bindings`"
            )

    @robot_app.command("bind")
    def bind_cmd(
        slug: str = typer.Argument(..., help="Robot slug (see `monorobot robot list`)"),
        kwarg: list[str] = typer.Option(
            [], "--kwarg", "-k",
            help="Setting as key=value (repeatable), parsed like `monorobot robot set`: `port=/dev/foo`.",
        ),
    ) -> None:
        """Set this machine's settings for a robot, such as its serial port.

        Apps from the store carry their maker's robot.yaml, with the maker's
        port in it. A binding is saved in ~/.monorobot/bindings.yaml and
        applies to every app for this robot that `monorobot start` runs on
        this machine: each setting you bind replaces the same setting in the
        app's robot.yaml, and the settings you don't bind keep the app's
        values. `python main.py` uses robot.yaml as it is.

        Example:

        \b
            monorobot robot bind hf_so101_follower --kwarg port=/dev/tty.usbmodem123
            monorobot robot bind hf_so101_follower \\
                --kwarg port='/dev/serial/by-id/usb-1a86_USB_Single_Serial_<serial>-if00'      (Linux)
        """
        from monorobot.hal.registry import list_robots

        if slug not in list_robots():
            raise ui.fail(f"unknown robot {slug}, see `monorobot robot list`")
        if not kwarg:
            raise ui.fail(
                f"say what to bind, e.g. `monorobot robot bind {slug} "
                f"--kwarg port={port_example('/dev/tty.usbmodem123')}`", code=2,
            )
        kwargs = _parse_kwargs(kwarg)
        try:
            settings = bind(slug, kwargs)
        except BindingError as exc:
            raise ui.fail(f"{exc}. Fix or delete it, nothing was changed") from None
        ui.success(f"Bound {slug} on this machine")
        ui.blank()
        ui.fields([(key, _shown(value)) for key, value in settings.items()])
        ui.blank()
        ui.say(
            f"Apps for {slug} that `monorobot start` runs here use these settings instead of the same ones "
            "in their robot.yaml."
        )
        known = _known_settings(slug)
        unknown = [key for key in kwargs if known is not None and key not in known]
        if unknown:
            ui.warn(
                f"{slug} has no setting {', '.join(unknown)}, so its apps would fail to start here. "
                f"See `monorobot robot info {slug}`, and remove it with `monorobot robot unbind {slug} {unknown[0]}`"
            )

    @robot_app.command("bindings")
    def bindings_cmd() -> None:
        """List the robot settings bound on this machine."""
        try:
            bound = load_bindings()
        except BindingError as exc:
            raise ui.fail(f"{exc}. Fix or delete it") from None
        if not bound:
            ui.say("No robot settings are bound on this machine.")
            ui.say("Bind a robot's port with `monorobot robot bind <robot> --kwarg port=<port>`.")
            return
        ui.heading(f"Robot settings on this machine ({ui.path(bindings_path())})")
        ui.fields([
            (slug, ", ".join(f"{key}={_shown(value)}" for key, value in settings.items()) or "(none)")
            for slug, settings in sorted(bound.items())
        ])
        ui.blank()
        ui.say("Each one replaces the same setting in an app's robot.yaml when `monorobot start` runs it here.")
        ui.say("Remove one with `monorobot robot unbind <robot> [setting]`.")

    @robot_app.command("unbind")
    def unbind_cmd(
        slug: str = typer.Argument(..., help="Robot slug"),
        keys: list[str] = typer.Argument(None, help="Settings to remove (default: all of them)"),
    ) -> None:
        """Remove settings bound for a robot on this machine.

        Apps then use the values in their own robot.yaml again.

        Example:

        \b
            monorobot robot unbind hf_so101_follower
            monorobot robot unbind hf_so101_follower port
        """
        try:
            removed = unbind(slug, keys or ())
        except BindingError as exc:
            raise ui.fail(f"{exc}. Fix or delete it, nothing was changed") from None
        except KeyError as exc:
            missing = ui.clean(str(exc.args[0]))
            if exc.args[0] == slug:
                raise ui.fail(
                    f"nothing is bound for {ui.clean(slug)} on this machine, see `monorobot robot bindings`",
                ) from None
            raise ui.fail(f"{ui.clean(slug)} has no bound setting {missing}, see `monorobot robot bindings`") from None
        ui.success(f"Unbound {', '.join(removed) or 'every setting'} for {ui.clean(slug)}")
        ui.say("Apps use the values in their robot.yaml for these again.")

    app.add_typer(robot_app)


def _probe_model(result: Any, robot_type: str | None) -> str:
    from monorobot.detect.types import ROBOT_TYPES

    for slug in (result.type, robot_type):
        if slug in ROBOT_TYPES:
            return ROBOT_TYPES[slug].model
    return "SO-101"


def _print_probe(result: ProbeResult, robot_type: str | None = None) -> None:
    model = _probe_model(result, robot_type)
    rows: list[list[str]] = []
    by_id = {m.id: m for m in result.motors}
    for motor_id in sorted({*by_id, *result.missing}):
        m = by_id.get(motor_id)
        if m is None:
            rows.append([str(motor_id), "not answering", "", "", "", "", ""])
        else:
            rows.append([
                str(m.id), str(m.model), f"{m.volts:.1f}", str(m.p_coef),
                "on" if m.torque else "off", str(m.pos), str(m.temp_c),
            ])
    ui.table(["Motor", "Model", "Supply (V)", "P", "Torque", "Position", "Temp (C)"], rows, indent=2)
    ui.blank()

    if result.ok:
        if result.role == "follower":
            why = {
                "volts": f"its motors' supply reads {result.volts:.1f} V",
                "p_coef": "every arm motor has P 16, which the follower's driver sets",
                "torque": "a motor is holding with torque on",
            }[result.rule]
            ui.success(f"{model} follower: {why}.")
        elif result.role == "leader":
            ui.success(
                f"{model} leader: its motors' supply reads {result.volts:.1f} V, P is the factory 32 and torque is "
                "off.",
            )
        else:
            holding = " and a motor is holding with torque on" if any(m.torque for m in result.motors) else ""
            ui.warn(
                f"an {model}, but not clearly a follower or a leader: its motors' supply reads {result.volts:.1f} V"
                f"{holding}. Say which it is when you add it",
            )
        return
    if result.reason == "no_answer":
        raise ui.fail("no motor is answering. Check the arm's power supply and its USB cable")
    if result.reason == "not_so101":
        models = ", ".join(str(m) for m in result.models)
        raise ui.fail(f"these motors are not an {model}'s: model {models} (an {model}'s motors are model 777)")
    first = result.missing[0]
    cable = "the board and motor 1" if first == 1 else f"motors {first - 1} and {first}"
    if len(result.missing) == 1:
        silent = f"motor {first} isn't answering"
    else:
        ids = [str(i) for i in result.missing]
        silent = f"motors {', '.join(ids[:-1])} and {ids[-1]} aren't answering"
    raise ui.fail(f"found an {model}, but {silent}. Check the cable between {cable}")


# A stop before ``connected``: nothing says how the arm is then, so these words say nothing of its torque.
PARK_STOPPED_BEFORE_THE_TAKE_OVER = "stopped before the arm was taken over, so it was not lowered"
PARK_STOPPED_LIMP = "stopped before its motors came on: it lies as it was, motors off"


def _park_printer(robot_type: str, robot_id: str) -> Callable[[dict[str, Any]], None]:
    took_over = False

    def emit(event: dict[str, Any]) -> None:
        nonlocal took_over
        name = event.get("event")
        if name == "connected":
            took_over = True
            ui.say(f"Took over {ui.clean(robot_type)} {ui.clean(robot_id)}: it holds as it was.")
        elif name == "lowering":
            ui.say("Lowering it to rest, slowly. Press Ctrl+C to stop it where it is.")
        elif name == "released":
            ui.success("At rest, torque off.")
        elif name == "lowered":
            ui.success("Lowered. Its controller holds it while it has power.")
        elif name == "stopped":
            if not took_over:
                ui.warn(PARK_STOPPED_BEFORE_THE_TAKE_OVER)
            elif event.get("engaged") is False:
                ui.warn(PARK_STOPPED_LIMP)
            else:
                ui.warn("stopped: the arm holds where it is, torque on")
        elif name == "error":
            ui.error(ui.clean(str(event.get("message", "the arm could not be parked"))))
            if event.get("code") == "partly_released":
                ui.warn("Some of its servos may still hold. Support the arm, then switch its power off.")

    return emit


def _held_driver_or_exit(robot_type: str, pid: int | None) -> Any:
    """The client of the one live driver of ``robot_type`` that holds an arm here, or the command's exit."""
    import datetime

    from monorobot.hal.hold import HeldDriver, read_hold_records

    live = []
    for record in read_hold_records():
        if record.robot != robot_type or (pid is not None and record.pid != pid):
            continue
        driver = HeldDriver(record)
        if driver.ping() is not None:
            live.append(driver)
        else:
            driver.close()
    if not live:
        which = f" with process {pid}" if pid is not None else ""
        raise ui.fail(f"No {ui.clean(robot_type)} driver{which} holds an arm on this computer.", code=1)
    if len(live) > 1:
        ui.error(f"{len(live)} {ui.clean(robot_type)} drivers hold an arm here. Say which with --pid:")
        rows = []
        for driver in live:
            since = datetime.datetime.fromtimestamp(driver.record.since_ms / 1000).strftime("%Y-%m-%d %H:%M:%S")
            rows.append((str(driver.record.pid), since, driver.record.run_id or "-"))
            driver.close()
        ui.table(("pid", "since", "run"), rows, indent=2)
        raise typer.Exit(2)
    return live[0]


def _known_settings(slug: str) -> set[str] | None:
    """The settings a robot's driver takes, or None when its driver can't be loaded here to ask."""
    from monorobot.hal.registry import get_adapter_class

    try:
        cls = get_adapter_class(slug)
    except Exception:  # noqa: BLE001  (a missing optional SDK: binding still works, only the check is skipped)
        return None
    return {name for name, _default in _settings(cls)}


def _shown(value: Any) -> str:
    if isinstance(value, str):
        return ui.clean(value)
    return ui.clean(json.dumps(value, default=str))

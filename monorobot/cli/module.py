"""``monorobot module create <name>``: scaffold ``modules/<name>.py`` from a Module or StreamingModule template."""

from __future__ import annotations

import re
from pathlib import Path

import typer

from monorobot.cli import ui
from monorobot.cli._project import find_project_root

_SYNC_TEMPLATE = Path(__file__).parent / "templates" / "module_template" / "sync.py.tpl"
_STREAMING_TEMPLATE = Path(__file__).parent / "templates" / "module_template" / "streaming.py.tpl"

def _to_class_name(snake: str) -> str:
    """``motion_detector`` gives ``MotionDetectorModule``. ``Module`` is always appended: the base is never shadowed."""
    parts = [p for p in snake.split("_") if p]
    base = "".join(p[:1].upper() + p[1:] for p in parts)
    return base + "Module"

_RESERVED_MODULE_NAMES = frozenset({"module", "modules"})

def _validate_name(name: str) -> str:
    if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
        raise typer.BadParameter(
            "module name must be snake_case (lowercase letters, digits, underscores; "
            f"got {name!r})"
        )
    if name in _RESERVED_MODULE_NAMES:
        raise typer.BadParameter(
            f"module name {name!r} is reserved — pick something more specific"
        )
    return name

def register(app: typer.Typer) -> None:
    module_app = typer.Typer(
        name="module",
        help="Create reusable processing blocks for your app.",
        no_args_is_help=True,
    )

    @module_app.command("create")
    def create_cmd(
        name: str = typer.Argument(..., help="Module name in snake_case (e.g. motion_detector)"),
        streaming: bool = typer.Option(
            False, "--streaming", "-s",
            help="Scaffold a StreamingModule (own background thread) instead of a synchronous Module",
        ),
        force: bool = typer.Option(
            False, "--force", "-f",
            help="Overwrite an existing modules/<name>.py",
        ),
    ) -> None:
        """Create a module in modules/<name>.py.

        Example:

        \b
            monorobot module create motion_detector --streaming
        """
        name = _validate_name(name)
        project = find_project_root()
        modules_dir = project / "modules"
        modules_dir.mkdir(exist_ok=True)
        init_file = modules_dir / "__init__.py"
        if not init_file.exists():
            init_file.write_text("", encoding="utf-8")

        dst = modules_dir / f"{name}.py"
        if dst.exists() and not force:
            raise ui.fail(f"{dst.relative_to(project)} already exists, pass --force to overwrite it")

        template_path = _STREAMING_TEMPLATE if streaming else _SYNC_TEMPLATE
        template = template_path.read_text(encoding="utf-8")
        class_name = _to_class_name(name)
        dst.write_text(template.replace("{{MODULE_CLASS}}", class_name), encoding="utf-8")

        ui.success(f"Created {dst.relative_to(project)}")
        ui.blank()
        ui.heading("Use it in main.py")
        if streaming:
            attach = f'{class_name}(source=self.robot.devices["wrist_cam"], rate_hz=10)'
        else:
            attach = f"{class_name}()"
        for line in (
            f"from modules.{name} import {class_name}",
            "",
            "class MyApp(App):",
            "    def setup(self):",
            f'        self.attach_module("{name}", {attach})',
        ):
            ui.say(f"  {line}" if line else "")

    app.add_typer(module_app)

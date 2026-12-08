# {{PROJECT_NAME}}

A monorobot app. Your code is in `main.py`. The robot and devices it uses are
in `robot.yaml`.

## Run

```bash
monorobot robot set <robot> --kwarg <setting>=<value>
monorobot start .
```

Stop it with Ctrl+C. `monorobot robot list` shows every supported robot, and
`monorobot robot info <robot>` its settings.

## Packages and your editor

There is nothing to install with pip. With Robot App Store's command line tool
(Settings, Command line tool), the first `monorobot start .` makes this app's
own Python environment: monorobot, your robot's driver, and the packages you
list under `dependencies` in `pyproject.toml`. It is made again only when
those dependencies or the engine change.

That environment is linked as `.venv` in this folder, so VS Code and PyCharm
find monorobot there. `monorobot python` prints its Python, `.venv/bin/python`,
and makes it first if needed: give that path to an editor that asks. Run the
app with `monorobot start .`, not `python main.py`.

## Add a camera

```bash
monorobot device scan --cameras
monorobot device add camera wrist_cam --device-index 1
```

`monorobot device scan` lists each camera's slot, the number to pass as
`--device-index`.

Then read it in `loop()`:

```python
frame, _ = self.robot.devices["wrist_cam"].latest_frame()
```

Add a reusable processing block with `monorobot module create <name>`.

## Publish

```bash
monorobot login
monorobot push
```

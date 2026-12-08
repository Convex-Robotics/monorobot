# Contributing to monorobot

Thank you for helping. Anyone can open an issue or a pull request. Everyone who takes part follows the
[code of conduct](CODE_OF_CONDUCT.md).

## Set up

You need Python 3.12 or newer, on macOS or Linux, and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Convex-Robotics/monorobot.git && cd monorobot
uv sync --locked --extra dev --extra camera --extra audio
```

`uv sync` creates `.venv` from `uv.lock`. The `camera` and `audio` extras are needed by the tests: some import
OpenCV and the audio library. Add a robot's extra, such as `--extra hf_so101`, only when you work on that robot's
driver.

## Run the tests and the linter

```bash
uv run --locked --extra dev --extra camera --extra audio pytest tests/unit tests/integration -q
uv run ruff check monorobot tests examples scripts
```

Name the extras on `uv run` as above. Without them, uv may use another pytest on your `PATH`. While you work,
run the test files near your change, then the whole suite before you open a pull request. The full suite takes
several minutes.

The end-to-end suite runs the engine against a fake GitHub:

```bash
uv run --locked --extra dev --extra camera --extra audio pytest tests/e2e -q
```

See [tests/e2e/README.md](tests/e2e/README.md). The tests under `tests/hardware/` need real robots. They are run
by a person with the hardware.

## Check by hand on the simulated arms

For a quick check by hand on the simulated SO-101 pair, build the four starter apps in `tests/e2e/apps/` (each
into its own `dist/` folder), then run the check:

```bash
for app in teleop replay wave-hello wave-when-seen; do
  uv run monorobot build tests/e2e/apps/$app
done
uv run python scripts/e2e_sim.py --full --apps tests/e2e/apps
```

It prints one `PASS` or `FAIL` line per check, with no hardware and nothing leaving this computer. What this
version changed is in [docs/release-notes-0.5.1.md](docs/release-notes-0.5.1.md).

## Project layout

```text
monorobot/
  cli/         the monorobot command and the app template
  sdk/         App, robot.yaml loading, bindings, teleop
  hal/         robot base classes, safety limits, driver processes, adapters/ for each robot
  devices/     cameras, microphones, speakers
  detect/      the table of robot types and USB port detection
  packaging/   .mrbot build, install, signing, app environments
  store/       push, pull and the store catalog
  serve/       the local service the desktop app talks to
examples/      a custom robot, modules, a VLA demo app
scripts/       wheel checks, simulated end-to-end runs, Linux USB set-up
tests/         unit/, integration/, e2e/ (fake GitHub), hardware/ (real robots)
docs/          release notes and reference pages
```

The local service's API is in [monorobot/serve/README.md](monorobot/serve/README.md), and how the desktop app
runs its own copy of monorobot is in [docs/engine-in-robot-app-store.md](docs/engine-in-robot-app-store.md).

## Pull requests

- `main` holds released code. `staging` is where work comes together before a release.
- Make a branch from `staging`, with a short name such as `fix/so101-port-name` or `feat/camera-roles`.
- Open the pull request against `staging`. Say what changed and why, and how you checked it. If you ran it on a
  real robot, name the robot.
- Keep one change per pull request. A small one is easier to review.
- Every change keeps the tests passing and the linter clean. A change in behaviour comes with a test that shows
  it. A change in what a command prints or what the docs promise updates the README or the docs in the same pull
  request.

## Propose a new robot driver

A built-in robot lives in `monorobot/hal/adapters/<vendor>_<model>/`. In short:

1. Subclass the base class for its kind from `monorobot/hal/base.py`, such as `ArmRobot` for an arm or
   `QuadrupedRobot` for a legged robot.
2. Add `monorobot/robot_types/<family>.toml` (copy a neighbour; the docstring of
   `monorobot/robot_types/__init__.py` lists every key and rule), then run
   `uv run python scripts/export_robot_types.py`. Maintainers sync the desktop app's and website's copies;
   contributors don't need to.
   `monorobot/hal/registry.py` and `monorobot/detect/types.py` are built from these files, so never edit
   them by hand.
3. Put its SDK in an extra in `pyproject.toml`, named after the robot. Run `uv lock`, then
   `uv run python scripts/export_constraints.py` to write its pinned constraint file,
   `monorobot/packaging/constraints/constraints-<extra>.txt`. The unit tests check that every extra has one
   and that it matches `uv.lock`.
4. Declare its limits in the class's `CAPABILITIES`, which the safety checks read, and add unit tests that run
   without the hardware.

Before you start, open an issue that names the robot, its SDK and its licence, and whether you have one to test
on. The docs page [Your own robot](https://convexrobotics.ai/docs/custom-robot/) shows how a driver is written,
and [`examples/custom_robot`](examples/custom_robot/) is a working example you can run in your own app first.

## Report a problem

Open an issue with what you ran, what you expected, what happened, and the output of `monorobot --version`. Name
your robot and your operating system. To report a security problem, do not open an issue: see
[SECURITY.md](SECURITY.md).

## Licence

By contributing, you agree that your contribution is licensed under the [Apache License 2.0](LICENSE), the
licence of this repository.

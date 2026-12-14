# The engine inside Robot App Store

## Running inside Robot App Store

The Robot App Store desktop app for Mac and Linux carries its own copy of monorobot, installed from a monorobot
wheel, and starts it as `python -m monorobot serve`. It sets a few variables for its engine, and the `monorobot`
command line tool it installs reads the same values, so a terminal install builds app environments exactly as
the app does.

App environments install wheels only (`--no-build`), pinned to exact versions and hashes by the constraint files
inside the engine's own package (`monorobot/packaging/constraints/`), so a wheel engine reads them from its
installed wheel. Every pinned package has a wheel today, so nothing is built from source. Until lerobot 0.7 the
SO-101 servo SDK (`feetech-servo-sdk`, source only) was the one exception; lerobot 0.7 drives the servos through
rustypot, which has wheels (on Linux for Python 3.12 and 3.13 only, so the SO-101 family needs one of those
there). The rule stays for a package with no wheel: the app carries a wheel of it beside the
engine wheel, built once from its hash-checked source package, and the engine's constraint files list that wheel's
hash, so the app's engine still builds nothing (`--no-build` with `--find-links`). An engine without that wheel,
such as a checkout, builds that one package from its source package, only after uv checks its hash, and its log
names the package.

The variables, what every child process gets from the engine's environment, the test switches and the checks of
an engine build are in the sections below.

## Variables the app sets

The Robot App Store desktop app tells its engine where its tools are with
these variables. You don't need to set them yourself: the app sets them for its
engine, and the `monorobot` command line tool it installs reads the same values
from the engine's `engine.env` file, so a terminal install builds app
environments exactly as the app does.

| Variable | What it is | Without it |
|---|---|---|
| `MONOROBOT_UV` | The `uv` that builds app environments | The `uv` on your `PATH` |
| `MONOROBOT_PYTHON` | The Python app environments are made from | The Python the engine runs on |
| `MONOROBOT_ENGINE_WHEEL` | The engine's own wheel. App environments install monorobot from it and find the other wheels it came with in its folder (`--find-links`), so each app runs exactly this engine | `MONOROBOT_ENGINE_SOURCE` or this checkout (installed editable), else the same version from the package index |
| `MONOROBOT_ENGINE_ID` | Which build of the engine this is. `GET /v0/health` reports it as `engine_id`, and `monorobot --version` prints it: `monorobot 0.3.0 (engine 0.3.0-3f2a9c1b7e44)` | No engine id: `monorobot 0.3.0` |
| `UV_CACHE_DIR` | uv's download cache, shared by the app and the command line | `~/.monorobot/cache/uv` |

## What a child process gets

Every process the engine starts (an app run, uv, the calibrate and park
helpers) gets only an allowlisted part of the engine's environment: `PATH`,
`HOME`, `USER`, `LOGNAME`, `SHELL`, `TERM`, `LANG`, `LC_*`, `TMPDIR`, `TZ`,
the `MONOROBOT_*` variables (`MONOROBOT_HOME`, the ones above and the test
switches below), `HF_HOME`, `HF_LEROBOT_HOME`, `HF_LEROBOT_CALIBRATION`, the
proxy variables (`HTTP_PROXY`, `HTTPS_PROXY`, `ALL_PROXY`, `NO_PROXY`, also in
lower case) and `SSL_CERT_FILE`, `SSL_CERT_DIR`. No token or key ever reaches
them: `MONOROBOT_GITHUB_TOKEN`, `MONOROBOT_SIGNING_KEY`, `GH_TOKEN`,
`GITHUB_TOKEN` and `HF_TOKEN` are never passed, and neither are
`MONOROBOT_TEST_SEAMS` and the GitHub URL overrides. uv also gets
`UV_NO_CONFIG=1`, `UV_PYTHON_DOWNLOADS=never` and `UV_CACHE_DIR`.

On Linux they also get the sound server's variables, `XDG_RUNTIME_DIR`,
`PULSE_SERVER` and `PIPEWIRE_RUNTIME_DIR`, so an app's microphone and speaker
reach PulseAudio or PipeWire, and `XDG_CACHE_HOME`, so lerobot's calibration
folder is the one a terminal run uses. That works when the variable is set for
your whole session (`~/.profile` or `~/.config/environment.d/`, then log out
and in), or when you start the app from that terminal: an app opened from the
dock never reads `~/.bashrc`. The HAL's sockets go under `XDG_RUNTIME_DIR` too.
`DISPLAY`, `WAYLAND_DISPLAY`, `XAUTHORITY` and `DBUS_SESSION_BUS_ADDRESS` are
never passed, on any system. On Linux the session bus and Wayland get
addresses that can't connect, since a library would otherwise find
`$XDG_RUNTIME_DIR/bus` or `wayland-0` by itself. Code that only checks
whether `WAYLAND_DISPLAY` is set (older matplotlib) then thinks a screen
exists: an app that plots chooses a headless backend itself
(`matplotlib.use("Agg")`). This is not isolation: an app runs as you, as on
macOS, and can reach your desktop session if it tries.

## Test switches

The test switches are for tests only and are never set in an external build:
`MONOROBOT_SIM_ONLY`, `MONOROBOT_USB_WATCH`, `MONOROBOT_FAKE_CAMERAS`,
`MONOROBOT_ENV_NO_ROBOT_EXTRAS`, `MONOROBOT_TEST_SEAMS` and the GitHub URL
overrides it enables. The app never sets them itself, and an external build
passes on only `MONOROBOT_SIM_ONLY` from its own environment, which can only
turn hardware off. What each one does is in the
[serve API](../monorobot/serve/README.md#test-switches).

## Checking an engine build

To check an engine build the way the app runs it:

```bash
uv build --wheel --out-dir dist
uv run python scripts/check_engine_wheel.py dist/monorobot-0.3.0-py3-none-any.whl
scripts/check_bundle_engine.sh
```

The first check finds a file the engine opens at run time that the wheel left
out (the SO-101 calibrations and URDF, the app templates, the constraint files),
and any test or cache file it should not hold. The second builds the wheel,
installs it offline into a fresh venv after one online warm-up, starts serve
with the variables above under a scratch home in sim-only mode, and sets up an
app's environment through it. Add `--uv-cache "$(uv cache dir)"` to warm up
from uv's own download cache instead of a new one, and `--keep` to keep the
scratch folder and its logs.

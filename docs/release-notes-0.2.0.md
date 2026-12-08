# monorobot 0.2.0

monorobot 0.2.0 is the engine inside Robot App Store, the desktop app for
macOS by Convex Robotics. The app carries its own copy of the engine and
starts it for you. At this version, Robot App Store was in a private beta
and monorobot was not yet published as a package.

Apps built with 0.2.0 need an engine of 0.2.0 or newer. Python 3.12 or newer.

## The engine service

`monorobot serve` is the local service the desktop app talks to. It listens
on this computer only, and every request needs the token it prints at start.
Its API is written down in [monorobot/serve/README.md](../monorobot/serve/README.md).
What it does:

- **The store.** It reads the store's catalog when you are signed in, while
  the store is private. Before anything downloads, an install sheet says what
  an app uses: robots, cameras, the network, files it writes. Install, update,
  go back to the version before, and uninstall. Uninstalling keeps the app's
  data folder.
- **An environment per app.** Each app gets its own Python environment, with
  its packages and its robot's driver. Installs take ready-made packages only,
  pinned to exact versions and hashes, so no package code runs while an app
  installs. The SO-101 servo library, which has no ready-made package for
  macOS, comes ready-made with the desktop app.
- **Your robots.** The SO-101 follower and leader are found when you plug them
  in. The engine reads their motors to tell which is which, and nothing moves.
  Rename a robot, forget it, calibrate it in three steps, and pick its cameras.
  A simulated SO-101 pair lets you try apps without any hardware.
- **Run and Stop.** Start an app on a robot, one app per robot. Stop answers at
  once and the arm holds where it is. Keep it holding, or "Lower and release":
  a slow fold to rest, then the motors go soft. A Stop during the fold holds
  the arm too. If the app or the engine itself goes away, the arm stops and
  holds. Each run has its log, live joint readings (on the SO-101 also the
  supply voltage and the hottest motor), a camera preview, and a place in the
  run history.
- **Clips.** Save the last seconds of a run's camera as a video on this Mac.
- **Drivers.** Get a robot's driver ready before the first app needs it.
- **Publishing.** Check an app folder before publishing it, write its
  description, publish it as a signed release, make a private app public,
  and take an app or one version out of the store. Store images (an icon and
  screenshots) come from the app's folder.
- **Remix.** Copy an installed app into a folder of yours, as a new app that
  credits the original.

## New commands

| Command | What it does |
|---|---|
| `monorobot rollback <app>` | Go back to the version before the last update. A second rollback goes forward again |
| `monorobot install --env`, `pull --env`, `store pull --env` | Also set up the app's own Python environment, as the desktop app does |
| `monorobot env <app>` | Set up an installed app's own Python environment, or set it up again, without installing the app again |
| `monorobot start <app>` | Runs an installed app in its own environment when it is set up. `--here` keeps your Python |
| `monorobot push --private --list` | Publish a private app and list it in the store, while the store is private |
| `monorobot store search`, `store info` | Read the private store when you are signed in |
| `monorobot robot probe <port>` | Ask the motors on a serial port which SO-101 arm they are. It only reads |
| `monorobot robot park <type> --port --robot-id` | Fold a holding arm slowly to rest, then turn its torque off |
| `monorobot remix <app> <new-name> --into <folder>` | Copy an installed app as a new app of yours |
| `monorobot serve --clips-dir <folder>` | Where clips are saved |
| `python -m monorobot` | The same command line, as the desktop app starts it |
| `monorobot --version` | Also names the engine build when the desktop app set one: `monorobot 0.2.0 (engine 0.2.0-3f2a9c1b7e44)` |

`monorobot uninstall` now also removes the app's environments, and keeps its
data folder. `monorobot logout` deletes a signing key only when monorobot made
it.

## For app makers

- `self.finish()` ends an app that has done its work: the loop stops,
  `on_shutdown()` runs, the robot rests, and the app exits with code 0.
- Devices take a short type (`camera`, `microphone`, `speaker`), and a device
  marked `required: false` is left out when it can't start.
- `also_uses` in `robot.yaml` names a second robot an app runs with, such as
  a leader arm. `TeleopBridge.step()` makes a follower copy a leader smoothly.
- `move_joints` paces big moves on the SO-101 and the simulated pair: `speed`
  from 0.05 to 1 is a share of 180 degrees a second, a move of more than
  3 degrees ramps up and down, and the call returns when the move ends.
- Under `[tool.monorobot]` in `pyproject.toml`: `robots` for more robot types,
  `whats_new` for the update notes, `remix_of` set by a remix, and
  `[tool.monorobot.store]` for store images (PNG only, at most 2 MB each, at
  most 5 screenshots).
- An app gets its own data folder, `MONOROBOT_APP_DATA`, which uninstalling
  keeps. Ask for it with `filesystem_write = ["app_data"]`.
- Packages carry manifest schema `monorobot/1.2` when an app uses a second
  robot.

## Safety

- A Stop from Robot App Store is final: after it, no move from the app, not
  even one from `on_shutdown()`, reaches the robot.
- Every process the engine starts gets only an allowlisted part of its
  environment, never a token or a key.
- The test switches (`MONOROBOT_SIM_ONLY` and the others) are for tests only.
  The desktop app never sets them in a build for testers.

## Known risks

Two are known and kept for now: robot driver sockets on this computer have no
authentication, and installed apps run as you, so they can read the engine's
token and your store sign-in. The details are in the serve API's "Known
risks".

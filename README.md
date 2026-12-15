<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Convex-Robotics/monorobot/main/docs/assets/readme-banner-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/Convex-Robotics/monorobot/main/docs/assets/readme-banner-light.png">
    <img alt="monorobot, by Convex Robotics. Write a robot app once. Run it on any supported robot."
         src="https://raw.githubusercontent.com/Convex-Robotics/monorobot/main/docs/assets/readme-banner-light.png" width="100%">
  </picture>
</p>

<div align="center">

[![Python](https://img.shields.io/badge/python-3.12-2f4fe0)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/License-Apache%202.0-2f4fe0)](https://github.com/Convex-Robotics/monorobot/blob/main/LICENSE)
[![Status](https://img.shields.io/badge/status-alpha-2f4fe0)](https://github.com/Convex-Robotics/monorobot/blob/main/pyproject.toml)
[![PyPI](https://img.shields.io/pypi/v/monorobot?color=2f4fe0)](https://pypi.org/project/monorobot/)
[![Platform](https://img.shields.io/badge/platform-macOS%20%7C%20Linux-2f4fe0)](https://github.com/Convex-Robotics/monorobot/blob/main/README.md#install)
[![Discord](https://img.shields.io/badge/Discord-join-2f4fe0?logo=discord&logoColor=white)](https://discord.gg/gdweTydkxg)
[![X](https://img.shields.io/badge/X-%40convexrobotics-2f4fe0?logo=x&logoColor=white)](https://x.com/convexrobotics)

</div>

<p align="center">
  <a href="https://convexrobotics.ai/docs/"><strong>Docs</strong></a> · <a href="https://convexrobotics.ai/download/"><strong>Robot App Store</strong></a> ·
  <a href="https://convexrobotics.ai/docs/robots/"><strong>Supported robots</strong></a> · <a href="https://github.com/Convex-Robotics/monorobot/issues/new"><strong>Report an issue</strong></a> ·
  <a href="https://discord.gg/gdweTydkxg"><strong>Discord</strong></a> · <a href="https://x.com/convexrobotics"><strong>X</strong></a>
</p>

**monorobot** is a Python framework for robot apps. You write your control loop once (read the cameras and
joints, send moves), and it can run on any supported robot of that kind: arms share `move_joints`, `move_to_pose`
and the gripper calls, so an app written for one arm can run on another. When it works, you package it as one
signed file and share it through the store. Others install it with `monorobot pull`, or with Robot App Store,
the desktop app for Mac and Linux, which sets up its own monorobot.

## Make apps with Robot App Store

With Robot App Store you don't need to install anything else. Its command line tool (in the app: Settings,
Command line tool) gives your terminal a `monorobot` command that runs the app's own engine. `monorobot init`,
`monorobot start .` and `monorobot push` work from there, and each app folder gets its own Python environment
with its robot's driver, linked as `.venv` for your editor. See
[Make apps with Robot App Store](https://convexrobotics.ai/docs/get-started/).

## Install

You need Python 3.12 or newer on macOS or Linux.

```bash
pip install monorobot
```

Or with [uv](https://docs.astral.sh/uv/): `uv tool install monorobot`. A real robot needs its driver, an extra
named after it, such as `pip install "monorobot[hf_so101]"`: see the
[install guide](https://convexrobotics.ai/docs/install/). The YAM Pro's SDK is not on PyPI, so the YAM Pro needs
a source checkout of monorobot: `uv sync --extra i2rt_yam_pro --group i2rt_yam_pro`. To work on monorobot itself, see
[CONTRIBUTING](https://github.com/Convex-Robotics/monorobot/blob/main/CONTRIBUTING.md).

## Create and run an app

```bash
monorobot init my_app && cd my_app
monorobot robot set sim_so101_follower --kwarg robot_id=sim-follower-1   # a simulated arm; robot_id is optional, any name
monorobot start .        # logs one line a second; Ctrl+C stops it
```

Write your control loop in `main.py`: `setup()` runs once, then `loop()` runs 30 times a second by default.
For a real robot, see the [install guide](https://convexrobotics.ai/docs/install/).

## Publish it

```bash
monorobot login          # once: GitHub account and signing key
monorobot push           # from your app folder
```

The first push asks whether the app is private (only people you invite can install it) or public (listed in the store).

## Pull and run someone's app

```bash
monorobot store search
monorobot pull --env <owner>/<app>   # --env also installs the app's own packages
monorobot robot bind hf_so101_follower --kwarg port=/dev/tty.usbmodem1101   # a real arm: its Mac port, once per machine
monorobot start <app>
```

Every app in the store is signed by its publisher and checked before it installs. On Linux, see
[port names](https://github.com/Convex-Robotics/monorobot/blob/main/docs/linux.md).

## Robots

- **Arms:** Hugging Face SO-101, I2RT YAM Pro, Lynxmotion AL5D, UFACTORY xArm (preview), Enactic OpenArm (preview)
- **Mobile bases:** iRobot Create 2
- **Legged robots:** Unitree Go2 EDU (preview)
- **Humanoids:** SoftBank Pepper, Unitree G1 (preview)
- **Heads:** Pollen Robotics Reachy Mini (preview)
- **Simulated:** SO-101 leader and follower, and simulated AgileX Piper, UFACTORY xArm, Franka FR3 and Universal Robots UR5e arms

A preview has not yet run on a real robot. See every robot in [Supported robots](https://convexrobotics.ai/docs/robots/).

## Commands

| Command | What it does |
|---|---|
| `monorobot init <name>` | Create a new app |
| `monorobot start [<app>]` | Run the app in this folder, or an installed app |
| `monorobot python` | Print the Python an editor should use for the app in this folder |
| `monorobot robot list \| info \| set \| bind` | List robots; `set` picks this app's robot, `bind` saves this machine's settings for it (its port) |
| `monorobot device scan \| add \| list \| remove` | Find and attach cameras, microphones, speakers |
| `monorobot push` / `pull <owner>/<app>` | Publish an app / install one from the store |
| `monorobot store search \| info \| publish \| remove` | Find apps, show one, make a private app public, remove a listing |
| `monorobot org create \| join <org>` | Set up an organization in the store / ask to join one |

Add `--help` to any command for its options. See the [command reference](https://convexrobotics.ai/docs/reference/commands/).

## Learn more

- [Write an app](https://github.com/Convex-Robotics/monorobot/blob/main/docs/write-an-app.md) and [How it works](https://github.com/Convex-Robotics/monorobot/blob/main/docs/how-it-works.md)
- [Publish to the store](https://convexrobotics.ai/docs/publish/): private apps and organizations
- [monorobot on Linux](https://github.com/Convex-Robotics/monorobot/blob/main/docs/linux.md): USB access and port names
- [CONTRIBUTING](https://github.com/Convex-Robotics/monorobot/blob/main/CONTRIBUTING.md): set up, tests, project layout, new robot drivers

[Apache-2.0](https://github.com/Convex-Robotics/monorobot/blob/main/LICENSE). Third-party notices are in [NOTICE](https://github.com/Convex-Robotics/monorobot/blob/main/NOTICE).

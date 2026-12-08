# monorobot 0.5.1

monorobot 0.5.1 is the first version published on PyPI. It also fixes how
the Kinova Gen3 turns its continuous joints, makes a second Ctrl+C hold every
robot, and sets up an app that runs on many robots with only one robot's
driver at first. What changed since 0.5.0 is below; everything else is as in
[release-notes-0.5.0.md](release-notes-0.5.0.md).

Python 3.12 or newer.

## On PyPI

monorobot installs from PyPI:

```bash
pip install monorobot
```

Or with [uv](https://docs.astral.sh/uv/): `uv tool install monorobot`. A real
robot needs its driver, an extra named after it, such as
`pip install "monorobot[hf_so101]"`.

The YAM Pro is the exception. I2RT's SDK for it is not on PyPI, and PyPI
takes no git requirement, so the pinned SDK is now in a dependency group of
the same name and installs from a source checkout of monorobot:

```bash
uv sync --extra i2rt_yam_pro --group i2rt_yam_pro
```

For the YAM Pro's IK, use `i2rt_yam_pro_ik` for both.

## Kinova Gen3: continuous joints

- A continuous joint goes the short way to its goal and takes any angle. A
  goal within 0.1 degrees of the joint's reading is sent the reading itself,
  so a reading that jitters across 0/360 no longer asks for a near-full turn.
  The factory Home and Retract poses are accepted again.
- A move is timed for the long way round too, at the arm's top joint speed,
  in case the arm takes it. The target is still the short way.
- Every move watches its continuous joints. If one turns the wrong way or
  past its goal, the arm is stopped, and it then holds: every later move,
  pose move, Lower and gripper command is refused until the arm is connected
  again. It says: "The arm began to turn a joint the long way round. It holds
  where it is; reconnect it to move it again."

## A second Ctrl+C

A second Ctrl+C now stops and latches every robot where it is, as a Stop
from Robot App Store does, so `on_shutdown()` can no longer move it. The log
says "every robot was stopped where it is and latched" only when that is
so; otherwise it names each robot with what happened to it (latched,
stopped, failed or timed out). When a robot in the app's own process could
only be stopped, not latched, the app ends at once with exit code 130.

## Apps that run on many robots

An app whose robots need more than one driver no longer gets every driver at
install. Its environment holds the driver of the robot it was installed on,
else its main robot's. The first run on another robot adds that robot's
driver before the app starts; if that fails, the app keeps the environment it
had. An app whose robots share one driver, or need none, is set up as before.

`monorobot env`, and `monorobot install` and `monorobot pull` with `--env`,
take `--robot` to pick the robot whose driver is set up:

```bash
monorobot env wave-hello --robot unitree_go2
```

The engine service's HTTP API is unchanged.

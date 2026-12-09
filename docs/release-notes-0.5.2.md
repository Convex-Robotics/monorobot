# monorobot 0.5.2

What changed since 0.5.1 is below; everything else is as in
[release-notes-0.5.1.md](release-notes-0.5.1.md).

Python 3.12 or newer.

## Installs

- When an installed app that runs on many robots is updated, the install sheet
  now names the drivers its environment already holds and keeps, rather than
  the default robot's.
- A new install of such an app, with no robot named, sets up the first of its
  robots whose driver works on this computer, main robot first.

## Simulated robots

- `monorobot robot set sim_so101_follower` works with no `--kwarg robot_id`:
  a simulated robot with no robot_id takes its type as its id.

## Dependencies

- Updated: ruff 0.17.6, msgspec 0.23.0, pydantic 2.14.4, ikpy 4.6.0,
  typer 0.29.3, certifi 2026.10.18, filelock 4.3.0, tornado 6.6.1.
- ikpy 4.5 and newer refuse a robot description with xacro elements in it; the
  kinematics loader now leaves out the unused top-level ones in the myCobot
  descriptions.
- typer 0.29 shows command help slightly differently, for example
  `{robot_type}` in usage lines.

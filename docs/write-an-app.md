# Write an app

## What you see

`monorobot init my_app`, then `monorobot robot set sim_so101_follower --kwarg robot_id=sim-follower-1` and
`monorobot start .` in its folder, prints:

```text
· Starting MyRobotApp with ~/my_app/robot.yaml
INFO monorobot.sdk.app: App: bringing up robot 'sim_so101_follower' (isolate=True)
INFO monorobot.sdk.app: App: calling setup()
INFO _monorobot_app.my_app: ready
INFO monorobot.sdk.app: App: entering loop @ 30.0 Hz
INFO _monorobot_app.my_app: tick 0: write your control loop in main.py
INFO _monorobot_app.my_app: tick 30: write your control loop in main.py
```

Timestamps, the lines about the driver's process and your folder's full path are left out here. The app logs
one line a second. Press Ctrl+C to stop it.

## Your own app

An app is a folder with `main.py` and `robot.yaml`. `setup()` runs once, `loop()` runs `rate_hz` times per
second, and `on_shutdown()` runs once when the app stops. This one turns the arm's base a little, opens the
gripper, logs the joints once a second, and ends after three seconds:

```python
import logging
import sys

from monorobot.sdk.app import App

log = logging.getLogger(__name__)


class MyApp(App):
    def setup(self) -> None:
        joints = self.robot.get_joint_positions()  # radians
        joints[0] += 0.2                           # turn the base a little
        self.robot.move_joints(joints, speed=0.3)  # checked against the arm's limits first
        self.robot.gripper_open()

    def loop(self) -> None:  # runs rate_hz times per second
        if self.tick % int(self.rate_hz) == 0:
            log.info("joints: %s", [round(j, 2) for j in self.robot.get_joint_positions()])
        if self.tick == 3 * int(self.rate_hz):
            self.finish()  # on_shutdown() runs, then the arm rests


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    sys.exit(MyApp.from_config("robot.yaml").run())
```

`robot.yaml` says which robot and devices the app uses. `monorobot robot set` and `monorobot device add` edit
it for you. For a real SO-101, write `type: hf_so101_follower` and add its `port:`, on Linux its
`/dev/serial/by-id/` name:

```yaml
rate_hz: 30
robot:
  type: sim_so101_follower      # or hf_so101_follower, with its port
  isolate: true                 # run the robot driver in its own process
  kwargs: { robot_id: sim-follower-1 }
devices:
  - { name: camera, type: camera, required: false }   # the app still runs without it
```

Read a camera in `loop()` with `frame, _ = self.robot.devices["camera"].latest_frame()`. An error in `setup()`
or `loop()` ends the app with code 1. `monorobot device scan` finds the cameras, microphones and speakers on your
computer. More in [Your first app](https://convexrobotics.ai/docs/quickstart/) and
[Robots](https://convexrobotics.ai/docs/robots/).

What the shared calls mean, with each driver that differs, is written in the base classes of
[`monorobot/hal/base.py`](../monorobot/hal/base.py). In short:

- **Moves block.** A move returns True once the robot is there and False when a stop ends it. The AL5D and
  Pepper's arm moves return as soon as they are sent, the SO-101 sends a target within 3 degrees at once, and
  `move_base` sets a speed and returns.
- **`move_to_pose(speed)` is the tip's speed in m/s**, except on the AL5D and Pepper, where it is 0 to 1.
- **`navigate_to(x, y)` is in the robot's own frame** where it stands, +x ahead and +y to its left. There is
  no map: the Go2 and the Create 2 move open-loop and ignore `theta`.
- **`gripper_open(width)` is in metres.** Grippers that cannot open part way open fully, and the YAM Pro
  refuses a width.
- **A head** (the Reachy Mini) has `move_head(roll, pitch, yaw, duration)`, `look_at(x, y, z)`,
  `set_antennas(right, left)`, `turn_body(yaw)`, `get_head_pose()`, `wake_up()` and `sleep()`, in radians,
  metres and seconds. The head's angles are counted from the body.

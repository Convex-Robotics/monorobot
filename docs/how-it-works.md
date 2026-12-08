# How it works

- **One set of calls per kind of robot.** Arms share `move_joints`, `move_to_pose` and the gripper calls. Mobile
  bases share `move_base`. Legged robots add `stand` and `sit`.
- **Try it with no robot.** A simulated SO-101 pair has the same functions, joints and limits as the real arms.
- **Share what you build.** `monorobot push` signs your app and publishes it. `monorobot pull` downloads an app,
  checks its signature and installs it.

```text
monorobot start
├── your app       setup() once, then loop() rate_hz times per second
├── robot driver   its own process; self.robot calls reach it over a local socket
└── each device    its own process; camera frames arrive through shared memory
```

- **One process per robot driver.** The robot's SDK runs outside your app's process, so its work does not
  compete with your loop, and a crash in the driver does not take your app with it.
- **Limits first.** `move_to_pose`, `move_joints`, `move_base` and `gripper_close` are checked against the
  robot's limits before they reach the motors. A command past a limit raises `SafetyViolation` and is never sent.
- **Stop.** Ctrl+C ends the loop, runs `on_shutdown()` and closes the robot. If the app's process ends without
  closing it, or goes silent for 6 seconds, the driver runs the robot's `emergency_stop()`.

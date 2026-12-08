"""VLA-style deployment demo: a stub policy maps camera frames to joint commands at 30 Hz.

Needs no weights or hardware (FakeArm + MockCamera), but the loop is the shape of a real
deployment::

    for each tick:
        frame  = camera.latest_frame()      # zero-copy from SHM
        joints = robot.get_joint_positions()
        action = policy(frame, joints)      # your inference here
        robot.move_joints(action)

The framework runs the arm and the camera in their own subprocesses; the app only writes the loop.

Run:

    python main.py
    # or, from a fresh checkout:  monorobot start examples/apps/vla_deploy_demo
"""

from __future__ import annotations

import logging
import math

import numpy as np

# Imported for its side effect: registers the "fake_arm" adapter that robot.yaml references.
from examples.custom_robot import fake_arm  # noqa: F401
from examples.modules.frame_stats import FrameStatsModule
from monorobot.sdk.app import App


class VLADeployDemo(App):
    """Run a stub VLA-style policy on the FakeArm + MockCamera pair.

    The 'policy' derives joint targets from frame statistics (brightness drives shoulder_pan,
    vertical gradient drives shoulder_lift). MockCamera's shifting gradient keeps the targets
    moving, visible in the log. Real apps replace ``_policy`` with a torch / jax / onnx model and
    FrameStatsModule with e.g. a SAM / YOLO / keypoint module; ``loop()`` keeps its shape.
    """

    default_rate_hz = 30

    def setup(self) -> None:
        """One-shot init; real apps load model weights here."""
        self.log = logging.getLogger("vla_demo")
        self.log.info("Setup: pretending to load a VLA policy…")

        # The framework calls the module's setup() now and teardown() at shutdown.
        self.attach_module("stats", FrameStatsModule())

    def loop(self) -> None:
        """Called at ``self.rate_hz``."""
        cam = self.robot.devices["wrist_cam"]

        # Skip until the camera has streamed its first frame (~50ms after boot).
        frame, seq = cam.latest_frame()
        if frame is None:
            return

        stats = self.modules["stats"].process(frame)

        joints = self.robot.get_joint_positions()
        action = self._policy(frame, joints, stats)
        self.robot.move_joints(action, speed=1.0)

        # Log once per second.
        if self.tick % int(self.rate_hz) == 0:
            self.log.info(
                "tick %4d  seq=%d  brightness=%.1f  joints=%s",
                self.tick, seq, stats["brightness"],
                [round(j, 3) for j in joints],
            )

    def on_shutdown(self) -> None:
        self.log.info("Shutdown after %d ticks", self.tick)

    def on_component_died(self, name: str, exc: Exception) -> None:
        """React to a subprocess crash: log and stop.

        Real apps might restart the component or degrade to a fallback.
        """
        self.log.error("Component %r died: %s", name, exc)
        self._request_stop = True

    def _policy(
        self, frame: np.ndarray, joints: list[float], stats: dict,
    ) -> list[float]:
        """Stub policy: (image, joint state, frame stats) -> target joints.

        It outputs small increments on the current joints each tick; the arm's servo loop does
        the low-level tracking.
        """
        brightness = stats["brightness"] / 128.0 - 1.0
        row_diff_norm = max(-1.0, min(1.0, stats["gradient_mag"] / 20.0))

        target = [
            joints[0] + 0.05 * brightness,                 # shoulder_pan
            joints[1] + 0.03 * row_diff_norm,              # shoulder_lift
            joints[2] + 0.02 * math.sin(self.tick * 0.05), # elbow_flex
            joints[3] + 0.02 * math.cos(self.tick * 0.05), # wrist_flex
            joints[4] + 0.01 * math.sin(self.tick * 0.1),  # wrist_roll
        ]
        # Clamp so the arm doesn't drift out of its workspace over long runs.
        return [max(-math.pi / 2, min(math.pi / 2, t)) for t in target]

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    VLADeployDemo.from_config("robot.yaml").run()

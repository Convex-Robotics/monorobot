"""FakeArm: a runnable custom-adapter example, a 5-DoF arm simulated in memory.

Copy this file, replace the ``FakeArm`` internals with real SDK calls, and change the
``register_adapter`` slug and ports to add a robot without touching the ``monorobot`` package.
It also serves to prototype app code and to test HAL consumers without hardware.

Run ``python examples/custom_robot/fake_arm.py`` to connect it with a mock camera, run a small
joint trajectory, and print its manifest, in-process and then isolated in a subprocess.
"""

from __future__ import annotations

import logging
import math
import time

import numpy as np

from monorobot.devices.camera.base import Camera
from monorobot.hal.base import ArmRobot
from monorobot.hal.capabilities import RobotCapabilities
from monorobot.hal.protocol import TelemetryFrame
from monorobot.hal.registry import RegistrationError, load_adapter, register_adapter

logger = logging.getLogger(__name__)

_HOME_JOINTS_RAD: list[float] = [0.0, 0.0, 0.0, 0.0, 0.0]

class FakeArm(ArmRobot):
    """A 5-DoF arm simulated entirely in memory.

    Implements every abstract method of ``RobotBase`` + ``ManipulatorMixin``. The only "SDK call"
    is a ``time.sleep`` scaled to the requested speed, so trajectories take realistic time.

    - ``move_joints`` updates ``self._joints_rad`` after that sleep.
    - ``get_end_effector_pose`` fakes forward kinematics from the joint sum.
    - ``move_to_pose`` fakes IK by shifting every joint by a fraction of the Cartesian delta:
      the arm reports it moved and its joints change, but the geometry is not real.
    """

    CAPABILITIES = RobotCapabilities(
        kind="arm",
        dof=5,
        max_reach_m=0.45,
        payload_kg=0.5,
        has_gripper=True,
        joint_limits_lo=[-math.pi] * 5,
        joint_limits_hi=[math.pi] * 5,
        position_feedback=True,
        extras={"note": "in-memory simulation, no hardware"},
    )

    def __init__(self, *, name: str = "fake_arm_1") -> None:
        super().__init__()
        self._name = name
        self._connected = False
        self._joints_rad: list[float] = list(_HOME_JOINTS_RAD)
        self._gripper_frac: float = 1.0  # 1.0 = fully open

    # RobotBase abstract methods

    def _do_connect(self) -> bool:
        logger.info("FakeArm %r powering on", self._name)
        self._connected = True
        return True

    def _do_disconnect(self) -> None:
        logger.info("FakeArm %r powering off", self._name)
        self._connected = False

    def is_connected(self) -> bool:
        return self._connected

    def emergency_stop(self) -> None:
        """Stop all motion. May be called while another call, such as a move, is still running."""
        # Real hardware would cut motor power here; the in-memory arm has nothing to stop.
        logger.warning("FakeArm %r EMERGENCY STOP", self._name)

    def get_joint_positions(self) -> list[float]:
        self._require_connected()
        return list(self._joints_rad)

    def get_telemetry(self) -> TelemetryFrame:
        self._require_connected()
        pos, quat = self._compute_ee_pose()
        return TelemetryFrame(
            ts=time.time(),
            robot=self._name,
            joints=list(self._joints_rad),
            pose=[*pos.tolist(), *quat.tolist()],
            gripper=1.0 - self._gripper_frac,  # protocol: 0=open, 1=closed
            is_moving=False,
        )

    # ManipulatorMixin

    def move_joints(self, joints: list[float], speed: float = 0.5) -> bool:
        self._require_connected()
        if len(joints) != 5:
            raise ValueError(f"FakeArm expects 5 joint values, got {len(joints)}")

        # Simulate motion time proportional to the largest joint delta.
        max_delta = max(abs(a - b) for a, b in zip(self._joints_rad, joints))
        duration_s = max_delta / max(speed, 1e-3) / (2 * math.pi)  # rough scale
        time.sleep(min(duration_s, 2.0))
        self._joints_rad = list(joints)
        return True

    def move_to_home(self) -> bool:
        return self.move_joints(list(_HOME_JOINTS_RAD))

    def move_to_pose(
        self,
        position: tuple[float, float, float],
        orientation: tuple[float, float, float, float] | None = None,
        speed: float = 0.1,
    ) -> bool:
        """Fake IK: shift each joint by an angle proportional to the Cartesian delta."""
        self._require_connected()
        cur_pos, _ = self._compute_ee_pose()
        delta = np.asarray(position, dtype=float) - cur_pos
        step = 0.5 * delta.mean()  # crude linkage
        new_joints = [j + step for j in self._joints_rad]
        return self.move_joints(new_joints, speed=speed)

    def get_end_effector_pose(self) -> tuple[np.ndarray, np.ndarray]:
        self._require_connected()
        return self._compute_ee_pose()

    def gripper_open(self, width: float | None = None) -> bool:
        self._require_connected()
        self._gripper_frac = 1.0 if width is None else float(width)
        return True

    def gripper_close(self, force: float = 10.0) -> bool:
        self._require_connected()
        self._gripper_frac = 0.0
        return True

    def gripper_get_width(self) -> float:
        self._require_connected()
        return self._gripper_frac

    def _require_connected(self) -> None:
        if not self._connected:
            raise RuntimeError(
                f"FakeArm {self._name!r} is not connected. Call .connect() first."
            )

    def _compute_ee_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Fake FK: a ~40 cm reach modulated by sin/cos of the joint sum, enough to see the tip move."""
        s = sum(self._joints_rad)
        pos = np.array(
            [0.4 * math.cos(s * 0.2), 0.1 * math.sin(s * 0.2), 0.25 + 0.05 * math.sin(s)],
            dtype=float,
        )
        # Fixed downward-facing orientation.
        quat = np.array([0.0, 0.7071, 0.0, 0.7071], dtype=float)
        return pos, quat

class MockCamera(Camera):
    """A minimal Camera stub that returns a synthetic gradient frame.

    Tests frame consumers (recorders, viewers, policies) without opencv or a webcam. It subclasses
    ``Camera`` so ``isolate=True`` attachment can detect its frame shape and allocate an SHM ring.
    """

    def __init__(self, *, name: str = "mock_cam", resolution: tuple[int, int] = (640, 480), fps: float = 30.0) -> None:
        super().__init__(name=name, resolution=resolution, fps=fps)
        self._connected = False
        self._frame_index = 0

    def connect(self) -> bool:
        self._connected = True
        return True

    def disconnect(self) -> None:
        self._connected = False

    def is_connected(self) -> bool:
        return self._connected

    def get_frame(self) -> np.ndarray:
        self._require_connected()
        # The gradient shifts every call so the stream looks live.
        self._frame_index += 1
        w, h = self.resolution
        base = (self._frame_index * 17) % 200
        row = np.linspace(base, base + 55, w, dtype=np.uint8)
        gray = np.tile(row, (h, 1))
        return np.stack([gray, gray, gray], axis=2)

def _register_once() -> None:
    """Register the "fake_arm" slug at import time, as a real adapter package would.

    Re-importing in the same interpreter (e.g. across tests) must not raise.
    """
    try:
        register_adapter(
            "fake_arm",
            FakeArm,
            cmd_port=6001,
            tel_port=6002,
        )
    except RegistrationError as exc:
        logger.debug("FakeArm already registered: %s", exc)

_register_once()

def _demo_in_process() -> None:
    """The default ``load_adapter`` path: the arm runs in this Python process."""
    print("--- isolate=False (in-process, direct method calls, ~1µs per call) ---")
    arm = load_adapter("fake_arm")
    arm.attach_device("wrist_cam", MockCamera(name="wrist_cam"))

    with arm:
        print(f"Home joints: {arm.get_joint_positions()}")
        for i in range(5):
            joints = [0.0] * 5
            joints[i] = 0.3
            arm.move_joints(joints, speed=0.5)
        frame = arm.devices["wrist_cam"].get_reading()
        print(f"Camera frame shape: {frame.shape}, dtype: {frame.dtype}")
        tel = arm.get_telemetry()
        print(f"Telemetry: joints={len(tel.joints)}d, gripper={tel.gripper}")
        m = arm.get_manifest()
        print(f"Manifest: robot={m['robot']['class']}, devices={list(m['devices'])}")
        arm.move_to_home()

    print("Disconnected cleanly.\n")

def _demo_isolated() -> None:
    """The ``isolate=True`` path: same calls, but the arm runs in its own subprocess.

    The arm's SDK and telemetry loop live in a separate interpreter, so they never contend with
    the app for the GIL.
    """
    print("--- isolate=True (subprocess, DEALER↔ROUTER msgpack RPC, ~100µs per call) ---")
    with load_adapter("fake_arm", isolate=True) as arm:
        print(f"Home joints (via RPC): {arm.get_joint_positions()}")
        arm.move_joints([0.1, 0.2, 0.3, 0.4, 0.5], speed=1.0)
        print(f"After move (via RPC):  {arm.get_joint_positions()}")

        # Telemetry arrives on a background SUB thread; no polling needed.
        time.sleep(0.2)
        tel = arm.get_latest_telemetry()
        if tel is not None:
            print(f"Latest telemetry frame: robot={tel['robot']}  joints={tel['joints']}")

        print(f"Manifest: {arm.get_manifest()['robot']}")

    print("Subprocess terminated cleanly.\n")

def _demo() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    _demo_in_process()
    _demo_isolated()

if __name__ == "__main__":
    _demo()

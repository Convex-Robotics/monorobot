"""Interactive AL5D demo: step the arm through home, gripper, base rotation, and an IK move.

Usage: uv run python scripts/demo_al5d.py <port>, the SSC-32U's serial port. The port is never guessed: the first
USB serial port may be a lidar or an SO-101 arm.
"""

import math
import sys
import time

from monorobot.hal.adapters.lynxmotion_al5d import AL5DAdapter

USAGE = "Usage: uv run python scripts/demo_al5d.py <port>  (the SSC-32U's serial port; it is never guessed)"


def pause(msg: str) -> None:
    input(f"\n>>> {msg}  [Press Enter to continue]")

def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(USAGE)
    adapter = AL5DAdapter(port=sys.argv[1])
    if not adapter.connect():
        print("Could not connect to AL5D. Check USB and power.")
        return

    print("=" * 50)
    print("  AL5D Interactive Demo")
    print("=" * 50)

    pause("1. Move to HOME position")
    adapter.move_to_home()
    time.sleep(3.0)
    joints = adapter.get_joint_positions()
    print(f"   Joints: {[f'{j:.2f}' for j in joints]}")
    pos, _ = adapter.get_end_effector_pose()
    print(f"   EEF: x={pos[0]:.3f}, y={pos[1]:.3f}, z={pos[2]:.3f}")

    pause("2. GRIPPER CLOSE")
    adapter.gripper_close()
    time.sleep(1.5)
    print(f"   Gripper width: {adapter.gripper_get_width():.2f} (0=closed)")

    pause("3. GRIPPER OPEN")
    adapter.gripper_open()
    time.sleep(1.5)
    print(f"   Gripper width: {adapter.gripper_get_width():.2f} (1=open)")

    # Base only: shoulder, elbow and wrist hold their home angles, which keeps these moves safe.
    pause("4. BASE ROTATE LEFT (30 degrees)")
    adapter.move_joints([math.pi / 6, math.pi / 2, -math.pi / 2, 0.0], speed=0.2)
    time.sleep(3.0)

    pause("5. BASE ROTATE RIGHT (30 degrees)")
    adapter.move_joints([-math.pi / 6, math.pi / 2, -math.pi / 2, 0.0], speed=0.2)
    time.sleep(3.0)

    pause("6. BASE back to centre")
    adapter.move_joints([0.0, math.pi / 2, -math.pi / 2, 0.0], speed=0.2)
    time.sleep(3.0)

    pause("7. IK MOVE to (0.08, 0.0, 0.35) — well above table")
    result = adapter.move_to_pose((0.08, 0.0, 0.35), speed=0.15)
    if result:
        time.sleep(4.0)
        pos, _ = adapter.get_end_effector_pose()
        print(f"   EEF: x={pos[0]:.3f}, y={pos[1]:.3f}, z={pos[2]:.3f}")
    else:
        print("   IK failed")

    pause("8. Return to HOME and disconnect")
    adapter.move_to_home()
    time.sleep(3.0)
    adapter.disconnect()
    print("\nDone!")

if __name__ == "__main__":
    main()

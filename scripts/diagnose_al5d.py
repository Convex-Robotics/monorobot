"""AL5D servo diagnostic: nudge one SSC-32U channel at a time to map channels and directions.

Usage: uv run python scripts/diagnose_al5d.py <port>, the SSC-32U's serial port. The port is never guessed: the
first USB serial port may be a lidar or an SO-101 arm. Each nudge is 150 µs from centre, about 15 degrees.
"""

import sys
import time

from monorobot.hal.adapters.lynxmotion_al5d.adapter import PULSE_CENTER, SSC32Controller

SMALL_OFFSET = 150
USAGE = "Usage: uv run python scripts/diagnose_al5d.py <port>  (the SSC-32U's serial port; it is never guessed)"


def pause(msg: str) -> None:
    input(f"\n>>> {msg}  [Press Enter]")

def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(USAGE)
    ctrl = SSC32Controller(port=sys.argv[1])
    if not ctrl.open():
        print("Could not open SSC-32U. Check USB and power.")
        return

    print("=" * 60)
    print("  AL5D Servo Channel Diagnostic")
    print("=" * 60)
    print(f"  Centre pulse: {PULSE_CENTER} µs")
    print(f"  Test offset:  ±{SMALL_OFFSET} µs (~15°)")
    print("  Watch which part of the arm moves for each step.")
    print("=" * 60)

    pause("Centre ALL servos (channels 0-5) to 1500 µs")
    ctrl.move_servos({ch: PULSE_CENTER for ch in range(6)}, duration_ms=2000)
    time.sleep(2.5)
    print("   All centred.")

    for ch in range(6):
        pause(f"Channel {ch}: nudge to {PULSE_CENTER + SMALL_OFFSET} µs (+{SMALL_OFFSET})")
        ctrl.set_servo(ch, PULSE_CENTER + SMALL_OFFSET)
        time.sleep(1.5)

        pause(f"Channel {ch}: nudge to {PULSE_CENTER - SMALL_OFFSET} µs (-{SMALL_OFFSET})")
        ctrl.set_servo(ch, PULSE_CENTER - SMALL_OFFSET)
        time.sleep(1.5)

        pause(f"Channel {ch}: back to centre ({PULSE_CENTER} µs)")
        ctrl.set_servo(ch, PULSE_CENTER)
        time.sleep(1.0)

        what = input(f"   What did channel {ch} move? (e.g. base/shoulder/elbow/wrist/gripper/wrist_rotate): ")
        direction = input(
            f"   When pulse INCREASED (+{SMALL_OFFSET}), which way? "
            "(e.g. left/right/up/down/open/close/cw/ccw): "
        )
        print(f"   => Channel {ch}: {what}, +pulse = {direction}")
        print()

    ctrl.close()
    print("\nDone! Use the output above to fix the CH_* channel constants in "
          "monorobot/hal/adapters/lynxmotion_al5d/adapter.py")

if __name__ == "__main__":
    main()

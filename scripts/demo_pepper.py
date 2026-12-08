"""Interactive Pepper demo: posture, waves, hands, head nod, base drive, camera, e-stop.

Usage: PEPPER_IP=192.168.1.20 uv run python scripts/demo_pepper.py. Each setting below can be overridden by an env
var of the same name; INTERACTIVE=0 runs without Enter prompts. Pepper says its IP when the button behind its head
is pressed.
"""

from __future__ import annotations

import os
import sys
import time

from monorobot.hal.adapters.softbank_pepper import PepperAdapter


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        print(f"WARNING: env {name}={os.environ.get(name)!r} is not a number — using default {default}")
        return default

def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "y", "on")


# Joint speeds are a fraction of each joint's max velocity: 0.1 is very slow, 1.0 the max.
JOINT_SPEED = _env_float("JOINT_SPEED", 0.3)
WAVE_SPEED = _env_float("WAVE_SPEED", 0.4)
HEAD_SPEED = _env_float("HEAD_SPEED", 0.15)
POSTURE_SPEED = _env_float("POSTURE_SPEED", 0.5)

# Pepper silently clamps the base to 0.35 m/s linear and 1.0 rad/s yaw.
BASE_LINEAR_SPEED = _env_float("BASE_LINEAR_SPEED", 0.25)
BASE_YAW_SPEED = _env_float("BASE_YAW_SPEED", 0.8)

WAVE_CYCLES = int(_env_float("WAVE_CYCLES", 3))
WAVE_HOLD_S = _env_float("WAVE_HOLD_S", 1.2)
POSTURE_WAIT_S = _env_float("POSTURE_WAIT_S", 2.5)
GRIPPER_WAIT_S = _env_float("GRIPPER_WAIT_S", 1.5)
DRIVE_DURATION_S = _env_float("DRIVE_DURATION_S", 1.0)
STOP_WAIT_S = _env_float("STOP_WAIT_S", 1.0)

INTERACTIVE = _env_bool("INTERACTIVE", True)

# Pepper's arm joints: ShoulderPitch, ShoulderRoll, ElbowYaw, ElbowRoll, WristYaw.
LEFT_WAVE_UP = [-0.5, 0.3, -1.2, -1.0, 0.0]
LEFT_WAVE_DN = [-0.5, 0.3, -1.2, -0.5, 0.0]
RIGHT_WAVE_UP = [-0.5, -0.3, 1.2, 1.0, 0.0]
RIGHT_WAVE_DN = [-0.5, -0.3, 1.2, 0.5, 0.0]

def pause(msg: str) -> None:
    if INTERACTIVE:
        input(f"\n>>> {msg}  [Press Enter to continue]")
    else:
        print(f"\n>>> {msg}")
        time.sleep(1.0)

def wave_arm(adapter: PepperAdapter, side: str, cycles: int = WAVE_CYCLES) -> None:
    view = adapter.get_left_arm() if side == "left" else adapter.get_right_arm()
    up = LEFT_WAVE_UP if side == "left" else RIGHT_WAVE_UP
    dn = LEFT_WAVE_DN if side == "left" else RIGHT_WAVE_DN
    for _ in range(cycles):
        view.move_joints(up, speed=WAVE_SPEED)
        time.sleep(WAVE_HOLD_S)
        view.move_joints(dn, speed=WAVE_SPEED)
        time.sleep(WAVE_HOLD_S)

def main() -> None:
    ip = os.environ.get("PEPPER_IP", "")
    if not ip:
        ip = input("Pepper IP address: ").strip()
    if not ip:
        print("No IP provided — aborting.")
        sys.exit(1)

    adapter = PepperAdapter(
        ip=ip,
        joint_speed=JOINT_SPEED,
        posture_speed=POSTURE_SPEED,
        max_linear_speed_m_s=BASE_LINEAR_SPEED,
        max_yaw_speed_rad_s=BASE_YAW_SPEED,
    )
    if not adapter.connect():
        print("Could not connect to Pepper.  Check WiFi and that it is booted.")
        sys.exit(1)

    print("=" * 50)
    print("  Pepper Interactive Demo")
    print("=" * 50)
    print(f"  IP: {ip}")
    print(f"  Battery: {adapter.get_battery() * 100:.1f}%")
    print(f"  Joint speed: {JOINT_SPEED} | Wave: {WAVE_SPEED} | Base: {BASE_LINEAR_SPEED} m/s")
    print("=" * 50)

    try:
        pause("1. Move to StandInit (home posture)")
        adapter.move_to_home()
        time.sleep(POSTURE_WAIT_S)

        pause("2. Say hello + right-hand wave (simultaneous)")
        adapter.say("Hello!  I am Pepper, and welcome to the monorobot demo.")
        wave_arm(adapter, side="right")
        adapter.move_to_home()
        time.sleep(POSTURE_WAIT_S)

        pause("3. Left hand wave")
        wave_arm(adapter, side="left", cycles=2)
        adapter.move_to_home()
        time.sleep(POSTURE_WAIT_S)

        pause("4. Open both hands")
        adapter.get_left_arm().gripper_open()
        adapter.get_right_arm().gripper_open()
        time.sleep(GRIPPER_WAIT_S)

        pause("5. Close both hands")
        adapter.get_left_arm().gripper_close()
        adapter.get_right_arm().gripper_close()
        time.sleep(GRIPPER_WAIT_S)

        pause("6. Open both hands again")
        adapter.get_left_arm().gripper_open()
        adapter.get_right_arm().gripper_open()
        time.sleep(GRIPPER_WAIT_S)

        pause("7. Nod head")
        # The adapter has no head API; drive HeadPitch through its NAOqi ALMotion proxy.
        adapter._motion.setAngles(["HeadPitch"], [0.25], HEAD_SPEED)
        time.sleep(1.5)
        adapter._motion.setAngles(["HeadPitch"], [-0.25], HEAD_SPEED)
        time.sleep(1.5)
        adapter._motion.setAngles(["HeadPitch"], [0.0], HEAD_SPEED)
        time.sleep(1.5)

        pause(f"8. Drive forward at {BASE_LINEAR_SPEED} m/s for {DRIVE_DURATION_S}s")
        adapter.move_base(BASE_LINEAR_SPEED, 0.0, 0.0)
        time.sleep(DRIVE_DURATION_S)

        pause("9. STOP")
        adapter.stop_base()
        time.sleep(STOP_WAIT_S)

        pause("10. Wave right hand again (after stopping)")
        adapter.say("Here I am!")
        wave_arm(adapter, side="right")
        adapter.move_to_home()
        time.sleep(POSTURE_WAIT_S)

        pause("11. Drive back to starting position")
        adapter.move_base(-BASE_LINEAR_SPEED, 0.0, 0.0)
        time.sleep(DRIVE_DURATION_S)
        adapter.stop_base()
        time.sleep(STOP_WAIT_S)

        pause("12. Capture an image from the top camera")
        img = adapter.capture_image()
        if img is not None:
            print(f"   Captured {img.shape} image from top camera")
            try:
                import cv2
                out_path = "/tmp/pepper_capture.jpg"
                cv2.imwrite(out_path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
                print(f"   Saved to {out_path}")
            except ImportError:
                print("   (install opencv-python to save the image to disk)")
        else:
            print("   Capture failed")

        pause("13. Emergency stop demo (starts a motion, then kills it)")
        adapter.move_base(BASE_LINEAR_SPEED * 0.7, 0.0, 0.0)
        time.sleep(0.3)
        adapter.emergency_stop()
        print("   Stopped.  Stiffness is now 0 (Pepper will droop — that is safe).")
        time.sleep(1.0)

        pause("14. Wake back up, say goodbye, return to StandInit")
        # emergency_stop() leaves body stiffness at 0; wake_up() restores it before any move.
        adapter.wake_up()
        adapter.move_to_home()
        time.sleep(POSTURE_WAIT_S + 1.0)
        adapter.say("Demo complete. Goodbye!")
        time.sleep(3.0)

    finally:
        adapter.disconnect()
        print("\nDone!  Pepper is at rest.")

if __name__ == "__main__":
    main()

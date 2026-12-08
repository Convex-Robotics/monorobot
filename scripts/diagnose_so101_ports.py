#!/usr/bin/env python3
"""Identify which USB port is which SO-101 arm; leader and follower look identical over USB.

Run with SO101_PORT_A and SO101_PORT_B set, then move one arm at a time by hand. Both ports open with the leader
adapter, which never enables torque: the arm that moves freely is the leader, the one that resists the follower.
"""

from __future__ import annotations

import math
import os
import sys
import time

from monorobot.hal.adapters.hf_so101.leader import SO101LeaderAdapter


def _die(msg: str) -> None:
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(1)

def main() -> None:
    port_a = os.environ.get("SO101_PORT_A")
    port_b = os.environ.get("SO101_PORT_B")
    if not port_a or not port_b:
        _die(
            "Set SO101_PORT_A and SO101_PORT_B env vars to the two USB ports "
            "of your SO-101 arms. Use `uv run lerobot-find-port` to discover them."
        )

    print(f"Opening {port_a} as adapter A (leader-style, torque OFF)…")
    a = SO101LeaderAdapter(
        port=port_a,
        robot_id="diagnose_a",
        calibrate_on_connect=False,
        require_calibration=False,
        use_default_calibration=True,
    )
    if not a.connect():
        _die(f"Could not connect to {port_a}. Is it plugged in? Right port?")

    print(f"Opening {port_b} as adapter B (leader-style, torque OFF)…")
    b = SO101LeaderAdapter(
        port=port_b,
        robot_id="diagnose_b",
        calibrate_on_connect=False,
        require_calibration=False,
        use_default_calibration=True,
    )
    if not b.connect():
        a.disconnect()
        _die(f"Could not connect to {port_b}. Is it plugged in? Right port?")

    print()
    print("=" * 90)
    print(f"  PORT A: {port_a}")
    print(f"  PORT B: {port_b}")
    print("=" * 90)
    print()
    print("Now MOVE ONE ARM BY HAND at a time and watch which side changes.")
    print("Printing joint positions in DEGREES every 0.3s. Ctrl+C to stop.")
    print()
    print(
        f"{'time':>5}   "
        f"{'A: shoulder_pan lift  elbow  wrist  wroll':^45}   "
        f"{'B: shoulder_pan lift  elbow  wrist  wroll':^45}"
    )
    print("-" * 105)

    t0 = time.time()
    try:
        while True:
            try:
                a_pos = a.get_joint_positions()
                b_pos = b.get_joint_positions()
            except Exception as e:  # noqa: BLE001
                print(f"read error: {e}")
                time.sleep(0.3)
                continue

            a_str = " ".join(f"{math.degrees(v):+7.1f}" for v in a_pos)
            b_str = " ".join(f"{math.degrees(v):+7.1f}" for v in b_pos)
            print(
                f"{time.time() - t0:5.1f}   A:  {a_str}     "
                f"B:  {b_str}",
                flush=True,
            )
            time.sleep(0.3)
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        a.disconnect()
        b.disconnect()

if __name__ == "__main__":
    main()

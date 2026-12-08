#!/usr/bin/env python3
"""Benchmark isolated-device frame delivery over shared memory against an in-process baseline.

Uses MockCamera from the FakeArm example, so no hardware is needed. Measures:

- **SHM latest_frame() rate**: consumer-side reads per second; bounds the app's inference loop.
- **Frame-to-frame delivery gap**: how quickly a newly published frame reaches the consumer.
- **Cold start**: attach_device to the first non-None latest_frame().

Run:

    python scripts/bench_devices.py [--seconds 3]
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

# Importing fake_arm also registers the "fake_arm" adapter.
from examples.custom_robot.fake_arm import MockCamera  # noqa: E402
from monorobot.hal.registry import load_adapter  # noqa: E402


def _pctile(xs, q):
    xs = sorted(xs)
    return xs[min(int(len(xs) * q), len(xs) - 1)]

def bench_shm_read_rate(cam, seconds: float) -> dict:
    end = time.perf_counter() + seconds
    n = 0
    while time.perf_counter() < end:
        cam.latest_frame()
        n += 1
    return {"calls_per_s": n / seconds, "total_calls": n}

def bench_frame_freshness(cam, seconds: float) -> dict:
    end = time.perf_counter() + seconds
    last_seq = 0
    gaps = []
    last_change = time.perf_counter()
    while time.perf_counter() < end:
        _, seq = cam.latest_frame()
        if seq != last_seq and last_seq != 0:
            now = time.perf_counter()
            gaps.append(now - last_change)
            last_change = now
        last_seq = seq
    return {
        "num_transitions": len(gaps),
        "median_ms": statistics.median(gaps) * 1000 if gaps else 0,
        "p95_ms": _pctile(gaps, 0.95) * 1000 if gaps else 0,
        "max_ms": max(gaps) * 1000 if gaps else 0,
    }

def bench_cold_start(runs: int = 3) -> dict:
    latencies = []
    for _ in range(runs):
        arm = load_adapter("fake_arm", isolate=True)
        try:
            t0 = time.perf_counter()
            arm.attach_device("cam", MockCamera(name="cam"))
            cam = arm.devices["cam"]
            while True:
                frame, seq = cam.latest_frame()
                if frame is not None:
                    break
                if time.perf_counter() - t0 > 5:
                    raise RuntimeError("first-frame wait exceeded 5s")
                time.sleep(0.005)
            latencies.append(time.perf_counter() - t0)
        finally:
            arm.close()
    return {
        "n": len(latencies),
        "mean_ms": statistics.mean(latencies) * 1000,
        "min_ms": min(latencies) * 1000,
        "max_ms": max(latencies) * 1000,
    }

def bench_inprocess_baseline(seconds: float) -> dict:
    cam = MockCamera(name="cam_direct")
    cam.connect()
    try:
        end = time.perf_counter() + seconds
        n = 0
        while time.perf_counter() < end:
            cam.get_frame()
            n += 1
        return {"frames_per_s": n / seconds}
    finally:
        cam.disconnect()

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=3.0)
    args = parser.parse_args()

    print("=" * 70)
    print("monorobot isolated-device benchmark")
    print("=" * 70)
    print()

    print("### In-process baseline — MockCamera called directly")
    b = bench_inprocess_baseline(args.seconds)
    print(f"  {b['frames_per_s']:,.0f} frames/s (single-thread direct call)")
    print()

    print("### Cold start (attach_device → first SHM frame)")
    cs = bench_cold_start(runs=3)
    print(f"  mean {cs['mean_ms']:.0f}ms  min {cs['min_ms']:.0f}ms  "
          f"max {cs['max_ms']:.0f}ms  (n={cs['n']})")
    print()

    print("### Sustained SHM latest_frame() rate")
    arm = load_adapter("fake_arm", isolate=True)
    try:
        arm.attach_device("cam", MockCamera(name="cam"))
        cam = arm.devices["cam"]
        time.sleep(0.2)

        r = bench_shm_read_rate(cam, args.seconds)
        print(f"  latest_frame(): {r['calls_per_s']:,.0f} calls/s "
              f"({r['total_calls']} total in {args.seconds}s)")

        f = bench_frame_freshness(cam, args.seconds)
        print(f"  frame-to-frame gap (seen at consumer):  "
              f"median={f['median_ms']:.1f}ms  p95={f['p95_ms']:.1f}ms  "
              f"max={f['max_ms']:.1f}ms  (n={f['num_transitions']})")
    finally:
        arm.close()

    print()
    print("=" * 70)
    print("Interpretation:")
    print("- latest_frame() throughput should be O(100k-1M/s) — SHM is memcpy speed")
    print("- Median frame-to-frame gap should be near tel_hz period (16.7ms @ 60Hz)")
    print("- Cold start ~200-400ms — TWO subprocess spawns (arm + camera)")
    print("=" * 70)
    return 0

if __name__ == "__main__":
    sys.exit(main())

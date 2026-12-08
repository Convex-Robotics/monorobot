#!/usr/bin/env python3
"""Benchmark the isolate=True overhead versus in-process adapter calls.

Runs against the FakeArm example so no hardware is needed. Measures:

- **RPC round-trip latency** (isolate=True vs isolate=False) for a fast method
  (``get_joint_positions``).
- **Sustained method-call throughput** at max rate.
- **Telemetry frame arrival rate + jitter** under load.
- **Cold start**: ``load_adapter(isolate=True)`` to the first successful RPC.

Run:

    python scripts/bench_isolate.py [--iters 5000] [--throughput-s 2] [--telemetry-s 2]
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from examples.custom_robot.fake_arm import FakeArm  # noqa: E402
from monorobot.hal.registry import load_adapter  # noqa: E402


def _pctile(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    k = int(len(xs) * q)
    return xs[min(k, len(xs) - 1)]

def _format_us(seconds: float) -> str:
    return f"{seconds * 1e6:.1f}µs"

def bench_latency(arm, iters: int, warmup: int = 100) -> dict:
    for _ in range(warmup):
        arm.get_joint_positions()

    samples = []
    for _ in range(iters):
        t0 = time.perf_counter()
        arm.get_joint_positions()
        samples.append(time.perf_counter() - t0)

    return {
        "n": iters,
        "mean": statistics.mean(samples),
        "median": statistics.median(samples),
        "p50": _pctile(samples, 0.50),
        "p95": _pctile(samples, 0.95),
        "p99": _pctile(samples, 0.99),
        "min": min(samples),
        "max": max(samples),
    }

def bench_throughput(arm, seconds: float = 2.0) -> float:
    deadline = time.perf_counter() + seconds
    count = 0
    while time.perf_counter() < deadline:
        arm.get_joint_positions()
        count += 1
    return count / seconds

def bench_telemetry_isolated(arm, seconds: float = 2.0) -> dict:
    arrivals: list[float] = []

    def on_frame(_frame):
        arrivals.append(time.perf_counter())

    arm.subscribe_telemetry(on_frame)
    time.sleep(seconds)
    arm.unsubscribe_telemetry(on_frame)

    if len(arrivals) < 2:
        return {"frames": len(arrivals), "hz": 0.0, "jitter_ms_p95": 0.0}

    intervals = [arrivals[i] - arrivals[i - 1] for i in range(1, len(arrivals))]
    return {
        "frames": len(arrivals),
        "hz": len(arrivals) / seconds,
        "jitter_ms_median": statistics.median(intervals) * 1000,
        "jitter_ms_p95": _pctile(intervals, 0.95) * 1000,
        "jitter_ms_max": max(intervals) * 1000,
    }

def bench_cold_start(n: int = 3) -> dict:
    samples = []
    for _ in range(n):
        t0 = time.perf_counter()
        arm = load_adapter("fake_arm", isolate=True)
        arm.get_joint_positions()
        cold_start = time.perf_counter() - t0
        samples.append(cold_start)
        arm.close()
    return {
        "n": len(samples),
        "mean_s": statistics.mean(samples),
        "min_s": min(samples),
        "max_s": max(samples),
    }

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iters", type=int, default=5000,
                        help="Latency samples per condition (default 5000)")
    parser.add_argument("--throughput-s", type=float, default=2.0)
    parser.add_argument("--telemetry-s", type=float, default=2.0)
    args = parser.parse_args()

    print("=" * 70)
    print("monorobot isolate=True benchmark")
    print("=" * 70)
    print(f"Iters: {args.iters}   throughput sample: {args.throughput_s}s   "
          f"telemetry sample: {args.telemetry_s}s")
    print()

    print("### Cold start (load_adapter → first RPC)")
    cs = bench_cold_start(n=3)
    print(f"  mean {cs['mean_s']*1000:.0f}ms   min {cs['min_s']*1000:.0f}ms   "
          f"max {cs['max_s']*1000:.0f}ms   (n={cs['n']})")
    print()

    print("### Baseline — isolate=False (in-process, direct method call)")
    inproc = FakeArm()
    inproc.connect()
    try:
        lat = bench_latency(inproc, iters=args.iters)
        tp = bench_throughput(inproc, seconds=args.throughput_s)
    finally:
        inproc.disconnect()
    print(f"  latency  mean={_format_us(lat['mean'])}  median={_format_us(lat['median'])}  "
          f"p95={_format_us(lat['p95'])}  p99={_format_us(lat['p99'])}  "
          f"max={_format_us(lat['max'])}")
    print(f"  throughput {tp:,.0f} calls/s")
    print()

    print("### isolate=True (subprocess + ROUTER/DEALER + msgspec+msgpack)")
    arm = load_adapter("fake_arm", isolate=True)
    try:
        lat = bench_latency(arm, iters=args.iters)
        tp = bench_throughput(arm, seconds=args.throughput_s)
        tel = bench_telemetry_isolated(arm, seconds=args.telemetry_s)
    finally:
        arm.close()

    print(f"  latency  mean={_format_us(lat['mean'])}  median={_format_us(lat['median'])}  "
          f"p95={_format_us(lat['p95'])}  p99={_format_us(lat['p99'])}  "
          f"max={_format_us(lat['max'])}")
    print(f"  throughput {tp:,.0f} calls/s")
    print(f"  telemetry  {tel['frames']} frames over {args.telemetry_s}s "
          f"({tel['hz']:.1f} Hz)")
    print(f"    inter-frame  median={tel['jitter_ms_median']:.1f}ms  "
          f"p95={tel['jitter_ms_p95']:.1f}ms  max={tel['jitter_ms_max']:.1f}ms")
    print()

    print("=" * 70)
    print("Interpretation guide:")
    print("- Latency p95 < 100µs on ipc:// (Linux) or ~150µs on tcp:// (macOS)")
    print("  → 60 Hz control has ~0.6% frame budget spent on RPC. Fine.")
    print("- p95 > 500µs → transport or msgspec regression; investigate.")
    print("- Telemetry Hz should be within ~5% of the configured tel_hz (60 by default).")
    print("=" * 70)
    return 0

if __name__ == "__main__":
    sys.exit(main())

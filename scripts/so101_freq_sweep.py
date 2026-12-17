"""Compare read-only serial polling latency and errors across frequencies in WSL."""
import argparse
from datetime import datetime
import json
import subprocess
import time

import numpy as np

from so101_act_preview import PORT, ROOT, check_passive, make_bus, positions
from so101_elbow_probe import read_raw

REGISTERS = ("Torque_Enable", "Status", "Present_Current", "Present_Position")
DEFAULT_MODES = (
    ("20hz", 1.0 / 20.0),
    ("30hz", 1.0 / 30.0),
    ("60hz", 1.0 / 60.0),
    ("unpaced_2ms", None),
)


def check_serial_port():
    """Verify the follower serial device exists and is not held by another process."""
    if not PORT.is_char_device():
        raise RuntimeError(f"WSL 串口不存在：{PORT}")
    if subprocess.run(["fuser", str(PORT.resolve())], capture_output=True).returncode != 1:
        raise RuntimeError(f"请先停止占用串口的程序：{PORT}")


def safe_check_passive(bus):
    """Verify all six torques are 0, allowing one drain-and-retry if a stale packet is in RX."""
    try:
        check_passive(bus)
    except ConnectionError:
        time.sleep(0.05)
        check_passive(bus)


def measure_tier(bus, seconds, target_period, tier_out, registers=REGISTERS, num_retry=0, max_failures=30):
    """Poll read-only registers for `seconds` and record read/cycle latency and errors."""
    read_ms = tier_out["read_ms"] = []
    cycle_ms = tier_out["cycle_ms"] = []
    failures = tier_out["failures"] = []
    tier_out["target_period_ms"] = None if target_period is None else round(target_period * 1000.0, 2)
    safe_check_passive(bus)
    start = last = time.perf_counter()
    next_tick = start
    while time.perf_counter() - start < seconds:
        t0 = time.perf_counter()
        failed = False
        for key in registers:
            try:
                values = [bus.sync_read(key, normalize=False, num_retry=num_retry)[k] for k in bus.motors]
            except (ConnectionError, OSError, RuntimeError) as exc:
                failures.append(
                    dict(t=round(time.perf_counter() - start, 4), register=key, error=str(exc))
                )
                time.sleep(0.02)
                safe_check_passive(bus)
                if len(failures) >= max_failures:
                    tier_out["samples"] = len(cycle_ms)
                    raise
                failed = True
                break
            if key in ("Torque_Enable", "Status") and any(values):
                raise RuntimeError(f"Unexpected {key}: {values}")
        t1 = time.perf_counter()
        if not failed:
            read_ms.append((t1 - t0) * 1000.0)
        cycle_ms.append((t1 - last) * 1000.0)
        last = t1
        if target_period is None:
            time.sleep(0.002)
        else:
            next_tick += target_period
            delay = next_tick - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                next_tick = time.perf_counter()
    safe_check_passive(bus)
    tier_out["samples"] = len(cycle_ms)
    return tier_out


def summarize(name, tier):
    """Compute percentile and threshold summary for one polling tier."""
    r = np.asarray(tier["read_ms"], dtype=np.float64)
    c = np.asarray(tier["cycle_ms"], dtype=np.float64)
    return dict(
        name=name,
        samples=tier["samples"],
        failures=len(tier["failures"]),
        read_p50=round(float(np.percentile(r, 50)), 2) if len(r) else None,
        read_p95=round(float(np.percentile(r, 95)), 2) if len(r) else None,
        read_p99=round(float(np.percentile(r, 99)), 2) if len(r) else None,
        read_max=round(float(np.max(r)), 2) if len(r) else None,
        read_over_20ms=int(np.sum(r > 20.0)) if len(r) else 0,
        read_over_40ms=int(np.sum(r > 40.0)) if len(r) else 0,
        cycle_p50=round(float(np.percentile(c, 50)), 2) if len(c) else None,
        cycle_p95=round(float(np.percentile(c, 95)), 2) if len(c) else None,
        cycle_max=round(float(np.max(c)), 2) if len(c) else None,
        cycle_over_40ms=int(np.sum(c > 40.0)) if len(c) else 0,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=12.0)
    parser.add_argument("--timeout-ms", type=int, default=50)
    parser.add_argument("--num-retry", type=int, default=0)
    parser.add_argument("--single-pos", action="store_true")
    parser.add_argument("--modes", nargs="+", default=[m[0] for m in DEFAULT_MODES])
    args = parser.parse_args()

    mode_map = dict(DEFAULT_MODES)
    selected_modes = [(m, mode_map[m]) for m in args.modes]
    registers = ("Present_Position",) if args.single_pos else REGISTERS

    check_serial_port()
    bus = make_bus()
    bus.default_timeout = args.timeout_ms
    tiers = {}
    summaries = []
    path = ROOT / "outputs/preview" / datetime.now().strftime("freq_sweep_%Y%m%d_%H%M%S.json")
    try:
        with positions(bus):
            for name, period in selected_modes:
                tier = tiers[name] = {}
                measure_tier(bus, args.seconds, period, tier, registers=registers, num_retry=args.num_retry)
                s = summarize(name, tier)
                summaries.append(s)
                print(s, flush=True)
    finally:
        report = dict(
            port=str(PORT),
            seconds_per_tier=args.seconds,
            timeout_ms=args.timeout_ms,
            num_retry=args.num_retry,
            registers=list(registers),
            summaries=summaries,
            tiers=tiers,
        )
        path.write_text(json.dumps(report, allow_nan=False) + "\n")
        print("SAVED:", path)


if __name__ == "__main__":
    main()

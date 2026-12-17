"""Disk-only ACT 011250 diagnostic. No target export or hardware interface."""
import json
from pathlib import Path

import numpy as np

from so101_calibrated_range import AXES, calibrated_range, load_calibration
from so101_demo_contrast import first_three

ROOT = Path(__file__).resolve().parents[1] / "outputs"
RUN = ROOT / "train/so101_act_50_relative"
SOURCE = ROOT / "preview/arm_shadow_20261213_160237.json"


def variants(x, state, bounds):
    """Compare relative chunks. Hold the three affected axes against inward motion."""
    lo, hi = (v - state[:, None] for v in bounds)
    if not np.isfinite(x).all() or not np.isfinite(state).all() or (lo > 0).any() or (hi < 0).any():
        raise ValueError("Invalid chunk or starting state")
    yield "raw", x
    yield "clip", np.clip(x, lo, hi)
    anchored = x.copy()
    anchored[:, :, [1, 2, 5]] -= x[:, :1, [1, 2, 5]] * np.maximum(1-np.arange(100)/30, 0)[None, :, None]
    yield "fade_raw", anchored
    yield "fade_clip", np.clip(anchored, lo, hi)
    lo[:, :, [1, 5]] = 0
    hi[:, :, 2] = 0
    yield "hold", np.clip(x, lo, hi)


def events(x):
    return {name: [first_three(row) for row in mask] for name, mask in (
        ("start", x[:, :, 2] <= -2), ("lift2", x[:, :, 1] >= 2),
        ("elbow60", x[:, :, 2] <= -60), ("elbow90", x[:, :, 2] <= -90),
        ("grip20", x[:, :, 5] >= 20))}


def startup(x, state, bounds, truth=None):
    target = x + state[:, None]
    bad = (target < bounds[0]-1e-8) | (target > bounds[1]+1e-8)
    away = (x[:, :, 1] > 0) & (x[:, :, 2] < 0) & ~bad.any(2)
    jumps = abs(np.diff(x, axis=1, prepend=np.zeros_like(x[:, :1])))
    r = dict(n=len(x), first_bad=bad[:, 0].any(1).sum().item(),
             first30_bad_steps=bad[:, :30].any(2).sum().item(),
             full_bad_steps=bad.any(2).sum().item(),
             first_median=np.median(x[:, 0], 0).tolist(),
             first30_peak_step=jumps[:, :30].max((0, 1)).tolist(),
             first_away_window=[first_three(row) for row in away], events=events(x))
    if truth is not None:
        for n in (1, 30, 100):
            err = abs(x[:, :n]-truth[:, :n])
            r[f"mae{n}"] = err.mean((0, 1)).tolist()
            r[f"arm{n}"] = float(err[:, :, :5].mean())
    return r


def align(x, duration):
    starts = events(x[:, :100])["start"]
    ids = [i for i, t in enumerate(starts) if t is not None and t+duration <= x.shape[1]]
    if not ids:
        raise ValueError("No covered onset windows")
    return np.array(ids), np.stack([x[i, starts[i]:starts[i]+duration] for i in ids])


def warp(x, shift):
    # Preserve onset and the two-second endpoint. No extrapolation.
    grid = np.interp(np.arange(61), [0, 30, 60], [0, 30+shift, 60])
    left = grid.astype(int)
    return x[:, left] + (x[:, np.ceil(grid).astype(int)]-x[:, left])*(grid-left)[None, :, None]


def retime(x, onset, shift, timing=None):
    """Map each predicted onset to a training-only reference on the recording clock."""
    if not 0 < onset <= 39 or abs(shift) > 9:
        raise ValueError("Unsupported time map")
    rows = []
    for row, t in zip(x, events(x if timing is None else timing)["start"], strict=True):
        if t is None or t == 0 or t+60 >= len(row):
            raise ValueError("Insufficient predicted coverage")
        grid = np.interp(np.arange(100), [0, onset, onset+30, onset+60],
                         [0, t, t+30+shift, t+60])
        grid[onset+60:] = t+np.arange(60, 100-onset)
        if grid[-1] >= len(row):
            raise ValueError("Would require extrapolation")
        rows.append(np.stack([np.interp(grid, np.arange(len(row)), col) for col in row.T], 1))
    return np.stack(rows)


def limit_steps(x, step):
    """Apply the existing training percentile at 30 Hz, starting at zero offset."""
    out = np.empty_like(x)
    prev = np.zeros_like(x[:, 0])
    for i in range(x.shape[1]):
        prev = out[:, i] = np.clip(x[:, i], prev-step, prev+step)
    return out


def compare(x, y):
    err = abs(x-y)
    out = dict(mae=err.mean((0, 1)).tolist(), arm=float(err[:, :, :5].mean()),
               arm_per_episode=err[:, :, :5].mean((1, 2)).tolist(),
               signed30_median=np.median(x[:, 30]-y[:, 30], 0).tolist(),
               peak_step=abs(np.diff(x, axis=1)).max((0, 1)).tolist())
    for name, times in events(x).items():
        ref = events(y)[name]
        out[name] = [None if i is None or j is None else i-j for i, j in zip(times, ref)]
    return out


def main():
    frames = json.loads(SOURCE.read_text())["frames"]
    state = np.array([f["state"] for f in frames])
    live = np.array([f["full_chunk"] for f in frames])
    if live.shape != (160, 100, 6) or np.ptp(state, 0).max() != 0:
        raise ValueError("Expected stationary preview")
    with np.load(RUN/"corrected_011250.npz") as a, np.load(RUN/"predictions_011250.npz") as b:
        ids, fr = a["ids"], a["frames"]
        val = np.array(json.loads((RUN/"correction_011250.json").read_text())["validation_ids"])
        idx = b["indices"]
        if not np.array_equal(idx, np.flatnonzero(np.isin(ids, val))) or not np.array_equal(ids[idx][fr[idx]==0], val):
            raise ValueError("Validation indices")
        early = fr < 200
        if not (np.array_equal(ids[early], np.repeat(np.arange(50), 200))
                and np.array_equal(fr[early], np.tile(np.arange(200), 50))
                and np.allclose(a["timestamp"][early], fr[early]/30, atol=.001)):
            raise ValueError("Episode order or timing")
        start = a["state"][fr==0]
        demos = a["truth"][early].reshape(50, 200, 6)-start[:, None]
        pred = b["chunks"][fr[idx]==0]-start[val, None]
    train = np.setdiff1d(np.arange(50), val)
    bounds = calibrated_range(load_calibration())
    report = dict(source=SOURCE.name, axes=AXES, validation=val.tolist(), fps=30,
                  calibration=np.array(bounds).tolist(), demo_events=events(demos[:, :100]))
    for group, x, s, y in (("static", live, state, None), ("paired", pred, start[val], demos[val])):
        report[group] = {k: startup(z, s, bounds, y) for k, z in variants(x, s, bounds)}
        for k, r in report[group].items():
            print(group, k, r["first_bad"], r["first30_bad_steps"], r["full_bad_steps"],
                  r.get("arm1"), r.get("arm30"), np.round(r.get("mae30", []), 2))
    # Fit one shared time map using static predictions and training demonstrations only.
    train_i, ref = align(demos[train], 61)
    live_i, aligned = align(live, 61)
    template = np.median(aligned, 0, keepdims=True)
    costs = {j: float(abs(warp(template, j)[:, :, :5]-ref[:, :, :5]).mean()) for j in range(-9, 10)}
    shift = min(costs, key=costs.get)
    report.update(train_used=train[train_i].tolist(), static_used=len(live_i), fit=costs, shift=shift)
    val_i, target = align(demos[val], 61)
    pred_i, estimate = align(pred, 61)
    common, p, q = np.intersect1d(pred_i, val_i, return_indices=True)
    report["paired_used"] = val[common].tolist()
    report["static_reference"] = val[val_i].tolist()
    print("shift", shift, "train", len(ref), "static", len(aligned), "paired", val[common])
    for name, x, y in (("static_vs_val", np.repeat(template, len(target), 0), target),
                       ("paired_vs_val", estimate[p], target[q])):
        report[name] = {}
        for mode, z in (("onset", x), ("warped", warp(x, shift))):
            r = report[name][mode] = compare(z, y)
            print(name, mode, r["arm"], np.round(r["mae"], 2), np.round(r["peak_step"], 2),
                  r["elbow60"], r["grip20"])
    onset = int(np.median([report["demo_events"]["start"][i] for i in train[train_i]]))
    report["reference_onset"] = onset
    step = np.array(json.loads((RUN/"correction_011250.json").read_text())["bounds"]["step"])
    report["step"] = step.tolist()
    for name, x, s in (("paired_clock", pred, start[val]), ("static_clock", live, state)):
        report[name] = {}
        for k, z in variants(x, s, bounds):
            if k == "fade_raw":
                continue
            modes = {"original": z, "start": retime(z, onset, 0), "both": retime(z, onset, shift)}
            if k == "fade_clip":
                modes["raw_clock"] = retime(z, onset, shift, x)
            if k == "hold":
                modes["limited"] = limit_steps(modes["both"], step)
            for mode, data in modes.items():
                r = startup(data, s, bounds)
                jumps = abs(np.diff(data, axis=1, prepend=np.zeros_like(data[:, :1])))
                over = (jumps > step+1e-8).any(2)
                r.update(over_steps=int(over.sum()), over_chunks=int(over.any(1).sum()),
                         max_step=jumps.max((0, 1)).tolist())
                r["event_medians"] = {}
                for key, values in r.pop("events").items():
                    valid = [v for v in values if v is not None]
                    r["event_medians"][key] = float(np.median(valid)) if valid else None
                r.pop("first_away_window")
                if name == "paired_clock":
                    r.update(compare(data, demos[val, :100]))
                    print(k, mode, round(r["arm"], 3), np.round(r["mae"], 2),
                          np.median(r["start"]), np.median(r["elbow60"]), r["grip20"])
                report[name][k+"_"+mode] = r
    SOURCE.with_suffix(".alignment.json").write_text(json.dumps(report, allow_nan=False, indent=2)+"\n")


if __name__ == "__main__":
    main()

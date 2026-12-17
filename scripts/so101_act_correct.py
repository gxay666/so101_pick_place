"""Disk-only SO-101 replay. Never use diagnostic trajectories as motor commands."""
import csv
import json

import numpy as np
import pyarrow.parquet as pq

from so101_act_first50 import CACHE, ROOT
from so101_act_replay import OUTPUTS, RELATIVE_RUN, VAL, metrics, replay, screen
from so101_calibrated_range import AXES, calibrated_range, load_calibration, margins, range_report
from so101_check_bc import limits

PREVIEW = OUTPUTS / "preview/act_relative_011250_20261212_222711_664841.csv"


def correct(raw, state, t, bounds):
    """Enforce calibration and slew. Independently flag tracking conflicts for review."""
    low, high, offset, step = bounds
    if raw.shape != state.shape or raw.shape != (len(t), 6) or not len(t):
        raise ValueError("Unaligned episode")
    if (margins(state, (low, high)) < 0).any():
        raise ValueError("State outside calibration")
    margins(raw, (low, high))
    dt = np.r_[1/30, np.diff(t)]
    if not np.isfinite(dt).all() or (dt <= 0).any() or (dt > 2/30).any():
        raise ValueError("Invalid timing")
    delta = step * np.minimum(1, dt[:, None]*30)
    out = np.empty_like(raw, dtype=float)
    prev = state[0]
    for i, x in enumerate(raw):
        left = np.maximum(low, prev-delta[i])
        right = np.minimum(high, prev+delta[i])
        prev = out[i] = np.clip(x, left, right)
    return out, delta


def analyze(episodes, bounds, strict_bounds=None):
    low, high, offset, step = bounds
    stops = {}
    rows = []
    episode_ids = []
    for ep, raw, state, t, truth in episodes:
        episode_ids.append(ep)
        out, delta = correct(raw, state, t, bounds)
        strict, stop = screen(raw, state, t, strict_bounds or bounds)
        if stop:
            stops[str(ep)] = stop
            # Never substitute a diagnostic target for a rejected episode.
            strict = np.full_like(out, np.nan)
        rows.append((raw, out, state, delta, truth, strict))
    raw, out, state, delta, truth, strict = [np.concatenate(col) for col in zip(*rows)]

    def describe(k):
        x = (raw, out, state, delta, truth, strict)[k]
        jumps = np.concatenate([abs(np.diff(r[k], axis=0, prepend=r[2][:1])) for r in rows])
        over = jumps > delta + 1e-8
        lag = abs(x-state) > offset + 1e-8
        result = dict(changed_frames=int((abs(x-raw)>1e-8).any(1).sum()),
                      ranges=range_report(x, (low, high)), step_frames=int(over.any(1).sum()),
                      step_max=jumps.max(0).tolist(), offset_frames=int(lag.any(1).sum()),
                      offset_by_axis=lag.sum(0).tolist(),
                      elbow_min_margin=float(margins(x, (low, high))[:, 2].min()))
        if truth.size:
            boundary = np.concatenate([np.arange(len(r[0])) for r in rows])
            for name, mask in (("first_second", boundary < 30),
                               ("block100_switch", (boundary > 0) & (boundary % 100 == 0))):
                if mask.any():
                    result[name] = dict(frames=int(mask.sum()),
                                        elbow_min_margin=float(margins(x[mask], (low, high))[:,2].min()),
                                        max_arm_jump=float(jumps[mask,:5].max()))
            result.update(metrics([(r[k], r[4]) for r in rows]))
            # Look for abrupt direction changes without crossing episode boundaries.
            worst = {}
            for ep, row in zip(episode_ids, rows, strict=True):
                arm = row[k][:,:5]
                for label, values, start in (
                    ("peak_error", abs(arm-row[4][:,:5]), 0),
                    ("peak_step_change", abs(np.diff(arm, n=2, axis=0)), 2),
                ):
                    if values.size and (label not in worst or values.max() > worst[label]["degrees"]):
                        i, j = np.unravel_index(values.argmax(), values.shape)
                        worst[label] = dict(episode=int(ep), frame=int(i+start), axis=AXES[j],
                                            degrees=float(values[i,j]), targets=arm[i:i+start+1,j].tolist())
            result.update(worst)
            closed = truth[:,5] <= 1
            if closed.any():
                result["near_closed_mae"] = float(abs(x[closed,5]-truth[closed,5]).mean())
        return result

    return dict(episodes=len(rows), frames=len(raw), raw=describe(0), corrected=describe(1),
                strict_stops=stops,
                strict=None if stops else describe(5)), out, strict


def main():
    table = pq.read_table(ROOT / "data").sort_by("index")
    meta = json.loads((ROOT / "meta/info.json").read_text())
    for key in ("action", "observation.state"):
        if meta["features"][key]["names"] != [a+".pos" for a in AXES]:
            raise ValueError("Axis order mismatch")
    ids, frames, t = [table[k].to_numpy() for k in ("episode_index", "frame_index", "timestamp")]
    state, truth = [np.asarray(table[k].to_pylist()) for k in ("observation.state", "action")]
    if meta["fps"] != 30 or not np.array_equal(np.unique(ids), np.arange(50)) or np.any(np.diff(ids)<0):
        raise ValueError("Unexpected dataset")
    cal = calibrated_range(load_calibration())
    margins(truth, cal)
    low, high, offset, step = limits(state, truth, ids, VAL)
    bounds = (*cal, offset, step)
    strict_bounds = (np.maximum(low, cal[0]), np.minimum(high, cal[1]), offset, step)
    if np.any(strict_bounds[0] >= strict_bounds[1]):
        raise ValueError("Empty training/calibration intersection")
    report = dict(checkpoint=11250, axes=AXES, validation_ids=VAL,
                  bounds=dict(zip(("low","high","offset","step"), [x.tolist() for x in bounds])),
                  strict_low=strict_bounds[0].tolist(), strict_high=strict_bounds[1].tolist(),
                  note="corrected uses calibration and step. strict adds training range and state offset.")
    with PREVIEW.open() as f:
        rows = list(csv.DictReader(f))
    s, p = [np.array([[float(r[key+a]) for a in AXES] for r in rows]) for key in ("state.", "pred.")]
    seconds = np.array([float(r["seconds"]) for r in rows])
    report["static"], _, _ = analyze([(0,p,s,seconds,np.empty(0))], bounds, strict_bounds)
    idx = np.flatnonzero(np.isin(ids, VAL))
    with np.load(RELATIVE_RUN / "predictions_011250.npz") as old:
        chunks = old["chunks"]
        if not np.array_equal(old["indices"], idx):
            raise ValueError("Validation alignment mismatch")

    def episodes(values, selected):
        for ep in selected:
            mask = ids == ep
            if not np.array_equal(frames[mask], np.arange(mask.sum())):
                raise ValueError("Frame gap")
            yield ep, values[mask], state[mask], t[mask], truth[mask]

    queued = np.zeros_like(state)
    for ep in VAL:
        queued[ids == ep] = replay(chunks[ids[idx] == ep], 100)
    report["validation_queue100"], _, _ = analyze(episodes(queued, VAL), bounds, strict_bounds)
    with np.load(CACHE) as cache:
        raw = cache["raw"].astype(float)
        if not np.array_equal(ids, cache["ids"]) or not np.array_equal(frames, cache["frames"]):
            raise ValueError("Prediction alignment mismatch")
    report["max_diff_cached_first"] = float(abs(raw[idx]-chunks[:,0]).max())
    train = sorted(set(range(50))-set(VAL))
    for name, selected in (("train",train), ("validation",VAL), ("all",range(50))):
        report[name], out, strict = analyze(episodes(raw, selected), bounds, strict_bounds)
    np.savez(RELATIVE_RUN / "corrected_011250.npz", ids=ids, frames=frames, raw=raw, corrected=out, strict=strict,
             state=state, truth=truth, timestamp=t)
    path = RELATIVE_RUN / "correction_011250.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(path)


if __name__ == "__main__":
    main()

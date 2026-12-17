"""Offline ACT queue replay. All observations come from disk, never from hardware."""
import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from lerobot.policies.act.modeling_act import ACTTemporalEnsembler
from so101_check_bc import check_step, limits
from so101_calibrated_range import AXES, calibrated_range, load_calibration, range_report

OUTPUTS = Path(__file__).resolve().parents[1] / "outputs"
RUN = OUTPUTS / "train/so101_act_50"
RELATIVE_RUN = OUTPUTS / "train/so101_act_50_relative"
VAL = list(range(4, 50, 5))


def run_parser(*, multiple_steps: bool = True) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--relative", dest="run", action="store_const", const=RELATIVE_RUN, default=RUN,
                        help="Use the run with relative arm targets.")
    if multiple_steps:
        parser.add_argument("--steps", nargs="+", type=int, choices=range(1250, 12501, 1250), default=[12500])
    return parser


def replay(chunks, interval):
    """Take the first N actions of each new chunk and truncate at episode end."""
    if interval == "ensemble":
        ensemble = ACTTemporalEnsembler(0.01, chunks.shape[1])
        return torch.cat([ensemble.update(x[None]) for x in torch.from_numpy(chunks)]).numpy()
    if not 1 <= interval <= chunks.shape[1]:
        raise ValueError("Invalid interval")
    t = np.arange(len(chunks))
    return chunks[t - t % interval, t % interval]


def screen(raw, state, t, bounds):
    previous = state[0]
    filtered = []
    for i, x in enumerate(raw):
        dt = (t[i] - t[i-1]) if i else 1/30
        try:
            previous = check_step(x, state[i], previous, dt, bounds)
        except ValueError as exc:
            detail = dict(frame=i, reason=str(exc))
            if str(exc) == "No feasible target":
                low, high, offset, step = bounds
                delta = step * min(1, dt*30)
                left = np.maximum.reduce([low, state[i]-offset, previous-delta])
                right = np.minimum.reduce([high, state[i]+offset, previous+delta])
                detail["conflicts"] = {
                    AXES[j]: dict(state=float(state[i,j]), predicted=float(x[j]),
                                  previous=float(previous[j]), lower=float(left[j]), upper=float(right[j]))
                    for j in np.flatnonzero(left > right)
                }
            return None, detail
        filtered.append(previous)
    return np.asarray(filtered), None


def metrics(rows):
    out = np.concatenate([x for x, _ in rows])
    truth = np.concatenate([y for _, y in rows])
    err = abs(out - truth)
    jumps = np.concatenate([abs(np.diff(x, axis=0)) for x, _ in rows])
    return dict(arm_mae_deg=err[:, :5].mean().item(), arm_max_deg=err[:, :5].max().item(),
                grip_mae=err[:,5].mean().item(), grip_outside=int(((out[:,5]<0)|(out[:,5]>100)).sum()),
                worst_step_deg=jumps[:, :5].max().item(),
                step_p99_deg=float(np.percentile(jumps[:, :5].max(1),99)))


def evaluate(run: Path, checkpoint: int = 12500, verbose: bool = False) -> dict:
    root = OUTPUTS / "so101/pick_place_50_act"
    table = pq.read_table(root / "data").sort_by("index")
    ids, t = [table[k].to_numpy() for k in ("episode_index", "timestamp")]
    state, action = [np.asarray(table[k].to_pylist()) for k in ("observation.state", "action")]
    idx = np.flatnonzero(np.isin(ids, VAL))
    with np.load(run / f"predictions_{checkpoint:06d}.npz", allow_pickle=False) as cache:
        chunks = cache["chunks"]
        indices = cache["indices"]
        times = cache["inference_ms"]
    if (not np.array_equal(indices, idx) or chunks.shape != (len(idx), 100, 6)
            or not np.isfinite(chunks).all() or not np.isfinite([state,action]).all()):
        raise ValueError("Invalid cached prediction or dataset")
    cal = calibrated_range(load_calibration())
    meta = json.loads((root / "meta/info.json").read_text())
    for key in ("action", "observation.state"):
        if meta["features"][key]["names"] != [name + ".pos" for name in AXES]:
            raise ValueError("Unexpected joint order")
    train_bounds = limits(state, action, ids, VAL)
    low, high, offset, step = train_bounds
    bounds = (np.maximum(low, cal[0]), np.minimum(high, cal[1]), offset, step)
    if np.any(bounds[0] >= bounds[1]):
        raise ValueError("Calibration and recorded ranges do not overlap")
    report = dict(step=checkpoint, validation=VAL, frames=len(idx),
                  inference_ms_p50_p95=np.percentile(times,[50,95]).tolist(),
                  training_bounds=dict(zip(("low","high","offset","step"),[v.tolist() for v in train_bounds])),
                  calibration=dict(low=cal[0].tolist(), high=cal[1].tolist()),
                  recorded_state=range_report(state, cal), recorded_target=range_report(action, cal),
                  modes={})
    first = table["frame_index"].to_numpy()[idx] == 0
    if ids[idx[first]].tolist() != VAL:
        raise ValueError("Unexpected episode starts")
    report["first_frames"] = {
        "recorded": range_report(action[idx[first]], cal),
        "predicted": range_report(chunks[first, 0], cal),
        "mae": np.abs(chunks[first, 0] - action[idx[first]]).mean(0).tolist(),
        "predicted_minus_measured": (chunks[first, 0] - state[idx[first]]).mean(0).tolist(),
        "target_minus_measured": (action[idx[first]] - state[idx[first]]).mean(0).tolist(),
        "shoulder_lift_deg": [
            dict(episode=int(ids[k]), measured=float(state[k, 1]),
                 target=float(action[k, 1]), prediction=float(pred[1]))
            for k, pred in zip(idx[first], chunks[first, 0], strict=True)
        ],
    }
    # Chunks have already been decoded against their own initial measured state.
    # Never count end padding or actions from a different demonstration.
    future = idx[:, None] + np.arange(chunks.shape[1])
    safe = np.minimum(future, len(ids) - 1)
    valid = (future < len(ids)) & (ids[safe] == ids[idx, None])
    errors = np.abs(chunks - action[safe])
    report["chunk"] = dict(targets=int(valid.sum()), mae=errors[valid].mean(0).tolist())
    report["hold_current"] = {
        "first_mae": np.abs(state[idx] - action[idx]).mean(0).tolist(),
        "chunk_mae": np.abs(state[idx, None] - action[safe])[valid].mean(0).tolist(),
    }
    early = table["frame_index"].to_numpy()[idx] < 30
    report["first_second"] = dict(frames=int(early.sum()), mae=errors[early, 0].mean(0).tolist(),
                                  predicted=range_report(chunks[early, 0], cal))
    report["episode_first_mae"] = {
        str(ep): errors[ids[idx] == ep, 0].mean(0).tolist() for ep in VAL
    }
    modes = ["demonstration", 1, 5, 10, 100]
    if run == RUN:
        modes.append("ensemble")
    for mode in modes:
        rows, checked, rejected = [], [], {}
        for ep in VAL:
            mask = ids[idx] == ep
            k = idx[mask]
            raw = action[k] if mode == "demonstration" else replay(chunks[mask], mode)
            rows.append((raw,action[k]))
            filtered, reason = screen(raw,state[k],t[k],bounds)
            if reason:
                rejected[ep] = reason
            else:
                checked.append((filtered,action[k]))
        result = dict(raw=metrics(rows), stopped=rejected,
                      outside_calibration=range_report(np.concatenate([x for x, _ in rows]), cal))
        # Only compare full trajectories. A stopped episode cannot count as a pass.
        if not rejected:
            result["filtered"] = metrics(checked)
            result["modified_frames"] = sum(int((abs(x-y)>1e-5).any(1).sum())
                                            for (x,_),(y,_) in zip(rows,checked,strict=True))
        report["modes"][str(mode)] = result
        if verbose:
            print(mode, result)
    return report


def main():
    args = run_parser().parse_args()
    for step in args.steps:
        report = evaluate(args.run, step, verbose=len(args.steps) == 1)
        print(step, "inference_ms_p50_p95", report["inference_ms_p50_p95"])
        print(step, "arm_mae_deg", report["modes"]["1"]["raw"]["arm_mae_deg"])
        (args.run / f"replay_{step:06d}.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

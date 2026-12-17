"""Offline-only direction test. Outputs diagnostic counts, never a command stream."""
import csv
import json

import numpy as np

from so101_start_handoff import RUN, ROOT, first_run, start_votes

LIVE = ROOT/"preview/act_relative_passive_start_011250_20261213_111900_715767.csv"


def check(t, angle, offsets):
    """Compare first step and later direction, anchored at the observed initial elbow."""
    if (offsets.shape != (len(angle),31) or len(t)!=len(angle) or not len(t)
            or not np.isfinite(offsets).all() or not np.isfinite(angle).all()
            or not np.isfinite(t).all() or (np.diff(t)<=0).any()):
        raise ValueError("Unaligned samples")
    distance = angle[0]-angle
    exit_idx = np.flatnonzero(distance>=10)
    end = int(exit_idx[0]) if len(exit_idx) else len(angle)
    towards = offsets[:,0]<0
    votes = start_votes(offsets)
    dt = np.r_[1/30,np.diff(t)]
    gap = dt>2/30
    # Inspect the moving trajectory up to the first 40 degrees, not a later return.
    later = np.flatnonzero(distance>=40)
    limit = int(later[0]+1) if len(later) else len(angle)
    first = first_run((towards & ~gap & (distance>=.5))[:limit],3)
    # Hypothetical fixed-origin envelope of the preceding single-axis experiment.
    # No following the measured angle with a moving goal, no reset after a rejection.
    cap = 25*360/4095
    step = 5*360/4095
    radius = 0.
    peak = 0.
    reason = "end_of_data"
    for k in range(end):
        if gap[k] or not votes[k] or distance[k]<-.25:
            reason = "rejected"
            break
        if k<4:
            continue
        if distance[k]>=.5:
            reason = "observed_departure"
            break
        radius = min(cap,radius+step*min(1,dt[k]*30))
        peak = max(peak,radius)
        if radius>=cap:
            reason = "budget_exhausted"
            break
    return dict(frames_before_10deg=end, reached_10deg=bool(len(exit_idx)),
                first_decreasing=int(towards[:end].sum()),future_agree=int(votes[:end].sum()),
                future20_decreasing=int((offsets[:end,20]<0).sum()),
                direction_confirmed=first_run((votes&~gap)[:end],5),
                first_three_decreasing_at_deg=None if first is None else float(distance[first]),
                shadow_end=reason,shadow_peak_deg=peak,late_frames=int(gap.sum()))


def main():
    report = {"validation":{}}
    with np.load(RUN/"predictions_011250.npz") as pred, np.load(RUN/"corrected_011250.npz") as a:
        idx = pred["indices"]
        chunks = pred["chunks"]
        ids = a["ids"][idx]
        angles = a["state"][idx,2]
        times = a["timestamp"][idx]
        for ep in range(4,50,5):
            mask = ids==ep
            z = angles[mask]
            report["validation"][int(ep)] = check(times[mask],z,chunks[mask,:31,2]-z[:,None])
    with LIVE.open() as f:
        rows = list(csv.DictReader(f))
    z = np.array([float(r["state.elbow_flex"]) for r in rows])
    t = np.array([float(r["seconds"]) for r in rows])
    offsets = np.array([[float(r["pred.elbow_flex"])]+[float(r[f"elbow_{k}"]) for k in range(1,31)]
                        for r in rows])-z[:,None]
    report["live"] = check(t,z,offsets)
    report["source"] = LIVE.name
    print(report["live"])
    for k in ("frames_before_10deg","first_decreasing","future_agree","future20_decreasing","shadow_end"):
        print(k,[r[k] for r in report["validation"].values()])
    (RUN/"start_shadow.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()

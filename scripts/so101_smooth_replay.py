"""Compare causal filtering against strict first-step replay, on disk only."""
import csv
import json
from pathlib import Path

import numpy as np

from so101_calibrated_range import AXES, calibrated_range, load_calibration
from so101_smooth import make_smoother

ROOT = Path(__file__).resolve().parents[1] / "outputs"
RUN = ROOT / "train/so101_act_50_relative"


def summary(x, truth, frames, ids):
    errors = abs(x-truth)
    v = np.diff(x, axis=0)
    change = abs(np.diff(v, axis=0))
    change[frames[2:] < 2] = 0
    reverse = (v[:-1]*v[1:] < 0) & (frames[2:,None] >= 2)
    arm = errors[:,:5]
    i,j = np.unravel_index(arm.argmax(), arm.shape)
    # Compare moving samples with the preceding and following demonstration labels.
    moving = (np.max(abs(np.diff(truth[:,:5], axis=0)),axis=1) > 1)
    idx = np.flatnonzero(moving & (frames[1:] >= 2))+1
    idx = idx[idx < len(x)-1]
    idx = idx[frames[idx+1] > 0]
    return dict(arm_mae=float(arm.mean()), grip_mae=float(errors[:,5].mean()),
                max_error=[float(arm[i,j]),int(ids[i]),int(frames[i]),AXES[j]],
                max_step_change=float(change[:,:5].max()),
                max_reversal_change=float(np.where(reverse,change,0)[:,:5].max()),
                reversals_over_3=int((reverse[:,:5] & (change[:,:5]>3)).sum()),
                moving_frames=len(idx),
                moving_mae_vs_previous_current_next=[float(abs(x[idx,:5]-truth[idx+k,:5]).mean())
                                                     for k in (-1,0,1)])


def run(raw, state, t, filt):
    out = []
    for i, (r,s) in enumerate(zip(raw,state,strict=True)):
        try:
            out.append(filt.update(r,s,t[i]-t[i-1] if i else 1/30))
        except ValueError as exc:
            return None, dict(frame=i, reason=str(exc))
    y = np.array(out)
    h = np.minimum(1., np.r_[1.,np.diff(t)*30])[:,None]
    v = np.diff(y,axis=0,prepend=state[:1])/h
    change = abs(np.diff(v,axis=0,prepend=np.zeros((1,6))))
    if ((y < filt.low).any() or (y > filt.high).any() or not np.isfinite(y).all()
            or (abs(y-state) > filt.offset+1e-8).any() or (abs(v)>filt.step+1e-8).any()
            or (change>h*filt.change+1e-8).any()):
        raise ValueError("Independent constraint audit failed")
    return y, None


def main():
    cal = calibrated_range(load_calibration())
    cfg = json.loads((RUN/"correction_011250.json").read_text())
    with np.load(RUN/"corrected_011250.npz") as data:
        a = dict(data)
    ids, frames = a["ids"], a["frames"]
    val = np.isin(ids, cfg["validation_ids"])
    if not np.array_equal(np.unique(ids),np.arange(50)) or not np.isfinite(a["strict"]).all():
        raise ValueError("Incomplete baseline")
    report = {}
    for ratio in (.5,.75):
        y = np.full_like(a["state"],np.nan)
        stops = {}
        for ep in range(50):
            m = ids==ep
            out, stop = run(a["raw"][m],a["state"][m],a["timestamp"][m],make_smoother(cal,cfg,ratio))
            if stop:
                stops[ep] = stop
            else:
                y[m] = out
        report[str(ratio)] = dict(stops=stops)
    if not np.isfinite(y).all():
        raise ValueError(f"Rejected episodes: {stops}")
    for name, mask in (("validation",val),("training",~val)):
        report[name] = {key: summary(x[mask],a["truth"][mask],frames[mask],ids[mask])
                        for key,x in (("strict",a["strict"]),("smooth",y))}
    report["shoulder_49"] = y[(ids==49)&(frames>=258)&(frames<=260),1].tolist()
    path = ROOT/"preview/act_relative_011250_20261212_222711_664841.csv"
    with path.open() as f:
        rows = list(csv.DictReader(f))
    raw,state = [np.array([[float(r[k+"."+axis]) for axis in AXES] for r in rows]) for k in ("pred","state")]
    out,stop = run(raw,state,np.array([float(r["seconds"]) for r in rows]),make_smoother(cal,cfg))
    report["static"] = dict(frames=len(rows),stop=stop)
    if out is not None:
        report["static"]["max_arm_offset"] = float(abs(out-state)[:,:5].max())
    np.savez(RUN/"smooth_011250.npz",ids=ids,frames=frames,smooth=y)
    (RUN/"smooth_011250.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(report)


if __name__ == "__main__":
    main()

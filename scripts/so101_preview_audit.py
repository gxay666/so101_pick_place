"""Audit recorded read-only candidates against calibration and observed motion."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from so101_calibrated_range import AXES, calibrated_range, load_calibration, margins
from so101_smooth import make_smoother


def audit(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("Empty log")
    t = np.array([float(row["seconds"]) for row in rows])
    dt = np.r_[1/30,np.diff(t)]
    def read(key):
        return np.array([[float(row[key+"."+k] or "nan") for k in AXES] for row in rows])
    state, raw = map(read, ("state","pred"))
    bounds = calibrated_range(load_calibration())
    cfg = json.loads((path.parents[1]/"train/so101_act_50_relative/correction_011250.json").read_text())
    filt = make_smoother(bounds,cfg)
    if "smooth.shoulder_pan" not in rows[0]:
        # Offline diagnostics only. Exclude each rejected frame and restart on the next sample.
        out = np.full_like(raw,np.nan)
        stops = []
        moving = np.max(abs(state[:,:5]-state[0,:5]),axis=1)>1
        restart = True
        for i in range(len(t)):
            try:
                if restart:
                    filt = make_smoother(bounds,cfg)
                out[i] = filt.update(raw[i],state[i],1/30 if restart else dt[i])
                restart = False
            except ValueError as exc:
                stops.append(dict(index=i,seconds=t[i],dt=dt[i],reason=str(exc),moving=bool(moving[i])))
                restart = True
        valid = np.isfinite(out).all(1)
        report = dict(source=path.name,axes=AXES,frames=len(rows),duration=t[-1],
                      max_interval_ms=max(dt)*1000,span=np.ptp(state,axis=0).tolist(),
                      final_minus_start=(state[-1]-state[0]).tolist(),stops=stops,
                      intervals_over_limit=int((dt>2/30).sum()))
        for label,mask in (("all",np.ones(len(t),bool)),("over_one_degree_from_start",moving)):
            keep = valid & mask
            stats = dict(frames=int(mask.sum()),valid=int(keep.sum()),
                         raw_outside=(margins(raw[mask],bounds)<0).sum(0).tolist(),
                         state_outside=(margins(state[mask],bounds)<0).sum(0).tolist())
            if keep.any():
                stats.update(smooth_min_margin=margins(out[keep],bounds).min(0).tolist(),
                             max_offset=abs(out[keep]-state[keep]).max(0).tolist())
            report[label] = stats
        return report
    smooth = read("smooth")
    valid = np.isfinite(smooth).all(1)
    if valid.all():
        n = len(rows)
    elif valid[:-1].all() and np.isnan(smooth[-1]).all():
        n = len(rows)-1
    else:
        raise ValueError("Invalid candidate rows")
    if n < 1:
        raise ValueError("No candidate")
    smooth = smooth[:n]
    h = np.minimum(1.,dt[:n,None]*30)
    v = np.diff(smooth,axis=0,prepend=state[:1])/h
    change = abs(np.diff(v,axis=0,prepend=np.zeros((1,6))))
    offset = abs(smooth-state[:n])
    moving = np.max(abs(state[:,:5]-state[0,:5]),axis=1)>1
    report = dict(source=path.name,axes=AXES,frames=len(rows),valid=n,duration=float(t[-1]),
                  max_interval_ms=float(max(dt)*1000),span=np.ptp(state,axis=0).tolist(),
                  frames_over_one_degree_from_start=int(moving.sum()),
                  raw_outside=(margins(raw,bounds)<0).sum(0).tolist(),
                  state_outside=(margins(state,bounds)<0).sum(0).tolist(),
                  smooth_min_margin=margins(smooth,bounds).min(0).tolist(),
                  max_offset=offset.max(0).tolist(),max_step=abs(v).max(0).tolist(),
                  max_change=change.max(0).tolist(),
                  invalid_timing=int(((dt<=0)|(dt>2/30)).sum()),
                  violations=int(((smooth<filt.low-1e-5)|(smooth>filt.high+1e-5)|
                      (offset>filt.offset+1e-5)|(abs(v)>filt.step+1e-5)|
                      (change>h*filt.change+1e-5)).any(1).sum()))
    if moving.any():
        report["moving_raw_outside"] = (margins(raw[moving],bounds)<0).sum(0).tolist()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path",type=Path)
    path = parser.parse_args().path
    report = audit(path)
    path.with_suffix(".audit.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(report)

"""Read-only first-step eligibility check. Passing never authorizes actuation."""
import json
from pathlib import Path
import sys

import numpy as np

from so101_calibrated_range import calibrated_range, load_calibration

RUN = Path(__file__).resolve().parents[1]/"outputs/train/so101_act_50_relative"


def screen(state, target, bounds, n=3):
    state, target = np.asarray(state), np.asarray(target)
    if (state.shape != target.shape or state.ndim != 2 or state.shape[1] != 6
            or len(state) < n or not np.isfinite([state, target]).all()):
        raise ValueError("Invalid six-axis records")
    lo, hi = bounds
    inside = ((np.minimum(state,target)>=lo) & (np.maximum(state,target)<=hi)).all(1)
    away = (target[:,1]>state[:,1]) & (target[:,2]<state[:,2])
    idx = np.flatnonzero(np.convolve((inside & away).astype(int), np.ones(n,int),'valid')==n)
    return dict(frames=len(state), inside=int(inside.sum()), away=int(away.sum()),
                first_end=int(idx[0]+n-1) if len(idx) else None)


def register_conflicts(raw):
    pos = np.asarray(raw["Present_Position"])
    goal = np.asarray(raw["Goal_Position"])
    if pos.shape!=(6,) or goal.shape!=(6,) or not np.isfinite([pos,goal]).all():
        raise ValueError("Invalid registers")
    return dict(offset_ticks=(goal-pos).tolist(),
                mismatch_axes=np.flatnonzero(abs(pos-goal)>2).tolist(),
                passive=raw["Torque_Enable"]==[0]*6, no_fault=raw["Status"]==[0]*6)


def main():
    path = Path(sys.argv[1])
    data = json.loads(path.read_text())
    bounds = calibrated_range(load_calibration())
    if any(data['state_span']):
        raise ValueError("Require stationary observations")
    report = dict(source=path.name, live={}, validation={}, training={},
                  registers=register_conflicts(data["after"]["raw"]))
    for step,model in data["models"].items():
        targets = np.array(model["first_targets"])
        state = np.broadcast_to(model["median_state"],targets.shape)
        report["live"][step] = screen(state,targets,bounds)
    val = json.loads((RUN/"correction_011250.json").read_text())["validation_ids"]
    with np.load(RUN/"corrected_011250.npz") as a, np.load(RUN/"predictions_011250.npz") as b:
        ids = a["ids"]
        idx = np.flatnonzero(np.isin(ids,val))
        if not np.array_equal(idx,b["indices"]):
            raise ValueError("Unaligned validation episodes")
        states, targets = a["state"],a["raw"].copy()
        report["validation_max_cache_difference"] = float(np.max(abs(targets[idx]-b["chunks"][:,0])))
        targets[idx] = b["chunks"][:,0]
        for k in range(50):
            mask = ids==k
            s,t = states[mask], targets[mask]
            distance = s[0,2]-s[:,2]
            stop = np.flatnonzero(distance>30)
            end = int(stop[0]) if len(stop) else len(s)
            r = screen(s[:end],t[:end],bounds)
            j = r["first_end"]
            if j is not None:
                r.update(elbow_departure_deg=float(distance[j]),
                         next5_all_inside_away=bool(j+5<end and screen(s[j+1:j+6],t[j+1:j+6],bounds,5)["first_end"]==4))
            report["validation" if k in val else "training"][k] = r
    path.with_suffix(".screen.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    for split in ("training","validation"):
        rows = list(report[split].values())
        print(split,len(rows),sum(r["first_end"] is not None for r in rows),
              sum(r.get("next5_all_inside_away",False) for r in rows))


if __name__ == "__main__":
    main()

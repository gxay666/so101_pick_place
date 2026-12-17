"""Describe observed elbow motion near the start of recorded demonstrations."""
import json
from pathlib import Path

import numpy as np

RUN = Path(__file__).resolve().parents[1]/"outputs/train/so101_act_50_relative"


def describe(s,u):
    # One sample per episode, before the elbow first moves by half a degree.
    start = s[0]
    leave = np.flatnonzero(abs(s-start)>=.5)
    if not len(leave):
        raise ValueError("No movement")
    k = int(leave[0])
    if k < 1:
        raise ValueError("No preceding target")
    return dict(frame=k,start=float(start),departure=float(s[k]-start),
                preceding_gap=float(s[k-1]-u[k-1]),
                stationary_gap=float(np.median((s-u)[:min(15,k)])),
                stationary_frames=min(15,k))


def main():
    with np.load(RUN/"corrected_011250.npz") as a:
        state,truth,ids = a["state"],a["truth"],a["ids"]
    rows = [describe(state[ids==i,2],truth[ids==i,2]) for i in range(50)]
    result = dict(episodes=rows)
    for name,selected in (("train",[r for i,r in enumerate(rows) if i%5!=4]),
                          ("validation",rows[4::5]),("all",rows)):
        stable = [r for r in selected if r["stationary_frames"]==15]
        result[name] = dict(episodes=len(selected), decreasing=sum(r["departure"]<0 for r in selected),
            first_15_still=len(stable), still_gap_over_5_ticks=sum(r["stationary_gap"]>5*360/4095 for r in stable),
            preceding_gap_p10_p50_p90=np.percentile([r["preceding_gap"] for r in selected],[10,50,90]).tolist())
        print(name,result[name])
    (RUN/"departure.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()

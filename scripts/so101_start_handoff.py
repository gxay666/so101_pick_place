"""Evaluate start-direction consistency and possible first-step handoff on recorded states only."""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]/"outputs"
RUN = ROOT/"train/so101_act_50_relative"
LOG = ROOT/"preview/act_relative_passive_start_011250_20261213_110603_129376.csv"


def first_run(mask,n):
    if len(mask)<n:
        return None
    idx = np.flatnonzero(np.convolve(np.asarray(mask,int),np.ones(n,int),"valid")==n)
    return int(idx[0]+n-1) if len(idx) else None


def start_votes(offset):
    # Future predictions provide a direction only. Never execute a future chunk here.
    return (offset[:,20]<0) & (offset[:,25]<0) & (offset[:,30]<0)


def main():
    with np.load(RUN/"corrected_011250.npz") as data, np.load(RUN/"predictions_011250.npz") as cache:
        states = data["state"]
        actions = data["truth"]
        ids = data["ids"]
        val = json.loads((RUN/"correction_011250.json").read_text())["validation_ids"]
        if not np.array_equal(np.flatnonzero(np.isin(ids,val)),cache["indices"]):
            raise ValueError("Alignment mismatch")
        validation_ids = ids[cache["indices"]]
        chunks = cache["chunks"]
    matching = {}
    episodes = {}
    for ep in range(50):
        state = states[ids==ep]
        z = state[:,2]
        if z[0]>96 and state[0,3]<66:
            k = int(np.flatnonzero(abs(z-z[0])>=.5)[0])
            matching[ep] = float(z[k-1]-actions[ids==ep,2][k-1])
        if ep not in val:
            continue
        # Examine only the initial departure, never a later approach in the same episode.
        offset = chunks[validation_ids==ep,:,2]-z[:,None]
        distance = z[0]-z
        depart = int(np.flatnonzero(distance>=2)[0])
        end = int(np.flatnonzero(distance>=10)[0])+1
        first = offset[:end,0]
        rec = dict(departure=depart, vote_frame=first_run(start_votes(offset[:depart]),5),
                   first_step_decreasing_before_departure=int((first[:depart]<0).sum()))
        for count in (1,3):
            ix = first_run((distance[:end]>=.5)&(first<0),count)
            rec[str(count)] = None if ix is None else dict(frame=ix,displacement=float(distance[ix]),
                    predicted_delta=float(first[ix]))
        episodes[ep] = rec
    with LOG.open() as f:
        rows=list(csv.DictReader(f))
    live = np.array([[float(r["pred.elbow_flex"])]+[float(r[f"elbow_{k}"]) for k in range(1,31)]
                     for r in rows])-np.array([float(r["state.elbow_flex"]) for r in rows])[:,None]
    result = dict(similar_starts=matching,validation=episodes,live_source=LOG.name,
                  live_votes=int(start_votes(live).sum()),live_frames=len(live))
    (RUN/"start_handoff.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    for k,r in episodes.items():
        print(k,r["vote_frame"],r["first_step_decreasing_before_departure"],r["departure"],
              [round(r[c]["displacement"],2) if r[c] else None for c in ("1","3")])
    print("live votes",result["live_votes"],"of",len(live))


if __name__=="__main__":
    main()

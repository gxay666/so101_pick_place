"""Elbow-only sensitivity study. No motors. Observations are retrieved from saved traces.
Results are conditional on the recorded scene, other joints and nearest-pose matching.
"""
import csv
import json

import numpy as np

from so101_elbow_model import RUN, Response, load
from so101_start_shadow import LIVE
from so101_start_handoff import start_votes

TICK = 360/4095


def sources():
    with np.load(RUN/"predictions_011250.npz") as cache, np.load(RUN/"corrected_011250.npz") as a:
        ix = cache["indices"]
        ids = a["ids"][ix]
        z = a["state"][ix,2]
        offsets = cache["chunks"][:,:31,2]-z[:,None]
        for ep in np.unique(ids):
            yield str(ep),z[ids==ep],offsets[ids==ep]
    with LIVE.open() as f:
        rows = list(csv.DictReader(f))
    z = np.array([float(r["state.elbow_flex"]) for r in rows])
    offsets = np.array([[float(r["pred.elbow_flex"])]+[float(r[f"elbow_{k}"]) for k in range(1,31)]
                        for r in rows])-z[:,None]
    yield "passive",z,offsets


def simulate(model,angles,offsets,cap,mode):
    # Never advance the recorded scene solely because time has elapsed.
    # Median over neighbors reduces dependence on a single matching image.
    end = np.flatnonzero(angles[0]-angles>10)[0]
    z = initial = prev = float(angles[0])
    v = 0.
    radius = 0.
    reason = "time_limit"
    peak = 0.
    for frame in range(60):
        nearest = np.argsort(abs(angles[:end]-z),kind="stable")[:5]
        d = offsets[nearest]
        if mode=="first":
            gap = -np.median(d[:,0])
            if gap<=0:
                reason="first_points_back"
                break
        else:
            if not start_votes(d).all():
                reason="direction_disagreement"
                break
            gap = 4. if mode=="direction_only" else min(4.,float(np.median(-d[:,20])))
        # Fixed budget from the initial pose. Quantize, reduce overshoot and allow no travel back.
        wanted = max(initial-cap,z-gap,prev-5*TICK)
        u = initial-int(max(0.,initial-wanted)/TICK+1e-8)*TICK
        if u>prev+1e-8:
            reason="reverse_command"
            break
        v,r = model.predict(z,u,prev,v)
        radius = max(radius,r)
        prev = u
        z += v
        peak = max(peak,initial-z)
        if z>initial+.25 or z<initial-cap-.25:
            reason="outside_envelope"
            break
        if initial-z>=2:
            reason="reached_two"
            break
    return dict(peak=float(peak),reason=reason,steps=frame+1,radius=radius,
                max_command_gap=float(initial-prev))


def physical_check(model,filename):
    path = RUN.parents[1]/"preview"/filename
    probe = json.loads(path.read_text())
    samples = probe["samples"]
    t = np.array([r["seconds"] for r in samples])
    goals = np.array([r["goal"] for r in samples])
    actual = np.array([r["position"][2] for r in samples])
    ticks = np.arange(t[0],t[-1],1/30)
    idx = np.searchsorted(t,ticks,side="right")-1
    z = prev = start = (probe["before"]["raw"]["Present_Position"][2]-1928)*TICK
    v = 0.
    predicted = []
    for i in idx:
        u = start+(goals[i]-actual[0])*TICK
        v,_ = model.predict(z,u,prev,v)
        prev = u
        z += v
        predicted.append(start-z)
    return dict(predicted_peak_deg=float(max(predicted)),observed_peak_deg=float((actual[0]-actual.min())*TICK))


def main():
    data,val = load()
    traces = list(sources())
    report = {}
    for k in (3,7,15):
        model = Response(data,sorted(set(data)-set(val)),k)
        by_case = {}
        for mode,cap in (("first",2.2),("vote",2.2),("vote",3.),("vote",4.),("vote",5.),("direction_only",4.),("direction_only",5.)):
            rows = {name:simulate(model,z,d,cap,mode) for name,z,d in traces}
            by_case[f"{mode}_{cap}"] = rows
            print(k,mode,cap,sum(rows[str(i)]["reason"]=="reached_two" for i in val),
                  round(rows["passive"]["peak"],3),rows["passive"]["reason"])
        report[k] = dict(physical_check=physical_check(model,"elbow_response_20261213_1114.json"),
                         supervised_start=physical_check(model,"elbow_start_20261213_1125.json"), cases=by_case)
    (RUN/"start_sim.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()

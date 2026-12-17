"""Compare gripper target timing on recorded trajectories, without inferring grasp success."""
import json
from pathlib import Path

import numpy as np

RUN = Path(__file__).resolve().parents[1]/"outputs/train/so101_act_50_relative"
EVENTS = ("open","close","release","reclose")


def events(grip, high=20, low=8, dwell=3):
    if not np.isfinite(grip).all():
        raise ValueError("Invalid gripper targets")
    out = {}
    count = 0
    for t, x in enumerate(grip):
        ok = x >= high if len(out)%2==0 else x <= low
        count = count+1 if ok else 0
        if count == dwell:
            out[EVENTS[len(out)]] = t+1-dwell
            count = 0
            if len(out)==len(EVENTS):
                break
    return out


def main():
    with np.load(RUN/"corrected_011250.npz") as a, np.load(RUN/"smooth_011250.npz") as b:
        for k in ("ids","frames"):
            if not np.array_equal(a[k],b[k]):
                raise ValueError("Episode alignment mismatch")
        ids = a["ids"]
        targets = dict(truth=a["truth"],raw=a["raw"],strict=a["strict"],smooth=b["smooth"])
    val = json.loads((RUN/"correction_011250.json").read_text())["validation_ids"]
    report = {"fps":30,"high":20,"low":8,"dwell":3,"episodes":[]}
    for i in range(50):
        times = {k:events(x[ids==i,5]) for k,x in targets.items()}
        report["episodes"].append(times)
    for split,eps in (("training",sorted(set(range(50))-set(val))),("validation",val)):
        stats = {}
        for mode in ("raw","strict","smooth"):
            stats[mode] = {}
            for ev in EVENTS:
                paired = {}
                for ep in eps:
                    r = report["episodes"][ep]
                    if ev in r[mode] and ev in r["truth"]:
                        paired[ep] = r[mode][ev]-r["truth"][ev]
                delta = np.array(list(paired.values()))
                stats[mode][ev] = dict(paired=len(delta),total=len(eps),
                    offset_frames=paired,early_by_6_or_more=int((delta<=-6).sum()),
                    median=float(np.median(delta)) if len(delta) else None,
                    mae=float(abs(delta).mean()) if len(delta) else None)
        report[split] = stats
        for m in stats:
            print(split,m,[(ev,r["paired"],r["median"],r["early_by_6_or_more"]) for ev,r in stats[m].items()])
        if split=="validation":
            print(stats["smooth"])
    (RUN/"grip_timing.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()

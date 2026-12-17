"""Offline 30 Hz elbow response estimate near departure. No camera, policy or motor access."""
import json
from pathlib import Path

import numpy as np

RUN = Path(__file__).resolve().parents[1]/"outputs/train/so101_act_50_relative"


def crossing(z, amount):
    ix = np.flatnonzero(z[0]-z>=amount)
    return int(ix[0]) if ix.size else None


def load():
    with np.load(RUN/"corrected_011250.npz") as a:
        ids,state,action = a["ids"],a["state"],a["truth"]
    data = {}
    for ep in range(50):
        z = state[ids==ep,2]
        u = action[ids==ep,2]
        end = crossing(z,20)
        if end is None or not np.isfinite([z,u]).all():
            raise ValueError("Missing departure")
        data[ep] = (z[:end+1],u[:end+1])
    val = json.loads((RUN/"correction_011250.json").read_text())["validation_ids"]
    return data, val


class Response:
    """Median of nearby recorded one-frame responses. Each row ends inside one episode."""
    def __init__(self,data,train,k):
        rows = []
        for ep in train:
            z,u = data[ep]
            d = np.diff(z,prepend=z[0])
            prev = np.r_[z[0],u[:-1]]
            rows.append(np.column_stack((u-z,prev-z,d,z,np.r_[d[1:],0]))[:-1])
        rows = np.concatenate(rows)
        self.scale = np.array([1.,1.,.4,6.])
        self.features = rows[:,:4]/self.scale
        self.next_velocity = rows[:,4]
        self.k = k

    def predict(self,z,u,prev_u,v):
        d = self.features-np.array([u-z,prev_u-z,v,z])/self.scale
        dist = np.einsum("ij,ij->i",d,d)
        k = np.argpartition(dist,self.k-1)[:self.k]
        return float(np.median(self.next_velocity[k])),float(np.sqrt(dist[k].max()))


def rollout(model,initial,targets):
    z = [float(initial)]
    v = 0.
    prev = initial
    radii = []
    for u in targets:
        v,radius = model.predict(z[-1],u,prev,v)
        radii.append(radius)
        z.append(z[-1]+v)
        prev = u
    return np.array(z),max(radii)


def replay(model,z,u):
    simulated,radius = rollout(model,z[0],u[:-1])
    err = abs(simulated-z)
    return dict(mae=float(err.mean()),peak=float(err.max()),radius=radius,
                actual=[crossing(z,a) for a in (.5,2,10)],
                estimated=[crossing(simulated,a) for a in (.5,2,10)])


def main():
    data,val = load()
    train = sorted(set(data)-set(val))
    report = {}
    for k in (3,7,15):
        model = Response(data,train,k)
        rows = {i:replay(model,*data[i]) for i in val}
        near = np.array([r["estimated"][2]-r["actual"][2] for r in rows.values()
                         if r["estimated"][2] is not None])
        result = dict(validation=rows,episodes_reaching_10=len(near),
                      mean_mae=float(np.mean([r["mae"] for r in rows.values()])),
                      worst=float(max(r["peak"] for r in rows.values())),
                      max_abs_frame_error_10=int(max(abs(near))) if len(near) else None)
        print(k,{key:value for key,value in result.items() if key!="validation"})
        report[k] = result
    (RUN/"elbow_model.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()

"""Compare contact poses to nearest other episode. Offline only, degrees."""
import json
from pathlib import Path
import sys

import numpy as np

RUN = Path(__file__).resolve().parents[1]/"outputs/train/so101_act_50_relative"


def compare(x, trial):
    distances = np.linalg.norm(x[:,None]-x[None,:],axis=2)
    np.fill_diagonal(distances,np.inf)
    nearest = distances.min(1)
    gaps = np.linalg.norm(x-trial,axis=1)
    i = int(gaps.argmin())
    return dict(episode=i,nearest_deg=float(gaps[i]),delta_deg=(trial-x[i]).tolist(),
                demo_nearest_p50_p90=np.percentile(nearest,[50,90]).tolist(),
                demos_with_closer_neighbor=int((nearest<gaps[i]).sum()),n=len(x))


def main(path):
    episodes = json.loads((RUN/"grasp_audit.json").read_text())
    samples = json.loads(path.read_text())["samples"]
    contact = next(s for s in samples if s.get("phase")=="closing" and 12<s["state"][5]<19)
    with np.load(RUN/"corrected_011250.npz") as data:
        states = data["state"]
    start = 0
    poses = []
    for i,row in enumerate(episodes):
        assert row["episode"]==i
        k = start+row["stable"]
        assert np.allclose(states[k],row["measured"])
        poses.append(states[k:k+10])
        start += row["length"]
    assert start == len(states)
    poses = np.array(poses)
    trial = np.array(contact["state"][:5])
    print(json.dumps(dict(source=path.name,contact=contact["state"],
                          first=compare(poses[:,0,:5],trial),
                          median10=compare(np.median(poses[:,:,:5],1),trial)), indent=2))


if __name__=="__main__":
    main(Path(sys.argv[1]))

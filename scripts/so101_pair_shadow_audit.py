"""Analyze one recorded manual excursion, never connect to the robot."""
import argparse
import json
from pathlib import Path

import numpy as np

LOG = Path(__file__).resolve().parents[1]/"outputs/preview/arm_shadow_20261213_153447.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path, nargs="?", default=LOG)
    parser.add_argument("--rest", type=float, nargs=2, default=(3, 8))
    args = parser.parse_args()
    begin, end = args.rest
    frames = json.loads(args.log.read_text())["frames"]
    t, age, state, delta = (np.asarray([f[k] for f in frames])
                            for k in ("seconds", "age", "state", "chunk"))
    # Use a verified stationary interval before the excursion.
    rest = state[(t >= begin) & (t < end)]
    if len(rest) < 10 or np.ptp(rest, axis=0).max() > .3:
        raise ValueError("Unstable baseline")
    ref = np.median(rest, axis=0)
    distance = ref[2] - state[:, 2]
    peak = int(np.argmax(np.where(t >= end, distance, -np.inf)))
    active = (t >= end) & (distance >= 2) & (distance <= 10)
    first = (delta[:, 0, 2:4] < 0).all(axis=1)
    near = (delta[:, [3, 5, 7], 2:4] < 0).all(axis=(1, 2))
    fresh = (age <= .1) & (np.diff(t, prepend=0) <= .1)
    going_out = np.diff(distance, prepend=0) > 0
    def consecutive(mask):
        return np.flatnonzero(np.convolve(mask.astype(int), [1, 1, 1])[:len(t)] == 3).tolist()
    result = dict(source=args.log.name, rest=[begin, end], reference=ref.tolist(), peak_frame=peak,
                  stale=int((age > .1).sum()), gaps=int((np.diff(t) > .1).sum()))
    for name, mask in [('out', active & (np.arange(len(t)) <= peak)),
                       ('back', active & (np.arange(len(t)) > peak))]:
        result[name] = dict(frames=np.flatnonzero(mask).tolist(), distance=distance[mask].tolist(),
                            wrist=(state[mask, 3]-ref[3]).tolist(),
                            first=consecutive(mask & fresh & first),
                            near=consecutive(mask & fresh & near),
                            with_feedback=consecutive(mask & fresh & first & near & going_out))
        hits = result[name]["with_feedback"]
        result[name]["both_moving"] = [i for i in hits if state[i-2, 3]-state[i, 3] > 1.5*360/4095]
    print(result)
    args.log.with_suffix(".audit.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()

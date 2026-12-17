"""Read saved raw ACT predictions. No motor access or command generation."""
import argparse
import json

import numpy as np
from pathlib import Path

from so101_calibrated_range import AXES, calibrated_range, load_calibration


def summarize(frames, bounds):
    state = np.array([f['state'] for f in frames])
    offsets = np.array([f['chunk'] for f in frames])
    n = offsets.shape[-1]
    if n not in (5, 6) or offsets.shape != (len(state), 31, n) or state.shape != (len(state), 6):
        raise ValueError("Unexpected shape")
    targets = state[:, None, :n] + offsets
    if not np.isfinite(targets).all():
        raise ValueError("Invalid prediction")
    low, high = (a[:n] for a in bounds)
    outside = (targets < low) | (targets > high)
    return dict(frames=len(state), axes=AXES[:n], median_state=np.median(state, 0).tolist(),
                median_first=np.median(targets[:, 0], 0).tolist(), bounds=[low.tolist(), high.tolist()],
                first_outside=outside[:, 0].sum(0).tolist(),
                first_excess=np.maximum(0,np.maximum(targets[:,0]-high,low-targets[:,0])).max(0).tolist(),
                first_any=int(outside[:,0].any(1).sum()),
                any_by_index=outside.any(2).sum(0).tolist(),
                elbow_positive=int((offsets[:,0,2]>0).sum()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    parser.add_argument("--after", type=float, default=0)
    args = parser.parse_args()
    data = json.loads(args.log.read_text())
    frames = [r for r in data["frames"] if r["seconds"] >= args.after]
    result = summarize(frames, calibrated_range(load_calibration()))
    result.update(source=args.log.name, after_seconds=args.after, registers=data["after"]["raw"])
    args.log.with_suffix(".takeover.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(result)

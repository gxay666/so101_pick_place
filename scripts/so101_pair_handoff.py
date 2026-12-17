"""Offline sign audit of ACT at the first 2–10 degrees of elbow departure."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "outputs"
RUN = ROOT / "train/so101_act_50_relative"
PAIR = ROOT / "preview/pair_20261213_1519.json"


def audit(state, chunks):
    distance = state[0, 2] - state[:, 2]
    end = int(np.flatnonzero(distance >= 10)[0]) + 1
    if end + 5 > len(state) or not np.isfinite(chunks[:end]).all():
        raise ValueError("Incomplete episode")
    active = (distance[:end] >= 2) & (distance[:end] <= 10)
    delta = chunks[:end, :, 2:4] - state[:end, None, 2:4]
    observed = state[5:end+5, 2:4] - state[:end, 2:4]
    result = {}
    for name, indices in [('first', [0]), ('near', [3, 5, 7]), ('feedback', [0, 3, 5, 7]), ('both_moving', [0, 3, 5, 7]), ('future', [20, 25, 30])]:
        votes = active & (delta[:, indices] < 0).all(axis=(1, 2))
        if name in ("feedback", "both_moving"):
            votes &= np.diff(distance[:end], prepend=0) > 0
        # Require the three preceding observations including the current one.
        ready = np.flatnonzero(np.convolve(votes.astype(int), [1, 1, 1])[:end] == 3)
        if name == "both_moving":
            # Diagnostic only: net wrist decrease over three samples exceeds one tick.
            ready = ready[state[ready-2, 3] - state[ready, 3] > 1.5*360/4095]
        result[name] = dict(
            first_deg=float(distance[ready[0]]) if ready.size else None,
            frames=int(ready.size),
            both_decreased_next_5=int((observed[ready] < 0).all(axis=1).sum()),
            either_increased_next_5=int((observed[ready] > 0).any(axis=1).sum()),
        )
    for h in (0, 5, 20):
        wrist = delta[:, h, 1]
        for sign in (-1, 1):
            votes = active & (delta[:, h, 0] < 0) & (sign * wrist > 0)
            ready = np.flatnonzero(np.convolve(votes.astype(int), [1, 1, 1])[:end] == 3)
            result[f"wrist_{h}_{sign}"] = dict(
                frames=int(ready.size),
                match=int(((sign * observed[ready, 1] > 0) & (observed[ready, 0] < 0)).sum()),
                opposite_wrist=int((sign * observed[ready, 1] < 0).sum()),
            )
    return result


def main():
    val = json.loads((RUN / "correction_011250.json").read_text())["validation_ids"]
    with np.load(RUN / "corrected_011250.npz") as data, np.load(RUN / "predictions_011250.npz") as cache:
        ids, state = data["ids"], data["state"]
        idx, chunks = cache["indices"], cache["chunks"]
        if not np.array_equal(idx, np.flatnonzero(np.isin(ids, val))) or len(idx) != len(chunks):
            raise ValueError("Validation alignment mismatch")
        episodes = {str(k): audit(state[ids == k], chunks[ids[idx] == k]) for k in val}
    votes = np.asarray(json.loads(PAIR.read_text())["votes"])
    report = dict(episodes=episodes, pair_log=PAIR.name, pair_votes=len(votes),
                  first_elbow_positive=int((votes[:, 0, 2] > 0).sum()),
                  future_both_negative=int((votes[:, 1:, 2:4] < 0).all(axis=(1, 2)).sum()))
    for name in ('first', 'near', 'feedback', 'both_moving', 'future'):
        rows = [e[name] for e in episodes.values()]
        print(name, [round(r['first_deg'], 2) if r['first_deg'] else None for r in rows],
              [sum(r[key] for r in rows) for key in ('frames','both_decreased_next_5','either_increased_next_5')])
    for key in next(iter(episodes.values())):
        if key.startswith("wrist_"):
            print(key, [sum(e[key][field] for e in episodes.values())
                        for field in ("frames", "match", "opposite_wrist")])
    (RUN / "pair_handoff_011250.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

"""Causal ACT chunk fusion for the relative 011250 checkpoint, in absolute units."""
from collections import deque
import json
from pathlib import Path

import numpy as np

from so101_calibrated_range import AXES, calibrated_range, load_calibration
from so101_start_alignment import RUN, retime, variants

CONFIG = json.loads((RUN/"correction_011250.json").read_text())
BOUNDS = calibrated_range(load_calibration())
if (CONFIG["checkpoint"] != 11250 or tuple(CONFIG["axes"]) != AXES
        or not np.array_equal(BOUNDS, [CONFIG["bounds"][k] for k in ("low", "high")])):
    raise ValueError("Checkpoint/calibration mismatch")
STEP = np.array(CONFIG["bounds"]["step"])
OFFSET = np.array(CONFIG["bounds"]["offset"])


class Rolling:
    """One anchored launch, then combine overlapping chunks on a shared 30 Hz clock."""
    def __init__(self, window=3):
        if not 1 <= window <= 99:
            raise ValueError("Invalid window")
        self.window = window
        self.history = deque()
        self.prev = None
        self.frame = -1.

    def update(self, state, chunk, frame):
        state, chunk = np.asarray(state, float), np.asarray(chunk, float)
        if (state.shape != (6,) or chunk.shape != (100, 6) or not np.isfinite(chunk).all()
                or not np.isfinite(state).all() or not np.isfinite(frame)
                or (state < BOUNDS[0]).any() or (state > BOUNDS[1]).any()
                or not 0 < frame-self.frame <= 2):
            raise ValueError("Invalid observation or clock")
        if self.prev is None:
            if frame != 0:
                raise ValueError("Expected frame zero")
            self.origin = state.copy()
            self.prev = state.copy()
            held = dict(variants((chunk-state)[None], state[None], BOUNDS))["hold"]
            self.launch = state + retime(held, 34, 5)[0]
        h = min(1., frame-self.frame)
        self.frame = frame
        self.history.append((frame, chunk.copy()))
        while frame-self.history[0][0] >= self.window:
            self.history.popleft()
        estimates = []
        for stamp, actions in self.history:
            age = frame-stamp
            j = int(age)
            estimates.append(actions[j]+(age-j)*(actions[j+1]-actions[j]))
        target = np.mean(estimates, axis=0)
        # If measurements are moving rapidly, favor the newest estimate.
        if hasattr(self, "last_state"):
            fast = abs(state-self.last_state) > .4*STEP*h
            target[fast] = chunk[0, fast]
        self.last_state = state.copy()
        if frame < 56:
            j = int(frame)
            launch = self.launch[j]+(frame-j)*(self.launch[j+1]-self.launch[j])
            mix = np.clip((frame-42)/14, 0, 1)
            target = launch + mix*(target-launch)
            target[1] = max(target[1], self.origin[1])
            target[2] = min(target[2], self.origin[2])
            target[5] = self.origin[5]
        low = np.maximum.reduce([CONFIG["strict_low"], state-OFFSET, self.prev-STEP*h])
        high = np.minimum.reduce([CONFIG["strict_high"], state+OFFSET, self.prev+STEP*h])
        if (low > high).any():
            raise ValueError("No feasible step")
        target = state + np.clip(target-state, -.65*OFFSET, .65*OFFSET)
        self.prev = np.clip(target, low, high)
        return self.prev.copy()


def replay():
    report = {}
    with np.load(RUN/"corrected_011250.npz") as a, np.load(RUN/"predictions_011250.npz") as b:
        ids, frames = a["ids"], a["frames"]
        ix = b["indices"]
        if not np.array_equal(ix, np.flatnonzero(np.isin(ids, CONFIG["validation_ids"]))):
            raise ValueError("Misaligned validation")
        states, truth, chunks = a["state"][ix], a["truth"][ix], b["chunks"]
    for window in (1, 2, 3, 4, 6, 12, 24):
        rows = []
        for episode in CONFIG["validation_ids"]:
            m = ids[ix] == episode
            policy = Rolling(window)
            if not np.array_equal(frames[ix][m], np.arange(m.sum())):
                raise ValueError("Invalid frame sequence")
            try:
                out = np.array([policy.update(s, c, i) for i, (s, c) in enumerate(zip(states[m], chunks[m], strict=True))])
            except ValueError as e:
                print(window, episode, policy.frame, e)
                rows.append(dict(episode=episode, stop=policy.frame, error=str(e)))
                continue
            jump = np.diff(out, axis=0, prepend=states[m][:1])
            err = abs(out-truth[m])
            rows.append(dict(episode=episode, n=len(out), mae=err.mean(0).tolist(),
                             first100=err[:100, :5].mean(), arm=err[:, :5].mean(),
                             grip=err[:, 5].mean(), over=int((abs(jump)>STEP+1e-7).any(1).sum()),
                             offset=int((abs(out-states[m])>OFFSET+1e-7).any(1).sum()),
                             reversals=int(((jump[:-1]*jump[1:] < 0) &
                                            (np.minimum(abs(jump[:-1]), abs(jump[1:])) > .5)).sum())))
        report[window] = rows
        print(window, {k: round(float(np.mean([r[k] for r in rows if k in r])), 3)
                       for k in ("first100","arm","grip","over","offset","reversals")})
    (RUN/"rolling_011250.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    replay()

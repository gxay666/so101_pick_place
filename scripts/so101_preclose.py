"""Offline onset alignment. Future samples label demonstrations only, never online decisions."""
import json
from pathlib import Path

import numpy as np

from so101_descent_audit import DATA, RUN, PREVIEW, contains, summary
from so101_tip_model import tips


def onset(state, action, opened, close):
    # Last sustained command below the measured opening, before it falls below 20.
    k = close
    while k > opened and action[k-1, 5] <= state[k-1, 5]-2:
        k -= 1
    if close-k < 3 or k == opened:
        return None
    return k


def generate():
    import pyarrow.parquet as pq
    from torchcodec.decoders import VideoDecoder
    from so101_grasp_audit import mark

    episodes = pq.read_table(DATA/"meta/episodes").sort_by("episode_index").to_pylist()
    rows = json.loads((RUN/"grasp_audit.json").read_text())
    with np.load(RUN/"corrected_011250.npz") as f:
        states, actions = f["state"], f["truth"]
    key = "videos/observation.images.wrist"
    previous = None
    output = []
    for i, (ep, row) in enumerate(zip(episodes, rows, strict=True)):
        a, b = ep["dataset_from_index"], ep["dataset_to_index"]
        s, u = states[a:b], actions[a:b]
        if not (ep["episode_index"] == row["episode"] == i and len(s) == row["length"]
                and np.allclose(s[row["stable"]], row["measured"])):
            raise ValueError("Episode mismatch")
        k = onset(s, u, row["opened"], row["close"])
        rec = dict(episode=i, validation=row["validation"], onset=k, close=row["close"])
        output.append(rec)
        if k is None:
            continue
        path = DATA / key / f"chunk-{ep[key+'/chunk_index']:03d}/file-{ep[key+'/file_index']:03d}.mp4"
        if path != previous:
            decoder = VideoDecoder(str(path), num_ffmpeg_threads=3)
            previous = path
        start = round(ep[key+"/from_timestamp"]*30)
        def point(j):
            return mark(decoder[start+j].permute(1, 2, 0).numpy())
        if point(row["close"]-5) != row["pre_mark"]:
            raise ValueError("Video mismatch")
        rec.update(state=s[k].tolist(), history=[point(j) for j in range(k-7,k+1)],
                   xyz=tips(s[k]).round(3).tolist())
    return output


def analyze(rows):
    eligible = [r for r in rows if r["onset"] is not None and r["state"][5] >= 37 and r["history"][-1]]
    train = [r for r in eligible if not r["validation"]]
    val = [r for r in eligible if r["validation"]]
    markers = [r["history"][-1] for r in train]
    box = np.percentile(markers,[5,95],axis=0).tolist()
    def coverage(sample, window, n):
        return [r["episode"] for r in sample if all(contains(window,p) for p in r["history"][-n:])
                and np.ptp(r["history"][-n:],axis=0).max() <= 9]
    old = [[390,220,52],[445,270,70]]
    return dict(train_ids=[r["episode"] for r in train], validation_ids=[r["episode"] for r in val],
                marker=summary(markers), box=box, old_single=coverage(val,old,1),
                validation_by_frames={n:coverage(val,box,n) for n in (1,3,4,8)},
                train_by_frames={n:coverage(train,box,n) for n in (1,3,4,8)},
                z_mm=summary([np.array(r["xyz"])[:,2] for r in train]),
                train_timing_frames=summary([r["close"]-r["onset"] for r in train]))


if __name__ == "__main__":
    rows = generate()
    print(json.dumps(dict(summary=analyze(rows), rows=rows), allow_nan=False, indent=2))

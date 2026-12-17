"""Read-only offline comparison. No hardware imports, commands or motion output."""
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "outputs"
RUN = ROOT / "train/so101_act_50_relative"
PREVIEW = ROOT / "preview"
DATA = ROOT / "so101/pick_place_50"
TRIALS = ("203941", "205822", "205921", "210606", "210738")


def summary(values):
    if not len(values):
        return {"n": 0}
    return dict(n=len(values), p10_p50_p90=np.percentile(values, [10, 50, 90], axis=0).round(3).tolist())


def last_open(states, close, aperture=30):
    hits = np.flatnonzero(states[:close, 5] >= aperture)
    return int(hits[-1]) if hits.size else None


def demonstrations():
    import pyarrow.parquet as pq
    from torchcodec.decoders import VideoDecoder
    from so101_grasp_audit import mark

    meta = pq.read_table(DATA / "meta/episodes").sort_by("episode_index").to_pylist()
    rows = json.loads((RUN / "grasp_audit.json").read_text())
    val = json.loads((RUN / "correction_011250.json").read_text())["validation_ids"]
    with np.load(RUN / "corrected_011250.npz") as cache:
        states = cache["state"].astype(float)
    if len(rows) != 50 or states.shape != (15830, 6) or not np.isfinite(states).all():
        raise ValueError("Unexpected dataset")
    previous = None
    key = "videos/observation.images.wrist"
    for i, (row, ep) in enumerate(zip(rows, meta, strict=True)):
        s = states[ep["dataset_from_index"]:ep["dataset_to_index"]]
        if not (i == row["episode"] == ep["episode_index"] and len(s) == row["length"]
                and row["validation"] == (i in val) and np.allclose(s[row["stable"]], row["measured"])):
            raise ValueError(f"Episode mismatch {i}")
        close = row["close"]
        j = last_open(s, close)
        path = DATA / key / f"chunk-{ep[key+'/chunk_index']:03d}/file-{ep[key+'/file_index']:03d}.mp4"
        if previous != path:
            decoder = VideoDecoder(str(path), num_ffmpeg_threads=3)
            previous = path
        start = round(ep[key+"/from_timestamp"] * 30)
        def marker(k):
            return mark(decoder[start+k].permute(1, 2, 0).numpy())
        if marker(close-5) != row["pre_mark"]:
            raise ValueError(f"Wrist video misaligned {i}")
        wide = last_open(s, close, 38)
        row["wide_mark"] = marker(wide) if wide is not None and close-wide <= 30 else None
        row["open_mark"] = marker(j) if j is not None else None
        row["transition_s"] = (close-j)/30 if j is not None else None
        row["open_frame"] = j
        row["states"] = s
    return rows


def neighbors(state, train):
    # Match one observation per demonstration without looking at wrist flexion.
    axes = [0, 1, 2, 4]
    matches = []
    for r in train:
        start = max(r["opened"], r["close"]-30)
        q = r["states"][start:r["close"]]
        dist = np.linalg.norm(q[:, axes]-state[axes], axis=1)
        valid = np.flatnonzero((q[:, 5] >= 30) & (dist <= 8))
        if valid.size:
            j = valid[dist[valid].argmin()]
            matches.append(dict(episode=r["episode"], frame=int(start+j), distance=float(dist[j]),
                                wrist=float(q[j, 3]),
                                lift_at_last_open=float(r["states"][r["open_frame"], 1]),
                                seconds_to_last_open=(r["open_frame"]-start-int(j))/30))
    return sorted(matches, key=lambda m: m["distance"])


def screen(state, train):
    if not np.isfinite(state).all() or state[5] < 30:
        return dict(reason="invalid_or_closed")
    refs = neighbors(state, train)
    if len(refs) < 3:
        return dict(reason="insufficient_support", refs=refs)
    wrist = [m["wrist"] for m in refs]
    outside = not min(wrist)-3 <= state[3] <= max(wrist)+3
    return dict(reason="wrist_outside" if outside else "within_sample_range", refs=refs,
                wrist_range=[min(wrist), max(wrist)])


def lag_alarm(samples, threshold=15):
    # Exploratory residual in encoder ticks. Never infer force from it.
    streak = 0
    for i, r in enumerate(samples, 1):
        lag = np.subtract(r["goal"], r["pos"])[1:3]
        valid = (not r["returning"] and r.get("phase") == "open" and r["state"][1] >= 39
                 and r["state"][5] >= 30 and min(lag) >= threshold)
        streak = streak+1 if valid else 0
        if streak >= 3:
            return i
    return None


def trial(path, train):
    from so101_board_check import replay
    from so101_grasp_audit import mark

    samples = json.loads(path.read_text())["samples"]
    s = np.array([r["state"] for r in samples])
    start = next(i for i, r in enumerate(samples) if not r["returning"] and r.get("phase") == "open"
                 and s[i, 1] >= 39 and s[i, 5] >= 30)
    def event(number):
        if number is None:
            return None
        r = samples[number-1]
        return dict(sample=number, t=r["t"], state=np.round(r["state"], 3).tolist(),
                    marker=r.get("marker"), current=r["current"])
    board = next((i for i, _, ok in replay(path)["frames"] if not ok), None)
    lag = lag_alarm(samples)
    result = dict(path=path.name, entry=event(start+1), screen=screen(s[start], train),
                  lag_alarm=event(lag), board_alarm=event(board),
                  lag_samples_by_ticks={str(t):lag_alarm(samples,t) for t in (10, 15, 20)})
    if board and lag:
        result["lag_to_board_s"] = samples[board-1]["t"]-samples[lag-1]["t"]
    close = next((i for i in range(start, len(s)) if not samples[i]["returning"] and s[i, 5] < 20), None)
    if close is not None:
        j = last_open(s, close)
        wide = last_open(s, close, 38)
        result["wide"] = event(wide+1) if wide is not None and wide >= start else None
        result.update(last_open=event(j+1), entry_to_last_open_s=samples[j]["t"]-samples[start]["t"], below20=event(close+1),
                      transition_s=samples[close]["t"]-samples[j]["t"])
        if samples[j].get("marker") is None:
            photos = [int(f.stem.split("_")[-2]) for f in path.parent.glob(path.stem+"_*_wrist.jpg")]
            n = min((n for n in photos if start+1 <= n <= j+1), key=lambda n: j+1-n, default=None)
            if n:
                rgb = cv2.cvtColor(cv2.imread(str(path.with_name(f"{path.stem}_{n}_wrist.jpg"))), cv2.COLOR_BGR2RGB)
                result["preceding_photo"] = dict(event=event(n), marker=mark(rgb))
    return result


def contains(box, point):
    if point is None or np.shape(point) != (3,):
        return False
    low, high = np.asarray(box)
    return bool(np.all((low <= point) & (point <= high)))


def compare_windows(rows):
    # Single images only. No claim about consecutive-frame stability or clearance.
    boxes = {"deployed": [[390, 220, 52], [445, 270, 70]]}
    for key in ("open_mark", "held_mark"):
        train = [r[key] for r in rows if not r["validation"] and r[key] is not None]
        boxes[key] = np.percentile(train, [5, 95], axis=0).tolist()
    counts = {}
    for key in ("open_mark", "held_mark"):
        points = [r[key] for r in rows if r["validation"] and r[key] is not None]
        counts[key] = {"n":len(points), **{k:sum(contains(b,p) for p in points) for k,b in boxes.items()}}
    return dict(boxes=boxes, validation=counts)


def main():
    rows = demonstrations()
    train = [r for r in rows if not r["validation"]]
    checks = []
    for r in rows:
        if not r["validation"]:
            continue
        s = r["states"]
        j = next((j for j in range(max(r["opened"], r["close"]-30), r["close"])
                  if s[j, 1] >= 39 and s[j, 5] >= 30), None)
        checks.append(dict(episode=r["episode"], frame=j, result=screen(s[j], train) if j is not None else None))
    paired = [r for r in rows if r["open_mark"] and r["held_mark"]]
    shift = [np.subtract(r["held_mark"], r["open_mark"]) for r in paired]
    report = dict(offline_only=True, windows=compare_windows(rows), marker_order=["x_px", "y_px", "height_px"],
                  demos={k: summary([r[k] for r in rows if r[k] is not None])
                         for k in ("wide_mark", "open_mark", "held_mark", "transition_s")},
                  paired_held_minus_open=summary(shift), x_decreased=sum(int(v[0]<0) for v in shift),
                  episodes=[{k:r[k] for k in ("episode","open_frame","wide_mark","open_mark","close","held_mark",
                                               "transition_s","validation")} for r in rows],
                  validation=checks, trials={})
    for code in TRIALS:
        path, = PREVIEW.glob(f"deploy_20261213_{code}_*.json")
        report["trials"][code] = trial(path, train)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

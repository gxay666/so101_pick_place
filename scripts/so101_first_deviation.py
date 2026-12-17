"""Offline first-deviation diagnosis against a same-scene V2 demonstration.

Reads the three standard 2026-12-15 trial logs and the V2 dataset only; opens no devices.
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs/so101/pick_place_v2"
TRIALS = {
    "smolvla_1605": ROOT / "outputs/preview/v2_smolvla_001000_trial_20261215_160552_859911.json",
    "smolvla_1650": ROOT / "outputs/preview/v2_smolvla_001000_trial_20261215_165026_900381.json",
    "act_1659": ROOT / "outputs/preview/v2_act_006250_trial_20261215_165951_571515.json",
}
NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
TRAIN = [0, 1, 2, 3, 5, 6, 7, 8, 10, 11, 12, 13, 15, 16, 17, 18]


def load_data():
    files = sorted(glob.glob(str(DATA / "data/chunk-000/*.parquet")))
    table = pa.concat_tables([pq.read_table(f) for f in files]).sort_by("index")
    ep = np.asarray(table["episode_index"].to_pylist())
    state = np.asarray(table["observation.state"].to_pylist(), dtype=float)
    action = np.asarray(table["action"].to_pylist(), dtype=float)
    return {int(e): (state[ep == e], action[ep == e]) for e in set(ep)}


def load_trial(path):
    record = json.loads(path.read_text())
    samples = record["samples"]
    return (
        record,
        np.array([s["seconds"] for s in samples]),
        np.array([s["state"] for s in samples], dtype=float),
        np.array([s["target"] for s in samples], dtype=float),
        np.array([s["raw"] for s in samples], dtype=float),
    )


def event_positions(state, action):
    motion = int(np.argmax(np.abs(state[:, 1] - state[0, 1]) > 3))
    opened = np.where(action[:, 5] > 10)[0]
    open_onset = int(opened[0]) if len(opened) else None
    close_onset = None
    if open_onset is not None:
        close_onset = int(
            np.where((np.arange(len(action)) > open_onset) & (action[:, 5] < 5))[0][0]
        )
    settle = None
    if close_onset is not None:
        window = np.arange(close_onset, min(len(state), close_onset + 45))
        reopen = np.where(action[window, 5] > 10)[0]
        if len(reopen):
            window = window[: reopen[0]]
        settle = int(window[np.argmin(state[window, 5])])
    return {"motion": motion, "open_onset": open_onset, "close_onset": close_onset, "settle": settle}


def dtw_path(a, b):
    cost = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).mean(axis=2))
    n, m = cost.shape
    dist = np.full((n + 1, m + 1), np.inf)
    dist[0, 0] = 0
    back = np.zeros((n, m), dtype=int)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            options = (dist[i - 1, j - 1], dist[i - 1, j], dist[i, j - 1])
            k = int(np.argmin(options))
            dist[i, j] = cost[i - 1, j - 1] + options[k]
            back[i - 1, j - 1] = k
    i, j = n - 1, m - 1
    path = []
    while i > 0 or j > 0:
        path.append((i, j))
        if i == 0:
            j -= 1
        elif j == 0:
            i -= 1
        else:
            k = back[i, j]
            if k == 0:
                i -= 1
                j -= 1
            elif k == 1:
                i -= 1
            else:
                j -= 1
    path.append((0, 0))
    path.reverse()
    return np.array(path)


def first_sustained(values, threshold, start_index, run=5):
    hit = np.abs(values) > threshold
    hit[: max(0, start_index - 5)] = False
    counts = np.convolve(hit.astype(int), np.ones(run, dtype=int), "valid")
    positions = np.where(counts >= run)[0]
    return int(positions[0]) if len(positions) else None


def align_trial(trial_state, trial_target, demo_state, demo_action, mode):
    t_demo = np.arange(len(demo_state)) / 30
    d_open = np.where(demo_action[:, 5] > 10)[0][0]
    d_close = np.where(
        (np.arange(len(demo_action)) > d_open) & (demo_action[:, 5] < 5)
    )[0][0]
    demo_end = min(len(demo_state), int((d_close / 30 + 1.2) * 30))
    demo_rel = (demo_state - demo_state[0])[:, :5][:demo_end]
    motion = int(np.argmax(np.abs(trial_state[:, 1] - trial_state[0, 1]) > 3))
    started = np.where(trial_target[:, 5] > 10)[0]
    open_onset = int(started[0])
    close_onset = int(
        np.where(
            (np.arange(len(trial_target)) > open_onset) & (trial_target[:, 5] < 5)
        )[0][0]
    )
    cutoff = close_onset + 10
    trial_rel = (trial_state - trial_state[0])[:, :5][: cutoff + 1]
    path = dtw_path(demo_rel, trial_rel)
    n = len(trial_rel)
    jmap = np.full(n, np.nan)
    for j in range(n):
        ii = path[path[:, 1] == j, 0]
        if len(ii):
            jmap[j] = np.median(ii)
    jmap = np.interp(np.arange(n), np.where(~np.isnan(jmap))[0], jmap[~np.isnan(jmap)])
    return np.round(jmap).astype(int), motion, cutoff


def align_trial_seconds(trial_state, trial_time, demo_state, demo_action, tcut):
    d_open = np.where(demo_action[:, 5] > 10)[0][0]
    d_close = np.where(
        (np.arange(len(demo_action)) > d_open) & (demo_action[:, 5] < 5)
    )[0][0]
    demo_end = min(len(demo_state), int((d_close / 30 + 1.2) * 30))
    demo_rel = (demo_state - demo_state[0])[:, :5][:demo_end]
    mask = trial_time <= tcut
    trial_rel = (trial_state - trial_state[0])[:, :5][mask]
    path = dtw_path(demo_rel, trial_rel)
    n = len(trial_rel)
    jmap = np.full(n, np.nan)
    for j in range(n):
        ii = path[path[:, 1] == j, 0]
        if len(ii):
            jmap[j] = np.median(ii)
    jmap = np.interp(np.arange(n), np.where(~np.isnan(jmap))[0], jmap[~np.isnan(jmap)])
    return np.round(jmap).astype(int), np.where(mask)[0]


def summarize_events(trial_state, trial_target, trial_raw, trial_time, demo_state, demo_action, tpos, dpos):
    out = {}
    for name in ("open_onset", "close_onset", "settle"):
        ti, di = tpos.get(name), dpos.get(name)
        if ti is None or di is None:
            continue
        out[name] = {
            "trial_time": float(trial_time[ti]),
            "demo_time": float(di / 30),
            "trial_state": np.round(trial_state[ti], 2).tolist(),
            "trial_target": np.round(trial_target[ti], 2).tolist(),
            "trial_raw": np.round(trial_raw[ti], 2).tolist(),
            "demo_state": np.round(demo_state[di], 2).tolist(),
            "demo_action": np.round(demo_action[di], 2).tolist(),
            "state_diff_trial_minus_demo": np.round(trial_state[ti] - demo_state[di], 2).tolist(),
            "target_diff_trial_minus_demo_action": np.round(trial_target[ti] - demo_action[di], 2).tolist(),
            "raw_diff_trial_minus_demo_action": np.round(trial_raw[ti] - demo_action[di], 2).tolist(),
        }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/preview/v2_first_deviation_20261215.json")
    args = parser.parse_args()

    demos = load_data()
    result = {"reference": "episode 3 (same scene); episode 18 sensitivity for 16:05", "trials": {}}

    # Demo median poses at phase landmarks across the 16 training episodes.
    stats = {k: [] for k in ("open_onset", "close_onset", "settle")}
    for episode in TRAIN:
        s, a = demos[episode]
        p = event_positions(s, a)
        for key in stats:
            if p[key] is not None:
                stats[key].append(s[p[key]])
    median_state = {k: np.median(np.array(v), axis=0) for k, v in stats.items() if v}
    median_action = {}
    for key in ("open_onset", "close_onset", "settle"):
        vals = []
        for episode in TRAIN:
            s, a = demos[episode]
            p = event_positions(s, a)
            if p[key] is not None:
                vals.append(a[p[key]])
        median_action[key] = np.median(np.array(vals), axis=0)
    result["training_median_at_landmarks"] = {
        key: {name: round(float(v), 2) for name, v in zip(NAMES, med)}
        for key, med in median_state.items()
    }

    for label, path in TRIALS.items():
        record, t, st, tg, raw = load_trial(path)
        mode = "smolvla" if "smolvla" in label else "act"
        ref = 3
        ds, da = demos[ref]
        tp = event_positions(st, tg)
        dp = event_positions(ds, da)
        if mode == "smolvla":
            jmap, motion, cutoff = align_trial(st, tg, ds, da, "smolvla")
            idx_orig = np.arange(cutoff + 1)
        else:
            motion = tp["motion"]
            tcut = t[motion] + 4.9
            jmap, idx_orig = align_trial_seconds(st, t, ds, da, tcut)
        diff = (st[idx_orig] - st[0])[:, :5] - (ds - ds[0])[:, :5][jmap]
        target_diff = (tg[idx_orig] - st[0])[:, :5] - (da - ds[0])[:, :5][jmap]
        per_axis = {}
        for ax, name in enumerate(NAMES[:5]):
            entry = {}
            for threshold in (8, 10, 12):
                k = first_sustained(diff[:, ax], threshold, motion)
                if k is not None:
                    oi = idx_orig[k]
                    di = jmap[k]
                    entry[str(threshold)] = {
                        "trial_time": round(float(t[oi]), 3),
                        "matched_demo_time": round(float(di / 30), 3),
                        "relative_state_diff": round(float(diff[k, ax]), 2),
                        "state": np.round(st[oi], 2).tolist(),
                        "target": np.round(tg[oi], 2).tolist(),
                        "raw": np.round(raw[oi], 2).tolist(),
                        "demo_state": np.round(ds[di], 2).tolist(),
                        "demo_action": np.round(da[di], 2).tolist(),
                    }
            per_axis[name] = entry
        entry = {
            "model": record.get("model"),
            "scene_reference": record.get("scene_reference"),
            "n_samples": len(t),
            "events": summarize_events(st, tg, raw, t, ds, da, tp, dp),
            "first_sustained_relative_state_deviation": per_axis,
            "max_abs_relative_state_diff": {
                name: round(float(np.abs(diff[:, ax]).max()), 2)
                for ax, name in enumerate(NAMES[:5])
            },
            "max_abs_target_vs_demo_action": {
                name: round(float(np.abs((tg[idx_orig] - da[jmap])[:, ax]).max()), 2)
                for ax, name in enumerate(NAMES[:5])
            },
        }
        if mode == "act":
            raw_hit = np.where(raw[:, 2] <= -100)[0]
            entry["gripper"] = {
                "target_max": round(float(tg[:, 5].max()), 3),
                "raw_max": round(float(raw[:, 5].max()), 3),
                "raw_median": round(float(np.median(raw[:, 5])), 3),
                "state_min": round(float(st[:, 5].min()), 3),
                "state_max": round(float(st[:, 5].max()), 3),
            }
            entry["elbow_le_minus_100"] = {
                "first_t": round(float(t[raw_hit[0]]), 3),
                "count": int(len(raw_hit)),
                "state": np.round(st[raw_hit[0]], 2).tolist(),
                "target": np.round(tg[raw_hit[0]], 2).tolist(),
                "raw": np.round(raw[raw_hit[0]], 2).tolist(),
                "min_raw_elbow": round(float(raw[:, 2].min()), 2),
                "min_raw_t": round(float(t[np.argmin(raw[:, 2])]), 3),
            }
            state57 = np.where(st[:, 2] <= -57)[0][0]
            raw595 = np.where(raw[:, 2] <= -59.5)[0][0]
            entry["pre_grasp_depth_crossings"] = {
                "raw_elbow_le_minus_59.5": {
                    "t": round(float(t[raw595]), 3),
                    "state": np.round(st[raw595], 2).tolist(),
                    "raw": np.round(raw[raw595], 2).tolist(),
                },
                "state_elbow_le_minus_57": {
                    "t": round(float(t[state57]), 3),
                    "state": np.round(st[state57], 2).tolist(),
                    "raw": np.round(raw[state57], 2).tolist(),
                },
            }
        # Sensitivity for 16:05 against the logged (pre-SIFT) reference episode 18.
        if label == "smolvla_1605":
            ds18, da18 = demos[18]
            tp18 = event_positions(ds18, da18)
            entry["sensitivity_episode18"] = summarize_events(
                st, tg, raw, t, ds18, da18, tp, tp18
            )
        result["trials"][label] = entry

    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()

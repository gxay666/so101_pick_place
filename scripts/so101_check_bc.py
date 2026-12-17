"""Offline replay only. Empirical bounds describe demonstrations, not hardware limits."""
import json

import numpy as np
import pyarrow.parquet as pq
import torch

from so101_train_bc import DATA, OUT, VAL, read_camera


def vector(x):
    x = np.asarray(x, dtype=float)
    if x.shape != (6,) or not np.isfinite(x).all():
        raise ValueError("Expected six finite values")
    return x


def limits(state, action, ids, validation=VAL):
    train = ~np.isin(ids, validation)
    consecutive = train[1:] & (ids[1:] == ids[:-1])
    a = action[train]
    return (a.min(0), a.max(0),
            np.quantile(abs(a - state[train]), .995, axis=0),
            np.quantile(abs(np.diff(action, axis=0)[consecutive]), .995, axis=0))


def check_step(raw, state, previous, dt, bounds):
    """Return an offline candidate or reject an inconsistent frame."""
    raw, state, previous = map(vector, (raw, state, previous))
    if not np.isfinite(dt) or not 0 < dt <= 2 / 30:
        raise ValueError("Missing or stale timestamp")
    low, high, offset, step = map(vector, bounds)
    step = step * min(1, dt * 30)
    left = np.maximum.reduce([low, state - offset, previous - step])
    right = np.minimum.reduce([high, state + offset, previous + step])
    if np.any(left > right):
        raise ValueError("No feasible target")
    return np.clip(raw, left, right)


@torch.inference_mode()
def predict(model, images, states):
    if images.dtype != np.uint8 or images.shape != (len(states), 60, 80, 6):
        raise ValueError("Expected aligned top and wrist RGB images")
    if states.shape != (len(images), 6) or not np.isfinite(states).all():
        raise ValueError("Invalid state")
    x = torch.from_numpy(images).permute(0, 3, 1, 2)
    y = model(x, torch.from_numpy(states)).numpy()
    if y.shape != states.shape or not np.isfinite(y).all():
        raise ValueError("Invalid model output")
    return y


def main():
    torch.set_num_threads(4)
    model = torch.jit.load(str(OUT / "best.pt"), map_location="cpu").eval()
    meta = json.loads((DATA / "meta/info.json").read_text())
    metrics = json.loads((OUT / "metrics.json").read_text())
    assert metrics["dataset"] == DATA.name and metrics["validation_episodes"] == VAL
    assert meta["fps"] == 30 and meta["total_episodes"] == 20
    for key in ("action", "observation.state"):
        assert meta["features"][key]["names"] == metrics["channels"]
    table = pq.read_table(DATA / "data").sort_by("index")
    ids = table["episode_index"].to_numpy()
    timestamps = table["timestamp"].to_numpy()
    state, action = [np.array(table[k].to_pylist(), np.float32) for k in ("observation.state", "action")]
    assert np.isfinite(state).all() and np.isfinite(action).all()
    bounds = limits(state, action, ids)
    episodes = pq.read_table(DATA / "meta/episodes").sort_by("episode_index").to_pylist()
    cams = [read_camera(c, episodes) for c in ("top", "wrist")]
    assert all(len(c) == len(ids) for c in cams)
    report = {"dataset": DATA.name, "channels": metrics["channels"],
              "bounds": dict(zip(["min", "max", "offset", "step"], [v.tolist() for v in bounds])),
              "episodes": {}}
    rows = []
    for ep in VAL:
        ix = np.flatnonzero(ids == ep)
        assert len(ix) == episodes[ep]["length"]
        raw = predict(model, np.concatenate([c[ix] for c in cams], axis=-1), state[ix])
        prev = state[ix[0]]
        start = len(rows)
        for j, k in enumerate(ix):
            dt = float(timestamps[k] - timestamps[k-1]) if j else 1 / 30
            try:
                target = check_step(raw[j], state[k], prev, dt, bounds)
            except ValueError as exc:
                # A rejected frame ends this replay. Do not silently resume.
                raise RuntimeError(f"Stopped at episode {ep}, frame {j}: {exc}") from exc
            rows.append((raw[j], target, action[k]))
            prev = target
        report["episodes"][ep] = summary(rows[start:])
    report["overall"] = summary(rows)
    assert len(rows) == metrics["validation_frames"]
    path = OUT / "offline_check.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False))
    print(path, report["overall"])


def summary(rows):
    raw, filtered, truth = np.array(rows).transpose(1, 0, 2)
    return dict(frames=len(rows), changed_frames=int((abs(filtered-raw) > 1e-5).any(1).sum()),
                raw_negative_gripper=int((raw[:, 5] < 0).sum()),
                filtered_negative_gripper=int((filtered[:, 5] < 0).sum()),
                raw_mae=abs(raw-truth).mean(0).tolist(),
                filtered_mae=abs(filtered-truth).mean(0).tolist(),
                filtered_max_error=abs(filtered-truth).max(0).tolist())


if __name__ == "__main__":
    main()

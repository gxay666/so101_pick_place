"""Offline single-step behavior cloning for the 20-episode SO101 pilot."""
import json
from pathlib import Path

import av
import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs/so101/pick_place_pilot_20261212_144411"
OUT = ROOT / "outputs/train" / (DATA.name + "_bc")
VAL = [4, 9, 14, 19]


def read_camera(name, episodes):
    key = "videos/observation.images." + name
    frames = []
    for index, path in enumerate(sorted(DATA.glob(key + "/chunk-000/*.mp4"))):
        start = len(frames)
        with av.open(str(path)) as video:
            video.streams.video[0].thread_type = "AUTO"
            for j, frame in enumerate(video.decode(video=0)):
                assert abs(frame.time - j / 30) < 1e-4
                rgb = frame.to_ndarray(format="rgb24")
                frames.append(cv2.resize(rgb, (80, 60), interpolation=cv2.INTER_AREA))
        for ep in episodes:
            if ep[key + "/file_index"] == index:
                assert start + round(ep[key + "/from_timestamp"] * 30) == ep["dataset_from_index"]
                assert start + round(ep[key + "/to_timestamp"] * 30) == ep["dataset_to_index"]
    return np.stack(frames)


class BC(nn.Module):
    """Input RGB top then wrist, uint8 NCHW, plus raw state. Output absolute targets."""
    def __init__(self, state, delta):
        super().__init__()
        self.register_buffer("center", state.mean(0))
        self.register_buffer("scale", state.std(0).clamp_min(0.01))
        self.register_buffer("step_scale", delta.std(0).clamp_min(0.01))
        self.vision = nn.Sequential(
            nn.Conv2d(6, 16, 5, 2, 2), nn.ReLU(),
            nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, 2, 1), nn.ReLU(),
            nn.Flatten(), nn.Linear(32 * 8 * 10, 64), nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Linear(70, 128), nn.ReLU(), nn.Linear(128, 6))

    def forward(self, images, state):
        features = self.vision(images.float() / 255.0 - 0.5)
        x = torch.cat([features, (state - self.center) / self.scale], 1)
        return state + self.head(x) * self.step_scale


def main():
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    info = json.loads((DATA / "meta/info.json").read_text())
    names = info["features"]["action"]["names"]
    assert names == info["features"]["observation.state"]["names"]
    assert info["total_episodes"] == 20 and info["fps"] == 30
    episodes = sorted(pq.read_table(DATA / "meta/episodes").to_pylist(), key=lambda e: e["episode_index"])
    table = pq.read_table(DATA / "data").sort_by("index")
    ids = table["episode_index"].to_numpy()
    assert np.array_equal(ids, np.repeat(np.arange(20), [e["length"] for e in episodes]))
    state, action = [torch.tensor(table[k].to_pylist(), device=device) for k in ("observation.state", "action")]
    assert torch.isfinite(state).all() and torch.isfinite(action).all()
    cameras = [read_camera(c, episodes) for c in ("top", "wrist")]
    images = torch.from_numpy(np.concatenate(cameras, axis=3)).permute(0, 3, 1, 2).to(device)
    assert len(images) == len(ids)
    split = np.isin(ids, VAL)
    train, val = [torch.tensor(np.flatnonzero(mask), device=device) for mask in (~split, split)]
    model = BC(state[train], action[train] - state[train]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    OUT.mkdir(parents=True, exist_ok=True)
    history = []
    best = float("inf")
    path = OUT / "best.pt"
    for epoch in range(1, 21):
        total = torch.zeros((), device=device)
        for ix in train[torch.randperm(len(train), device=device)].split(64):
            pred = model(images[ix], state[ix])
            loss = ((pred - action[ix]) / model.step_scale).abs().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(ix)
        with torch.no_grad():
            error = torch.cat([model(images[ix], state[ix]) - action[ix] for ix in val.split(64)])
            score = (error / model.step_scale).abs().mean().item()
        history.append(dict(epoch=epoch, train_loss=total.item()/len(train), val_loss=score))
        if score < best:
            best, best_epoch = score, epoch
            torch.jit.script(model).save(str(path))
        print(history[-1], flush=True)

    loaded = torch.jit.load(str(path), map_location=device).eval()
    with torch.no_grad():
        pred = torch.cat([loaded(images[ix], state[ix]) for ix in val.split(64)])
    assert pred.shape == (len(val), 6) and torch.isfinite(pred).all()
    baseline = (state[val] - action[val]).abs()
    metrics = dict(dataset=DATA.name, validation_episodes=VAL, train_frames=len(train),
                   validation_frames=len(val), channels=names, best_epoch=best_epoch,
                   loss="mean absolute error divided by training delta standard deviation",
                   hold_loss=(baseline/model.step_scale).mean().item(),
                   hold_mae=baseline.mean(0).tolist(), bc_mae=(pred-action[val]).abs().mean(0).tolist(),
                   history=history)
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print({k:v for k,v in metrics.items() if k != "history"})


if __name__ == "__main__":
    main()

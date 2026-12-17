"""Build a separate SO-101 dataset view with training-only, chunk-relative ACT statistics."""
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq

from lerobot.datasets.compute_stats import compute_relative_action_stats
from lerobot.datasets.io_utils import load_stats, write_stats
from so101_calibrated_range import AXES

ROOT = Path(__file__).resolve().parents[1] / "outputs"
SOURCE = ROOT / "so101/pick_place_50_act"
DEST = ROOT / "so101/pick_place_50_relative"
BASE = ROOT / "train/so101_act_50/checkpoints/012500/pretrained_model"
HORIZON = 100
EXCLUDE = ["gripper"]
VAL = list(range(4, 50, 5))


def prepare():
    cfg = json.loads((BASE / "train_config.json").read_text())
    ordered = sorted(range(50), key=lambda i: i in VAL)
    if (cfg["dataset"]["episodes"] != ordered or cfg["dataset"]["eval_split"] != 0.2
            or cfg["policy"]["chunk_size"] != HORIZON):
        raise ValueError("Baseline split or horizon differs")
    features = json.loads((SOURCE / "meta/info.json").read_text())["features"]
    names = features["action"]["names"]
    if names != features["observation.state"]["names"] or names != [f"{name}.pos" for name in AXES]:
        raise ValueError("Unexpected SO-101 joint order")
    table = pq.read_table(SOURCE / "data").sort_by("index")
    ids = table["episode_index"].to_numpy()
    mask = ~np.isin(ids, VAL)
    train = table.filter(mask).select(["action", "observation.state", "episode_index"]).to_pydict()
    if len(train["action"]) != 12749 or len(ids) != 15830 or not np.array_equal(np.unique(ids), np.arange(50)):
        raise ValueError("Unexpected dataset size")
    stats = load_stats(SOURCE)
    for key in ("action", "observation.state"):
        values = np.asarray(train[key])
        np.testing.assert_allclose(stats[key]["mean"], values.mean(0), atol=1e-5)
        np.testing.assert_allclose(stats[key]["std"], values.std(0), atol=1e-5)
    relative = compute_relative_action_stats(train, features, HORIZON, exclude_joints=EXCLUDE)
    # Retain the exact same normalization for the unchanged absolute gripper.
    for key, value in relative.items():
        if key in stats["action"] and np.shape(value) == (6,):
            stats["action"][key][:5] = value[:5]
    if DEST.exists():
        existing = load_stats(DEST)
        for feature in stats:
            for key in ("mean", "std"):
                if key in stats[feature]:
                    np.testing.assert_allclose(existing[feature][key], stats[feature][key], atol=1e-6)
    else:
        with TemporaryDirectory(dir=DEST.parent) as tmp:
            staged = Path(tmp) / DEST.name
            shutil.copytree(SOURCE, staged)
            write_stats(stats, staged)
            staged.rename(DEST)
    print("Data:", DEST, "train:", mask.sum(), "validation:", (~mask).sum())
    print("Target mean:", stats["action"]["mean"], "std:", stats["action"]["std"])


if __name__ == "__main__":
    prepare()
